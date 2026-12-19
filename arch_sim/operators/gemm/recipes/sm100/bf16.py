"""Production BF16 library templates beyond the detailed cooperative NVJet program."""

from dataclasses import asdict, replace
from pathlib import Path

from arch_sim.core.codec import digest
from arch_sim.core.errors import MissingEvidence, Unsupported
from arch_sim.core.plan import ComputePrecision, TaskProviderSpec
from arch_sim.core.validate import integer
from arch_sim.hardware.registry import hardware, source_spec
from arch_sim.operators.common import amount

from .dispatch import inventory
from .low import elapsed
from .runtime import solve
from .search import choose, evaluate, supply

RECIPE = "gemm.sm100.library.bf16"


class Context:
    def __init__(self, bank, doc, device):
        self.bank = bank
        self.p = doc["linear_services"]
        self.device = device
        self.rates = supply(self.p, device)
        self.legal = bank.prepare(device)
        self.capacity = min(device["memory_capacity_bytes"], source_spec()["memory_capacity_bytes"])

    def resolve(self, w):
        shape = tuple(w[k] for k in "mnk")
        m, n, k = shape
        if max(shape) >= 2**31:
            raise Unsupported("dimension exceeds signed int32")
        operands = 2 * (m * k + 6 * n * k + m * n)
        if operands > self.capacity:
            raise Unsupported("BF16 weight rotation exceeds capacity")
        strategy = w.get("strategy", "auto")
        record = self.bank.records.get(shape)
        leaf = w.get("leaf")
        if leaf:
            matches = [i for i, t in enumerate(self.bank.templates) if t[0] == leaf]
            if not matches:
                raise Unsupported("unknown library leaf")
            i = matches[0]
            split = integer(w.get("split_k", 1))
            template = self.bank.templates[i]
            if bool(template[4]) != (split > 1) or split > ceildiv(k, template[1][2]):
                raise Unsupported("invalid BF16 split")
            if not self.legal[i]:
                raise Unsupported("infeasible BF16 footprint")
            if record and record[:2] == (i, split):
                return record, "observed"
            if not leaf.startswith("nvjet") or (i, split) not in self.bank.pairs:
                raise MissingEvidence("unverified BF16 schedule")
            return (i, split, None), "explicit"
        if strategy != "search" and record:
            if self.legal[record[0]]:
                return record, "recorded"
            if strategy == "source_fixed":
                raise Unsupported("recorded source template infeasible")
        if strategy == "strict":
            raise MissingEvidence("no legal recorded launch")
        if strategy == "source_fixed":
            src = source_spec()
            picked = choose(
                shape,
                self.bank,
                supply(self.p, src),
                self.bank.prepare(src),
                src["memory_capacity_bytes"] - operands,
            )
            if not self.legal[picked[0]]:
                raise Unsupported("source template infeasible")
            return picked, "source_fixed"
        return choose(shape, self.bank, self.rates, self.legal, self.capacity - operands), "inferred"

    def cost(self, w, pick, rates=None):
        i, split, blocks = pick
        _, dims, depth, _, _ = self.bank.templates[i]
        shape = tuple(w[k] for k in "mnk")
        stages, g = evaluate(shape, (*dims, split, depth), rates or self.rates, blocks)
        workspace = 4 * split * w["m"] * w["n"] if split > 1 else 0
        if workspace + 2 * (w["m"] * w["k"] + 6 * w["n"] * w["k"] + w["m"] * w["n"]) > self.capacity:
            raise Unsupported("split-K scratch exceeds capacity")
        return stages, dict(g, scratch_bytes=workspace)

    def latency(self, w):
        pick, _ = self.resolve(w)
        return elapsed(self.cost(w, pick)[0])


def ceildiv(x, y):
    return (x + y - 1) // y


def geometry(ctx, w):
    pick, how = ctx.resolve(w)
    stages, g = ctx.cost(w, pick)
    name, _, depth, footprint, reducer = ctx.bank.templates[pick[0]]
    g.update(leaf=name, stages=depth, selection=how, footprint=footprint, reducer=reducer)
    work = amount(
        2 * w["m"] * w["n"] * w["k"],
        g["issued_flops"],
        waves=g["waves"],
        ctas=g["ctas"],
        k_steps=ceildiv(w["k"], g["tile"][2] * g["split_k"]),
        scratch_bytes=g["scratch_bytes"],
        input_bytes=2 * w["m"] * w["k"],
        weight_bytes=12 * w["n"] * w["k"],
        output_bytes=2 * w["m"] * w["n"],
    )
    return pick, stages, g, work


def bind(plan, w, doc, bank):
    _, _, g, work = geometry(Context(bank, doc, source_spec()), w)
    instruction = "tcgen05.bf16" if g["leaf"].startswith("nvjet") else "mma.bf16"
    return replace(
        plan,
        recipe_id=RECIPE,
        accounting=work,
        provider=TaskProviderSpec("production.library", g),
        precision=ComputePrecision(instruction),
    )


def estimate(plan, doc, path, solver, trace, sensitivity, call="call", device=None):
    bank = inventory(Path(path).with_name("routes.json"), doc["catalog"])
    ctx = Context(bank, doc, device or source_spec())
    w = plan.provider.parameters["problem"]["workload"]
    pick, stages, g, work = geometry(ctx, w)
    hw = hardware(ctx.device, plan.required_capabilities)
    result = solve(stages, replace(plan, accounting=work), hw, solver, trace, call)
    us = result["latency_us"]
    cf = {}
    if sensitivity:
        for name, keys in {
            "tensor": ["tc1", "tc2"],
            "copy": ["packet", "hbm_one", "issue", "ready", "cold", "drain"],
            "l2": ["l2"],
            "hbm": ["hbm"],
            "tmem": ["tmem"],
        }.items():
            r = dict(ctx.rates)
            for k in keys:
                r[k] *= 1 / 1.2 if k in ("issue", "ready", "cold", "drain", "tmem") else 1.2
            value = elapsed(ctx.cost(w, pick, r)[0])
            cf[name] = {"latency_us": value, "speedup": us / value}
    used = ["tc" + str(g["cta_group"]), "launch", "issue", "ready", "drain", "tmem", "l2", "packet"]
    if g["cta_group"] == 2:
        used.append("overlap")
    if g["miss_fraction"]:
        used += ["cold", "hbm", "hbm_one"]
    if g["split_k"] > 1:
        used += ["reduce_launch", "reduce_rate"]
    lanes = stages["mainloop"]
    result.update(
        device_id=hw.device_id,
        model_kind="native_partial",
        release="diagnostic",
        boundary=plan.boundary,
        workload_hash=plan.workload_hash,
        plan_hash=plan.plan_hash,
        profile_hash=doc["profile_id"],
        run_hash=digest([plan.plan_hash, ctx.device, solver, trace, sensitivity, call]),
        work=asdict(work),
        selection=g["selection"],
        geometry=g,
        parameter_count=len(used),
        parameters=used,
        traffic={k: g[k] for k in ("dram_bytes", "l2_bytes", "miss_fraction")},
        service_us={k: max(v.values()) for k, v in stages.items()},
        lanes_us=stages,
        bottleneck=max(lanes, key=lanes.get),
        counterfactuals=cf or None,
        assumptions=[
            "six independent BF16 weights",
            "one resident matrix mainloop per SM; aggregate waves",
            "CUTLASS uses BF16 service proxy"
            if not g["leaf"].startswith("nvjet")
            else "NVJet template on SM100",
        ],
        evidence=list(plan.evidence),
        coverage=["geometry", "resource_roofs", "split_k"],
    )
    return result


def transfer(plan, doc, path, device, notes, solver, sensitivity):
    result = estimate(plan, doc, path, solver, "summary", sensitivity, device=device)
    ctx = Context(inventory(Path(path).with_name("routes.json"), doc["catalog"]), doc, device)
    w = plan.provider.parameters["problem"]["workload"]
    pick, selection = ctx.resolve(w)
    times = {"center": result["latency_us"]}
    moved = device["device_id"] != "b200"
    if moved:
        for key, f in [("low", 0.8), ("high", 1.2)]:
            times[key] = elapsed(ctx.cost(w, pick, supply(ctx.p, device, f))[0])
        result["assumptions"] += notes + ["No target cuBLAS dispatch observation"]
    baseline = Context(ctx.bank, doc, source_spec()).latency(w)
    result.update(
        model_kind="transfer",
        source_profile_id=doc["profile_id"],
        source_us=baseline,
        transfer_kind="scenario_only" if moved else "source_replay",
        device=device,
        scenario_us=times,
        speedup_vs_b200=baseline / times["center"],
        source_selection=plan.provider.parameters["geometry"]["selection"],
        selection="assumed_source_leaf"
        if moved and selection in ("recorded", "explicit", "observed")
        else selection,
    )
    return result
