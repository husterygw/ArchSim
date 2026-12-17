"""SM100 BF16 vector recipes. Shared per-SM supply and single-kernel service DAG."""

from dataclasses import asdict
from math import isfinite

from arch_sim import isolated
from arch_sim.core.codec import digest
from arch_sim.core.errors import MissingEvidence, Unsupported
from arch_sim.core.physical import streaming_miss
from arch_sim.core.plan import ComputePrecision, ExecutionPlan, ProblemSpec, TaskProviderSpec
from arch_sim.core.scaling import DeviceScaling
from arch_sim.core.validate import name, validate
from arch_sim.hardware import load_device
from arch_sim.hardware.arch.sm100.capabilities import ARCH
from arch_sim.hardware.arch.sm100.profile import VECTOR as SCHEMA
from arch_sim.hardware.registry import hardware, source_spec, verify_source
from arch_sim.operators.common import check_fields, divup
from arch_sim.operators.common.vector import VectorWork
from arch_sim.operators.elementwise.recipes.sm100.geometry import OPS, elementwise
from arch_sim.operators.memory.recipes.sm100.geometry import embedding
from arch_sim.operators.normalization.recipes.sm100.geometry import norm, rotary

REQUIRES = ("sm100.fixed",)
KINDS = ("normalization", "elementwise", "embedding")
KEYS = {
    "strided",
    "launch_us",
    "dependent_us",
    "row_us",
    "cta_per_sm",
    "alu",
    "l2",
    "hbm",
}


def geometry(p, table):
    if p.precision != "bf16" or p.device_scope != "device0" or p.boundary != "kernel":
        raise Unsupported("requires an isolated BF16 kernel")
    w = p.workload
    op = w["op"]
    backend = w.get("backend", "inductor")
    if "backend" in w and (
        op not in ("rope", "silu_mul", "silu_mul_clamp", "swiglu_oai", "situ_mul")
        or backend not in ("inductor", "vllm_c")
    ):
        raise Unsupported("unsupported vector backend")
    g = VectorWork(VectorWork.dim(w, "rows"), 0)
    if (p.kind, op) in (("elementwise", "rope"), ("normalization", "qk_norm_rope")):
        check_fields(w, "op rows q_heads kv_heads head_dim rope_dim copy_gate backend")
        rotary(g, w, op == "qk_norm_rope", table)
    else:
        g.width = g.dim(w, "width")
        if p.kind == "normalization" and op in (
            "rmsnorm",
            "add_rmsnorm",
            "gemma_rmsnorm",
            "gemma_add_rmsnorm",
        ):
            check_fields(w, "op rows width")
            norm(g, "add" in op, op.startswith("gemma"))
        elif p.kind == "elementwise" and op in OPS:
            check_fields(w, "op rows width backend")
            elementwise(g, op, backend, table)
        elif p.kind == "embedding" and op == "embedding":
            check_fields(w, "op rows width vocab_size unique_tokens")
            embedding(g, w)
        else:
            raise Unsupported("unknown vector recipe")
    return g


def supply(doc, device):
    if not doc or doc.get("schema") != SCHEMA:
        raise MissingEvidence("requires common/vector.json")
    p = doc["params"]
    if p.keys() != KEYS or any(
        type(x) not in (float, int) or not isfinite(x) or x <= 0 for x in p.values()
    ):
        raise MissingEvidence("invalid vector services")
    scale = DeviceScaling.between(device, source_spec())
    rates = {k: p[k] * scale.clock for k in ("alu", "cta_per_sm")}
    rates.update(
        strided=p["strided"] * scale.hbm,
        hbm=p["hbm"] * scale.hbm,
        l2=p["l2"] * scale.scalar,
        launch_us=p["launch_us"],
        dependent_us=p["dependent_us"] / scale.clock,
        row_us=p["row_us"] / scale.clock,
    )
    rates["dispatch"] = doc["dispatch"]
    return rates


def schedule(g, device, p):
    sm = device["num_sms"]
    limits = device.get("resources", ARCH.limits)
    alloc = ARCH.allocate(g.route, (g.threads, g.registers, 0, 0), limits)
    slots = min(
        limits["max_blocks_per_sm"],
        limits["max_warps_per_sm"] // divup(g.threads, 32),
        limits["registers_per_sm"] // alloc["rf"][0],
    )
    active = min(sm, g.blocks)
    waves = divup(g.blocks, slots * sm)
    gran = ARCH.sector_bytes
    read, write = (gran * divup(x, gran) for x in (g.read, g.write))
    traffic = read + write
    misses = streaming_miss(traffic - g.reuse, device["l2_capacity_bytes"])
    hbm = round((traffic - g.reuse) * misses)
    used = set()

    def rate(k):
        used.add(k)
        return p[k]

    # Flat copies and gathers are bandwidth limited. Compiled expressions
    # also need grid issue. Row kernels can underfill the SMs.
    flat = g.route in ("aten_add", "index_select_small", "vectorized_gather")
    lanes = {"l2": (traffic + g.reload) / rate("l2")}
    if not flat:
        lanes["issue"] = g.blocks / (sm * rate("cta_per_sm"))
    if not flat and g.route not in ("inductor_pointwise", "inductor_q_then_k"):
        # The row probe moves 32 KiB per iteration on one SM.
        lanes["ldst"] = (traffic + g.reload) * rate("row_us") / (active * 32768)
    if g.ops.get("issue_slots"):
        lanes["instructions"] = g.ops["issue_slots"] / (sm * rate("alu"))
    if hbm:
        if g.route == "triton_qk_gate":
            # Token-major CTA.x traverses columns, with two disjoint destinations.
            lanes["strided"] = hbm / rate("strided") + lanes["issue"] * (1 - misses)
        else:
            lanes["hbm"] = hbm / rate("hbm")
    serial = 0.0
    if g.serial_passes:
        dep = rate("dependent_us")
        serial = g.serial_passes * dep
        if g.route == "vllm_packed":
            serial += g.serial_passes * (dep + g.threads * rate("row_us") / 1024)
        if g.route == "vllm_scalar":
            serial += g.serial_passes * dep
        if g.route in ("vllm_packed", "vllm_scalar", "rotary_embedding"):
            # A warp can have one dependent chain in flight per resident CTA.
            lanes["pipeline"] = serial * max(0, waves - 1)
    setup = g.launches * rate("launch_us")
    # Start-up and the first dependency chain precede the streaming waves.
    stages = {"launch": setup}
    if serial:
        stages["first"] = serial
    nodes = [("launch", setup * 1000, ())]
    if serial:
        nodes.append(("first", serial * 1000, (0,)))
    parent = len(nodes) - 1
    nodes.extend((k, v * 1000, (parent,)) for k, v in lanes.items() if v > 0)
    stages["stream"] = max(lanes.values())
    costs = {**lanes, "launch": setup, "first": serial}
    info = {
        "service_us": stages,
        "lanes_us": lanes,
        "parameters": sorted(used),
        "parameter_count": len(used),
        "geometry": {
            "dispatch": g.dispatch,
            "launches": g.launches,
            "ctas": g.blocks,
            "threads": g.threads,
            "active_sms": active,
            "resident_ctas_per_sm": slots,
            "waves": waves,
            "serial_passes": g.serial_passes,
            "aliases": g.aliases,
        },
        "traffic": {
            "read_bytes": read,
            "write_bytes": write,
            "l2_bytes": traffic + g.reload,
            "hbm_bytes": hbm,
        },
        "bottleneck": max(costs, key=costs.get),
    }
    return nodes, info


def latency_us(q, device, rates, capacity):
    g = geometry(q, rates["dispatch"])
    g.check(capacity)
    return max(isolated.fast(schedule(g, device, rates)[0])[1]) / 1000


def lower(q, hw, doc, recipe=None, mode="native"):
    verify_source(hw, REQUIRES)
    supply(doc, source_spec())
    g = geometry(q, doc["dispatch"])
    rid = f"{q.kind}.sm100.{q.workload['op']}"
    if recipe not in (None, rid) or mode not in ("native", "native_partial"):
        raise Unsupported("incompatible vector recipe")
    base = source_spec()
    g.check(base["memory_capacity_bytes"])
    return validate(
        ExecutionPlan(
            rid,
            q.boundary,
            accounting=g.work(),
            tensors=tuple(g.tensors),
            provider=TaskProviderSpec(
                "native.vector", {"problem": asdict(q), "profile_id": doc["profile_id"]}
            ),
            workload_hash=digest(q),
            precision=ComputePrecision(g.route),
            required_capabilities=REQUIRES,
            primitive_requirements=("vector.cohort",),
            evidence=(doc["profile_id"], *hw.evidence),
        )
    )


def estimate(q, plan, doc, device, solver, trace, sensitivity, call="call"):
    hw = hardware(device, REQUIRES)
    g = geometry(q, doc["dispatch"])
    g.check(device["memory_capacity_bytes"])
    rates = supply(doc, device)
    nodes, info = schedule(g, device, rates)
    if solver not in ("reference", "exact_fast"):
        raise Unsupported("unknown solver")
    if solver == "reference" or trace == "full":
        result = isolated.reference(nodes, hw, plan, trace, call, group_id="vector")
        backend = "reference"
    else:
        backend, ends = isolated.fast(nodes)
        ns = max(ends)
        result = {
            "status": "estimated",
            "latency_us": ns / 1000,
            "makespan_us": ns / 1000,
            "timeline": None,
            "state_delta": {"visible": [], "pending": [], "decisions": []},
            "event_count": len(nodes),
            "resources": {"busy_ns": {k: t for k, t, _ in nodes}},
        }
    cf = {}
    if sensitivity:
        for k in info["parameters"]:
            v = rates[k]
            scaled = dict(rates, **{k: v / 1.2 if k.endswith("_us") else v * 1.2})
            us = max(isolated.fast(schedule(g, device, scaled)[0])[1]) / 1000
            cf[k] = {"latency_us": us, "speedup": result["latency_us"] / us}
    result.update(
        info,
        model_kind="native_partial",
        device_id=hw.device_id,
        boundary=plan.boundary,
        workload_hash=plan.workload_hash,
        plan_hash=plan.plan_hash,
        profile_hash=doc["profile_id"],
        solver_info={"requested": solver, "backend": backend, "scope": "isolated_vector"},
        run_hash=digest([plan.plan_hash, device, solver, trace, sensitivity, call]),
        selection=g.route,
        work=asdict(plan.accounting),
        evidence=list(plan.evidence),
        counterfactuals=cf or None,
        coverage=["aggregate_vector", "warm_cuda_graph"],
        assumptions=[
            "Isolated BF16 graph with repeated buffers. Launch geometry inferred from source recipe.",
            "No cross-call fusion or communication. Occupancy and streaming traffic are estimates.",
        ],
    )
    return result


def run(calls, device, path, doc, deps, trace, sensitivity, solver):
    c = calls[0]
    name(c.id)
    if len(calls) != 1 or deps or c.arrival_ns or c.plan.provider.policy != "native.vector":
        raise Unsupported("requires one isolated vector call")
    q = ProblemSpec(**c.plan.provider.parameters["problem"])
    if lower(q, device, doc).plan_hash != c.plan.plan_hash:
        raise ValueError("modified vector plan")
    return estimate(q, c.plan, doc, source_spec(), solver, trace, sensitivity, c.id)


def transfer(q, path, device, notes, solver, sensitivity):
    from arch_sim.hardware.profile import inspect

    doc = inspect(path)
    plan = lower(q, load_device(), doc)
    result = estimate(q, plan, doc, device, solver, "summary", sensitivity)
    us = result["latency_us"]
    base = source_spec()
    source = latency_us(q, base, supply(doc, base), base["memory_capacity_bytes"])
    times = {"center": us}
    if device["device_id"] != "b200":
        result["assumptions"] += notes[1:] + [
            "B200 grid and launch retained. Local rates follow per-SM scalar throughput."
        ]
        rates = supply(doc, device)
        for k, f in (("low", 0.8), ("high", 1.2)):
            varied = {
                key: (v if key in ("launch_us", "dispatch") else v / f if key.endswith("_us") else v * f)
                for key, v in rates.items()
            }
            times[k] = latency_us(q, device, varied, device["memory_capacity_bytes"])
    result.update(
        model_kind="transfer",
        transfer_kind="scenario_only" if len(times) > 1 else "source_replay",
        source_profile_id=doc["profile_id"],
        source_us=source,
        speedup_vs_b200=source / us,
        device=device,
        scenario_us=times,
    )
    return result
