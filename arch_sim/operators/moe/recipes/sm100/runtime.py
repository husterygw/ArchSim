"""Bind rank-local production MoE schedules to isolated ArchSim service graphs."""

from dataclasses import asdict
from math import isclose, isfinite, prod

from arch_sim.core.codec import digest
from arch_sim.core.errors import MissingEvidence
from arch_sim.core.plan import (
    ComputePrecision,
    ExecutionPlan,
    ProblemSpec,
    TaskProviderSpec,
    TensorDesc,
    TensorRef,
    WorkAmount,
)
from arch_sim.core.validate import name, validate
from arch_sim.hardware import load_device
from arch_sim.hardware.profile import MOE_LOW, inspect
from arch_sim.hardware.registry import resource_model, source_spec, verify_source
from arch_sim.isolated import fast, reference
from arch_sim.operators.common import Unsupported
from arch_sim.operators.moe.auxiliary import demand

from .dispatch import OPTIONS, inventory, worker_tactics
from .panels import masks
from .precision import BOUNDARY, DTYPES, MXFP4, geometry, normalize
from .signature import LOCAL_EXPERT_BOUNDARY, ROUTED_BOUNDARY
from .templates import bank
from .waves import events, schedule, supply

REQUIRES = ("tma", "tmem", "tcgen05")


def preload_dispatch():
    bank()
    inventory()
    worker_tactics()


def allocations(c, rows):
    dt = c["precision"]
    e, h, i, t, k = (c[key] for key in ("num_experts", "hidden_size", "inter_size", "num_tokens", "topk"))
    tensors = []

    def add(key, shape, encoding, storage=None, refs=(), layout="contiguous"):
        ref = TensorRef(key, key)
        physical = storage or shape
        size = prod(physical) * {"bf16": 2, "fp32": 4, "int32": 4}.get(encoding, 1)
        tensors.append(TensorDesc(ref, shape, physical, size, encoding, layout, scale_refs=refs))
        return ref

    a = "e2m1x2" if dt == "nvfp4" else "e4m3"
    b = "e2m1x2" if dt in ("nvfp4", MXFP4) else "e4m3"
    if dt == MXFP4:
        add("indices", (t, k), "int32")
        add("router_weights", (t, k), "fp32")
    else:
        add("x", (t, h), "bf16")
        if c["implementation"] == "modular":
            add("indices", (t, k), "int32")
            add("router_weights", (t, k), "fp32")
        else:
            add("logits", (t, c["global_num_experts"]), "fp32")
    for key, n, inner in [("w13", 2 * i, h), ("w2", h, i)]:
        if dt == "fp8":
            refs = (add(key + "_scale", (e,), "fp32"),)
            storage = (e, n, inner)
        elif dt == "fp8_block":
            refs = (add(key + "_scale", (e, n // 128, inner // 128), "fp32"),)
            storage = (e, inner // 128, n, 128)
        else:
            group = 16 if dt == "nvfp4" else 32
            refs = (add(key + "_scale", (e, n, inner // group), "e4m3"),)
            if dt == "nvfp4":
                refs += (add(key + "_global", (e,), "fp32"),)
            storage = (e, n, inner // 2)
        add(key, (e, n, inner), b, storage, refs, "trtllm")
    for key, m, n in [("input", t, h), ("intermediate", rows, i)]:
        if dt == "fp8":
            refs = (add(key + "_scale", (1,), "fp32"),)
        elif dt == "fp8_block":
            refs = (add(key + "_scale", (m, n // 128), "fp32"),)
        elif dt == "nvfp4":
            refs = (add(key + "_scale", (m, n // 16), "e4m3"), add(key + "_global", (1,), "fp32"))
        else:
            refs = (add(key + "_scale", (m, n // 32), "ue8m0"),)
        add(key, (m, n), a, (m, n // 2 if dt == "nvfp4" else n), refs)
    add("y", (t, h), "bf16")
    contract = {
        "fp8": "per_tensor",
        "fp8_block": "block128",
        "nvfp4": "group16_fp32_global",
        "mxfp4_mxfp8": "mx_group32",
    }
    return tuple(tensors), ComputePrecision("tcgen05.grouped." + dt, a, b, scale_contract=contract[dt])


def production_boundary(dtype, implementation=None):
    if dtype != MXFP4 and implementation == "modular":
        return ROUTED_BOUNDARY
    return LOCAL_EXPERT_BOUNDARY if dtype == MXFP4 else BOUNDARY


def build(q, hw, p, recipe=None, mode="native", *, device=None):
    verify_source(hw, REQUIRES)
    rid = "moe.sm100.trtllm." + q.precision
    if (
        q.kind != "moe"
        or q.precision not in DTYPES
        or recipe not in (None, rid)
        or mode not in ("native", "native_partial")
    ):
        raise Unsupported("requires single B200 low precision MoE")
    if not p or p["schema"] != MOE_LOW or p["precision"] != q.precision:
        raise MissingEvidence("matching MoE profile required")
    if not isinstance(q.workload, dict):
        raise TypeError("workload must be an object")
    target = device or source_spec()
    inputs = normalize(q, p, sms=target["num_sms"])
    c, hists, signatures, selection, assumed = inputs
    ts, precision = allocations(c, max(1, max(map(sum, hists))))
    storage = {v.ref.tensor_id: v.storage_bytes for v in ts}
    if sum(storage.values()) > source_spec()["memory_capacity_bytes"]:
        raise Unsupported("source allocation exceeds B200 memory")
    projections = [
        [geometry(c, h, n, p["catalog"], holes=holes if n.kind == "w13" else None) for n in seq if n.tile]
        for h, seq, holes in zip(hists, signatures, masks(c, hists, signatures), strict=True)
    ]

    def total(key):
        return sum(row[key] for route in projections for row in route)

    quant = {}
    for h, seq in zip(hists, signatures, strict=True):
        for stage in seq:
            if stage.kind in ("input_quantization", "activation_and_quantization"):
                for k, v in demand(c, h, stage.kind, stage.symbol)["quant_work"].items():
                    quant[k] = quant.get(k, 0) + v
    work = WorkAmount(
        total("logical_flops"),
        total("issued_flops"),
        {
            **quant,
            "routes": len(hists),
            "active_rows": sum(map(sum, hists)),
            "clusters": total("cluster_count"),
            "padded_rows": total("padding"),
            "tensor_instructions": total("instructions"),
        },
        storage,
    )
    args = {
        "profile_id": p["profile_id"],
        "problem": asdict(q),
        "selection": selection,
        "balanced_assumption": assumed,
        "histograms": hists,
        "signatures": [[node.symbol for node in seq] for seq in signatures],
        "projections": projections,
    }
    evidence = [p["profile_id"], *hw.evidence]
    if c["autotune"]:
        evidence.append(digest(worker_tactics()))
    elif selection != "observed":
        evidence.append(bank()["digest"])
    plan = ExecutionPlan(
        rid,
        q.boundary,
        accounting=work,
        tensors=ts,
        precision=precision,
        workload_hash=digest(q),
        provider=TaskProviderSpec("native.moe.low", args),
        required_capabilities=REQUIRES,
        primitive_requirements=(rid + ".waves",),
        evidence=tuple(evidence),
    )
    return validate(plan), inputs


def _check_tile(hw, stage):
    if (
        prod(stage["cluster"]) > resource_model(hw).cluster_limit
        or prod(stage["tile"][:2]) > 128 * hw.pools["sm.tmem"].capacity
    ):
        raise Unsupported("infeasible cluster or accumulator")


def latency_us(q, profile, rates, hw, capacity):
    sms = source_spec()["num_sms"] if q.workload.get("strategy") == "source_fixed" else rates["sm"]
    inputs = normalize(q, profile, sms=sms)
    ts, _ = allocations(inputs[0], max(1, max(map(sum, inputs[1]))))
    if sum(t.storage_bytes for t in ts) > capacity:
        raise Unsupported("expert allocation exceeds capacity")
    outcome = schedule(inputs, profile, rates, detail=False)
    # schedule() already solved the bounded ring. The detailed entry point
    # independently expands the same critical path and checks its makespan.
    for route in outcome["routes"]:
        for stage in route["stages"]:
            if "tile" in stage:
                _check_tile(hw, stage)
    if not isfinite(outcome["us"]) or outcome["us"] <= 0:
        raise ValueError("invalid expert service")
    return outcome["us"]


def estimate(plan, inputs, p, device, solver, trace, sensitivity, call="call"):
    from arch_sim.hardware.registry import hardware

    if solver not in ("reference", "exact_fast"):
        raise Unsupported("invalid low precision solver")
    hw = hardware(device, plan.required_capabilities)
    if sum(plan.accounting.tensor_bytes.values()) > device["memory_capacity_bytes"]:
        raise Unsupported("target allocation exceeds memory")
    rates = supply(p, device)
    outcome = schedule(inputs, p, rates)
    count = 0
    times = []
    timeline = []
    traffic = {"sector_read": 0, "hbm_weights": 0, "output": 0, "scales": 0, "aux_read": 0, "aux_write": 0}
    services = {}
    for i, route in enumerate(outcome["routes"]):
        for stage in route["stages"]:
            services[stage["stage"]] = services.get(stage["stage"], 0) + stage["us"]
            if "tile" in stage:
                _check_tile(hw, stage)
                traffic["sector_read"] += stage["sector_read"]
                traffic["hbm_weights"] += stage["hbm_bytes"]
                traffic["output"] += stage["output"]
                traffic["scales"] += stage["scale_bytes"]
            else:
                traffic["aux_read"] += stage["read_bytes"]
                traffic["aux_write"] += stage["write_bytes"]
        nodes = events(route["stages"])
        if any(not isfinite(ns) or ns < 0 for _, ns, _ in nodes):
            raise ValueError("invalid service")
        count += len(nodes)
        if solver == "reference" or trace == "full":
            backend = "reference"
            r = reference(nodes, hw, plan, trace, call)
            if trace == "full":
                timeline.append({"route": i, "events": r["timeline"]})
            times.append(r["latency_us"])
        else:
            backend, ends = fast(nodes)
            times.append(max(ends) / 1000)
        if not isclose(times[-1], route["us"], rel_tol=1e-10):
            raise ValueError("inconsistent wave or handoff schedule")
    us = sum(times) / len(times)
    cf = {}
    limiting = []
    if sensitivity:
        for resource in (
            "tensor",
            "hbm",
            "l2",
            "copy",
            "sfu",
            "ready",
            "gather",
            "drain",
            "routing",
            "auxiliary",
        ):
            time = schedule(inputs, p, supply(p, device, resource))["us"]
            cf[resource] = {"latency_us": time, "speedup": us / time}
        fastest = min(x["latency_us"] for x in cf.values())
        if fastest < us and not isclose(fastest, us, rel_tol=1e-10):
            limiting = [k for k, v in cf.items() if isclose(v["latency_us"], fastest, rel_tol=1e-10)]
    return {
        "status": "estimated",
        "largest_gain_at_20pct": limiting if sensitivity else None,
        "model_kind": "native_partial",
        "release": "diagnostic",
        "device_id": hw.device_id,
        "plan_hash": plan.plan_hash,
        "profile_hash": p["profile_id"],
        "workload_hash": plan.workload_hash,
        "run_hash": digest([plan.plan_hash, device, solver, trace, sensitivity, call]),
        "boundary": plan.boundary,
        "selection": inputs[3],
        "signatures": plan.provider.parameters["signatures"],
        "route_replay": inputs[0]["route_replay"],
        "execution": {k: inputs[0][k] for k in OPTIONS.split()},
        "balanced_assumption": inputs[4],
        "latency_us": us,
        "makespan_us": us,
        "solver_info": {"requested": solver, "backend": backend, "scope": "isolated_rank"},
        "timeline": timeline or None,
        "event_count": count,
        "work": asdict(plan.accounting),
        "traffic": traffic,
        "accounting_scope": "route totals, mean latency and stage service",
        "service_us": {k: v / len(times) for k, v in services.items()},
        "routes": outcome["routes"],
        "resources": rates,
        "resource_basis": {
            k: "explicit"
            if k in device.get("service_ratios", {})
            else "scalar_proxy"
            if device["device_id"] != "b200"
            else "source"
            for k in ("copy", "sfu", "l2")
        },
        "dispatch_basis": {
            "inferred": "FlashInfer SM100 default tile and legal projection pair",
            "observed": "captured kernels",
            "worker_bucket": "B200 GPUModelRunner autotune bucket, fixed on transfer",
            "recorded": "recorded catalogue",
        }[inputs[3]],
        "state_delta": {"visible": [], "pending": [], "decisions": []},
        "counterfactuals": cf or None,
        "parameters": outcome["parameters"],
        "parameter_count": len(outcome["parameters"]),
        "evidence": list(plan.evidence),
        "assumptions": [
            "rank-local projections, no communication, CUDA Graph",
            "aggregate sector pressure; adjacent overlap is a template assumption",
            "single-SM K-major issue floor only for calibrated instruction shapes",
            "uniform full waves; cluster and accumulator checks only",
            "activation dependency follows scalar, launch protocol retained",
        ],
        "opaque": ["gather plus L2 issue", "routing and quantization kernels"],
        "miss_fraction": outcome["miss_fraction"],
        "working_set": outcome["working_set"],
    }


def run(calls, device, path, p, deps, trace, sensitivity, solver):

    if len(calls) != 1 or deps:
        raise Unsupported("requires isolated MoE")
    c = calls[0]
    name(c.id)
    if c.arrival_ns or c.plan.provider.policy != "native.moe.low":
        raise Unsupported("unscheduled MoE only")
    q = ProblemSpec(**c.plan.provider.parameters["problem"])
    plan, inputs = build(q, device, p)
    if plan.plan_hash != c.plan.plan_hash:
        raise ValueError("modified MoE plan")
    return estimate(
        plan,
        inputs,
        p,
        source_spec(),
        solver,
        trace,
        sensitivity,
        c.id,
    )


def transfer(q, path, device, notes, solver, sensitivity):

    p = inspect(path)
    plan, inputs = build(q, load_device(), p)
    source_plan, source_inputs = plan, inputs
    if (
        inputs[0]["strategy"] != "source_fixed"
        and inputs[3] == "inferred"
        and device["num_sms"] != source_spec()["num_sms"]
    ):
        plan, inputs = build(q, load_device(), p, device=device)
    result = estimate(plan, inputs, p, device, solver, "summary", sensitivity)
    result["source_plan_hash"] = source_plan.plan_hash
    result["target_route"] = "reselected" if inputs[2] != source_inputs[2] else "retained"
    target = device["device_id"] != "b200"
    us = result["latency_us"]
    base = schedule(source_inputs, p, supply(p, source_spec()))["us"] if target else us
    scenarios = {"center": us}
    if target:
        result["assumptions"] += [
            "fixed expert histograms and source template catalogue, target tuning cache unknown",
            *notes[1:],
        ]
        scenarios.update(
            {
                key: schedule(inputs, p, supply(p, device, factor=v))["us"]
                for key, v in (("low", 0.8), ("high", 1.2))
            }
        )
    result.update(
        model_kind="transfer",
        transfer_kind="scenario_only" if target else "source_replay",
        source_profile_id=p["profile_id"],
        device=device,
        scenario_us=scenarios,
        source_us=base,
        speedup_vs_b200=base / us,
    )
    return result
