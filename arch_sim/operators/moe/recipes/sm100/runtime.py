"""Bind rank-local production MoE schedules to isolated ArchSim service graphs."""

from dataclasses import asdict
from math import isclose, isfinite, prod
from pathlib import Path

from arch_sim.core.codec import digest, load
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
from arch_sim.hardware.calibration import auxiliary_bandwidth
from arch_sim.hardware.profile import MOE_LOW, inspect
from arch_sim.hardware.registry import resource_model, source_spec, verify_source
from arch_sim.isolated import fast, reference
from arch_sim.operators.common import Unsupported
from arch_sim.operators.moe.auxiliary import demand

from .precision import BOUNDARY, DTYPES, MXFP4, geometry, normalize
from .signature import LOCAL_EXPERT_BOUNDARY
from .waves import events, schedule, supply

REQUIRES = ("tma", "tmem", "tcgen05")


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


def production_boundary(dtype):
    return LOCAL_EXPERT_BOUNDARY if dtype == MXFP4 else BOUNDARY


def routes(path, profile):
    catalog_path = Path(path).with_name(profile["precision"] + "_routes.json")
    if not catalog_path.is_file():
        raise MissingEvidence("automatic dispatch requires " + catalog_path.name)
    dispatch = load(catalog_path)
    if digest(dispatch) != profile["dispatch_hash"]:
        raise ValueError("MoE dispatch hash mismatch")
    return dispatch


def build(q, hw, path, p, recipe=None, mode="native"):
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
    dispatch = None
    if "kernel_names" not in q.workload:
        dispatch = routes(path, p)
    inputs = normalize(q, p, dispatch)
    c, hists, signatures, selection, assumed = inputs
    ts, precision = allocations(c, max(map(sum, hists)))
    storage = {v.ref.tensor_id: v.storage_bytes for v in ts}
    if sum(storage.values()) > source_spec()["memory_capacity_bytes"]:
        raise Unsupported("source allocation exceeds B200 memory")
    projections = [
        [geometry(c, h, n) for n in seq if n.tile] for h, seq in zip(hists, signatures, strict=True)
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
        evidence=(p["profile_id"], p["dispatch_hash"], *hw.evidence),
    )
    return validate(plan), inputs


def _check_tile(hw, stage):
    if (
        prod(stage["cluster"]) > resource_model(hw).cluster_limit
        or prod(stage["tile"][:2]) > 128 * hw.pools["sm.tmem"].capacity
    ):
        raise Unsupported("infeasible cluster or accumulator")


def latency_us(q, profile, rates, dispatch, hw, capacity):
    inputs = normalize(q, profile, dispatch)
    ts, _ = allocations(inputs[0], max(map(sum, inputs[1])))
    if sum(t.storage_bytes for t in ts) > capacity:
        raise Unsupported("expert allocation exceeds capacity")
    outcome = schedule(inputs, profile, rates, detail=False)
    times = []
    for route in outcome["routes"]:
        for stage in route["stages"]:
            if "tile" in stage:
                _check_tile(hw, stage)
        nodes = events(route["stages"], compact=True)
        if any(not isfinite(ns) or ns < 0 for _, ns, _ in nodes):
            raise ValueError("invalid service")
        times.append(max(fast(nodes)[1]) / 1000)
    return sum(times) / len(times)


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
    if sensitivity:
        for resource in ("tensor", "hbm", "l2", "ready", "gather", "drain", "routing", "auxiliary"):
            time = schedule(inputs, p, supply(p, device, resource))["us"]
            cf[resource] = {"latency_us": time, "speedup": us / time}
    return {
        "status": "estimated",
        "model_kind": "native_partial",
        "release": "diagnostic",
        "device_id": hw.device_id,
        "plan_hash": plan.plan_hash,
        "profile_hash": p["profile_id"],
        "workload_hash": plan.workload_hash,
        "run_hash": digest([plan.plan_hash, device, solver, trace, sensitivity, call]),
        "boundary": plan.boundary,
        "selection": inputs[3],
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
        "state_delta": {"visible": [], "pending": [], "decisions": []},
        "counterfactuals": cf or None,
        "parameters": outcome["parameters"],
        "parameter_count": len(outcome["parameters"]),
        "evidence": list(plan.evidence),
        "assumptions": [
            "TP1, local experts only, CUDA Graph",
            "aggregate sector pressure; fixed adjacent handoff",
            "uniform full waves; cluster and accumulator checks only",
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
    plan, inputs = build(q, device, path, p)
    if plan.plan_hash != c.plan.plan_hash:
        raise ValueError("modified MoE plan")
    return estimate(
        plan,
        inputs,
        dict(p, aux_hbm=auxiliary_bandwidth(path)),
        source_spec(),
        solver,
        trace,
        sensitivity,
        c.id,
    )


def transfer(q, path, device, notes, solver, sensitivity):

    p = dict(inspect(path), aux_hbm=auxiliary_bandwidth(path))
    plan, inputs = build(q, load_device(), path, p)
    result = estimate(plan, inputs, p, device, solver, "summary", sensitivity)
    target = device["device_id"] != "b200"
    us = result["latency_us"]
    base = schedule(inputs, p, supply(p, source_spec()))["us"] if target else us
    scenarios = {"center": us}
    if target:
        result["assumptions"] += [
            "fixed B200 expert histograms and low precision kernel templates",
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
