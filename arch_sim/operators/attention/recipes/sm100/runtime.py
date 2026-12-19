"""Bind isolated worker recipes to ArchSim tensors, KV versions and event programs."""

from dataclasses import asdict, replace
from math import isclose, prod

from arch_sim.core.codec import digest
from arch_sim.core.errors import MissingEvidence
from arch_sim.core.plan import (
    ComputePrecision,
    EventSpec,
    ExecutionPlan,
    ProblemSpec,
    TaskProviderSpec,
    TensorDesc,
    TensorRef,
    WorkAmount,
)
from arch_sim.core.validate import name, validate
from arch_sim.engine.reference import State
from arch_sim.hardware import load_device
from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import hardware, source_spec, verify_source
from arch_sim.isolated import fast, reference
from arch_sim.operators.common import Unsupported

from .worker import SCHEMA, PreparedWorker, lower

REQUIRES = ("tma", "tmem", "tcgen05")


def matches(q):
    return (
        q.kind == "attention"
        and isinstance(q.workload, dict)
        and q.workload.get("execution") == "vllm_worker"
        and q.workload.get("family") in ("dense", "mla", "msa", "dsa")
    )


def allocations(q, g, *, size_only=False):
    info = g.info
    msa = q.workload["family"] == "msa"
    dense = q.workload["family"] in ("dense", "msa")
    b, t, size = info["batch"], info["query"], info["page_size"]
    h = info.get("q_heads", 32 if dense else 128)
    v = info.get("kv_heads", 8)
    dim = info.get("head_dim", 128)
    m = info.get("tokens", b * t)
    width = 2 * v * dim if dense else 576
    low = info["kv_dtype"] == "fp8"
    tensors = []
    total = 0

    def add(key, shape, fmt="bf16", physical=None, refs=(), layout="contiguous", version=0):
        nonlocal total
        storage = physical or shape
        amount = prod(storage) * {"bf16": 2, "int32": 4, "fp32": 4}.get(fmt, 1)
        if size_only:
            total += amount
            return None
        ref = TensorRef(key, key, version=version)
        tensors.append(TensorDesc(ref, shape, storage, amount, fmt, layout, scale_refs=refs))
        return ref

    writing = q.boundary in ("kv_update", "module")
    shape = (info["unique_pages"], size, width)
    physical = (shape[0], v, size, 2 * dim) if msa else (shape[0], 2, v, size, dim) if dense else shape
    refs = (add("kv_scale", (2 if dense else 1,), "fp32"),) if low else ()
    kv = add(
        "kv",
        shape,
        "e4m3" if low else "bf16",
        physical,
        refs,
        "M3_HND" if msa else "HND" if dense else "latent_p" + str(size),
        int(not writing),
    )
    if msa or q.workload["family"] == "dsa":
        if q.boundary != "core":
            add(
                "index_cache", (shape[0], size, 1, 128), "bf16" if msa else "e4m3", version=int(not writing)
            )
            if not msa:
                add("index_scale", (shape[0], size), "fp32")
        if info.get("score_bytes"):
            add("scores", (info["score_bytes"] // 4,), "fp32")
        add("indices", (m, v if msa else 1, info.get("topk", 16 if msa else 2048)), "int32")
    add("pages", (b, g.pages_per_request), "int32")
    if q.boundary == "indexer":
        add("index_query", (m, v if msa else 64, 128))
    elif q.boundary == "module":
        add("hidden", (m, 6144 if msa else 7168))
        add("output", (m, 6144 if msa else 7168))
    elif writing:
        add("append", (m, width))
    else:
        query = dim if dense else 576 if g.phase == "decode" else 192
        add("query", (m, h, query), "e4m3" if low and dense else "bf16")
        add("output", (m, h, dim if dense else 512 if g.phase == "decode" else 128))
    for s in g.stages:
        if "mnk" not in s:
            continue
        _, n, k = s["mnk"]
        key = s["kind"]
        fmt = {"nvfp4": "e2m1x2", "fp8_block": "e4m3", "bf16": "bf16"}[s["dtype"]]
        refs = (
            (add(key + "_scale", (s["weight_scales"],), "ue8m0" if fmt == "e4m3" else "e4m3"),)
            if s["weight_scales"]
            else ()
        )
        add(
            key + "_weight",
            (s["groups"], n, k),
            fmt,
            (s["groups"], n, k // 2 if fmt == "e2m1x2" else k),
            refs,
        )
    if any(s["kind"] == "kv_expand" for s in g.stages):
        add("kv_weight", (32768, 512))
    workspace = info.get("partial_bytes") or info.get("launch", {}).get("partial_workspace_reserved_bytes")
    if workspace:
        add("partial_workspace", (workspace,), "uint8")
    if info.get("chunks") and q.boundary == "forward_mha":
        # History chunks share one BF16 expanded KV allocation.
        tokens = max(sum(c["lengths"]) for c in info["chunks"])
        add("history_workspace", (tokens, 128, 320))
    return total if size_only else (tuple(tensors), kv)


def accounting(g, ts):
    def total(k):
        return sum(s.get(k, 0) for s in g.stages)

    counts = {"stages": len(g.stages), "pages": g.info["unique_pages"], "projection_ctas": total("ctas")}
    for stage in g.stages:
        for key, value in stage.get("quant_work", {}).items():
            counts[key] = counts.get(key, 0) + value
    return WorkAmount(
        total("logical_flops"),
        total("issued_flops"),
        counts,
        {t.ref.tensor_id: t.storage_bytes for t in ts},
    )


def build(q, hw, p, recipe=None, mode="native"):
    verify_source(hw, REQUIRES)
    if not matches(q) or mode not in ("native", "native_partial"):
        raise Unsupported("requires native B200 worker")
    if not p or p.get("schema") != SCHEMA:
        raise MissingEvidence("requires attention worker profile")
    g = lower(q, p, source_spec())
    rid = "attention.sm100." + q.workload["family"] + "." + g.phase + "." + q.boundary
    if recipe not in (None, rid):
        raise Unsupported("wrong recipe")
    ts, kv = allocations(q, g)
    fmt = "e4m3" if g.info["kv_dtype"] == "fp8" else "bf16"
    args = {
        "problem": asdict(q),
        "profile_id": p["profile_id"],
        "geometry": g.info,
        "stages": [s["kind"] for s in g.stages],
    }
    plan = ExecutionPlan(
        rid,
        q.boundary,
        tensors=ts,
        initial_state=(kv,) + tuple(t.ref for t in ts if t.ref.tensor_id == "index_cache"),
        accounting=accounting(g, ts),
        provider=TaskProviderSpec("native.attention.worker", args),
        workload_hash=digest(q),
        precision=ComputePrecision("tcgen05.worker", "bf16", fmt, scale_contract="per_stage"),
        required_capabilities=REQUIRES,
        primitive_requirements=(rid + ".services",),
        evidence=(p["profile_id"], *hw.evidence),
    )
    return validate(plan), g


def graph(boundary, refs, g):
    if isinstance(refs, TensorRef):
        refs = (refs,)
    raw = g.nodes()
    nodes = []
    ops = {}
    remap = {}

    def state(action, ref):
        key = ref.tensor_id + "." + action
        ops[key] = (action, ref)
        nodes.append((key, 0.0, (len(nodes) - 1,) if nodes else ()))

    for ref in refs:
        if ref.version:
            state("read", ref)
    for i, (key, ns, parents) in enumerate(raw):
        deps = tuple(remap[j] for j in parents)
        if not parents and nodes:
            deps = (len(nodes) - 1,)
        # Eliminate cancellation noise in fully overlapped service tails (below a femtosecond).
        if 0 < ns < 1e-8:
            ns = 0.0
        nodes.append((key, ns, deps))
        if key.endswith(".kv_update"):
            for ref in refs:
                published = replace(ref, version=1)
                state("publish", published)
                state("commit", published)
                if boundary == "module" and (g.phase == "decode" or g.info.get("generalized")):
                    state("read", published)
        remap[i] = len(nodes) - 1
    return nodes, ops


def prepare_services(profile, device):
    if not profile or profile["schema"] != SCHEMA:
        raise MissingEvidence("requires attention worker profile")
    return PreparedWorker(profile, device)


def latency_us(q, profile, device, rates, capacity, uniform=None):
    g = lower(q, profile, device, compact=True, rates=rates, uniform=uniform)
    if allocations(q, g, size_only=True) > capacity:
        raise Unsupported("allocation exceeds capacity")
    # Worker stages are serial fork/joins with zero-duration KV transitions.
    # DecodePipeline.duration accounts for overlap within the critical split.
    return g.us


def estimate(q, p, plan, g, device, solver, trace, sensitivity, call="call"):
    if solver not in ("reference", "exact_fast"):
        raise Unsupported("unknown solver")
    hw = hardware(device, plan.required_capabilities)
    tensors, _ = allocations(q, g)
    if sum(t.storage_bytes for t in tensors) > device["memory_capacity_bytes"]:
        raise Unsupported("allocation exceeds capacity")
    nodes, ops = graph(plan.boundary, plan.initial_state, g)
    if solver == "reference" or trace == "full":
        result = reference(nodes, hw, plan, trace, call, "attention", ops)
        us = result["latency_us"]
        state = result["state_delta"]
        timeline = result.get("timeline")
        backend = "reference"
    else:
        backend, ends = fast(nodes)
        us = max(ends) / 1000
        replay = State(plan.initial_state)
        for key, (action, ref) in ops.items():
            replay.apply(EventSpec(key, action, state=ref))
        state = replay.report()
        timeline = None
    if not isclose(us, g.us, abs_tol=1e-9):
        raise ValueError("worker event drift")
    cf = {}
    if sensitivity:
        for resource in ("tensor", "l2", "hbm", "scalar", "clock", "copy", "sfu"):
            altered = lower(q, p, device, resource).us
            cf[resource] = {"latency_us": altered, "speedup": us / altered}
    services = {}
    traffic = {}
    for stage in g.stages:
        key = stage["kind"]
        services[key] = services.get(key, 0) + stage["us"]
        for k, v in stage.items():
            if k == "bytes" or k.endswith("_bytes"):
                traffic[k] = traffic.get(k, 0) + v
    params = parameters(q, p, device, g)
    return {
        "status": "estimated",
        "release": "diagnostic",
        "model_kind": "native_partial",
        "device_id": hw.device_id,
        "latency_us": us,
        "makespan_us": us,
        "boundary": q.boundary,
        "plan_hash": plan.plan_hash,
        "profile_hash": p["profile_id"],
        "workload_hash": plan.workload_hash,
        "run_hash": digest([plan.plan_hash, device, solver, trace, sensitivity, call]),
        "work": asdict(accounting(g, tensors)),
        "traffic": traffic,
        "solver_info": {"requested": solver, "backend": backend, "scope": "isolated_worker"},
        "service_us": services,
        "geometry": g.info,
        "recipe_selection": g.selection,
        "stages": g.stages,
        "resources": g.ratio,
        "event_count": len(nodes),
        "state_delta": state,
        "timeline": timeline,
        "parameters": params,
        "parameter_count": len(params),
        "counterfactuals": cf or None,
        "evidence": list(plan.evidence),
        "assumptions": [
            "single rank, local heads after sharding, no collectives",
            "explicit cache assumption per isolated call",
            "stage bytes are modeled payloads, not hardware counters",
        ],
        "validation_scope": "writer_diagnostic" if q.boundary == "kv_update" else "worker_diagnostic",
    }


def run(calls, device, path, p, deps, trace, sensitivity, solver):
    if len(calls) != 1 or deps:
        raise Unsupported("isolated worker only")
    c = calls[0]
    name(c.id)
    if c.arrival_ns or c.plan.provider.policy != "native.attention.worker":
        raise Unsupported("unscheduled worker only")
    q = ProblemSpec(**c.plan.provider.parameters["problem"])
    plan, g = build(q, device, p)
    if c.plan.plan_hash != plan.plan_hash:
        raise ValueError("modified worker plan")
    return estimate(q, p, plan, g, source_spec(), solver, trace, sensitivity, c.id)


def transfer(q, path, d, notes, solver, sensitivity):
    p = inspect(path)
    plan, src = build(q, load_device(), p)
    target = d["device_id"] != "b200"
    g = lower(q, p, d) if target else src
    result = estimate(q, p, plan, g, d, solver, "summary", sensitivity)
    us = result["latency_us"]
    base = src.us if target else us
    scenarios = {"center": us}
    if target:
        scenarios.update({key: lower(q, p, d, factor=v).us for key, v in (("low", 0.8), ("high", 1.2))})
        result["assumptions"] += ["B200 fusion retained, target dispatch conditional", *notes[1:]]
    result.update(
        model_kind="transfer",
        transfer_kind="scenario_only" if target else "source_replay",
        source_profile_id=p["profile_id"],
        device=d,
        scenario_us=scenarios,
        source_us=base,
        speedup_vs_b200=base / us,
    )
    return result


def parameters(q, p, d, g):
    """Count unique calibration leaves affecting a stage at +0.01%, including projections."""
    from copy import deepcopy

    keys = (
        ["memory", "ready", "pipeline", "paged", "tail"]
        if q.workload["family"] == "dense"
        else ["projection", "module", "absorbed", "memory", "expanded"]
        if q.boundary == "module"
        else ["absorbed", "memory"]
        if g.phase == "decode"
        else ["expanded", "projection", "memory"]
    )
    if g.info.get("generalized"):
        keys = ["projection", "module", "expanded", "tile_setup"]
    if "paged" in keys:
        keys.remove("paged")
    mutable = {k: deepcopy(p[k]) for k in keys}
    mutable["tile_rates"] = deepcopy(p["tile_rates"])
    if "projection" not in mutable:
        mutable["projection"] = deepcopy(p["projection"])
    if q.workload["family"] == "dense":
        mutable["paged"] = {g.info["kv_dtype"]: deepcopy(p["paged"][g.info["kv_dtype"]])}
    profile = p | mutable

    def leaves(obj, prefix):
        for k, x in obj.items() if isinstance(obj, dict) else enumerate(obj):
            if k == "dispatch":
                continue
            key = prefix + [str(k)]
            if isinstance(x, (dict, list)):
                yield from leaves(x, key)
            elif type(x) in (float, int) and x:
                yield obj, k, ".".join(key)

    base = [s["us"] for s in g.stages]
    active = []
    for obj, k, path in leaves(mutable, []):
        value = obj[k]
        obj[k] = value * 1.0001
        stages = lower(q, profile, d).stages
        obj[k] = value
        if any(
            (not isclose(a, s["us"], rel_tol=1e-12, abs_tol=1e-10) if g.decode_pipeline else a != s["us"])
            for a, s in zip(base, stages, strict=True)
        ):
            active.append(path)
    return sorted(active)
