"""Bind isolated low-precision cohorts to the public IR and reference engine."""

import os
from dataclasses import asdict, replace
from math import isfinite, prod

from arch_sim.core.codec import digest
from arch_sim.core.errors import MissingEvidence
from arch_sim.core.plan import (
    ComputePrecision,
    EventRef,
    EventSpec,
    ExecutionPlan,
    ProblemSpec,
    ResourceDemand,
    ResourceRef,
    TaskProviderSpec,
    TensorDesc,
    TensorRef,
    TileProgram,
    WorkAmount,
    WorkgroupSpec,
)
from arch_sim.core.quantization import linear_quantization
from arch_sim.core.validate import integer, name, validate
from arch_sim.engine.binding import Invocation
from arch_sim.engine.reference import Engine
from arch_sim.hardware import Domain, load_device
from arch_sim.hardware.calibration import auxiliary_bandwidth
from arch_sim.hardware.registry import resource_model, source_spec, verify_source
from arch_sim.memory.cache import RegionCache
from arch_sim.operators.common import Unsupported, check_fields, divup

from .low import KINDS, SCHEMA, align, elapsed, geometry, matrix_layout, schedule, supply

REQUIRES = ("tma", "tmem", "tcgen05")


def profile_check(p, dt):
    if not p or p["schema"] != SCHEMA or p["precision"] != dt or p["protocol"] != "six_weight_graph":
        raise MissingEvidence("requires matching B200 six-weight " + dt + " profile")
    if p.get("sms") != source_spec()["num_sms"] or source_spec()["device_id"] not in p["rates"]:
        raise MissingEvidence("missing supply specification")
    if any(
        type(x) not in (float, int) or not isfinite(x) or x <= 0
        for x in [p["hbm"], p["l2_bw"], *p["rates"].values()]
    ):
        raise MissingEvidence("invalid low precision rate")


def tensors(dt, g):
    m, n, k, pn, pk = (g[x] for x in ("m", "n", "k", "pn", "pk"))
    result = []

    def add(key, logical, enc, storage=None, scales=(), layout="contiguous"):
        ref = TensorRef(key, key)
        physical = storage or logical
        width = {"bf16": 2, "fp32": 4}.get(enc, 1)
        result.append(
            TensorDesc(ref, logical, physical, prod(physical) * width, enc, layout, scale_refs=scales)
        )
        return ref

    add("x", (m, k), "bf16")
    if dt == "nvfp4":
        enc, contract = "e2m1x2", "e4m3_1x16_swizzled_global_fp32"
        sa = add("sa", (m, k // 16), "e4m3", (align(m, 128), align(pk, 64) // 16), layout="swizzle128x4")
        sw = add(
            "sw", (6, n, k // 16), "e4m3", (6, align(pn, 128), align(pk, 64) // 16), layout="swizzle128x4"
        )
        ra = (sa, add("global_a", (1,), "fp32"))
        rw = (sw, add("global_w", (6,), "fp32"))
    else:
        enc = "e4m3"
        if dt == "fp8":
            contract = "token_tensor_fp32"
            sa = add("sa", (m,), "fp32")
            sw = add("sw", (6,), "fp32")
        else:
            a = (m, divup(k, 128))
            w = (6, divup(n, 128), a[-1])
            contract = "group_1x128_128x128_fp32"
            sa = add("sa_fp32", a, "fp32")
            if g["family"] == "deep":
                contract = "group_1x128_128x128_ue8m0"
                sa = add("sa", a, "ue8m0", (align(m, 4), align(a[-1], 4)), layout="mn_major_int32")
                sw = add("sw", w, "ue8m0", (6, n, align(a[-1], 4)), layout="expanded_mn_major_int32")
            else:
                sw = add("sw", w, "fp32")
        ra, rw = (sa,), (sw,)
    div = 2 if dt == "nvfp4" else 1
    if pk != k:
        add("unpad_a", (m, k), enc, (m, k // div), ra)
    add("a", (m, k), enc, (m, pk // div), ra)
    add("w", (6, n, k), enc, (6, pn, pk // div), rw, "TN")
    if pn != n and m > 1:
        add("scratch_y", (m, pn), "bf16")
    add("y", (m, n), "bf16", (m, pn if m == 1 else n))
    return tuple(result), ComputePrecision(
        "tcgen05." + dt if g["family"] != "triton" else "triton.scaled_mm",
        enc,
        enc,
        scale_contract=contract,
    )


def _shape(p, recipe=None, mode="native"):
    dt = p.precision
    rid = "gemm.sm100.library." + dt
    if (
        p.kind != "gemm"
        or p.boundary != "library"
        or dt not in KINDS
        or p.device_scope != "device0"
        or mode not in ("native", "native_partial")
        or recipe not in (None, rid)
    ):
        raise Unsupported("requires isolated B200 low precision library recipe")
    q = p.workload
    check_fields(q, "m n k layout bias cache dtype")
    if (
        q.get("layout", "TN") != "TN"
        or q.get("bias", False) is not False
        or q.get("cache", "six_weight_graph") != "six_weight_graph"
        or q.get("dtype", dt) != dt
    ):
        raise Unsupported("requires TN, no bias, matching precision and six_weight_graph")
    m, n, k = (integer(q[x]) for x in "mnk")
    if max(m, n, k) >= 2**31:
        raise Unsupported("dimension exceeds signed int32")
    return m, n, k


def latency_us(q, profile, rates, capacity):
    shape = _shape(q)
    g = geometry(q.precision, *shape)
    ts, _ = tensors(q.precision, g)
    if sum(t.storage_bytes for t in ts) > capacity:
        raise Unsupported("weights and scratch exceed capacity")
    _, stages = schedule(profile, shape, rates, prepared=g, detail=False)
    _validate_services(stages)
    return _barriers(stages)[1] / 1000


def lower(p, hw, profile, recipe=None, mode="native"):
    verify_source(hw, REQUIRES)
    m, n, k = _shape(p, recipe, mode)
    dt = p.precision
    rid = "gemm.sm100.library." + dt
    g = geometry(dt, m, n, k)
    profile_check(profile, dt)
    ts, precision = tensors(dt, g)
    storage = {t.ref.tensor_id: t.storage_bytes for t in ts}
    if sum(storage.values()) > source_spec()["memory_capacity_bytes"]:
        raise Unsupported("six weights exceed source capacity")
    # Issued work estimates full output tiles, with the physical K extent.
    quant = linear_quantization(dt, g)
    counts = quant.counts()
    counts.update(
        padded_flops=2 * m * g["pn"] * g["pk"],
        weights=6,
        input_pad_bytes=storage["a"] + storage["unpad_a"] if "unpad_a" in storage else 0,
        output_copy_bytes=storage["y"] + storage.get("scratch_y", 0) if "scratch_y" in storage else 0,
    )
    tm, tn, _, _, _ = matrix_layout(dt, g, hw.sm_count)
    issued = 2 * tm * tn * g["pk"] * divup(m, tm) * divup(g["pn"], tn)
    work = WorkAmount(2 * m * n * k, issued, counts, storage)
    provider = TaskProviderSpec(
        "native.low", {"profile_id": profile["profile_id"], "problem": asdict(p), "geometry": g}
    )
    return validate(
        ExecutionPlan(
            rid,
            p.boundary,
            accounting=work,
            tensors=ts,
            provider=provider,
            workload_hash=digest(p),
            precision=precision,
            required_capabilities=REQUIRES,
            primitive_requirements=(dt + ".cohort",),
            evidence=(profile["profile_id"], *hw.evidence),
        )
    )


def graph(plan, stages, hw, trace, call):
    events = []
    domains = {}
    previous = ()
    for stage, lanes in stages.items():
        current = []
        for lane, time in lanes.items():
            if not time:
                continue
            key = stage + "." + lane
            service = ResourceDemand(ResourceRef(key), key, 1, "event")
            events.append(EventSpec(key, "service", previous, service=service))
            domains["device." + key] = Domain(key, "event", "fixed_slots", duration_ns=time * 1000)
            current.append(EventRef(key))
        if current:
            previous = tuple(current)
    group = WorkgroupSpec("linear", TileProgram(tuple(events)), kind="measured_cohort")
    static = replace(plan, provider=TaskProviderSpec(), workgroups=(group,), primitive_requirements=())
    device = replace(hw, domains=domains)
    return Engine(
        [Invocation(call, static)],
        device,
        (),
        (),
        trace,
        RegionCache(hw.l2_bytes, resource_model(hw).sector_bytes),
    ).run()


def _validate_services(stages):
    if any(not isfinite(t) or t < 0 for stage in stages.values() for t in stage.values()):
        raise ValueError("invalid cohort service")


def _barriers(stages):
    rows = [[v * 1000 for v in row.values()] for row in stages.values()]
    backend = "python"
    if os.getenv("ARCHSIM_DISABLE_NATIVE") != "1":
        try:
            from arch_sim.fast._native import isolated
        except (ImportError, OSError):
            pass
        else:
            backend = "cpp"
            ns = isolated(rows)
    if backend == "python":
        ns = 0.0
        for row in rows:
            ns += max(row)
    return backend, ns


def solve(stages, plan, hw, solver, trace, call):
    if solver not in ("reference", "exact_fast"):
        raise Unsupported("unknown solver")
    _validate_services(stages)
    if trace == "full" or solver == "reference":
        result = graph(plan, stages, hw, trace, call)
        backend = "reference"
    else:
        backend, ns = _barriers(stages)
        result = {
            "status": "estimated",
            "latency_us": ns / 1000,
            "makespan_us": ns / 1000,
            "timeline": None,
            "event_count": sum(t > 0 for stage in stages.values() for t in stage.values()),
            "state_delta": {"decisions": [], "visible": [], "pending": []},
            "resources": {
                "capacity": {},
                "service": {
                    "device." + stage + "." + lane: {
                        "unit": "event",
                        "submitted": 1,
                        "served": 1,
                        "busy_ns": t * 1000,
                        "capacity_work": 1.0,
                        "queue_wait_ns": 0,
                        "peak_requests": 1,
                    }
                    for stage, lanes in stages.items()
                    for lane, t in lanes.items()
                    if t
                },
            },
            "invocations": {
                call: {
                    "arrival_ns": 0,
                    "start_ns": 0,
                    "finish_ns": ns,
                    "latency_us": ns / 1000,
                    "work": asdict(plan.accounting),
                }
            },
        }
    result["solver_info"] = {"requested": solver, "backend": backend, "scope": "isolated_barriers"}
    return result


def estimate(plan, p, device, solver, trace, sensitivity, call="call"):
    from arch_sim.hardware.registry import hardware

    hw = hardware(device, plan.required_capabilities)
    if sum(plan.accounting.tensor_bytes.values()) > device["memory_capacity_bytes"]:
        raise Unsupported("weights and scratch exceed target capacity")
    shape = tuple(plan.provider.parameters["geometry"][x] for x in "mnk")
    rates = supply(p, device)
    g, stages = schedule(p, shape, rates)
    result = solve(stages, plan, hw, solver, trace, call)
    t = result["latency_us"]
    cf = {}
    if sensitivity:
        for key in ("tensor", "hbm", "copy", "l2_rate", "l2", "scalar", "sm"):
            r = dict(rates)
            r[key] *= 1.2
            if key == "tensor":
                r["peak"] *= 1.2
            if key == "scalar":
                r["quant_clock"] *= 1.2
            if key == "sm":
                r[key] = round(r[key])
                for k in ("peak", "copy", "tensor", "scalar"):
                    r[k] *= r[key] / rates[key]
            us = elapsed(schedule(p, shape, r)[1])
            cf[{"l2": "l2_capacity", "l2_rate": "l2"}.get(key, key)] = {"latency_us": us, "speedup": t / us}
    traffic = {
        "scale_delivery_bytes": g["scale_delivery_bytes"],
        "l2_bytes": g["l2_bytes"],
        "core_operand_bytes": g["core_bytes"],
        "estimated_dram_bytes": g["core_bytes"] * g["miss_fraction"],
        "miss_fraction": g["miss_fraction"],
        "scale_bytes": g["activation_scale"] + g["weight_scale"],
    }
    result.update(
        device_id=hw.device_id,
        model_kind="native_partial",
        release="diagnostic",
        boundary=plan.boundary,
        workload_hash=plan.workload_hash,
        plan_hash=plan.plan_hash,
        profile_hash=p["profile_id"],
        run_hash=digest([plan.plan_hash, device, solver, trace, sensitivity, call]),
        work=asdict(replace(plan.accounting, issued_flops=g["issued_flops"])),
        selection=g["family"],
        geometry=g,
        parameter_count=g["parameters"],
        parameters=g["parameter_keys"],
        traffic=traffic,
        service_us={k: max(v.values()) for k, v in stages.items()},
        lanes_us=stages,
        bottleneck=max(stages["scaled_gemm"], key=stages["scaled_gemm"].get),
        opaque=["quantization internals", "intra-tile dependencies"],
        counterfactuals=cf or None,
        assumptions=[
            "six-weight CUDA Graph, BF16 input and output",
            "inferred dispatch, aggregate cache pressure, no shared scheduling",
        ],
        evidence=list(plan.evidence),
        coverage=["physical_storage", "composite_services", "device_roofs"],
    )
    return result


def run(calls, device, path, doc, deps, trace, sensitivity, solver):

    if len(calls) != 1 or deps:
        raise Unsupported("isolated linear only")
    c = calls[0]
    name(c.id)
    if c.arrival_ns or c.plan.provider.policy != "native.low":
        raise Unsupported("requires an unscheduled low precision plan")
    q = ProblemSpec(**c.plan.provider.parameters["problem"])
    if lower(q, device, doc).plan_hash != c.plan.plan_hash:
        raise ValueError("modified low precision plan")
    return estimate(
        c.plan,
        dict(doc, aux_hbm=auxiliary_bandwidth(path)),
        source_spec(),
        solver,
        trace,
        sensitivity,
        c.id,
    )


def transfer(q, path, device, notes, solver, sensitivity):
    from arch_sim.hardware.profile import inspect

    p = dict(inspect(path), aux_hbm=auxiliary_bandwidth(path))
    plan = lower(q, load_device(), p)
    r = estimate(plan, p, device, solver, "summary", sensitivity)
    source = source_spec()
    target = device["device_id"] != "b200"
    shape = tuple(q.workload[x] for x in "mnk")
    us = r["latency_us"]
    baseline = estimate(plan, p, source, solver, "summary", False)["latency_us"] if target else us
    times = {"center": us}
    if target:
        times.update(
            {
                k: elapsed(schedule(p, shape, supply(p, device, v))[1])
                for k, v in [("low", 0.8), ("high", 1.2)]
            }
        )
        r["assumptions"] += [
            "B200 backend assumed, tile ranking uses target SM count",
            *notes[1:],
        ]
    r.update(
        model_kind="transfer",
        transfer_kind="scenario_only" if target else "source_replay",
        source_profile_id=p["profile_id"],
        source_us=baseline,
        speedup_vs_b200=baseline / us,
        device=device,
        scenario_us=times,
        tensor_flops_s=supply(p, device)["peak"] * 1e6,
    )
    return r
