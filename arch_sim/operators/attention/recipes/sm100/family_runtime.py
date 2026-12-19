"""Single-rank, explicit-state DeepSeek and Delta attention programs."""

from copy import deepcopy
from dataclasses import asdict
from math import isclose

from arch_sim.core.codec import digest
from arch_sim.core.errors import MissingEvidence
from arch_sim.core.plan import ComputePrecision, EventSpec, ExecutionPlan, ProblemSpec, TaskProviderSpec
from arch_sim.core.validate import name, validate
from arch_sim.engine.reference import State
from arch_sim.hardware import load_device
from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import hardware, source_spec, verify_source
from arch_sim.isolated import fast, reference
from arch_sim.operators.attention.family_state import bind
from arch_sim.operators.attention.family_work import accounting, traffic
from arch_sim.operators.attention.recipes.sm100.families.compile import FAMILIES, SCHEMA
from arch_sim.operators.common import Unsupported

from .critical import compile_work
from .families.compile import resident_components

POLICY = "native.attention.family"


REQUIRES = ("tma", "tmem", "tcgen05")


def matches(q):
    return q.kind == "attention" and isinstance(q.workload, dict) and q.workload.get("family") in FAMILIES


def inputs(q):
    return {k: v for k, v in q.workload.items() if k not in ("state_versions", "strategy", "kernel")}


def prepare(q, p, d, *, source=None, prepared=None):
    w = inputs(q)
    b = q.boundary
    if not matches(q) or q.device_scope != "device0" or q.precision != "bf16":
        raise Unsupported("requires BF16 attention inputs")
    if not p or p.get("schema") != SCHEMA:
        raise MissingEvidence("requires frozen family profile")
    if w["family"] == "deepseek_v41" and "v41_mxfp8_nvfp4" in d.get("unverified_protocols", ()):
        raise Unsupported("unverified MXFP8 and NVFP4 cache support")
    if not isinstance(w.get("requests"), list) or any(not isinstance(r, dict) for r in w["requests"]):
        raise ValueError("expected requests")
    strategy = q.workload.get("strategy", "auto")
    if strategy not in ("auto", "explicit", "strict") or ("kernel" in q.workload) != (
        strategy == "explicit"
    ):
        raise Unsupported("expected auto, strict or explicit with matching kernel")
    if strategy == "explicit":
        prepared = None
    try:
        r, raw = compile_work(w, b, p, source or source_spec(), d, prepared=prepared)
    except (IndexError, AttributeError, StopIteration) as e:
        raise ValueError("invalid request geometry") from e
    if strategy == "explicit" and q.workload["kernel"] != r["recipe_selection"]["target_recipe"]:
        raise Unsupported("kernel does not match family recipe")
    tensors, initial, nodes, ops, epochs, storage = bind(w, b, r, raw, compact=prepared is not None)
    if "state_versions" in q.workload:
        snapshots = q.workload["state_versions"]
        required = {item["id"]: {} for item in w["requests"]}
        for ref in initial:
            index, key = ref.tensor_id.split(".", 1)
            required[w["requests"][int(index[1:])]["id"]][key] = ref.version
        if not isinstance(snapshots, dict) or set(snapshots) != set(required):
            raise ValueError("state snapshots must cover each request")
        for rid, expected in required.items():
            actual = snapshots[rid]
            if not isinstance(actual, dict) or any(
                type(actual.get(k)) is not int or actual[k] != v for k, v in expected.items()
            ):
                raise ValueError("missing or stale state version for " + rid)
    if prepared is not None and storage > source["memory_capacity_bytes"]:
        raise Unsupported("state and weights exceed source capacity")
    storage += r["recipe_selection"].get("workspace_bytes", 0)
    r["recipe_selection"]["storage_bytes"] = storage
    if storage > d["memory_capacity_bytes"]:
        raise Unsupported("state and weights exceed capacity")
    return r, raw, tensors, initial, nodes, ops, epochs


def prepare_services(profile, source, device):
    return {
        key: resident_components(profile, key, source, device)
        for key in FAMILIES
        if key != "deepseek_v41" or "v41_mxfp8_nvfp4" not in device.get("unverified_protocols", ())
    }


def latency_us(q, profile, source, device, prepared):
    _, _, _, initial, nodes, ops, _ = prepare(
        q, profile, device, source=source, prepared=prepared.get(q.workload["family"])
    )
    if ops:
        replay = State(initial)
        for action, ref in ops.values():
            replay.transition(action, ref, record=False)
    return max(fast(nodes)[1]) / 1000


def build(q, hw, p, recipe=None, mode="native"):
    verify_source(hw, REQUIRES)
    if mode not in ("native", "native_partial"):
        raise Unsupported("requires native B200 profile")
    compiled = prepare(q, p, source_spec())
    r, raw, ts, initial, _, ops, _ = compiled
    family = q.workload["family"]
    rid = f"attention.sm100.{family}.{r['phase']}.{q.boundary}"
    if recipe not in (None, rid):
        raise Unsupported("wrong recipe")
    work = accounting(q.workload, q.boundary, r, ts, ops)
    work.counts["stages"] = len(raw)
    args = {"problem": asdict(q), "profile_id": p["profile_id"], "events": digest(raw)}
    fmt = {"deepseek_v41": "mxfp8", "deepseek_v4": "e4m3"}.get(family, "bf16")
    plan = ExecutionPlan(
        rid,
        q.boundary,
        tensors=ts,
        initial_state=initial,
        accounting=work,
        provider=TaskProviderSpec(POLICY, args),
        workload_hash=digest(q),
        precision=ComputePrecision("sm100." + family, "bf16", fmt, scale_contract="per_stage"),
        required_capabilities=REQUIRES,
        primitive_requirements=(rid + ".services",),
        evidence=(p["profile_id"], *hw.evidence),
    )
    return validate(plan), compiled


def coefficients(p, w, b):
    """Independent calibrated leaves only. Exclude geometry, target specs and archived metadata."""
    family = w["family"]
    group = {"deepseek_v4": "v4", "deepseek_v41": "v41"}.get(family, "delta")

    def walk(a, path):
        for k, v in a.items() if isinstance(a, dict) else enumerate(a):
            if k in (
                "id",
                "provenance",
                "evidence",
                "sources",
                "worker_observations",
                "schedule",
                "layouts",
                "layout",
                "inventory",
                "index_layout",
                "shared",
                "selection",
                "nonzero",
                "wk_gemm",
            ):
                continue
            key = f"{path}.{k}"
            if type(v) is float and v:
                yield a, k, key
            elif isinstance(v, (dict, list)):
                yield from walk(v, key)

    if group in ("v4", "v41"):
        yield from walk(p["tile_rates"], "tile_rates")
    if b == "module" and group in p.get("batch", {}):
        yield from walk(p["batch"][group], group + ".batch")
        if group in p.get("critical", {}):
            yield from walk(p["critical"][group], group + ".critical")
    if group == "v41" and b == "module":
        yield from walk(p[group]["v41_resources"]["parameters"], "v41.module")
        return
    yield from walk(p["hardware"], "hardware")
    if b == "module":
        yield from walk(p["projection"]["parameters"], "projection")
    for key, obj in p[group].items():
        if (
            group == "v41"
            and key
            != {
                "core": "v41_decode_resource",
                "compressor": "v41_compressor_resource",
                "indexer": "v41_indexer_resource",
                "swa_replay": "v41_replay_resource",
            }[b]
        ):
            continue
        yield from walk(obj, group + "." + key)


def active(q, p, d, raw):
    profile = deepcopy(p)
    src = source_spec()
    paths = []
    for obj, k, key in coefficients(profile, q.workload, q.boundary):
        value = obj[k]
        obj[k] = value * 1.0001
        _, changed = compile_work(inputs(q), q.boundary, profile, src, d)
        obj[k] = value
        if any(a[1] != b[1] for a, b in zip(raw, changed, strict=True)):
            paths.append(key)
    return sorted(paths)


def scale(d, ratio, axis="all"):
    scaled = dict(d)
    for key, kind in (
        ("bf16_tensor_flops_s", "tensor"),
        ("hbm_bandwidth_Bps", "hbm"),
        ("scalar_flops_s", "scalar_l2"),
    ):
        if axis in ("all", kind):
            scaled[key] *= ratio
    if axis in ("tensor", "all"):
        scaled["tensor_factor"] = ratio
    return scaled


def canonical(state):
    # Independent publications at the same timestamp may complete in any order.
    state["decisions"].sort(key=lambda d: (d["ref"]["tensor_id"], d["ref"]["version"]))
    return state


def estimate(q, p, plan, compiled, d, solver, trace, sensitivity, call="call"):
    if solver not in ("exact_fast", "reference"):
        raise Unsupported("unknown solver")
    hw = hardware(d, plan.required_capabilities)
    r, raw, _, _, nodes, ops, epochs = compiled
    timeline = None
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
    if not isclose(us, r["latency_us"], abs_tol=1e-8):
        raise ValueError("event accounting drift")
    if r["phase"] == "speculative":
        # Slot writes live in the private checkpoint buffer, never in the canonical store.
        state["checkpoint_slots"] = [t for t in state["visible"] if ".draft" in t["tensor_id"]]
        state["visible"] = [t for t in state["visible"] if ".draft" not in t["tensor_id"]]
    if "batch_resources" in r:
        # The digest covers the worker sources and its batch service overrides.
        r = dict(r, profile_id=p["profile_id"])
    params = active(q, p, d, raw)
    cf = {}
    if sensitivity:
        for axis in ("tensor", "hbm", "scalar_l2"):
            t = compile_work(inputs(q), q.boundary, p, source_spec(), scale(d, 1.2, axis))[0]["latency_us"]
            cf[axis] = {"latency_us": t, "speedup": us / t if t else 1.0}
    service = r.get("service_us", {k: t / 1000 for k, t, _ in raw})
    details = {
        k: v
        for k, v in r.items()
        if k
        not in (
            "trace",
            "parameters",
            "calibrated_parameters",
            "new_calibrated_parameters",
            "active_parameters",
            "target_spec",
            "source_latency_us",
        )
    }
    return dict(
        details,
        status="estimated",
        release="diagnostic",
        model_kind="native_partial",
        device_id=d["device_id"],
        latency_us=us,
        makespan_us=us,
        boundary=q.boundary,
        plan_hash=plan.plan_hash,
        profile_hash=p["profile_id"],
        workload_hash=plan.workload_hash,
        run_hash=digest([plan.plan_hash, d, solver, trace, sensitivity, call]),
        work=asdict(plan.accounting),
        traffic=traffic(r, plan.accounting),
        solver_info={"requested": solver, "backend": backend, "scope": "isolated_attention"},
        service_us=service,
        event_count=len(nodes),
        state_delta=canonical(state),
        versions=epochs,
        timeline=timeline,
        parameters=params,
        parameter_count=len(params),
        counterfactuals=cf or None,
        evidence=list(plan.evidence),
        assumptions=[
            "single-rank graph with local heads, no collectives",
            "read-only snapshots per invocation",
            "explicit checkpoint acceptance",
            "auxiliary stages may overlap",
        ],
        validation_scope="critical_diagnostic"
        if "critical_resources" in r
        else "batch_experiment"
        if "batch_resources" in r
        else "primitive_only"
        if r.get("query_tokens") in (6, 7) and r["phase"] == "speculative"
        else "family_diagnostic",
    )


def run(calls, device, path, p, deps, trace, sensitivity, solver):
    if len(calls) != 1 or deps:
        raise Unsupported("isolated family only")
    c = calls[0]
    name(c.id)
    if c.arrival_ns or c.plan.provider.policy != POLICY:
        raise Unsupported("unscheduled family only")
    q = ProblemSpec(**c.plan.provider.parameters["problem"])
    plan, compiled = build(q, device, p)
    if c.plan.plan_hash != plan.plan_hash:
        raise ValueError("modified family plan")
    return estimate(q, p, plan, compiled, source_spec(), solver, trace, sensitivity, c.id)


def transfer(q, path, d, notes, solver, sensitivity):
    p = inspect(path)
    plan, base = build(q, load_device(), p)
    other = d["device_id"] != "b200"
    compiled = prepare(q, p, d) if other else base
    result = estimate(q, p, plan, compiled, d, solver, "summary", sensitivity)
    us = result["latency_us"]
    src = base[0]["latency_us"]
    selection = result["recipe_selection"]
    selection["source_recipe"] = base[0]["recipe_selection"]["target_recipe"]
    if selection["target_recipe"] != selection["source_recipe"]:
        selection["reason"] = "prefill backend or value partition changed with target SM budget"
    scenarios = {"center": us}
    if other:
        for key, rate in (("low", 0.8), ("high", 1.2)):
            scenarios[key] = compile_work(inputs(q), q.boundary, p, source_spec(), scale(d, rate))[0][
                "latency_us"
            ]
        result["assumptions"] += [
            "B200 family, target resource admission and scheduling",
            "target rates and capacity, fixed state layout",
            *notes[1:],
        ]
        if q.boundary not in ("module", "core") and "tile_pipelines" not in result:
            result["assumptions"].append(
                "standalone stage service coefficients retained, only mapped geometry and memory rates vary"
            )
        result["rate_sensitive"] = any(not isclose(t, us) for t in scenarios.values())
    result.update(
        model_kind="transfer",
        transfer_kind="scenario_only" if other else "source_replay",
        source_profile_id=p["profile_id"],
        device=d,
        scenario_us=scenarios,
        source_us=src,
        speedup_vs_b200=src / us if us else None,
    )
    return result
