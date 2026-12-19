"""Operator registry. Only the dispatcher knows the family-to-geometry mapping."""

from copy import deepcopy
from dataclasses import asdict

from .core.codec import digest
from .core.errors import Unsupported
from .core.plan import ExecutionPlan, ProblemSpec
from .core.validate import validate
from .hardware import load_device
from .hardware.registry import DEFAULT_DEVICE, verify_source
from .operators import moe
from .operators.recipes import recipes

BOUNDARIES = {
    "gemm": "fixed",
    "attention": "core",
    "moe": moe.LOCAL,
    "normalization": "kernel",
    "elementwise": "kernel",
    "embedding": "kernel",
}


def problem(spec):
    if isinstance(spec, ProblemSpec):
        p = spec
    else:
        data = dict(spec)
        if data["kind"] in BOUNDARIES:
            data.setdefault("boundary", BOUNDARIES[data["kind"]])
        p = ProblemSpec(**data)
    if not isinstance(p.workload, dict):
        raise TypeError("workload must be an object")
    if p.kind == "moe" and p.boundary.startswith("prepared_") and p.workload.get("tp", 1) != 1:
        from dataclasses import replace

        from .operators.moe.partition import LocalMoEWorkload

        w = p.workload.copy()
        local = LocalMoEWorkload.shard(
            w["num_experts"], w["hidden_size"], w["inter_size"], p.precision, w.pop("tp"), w.get("ep", 1), 0
        )
        w["hidden_size"], w["inter_size"] = local.physical()
        p = replace(p, workload=w)
    return p


def lower(spec, *, device=DEFAULT_DEVICE, recipe=None, mode="native", profile=None):
    hw = load_device(device)
    p = problem(spec)
    if mode not in ("native", "native_partial"):
        raise Unsupported("unsupported execution mode")
    if p.kind not in BOUNDARIES:
        raise Unsupported("unregistered operator")
    catalog = recipes(hw)
    stage = catalog.stage_recipe(p)
    if stage is not None:
        from .hardware.profile import inspect

        config = inspect(profile) if profile else None
        if p.kind == "gemm" or stage is catalog.vector:
            return stage.lower(p, hw, config, recipe, mode)
        return stage.build(p, hw, config, recipe, mode)[0]
    from .native import BoundProfile

    production = catalog.production
    partial = production.matches(p)
    rid, builder = catalog.FIXED[p.kind]
    if partial:
        rid = production.RECIPES[p.kind]
        builder = production
    if mode == "native_partial" and not partial:
        raise Unsupported("requires production recipe")
    if recipe not in (rid, None) or p.precision != "bf16" or p.device_scope != "device0":
        raise Unsupported("unsupported recipe or scope")
    verify_source(hw, builder.REQUIRES)
    work, program, tensors, precision = (
        production.geometry(p, hw.sm_count)
        if partial
        else builder.geometry(deepcopy(p.workload), p.boundary, hw.sm_count)
    )
    plan = ExecutionPlan(
        rid,
        p.boundary,
        accounting=work,
        provider=program,
        tensors=tensors,
        workload_hash="" if isinstance(profile, BoundProfile) else digest(asdict(p)),
        precision=precision,
        required_capabilities=builder.REQUIRES,
        primitive_requirements=(rid + ".physical_events",),
        evidence=("geometry_only", *hw.evidence),
    )
    if profile is not None:
        from .native import bind

        return bind(plan, p, hw, profile)
    return validate(plan)
