"""Operator registry. Only the dispatcher knows the family-to-geometry mapping."""

from copy import deepcopy
from dataclasses import asdict

from .core.codec import digest
from .core.plan import ExecutionPlan, ProblemSpec
from .core.validate import validate
from .hardware import load_device
from .operators import attention, gemm, moe
from .operators.common import Unsupported

RECIPES = {
    "gemm": ("gemm.sm100.fixed_bf16", "fixed", gemm.geometry),
    "attention": ("attention.sm100.dense_fixed_bf16", "core", attention.geometry),
    "moe": ("moe.sm100.grouped_fixed_bf16", moe.LOCAL, moe.geometry),
}


def problem(spec):
    if isinstance(spec, ProblemSpec):
        p = spec
    else:
        data = dict(spec)
        if data["kind"] in RECIPES:
            data.setdefault("boundary", RECIPES[data["kind"]][1])
        p = ProblemSpec(**data)
    if not isinstance(p.workload, dict):
        raise TypeError("workload must be an object")
    return p


def lower(spec, *, device="b200", recipe=None, mode="native", profile=None):
    hw = load_device(device)
    p = problem(spec)
    if mode not in ("native", "native_partial"):
        raise Unsupported("unsupported execution mode")
    if p.kind not in RECIPES:
        raise Unsupported("unregistered operator")
    from .operators import production
    from .operators.gemm import runtime as linear
    from .operators.moe import runtime as native_moe

    if p.kind == "gemm" and p.precision in linear.KINDS:
        from .hardware.native import inspect

        return linear.lower(p, hw, inspect(profile) if profile else None, recipe, mode)
    if p.kind == "moe" and p.precision in native_moe.DTYPES:
        from .hardware.native import inspect

        return native_moe.build(p, hw, profile, inspect(profile) if profile else None, recipe, mode)[0]
    from .operators.attention import family_runtime as native_families
    from .operators.attention import runtime as native_attention

    if native_families.matches(p):
        from .hardware.native import inspect

        return native_families.build(p, hw, inspect(profile) if profile else None, recipe, mode)[0]
    if native_attention.matches(p):
        from .hardware.native import inspect

        config = inspect(profile) if profile else None
        return native_attention.build(p, hw, config, recipe, mode)[0]
    partial = production.matches(p)
    rid, _, builder = RECIPES[p.kind]
    if partial:
        rid = production.RECIPES[p.kind]
    if mode == "native_partial" and not partial:
        raise Unsupported("requires production recipe")
    if (
        mode not in ("native", "native_partial")
        or recipe not in (rid, None)
        or p.precision != "bf16"
        or p.device_scope != "device0"
    ):
        raise Unsupported("unsupported recipe or scope")
    if hw.device_id != "b200" or hw.architecture_id != "sm100" or "sm100.fixed" not in hw.capabilities:
        raise Unsupported("unverified placement")
    work, program, tensors, precision = (
        production.geometry(p, hw.sm_count)
        if partial
        else builder(deepcopy(p.workload), p.boundary, hw.sm_count)
    )
    plan = ExecutionPlan(
        rid,
        p.boundary,
        accounting=work,
        provider=program,
        tensors=tensors,
        workload_hash=digest(asdict(p)),
        precision=precision,
        required_capabilities=("sm100.fixed",),
        primitive_requirements=(rid + ".physical_events",),
        evidence=("geometry_only", *hw.evidence),
    )
    if profile is not None:
        if mode not in ("native", "native_partial"):
            raise Unsupported("only native accepts a profile")
        from .native import bind

        return bind(plan, p, hw, profile)
    return validate(plan)
