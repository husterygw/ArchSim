"""Materialize validated native providers and run resource interventions on fresh state."""

from dataclasses import asdict, replace
from pathlib import Path

from arch_sim.core.codec import digest
from arch_sim.core.errors import Unsupported
from arch_sim.core.plan import TaskProviderSpec
from arch_sim.core.validate import validate, validate_fields
from arch_sim.engine.reference import Engine
from arch_sim.hardware import load_device
from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import resource_model
from arch_sim.memory.cache import RegionCache
from arch_sim.resources.service import MissingEvidence

from .operators.recipes import recipes


class BoundProfile:
    """Private B200 dispatch snapshot for an in-process, single-use plan."""

    def __init__(self, path):
        from .transfer.mapping import source_profile

        self.doc = source_profile(path)
        self.routes = None
        if self.doc.get("catalog"):
            self.routes = recipes().inventory(path.with_name("routes.json"), self.doc["catalog"])


def bind(plan, p, hw, profile):
    resident = isinstance(profile, BoundProfile)
    doc = profile.doc if resident else inspect(profile)
    if not doc or "device" not in doc:
        raise MissingEvidence("native execution requires a fixed BF16 profile")
    if not resident and (hw != load_device() or digest(hw) != digest(doc["device"])):
        raise Unsupported("unverified device")
    from .hardware.profile import PRODUCTION

    partial = plan.provider.policy.startswith("production.")
    if not partial and doc["schema"] == PRODUCTION:
        raise Unsupported("production services require a production recipe")
    if partial:
        catalog = recipes(hw)

        if doc["schema"] != PRODUCTION:
            raise MissingEvidence("requires production services")
        if p.kind == "attention" and "physical" in doc.get("protocols", ()):
            plan = replace(
                plan,
                provider=replace(
                    plan.provider,
                    parameters={
                        **plan.provider.parameters,
                        "physical": True,
                    },
                ),
            )
        elif p.workload.get("cache_state") is not None:
            raise Unsupported("cache control requires physical sparse model")
        elif p.kind == "gemm" and "ring" in doc.get("protocols", ()):
            bank = (
                profile.routes
                if resident
                else catalog.inventory(Path(profile).with_name("routes.json"), doc["catalog"])
            )
            selection = catalog.select(p.workload, doc, profile, index=bank)
            if selection == "library":
                plan = catalog.bf16.bind(plan, p.workload, doc, bank)
            else:
                plan = replace(
                    plan,
                    provider=replace(
                        plan.provider, parameters=dict(plan.provider.parameters, selection=selection)
                    ),
                )
        else:
            catalog.workers.verify(p, doc, plan.provider.parameters)
    check = validate_fields if resident else validate
    return check(
        replace(
            plan,
            provider=TaskProviderSpec(
                "native." + plan.provider.policy,
                {
                    "problem": vars(p) if resident else asdict(p),
                    "geometry": plan.provider.parameters,
                    "profile_id": doc["profile_id"],
                },
            ),
            evidence=(doc["profile_id"], *hw.evidence),
            primitive_requirements=(
                "tensor",
                "copy",
                "l2",
                "hbm",
                "tmem",
                "launch",
                *(
                    ("sfu", "alu")
                    if p.kind == "attention"
                    else ("alu",)
                    if p.kind == "moe" and len(plan.provider.parameters["stages"]) > 1
                    else ()
                ),
            ),
        )
    )


def run(
    calls,
    device,
    path,
    doc,
    deps,
    trace,
    sensitivity,
    solver="reference",
    *,
    fresh=False,
    expanded=None,
    physical_rows=None,
):
    from .fast import solve
    from .fast.inputs import content_id
    from .registry import lower

    if len(calls) != 1 or deps:
        raise Unsupported("expected one independent invocation")
    x = calls[0]
    p = x.plan
    if not p.provider.policy.startswith("native."):
        raise Unsupported("mixed plan modes")
    spec = p.provider.parameters["problem"]
    if p.provider.parameters["profile_id"] != doc["profile_id"]:
        raise MissingEvidence("wrong native profile")
    if not fresh and lower(spec, device=device, profile=path).plan_hash != p.plan_hash:
        raise ValueError("inconsistent native plan")
    if expanded is not None:
        p = replace(
            p, provider=replace(p.provider, parameters=dict(p.provider.parameters, problem=expanded))
        )
        full_call = replace(x, plan=p)
    catalog = recipes(device)
    if p.recipe_id == catalog.bf16.RECIPE:
        return catalog.bf16.estimate(p, doc, path, solver, trace, sensitivity, x.id)
    providers = {x.id: recipes(device).program(p, device.sm_count, physical_rows)}

    partial = p.provider.policy.startswith("native.production.")

    def simulate(speed=None):
        engine = Engine(
            calls,
            device,
            deps,
            (),
            "summary" if speed else trace,
            RegionCache(device.l2_bytes, resource_model(device).sector_bytes),
            native=(doc, providers),
            speed=speed,
        )
        return solve(engine, solver)

    r = simulate()
    changes = None
    if sensitivity:
        base = r["makespan_us"]
        changes = {}
        for k in ("tensor", "l2", "hbm", "copy", "sfu", "alu", "tmem"):
            candidate = simulate({k: 1.2})["makespan_us"]
            changes[k] = 100 * (base - candidate) / base if base else 0
        r["bottleneck"] = max(changes, key=changes.get) if max(changes.values()) >= 1 else "unresolved"
    if expanded is not None:
        calls = [full_call]
    p = calls[0].plan
    r.update(
        plan_hash=content_id(p) if fresh else p.plan_hash,
        work=asdict(p.accounting),
        boundary=p.boundary,
        workload_hash=p.workload_hash,
    )
    r.update(
        device_id=device.device_id,
        profile_hash=doc["profile_id"],
        counterfactuals=changes,
        run_hash=content_id([doc["schema"], doc["profile_id"], calls, deps])
        if fresh
        else digest([doc["schema"], doc["profile_id"], [asdict(x) for x in calls], deps]),
        evidence=[doc["profile_id"], *doc["sources"].values()],
        coverage=["fixed_bf16", "aligned_panels", "bounded_native_windows"],
        assumptions=[
            "diagnostic B200 calibration",
            "FIFO sector service",
        ],
    )
    if spec["kind"] == "attention":
        from .operators.attention.selection import fixed, fixed_stage

        stages = {}
        arch = resource_model(device)
        for kernel in providers[x.id].kernels:
            slots = arch.slots(device.sm_count, kernel.width)
            registers = arch.allocate(kernel.template, doc["footprints"][kernel.template], arch.limits)[
                "rf"
            ][0]
            stages[kernel.label] = fixed_stage(kernel, slots, registers)
        r["recipe_selection"] = fixed(p.recipe_id, stages)
    if partial:
        recipes(device).workers.describe(r, calls[0].plan)
    return r
