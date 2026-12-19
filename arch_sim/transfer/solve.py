"""Conditional fixed-template execution on the same event engine used for B200."""

from dataclasses import asdict, replace
from math import log, log1p

from arch_sim.hardware.registry import DEFAULT_DEVICE, hardware, resource_model, source_spec
from arch_sim.memory.cache import RegionCache

from ..core.codec import digest
from ..core.errors import MissingEvidence, Unsupported
from ..core.validate import validate, validate_fields
from ..engine.binding import Invocation
from ..engine.reference import Engine
from ..fast import solve
from ..hardware import load_device as source_device
from ..hardware.profile import PRODUCTION
from ..operators.recipes import recipes
from ..registry import lower, problem
from . import production
from .mapping import check_footprint, map_profile, resolve
from .mapping import source_profile as read_source


def templates(inputs, path):
    # Lower once on the source to pin the actual fixed recipe and primitive contract.
    result = []
    if len(inputs) != 1:
        raise Unsupported("expected one problem")
    for item in inputs:
        p = problem(item)
        if recipes().production.matches(p):
            result.append((p, production.seed(p, path)))
            continue
        seed = p
        workers = p.workload.get("workers")
        if p.kind == "moe" and type(workers) is int and workers > source_spec()["num_sms"]:
            # Target-only schedules can be legal on a larger SKU. Check the actual worker
            # count in each target's geometry; no source latency is reported in that case.
            seed = replace(p, workload={k: v for k, v in p.workload.items() if k != "workers"})
        result.append((p, lower(seed, profile=path)))
    return result


def storage(p, tensors, geometry):
    size = sum(t.storage_bytes for t in tensors)
    if recipes().production.matches(p):
        return size + production.extra_bytes(p, geometry)
    if p.kind == "moe":
        cfg = geometry["execution"]
        banks = p.workload.get("banks", 2 if geometry["cache"] == "rotating" else 1)
        size += sum(t.storage_bytes * (banks - 1) for t in tensors if t.ref.tensor_id.endswith("_weight"))
        if not cfg["reuse_activation"]:
            size += tensors[0].storage_bytes * (cfg["repeats"] - 1)
    return size


def bind(inputs, hw, profile, spec, *, detail=True):
    calls = []
    programs = {}
    info = {}
    total = 0
    for i, (p, seed) in enumerate(inputs):
        worker_count = p.workload.get("workers")
        if type(worker_count) is int and worker_count > hw.sm_count:
            raise Unsupported("explicit worker count exceeds target SM count")
        partial = recipes().production.matches(p)
        if partial:
            work, geometry = production.geometry(p, seed, hw, hw == source_device())
            tensors = seed.tensors
        elif not detail and seed.provider.parameters["geometry"]["sm_count"] == hw.sm_count:
            work, tensors = seed.accounting, seed.tensors
            geometry = seed.provider.parameters["geometry"]
        else:
            work, task, tensors, precision = (
                recipes(hw).FIXED[p.kind][1].geometry(p.workload, p.boundary, hw.sm_count)
            )
            geometry = task.parameters
            if task.policy != seed.provider.policy.removeprefix("native.") or precision != seed.precision:
                raise Unsupported("changed fixed recipe")
        total += storage(p, tensors, geometry)
        if total > spec["memory_capacity_bytes"]:
            raise Unsupported("tensor allocations exceed device memory")
        args = {
            "problem": seed.provider.parameters["problem"] if partial else asdict(p) if detail else vars(p),
            "geometry": geometry,
            "profile_id": profile["profile_id"],
        }
        check = validate if detail else validate_fields
        plan = check(
            replace(
                seed,
                provider=replace(seed.provider, parameters=args),
                accounting=work,
                tensors=tensors,
                workload_hash=seed.workload_hash if partial or not detail else digest(asdict(p)),
                evidence=(profile["profile_id"], *hw.evidence),
            )
        )
        name = "call" if len(inputs) == 1 else f"call{i}"
        executable = plan
        if partial and p.kind == "attention":
            executable = replace(
                plan, provider=replace(plan.provider, parameters=dict(args, problem=vars(p)))
            )
        graph = recipes(hw).program(executable, hw.sm_count)
        stages = {}
        for kernel in graph.kernels:
            footprint = profile["footprints"][kernel.template]
            registers = check_footprint(kernel.template, footprint, spec["resources"], hw)
            limit = resource_model(hw).slots(hw.sm_count, kernel.width)
            if not detail:
                continue
            if p.kind == "attention":
                from ..operators.attention.selection import fixed_stage

                stages[kernel.label] = fixed_stage(kernel, limit, registers)
                continue
            slots = min(limit, kernel.workers or limit)
            stages[kernel.label] = {
                "template": kernel.template,
                "tiles": len(kernel.tasks),
                "worker_limit": slots,
                "waves": (len(kernel.tasks) + slots - 1) // slots,
                "registers_per_cta": registers,
            }
        programs[name] = graph
        calls.append(Invocation(name, plan))
        if not detail:
            continue
        info[name] = {
            "plan_hash": plan.plan_hash,
            "boundary": p.boundary,
            "recipe": plan.recipe_id,
            "stages": stages,
            "work": asdict(work),
        }
    return calls, programs, info, total


def simulate(calls, programs, hw, profile, speed=None, solver="reference", *, latency_only=False):
    # Every intervention gets a fresh graph clock, placement, FIFO and cache.
    engine = Engine(
        calls,
        hw,
        (),
        (),
        "summary",
        RegionCache(hw.l2_bytes, resource_model(hw).sector_bytes),
        native=(profile, programs),
        speed=speed,
    )
    return solve(engine, solver, latency_only=latency_only)


def duration(r):
    return r["latency_us"] if r["latency_us"] is not None else r["makespan_us"]


def compute(inputs, source, spec, factor=1.0, sensitivity=False, solver="reference"):
    hw, doc, rules = map_profile(
        source,
        spec,
        factor,
        required=inputs[0][1].required_capabilities,
        gemm=inputs[0][0].kind == "gemm",
        attention=inputs[0][0].kind == "attention",
        moe=inputs[0][0].kind == "moe",
    )
    calls, programs, plans, allocated = bind(inputs, hw, doc, spec)
    r = simulate(calls, programs, hw, doc, solver=solver)
    r.update(
        device_id=hw.device_id,
        profile_hash=doc["profile_id"],
        plans=plans,
        storage_bytes=allocated,
        run_hash=digest([doc["profile_id"], plans, spec]),
        mapping=rules,
    )
    if len(calls) == 1:
        r.update(
            plan_hash=calls[0].plan.plan_hash, work=plans["call"]["work"], boundary=calls[0].plan.boundary
        )
    if inputs[0][0].kind == "attention":
        from ..operators.attention.selection import fixed

        r["recipe_selection"] = fixed(plans["call"]["recipe"], plans["call"]["stages"])
    if recipes().production.matches(inputs[0][0]):
        production.annotate(r, *inputs[0], hw, hw == source_device())
    if sensitivity:
        base = duration(r)
        fixed = {}
        for k in ("tensor", "l2", "hbm", "copy", "sfu", "alu", "tmem"):
            changed = duration(simulate(calls, programs, hw, doc, {k: 1.2}, solver=solver))
            fixed[k] = {
                "time_us": changed,
                "gain_pct": 100 * (1 - changed / base),
                "elasticity": -log(changed / base) / log1p(0.2),
            }
        altered = {}
        for field in ("num_sms", "l2_capacity_bytes"):
            n = spec[field]
            if field == "num_sms":
                change = max(n + 1, round(1.2 * n))
                # Add SMs of the same design. Hold per-SM peaks and global bandwidth fixed.
                d = {k: spec[k] * (change / n) for k in ("bf16_tensor_flops_s", "scalar_flops_s")}
            else:
                sector = resource_model(hw).sector_bytes
                change = sector * round(n * 1.2 / sector)
                d = {}
            other = compute(inputs, source, dict(spec, **d, **{field: change}), solver=solver)
            altered[field] = {
                "value": change,
                "time_us": duration(other),
                "gain_pct": 100 * (1 - duration(other) / base),
                "plans": other["plans"],
                "traffic": other["traffic"],
                "state_delta": other["state_delta"],
            }
        r["sensitivity"] = {"fixed_plan": fixed, "relowered": altered}
    return r


def predict_target(spec, *, source_profile, target, scenario=False, sensitivity=False, solver="reference"):
    """Predict a single production or fixed problem.

    Non-B200 targets require scenario=True. scenario_us.low/high refer to service
    rates, not ordered durations. Ratios compare single-call latency. Source calibration is never modified.
    """
    try:
        if type(scenario) is not bool or type(sensitivity) is not bool:
            raise ValueError("scenario and sensitivity must be booleans")
        device, notes = resolve(target, scenario)
        if isinstance(spec, list):
            raise Unsupported("expected a single problem")
        q = problem(spec)
        stage = recipes().stage_recipe(q)
        if stage is not None:
            hardware(device, stage.REQUIRES)
            return stage.transfer(q, source_profile, device, notes, solver, sensitivity)
        source = read_source(source_profile)
        items = [spec]
        if any(
            recipes().production.matches(problem(item)) != (source["schema"] == PRODUCTION)
            for item in items
        ):
            raise Unsupported("workload and source profile belong to different kernel families")
        inputs = templates(items, source_profile)
        template = inputs[0][1]
        if template.recipe_id == recipes().bf16.RECIPE:
            return recipes().bf16.transfer(
                template, source, source_profile, device, notes, solver, sensitivity
            )
        if recipes().production.matches(inputs[0][0]) and target != DEFAULT_DEVICE:
            notes.append(
                "two-SM cluster support assumed"
                if inputs[0][0].kind != "moe"
                else "source routing histogram retained, target dispatch not measured"
            )
        r = compute(inputs, source, device, sensitivity=sensitivity, solver=solver)
        time = duration(r)
        if target == DEFAULT_DEVICE:
            baseline = time
        else:
            try:
                baseline = duration(compute(inputs, source, source_spec(), solver=solver))
            except Unsupported as e:
                baseline = None
                notes.append("B200 comparison unavailable: " + str(e))
        scenarios = {"center": time}
        if target != DEFAULT_DEVICE:
            for label, factor in (("low", 0.8), ("high", 1.2)):
                scenarios[label] = duration(compute(inputs, source, device, factor, solver=solver))
        r.update(
            model_kind="transfer",
            transfer_kind="scenario_only" if target != DEFAULT_DEVICE else "source_replay",
            assumptions=notes + r.get("assumptions", []),
            device=device,
            source_profile_id=source["profile_id"],
            evidence={
                "source": source["sources"],
                "source_spec": source_spec()["sha256"],
                "target_spec": device["sha256"],
            },
            scenario_factors={
                "center": 1.0,
                **({"low": 0.8, "high": 1.2} if target != DEFAULT_DEVICE else {}),
            },
            scenario_us=scenarios,
            source_us=baseline,
            speedup_vs_b200=baseline / time if baseline is not None and time else None,
        )
        return r
    except Unsupported as e:
        status, reason = "unsupported", str(e)
    except (MissingEvidence, FileNotFoundError) as e:
        status, reason = "missing_evidence", str(e)
    except (ValueError, KeyError, TypeError) as e:
        status, reason = "invalid", str(e)
    return {
        "status": status,
        "reason": reason,
        "latency_us": None,
        "makespan_us": None,
        "model_kind": "transfer",
    }
