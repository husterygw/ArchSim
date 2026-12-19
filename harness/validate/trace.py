"""Read-only counterfactual replay of one invocation with its own warmup protocol."""

from collections import defaultdict
from dataclasses import asdict
from math import isclose
from statistics import mean

from arch_sim import lower, predict
from arch_sim.core.errors import MissingEvidence
from arch_sim.hardware.profile import inspect
from arch_sim.transfer.mapping import map_profile, source_profile
from arch_sim.transfer.solve import bind, duration, simulate, templates

from . import isolated, reads
from .routes import ATT, AXES, FAM, FIXED, PROD, device, impact, path, target_checks


def different(a, b):
    return not isclose(a, b, rel_tol=1e-12, abs_tol=1e-10)


def stage_name(profile, tag):
    if profile == FAM:
        return tag
    if profile.startswith("gemm/"):
        return tag.split(".")[0]
    prefix = ".".join(tag.split(".")[:2])
    # Handoff carries the preceding service minus overlap, not new compute.
    if tag.endswith(".handoff"):
        return prefix + ".handoff"
    return prefix


def graph_snapshot(profile, graphs):
    costs = []
    stages = {}
    for route, nodes in enumerate(graphs):
        cost, chain = isolated.longest(nodes)
        costs.append(cost)
        winning = set(chain)
        for i, (tag, ns, _) in enumerate(nodes):
            stage = stage_name(profile, tag)
            if len(graphs) > 1:
                stage = f"r{route}/" + stage
            rec = stages.setdefault(stage, {"critical_us": 0.0, "lanes_ns": defaultdict(float)})
            lane = tag if profile == FAM else tag.split(".")[-1]
            rec["lanes_ns"][lane] += ns
            if i in winning:
                rec["critical_us"] += ns / 1000 / len(graphs)
    return mean(costs), stages


def windows_snapshot(result):
    call = result["invocations"]["call"]
    stages = {k: {"lanes_ns": v, "executed_us": 0.0} for k, v in call["phases_ns"].items()}
    for item in call["stages"]:
        stages.setdefault(item["stage"], {"lanes_ns": {}, "executed_us": 0.0})["executed_us"] += (
            item["end_ns"] - item["start_ns"]
        ) / 1000
    return duration(result), stages


def window_runner(profile, request):
    file = path(profile)
    source = source_profile(file)
    inputs = templates([request], file)

    def run(p, axis=""):
        d, _ = device("" if axis in ("tensor", "hbm") else axis)
        hw, doc, _ = map_profile(p, d, attention=inputs[0][0].kind == "attention")
        calls, programs, info, _ = bind(inputs, hw, doc, d)
        speed = {axis: 1.2} if axis in ("tensor", "l2", "hbm") else None
        cost, stages = windows_snapshot(simulate(calls, programs, hw, doc, speed, solver="exact_fast"))
        for tag, stage in info["call"]["stages"].items():
            threads, regs, smem, tmem = doc["footprints"][stage["template"]]
            stages[tag]["work"] = dict(
                stage,
                threads_per_cta=threads,
                registers_per_thread=regs,
                smem_bytes_per_cta=smem,
                tmem_columns_per_cta=tmem,
            )
        return cost, stages

    return source, run


def bf16_runner(profile, request):
    from arch_sim.operators.gemm.recipes.sm100 import bf16
    from arch_sim.operators.gemm.recipes.sm100.dispatch import inventory

    file = path(profile)
    p = inspect(file)
    bank = inventory(file.with_name("routes.json"), p["catalog"])
    w = request["workload"]
    # Keep the chosen launch fixed when perturbing services.
    pick, _ = bf16.Context(bank, p, device("")[0]).resolve(w)

    def run(values, axis=""):
        d, _ = device(axis)
        if axis == "l2":
            d["service_ratios"] = {"l2": 1.2}
        stages, _ = bf16.Context(bank, values, d).cost(w, pick)
        return graph_snapshot("gemm/bf16", [isolated.barrier(stages)])

    return p, run


def graph_runner(profile, request):
    p = inspect(path(profile))
    invoke = isolated.runner(profile, request, p)

    def run(values, axis=""):
        return graph_snapshot(profile, invoke(values, axis))

    return p, run


def compare_stages(stages, other):
    for name in stages.keys() | other.keys():
        if name not in stages or name not in other:
            yield name
            continue
        a, b = stages[name], other[name]
        left, right = a["lanes_ns"], b["lanes_ns"]
        if any(different(left.get(k, 0), right.get(k, 0)) for k in left.keys() | right.keys()) or different(
            a.get("executed_us", 0), b.get("executed_us", 0)
        ):
            yield name


def audit_values(values, run, params):
    t, stages = run(values)
    end = {}
    stage_inputs = defaultdict(list)
    zero = []
    for name, obj, key in params:
        original = obj[key]
        if original == 0:
            zero.append(name)
            continue
        try:
            obj[key] = original * 1.0001
            new, other = run(values)
        finally:
            obj[key] = original
        if different(t, new):
            end[name] = new - t
        for stage in compare_stages(stages, other):
            stage_inputs[stage].append(name)
    axes = {}
    for axis in AXES:
        try:
            cost, other = run(values, axis)
        except MissingEvidence as exc:
            axes[axis] = {"reason": str(exc), "gain_pct": None}
            continue
        axes[axis] = {"gain_pct": impact(cost, t), "affected_stages": sorted(compare_stages(stages, other))}
    for stage, row in stages.items():
        row["sensitive"] = sorted(stage_inputs[stage])
    return {
        "time_us": t,
        "stages": stages,
        "axes": axes,
        "delta_us": end,
        "stage_active": sorted(set(end).union(*stage_inputs.values())),
        "zero_unprobed": sorted(zero),
    }


def linear_work(public):
    # Tensor allocation sizes for one activation. No assertion that all these
    # bytes miss L2, or that all padding bytes are written by quantization.
    g = public["geometry"]
    sizes = public["work"]["tensor_bytes"]
    scale = sizes.get("sa_fp32", sizes.get("sa"))
    quant = {
        "bf16_input_bytes": sizes["x"],
        "output_storage_bytes": sizes.get("unpad_a", sizes["a"]),
        "scale_storage_bytes": scale,
        "global_scale_storage_bytes": sizes.get("global_a", 0),
    }
    if "quant_service" in g:
        quant.update(g["quant_service"])
    yield "activation_quant", quant
    if g["family"] == "deep":
        yield "scale_packing", {"source_storage_bytes": scale, "packed_storage_bytes": sizes["sa"]}
    yield (
        "scaled_gemm",
        {k: v for k, v in g.items() if k not in ("parameter_keys", "parameters", "quant_service")},
    )


def stage_work(profile, public):
    if profile == ATT:
        for i, x in enumerate(public["stages"]):
            yield (
                f"s{i}." + x["kind"],
                {
                    k: v
                    for k, v in x.items()
                    if k not in ("lanes", "kind", "setup")
                    and (isinstance(v, (int, float, str)) or k in ("mnk", "quant_work", "cluster_tile"))
                },
            )
    elif profile.startswith("moe/"):
        routes = public["routes"]
        for j, route in enumerate(routes):
            prefix = f"r{j}/" if len(routes) > 1 else ""
            for i, x in enumerate(route["stages"]):
                yield (
                    prefix + f"s{i}." + x["stage"],
                    {
                        k: v
                        for k, v in x.items()
                        if k not in ("kernel", "start", "setup", "stage")
                        and (
                            isinstance(v, (int, float, str))
                            or k in ("tile", "cluster", "operations", "quant_work")
                        )
                    },
                )
    elif profile.startswith("gemm/"):
        yield from linear_work(public)


def audit(row):
    name, profile, spec, origins = row
    file = path(profile)
    plan = lower(spec, profile=file)
    public = predict(spec, profile=file, solver="exact_fast")
    reference = predict(spec, profile=file, solver="reference")
    if public["status"] != "estimated" or reference["status"] != "estimated":
        raise ValueError((name, public.get("reason"), reference.get("reason")))
    windows = profile in (FIXED, PROD)
    if plan.recipe_id == "gemm.sm100.library.bf16":
        windows = False
        p, run = bf16_runner(profile, spec)
        params = [("linear_services." + k, p["linear_services"], k) for k in p["linear_services"]]
    elif windows:
        p, run = window_runner(profile, spec)
        params = [("params." + k, p["params"], k) for k in public["parameters"] if k in p["params"]]
    else:
        p, run = graph_runner(profile, spec)
        params = list(isolated.params(profile, p))
    out = audit_values(p, run, params)
    if windows:
        used = {"params." + k for k in reference["parameters"] if k in p["params"]}
    else:
        time, used = reads.observed(p, params, run)
        if not isclose(time, out["time_us"], rel_tol=1e-10):
            raise ValueError((name, "profile observation changed latency"))
    if missing := set(out["stage_active"]) - used:
        raise ValueError((name, "unobserved stage inputs", missing))
    out["reads"] = sorted(used)
    for tag, work in stage_work(profile, public):
        if "us" in work:
            out["stages"][tag]["scheduled_us"] = work.pop("us")
        if work:
            out["stages"][tag]["work"] = work
    targets = target_checks(spec, profile)
    for result in (public, reference, targets["b200"]):
        if not isclose(result["latency_us"], out["time_us"], rel_tol=1e-7):
            raise ValueError((name, "audit/public latency mismatch", result["latency_us"], out["time_us"]))
    out.update(
        profile=profile,
        kind=spec["kind"],
        recipe=plan.recipe_id,
        boundary=plan.boundary,
        precision=spec.get("precision", "bf16"),
        request=spec,
        origins=origins,
        plan_hash=plan.plan_hash,
        selection=public.get("selection"),
        solver=public.get("solver_info", {}).get("backend"),
        work=public.get("work", asdict(plan.accounting)),
        traffic=public.get("traffic"),
        opaque=public.get("opaque", []),
        accounting="executed_windows" if windows else "isolated_dag",
        api_count=public.get("parameter_count"),
        targets=targets,
    )
    return name, out
