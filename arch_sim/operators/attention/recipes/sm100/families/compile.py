"""Compile family-specific geometry to isolated native fork/join programs."""

from copy import deepcopy
from math import isclose

from arch_sim.core.errors import MissingEvidence
from arch_sim.core.scaling import DeviceScaling
from arch_sim.operators.attention.selection import retained, stage_selection
from arch_sim.operators.common import Unsupported

from ..pipeline import pipeline_rates, supplies
from . import scan
from .delta import chunk, module, recurrent, speculative
from .services import Environment, environment
from .v4 import compressor, csa, csa_indexer, decode, worker_module
from .v41 import compressor as store
from .v41 import decode as mega
from .v41 import indexer, replay, resources

SCHEMA = "b200.attention.families.1"
FAMILIES = ("deepseek_v4", "deepseek_v41", "kda", "gdn")


def target(d):
    return {
        "sm": d["num_sms"],
        "device": d,
        "dram_bytes_s": d["hbm_bandwidth_Bps"],
        "scalar_flops_s": d["scalar_flops_s"],
        "dense_bf16_flops_s": d["bf16_tensor_flops_s"],
        "l2_bytes": d["l2_capacity_bytes"],
    }


def components(p, family, source, d):
    src, dst = target(source), target(d)
    group = {"deepseek_v4": "v4", "deepseek_v41": "v41"}.get(family, "delta")
    hw = p["hardware"]
    profiles = dict(p[group], projection=p["projection"])
    env = Environment(profiles, {"b200": src, "target": dst})
    scale = DeviceScaling.between(d, source)
    rates = supplies(p, source, d)
    profiles["pipeline"] = pipeline_rates(p), rates, scale.sms
    dst["l2_ratio"] = rates["l2"]
    src["l2_ratio"] = 1.0
    # Delta uses the source/target supply pair directly, not pre-scaled tables.
    src["dram_bytes_s"] = scale.hbm_base_Bps
    if dst == src and not d.get("service_ratios") and not d.get("tensor_factor"):
        return hw, env
    hbm, scalar, clock = scale.hbm, scale.scalar, scale.clock
    profiles = env.profiles = deepcopy(profiles)
    proj = profiles["projection"]
    proj.update(sm=dst["sm"], l2_bytes=dst["l2_bytes"])
    r = proj["parameters"]
    for k in r:
        if k in ("bf16", "fp8_block", "mxfp8", "nvfp4"):
            r[k] *= rates[k]
        if k in ("scalar", "l2_peak"):
            r[k] *= scalar if k == "scalar" else rates["l2"]
        if k == "hbm_one":
            r[k] *= clock
        if k == "hbm_peak":
            r[k] *= hbm
        if k == "l2_one":
            r[k] *= rates["l2"] / scale.sms
        if k.endswith(("_step", "_fill")) or k in ("vector", "split_k"):
            r[k] /= clock
    if group == "delta":
        return hw, env
    hw = deepcopy(hw)
    hw["inventory"].update(sm_count=dst["sm"], l2_bytes=dst["l2_bytes"])
    for tier, packets in hw["memory"].items():
        for table in packets.values():
            for key in table:
                table[key] *= hbm if tier == "hbm" else rates["l2"]
    if group == "v41":
        q = profiles["v41_resources"]["parameters"]
        for k, multiplier in {
            "hbm_one": hbm,
            "hbm_peak": hbm,
            "l2_one": rates["l2"] / scale.sms,
            "l2_peak": rates["l2"],
            "bf16": rates["bf16"],
            "mxfp8": rates["mxfp8"],
            "scalar": scalar,
        }.items():
            q["rates"][k] *= multiplier
        for section, key in (
            ("projection", "split_k"),
            ("aux", "vector"),
            ("index", "select"),
            ("index", "publish"),
        ):
            q[section][key] /= clock
    return hw, env


def resident_components(profile, family, source, device):
    hw, env = components(profile, family, source, device)
    try:
        retained(device)
        env.envelope_verified = True
    except (MissingEvidence, Unsupported):
        pass  # Unknown footprints are checked when requested.
    if family in recurrent.RECIPES:
        target_spec = env.targets["b200" if target(source) == target(device) else "target"]
        recipe = recurrent.RECIPES[family]
        layouts = {(recipe.kernel, (recipe.threads, recipe.registers, recipe.shared))}
        layouts.update(
            (speculative.KERNELS[family], speculative.footprint(family, wide)) for wide in (False, True)
        )
        cache = target_spec["placements"] = {}
        for key in layouts:
            try:
                cache[key] = recurrent.admit(target_spec, *key)
            except (MissingEvidence, Unsupported):
                continue
    return hw, env


def dispatch(w, b, hw, other, *, trace=True):
    f = w["family"]
    s = dict(w, boundary=b)
    tp = w.get("tp", 1)
    local = (
        f in ("gdn", "kda")
        and b == "core"
        and "heads" in w
        and w.get("execution", "prepared") == "prepared"
    )
    if (
        type(tp) is not int
        or not 1 <= tp <= 128
        or "target_spec" in w
        or "boundary" in w
        or (tp != 1 and not local)
    ):
        raise Unsupported("TP sharding requires a prepared local Delta core with explicit heads")
    s.pop("tp", None)
    if f == "deepseek_v4":
        if b == "module":
            return worker_module.predict(s, hw, trace=trace)
        if s.pop("execution", "prepared") != "prepared":
            raise Unsupported("requires prepared V4 boundary")
        if b == "compressor":
            return compressor.predict(s, hw, compressor.load_profile(hw), trace=trace)
        if b == "indexer":
            base = scan.load_indexer_profile(hw)
            return csa_indexer.predict(s, hw, base, csa_indexer.load_profile(hw, base), trace=trace)
        if b == "core":
            base = decode.load_decode_profile(hw)
            if w.get("variant") == "csa":
                return csa.predict(s, hw, base, csa.load_csa_profile(hw, base), trace=trace)
            return decode.predict(s, hw, base, trace=trace)
    if f == "deepseek_v41":
        choices = {
            "core": mega,
            "indexer": indexer,
            "compressor": store,
            "module": resources,
            "swa_replay": replay,
        }
        if b == "swa_replay" and s.pop("phase", "prefill") != "prefill":
            raise Unsupported("requires prefill")
        if b in choices:
            return choices[b].predict(s, hw, trace=trace)
    if f in ("kda", "gdn") and b in ("core", "module"):
        if other:
            s["target_spec"] = "target"
        phase = s.get("phase", "decode")
        path = (
            speculative
            if phase == "speculative"
            else module
            if b == "module"
            else recurrent
            if phase == "decode"
            else chunk
        )
        return path.predict(s, hw, trace=trace)
    raise Unsupported("unverified family boundary")


def flatten(plans, b, result):
    nodes = []

    def append(graph, roots, prefix="", children=None):
        remap = {}
        leaves = set(range(len(graph.nodes)))
        for i, (name, ns, parents) in enumerate(graph.nodes):
            leaves.difference_update(parents)
            deps = tuple(k for j in parents for k in remap[j]) if parents else roots
            if children and (name.endswith(".core") or name == "core"):
                sub = next(children)
                if not isclose(ns, sub.makespan_us * 1000):
                    raise ValueError("core accounting drift")
                remap[i] = append(sub, deps, name + ".")
            else:
                remap[i] = (len(nodes),)
                nodes.append((prefix + name, ns, deps))
        return tuple(k for j in sorted(leaves) for k in remap[j])

    if (b == "module" or result.get("phase") == "speculative") and len(plans) > 1:
        children = iter(plans[:-1])
        append(plans[-1], (), children=children)
        if next(children, None):
            raise ValueError("unowned child")
    elif plans:
        deps = ()
        for i, g in enumerate(plans):
            deps = append(g, deps, f"{i}." if len(plans) > 1 else "")
    else:
        for i, (k, t) in enumerate(result["service_us"].items()):
            nodes.append((k, t * 1000, (i - 1,) if i else ()))
    return nodes or [("reuse", 0.0, ())]


def family_selection(w, b, result, d, *, verified=False):
    core = result.get("core", result)
    if "recipe_selection" in core:
        if b == "module" and not verified:
            retained(d)
        return dict(core["recipe_selection"])
    geometry = core.get("geometry", {})
    steps = core.get("steps", [])
    scratch = max((item["workspace_bytes"] for item in steps), default=0)
    ix = result.get("index_geometry") or geometry
    scratch += sum(ix.get(name, 0) for name in ("logits_workspace_bytes", "candidate_workspace_bytes"))
    scratch += result.get("split_partial_bytes", result.get("traffic", {}).get("split_partial_bytes", 0))
    grids = {k: v for k, v in ix.items() if k.endswith("grid")}
    group = ix.get("topk_cluster") or ix.get("selector_cluster")
    if group and group > d["num_sms"]:
        raise Unsupported("selector group exceeds target SM count")
    if verified:
        return {"workspace_bytes": scratch}
    label = result.get("route") or ".".join((w["family"], w.get("variant", w.get("phase", "decode")), b))
    if steps:
        label += "/" + "+".join(
            step["backend"] + ("/V" + str(step["value_rows"]) if "value_rows" in step else "")
            for step in steps
        )
    result_info = stage_selection(
        d,
        label,
        grid=result.get("launch") or grids or None,
        workspace_bytes=scratch,
        splits=geometry.get("splits"),
        selector_group=group,
        selector_grids=grids or None,
        steps=[
            {
                "backend": step["backend"],
                "waves": step.get("waves"),
                "value_rows": step.get("value_rows"),
                "grids": [s["grid"] for s in step["stages"] if "grid" in s],
            }
            for step in steps
        ],
    )
    if group and group > 8:
        result_info["assumptions"].append(
            "B200 cooperative Top-K group retained, target placement unverified"
        )
    return result_info


def compile_work(w, b, p, source, d, *, prepared=None):
    hw, template = prepared or components(p, w["family"], source, d)
    # Per-invocation streams and projections must never leak between layers.
    env = Environment(template.profiles, template.targets)
    token = environment.set(env)
    try:
        result = dispatch(w, b, hw, target(d) != target(source), trace=prepared is None)
        if result["status"] not in ("estimated", "scenario"):
            raise Unsupported(result["reason"])
        if env.pipelines and prepared is None:
            result["tile_pipelines"] = env.pipelines
        result["recipe_selection"] = family_selection(w, b, result, d, verified=template.envelope_verified)
        events = flatten(env.plans, b, result)
        return result, events
    finally:
        environment.reset(token)
