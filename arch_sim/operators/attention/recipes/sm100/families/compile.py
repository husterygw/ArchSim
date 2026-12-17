"""Compile family-specific geometry to isolated native fork/join programs."""

from copy import deepcopy
from math import isclose

from arch_sim.core.scaling import DeviceScaling
from arch_sim.operators.common import Unsupported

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
    # Delta uses the source/target supply pair directly, not pre-scaled tables.
    src["dram_bytes_s"] = scale.hbm_base_Bps
    if dst == src:
        return hw, env
    sms, tensor, hbm, scalar, clock = scale.sms, scale.tensor, scale.hbm, scale.scalar, scale.clock
    profiles = env.profiles = deepcopy(profiles)
    proj = profiles["projection"]
    proj.update(sm=dst["sm"], l2_bytes=dst["l2_bytes"])
    r = proj["parameters"]
    for k in r:
        if k in ("bf16", "fp8_block", "mxfp8", "nvfp4"):
            r[k] *= tensor
        if k in ("scalar", "l2_peak"):
            r[k] *= scalar
        if k == "hbm_one":
            r[k] *= clock
        if k == "hbm_peak":
            r[k] *= hbm
        if k == "l2_one":
            r[k] *= clock
        if k.endswith(("_step", "_fill")) or k in ("vector", "split_k"):
            r[k] /= clock
    if group == "delta":
        return hw, env
    hw = deepcopy(hw)
    hw["inventory"].update(sm_count=dst["sm"], l2_bytes=dst["l2_bytes"])
    for tier, packets in hw["memory"].items():
        for table in packets.values():
            for key in table:
                table[key] *= hbm if tier == "hbm" else scalar
    if group == "v4":
        profiles["v4_decode_resource"]["main"]["tile_us"] *= sms / tensor
    else:
        q = profiles["v41_resources"]["parameters"]
        for k, scale in {
            "hbm_one": hbm,
            "hbm_peak": hbm,
            "l2_one": clock,
            "l2_peak": scalar,
            "bf16": tensor,
            "mxfp8": tensor,
            "scalar": scalar,
        }.items():
            q["rates"][k] *= scale
        for section, key in (
            ("core", "first"),
            ("projection", "split_k"),
            ("aux", "vector"),
            ("index", "select"),
            ("index", "publish"),
        ):
            q[section][key] /= clock
        q["core"]["tile"] *= sms / tensor
        q["index"]["scan"] *= sms / tensor
        for branch in profiles["v41_decode_resource"]["warm"].values():
            branch["kv_tile_us"] *= sms / tensor
    return hw, env


def dispatch(w, b, hw, other):
    f = w["family"]
    s = dict(w, boundary=b)
    if "target_spec" in w or "boundary" in w or w.get("tp", 1) != 1:
        raise Unsupported("requires TP1 and explicit outer boundary")
    s.pop("tp", None)
    if f == "deepseek_v4":
        if b == "module":
            return worker_module.predict(s, hw, trace=True)
        if s.pop("execution", "prepared") != "prepared":
            raise Unsupported("requires prepared V4 boundary")
        if b == "compressor":
            return compressor.predict(s, hw, compressor.load_profile(hw), trace=True)
        if b == "indexer":
            base = scan.load_indexer_profile(hw)
            return csa_indexer.predict(s, hw, base, csa_indexer.load_profile(hw, base), trace=True)
        if b == "core":
            base = decode.load_decode_profile(hw)
            if w.get("variant") == "csa":
                return csa.predict(s, hw, base, csa.load_csa_profile(hw, base), trace=True)
            return decode.predict(s, hw, base, trace=True)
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
            return choices[b].predict(s, hw, trace=True)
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
        return path.predict(s, hw, trace=True)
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


def compile_work(w, b, p, source, d, *, prepared=None):
    hw, template = prepared or components(p, w["family"], source, d)
    # Per-invocation streams and projections must never leak between layers.
    env = Environment(template.profiles, template.targets)
    token = environment.set(env)
    try:
        result = dispatch(w, b, hw, target(d) != target(source))
        if result["status"] not in ("estimated", "scenario"):
            raise Unsupported(result["reason"])
        events = flatten(env.plans, b, result)
        return result, events
    finally:
        environment.reset(token)
