"""Calibration protocol for the released SM100 device."""

from arch_sim.calibration.sm100 import build as primitives
from arch_sim.core.codec import digest, load, save
from arch_sim.hardware.profile import inspect

from ..common import publish
from . import attention, components, dispatch, fixed, gemm, moe, production, projection, services, vector


def rebuild(out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output directory")
    common = out / "common"
    save(common / "vector.json", vector.build())
    save(common / "routes.json", dispatch.linear())
    routes = dispatch.experts()
    for dt, table in routes.items():
        save(out / "moe" / (dt + "_routes.json"), table)
    primitives("data/raw/b200/primitives", "data/sources/imports", common / "primitives")
    base = fixed.build(common / "primitives/primitives")
    save(common / "fixed.json", base)
    prod = production.build(base, load(common / "routes.json"))
    save(common / "production.json", prod)
    proj = projection.build()
    worker = components.worker(proj)
    families = components.families(proj)
    for profile in (worker, families):
        profile["tile_rates"] = {k: base["params"][k] for k in ("tc_ns", "alu_ns", "exp2_ns")}
    worker["sources"]["tile_rates"] = base["profile_id"]
    families["peaks"] = worker["peaks"]
    linear = dict(gemm.build(prod))
    experts = dict(moe.build(routes))
    registry = services.build(prod, linear, experts, worker, families)
    save(out / "services.json", registry)
    bank = registry["services"]
    for dt, doc in linear.items():
        publish(out / "gemm" / (dt + ".json"), doc, {"hbm": "linear.hbm", "l2_bw": "linear.l2_bw"}, bank)
    for dt, doc in experts.items():
        refs = {"aux": "auxiliary"}
        if dt == moe.MX:
            refs = {"aux." + k: "auxiliary." + k for k in doc["aux"] if k != "overlap"}
        if dt in ("nvfp4", "fp8_block"):
            refs["bandwidth.hbm"] = "expert_hbm.pair"
        publish(out / "moe" / (dt + ".json"), doc, refs, bank)
    a = out / "attention"
    refs = {"memory": "packets", "tile_rates": "attention_tile"}
    refs.update({"projection." + k: "projection." + k for k in worker["projection"]})
    publish(a / "production.json", worker, refs, bank)
    publish(a / "families.json", families, services.family_refs(families), bank)
    save(a / "layer.json", attention.build(inspect(a / "families.json")))
    for path in out.glob("*/*.json"):
        if not path.stem.endswith("routes"):
            inspect(path)
    return {f.relative_to(out): digest(load(f)) for f in out.rglob("*.json")}
