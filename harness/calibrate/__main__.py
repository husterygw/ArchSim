"""Rebuild measured profiles offline. The release is only read by verify()."""

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from arch_sim.calibration.build import build as primitives
from arch_sim.core.codec import digest, load, save
from arch_sim.hardware.calibration import SERVICES, expand
from arch_sim.hardware.native import inspect

from . import attention, components, dispatch, fixed, gemm, moe, production, projection, services

PUBLISHED = Path("profiles/sm100/b200")


def publish(path, doc, bindings, bank):
    doc.pop("profile_id", None)
    doc["profile_id"] = digest(doc)
    compact = deepcopy(doc)
    for field in bindings:
        *keys, leaf = field.split(".")
        dest = compact
        for key in keys:
            dest = dest[key]
        del dest[leaf]
    compact["bindings"] = bindings
    if expand(deepcopy(compact), bank) != doc:
        raise ValueError(f"Shared service drift in {path}")
    save(path, compact)


def rebuild(out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output directory")
    common = out / "common"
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
    refs = {"memory": "packets"}
    refs.update({"projection." + k: "projection." + k for k in worker["projection"]})
    publish(a / "production.json", worker, refs, bank)
    publish(a / "families.json", families, services.family_refs(families), bank)
    save(a / "layer.json", attention.build(inspect(a / "families.json")))
    for path in out.glob("*/*.json"):
        if not path.stem.endswith("routes"):
            inspect(path)
    return {f.relative_to(out): digest(load(f)) for f in out.rglob("*.json")}


def verify():
    with TemporaryDirectory() as folder:
        actual = rebuild(Path(folder))
    expected = {f.relative_to(PUBLISHED): digest(load(f)) for f in PUBLISHED.rglob("*.json")}
    if actual.pop(Path("services.json")) != digest(load(SERVICES)):
        raise ValueError("Shared service drift")
    changes = sorted(str(k) for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    if changes:
        raise ValueError(f"Profile drift: {changes}")
    return len(actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="New directory. Without this flag compare against the release."
    )
    args = parser.parse_args()
    if args.out:
        print("Built", len(rebuild(args.out)), "files")
    else:
        print("Verified", verify(), "profiles and shared services")
