"""Keep timing evidence and independent F.linear launch metadata separate."""

import json
import sys
from pathlib import Path
from statistics import median

from microbench.common.clocks import check_device, histogram, trace

from .inventory import FRESH, HOLDOUT, ROTATION, SHAPES, TYPES, dump, read
from .linear import confirmation, holdout, panel, rotation

KERNELS = Path("data/raw/b200/production/linear_kernels.json.gz")


def measurements(root, cases):
    expected = set(cases)
    evidence = {}
    for dt in TYPES:
        matched = {}
        for f in sorted(root.glob(dt + "*.jsonl")):
            if dt == "fp8" and "block" in f.name:
                continue
            clock = trace(f.with_suffix(".clock"))
            with f.open() as stream:
                for r in map(json.loads, stream):
                    check_device(clock, r)
                    key = tuple(r["shape"])
                    samples = r["samples_us"]
                    if (
                        key not in expected
                        or r["dtype"] != dt
                        or r["vllm"] != "0.32.0"
                        or r["protocol"] != "six_weight_graph"
                        or len(samples) != 5
                        or min(samples) <= 0
                        or r["us"] != median(samples)
                        or not r["same_launch"]
                        or not r["nodes"]
                    ):
                        raise ValueError((f, key))
                    counts = histogram(clock, start=r.pop("start_s"), end=r.pop("end_s"))
                    if set(counts) == {"1965"}:
                        matched.setdefault(key, dict(r, clocks=counts))
        if matched.keys() != expected:
            raise ValueError((dt, "missing stable measurements", sorted(expected - matched.keys())))
        evidence[dt] = [matched[k] for k in sorted(matched)]
    return evidence


def rotations(root):
    matched = {}
    expected = set(rotation() + confirmation())
    for f in sorted(root.glob("nvfp4*.jsonl")):
        clock = trace(f.with_suffix(".clock"))
        with f.open() as stream:
            for r in map(json.loads, stream):
                check_device(clock, r)
                key = tuple(r["shape"])
                if (
                    key not in expected
                    or r["dtype"] != "nvfp4"
                    or r["vllm"] != "0.32.0"
                    or not r["same_launch"]
                    or r["protocol"] != "rotation_abba"
                    or any(len(r[k]) != 10 or min(r[k]) <= 0 for k in ("samples1", "samples6"))
                ):
                    raise ValueError((f, key))
                counts = histogram(clock, start=r.pop("start_s"), end=r.pop("end_s"))
                if set(counts) == {"1965"}:
                    matched.setdefault(key, dict(r, clocks=counts))
    if not matched:
        raise ValueError("missing NVFP4 rotation evidence")
    return {"rows": [matched[k] for k in sorted(matched)], "excluded": sorted(expected - matched.keys())}


def archive(root):
    expected = set(panel())
    dump(ROTATION, rotations(root / "rot"))
    dump(FRESH, measurements(root, expected))
    dump(HOLDOUT, measurements(root / "held", holdout()))
    # Only launch signatures, grids and resource footprints. No timing information.
    templates = {}
    rows = []
    with (root / "dispatch.jsonl").open() as stream:
        for shape, node in map(json.loads, stream):
            key = (
                node["name"],
                tuple(node["block"]),
                node["registers"],
                node["shared"],
                node.get("reducer"),
            )
            rows.append([*shape, templates.setdefault(key, len(templates)), node["grid"]])
    if (
        len(rows) != len(set(map(tuple, read(SHAPES))) | expected)
        or {tuple(r[:3]) for r in rows} != set(map(tuple, read(SHAPES))) | expected
    ):
        raise ValueError("missing independent dispatch")
    dump(KERNELS, {"templates": list(templates), "rows": rows})


if __name__ == "__main__":
    archive(Path(sys.argv[1]))
