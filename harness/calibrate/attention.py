"""Derive only stage service coefficients. Whole-layer latencies are never read."""

import gzip
import json
from itertools import combinations
from math import ceil
from pathlib import Path
from statistics import median

from arch_sim.core.codec import digest

ROOT = Path("data/raw/b200/attention")


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def waves(samples, key, sm):
    points = []
    for row in samples:
        (leaf,) = row["roles"]["swa"]["leaves"][key]
        x, y, z = leaf["launch"]["grid"]
        m = row["b"]
        assert x * y * z == (ceil(65 * m / 8) if key == "window_update" else 64 * max(4, m))
        points.append((x * y * z / sm, leaf["us"]))
    return median((t - u) / (a - b) for (a, t), (b, u) in combinations(points, 2) if abs(a - b) >= 1)


def parameters(base):
    sm = base["hardware"]["inventory"]["sm_count"]
    probe = read(ROOT / "v4_probe_0.json.gz")["rows"]
    grids = {}
    for row in read(ROOT / "v4_grid_0.json.gz")["rows"]:
        launch = row["roles"]["csa"]["launches"]
        ctas = sorted(
            max(e["launch"]["grid"])
            for e in launch[:8]
            if "nvjet" in e["name"] or "cutlass::Kernel" in e["name"]
        )
        if len(ctas) != 3:
            raise ValueError("missing BF16 launch")
        grids[str(row["b"])] = ctas
    v4 = {key + "_wave_us": waves(probe, key, sm) for key in ("window_update", "inverse_rope")}
    return {"v4": dict(v4, auxiliary_grids=grids)}


def coefficients():
    v4 = read(ROOT / "v4_busy.json.gz")["rows"]

    def busy(kernel):
        samples = []
        for row in v4:
            if set(row["past"]) != {127}:
                continue
            traces = row["roles"]["normal"]["launches"]
            (event,) = [e for e in traces if kernel in e["kernel"]]
            assert event["launch"]["grid"][0] == row["roles"]["normal"]["graph_batch"]
            samples.append(event["us"])
        return median(samples)

    return {
        "v4": {
            "main_busy_us": busy("tensorptrf32gmemalign16o2048i64"),
            "index_busy_us": busy("_fused_kv_compress"),
        }
    }


def build(families):
    doc = {
        "schema": "b200.attention.critical.1",
        "base": families["profile_id"],
        "batch": parameters(families),
        "critical": coefficients(),
    }
    return dict(doc, profile_id=digest(doc))
