"""Compile observed dispatch metadata. Inputs contain no measured durations."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

from arch_sim.operators.moe.recipes.sm100.precision import DTYPES

ROOT = Path("data/raw/b200")


def linear():
    with gzip.open(ROOT / "production/linear_dispatch.json.gz") as stream:
        catalog = json.load(stream)
    groups = defaultdict(dict)
    for n, k, m, match in catalog.pop("observations"):
        group = groups[n, k]
        if m in group or match not in (0, 1):
            raise ValueError("Invalid Linear route witness")
        group[m] = match
    catalog["groups"] = [
        [n, k, sorted(ms), sorted(m for m in ms if ms[m])] for (n, k), ms in sorted(groups.items())
    ]
    return catalog


def experts():
    with gzip.open(ROOT / "moe/dispatch.json.gz") as stream:
        records = json.load(stream)
    if set(records) != set(DTYPES):
        raise ValueError("Incomplete MoE dispatch observations")
    result = {}
    for dt, rows in records.items():
        names = sorted({tuple(row[-1]) for row in rows})
        index = {seq: i for i, seq in enumerate(names)}
        routes = defaultdict(list)
        for key, t, h, i, sequence in rows:
            routes[key].append([t, h, i, index[tuple(sequence)]])
        result[dt] = {"names": [list(n) for n in names], "routes": dict(routes)}
    return result
