"""SM100 issue floors and scale-copy exposure from isolated single-SM bursts."""

import gzip
import json
from math import isfinite
from statistics import median

from arch_sim.core.codec import digest


def measure():
    with gzip.open("data/raw/b200/moe/mma.json.gz") as f:
        doc = json.load(f)
    if set(doc["clocks"]) != {"1965"} or not doc["clocks"]["1965"]:
        raise ValueError("unverified SM clock")
    raw = doc["ns"]

    def point(*coords):
        values = raw[".".join(map(str, coords))]
        if len(values) != 11 or not all(isfinite(v) and v > 0 for v in values):
            raise ValueError("invalid MMA sample")
        return median(values)

    intervals = {"narrow": [], "wide": []}
    copies = []
    for kind in range(4):
        for n in (8, 16, 32, 64):
            bucket = "wide" if n == 64 else "narrow"
            for mode in (0, 1):
                slope = (point(kind, n, mode, 64) - point(kind, n, mode, 16)) / 48
                intervals[bucket].append(slope)
            if kind >= 2:
                for bursts in (4, 16, 64):
                    copies.append(point(kind, n, 2, bursts) - point(kind, n, 0, bursts))
    if any(min(v) <= 0 or max(v) > 1.1 * min(v) for v in intervals.values()) or median(copies) <= 0:
        raise ValueError("unresolved issue or delivery service")
    return {k: median(v) for k, v in intervals.items()} | {"scale_pair": median(copies)}, digest(doc)
