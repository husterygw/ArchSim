"""Shared graph service rates. Primitive durations and timing-free grid metadata only."""

import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

from arch_sim.core.codec import digest, load
from arch_sim.hardware.arch.sm100.profile import VECTOR

PROBES = Path("data/raw/b200/vector/primitives.csv")
# End points for slopes. Never adjust these on a per-operator basis.
PAIRS = {
    "strided": (2048, 8192),
    "alu": (64, 256),
    "dependent": (4, 32),
    "issue": (4736, 75776),
    "row": (2, 32),
    "l2": (2, 16),
    "hbm": (18, 32),
}


def samples(path):
    groups = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            kind = r["primitive"]
            n = int(r["blocks"] if kind in ("issue", "touch") else r["steps"])
            groups[kind, n].append(float(r["us"]))
    return {k: median(v) for k, v in groups.items()}


def launches(path):
    """Only grid, block and register counts, never kernel times."""
    records = load(path)
    table = {}
    layouts = []
    for entry in records["compiled"] + [x for x in records["base"] if x["op"].startswith("sigmoid")]:
        w, op = entry["shape"], entry["op"]
        if w["rows"] != 32:
            continue
        if op == "rope":
            widths = [w[key] * w["head_dim"] for key in ("q_heads", "kv_heads")]
            key = "_".join(str(w[k]) for k in ("q_heads", "kv_heads", "head_dim", "rope_dim"))
        else:
            widths = [w["width"]]
            key = str(w["width"])
        values = []
        for width, k in zip(widths, entry["kernels"], strict=True):
            blocks = k["grid"][0]
            span = w["rows"] * width // blocks
            if span * blocks != w["rows"] * width or not k["name"].startswith("triton"):
                raise ValueError("unexpected compiled dispatch")
            values.append([span, k["block"][0], k["registers"]])
        if values not in layouts:
            layouts.append(values)
        table.setdefault(op, {})[key] = layouts.index(values)
    return {"layouts": layouts, "routes": table}


def build(path=PROBES):
    data = samples(path)

    def slope(k):
        lo, hi = PAIRS[k]
        return (data[k, hi] - data[k, lo]) / (hi - lo)

    # FP32 loop rates are per SM. Copy loops issue one float4 load and store per lane.
    params = {
        "strided": 65536 / slope("strided"),
        "launch_us": data["touch", 32],
        "dependent_us": slope("dependent"),
        "row_us": slope("row"),
        "cta_per_sm": 1 / (148 * slope("issue")),
        "alu": 4096 / slope("alu"),
        "l2": 592 * 256 * 32 / slope("l2"),
        "hbm": 2368 * 256 * 32 / slope("hbm"),
    }
    doc = {
        "schema": VECTOR,
        "dispatch": launches(path.with_name("dispatch.json")),
        "source": sha256(path.read_bytes()).hexdigest(),
        "params": params,
    }
    return dict(doc, profile_id=digest(doc))


def holdout():
    p = build()["params"]
    data = samples(PROBES)
    # Reserved interior points, including a 148-block grid not used for any slope.
    terms = {
        "alu": 4096 / p["alu"],
        "dependent": p["dependent_us"],
        "row": p["row_us"],
        "issue": 1 / (148 * p["cta_per_sm"]),
        "l2": 592 * 256 * 32 / p["l2"],
        "hbm": 2368 * 256 * 32 / p["hbm"],
        "stream": max(p["dependent_us"], 148 * 256 * 32 / p["l2"]),
    }
    for (kind, n), us in data.items():
        if kind in terms and n not in PAIRS.get(kind, ()):
            yield kind, n, us, p["launch_us"] + n * terms[kind]
        if kind == "strided" and n not in PAIRS[kind]:
            # The two small resident buffers are limited by CTA dispatch.
            cost = n * 32 / (148 * p["cta_per_sm"]) if n < 2048 else n * 65536 / p["strided"]
            yield kind, n, us, p["launch_us"] + cost
