"""FA4 and ragged MLA services fitted from independent rectangle probes."""

import gzip
import json
from hashlib import sha256
from itertools import combinations
from statistics import median

import numpy as np

from arch_sim.core.codec import digest, load
from arch_sim.operators.attention.recipes.sm100.worker_geometry import ragged as work
from arch_sim.operators.attention.recipes.sm100.worker_geometry import static_features, varlen_features

from .attention import ROOT


def sha(raw):
    return sha256(gzip.decompress(raw.read_bytes())).hexdigest()


def fit(features, times):
    fields = list(features[0])
    x = np.array([[r[f] for f in fields] for r in features]) / np.array(times)[:, None]
    best_loss = float("inf")
    result = None
    for size in range(1, len(fields) + 1):
        for columns in combinations(range(len(fields)), size):
            a = x[:, columns]
            weights, _, rank, _ = np.linalg.lstsq(a, np.ones(len(x)), rcond=None)
            if rank != size or np.any(weights < 0):
                continue
            loss = np.mean((a @ weights - 1) ** 2)
            if loss < best_loss:
                best_loss = loss
                result = {fields[col]: round(float(value), 10) for col, value in zip(columns, weights)}
    if not result:
        raise ValueError("unidentifiable worker service")
    return result


def group(q):
    return "static_1" if q <= 128 else "static_2" if q <= 256 else "varlen"


def reserved(b, h, q, k):
    return q == 72 or b * h in (147, 297, 593) if q <= 256 else k == 5 * q // 4 + 32


def nonsplit(raw):
    data = json.loads(gzip.decompress(raw.read_bytes()))
    base = load(ROOT / "mla_base.json")
    if "B200" not in data["device"] or data["sm"] != base["sm"]:
        raise ValueError("incompatible FA4 calibration")
    coef = {}
    for mode in ("static_1", "static_2", "varlen"):
        features, times = [], []
        for row in data["rows"]:
            b, h, q, k = row["shape"]
            if q == k or not row["verified"] or len(row["samples_us"]) != 7:
                raise ValueError("invalid rectangular calibration")
            if group(q) != mode or row["shared"] or reserved(b, h, q, k):
                continue
            f = (static_features if q <= 256 else varlen_features)(b, h, q, k, base["sm"])
            # Static one-stage probes vary token bytes independently of the number of waves.
            if mode != "static_1":
                del f["operand_mb"]
            features.append(f)
            times.append(median(row["samples_us"]))
        coef[mode] = fit(features, times)
    p = {
        "kind": "mla_fa4_nonsplit",
        "base_id": base["id"],
        "raw_sha256": sha(raw),
        "coefficients": coef,
    }
    p["id"] = digest(p)
    return p


def ragged_group(q):
    return "one_q_tile" if q <= 256 else "multiple_q_tiles"


def ragged(raw):
    data = json.loads(gzip.decompress(raw.read_bytes()))
    base = load(ROOT / "mla_base.json")
    if data["device"] != "NVIDIA B200" or data["sm"] != base["sm"]:
        raise ValueError("wrong GPU")
    coeff = {}
    for g in ("one_q_tile", "multiple_q_tiles"):
        features, times = [], []
        for row in data["rectangles"]:
            b, h, q, k = row["shape"]
            if k <= q or row["max_abs"] > 0.15:
                raise ValueError("invalid rectangular probe")
            if ragged_group(q) == g:
                features.append(work(b, h, q, k, base["sm"])[1])
                times.append(median(row["samples_us"]))
        coeff[g] = fit(features, times)
    stage = {}
    for row in data["stages"]:
        stage.setdefault(row["kind"], {})[str(row["size"])] = median(row["samples_us"])
    doc = {
        "kind": "mla_ragged_prefill_precision",
        "base_id": base["id"],
        "raw_sha256": sha(raw),
        "coefficients": coeff,
        "stage_us": stage,
    }
    return dict(doc, id=digest(doc))
