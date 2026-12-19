"""Offline primitive-only fitting. Coordinate solvers adapted from GemmSim."""

import functools
import json
import operator
from math import ceil
from pathlib import Path
from statistics import median

import numpy as np

from arch_sim.core.codec import digest, load
from arch_sim.operators.gemm.recipes.sm100.low import (
    KINDS,
    SCHEMA,
    TILES,
    axes,
    family,
    geometry,
    quant_features,
)
from arch_sim.transfer.mapping import inventory

ROOT = Path("data/raw/b200/gemm")

PROBES = ROOT / "probes"
CONFIG = Path("configs/recipes")

GRIDS = load(CONFIG / "grids.json")
SOURCE = inventory()["b200"]
L2 = SOURCE["l2_capacity_bytes"]
SMS = SOURCE["num_sms"]


def dynamic_features(g, sm, miss):
    """One initial K path, additional waves and the exposed fraction of refill."""
    m, n, k = g["m"], g["pn"], g["pk"]
    tm, tn, bk, ctas = TILES[g["family"]]
    blocks = ceil(m / tm) * ceil(n / tn) * ctas
    steps = ceil(k / bk)
    extra = max(0, blocks / sm - 1)
    inputs = (m + n) * k / 1e6
    return [1, steps, extra, extra * steps, inputs, miss * inputs, 2 * m * n / 1e6]


def block_features(m, n, k, f, sm):
    if f == "deep":
        tm, tn = min(128, max(16, 1 << (m - 1).bit_length())), 128
    elif f == "cutlass":
        tn = 128
        tm = next((t for t in (64, 128) if m <= 64 or ceil(n / tn) * ceil(m / t) <= sm), 256)
    else:
        tm, tn = 32, 64
    waves = max(1, ceil(m / tm) * ceil(n / tn) / sm)
    steps = ceil(k / 128)
    return [1, steps, waves, waves * steps, m * k / 1e6, n * k / 1e6, 2 * m * n / 1e6, 2 * m * n * k / 1e9]


def nv_features(g, l2, weights):
    a, w = g["activation"] + g["activation_scale"], g["weight"] + g["weight_scale"]
    out = g["output"]
    miss = min(1, max(0, (weights * w + a + out) / l2 - 0.5))
    return [1, g["pk"] / 1024, out * g["pk"] / 1e9, (a + w + out) / 1e6, miss * w / 1e6, out / 1e6]


def nonnegative_fit(x, y):
    # Nonnegative relative least squares via cyclic coordinate descent (CPU NumPy).
    design = np.array(x, dtype=float) / np.array(y)[:, None]
    norm = np.linalg.norm(design, axis=0)
    scaled = design / np.where(norm > 0, norm, 1)
    coefficients = np.zeros(len(norm))
    residual = np.ones(len(y))
    for _ in range(5000):
        change = 0.0
        for i, col in enumerate(scaled.T):
            new = max(0, coefficients[i] + col @ residual)
            delta = new - coefficients[i]
            residual -= delta * col
            coefficients[i] = new
            change = max(change, abs(delta))
        if change < 1e-10:
            break
    return (coefficients / np.where(norm > 0, norm, 1)).tolist()


def fit_core(x, y):
    x = np.asarray(x)
    y = np.asarray(y)

    def evaluate(c):
        est = x[:, :2] @ c[:2] + np.maximum(x[:, 2] * c[2], x[:, 3:] @ c[3:])
        return np.mean(np.abs(np.log(est / y)))

    c = np.array([2.3, 0.45, 0.17, 0.03, 0.12, 0.08])
    # Positive coordinate search for a roofline with an additive K pipeline.
    for factor in (2.0, 1.4, 1.15, 1.05, 1.01):
        for _ in range(40):
            previous = c.copy()
            for i in range(len(c)):
                options = []
                for scale in (1, 1 / factor, factor):
                    trial = c.copy()
                    trial[i] *= scale
                    options.append((evaluate(trial), trial))
                c = min(options, key=lambda item: item[0])[1]
            if np.array_equal(previous, c):
                break
    return c.tolist()


def table(rows, key, grid):
    v = {(r["m"], r["k"]): median(r[key]) for r in rows}
    return dict(grid, us=[[v[m, k] for m in grid["rows"]] for k in grid["widths"]])


def grid():
    for m in (8, 40, 64, 96, 192, 512, 2048, 8192):
        for k in (256, 1024, 2048, 3072, 4096, 6144, 12288, 16384):
            for n in (256, 1024, 3328, 4608, 9216, 13568, 18944, 37888):
                if m * n * k <= 2**40:
                    yield m, n, k


def dynamic():
    raw = load(PROBES / "fp8.json")
    assert len(raw["wave"]) == 80
    from collections import defaultdict

    data = defaultdict(list)
    cache = load(CONFIG / "memory.json")["cache"]
    rows = list(map(json.loads, (ROOT / "rotation.jsonl").read_text().splitlines()))
    assert [tuple(r["shape"]) for r in rows] == list(grid())
    for r in rows:
        m, n, k = r["shape"]
        if n in (3328, 13568):
            continue
        g = geometry("fp8", m, n, k)
        for weights in (1, 6):
            ratio = (weights * (n * k + 4) + 3 * m * k + 4 * m + 2 * m * n) / L2
            miss = sum(cache["fractions"][i] * w for i, w in axes(ratio, cache["ratios"], True))
            data[g["family"]].append((dynamic_features(g, SMS, miss), median(r[str(weights)])))
    core = {f: nonnegative_fit(*zip(*rows))[:2] for f, rows in data.items()}
    return {
        "core": core,
        "copy": {
            "elements": [r["elements"] for r in raw["copy"]],
            "us": [median(r["samples"]) for r in raw["copy"]],
        },
    }


def grouped():
    groups = {}
    for route, count in [("deep", 90), ("cutlass", 147), ("triton", 36)]:
        rows = load(PROBES / (route + "_core.json"))["rows"]
        assert len(rows) == count
        for r in rows:
            f = family("fp8_block", r["m"], r["n"], r["k"])
            groups.setdefault(f, []).append(r)
    return groups


def block():
    inputs = {"cutlass": {}, "deep": {}}
    route = "deep"
    rows = load(PROBES / "deep_input.json")["rows"]
    grid = GRIDS[route]
    pack = {key: table(rows, "pack", spec) for key, spec in grid["pack"].items()}
    t = pack["aligned"]
    pack["aligned"] = nonnegative_fit(
        [[1, m * ((k + 127) // 128) / 1e6] for k in t["widths"] for m in t["rows"]],
        functools.reduce(operator.iadd, t["us"], []),
    )
    inputs[route]["pack"] = pack
    core = {}
    for f, group in grouped().items():
        rows = [r for i, r in enumerate(group) if i % 10 != 4]
        features = [block_features(r["m"], r["n"], r["k"], f, SMS) for r in rows]
        coefficients = nonnegative_fit(features, [median(r["hot"]) for r in rows])
        # Retain only the launch and wave issue terms of the isolated hot probe.
        core[f] = [coefficients[0]]
        if f == "cutlass":
            core[f].extend(coefficients[2:4])
    return {"input": inputs, "core": core}


def nv_rows():
    for row in map(json.loads, (PROBES / "nvfp4.jsonl").read_text().splitlines()):
        yield tuple(row["shape"]), {k: median(v) for k, v in row["samples"].items()}


def held(shape):
    return shape[1] in (4095, 6144, 3072, 96)


def nv():
    samples = {key: [] for key in ["quant", "pad", "copy"]}
    for shape, r in nv_rows():
        if held(shape):
            continue
        m, n, k = shape
        samples["quant"].append((quant_features(m, k, L2), r["quant"]))
        for key, dim in [("pad", k), ("copy", n)]:
            if key in r:
                samples[key].append(([1, m * dim / 1e6], r[key]))
    return {"services": {k: nonnegative_fit(*zip(*rows)) for k, rows in samples.items()}}


def topology(branch, m, k):
    if branch == "token":
        return [("row", m, 256)]
    groups = ceil(k / 128)
    if k < 128:
        return [("reduce", 1, 64)] if m == 1 else [("reduce", m, 64), ("convert", ceil(m * k / 256), 128)]
    reduce = ("reduce", groups if m == 1 else ceil(m * groups / 8), 64)
    if k == 128:
        return [reduce, ("convert", m, 128)]
    nodes = [reduce, ("convert", ceil(m * k / 256), 128)]
    if m > 1:
        nodes.append(("transpose", ceil(m / 8), 32))
    return nodes


def records(name):
    return list(map(json.loads, (ROOT / "activation" / (name + ".jsonl")).read_text().splitlines()))


def multigroup(name):
    pairs = []
    for r in records(name):
        m, k = r["m"], r["k"]
        if m * k * 4 > L2 or (name == "cutlass" and (k <= 128 or k % 128)):
            continue
        launches = 1 + int(m > 1 or k == 128) + int(k > 128 and k % 128 != 0)
        pairs.append(((launches, ceil(m * ceil(k / 128) / SMS) * 128), median(r["chain"])))
    a, b = nonnegative_fit(*zip(*pairs))
    return {"launch_us": a, "elements_per_sm_us": 1 / b}


def activation():
    def samples(b):
        for r in records(b):
            m, k = r["m"], r["k"]
            if m * k * 4 <= SOURCE["l2_capacity_bytes"]:
                yield m, k, median(r["chain"]), [median(x["us"]) for x in r["nodes"]]

    token = []
    for m, k, y, _ in samples("token"):
        if m > 1:
            t, w = ceil(k / 1024), max(0, m / 148 - 1)
            token.append(([1, t, w, w * t], y))
    rates = {
        "token": dict(
            zip(
                ("launch_us", "tile_us", "row_wave_us", "tile_wave_us"),
                nonnegative_fit(*zip(*token)),
                strict=True,
            )
        )
    }
    pad = [r for r in samples("padded") if r[0] >= 32]
    rates["padded"] = {
        "launch_us": median(sum(nodes) for m, k, y, nodes in pad if m * ceil(k / 128) <= 148 * 8) / 3
    }
    for i, role in enumerate(("reduce", "convert", "transpose")):
        pairs = [([1, ceil(topology("padded", m, k)[i][1] / 148) - 1], nodes[i]) for m, k, y, nodes in pad]
        rates["padded"][role + "_wave_us"] = nonnegative_fit(*zip(*pairs))[1]
    single = {}
    for name, exact in (("short", False), ("exact", True)):
        rows = [
            r for b in ("single", "column") for r in samples(b) if r[0] >= 32 and (r[1] == 128) == exact
        ]
        latency = median(y for m, k, y, _ in rows if m <= 148) / 2
        pairs = [
            ([sum(ceil(blocks / 148) - 1 for _, blocks, _ in topology("single", m, k))], y - 2 * latency)
            for m, k, y, _ in rows
            if m > 1024
        ]
        single[name + "_us"] = latency
        single[name + "_wave_us"] = nonnegative_fit(*zip(*pairs))[0]
    rates["single"] = single
    assert all(x > 0 for r in rates.values() for x in r.values())
    return rates


def build(bandwidth):
    active = activation()
    rates = load(CONFIG / "rates.json")
    for dt, fit in zip(KINDS, [dynamic, block, nv]):
        names = {
            "fp8": ["fp8.json"],
            "fp8_block": [f.name for f in PROBES.glob("*_*.json")],
            "nvfp4": ["nvfp4.jsonl"],
        }[dt]
        from hashlib import sha256

        inputs = {name: sha256((PROBES / name).read_bytes()).hexdigest() for name in sorted(names)}
        if dt == "fp8":
            inputs["rotation.jsonl"] = sha256((ROOT / "rotation.jsonl").read_bytes()).hexdigest()
        p = dict(
            schema=SCHEMA,
            precision=dt,
            sms=SMS,
            protocol="six_weight_graph",
            sources={"probes": inputs, "bandwidth": bandwidth["profile_id"], "rates": digest(rates)},
            rates={d: v["fp4" if dt == "nvfp4" else "fp8"] for d, v in rates.items()},
            hbm=1000 * bandwidth["params"]["hbm_bytes_ns"],
            l2_bw=1000 * bandwidth["params"]["l2_bytes_ns"],
            **fit(),
        )
        if dt != "nvfp4":
            p["cache_policy"] = "streaming"
            if dt == "fp8":
                p["activation"] = active["token"]
                files = ["token"]
            else:
                p["activation"] = active["single"] | active["padded"]
                p["activation"]["padded_us"] = p["activation"].pop("launch_us")
                for route in ("deep", "cutlass"):
                    p["input"][route]["multigroup"] = multigroup(route)
                files = ["single", "column", "padded", "deep", "cutlass"]
            p["sources"]["activation"] = {n: digest(records(n)) for n in files}
        yield dt, p
