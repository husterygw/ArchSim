"""Single-weight projection calibration. Preserve the original component ID encoding."""

import gzip
import json
from hashlib import sha256
from math import isfinite
from statistics import median

from arch_sim.core.codec import load as read

from . import gemm

RAW = gemm.ROOT / "projection"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def digest(doc):
    return sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def nv_core():
    # Projection uses the compact 190-shape protocol, not the full Linear grid.
    with gzip.open(RAW / "nvfp4.json.gz") as f:
        samples = json.load(f)
    if len({tuple(row[0]) for row in samples}) != 190 or len(samples) != 190:
        raise ValueError("Incomplete NVFP4 projection controls")
    x, y = [], []
    for shape, hot, ring in samples:
        geom = gemm.geometry("nvfp4", *shape)
        for weights, timing in ((1, hot), (6, ring)):
            x.append(gemm.nv_features(geom, gemm.L2, weights))
            y.append(median(timing))
    return gemm.fit_core(x, y)


def build():
    base = read(RAW / "shared.json")
    probes = read(RAW / "probes.json")
    if (probes["device"], probes["vllm"]) != ("b200", "0.32.0"):
        raise ValueError("unexpected projection probe")
    p = base["parameters"]
    for dtype in ("bf16", "fp8_block"):
        rows = [r for r in probes["rows"] if r["dtype"] == dtype]
        if [(r["m"], r["n"], r["k"]) for r in rows] != [
            (16, 4096, 128),
            (16, 1024, 4096),
            (4096, 4096, 4096),
        ]:
            raise ValueError("incomplete projection calibration")
        short, long, square = [median(r["samples_us"]) for r in rows]
        slope = (long - short) / (4096 - 128)
        p[dtype + "_fill"] = short - slope * 128
        p[dtype + "_step"] = slope
        if dtype == "fp8_block":
            p[dtype] = 2 * 4096**3 / square
    # vLLM's unfused QuantFP8 followed by scale packing (MLA). This is
    # distinct from the packed-register kernel in the V4 worker.
    source = RAW / "quant.json"
    rows = {(a["m"], a["k"]): median(a["quant"]) for a in read(source)["rows"]}
    widths = (512, 1536, 4096, 8192, 16384)
    slope = median((rows[4096, k] - rows[32, k]) / ((4096 - 32) * k) for k in widths)
    p["quant_elements_us"] = 1 / slope
    p["quant_fill"] = median(rows[32, k] - 32 * k * slope for k in widths)
    setup, k_step, per_gflop = nv_core()[:3]
    p.update(nvfp4=1e9 / per_gflop, nvfp4_fill=setup, nvfp4_step=k_step / 1024)
    mx = read(RAW / "mx.json")
    if (mx["device"], mx["vllm"]) != (probes["device"], probes["vllm"]):
        raise ValueError("invalid MXFP8 probes")
    rates = {(r["m"], r["n"], r["k"]): median(r["samples_us"]) for r in mx["rows"] if r["dtype"] == "mxfp8"}
    fills = []
    for m, name in ((16, "mxfp8_short_step"), (128, "mxfp8_step")):
        # The CUTLASS 4x1 cluster occupies one or four waves here.
        slopes = []
        for n, waves in ((4096, 1), (16384, 4)):
            slope = (rates[m, n, 4096] - rates[m, n, 256]) / (4096 - 256)
            slopes.append(slope / waves)
            fills.append(rates[m, n, 256] - slope * 256)
        p[name] = median(slopes)
    # Check the independent half-wave probe before using occupancy scaling.
    half = (rates[16, 2048, 4096] - rates[16, 2048, 256]) / (4096 - 256)
    if not p["mxfp8_step"] <= half <= p["mxfp8_short_step"]:
        raise ValueError("invalid MXFP8 underfill response")
    p["mxfp8_fill"] = median(fills)
    sources = read(RAW / "sources.json")
    cache = read("data/sources/production/memory.json")["cache_miss"]
    p["cyclic_knee"] = next(x for x, y in zip(cache["ratios"], cache["fractions"], strict=True) if y >= 0.5)
    doc = {
        "sku": "b200",
        "sm": gemm.SMS,
        "l2_bytes": gemm.L2,
        "parameters": p,
        "sources": {
            "mx": sha(RAW / "mx.json"),
            "library": sources["library"],
            "shared": base["source"],
            "probes": sha(RAW / "probes.json"),
            "nvfp4": sources["nvfp4"],
            "quant": sha(source),
        },
    }
    return dict(doc, id=digest(doc))


def packed_rates():
    """Residual-free slopes for the two fused quantizers. Units are elements/us/SM."""
    with gzip.open(RAW / "worker.json.gz") as src:
        rows = json.load(src)
    rates = {}
    for dtype, signature in (
        ("fp8_block", "per_token_group_quant_8bit_packed_register_kernel"),
        ("nvfp4", "vllm::cvt_fp16_to_fp4"),
    ):
        times = {}
        for obs in rows[dtype]:
            m, _, k = obs["mnk"]
            q = obs["quant"]
            if (
                obs["dtype"] != dtype
                or signature not in q["kernel"]
                or q["sm_mhz"] != [1965, 1965]
                or len(q["samples_us"]) != 5
                or not all(isfinite(v) and v > 0 for v in q["samples_us"])
                or (m, k) in times
            ):
                raise ValueError("invalid packed quantization probe")
            times[m, k] = median(q["samples_us"])
        if len(times) != 76 or not all((m, k) in times for m in (768, 3072) for k in (7168, 16384)):
            raise ValueError("incomplete packed quantization grid")
        # Wide reductions saturate the grid. Differencing cancels graph launch and fill.
        slopes = [(times[3072, k] - times[768, k]) / ((3072 - 768) * k) for k in (7168, 16384)]
        if min(slopes) <= 0:
            raise ValueError("unresolved quantizer service")
        rates[dtype] = 1 / (gemm.SMS * median(slopes))
    return rates, digest(rows)
