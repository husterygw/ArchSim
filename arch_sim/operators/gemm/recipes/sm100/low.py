"""SM100 six-weight linear. Geometry and primitive services, in bytes and us.

The hot prequantized kernel is a single measured cohort. Its TMA, MMA and
epilogue cannot be charged a second time. Independent roofs compete with it.
"""

from bisect import bisect_left
from math import ceil

from arch_sim.core.physical import streaming_miss
from arch_sim.core.quantization import linear_quantization
from arch_sim.core.scaling import DeviceScaling
from arch_sim.hardware.calibration import auxiliary_bandwidth
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.common import Unsupported

from .activation import activation

KINDS = ("fp8", "fp8_block", "nvfp4")
SCHEMA = "b200.production.low.1"


def align(x, q):
    return ((x + q - 1) // q) * q


def family(dt, m, n, k):
    if dt == "nvfp4":
        if k % 16:
            raise Unsupported("incomplete NVFP4 scale group")
        return "cute"
    if dt == "fp8_block":
        if not (n % 64 or k % 128):
            return "deep"
        if not (n % 16 or k % 16):
            return "cutlass_scalar" if max(k, n) <= 128 else "cutlass"
        if max(k, n) <= 128:
            return "triton"
        raise Unsupported("block fallback requires scalar broadcast")
    if dt != "fp8":
        raise Unsupported("unknown precision")
    if m <= 16:
        return "swap32"
    if m == 64 and align(k, 16) < 4096:
        return "direct64"
    if m <= 64:
        return "swap64"
    if m <= 256:
        return "direct128"
    return "direct256"


TILES = {
    "swap32": (32, 256, 128, 4),
    "direct64": (64, 64, 128, 1),
    "swap64": (64, 256, 256, 4),
    "direct128": (128, 128, 128, 2),
    "direct256": (256, 256, 128, 4),
}


def geometry(dt, m, n, k):
    f = family(dt, m, n, k)
    q = {"nvfp4": 32, "fp8": 16, "fp8_block": 1}[dt]
    pn, pk = align(n, q), align(k, q)
    work = linear_quantization(dt, {"m": m, "k": k, "family": f})
    sa = work.packed_storage_bytes or work.scale_storage_bytes
    if dt == "nvfp4":
        a, w = m * pk // 2, pn * pk // 2
        sw = align(pn, 128) * align(pk, 64) // 16
    else:
        a, w = m * pk, pn * pk
        if dt == "fp8":
            sw = 4
        elif f == "deep":
            sw = align(n, 4) * align(k, 512) // 128
        else:
            sw = ceil(n / 128) * ceil(k / 128) * 4
    return {
        "family": f,
        "m": m,
        "n": n,
        "k": k,
        "pn": pn,
        "pk": pk,
        "activation": a,
        "weight": w,
        "activation_scale": sa,
        "weight_scale": sw,
        "output": 2 * m * pn,
    }


def dynamic_features(g, sm, miss):
    """One initial K path, additional waves and the exposed fraction of refill."""
    m, n, k = g["m"], g["pn"], g["pk"]
    tm, tn, bk, ctas = TILES[g["family"]]
    blocks = ceil(m / tm) * ceil(n / tn) * ctas
    steps = ceil(k / bk)
    g.update(blocks=blocks, steps=steps, cluster_ctas=ctas, tile=[tm, tn, bk])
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


def quant_features(m, k, l2):
    return [1, m / 1024, m * k / 1e6, max(0, m * k * 2.5625 - l2) / 1e6]


def axes(x, grid, clamp=False):
    i = bisect_left(grid, x)
    if i == 0 or (i == len(grid) and (clamp or i == 1)):
        return [(max(i - 1, 0), 1)]
    i = min(i, len(grid) - 1)
    if x == grid[i]:
        return [(i, 1)]
    r = (x - grid[i - 1]) / (grid[i] - grid[i - 1])
    return [(i - 1, 1 - r), (i, r)]


def surface(t, m, k, used, label):
    def row(j):
        entries = axes(m, t["rows"])
        used.update((label, j, i) for i, _ in entries)
        v = t["us"][j]
        y = sum(v[i] * w for i, w in entries)
        return max(y, v[-1]) if m > t["rows"][-1] else y

    values = [(row(i), w) for i, w in axes(k, t["widths"])]
    y = sum(a * b for a, b in values)
    return max(0, y, values[-1][0] if k > t["widths"][-1] else 0)


def layout(m):
    return "single" if m == 1 else "strided" if m % 4 else "aligned"


def supply(p, d, factor=1.0):
    scale = DeviceScaling.between(d, source_spec())
    rates = p["rates"]
    base = rates["b200"]
    target = scale.peak(rates)
    return {
        "sm": d["num_sms"],
        "source_sms": p["sms"],
        "l2": d["l2_capacity_bytes"],
        "tensor": target / base * factor,
        "local": scale.sms * factor,
        "hbm": scale.hbm * factor,
        "peak": target * factor / 1e6,
        "clock": factor,
        "quant_clock": scale.clock * factor,
        "aux_hbm": p.get("aux_hbm") or auxiliary_bandwidth(),
    }


def multigroup(g, params, l2_bw, supply):
    """Triton group reduction and column-major scale conversion, before packing."""
    m, k = g["m"], g["k"]
    sm, clock = supply["sm"], supply["quant_clock"]
    groups = m * (k // 128)
    launches = 1 + int(m > 1)
    work = linear_quantization("fp8_block", g)
    volume = work.input_bytes + work.encoded_bytes
    per_sm = params["elements_per_sm_us"] * clock
    times = {
        "reduction": ceil(groups / sm) * 128 / per_sm,
        "conversion": ceil(work.elements / sm) / per_sm,
        "l2": volume / (l2_bw * (sm / supply["source_sms"]) * clock),
        "hbm": volume / (supply["aux_hbm"] * supply["hbm"]) if volume > supply["l2"] else 0.0,
    }
    launch_us = launches * params["launch_us"] / clock
    g["quant_service"] = {"launches": launches, "groups": groups, "setup_us": launch_us, "lanes_us": times}
    return launch_us + max(times.values())


def schedule(p, shape, s, weights=6, *, prepared=None, detail=True):
    dt = p["precision"]
    m, n, k = shape
    g = prepared if prepared is not None else geometry(dt, m, n, k)
    f, pn, pk = g["family"], g["pn"], g["pk"]
    l2, sm, hbm, tc, local = s["l2"], s["sm"], s["hbm"], s["tensor"], s["local"]
    per_sm = tc * p["sms"] / sm
    a = g["activation"] + g["activation_scale"]
    w = g["weight"] + g["weight_scale"]
    out = g["output"]
    used = set()
    stages = {}

    def dot(label, coefs, features):
        used.update((label, i) for i, _ in enumerate(coefs))
        return sum(c * x for c, x in zip(coefs, features, strict=True))

    def copy(size):
        table = p["copy"]
        pts = axes(size, table["elements"])
        used.update(("copy", i) for i, _ in pts)
        return max(0, sum(table["us"][i] * x for i, x in pts)) / local

    def miss_for(count):
        if p["cache_policy"] != "streaming":
            raise ValueError("expected streaming weights")
        return streaming_miss(count * w + a + out + 2 * m * k, l2)

    if dt == "nvfp4":
        c = p["services"]
        x = quant_features(m, k, l2)
        quant = dot("quant", c["quant"], [1 / s["clock"], x[1] / local, x[2] / local, x[3] / hbm])
        if k != pk:
            pad = {"copy": dot("pad", c["pad"], [1 / s["clock"], m * k / 1e6 / local])}
        x = nv_features(g, l2, weights)
        miss = x[4] * 1e6 / w
        b = c["core"]
        used.update(("core", i) for i in range(6))
        setup = b[0] / s["clock"] + x[1] * b[1] / per_sm
        lanes = {"mma": b[2] * x[2] / tc, "data": b[3] * x[3] / local + (b[4] * x[4] + b[5] * x[5]) / hbm}
    else:
        miss = miss_for(weights)
        if dt == "fp8":
            quant = activation(p, g, s, used)
            x = dynamic_features(g, sm, miss)
            coeff = p["core"][f]
            setup = coeff[0] / s["clock"]
            scales = [s["clock"], per_sm, s["clock"], per_sm, local, hbm, local]
            total = dot("core", coeff, [v / rate for v, rate in zip(x, scales)])
            lanes = {"rotating_panel": max(0, total - setup)}
        else:
            t = p["input"]["deep" if f == "deep" else "cutlass"]
            if k > 128 and k % 128 == 0:
                used.update(("quant", key) for key in t["multigroup"])
                quant = multigroup(g, t["multigroup"], p["l2_bw"], s)
            else:
                quant = activation(p, g, s, used)
            b = p["core"][f]
            x = block_features(m, n, k, f, sm)
            c = b["coefficients"]
            setup = c[0] / s["clock"]
            scales = [s["clock"], per_sm, s["clock"], per_sm, local, local, local, tc]
            hot = dot("core", c, [a / b for a, b in zip(x, scales)])
            used.add(("cold", 0))
            cold = b["cold"] * (m + n) * k * max(0, miss - miss_for(1)) / hbm
            lanes = {"hot_plus_refill": hot - setup + cold}
    stages["activation_quant"] = {"quant": quant}
    if dt == "nvfp4" and k != pk:
        stages["input_pad"] = pad
    if f == "deep":
        pack = t["pack"][layout(m)]
        time = (
            dot("pack", pack, [1, m * ceil(k / 128) / 1e6])
            if isinstance(pack, list)
            else surface(pack, m, k, used, "pack")
        )
        stages["scale_packing"] = {"pack": time / local}
    if dt == "fp8" and pk != k:
        stages["pad_zero"] = {"copy": copy(m * pk)}
        stages["pad_copy"] = {"copy": copy(m * k)}
    stages["gemm_setup"] = {"setup": setup}
    # All lower bounds overlap the hot cohort. HBM miss is a footprint estimate.
    used.update([("hbm", 0), ("l2", 0)])
    lanes.update(
        hbm=(a + w + out) * miss / (p["hbm"] * hbm),
        l2=(a + w + out) / (p["l2_bw"] * local),
        tensor_floor=2 * m * pn * pk / s["peak"],
    )
    stages["scaled_gemm"] = lanes
    if n != pn and m > 1:
        stages["output_copy"] = {
            "copy": copy(m * n)
            if dt == "fp8"
            else dot("copy", c["copy"], [1 / s["clock"], m * n / 1e6 / local])
        }
    if not detail:
        return g, stages
    g.update(
        miss_fraction=miss,
        core_bytes=a + w + out,
        parameters=len(used),
        parameter_keys=[".".join(map(str, key)) for key in sorted(used)],
    )
    return g, stages


def elapsed(stages):
    return sum(max(v.values()) for v in stages.values())
