"""SM100 six-weight Linear. Cluster waves and independent resource lanes in us."""

from bisect import bisect_left
from math import ceil

from arch_sim.core.physical import bandwidth, streaming_miss, tensor_time
from arch_sim.core.quantization import linear_quantization
from arch_sim.core.scaling import DeviceScaling
from arch_sim.hardware.calibration import auxiliary_bandwidth
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.common import Unsupported

from .activation import activation
from .tiling import packed_layout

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
    resources = scale.resources(d)
    rates = p["rates"]
    base = rates["b200"]
    target = scale.peak(rates)
    return {
        "sm": d["num_sms"],
        "source_sms": p["sms"],
        "l2": d["l2_capacity_bytes"],
        "tensor": target / base * factor,
        "copy": resources["copy"] * factor,
        "scalar": resources["scalar"] * factor,
        "l2_rate": resources["l2"] * factor,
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
        "l2": volume / (l2_bw * supply["l2_rate"]),
        "hbm": volume / (supply["aux_hbm"] * supply["hbm"]) if volume > supply["l2"] else 0.0,
    }
    launch_us = launches * params["launch_us"] / clock
    g["quant_service"] = {"launches": launches, "groups": groups, "setup_us": launch_us, "lanes_us": times}
    return launch_us + max(times.values())


def matrix_layout(dt, g, sm):
    f = g["family"]
    m, n, k = g["m"], g["pn"], g["pk"]
    swap = False
    bk = 128
    if dt == "fp8":
        tm, tn, bk, c = TILES[f]
        swap = f.startswith("swap")
    elif f in ("cute", "deep"):
        tm, tn, c, swap = packed_layout(dt, m, n, k, sm)
    else:
        tm, tn, c = (64 if m <= 64 else 128, 128, 1)
    if sm < c:
        raise Unsupported("cluster exceeds device")
    return tm, tn, bk, c, swap


def matrix(p, g, s, miss, used):
    dt, f = p["precision"], g["family"]
    m, n, k = g["m"], g["pn"], g["pk"]
    sm = s["sm"]
    key = "nvfp4" if dt == "nvfp4" else "fp8_block"
    rates = p["projection"]
    tm, tn, bk, c, swap = matrix_layout(dt, g, sm)
    rows, cols = ceil(m / tm), ceil(n / tn)
    tiles = rows * cols
    waves = ceil(tiles / (sm // c))
    active = min(sm, tiles * c)
    steps = ceil(k / bk)
    a, w = g["activation"], g["weight"]
    sa, sw = g["activation_scale"], g["weight_scale"]
    out = g["output"]
    # The two N partitions of a 256x256 CUTLASS cluster issue separate A reads.
    copies = cols * (2 if f == "direct256" else 1)
    scales = sa * copies + sw * rows
    load = a * copies + w * rows + scales + (0 if dt == "fp8" else out)
    dram = (a + w + sa + sw + out) * miss
    copy_sm = s["copy"] * s["source_sms"] / sm
    used.update(
        [("projection", key), ("projection", "l2_one"), ("projection", "hbm_one"), ("hbm", 0), ("l2", 0)]
    )
    if dt == "nvfp4":
        # Only the first outstanding TMA cannot be overlapped by earlier MMA.
        # Use the measured cold minus hot readiness delta, not a fitted mask.
        setup = rates[key + "_fill"] / s["clock"]
        if miss:
            g["first_miss_us"] = miss * p["miss_ns"] / 1000 / copy_sm
            setup += g["first_miss_us"]
            used.add(("miss_ns",))
        used.add(("projection", key + "_fill"))
    else:
        setup = p["core"][f][0] / s["clock"]
        used.add(("core", f, 0))
    if dt == "fp8":
        issue = max(1, tiles * c / sm) * steps * p["core"][f][1]
        used.add(("core", f, 1))
    elif f == "cutlass":
        _, start, interval = p["core"][f]
        issue = max(1, tiles / sm) * (start + steps * interval)
        used.update([("core", f, 1), ("core", f, 2)])
    else:
        issue = k * rates[key + "_step"] * waves
        used.add(("projection", key + "_step"))
    g.update(
        tile=[tm, tn, bk],
        cluster_ctas=c,
        swap_ab=swap,
        blocks=tiles * c,
        active_ctas=active,
        steps=steps,
        waves=waves,
        issued_flops=2 * tm * tn * k * tiles,
        scale_delivery_bytes=scales,
        l2_bytes=load,
        dram_bytes=dram,
    )
    return setup, {
        "tensor": tensor_time(2 * tm * tn * k * waves, sm, c, rates[key] * s["tensor"]),
        "issue": issue / s["quant_clock"],
        "copy": load / (active * rates["l2_one"] * copy_sm),
        "l2": load / (p["l2_bw"] * s["l2_rate"]),
        "hbm": dram / bandwidth(active, rates["hbm_one"] * copy_sm, p["hbm"] * s["hbm"]),
    }


def schedule(p, shape, s, weights=6, *, prepared=None, detail=True):
    dt = p["precision"]
    m, n, k = shape
    g = prepared if prepared is not None else geometry(dt, m, n, k)
    f, pn, pk = g["family"], g["pn"], g["pk"]
    l2, hbm, local = s["l2"], s["hbm"], s["copy"]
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
        quant = dot(
            "quant", c["quant"], [1 / s["clock"], x[1] / s["scalar"], x[2] / s["scalar"], x[3] / hbm]
        )
        if k != pk:
            pad = {"copy": dot("pad", c["pad"], [1 / s["clock"], m * k / 1e6 / local])}
        miss = min(1, max(0, (weights * w + a + out) / l2 - 0.5))
    else:
        miss = miss_for(weights)
        if dt == "fp8":
            quant = activation(p, g, s, used)
        else:
            t = p["input"]["deep" if f == "deep" else "cutlass"]
            if k > 128 and k % 128 == 0:
                used.update(("quant", key) for key in t["multigroup"])
                quant = multigroup(g, t["multigroup"], p["l2_bw"], s)
            else:
                quant = activation(p, g, s, used)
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
    setup, lanes = matrix(p, g, s, miss, used)
    stages["gemm_setup"] = {"setup": setup}
    stages["scaled_gemm"] = lanes
    if dt == "fp8":
        # CUTLASS token scaling and the final BF16 store follow the MMA stream.
        stages["epilogue"] = {"output": out / (p["hbm"] * local)}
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
