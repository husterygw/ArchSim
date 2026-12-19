"""Per-kernel logical operations, adapted from MoeSim's auxiliary service model."""

from math import ceil

from ...core.quantization import quantization
from ..common import Unsupported as UnsupportedKernel

MXFP4 = "mxfp4_mxfp8"


FORMATS = {"fp8": "fp8_static", "fp8_block": "fp8_block", "nvfp4": "nvfp4_linear", MXFP4: "mxfp8"}


def activation_bytes(precision, rows, k):
    if precision == "bf16":
        return 2 * rows * k
    return quantization(FORMATS[precision], rows, k).encoded_bytes


def demand(c, hist, kind, symbol):
    """Logical per-kernel work, not hardware counter transactions."""
    p, t, h, i = (c[k] for k in ("precision", "num_tokens", "hidden_size", "inter_size"))
    total, k = c.get("global_num_experts", c["num_experts"]), c["topk"]
    a = sum(hist)
    family = kind
    ops = {}
    detail = {}
    if kind == "routing":
        local = p == MXFP4 or c.get("implementation") == "modular"
        if symbol.endswith("routingInitExpertCounts"):
            family = "init_counts"
            load, store = 0, 4 * total
        elif local:
            # Top-k has already been computed outside the expert boundary.
            family = "index"
            load, store = 8 * t * k, 8 * a + 4 * total
            ops["atomic"] = a
        else:
            coop = "CoopKernel" in symbol
            scores = "ScoresKernel" in symbol
            family = "prefix" if coop else "scores" if scores else "select"
            load = 8 * t * k if coop else 4 * t * total
            store = 8 * a
            if not coop:
                ops["reduce"] = t * total * k
            ops["atomic"] = t * k
    elif kind == "routing_workspace":
        load, store = 0, 4 * (total + a)
    elif kind in ("input_quantization", "activation_and_quantization"):
        fused = kind == "activation_and_quantization"
        rows, n = (a, i) if fused else (t, h)
        work = quantization(FORMATS[p], rows, n, fused=fused)
        detail["quant_work"] = work.counts()
        elems = work.elements
        load, store = work.input_bytes, work.encoded_bytes
        if fused:
            family = "swiglu_quant"
            ops.update(exp2=elems, fma=2 * elems)
        else:
            family = "group_quant" if p == "fp8_block" else "pack"
        ops["convert"] = elems
        if p in ("fp8_block", "nvfp4"):
            ops["reduce"] = elems
    elif kind == "weighted_combine":
        family = "vector_sum" if "VecLoad" in symbol else "sum"
        load, store = 2 * a * h + 8 * a, 2 * t * h
        ops["fma"] = a * h
    else:
        raise UnsupportedKernel("no service for " + kind)

    items = {"scores": t, "group_quant": t * h, "swiglu_quant": t * k * i}.get(family, 0)
    return {
        **detail,
        "items": items,
        "family": family,
        "read_bytes": load,
        "write_bytes": store,
        "operations": ops,
    }


def service(c, h, stage, s, p, used):
    work = demand(c, h, stage.kind, stage.symbol)
    family = work["family"]
    setup = "elementwise" if stage.kind in ("routing_workspace", "input_quantization") else "collective"
    used.add("aux.setup." + setup)

    def units(x):
        return 256 * ceil(x / (256 * s["sm"]))

    lanes = {"memory": (work["read_bytes"] + work["write_bytes"]) / s["memory"]}
    used.add("hbm.peak")
    for kind, v in work["operations"].items():
        rate = s["sfu"] if kind == "exp2" else s["scalar"]
        lanes[kind] = units(v) / p["rates_per_sm"][kind] / rate
        used.add("aux.rate." + kind)
    if family in p["per_sm_us"]:
        n = work["items"]
        lanes["dependency"] = units(n) * p["per_sm_us"][family] / s["scalar"]
        used.add("aux.dependency." + family)
    start = p["setup_us"][setup] / s["aux"]
    return dict(work, stage=stage.kind, lanes=lanes, setup=start, us=start + max(lanes.values()))
