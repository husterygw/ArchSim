"""Prepare per-kernel inputs for the SM100 C++ window visitors."""

from math import log2


def coefficients(kernel, s):
    v = kernel.visitor
    if kernel.template == "dsa":
        for name in (
            "gather_bytes_ns",
            "sparse_tile",
            "sparse_shell",
            "sparse_fill",
            "ready_ns",
            "miss_ns",
            "scores_ns",
            "layout_extra",
        ):
            s[name]
        return {}
    if kernel.template == "nvjet":
        for name in (
            "ready_ns",
            "miss_ns",
            "packet_bytes_ns",
            "store_bytes_ns",
            "linear_store",
            "dual_overlap",
        ):
            s[name]
        return {
            "burst": s.time("tensor", 4194304 / s.peak),
            "mma": s.time("tensor", 4194304 / s["tensor_flops_ns"]),
        }
    if kernel.template in ("gate", "down"):
        for name in ("ready_ns", "miss_ns", "tensor_flops_ns"):
            s[name]
        return {"height": v.height, "depth": v.depth}
    s["write_bytes_ns"]
    if kernel.template in ("decode", "prefill"):
        a = v.a
        decode = a["route"] == "decode"
        prefix = a["route"] + "_"
        bq, bk = a["tile"]
        group = a["q_heads"] // a["kv_heads"]
        ratio = group if decode else 1
        online = s[prefix + "online"]
        if ratio > 1:
            online += (s["wide_online"] - online) * log2(ratio) / 5
        elements = (ratio if decode else bq) * bk
        exp = elements * s["exp2_ns"]
        alu = elements * 3 * s["alu_ns"]
        return {
            "group": group,
            "ratio": ratio,
            "bk": bk,
            "mma": s["tc_ns"] * (2 * bq * bk * 128 / 1048576),
            "latency": s["cp_latency" if decode else "s3_ready"],
            "cold": s["cp_miss" if decode else "s3_miss"],
            "sync": s[prefix + "pv_sync"],
            "barrier": s[prefix + "barrier"],
            "reduce": max(0.0, online - exp - alu),
            "first_miss": s.p[prefix + "first_miss"],
            "exp": exp,
            "alu": alu,
            "pressure": 0 if decode else s["prefill_pressure"],
            "skew": s["prefill_skew"] if not decode and len(set(a["kv_steps"])) > 1 else 0,
        }
    prefix = f"s{v.stages}_"
    group = "grouped_" if v.grouped else prefix
    for name in ("tc_ns", "scalar_store", "masked_store"):
        s[name]
    if v.stages == 2:
        s["stream_bytes_ns"]
    return {
        "depth": v.stages,
        "ready": s[prefix + "ready"],
        "miss": s[prefix + "miss"],
        "wait": s[group + "wait"],
        "issue": s[group + "issue"],
        "refill": 0 if v.grouped else s[prefix + "refill"],
        "readout": s["grouped_readout" if v.grouped else "readout"],
        "visitor": s["visit"] + v.levels * s["lookup"] if v.grouped else 0,
    }
