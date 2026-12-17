"""Batch-specific resource demands on the audited worker graph, before event binding."""

from math import ceil

from arch_sim.core.scaling import DeviceScaling
from arch_sim.operators.attention.layouts import LINEAR
from arch_sim.operators.gemm.recipes.sm100.grouped import predict_projection

from .families.compile import compile_work as baseline
from .families.compile import components


def fp8_tiles(m, n):
    # Audited SM100 DeepGEMM dispatch for the five worker projection shapes.
    if n == 32768:
        return max(32, 1 << (m - 1).bit_length()), 224
    if n in (1024, 8192):
        return 16 * ceil(m / 32), 128
    return (32 if n == 4096 and m > 64 else 16), 128


def v4_demands(w, m, p, env, clock, params):
    gemm = env.profiles["projection"]
    sm = gemm["sm"]
    r = gemm["parameters"]
    csa = w["variant"] == "csa"
    # The Q/KV insertion uses 8 warps per block. Inverse RoPE launches one
    # warp per head and per padded token, with at least four rows.
    grid = {"window_update": ceil(65 * m / 8), "inverse_rope": 64 * max(4, m)}
    stage = {
        k: r["launch"] + r["vector"] + ceil(ctas / sm) * params[k + "_wave_us"] / clock
        for k, ctas in grid.items()
    }
    order = ("input_qkv", "query_projection", "grouped_projection", "output_projection")
    weights = 0
    intermediate = 0
    projections = {}
    for name in order + (("index_query", "main_gate", "index_gate", "index_weight") if csa else ()):
        groups = 8 if name == "grouped_projection" else 1
        dtype, n, k = LINEAR.get(name, ("fp8_block", 1024, 4096))
        dynamic = dtype == "fp8_block" and groups == 1
        info = predict_projection(
            {
                "m": m,
                "n": n,
                "k": k,
                "dtype": dtype,
                "groups": groups,
                "cache": "resident",
                "activation": "dynamic" if dynamic else "prepared",
                "out_dtype": "fp32" if name.endswith("_gate") else "bf16",
                "split_k": 4 if dtype == "bf16" and n <= 512 else 1,
            },
            gemm,
        )
        weights += info["weight_bytes"]
        intermediate += info["activation_bytes"] + info["output_bytes"]
        projections[name] = {
            key: info[key]
            for key in (
                "issued_flops",
                "ctas",
                "waves",
                "resource_us",
                "weight_bytes",
                "activation_bytes",
                "output_bytes",
            )
        }
        if not dynamic and groups == 1:
            continue
        # A is loaded per N tile, B per M tile. These are L2 requests,
        # not independent HBM refills. DeepGEMM uses a persistent grid.
        tm, tn = fp8_tiles(m, n)
        rows, cols = ceil(m / tm), ceil(n / tn)
        tiles = groups * rows * cols
        active = min(sm, tiles)
        volume = rows * info["weight_bytes"] + cols * info["activation_bytes"]
        issued = 2 * tiles * tm * tn * k
        demand = {
            "tensor": issued * sm / (active * r["fp8_block"]),
            "l2": volume / min(active * r["l2_one"], r["l2_peak"]),
            "pipeline": k * r["fp8_block_step"],
        }
        projections[name].update(
            issued_flops=issued,
            ctas=sm,
            tiles=tiles,
            tile=[tm, tn, 128],
            waves=ceil(tiles / sm),
            l2_read_bytes=volume,
            resource_us=demand,
        )
        # Packed scale production and MM output drain are ordered. The K
        # mainloop can hide weight loads, but not the final store.
        # Absmax reduction and conversion share a launch. Only one scale per
        # 128 elements is materialized, already included in activation_bytes.
        quant = (
            (r["launch"] + 2 * r["vector"] + (2 * m * k + info["activation_bytes"]) / r["l2_peak"])
            if dynamic
            else 0
        )
        drain = info["output_bytes"] / min(active * r["l2_one"], r["l2_peak"])
        stage[name] = r["fp8_block_fill"] + max(demand.values()) + quant + drain
    # Steady-state cyclic scan. Model competing cache lines using the
    # L2 capacity as the half-miss working set. Charge the refill once, not per tile.
    kv = 584 * sum(
        min(a.get("past_tokens", 0) + 1, 128) + (min((a.get("past_tokens", 0) + 1) // 4, 512) if csa else 0)
        for a in w["requests"]
    )
    working = weights + intermediate + kv
    fraction = working / (working + gemm["l2_bytes"])
    for name in ("query_projection", "index_query", "grouped_projection", "output_projection"):
        if name in stage:
            stage[name] += (
                (
                    projections[name]["weight_bytes"]
                    + projections[name]["activation_bytes"]
                    + projections[name]["output_bytes"]
                )
                * fraction
                / r["hbm_peak"]
            )
    if csa:
        # One unsplit gate at M=1 vs a four-way dispatch on the other
        # small power-of-two captures. The grid decides if fan-out fits.
        launches = params["auxiliary_grids"][str(m)]
        grid["auxiliary"] = launches
        stage["input_resource_wait"] = r["join"] * (1 if sum(launches) <= sm else len(launches))
    return stage, {
        "ctas": grid,
        "projection": projections,
        "working_bytes": working,
        "refill_fraction": fraction,
        "kv_bytes": kv,
    }


def apply_batch(w, b, p, source, d, *, prepared=None):
    result, raw = baseline(w, b, p, source, d, prepared=prepared)
    if b != "module" or w["family"] != "deepseek_v4" or "v4" not in p.get("batch", {}):
        return result, raw
    _, env = prepared or components(p, w["family"], source, d)
    clock = DeviceScaling.between(d, source).clock
    m = result["graph_batch"]
    demands, detail = v4_demands(w, m, result, env, clock, p["batch"]["v4"])
    ends = []
    nodes = []
    times = {}
    for name, ns, parents in raw:
        start = max((ends[i] for i in parents), default=0.0)
        if name in demands:
            ns = demands.pop(name) * 1000
        ends.append(start + ns)
        nodes.append((name, ns, parents))
        times[name] = (start / 1000, ends[-1] / 1000)
    if demands:
        raise ValueError("unknown batch service")
    result["latency_us"] = max(ends) / 1000
    result["batch_resources"] = dict(
        detail, logical_rows=len(w["requests"]), issued_rows=m, padding=m - len(w["requests"])
    )
    result.pop("trace", None)
    stages = result["stages_us"]
    stages.update({k: ns / 1000 for k, ns, _ in nodes if k in stages})
    result["service_us"].update(
        input_projection=times["rmsnorm"][0],
        prepare=times["inverse_rope"][0] - result["service_us"]["core"] - times["rmsnorm"][1],
        output_projection=result["latency_us"] - times["inverse_rope"][0],
    )
    return result, nodes
