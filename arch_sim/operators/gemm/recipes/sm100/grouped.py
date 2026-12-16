"""Grouped and split-K projection geometry and independent resource demands."""

from math import ceil

from arch_sim.core.physical import bandwidth, service_time, tensor_time

from .tiling import projection_work


def predict_projection(problem, profile):
    """Predict a single worker projection, including explicitly owned input work.

    V4 and Delta use resident, streaming or aggregate working-set traffic.
    V4.1 models its MXFP8 grid in its own resource program.
    """
    p = profile
    m, n, k = (problem.get(d) for d in "mnk")
    groups = problem.get("groups", 1)
    rows = problem.get("graph_m", m)
    dtype = problem.get("dtype", "bf16")
    out = problem.get("out_dtype", "bf16")
    cache = problem.get("cache", "working_set")
    quant = problem.get("activation", "prepared")
    if any(type(d) is not int or d <= 0 for d in (m, rows, n, k, groups)) or rows < m:
        raise ValueError("invalid projection geometry")
    if dtype not in ("bf16", "fp8_block", "nvfp4") or out not in ("bf16", "fp32"):
        raise ValueError("unsupported projection dtype")
    if quant not in ("prepared", "dynamic") or (dtype == "bf16" and quant != "prepared"):
        raise ValueError("invalid activation protocol")
    if cache not in ("resident", "streaming", "working_set"):
        raise ValueError("invalid cache protocol")
    if dtype != "bf16" and out != "bf16":
        raise ValueError("quantized projection requires BF16 output")
    if dtype == "fp8_block" and (k % 128 or n % 64):
        raise ValueError("requires aligned DeepGEMM block projection")
    if dtype == "nvfp4" and (k % 32 or n % 32):
        raise ValueError("requires aligned packed projection")
    if problem.get("pack_scales", False):
        raise ValueError("worker uses packed scales directly")
    r = p["parameters"]
    sm = p["sm"]
    g = projection_work(rows, n, k, dtype, groups, sm, 4 if out == "fp32" else 2)
    tm, tn, tiles = g.tm, g.tn, g.tiles
    # A narrow NVJet projection uses a split-K grid and a small reduction.
    narrow = dtype == "bf16" and n <= 64 and k >= 4096 and rows <= 256
    split = problem.get("split_k", 4 if narrow else 1)
    if type(split) is not int or not 1 <= split <= k:
        raise ValueError("invalid split K")
    ctas = tiles * split
    active = min(sm, ctas)
    # A persistent grid can hold more SMs than there are useful tiles.
    issued, act = g.issued, groups * rows * k
    a, w, output = g.activation + g.activation_scales, g.weight + g.weight_scales, g.output
    total = w + a + output
    working = problem.get("working_bytes", total)
    if type(working) is not int or working < w:
        raise ValueError("invalid weight working set")
    miss = float(cache == "streaming") if cache != "working_set" else max(0.0, 1 - p["l2_bytes"] / working)
    # All released working-set projections have individually reusable weights.

    def rate(level, count):
        return bandwidth(count, r[level + "_one"], r[level + "_peak"])

    stages = {}
    if quant == "dynamic":
        stages["activation_quant"] = r["launch"] + max(
            r["vector"], (2 * act + a) / rate("l2", min(sm, groups * rows * ceil(k / 128)))
        )
    demand = {
        "tensor": tensor_time(issued, sm, active, r[dtype]),
        "l2": total / rate("l2", active),
        "hbm": w * miss / rate("hbm", active),
    }
    fill = r[dtype + "_fill"]
    step = r[dtype + "_step"]
    demand["pipeline"] = ceil(k / split) * step
    stages["gemm"] = service_time(fill, demand)
    if split > 1:
        partials = 4 * groups * rows * n * split
        # Isolated narrow reductions can read hot partials. Streaming worker
        # dispatches use the separately measured split-K overhead.
        stages["reduction"] = r["launch"] + max(
            0.0 if narrow and cache != "streaming" else r["split_k"],
            (2 * partials + output) / rate("l2", active),
        )
    status = "estimated" if p["sku"] == "b200" else "scenario"
    return {
        "status": status,
        "sku": p["sku"],
        "profile_id": p["id"],
        "us": sum(stages.values()),
        "stages_us": stages,
        "resource_us": demand,
        "dominant": max(demand, key=demand.get),
        "schedule": (tn, tm, 128 if dtype != "bf16" else 64, 1, 1, 1, split),
        "issued_flops": issued,
        "weight_bytes": w,
        "activation_bytes": a,
        "output_bytes": output,
        "hbm_weight_bytes": w * miss,
        "ctas": ctas,
        "waves": ceil(ctas / sm),
    }
