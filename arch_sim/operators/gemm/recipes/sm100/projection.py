"""Streaming worker GEMM and strided head BMM. All service times are in µs."""

from math import ceil, gcd

from arch_sim.core.physical import bandwidth, tensor_time
from arch_sim.core.quantization import quantization

from .tiling import deep_layout, fp4_layout, projection_work


def packed_projection(plan, role, m, n, k, dtype, g, quantize):
    """Persistent, block-scaled single-weight GEMM. Operands are K-major."""
    r = plan.p["projection"]
    sm = plan.sm
    ratios = plan.ratio
    fp8 = dtype == "fp8_block"
    if fp8:
        tm, tn, cluster, swap = deep_layout(m, n, sm)
        # DeepGEMM describes one CTA tile. Its paired CTA multicasts one operand.
        if swap:
            tn *= cluster
        else:
            tm *= cluster
    else:
        # FlashInfer's MMA tile already covers both CTAs of a cooperative pair.
        tm, tn, cluster, swap = fp4_layout(m, n, k, sm)
    rows, cols = ceil(m / tm), ceil(n / tn)
    tiles = rows * cols
    workers = sm // cluster
    waves = ceil(tiles / workers)
    active = min(workers, tiles) * cluster
    issued = 2 * tm * tn * k * tiles

    def rate(tier, ctas):
        one = r[tier + "_one"]
        if tier == "l2":
            one *= plan.source_sms / sm
        return bandwidth(ctas, one, r[tier + "_peak"]) * ratios[tier]

    work = quantization("fp8_ue8m0" if fp8 else "nvfp4_swizzled", m, k)
    asc = ceil(m / 4) * 4 * ceil(k / 512) * 4 if fp8 else g.activation_scales
    wsc = n * ceil(k / 512) * 4 if fp8 else g.weight_scales
    if quantize:
        # A 128-thread FP8 block covers 16 scale groups. FP4
        # converts up to 8192 elements per CTA and iterates over padded rows.
        if fp8:
            rows_per_block = 2048 // gcd(k, 2048)
            blocks = ceil(m / rows_per_block) * (k * rows_per_block // 2048)
        else:
            blocks = min(4 * sm, ceil(m / 128) * 128 * ceil(k / 8192))
        count = min(sm, blocks)
        volume = work.input_bytes + work.payload_bytes + asc + work.global_bytes
        per_sm = plan.p["module"]["packed_rates"][dtype]
        # FP8 folds the group reduction and packed UE8M0 output into one kernel.
        plan.add(
            role + "_quant",
            r["launch"] + r["vector"] / ratios["clock"],
            {
                "scalar": work.elements / (per_sm * count * ratios["clock"]),
                "l2": volume / rate("l2", count),
                "hbm": max(0, volume - plan.capacity) / rate("hbm", count),
            },
            bytes=volume,
            quant_work=work.counts() | {"quant_scale_storage_bytes": asc},
            scale_groups=work.scale_bytes,
            grid_ctas=blocks,
        )

    a = g.activation + asc
    w = g.weight + wsc
    # Each cluster reads A per N tile and B per M tile. A repeated lookup
    # in L2 does not imply a fresh HBM scan of the same weight.
    reads = cols * a + rows * w
    hbm = w + max(0, a + g.output - plan.capacity)
    # A partial last wave still executes whole MMA tiles. Stores from earlier
    # waves can overlap the next wave, leaving one final drain.
    tail = tiles - (waves - 1) * workers
    drain = min(g.output, tail * tm * tn * 2)
    lanes = {
        "tensor": tensor_time(2 * tm * tn * k * waves, sm, cluster, r[dtype] * ratios[dtype]),
        "pipeline": k * r[dtype + "_step"] * waves / ratios["clock"],
        "l2": (reads + g.output - drain) / rate("l2", active),
        "hbm": hbm / rate("hbm", active),
    }
    plan.add(
        role,
        r[dtype + "_fill"] / ratios["clock"],
        lanes,
        mnk=[m, n, k],
        groups=1,
        dtype=dtype,
        ctas=sm if fp8 else active,
        active_ctas=active,
        cluster=cluster,
        swap_ab=swap,
        cluster_tile=[tm, tn],
        tiles=tiles,
        waves=waves,
        tail_clusters=tail,
        logical_flops=2 * m * n * k,
        issued_flops=issued,
        weight_bytes=g.weight,
        activation_bytes=g.activation,
        output_bytes=g.output,
        weight_scales=wsc,
        activation_scales=asc,
        scale_bytes=asc + wsc,
        bytes=a + w + g.output,
        l2_read_bytes=reads,
        hbm_bytes=hbm,
    )
    plan.add(role + "_drain", 0, {"l2": drain / rate("l2", tail * cluster)}, drain_bytes=drain)


def projection(plan, role, m, n, k, dtype="bf16", groups=1, quantize=True):
    r = plan.p["projection"]
    sm = plan.sm
    g = projection_work(m, n, k, dtype, groups, sm)
    if plan.phase == "prefill" and groups == 1 and dtype in ("fp8_block", "nvfp4"):
        return packed_projection(plan, role, m, n, k, dtype, g, quantize)
    tiles, issued = g.tiles, g.issued
    active = min(tiles, sm)
    a, out = groups * m * k, g.output
    ab, wb, asc, wsc = g.activation, g.weight, g.activation_scales, g.weight_scales
    total = ab + wb + asc + wsc + out

    def rate(tier, count):
        one = r[tier + "_one"] * plan.ratio[tier]
        if tier == "l2":
            one *= plan.source["num_sms"] / sm
        return bandwidth(count, one, r[tier + "_peak"] * plan.ratio[tier])

    custom = role == "output_proj" and dtype == "fp8_block" and plan.phase == "decode"
    if dtype != "bf16" and quantize:
        fmt = "fp8_ue8m0" if dtype == "fp8_block" else "nvfp4_swizzled"
        work = quantization(fmt, m, k, groups=groups)
        if custom:
            x, y = plan.p["module"]["output"]["quant"]
            quant = x + y * (2 * a + ab + asc) / 1e6 / plan.ratio["scalar"]
        else:
            quant = r["launch"] + max(
                r["vector"], (2 * a + ab + asc) / rate("l2", min(sm, groups * m * ceil(k / 128)))
            )
        plan.add(role + "_quant", quant, bytes=2 * a + ab + asc, quant_work=work.counts())
    lanes = {
        "tensor": tensor_time(issued, sm, active, r[dtype] * plan.ratio[dtype]),
        "l2": total / rate("l2", active),
        "hbm": (wb + wsc) / rate("hbm", active),
        "pipeline": k * r[dtype + "_step"] / plan.ratio["clock"],
    }
    fill = r[dtype + "_fill"]
    if custom:
        p = plan.p["module"]
        x, y = p["output"]["gemm"]
        fill = min(x, p["output_launch"])
        spill = (
            p["output"]["extra_cold_us"]
            if plan.capacity < min(plan.source["l2_capacity_bytes"], p["output"]["working_set_bytes"])
            else 0
        )
        lanes = {
            "streaming": (x - fill + spill) / plan.ratio["hbm"]
            + y * 2 * m * n * k / 1e12 / plan.ratio[dtype]
        }
    if groups > 1:
        lanes["bmm_io"] = max(0, total / r["hbm_peak"] / plan.ratio["hbm"] - fill)
    plan.add(
        role,
        fill,
        lanes,
        mnk=[m, n, k],
        groups=groups,
        dtype=dtype,
        ctas=tiles,
        waves=ceil(tiles / sm),
        logical_flops=2 * m * n * k * groups,
        issued_flops=issued,
        weight_bytes=wb,
        activation_bytes=ab,
        output_bytes=out,
        scale_bytes=asc + wsc,
        weight_scales=wsc,
        activation_scales=asc,
        bytes=total,
    )
