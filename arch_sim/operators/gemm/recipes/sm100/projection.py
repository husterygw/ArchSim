"""Streaming worker GEMM and strided head BMM. All service times are in µs."""

from math import ceil

from arch_sim.core.physical import bandwidth, tensor_time
from arch_sim.core.quantization import quantization
from arch_sim.hardware.registry import source_spec

from .tiling import projection_work


def projection(plan, role, m, n, k, dtype="bf16", groups=1, quantize=True):
    r = plan.p["projection"]
    sm = plan.sm
    g = projection_work(m, n, k, dtype, groups, sm)
    tiles, issued = g.tiles, g.issued
    active = min(tiles, sm)
    a, out = groups * m * k, g.output
    ab, wb, asc, wsc = g.activation, g.weight, g.activation_scales, g.weight_scales
    total = ab + wb + asc + wsc + out

    def rate(tier, count):
        one = r[tier + "_one"] * plan.ratio[tier]
        if tier == "l2":
            one *= source_spec()["num_sms"] / sm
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
            if plan.capacity < min(source_spec()["l2_capacity_bytes"], p["output"]["working_set_bytes"])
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
