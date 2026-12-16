from arch_sim.core.plan import ComputePrecision, TaskProviderSpec
from arch_sim.core.validate import integer
from arch_sim.hardware.arch.sm100.instructions import MMA_BF16
from arch_sim.operators.common import Unsupported, amount, check_fields, divup, tensor
from arch_sim.operators.common.recipes.sm100.tiles import matmul
from arch_sim.operators.gemm import flops


def geometry(q, boundary, sm):
    check_fields(
        q, "m n k stages cache dtype layout output accumulator bias bm bn bk persistent group split_k"
    )
    m, n, k = (integer(q[key]) for key in "mnk")
    stages = integer(q["stages"])
    fixed = {
        "bm": 128,
        "bn": 64,
        "bk": 64,
        "persistent": False,
        "group": 1,
        "split_k": 1,
        "dtype": "bf16",
        "layout": "TN",
        "output": "bf16",
        "bias": False,
        "accumulator": "fp32",
    }
    if (
        boundary != "fixed"
        or any(q.get(key, v) != v for key, v in fixed.items())
        or k % 8
        or stages not in (2, 3)
    ):
        raise Unsupported("fixed BF16 TN requires aligned K, two or three stages, direct 128x64x64")
    cache = q.get("cache", "hot")
    if cache not in ("hot", "cold"):
        raise ValueError("invalid cache")
    mt, nt = divup(m, 128), divup(n, 64)
    tiles = mt * nt
    steps, issued, atoms = matmul(tiles, k)
    logical = flops(m, n, k)
    work = amount(
        logical,
        issued,
        padding_flops=issued - logical,
        issued_mma=atoms,
        ctas=tiles,
        waves=divup(tiles, sm),
        output_bytes=2 * m * n,
        a_requested_bytes=2 * m * k * nt,
        b_requested_bytes=2 * n * k * mt,
    )
    program = TaskProviderSpec(
        "gemm.raster",
        {
            "grid": [mt, nt],
            "tile": [128, 64, 64],
            "k_steps": steps,
            "stages": stages,
            "cache": cache,
            "sm_count": sm,
            "resident_limit": 1,
            "order": "m_then_n",
        },
    )
    return (
        work,
        program,
        (tensor("a", m, k), tensor("b", n, k), tensor("c", m, n)),
        ComputePrecision(MMA_BF16),
    )


REQUIRES = ("sm100.fixed", "tma", "tmem", "tcgen05")
