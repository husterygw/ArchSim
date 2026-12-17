"""FP32 sum reduction, warp exchanges and the partial-sum barrier."""

from math import ceil


def reduction(rows, width, threads, warp, *, warp_only=False):
    lanes = min(width, threads)
    warps = ceil(lanes / warp)
    steps = (min(warp, lanes) - 1).bit_length()
    inter = 0 if warp_only else (warps - 1).bit_length()
    return {
        "shuffle": rows * warp * (warps * steps + inter),
        "barrier": rows * warps * warp * 2 if inter else 0,
        "rsqrt": rows,
        "reduction_add": rows * (width - 1),
    }
