from math import ceil

from arch_sim.core.physical import Projection


def projection_work(rows, n, k, dtype, groups, sm, out_bytes=2):
    tm = 128 if dtype == "mxfp8" else min(128, max(8, 1 << (rows - 1).bit_length()))
    tn = 64 if dtype == "bf16" and rows <= 64 else 128
    if dtype == "fp8_block" and ceil(n / tn) * groups * ceil(rows / tm) < sm:
        tn = 64
    tiles = ceil(rows / tm) * ceil(n / tn) * groups
    a, w = groups * rows * k, groups * n * k
    if dtype == "bf16":
        a, w, sa, sw = 2 * a, 2 * w, 0, 0
    elif dtype == "fp8_block":
        sa, sw = a // 128, groups * ceil(n / 128) * (k // 128)
    elif dtype == "mxfp8":
        sa, sw = a // 32, w // 32
    elif dtype == "nvfp4":
        a, w = a // 2, w // 2
        sa, sw = (groups * ceil(x / 128) * 128 * ceil(k / 64) * 4 for x in (rows, n))
    else:
        raise ValueError("unknown projection format")
    return Projection(
        tm, tn, tiles, 2 * tiles * tm * min(n, tn) * k, a, w, sa, sw, groups * rows * n * out_bytes
    )
