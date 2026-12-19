from functools import lru_cache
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


@lru_cache(maxsize=4096)
def deep_layout(m, n, sm):
    """SM100 K-major packed FP8. Select one layout per persistent grid."""
    # Direct MMA may multicast B across M. The transposed form instead
    # multicasts A across N. Only whole adjacent CTA pairs can cooperate.
    direct_m = 32 if m <= 32 else 64 if m <= 64 else 128
    direct = ((direct_m, size, False) for size in (16, *range(32, 257, 32)))
    swapped = ((size, 128, True) for size in range(16, 257, 16))

    def score(option):
        tm, tn, swap = option
        rows, cols = ceil(m / tm), ceil(n / tn)
        pair = (cols if swap else rows) % 2 == 0 and sm % 2 == 0
        waves = ceil(rows * cols / sm)
        return (waves > 1, not pair, waves, -rows * cols, tm + tn, tm * tn)

    tm, tn, swap = min((*direct, *swapped), key=score)
    cluster = 2 if sm % 2 == 0 and (ceil(n / tn) if swap else ceil(m / tm)) % 2 == 0 else 1
    return tm, tn, cluster, swap


@lru_cache(maxsize=4096)
def fp4_layout(m, n, k, sm):
    """Untuned FlashInfer SM100 tactic ranking. Scores select geometry only."""
    bucket = 1 << (m - 1).bit_length()
    best = 0
    for width in (8, 16, 32, 64, 128, 192, 256):
        for cluster in (1, 2) if width >= 64 and sm % 2 == 0 else (1,):
            for swap in (False, True):
                rows, cols = (n, bucket) if swap else (bucket, n)
                height = 128 * cluster
                tiles = ceil(rows / height) * ceil(cols / width)
                waves = ceil(tiles * cluster / sm)
                if width < 64 and cols > width:
                    continue
                # Rank by valid tile fraction and useful width per wave.
                score = rows * cols / (tiles * height * width) / (waves * width**0.5)
                if width > 128:
                    score *= 0.5 if k <= 1024 else 0.8 if k <= 2048 else 1
                if cluster == 2:
                    score *= 1.05 * (0.99 if rows > height else 1)
                if swap != (bucket <= 32 and n > bucket):
                    score *= 0.95
                if score > best:
                    best = score
                    layout = (width, height, cluster, True) if swap else (height, width, cluster, False)
    return layout


def packed_layout(dtype, m, n, k, sm):
    """Map the vendor layout to the complete MMA cluster output tile."""
    if dtype == "nvfp4":
        return fp4_layout(m, n, k, sm)
    tm, tn, cluster, swap = deep_layout(m, n, sm)
    if swap:
        tn *= cluster
    else:
        tm *= cluster
    return tm, tn, cluster, swap
