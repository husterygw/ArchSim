"""Common physical demands. Sizes are bytes, throughput is per µs and times are µs."""

from dataclasses import dataclass
from math import ceil


def streaming_miss(size, capacity):
    """Linear transition from a resident half-cache panel to a fully cold scan."""
    return min(1.0, max(0.0, 2 * size / capacity - 1))


def bandwidth(active, one, peak):
    return min(active * one, peak)


def tensor_time(issued, sm, active, peak):
    return issued * sm / (active * peak)


def service_time(setup, lanes):
    """A startup paid once, followed by concurrent resource demands."""
    return setup + max(lanes.values(), default=0)


@dataclass(frozen=True)
class Projection:
    tm: int
    tn: int
    tiles: int
    issued: int
    activation: int
    weight: int
    activation_scales: int
    weight_scales: int
    output: int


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
