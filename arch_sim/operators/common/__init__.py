"""Pure geometry helpers for the verified single-CTA matrix tile."""

from math import prod

from arch_sim.core.plan import TensorDesc, TensorRef, WorkAmount


def divup(n, k):
    return (n + k - 1) // k


def tensor(name, *shape, layout="contiguous"):
    return TensorDesc(TensorRef(name, name), shape, shape, 2 * prod(shape), layout_id=layout)


def amount(logical, issued, **counters):
    return WorkAmount(
        logical,
        issued,
        {k: v for k, v in counters.items() if not k.endswith("_bytes")},
        {k: v for k, v in counters.items() if k.endswith("_bytes")},
    )


def matmul(tiles, k):
    steps = divup(k, 64)
    return steps, 2 * tiles * steps * 128 * 64 * 64, tiles * steps * 4


def check_fields(data, fields):
    extra = set(data) - set(fields.split())
    if extra:
        raise ValueError("unknown fields: " + str(sorted(extra)))


class Unsupported(ValueError):
    pass
