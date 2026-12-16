"""Pure geometry helpers for the verified single-CTA matrix tile."""

from math import prod

from arch_sim.core.errors import Unsupported as Unsupported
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


def check_fields(data, fields):
    extra = set(data) - set(fields.split())
    if extra:
        raise ValueError("unknown fields: " + str(sorted(extra)))
