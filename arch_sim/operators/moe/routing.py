"""Rank-local token distribution, independent of the grouped GEMM backend."""

from arch_sim.core.errors import MissingEvidence, Unsupported
from arch_sim.core.validate import integer


def histograms(c, e, total, offset, k, t):
    if "histogram" in c and "histograms" in c:
        raise ValueError("specify one histogram representation")
    hist = c.pop("histograms", None)
    if "histogram" in c:
        hist = [c.pop("histogram")]
    assumed = hist is None
    if assumed:
        if c.get("distribution") != "balanced":
            raise MissingEvidence("provide local histogram or explicitly request balanced routing")
        hist = [[((t * k + total - 1 - offset - j) // total) for j in range(e)]]
    if not isinstance(hist, list) or not hist:
        raise ValueError("missing route")
    for h in hist:
        if (
            not isinstance(h, list)
            or len(h) != e
            or any(integer(v, 0) > t for v in h)
            or not t * max(0, k - total + e) <= sum(h) <= t * min(e, k)
        ):
            raise ValueError("impossible local histogram")
        if not sum(h):
            raise Unsupported("no active local experts")
    return hist, assumed
