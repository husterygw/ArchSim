"""One domain per physical instance. Completions are recalculated after every active-set change."""

from dataclasses import dataclass
from math import inf

from arch_sim.core.errors import MissingEvidence as MissingEvidence


@dataclass
class Request:
    key: str
    remaining: float
    weight: float = 1
    limit: float = inf


def capacity(domain, n):
    if not domain.curve:
        return domain.rate
    if n > domain.curve[-1][0] and not domain.clamp:
        raise MissingEvidence("outside calibrated service curve")
    prev, rate = domain.curve[0]
    for depth, next_rate in domain.curve[1:]:
        if n <= depth:
            return rate + (next_rate - rate) * (n - prev) / (depth - prev)
        prev, rate = depth, next_rate
    return rate


def capacity_rate(domain, depth):
    if domain.policy in ("fixed_slots", "exclusive_compound"):
        return domain.slots / domain.duration_ns
    return capacity(domain, depth)


def allocate(domain, queue):
    """Return rates in work/ns. Capped PS redistributes unused shares."""
    if domain.policy in ("fixed_slots", "exclusive_compound"):
        return {r.key: 1 / domain.duration_ns for r in queue}
    available = capacity(domain, len(queue))
    if domain.policy == "fifo_dynamic":
        r = queue[0]
        return {r.key: min(r.limit, available)}
    rates = {}
    pending = sorted(queue, key=lambda r: r.limit / r.weight)
    weights = [0.0] * (len(pending) + 1)
    for i in reversed(range(len(pending))):
        weights[i] = weights[i + 1] + pending[i].weight
    for i, r in enumerate(pending):
        if available * (r.weight / weights[i]) <= r.limit:
            for other in pending[i:]:
                rates[other.key] = available * (other.weight / weights[i])
            break
        rates[r.key] = r.limit
        available -= r.limit
    return rates
