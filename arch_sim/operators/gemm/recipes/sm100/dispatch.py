"""The B200 route table is bound to one software stack, independent of service rates."""

from functools import lru_cache
from pathlib import Path

from arch_sim.core.codec import digest, load
from arch_sim.core.errors import MissingEvidence
from arch_sim.hardware.registry import source_spec


def confident(m, n, k):
    if not 256 <= m <= 32768 or not 256 <= n <= 65536 or m % 256 or n % 256 or not 256 <= k <= 10240:
        return False
    # Require near-full waves of two-SM clusters, including the tail.
    tiles = (m // 256) * (n // 256)
    slots = source_spec()["num_sms"] // 2
    return tiles >= 0.94 * slots * ((tiles + slots - 1) // slots)


@lru_cache(maxsize=4)
def inventory(path, identity):
    rows = load(path)
    if digest(rows) != identity:
        raise MissingEvidence("route catalog integrity failure")
    return {(n, k): (frozenset(ms), frozenset(yes)) for n, k, ms, yes in rows["groups"]}


def select(q, doc, profile, *, index=None):
    if q.get("leaf"):
        return "observed"
    m, n, k = (q[key] for key in "mnk")
    if doc.get("catalog"):
        if index is None:
            index = inventory(Path(profile).with_name("routes.json"), doc["catalog"])
        seen, yes = index.get((n, k), ((), ()))
        if m in seen:
            if m not in yes:
                raise MissingEvidence("recorded different library kernel")
            return "recorded"
    if doc.get("infer") and confident(m, n, k):
        return "inferred"
    raise MissingEvidence("no verified dispatch evidence")
