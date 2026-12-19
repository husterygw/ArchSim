"""The B200 route table is bound to one software stack, independent of service rates."""

from functools import lru_cache
from pathlib import Path

from arch_sim.core.codec import digest, load
from arch_sim.core.errors import MissingEvidence


@lru_cache(maxsize=4)
def inventory(path, identity):
    rows = load(path)
    if digest(rows) != identity:
        raise MissingEvidence("route catalog integrity failure")
    from .search import Schedules

    bank = Schedules(rows["bf16"])
    bank.groups = {(n, k): frozenset(yes) for n, k, _, yes in rows["groups"]}
    return bank


def select(q, doc, profile, *, index=None):
    from arch_sim.operators.common.recipes.sm100.production import LEAF

    strategy = q.get("strategy", "auto")
    if strategy not in ("auto", "strict", "search", "source_fixed"):
        raise ValueError("unknown BF16 selection strategy")
    if q.get("leaf") and strategy in ("search", "strict"):
        raise ValueError("conflicting leaf and strategy")
    if q.get("leaf") == LEAF:
        return "observed"
    if not doc.get("catalog"):
        raise MissingEvidence("no verified dispatch evidence")
    if index is None:
        index = inventory(Path(profile).with_name("routes.json"), doc["catalog"])
    if q.get("leaf") or strategy == "search":
        return "library"
    m, n, k = (q[key] for key in "mnk")
    record = index.records.get((m, n, k))
    if record:
        return "recorded" if index.templates[record[0]][0] == LEAF else "library"
    if m in index.groups.get((n, k), ()):
        return "recorded"
    if strategy == "strict":
        raise MissingEvidence("no exact B200 BF16 dispatch")
    return "library"
