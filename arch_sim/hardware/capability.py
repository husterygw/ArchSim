"""Validated architecture contract shared by native and scenario execution."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite

from arch_sim.core.errors import MissingEvidence, Unsupported


@dataclass(frozen=True)
class Architecture:
    name: str
    features: tuple[str, ...]
    sector_bytes: int
    limits: Mapping[str, int | float]
    pools: Callable
    allocate: Callable
    cluster_limit: int

    def validate(self, limits, available, required):
        missing = sorted(set(required) - (set(available) & set(self.features)))
        if missing:
            raise Unsupported("missing architecture capabilities: " + ", ".join(missing))
        bounds = limits or {}
        absent = [
            key
            for key in self.limits
            if type(bounds.get(key))
            not in ((int, float) if isinstance(self.limits[key], float) else (int,))
            or not isfinite(bounds[key])
            or bounds[key] <= 0
        ]
        if absent:
            raise MissingEvidence("missing on-chip bounds: " + ", ".join(absent))

    def slots(self, sms, width):
        if not 1 <= width <= min(self.cluster_limit, sms):
            raise Unsupported("cluster cannot be placed")
        return sms // width
