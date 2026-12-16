"""Supply is bound per device. The B200 inventory intentionally has no invented service rates."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from arch_sim.core.codec import digest, load
from arch_sim.core.scaling import DeviceScaling as DeviceScaling


@dataclass(frozen=True)
class Pool:
    unit: str
    capacity: int
    quantum: int = 1
    per_group: int | None = None


@dataclass(frozen=True)
class Domain:
    primitive_id: str
    unit: str
    policy: str
    rate: float | None = None
    slots: int = 1
    duration_ns: float | None = None
    # Active depth -> aggregate work/ns. Outside measured range clamp only by explicit policy.
    curve: tuple[tuple[int, float], ...] = ()
    axis: str | None = None
    clamp: bool = False


@dataclass(frozen=True)
class DeviceSpec:
    device_id: str
    architecture_id: str
    sm_count: int
    pools: dict[str, Pool]
    domains: dict[str, Domain]
    l2_bytes: int = 0
    capabilities: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()

    @property
    def profile_hash(self):
        return digest(self)

    def __post_init__(self):
        def positive(v):
            return type(v) in (float, int) and isfinite(v) and v > 0

        def count(v):
            return type(v) is int and v > 0

        if type(self.l2_bytes) is not int or self.l2_bytes < 0:
            raise ValueError("invalid L2 capacity")
        if not count(self.sm_count):
            raise ValueError("invalid SM count")
        for k in self.pools.keys() | self.domains.keys():
            if not k.startswith(("sm.", "device.")):
                raise ValueError(f"unknown resource scope {k}")
        for p in self.pools.values():
            if (
                not p.unit
                or not count(p.capacity)
                or not count(p.quantum)
                or (p.per_group is not None and not count(p.per_group))
            ):
                raise ValueError("bad capacity")
        for d in self.domains.values():
            if not d.primitive_id or d.unit not in (
                "instruction",
                "byte",
                "transaction",
                "operation",
                "event",
                "step",
            ):
                raise ValueError("invalid primitive or unit")
            if d.policy in ("fixed_slots", "exclusive_compound"):
                if (
                    not count(d.slots)
                    or not positive(d.duration_ns)
                    or d.curve
                    or d.rate is not None
                    or d.policy == "exclusive_compound"
                    and d.slots != 1
                ):
                    raise ValueError("invalid fixed service")
            elif d.policy in ("processor_share", "fifo_dynamic"):
                if d.duration_ns is not None:
                    raise ValueError("rate and delay overlap")
                if d.curve:
                    if (
                        d.rate is not None
                        or d.axis != "inflight_requests"
                        or d.curve[0][0] != 1
                        or any(
                            not count(x) or not positive(y) or (i and d.curve[i - 1][0] >= x)
                            for i, (x, y) in enumerate(d.curve)
                        )
                    ):
                        raise ValueError("invalid curve or unverified axis")
                elif not positive(d.rate):
                    raise ValueError("missing service rate")
            else:
                raise ValueError("unsupported service policy")


def load_device(source="b200"):
    if isinstance(source, DeviceSpec):
        return source
    if source == "b200":
        source = Path(__file__).with_name("b200.json")
    d = dict(source if isinstance(source, dict) else load(source))
    d["pools"] = {k: Pool(**v) for k, v in d.get("pools", {}).items()}
    d["domains"] = {
        k: Domain(**{**v, "curve": tuple(map(tuple, v.get("curve", ())))})
        for k, v in d.get("domains", {}).items()
    }
    for k in ("evidence", "capabilities"):
        d[k] = tuple(d.get(k, ()))
    return DeviceSpec(**d)
