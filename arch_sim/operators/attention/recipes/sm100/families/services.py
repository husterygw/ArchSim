"""Lower ordered queues and independent streams to ArchSim event dependencies."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from math import isfinite

from ..worker import curve


@dataclass
class Environment:
    profiles: dict
    targets: dict
    plans: list = field(default_factory=list)
    projections: list = field(default_factory=list)
    pipelines: dict = field(default_factory=dict)
    envelope_verified: bool = False


environment = ContextVar("attention_components")


def tile_setup(name, setup, tile):
    env = environment.get()
    us, work, credit = tile.first(setup, *env.profiles["pipeline"])
    env.pipelines.setdefault(name, {}).update(first_tile_us=work, first_tile_credit_us=credit)
    return us


def tile_pipeline(name, interval, count, tile, *, other=None):
    """Resolve one fused-kernel constraint and preserve the per-lane explanation."""
    env = environment.get()
    rates, ratios, sms = env.profiles["pipeline"]
    lanes = tile.lanes(rates, ratios, sms, interval=interval * count)
    if other:
        lanes.update(other)
    env.pipelines.setdefault(name, {}).update(
        tile=tile.work(),
        count=count,
        lanes_us=lanes,
        limiting=max(lanes, key=lanes.get) if any(lanes.values()) else None,
    )
    return max(lanes.values())


def read_profile(name, path=None):
    if path is not None:
        raise ValueError("component overrides are unsupported")
    return environment.get().profiles[name.removesuffix(".json")]


def target_specs():
    return environment.get().targets


def worker_profile(target=None):
    return read_profile("projection")


def integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {name}")
    return value


def gdn_chunk_parts(n):
    suffix = (n - 1) % 16 + 1
    return (n - suffix, suffix) if n > suffix else (suffix,)


def stream_rate(hw, level, size, active):
    if "worker_rates" in hw:
        r = hw["worker_rates"]
        return min(active * r[level + "_one"], r[level + "_peak"])
    return curve({size_key: curve(table, active) for size_key, table in hw["memory"][level].items()}, size)


@dataclass(frozen=True)
class ResourceDemand:
    resource: str
    quantity: float
    unit: str


@dataclass(frozen=True)
class PhysicalOp:
    id: str
    label: str
    workgroup: str
    demand: ResourceDemand
    deps: tuple = ()
    earliest_us: float = 0.0


@dataclass(frozen=True)
class Interval:
    start_us: float
    end_us: float


@dataclass
class Graph:
    nodes: list
    intervals: dict
    makespan_us: float


def emit(ops):
    """Preserve stream order and PDL release. The public solver executes the emitted nodes."""
    nodes = []
    positions = {}
    streams = {}
    intervals = {}
    for op in ops:
        if (
            op.id in positions
            or op.demand.unit != "us"
            or not isfinite(op.demand.quantity)
            or op.demand.quantity < 0
        ):
            raise ValueError("invalid stage demand")
        stream = op.demand.resource
        deps = list(op.deps)
        if stream in streams:
            deps.append(streams[stream])
        parents = list(dict.fromkeys(positions[k] for k in deps))
        start = max([op.earliest_us, *(intervals[k].end_us for k in deps)])
        if op.earliest_us:
            parents.append(len(nodes))
            nodes.append((op.id + ".release", 1000 * op.earliest_us, ()))
        positions[op.id] = len(nodes)
        streams[stream] = op.id
        nodes.append((op.id, 1000 * op.demand.quantity, tuple(parents)))
        intervals[op.id] = Interval(start, start + op.demand.quantity)
    g = Graph(nodes, intervals, max((v.end_us for v in intervals.values()), default=0.0))
    environment.get().plans.append(g)
    return g
