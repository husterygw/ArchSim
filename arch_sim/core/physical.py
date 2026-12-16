"""Common physical demands. Sizes are bytes, throughput is per µs and times are µs."""

from dataclasses import dataclass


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
