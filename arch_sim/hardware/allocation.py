"""Materialize identical CTA claims for placement, diagnostics and compiled execution."""

from arch_sim.core.plan import CapacityDemand, ResourceRef

from .registry import resource_model


def claims(hw, template, footprint, limits=None):
    arch = resource_model(hw)
    if limits is None:
        limits = arch.limits
    physical = arch.allocate(template, footprint, limits, hw.pools)
    return tuple(
        CapacityDemand(label, ResourceRef(label, "sm"), n, unit)
        for label, (n, unit) in physical.items()
        if n
    )
