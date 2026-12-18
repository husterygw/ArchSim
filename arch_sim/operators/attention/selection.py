"""Shared admission and diagnostics for attention recipes."""

from math import ceil, prod

from arch_sim.core.errors import MissingEvidence, Unsupported
from arch_sim.hardware.registry import architecture


def limits(device):
    arch = architecture(device["resource_arch"])
    r = device.get("resources")
    arch.validate(r, device.get("capabilities", ()), ("tma", "tmem", "tcgen05"))
    return r


def retained(device):
    """Fused binaries without complete footprints require the source envelope."""
    r = limits(device)
    base = architecture(device["resource_arch"]).limits
    for key in (
        "max_threads_per_block",
        "max_threads_per_sm",
        "max_warps_per_sm",
        "max_blocks_per_sm",
        "registers_per_sm",
        "registers_per_block",
        "max_registers_per_thread",
        "smem_per_block_bytes",
        "smem_per_sm_bytes",
        "tmem_columns_per_sm",
    ):
        if r[key] < base[key]:
            raise MissingEvidence("cannot certify inherited attention kernel with reduced " + key)
    if r["register_allocation_granularity"] != base["register_allocation_granularity"]:
        raise MissingEvidence("unverified register allocation granularity")


def placement(device, name, threads, registers, shared, *, width=1, tmem=None):
    arch = architecture(device["resource_arch"])
    r = limits(device)
    clusters = arch.slots(device["num_sms"], width)
    if tmem is None and r["tmem_columns_per_sm"] < arch.limits["tmem_columns_per_sm"]:
        raise MissingEvidence("unverified TMEM demand for " + name)
    # Use the registered per-warp register granularity and block limits.
    reserved = arch.allocate(name, (threads, registers, shared, tmem or 0), r)
    rf = reserved["rf"][0]
    smem = ceil(shared / 256) * 256
    slots = min(
        r["max_blocks_per_sm"],
        r["max_threads_per_sm"] // threads,
        r["max_warps_per_sm"] // ceil(threads / 32),
        r["registers_per_sm"] // rf,
    )
    if smem:
        slots = min(slots, r["smem_per_sm_bytes"] // smem)
    if tmem:
        slots = min(slots, r["tmem_columns_per_sm"] // tmem)
    if threads == 32:
        slots = min(slots, 4 * (r["registers_per_sm"] // 4 // rf))
    if not slots:
        raise Unsupported(name + " has zero resident CTAs")
    return {
        "threads": threads,
        "registers_per_cta": rf,
        "shared_bytes": shared,
        "tmem_columns": tmem,
        "resident_ctas_per_sm": slots,
        "cluster_size": width,
        "cta_slots": clusters * width * slots,
    }


def decision(source, target, *, reason, checks, assumptions=(), fallback=None, **geometry):
    return {
        "source_recipe": source,
        "target_recipe": target,
        "reason": reason,
        "checks": checks,
        "assumptions": list(assumptions),
        "fallback": fallback,
        **geometry,
    }


def fixed(recipe, kernels):
    return decision(
        recipe,
        recipe,
        reason="fixed template, target placement",
        checks="compiled footprint",
        stages=kernels,
    )


def stage_selection(device, recipe, *, grid=None, **geometry):
    retained(device)
    return decision(
        recipe,
        recipe,
        reason="retained fused recipe, target geometry",
        checks="source resource envelope",
        assumptions=["unchanged SM100 compiled footprint"],
        grid=grid,
        **geometry,
    )


def launch(selection, grid):
    if min(grid) <= 0 or grid[0] % selection["cluster_size"]:
        raise Unsupported("invalid cluster grid")
    selection.update(grid=grid, waves=ceil(prod(grid) / selection["cta_slots"]))


def fixed_stage(kernel, limit, registers):
    slots = min(limit, kernel.workers or limit)
    return {
        "template": kernel.template,
        "tiles": len(kernel.tasks),
        "cluster_size": kernel.width,
        "worker_limit": slots,
        "waves": ceil(len(kernel.tasks) / slots),
        "registers_per_cta": registers,
    }
