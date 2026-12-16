"""Convert a compiled CTA footprint to physical reservations."""

from arch_sim.core.errors import Unsupported

from .instructions import WARP_SIZE


def allocate(template, footprint, limits, pools=None):
    threads, regs, smem, tmem = footprint
    warps = (threads + WARP_SIZE - 1) // WARP_SIZE
    gran = limits["register_allocation_granularity"]
    if pools and pools["sm.rf"].quantum > 1:
        gran = pools["sm.rf"].quantum
    allocated = warps * ((WARP_SIZE * regs + gran - 1) // gran) * gran
    demand = {
        "smem_per_sm_bytes": smem,
        "smem_per_block_bytes": smem,
        "registers_per_sm": allocated,
        "registers_per_block": allocated,
        "max_registers_per_thread": regs,
        "max_warps_per_sm": warps,
        "max_threads_per_sm": threads,
        "max_threads_per_block": threads,
        "tmem_columns_per_sm": tmem,
        "max_blocks_per_sm": 1,
    }
    exceeded = [k for k, n in demand.items() if n > limits[k]]
    if exceeded:
        raise Unsupported(f"{template} exceeds " + ", ".join(exceeded))
    return {
        "cta": (1, "slot"),
        "threads": (threads, "thread"),
        "rf": (allocated, "register"),
        "smem": (smem, "byte"),
        "tmem": (tmem, "column"),
    }
