"""Per-SM hardware limits used by the SM100 execution model."""

LIMITS = {
    "async_copy_peak_Bps_per_sm": 4000000000000.0,
    "max_blocks_per_sm": 32,
    "max_registers_per_thread": 255,
    "max_threads_per_block": 1024,
    "max_threads_per_sm": 2048,
    "max_warps_per_sm": 64,
    "register_allocation_granularity": 256,
    "registers_per_block": 65536,
    "registers_per_sm": 65536,
    "smem_per_block_bytes": 232448,
    "smem_per_sm_bytes": 233472,
    "tmem_columns_per_sm": 512,
}


def pools(r, *, published=False):
    from ...device import Pool
    from .instructions import WARP_SIZE

    # Published inventory fingerprints predate per-group and allocation metadata.
    # Both inventories use the same resource checks before reserving these pools.
    return {
        "sm.cta": Pool("slot", r["max_blocks_per_sm"]),
        "sm.threads": Pool(
            "thread",
            min(r["max_threads_per_sm"], WARP_SIZE * r["max_warps_per_sm"]),
            per_group=None if published else r["max_threads_per_block"],
        ),
        "sm.rf": Pool(
            "register",
            r["registers_per_sm"],
            quantum=1 if published else r["register_allocation_granularity"],
            per_group=None if published else r["registers_per_block"],
        ),
        "sm.smem": Pool("byte", r["smem_per_sm_bytes"], per_group=r["smem_per_block_bytes"]),
        "sm.tmem": Pool("column", r["tmem_columns_per_sm"]),
    }
