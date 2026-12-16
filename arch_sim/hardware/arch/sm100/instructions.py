"""SM100 instructions and the capabilities evidenced by the released profiles."""

WARP_SIZE = 32
SECTOR_BYTES = 32
MAX_CLUSTER_SIZE = 8  # portable cluster bound for the supported templates
MMA_BF16 = "tcgen05.128x64x16"
MMA_SHAPE = (128, 64, 16)
FEATURES = ("sm100.fixed", "tma", "tmem", "tcgen05")

# The fixed protocol attests the cp.async and barrier path as a unit.
COPY_PIPELINES = {"prefill": "tma", "decode": "cp_async"}
SYNC_PHASE = "barrier"
