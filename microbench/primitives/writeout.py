"""Compare per-packet synchronization to a whole BF16 output tile."""

import os
from pathlib import Path

RAW = Path("outputs/probes/production")
from arch_sim.core.codec import save
from microbench.primitives.collect import inventory, series, sha


def measure():
    binary = Path("build/probes/burst")
    index = os.environ["CUDA_VISIBLE_DEVICES"]
    gpu = inventory(index)
    if "B200" not in gpu["name"] or int(gpu["memory.used"]) > 256:
        raise ValueError(gpu)
    rows = series(binary, [{"blocks": b, "rounds": n} for b in (2, 32, 74, 148) for n in (8, 32, 64)])
    save(
        RAW / "burst.json",
        {"start": gpu, "end": inventory(index), "binary": sha(binary.read_bytes()), "rows": rows},
    )


if __name__ == "__main__":
    measure()
