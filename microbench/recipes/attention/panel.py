"""Request panels for single-rank MLA worker measurements."""

from itertools import product
from pathlib import Path

ROOT = Path("outputs/probes/attention")
GEMMS = ("bf16", "fp8_block", "nvfp4")
COHORTS = list(product(GEMMS, (("bf16", "bf16"), ("fp8", "bf16"), ("fp8", "fp8"))))


def panel(gemm, cache, compute):
    shapes = [
        (1, q, 0) for q in (21, 53, 89, 117, 143, 149, 203, 251, 269, 365, 529, 799, 1057, 1711, 2593, 4129)
    ]
    if compute == "bf16":
        shapes += [
            (b, 1, p)
            for b, p in (
                (1, 3009),
                (2, 769),
                (3, 1537),
                (4, 577),
                (5, 833),
                (6, 913),
                (7, 353),
                (8, 703),
                (9, 419),
                (10, 305),
                (12, 385),
                (14, 241),
                (16, 321),
                (20, 229),
                (26, 191),
                (32, 185),
            )
        ]
    return [
        {
            "phase": "generation" if p else "context",
            "b": b,
            "q": q,
            "p": p,
            "cache": cache,
            "compute": compute,
            "gemm": gemm,
            "h": 128,
            "capture_max_length": 8192,
            "catalog_exact": False,
        }
        for b, q, p in shapes
    ]


def worker_path(dt, cache, compute):
    return ROOT / f"worker_{dt}_{cache}_{compute}.json"
