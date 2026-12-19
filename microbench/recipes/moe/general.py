"""Unseen rank-local input combinations. Keep confirmation separate from model development."""

import sys

from .cases import MX, case, identity
from .imbalance import run

PANELS = {
    "bf16": ("general", "fresh"),
    "nvfp4": ("fresh",),
    "fp8": ("general",),
    "fp8_block": ("general",),
    MX: ("general",),
}


def cases(dt, split):
    if split not in PANELS[dt]:
        raise ValueError(split)
    if dt == "bf16" and split == "general":
        dims = [(3328, 1024, 128, 32, 1, 2)]
    elif dt == MX:
        dims = [
            (2560, 1024, 256, 8, 1, 6),
            (3584, 1536, 256, 16, 1, 6),
            (4096, 1792, 256, 32, 1, 6),
            (4608, 2048, 256, 64, 1, 6),
            (3840, 1280, 256, 8, 1, 6),
            (3328, 1024, 256, 16, 1, 6),
        ]
    else:
        dims = [
            (3072, 1024, 128, 128, 2, 8),
            (3584, 768, 64, 64, 4, 8),
            (4096, 1536, 256, 8, 1, 8),
            (3840, 1280, 256, 16, 1, 8),
            (3328, 1024, 128, 32, 1, 2),
            (4608, 1792, 256, 64, 1, 8),
        ]
    if split == "fresh":
        dims = [
            (3328, 1152, 128, 128, 2, 8),
            (3840, 896, 64, 64, 4, 8),
            (3584, 1536, 256, 4, 1, 8),
            (4352, 1664, 256, 8, 1, 8),
            (4096, 1792, 256, 16, 1, 8),
            (3840, 1280, 256, 32, 1, 8),
        ]
    for h, i, total, e, tp, k in dims:
        for t in (
            (19, 36, 67, 118, 177, 285, 407, 576, 761, 991)
            if split == "fresh"
            else (13, 28, 53, 85, 141, 229, 339, 478, 682, 873)
        ):
            for mode in ("balanced", "power"):
                c = case(dt, (h, i), e, t, mode, split)
                c.update(global_num_experts=total, ep=total // e, topk=k, tp=tp)
                yield c | {"id": identity(c)}


if __name__ == "__main__":
    dt, split, stem = sys.argv[1:]
    rows = list(cases(dt, split))
    if dt == "nvfp4":
        for row in rows:
            row["dp"] = row["ep"]
    run(dt, "auto", stem, rows=rows)
