"""Production expert shapes for automatic dispatch. Timing is validation only."""

import sys

from .cases import MX, case, identity
from .imbalance import run


def cases(dt, split):
    if split in ("epdev", "epcheck"):
        # EP8, EP16 and EP64, with the same global Top-8 routing protocol.
        dims = (4096, 2048) if split == "epdev" else (3584, 1792)
        tokens = (
            (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
            if split == "epdev"
            else (11, 22, 41, 61, 99, 173, 215, 401, 713, 915)
        )
        if split == "epdev" and dt not in ("bf16", "fp8_block"):
            raise ValueError(dt)
        for e in (4,) if split == "epdev" and dt == "fp8_block" else (4, 16, 32):
            for t in tokens:
                for mode in ("balanced", "power"):
                    c = case(dt, dims, e, t, mode, split)
                    c.update(ep=256 // e, global_num_experts=256, topk=8)
                    yield c | {"id": identity(c)}
        return
    if dt == "bf16":
        if split == "dev":
            shapes = [
                (2048, 768, 64),
                (2304, 1152, 128),
                (3072, 1024, 128),
                (4096, 1536, 128),
                (4096, 2048, 256),
            ]
            tokens = (1, 4, 5, 16, 17, 32, 64, 96, 128, 160, 192, 256, 257, 512, 1024)
        elif split == "edge":
            shapes = [(3072, 1536, 64), (4096, 1792, 128), (5120, 2048, 160), (6144, 2560, 160)]
            tokens = (1, 2, 3, 4, 5, 16, 17, 64, 65, 128, 129, 256, 257, 512, 1024)
        elif split == "extend":
            shapes = [(4608, 2048, 160), (5632, 2304, 160)]
            tokens = (6, 11, 20, 26, 37, 41, 56, 67, 88, 118, 155, 201, 311, 451, 663, 991)
        elif split == "small":
            shapes = [
                (2048, 1280, 64),
                (2304, 1536, 64),
                (2816, 1024, 128),
                (3072, 1792, 128),
                (3584, 2048, 128),
                (4096, 1536, 256),
                (5120, 2560, 160),
                (6144, 2304, 160),
            ]
            tokens = (1, 2, 3, 4)
        elif split == "cluster":
            shapes = [(2048, 1024, 64), (2560, 1280, 128), (3072, 1536, 128), (4096, 2048, 128)]
            tokens = (1152, 1472, 1984, 2624, 3456, 5184, 6784, 7936)
        elif split == "wide":
            shapes = [(2048, 768, 128)]
            tokens = (512, 1024, 2048, 4096, 8192, 16384)
        elif split == "check":
            shapes = [(2560, 1280, 64), (3328, 1152, 128), (3840, 1536, 128), (3584, 1792, 256)]
            tokens = (9, 13, 19, 25, 31, 39, 49, 57, 63, 79, 115, 139, 217, 319, 441)
        else:
            raise ValueError(split)
    else:
        experts = (4, 6, 16, 32) if dt in (MX, "fp8_block") else (96, 128, 192)
        if split != "check":
            raise ValueError(split)
        shapes = [(5120, 2304, e) for e in experts]
        tokens = (15, 38, 69, 111, 203, 303, 489, 739, 941, 1219)
    for h, i, e in shapes:
        for t in tokens:
            for mode in ("balanced", "power"):
                c = case(dt, (h, i), e, t, mode, split)
                if e == 16 and dt in (MX, "fp8_block"):
                    c.update(ep=16, global_num_experts=256)
                yield c | {"id": identity(c)}


if __name__ == "__main__":
    dt, split, stem = sys.argv[1:]
    run(dt, "auto", stem, rows=list(cases(dt, split)))
