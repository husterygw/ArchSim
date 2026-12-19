"""Publish verified measurements and software oracle checks, outside runtime assets."""

import gzip
import json
import sys
from pathlib import Path

from arch_sim.core.codec import digest, encode
from arch_sim.operators.moe.recipes.sm100.templates import bank

from .general import PANELS, cases
from .imbalance_archive import steady
from .path_evidence import RAW
from .software import shapes

DEST = RAW / "general.json.gz"


def archive(root):
    data = {"software": bank()["digest"], "shapes": digest(shapes())}
    for key in ("valid", "oracle"):
        data[key] = json.loads(gzip.decompress((root / (key + ".gz")).read_bytes()))
    for dt, splits in PANELS.items():
        for split in splits:
            rows = steady(dt + "-" + split, lambda r: r["case"]["id"], root=root)
            expected = {c["id"]: c for c in cases(dt, split)}
            for r in rows:
                c = expected.pop(r["case"]["id"])
                if dt == "nvfp4":
                    c.update(dp=c["ep"])
                if c != r["case"] or set(r["clocks"]) != {"1965"} or r["protocol"] != "cuda_graph":
                    raise ValueError((c, r["clocks"]))
            if expected:
                raise ValueError("missing cases")
            group = "top2" if dt == "bf16" and split == "general" else split
            data.setdefault(group, []).extend(rows)
    DEST.write_bytes(gzip.compress(encode(data), mtime=0))


if __name__ == "__main__":
    archive(Path(sys.argv[1]))
