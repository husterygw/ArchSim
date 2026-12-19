"""Matched BF16 controls for order, cache, worker count and expert tails."""

import gzip
import json
import subprocess
import time
from pathlib import Path

from arch_sim.core.codec import encode
from microbench.common.clocks import histogram, monitor

from .collect import ROOT


def jobs():
    for experts in (4, 6, 32):
        for hidden in (1024, 4096):
            base = {
                "histogram": [256] * experts,
                "hidden_size": hidden,
                "intermediate_size": 512,
                "mapping": "indexed",
                "order": "expert",
                "cache": "hot",
                "workers": 148,
                "schedule": "static_strided",
            }
            for axis, changes in (
                ("baseline", {}),
                ("order", {"order": "interleaved"}),
                ("workers", {"workers": 64}),
                ("cold", {"cache": "cold"}),
                ("rotating", {"cache": "rotating", "banks": 4}),
                ("skew", {"histogram": [128 * (experts + 1)] + [128] * (experts - 1)}),
                ("padding", {"histogram": [255, 257] + [256] * (experts - 2)}),
                ("active", {"histogram": [512] * (experts // 2) + [0] * (experts // 2)}),
            ):
                yield axis, base | changes


def collect():
    with subprocess.Popen(
        [ROOT / "grouped", "--batch"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        for axis, w in jobs():
            args = {
                "n": 2 * w["intermediate_size"],
                "k": w["hidden_size"],
                "workers": w["workers"],
                "cache": w["cache"],
                "order": w["order"],
                "mapping": w["mapping"],
                "hist": ",".join(map(str, w["histogram"])),
                "banks": w.get("banks", 1),
                "samples": 17,
            }
            print(" ".join(f"--{k} {v}" for k, v in args.items()), file=process.stdin, flush=True)
            row = json.loads(process.stdout.readline())
            if not row["correct"]:
                raise ValueError("grouped output mismatch")
            yield {"axis": axis, "workload": w, "samples_us": row["samples_us"], "end": time.time()}
        process.stdin.close()


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "child":
        with (ROOT / "grouped.jsonl").open("w") as f:
            for row in collect():
                print(json.dumps(row), file=f, flush=True)
    else:
        d = monitor(int(sys.argv[1]), [sys.executable, "-m", "microbench.recipes.moe.locality", "child"])
        if d["returncode"]:
            raise RuntimeError("failed grouped probe")
        rows = list(map(json.loads, (ROOT / "grouped.jsonl").read_text().splitlines()))
        for row in rows:
            row.pop("end")
        active = histogram(d)
        if set(active) != {"1965"}:
            raise ValueError(active)
        Path("data/raw/b200/moe/locality.json.gz").write_bytes(
            gzip.compress(encode({"gpu": d["uuid"], "clocks": active, "rows": rows}), mtime=0)
        )
