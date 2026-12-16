"""Separate counter pass. No instrumented kernel contributes a latency."""

import argparse
import csv
import os
from pathlib import Path

from arch_sim.core.codec import save
from microbench.common.probes import inventory, output, sha

from .collect import BIN


def run(index, out):
    exe = BIN / "counters"
    src = Path("microbench/primitives/sm100/counters.cu")
    output("nvcc", "-std=c++17", "-O3", "-arch=sm_100a", "-lineinfo", src, "-o", exe)
    start = inventory(index)
    if "B200" not in start["name"] or int(start["memory.used"]) > 256 or int(start["utilization.gpu"]) > 0:
        raise RuntimeError(start)
    if out.exists():
        raise ValueError("choose a new directory")
    os.environ["CUDA_VISIBLE_DEVICES"] = start["uuid"]
    out.mkdir(parents=True)
    metrics = (
        "dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum"
    )
    data = output(
        "ncu",
        "--profile-from-start",
        "off",
        "--cache-control",
        "none",
        "--clock-control",
        "none",
        "--csv",
        "--page",
        "raw",
        "--metrics",
        metrics,
        exe,
    )
    (out / "counters.csv").write_text(data)
    columns, _units, *rows = csv.reader(x for x in data.splitlines() if x.startswith('"'))
    cases = [("read", m, b) for m in (32, 64, 96, 128) for b in (1, 2, 4)]
    cases.extend([("store", 32, 1), ("store", 256, 1), ("unique", 64, 1), ("shared", 64, 1)])
    results = []
    for (mode, m, b), row in zip(cases, rows, strict=True):
        r = dict(zip(columns, row, strict=True))
        results.append(dict(mode=mode, mib=m, banks=b, **{k: int(r[k]) for k in metrics.split(",")}))
    save(out / "results.json", results)
    save(
        out / "environment.json",
        {
            "start": start,
            "finish": inventory(index),
            "ncu": output("ncu", "--version"),
            "nvcc": output("nvcc", "--version"),
            "sass_sha256": sha(output("cuobjdump", "--dump-sass", exe).encode()),
            "sha256": sha(exe.read_bytes()),
            "source_sha256": sha(src.read_bytes()),
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True, type=int)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run(a.gpu, a.out)
