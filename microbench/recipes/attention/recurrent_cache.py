"""Measure cache residency and deferred writes on independent FP32 read-modify-write sweeps."""

import argparse
import csv
from pathlib import Path

from .common import persist

EXTENTS = (16, 32, 48, 64, 72, 80, 88, 96, 104, 112, 120, 128, 160, 192, 256, 384)
MODES = ("hot", "cold")


def capture():
    import torch

    from .recurrent_resource import _tile

    if torch.cuda.get_device_name() != "NVIDIA B200":
        raise ValueError("B200 required")
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    torch.manual_seed(112)
    x = torch.randn(max(EXTENTS) << 18, device="cuda")
    a = torch.rand(384, device="cuda") * 0.1 + 0.9
    ids = torch.arange(max(EXTENTS) * 64, device="cuda", dtype=torch.int32)
    sweep = torch.rand(l2 // 2, device="cuda")
    for mb in EXTENTS:

        def op(mb=mb):
            _tile[(mb * 64,)](x, a, x, ids, 32, "decay", 1, num_warps=1)

        op()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op()
        for _ in range(6):
            graph.replay()
        for mode in MODES:
            if mode == "cold":
                sweep.sum()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            graph.replay()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()


def counters(path, keys):
    with path.open() as stream:
        reader = csv.DictReader(line for line in stream if line.startswith('"'))
        rows = [r for r in reader if r["ID"]]
    for key, row in zip(keys, rows, strict=True):
        if key["kernel"] not in row["Kernel Name"]:
            raise ValueError("unexpected Nsight Compute capture")
        yield dict(
            **key,
            read=int(row["dram__bytes_read.sum"]),
            write=int(row["dram__bytes_write.sum"]),
            l2=int(row["lts__t_bytes.sum"]),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.csv:
        keys = [{"mb": mb, "mode": m, "kernel": "_tile"} for mb in EXTENTS for m in MODES]
        rows = list(counters(args.csv, keys))
        persist(args.out, rows)
    else:
        capture()
