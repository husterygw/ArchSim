"""Additional B200 probe axes and independent holdouts. Run after collect.py."""

import argparse
import csv
import io
import json
import os
import subprocess
from pathlib import Path

from arch_sim.core.codec import save
from microbench.common.probes import inventory, output, series, sha

from .collect import BIN


def run(index, out):
    target = BIN / "transport"
    src = Path("microbench/primitives/sm100/transport.cu")
    output(
        "nvcc",
        "-std=c++17",
        "-O3",
        "-lineinfo",
        "-arch=sm_100a",
        "-I" + str(Path("microbench/primitives/sm100/attention")),
        src,
        "-lcuda",
        "-o",
        target,
    )
    if out.exists():
        raise ValueError("choose a new directory")
    gpu = inventory(index)
    if "B200" not in gpu["name"] or int(gpu["memory.used"]) > 256 or int(gpu["utilization.gpu"]) > 0:
        raise RuntimeError(gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    out.mkdir(parents=True)
    env = {
        "start": gpu,
        "source_sha256": sha(src.read_bytes()),
        "binary_sha256": sha(target.read_bytes()),
        "sass_sha256": sha(output("cuobjdump", "--dump-sass", target).encode()),
        "nvcc": output("nvcc", "--version").strip(),
    }
    with (out / "telemetry.csv").open("w") as log:
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                str(index),
                "--query-gpu=timestamp,uuid,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used",
                "--format=csv,nounits",
                "-l",
                "2",
            ],
            stdout=log,
        )
        try:
            cluster = json.loads(output(target))
            save(out / "cluster.json", cluster)
            for split in ("train", "holdout"):
                text = output(target, split)
                rows = [
                    {
                        k: (v if k == "transport" else float(v) if k == "bytes_per_us" else int(v))
                        for k, v in row.items()
                    }
                    for row in csv.DictReader(io.StringIO(text))
                ]
                save(out / (split + ".json"), rows)
                print(split, len(rows), flush=True)
            jobs = [
                {
                    "mode": mode,
                    "steps": n,
                    "clusters": b,
                    "m": 128,
                    "n": 64,
                    "k": 64,
                    "batch": batch,
                    "samples": 13,
                    "warmup": 6,
                    "repeats": 16,
                }
                for b in (1, 148)
                for mode in ("mma", "independent")
                for batch in (1, 16)
                for n in (16, 32, 48, 64, 96)
            ]
            save(out / "batch.json", series(BIN / "gemm/fixed_s2", jobs))
            # The trace build uses timestamps inside the kernel. Keep separate from timing.
            jobs = [
                f"--mode copy --m 128 --n 64 --steps 32 --stages {s} --trace 1 --cold {cold}"
                for s in (2, 3)
                for cold in (0, 1)
            ]
            traces = subprocess.run(
                [BIN / "gemm/fixed_ring", "--server"],
                input="\n".join(jobs * 7) + "\n",
                text=True,
                capture_output=True,
                check=True,
                timeout=240,
            )
            rows = []
            for job, line in zip(jobs * 7, traces.stdout.splitlines(), strict=True):
                row = json.loads(line)
                if not row["correct"]:
                    raise ValueError(row)
                rows.append({"job": job, "trace_ns": row["trace_ns"]})
            save(out / "first_ready.json", rows)
            env["finish"] = inventory(index)
            save(out / "environment.json", env)
        finally:
            monitor.terminate()
            monitor.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True, type=int)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.gpu, args.out)
