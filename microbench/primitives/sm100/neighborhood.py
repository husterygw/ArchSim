"""Fresh TMA validation after a high-concurrency interpolation miss. Only 80 CTAs is training."""

import argparse
import csv
import io
import os
import subprocess
from pathlib import Path

from arch_sim.core.codec import save
from microbench.common.probes import inventory, output, sha

from .collect import BIN


def run(index, out):
    source = Path("microbench/primitives/sm100/attention/warp_mix.cu")
    if out.exists():
        raise ValueError("choose another output path")
    mix = BIN / "warp_mix"
    output("nvcc", "-O3", "-arch=sm_100a", "-std=c++17", "-lineinfo", source, "-o", mix)
    env = {"start": inventory(index)}
    gpu = env["start"]
    if "B200" not in gpu["name"] or int(gpu["memory.used"]) > 256 or int(gpu["utilization.gpu"]) > 0:
        raise RuntimeError(gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    out.mkdir(parents=True)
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
            for name, cmd in [("neighborhood", [BIN / "kv", "--neighborhood"]), ("mixed", [mix])]:
                rows = list(csv.DictReader(io.StringIO(output(*cmd))))
                save(out / (name + ".json"), rows)
                env[name] = {
                    "sha256": sha(cmd[0].read_bytes()),
                    "sass_sha256": sha(output("cuobjdump", "--dump-sass", cmd[0]).encode()),
                    "device": inventory(index),
                }
            env.update(
                nvcc=output("nvcc", "--version").strip(),
                calibration_blocks=[80],
                validation_blocks=[48, 56, 72, 96, 112],
            )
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
