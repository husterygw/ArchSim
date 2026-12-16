"""Check one small fixed kernel per operator. Never writes calibration inputs."""

import argparse
import json
import os
import subprocess
from statistics import median

from .fixed.calibrate import B, run, start


def check(index):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
    device = start()
    print(device["name"], device["uuid"], flush=True)
    jobs = {
        "gemm/fixed_s2": {
            "m": 128,
            "n": 64,
            "k": 64,
            "steps": 8,
            "mode": "mma",
            "clusters": 1,
            "batch": 8,
            "samples": 8,
            "repeats": 16,
            "warmup": 8,
        },
        "moe/moe_resource_ring": {"mode": "ring", "hist": "128", "n": 64, "k": 512, "samples": 8},
    }
    for binary, job in jobs.items():
        result = json.loads(run(binary, [job], "--server" if binary.startswith("gemm") else "--batch"))
        if (
            not result["correct"]
            or len(result["samples_us"]) < 7
            or not all(x > 0 for x in result["samples_us"])
        ):
            raise RuntimeError(result)
        print(binary, median(result["samples_us"]), "us", flush=True)
    result = subprocess.run(
        [
            B / "attention/prefill",
            "--b=1",
            "--h=32",
            "--h_k=4",
            "--k=256",
            "--d=128",
            "--iterations=8",
            "--verify",
            "--q=256",
            "--mask=causal",
            "--causal-type=qend",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    if "[OK]" not in result.stdout:
        raise RuntimeError(result.stdout)
    print("attention/prefill", result.stdout.strip()[-300:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    check(parser.parse_args().gpu)
