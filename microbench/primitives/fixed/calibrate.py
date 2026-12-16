"""Collect only isolated and joint primitive probes, never operator latency."""

import ctypes
import json
import os
import subprocess
from pathlib import Path
from statistics import median

from arch_sim.calibration.build import PINS
from arch_sim.core.codec import save
from microbench.primitives.collect import flags, inventory, series, sha

B = Path("build/native")
RAW = Path("outputs/probes/fixed")


def start():
    index = os.getenv("CUDA_VISIBLE_DEVICES", "0")
    initial = inventory(index)
    if (
        "B200" not in initial["name"]
        or int(initial["memory.used"]) > 256
        or int(initial["utilization.gpu"]) > 0
    ):
        raise RuntimeError(initial)
    os.environ["CUDA_VISIBLE_DEVICES"] = initial["uuid"]
    if ctypes.CDLL("libcuda.so.1").cuInit(0):
        raise RuntimeError("CUDA unavailable")
    return initial


def run(binary, jobs, arg="--batch", env=None):
    proc = subprocess.run(
        [B / binary, arg],
        text=True,
        capture_output=True,
        env=env,
        input="".join(" ".join(flags(j) if isinstance(j, dict) else j) + "\n" for j in jobs),
        timeout=600,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError((binary, proc.returncode, proc.stderr[-400:], proc.stdout[-450:]))
    return proc.stdout


def main():
    (RAW / "pipeline").mkdir(parents=True, exist_ok=True)
    dev = start()
    data = {
        "start": dev,
        "pins": PINS,
        "toolkit": subprocess.check_output(["nvcc", "--version"], text=True),
        "binaries": {
            n: sha((B / n).read_bytes())
            for n in [
                "controls",
                "gemm/fixed_s2",
                "gemm/fixed_s3",
                "gemm/fixed_ring",
                "moe/moe_resource_ring",
                "attention/prefill",
                "attention/decode",
            ]
        },
    }
    rows = subprocess.check_output([B / "controls"], text=True).splitlines()
    data["local"] = [
        {"mode": int(m), "blocks": int(b), "steps": int(n), "ns": list(map(float, t))}
        for m, b, n, *t in map(str.split, rows)
    ]
    for stage in (2, 3):
        jobs = [
            {
                "m": 128,
                "n": 64 * b,
                "k": 64,
                "steps": steps,
                "mode": mode,
                "clusters": b,
                "batch": 8,
                "samples": 30,
                "repeats": 16,
                "warmup": 8,
            }
            for mode in ("skeleton", "epilogue", "store", "mma")
            for b in (1, 32, 148)
            for steps in (1, 8, 32)
        ]
        data["fixed" + str(stage)] = series(B / f"gemm/fixed_s{stage}", jobs)
    data["ring"] = series(
        B / "gemm/fixed_ring",
        [
            {"mode": mode, "m": 128, "n": 64 * b, "steps": steps, "stages": s, "repeat": 1, "cold": 0}
            for s in (2, 3)
            for b in (1, 32, 148)
            for mode in ("joint", "copy", "mma")
            for steps in (8, 24, 48)
        ],
    )
    jobs = [
        {"mode": mode, "hist": "128", "n": 64 * b, "k": 64 * steps, "samples": 30}
        for mode in ("idle", "lookup", "output", "mma", "burst", "copy", "ring")
        for b in (1, 32, 148)
        for steps in (1, 8, 32)
    ]
    data["grouped"] = []
    for j, line in zip(jobs, run("moe/moe_resource_ring", jobs).splitlines(), strict=True):
        r = json.loads(line)
        assert r["correct"]
        data["grouped"].append(dict(job=j, **r))
    data["footprint"] = {}
    for op, params in [
        ("prefill", ["--q=256", "--mask=causal", "--causal-type=qend"]),
        ("decode", ["--cache-only"]),
    ]:
        cmd = [
            B / "attention" / op,
            "--b=1",
            "--h=32",
            "--h_k=4",
            "--k=256",
            "--d=128",
            "--iterations=8",
            "--verify",
            *params,
        ]
        r = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            env=dict(os.environ, LD_PRELOAD=str((B / "trace.so").absolute())),
            check=True,
        )
        assert "[OK]" in r.stdout
        record = next(
            l
            for l in r.stderr.splitlines()
            if l.startswith("activity ") and "device_kernel" in l and "fmha" in l
        )
        data["footprint"][op] = record
    data["end"] = inventory(dev["index"])
    save(RAW / "controls.json", data)
    for key in ("fixed2", "fixed3", "ring", "grouped"):
        print(key, [round(median(r["samples_us"]), 3) for r in data[key]])
    print(data["footprint"])


if __name__ == "__main__":
    main()
