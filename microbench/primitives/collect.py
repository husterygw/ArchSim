"""Collect raw B200 evidence with one isolated GPU. Never writes to the pinned trees."""

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path

from arch_sim.calibration.build import PINS
from arch_sim.core.codec import save

BIN = Path("build/probes")
FIELDS = "index,uuid,name,driver_version,utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu"


def output(*args):
    return subprocess.check_output(args, text=True, timeout=180)


def inventory(index):
    line = output("nvidia-smi", "-i", str(index), "--query-gpu=" + FIELDS, "--format=csv,noheader,nounits")
    return dict(zip(FIELDS.split(","), next(csv.reader([line], skipinitialspace=True)), strict=True))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def flags(job):
    return [v for k, a in job.items() for v in ("--" + k, str(a))]


def series(binary, jobs):
    lines = "".join(" ".join(flags(j)) + "\n" for j in jobs)
    result = subprocess.run(
        [binary, "--server"], input=lines, text=True, capture_output=True, timeout=240, check=True
    )
    rows = []
    for job, line in zip(jobs, result.stdout.splitlines(), strict=True):
        row = json.loads(line)
        if not row.get("correct") or len(row["samples_us"]) < 7:
            raise ValueError((job, line[:160], result.stderr[-400:]))
        for k in ["body_ns", "cta_ns", "cta_cycles", "trace_ns"]:
            row.pop(k, None)
        rows.append(dict(job=job, **row))
    return rows


def collect(out, index):
    if out.exists():
        raise ValueError("choose a new raw output directory")
    start = inventory(index)
    if "B200" not in start["name"] or int(start["memory.used"]) > 256 or int(start["utilization.gpu"]) > 0:
        raise RuntimeError(start)
    os.environ["CUDA_VISIBLE_DEVICES"] = start["uuid"]
    # Keep the CUDA driver initialized across child processes.
    import ctypes

    driver = ctypes.CDLL("libcuda.so.1")
    if driver.cuInit(0) != 0:
        raise RuntimeError("CUDA init failed")
    env = {
        "start": start,
        "pins": PINS,
        "nvcc": output("nvcc", "--version").strip(),
        "binaries": {},
        "scripts": {
            str(p): sha(p.read_bytes())
            for p in map(
                Path,
                [
                    "microbench/primitives/build.sh",
                    "microbench/primitives/memory.cu",
                    "microbench/primitives/collect.py",
                    "microbench/primitives/sm100/CMakeLists.txt",
                    "microbench/primitives/sm100/attention/kv_bandwidth.cu",
                    *sorted(Path("microbench/primitives/sm100/gemm").glob("*")),
                ],
            )
        },
    }
    for name in ("memory", "kv", "gemm/fixed_s2", "gemm/fixed_ring", "gemm/launch_cost"):
        b = BIN / name
        env["binaries"][name] = {
            "sha256": sha(b.read_bytes()),
            "sass_sha256": sha(output("cuobjdump", "--dump-sass", b).encode()),
        }
    out.mkdir(parents=True)

    def record(name, rows):
        print(name, len(rows), flush=True)
        save(out / (name + ".json"), rows)
        env[name] = inventory(index)

    record("device", json.loads(output(BIN / "gemm/fixed_s2", "--mode", "inventory")))
    for name, cmd in [("memory", ["memory"]), ("kv", ["kv"]), ("ready", ["kv", "--latency"])]:
        data = output(BIN / cmd[0], *cmd[1:])
        record(
            name,
            [
                {
                    k: (v if k == "transport" else float(v) if k in ("us", "bytes_per_us") else int(v))
                    for k, v in row.items()
                }
                for row in csv.DictReader(io.StringIO(data))
            ],
        )
    jobs = [
        {
            "mode": mode,
            "steps": n,
            "clusters": b,
            "m": 128,
            "n": 64,
            "k": 64,
            "batch": 8,
            "samples": 13,
            "warmup": 6,
            "repeats": 16,
        }
        for b in (1, 148)
        for mode in ("mma", "independent", "store", "skeleton", "scheduler", "epilogue")
        for n in (16, 32, 48, 64, 96)
    ]
    record("fixed", series(BIN / "gemm/fixed_s2", jobs))
    jobs = [
        {"mode": mode, "m": 128, "n": 64 * b, "steps": n, "stages": s, "repeat": 0, "cold": 0}
        for b in (1, 148)
        for mode in ("mma", "copy", "joint")
        for s in (2, 3)
        for n in (16, 32, 48, 64, 96)
    ]
    record("ring", series(BIN / "gemm/fixed_ring", jobs))
    control = []
    for mode in ("empty", "barriers", "alloc_free"):
        for b in (1, 148):
            for rounds in (1,) if mode == "empty" else (16, 32, 48, 64, 96):
                job = {"mode": mode, "blocks": b, "rounds": rounds}
                r = json.loads(output(BIN / "gemm/launch_cost", *flags(job)))
                if not r["correct"]:
                    raise ValueError(job)
                control.append(dict(job=job, **r))
    record("control", control)
    env["timing"] = "CUDA events; graph for fixed/ring/control, eager batched kernels for memory/kv/ready"
    env["correctness"] = (
        "exit code checked; fixed/ring/control per-row flags; memory/kv/ready sampled data checks in CUDA"
    )
    env["windows"] = (
        "memory 8 warmup + 11 x 16 launches; kv and ready 7 windows; ring 4 warmup + 13 x 8; control 8 warmup + 21 x 32; fixed per job"
    )
    save(out / "environment.json", env)
    for banks in (1, 4):
        cmd = [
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
            "dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum",
            BIN / "memory",
            "counter",
            str(banks),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
        (out / f"counter_{banks}.csv").write_text(p.stdout if p.returncode == 0 else p.stdout + p.stderr)
        print("counter", banks, p.returncode, flush=True)
        p.check_returncode()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    collect(args.out, args.gpu)
