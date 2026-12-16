"""Stage controls with output disabled, independent of workload timing."""

import os
import re
from statistics import median

from arch_sim.core.codec import save
from microbench.primitives.collect import inventory, series, sha

from .calibrate import RAW, B, run, start

ROOT = RAW / "pipeline"
GRID = (1, 32, 74, 128, 148)


def collect():
    dev = start()
    data = {"start": dev, "binaries": {}, "loop": {}, "waits": {}, "store": {}, "attention": []}

    def register(name):
        path = B / name
        data["binaries"][name] = sha(path.read_bytes())
        return path

    for s in (2, 3):
        for name in ("loop", "waits"):
            jobs = [
                {
                    "m": 128,
                    "n": 64 * b,
                    "k": n * 64,
                    "steps": n,
                    "batch": 1,
                    "cache": c,
                    "pitch": n * 64 + pad,
                    "samples": 30,
                }
                for c in ["hot", "cold"]
                for b in GRID
                for n in ((8, 24, 48, 64) if name == "loop" else (48,))
                for pad in ([0, 64] if n == 64 else [0])
            ]
            data[name][s] = series(register(f"round2/{name}{s}"), jobs)
            print(s, name, [round(median(x["samples_us"]), 2) for x in data[name][s]], flush=True)
        jobs = [
            {"m": m, "n": b * 64, "k": 64, "clusters": b, "steps": 1, "mode": "store", "samples": 30}
            for b in GRID
            for m in (7, 64, 128)
        ]
        jobs += [
            {"m": 128, "n": b * 64, "k": 64, "clusters": b, "steps": n, "mode": op, "samples": 30}
            for b in GRID
            for op in ("mma", "copy")
            for n in (8, 48)
        ]
        data["store"][s] = series(register(f"gemm/fixed_s{s}"), jobs)
        save(B / "round2/probes.partial", data)
    for route in ("prefill", "decode"):
        for role in ("common", "pipe", "stats"):
            binary = f"attention/{route}_{role}"
            register(binary)
            for cache in ("warm", "evicted"):
                keys = []
                jobs = []
                for b in GRID:
                    for steps in (2, 6, 10):
                        args = [f"--b={b}", "--h=1", "--h_k=1", "--d=128", "--iterations=16", "--verbose"]
                        args += (
                            ["--q=256", f"--k={steps * 128}", "--mask=causal", "--causal-type=qend"]
                            if route == "prefill"
                            else ["--cache-only", f"--k={steps * 64}"]
                        )
                        keys.append((b, steps))
                        jobs.extend([args] * 5)
                output = run(binary, jobs, env=dict(os.environ, ATTENTION_SIM_CACHE_PROTOCOL=cache))
                lines = re.findall("^samples_us (.+)$", output, re.MULTILINE)
                assert len(lines) == len(jobs)
                for i, (b, n) in enumerate(keys):
                    samples = [float(x) for line in lines[5 * i : 5 * i + 5] for x in line.split()]
                    assert len(samples) >= 30 and min(samples) > 0
                    data["attention"].append(
                        {
                            "route": route,
                            "role": role,
                            "cache": cache,
                            "blocks": b,
                            "steps": n,
                            "samples_us": samples,
                        }
                    )
                print(
                    route,
                    role,
                    cache,
                    [round(median(x["samples_us"]), 2) for x in data["attention"][-15:]],
                    flush=True,
                )
    data["end"] = inventory(dev["index"])
    save(ROOT / "probes.json", data)


if __name__ == "__main__":
    collect()
