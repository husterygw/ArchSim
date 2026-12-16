"""Isolate offline QK, PV and online costs via three matched, incomplete CUTLASS kernels."""

import os
import re
from statistics import median

from arch_sim.core.codec import save
from microbench.primitives.collect import sha

from .calibrate import RAW, B, run, start


def collect():
    doc = {"device": start(), "results": {}, "binaries": {}}
    for name in ("prefill", "decode", "wide"):
        for role in ("pipe", "common", "stats"):
            op = "attention/" + ("decode" if name == "wide" else name) + "_" + role
            doc["binaries"][op] = sha((B / op).read_bytes())
            jobs = []
            keys = []
            for b in (1, 32, 148):
                for steps in (4, 8, 16):
                    # Perturb the prefix of one query tile. Do not change its launch footprint.
                    key = f"{name}.{role}.{b}.{steps}"
                    args = [
                        f"--b={b}",
                        "--h=32" if name == "wide" else "--h=1",
                        "--h_k=1",
                        "--d=128",
                        "--iterations=16",
                        "--verbose",
                    ]
                    if name == "prefill":
                        args += ["--q=256", f"--k={steps * 128}", "--mask=causal", "--causal-type=qend"]
                    else:
                        args += ["--cache-only", f"--k={steps * 64}"]
                    for _ in range(5):
                        jobs.append(args)
                        keys.append(key)
            text = run(op, jobs, env=dict(os.environ, ATTENTION_SIM_CACHE_PROTOCOL="warm"))
            rows = re.findall("^samples_us (.+)$", text, re.MULTILINE)
            for key, row in zip(keys, rows, strict=True):
                doc["results"].setdefault(key, []).extend(map(float, row.split()))
            print(
                op,
                [round(median(v), 3) for k, v in doc["results"].items() if k.startswith(name + "." + role)],
                flush=True,
            )
    save(RAW / "detached.json", doc)


if __name__ == "__main__":
    collect()
