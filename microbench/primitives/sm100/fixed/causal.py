"""Isolate prefill CTA grid order and causal span with no complete attention outputs."""

import os
import re
from statistics import median

from .calibrate import B, run, save, sha, start
from .probes import ROOT


def main():
    data = {"start": start(), "rows": [], "binaries": {}}
    for role in ("pipe", "stats", "common"):
        name = "attention/prefill_" + role
        data["binaries"][name] = sha((B / name).read_bytes())
        cases = []
        jobs = []
        for n in (4, 8):
            for blocks in (4, 32, 72, 128, 148):
                for q in (256, 512):
                    h = blocks // (q // 256)
                    cases.append({"role": role, "blocks": blocks, "query": q, "steps": n})
                    args = [
                        "--b=1",
                        f"--h={h}",
                        "--h_k=1",
                        "--d=128",
                        "--iterations=8",
                        "--verbose",
                        f"--q={q}",
                        f"--k={128 * n}",
                        "--mask=causal",
                        "--causal-type=qend",
                    ]
                    jobs.extend([args] * 5)
        raw = run(name, jobs, env=dict(os.environ, ATTENTION_SIM_CACHE_PROTOCOL="warm"))
        rows = re.findall("^samples_us (.+)$", raw, re.MULTILINE)
        if len(rows) != len(jobs):
            raise RuntimeError("missing observations")
        for i, c in enumerate(cases):
            v = [float(x) for line in rows[i * 5 : i * 5 + 5] for x in line.split()]
            data["rows"].append(dict(c, samples_us=v))
        print(role, [round(median(x["samples_us"]), 2) for x in data["rows"][-len(cases) :]], flush=True)
    save(ROOT / "causal.json", data)


if __name__ == "__main__":
    main()
