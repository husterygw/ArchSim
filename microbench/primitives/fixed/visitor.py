import json
import subprocess
from statistics import median

from .calibrate import RAW, B, run, save, sha, start

if __name__ == "__main__":
    d = {"start": start(), "sha": sha((B / "auxiliary").read_bytes())}
    d["activation"] = {
        n: list(map(float, ns))
        for n, *ns in map(str.split, subprocess.check_output([B / "auxiliary"], text=True).splitlines())
    }
    jobs = [
        {
            "hist": ",".join(["32"] * e),
            "n": 64,
            "k": 64,
            "workers": 1,
            "mode": mode,
            "samples": 30,
            "cache": cache,
            "mapping": mapid,
        }
        for mode in ("idle", "lookup", "output")
        for cache in ("hot", "cold")
        for mapid in ("lookup", "indexed")
        for e in (1, 4, 16, 32)
    ]
    d["visits"] = []
    for job, line in zip(jobs, run("moe/moe_fixed_grouped", jobs).splitlines(), strict=True):
        r = json.loads(line)
        if not r["correct"]:
            raise RuntimeError(job)
        d["visits"].append(dict(job=job, **r))
    print([round(median(x["samples_us"]), 2) for x in d["visits"]])
    print({k: median(v) for k, v in d["activation"].items()})
    save(RAW / "visitor.json", d)
