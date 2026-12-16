"""Isolate launch protocol, predicated readout, and contiguous versus reused addresses."""

from statistics import median

from microbench.primitives.collect import sha

from .calibrate import RAW, B, save, series, start

if __name__ == "__main__":
    doc = {"start": start(), "binaries": {}}
    for s in [2, 3]:
        b = B / f"gemm/fixed_s{s}"
        jobs = [
            {
                "m": 128,
                "n": 64 * blocks,
                "k": 64,
                "steps": 1,
                "mode": "skeleton",
                "clusters": blocks,
                "cache": cache,
                "samples": 30,
            }
            for cache in ["cold", "hot"]
            for blocks in [1, 148, 296, 592]
        ]
        jobs += [
            {
                "m": m,
                "n": 64,
                "k": 64,
                "steps": 1,
                "mode": "store",
                "clusters": 1,
                "cache": "hot",
                "samples": 30,
            }
            for m in [1, 16, 32, 64, 96, 128]
        ]
        doc[str(s)] = series(b, jobs)
        doc["binaries"][b.name] = sha(b.read_bytes())
    b = B / "gemm/fixed_ring"
    doc["binaries"][b.name] = sha(b.read_bytes())
    jobs = [
        {"mode": "joint", "m": 128, "n": 64 * blocks, "steps": n, "stages": s, "repeat": 0, "cold": c}
        for s in [2, 3]
        for c in (0, 1)
        for blocks in (1, 74, 148)
        for n in (16, 32, 48, 64, 65, 80)
    ]
    doc["ring"] = series(b, jobs)
    save(RAW / "pressure.json", doc)
    for k in ("2", "3", "ring"):
        d = doc[k]
        assert all(x["correct"] for x in d)
        for i in range(0, len(d), 6 if k == "ring" else 14):
            print(k, *[round(median(x["samples_us"]), 2) for x in d[i : i + (6 if k == "ring" else 14)]])
