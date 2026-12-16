"""Fit the KV writer with native append probes only."""

from statistics import median

from arch_sim.core.codec import digest, load


def fit(p):
    rows = load("data/raw/b200/attention/writer.json")

    def points(group):
        return [(r["case"]["b"] * r["case"]["q"], median(r["samples"])) for r in rows if r["key"] == group]

    p.pop("profile_id", None)
    for dtype in ("bf16", "fp8"):
        data = points("dense_" + dtype)
        p["paged"][dtype]["update_us"] = dict.fromkeys(
            p["paged"][dtype]["dispatch"], median(t for _, t in data)
        )
    p["absorbed"]["update_us"] = dict.fromkeys(
        p["absorbed"]["dispatch"], median(t for _, t in points("mla_paged_bf16"))
    )
    # Theil-Sen, in microseconds per MB of appended BF16 latent data.
    pts = points("prefill_bf16")
    slope = median((v - u) / (y - x) for x, u in pts for y, v in pts if y > x)
    offset = median(u - slope * x for x, u in pts)
    assert min(slope, offset) > 0
    p["expanded"]["writer"] = [offset, slope * 1e6 / 1152]
    p["sources"]["native_writer"] = digest(rows)
    return dict(p, profile_id=digest(p))
