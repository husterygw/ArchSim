from statistics import median

from arch_sim.core.codec import digest, load

from .attention import ROOT


def resource(resource, data):
    if (
        data["resource_id"] != resource["id"]
        or not data["source_sha256"]
        or data["device"] != "NVIDIA B200"
    ):
        raise ValueError("incompatible RM19 microbench")
    profile = {"kind": "rm19_tile", "resource_id": resource["id"], "evidence": digest(data), "tiles": {}}
    samples = data["samples_us"]
    for rows in (32, 128):

        def time(size, rep, rows=rows):
            return median(samples[f"{rows}_{size}_mix_{rep}"])

        # Extra iterations reuse register state, so the marginal service
        # excludes global loads, final writeback and graph submission.
        per_sm = (time("full", 5) - time("full", 1)) / (4 * 8 * (128 // rows))
        if per_sm <= 0:
            raise ValueError("nonpositive tile service")
        profile["tiles"][str(rows)] = {"fill_us": time("fill", 1), "sm_tile_us": per_sm}
    # One shared incremental memory latency for indirect addressing.
    profile["miss_us"] = median(
        median(samples[f"{r}_evicted"]) - median(samples[f"{r}_resident"]) for r in (32, 128)
    )
    return dict(profile, id=digest(profile))


def warp(tile, raw):
    times = {int(i): median(v) for i, v in raw["samples_us"].items()}
    step = (times[3] - times[1]) / 16
    if not times[1] < times[2] < times[3] or raw["sm"] != 148:
        raise ValueError("invalid resident warp sweep")
    data = {"tile_id": tile["id"], "evidence": digest(raw), "sm_issue_us": step}
    return dict(data, id=digest(data))


def cache(hw, tile, rows):
    cap = hw["inventory"]["l2_bytes"]
    cold = [r for r in rows if r["mode"] == "cold" and r["mb"] >= 160]
    hot = [r for r in rows if r["mode"] == "hot"]
    # Midpoint of the independent 50% read-miss transition bracket.
    first = next(i for i, r in enumerate(hot) if r["read"] > (r["mb"] << 19))
    limit = (hot[first - 1]["mb"] + hot[first]["mb"]) << 19
    deferred = median((r["mb"] << 20) - r["write"] for r in cold)
    if not 0 < deferred < cap or not 0 < limit <= cap:
        raise ValueError("invalid measured L2 transition")
    body = {
        "tile_id": tile["id"],
        "evidence": digest(rows),
        "hot_fraction": limit / cap,
        "deferred_fraction": deferred / cap,
    }
    return dict(body, id=digest(body))


def build(hw):
    def read(name):
        return load(ROOT / "recurrent" / (name + ".json"))

    tile = resource(hw, read("probes"))
    return {
        "recurrent_resource": tile,
        "recurrent_warp": warp(tile, read("warp")),
        "recurrent_cache": cache(hw, tile, read("cache")),
    }
