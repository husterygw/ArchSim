"""Identify fixed-template refill and online handoff services without complete kernels."""

from statistics import median

from arch_sim.core.codec import digest, load

from .controls import RAW
from .controls import build as controls


def build(src):
    base = controls(src)
    previous = base.pop("profile_id")
    if digest(base) != previous:
        raise ValueError("base profile identity mismatch")
    raw = load(RAW / "pipeline/probes.json")
    if raw["start"]["uuid"] != raw["end"]["uuid"] or "B200" not in raw["start"]["name"]:
        raise ValueError("wrong device")
    p = base["params"]
    checks = []

    def ns(row):
        sample = row["samples_us"]
        if not row.get("correct", True) or len(sample) < 30 or min(sample) <= 0:
            raise ValueError("invalid probe")
        return 1000 * median(sample)

    def line(label, values, lo, mid, hi):
        slope = (values[hi] - values[lo]) / (hi - lo)
        checks.append(
            {"probe": label, "actual_ns": values[mid], "estimated_ns": values[lo] + slope * (mid - lo)}
        )
        return slope

    def scan(s, b, cache):
        return {
            x["job"]["steps"]: ns(x)
            for x in raw["loop"][str(s)]
            if x["job"]["n"] == 64 * b and x["job"]["cache"] == cache and x["job"]["pitch"] == x["job"]["k"]
        }

    for s in [2, 3]:
        prefix = f"s{s}_"
        resident = []
        for b in (1, 32, 74, 128, 148):
            mma = {
                x["job"]["steps"]: ns(x)
                for x in raw["store"][str(s)]
                if x["job"]["mode"] == "mma" and x["job"]["clusters"] == b
            }
            resident.append((mma[48] - mma[8]) / 40)
        compute = median(resident)
        periods = {}
        for cache in ("hot", "cold"):
            periods[cache] = median(
                line(f"s{s}.{b}.{cache}", scan(s, b, cache), 8, 24, 48) for b in (1, 32, 74)
            )
        p[prefix + "wait"] = compute - p["tc_ns"]
        p[prefix + "issue"] = periods["hot"] - compute
        # The issue slot is already charged on the critical path. The
        # next use of this buffer is depth steps away.
        p[prefix + "refill"] = max(0, s * periods["cold"] - periods["hot"])
    # Upper service rate of the contiguous, two-credit tensor load stream.
    # The reference tile is full. Charge only source bytes on ingress.
    sat = scan(2, 148, "hot")
    p["stream_bytes_ns"] = (
        148
        * 24576
        * 64
        / (
            sat[64]
            - (
                sat[8]
                - 8 * median((scan(2, b, "hot")[48] - scan(2, b, "hot")[8]) / 40 for b in (1, 32, 74))
            )
        )
    )
    retain = load(RAW / "pipeline/retention.json")
    if (
        retain["binary"] != raw["binaries"]["round2/loop2"]
        or retain["start"]["uuid"] != raw["start"]["uuid"]
    ):
        raise ValueError("unmatched retention controls")
    p["warm_window_bytes"] = int(
        median(
            (r["blocks"] * 64 + r["m"]) * 4096 * 2 - r["read_bytes"]
            for r in retain["rows"]
            if r["blocks"] == 148
        )
    )
    base["sources"]["retention"] = digest(retain)
    for route in ("prefill", "decode"):
        first = []
        rates = {}
        for role in ("pipe", "common", "stats"):
            for b in (1, 32, 74, 128, 148):
                t = {
                    (x["cache"], x["steps"]): ns(x)
                    for x in raw["attention"]
                    if x["role"] == role and x["blocks"] == b and x["route"] == route
                }
                first.append(t["evicted", 2] - t["warm", 2])
                rates[role, b] = line(
                    f"{route}.{role}.{b}", {n: t["warm", n] for n in (2, 6, 10)}, 2, 6, 10
                )
        p[route + "_first_miss"] = max(0, median(first))
        if route == "prefill":
            # Use only the exposed excess over low-pressure producer service.
            p["prefill_pressure"] = max(
                0, median(rates[role, 148] - rates[role, 32] for role in ("pipe", "common", "stats"))
            )
    causal = load(RAW / "pipeline/causal.json")
    if causal["start"]["uuid"] != raw["start"]["uuid"]:
        raise ValueError("causal control mismatch")
    delta = {}
    for x in causal["rows"]:
        delta[x["role"], x["blocks"], x["steps"], x["query"]] = ns(x)

    def excess(b, n):
        return sum(
            sign * (delta[role, b, n, 512] - delta[role, b, n, 256])
            for role, sign in [("stats", 1), ("common", -1)]
        )

    p["prefill_skew"] = median(excess(148, n) for n in (4, 8))
    base["sources"]["causal"] = digest(causal)
    envelope = load(RAW / "pipeline/envelope.json")
    if envelope["start"]["uuid"] != raw["start"]["uuid"]:
        raise ValueError("timing device mismatch")
    base["sources"]["envelope"] = digest(envelope)
    empty = {int(k): median(v) for k, v in envelope["samples_ns"].items()}
    step = line("cuda_graph", empty, 1, 8, 32)
    p["graph_envelope"] = empty[1] - step
    if min(p.values()) < 0:
        raise ValueError("negative service")
    base["sources"].update(probes=digest(raw), base=previous)
    base["schema"] = "b200.fixed.native.2"
    profile = dict(base, profile_id=digest(base))
    return profile
