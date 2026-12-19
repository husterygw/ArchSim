"""Independent cluster-level challenger for the compressed MoE schedule.

Each admission issues one panel request per tier. Virtual byte clocks solve
processor sharing exactly between insertions and completions. K steps within
the same cluster retain the production pipeline recurrence. This is an audit
of the assumed visitor order, not evidence of real TRTLLM CTA timestamps.
"""

from collections import OrderedDict
from heapq import heappop, heappush
from math import inf, prod

from arch_sim.operators.moe.recipes.sm100.waves import bandwidth, pipeline


def clusters(hist, stage, interleaved=False):
    height = stage["tile"][0] * stage["cluster"][0]

    def blocks():
        for expert, full, tail in stage["expert_tiles"]:
            if hist[expert] != full * height + tail:
                raise ValueError("tile map inconsistent with histogram")
            for m in range(full):
                yield expert, m, height
            if tail:
                yield expert, full, tail

    order = blocks()
    if interleaved:
        order = sorted(order, key=lambda x: x[1])
    for expert, m, valid in order:
        for n in range(stage["nt"]):
            yield expert, m, n, valid, height - valid


def duration(hist, stage, p, s, pressure, interleaved=False):
    tasks = iter(clusters(hist, stage, interleaved))
    panel = stage["weight"] / stage["nt"]
    capacity = int(s["capacity"] // panel)
    lru = OrderedDict()
    seen = set()
    active = {}
    queues = {"hbm": [], "l2": []}
    clock = dict.fromkeys(queues, 0.0)
    finished = []
    depth, steps = stage["depth"], stage["steps"]
    wave = stage["waves"][0]
    load = prod(stage["cluster"]) * max(1, min(steps, depth) / 2) / s["sm"]
    l2_load = prod(stage["cluster"]) * max(1, min(steps, depth) / stage["copy_streams"]) / s["sm"]
    # Repeated gather addresses contend across the whole resident group.
    # Use the calibrated demand per admitted M block for the shared stall.
    mask = 0.0
    if stage["masked"] and stage["gather_slots"]:
        width = min(stage["slots"], stage["cluster_count"])
        rate = bandwidth(p, s, "l2", width * load * s["l2_load"])
        span = min(steps, p.get("mask_span_k", inf) / stage["tile"][2])
        mask = stage["gather_slots"] * span * p["mask_us"] / s["gather"]
        if "mask_span_k" in p:
            blocks = sum(x > 0 for x in stage["exposed_by_expert"])
            mask = max(
                0.0,
                mask
                - blocks
                * (stage["sector_read"] + stage["output"])
                / stage["cluster_count"]
                * p["l2_exposure"]
                * width
                / rate,
            )
        mask /= sum(stage["blocks"])
    now = 0.0
    issued = 0
    hbm_bytes = 0.0
    exhausted = False
    while True:
        while finished and finished[0] <= now:
            heappop(finished)
        while len(active) + len(finished) < stage["slots"] and not exhausted:
            task = next(tasks, None)
            if task is None:
                exhausted = True
                break
            e, _m, n, valid, _pad = task
            key = (e, n)
            miss = 0.0 if key in lru else (1.0 if key in seen else pressure)
            seen.add(key)
            lru[key] = None
            lru.move_to_end(key)
            if len(lru) > capacity:
                lru.popitem(last=False)
            cold = panel * miss
            hbm_bytes += cold
            hot = (
                (stage["input_payload"] + stage["weight_sectors"]) / stage["cluster_count"]
                + (stage["output"] + stage["input_scale"]) * valid / (stage["rows"] * stage["nt"])
            ) * (p.get("l2_exposure", 1.0) if stage["template_residual"] else 1.0)
            gather = mask
            active[issued] = [now, gather, 1 + int(cold > 0), 0.0]
            for tier, demand in (("l2", hot), ("hbm", cold)):
                if demand:
                    heappush(queues[tier], (clock[tier] + demand, issued))
            issued += 1
        if not active:
            if not finished:
                break
            now = finished[0]
            continue
        speed = {}
        delta = finished[0] - now if finished else inf
        for tier, q in queues.items():
            if q:
                speed[tier] = bandwidth(
                    p, s, tier, len(q) * (l2_load if tier == "l2" else load) * s[tier + "_load"]
                ) / len(q)
                delta = min(delta, max(0, q[0][0] - clock[tier]) / speed[tier])
        now += delta
        for tier, rate in speed.items():
            clock[tier] += delta * rate
            q = queues[tier]
            while q and q[0][0] <= clock[tier] + 1e-5:
                _, idx = heappop(q)
                if tier == "l2":
                    active[idx][3] = now - active[idx][0]
                active[idx][2] -= 1
                if active[idx][2] == 0:
                    start, gather, _, hot = active.pop(idx)
                    service = max(now - start, hot + gather)
                    elapsed = pipeline(steps, depth, service / steps, wave["ready"], wave["mma"])
                    if (
                        stage["fused"]
                        and p["precision"] in ("fp8", "nvfp4")
                        and issued < stage["cluster_count"]
                    ):
                        elapsed = max(elapsed, stage["drain"])
                    heappush(finished, max(now, start + elapsed))
    assert issued == stage["cluster_count"]
    return stage["setup"] + now + stage["drain"], hbm_bytes


def replay(hist, route, p, s, pressure):
    total = previous = 0.0
    for row in route["stages"]:
        us = duration(hist, row, p, s, pressure)[0] if "tile" in row else row["us"]
        overlap = 0 if row["stage"] == "routing_workspace" else p["aux"]["overlap"] * min(previous, us)
        total += us - overlap
        previous = us
    return total
