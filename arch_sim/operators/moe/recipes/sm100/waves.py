"""Compressed homogeneous waves and an explicit K-step DAG for each distinct wave."""

from math import ceil, log2, prod

from arch_sim.core.physical import streaming_miss
from arch_sim.core.scaling import DeviceScaling, equivalent_load
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.common import Unsupported
from arch_sim.operators.moe.auxiliary import service

from .panels import masks, shared_time, weight_traffic
from .precision import MXFP4, activation_bytes, geometry, weights


def supply(p, device, boost="", factor=1.0):
    device_scale = DeviceScaling.between(device, source_spec())
    sku = device_scale.sku
    if sku not in p["peak"]:
        raise Unsupported("target lacks confirmed MXFP4 x MXFP8 capability")
    sm = device["num_sms"]
    local = device_scale.sms
    scalar = device_scale.clock
    resources = device_scale.resources(device)
    hbm = resources["hbm"]
    copy = resources["copy"] / local
    sfu = resources["sfu"] / local

    def scale(k):
        return factor * (1.2 if k == boost else 1)

    return {
        "sm": sm,
        "capacity": device["l2_capacity_bytes"],
        "issue": scalar * scale("tensor"),
        "tensor": device_scale.peak(p["peak"]) / 1e6 / sm * scale("tensor"),
        "l2": resources["l2"] * scale("l2"),
        "l2_load": equivalent_load(local, copy, resources["l2"]),
        "sfu": sfu * scale("sfu"),
        "copy": copy * scale("copy"),
        "hbm": hbm * scale("hbm"),
        "hbm_load": equivalent_load(local, copy, hbm),
        "memory": p["bandwidth"]["hbm"][1] * hbm * scale("hbm"),
        "ready": scale("ready") / factor,
        "drain": scale("drain") / factor,
        "scalar": scalar * scale("auxiliary"),
        "aux": scale("auxiliary"),
        "routing": scale("routing") / factor,
        "clock": factor,
        "gather": min(scalar, copy) * scale("gather"),
    }


def footprint(c, hists):
    dt, h, i, t = c["precision"], c["hidden_size"], c["inter_size"], c["num_tokens"]
    active = sum(any(x) for x in zip(*hists, strict=True))
    size = active * (weights(dt, 2 * i, h) + weights(dt, h, i))
    if dt == MXFP4:
        return size + activation_bytes(dt, t, h) + 2 * t * h + activation_bytes(dt, max(map(sum, hists)), i)
    return size + 2 * t * (h + i * c["topk"])


def pipeline(steps, depth, copy, ready, mma):
    # Exact recurrence for a ring with uniform service intervals and depth credits.
    interval = max(copy, mma)
    first = max(copy, ready) + mma
    cycles, left = divmod(steps - 1, depth)
    return first + cycles * max(interval * depth, first) + left * interval


def tensor_step(work, dt, p, s, used):
    """One K step in us. Throughput and issue floors constrain the same work."""
    flops = 2 * prod(work["tile"])
    peak = flops / s["tensor"]
    m, n, k = work["instruction"]
    # Only the probed 1-SM K-major layouts have an independent issue bound.
    # Cluster K partners issue independently. Never divide per-SM work twice.
    if m != 128 or n not in (8, 16, 32, 64):
        return peak, 0.0, 0.0
    key = "wide" if n == 64 else "narrow"
    used.add("mma_ns." + key)
    instructions = flops / (2 * m * n * k)
    issue = instructions * p["mma_ns"][key] / (1000 * s["issue"])
    scale = 0.0
    if dt in (MXFP4, "nvfp4"):
        # Each paired TMEM copy delivers up to 4 scale bytes per row of
        # both operands. Global/L2 scale traffic is already in sector_read.
        group = 16 if dt == "nvfp4" else 32
        pairs = ceil(work["tile"][2] / (4 * group))
        used.add("mma_ns.scale_pair")
        scale = pairs * p["mma_ns"]["scale_pair"] / (1000 * s["copy"])
    return max(issue, peak), scale, issue


def bandwidth(p, s, tier, load, used=None):
    low, high = p["bandwidth"][tier]
    if used is not None:
        used.add(tier + ".sm")
        if load > 1:
            used.add(tier + ".peak")
    if load <= 1:
        return load * low * s[tier]
    return (low + min(1, (load - 1) / 2) * (high - low)) * s[tier]


def projection(work, dt, p, s, pressure, used):
    slots = s["sm"] // prod(work["cluster"])
    if not slots:
        raise Unsupported("cluster cannot be placed")
    blocks, clusters = work["blocks"], work["cluster_count"]
    if not clusters:
        used.add("startup")
        setup = p["startup"] / s["clock"]
        return dict(
            work,
            setup=setup,
            us=setup,
            drain=0.0,
            waves=[],
            hbm_bytes=0,
            first_touch_bytes=0,
            refetch_bytes=0,
            slots=slots,
        )
    steps, depth = work["steps"], work["depth"]
    ck = work["cluster"][2]
    first, repeat = weight_traffic(work, s["capacity"], pressure)
    hbm = first + repeat
    l, r = p["ready"]
    used.update(["startup", "drain", "ready.l2"])
    if pressure:
        used.add("ready.hbm")
    # Static FP8 W2 consumes the freshly materialized intermediate. For
    # an expert with repeated M tiles, only cold weight panels carry HBM
    # ready latency. W13 also depends on indirect activation reads.
    if dt == "fp8" and work["stage"] == "w2":
        pressure = hbm / (work["weight"] * sum(blocks) * work["cluster"][0])
    # The excess miss latency is not a bandwidth term.
    latency = (l / s["copy"] + ((r - l) * pressure + log2(ck) * l / ceil(steps / depth)) / s["clock"]) / s[
        "ready"
    ]
    turn = 4 * prod(work["tile"][:2]) * p["drain"] / (s["drain"] * s["copy"])
    mma, scale_time, issue = tensor_step(work, dt, p, s, used)
    latency = max(latency, scale_time)
    setup = p["startup"] / s["clock"]
    total = setup + turn
    waves = []
    full, tail = divmod(clusters, slots)

    for count, width in ((full, slots), (1, tail)):
        if not count or not width:
            continue
        share = width / clusters
        occupancy = width * prod(work["cluster"]) / s["sm"]
        load = occupancy * max(1, min(steps, depth) / 2)
        l2_load = occupancy * max(1, min(steps, depth) / work["copy_streams"])
        l2 = (
            (work["sector_read"] + work["output"])
            * share
            / bandwidth(p, s, "l2", l2_load * s["l2_load"], used)
        )
        if work["template_residual"] and "l2_exposure" in p:
            l2 *= p["l2_exposure"]
            used.add("l2_exposure")
        cold = hbm * share / bandwidth(p, s, "hbm", load * s["hbm_load"], used) if hbm else 0.0
        gather = 0.0
        if work["masked"] and work["gather_slots"]:
            used.add("mask_us")
            span = steps
            if dt == "nvfp4":
                used.add("mask_span_k")
                span = min(steps, p["mask_span_k"] / work["tile"][2])
            # Each active cluster pays the mean shared stall once, including
            # a partial final wave. Unoccupied slots cannot hide that stall.
            gather = work["gather_slots"] / sum(blocks) * span * p["mask_us"] / s["gather"]
            if dt == "nvfp4":
                # In the prepared-index path the exposed reads contend across active SMs.
                # The fused router uses the original shared workspace stall.
                if work["prepared_indices"]:
                    gather *= occupancy
                gather = max(0, gather - l2 * sum(x > 0 for x in work["exposed_by_expert"]) / sum(blocks))
        # First-touch weights per expert and repeated L2 reads per M block.
        hot = l2 + gather
        link = shared_time(work, hot, cold, slots)
        span = pipeline(steps, depth, link / steps, latency, mma)
        period = max(turn, span) if dt in ("fp8", "nvfp4") and work["fused"] else span
        last = width == tail or not tail
        duration = count * period - (period - span if last else 0)
        waves.append(
            {
                "repeat": count,
                "active": width,
                "copy": link / steps,
                "ready": latency,
                "mma": mma,
                "issue_floor": issue,
                "scale_delivery": scale_time,
                "l2": l2,
                "hbm": cold,
                "gather": gather,
                "expert_exposure": max(0, link - max(hot, cold)),
                "span": span,
                "period": period,
                "duration": duration,
            }
        )
        total += duration
    return dict(
        work,
        setup=setup,
        drain=turn,
        waves=waves,
        us=total,
        hbm_bytes=hbm,
        first_touch_bytes=first,
        refetch_bytes=repeat,
        slots=slots,
    )


def schedule(inputs, p, s, *, detail=True):
    c, histograms, stages, _, _ = inputs
    dt = c["precision"]
    size = footprint(c, histograms)
    pressure = streaming_miss(size, s["capacity"])
    routes = []
    used = {"aux.overlap"}
    for hist, seq, holes in zip(histograms, stages, masks(c, histograms, stages), strict=True):
        rows = []
        end = 0.0
        for node in seq:
            if node.tile:
                stage = projection(
                    geometry(c, hist, node, p["catalog"], holes=holes if node.kind == "w13" else None),
                    dt,
                    p,
                    s,
                    pressure,
                    used,
                )
            else:
                stage = service(c, hist, node, s, p["aux"], used)
                if node.kind in ("routing", "routing_workspace"):
                    stage["setup"] /= s["routing"]
                    stage["lanes"] = {k: v / s["routing"] for k, v in stage["lanes"].items()}
                    stage["us"] /= s["routing"]
            overlap = (
                p["aux"]["overlap"] * min(rows[-1]["us"], stage["us"])
                if rows and node.kind != "routing_workspace"
                else 0.0
            )
            stage.update(overlap=overlap, start=end - overlap, kernel=node.symbol)
            end = stage["start"] + stage["us"]
            rows.append(stage)
        routes.append({"us": end, "stages": rows})
    return {
        "routes": routes,
        "parameters": sorted(used) if detail else None,
        "working_set": size,
        "miss_fraction": pressure,
        "us": sum(r["us"] for r in routes) / len(routes),
    }


def events(stages):
    """Topological service DAG. Repeated full waves reuse the first wave's exact period."""
    nodes = []

    def emit(tag, duration, *deps):
        nodes.append((f"{prefix}.{tag}", duration * 1000, tuple(d for d in deps if d is not None)))
        return len(nodes) - 1

    prev = None
    for index, row in enumerate(stages):
        prefix = f"s{index}.{row['stage']}"
        start = emit("handoff", 0 if prev is None else stages[index - 1]["us"] - row["overlap"], prev)
        prev = start
        cursor = emit("setup", row["setup"], start)
        if "lanes" in row:
            for name, t in row["lanes"].items():
                emit(name, t, cursor)
            continue
        for j, w in enumerate(row["waves"]):
            producer = consumer = cursor
            ring = [cursor] * row["depth"]
            for k in range(row["steps"]):
                slot = k % len(ring)
                label = f"w{j}.k{k}."
                producer, ready = (
                    emit(label + kind, w[kind], producer, ring[slot]) for kind in ("copy", "ready")
                )
                consumer = emit(label + "mma", w["mma"], producer, ready, consumer)
                ring[slot] = consumer
            cursor = emit(f"w{j}.repeat_and_turn", max(0, w["duration"] - w["span"]), consumer)
        emit("drain", row["drain"], cursor)
    return nodes
