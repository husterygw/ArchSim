"""Compressed homogeneous waves and an explicit K-step DAG for each distinct wave."""

from math import ceil, log2, prod

from arch_sim.core.physical import streaming_miss
from arch_sim.core.scaling import DeviceScaling, equivalent_load
from arch_sim.hardware.calibration import auxiliary_bandwidth
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.common import Unsupported
from arch_sim.operators.moe.auxiliary import service

from .precision import MXFP4, activation_bytes, geometry, weights


def supply(p, device, boost="", factor=1.0):
    device_scale = DeviceScaling.between(device, source_spec())
    sku = device_scale.sku
    if sku not in p["peak"]:
        raise Unsupported("target lacks confirmed MXFP4 x MXFP8 capability")
    sm = device["num_sms"]
    local = device_scale.sms
    scalar = device_scale.clock
    hbm = device_scale.hbm

    def scale(k):
        return factor * (1.2 if k == boost else 1)

    return {
        "sm": sm,
        "capacity": device["l2_capacity_bytes"],
        "tensor": device_scale.peak(p["peak"]) / 1e6 / sm * scale("tensor"),
        "l2": local * scale("l2"),
        "hbm": hbm * scale("hbm"),
        "hbm_load": equivalent_load(local, scalar, hbm),
        "memory": (p.get("aux_hbm") or auxiliary_bandwidth()) * hbm * scale("hbm"),
        "ready": scale("ready"),
        "drain": scale("drain"),
        "scalar": scalar * scale("auxiliary"),
        "aux": scale("auxiliary"),
        "routing": scale("routing") / factor,
        "clock": factor,
        "gather": scale("gather"),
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


def projection(work, dt, p, s, pressure, used):
    slots = s["sm"] // prod(work["cluster"])
    if not slots:
        raise Unsupported("cluster cannot be placed")
    blocks, clusters = work["blocks"], work["cluster_count"]
    steps, depth = work["steps"], work["depth"]
    cm, _cn, ck = work["cluster"]
    active = len(blocks)
    hbm = work["weight"] * (
        active * pressure
        + (sum(blocks) * cm - active)
        * (1 - active / sum(blocks))
        * streaming_miss(work["weight"], s["capacity"])
    )
    mode = "static_ready" if work["scheduling"] == "static" and "static_ready" in p["ready"] else "ready"
    l, r = p["ready"][mode]
    used.update(["startup", "drain", mode + ".l2", mode + ".hbm"])
    latency = (l + (r - l) * pressure + log2(ck) * l / ceil(steps / depth)) / s["ready"]
    turn = 4 * prod(work["tile"][:2]) * p["drain"] / s["drain"]
    mma = 2 * prod(work["tile"]) / s["tensor"]
    setup = p["startup"] / s["clock"]
    total = setup + turn
    waves = []
    full, tail = divmod(clusters, slots)

    def bandwidth(tier, load):
        low, high = p["bandwidth"][tier]
        used.add(tier + ".sm")
        if load <= 1:
            return load * low * s[tier]
        used.add(tier + ".peak")
        return (low + min(1, (load - 1) / 2) * (high - low)) * s[tier]

    for count, width in ((full, slots), (1, tail)):
        if not count or not width:
            continue
        share = width / clusters
        load = width * prod(work["cluster"]) * max(1, min(steps, depth) / 2) / s["sm"]
        l2 = (work["sector_read"] + work["output"]) * share / bandwidth("l2", load)
        cold = hbm * share / bandwidth("hbm", load * s["hbm_load"])
        gather = 0.0
        if work["masked"] and work["padding"]:
            used.add("mask_us")
            span = steps
            if dt == "nvfp4":
                used.add("mask_span_k")
                span = min(steps, p["mask_span_k"] / work["tile"][2])
            gather = (
                work["padding"]
                * work["nt"]
                * span
                * share
                / min(clusters, slots)
                * p["mask_us"]
                / s["gather"]
            )
            if dt == "nvfp4":
                gather = max(0, gather - l2 * sum(x > 0 for x in work["empty_by_expert"]) / sum(blocks))
        # First-touch weights per expert and repeated L2 reads per M block.
        hot = l2 + gather
        link = max(hot, cold)
        if dt in ("fp8", "nvfp4") and cold and max(blocks) > min(blocks):
            link = sum(max(hot * b / sum(blocks), cold / active) for b in blocks)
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
    return dict(work, setup=setup, drain=turn, waves=waves, us=total, hbm_bytes=hbm, slots=slots)


def schedule(inputs, p, s, *, detail=True):
    c, histograms, stages, _, _ = inputs
    dt = c["precision"]
    size = footprint(c, histograms)
    pressure = streaming_miss(size, s["capacity"])
    routes = []
    used = {"aux.overlap"}
    for hist, seq in zip(histograms, stages, strict=True):
        rows = []
        end = 0.0
        for node in seq:
            if node.tile:
                stage = projection(geometry(c, hist, node), dt, p, s, pressure, used)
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


def events(stages, *, compact=False):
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
            if compact:
                # pipeline() already solved the uniform K-step ring exactly. Keep
                # the same dependency on the previous wave and the final drain.
                cursor = emit(f"w{j}.pipeline", w["duration"], cursor)
                continue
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
