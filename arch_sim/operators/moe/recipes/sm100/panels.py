"""Expert-major token tiles and repeated routing workspaces, without per-row arrays."""

from arch_sim.core.physical import streaming_miss


def tiles(hist, height):
    """Compact run per expert: ID, full M blocks, valid rows in the optional tail."""
    return [(e, *divmod(rows, height)) for e, rows in enumerate(hist) if rows]


def intervals(hist, height):
    offset = 0
    for expert, rows in enumerate(hist):
        if rows:
            end = offset + rows
            limit = end + (-rows) % height
            yield expert, offset, end, limit
            offset = limit


def persistent_slots(histograms, height):
    """Count holes in the expert-major index map never covered during a graph replay.

    The routing producer writes the valid prefix of each padded expert segment.
    This models exposure to a repeated address, not a change in issued MMA or
    allocated workspace. The union is local to one steady-state graph.
    """
    covered = []
    for start, end in sorted((a, b) for hist in histograms for _, a, b, _ in intervals(hist, height)):
        if covered and start <= covered[-1][1]:
            covered[-1] = (covered[-1][0], max(covered[-1][1], end))
        else:
            covered.append((start, end))
    for hist in histograms:
        holes = [0] * len(hist)
        j = 0
        for expert, _, end, limit in intervals(hist, height):
            while j < len(covered) and covered[j][1] <= end:
                j += 1
            # The valid prefix ends inside or at the end of a merged interval.
            left = end
            while j < len(covered) and covered[j][0] < limit:
                a, b = covered[j]
                holes[expert] += max(0, a - left)
                left = max(left, b)
                if b >= limit:
                    break
                j += 1
            holes[expert] += max(0, limit - left)
        yield holes


def masks(c, hists, stages):
    # Shared workspace has only been verified for repeated monolithic NVFP4
    # graphs with the same W13 template. Never carry state across requests.
    if (
        len(hists) < 2
        or c["precision"] != "nvfp4"
        or c["implementation"] != "monolithic"
        or c["route_replay"] != "shared_graph"
    ):
        return [None] * len(hists)
    w13 = [next(s for s in seq if s.kind == "w13") for seq in stages]
    first = w13[0]
    if any(s != first for s in w13) or not first.routed:
        return [None] * len(hists)
    return persistent_slots(hists, first.tile[0] * first.cluster[0])


def weight_traffic(work, capacity, pressure):
    """First touch of each expert's panels and reuse across M blocks."""
    blocks = work["blocks"]
    active, total = len(blocks), sum(blocks)
    weight = work["weight"]
    first = active * pressure * weight
    # A repeat scans the expert weight again. Preserve the existing streaming
    # transition for panels larger than the available cache.
    repeat = (
        (total * work["cluster"][0] - active)
        * (1 - active / total)
        * streaming_miss(weight, capacity)
        * weight
    )
    return first, repeat


def shared_time(work, hot, cold, slots):
    """Two-tier fluid service with bounded cross-expert overlap.

    A single M row issues nt panel clusters. If multiple experts can issue
    together, first-touch HBM can progress alongside another expert's L2 hits.
    Only whole resident groups inside a contiguous expert run are isolated.
    """
    shared = max(hot, cold)
    blocks = work["blocks"]
    if not cold or max(blocks) == min(blocks):
        return shared
    nt = work["nt"]
    total = sum(blocks)
    # A boundary group can overlap the next expert. Account only for the
    # positive excess of a long expert above its equal first-touch share.
    hbm = cold / len(blocks)
    per_block = hot / total
    isolated = sum(max(0.0, b * per_block - hbm) * max(0.0, 1 - slots / (b * nt)) for b in blocks)
    return max(shared, cold + isolated)
