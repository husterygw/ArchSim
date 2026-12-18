"""SM100 worker geometry adapted from the pinned AttentionSim scheduling rules."""

from heapq import heapreplace
from math import ceil


def history_chunks(batch, past, workspace, page_size=32):
    if min(past, batch) < 1 or workspace < page_size or workspace % page_size:
        raise ValueError("expected nonempty history and page-aligned workspace")
    chunks = []
    request = start = 0
    while request < batch:
        first = request
        starts, lengths = [], []
        free = workspace
        while request < batch and free:
            remaining = past - start
            length = remaining if remaining <= free else free // page_size * page_size
            if not length:
                break
            starts.append(start)
            lengths.append(length)
            free -= length
            if length == remaining:
                start = 0
                request += 1
            else:
                start += length
                break
        chunks.append({"first": first, "starts": starts, "lengths": lengths})
    return chunks


def rectangle(h, q, lengths, sm):
    tile_q = 128 if q <= 128 else 256
    blocks = ceil(q / tile_q)
    workers = len(lengths) * h * blocks
    max_k = max(lengths)
    split = 1
    if ceil(max_k / 128) >= 64:
        split = max(1, min(128, ceil(max_k / 64), sm // workers))
    tile_k = 64 if split > 1 else 128
    depths = [ceil(n / tile_k) for n in lengths]
    blocks_per_sm = max(
        1,
        int(len(lengths) * ceil(q / 128) * max(depths) * max(sm / 128 + 0.001, 1.1) * h / sm),
    )
    active = [min(split, ceil(d / blocks_per_sm)) for d in depths]
    units = h * blocks * sum(depths)
    serial = max(ceil(d / a) for d, a in zip(depths, active))
    grid = (
        min(sm, workers)
        if split == 1 and blocks == 1
        else ((len(lengths) * (q + tile_q - 1)) // tile_q) * h
    )
    if split > 1:
        grid = min(sm, grid * split)
    return {
        "workers": workers,
        "reserved_splits": split,
        "active_splits": active,
        "grid_x": grid,
        "q_tile": tile_q,
        "k_tile": tile_k,
        "issued_tiles": units,
        "depth": max(serial, units / sm),
    }


def schedule(b, h, q, sm):
    stages = 1 if q <= 128 else 2
    m = 128 * stages
    blocks = ceil(q / m)
    n = 128
    splits = 1
    if ceil(q / n) >= 64 and sm // (b * h * blocks) > 1:
        n = 64
        splits = min(128, ceil(q / n), sm // (b * h * blocks))
    # BlockInfo bounds each query tile by its final visible causal key.
    final_depth = ceil(q / n)
    # Every preceding query block is full and m is a multiple of n.
    k_tiles = (blocks - 1) * blocks // 2 * (m // n) + final_depth
    varlen_grid = ((b * q + b * (m - 1)) // m) * h
    prepare_grid = combine_grid = None
    if splits > 1:
        mode = "dynamic_persistent"
        grid = [min(sm, varlen_grid * splits), 1, 1]
        prepare_grid = [ceil(b / (31 * 32)), 1, 1]
        # Varlen combine processes eight token-head rows per CTA.
        combine_grid = [(b * q * h + b * 7) // 8, 1, 1]
    elif blocks == 1:
        mode = "static_persistent"
        grid = [min(sm, b * h), 1, 1]
    else:
        mode = "single_tile_varlen"
        grid = [varlen_grid, 1, 1]
    workers = b * h * blocks * splits
    return {
        "status": "source_derived",
        "q_tile": 128,
        "q_stages": stages,
        "token_tile": n,
        "splits": splits,
        "workers": workers,
        "grid": grid,
        "mode": mode,
        "prepare_grid": prepare_grid,
        "combine_grid": combine_grid,
        "causal_k_tiles": k_tiles * b * h,
        "max_serial_tiles": ceil(final_depth / splits),
        "query_blocks_per_head": blocks,
    }


def static_features(b, h, q, k, sm):
    workers = b * h
    # The longest-lived CTA owns one more tile when the final wave is partial.
    full, tail = divmod(workers, sm)
    first = min(1, workers / sm)
    following = max(0, full - 1)
    tail_fraction = tail / sm if full else 0
    return {
        "startup": 1.0,
        "first_fill": first,
        "full_waves": following,
        "partial_wave": float(bool(tail) and bool(full)),
        "tail_fill": tail_fraction,
        "operand_mb": b * h * ((192 + 128) * q + (192 + 128) * k) * 2 / 1e6,
    }


def varlen_features(b, h, q, k, sm):
    blocks = ceil(q / 256)
    depths = [max(0, min(ceil(k / 128), ceil((j * 256 + k - q) / 128))) for j in range(1, blocks + 1)]
    # FA4 SingleTileVarlen uses descending causal block index inside each head section.
    capacity = (50 * 1024**2) // (128 * (192 + 128) * 2)
    group = min(h, next((g for g in (16, 8, 4, 2) if 2 * blocks * g <= capacity), 1))
    lanes = [0] * sm
    for _ in range(b):
        for head in range(0, h, group):
            count = min(group, h - head)
            for depth in reversed(depths):
                for _ in range(count):
                    heapreplace(lanes, lanes[0] + depth + 1)
    waves = ceil(b * h * blocks / sm)
    balanced = b * h * sum(d + 1 for d in depths) / sm
    return {
        "startup": 1.0,
        "waves": waves,
        "balanced_tile_units": balanced,
        "drain_tile_units": max(lanes) - balanced,
        "operand_mb": b * h * ((192 + 128) * q + (192 + 128) * k) * 2 / 1e6,
    }


def ragged(b, h, q, k, sm):
    blocks = ceil(q / 256)
    groups = b * h
    depths = [ceil(min(k, k - q + min(q, 256 * (j + 1))) / 128) for j in range(blocks)]
    workers = groups * blocks
    # x (Q blocks) varies fastest in the observed CUDA grid. Approximate
    # work-conserving assignment to SMs, with a fixed per-CTA setup unit.
    lanes = [0] * sm
    for _ in range(groups):
        for d in depths:
            heapreplace(lanes, lanes[0] + 1 + d)
    steps = groups * sum(depths)
    mean = (workers + steps) / sm
    features = {
        "startup": 1.0,
        "waves": ceil(workers / sm),
        "fill": min(1.0, workers / sm),
        "steady_k_tiles": steps / sm,
        "drain": max(lanes) - mean,
        "payload_mb": b * h * (q * (192 + 256) + k * (192 + 128)) / 1e6,
    }
    return {
        "grid": [blocks, h, b],
        "workers": workers,
        "q_tile": 256,
        "kv_tile": 128,
        "issued_kv_tiles": steps,
        "max_depth": max(depths),
        "splits": 1,
    }, features


HEADS = 128
PAGE = 32
QK = 576
VALUE = 512


def work(batch, length, card, sm, width=2):
    token_bytes = QK * width
    head_groups = HEADS // card["q_tile"]
    peers = card["partners"]
    v_parts = card["v_parts"]
    external = peers == 2 and card.get("mode") != "persistent_2cta"
    kv_tile = card["kv_tile"]
    tiles = ceil(length / kv_tile)
    base_x, base_y = (peers, 1) if peers == 2 else (1, head_groups * v_parts)
    reserved = min(ceil(8192 / (2 * kv_tile)), sm // (base_x * base_y * batch))
    active = min(reserved, tiles)
    serial_tiles = ceil(tiles / reserved)
    # The fixed ring executes full strides after rollover. Empty first-round
    # CTAs skip the MMA, but peers with a partial last stride still issue it.
    issued_tiles = tiles if tiles <= reserved else reserved * serial_tiles
    grid = [base_x * reserved, base_y, batch]
    page_count = ceil(length / PAGE) * batch
    partial_rows = HEADS * batch * active
    partial_o = partial_rows * VALUE * 2 if external else 0
    partial_stats = partial_rows * 8 if external else 0
    qty = {
        "logical_tensor_flops": 2 * batch * HEADS * length * (QK + VALUE),
        "issued_tensor_flops": 2 * batch * HEADS * issued_tiles * kv_tile * (QK * v_parts + VALUE),
        "issued_tiles_per_request": issued_tiles,
        "valid_tiles_per_request": tiles,
        "max_serial_tiles": serial_tiles,
        "reserved_splits": reserved,
        "active_splits": active,
        "active_ctas": base_x * base_y * batch * active,
        "grid": grid,
        "reducer_grid": [min(8, sm // batch), 2, batch] if external else None,
        "page_table_read_bytes": page_count * 4,
        "unique_kv_bytes": page_count * (PAGE * token_bytes),
        "kv_requested_bytes": page_count * (PAGE * token_bytes) * head_groups * v_parts,
        "l2_operands_bytes": batch
        * (
            issued_tiles * kv_tile * token_bytes * head_groups * v_parts
            + active * HEADS * token_bytes * v_parts
        ),
        "partial_o_write_bytes": partial_o,
        "partial_stats_write_bytes": partial_stats,
        "partial_read_bytes": partial_o + partial_stats,
        "partial_workspace_reserved_bytes": batch * HEADS * reserved * (VALUE * 2 + 8)
        if external
        else None,
        "output_write_bytes": batch * HEADS * VALUE * 2,
    }
    return qty


def merge_features(qty, sm):
    x, y, b = qty["reducer_grid"]
    extra_waves = ceil(x * y * b / sm) - 1
    extra_slices = ceil(8 / x) - 1
    extra_megabytes = (qty["partial_read_bytes"] - b * HEADS * (VALUE * 2 + 8)) / 1e6
    return (1.0, extra_waves, extra_slices, extra_megabytes)
