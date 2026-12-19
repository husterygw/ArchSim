"""Single-rank Attention beyond the captured worker geometries.

All service rates come from the existing SM100 probes. Sizes are local after
sharding. A group is (query length, history length, multiplicity).
"""

from collections import Counter
from math import ceil

from arch_sim.core.validate import integer
from arch_sim.operators.attention.selection import stage_selection
from arch_sim.operators.common import Unsupported
from arch_sim.operators.gemm.recipes.sm100.projection import projection

from .pipeline import Tile


def geometry(w, uniform, writing):
    family = w["family"]
    dense = family == "dense"
    msa = family == "msa"
    h = integer(w.get("q_heads", 32 if dense else 64 if msa else 128))
    v = integer(w.get("kv_heads", 8 if dense else max(1, h // 16) if msa else 1))
    d = integer(w.get("head_dim", 128 if dense or msa else 576))
    page = integer(w.get("page_size", 16 if dense else 128 if msa else 64 if family == "dsa" else 32))
    window = integer(w.get("window_size", 0), 0)
    tp = integer(w.get("tp", 1))
    if h % v or h > (256 if dense else 128) or tp > 128 or w.get("layout", "paged") != "paged":
        raise Unsupported("requires local divisible Q/KV heads and paged cache")
    if dense:
        if (
            d not in (64, 128, 192, 256, 512)
            or page not in (16, 32, 64)
            or w.get("kv_layout", "HND") != "HND"
        ):
            raise Unsupported("unknown dense layout")
    elif (
        window
        or "kv_layout" in w
        or (msa and (page != 128 or d != 128))
        or (not msa and (v, d, page) != (1, 576, 64 if family == "dsa" else 32))
    ):
        raise Unsupported("unknown sparse or latent geometry")
    pages = []
    if uniform is not None:
        b, t, past = uniform
        groups = {(t, past): b}
    else:
        rows = w["requests"]
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            raise ValueError("nonempty request list required")
        b = len(rows)
        groups = Counter()
        ids = set()
        explicit = "pages" in rows[0]
        used = Counter()
        writes = set()
        for row in rows:
            if set(row) - {"id", "query_tokens", "past_tokens", "pages"}:
                raise ValueError("invalid request")
            key = row["id"]
            if not isinstance(key, str) or not key or key in ids:
                raise ValueError("invalid request id")
            ids.add(key)
            t, past = integer(row["query_tokens"]), integer(row["past_tokens"], 0)
            groups[t, past] += 1
            if explicit != ("pages" in row):
                raise ValueError("mixed page modes")
            if explicit:
                seq = row["pages"]
                if (
                    not isinstance(seq, list)
                    or len(seq) != ceil((t + past) / page)
                    or any(integer(i, 0) >= 2**31 for i in seq)
                    or len(set(seq)) != len(seq)
                ):
                    raise ValueError("invalid physical page table")
                pages.append(seq)
                used.update(seq)
                writes.update(seq[past // page :])
        if any(n > 1 and (not dense or i in writes and writing) for i, n in used.items()):
            raise ValueError("requires private writable pages")
    phase = w["phase"]
    if phase not in ("decode", "prefill", "chunk") or any(
        (t != 1 or not p) if phase == "decode" else (p != 0 if phase == "prefill" else not p)
        for t, p in groups
    ):
        raise Unsupported("phase does not match lengths")
    longest = max(t + p for t, p in groups)
    cap = integer(w.get("capture_max_length", max(8192, longest)))
    if longest > cap or cap > 2**31 - 1 or b > 65536:
        raise Unsupported("shape outside capture envelope")
    total = sum(n * t for (t, p), n in groups.items())
    counts = [(ceil((t + p) / page), n) for (t, p), n in groups.items()]
    return {
        "q_heads": h,
        "kv_heads": v,
        "head_dim": d,
        "tp": tp,
        "window_size": window,
        "page_size": page,
        "phase": phase,
        "batch": b,
        "past": max(p for t, p in groups),
        "query": max(t for t, p in groups),
        "tokens": total,
        "capture_max_length": cap,
        "pages": pages,
        "unique_pages": len(used) if pages else sum(c * n for c, n in counts),
        "groups": [(t, p, n) for (t, p), n in sorted(groups.items())],
        "generalized": True,
    }


def tile_service(g, kind, tile, steps, longest, ctas, logical, hbm, l2, setup, **work):
    # The longest dependency chain and the total SM work both bound the makespan.
    active = min(ctas, g.sm)
    waves = max(longest, ceil(steps / g.sm))
    lanes = tile.scale(tile.reference(g.tile_rates), g.ratio, g.sm / g.source_sms)
    lanes = {k: v * waves for k, v in lanes.items()}
    if g.phase != "decode" and tile.value:
        # A causal tile must finish QK before normalization. Two query
        # stages hide at most one of two normalization passes.
        stages = 2 if tile.rows == 256 else 1
        lanes["score_path"] = lanes["qk_pv"] + lanes["sfu"] / stages
    lanes.update(hbm=hbm / g.rate("hbm", active), l2=l2 / g.rate("l2", active))
    g.add(
        kind,
        setup,
        lanes,
        logical_flops=logical,
        issued_flops=steps * tile.scores * 2 * (tile.qk + tile.value),
        hbm_bytes=hbm,
        l2_bytes=l2,
        bytes=hbm,
        ctas=ctas,
        tiles=steps,
        critical_tiles=waves,
        **work,
    )


def visible(t, p, limit):
    """Causal pairs, with a left window or a saturated sparse budget."""
    early = min(t, max(0, limit - p)) if limit else t
    return early * p + early * (early + 1) // 2 + (t - early) * limit


def dense_core(g):
    i = g.info
    h, v, d = i["q_heads"], i["kv_heads"], i["head_dim"]
    kv = i["kv_dtype"]
    width = 1 if kv == "fp8" else 2
    window = i["window_size"]
    decode = g.phase == "decode"
    backend = "FLASHINFER" if d != 192 else "FLASH_ATTN"
    i.update(backend=backend)
    flash = backend == "FLASHINFER"
    m = (
        (max(8, 1 << (h // v - 1).bit_length()) if flash else 16)
        if decode
        else (256 if flash and d <= 128 else 128)
    )
    k = 256 if decode and flash else 128 if flash else 64
    groups = v * ceil(h / v / m) if decode else h
    split = (
        min(ceil(i["capture_max_length"] / (2 * k)), max(1, g.sm // (groups * i["batch"]))) if decode else 1
    )
    if not flash and decode:
        # FA2 reserves split producers by batch and KV head. Unsplit
        # launches do not materialize partial LSE/output rows.
        split = max(1, min(64, 256 // (v * i["batch"])))
    i.update(q_tile=m, kv_tile=k, splits=split)
    count = chain = ctas = logical = unique = 0
    for t, p, n in i["groups"]:
        length = p + t
        logical += n * h * visible(t, p, window) * 4 * d
        unique += n * min(length, window + t - 1 if window else length) * v * 2 * d * width
        if decode:
            tiles = ceil(min(window or length, length) / k)
            count += n * groups * tiles
            chain = max(chain, ceil(tiles / split))
            ctas += n * groups * min(split, tiles)
        else:
            # Full Q tiles advance by an integral number of K tiles.
            full = (t - 1) // m
            delta = m // k
            first = ceil(p / k) + delta
            finite = (
                min(full, max(0, (ceil((window + m - 1) / k) - first) // delta + 1)) if window else full
            )
            last = ceil(min(length, window + t - full * m - 1 if window else length) / k)
            tiles = (
                finite * first
                + finite * (finite - 1) // 2 * delta
                + (full - finite) * ceil((window + m - 1) / k)
                + last
            )
            chain = max(
                chain,
                last,
                min(first + max(0, full - 1) * delta, ceil((window + m - 1) / k)) if window and full else 0,
            )
            count += n * h * tiles
            ctas += n * h * (full + 1)
    traffic = i["tokens"] * h * d * (width + 2)
    cold = min(unique, i["unique_pages"] * i["page_size"] * v * 2 * d * width)
    if i["cache"] == "warm":
        cold = max(0, cold - g.capacity)
    elif i["cache"] == "after_kv_write":
        cold = max(0, cold - min(g.capacity, i["tokens"] * v * 2 * d * width))
    l2 = (unique if decode else count * k * 2 * d * width) + traffic
    shell = g.p["paged"][kv]["shell_us"]
    mode = "persistent" if split == 1 else "global_split" if split > 8 else "cluster"
    tile = Tile(m, k, d, d, 2 * d * width, kv if flash else "bf16")
    setup = shell[mode]
    if decode and d >= 256 and width == 2:
        setup += g.p["tile_setup"]["wide_decode_extra_us"][str(d)] / g.ratio["clock"]
    if not decode:
        setup = g.p["expanded"]["first_us"]
    elif split > 1 and d > 128 and flash:
        # A split exchanges partial value fragments in addition to the key tile.
        setup += (
            Tile(m, k, 0, d, d * width).reference(g.tile_rates)["copy"]
            * ceil(d / 128)
            / g.ratio["copy"]
            * g.sm
            / g.source_sms
        )
    tile_service(g, "attention", tile, count, chain, ctas, logical, cold + traffic, l2, setup, mode=mode)
    if decode and not flash and split > 1:
        volume = i["tokens"] * h * ((d + 1) * 4 * split + d * 2)
        params = g.p["tile_setup"]
        g.add(
            "split_combine",
            params["combine_base_us"],
            {
                "l2": volume / g.rate("l2", min(g.sm, ceil(h * i["tokens"] / 8))),
                "scalar": params["combine_step_us"]
                * split
                * ceil(h * i["batch"] / (8 * g.sm))
                * g.sm
                / g.source_sms
                / g.ratio["scalar"],
            },
            bytes=volume,
        )


def latent(g, layer, forward, compute, proj):
    i = g.info
    h, m = i["q_heads"], i["tokens"]
    decode = g.phase == "decode"
    width = 1 if i["kv_dtype"] == "fp8" else 2
    i["backend"] = "FLASHINFER_MLA" if decode else "TRTLLM_RAGGED" if compute == "fp8" else "FLASH_ATTN"
    if layer:
        projection(g, "input_proj", m, 2112, 7168, proj, quantize=False)
        for channels in (1536, 512):
            g.vector("dual_norm", m * channels * 4, m * channels * 6)
        projection(g, "q_proj", m, h * 192, 1536, proj)
        g.vector("rope", m * (h + 1) * 64 * 4)
        g.vector("kv_update", m * 576 * (2 + width))
        if decode:
            projection(g, "q_absorb", m, 512, 128, groups=h)
            g.vector("q_prepare", m * h * 576 * (2 + width))
    if decode:
        tile = Tile(min(128, 1 << (h - 1).bit_length()), 128, 576, 512, 576 * width, i["kv_dtype"])
        lengths = sum(n * (p + t) for t, p, n in i["groups"])
        steps = sum(n * ceil((p + t) / 128) for t, p, n in i["groups"])
        splits = min(max(1, g.sm // m), ceil((i["past"] + 1) / 128))
        volume = lengths * 576 * width
        cold = 0 if i["cache"] == "warm" and volume <= g.capacity else volume
        # Head-sharded kernels keep both value partitions. Their launch
        # includes internal reduction, unlike the external 128-head path.
        profile = g.p["module"]["core"][i["kv_dtype"]]["internal"]
        setup = profile[0] + profile[1] * min(m - 1, ceil(512 / 128) - 1) / g.ratio["clock"]
        tile_service(
            g,
            "core",
            tile,
            steps,
            ceil((i["past"] + 1) / 128 / splits),
            m * splits,
            2 * 1088 * lengths * h,
            cold,
            volume,
            setup,
        )
        if splits > 1:
            g.vector("core_reduction", m * h * (splits * 1032 + 1024))
        if layer:
            projection(g, "v_up", m, 128, 512, groups=h)
    else:
        history = sum(p * n for t, p, n in i["groups"])
        if layer or forward:
            if history:
                g.vector("gather", history * 576 * (width + 2))
            projection(g, "current_kv_proj", m + history, h * 256, 512, proj)
            g.vector("current_concat", (m + history) * 4 * h * 192)
        if compute == "fp8":
            g.vector("qkv_convert", m * h * 512 * 3)
        tile = Tile(128, 128, 192, 128, 320 * (1 if compute == "fp8" else 2), compute)
        steps = ctas = logical = 0
        for t, p, n in i["groups"]:
            q = ceil(t / 128)
            steps += n * h * (q * (q + 1) // 2 + q * ceil(p / 128))
            ctas += n * h * q
            logical += n * h * 640 * visible(t, p, 0)
        volume = (2 * m + history) * h * 640
        tile_service(
            g,
            "core",
            tile,
            steps,
            max(ceil(t / 128) + ceil(p / 128) for t, p, n in i["groups"]),
            ctas,
            logical,
            volume,
            steps * 128 * tile.payload,
            g.p["expanded"]["first_us"],
        )
        if history:
            g.vector("merge", m * h * 260 * 3)
        if layer:
            g.vector("prefill_output_copy", m * h * 128 * 4)
    if layer:
        projection(g, "output_proj", m, 7168, h * 128, proj)


def captured(w, bound, uniform, p):
    """Select only exact launch contracts, never recover from a failed validation."""
    family = w["family"]
    if (
        family not in ("dense", "mla")
        or integer(w.get("window_size", 0), 0)
        or "indices" in w
        or "topk" in w
    ):
        return False
    if uniform:
        b, t, past = uniform
    else:
        rows = w["requests"]
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            raise ValueError("expected requests")
        lengths = {(r["query_tokens"], r["past_tokens"]) for r in rows}
        if len(lengths) != 1:
            return False
        t, past = lengths.pop()
        b = len(rows)
    dense = family == "dense"
    layer = bound == "module"
    cap = 8192 if t == 1 or layer else 16384
    kv = w.get("kv_dtype", "bf16")
    if kv == "fp8_e4m3":
        kv = "fp8"
    dims = (32, 8, 128, 16) if dense else (128, 1, 576, 32)
    if any(
        w.get(k, v) != v
        for k, v in zip(("q_heads", "kv_heads", "head_dim", "page_size"), dims, strict=True)
    ):
        return False
    if t == 1 and w.get("phase") == "chunk":
        return False
    if b > 32 or w.get("capture_max_length", cap) != cap or t + past >= cap or (t == 1 and not past):
        return False
    if dense:
        return t == 1 and str(b) in p["paged"].get(kv, {}).get("dispatch", {})
    if layer:
        return (t == 1 or not past) and b * (t + past) <= 8192
    if t == 1:
        return kv == "bf16" and b * (past + 1) <= 8192
    return b in (1, 2, 4, 8) and b * t <= 8192 and not (bound == "kv_update" and kv != "bf16")


def lower(g, q, uniform):
    w = q.workload
    family = w["family"]
    layer = q.boundary == "module"
    writer = q.boundary == "kv_update"
    cache = w.get("cache", "after_kv_write")
    kv = w.get("kv_dtype", "bf16")
    if kv == "fp8_e4m3":
        kv = "fp8"
    dtype = w.get("projection_dtype", "bf16")
    compute = w.get("prefill_compute_dtype", "bf16")
    if (
        kv not in ("bf16", "fp8")
        or dtype not in ("bf16", "fp8_block", "nvfp4")
        or compute not in ("bf16", "fp8")
        or (not layer and dtype != "bf16")
        or (compute == "fp8" and (family != "mla" or kv != "fp8" or g.phase == "decode" or not layer))
    ):
        raise Unsupported("invalid worker precision")
    if cache not in ("warm", "cold", "after_kv_write") or ("cache" in w and (layer or g.phase != "decode")):
        raise Unsupported("unknown cache protocol")
    if "workspace_tokens" in w:
        raise Unsupported("explicit expansion workspace requires captured MLA geometry")
    allowed = {
        "dense": ("core", "kv_update"),
        "mla": ("module", "core", "kv_update", "forward_mha"),
        "msa": ("core", "module", "indexer", "kv_update"),
        "dsa": ("core", "indexer", "indexed_core", "module"),
    }
    if q.boundary not in allowed[family] or q.boundary == "forward_mha" and g.phase == "decode":
        raise Unsupported("unverified worker boundary")
    if family not in ("msa", "dsa") and ("topk" in w or "indices" in w):
        raise Unsupported("only sparse workers select indices")
    i = g.info = geometry(w, uniform, layer or writer or cache == "after_kv_write")
    i.update(kv_dtype=kv, cache=cache)
    g.pages_per_request = max(ceil((t + p) / i["page_size"]) for t, p, n in i["groups"])
    g.saturated = True
    if writer:
        i["backend"] = "KV_APPEND"
        size = (
            2 * i["head_dim"] * i["kv_heads"]
            if family == "dense"
            else i["head_dim"] * (2 * i["kv_heads"] + 1)
            if family == "msa"
            else 576
        )
        g.vector("kv_update", size * i["tokens"] * (3 if kv == "fp8" else 4))
    elif family == "dense":
        dense_core(g)
    elif family == "mla":
        latent(g, layer, q.boundary == "forward_mha", compute, dtype)
    else:
        from .indexed import sparse

        sparse(g, w, q.boundary, dtype)
    if not g.prepared or not g.prepared.envelope:
        g.selection = stage_selection(g.device, i["backend"], family=family, phase=g.phase, tp=i["tp"])
        g.selection["assumptions"].append("analytical extrapolation outside captured geometry")
    return g
