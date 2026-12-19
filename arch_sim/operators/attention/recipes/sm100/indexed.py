"""Index, select and consume. M3 selects KV blocks, DSA selects tokens."""

from math import ceil, log2

from arch_sim.core.validate import integer
from arch_sim.operators.common import Unsupported
from arch_sim.operators.gemm.recipes.sm100.projection import projection

from .families.scan import selection_route
from .general import latent, tile_service, visible
from .pipeline import Tile


def selection(i, indices, msa):
    """Count selected pairs and distinct pages, including the causal tail."""
    page = i["page_size"]
    depth = i["topk"]
    if indices is None:
        limit = depth * page if msa else depth
        pairs = sum(n * visible(t, p, limit) for t, p, n in i["groups"])
        unique = sum(n * ceil(min(t + p, limit + t - 1) / page) for t, p, n in i["groups"])
        return pairs, unique
    if not isinstance(indices, list) or len(indices) != i["tokens"] or len(i["groups"]) != 1:
        raise ValueError("expected a row of indices per uniform query token")
    t, p, b = i["groups"][0]
    pairs = unique = 0
    for j in range(b):
        pages = set()
        for q in range(t):
            row = indices[j * t + q]
            length = p + q + 1
            valid = ceil(length / page) if msa else length
            if not isinstance(row, list) or len(row) != min(valid, depth) or len(set(row)) != len(row):
                raise ValueError("wrong index count or duplicate selection")
            if msa and valid - 1 not in row:
                raise ValueError("M3 requires the local block")
            for key in row:
                if integer(key, 0) >= valid:
                    raise ValueError("noncausal selection")
                pairs += min(page, length - key * page) if msa else 1
                pages.add(key if msa else key // page)
        unique += len(pages)
    return pairs, unique


def sparse(g, w, boundary, dtype):
    i = g.info
    msa = w["family"] == "msa"
    h, v, m = i["q_heads"], i["kv_heads"], i["tokens"]
    depth = integer(w.get("topk", 16 if msa else 2048))
    if depth > (16 if msa else 2048) or msa and h // v > 32:
        raise Unsupported("outside sparse kernel envelope")
    explicit = w.get("indices")
    indexed = boundary != "core"
    layer = boundary == "module"
    decode = g.phase == "decode"
    if "indices" in w and (indexed or explicit is None):
        raise ValueError("provide external indices only for core")
    width = 1 if i["kv_dtype"] == "fp8" else 2
    r = g.p["projection"]
    shell = r["launch"] + r["vector"] / g.ratio["clock"]
    backend = ("M3_TRITON_SPLIT_K" if decode else "M3_SPARSE_SM100") if msa else "FLASHMLA_SPARSE"
    if not msa and width == 1:
        backend = "FLASHINFER_MLA_SPARSE"
    i.update(
        msa=msa,
        topk=depth,
        index_unit="block" if msa else "token",
        backend=backend,
        index_source="explicit" if explicit is not None else "causal_locality_assumption",
    )
    threshold = {8: 128, 16: 128, 32: 128, 64: 256}.get(h, 1024)
    if layer and not msa and i["query"] > threshold and max(t + p for t, p, n in i["groups"]) <= depth:
        # The worker skips scoring but still appends the shared index key.
        i["index_source"] = "dense_prefill_skip"
        projection(g, "index_kw", m, 192, 7168)
        latent(g, True, False, "bf16", dtype)
        return
    if layer and not msa:
        projection(g, "input_proj", m, 2112, 7168, dtype, quantize=False)
        projection(g, "index_kw", m, 192, 7168)
        g.vector("kv_update", m * (576 * (2 + width) + 132), m * (2048 + 128) * 6)
        projection(g, "q_proj", m, h * 192, 1536, dtype)
        projection(g, "index_query", m, 64 * 128, 1536, dtype)
        g.vector("rope", m * (h + 65) * 64 * 4)
        projection(g, "q_absorb", m, 512, 128, groups=h)
        if not decode:
            g.vector("index_gather", m * 132 * 2)

    def split_k(role, n):
        if dtype == "bf16" and m <= 64 and ceil(n / 128) < g.sm:
            g.add(role + "_split_k", r["split_k"] / g.ratio["clock"], bytes=m * n * 4)

    if layer and msa:
        projection(g, "input_proj", m, (h + 3 * v + 1) * 128, 6144, dtype, packed=dtype == "fp8_block")
        split_k("input_proj", (h + 3 * v + 1) * 128)
        # Fused RMS reduction, RoPE and two cache stores share one launch.
        elements = m * 128 * (h + 3 * v + 1)
        size = 2 * elements + m * 128 * ((h + v) * 2 + 2 * v * width + 2)
        g.add(
            "kv_update",
            r["launch"] + 2 * r["vector"] / g.ratio["clock"],
            {"scalar": 6 * elements / r["scalar"] / g.ratio["scalar"], "hbm": size / g.rate("hbm", g.sm)},
            bytes=size,
        )
    if indexed:
        if msa:
            i["score_bytes"] = m * v * 8192 * 4
        heads = v if msa else 64
        scans = sum(n * visible(t, p, 0) for t, p, n in i["groups"])
        tokens = sum(n * (p + t) for t, p, n in i["groups"])
        keys = 128
        qrows = 1 if decode else 128
        steps = sum(n * ceil(t / qrows) * ceil((p + t) / keys) for t, p, n in i["groups"]) * v
        tile = Tile(qrows * heads // v, keys, 128, 0, 128 * (2 if msa else 1), "bf16" if msa else "fp8")
        volume = tokens * tile.payload
        scores = sum(n * t * ceil((p + t) / (128 if msa else 1)) for t, p, n in i["groups"]) * v
        if msa and decode:
            i["score_grid"] = [m, 256, 1]
            shell += ceil(m * 256 / g.sm) * g.p["tile_setup"]["score_wave_us"] / g.ratio["clock"]
        tile_service(
            g,
            "index_scores",
            tile,
            steps,
            1,
            m * v if not decode else steps,
            scans * heads * 256,
            volume,
            volume + 4 * scores,
            g.p["expanded"]["first_us"] if msa and not decode else shell,
        )
        if not msa:
            i["score_bytes"] = 4 * scores
        route = (
            "block_topk" if msa else selection_route(m, i["past"] + i["query"])[1] if decode else "radix"
        )
        i["selector"] = route
        g.vector(route, 4 * (scores + m * v * depth), scores * ceil(log2(depth + 1)))
        if boundary == "indexer":
            i["backend"] = route
            return
    if not msa and indexed:
        if width == 2:
            g.vector("query_concat", m * h * 576 * 4)
        g.vector("index_remap", 8 * m * depth)
    pairs, pages = selection(i, explicit, msa)
    i.update(selected_pairs=pairs, selected_pages=pages)
    if msa and not decode:
        # Compact and bucket token-to-block entries, build the inverse CSR.
        volume = 6 * 8 * m * v * depth
        g.add(
            "k2q_csr",
            g.p["tile_setup"]["k2q_us"] / g.ratio["clock"],
            {
                "l2": volume / g.rate("l2", g.sm),
                "scalar": m * v * depth * 6 / r["scalar"] / g.ratio["scalar"],
            },
            bytes=volume,
        )
    qk, value = (128, 128) if msa else (576, 512)
    lanes = 16 if msa else min(128, 1 << (h - 1).bit_length())
    payload = (256 if msa else 576) * width
    tile = Tile(lanes, 128, qk, value, payload)
    splits = min(depth, ceil(max(t + p for t, p, n in i["groups"]) / 128)) if msa else ceil(depth / 128)
    rows = m * v * ceil(h / v / lanes)
    work = max(rows, ceil(pairs * h / tile.scores))
    if msa and decode:
        # Triton uses floor_pow2(min(topk, 256/(queries*kv_heads)))
        # on the capture shape, even when only one live block is selected.
        target = max(1, min(depth, 256 // (m * v)))
        splits = 1 << (target.bit_length() - 1)
    i["splits"] = splits
    partial = m * h * (value * 2 + 4) * splits if msa else 0
    unique = pages * i["page_size"] * v * payload
    traffic = work * 128 * payload + partial
    cold = max(0, unique - g.capacity) if i["cache"] == "warm" else unique
    setup = g.p["tile_setup"]["m3_prefill_us"] if msa and not decode else g.p["expanded"]["first_us"]
    tile_service(
        g,
        "core",
        tile,
        work,
        1 if msa else ceil(work / rows),
        rows * splits if msa else rows,
        pairs * h * 2 * (qk + value),
        cold + partial,
        traffic,
        setup,
    )
    if not msa and width == 1 and m < g.sm:
        g.vector("sparse_reduction", m * h * 512 * 4)
    if msa:
        i["partial_bytes"] = partial
        size = partial + m * h * value * 2
        merge = (
            (r["launch"] + r["vector"] / g.ratio["clock"]) if decode else g.p["tile_setup"]["m3_merge_us"]
        )
        g.add(
            "sparse_merge",
            merge,
            {
                "l2": size / g.rate("l2", min(g.sm, m * h)),
                "scalar": m * h * value * splits / r["scalar"] / g.ratio["scalar"],
                "hbm": max(0, size - g.capacity) / g.rate("hbm", g.sm),
            },
            bytes=size,
        )
    if layer and not msa:
        projection(g, "v_up", m, 128, 512, groups=h)
        projection(g, "output_proj", m, 7168, h * 128, dtype)
    if layer and msa:
        projection(g, "msa_output_proj", m, 6144, h * 128, dtype, packed=dtype == "fp8_block")
        split_k("output_proj", 6144)
