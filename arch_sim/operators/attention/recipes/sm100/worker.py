"""Lower vLLM worker boundaries to series of fork/join resource demands."""

import itertools
from math import ceil, isfinite

from arch_sim.core.physical import bandwidth, service_time
from arch_sim.core.scaling import DeviceScaling, equivalent_load
from arch_sim.core.validate import integer
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.common import Unsupported, check_fields
from arch_sim.operators.gemm.recipes.sm100.projection import projection

from . import worker_geometry as geo

SCHEMA = "b200.attention.worker.1"


def curve(table, x):
    keys = sorted(map(int, table))
    if x <= keys[0]:
        return table[str(keys[0])]
    for a, b in itertools.pairwise(keys):
        if x <= b:
            return table[str(a)] + (table[str(b)] - table[str(a)]) * (x - a) / (b - a)
    return table[str(keys[-1])]


def supply(p, d, boost="", factor=1.0):
    source = source_spec()
    scale = DeviceScaling.between(d, source)
    hbm_load = equivalent_load(1, scale.clock, scale.hbm)
    scalar = scale.scalar
    ratio = {
        "hbm": scale.hbm,
        "l2": scalar,
        "scalar": scalar,
        "clock": scale.clock,
        "bf16": scale.tensor,
    }
    peaks = p["peaks"]
    ratio.update(
        fp8_block=scale.peak(peaks, "fp8") / peaks["b200"]["fp8"],
        nvfp4=scale.peak(peaks, "fp4") / peaks["b200"]["fp4"],
    )
    for key in ratio:
        ratio[key] *= factor * (
            1.2 if key == boost or boost == "tensor" and key in ("bf16", "fp8_block", "nvfp4") else 1
        )
    return source, hbm_load, ratio


class Program:
    def __init__(self, p, d, phase, boost="", factor=1.0, rates=None):
        self.p = p
        self.sm = d["num_sms"]
        self.phase = phase
        self.saturated = False
        self.capacity = d["l2_capacity_bytes"]
        self.source, self.hbm_load, self.ratio = rates or supply(p, d, boost, factor)
        self.source_sms = self.source["num_sms"]
        self.stages = []
        self.info = {}

    def add(self, kind, setup, lanes=None, **work):
        lanes = lanes or {}
        if not all(isfinite(x) and x >= 0 for x in [setup, *lanes.values()]):
            raise ValueError("invalid service duration")
        self.stages.append(dict(kind=kind, setup=setup, lanes=lanes, us=service_time(setup, lanes), **work))

    def rate(self, tier, active, size=16384):
        load = active * self.hbm_load if tier == "hbm" else active * self.source_sms / self.sm
        if self.saturated:
            r = self.p["projection"]
            return bandwidth(load, r[tier + "_one"], r[tier + "_peak"]) * self.ratio[tier]
        table = self.p["memory"][tier][str(size)]
        return curve(table, load) * self.ratio[tier]

    def vector(self, kind, volume, ops=0):
        r = self.p["projection"]
        self.add(
            kind,
            r["launch"],
            {
                "vector": r["vector"],
                "hbm": volume / r["hbm_peak"] / self.ratio["hbm"],
                "scalar": ops / r["scalar"] / self.ratio["scalar"],
            },
            bytes=volume,
        )

    def nodes(self):
        nodes = []
        deps = ()
        for i, s in enumerate(self.stages):
            prefix = f"s{i}.{s['kind']}"
            root = len(nodes)
            nodes.append((prefix, s["setup"] * 1000, deps))
            for key, t in s["lanes"].items():
                nodes.append((prefix + "." + key, t * 1000, (root,)))
            deps = tuple(range(root + 1, len(nodes))) or (root,)
        return nodes

    @property
    def us(self):
        return sum(s["us"] for s in self.stages)


def module(g, b, q, p, kv, dtype, compute):
    m = b * q
    profile = g.p["module"]
    r = g.ratio
    decode = q == 1
    width = 1 if kv == "fp8" else 2
    g.info.update(
        backend="FLASHINFER_MLA" if decode else "TRTLLM_RAGGED" if compute == "fp8" else "FLASH_ATTN",
        input_quantization="upstream" if dtype != "bf16" else "none",
        protocol="VLLM_COMPILE/FULL_AND_PIECEWISE",
    )
    projection(g, "input_proj", m, 2112, 7168, dtype, quantize=False)
    g.vector("dual_norm", m * 2048 * 4, m * 2048 * 6)
    projection(g, "q_proj", m, 24576, 1536, dtype)
    x, y = profile["rope"]
    g.add("rope", x + y * m * 129 * 64 / 1e6 / r["scalar"])
    g.vector("kv_update", m * 576 * (2 + width))
    if decode:
        projection(g, "q_absorb", b, 512, 128, groups=128)
        g.vector("q_prepare", b * 128 * 576 * (2 + width))
        ext = b >= 3
        coef = profile["core"][kv]["external" if ext else "internal"]
        volume = b * ceil((p + 1) / 32) * (32 * 576 * width + 4)
        start = coef[0] + (0 if ext else (b - 1) * coef[1] / r["clock"])
        flops = 2 * b * 128 * (p + 1) * (576 + 512)
        tile = 128 if ext else 256
        g.add(
            "core",
            start,
            {"latent": coef[-1] * volume / 1e6 / r["hbm"]},
            bytes=volume,
            logical_flops=flops,
            issued_flops=2 * b * 128 * ceil((p + 1) / tile) * tile * (576 + 512),
            external_reduction=ext,
        )
        if ext:
            x, y = profile["reduction"]
            size = b * 128 * (ceil((p + 1) / 128) * 1032 + 1024)
            g.add("core_reduction", x + y * size / 1e6 / r["l2"], bytes=size)
        projection(g, "v_up", b, 128, 512, groups=128)
    else:
        projection(g, "current_kv_proj", m, 32768, 512, dtype)
        g.vector("current_concat", 4 * m * 128 * 192)
        if compute == "fp8":
            pr = g.p["projection"]
            g.add(
                "qkv_convert",
                max(3 * (pr["launch"] + pr["vector"]), m * 128 * profile["convert"] / r["scalar"]),
                bytes=m * 128 * 512 * 3,
            )
            launch, features = geo.ragged(b, 128, q, q, g.sm)
            coeff = profile["ragged"]["one_q_tile" if q <= 256 else "multiple_q_tiles"]
            issued = launch["issued_kv_tiles"] * 256 * 128
        else:
            features = (geo.static_features if q <= 256 else geo.varlen_features)(b, 128, q, q, g.sm)
            coeff = profile["fa"]["static_1" if q <= 128 else "static_2" if q <= 256 else "varlen"]
            launch = geo.schedule(b, 128, q, g.sm)
            issued = launch["causal_k_tiles"] * 128 * launch["q_stages"] * 128
        ratio = r["bf16" if compute == "bf16" else "fp8_block"] * g.source_sms / g.sm
        cost = sum(
            v * features[k] / (1 if k == "startup" else r["hbm"] if k.endswith("_mb") else ratio)
            for k, v in coeff.items()
        )
        g.add(
            "core",
            cost,
            logical_flops=640 * b * 128 * q * (q + 1) // 2,
            issued_flops=640 * issued,
            grid=launch["grid"],
            dtype=compute,
        )
        g.vector("prefill_output_copy", m * 128 * 128 * 4)
    projection(g, "output_proj", m, 7168, 16384, dtype)


def lower(q, p, d, boost="", factor=1.0, *, compact=False, rates=None):
    w = q.workload
    if (
        q.kind != "attention"
        or q.device_scope != "device0"
        or q.precision != "bf16"
        or w.get("execution") != "vllm_worker"
    ):
        raise Unsupported("expected single worker BF16 input")
    check_fields(
        w,
        "family execution phase requests q_heads kv_heads head_dim kv_dtype page_size cache layout kv_layout projection_dtype prefill_compute_dtype workspace_tokens capture_max_length tp",
    )
    rows = w["requests"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 32:
        raise ValueError("expected 1..32 requests")
    ids = set()
    shapes = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) - {"id", "query_tokens", "past_tokens", "pages"}:
            raise ValueError("invalid request")
        key = row["id"]
        if not isinstance(key, str) or not key or key in ids:
            raise ValueError("invalid or duplicate id")
        ids.add(key)
        shapes.add((integer(row["query_tokens"]), integer(row["past_tokens"], 0)))
    if len(shapes) != 1:
        raise Unsupported("uniform lengths only")
    t, past = shapes.pop()
    b = len(rows)
    family = w["family"]
    dense = family == "dense"
    phase = "decode" if t == 1 else "chunk" if past else "prefill"
    bound = q.boundary
    layer = bound == "module"
    page = 16 if dense else 32
    cap = 8192 if layer or t == 1 else 16384
    if (
        family not in ("dense", "mla")
        or w.get("phase", phase) != phase
        or integer(w.get("page_size", page)) != page
        or integer(w.get("capture_max_length", cap)) != cap
        or integer(w.get("tp", 1)) != 1
        or w.get("layout", "paged") != "paged"
    ):
        raise Unsupported("unverified worker geometry")
    heads = 32 if dense else 128
    if (
        integer(w.get("q_heads", heads)) != heads
        or integer(w.get("kv_heads", 8 if dense else 1)) != (8 if dense else 1)
        or integer(w.get("head_dim", 128 if dense else 576)) != (128 if dense else 576)
    ):
        raise Unsupported("unsupported head geometry")
    if w.get("kv_layout", "HND") != "HND" or (not dense and "kv_layout" in w):
        raise Unsupported("unsupported layout")
    kv = w.get("kv_dtype", "bf16")
    if kv == "fp8_e4m3":
        kv = "fp8"
    dtype = w.get("projection_dtype", "bf16")
    compute = w.get("prefill_compute_dtype", "bf16")
    if kv not in ("bf16", "fp8") or t + past > cap or (not layer and (compute, dtype) != ("bf16", "bf16")):
        raise Unsupported("invalid worker precision or length")
    g = Program(p, d, phase, boost, factor, rates)
    group = "module" if layer else "dense" if dense else "paged" if t == 1 else "expanded"
    g.saturated = group + "/" + kv in p.get("saturation", ())
    cache = w.get("cache", "after_kv_write")
    if cache not in ("warm", "cold", "after_kv_write") or (t != 1 or layer) and "cache" in w:
        raise Unsupported("unsupported cache assumption")
    if "workspace_tokens" in w and (dense or layer or t == 1):
        raise Unsupported("workspace only for expanded attention")
    count = ceil((past + t) / page)
    pages = []
    explicit = any("pages" in row for row in rows)
    if compact and not explicit:
        # Implicit pages are consecutive and disjoint. Only the count affects service.
        unique = b * count
    else:
        for j, row in enumerate(rows):
            seq = row["pages"] if explicit else list(range(j * count, (j + 1) * count))
            if (
                not isinstance(seq, list)
                or len(seq) != count
                or any(integer(i, 0) >= 2**31 for i in seq)
                or len(set(seq)) != count
            ):
                raise ValueError("invalid physical page table")
            pages.append(seq)
        unique = len({i for seq in pages for i in seq})
    if unique < b * count:
        if not dense:
            raise Unsupported("private MLA pages required")
        if (bound == "kv_update" or cache == "after_kv_write") and any(
            sum(seq[-1] in other for other in pages) != 1 for seq in pages
        ):
            raise ValueError("append requires private page")
    g.pages_per_request = count
    g.info.update(
        kv_dtype=kv,
        page_size=page,
        pages=pages,
        unique_pages=unique,
        cache=cache,
        phase=phase,
        batch=b,
        query=t,
        past=past,
    )
    if layer:
        if (
            dense
            or phase == "chunk"
            or b * (t + past) > 8192
            or not past
            and t == 1
            or dtype not in ("bf16", "fp8_block", "nvfp4")
            or compute not in ("bf16", "fp8")
            or compute == "fp8"
            and (kv != "fp8" or t == 1)
        ):
            raise Unsupported("unverified compiled MLA route")
        module(g, b, t, past, kv, dtype, compute)
    elif t == 1:
        if (
            not past
            or past + 1 >= cap
            or bound not in ("core", "kv_update")
            or not dense
            and (kv != "bf16" or b * (past + 1) > 8192)
        ):
            raise Unsupported("unverified decode boundary")
        decode(g, dense, b, past + 1, kv, cache, bound, unique)
    else:
        if (
            dense
            or b not in (1, 2, 4, 8)
            or b * t > 8192
            or bound not in ("forward_mha", "core", "kv_update")
            or bound == "kv_update"
            and kv == "fp8"
        ):
            raise Unsupported("unverified expanded boundary")
        size = integer(w.get("workspace_tokens", 65536))
        if size % 32 or size > 65536:
            raise ValueError("expected P32-aligned workspace")
        expanded(g, b, t, past, kv, size, bound)
    return g


def decode(g, dense, b, length, kv, cache, bound, unique):
    bank = g.p["paged"][kv] if dense else g.p["absorbed"]
    card = bank["dispatch"].get(str(b))
    if not card:
        raise Unsupported("missing matched CTA geometry")
    width = 2 if kv == "bf16" else 1
    token = (2048 if dense else 576) * width
    g.info.update(backend="FLASHINFER" if dense else "FLASHINFER_MLA", dispatch=card)
    if bound == "kv_update":
        g.add("kv_update", bank["update_us"][str(b)], bytes=token * b)
        return
    if dense:
        size = unique * token * 16
        requested = b * ceil(length / 16) * token * 16
        retained = (
            b * token
            if cache == "after_kv_write"
            else min(size, bank["cache"]["resident_kv_bytes"])
            if cache == "warm" and size <= g.capacity
            else 0
        )
        cold = size - retained
        l2 = requested + cold * bank["cache"]["l2_miss_requests_per_byte"]
        tiles = ceil(length / 256)
        splits = card["grid"][0]
        serial = ceil(tiles / splits)
        active = min(g.sm, 8 * b * min(splits, tiles))
        pipe = 0
        if serial > 1:
            coeff = g.p["pipeline"][str(min(g.source_sms, 8 * b * min(splits, tiles)))]
            ratio = g.ratio["bf16" if width == 2 else "fp8_block"] * g.source_sms / g.sm
            pipe = max(
                (serial - 1) * coeff["online"] / g.ratio["clock"],
                ((serial - 1) * coeff["pipe"] - coeff["credit"]) / ratio,
            ) * max(1, 8 * b * min(splits, tiles) / g.sm)
        first = curve(g.p["ready"], active) if cold else 0
        start = bank["shell_us"][card["mode"]]
        if cache == "after_kv_write" and cold:
            credit = bank["cache"].get("append_ready_credit_us", 0.0)
            start = max(0, start - max(0, credit - first))
            first = max(0, first - credit)
        table = b * ceil(length / 16) * 4
        g.add("setup", start)
        g.add("pages", table / g.rate("l2", active), bytes=table)
        g.add("ready", first)
        g.add(
            "attention",
            0,
            {"hbm": cold / g.rate("hbm", active), "l2": l2 / g.rate("l2", active), "tensor_online": pipe},
            bytes=requested,
            hbm_bytes=cold,
            resident_bytes=retained,
            unique_bytes=size,
            l2_bytes=l2,
            logical_flops=4 * b * 32 * length * 128,
            issued_flops=4 * b * 8 * 8 * tiles * 256 * 128,
            ctas=active,
        )
        tail = g.p["tail"].get(f"{b * 8}/8/{splits}")
        if tail and tiles > splits:
            g.add("tail", (serial - tiles / splits) * curve(tail, length) / g.ratio["clock"])
        if width == 1:
            g.info["query_prepare"] = "fused_upstream"
        return
    if b * card["partners"] > g.sm:
        raise Unsupported("infeasible CTA group")
    qty = geo.work(b, length, card, g.sm)
    first = geo.work(b, 1, card, g.sm)
    g.info["launch"] = qty
    x = bank["main"][card["mode"]]
    active = qty["active_ctas"]
    l2 = g.rate("l2", active, 32768)

    def demand(v):
        return v["l2_operands_bytes"] * x["l2_read_per_operand"] + v["partial_read_bytes"] * x.get(
            "main_partial_write_ratio", 0
        )

    volume = max(0, demand(qty) - demand(first) * l2 / g.rate("l2", first["active_ctas"], 32768))
    size = qty["unique_kv_bytes"]
    retained = b * token if cache == "after_kv_write" else min(size, g.capacity) if cache == "warm" else 0
    serial = qty["max_serial_tiles"]
    ready = max(
        0,
        (x["cold_ready_us"] if cache != "warm" else 0)
        - (x["append_ready_credit_us"] if cache == "after_kv_write" else 0)
        - x["cold_overlap_us"] * (serial > 1),
    )
    g.add("setup", x["warm_shell_us"])
    g.add("pages", qty["page_table_read_bytes"] / l2, bytes=qty["page_table_read_bytes"])
    g.add("ready", ready)
    g.add(
        "attention",
        0,
        {
            "hbm": (size - retained) / g.rate("hbm", active, 32768),
            "l2": volume * x["exposed_l2_fraction"] / l2,
            "tensor_online": x["steady_tile_us"] * (serial - 1) / g.ratio["clock"],
        },
        logical_flops=qty["logical_tensor_flops"],
        issued_flops=qty["issued_tensor_flops"],
        bytes=qty["kv_requested_bytes"],
        unique_bytes=size,
        resident_bytes=retained,
        hbm_bytes=size - retained,
        l2_bytes=demand(qty),
    )
    if qty["reducer_grid"]:
        cost = sum(
            a * v / (g.ratio["l2"] if i == 3 else 1)
            for i, (a, v) in enumerate(
                zip(bank["merge"]["service"], geo.merge_features(qty, g.sm), strict=True)
            )
        )
        if cache != "after_kv_write":
            cost += bank["merge"]["without_append_us"]
        g.add("merge", cost, bytes=qty["partial_read_bytes"] + qty["output_write_bytes"])


def expanded(g, b, q, p, kv, workspace, bound):
    fa = g.p["expanded"]
    chunks = geo.history_chunks(b, p, workspace, 32) if p else []
    g.info.update(backend="FLASH_ATTN", chunks=chunks, workspace_tokens=workspace)
    if bound == "kv_update":
        x, y = fa["writer"]
        g.add("kv_update", x + y * b * q * 1152 / 1e6 / g.ratio["hbm"], bytes=b * q * 1152)
        return

    def transfer(key, tokens, count=1, lse=True):
        size = tokens * 128 * (256 + 4 * lse) * (3 if key == "merge" else 2)
        x, y = fa[key]
        g.add(key, count * x + y * size / 1e6 / g.ratio["l2"], bytes=size)

    def consume(lengths, current):
        rows = sum(lengths)
        n = len(lengths)
        if bound == "forward_mha":
            if not current:
                read = rows * 576 * (1 if kv == "fp8" else 2)
                volume = read + rows * 1152
                x, y, z = fa["gather"]
                g.add(
                    "gather",
                    x + (y * min(36e6, volume) + z * max(0, volume - 36e6)) / 1e6 / g.ratio["hbm"],
                    bytes=volume,
                    history_bytes=read,
                    dequantize=kv == "fp8",
                )
            flops = 2 * rows * 512 * 32768
            g.add(
                "kv_expand",
                fa["first_us"],
                {
                    "tensor": 2
                    * max(0, rows - 128)
                    * 512
                    * 32768
                    / g.p["projection"]["bf16"]
                    / g.ratio["bf16"]
                },
                logical_flops=flops,
                issued_flops=ceil(rows / 128) * 128 * 2 * 512 * 32768,
                bytes=rows * 32768 * 2,
            )
            x, y = fa["concat"]
            size = rows * (128 * 320 + 64) * 2
            g.add("concat", x + y * size / 1e6 / g.ratio["l2"], bytes=size)
        if current:
            v = geo.schedule(b, 128, q, g.sm)
            m, k, tiles, grid, splits = (
                v["q_tile"] * v["q_stages"],
                v["token_tile"],
                v["causal_k_tiles"],
                v["grid"],
                v["splits"],
            )
        else:
            v = geo.rectangle(128, q, lengths, g.sm)
            m, k, tiles, grid, splits = (
                v["q_tile"],
                v["k_tile"],
                v["issued_tiles"],
                [v["grid_x"], 1, 1],
                v["reserved_splits"],
            )
        if splits != 1:
            raise Unsupported("unverified FA4 split dispatch")
        active = min(g.sm, grid[0])
        issued = tiles * m * k * 640
        qrows = n * q * 128
        unique = (qrows + 128 * rows) * 640
        l2 = (qrows + tiles * k) * 640
        cold = unique if unique + 128 * rows * 256 > g.capacity else 0
        x, y, z, u = fa[f"fa4_{m}"]
        g.add(
            "current" if current else "history",
            x + y * n * ceil(q / m) / g.ratio["clock"],
            {
                "tensor_online": z * issued / 1e9 / g.ratio["bf16"] + u * qrows / 1e4 / g.ratio["scalar"],
                "l2": l2 / g.rate("l2", active),
                "hbm": cold / g.rate("hbm", active),
            },
            logical_flops=640 * qrows * (q + 1) // 2 if current else 640 * q * 128 * rows,
            issued_flops=issued,
            bytes=unique,
            hbm_bytes=cold,
            l2_bytes=l2,
            grid=grid,
        )

    consume([q] * b, True)
    if not p and bound == "forward_mha":
        transfer("copy", b * q, lse=False)
    for chunk in chunks:
        consume(chunk["lengths"], False)
        if len(chunks) > 1:
            continuation = chunk["starts"][0] > 0
            if continuation:
                transfer("merge", q)
            writes = len(chunk["lengths"]) - continuation
            if writes:
                transfer("copy", writes * q, 2)
    if p:
        transfer("merge", b * q)
