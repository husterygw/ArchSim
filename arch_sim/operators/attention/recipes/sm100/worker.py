"""Lower vLLM workers to stage and per-tile resource dependencies."""

import itertools
from math import ceil, isfinite

from arch_sim.core.errors import MissingEvidence
from arch_sim.core.physical import bandwidth, service_time
from arch_sim.core.scaling import DeviceScaling, equivalent_load
from arch_sim.core.validate import integer
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.attention.selection import retained, stage_selection
from arch_sim.operators.common import Unsupported, check_fields
from arch_sim.operators.gemm.recipes.sm100.projection import projection

from . import dispatch, general
from . import worker_geometry as geo
from .pipeline import DecodePipeline, Tile, pipeline_rates, supplies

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
    ratio = supplies(p, source, d)
    for key in ratio:
        ratio[key] *= factor * (
            1.2 if key == boost or boost == "tensor" and key in ("bf16", "fp8", "fp8_block", "nvfp4") else 1
        )
    return source, hbm_load, ratio


def pipeline_coefficients(anchors, ctas):
    return {k: curve({x: v[k] for x, v in anchors.items()}, ctas) for k in ("credit", "pipe", "online")}


class PreparedWorker:
    """Per-resident capture layouts. No live KV length or result is cached."""

    def __init__(self, p, d):
        self.supply = supply(p, d)
        self.dense = {}
        self.mla = {}
        self.tile_rates = pipeline_rates(p)
        try:
            retained(d)
            self.envelope = True
        except (Unsupported, MissingEvidence):
            self.envelope = False
        for kv, bank in p["paged"].items():
            for batch in bank["dispatch"]:
                b = int(batch)
                try:
                    card, _ = dispatch.dense(d, bank, b)
                except (Unsupported, MissingEvidence):
                    continue  # Re-run admission on demand to preserve the failure.
                ctas = b * 8 * card["grid"][0]
                self.dense[kv, b] = card, pipeline_coefficients(p["pipeline"], ctas)
        for width in (1, 2):
            for b in range(1, 33):
                try:
                    card, first, _ = dispatch.absorbed(d, p["absorbed"], b, 1, width)
                except (Unsupported, MissingEvidence):
                    continue
                self.mla[b, width] = card, first


class Program:
    def __init__(self, p, d, phase, boost="", factor=1.0, rates=None):
        self.p = p
        self.device = d
        self.sm = d["num_sms"]
        self.phase = phase
        self.saturated = False
        self.capacity = d["l2_capacity_bytes"]
        self.prepared = rates
        self.elapsed = 0.0
        self.tile_rates = rates.tile_rates if rates else pipeline_rates(p)
        self.source, self.hbm_load, self.ratio = rates.supply if rates else supply(p, d, boost, factor)
        self.source_sms = self.source["num_sms"]
        self.stages = []
        self.info = {}
        self.decode_pipeline = None

    def add(self, kind, setup, lanes=None, *, pipeline=None, **work):
        lanes = lanes or {}
        if not all(isfinite(x) and x >= 0 for x in [setup, *lanes.values()]):
            raise ValueError("invalid service duration")
        us = setup + pipeline.duration(lanes) if pipeline else service_time(setup, lanes)
        if self.prepared:
            self.elapsed += us
            # Keep only descriptors needed by the shared storage calculation.
            if "mnk" in work or kind == "kv_expand":
                self.stages.append(dict(kind=kind, **work))
            return
        self.stages.append(dict(kind=kind, setup=setup, lanes=lanes, us=us, **work))

    def decode_core(self, kind, setup, lanes, **work):
        pipe = self.decode_pipeline
        self.add(kind, setup, lanes, pipeline=pipe, **work)
        if self.prepared:
            return
        self.info["decode_pipeline"] = {
            "depth": pipe.depth,
            "latency_us": pipe.latency,
            "interval_us": {
                k: v / (pipe.depth if k in ("hbm", "l2") else pipe.depth - 1)
                for k, v in lanes.items()
                if k in ("hbm", "l2") or pipe.depth > 1
            },
        }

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
            writer = s["kind"] == "kv_update" and s["lanes"]
            nodes.append((prefix + ".start" if writer else prefix, s["setup"] * 1000, deps))
            if self.decode_pipeline and s["kind"] in ("attention", "core"):
                deps = self.decode_pipeline.emit(nodes, prefix, root, s["lanes"])
                continue
            for key, t in s["lanes"].items():
                nodes.append((prefix + "." + key, t * 1000, (root,)))
            deps = tuple(range(root + 1, len(nodes))) or (root,)
            if writer:
                nodes.append((prefix, 0.0, deps))
                deps = (len(nodes) - 1,)
        return nodes

    @property
    def us(self):
        return self.elapsed if self.prepared else sum(s["us"] for s in self.stages)


def first_tile(g, tile, setup, depth):
    """Exchange just the identified first-tile service inside a measured shell."""
    work, credit, total = tile.split_first(setup, g.tile_rates, g.ratio, g.sm / g.source_sms)
    g.decode_pipeline = DecodePipeline.from_tile(depth, tile, work, credit / total)
    if not g.prepared:
        g.info.update(core_tile=tile.work(), first_tile_us=work, first_tile_credit_us=credit)
    return setup - credit


def absorbed(g, b, length, width):
    bank = g.p["absorbed"]
    if g.prepared and (b, width) in g.prepared.mla:
        card, _ = g.prepared.mla[b, width]
        qty = geo.work(b, length, card, g.sm, width)
    else:
        card, qty, g.selection = dispatch.absorbed(g.device, bank, b, length, width)
    mode = card["mode"]
    g.info["dispatch"] = card
    tile = Tile(
        card["q_tile"],
        card["kv_tile"],
        576,
        512 // card["v_parts"],
        576 * width,
        "bf16" if width == 2 else "fp8",
    )
    depth = qty["max_serial_tiles"]
    rates = g.tile_rates
    sms = g.sm / g.source_sms
    # The first iteration is covered by the kernel shell. Reuse the measured
    # BF16 interval only for the matching internal reduction. Separate
    # reduction and FP8 use the unconstrained resource floors.
    interval = bank["main"][mode]["steady_tile_us"] if width == 2 and card["partners"] == 1 else None
    lanes = tile.lanes(rates, g.ratio, sms, interval=interval or None)
    g.info.update(launch=qty, core_mode=mode)
    return tile, qty, {k: v * (depth - 1) for k, v in lanes.items()}


def prefill_lanes(g, compute, time):
    # Expanded heads have Dqk=192 and Dv=128. Timing features already
    # account for the issued grid, partial waves and causal masking.
    fp8 = compute == "fp8"
    tile = Tile(256 if fp8 else 128, 128, 192, 128, 320 if fp8 else 640, compute)
    return tile.lanes(g.tile_rates, g.ratio, g.sm / g.source_sms, interval=time)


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
    packed_prefill = not decode and dtype in ("fp8_block", "nvfp4")
    if packed_prefill:
        # Compiled low-precision prefill materializes two normalization kernels.
        for size in (512, 1536):
            g.vector("dual_norm", m * size * 4, m * size * 6)
    else:
        g.vector("dual_norm", m * 2048 * 4, m * 2048 * 6)
    projection(g, "q_proj", m, 24576, 1536, dtype)
    x, y = profile["rope"]
    g.add("rope", x + y * m * 129 * 64 / 1e6 / r["scalar"])
    if packed_prefill:
        # Worker runs a separate native append for one compressed latent per
        # token. Both cache layouts read BF16 and address the same slot map.
        setup, per_mb = g.p["expanded"]["writer"]
        size = m * 576 * width
        g.add("kv_update", setup + per_mb * size / 1e6 / r["hbm"], bytes=size)
    else:
        g.vector("kv_update", m * 576 * (2 + width))
    if decode:
        projection(g, "q_absorb", b, 512, 128, groups=128)
        g.vector("q_prepare", b * 128 * 576 * (2 + width))
        tile, qty, lanes = absorbed(g, b, p + 1, width)
        ext = bool(qty["reducer_grid"])
        external_tile = g.info["dispatch"]["partners"] == 2
        coef = profile["core"][kv]["external" if external_tile else "internal"]
        volume = b * ceil((p + 1) / 32) * (32 * 576 * width + 4)
        start = coef[0] + (0 if external_tile else (b - 1) * coef[1] / r["clock"])
        # The compiled shell includes preparation of the first tile. The
        # measured byte service is exposed in parallel with the CTA pipeline.
        lanes["hbm"] = coef[-1] * volume / 1e6 / r["hbm"]
        lanes["l2"] = qty["l2_operands_bytes"] / g.rate("l2", qty["active_ctas"], 32768)
        g.decode_core(
            "core",
            first_tile(g, tile, start, qty["max_serial_tiles"]),
            lanes,
            bytes=volume,
            logical_flops=qty["logical_tensor_flops"],
            issued_flops=qty["issued_tensor_flops"],
            external_reduction=ext,
        )
        if ext:
            x, y = profile["reduction"]
            size = b * 128 * (ceil((p + 1) / 128) * 1032 + 1024)
            g.add("core_reduction", x + y * size / 1e6 / r["l2"], bytes=size)
        projection(g, "v_up", b, 128, 512, groups=128)
    else:
        projection(g, "current_kv_proj", m, 32768, 512, dtype)
        if packed_prefill:
            concat(g, m, "current_concat")
        else:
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
        setup = body = 0.0
        for k, v in coeff.items():
            if k == "startup" or k.endswith("_mb"):
                setup += v * features[k] / (1 if k == "startup" else r["hbm"])
            else:
                body += v * features[k]
        g.add(
            "core",
            setup,
            prefill_lanes(g, compute, body),
            logical_flops=640 * b * 128 * q * (q + 1) // 2,
            issued_flops=640 * issued,
            grid=launch["grid"],
            dtype=compute,
        )
        g.vector("prefill_output_copy", m * 128 * 128 * 4)
    projection(g, "output_proj", m, 7168, 16384, dtype)


def lower(q, p, d, boost="", factor=1.0, *, compact=False, rates=None, uniform=None):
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
        "family execution phase requests q_heads kv_heads head_dim kv_dtype page_size cache layout kv_layout projection_dtype prefill_compute_dtype workspace_tokens capture_max_length tp window_size topk indices strategy kernel",
    )
    strategy = w.get("strategy", "auto")
    if strategy not in ("auto", "strict", "explicit") or ("kernel" in w) != (strategy == "explicit"):
        raise Unsupported("use auto, strict, or explicit with a matching kernel")
    if not general.captured(w, q.boundary, uniform, p):
        if strategy == "strict":
            raise MissingEvidence("no captured worker for this geometry")
        g = general.lower(Program(p, d, w["phase"], boost, factor, rates), q, uniform)
    else:
        g = captured_worker(q, p, d, boost, factor, compact, rates, uniform)
    if strategy == "explicit" and w["kernel"] != g.info["backend"]:
        raise Unsupported("kernel does not match worker dispatch")
    return g


def captured_worker(q, p, d, boost, factor, compact, rates, uniform):
    w = q.workload
    if uniform is not None:
        # ArchSim.attention has already validated the three integer fields.
        b, t, past = uniform
        rows = ()
    else:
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
        or integer(w.get("tp", 1)) > 128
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
    if (compact or uniform is not None) and not explicit:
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
        if phase == "decode" and not (rates and rates.envelope):
            retained(d)
        if phase == "decode" and not rates:
            g.selection["assumptions"].append(
                "projection and fused stages require source resource envelope"
            )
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
    if phase != "decode" or bound == "kv_update":
        if rates:
            if not rates.envelope:
                retained(d)
            return g
        launches = [s["grid"] for s in g.stages if "grid" in s]
        g.selection = stage_selection(
            d,
            "kv_update" if bound == "kv_update" else g.info["backend"],
            grid=launches,
            workspace_tokens=g.info.get("workspace_tokens", 0),
        )
    return g


def decode(g, dense, b, length, kv, cache, bound, unique):
    bank = g.p["paged"][kv] if dense else g.p["absorbed"]
    card = bank["dispatch"].get(str(b))
    if not card:
        raise Unsupported("missing matched CTA geometry")
    width = 2 if kv == "bf16" else 1
    token = (2048 if dense else 576) * width
    g.info.update(backend="FLASHINFER" if dense else "FLASHINFER_MLA")
    if bound == "kv_update":
        g.add("kv_update", bank["update_us"][str(b)], bytes=token * b)
        return
    if dense:
        prepared = g.prepared and g.prepared.dense.get((kv, b))
        if prepared:
            card, coeff = prepared
        else:
            card, g.selection = dispatch.dense(g.device, bank, b)
        g.info["dispatch"] = card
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
        tile = Tile(8, 256, 128, 128, 256 * width, "bf16" if width == 2 else "fp8")
        lanes = {}
        if serial > 1:
            ctas = 8 * b * min(splits, tiles)
            # serial > 1 implies all reserved splits have work.
            if not prepared:
                anchors = g.p["pipeline"]
                coeff = pipeline_coefficients(anchors, ctas)
                counts = sorted(map(int, anchors))
                if not counts[0] <= ctas <= counts[-1]:
                    g.selection["assumptions"].append("pipeline at nearest measured CTA count")
            producer = max(0, (serial - 1) * coeff["pipe"] - coeff["credit"])
            lanes = tile.lanes(
                g.tile_rates,
                g.ratio,
                g.sm / g.source_sms,
                interval=producer,
                online=(serial - 1) * coeff["online"],
            )
            waves = max(1, ctas / g.sm)
            lanes = {k: v * waves for k, v in lanes.items()}
            g.info.update(serial_tiles=serial, waves=waves)
        first = curve(g.p["ready"], active) if cold else 0
        start = bank["shell_us"][card["mode"]]
        if cache == "after_kv_write" and cold:
            credit = bank["cache"].get("append_ready_credit_us", 0.0)
            start = max(0, start - max(0, credit - first))
            first = max(0, first - credit)
        table = b * ceil(length / 16) * 4
        g.add("setup", first_tile(g, tile, start, serial))
        g.add("pages", table / g.rate("l2", active), bytes=table)
        g.add("ready", first)
        g.decode_core(
            "attention",
            0,
            {"hbm": cold / g.rate("hbm", active), "l2": l2 / g.rate("l2", active), **lanes},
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
        if not g.prepared and card["mode"] == "cluster" and not tail and tiles > splits:
            g.selection["assumptions"].append("unmeasured cluster imbalance, base pipeline only")
        if tail and tiles > splits:
            g.add("tail", (serial - tiles / splits) * curve(tail, length) / g.ratio["clock"])
        if width == 1:
            g.info["query_prepare"] = "fused_upstream"
        return
    tile, qty, lanes = absorbed(g, b, length, width)
    card = g.info["dispatch"]
    first = (
        g.prepared.mla[b, width][1]
        if g.prepared and (b, width) in g.prepared.mla
        else geo.work(b, 1, card, g.sm, width)
    )
    x = bank["main"]["separate" if card["partners"] == 2 else card["mode"]]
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
    g.add("setup", first_tile(g, tile, x["warm_shell_us"], serial))
    g.add("pages", qty["page_table_read_bytes"] / l2, bytes=qty["page_table_read_bytes"])
    g.add("ready", ready)
    g.decode_core(
        "attention",
        0,
        {
            "hbm": (size - retained) / g.rate("hbm", active, 32768),
            "l2": volume * x["exposed_l2_fraction"] / l2,
            **lanes,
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


def concat(g, rows, kind):
    # One 64-element RoPE vector is broadcast over the 128 expanded heads.
    setup, per_mb = g.p["expanded"]["concat"]
    size = rows * (128 * 320 + 64) * 2
    g.add(kind, setup + per_mb * size / 1e6 / g.ratio["l2"], bytes=size)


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
            concat(g, rows, "concat")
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
        online = u * qrows / 1e4 / g.ratio["scalar"]
        body = prefill_lanes(g, "bf16", z * issued / 1e9 * g.source_sms / g.sm)
        g.add(
            "current" if current else "history",
            x + y * n * ceil(q / m) / g.ratio["clock"],
            {
                **{k: v + online for k, v in body.items()},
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
