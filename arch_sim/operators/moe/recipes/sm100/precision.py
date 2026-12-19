"""Pure rank-local MoE contract and SM100 geometry."""

from math import ceil, prod

from arch_sim.core.errors import MissingEvidence
from arch_sim.core.validate import integer
from arch_sim.hardware.arch.sm100.instructions import SECTOR_BYTES
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.common import Unsupported, check_fields
from arch_sim.operators.moe.auxiliary import MXFP4, activation_bytes
from arch_sim.operators.moe.routing import histograms

from . import templates
from .dispatch import INIT_COUNTS, OPTIONS, auxiliaries, execution, tuned, worker_tactics
from .panels import tiles
from .signature import LOCAL_EXPERT_BOUNDARY, ROUTED_BOUNDARY, stages_for

BOUNDARY = "prepared_router_logits_to_combined_tokens"
DTYPES = ("fp8", "fp8_block", "nvfp4", MXFP4)


def token_tile(tokens, topk, experts, precision):
    return templates.tiles(tokens, topk, experts, precision)[0]


def select(c, catalog, sms):
    dt = c["precision"]
    gate, down = templates.choose(
        dt, c["hidden_size"], c["inter_size"], c["num_experts"], c["topk"], c["num_tokens"], sms
    )
    return "inferred", auxiliaries(c, gate.symbol, down.symbol, catalog)


def _decode(c, names, boundary, catalog):
    stages = stages_for(c, names, boundary)
    if catalog is None or all(node.symbol in catalog.get(node.kind, ()) for node in stages):
        return stages
    # A user may replay a new automatic pair before collecting a trace.
    # Check ABI eligibility for both projections and the complete wrapper.
    gate, down = (stage for stage in stages if stage.tile)
    tile = gate.tile[0]
    dt = c["precision"]
    if (
        tile not in templates.tiles(c["num_tokens"], c["topk"], c["num_experts"], dt)
        or not any(x.symbol == gate.symbol for x in templates.legal(dt, tile, 0, c["hidden_size"]))
        or not any(x.symbol == down.symbol for x in templates.legal(dt, tile, 1, c["inter_size"]))
        or [s.symbol for s in stages] != auxiliaries(c, gate.symbol, down.symbol, catalog)
    ):
        raise Unsupported("unverified explicit MoE projection or wrapper")
    return stages


def normalize(q, profile, *, sms=None):
    dt = q.precision
    prepared = q.boundary == ROUTED_BOUNDARY and dt in ("fp8_block", "nvfp4")
    if (
        dt not in DTYPES
        or (not prepared and q.boundary != (LOCAL_EXPERT_BOUNDARY if dt == MXFP4 else BOUNDARY))
        or q.device_scope != "device0"
    ):
        raise Unsupported("unsupported low precision MoE boundary")
    if (
        not profile
        or profile.get("schema") != "b200.moe.low.1"
        or profile["precision"] != dt
        or profile["protocol"] != "cuda_graph"
    ):
        raise MissingEvidence("matching B200 low precision MoE profile required")
    c = q.workload.copy()
    check_fields(
        c,
        "num_tokens hidden_size inter_size num_experts global_num_experts topk expert_offset tp ep histogram histograms distribution kernel_names route_replay "
        + OPTIONS,
    )
    for name in ("num_experts", "num_tokens", "topk", "hidden_size", "inter_size"):
        integer(c[name])
    e = c["num_experts"]
    total = integer(c.setdefault("global_num_experts", e * integer(c.get("ep", 1))))
    ep = integer(c.setdefault("ep", ceil(total / e)))
    offset = integer(c.setdefault("expert_offset", 0), 0)
    k, t = c["topk"], c["num_tokens"]
    if (
        e > total
        or offset + e > total
        or ("ep" in q.workload and e not in (total // ep, ceil(total / ep)))
        or k > total
    ):
        raise ValueError("invalid partition or top-k")
    if (
        integer(c.get("tp", 1)) != 1
        or c["hidden_size"] % 128
        or c["inter_size"] % (64 if dt in ("fp8", "nvfp4") else 128)
    ):
        raise Unsupported("requires an aligned rank-local TRTLLM projection")
    if dt == "fp8_block" and (total % 4 or total > 512 or total <= k):
        raise Unsupported("invalid block routing")
    if max(e, total) > 2**16 or max(t, c["hidden_size"], c["inter_size"]) >= 2**31:
        raise Unsupported("geometry outside index bounds")
    hist, assumed = histograms(c, e, total, offset, k, t)
    if c.setdefault("route_replay", "shared_graph" if len(hist) > 1 else "independent") not in (
        "shared_graph",
        "independent",
    ):
        raise ValueError("invalid route replay protocol")
    c["precision"] = dt
    c.update(execution(c, dt, q.boundary))
    if prepared and (t > 16384 or total > 512 or k > 32):
        raise Unsupported("outside local preselected Top-K protocol")
    catalog = profile["catalog"]
    if prepared:
        catalog = dict(catalog, routing=[*catalog["routing"], INIT_COUNTS])
    names = c.pop("kernel_names", None)
    if c["autotune"]:
        seq = tuned(c)
        catalog = None  # Tuned paths are checked against complete sequences below.
    if names is None:
        if c["autotune"]:
            selection = "worker_bucket"
        else:
            selection, seq = select(c, catalog, sms or source_spec()["num_sms"])
            catalog = None  # software eligibility checked by templates.choose()
        names = [seq] * len(hist)
    else:
        selection = "observed"
        if not isinstance(names, list) or not names:
            raise ValueError("expected signatures")
        if isinstance(names[0], str):
            names = [names]
    if len(names) != len(hist) or not all(
        isinstance(seq, list) and all(isinstance(x, str) for x in seq) for seq in names
    ):
        raise ValueError("one kernel sequence per route required")
    stages = [_decode(c, seq, q.boundary, catalog) for seq in names]
    if c["autotune"] and any(
        [n.symbol for n in route] not in worker_tactics()["sequences"] for route in stages
    ):
        raise Unsupported("unverified tuned sequence")
    if prepared and any("ScoresKernel" in n.symbol for route in stages for n in route):
        raise Unsupported("preselected IDs cannot include score selection")
    return c, hist, stages, selection, assumed


def weights(dt, n, k):
    if dt == MXFP4:
        return n * (k // 2 + k // 32)
    if dt == "nvfp4":
        return n * (k // 2 + k // 16) + 4
    return n * k + (4 if dt == "fp8" else 4 * ceil(n / 128) * ceil(k / 128))


def geometry(c, hist, stage, catalog=None, *, holes=None):
    m, n, k = stage.tile
    cm, cn, ck = stage.cluster
    if ck > 1 and not stage.split_k:
        raise Unsupported("unverified split K")
    h, i, dt = c["hidden_size"], c["inter_size"], c["precision"]
    width, inner = (2 * i, h) if stage.kind == "w13" else (h, i)
    height = m * cm
    runs = tiles(hist, height)
    blocks = [full + bool(tail) for _, full, tail in runs]
    empty = [(-x) % height for x in hist]
    rows, active = sum(hist), len(blocks)
    mt, nt = sum(blocks), ceil(width / (n * cn))
    steps = ceil(inner / (k * ck))
    padded = mt * m * cm
    a = activation_bytes(dt, rows, inner)
    scale = a - rows * inner // (2 if dt == "nvfp4" else 1)
    w = weights(dt, width, inner)
    copies = nt * (1 if dt == MXFP4 and m > n else cn)

    def sector(x):
        return SECTOR_BYTES * ceil(x / SECTOR_BYTES)

    read = mt * cm * sector(w) + copies * (
        sector(padded * inner // (2 if dt == "nvfp4" else 1)) + sector(scale)
    )
    out = activation_bytes(dt, rows, i) if stage.fused_activation else 2 * rows * width
    issued = 2 * padded * nt * n * cn * ceil(inner / k) * k
    # The calibrated masked-gather penalty belongs to the default template.
    # For unseen templates, charge physical sectors,
    # including padded rows, without importing either template residual.
    calibrated = catalog is None or stage.symbol in catalog[stage.kind]
    mask = (
        calibrated
        and stage.kind == "w13"
        and stage.fused_activation
        and stage.routed
        and ((dt == MXFP4 and m > n) or (dt == "nvfp4" and (m > n or (cn > 1 and m == 64))))
    )
    return {
        "stage": stage.kind,
        "tile": stage.tile,
        "cluster": stage.cluster,
        "depth": stage.stages,
        "scheduling": stage.scheduling,
        "fused": stage.fused_activation,
        "cluster_count": mt * nt,
        "blocks": blocks,
        "nt": nt,
        "steps": steps,
        "k_steps_by_partner": [len(range(j, ceil(inner / k), ck)) for j in range(ck)],
        "rows": rows,
        "padding": padded - rows,
        "expert_tiles": runs,
        "empty_by_expert": empty,
        "exposed_by_expert": holes if holes is not None and mask else empty,
        "gather_slots": sum(holes) if holes is not None and mask else padded - rows,
        # Block FP8 W13 moves both operand payloads and their per-block
        # scale streams. Count independent streams against L2 issue credits.
        "copy_streams": 4 if dt == "fp8_block" and stage.kind == "w13" and stage.dual_scale_tma else 2,
        "input_payload": sector(padded * inner // (2 if dt == "nvfp4" else 1)) * copies,
        "input_scale": sector(scale) * copies,
        "weight_sectors": mt * cm * sector(w),
        "masked": mask,
        "prepared_indices": c.get("implementation") == "modular",
        "template_residual": calibrated,
        "logical_flops": 2 * rows * width * inner,
        "issued_flops": issued,
        "instruction": stage.instruction,
        "instructions": issued // (2 * prod(stage.instruction)),
        "logical_read": a + active * w,
        "weight": w,
        "scale_bytes": scale + active * (w - width * inner // (2 if dt in ("nvfp4", MXFP4) else 1)),
        "sector_read": read,
        "output": out,
    }
