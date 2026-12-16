"""Pure rank-local MoE contract and SM100 geometry."""

from math import ceil, log2, prod

from ...core.errors import MissingEvidence
from ...core.validate import integer
from ..common import Unsupported, check_fields
from .auxiliary import MXFP4, activation_bytes
from .signature import LOCAL_EXPERT_BOUNDARY, TRTLLM_TILE, stages_for

BOUNDARY = "prepared_router_logits_to_combined_tokens"
DTYPES = ("fp8", "fp8_block", "nvfp4", MXFP4)


def key(c):
    return (
        c["num_experts"],
        c.get("global_num_experts", c["num_experts"]),
        c["topk"],
        c["num_tokens"],
        c["hidden_size"],
        c["inter_size"],
    )


def select(c, dispatch, catalog):
    e, total, top, t, h, i = key(c)
    entries = dispatch["routes"].get(f"{e}.{total}.{top}", [])
    if not entries:
        raise MissingEvidence("no matching expert partition and top-k")

    # Same template family, then nearest token bucket and projection geometry.
    def distance(row):
        tokens, hidden, inter, _ = row
        return (abs(log2(t / tokens)), abs(log2(h / hidden)) + abs(log2(i / inter)))

    row = min(entries, key=distance)
    dt, dims = distance(row)
    if dt > 4 or dims > 2:
        raise MissingEvidence("outside measured dispatch range")
    seq = dispatch["names"][row[-1]]
    if dt == dims == 0:
        return "recorded", seq
    seq = list(seq)
    # The double-unroll variant requires an even number of physical K tiles.
    # Use only variants independently observed in the source catalogue.
    for pos, stage, inner in zip(
        [j for j, v in enumerate(seq) if "bmm_" in v], ("w13", "w2"), (h, i), strict=True
    ):
        tile = TRTLLM_TILE.search(seq[pos])
        k = int(tile["k"])
        symbol = seq[pos].replace(f"x{k}u2_s", f"x{k}_s")
        if ceil(inner / k) % 2 == 0:
            symbol = symbol.replace(f"x{k}_s", f"x{k}u2_s")
        if symbol in catalog[stage]:
            seq[pos] = symbol
    return "inferred", seq


def normalize(q, profile, dispatch):
    dt = q.precision
    if (
        dt not in DTYPES
        or q.boundary != (LOCAL_EXPERT_BOUNDARY if dt == MXFP4 else BOUNDARY)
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
        "num_tokens hidden_size inter_size num_experts global_num_experts topk expert_offset tp ep histogram histograms distribution kernel_names",
    )
    for name in ("num_experts", "num_tokens", "topk", "hidden_size", "inter_size"):
        integer(c[name])
    e = c["num_experts"]
    total = integer(c.setdefault("global_num_experts", e * integer(c.get("ep", 1))))
    ep = integer(c.setdefault("ep", total // e))
    offset = integer(c.setdefault("expert_offset", 0), 0)
    k, t = c["topk"], c["num_tokens"]
    if e * ep != total or offset % e or offset + e > total or k > total:
        raise ValueError("invalid partition or top-k")
    if (
        integer(c.get("tp", 1)) != 1
        or c["hidden_size"] % 128
        or c["inter_size"] % (64 if dt in ("fp8", "nvfp4") else 128)
    ):
        raise Unsupported("requires aligned TP1 TRTLLM projection")
    if dt == "fp8_block" and (total % 4 or total > 512 or total <= k):
        raise Unsupported("invalid block routing")
    if max(e, total) > 2**16 or max(t, c["hidden_size"], c["inter_size"]) >= 2**31:
        raise Unsupported("geometry outside index bounds")
    if "histogram" in c and "histograms" in c:
        raise ValueError("specify one histogram representation")
    hist = c.pop("histograms", None)
    if "histogram" in c:
        hist = [c.pop("histogram")]
    assumed = hist is None
    if assumed:
        if c.get("distribution") != "balanced":
            raise MissingEvidence("provide local histogram or explicitly request balanced routing")
        hist = [[((t * k + total - 1 - offset - j) // total) for j in range(e)]]
    if not isinstance(hist, list) or not hist:
        raise ValueError("missing route")
    for h in hist:
        if (
            not isinstance(h, list)
            or len(h) != e
            or any(integer(v, 0) > t for v in h)
            or not t * max(0, k - total + e) <= sum(h) <= t * min(e, k)
        ):
            raise ValueError("impossible local histogram")
        if not sum(h):
            raise Unsupported("no active local experts")
    names = c.pop("kernel_names", None)
    if names is None:
        selection, seq = select(c, dispatch, profile["catalog"])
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
    c["precision"] = dt
    stages = [stages_for(c, seq, q.boundary, profile["catalog"]) for seq in names]
    return c, hist, stages, selection, assumed


def weights(dt, n, k):
    if dt == MXFP4:
        return n * (k // 2 + k // 32)
    if dt == "nvfp4":
        return n * (k // 2 + k // 16) + 4
    return n * k + (4 if dt == "fp8" else 4 * ceil(n / 128) * ceil(k / 128))


def geometry(c, hist, stage):
    m, n, k = stage.tile
    cm, cn, ck = stage.cluster
    if ck > 1 and f"_splitK{ck}_" not in stage.symbol:
        raise Unsupported("unverified split K")
    h, i, dt = c["hidden_size"], c["inter_size"], c["precision"]
    width, inner = (2 * i, h) if stage.kind == "w13" else (h, i)
    blocks = [ceil(x / (m * cm)) for x in hist if x]
    rows, active = sum(hist), len(blocks)
    mt, nt = sum(blocks), ceil(width / (n * cn))
    steps = ceil(inner / (k * ck))
    padded = mt * m * cm
    a = activation_bytes(dt, rows, inner)
    scale = a - rows * inner // (2 if dt == "nvfp4" else 1)
    w = weights(dt, width, inner)
    copies = nt * (1 if dt == MXFP4 and m > n else cn)

    def sector(x):
        return 32 * ceil(x / 32)

    read = mt * cm * sector(w) + copies * (
        sector(padded * inner // (2 if dt == "nvfp4" else 1)) + sector(scale)
    )
    out = activation_bytes(dt, rows, i) if stage.fused_activation else 2 * rows * width
    issued = 2 * padded * nt * n * cn * ceil(inner / k) * k
    mask = (
        stage.kind == "w13"
        and stage.fused_activation
        and "_rgTma_" in stage.symbol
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
        "empty_by_expert": [(-x) % (m * cm) for x in hist],
        "masked": mask,
        "logical_flops": 2 * rows * width * inner,
        "issued_flops": issued,
        "instructions": issued // (2 * prod(stage.instruction)),
        "logical_read": a + active * w,
        "weight": w,
        "scale_bytes": scale + active * (w - width * inner // (2 if dt in ("nvfp4", MXFP4) else 1)),
        "sector_read": read,
        "output": out,
    }
