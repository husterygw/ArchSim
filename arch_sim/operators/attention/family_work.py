"""Only account for proven matrix products. A partial sum is a lower bound."""

from collections import Counter

from ...core.plan import WorkAmount
from ...core.quantization import quantization
from .family_state import weights


def accounting(w, b, r, ts, ops):
    storage = {t.ref.tensor_id: t.storage_bytes for t in ts}
    counts = Counter(requests=len(w["requests"]))
    for action, ref in ops.values():
        if action in ("read", "publish"):
            counts["state_" + action + "_extent_bytes"] += storage[ref.tensor_id]
    for t in ts:
        if t.ref.tensor_id.endswith((".weight", ".scale")):
            counts["weight_storage_bytes"] += t.storage_bytes
    family = w["family"]
    geo = r.get("geometry", {})
    flow = r.get("traffic", {})
    logical = issued = None
    for src in (geo, flow):
        for key, actual in (
            ("valid_flops", "issued_bf16_flops"),
            ("logical_qk_pv_flops", "issued_bf16_flops"),
            ("logical_tensor_flops", "issued_tensor_flops"),
            ("wk_useful_flops", "wk_issued_flops"),
            ("tensor_flops", None),
        ):
            if key in src:
                logical = src[key]
                issued = src.get(actual)
                break
        if logical is not None:
            break
    tokens = sum(x.get("query_tokens", r.get("query_tokens", 1)) for x in w["requests"])
    counts["requested_tokens"] = tokens
    if family == "deepseek_v4" and b == "module" and logical is None:
        # Visible sliding window only. Sparse selection depends on the indexer.
        logical = 4 * 64 * 512 * sum(min(128, req.get("past_tokens", 0) + 1) for req in w["requests"])
    if family in ("kda", "gdn"):
        # Two state-vector products plus a rank-one update per logical recurrent step.
        heads = w.get("heads", 96 if family == "kda" else 32)
        counts["recurrent_equivalent_flops"] = 6 * tokens * heads * 128 * 128
        logical = counts["recurrent_equivalent_flops"]
    if logical is not None:
        counts["known_core_flops"] = logical
    if issued is not None:
        counts["known_core_issued_flops"] = issued
    if b == "module":
        m = r.get("graph_batch", tokens)
        if family in ("kda", "gdn"):
            if r.get("steps"):
                m = sum(step["m"] for step in r["steps"])
            elif "graph_batch" in geo:
                m = geo["graph_batch"] * r.get("query_tokens", 1)
        counts["projection_rows"] = m
        for name, fmt, n, k, groups in weights(w):
            counts["projection_logical_flops"] += 2 * tokens * n * k * groups
            counts["projection_graph_flops"] += 2 * m * n * k * groups
            if family == "deepseek_v41" and name in ("input_qkv", "output_b"):
                counts.update(quantization("mxfp8_swizzled", m, k, groups=groups).counts())
            if family == "deepseek_v4" and fmt == "fp8_block" and name != "grouped_projection":
                counts.update(quantization("fp8_ue8m0", m, k, groups=groups).counts())
        issued = None
    counts["partial_flops"] = int(b != "core" or issued is None)
    return WorkAmount((logical or 0) + counts["projection_logical_flops"], issued, dict(counts), storage)


def traffic(r, work):
    result = dict(r.get("traffic", {}))
    for k, v in r.get("geometry", {}).items():
        if k.endswith("_bytes") and type(v) is int:
            result.setdefault(k, v)
    for k in ("cache_read_bytes", "cache_write_bytes"):
        if k in r:
            result[k] = r[k]
    for k, v in work.counts.items():
        if k.endswith("_bytes"):
            result[k] = v
    return result
