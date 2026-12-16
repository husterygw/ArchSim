"""Causal, contiguous BF16 fixed attention. No worker dispatch or cache simulation."""

from arch_sim.core.plan import ComputePrecision, TaskProviderSpec
from arch_sim.core.validate import integer, name

from ..common import Unsupported, amount, check_fields, divup, tensor


def geometry(q, boundary, sm):
    check_fields(
        q,
        "q_heads kv_heads qk_dim v_dim requests dtype mask cache schedule family layout window split_kv boundary",
    )
    h, g = integer(q["q_heads"]), integer(q["kv_heads"])
    if h % g:
        raise ValueError("invalid head groups")
    defaults = {
        "qk_dim": 128,
        "v_dim": 128,
        "layout": "contiguous",
        "dtype": "bf16",
        "family": "dense",
        "mask": "causal",
        "window": None,
        "split_kv": 1,
        "boundary": "core",
    }
    if boundary != "core" or any(q.get(k, v) != v for k, v in defaults.items()):
        raise Unsupported("requires the contiguous fixed BF16 core")
    requests = q["requests"]
    if not requests:
        raise ValueError("empty batch")
    sizes = set()
    ids = []
    for r in requests:
        check_fields(r, "id past_tokens query_tokens")
        name(r["id"])
        ids.append(r["id"])
        sizes.add((integer(r.get("past_tokens", 0), 0), integer(r["query_tokens"])))
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate request")
    if len(sizes) != 1:
        raise Unsupported("ragged inputs use a different recipe")
    past, new = sizes.pop()
    route = q.get("schedule", "auto_fixed")
    if route == "auto_fixed":
        route = "decode" if new == 1 else "prefill"
    if route not in ("decode", "prefill") or (route == "decode" and (new != 1 or h // g > 32)):
        raise Unsupported("unsupported decode schedule")
    cache = q.get("cache", "warm")
    if cache not in ("warm", "cold"):
        raise ValueError("invalid initial cache")
    b = len(ids)
    bq, bk, heads = (128, 64, g) if route == "decode" else (256, 128, h)
    pairs = b * h * (new * past + new * (new + 1) // 2)
    # Each query block visits all causal K tiles, including partially masked tail tiles.
    lengths = [past + min(q0 + bq, new) for q0 in range(0, new, bq)]
    steps = [divup(last, bk) for last in lengths]
    # The final K block of each query tile fetches a whole tile up to the physical KV end.
    requested_tokens = sum(min(past + new, count * bk) for count in steps)
    issued = b * heads * sum(steps) * 2 * bq * bk * 256
    work = amount(
        2 * pairs * 256,
        issued,
        valid_pairs=pairs,
        ctas=b * heads * len(lengths),
        kv_requested_bytes=b * heads * requested_tokens * 512,
        visible_unique_kv_bytes=b * g * (past + new) * 512,
        allocated_kv_bytes=b * g * (past + new) * 512,
        output_bytes=b * h * new * 256,
        query_bytes=b * h * new * 256,
        page_table_request_bytes=0,
        partial_workspace_bytes=0,
    )
    tensors = tuple(
        tensor(n, b, t, count, 128)
        for n, t, count in [
            ("query", new, h),
            ("key", past + new, g),
            ("value", past + new, g),
            ("out", new, h),
        ]
    )
    program = TaskProviderSpec(
        "dense.causal",
        {
            "route": route,
            "heads": heads,
            "q_heads": h,
            "kv_heads": g,
            "requests": ids,
            "past": past,
            "query": new,
            "tile": [bq, bk],
            "kv_steps": steps,
            "cache": cache,
            "sm_count": sm,
            "resident_limit": 1,
        },
    )
    return work, program, tensors, ComputePrecision("cutlass.dense." + route)
