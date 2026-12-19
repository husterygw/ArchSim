"""Single-device BF16 production geometry. No observed time enters these plans."""

from math import ceil

import numpy as np

from arch_sim.core.errors import MissingEvidence
from arch_sim.core.plan import ComputePrecision, TaskProviderSpec
from arch_sim.core.validate import integer, require
from arch_sim.operators.common import Unsupported, amount, check_fields, divup, tensor

REQUIRES = ("sm100.fixed", "tma", "tmem", "tcgen05")
LEAF = "nvjet_sm100_tst_128x256_64x6_2x1_2cta_v_bz_TNT"
BOUNDARY = "prepared_router_logits_to_combined_tokens"
RECIPES = {
    "gemm": "gemm.sm100.nvjet_bf16",
    "attention": "attention.sm100.dsa_sparse_bf16",
    "moe": "moe.sm100.trtllm_bf16",
}


def matches(p):
    return (
        (p.kind == "attention" and p.workload.get("family") == "dsa" and p.boundary == "core")
        or (p.kind == "gemm" and p.boundary == "library")
        or (p.kind == "moe" and p.boundary in ("production", BOUNDARY))
    )


def fixed(q, fields):
    if any(q.get(k, v) != v for k, v in fields.items()):
        raise Unsupported("outside observed BF16 protocol")


def linear(q, clusters):
    check_fields(q, "m n k bias dtype layout cache leaf strategy split_k")
    fixed(q, {"dtype": "bf16", "layout": "TN", "bias": False, "cache": "six_weight_graph"})
    m, n, k = [integer(q[key]) for key in "mnk"]
    if "split_k" in q and (not q.get("leaf") or q["leaf"] == LEAF):
        raise ValueError("split_k requires a split kernel")
    if q.get("leaf") is not None and (not isinstance(q["leaf"], str) or not q["leaf"]):
        raise Unsupported("unknown library leaf")
    if n % 8 or k % 8:
        raise Unsupported("unaligned NVJet input")
    mt, nt = divup(m, 256), divup(n, 256)
    groups = mt * nt
    steps = divup(k, 64)
    work = amount(
        2 * m * n * k,
        2 * groups * 256**2 * steps * 64,
        ctas=2 * groups,
        clusters=groups,
        waves=divup(groups, clusters),
        k_steps=steps,
        output_bytes=2 * m * n,
        a_requested_bytes=2 * m * k * nt,
        b_requested_bytes=2 * n * k * mt,
    )
    return (
        work,
        {
            "m": m,
            "n": n,
            "k": k,
            "grid": [mt, nt],
            "tile": [256, 128, 64],
            "cluster": [2, 1],
            "stages": 6,
            "leaf": LEAF,
            "selection": "observed" if q.get("leaf") else "inferred",
        },
        (tensor("x", m, k), tensor("weight", 6, n, k), tensor("out", m, n)),
    )


def expert(q, sms=None):
    from arch_sim.operators.moe.recipes.sm100 import bf16
    from arch_sim.operators.moe.recipes.sm100.dispatch import OPTIONS, execution
    from arch_sim.operators.moe.routing import histograms

    check_fields(
        q,
        "hidden_size inter_size num_tokens num_experts histogram distribution signature topk ep tp dtype global_num_experts expert_offset "
        + OPTIONS,
    )
    options = execution(q, "bf16", BOUNDARY)
    fixed(q, {"tp": 1, "dtype": "bf16"})
    topk = integer(q.get("topk", 8))
    h, i, t, e = [integer(q[k]) for k in ("hidden_size", "inter_size", "num_tokens", "num_experts")]
    total = integer(q.get("global_num_experts", e * integer(q.get("ep", 1))))
    offset = integer(q.get("expert_offset", 0), 0)
    if (
        h % 128
        or i % 128
        or ("ep" in q and e not in (total // integer(q["ep"]), ceil(total / q["ep"])))
        or topk > total
        or offset + e > total
    ):
        raise Unsupported("requires aligned BF16 experts and a valid partition")
    (counts,), assumed = histograms(dict(q), e, total, offset, topk, t)
    # Preserve caller-specified signatures from the original production profile.
    manual = "signature" in q
    legacy = manual and topk == 8 and e == total and t in (16, 64) and e in (64, 128)
    try:
        signature, symbols, gate, down = bf16.select(h, i, e, t, total, topk, sms)
    except (MissingEvidence, Unsupported):
        if not legacy:
            raise
        signature = None
    details = {}
    if manual and (not signature or q["signature"] != signature):
        # Only the original production domain can use an alternate observed graph.
        # workers.verify checks its digest against the bound calibration profile.
        if not legacy:
            raise Unsupported("signature outside expert domain")
        signature = q["signature"]
        height = 8
    else:
        height = gate.tile[0]
        details = {
            "selection": "observed_signature" if manual else "inferred",
            "global_num_experts": total,
            "topk": topk,
            "execution": options,
            "signatures": [list(symbols)],
            "balanced_assumption": assumed,
            "cold_entry": total != e or symbols[0].endswith("routingIndicesBlockKernel"),
        }
    tiles = sum(divup(x, height) for x in counts)
    stages = {
        k: {"n": n, "k": red, "tasks": tiles * (n // 128), "fused": k == "w13"}
        for k, n, red in [("w13", 2 * i, h), ("w2", h, i)]
    }
    if details:
        for node in (gate, down):
            stage = stages[node.kind]
            stage["tasks"] = tiles * ceil(
                stage["n"] / (128 * node.cluster[1] * (2 if stage["fused"] else 1))
            )
            stage.update(depth=node.stages, scheduling=node.scheduling, cluster=list(node.cluster))
    rows = sum(counts)
    work = amount(
        6 * rows * h * i,
        6 * tiles * height * h * i,
        assignments=rows,
        experts=e,
        active_experts=sum(x > 0 for x in counts),
        padded_rows=tiles * height,
        tasks=sum(s["tasks"] for s in stages.values()),
        weight_bytes=6 * sum(x > 0 for x in counts) * h * i,
        output_bytes=t * h * 2,
    )
    return (
        work,
        {
            "stages": stages,
            "histogram": counts,
            **details,
            "signature": signature,
            "tile": [height, 128, 128],
            "depth": gate.stages if details else 6,
            "hidden": h,
            "inter": i,
            "tokens": t,
        },
        (
            tensor("x", t, h),
            tensor("gate", e, 2 * i, h),
            tensor("down", e, h, i),
            tensor("fused", max(rows, 1), i),
            tensor("out", t, h),
        ),
    )


def physical(q):
    for j, r in enumerate(q["requests"]):
        n = r["query_tokens"]
        if "selected_ids" in r:
            pages = np.asarray(r["page_table"])
            require(
                pages.ndim == 1
                and pages.dtype.kind in "iu"
                and len(pages) >= ceil(n / 64)
                and np.all((pages >= 0) & (pages < 2**25)),
                "invalid page table",
            )
            require(len(r["selected_ids"]) == n, "missing selections")
            for i, x in enumerate(r["selected_ids"]):
                a = np.asarray(x)
                count = min(i + 1, 2048)
                require(
                    a.ndim == 1
                    and a.dtype.kind in "iu"
                    and count <= len(a) <= 2048
                    and np.all(a[count:] == -1),
                    "bad selection length or padding",
                )
                ids = a[:count]
                require(
                    np.all((ids >= 0) & (ids <= i)) and len(np.unique(ids)) == count,
                    "noncausal or duplicate selection",
                )
                yield pages[ids // 64].astype(np.int64) * 64 + ids % 64
        else:
            ids = np.arange(j * n, (j + 1) * n, dtype=np.int64)
            for i in range(n):
                yield ids[max(0, i + 1 - 2048) : i + 1]


def sparse(q, clusters, physical_rows=None):
    defaults = {
        "family": "dsa",
        "phase": "prefill",
        "boundary": "core",
        "dtype": "bf16",
        "q_heads": 128,
        "cache_dtype": "bf16",
        "top_k": 2048,
        "page_size": 64,
        "layout": "paged",
    }
    check_fields(q, " ".join(defaults) + " requests cache_state")
    if q.get("cache_state", "warm") not in ("warm", "cold", "pressure"):
        raise Unsupported("unknown cache state")
    fixed(q, defaults)
    req = q["requests"]
    require(0 < len(req) <= 128, "invalid batch")
    b, n = len(req), integer(req[0]["query_tokens"])
    explicit = "selected_ids" in req[0]
    names = {"id", "query_tokens", "past_tokens"} | ({"selected_ids", "page_table"} if explicit else set())
    require(
        len({r["id"] for r in req}) == b and all(set(r) == names for r in req), "incomplete request fields"
    )
    if (
        not all(r["query_tokens"] == n and r["past_tokens"] == 0 for r in req)
        or n * b > 8192
        or 1024 < n <= 2048
        or n == 4096
    ):
        raise Unsupported("requires uniform sparse MQA first prompts")
    if explicit:
        for row in physical(q):
            if len(np.unique(row)) != len(row):
                raise ValueError("aliased physical slots")
            if physical_rows is not None:
                physical_rows.append((len(physical_rows), row))
    valid = b * sum(min(i + 1, 2048) for i in range(n))
    issued = b * sum(divup(min(i + 1, 2048), 128) * 128 for i in range(n))
    rows = b * n
    flops = 2 * 128 * (576 + 512)
    work = amount(
        valid * flops,
        issued * flops,
        valid_pairs=valid,
        issued_pairs=issued,
        clusters=rows,
        ctas=2 * rows,
        waves=divup(rows, clusters),
        kv_requested_bytes=valid * 2176,
        index_requested_bytes=8 * issued + 4 * rows,
        output_bytes=rows * 128 * (1024 + 8),
    )
    return (
        work,
        {
            "batch": b,
            "n": n,
            "selection": "explicit" if explicit else "ordered_suffix",
            "cluster": [2, 1],
            "tile": 128,
        },
        (
            tensor("q", rows, 128, 576),
            tensor("latent", b * divup(n, 64), 64, 576),
            tensor("output", rows, 128, 512),
        ),
    )


def geometry(p, sm_count, physical_rows=None):
    clusters = sm_count // 2
    if not clusters and p.kind != "moe":
        raise Unsupported("two-SM cluster required")
    if p.kind == "gemm":
        work, g, t = linear(p.workload, clusters)
    elif p.kind == "moe":
        work, g, t = expert(p.workload, sm_count)
    else:
        work, g, t = sparse(p.workload, clusters, physical_rows)
    return work, TaskProviderSpec("production." + p.kind, g), t, ComputePrecision("tcgen05.bf16")
