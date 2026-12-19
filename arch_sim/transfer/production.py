"""Isolated production templates. Source dispatch is never evidence of target dispatch."""

from dataclasses import replace
from math import ceil

from ..core.codec import digest
from ..core.errors import MissingEvidence
from ..core.scaling import DeviceScaling
from ..hardware.registry import resource_model
from ..operators.recipes import recipes
from ..registry import lower

RATES = {"packet_bytes_ns", "store_bytes_ns", "gather_bytes_ns", "scores_ns", "l2_bytes_ns"}
DELAYS = {"ready_ns", "miss_ns", "linear_store", "map_step", "sparse_fill", "sparse_shell"}
CONSTANTS = {
    "dual_overlap",
    "layout_extra",
    "combine_setup",
    "routing_setup",
    "launch",
    "sparse_launch",
    "map_setup",
}
SCALED = {"alu_ns", "sparse_tile", "tensor_flops_ns", "hbm_bytes_ns"}


def coefficients(source, spec, base, factor, *, attention=False, moe=False, gemm=False):
    expected = RATES | DELAYS | CONSTANTS | SCALED
    delta = source["params"].keys() ^ expected
    if delta:
        raise MissingEvidence("unclassified or missing production services: " + ", ".join(sorted(delta)))

    scale = DeviceScaling.between(spec, base)
    tc = scale.tensor_per_sm
    rules = {}
    for name, x in source["params"].items():
        local = (
            scale.moe_factor(spec, name)
            if moe
            else scale.attention_factor(spec, name)
            if attention
            else scale.gemm_factor(spec, name)
            if gemm
            else 1.0
        )
        if name in RATES:
            value, rule = x * factor * local, "conditional_rate"
        elif name in DELAYS:
            value, rule = x / (factor * local), "conditional_delay"
        elif name in CONSTANTS:
            value, rule = x, "same_protocol"
        elif name == "hbm_bytes_ns":
            value = x * scale.hbm
            rule = "same_hbm_efficiency"
        elif name == "tensor_flops_ns":
            value, rule = x * tc, "per_sm_bf16"
        elif name == "sparse_tile":
            value, rule = x / tc, "inverse_per_cluster_bf16"
        elif name == "alu_ns":
            value, rule = x / scale.clock, "inverse_per_sm_scalar"
        else:
            raise MissingEvidence("unknown service " + name)
        rules[name] = {"source": x, "target": value, "rule": rule}
    return rules


def seed(p, path, physical_rows=None):
    # Keep explicit index arrays out of repeated plan serialization. Validate them
    # once and bind their full content hash. The visitor still sees every index.
    if p.kind == "attention" and any("selected_ids" in r for r in p.workload["requests"]):
        recipes().production.geometry(p, 2, physical_rows)
        req = [
            {k: v for k, v in r.items() if k not in ("selected_ids", "page_table")}
            for r in p.workload["requests"]
        ]
        compact = replace(p, workload=dict(p.workload, requests=req))
        plan = lower(compact, profile=path)
        args = plan.provider.parameters
        args["geometry"]["selection"] = "explicit"
        return replace(plan, workload_hash=digest(vars(p))) if plan.workload_hash else plan
    return lower(p, profile=path)


def geometry(p, plan, hw, source):
    a = plan.provider.parameters["geometry"].copy()
    work = plan.accounting
    if p.kind != "moe":
        slots = resource_model(hw).slots(hw.sm_count, 2)
        work = replace(work, counts=dict(work.counts, waves=ceil(work.counts["clusters"] / slots)))
    if (
        not source
        and p.kind == "moe"
        and "signature" not in p.workload
        and p.workload.get("strategy") != "source_fixed"
    ):
        work, a, _ = recipes().production.expert(p.workload, hw.sm_count)
    if not source and p.kind == "gemm":
        if a["selection"] == "inferred":
            raise MissingEvidence("target transfer requires an explicit or recorded B200 leaf")
        a["selection"] = "assumed_source_leaf"
    return work, a


def extra_bytes(p, geometry):
    q = p.workload
    if p.kind == "gemm":
        return 0  # six weights are already in TensorDesc
    if p.kind == "moe":
        return q["num_tokens"] * q.get("global_num_experts", q["num_experts"]) * 4 + q[
            "num_tokens"
        ] * q.get("topk", 8) * (8 + 2 * q["hidden_size"])
    batch, n = geometry["batch"], geometry["n"]
    pages = batch * ceil(n / 64)
    highest = max((max(r["page_table"]) + 1 for r in q["requests"] if "page_table" in r), default=pages)
    # Account for sparse physical page IDs, two index tensors, metadata and LSE.
    return max(0, highest - pages) * 64 * 1152 + batch * n * (2 * 2048 * 4 + 128 * 8 + 4) + pages * 4


def annotate(r, p, plan, hw, source):
    r["assumptions"] = []
    recipes().workers.describe(r, plan)
    g = plan.provider.parameters["geometry"]
    r["source_signature"] = g.get("leaf") or g.get("signature") or "flashmla.sparse_mqa.bf16.head128"
    r["source_selection"] = g.get("selection", "observed_signature")
    r["target_route"] = "source_replay" if source else "assumed_same_template"
    if not source:
        r["selection"] = "assumed_same_template"
        r["assumptions"].append("target dispatch and graph protocol unverified")
    if (
        p.kind == "moe"
        and not source
        and "signature" not in p.workload
        and p.workload.get("strategy") != "source_fixed"
    ):
        _, target = geometry(p, plan, hw, source)
        r.update(
            signature=target["signature"],
            signatures=target["signatures"],
            selection=target["selection"],
            target_route="retained" if target["signature"] == g["signature"] else "reselected",
        )
    if p.kind != "moe":
        r["cluster_slots"] = resource_model(hw).slots(hw.sm_count, 2)
        r["peak_clusters"] = r["invocations"]["call"]["peak_ctas"] // 2
    if p.kind == "attention":
        r["assumptions"].append("hot-cache traffic and locality interventions not validated")
