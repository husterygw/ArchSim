"""Use verified primitive and phase controls only. No operator time files."""

import json
from pathlib import Path
from statistics import median

from arch_sim.core.codec import digest, load
from arch_sim.hardware.profile import PRODUCTION
from arch_sim.operators.common.recipes.sm100.production import LEAF

RAW = Path("data/raw/b200/production")


def signatures(kind):
    result = []
    for split in ("dev",):
        path = RAW / f"{kind}_{split}_route.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "nodes" in row:
                result.append((row["shape"], row["nodes"]))
    return result


def build(base, catalog):
    g = Path("data/sources/production")
    d = load(g / "dsa_resource.json")
    m = load(g / "resource_bf16.json")
    tensor = load(g / "tensor_bf16.json")
    op = load(g / "bf16_library.json")
    memory = load(g / "memory.json")
    selected = load(RAW / "selection.json")
    if selected["leaf"] != LEAF:
        raise ValueError("unsupported NVJet signature")
    profiles = {
        "base": base["profile_id"],
        "sparse": d["id"],
        "worker": digest(m),
        "tensor": digest(tensor),
        "linear": digest(op),
        "memory": digest(memory),
        "dispatch": digest(selected),
    }
    footprints = {"nvjet": selected["footprint"] + [512]}
    signatures_by_id = {}

    def stamp(label, node):
        f = [node[k] for k in ("threads", "registers", "shared")] + [512]
        if f != footprints.setdefault(label, f):
            raise ValueError("footprint drift")

    for shape, nodes in signatures("moe"):
        h, i, e, t = shape[:4]
        if h % 128 or i % 128:
            continue
        key = digest([n["name"] for n in nodes])
        if len(nodes) != 4 or key not in m["worker"]["signature_hashes"]:
            continue
        stamp("gate", nodes[1])
        stamp("down", nodes[2])
        if [e, t] not in signatures_by_id.setdefault(key, []):
            signatures_by_id[key].append([e, t])
    for shape, nodes in signatures("dsa"):
        if len(nodes) != 2 or "sparse" not in nodes[1]["name"]:
            raise ValueError("unexpected sparse kernel")
        stamp("dsa", nodes[1])
    rates = tensor["by_cta_group"]["2"]
    p = d["services"]
    coeff = {
        "store_bytes_ns": base["params"]["write_bytes_ns"],
        "packet_bytes_ns": memory["l2_packet_bandwidth"]["bytes_per_us_per_cta"]["32768"] / 1000,
        "linear_store": 1000 * (op["epilogue_us"] + tensor["tmem_us"]),
        "ready_ns": memory["tma_ready_us"]["l2"] * 1000,
        "miss_ns": 1000 * (memory["tma_ready_us"]["hbm"] - memory["tma_ready_us"]["l2"]),
        "dual_overlap": rates["overlap"][-1],
        "tensor_flops_ns": rates["flops_per_us"][-1] / 148000,
        "sparse_fill": p["first_fill_us"] * 1000,
        "sparse_launch": p["launch_us"] * 1000,
        "sparse_shell": p["shell_us"] * 1000,
        "sparse_tile": p["tensor_tile_us"] * 1000,
        "gather_bytes_ns": p["gather_bytes_per_cluster_us"] / 1000,
        "layout_extra": p["layout_extra"],
        "scores_ns": p["soft_scores_per_us"] / 74000,
        "map_setup": p["map_one_us"] * 1000,
        "map_step": 1000 / p["map_rows_per_us"],
        "routing_setup": m["worker"]["routing_us"] * 1000,
        "combine_setup": m["worker"]["combine_us"] * 1000,
    }
    for key in ("l2_bytes_ns", "hbm_bytes_ns", "alu_ns", "launch"):
        coeff[key] = base["params"][key]
    doc = {
        "schema": PRODUCTION,
        "device": base["device"],
        "sources": profiles,
        "footprints": footprints,
        "params": coeff,
        "signatures": signatures_by_id,
    }
    doc["sources"]["first"] = digest(doc)
    controls = load(RAW / "burst.json")
    if controls["start"]["uuid"] != controls["end"]["uuid"]:
        raise ValueError("GPU drift")
    rates = []
    for b in (2, 32, 74, 148):
        t = {
            r["job"]["rounds"]: median(r["samples_us"])
            for r in controls["rows"]
            if r["job"]["blocks"] == b and r["correct"] and len(r["samples_us"]) >= 30
        }
        rate = 65536 * 56 / (t[64] - t[8]) / 1000
        if abs((t[8] + (t[64] - t[8]) * 24 / 56) / t[32] - 1) > 0.1:
            raise ValueError("unstable TMA service")
        rates.append(rate)
    doc["protocols"] = ["burst"]
    doc["sources"]["writeout"] = digest(controls)
    doc["params"]["store_bytes_ns"] = median(rates[:3])
    doc["sources"]["writeout_profile"] = digest(doc)
    hw = load(g / "compute.json")
    doc["peak_bf16_flops_ns_per_sm"] = hw["dense_flops_per_s"]["bf16"] / 1e9 / hw["sm_count"]
    doc["sources"]["spec"] = digest(hw)
    from .dispatch import linear_services

    doc["linear_services"] = linear_services(base)
    doc.update(catalog=digest(catalog), protocols=["burst", "ring", "physical"])
    return dict(doc, profile_id=digest(doc))
