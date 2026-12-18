"""Optional, offline provenance check against pinned AIConfigurator git objects."""

import argparse
import gzip
import io
import subprocess
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from arch_sim.core.codec import digest, encode

from .accuracy import read

OLD = "d5bad971c95729437ff611e559ed2fc1db6d4318"
CURRENT = "6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39"
PAIR = Path("data/raw/paired")
EVIDENCE = PAIR / "audit/protocols.json.gz"
DEVICES = ("b200", "b300")
TABLES = {
    "mla_context_module": "mla",
    "mla_generation_module": "mla",
    "gemm": "gemm",
    "moe": "moe",
    "gdn": "linear_attention",
    "dsv4_csa_generation_module": "sparse_attention",
}


def mla_key(w):
    requests = w["requests"]
    r = requests[0]
    return (
        len(requests),
        r["query_tokens"],
        r["past_tokens"] + 1 if w["phase"] == "decode" else 0,
        w["projection_dtype"],
        w["kv_dtype"],
        w["prefill_compute_dtype"],
    )


def source(root, commit, device, table, hashes):
    import pyarrow.parquet as pq

    base = (
        f"src/aiconfigurator/systems/data/{device}_sxm"
        if commit == OLD
        else (f"aic-core/src/aiconfigurator_core/systems/data/{device}_sxm/{TABLES[table]}")
    )
    path = f"{base}/vllm/0.24.0/{table}_perf.parquet"
    raw = subprocess.check_output(["git", "-C", str(root), "show", f"{commit}:{path}"])
    hashes[f"{commit}:{path}"] = sha256(raw).hexdigest()
    for batch in pq.ParquetFile(io.BytesIO(raw)).iter_batches(batch_size=8192):
        for row in batch.to_pylist():
            if row["version"] == "0.24.0" and row["framework"].lower() == "vllm":
                yield row


def dtype(value):
    return "bf16" if value == "bfloat16" else value


def mla(root, hashes):
    values = defaultdict(dict)
    for commit in (OLD, CURRENT):
        for dev in DEVICES:
            for table in ("mla_context_module", "mla_generation_module"):
                for r in source(root, commit, dev, table, hashes):
                    if (
                        r["num_heads"] != 128
                        or r["tp_size"] != 1
                        or r["model"] != "deepseek-ai/DeepSeek-V3"
                    ):
                        continue
                    key = (
                        r["batch_size"],
                        r["isl"],
                        r["step"],
                        dtype(r["gemm_type"]),
                        dtype(r["kv_cache_dtype"]),
                        dtype(r["mla_dtype"]),
                    )
                    if key in values[commit, dev]:
                        raise ValueError("duplicate MLA source key")
                    values[commit, dev][key] = (r["kernel_source"], round(1000 * r["latency"], 8))
    panel = {}
    for label, _, q, a, b in read(PAIR / "workers.json.gz"):
        if label != "mla":
            continue
        key = mla_key(q["workload"])
        backend, old = values[OLD, "b200"][key]
        if (
            values[CURRENT, "b200"][key] != (backend, round(a, 8))
            or values[CURRENT, "b300"][key] != (backend, round(b, 8))
            or values[OLD, "b300"][key] != (backend, round(b, 8))
            or digest(key) in panel
        ):
            raise ValueError(f"unmatched MLA archive {key}")
        # Only the old B200 time is missing from the paired panel.
        panel[digest(key)] = [old, backend]
    if len(panel) != 837:
        raise ValueError("incomplete MLA panel")
    return panel


def index(table, r):
    # Match the exact archived timings as well as shape, then check that
    # the two devices have an unambiguous common collector configuration.
    if table == "gemm":
        return (dtype(r["gemm_dtype"]), r["m"], r["n"], r["k"]), ()
    if table == "moe":
        return (
            dtype(r["moe_dtype"]),
            r["num_tokens"],
            r["hidden_size"],
            r["inter_size"],
            r["num_experts"],
            r["topk"],
            r["moe_ep_size"],
            r["moe_tp_size"],
        ), (r["distribution"],)
    if table == "gdn":
        if r["kernel_source"] != "fused_recurrent_gated_delta_rule_packed_decode" or r["seq_len"] != 1:
            return None, ()
        return (r["batch_size"],), (
            r["model_name"],
            r["num_k_heads"],
            r["num_v_heads"],
            r["head_k_dim"],
            r["head_v_dim"],
        )
    return (r["batch_size"], r["step"]), (
        r["model"],
        r["num_heads"],
        r["tp_size"],
        r["mla_dtype"],
        r["kv_cache_dtype"],
        r["gemm_type"],
    )


def requests():
    for dt in ("fp8", "fp8_block", "nvfp4"):
        for m, n, k, a, b in read(PAIR / (dt + ".json.gz")):
            yield "gemm", "linear." + dt, (dt, m, n, k), a, b
    for file in ("workers", "other"):
        for label, _, q, a, b in read(PAIR / (file + ".json.gz")):
            w = q["workload"]
            if label == "bf16.gemm":
                yield "gemm", label, ("bf16", w["m"], w["n"], w["k"]), a, b
            elif "moe" in label:
                dt = "bf16" if label == "bf16.moe" else label.split(".")[1]
                yield (
                    "moe",
                    label,
                    (
                        dt,
                        w["num_tokens"],
                        w["hidden_size"],
                        w["inter_size"],
                        w["num_experts"],
                        w.get("topk", 8),
                        w.get("ep", 1),
                        w.get("tp", 1),
                    ),
                    a,
                    b,
                )
            elif label == "gdn":
                yield "gdn", label, (len(w["requests"]),), a, b
            elif label == "v4":
                yield (
                    "dsv4_csa_generation_module",
                    label,
                    (len(w["requests"]), w["requests"][0]["past_tokens"]),
                    a,
                    b,
                )
            elif label != "mla":
                raise ValueError(label)


def audit(root, hashes):
    groups = defaultdict(list)
    for table, *row in requests():
        groups[table].append(row)
    counts = defaultdict(Counter)
    for table, rows in groups.items():
        for commit in (OLD, CURRENT):
            idx = defaultdict(set)
            for dev in DEVICES:
                for r in source(root, commit, dev, table, hashes):
                    key, metadata = index(table, r)
                    if key:
                        idx[dev, key, round(r["latency"] * 1000, 7)].add((r["kernel_source"], *metadata))
            for label, key, a, b in rows:
                common = idx.get(("b200", key, round(a, 7)), set()) & idx.get(
                    ("b300", key, round(b, 7)), set()
                )
                counts[label][commit] += int(len(common) == 1)
                if commit == OLD:
                    counts[label]["pairs"] += 1
    return counts


def build(root):
    hashes = {}
    data = {
        "mla": mla(root, hashes),
        "controls": audit(root, hashes),
        "sha256": hashes,
        "panels": {f.name: sha256(f.read_bytes()).hexdigest() for f in PAIR.glob("*.json.gz")},
    }
    EVIDENCE.parent.mkdir(exist_ok=True)
    EVIDENCE.write_bytes(gzip.compress(encode(data), mtime=0))
    for k, v in data["controls"].items():
        print(k, v["pairs"], v[OLD], v[CURRENT])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    build(cli.parse_args().repo)
