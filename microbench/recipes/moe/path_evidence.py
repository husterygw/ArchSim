"""Seal vLLM control measurements. Only bucket signatures go into the CPU selector."""

import gzip
import json
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
from pathlib import Path

from arch_sim.core.codec import encode, load
from microbench.common.clocks import check_device, trace

from .collect import ROOT

RAW = Path("data/raw/b200/moe")
SCRATCH = ROOT / "paths"
PAIRS = Path("data/raw/paired/workers.json.gz")
BUCKETS = (512, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096, 8192, 16384)
DIMS = {"hidden_size": 6144, "inter_size": 2560, "num_experts": 160, "global_num_experts": 160, "topk": 8}


def symbols(row):
    return [x["name"].split("<")[0].removeprefix("void ") for x in row["trace"]]


def tactics(rows):
    bank = []
    buckets = []
    for t in BUCKETS:
        row = next(r for r in rows if r["t"] == t)
        if row["arm"] != "E" or row["vllm"] != "0.32.0" or row["flashinfer"] != "0.7.0.post1":
            raise ValueError("unexpected tuning protocol")
        seq = symbols(row)
        if seq not in bank:
            bank.append(seq)
        buckets.append([t, bank.index(seq)])
    return {
        "vllm": "0.32.0",
        "flashinfer": "0.7.0.post1",
        "geometry": DIMS,
        "minimum": BUCKETS[0],
        "buckets": buckets,
        "sequences": bank,
    }


def records(name, panel=False):
    clock = trace(SCRATCH / (name + ".clock"))
    stamps = [v[0] for v in clock["samples"]]
    with (SCRATCH / (name + ".jsonl")).open() as f:
        items = map(json.loads, f)
        info = next(items) if panel else {}
        if panel:
            check_device(clock, info)
        rows = []
        for r in items:
            if not panel:
                check_device(clock, r)
            a, b = (bisect_right(stamps, r.pop(k)) for k in ("start_s", "end_s"))
            r["clocks"] = dict(Counter(str(x[1]) for x in clock["samples"][a:b]))
            if min(r["samples_us"]) <= 0 or (not panel and (len(r["samples_us"]) != 18 or not r["trace"])):
                raise ValueError("invalid CUDA Graph")
            rows.append(r)
    return info, rows


def archive():
    controls = {
        k: records(k)[1]
        for k in ("ab1", "new2", "tune1", "worker2", "old2", "buckets", "modular", "modularfp")
    }
    for key, rows in controls.items():
        version = "0.24.0" if key == "old2" else "0.32.0"
        if any(r["vllm"] != version for r in rows) or len({(r["arm"], r["t"]) for r in rows}) != len(rows):
            raise ValueError("duplicate control or incorrect software stack")
    if len(controls["buckets"]) != 46 or len(controls["modular"]) != 12 or len(controls["modularfp"]) != 12:
        raise ValueError("missing worker or modular control")
    anchor = controls["ab1"][0]["uuid"]
    for key, arms in (("ab1", "AB"), ("new2", "C"), ("tune1", "D"), ("worker2", "E"), ("old2", "C")):
        rs = controls[key]
        if any(r["uuid"] != anchor for r in rs) or {r["arm"] for r in rs} != set(arms):
            raise ValueError("unmatched control")
        if sum(r["t"] == 4096 and set(r["clocks"]) == {"1965"} for r in rs) != len(arms):
            raise ValueError("missing steady 4096-token control")
    if not all(set(r["clocks"]) == {"1965"} for r in controls["buckets"]):
        raise ValueError("mixed clocks in bucket validation")
    table = tactics(controls["buckets"])
    with gzip.open(PAIRS) as f:
        paired = json.load(f)
    expected = {i for i, r in enumerate(paired) if r[0].startswith("moe.")}
    panels = {}
    for name in ("oldsame", "newsame", "oldfull", "newfull"):
        info, rows = records(name, True)
        if name.endswith("same") and info["uuid"] != anchor:
            raise ValueError("different GPU")
        if info["vllm"] != ("0.24.0" if name.startswith("old") else "0.32.0"):
            raise ValueError("version mismatch")
        stack = (info["torch"], info["flashinfer"])
        if stack != (
            ("2.11.0+cu130", "0.6.12") if name.startswith("old") else ("2.13.0+cu130", "0.7.0.post1")
        ):
            raise ValueError("unexpected PyTorch or FlashInfer version")
        if any(not r["cls"].endswith("Monolithic") or r["routing"] != "RenormalizeNaive" for r in rows):
            raise ValueError("unexpected replay protocol")
        ids = {r["idx"] for r in rows}
        if len(ids) != len(rows) or not ids.issubset(expected):
            raise ValueError("invalid case IDs")
        if name.endswith("same") and ids != expected:
            raise ValueError("missing paired shapes")
        if name.endswith("full"):
            if ids != {i for i in expected if paired[i][0] == "moe.nvfp4"}:
                raise ValueError("incomplete projection trace panel")
            for row in rows:
                if len(row["names"]) != len(paired[row["idx"]][2]["workload"]["histograms"]):
                    raise ValueError("missing projection signature")
        panels[name] = {"info": info, "rows": rows}
    oracle = load(SCRATCH / "backend1.json")
    if oracle["vllm"] != "0.32.0" or len(oracle["rows"]) != 87:
        raise ValueError("incomplete oracle query")
    doc = {
        "controls": controls,
        "panels": panels,
        "oracle": oracle,
        "paired_sha256": sha256(PAIRS.read_bytes()).hexdigest(),
    }
    (RAW / "paths.json.gz").write_bytes(gzip.compress(encode(doc), mtime=0))
    Path("configs/recipes/moe_tactics.json").write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    archive()
