"""Freeze automatic-dispatch evidence. Only development symbols enter the selector."""

import gzip
from pathlib import Path

from arch_sim.core.codec import digest, encode, save
from arch_sim.operators.moe.recipes.sm100.bf16 import wrapper_keys
from arch_sim.operators.moe.recipes.sm100.precision import DTYPES

from .automatic import cases
from .collect import ROOT
from .imbalance_archive import RAW, steady

DEST = RAW / "automatic.json.gz"
BANK = Path("configs/recipes/moe_dispatch.json")
TYPES = ("bf16", *DTYPES)


def panel(dt, split):
    rows = steady(f"{dt}-{split}", lambda r: r["case"]["id"], root=ROOT / "auto")
    if [r["case"] for r in rows] != list(cases(dt, split)):
        raise ValueError("missing or mismatched dispatch case")
    for r in rows:
        route = r["route"]
        backend = route.get("selected_backend", route.get("moe_backend"))
        if backend not in ("FlashInfer TRTLLM", "FLASHINFER_TRTLLM", "FLASHINFER_TRTLLM_MXFP4_MXFP8"):
            raise ValueError("unexpected backend")
        if r["protocol"] != "cuda_graph" or set(r["clocks"]) != {"1965"}:
            raise ValueError((dt, split, r["case"]["id"], r["clocks"]))
    return rows


def catalogue(dev):
    bf = {}
    for row in dev:
        c = row["case"]
        seq = [x["name"] for x in row["trace"]]
        if len(seq) < 4 or not all("bmm_Bfloat16" in n for n in seq[-3:-1]):
            raise ValueError("unexpected BF16 expert path")
        keys = wrapper_keys(c["hidden_size"], c["num_tokens"], c["global_num_experts"])
        for key, part in zip(keys, (seq[:-3], seq[-1:]), strict=True):
            if bf.setdefault(key, part) != part:
                raise ValueError(f"ambiguous BF16 wrapper {key}")
    body = {"bf16": bf}
    return body | {"digest": digest(body)}


def development(data):
    return [
        r for key in ("dev", "edge", "epdev", "wide") for r in data[key] if r["case"]["precision"] == "bf16"
    ]


def archive():
    data = {split: panel("bf16", split) for split in ("dev", "wide", "edge", "extend", "small")}
    data["check"] = [r for dt in TYPES for r in panel(dt, "check")]
    data["epdev"] = panel("bf16", "epdev") + panel("fp8_block", "epdev")
    data["epcheck"] = [r for dt in ("bf16", "fp8", "fp8_block") for r in panel(dt, "epcheck")]
    data["cluster"] = panel("bf16", "cluster")
    save(BANK, catalogue(development(data)))
    DEST.write_bytes(gzip.compress(encode(data), mtime=0))


if __name__ == "__main__":
    archive()
