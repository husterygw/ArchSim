"""Seal independent controls and keep held-out MoE runs out of the profile builder."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from arch_sim.core.codec import encode
from microbench.common.clocks import check_device, histogram, trace

from .collect import DTYPES, ROOT, cases, confirmation, final_cases, large_nvfp4

DEST = Path("data/raw/b200/moe")


def controls():
    clocks = trace(ROOT / "mma_clock.json")
    counts = histogram(clocks)
    if set(counts) != {"1965"}:
        raise ValueError(counts)
    data = defaultdict(list)
    with (ROOT / "mma.csv").open() as f:
        for kind, width, mode, count, ns in csv.reader(f):
            data[f"{kind}.{width}.{mode}.{count}"].append(float(ns))
    return {"gpu": clocks["uuid"], "clocks": counts, "groups": 256, "ns": data}


def panel(phase):
    registered = {"time": cases, "confirm": confirmation, "large": large_nvfp4, "final": final_cases}[phase]
    expected = {c["id"]: c for c in registered()}
    rows = []
    for dt in ("nvfp4",) if phase == "large" else DTYPES:
        clocks = trace(
            ROOT
            / (
                "large.clock"
                if phase == "large"
                else dt + {"time": "1.clock", "confirm": "2.clock", "final": "3.clock"}[phase]
            )
        )
        for line in (ROOT / (phase + "_" + dt + ".jsonl")).read_text().splitlines():
            r = json.loads(line)
            c = r["case"]
            check_device(clocks, {"uuid": r["gpu"]})
            counts = histogram(clocks, start=r["start_s"], end=r["end_s"])
            if (
                c != expected.pop(c["id"])
                or c["precision"] != dt
                or set(counts) != {"1965"}
                or r["protocol"] != "cuda_graph"
                or r["vllm"] != "0.32.0"
                or not r["trace"]
                or len(r["samples_us"]) != 18
                or min(r["samples_us"]) <= 0
            ):
                raise ValueError((c["id"], counts))
            rows.append(
                {k: v for k, v in r.items() if k not in ("start_s", "end_s", "storage")}
                | {"clocks": counts}
            )
    if expected:
        raise ValueError("incomplete MoE coverage")
    return rows


def mx_pdl():
    clocks = trace(ROOT / "mx_pdl.clock")
    seen = set()
    records = []
    for line in (ROOT / "pdl_mxfp4_mxfp8.jsonl").read_text().splitlines():
        row = json.loads(line)
        check_device(clocks, row)
        row["clocks"] = histogram(clocks, start=row.pop("start_s"), end=row.pop("end_s"))
        if set(row["clocks"]) != {"1965"} or not all(s["comparable_output"] for s in row["samples"]):
            raise ValueError("invalid MX PDL control")
        seen.add(row["case"]["id"])
        records.append(encode(row))
    if len(records) != len(seen) or len(seen) != 24:
        raise ValueError("incomplete MX PDL control")
    return gzip.compress(b"\n".join(records) + b"\n", mtime=0)


if __name__ == "__main__":
    (DEST / "pdl_mxfp4_mxfp8.jsonl.gz").write_bytes(mx_pdl())
    for name, data in (
        ("mma", controls()),
        ("large", panel("large")),
        ("validation", panel("time") + panel("confirm") + panel("final")),
    ):
        (DEST / (name + ".json.gz")).write_bytes(gzip.compress(encode(data), mtime=0))
