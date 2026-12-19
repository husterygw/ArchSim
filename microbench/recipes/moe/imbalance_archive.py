"""Seal disjoint B200 validation panels. No calibration inputs are produced."""

import csv
import gzip
import json
from hashlib import sha256

from arch_sim.core.codec import encode
from microbench.common.clocks import check_device, histogram, trace

from .imbalance import DTYPES, OUT, controls, holdout
from .path_evidence import PAIRS, RAW

DEST = RAW / "imbalance.json.gz"


def collect(stem, root=OUT):
    clock = trace(root / (stem + ".clock"))
    with (root / (stem + ".jsonl")).open() as stream:
        for r in map(json.loads, stream):
            check_device(clock, r)
            r["clocks"] = histogram(clock, start=r.pop("start_s"), end=r.pop("end_s"))
            if (
                r["vllm"] != "0.32.0"
                or r["flashinfer"] != "0.7.0.post1"
                or not r["trace"]
                or len(r["samples_us"]) != 18
                or min(r["samples_us"]) <= 0
            ):
                raise ValueError("invalid measurement")
            yield r


def steady(stem, key, suffix="-retry", root=OUT):
    rows = {}
    for r in collect(stem, root):
        k = key(r)
        if k in rows:
            raise ValueError("duplicate sample")
        rows[k] = r
    if (root / (stem + suffix + ".clock")).exists():
        for r in collect(stem + suffix, root):
            k = key(r)
            if set(rows[k]["clocks"]) != {"1965"} and set(r["clocks"]) == {"1965"}:
                r["replaced_clocks"] = rows[k]["clocks"]
                rows[k] = r
    return list(rows.values())


def panel(phase):
    rows = []
    for dt in DTYPES:
        expected = {c["id"]: c for c in (controls(dt) if phase == "probe" else holdout(dt, phase))}
        for r in steady(dt + "-" + phase, lambda r: r["case"]["id"]):
            if (
                expected.pop(r["case"]["id"]) != r["case"]
                or r["protocol"] != "cuda_graph"
                or set(r["clocks"]) != {"1965"}
            ):
                raise ValueError("mismatched case or clocks")
            rows.append(r)
        if expected:
            raise ValueError("incomplete measurement")
    return rows


def counters(n):
    # Ignore profiler warnings and device inventory fields.
    path = OUT / f"counter{n}.csv"
    with path.open() as stream:
        header, _, row = csv.reader(line for line in stream if line.startswith('"'))
    raw = dict(zip(header, row, strict=True))
    if "bmm_E2m1" not in raw["Kernel Name"]:
        raise ValueError("expected NVFP4 W13")
    keys = (
        "dram__bytes_read.sum",
        "gpu__time_duration.sum",
        "lts__t_sectors_op_read.sum",
        "lts__t_sectors_op_read.max",
        "lts__t_sectors_op_read.avg",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    )
    return {
        "kernel": raw["Kernel Name"],
        "device": raw["Device"],
        "routes": n,
        "metrics": {k: float(raw[k]) for k in keys},
    }


def archive():
    sequence = steady("sequence", lambda r: (r["idx"], r["mode"]), "-repeat")
    if len(sequence) != 66:
        raise ValueError("missing graph control")
    result = {
        "sequence": sequence,
        "confirm": panel("confirm"),
        "holdout": panel("holdout"),
        "probe": panel("probe"),
        "paired_sha256": sha256(PAIRS.read_bytes()).hexdigest(),
    }
    if (OUT / "counter1.csv").exists():
        result["counters"] = [counters(n) for n in (1, 5)]
    DEST.write_bytes(gzip.compress(encode(result), mtime=0))


if __name__ == "__main__":
    archive()
