"""Package B200 projection and attention measurements for offline verification."""

import argparse
import gzip
import json
from pathlib import Path

from arch_sim.core.codec import encode, load
from microbench.common.clocks import check_device, histogram, trace
from microbench.recipes.gemm.worker_projection import DIMS, ROWS

WORKERS = ("bf16", "fp8", "mla", "gdn", "kda")


def stable(record, **window):
    counts = histogram(record, **window)
    if set(counts) != {"1965"}:
        raise ValueError(f"expected 1965 MHz samples, got {counts}")
    return counts


def projection(folder):
    groups = {}
    for dtype in ("fp8_block", "nvfp4"):
        record = trace(folder / f"{dtype}.clocks")
        stable(record)
        rows = [json.loads(line) for line in (folder / f"{dtype}.jsonl").read_text().splitlines()]
        expected = {(m, n, k) for m in ROWS for n, k in DIMS}
        for row in rows:
            check_device(record, row)
            if row["dtype"] != dtype or tuple(row["mnk"]) not in expected:
                raise ValueError("unexpected projection shape or precision")
            expected.remove(tuple(row["mnk"]))
            for stage in ("quant", "core"):
                op = row[stage]
                if op["sm_mhz"] != [1965, 1965] or len(op["samples_us"]) != 5 or not op["kernel"]:
                    raise ValueError("unexpected projection protocol")
        if expected:
            raise ValueError("incomplete projection grid")
        groups[dtype] = rows
    return groups


def packing(folder):
    record = trace(folder / "packing.clocks")
    rows = load(folder / "packing.json")
    if not rows or any(len(row[key]) != 5 for row in rows for key in ("auto", "fp8", "concat")):
        raise ValueError("incomplete packing probe")
    return {"uuid": record["uuid"], "active_sm_samples": stable(record), "rows": rows}


def worker_row(path, record):
    row = load(path)
    check_device(record, row)
    if row["vllm"] != "0.32.0" or len(row["samples"]) != 3:
        raise ValueError(f"unexpected worker protocol: {path}")
    return row


def prefill(folders):
    rows = []
    for folder in sorted(folders):
        record = trace(folder.with_suffix(".clocks"))
        files = sorted(folder.glob("*.json"))
        if not files:
            raise ValueError(f"empty cohort: {folder}")
        times = [f.stat().st_mtime for f in files]
        stable(record, start=min(times) - 1, end=max(times))
        for path in files:
            row = worker_row(path, record)
            samples = row["samples"]
            backend = samples[0]["backend"]
            kernels = [e["kernel"] for e in samples[0]["timeline"]]
            if not kernels or any(
                s["graph_launches"]
                or s["backend"] != backend
                or [e["kernel"] for e in s["timeline"]] != kernels
                for s in samples
            ):
                raise ValueError("inconsistent MLA prefill launches")
            rows.append(
                {
                    "case": row["case"],
                    "uuid": row["uuid"],
                    "backend": backend,
                    "kernels": kernels,
                    "busy": [s["busy_us"] for s in samples],
                    "times": [[[e["start_us"], e["duration_us"]] for e in s["timeline"]] for s in samples],
                    "clock_mhz": 1965,
                }
            )
    return rows


def workers(runs):
    """Keep the first clock-qualified run for each shape, never rank by duration."""
    groups = {k: {} for k in WORKERS}
    excluded = []
    for kind, label, folder, clock in runs:
        if kind not in groups:
            raise ValueError(f"unknown cohort: {kind}")
        record = trace(clock)
        files = sorted(Path(folder).glob("*.json"), key=lambda p: p.stat().st_mtime)
        if not files:
            raise ValueError(f"empty cohort: {folder}")
        start = files[0].stat().st_mtime - 1
        for path in files:
            row = worker_row(path, record)
            end = path.stat().st_mtime
            counts = histogram(record, start=start, end=end)
            start = end
            if set(counts) != {"1965"}:
                excluded.append({"kind": kind, "file": path.name, "run": label, "sm_mhz_counts": counts})
                continue
            if kind == "mla":
                key = encode(row["case"])
                for sample in row["samples"]:
                    sample["timeline"] = [e for e in sample["timeline"] if "fmha" in e["kernel"].lower()]
                    if not sample["graph_launches"] or not sample["timeline"]:
                        raise ValueError("missing MLA graph or main kernel")
            else:
                key = row["b"], row["length"]
            groups[kind].setdefault(key, dict(row, sm_mhz_counts=counts, repeat=label != "initial"))
    return {k: list(v.values()) for k, v in groups.items()}, excluded


def dispatch(dense, mla, runs):
    probes = [load(dense), load(mla)]
    if [p["family"] for p in probes] != ["dense", "mla"]:
        raise ValueError("expected dense and MLA dispatch probes")
    groups, excluded = workers(runs)
    if not all(groups.values()):
        raise ValueError("missing clock-qualified worker cohort")
    return {"dispatch": probes, "workers": groups, "excluded_clocks": excluded}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(required=True)
    for func in (projection, packing, prefill, dispatch):
        parser = cmd.add_parser(func.__name__)
        parser.set_defaults(func=func)
        parser.add_argument("out", type=Path)
        if func is dispatch:
            parser.add_argument("dense", type=Path)
            parser.add_argument("mla", type=Path)
            parser.add_argument(
                "--run",
                dest="runs",
                action="append",
                required=True,
                nargs=4,
                metavar=("FAMILY", "LABEL", "FOLDER", "CLOCKS"),
            )
        elif func is prefill:
            parser.add_argument("folders", type=Path, nargs="+")
        else:
            parser.add_argument("folder", type=Path)
    args = vars(cli.parse_args())
    func = args.pop("func")
    out = args.pop("out")
    payload = gzip.compress(encode(func(**args)), mtime=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        f.write(payload)


if __name__ == "__main__":
    main()
