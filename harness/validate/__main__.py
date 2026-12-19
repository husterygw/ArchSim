"""Audit published single operators using CPU replay and frozen evidence."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from math import isclose
from pathlib import Path

from arch_sim.core.codec import load, save

from .catalog import catalog
from .ledger import group, ledger, summary
from .report import parameters
from .routes import AXES, TARGETS
from .trace import audit

SUITE = Path("data/suites/single.json")


def check(cases, baseline):
    if cases.keys() != baseline.keys():
        raise ValueError("missing or duplicate input")
    for name, expected in baseline.items():
        row = cases[name]
        if (
            row["recipe"] != expected["recipe"]
            or row["api_count"] != expected["api"]
            or row["counts"]["end_slots"] != expected["end"]
        ):
            raise ValueError("recipe or parameter drift " + name)
        for target, ref in expected["targets"].items():
            value = row["targets"][target]
            if value["status"] != ref["status"] or value.get("latency_us") != ref["latency_us"]:
                raise ValueError("target drift " + name + "/" + target)
    for name, row in cases.items():
        if row["accounting"] == "isolated_dag":
            critical = sum(stage["critical_us"] for stage in row["stages"].values())
            if not isclose(critical, row["time_us"], abs_tol=1e-8):
                raise ValueError("critical path drift " + name)
        if set(row["targets"]) != set(TARGETS) or set(row["axes"]) != set(AXES):
            raise ValueError("incomplete intervention or target " + name)


def write_tables(out, doc):
    with (out / "cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(
            [
                "case",
                "group",
                "recipe",
                "boundary",
                "selection",
                "accounting",
                "B200_us",
                "api_count",
                "read_slots",
                "stage_slots",
                "end_slots",
                "shared_end",
                "grade_D_fields",
                "issued_flops",
                "traffic_fields",
                *(k + "_gain_pct" for k in AXES),
                *(k + "_status" for k in TARGETS),
            ]
        )
        for name, r in sorted(doc["cases"].items()):
            c = r["counts"]
            table.writerow(
                [
                    name,
                    group(r),
                    r["recipe"],
                    r["boundary"],
                    r["selection"],
                    r["accounting"],
                    round(r["time_us"], 6),
                    r["api_count"],
                    c["read_slots"],
                    c["stage_slots"],
                    c["end_slots"],
                    c["shared_end"],
                    c["field_grades"].get("D", 0),
                    r["work"]["issued_flops"],
                    "|".join(sorted(r["traffic"] or {})),
                    *(r["axes"][k]["gain_pct"] for k in AXES),
                    *(r["targets"][k]["status"] for k in TARGETS),
                ]
            )
    with (out / "parameters.csv").open("w", encoding="utf-8-sig", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(
            [
                "storage",
                "profile_field",
                "value",
                "unit",
                "kind",
                "origin",
                "transfer_grade",
                "rule",
                "slot_read_cases",
                "slot_stage_cases",
                "slot_end_cases",
            ]
        )
        for slot, row in sorted(doc["ledger"]["slots"].items()):
            for field, meta in sorted(row["bindings"].items()):
                table.writerow(
                    [
                        slot,
                        field,
                        row["value"],
                        meta["unit"],
                        meta["kind"],
                        meta["origin"],
                        meta["grade"],
                        meta["rule"],
                        row["read_hits"],
                        row["stage_hits"],
                        row["end_hits"],
                    ]
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/audit"))
    args = parser.parse_args()
    base = load(SUITE)
    rows = [(k, row["profile"], row["problem"], ["single"]) for k, row in base.items()]
    with ProcessPoolExecutor(args.workers) as pool:
        cases = dict(pool.map(audit, rows))
    book = ledger(catalog(), cases)
    check(cases, base)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    report = {
        "suite_sha256": sha256(SUITE.read_bytes()).hexdigest(),
        "summary": summary(cases, book),
        "cases": cases,
        "ledger": book,
    }
    save(args.output_dir / "audit.json", report)
    write_tables(args.output_dir, report)
    (args.output_dir / "parameters.md").write_text(parameters(report), encoding="utf-8")
    print({k: v for k, v in report["summary"].items() if k not in ("groups", "axes")})


if __name__ == "__main__":
    main()
