"""Read-only clock audit. Neither these measurements nor their errors feed calibration."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from arch_sim.core.codec import digest
from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.attention.recipes.sm100.worker import lower

from .accuracy import local, read, stats
from .attention_resources import gdn, mla, mla_query
from .frequency_sources import NORMAL, RAW, SOURCE, SUSPECT, UNKNOWN, clocks, lineage
from .routes import path

VALIDATION = RAW / "validation"
EVIDENCE = VALIDATION / "frequency.json.gz"
RATIO = 1965 / 1500


def evidence():
    data = read(EVIDENCE)
    for name, expected in data["hashes"].items():
        # The suite and ledger evolve with the model. Pin the original measured
        # panel here and the compared values in audit(), independent of new slots.
        if name in ("data/suites/single.json", "reports/parameters.csv"):
            continue
        if sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError("Frequency comparison baseline changed: " + name)
    for name, clock in data["clocks"].items():
        if name not in ("full", "retry", "repeat") and (
            set(clock["sm"]) != {"1965"} or sum(clock["sm"].values()) <= 0
        ):
            raise ValueError("Unstable clock: " + name)
    nv = data["nv"]
    accepted = set()
    for shape, run, window, end in nv["windows"]:
        check_device(data["clocks"][run], data["clocks"]["full"])
        if set(window) == {"1965"} and window["1965"] > 0 and end == 1965:
            accepted.add(tuple(shape))
    excluded = set(map(tuple, nv["excluded"]))
    if (
        accepted & excluded
        or len(accepted | excluded) != 331
        or len(accepted) != len(nv["ratios"]["core_hot"])
    ):
        raise ValueError("Invalid NVFP4 clock mask")
    return data


def check_device(row, clock):
    if row["uuid"].removeprefix("GPU-") != clock["uuid"].removeprefix("GPU-"):
        raise ValueError("Unmatched GPU")


def comparison(data):
    # Compare each NVFP4 fit with the historical fit on exactly the same shapes.
    rows = {key: (None, median(r["values"]), r["probe"]) for key, r in data["trials"].items()}
    # The old "exp2" counter measured the effective gated dependency,
    # now stored as time per element. It cannot validate raw SFU throughput.
    _, rate, probe = rows.pop("shared:auxiliary.rates_per_sm.exp2")
    rows["shared:auxiliary.per_sm_us.swiglu_quant"] = (None, 1 / rate, probe)
    nv = data["nv"]["trials"]
    for group, values in nv["old"].items():
        if group == "core":
            continue  # replaced by shared projection services
        for i, (old, new) in enumerate(zip(values, nv["new"][group], strict=True)):
            rows[f"gemm/nvfp4:services.{group}.{i}"] = (old, new, "nvfp4_subset")
    return rows


def scan():
    """Also check sidecars and validation logs that are not calibration inputs."""
    files = (p for root in (RAW, SOURCE) for p in root.rglob("*") if p.is_file() and p != EVIDENCE)
    return {p: clocks(p)[0] for p in files}


def speed_ratio(old, new, unit):
    """A slower historical run inflates times but depresses rates."""
    return new / old if unit in ("B/ns", "op/us/SM", "FLOP/us", "element/us/SM") else old / new


def audit(data):
    with Path("reports/parameters.csv").open(encoding="utf-8-sig") as f:
        slots = {r["storage"]: r for r in csv.DictReader(f)}
    trials = comparison(data)
    if not trials.keys() <= slots.keys():
        raise ValueError("Unknown probe")
    published = {key: float(slots[key]["value"]) for key in trials}
    if digest(published) != "2ffcf9af8f75396aacbda8a3430c7932254b442898d41309dc32e1f688dec159":
        raise ValueError("Frequency comparison services changed")
    for slot, entry in sorted(slots.items()):
        method, files = lineage(slot)
        paths = [SOURCE / f[1:] if f.startswith("@") else RAW / f for f in files]
        if not paths or any(VALIDATION in p.parents for p in paths):
            raise ValueError("Invalid calibration inputs")
        readings = [clocks(p) for p in paths]
        states = {r[0] for r in readings}
        state = SUSPECT if SUSPECT in states else NORMAL if states == {NORMAL} else UNKNOWN
        uuid = set().union(*(r[3] for r in readings))
        result = {
            "slot": slot,
            "unit": entry["unit"],
            "published": float(entry["value"]),
            "end_cases": entry["slot_end_cases"],
            "formula": method,
            "inputs": " | ".join(map(str, paths)),
            "historical": state,
            "uuid": " ".join(sorted(uuid)),
            "snapshots_mhz": " ".join(map(str, sorted(set().union(*(r[2] for r in readings))))),
            "row_clocks": " ".join(
                f"{k}x{v}" for k, v in sorted(Counter(n for r in readings for n in r[1]).items())
            ),
            "probe": "",
            "device": "",
            "reference": "",
            "recheck": "",
            "change_pct": "",
            "review": "",
            "speed_ratio": "",
            "near_1500": "",
        }
        if slot in trials:
            ref, new, probe = trials[slot]
            old = result["published"] if ref is None else ref
            device = data["clocks"]["full" if probe == "nvfp4_subset" else probe]["uuid"]
            delta = new / old - 1
            speed = speed_ratio(old, new, result["unit"])
            result.update(
                probe=probe,
                device=device,
                reference=old,
                recheck=new,
                change_pct=round(100 * delta, 4),
                speed_ratio=round(speed, 5),
                near_1500=abs(speed / RATIO - 1) <= 0.05,
                review=abs(delta) > 0.1,
            )
        yield result


def paired(data):
    previous = read(VALIDATION / "attention_resources.json.gz")
    old = [dict(r, index="1-old") for r in previous["mla"] if r["index"] == 1]
    new = data["mla"]
    if sorted((r["uuid"], sorted(r["case"].items())) for r in old) != sorted(
        (r["uuid"], sorted(r["case"].items())) for r in new
    ):
        raise ValueError("MLA cohort mismatch")
    for r in new:
        c = r["case"]
        check_device(r, data["clocks"][f"mla_{c['gemm']}_{c['cache']}"])
    groups = mla(old + new)
    (current,) = data["gdn"]
    (prior,) = [r for r in previous["gdn"] if r["gpu"] == 2]
    if prior["warp"]["uuid"] != current["warp"]["uuid"] or [r["case"] for r in prior["workers"]] != [
        r["case"] for r in current["workers"]
    ]:
        raise ValueError("GDN cohort mismatch")
    for probe in ("gdn", "packed", "recur"):
        check_device(current["warp"], data["clocks"][probe])
    groups.update(gdn([dict(prior, gpu="2-old"), current])[0])
    for gpu, labels in [
        (1, ("decode 主核", "decode 整层", "prefill 主核", "prefill 整层")),
        (2, ("worker 固定", "hot 固定", "rotating 固定", "cold 固定")),
    ]:
        for label in labels:
            yield f"GPU{gpu} {label}", groups[f"GPU{gpu}-old {label}"], groups[f"GPU{gpu} {label}"]


def branches(data):
    workers = read(VALIDATION / "workers.json.gz")
    profile = inspect(path("attention/production"))
    actual = {}
    for row in data["context"]:
        c = row["case"]
        check_device(row, data["clocks"][f"ctx_{c['gemm']}_{c['cache']}_{c['compute']}"])
        query = mla_query(c)
        p = lower(query, profile, source_spec())
        if p.info["backend"] != row["backend"] or len(row["busy_us"]) != 3:
            raise ValueError("Unexpected MLA backend or repetitions")
        key = c["gemm"], c["cache"], c["compute"], c["q"]
        if key in actual or (c["p"], c["b"], c["phase"]) != (0, 1, "context"):
            raise ValueError("Unexpected MLA shape")
        actual[key] = median(row["busy_us"])
    for name in (
        "mla.module.fp8_block.context",
        "mla.module.nvfp4.context",
        "moe.mxfp4_mxfp8.auto",
        "moe.mxfp4_mxfp8.observed",
    ):
        old, new = [], []
        for row in workers:
            if row[0] != name:
                continue
            w = row[2]["workload"]
            _, pred, original = local(row)
            if name.startswith("mla"):
                (req,) = w["requests"]
                if req["past_tokens"] or w["page_size"] != 32 or w["phase"] != "prefill":
                    raise ValueError("Wrong MLA boundary")
                measured = actual.pop(
                    (w["projection_dtype"], w["kv_dtype"], w["prefill_compute_dtype"], req["query_tokens"])
                )
            else:
                trial = data["mx"][len(old)]
                check_device(trial, data["clocks"]["moe_eval"])
                if (
                    any(w[k] != trial["case"][k] for k in w.keys() & trial["case"].keys())
                    or w["histograms"] != [trial["histogram"]]
                    or len(trial["samples"]) != 18
                ):
                    raise ValueError("Wrong expert distribution")
                if "kernel_names" in w and w["kernel_names"] != [trial["kernels"]]:
                    raise ValueError("Wrong expert dispatch")
                measured = median(trial["samples"])
            old.append((pred, original))
            new.append((pred, measured))
        yield name, old, new
    if actual:
        raise ValueError("Unmatched validation rows")


def table(groups):
    lines = ["| 分支 | 数量 | 原 P50 / P90 | 复测 P50 / P90 | 复测达标 |", "|---|---:|---:|---:|---|"]
    for name, before, after in groups:
        a, b = stats(before)
        c, d = stats(after)
        passed = "是" if c < 15 and d < 30 else "否"
        lines.append(f"| {name} | {len(after)} | {a:.2f}% / {b:.2f}% | {c:.2f}% / {d:.2f}% | {passed} |")
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("outputs/audit"))
    out = cli.parse_args().out
    data = evidence()
    rows = list(audit(data))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "frequency.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    files = scan()
    print("历史文件", len(files), "疑似低频", [str(p) for p, state in files.items() if state == SUSPECT])
    print("发布参数", Counter(r["historical"] for r in rows))
    for r in rows:
        if r["review"]:
            print(r["slot"], r["change_pct"], "%", "接近 1.31" if r["near_1500"] else "")
    print(table(paired(data)))
    print(table(branches(data)))


if __name__ == "__main__":
    main()
