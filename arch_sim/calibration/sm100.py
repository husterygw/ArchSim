"""Offline component construction and grouped holdout checks for B200."""

import csv
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from arch_sim.core.codec import digest, load, save
from arch_sim.core.validate import require
from arch_sim.hardware import load_device

PINS = {
    "gemm": "ee974c3f0c87e58142f8e96a6f4684f8f6e40d57",
    "attention": "5254f7ab2547981c90c1e76b24d6920c94cb3da7",
    "moe": "ff0792b766dd6f149b13488c6ecf032db140646b",
}


def stats(samples):
    a = np.asarray(samples, dtype=float)
    require(len(a) >= 7 and np.all(np.isfinite(a)) and np.all(a > 0), "invalid measurement windows")
    p10, m, p90 = np.percentile(a, [10, 50, 90])
    return {
        "n": len(a),
        "median": float(m),
        "p10": float(p10),
        "p90": float(p90),
        "mad": float(np.median(abs(a - m))),
    }


def errors(rows):
    if not rows:
        return {"cases": 0, "status": "diagnostic"}
    a = [abs(r["predicted"] / r["observed"] - 1) * 100 for r in rows]
    m, t = map(float, np.percentile(a, [50, 90]))
    return {
        "cases": len(a),
        "p50_ape": m,
        "p90_ape": t,
        "status": "validated" if m <= 10 and t <= 20 else "diagnostic",
    }


class Study:
    def __init__(self):
        self.components = defaultdict(dict)
        self.samples = []
        self.checks = []
        self.splits = {}
        self.ids = set()

    def curve(self, component, key, axis, unit, groups, test, raw, scope):
        require(key not in self.ids, "duplicate scope")
        self.ids.add(key)
        train = sorted(set(groups) - set(test))
        require(train and set(test) <= set(groups), "incomplete split")
        points = []
        checks = []
        for x in train + sorted(test):
            s = stats(groups[x])
            self.samples.append(dict(id=key, x=x, **s))
            if x in train:
                points.append([x, s["median"]])
            else:
                require(train[0] < x < train[-1], "holdout would extrapolate")
                predicted = float(np.interp(x, *zip(*points)))
                checks.append(
                    {"id": key, "x": x, "observed": s["median"], "predicted": predicted, "unit": unit}
                )
        self.checks.extend(checks)
        self.splits[key] = {"train": train, "holdout": sorted(test)}
        result = errors(checks)
        self.components[component][key] = {
            "unit": unit,
            "axis": axis,
            "scope": scope,
            "points": points,
            "evidence": "measured",
            "sources": raw,
            "interpolation": "linear within sampled range",
            "status": result["status"],
        }
        return result


def transports(study, raw):
    grouped = defaultdict(lambda: defaultdict(list))
    origins = defaultdict(set)
    windows = set()
    train = ("transport/kv", "transport/ready", "axes/train")
    for file in (*train, "axes/holdout"):
        for r in load(raw / (file + ".json")):
            tier = "stream" if r["streaming"] else "hot"
            key = f"{r['transport']}.{r['packet_bytes']}.q{r['outstanding']}.{tier}"
            b = r["blocks"]
            require(b in ((1, 8, 32, 148) if file in train else (4, 16, 64)), "transport split leak")
            token = key, b, r["window"]
            require(token not in windows, "duplicate window")
            windows.add(token)
            grouped[key][b].append(r["bytes_per_us"] / 1000)
            if file in train:
                origins[key].add(file + ".json")
    require(len(grouped) == 20, "transport grid incomplete")
    study.initial = {}
    for key, g in grouped.items():
        require(set(g) == {1, 4, 8, 16, 32, 64, 148}, "missing transport group")
        test = [4, 16, 64]
        if key.startswith("tma.32768.q3."):
            # Keep the failed branch auditable. Old test points are never used as calibration.
            first = Study()
            initial = first.curve(
                "copy", key, "probe_blocks", "byte/ns", g, test, sorted(origins[key]), "initial"
            )
            study.initial[key] = dict(**initial, checks=first.checks)
            for x in test:
                del g[x]
            for r in load(raw / "mixed/neighborhood.json"):
                if r["transport"] == "tma" and int(r["streaming"]) == int(key.endswith(".stream")):
                    require(
                        int(r["packet_bytes"]) == 32768 and int(r["outstanding"]) == 3, "wrong TMA protocol"
                    )
                    g[int(r["blocks"])].append(float(r["bytes_per_us"]) / 1000)
            test = [48, 56, 72, 96, 112]
            require(set(g) == {1, 8, 32, 80, 148, *test}, "unexpected calibration points")
            origins[key].add("mixed/neighborhood.json")
        study.curve(
            "copy",
            key,
            "probe_blocks",
            "byte/ns",
            g,
            test,
            sorted(origins[key]),
            "device aggregate, 64 transfers/CTA; aligned hot or rotating 512MiB; queue slots are fixed per CTA",
        )
    traces = defaultdict(list)
    for r in load(raw / "axes/first_ready.json"):
        fields = r["job"].split()
        key = (
            "first_ready.s"
            + fields[fields.index("--stages") + 1]
            + (".cold" if fields[-1] == "1" else ".hot")
        )
        traces[key].append(r["trace_ns"][0][2])
    for key, v in traces.items():
        study.curve(
            "copy",
            key,
            "probe_blocks",
            "ns",
            {1: v},
            [],
            ["axes/first_ready.json"],
            "CTA globaltimer entry to first ready including ring priming; 24576 bytes/step",
        )


def stream(study, raw):
    g = defaultdict(lambda: defaultdict(list))
    rotation = defaultdict(list)
    for r in load(raw / "transport/memory.json"):
        mib, b, mode = r["mib"], r["blocks"], r["mode"]
        if mib in (16, 512):
            key = ["read", "write", "copy"][mode] + "." + str(mib) + "MiB"
            g[key][b].append(mib * 1048576 * (2 if mode == 2 else 1) / (r["us"] * 1000))
        else:
            rotation[mib, r["banks"]].append(r["us"])
    for key, rows in g.items():
        study.curve(
            "memory",
            key,
            "probe_blocks",
            "byte/ns",
            rows,
            [222, 444],
            ["transport/memory.json"],
            "device aggregate, 256 threads, contiguous 16B/lane, event window includes launch and check sink",
        )
    return [dict(mib=m, banks=b, **stats(v)) for (m, b), v in rotation.items()]


def kernels(study, raw):
    groups = defaultdict(dict)
    footprints = {}
    for file in ("transport/fixed", "axes/batch", "transport/ring", "transport/control"):
        for r in load(raw / (file + ".json")):
            require(r["correct"], "probe correctness failed")
            job = r["job"]
            mode = job["mode"]
            b = job.get("clusters", job.get("blocks", r.get("grid")))
            steps = job.get("rounds", job.get("steps"))
            family = file.split("/")[1]
            if "manifest" in r:
                require(r["manifest"]["grid_clusters"] == b, "launch mismatch")
                footprints[f"{mode}.{b}"] = r["manifest"]
            if family == "ring":
                component = "mixed"
                key = f"ring.{mode}.s{job['stages']}.{b}"
            elif mode in ("mma", "independent"):
                component = "tensor"
                key = f"{mode}.batch{job['batch']}.{b}"
            else:
                component = "local" if mode in ("epilogue", "store", "alloc_free") else "sync"
                key = f"{mode}.{b}"
            rows = groups[component, key, file]
            require(steps not in rows, "repeated shape")
            rows[steps] = [s * 1000 for s in r["samples_us"]]
    for (component, key, file), rows in groups.items():
        # Quantities include dispatch, setup and teardown. No decomposition into guessed efficiencies.
        hold = [] if key.startswith("empty.") else [32, 64]
        scope = "CUDA Graph event ns/launch, " + key + "; matched probe only"
        if key.startswith("store.148"):
            scope += "; CTAs overlap one output allocation; not a general store service"
        study.curve(
            component,
            key,
            "rounds" if file.endswith("control") else "steps",
            "ns",
            rows,
            hold,
            [file + ".json"],
            scope,
        )
        study.components[component][key]["evidence"] = "inferred_composite"
        if key == "store.148":
            study.components[component][key]["status"] = "diagnostic"
    return footprints


def imported(folder, study):
    sources = {}
    for k, pin in PINS.items():
        data = load(folder / (k + ".json"))
        require(
            data.pop("content_id") == digest(data) and data["commit"] == pin and data["source"] == k,
            "import mismatch",
        )
        sources[k] = data
    g, m, a = (sources[k] for k in ("gemm", "moe", "attention"))
    shared = [
        name for name in ("l2", "hbm") if g["memory"]["bandwidth"][name] == m["memory"]["bandwidth"][name]
    ]
    require(len(shared) == 2, "check bandwidth lineage")
    comparisons = []
    for axis in ("bandwidth", "ready"):
        rows = defaultdict(list)
        for r in a[axis]:
            key = f"{r['transport']}.{r['packet_bytes']}.q{r['outstanding']}." + (
                "stream" if int(r["streaming"]) else "hot"
            )
            rows[key, int(r["blocks"])].append(float(r["bytes_per_us"]) / 1000)
        for (key, b), values in rows.items():
            points = study.components["copy"][key]["points"]
            comparisons.append(
                {
                    "id": key,
                    "x": b,
                    "observed": stats(values)["median"],
                    "predicted": float(np.interp(b, *zip(*points))),
                }
            )
    return {
        "sources": {
            k: {"commit": v["commit"], "files": v["files"], "protocol": v["protocol"]}
            for k, v in sources.items()
        },
        "gemm_moe_common_bandwidth": shared,
        "independent_sources_for_shared_curves": 1,
        "attention_archived_holdout": errors(comparisons),
        "archived_cases": comparisons,
        "note": "imported geometry, pressure proxies, finite kernel and retention curves remain scoped references",
    }


def mixed(raw):
    cases = defaultdict(lambda: defaultdict(list))
    for r in load(raw / "mixed/mixed.json"):
        cases[int(r["ctas"]), int(r["steps"])][int(r["mask"])].append(float(r["us"]))
    checks = []
    for (ctas, steps), groups in cases.items():
        require(set(groups) == set(range(1, 8)), "missing warp roles")
        m = {mask: stats(v)["median"] for mask, v in groups.items()}
        for mask in (3, 5, 6, 7):
            checks.append(
                {
                    "ctas": ctas,
                    "steps": steps,
                    "mask": mask,
                    "observed": m[mask],
                    "predicted": max(m[i] for i in (1, 2, 4) if i & mask),
                }
            )
    return {
        "method": "max of matching isolated medians; warp mma.sync/exp2/stream, not tcgen05",
        "by_mask": {str(mask): errors([x for x in checks if x["mask"] == mask]) for mask in (3, 5, 6, 7)},
        "checks": checks,
    }


def check_units(columns, units):
    names = dict(zip(columns, units, strict=True))
    require(
        names["dram__bytes_read.sum"] == names["dram__bytes_write.sum"] == "byte"
        and names["lts__t_sectors_op_read.sum"] == "sector",
        "NCU measurement unit mismatch",
    )


def counters(raw):
    rows = []
    for banks in (1, 4):
        with (raw / f"transport/counter_{banks}.csv").open() as f:
            headers, units, data = csv.reader(x for x in f if x.startswith('"'))
        check_units(headers, units)
        values = dict(zip(headers, data, strict=True))
        rows.append(
            dict(
                banks=banks,
                **{
                    k: int(values[k])
                    for k in ["dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sectors_op_read.sum"]
                },
            )
        )
    return rows


def inventory(raw, footprints):
    device = asdict(load_device())
    evidence = load(raw / "transport/device.json")
    require(
        (evidence["sm_count"], evidence["l2_bytes"], evidence["compute_major"], evidence["compute_minor"])
        == (device["sm_count"], device["l2_bytes"], 10, 0),
        "mismatched B200 inventory",
    )
    for pool, attr in [
        ("cta", "max_blocks_per_sm"),
        ("rf", "registers_per_sm"),
        ("threads", "max_threads_per_sm"),
        ("smem", "smem_per_sm"),
    ]:
        require(device["pools"]["sm." + pool]["capacity"] == evidence[attr], "capacity mismatch")
    env = load(raw / "transport/environment.json")
    require(env["pins"] == PINS, "mismatched probe source")
    for folder in ("axes", "mixed", "counters"):
        require(
            load(raw / folder / "environment.json")["start"]["uuid"] == env["start"]["uuid"], "GPU mismatch"
        )
    cluster = load(raw / "axes/cluster.json")
    ids = cluster["sm_ids"]
    require(
        len(ids) == 148 and all(a != b for a, b in zip(ids[::2], ids[1::2])), "cluster placement failed"
    )
    return device, {
        "cluster": cluster,
        "footprints": footprints,
        "inventory": evidence,
        "scope": "occupancy limit for 2-CTA placement probe only; fixed footprints from compiled manifests",
    }


def build(raw, imports, out):
    raw, imports, out = map(Path, (raw, imports, out))
    study = Study()
    transports(study, raw)
    rotation = stream(study, raw)
    footprints = kernels(study, raw)
    device, resources = inventory(raw, footprints)
    external = imported(imports, study)
    warps = mixed(raw)
    split = study.splits
    summary = {
        name: errors([x for x in study.checks if x["id"] in curves])
        for name, curves in study.components.items()
    }
    summary["all"] = errors(study.checks)
    evidence = {
        str(p.relative_to(raw)): sha256(p.read_bytes()).hexdigest()
        for folder in ("transport", "axes", "mixed", "counters")
        for p in sorted((raw / folder).iterdir())
        if p.is_file()
    }
    sweep = load(raw / "counters/results.json")
    with (raw / "counters/counters.csv").open() as f:
        columns, units, *rows = csv.reader(x for x in f if x.startswith('"'))
    check_units(columns, units)
    require(len(rows) == len(sweep) == 16, "incomplete NCU sweep")
    for row, case in zip(rows, sweep):
        recorded = dict(zip(columns, row, strict=True))
        require(all(int(recorded[k]) == case[k] for k in case if k.endswith(".sum")), "counter mismatch")
    counter_pair = counters(raw)
    parts = {
        "device.json": device,
        "evidence/inventory.json": resources,
        "evidence/imported.json": external,
        "evidence/raw.json": evidence,
        "evidence/split.json": split,
        "protocols/memory.json": {
            "cold": "empty session",
            "hot": "prime actual regions",
            "warm": "replay same session",
            "rotating": "change bank allocation ID",
            "streaming": "lookup without allocation",
            "granule_bytes": 32,
            "write_policy": "write-back, partial RFO",
            "eviction": "fully associative LRU",
        },
    }
    parts.update({f"primitives/{k}.json": v for k, v in study.components.items()})
    unavailable = [
        k for rows in study.components.values() for k, v in rows.items() if v["status"] != "validated"
    ]
    body = {
        "schema": 1,
        "arch": "sm100",
        "sku": "b200",
        "components": {k: digest(v) for k, v in parts.items()},
        "reference_envelope": {"l2": "tma.32768.q3.hot", "hbm": "tma.32768.q3.stream"},
        "scope": "diagnostic only; explicit C1 traffic and measured probe shapes",
        "diagnostic_only": sorted(unavailable),
    }
    require(len(study.checks) == 148 and len(warps["checks"]) == 40, "incomplete validation grid")
    manifest = dict(body, profile_id=digest(body))
    if (out / "manifest.json").exists() and load(out / "manifest.json") != manifest:
        raise ValueError("choose a new release directory for a different manifest")
    for filename, value in parts.items():
        save(out / filename, value)
    save(out / "manifest.json", manifest)
    return {
        "profile_id": manifest["profile_id"],
        "summary": summary,
        "released_checks": errors([x for x in study.checks if x["id"] not in unavailable]),
        "warp_summary": errors(warps["checks"]),
        "diagnostic_only": sorted(unavailable),
        "checks": study.checks,
        "windows": study.samples,
        "initial_tma": study.initial,
        "warp_roles": warps,
        "imported_attention": external["attention_archived_holdout"],
        "cache_rotation": rotation,
        "hardware_counters": counter_pair,
        "counter_sweep": sweep,
    }
