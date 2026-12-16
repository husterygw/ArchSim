"""Offline identification using isolated probes only. All service times are ns."""

from dataclasses import asdict
from pathlib import Path
from statistics import median

from arch_sim.core.codec import digest, load
from arch_sim.hardware import load_device

RAW = Path("data/raw/b200/fixed")


def build(src):
    raw = {n: load(RAW / (n + ".json")) for n in ("controls", "detached", "visitor", "pressure")}
    c = raw["controls"]
    det = raw["detached"]["results"]
    visit = raw["visitor"]
    pressure = raw["pressure"]
    copies = load(src / "copy.json")
    for gpu in [c["start"], c["end"], raw["detached"]["device"], visit["start"], pressure["start"]]:
        if gpu["uuid"] != c["start"]["uuid"] or "B200" not in gpu["name"]:
            raise ValueError("wrong calibration device")

    def curve(key, idx=-1):
        return copies[key]["points"][idx][1]

    checks = []

    def line(name, t, x0, x1, check):
        slope = (t[x1] - t[x0]) / (x1 - x0)
        base = t[x0] - slope * x0
        checks.append({"probe": name, "actual_ns": t[check], "estimated_ns": base + slope * check})
        return base, slope

    def local(m):
        return median(
            line(
                f"local.{m}.{b}",
                {x["steps"]: median(x["ns"]) for x in c["local"] if x["mode"] == m and x["blocks"] == b},
                32,
                160,
                96,
            )[1]
            for b in (1, 32, 148)
        )

    def samples(key, mode, blocks, **tags):
        logic = {}
        for row in c[key]:
            j = row["job"]
            if (
                j["mode"] != mode
                or j.get("clusters", j["n"] // 64) != blocks
                or any(j[k] != v for k, v in tags.items())
            ):
                continue
            if not row["correct"]:
                raise ValueError("failed control")
            n = j["steps"] if "steps" in j else j["k"] // 64
            logic[n] = 1000 * median(row["samples_us"])
        return logic

    def grouped(mode):
        return median(
            line("grouped." + mode + str(b), samples("grouped", mode, b), 1, 32, 8)[1] for b in (1, 32, 148)
        )

    mma = grouped("mma")
    # Burst repeats four MMA groups before the same commit.
    tc = (grouped("burst") - mma) / 3

    def time(mode, count=1, mapping="lookup", cache="hot"):
        return 1000 * median(
            next(
                x["samples_us"]
                for x in visit["visits"]
                if x["job"]["mode"] == mode
                and x["job"]["mapping"] == mapping
                and x["job"]["cache"] == cache
                and x["job"]["hist"].count(",") + 1 == count
            )
        )

    act = visit["activation"]
    act0, step = line("activation", {int(k): median(v) for k, v in act.items()}, 4096, 4194304, 1048576)
    p = {
        "tc_ns": tc,
        "exp2_ns": local(1) / 512,
        "alu_ns": local(4) / 512,
        "write_bytes_ns": 2048 / local(3),
        "l2_bytes_ns": curve("tma.32768.q3.hot"),
        "hbm_bytes_ns": curve("tma.32768.q3.stream"),
        "cp_latency": 16384 / curve("cp_async.16384.q1.hot", 0),
        "cp_miss": 16384 / curve("cp_async.16384.q1.stream", 0) - 16384 / curve("cp_async.16384.q1.hot", 0),
        "act_launch": act0,
        "act_step": step,
        "launch": time("idle"),
        "cold": time("idle", cache="cold") - time("idle"),
        "visit": (time("idle", 32) - time("idle")) / 31,
        "lookup": (time("lookup", 32) - time("lookup", 32, "indexed")) / (32 * 5),
        "grouped_wait": mma - tc,
        "grouped_issue": max(0, grouped("ring") - mma),
        "grouped_readout": time("output") - time("lookup"),
    }
    fp = {}
    for s in (2, 3):
        prefix = f"s{s}_"
        fixed = f"fixed{s}"
        manifest = c[fixed][0]["manifest"]
        fp[f"s{s}"] = [
            manifest[k] for k in ("threads", "registers_per_thread", "smem_bytes", "tmem_columns")
        ]

        def ring(mode, stages=s):
            return median(
                line(
                    f"ring.{stages}.{mode}.{b}",
                    samples("ring", mode, b, stages=stages, repeat=1),
                    8,
                    48,
                    24,
                )[1]
                for b in (1, 32, 148)
            )

        resident = ring("mma")
        p[prefix + "wait"] = resident - tc
        p[prefix + "issue"] = max(0, ring("joint") - resident)
        p[prefix + "ready"] = curve(f"first_ready.s{s}.hot")
        ring("copy")
        p[prefix + "miss"] = curve(f"first_ready.s{s}.cold") - curve(f"first_ready.s{s}.hot")
        p[prefix + "setup"] = median(samples(fixed, "skeleton", 32).values())

    # Decompose a CTA reservation from the launch paid once per grid.
    def skeleton(s, blocks, cache="hot"):
        return 1000 * median(
            next(
                r["samples_us"]
                for r in pressure[str(s)]
                if r["job"]["mode"] == "skeleton"
                and r["job"]["clusters"] == blocks
                and r["job"]["cache"] == cache
            )
        )

    p["reserve"] = median(
        line(f"skeleton.{s}", {n: skeleton(s, n * 148) for n in (1, 2, 4)}, 1, 4, 2)[1] for s in (2, 3)
    )
    p["masked_store"] = median(
        1000
        * median(
            next(
                r["samples_us"]
                for r in pressure[str(s)]
                if r["job"]["mode"] == "store" and r["job"]["m"] == 1
            )
        )
        - samples(f"fixed{s}", "epilogue", 1)[1]
        for s in (2, 3)
    )
    p["readout"] = (
        median(
            samples("fixed2", "epilogue", b)[1] - samples("fixed2", "skeleton", b)[1] for b in (1, 32, 148)
        )
        - mma
    )
    p["scalar_store"] = samples("fixed2", "store", 1)[1] - samples("fixed2", "epilogue", 1)[1]
    visitor = visit["visits"][0]
    fp["grouped"] = [128, visitor["registers"], visitor["smem_bytes"], 64]
    for route in ("prefill", "decode"):
        t = c["footprint"][route].split()
        fp[route] = [int(t[7]), int(t[8]), int(t[9]) + int(t[10]), 512]
    for route in ("prefill", "decode", "wide"):
        terms = {}
        for role in ("pipe", "common", "stats"):
            controls = []
            for b in (1, 32, 148):
                key = f"{route}.{role}.{b}"
                times = {n: median(det[key + f".{n}"]) * 1000 for n in (4, 8, 16)}
                controls.append(line(key, times, 4, 16, 8))
            terms[role] = tuple(map(median, zip(*controls, strict=True)))
        # Stats lacks PV. Its marginal change from common identifies exposed
        # online work. Pipe lacks normalization. Keep the common handoff once.
        prefix = route + "_"
        if route != "wide":
            p[prefix + "setup"] = terms["pipe"][0]
            p[prefix + "barrier"] = max(0, terms["common"][1] - (4 if route == "prefill" else 2) * tc)
            p[prefix + "pv_sync"] = max(0, terms["pipe"][1] - terms["common"][1])
        p[prefix + "online"] = max(0, terms["stats"][1] - terms["common"][1])
    if min(p.values()) < 0:
        raise ValueError("nonphysical probe result")
    doc = {
        "schema": "b200.fixed.native.1",
        "device": asdict(load_device()),
        "params": p,
        "footprints": fp,
        "sources": {k: digest(x) for k, x in raw.items()} | {"copy": digest(copies)},
        "protocol": "fixed BF16 graph, local B200 only",
        "status": "diagnostic",
    }
    return dict(doc, profile_id=digest(doc))
