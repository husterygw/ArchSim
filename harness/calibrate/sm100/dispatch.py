"""Compile observed dispatch metadata. Inputs contain no measured durations."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("data/raw/b200")


def linear():
    with gzip.open(ROOT / "production/linear_dispatch.json.gz") as stream:
        catalog = json.load(stream)
    groups = defaultdict(dict)
    for n, k, m, match in catalog.pop("observations"):
        group = groups[n, k]
        if m in group or match not in (0, 1):
            raise ValueError("Invalid Linear route witness")
        group[m] = match
    catalog["groups"] = [
        [n, k, sorted(ms), sorted(m for m in ms if ms[m])] for (n, k), ms in sorted(groups.items())
    ]
    catalog["bf16"] = schedules()
    return catalog


def schedules():
    """Compile cuBLAS launch witnesses, independent of validation and operator times."""
    import math
    import re

    from arch_sim.hardware.arch.sm100.allocation import allocate
    from arch_sim.hardware.registry import source_spec

    with gzip.open(ROOT / "production/linear_kernels.json.gz") as f:
        raw = json.load(f)
    templates = []
    for name, block, regs, shared, reducer in raw["templates"]:
        match = re.fullmatch(
            r"nvjet_sm100_tst_(\d+)x(\d+)_(\d+)x(\d+)_(\d+)x(\d+)(_2cta)?_([hv])_bz(_splitK)?_(TNT|TNN)",
            name,
        )
        if match:
            tn, tm, bk, depth, cx, cy = map(int, match.groups()[:6])
            group = 2 if match[7] else 1
            if bool(match[9]) != bool(reducer):
                raise ValueError("missing Split-K reducer")
        else:
            match = re.search(r"bf16_(\d+)x(\d+)_(\d+)x(\d+)_tn_align", name)
            if not match or "cutlass::Kernel2" not in name:
                raise ValueError(name)
            tm, tn, bk, depth = map(int, match.groups())
            cx = cy = group = 1
        footprint = [math.prod(block), regs, shared, 512 if name.startswith("nvjet") else 0]
        allocate(name, footprint, source_spec()["resources"])
        templates.append([name, [tn, tm, bk, cx, cy, group], depth, footprint, reducer])
    groups = defaultdict(list)
    for m, n, k, i, grid in raw["rows"]:
        name, (tn, tm, bk, cx, cy, _), _, _, reducer = templates[i]
        base = math.ceil(n / (tn * cx)) * math.ceil(m / (tm * cy)) * cx * cy
        split, extra = divmod(math.prod(grid), base)
        if name.startswith("nvjet") and (extra or (split > 1) != bool(reducer)):
            raise ValueError("inconsistent NVJet grid")
        groups[n, k].append([m, i, split if reducer else 1, math.prod(grid)])
    return {"templates": templates, "records": [[n, k, rows] for (n, k), rows in sorted(groups.items())]}


def linear_services(base):
    """Endpoint rates and intercepts from independent matrix and copy probes."""
    from arch_sim.core.codec import load

    root = Path("data/sources/production")
    memory = load(root / "memory.json")
    tensor = load(root / "tensor_bf16.json")
    library = load(root / "bf16_library.json")
    packet = memory["l2_packet_bandwidth"]
    hbm = memory["bandwidth"]["hbm"]["bytes_per_us"]
    return {
        "tc1": tensor["by_cta_group"]["1"]["flops_per_us"][-1],
        "tc2": tensor["by_cta_group"]["2"]["flops_per_us"][-1],
        "overlap": tensor["by_cta_group"]["2"]["overlap"][-1],
        "tmem": tensor["tmem_us"],
        "launch": library["launch_us"],
        "issue": base["params"]["s2_issue"] / 1000,
        "drain": library["epilogue_us"],
        "reduce_launch": library["split_k"]["reduction"]["2"]["32"],
        "reduce_rate": library["split_k"]["reduce_bytes_per_us"],
        "ready": memory["tma_ready_us"]["l2"],
        "cold": memory["tma_ready_us"]["hbm"],
        "packet": packet["bytes_per_us_per_cta"]["16384"],
        "l2": packet["saturation_bytes_per_us"],
        "hbm_one": hbm[1],
        "hbm": hbm[-1],
    }
