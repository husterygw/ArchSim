"""BF16 cuBLAS launch geometry. The selector uses no measured operator latencies."""

import numpy as np

from arch_sim.core.errors import MissingEvidence, Unsupported
from arch_sim.core.physical import streaming_miss
from arch_sim.core.scaling import DeviceScaling
from arch_sim.hardware.arch.sm100.allocation import allocate
from arch_sim.hardware.arch.sm100.instructions import MAX_CLUSTER_SIZE
from arch_sim.hardware.registry import source_spec


def band(shape):
    return tuple((x - 1).bit_length() for x in shape)


class Schedules:
    def __init__(self, bank):
        self.templates = bank["templates"]
        self.records = {
            (m, n, k): (i, split, blocks) for n, k, rows in bank["records"] for m, i, split, blocks in rows
        }
        self.pairs = {(i, s) for i, s, _ in self.records.values()}
        choices = {}
        regions = {}
        for shape, (i, split, _) in self.records.items():
            name, dims, _, _, _ = self.templates[i]
            if name.startswith("nvjet"):
                key = (*dims, split, self.templates[i][2])
                choices.setdefault(key, i)
                regions.setdefault(band(shape), set()).add(key)
        positions = {key: i for i, key in enumerate(choices)}
        self.regions = {
            b: np.array(sorted(positions[v] for v in candidates)) for b, candidates in regions.items()
        }
        self.bands = np.array(list(self.regions))
        self.grid = np.asarray(list(choices), dtype=np.int64).T
        self.indices = np.asarray(list(choices.values()))

    def prepare(self, device):
        legal = []
        for name, dims, _, footprint, _ in self.templates:
            try:
                allocate(name, footprint, device["resources"])
                legal.append(dims[3] * dims[4] <= min(device["num_sms"], MAX_CLUSTER_SIZE))
            except Unsupported:
                legal.append(False)
        return np.array(legal)


def supply(p, device, factor=1):
    scale = DeviceScaling.between(device, source_spec())
    r = scale.resources(device)
    copy = r["copy"] / scale.sms * factor
    return {
        "sm": device["num_sms"],
        "capacity": device["l2_capacity_bytes"],
        "tc1": p["tc1"] * r["bf16"],
        "tc2": p["tc2"] * r["bf16"],
        "overlap": p["overlap"],
        "launch": p["launch"],
        "issue": p["issue"] / copy,
        "drain": p["drain"] / copy,
        "tmem": p["tmem"] / scale.clock / factor,
        "ready": p["ready"] / copy,
        "cold": p["cold"] / copy,
        "packet": p["packet"] * copy,
        "l2": p["l2"] * r["l2"] * factor,
        "hbm_one": p["hbm_one"] * copy,
        "hbm": p["hbm"] * r["hbm"],
        "reduce_launch": p["reduce_launch"],
        "reduce_rate": p["reduce_rate"] * min(r["l2"], r["copy"]) * factor,
    }


def evaluate(shape, dims, r, blocks=None):
    """Scalar and vector search share the same padded issue and multicast accounting."""
    m, n, k = shape
    tn, tm, bk, cx, cy, group, split, depth = dims
    sm = r["sm"]
    cluster = cx * cy
    rows = (m - 1) // (tm * cy) + 1
    cols = (n - 1) // (tn * cx) + 1
    if blocks is None:
        blocks = rows * cols * cluster * split
    slots = sm // cluster * cluster
    waves = (blocks - 1) // slots + 1
    shard = ((k - 1) // (bk * split) + 1) * bk
    large = np.maximum(tn, tm)
    rate = np.where(group == 1, r["tc1"], r["tc2"])
    tensor = waves * (2 * tn * tm * shard) * sm / rate
    a, b = 2 * m * k, 2 * n * k
    out = np.where(split == 1, 2 * m * n, 4 * split * m * n)
    l2_bytes = a * cols + b * rows + out
    miss = streaming_miss(a + 6 * b + 4 * m * n, r["capacity"])
    active_miss = streaming_miss(a + b + 4 * m * n, r["capacity"])
    dram = b * miss + (a + out) * active_miss
    packet = 2 * bk * large * depth / 2
    copy = l2_bytes / (r["packet"] * packet / 16384 * blocks)
    l2 = l2_bytes / r["l2"]
    hbm = dram / np.minimum(blocks * r["hbm_one"], r["hbm"])
    # The K ring can only hide depth outstanding load/barrier sequences.
    ready = r["ready"] + (r["cold"] - r["ready"]) * miss
    refill = waves * np.maximum(0, shard // bk - depth) * ready / depth
    issue = waves * np.maximum(0, shard // bk - 1) * r["issue"]
    memory = np.maximum(np.maximum(copy, l2), np.maximum(hbm, np.maximum(issue, refill)))
    exposed = np.where(group == 2, 1 - r["overlap"], 0) * np.minimum(tensor, memory)
    setup = r["launch"] + waves * (r["tmem"] + r["drain"] + ready)
    reduce = np.where(split == 1, 0, r["reduce_launch"] + m * n * (4 * split + 2) / r["reduce_rate"])
    total = setup + np.maximum(memory, tensor) + exposed + reduce
    if np.ndim(tn):
        return total
    stages = {
        "fill_drain": {"setup": float(setup)},
        "mainloop": {
            "issue": float(issue),
            "refill": float(refill),
            "tensor": float(tensor),
            "copy": float(copy),
            "l2": float(l2),
            "hbm": float(hbm),
        },
        "exposed": {"dependency": float(exposed)},
        "split_reduce": {"reduction": float(reduce)},
    }
    return stages, {
        "tile": [tm, tn, bk],
        "cluster": [cx, cy],
        "cta_group": group,
        "split_k": split,
        "waves": waves,
        "ctas": blocks,
        "issued_flops": 2 * tn * tm * shard * blocks,
        "l2_bytes": int(l2_bytes),
        "dram_bytes": float(dram),
        "miss_fraction": miss,
    }


def choose(shape, bank, r, legal, scratch_bytes):
    bk, split = bank.grid[2], bank.grid[6]
    k = shape[2]
    mask = legal[bank.indices] & ((split - 1) * bk < k)
    mask &= (split == 1) | (split <= scratch_bytes // (4 * shape[0] * shape[1]))
    if not mask.any():
        raise MissingEvidence("no legal BF16 template")
    # Within a power-of-two shape region, consider software-observed schedules
    # only. This prevents a global oracle from inventing optimistic tile choices.
    b = band(shape)
    pool = bank.regions.get(b)
    if pool is None:
        nearest = np.abs(bank.bands - b).sum(axis=1).argmin()
        pool = bank.regions[tuple(bank.bands[nearest])]
    pool = pool[mask[pool]]
    if not pool.size:
        pool = np.flatnonzero(mask)
    costs = evaluate(shape, bank.grid[:, pool], r)
    j = int(pool[np.argmin(costs)])
    return int(bank.indices[j]), int(split[j]), None
