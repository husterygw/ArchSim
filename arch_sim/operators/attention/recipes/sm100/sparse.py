"""Prepared FlashMLA sparse row cluster, fixed K/V width and two score slots."""

import numpy as np


class Sparse:
    def indices(self, row, i):
        return [(("indices", "a", row, i), 1024)]

    def warm(self, tasks):
        for row, ids in tasks:
            yield ("query", "a", row), 128 * 1152
        for j in np.unique(np.concatenate([ids for _, ids in tasks])):
            yield ("latent", "kv", int(j)), 1152

    def execute(self, port, task, t):
        row, ids = task
        s = port.s
        ratio = 576 / (576 + 512)
        shell = s["sparse_shell"]
        query, miss = port.read(t, [(("query", "a", row), 128 * 1152)])
        first_k = (
            1152 * 128 / min(s["gather_bytes_ns"], port.rt.rate["l2"] / (port.rt.engine.hw.sm_count // 2))
        )
        exposed = max(0, s["sparse_fill"] - first_k - s["sparse_tile"])
        # Query access is streaming beyond L2. The first dependent staging
        # barrier can overlap the transfer, not the first consumer.
        query = max(query, port.phase("copy", t, s["ready_ns"] + miss * s["miss_ns"]))
        now = yield port.phase("tmem", query, ratio * shell + exposed)
        score = [0.0, 0.0]
        values = [0.0, 0.0]
        steps = (len(ids) + 127) // 128
        last = now
        for i in range(steps + 1):
            if i < steps:
                chunk = ids[i * 128 : (i + 1) * 128]
                size = len(chunk)
                # K and V are views of the same values, V omits the last 64 channels.
                keys = [(("latent", "kv", j), 1152) for j in chunk.tolist()]
                indices, _ = port.read(now, self.indices(row, i))
                # Indirect addresses become visible after the index load completes.
                indices = yield max(indices, port.phase("copy", now, s["ready_ns"], i))
                kt, _ = port.read(indices, keys)
                vt, _ = port.read(indices, ((key, 1024) for key, _ in keys))
                gaps = np.flatnonzero(np.diff(chunk) != 1)
                scattered = len(set(gaps[gaps % 32 != 31] // 32)) / ((size + 31) // 32)
                kt = max(
                    kt, indices + 1152 * size / s["gather_bytes_ns"] * (1 + scattered * s["layout_extra"])
                )
                values[i % 2] = max(vt, indices + 1024 * size / s["gather_bytes_ns"])
                port.span("gather_k", indices, kt, i)
                port.span("gather_v", indices, values[i % 2], i)
                start = max(kt, last)
                last = port.phase("tensor", start, ratio * s["sparse_tile"], i)
                score[i % 2] = port.phase("sfu", last, 128 * 128 / s["scores_ns"], i)
                next_issue = start + (last - start) * 192 / 576
            if i:
                j = (i - 1) % 2
                begin = max(last, values[j], score[j])
                last = port.phase("tensor", begin, (1 - ratio) * s["sparse_tile"], i - 1)
                next_issue = max(next_issue, begin)
            if i < steps:
                now = yield next_issue
        finish = yield port.phase("tmem", last, (1 - ratio) * shell)
        return port.store(finish, ("out", "x", row), 128 * 1032, 128 * 1032, scalar=False)


class PhysicalSparse(Sparse):
    """Replay the preceding graph's last touches, including auxiliary buffers."""

    def __init__(self, rows, pages, cache):
        self.rows = rows
        self.metadata = 32 * ((pages * 4 + rows * 4 + 31) // 32)
        self.cache = cache

    def warm(self, tasks):
        if self.cache == "cold":
            return
        # Last occurrence in a preceding row sweep determines the LRU order.
        ordered = {("logical", "a"): (self.rows * 8192, False), ("metadata", "a"): (self.metadata, False)}
        for row, _ in tasks:
            for i in range(16):
                ordered["mapped", "a", row, i] = (512, True)
        # Only the last use of each latent slot can survive warmup.
        seen = set()
        last = {}
        for row, ids in reversed(tasks):
            latest = []
            for slot in reversed(ids.tolist()):
                if slot not in seen:
                    seen.add(slot)
                    latest.append(slot)
            last[row] = latest
        for row, ids in tasks:
            ordered["query", "a", row] = (128 * 1152, False)
            for i in range((len(ids) + 127) // 128):
                key = ("mapped", "a", row, i)
                ordered[key] = ordered.pop(key)
            for slot in reversed(last[row]):
                ordered["latent", "kv", slot] = (1152, False)
            ordered["out", "x", row] = (128 * 1032, True)
        if self.cache == "pressure":
            ordered["pressure", "x"] = (32 << 20, False)
        for key, (size, dirty) in ordered.items():
            yield key, size, dirty

    def mapping(self, port, t, minimum):
        # Materialize the full padded int32 tensor once. Each half of the
        # cluster later reads the same 128 physical indices for a valid tile.
        ready, _ = port.read(t, [(("metadata", "a"), self.metadata), (("logical", "a"), 8192 * self.rows)])
        end = ready
        for row in range(self.rows):
            for i in range(16):
                end = max(end, port.store(ready, ("mapped", "a", row, i), 512, 512, scalar=False))
        return port.phase("mapping", t, max(minimum, end - t))

    def indices(self, row, i):
        return [(("mapped", "a", row, i), 512)] * 2
