"""C1 fully associative region cache. Half-open runs avoid per-sector objects."""

from collections import Counter
from dataclasses import dataclass, field

from arch_sim.core.validate import integer, require


def union(spans):
    result = []
    for lo, hi in sorted(spans):
        if result and lo <= result[-1][1]:
            result[-1] = (result[-1][0], max(hi, result[-1][1]))
        else:
            result.append((lo, hi))
    return result


def size(ranges):
    return sum(end - start for start, end in ranges)


def subtract(ranges, covered):
    """Subtract sorted, nonintersecting ranges in linear time."""
    result = []
    i = 0
    for start, end in ranges:
        while i < len(covered) and covered[i][1] <= start:
            i += 1
        j = i
        while j < len(covered) and covered[j][0] < end:
            lo, hi = covered[j]
            if start < lo:
                result.append((start, lo))
            start = max(start, hi)
            j += 1
        if start < end:
            result.append((start, end))
    return result


class RegionCache:
    """LRU order is oldest first. The cache contains clean and dirty byte runs."""

    def __init__(self, capacity, granule, entries=()):
        integer(granule)
        require(granule & (granule - 1) == 0, "granule must be a power of two")
        self.granule = granule
        self.capacity = integer(capacity, 0) // granule * granule
        self.entries = list(entries)
        self.used = sum(hi - lo for _, lo, hi, _ in self.entries)

    def dirty(self):
        return sum(hi - lo for _, lo, hi, dirty in self.entries if dirty)

    def touch(self, addr, ranges, overwrite=False):
        """Refresh hits, preserving untouched fragments and their relative order."""
        kept = []
        touched = []
        for a, lo, hi, dirty in self.entries:
            if a != addr:
                kept.append((a, lo, hi, dirty))
                continue
            left = subtract([(lo, hi)], ranges)
            kept.extend((a, x, y, dirty) for x, y in left)
            touched.extend((a, x, y, dirty) for x, y in subtract([(lo, hi)], left))
        self.entries = kept if overwrite else kept + touched
        hits = sorted((x, y) for _, x, y, _ in touched)
        if overwrite:
            self.used -= size(hits)
        return subtract(ranges, hits)

    def insert(self, addr, ranges, dirty):
        # A store may overwrite an existing clean/dirty region. A fill never does.
        if dirty:
            self.touch(addr, ranges, overwrite=True)
        self.entries.extend((addr, x, y, dirty) for x, y in ranges)
        self.used += size(ranges)
        evicted = []
        while self.used > self.capacity:
            a, lo, hi, d = self.entries[0]
            cut = min(hi, lo + self.used - self.capacity)
            evicted.append((a, lo, cut, d))
            self.used -= cut - lo
            if cut == hi:
                self.entries.pop(0)
            else:
                self.entries[0] = (a, cut, hi, d)
        return evicted


@dataclass
class Transfer:
    addr: tuple
    ranges: list
    write: bool
    allocate: bool
    outstanding: set = field(default_factory=set)
    fills: list = field(default_factory=list)
    writeback: list = field(default_factory=list)


class MemoryRuntime:
    """Each access joins L2 delivery, any shared fills and any caused writebacks."""

    def __init__(self, cache):
        self.cache = cache
        self.jobs = {}
        self.pending = {}
        self.stats = Counter()
        self.initial_dirty = cache.dirty()
        self.initial_used = cache.used
        self.serial = 0

    def aligned_panels(self):
        from .panels import PanelStore

        return PanelStore(self.cache.capacity)

    def prepare(self, access, tensor):
        addr = (access.tensor.allocation_id, access.tensor.generation)
        q = self.cache.granule
        raw = union(
            (tensor.view_offset_bytes + x, tensor.view_offset_bytes + x + n) for x, n in access.spans
        )
        lines = union((x // q * q, (y + q - 1) // q * q) for x, y in raw)
        write = access.mode == "write"
        for job in self.jobs.values():
            if any(
                a == addr and size(subtract(lines, [(lo, hi)])) < size(lines) for a, lo, hi in job.writeback
            ):
                return None
            if (write or job.write) and addr == job.addr and subtract(lines, job.ranges) != lines:
                return None
        allocate = access.cache_policy == "c1" and size(lines) <= self.cache.capacity
        return Transfer(addr, lines, write, allocate), raw

    def start(self, key, access, prepared):
        job, raw = prepared
        self.jobs[key] = job
        addr = job.addr
        lines = job.ranges
        q = self.cache.granule
        count = self.stats
        tx = size(lines) if access.transaction_rule == "aligned" else sum(n for _, n in access.spans)
        count["transaction_bytes"] += tx
        count["l2_write_bytes" if job.write else "l2_read_bytes"] += tx
        count["lookups"] += size(lines) // q
        missing = self.cache.touch(addr, lines)
        count["cache_hits"] += (size(lines) - size(missing)) // q
        for token, (a, ranges) in self.pending.items():
            if a != addr:
                continue
            rest = subtract(missing, ranges)
            if rest != missing:
                count["pending_merges"] += (size(missing) - size(rest)) // q
                job.outstanding.add(token)
                missing = rest
        count["cache_misses"] += size(missing) // q
        actions = [self.request(key, "l2", tx)]
        if job.write:
            # Full overwrite does not need an old copy. Partial write allocates via RFO.
            full = union(
                (((lo + q - 1) // q) * q, (hi // q) * q) for lo, hi in raw if (lo + q - 1) // q < hi // q
            )
            missing = subtract(missing, full)
        if missing:
            job.fills = missing
            count["dram_fill_bytes"] += size(missing)
            token = self.request(key, "fill", size(missing))
            if job.allocate:
                self.pending[token[0]] = (addr, missing)
            actions.append(token)
        if not job.allocate:
            count["bypass_bytes"] += size(lines)
        return actions

    def request(self, parent, phase, n):
        self.serial += 1
        token = f"{parent}/mem{self.serial}"
        self.jobs[parent].outstanding.add(token)
        return token, parent, phase, n

    def install(self, key, ranges, dirty):
        job = self.jobs[key]
        before = self.cache.dirty()
        evicted = self.cache.insert(job.addr, ranges, dirty)
        self.stats["eviction_bytes"] += sum(hi - lo for _, lo, hi, _ in evicted)
        victims = [(a, lo, hi) for a, lo, hi, d in evicted if d]
        n = sum(hi - lo for _, lo, hi in victims)
        self.stats["dirty_added_bytes"] += self.cache.dirty() - before + n
        if n:
            job.writeback.extend(victims)
            self.stats["dram_writeback_bytes"] += n
            return [self.request(key, "writeback", n)]
        return []

    def complete(self, token, key, phase):
        actions = []
        done = []
        job = self.jobs[key]
        if phase == "fill":
            self.pending.pop(token, None)
            if job.allocate and not job.write:
                actions += self.install(key, job.fills, False)
        for k, j in list(self.jobs.items()):
            if token not in j.outstanding:
                continue
            j.outstanding.remove(token)
            if j.outstanding:
                continue
            if j.write and phase != "writeback":
                if j.allocate:
                    actions += self.install(k, j.ranges, True)
                elif phase != "store":
                    self.stats["direct_store_bytes"] += size(j.ranges)
                    actions.append(self.request(k, "store", size(j.ranges)))
                    continue
                else:
                    before = self.cache.dirty()
                    self.cache.touch(j.addr, j.ranges, overwrite=True)
                    self.stats["dirty_superseded_bytes"] += before - self.cache.dirty()
                if j.outstanding:
                    continue
            done.append(k)
            del self.jobs[k]
        return actions, done

    def report(self):
        c = self.stats
        require(not self.pending and not self.jobs, "undrained memory")
        require(
            self.cache.used == sum(y - x for _, x, y, _ in self.cache.entries) <= self.cache.capacity,
            "residency mismatch",
        )
        require(c["cache_hits"] + c["cache_misses"] + c["pending_merges"] == c["lookups"], "lost lookup")
        require(
            self.initial_dirty + c["dirty_added_bytes"]
            == self.cache.dirty() + c["dram_writeback_bytes"] + c["dirty_superseded_bytes"],
            "dirty imbalance",
        )
        names = "lookups cache_hits cache_misses pending_merges transaction_bytes l2_read_bytes l2_write_bytes dram_fill_bytes dram_writeback_bytes direct_store_bytes bypass_bytes eviction_bytes dirty_added_bytes dirty_superseded_bytes"
        return {
            **{k: c[k] for k in names.split()},
            "initial_resident_bytes": self.initial_used,
            "initial_dirty_bytes": self.initial_dirty,
            "dirty_bytes": self.cache.dirty(),
            "resident_bytes": self.cache.used,
            "granule_bytes": self.cache.granule,
        }
