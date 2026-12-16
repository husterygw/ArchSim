"""C1 fast path for aligned, disjoint, fixed-size regions named by allocation and coordinates.

A signed run length encodes dirtiness. Complete fills in FIFO order before serving
new lookups. State can be reused across producer/consumer launches.
"""

from collections import Counter, OrderedDict, deque


class PanelStore:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = OrderedDict()
        self.pending = {}
        self.queue = deque()
        self.used = self.dirty = 0
        self.stats = Counter()

    def touch(self, key):
        self.entries.move_to_end(key)

    def install(self, key, size, dirty):
        old = self.entries.pop(key, 0)
        if old:
            if abs(old) != size:
                raise ValueError("alias changes physical panel dimensions")
            self.used -= size
            if old < 0:
                self.dirty -= size
                self.stats["dirty_replaced_bytes"] += size
        self.entries[key] = -size if dirty else size
        self.used += size
        if dirty:
            self.dirty += size
            self.stats["dirty_created_bytes"] += size
        written = 0
        while self.used > self.capacity:
            _, n = self.entries.popitem(last=False)
            self.used -= abs(n)
            if n < 0:
                written -= n
                self.dirty += n
        self.stats["dram_writeback_bytes"] += written
        return written

    def settle(self, now):
        written = 0
        while self.queue and self.queue[0][0] <= now:
            _, key, n = self.queue.popleft()
            del self.pending[key]
            written += self.install(key, n, False)
        return written

    def fill(self, key, n, finish):
        self.queue.append((finish, key, n))
        self.pending[key] = finish

    def signature(self):
        if self.pending:
            raise RuntimeError("cannot snapshot pending fills")
        return tuple(self.entries.items())

    def check(self):
        s = self.stats
        if (
            self.pending
            or self.used > self.capacity
            or s["dirty_initial_bytes"] + s["dirty_created_bytes"]
            != self.dirty + s["dram_writeback_bytes"] + s["dirty_replaced_bytes"]
        ):
            raise RuntimeError("panel state did not drain or dirty accounting failed")
