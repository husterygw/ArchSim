"""The same bounded K-ring for a direct or grouped BF16 matrix tile."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MatmulTileProgram:
    stage: str
    stages: int
    k: int
    grouped: bool = False
    levels: int = 0

    def panels(self, tile, i):
        e, weight, m, n, rows, cols = tile
        width = 32 * ((min(64, self.k - i * 64) + 15) // 16)
        return ((self.stage, "a", e, m, i), rows * width), ((self.stage, "b", weight, n, i), cols * width)

    def output(self, tile):
        e, _, m, n, rows, cols = tile
        return (self.stage, "out", e, m, n), rows * cols * 2

    def warm(self, tiles):
        for tile in tiles:
            for i in range((self.k + 63) // 64):
                yield from self.panels(tile, i)
            yield self.output(tile)

    def execute(self, port, tile, now):
        s = port.s
        depth = self.stages
        prefix = f"s{depth}_"
        service = "grouped_" if self.grouped else prefix
        steps = (self.k + 63) // 64
        if self.grouped:
            now = yield port.phase("visitor", now, s["visit"] + self.levels * s["lookup"])
        latency = s[prefix + "ready"]
        cold = s[prefix + "miss"]
        tc = s["tc_ns"]
        wait = s[service + "wait"]
        issue = s[service + "issue"]
        period = tc + wait + issue
        matched = s.pipeline and not self.grouped
        refill = s[prefix + "refill"] if matched else None
        slots = [0.0] * depth
        tickets = [None] * depth if hasattr(port, "detach") else None

        def copy(i, t):
            panels = self.panels(tile, i)
            deadline, miss = port.read(t, panels)
            if s.pipeline and depth == 2:
                deadline = max(deadline, port.ingress(t, panels[0][1] + panels[1][1]))
            # Refill already paid one issue, unlike the initial ready probe.
            delay = latency + cold * miss
            if i >= depth:
                if matched:
                    # The hot slope bounds exposed latency after the issue.
                    delay = refill if miss else min(latency - issue, (depth - 1) * period)
                else:
                    delay -= issue
            floor = t + s.time("copy", max(0, delay))
            if tickets is not None:
                tickets[i % depth] = (port.detach(), floor)
            slots[i % depth] = port.span("tma", t, max(deadline, floor), i)

        for i in range(min(steps, depth)):
            copy(i, now)
        for i in range(steps):
            if tickets is not None:
                group, floor = tickets[i % depth]
                port.attach(group)
                before = now
                now = yield max(now, slots[i % depth])
                ready = floor + port.data_ready(group)
                if ready > now:
                    now = yield ready
                if now > before:
                    port.span("copy_wait", before, now, i)
            start = max(now, slots[i % depth])
            if start > now:
                port.span("copy_wait", now, start, i)
            finish = port.phase("tensor", start, tc, i)
            finish = port.phase("commit", finish, wait, i)
            if i + depth < steps:
                finish = port.phase("copy", finish, issue, i)
                now = yield finish
                copy(i + depth, now)
            else:
                now = finish
        key, payload = self.output(tile)
        readout = s["grouped_readout" if self.grouped else "readout"]
        now = yield port.phase("tmem", now, readout)
        # The scalar epilogue emits four 32-byte sectors per 32 valid bytes.
        sectors = 4 * payload
        end = port.store(now, key, payload, sectors)
        duration = s["masked_store"] + (s["scalar_store"] - s["masked_store"]) * payload / 16384
        return max(end, port.phase("scalar", now, duration))


def packet_steps(steps, latency, interval, burst, mma, slots=6):
    free = [0.0] * slots
    end = 0.0
    for j in range(steps):
        ready = max(j * interval, free[j % slots]) + latency
        start = max(ready, end)
        end = start + (burst if j < slots else mma)
        free[j % slots] = end
        yield start, end


def stream_ns(steps, latency, interval, burst, mma, slots=6):
    """When the initial packet train hides refill, both slopes are affine."""
    if latency <= (slots - 1) * min(burst, mma):
        count = min(steps, slots)
        first = latency + (count - 1) * max(interval, burst) + burst
        if count == steps:
            return first
        return max(
            max(first, latency + count * interval) + (steps - count) * mma,
            latency + (steps - 1) * interval + mma,
        )
    for _, end in packet_steps(steps, latency, interval, burst, mma, slots):
        pass
    return end


def dual(port, t, tile, steps, k, ready, miss):
    """Bounded cooperative stream. Shared queues carry the same bytes only once."""
    s = port.s
    e, r, c, m, n = tile
    latency = s.time("copy", s["ready_ns"] + miss * s["miss_ns"])
    interval = s.time("copy", (m + n) * k / steps / s["packet_bytes_ns"])
    work = 256 * 256 * 64
    burst = s.time("tensor", work / s.peak)
    mma = s.time("tensor", work / s["tensor_flops_ns"])
    port.span("copy", t, t + latency)
    if steps <= 16 or port.rt.trace:
        for j, (start, finish) in enumerate(packet_steps(steps, latency, interval, burst, mma)):
            port.span("tensor", t + start, t + finish, j)
        end = t + finish
    else:
        end = t + getattr(port.rt, "stream_ns", stream_ns)(steps, latency, interval, burst, mma)
        port.span("tensor", end - 6 * burst - (steps - 6) * mma, end)
    # The initial six resident panels do not contend with refills.
    stall = (1 - s["dual_overlap"]) * max(0, steps - 6) * min(interval, mma)
    # The last operand must have arrived before the final MMA.
    done = max(end + stall, ready + (burst if steps <= 6 else mma))
    if done > end:
        port.span("handoff", end, done)
    now = yield done
    bus = port.store(now, ("linear", "x", e, r, c), 2 * m * n, 2 * m * n, scalar=False)
    release = max(
        port.phase("tmem", now, s["linear_store"]), port.phase("writeout", now, m * n / s["store_bytes_ns"])
    )
    # Draining the shared path can outlive a cluster, never its enclosing kernel.
    port.call.drain = max(port.call.drain, bus)
    return release


@dataclass(frozen=True, slots=True)
class ProductionMatrix:
    """Compress a contiguous sequence of K packets into a stream per output tile."""

    stage: str
    k: int
    height: int = 8
    depth: int = 6

    def operands(self, tile):
        expert, row, col, m, n = tile
        width = 2 * self.k
        if self.stage == "w2":
            # One key per fused W13 output strip, shared by the two SMs of a pair.
            for step in range(self.k // n):
                yield ("fused", "x", expert, row, step), m * n * 2
        else:
            yield (self.stage, "a", expert, row), m * width
        yield (self.stage, "b", expert, col), n * width * (2 if self.stage == "w13" else 1)

    def warm(self, tiles):
        for tile in tiles:
            yield from self.operands(tile)

    def execute(self, port, tile, t):
        s = port.s
        e, r, c, m, n = tile
        linear = self.stage == "linear"
        gate = self.stage == "w13"
        ready, miss = port.read(t, self.operands(tile))
        bk = 64 if linear else 128
        steps = (self.k + bk - 1) // bk
        if linear and "ring" in s.protocols:
            return (yield from dual(port, t, tile, steps, self.k, ready, miss))
        flops = 2 * (256 * 256 if linear else self.height * 128 * (2 if gate else 1)) * steps * bk
        # Independent latency for the first packet. Stream completion gates retirement.
        start = port.phase("copy", t, s["ready_ns"] + miss * s["miss_ns"])
        # The ring depth bounds the number of outstanding K packets.
        ready = max(ready, t + ((steps + self.depth - 1) // self.depth) * (start - t))
        elapsed = flops / s["tensor_flops_ns"] / (2 if linear else 1)
        end = port.phase("tensor", start, elapsed)
        if linear:
            # Per-CTA packet ceiling measured with two simultaneous half-panel producers.
            ready = max(ready, t + (m + n) * self.k / (s["packet_bytes_ns"] * s.speed.get("copy", 1)))
            tail = (1 - s["dual_overlap"]) * min(ready - t, end - start)
            end = port.phase("handoff", max(end, ready), tail)
            # A burst starts occupying the store port while the same bytes
            # drain through L2. Both endpoints must be complete before reuse.
            if "burst" in s.protocols:
                now = yield end
                bus = port.store(now, ("linear", "x", e, r, c), 2 * m * n, 2 * m * n, scalar=False)
                return max(
                    bus,
                    port.phase("tmem", now, s["linear_store"]),
                    port.phase("writeout", now, m * n / s["store_bytes_ns"]),
                )
            # Historical standalone store probe, then cache drain.
            end = max(
                port.phase("tmem", end, s["linear_store"]),
                port.phase("writeout", end, m * n / s["store_bytes_ns"]),
            )
        else:
            end = max(ready, end)
        now = yield end
        name = "fused" if gate else self.stage
        return port.store(now, (name, "x", e, r, c), 2 * m * n, 2 * m * n, scalar=False)
