"""Fixed streaming QK -> score -> online normalization -> PV.

One warp group produces K/V and a single tensor lane alternates QK and PV.
Only the next credit window is live. Tile identity determines K/V reuse.
"""

from dataclasses import dataclass
from math import log2

from arch_sim.hardware.arch.sm100.instructions import COPY_PIPELINES, SYNC_PHASE


@dataclass(frozen=True)
class Dense:
    a: dict

    def tiles(self):
        a = self.a
        bq, bk = a["tile"]
        for r in a["requests"]:
            for h in range(a["heads"]):
                for j, count in enumerate(a["kv_steps"]):
                    yield (
                        r,
                        h,
                        j,
                        count,
                        min(a["query"] - j * bq, bq),
                        min(count * bk, a["query"] + a["past"]),
                    )

    def region(self, tile, op, i):
        a = self.a
        r, h, _, _, _, stop = tile
        head = h if a["route"] == "decode" else h // (a["q_heads"] // a["kv_heads"])
        k = a["tile"][1]
        return (op, r, head, i), 256 * min(k, stop - i * k)

    def warm(self, tiles):
        for tile in tiles:
            r, h, j, _, rows, _ = tile
            yield (
                ("Q", r, h, j),
                rows
                * 256
                * (self.a["q_heads"] // self.a["kv_heads"] if self.a["route"] == "decode" else 1),
            )
            for i in range(tile[3]):
                yield self.region(tile, "K", i)
                yield self.region(tile, "V", i)

    def execute(self, port, tile, now):
        r, h, j, steps, qrows, _ = tile
        a = self.a
        decode = a["route"] == "decode"
        ratio = a["q_heads"] // a["kv_heads"] if decode else 1
        s = port.s
        prefix = a["route"] + "_"
        bq, bk = a["tile"]
        mma = s["tc_ns"] * (2 * bq * bk * 128 / 1048576)
        barrier = s[prefix + SYNC_PHASE]
        pv_sync = s[prefix + "pv_sync"]
        online = s[prefix + "online"]
        if ratio > 1:
            online += (s["wide_online"] - online) * log2(ratio) / 5
        elements = (ratio if decode else bq) * bk
        exp = elements * s["exp2_ns"]
        alu = elements * 3 * s["alu_ns"]
        latency = s["cp_latency" if decode else "s3_ready"]
        cold = s["cp_miss" if decode else "s3_miss"]
        order = (("K", 0),)

        def copies():
            if decode:
                yield from order
                for i in range(1, steps):
                    yield "K", i
                    yield "V", i - 1
                yield "V", steps - 1
            else:
                for i in range(steps):
                    yield "K", i
                    yield "V", i

        stream = iter(copies())
        slots = {}

        def refill(t):
            packet = next(stream, None)
            if packet is None:
                return
            op, i = packet
            end, miss = port.read(t, (self.region(tile, op, i),))
            finish = max(end, t + s.time("copy", latency + cold * miss))
            slots[packet] = port.span(COPY_PIPELINES[self.a["route"]], t, finish, i)

        for _ in range(8 if decode else 3):
            refill(now)
        total = qrows * ratio * 256
        q_end, q_miss = port.read(now, ((("Q", r, h, j), total),))
        pressure = skew = 0.0
        if s.pipeline:
            # Q gates the entire tile; remove the already charged hot baseline.
            q_end = max(q_end, now + s.time("copy", latency + (s[prefix + "first_miss"] if q_miss else 0)))
            port.span("q_ready", now, q_end)
            if not decode:
                pressure = s["prefill_pressure"]
                if len(set(a["kv_steps"])) > 1:
                    # A mix of long and short causal CTAs exposes producer /
                    # reduction interference above half of full residency.
                    skew = s["prefill_skew"] * max(0, 2 * port.local_occupancy - 1)
        now = max(now, q_end)
        scores = [0.0, 0.0]
        softmax = now
        for i in range(steps + 1):
            if i < steps:
                t = max(now, slots.pop(("K", i)), scores[i % 2])
                if s.pipeline and t > now:
                    port.span("qk_wait", now, t, i)
                finish = port.phase("tensor", t, mma, i)
                now = yield finish
                refill(now)
                start = max(softmax, finish)
                # Statistics probe includes one QK. The dependent PV waits
                # for reduction and score publication to TMEM.
                start = port.phase("tmem", start, barrier, i)
                start = port.phase("alu", start, alu, i)
                start = port.phase("sfu", start, exp, i)
                start = port.phase("reduction", start, max(0.0, online - exp - alu), i)
                # The common loop already accounted for the QK issue.
                if s.pipeline:
                    start = port.phase("copy", start, pressure * port.occupancy, i)
                    if i == 0 and skew:
                        start = port.phase("reduction", start, skew, i)
                softmax = port.phase("tmem", start, pv_sync if s.pipeline else mma, i)
                scores[i % 2] = softmax
            if i:
                t = max(now, scores[(i - 1) % 2], slots.pop(("V", i - 1)))
                if s.pipeline and t > now:
                    port.span("pv_wait", now, t, i - 1)
                finish = port.phase("tensor", t, mma, i - 1)
                now = yield port.phase("commit", finish, pv_sync, i - 1)
                scores[(i - 1) % 2] = now
                refill(now)
        return port.store(now, ("out", r, h, j), total, total)
