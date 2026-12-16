"""Bind deterministic C++ stages to the Python graph clock and service profile."""

from collections import deque
from math import log2

from ..engine.windows import Port, Windows
from ..memory.panels import PanelStore
from ..resources.placement import instances
from . import _native


class Store(PanelStore):
    def __init__(self, capacity, rate, speed, physical):
        super().__init__(capacity)
        self.core = _native.Service(capacity, rate, speed, physical)

    def install(self, key, size, dirty):
        self.core.install(key[2], size, dirty)

    def signature(self):
        return self.core.snapshot()

    def check(self):
        stats, self.used, self.dirty = self.core.stats()
        self.stats.clear()
        self.stats.update(stats)
        super().check()


class Bridge(Port):
    """Only for the auxiliary mapping and SwiGLU kernels, always bank zero."""

    def read(self, t, panels):
        return self.mem.core.read(t, panels)

    def store(self, t, key, n, sectors, *, scalar=True):
        end = self.mem.core.store(t, key, n, sectors)
        if scalar:
            return max(end, t + self.s.time("l2", n / self.s["write_bytes_ns"]))
        return end


def coefficients(kernel, s):
    v = kernel.visitor
    if kernel.template == "dsa":
        for name in (
            "gather_bytes_ns",
            "sparse_tile",
            "sparse_shell",
            "sparse_fill",
            "ready_ns",
            "miss_ns",
            "scores_ns",
            "layout_extra",
        ):
            s[name]
        return {}
    if kernel.template == "nvjet":
        for name in (
            "ready_ns",
            "miss_ns",
            "packet_bytes_ns",
            "store_bytes_ns",
            "linear_store",
            "dual_overlap",
        ):
            s[name]
        return {
            "burst": s.time("tensor", 4194304 / s.peak),
            "mma": s.time("tensor", 4194304 / s["tensor_flops_ns"]),
        }
    if kernel.template in ("gate", "down"):
        for name in ("ready_ns", "miss_ns", "tensor_flops_ns"):
            s[name]
        return {}
    s["write_bytes_ns"]
    if kernel.template in ("decode", "prefill"):
        a = v.a
        decode = a["route"] == "decode"
        prefix = a["route"] + "_"
        bq, bk = a["tile"]
        group = a["q_heads"] // a["kv_heads"]
        ratio = group if decode else 1
        online = s[prefix + "online"]
        if ratio > 1:
            online += (s["wide_online"] - online) * log2(ratio) / 5
        elements = (ratio if decode else bq) * bk
        exp = elements * s["exp2_ns"]
        alu = elements * 3 * s["alu_ns"]
        return {
            "group": group,
            "ratio": ratio,
            "bk": bk,
            "mma": s["tc_ns"] * (2 * bq * bk * 128 / 1048576),
            "latency": s["cp_latency" if decode else "s3_ready"],
            "cold": s["cp_miss" if decode else "s3_miss"],
            "sync": s[prefix + "pv_sync"],
            "barrier": s[prefix + "barrier"],
            "reduce": max(0.0, online - exp - alu),
            "first_miss": s.p[prefix + "first_miss"],
            "exp": exp,
            "alu": alu,
            "pressure": 0 if decode else s["prefill_pressure"],
            "skew": s["prefill_skew"] if not decode and len(set(a["kv_steps"])) > 1 else 0,
        }
    prefix = f"s{v.stages}_"
    group = "grouped_" if v.grouped else prefix
    for name in ("tc_ns", "scalar_store", "masked_store"):
        s[name]
    if v.stages == 2:
        s["stream_bytes_ns"]
    return {
        "depth": v.stages,
        "ready": s[prefix + "ready"],
        "miss": s[prefix + "miss"],
        "wait": s[group + "wait"],
        "issue": s[group + "issue"],
        "refill": 0 if v.grouped else s[prefix + "refill"],
        "readout": s["grouped_readout" if v.grouped else "readout"],
        "visitor": s["visit"] + v.levels * s["lookup"] if v.grouped else 0,
    }


class Compiled(Windows):
    port_type = Bridge

    def __init__(self, *args):
        super().__init__(*args)
        s = self.services
        if "stream_bytes_ns" in s.p:
            self.rate["ingress"] = s.p["stream_bytes_ns"] * s.speed.get("copy", 1)
        self.store = Store(self.store.capacity, self.rate, s.speed, self.breakdown is not None)
        self.reservations = {}
        self.accelerated = 0

    def reset_stats(self):
        self.store.core.capacity(self.store.capacity)
        self.store.core.reset()

    def run(self):
        if any(
            c.sequence.cache == "hot" and not c.sequence.config["warmup_cycles"]
            for c in self.calls.values()
        ):
            self.store.core.capacity(int(min(self.store.capacity, self.services["warm_window_bytes"])))
        return super().run()

    def admit(self):
        if not self.ready:
            return
        if self.timers or len(self.ready) != 1:
            raise RuntimeError("isolated stage required")
        c = self.ready.popleft()
        k = c.kernel
        pool = self.engine.placement
        sms = pool.hw.sm_count
        s = self.services
        claims = self.claims[k.template]
        if k.template not in self.reservations:
            req = [pool.demand(x) for x in claims]
            self.reservations[k.template] = (
                [x for x, _ in req],
                [
                    [(instances(x.resource, [i])[0], amt, cap) for x, (amt, cap) in zip(claims, req)]
                    for i in range(sms)
                ],
            )
        amounts, labels = self.reservations[k.template]
        out, miss = self.store.core.stage(
            k,
            s.p,
            coefficients(k, s),
            sms,
            c.bank,
            c.activation,
            k is c.sequence.kernels[0],
            self.clock,
            c.reserve,
            list(self.free),
            amounts,
            self.audit,
        )
        self.clock, free, used, areas, peak, order = out
        self.free = deque(free)
        if miss:
            s[k.template + "_first_miss"]
        if self.audit:
            self.retirement.extend((k.label, i) for i in order)
        for i, live in enumerate(used):
            if live:
                for (name, n, cap), area in zip(labels[i], areas[i]):
                    pool.limits[name] = cap
                    pool.peak[name] = max(pool.peak[name], n)
                    pool.area[name] += area
        c.active_peak = max(c.active_peak, peak)
        c.retired = len(k.tasks)
        service, queues, volume, parts, count = self.store.core.flush()
        self.events += count
        self.accelerated += count
        self.service.update(service)
        self.volume.update(volume)
        self.queue_ns.update(queues)
        for name, ns in service.items():
            c.phase_ns[k.label, name] += ns
        for name, ns in queues.items():
            c.phase_ns[k.label, name + "_queue"] += ns
        for name, stats in parts.items():
            self.breakdown[name].update(stats)
        self.finish_stage(c)
