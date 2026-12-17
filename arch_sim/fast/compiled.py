"""Bind deterministic C++ stages to the Python graph clock and service profile."""

from collections import deque

from arch_sim.operators.recipes import recipes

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

    def run(self, *, latency_only=False):
        self.latency_only = latency_only
        if any(
            c.sequence.cache == "hot" and not c.sequence.config["warmup_cycles"]
            for c in self.calls.values()
        ):
            self.store.core.capacity(int(min(self.store.capacity, self.services["warm_window_bytes"])))
        return super().run(latency_only=latency_only)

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
                None
                if self.latency_only
                else [
                    [(instances(x.resource, [i])[0], amt, cap) for x, (amt, cap) in zip(claims, req)]
                    for i in range(sms)
                ],
            )
        amounts, labels = self.reservations[k.template]
        out, miss = self.store.core.stage(
            k,
            s.p,
            recipes(pool.hw).coefficients(k, s),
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
        if labels is not None:
            for i, live in enumerate(used):
                if live:
                    for (name, n, cap), area in zip(labels[i], areas[i]):
                        pool.limits[name] = cap
                        pool.peak[name] = max(pool.peak[name], n)
                        pool.area[name] += area
        c.active_peak = max(c.active_peak, peak)
        c.retired = len(k.tasks)
        service, queues, volume, parts, count = self.store.core.flush()
        self.volume.update(volume)
        if self.latency_only:
            self.finish_stage(c)
            return
        self.events += count
        self.accelerated += count
        self.service.update(service)
        self.queue_ns.update(queues)
        for name, ns in service.items():
            c.phase_ns[k.label, name] += ns
        for name, ns in queues.items():
            c.phase_ns[k.label, name + "_queue"] += ns
        for name, stats in parts.items():
            self.breakdown[name].update(stats)
        self.finish_stage(c)
