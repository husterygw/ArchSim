"""Bounded, lazy event windows for reference plans with resident task providers.

Each suspension is the next instant at which the worker can affect another SM.
Local dependent phases run ahead only until the next shared resource request.
"""

from collections import Counter, defaultdict, deque
from heapq import heappop, heappush
from itertools import count
from statistics import mean

from arch_sim.hardware.allocation import claims
from arch_sim.hardware.profile import Services
from arch_sim.hardware.registry import resource_model
from arch_sim.resources.service import MissingEvidence


class Port:
    def __init__(self, runtime, call, kernel, worker, sm):
        self.rt = runtime
        self.s = runtime.services
        self.call = call
        self.kernel = kernel
        self.worker = worker
        self.sm = sm
        self.sms = (sm,)
        self.index = worker
        self.start = runtime.clock
        self.mem = runtime.store

    def span(self, resource, start, end, step=-1):
        rt = self.rt
        rt.events += 1
        rt.service[resource] += end - start
        self.call.phase_ns[self.kernel.label, resource] += end - start
        if rt.trace:
            rt.timeline.append(
                {
                    "invocation": self.call.id,
                    "stage": self.kernel.label,
                    "worker": self.worker,
                    "sm": self.sm,
                    "tile": self.index,
                    "step": step,
                    "resource": resource,
                    "start_ns": start,
                    "end_ns": end,
                }
            )
        return end

    def phase(self, resource, start, duration, step=-1):
        return self.span(resource, start, start + self.s.time(resource, duration), step)

    def compute(self, demand, t, step, *, sm):
        """One non-preemptive local lane per reserved SM, rate in operations/us."""
        if sm not in self.sms or demand.unit != "operation" or demand.resource.scope != "sm":
            raise ValueError("unbound SM service")
        rate = self.rt.local_rates[demand.primitive_id]
        duration = demand.quantity * self.rt.engine.hw.sm_count * 1000 / rate
        end = self.phase(demand.resource.kind, t, duration, step)
        self.call.issued[demand.primitive_id] += demand.quantity
        if self.rt.trace:
            self.rt.timeline[-1].update(sm=sm, unit=demand.unit, work=demand.quantity)
        return end

    def addr(self, key):
        c = self.call
        return c.id, c.sequence.bank(self.kernel, key, c.bank, c.activation), key

    @property
    def occupancy(self):
        return len(self.rt.engine.placement.held) / self.rt.engine.hw.sm_count

    @property
    def local_occupancy(self):
        return self.call.active / self.rt.engine.hw.sm_count

    def ingress(self, t, n):
        rt = self.rt
        if "ingress" not in rt.rate:
            rt.rate["ingress"] = self.s["stream_bytes_ns"] * self.s.speed.get("copy", 1)
        return rt.bus("ingress", t, n, self)

    def pending_fill(self, addr, t):
        return self.mem.pending[addr]

    def submit_fill(self, addr, n, end):
        self.mem.fill(addr, n, end)

    def read(self, t, panels, *, fill_ratio=0, issue=None, tail_bytes=0):
        rt = self.rt
        cache = self.mem
        log = cache.stats
        wb = cache.settle(t)
        if wb:
            rt.bus("hbm", t, wb, self)
        deadline = t
        amount = miss = 0
        waiting = False
        for key, n in panels:
            addr = self.addr(key)
            if self.rt.breakdown is not None:
                part = self.rt.breakdown[key[0]]
                part["read_bytes"] += n
                if addr not in cache.entries and addr not in cache.pending:
                    part["fill_bytes"] += n
            amount += n
            if addr in cache.entries:
                cache.touch(addr)
                log["hit_bytes"] += n
            elif addr in cache.pending:
                log["merged_bytes"] += n
                waiting = True
                deadline = max(deadline, self.pending_fill(addr, t))
            else:
                miss += n
                end = rt.bus("hbm", t, n, self)
                self.submit_fill(addr, n, end)
                deadline = max(deadline, end)
        log["read_bytes"] += amount
        log["dram_fill_bytes"] += miss
        # Miss-induced L2 transactions are extra sectors, never extra HBM fills.
        extra = rt.sector * round(miss * fill_ratio / rt.sector)
        if extra:
            log["fill_sector_bytes"] += extra
        if tail_bytes:
            log["tail_sector_bytes"] += tail_bytes
            extra += tail_bytes
            if rt.breakdown is not None:
                rt.breakdown["kv"]["tail_sector_bytes"] += tail_bytes
        if issue:
            deadline = max(deadline, t + miss / issue["hbm"], t + (amount + extra) / issue["l2"])
        return max(deadline, rt.bus("l2", t, amount + extra, self)), int(waiting or miss > 0)

    def retire_reads(self, when):
        dirty = self.mem.settle(when)
        return self.rt.bus("hbm", when, dirty, self) if dirty else when

    def store(self, t, key, n, sectors, *, scalar=True):
        cache = self.mem
        addr = self.addr(key)
        dirty = cache.settle(t)
        if addr in cache.pending:
            raise RuntimeError("overwriting pending fill")
        dirty += cache.install(addr, n, True)
        if self.rt.breakdown is not None:
            self.rt.breakdown[key[0]]["store_bytes"] += sectors
        cache.stats["output_bytes"] += n
        cache.stats["store_sector_bytes"] += sectors
        end = self.rt.bus("l2", t, sectors, self)
        if dirty:
            end = max(end, self.rt.bus("hbm", t, dirty, self))
        if not scalar:
            return end
        return max(end, t + self.s.time("l2", n / self.s["write_bytes_ns"]))


class Call:
    def __init__(self, inv, sequence):
        self.id = inv.id
        self.sequence = sequence
        self.calls = []
        self.phase_ns = Counter()
        self.issued = Counter()
        self.residency = []
        self.active_peak = 0
        self.stages = []
        self.bank = self.activation = 0
        self.drain = 0
        self.retired = 0
        self.visit = 0
        self.active = 0
        self.done = False
        self.began = None
        self.first_admit = None
        self.last_retire = None
        self.index = 0


class Windows:
    port_type = Port
    audit = False

    def reset_stats(self):
        self.store.stats.clear()
        self.store.stats["dirty_initial_bytes"] = self.store.dirty

    def __init__(self, engine, profile, programs, speed):
        self.engine = engine
        self.services = Services(profile, speed)
        self.local_rates = profile.get("local_rates", {})
        self.sector = engine.memory.cache.granule
        self.claims = {}
        arch = resource_model(engine.hw)
        for sequence in programs.values():
            for kernel in sequence.kernels:
                arch.slots(engine.hw.sm_count, kernel.width)
                label = kernel.template
                self.claims[label] = claims(engine.hw, label, profile["footprints"][label])
        self.calls = {key: Call(inv, programs[key]) for key, inv in engine.inv.items()}
        self.store = engine.memory.aligned_panels()
        self.trace = engine.trace == "full"
        self.timeline = engine.timeline
        self.events = 0
        self.clock = engine.first
        self.timers = []
        self.order = count()
        self.breakdown = defaultdict(Counter) if "physical" in self.services.protocols else None
        self.service = Counter()
        self.free = deque(range(engine.hw.sm_count))
        self.ready = deque()
        self.bus_end = Counter()
        self.volume = Counter()
        self.queue_ns = Counter()
        self.rate = {
            name: self.services[name + "_bytes_ns"] * self.services.speed.get(name, 1)
            for name in ("l2", "hbm")
        }
        self.reuse = 0

    def bus(self, name, t, n, port):
        start = max(t, self.bus_end[name])
        if start > t:
            self.queue_ns[name] += start - t
            port.call.phase_ns[port.kernel.label, name + "_queue"] += start - t
        finish = start + n / self.rate[name]
        self.bus_end[name] = finish
        self.volume[name] += n
        port.span(name, start, finish)
        return finish

    def schedule(self, t, action, *args):
        if t < self.clock:
            raise RuntimeError("nonmonotone window")
        heappush(self.timers, (t, next(self.order), action, args))

    def worker(self, port):
        call = port.call
        k = port.kernel
        t = port.phase("reserve", max(self.clock, call.ready_at), call.reserve)
        if t > self.clock:
            t = yield t
        while port.index < len(k.tasks):
            completed = yield from k.visitor.execute(port, k.tasks[port.index], t)
            t = yield completed
            if self.audit:
                self.retirement.append((k.label, port.index))
            call.retired += 1
            if not k.workers:
                break
            port.index += call.grid

    def suspend(self, when, port, gen):
        self.schedule(when, self.resume, port, gen)

    def resume(self, port, gen):
        try:
            when = gen.send(self.clock) if port.started else next(gen)
            port.started = True
            self.suspend(when, port, gen)
        except StopIteration:
            c = port.call
            pool = self.engine.placement
            for label, qty in pool.held[port.sm].items():
                pool.area[label] += qty * (self.clock - port.start)
            if self.trace:
                c.residency.append(
                    {
                        "stage": port.kernel.label,
                        "sm": port.sm,
                        **({"sms": list(port.sms)} if len(port.sms) > 1 else {}),
                        "worker": port.worker,
                        "start_ns": port.start,
                        "end_ns": self.clock,
                    }
                )
            c.last_retire = self.clock
            pool.release(port.sm)
            self.free.extend(port.sms)
            c.active -= len(port.sms)
            if c.visit == c.grid and c.active == 0:
                if c.retired != len(c.kernel.tasks):
                    raise RuntimeError("tile retirement mismatch")
                if c.drain > self.clock:
                    self.schedule(c.drain, self.finish_stage, c)
                else:
                    self.finish_stage(c)

    def can_issue(self, call):
        return True

    def select_sms(self, call):
        return tuple(self.free.popleft() for _ in range(call.kernel.width))

    def admit(self):
        while self.ready and self.free:
            if len(self.free) < self.ready[0].kernel.width:
                break
            if not self.can_issue(self.ready[0]):
                break
            sms = self.select_sms(self.ready[0])
            if not sms:
                break
            c = self.ready.popleft()
            sm = sms[0]
            if not self.engine.placement.acquire(sm, self.claims[c.kernel.template], sms):
                raise MissingEvidence("illegal CTA footprint")
            port = self.port_type(self, c, c.kernel, c.visit, sm)
            port.sms = sms
            port.started = False
            if c.first_admit is None:
                c.first_admit = self.clock
            c.visit += 1
            c.active += c.kernel.width
            c.active_peak = max(c.active_peak, c.active)
            if c.visit < c.grid:
                self.ready.appendleft(c)
            self.resume(port, self.worker(port))

    def setup(self, call, index):
        return call.sequence.setup(self.services, index)

    def begin_stage(self, c, index):
        c.kernel = k = c.sequence.kernels[index]
        if hasattr(c.sequence, "state_ops"):
            for op in c.sequence.state_ops:
                self.engine.state.apply(op)
        c.stage_start = self.clock
        c.visit = c.active = c.retired = 0
        c.grid = min(k.workers or len(k.tasks), len(k.tasks))
        if not c.grid:
            self.finish_stage(c)
            return
        launch, c.reserve = self.setup(c, index)
        port = self.port_type(self, c, k, 0, None)
        ready = self.clock
        if ready > self.clock:
            port.span("launch_queue", self.clock, ready)
        if hasattr(c.sequence, "before"):
            ready = c.sequence.before(port, index, ready)
        c.ready_at = port.phase("launch", ready, launch)
        if self.services.pipeline:
            self.schedule(c.ready_at, self.ready.append, c)
        else:
            self.ready.append(c)

    def finish_stage(self, c):
        c.stages.append(
            {"stage": c.kernel.label, "start_ns": c.stage_start, "end_ns": self.clock, "retired": c.retired}
        )
        if hasattr(c.sequence, "after"):
            index = c.sequence.kernels.index(c.kernel)
            end = c.sequence.after(self.port_type(self, c, c.kernel, 0, None), index, self.clock)
            if index + 1 < len(c.sequence.kernels):
                self.schedule(end, self.begin_stage, c, index + 1)
            else:
                self.schedule(end, self.next_call, c)
            return
        if c.kernel is c.sequence.kernels[0] and len(c.sequence.kernels) > 1:
            next_kernel = c.sequence.kernels[1]
            name, finish = c.sequence.transition(self.port_type(self, c, next_kernel, 0, None), self.clock)
            c.stages.append({"stage": name, "start_ns": self.clock, "end_ns": finish})
            self.schedule(finish, self.begin_stage, c, 1)
            return
        self.next_call(c)

    def next_call(self, c):
        try:
            c.bank, c.activation = next(c.it)
        except StopIteration:
            c.done = True
            self.engine.ends[c.id] = self.clock
            self.check_start()
            return
        self.begin_stage(c, 0)

    def graph(self, c):
        cfg = c.sequence.config
        seq = cfg["weight_sequence"]
        repeats = cfg["repeats"]
        period = len(seq) if cfg["reuse_activation"] else repeats
        # Reuse only an exact recurrence of all ordered regions and dirty bits.
        stable = None
        cycles = repeats // period
        for epoch in range(cfg["warmup_cycles"] + 1):
            measured = epoch == cfg["warmup_cycles"]
            if measured:
                self.engine.starts[c.id] = self.clock
            for cycle in range(cycles):
                if stable is None:
                    # No later cycle can benefit from comparing the final snapshot.
                    reusable = not measured or cycle + 1 < cycles
                    before = self.store.signature() if reusable and repeats * (epoch + 1) > 1 else None
                    batch = []
                    for j in range(period):
                        start = self.clock
                        yield seq[j % len(seq)], 0 if cfg["reuse_activation"] else j
                        batch.append((self.clock - start) / 1000)
                    if not self.trace and before is not None and before == self.store.signature():
                        stable = batch
                else:
                    self.reuse += 1
                    batch = stable
                    self.clock += sum(batch) * 1000
                if measured:
                    c.calls.extend(batch)

    def check_start(self):
        for key, c in self.calls.items():
            inv = self.engine.inv[key]
            if c.began is None and inv.arrival_ns <= self.clock:
                c.began = self.clock
                c.it = self.graph(c)
                self.next_call(c)

    def advance_clock(self):
        if not self.timers:
            return False
        self.clock = self.timers[0][0]
        return True

    def run(self, *, latency_only=False):
        capacity = self.store.capacity
        if self.services.pipeline and any(
            c.sequence.cache == "hot" and not c.sequence.config["warmup_cycles"]
            for c in self.calls.values()
        ):
            # Only the ordering at entry is constrained by the retained scan window.
            self.store.capacity = min(capacity, self.services["warm_window_bytes"])
        for c in self.calls.values():
            if c.sequence.cache in ("warm", "hot") and not c.sequence.config["warmup_cycles"]:
                k = c.sequence.kernels[0]
                for key, n, *dirty in k.visitor.warm(k.tasks):
                    self.store.install((c.id, 0, key), n, bool(dirty and dirty[0]))
        self.store.capacity = capacity
        for c in self.calls.values():
            if hasattr(c.sequence, "prime"):
                for key, n, dirty in c.sequence.prime():
                    self.store.install((c.id, 0, key), n, dirty)
        self.reset_stats()
        for inv in self.engine.inv.values():
            self.schedule(inv.arrival_ns, self.check_start)
        while self.advance_clock():
            while self.timers and self.timers[0][0] == self.clock:
                _, _, fn, args = heappop(self.timers)
                fn(*args)
            self.admit()
        if self.ready or self.engine.placement.held or not all(c.done for c in self.calls.values()):
            raise RuntimeError("no progress or leaked worker")
        self.store.check()
        traffic = self.store.stats
        if (
            self.volume["hbm"] != traffic["dram_fill_bytes"] + traffic["dram_writeback_bytes"]
            or self.volume["l2"]
            != traffic["read_bytes"]
            + traffic["store_sector_bytes"]
            + traffic["fill_sector_bytes"]
            + traffic["tail_sector_bytes"]
            or ("ingress" in self.volume and self.volume["ingress"] > traffic["read_bytes"])
            or traffic["read_bytes"]
            != traffic["merged_bytes"] + traffic["hit_bytes"] + traffic["dram_fill_bytes"]
        ):
            raise RuntimeError("unbalanced memory traffic")
        if latency_only:
            (call,) = self.calls.values()
            return mean(call.calls)
        calls = {
            k: {
                "start_ns": self.engine.starts[k],
                "finish_ns": self.engine.ends[k],
                "latency_us": mean(c.calls),
                "calls_us": c.calls,
                "stages": c.stages,
                "peak_ctas": c.active_peak,
                "residency": c.residency if self.trace else None,
                "phases_ns": {
                    stage: {
                        resource: value for (label, resource), value in c.phase_ns.items() if label == stage
                    }
                    for stage in dict.fromkeys(k[0] for k in c.phase_ns)
                },
            }
            for k, c in self.calls.items()
        }
        if "residency_bounds" in self.services.protocols:
            for k, c in self.calls.items():
                calls[k]["issued_operations"] = dict(c.issued)
                calls[k]["resident_ns"] = [c.first_admit, c.last_retire]
        single = len(calls) == 1
        span = (max(self.engine.ends.values()) - self.engine.first) / 1000
        latency = next(iter(calls.values()))["latency_us"] if single else None
        self.timeline.sort(key=lambda x: x["start_ns"])
        return {
            "status": "estimated",
            "model_kind": "native",
            "release": "diagnostic",
            "latency_us": latency,
            "makespan_us": sum(next(iter(calls.values()))["calls_us"]) if single else span,
            "invocations": calls,
            "resources": {
                "service_ns": dict(self.service),
                "capacity": self.engine.placement.report(),
                "bytes": dict(self.volume),
                "queue_ns": dict(self.queue_ns),
                f"sectors_{self.sector}b": {
                    "requested_reads": traffic["read_bytes"] // self.sector,
                    **(
                        {"tail_reads": traffic["tail_sector_bytes"] // self.sector}
                        if traffic["tail_sector_bytes"]
                        else {}
                    ),
                    "issued_writes": traffic["store_sector_bytes"] // self.sector,
                    "dram_fills": traffic["dram_fill_bytes"] // self.sector,
                    "dirty_evictions": traffic["dram_writeback_bytes"] // self.sector,
                },
            },
            "timeline": self.timeline if self.trace else None,
            "event_count": self.events,
            "parameters": sorted(self.services.used),
            "parameter_count": len(self.services.used),
            "traffic": dict(traffic, dirty_resident_bytes=self.store.dirty),
            **(
                {"traffic_by_buffer": {k: dict(v) for k, v in self.breakdown.items()}}
                if self.breakdown is not None
                else {}
            ),
            "state_delta": {"resident_bytes": self.store.used, "dirty_bytes": self.store.dirty},
            "reused_cycles": self.reuse,
            "accounting_scope": "executed windows including warmup, excluding exact cycle reuse",
        }
