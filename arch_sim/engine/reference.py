"""Single wall clock for all plans. Dynamic service deadlines never enter the timer heap."""

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from heapq import heappop, heappush
from math import inf, isclose

from arch_sim.core.plan import TensorRef
from arch_sim.core.validate import refcheck, require
from arch_sim.memory import Traffic
from arch_sim.memory.cache import MemoryRuntime
from arch_sim.resources.placement import Placement, domain_key, instances
from arch_sim.resources.service import Request, allocate, capacity_rate

from .binding import bind


@dataclass
class Window:
    spec: object
    invocation: str
    sms: tuple
    iteration: int = 0
    phases: set = field(default_factory=set)
    queued: dict = field(default_factory=dict)
    finished: int = 0

    @property
    def key(self):
        return self.invocation + "/" + self.spec.group_id

    def next_window(self):
        self.iteration += 1
        self.phases.clear()
        self.queued.clear()
        self.finished = 0
        return self.iteration < self.spec.program.repeat


@dataclass
class Ledger:
    unit: str
    submitted: float = 0
    served: float = 0
    busy_ns: float = 0
    capacity_work: float = 0
    queue_wait_ns: float = 0
    peak_requests: int = 0


def identity(t):
    return t.tensor_id, t.allocation_id, t.generation


class State:
    def __init__(self, initial):
        self.visible = {}
        self.pending = {}
        self.decisions = []
        for t in initial:
            refcheck(t)
            key = identity(t)
            require(self.visible.setdefault(key, t.version) == t.version, "conflicting initial versions")

    def apply(self, op):
        self.transition(op.action, op.state)

    def transition(self, action, t, *, record=True):
        """Validate and apply a single state change, optionally retaining the audit record."""
        k = identity(t)
        current = self.visible.get(k, -1)
        if action == "read":
            require(current == t.version, "read of unpublished or stale version")
        elif action == "publish":
            require(k not in self.pending and t.version > current, "invalid publication")
            self.pending[k] = t.version
        else:
            require(self.pending.pop(k, None) == t.version, "invalid state transition")
            if action == "commit":
                self.visible[k] = t.version
            if record:
                self.decisions.append({"action": action, "ref": asdict(t)})

    def report(self):
        return {
            "decisions": self.decisions,
            "visible": [asdict(TensorRef(*k, v)) for k, v in sorted(self.visible.items())],
            "pending": [asdict(TensorRef(*k, v)) for k, v in sorted(self.pending.items())],
        }


class Engine:
    def __init__(self, invocations, device, dependencies, state, trace, cache, *, native=None, speed=None):
        require(len(invocations) == 1 and not dependencies, "expected one independent invocation")
        self.native = native
        self.speed = speed
        bind(invocations, device, dependencies, None if native is None else native[1])
        self.hw = device
        self.trace = trace
        self.inv = {x.id: x for x in invocations}
        self.starts = {}
        self.ends = {}
        self.tensors = {i: {t.ref.tensor_id: t for t in x.plan.tensors} for i, x in self.inv.items()}
        self.state = State([*state, *(t for x in invocations for t in x.plan.initial_state)])
        self.placement = Placement(device)
        self.traffic = Traffic()
        self.memory = MemoryRuntime(cache)
        self.children = {}
        self.memory_volume = defaultdict(int)
        self.queued_memory = {}
        self.admission = {}
        self.first = self.now = min(x.arrival_ns for x in invocations)
        self.waiting = {(x.id, g.group_id): g for x in invocations for g in x.plan.workgroups}
        self.running = {}
        self.retired = set()
        self.timers = []
        self.active = defaultdict(dict)
        self.domains = {}
        self.owners = {}
        self.records = {}
        self.ledgers = {}
        self.timeline = []
        self.events = 0

    def enqueue_memory(self, actions):
        for token, parent, phase, n in actions:
            self.queued_memory[token] = (parent, phase, n, self.now)

    def admit_memory(self):
        for token, (parent, phase, n, queued) in list(self.queued_memory.items()):
            instance = "device.l2" if phase == "l2" else "device.hbm"
            if instance in self.owners:
                continue
            self.children[token] = (parent, phase)
            self.memory_volume[instance] += n
            del self.queued_memory[token]
            self.records[token] = (
                None,
                None,
                {
                    "event_id": token,
                    "parent": parent,
                    "action": phase,
                    "issue_ns": self.now,
                    "enqueue_ns": queued,
                    "resource_instance": instance,
                    "unit": "byte",
                    "work": n,
                    "queue_wait_ns": self.now - queued,
                },
            )
            self.submit(instance, self.hw.domains[instance], Request(token, n, 1, inf), self.now - queued)

    def submit(self, instance, domain, request, wait):
        self.domains[instance] = domain
        requests = self.active[instance]
        requests[request.key] = request
        ledger = self.ledgers.setdefault(instance, Ledger(domain.unit))
        ledger.peak_requests = max(ledger.peak_requests, len(requests))
        ledger.submitted += request.remaining
        ledger.queue_wait_ns += wait

    def finish(self, key):
        if key in self.children:
            parent, phase = self.children.pop(key)
            _, _, record = self.records.pop(key)
            if self.trace == "full":
                record["complete_ns"] = self.now
                record["ready_ns"] = self.now
                record["release_ns"] = self.now
                self.records[parent][2]["transactions"].append(record)
            actions, done = self.memory.complete(key, parent, phase)
            self.enqueue_memory(actions)
            for caller in done:
                self.finish(caller)
            return
        w, op, record = self.records[key]
        record["complete_ns"] = self.now
        record["release_ns"] = self.now
        w.phases.update(((op.event_id, "completed"), (op.event_id, "released")))
        for resource in record["coverage"]:
            del self.owners[resource]
        if op.ready_ns:
            heappush(self.timers, (self.now + op.ready_ns, key, "ready"))
        else:
            self.ready(key)

    def ready(self, key):
        w, op, record = self.records.pop(key)
        w.phases.add((op.event_id, "ready"))
        record["ready_ns"] = self.now
        if self.trace == "full":
            self.timeline.append(record)
        w.finished += 1
        self.events += 1

    def settle(self):
        while self.timers and self.timers[0][0] <= self.now:
            _, key, phase = heappop(self.timers)
            if phase == "ready":
                self.ready(key)
            else:
                self.finish(key)
        for key, w in list(self.running.items()):
            if w.finished == len(w.spec.program.events) and not w.next_window():
                self.placement.release(w.key)
                self.retired.add(key)
                del self.running[key]
                i = w.invocation
                if all((i, g.group_id) in self.retired for g in self.inv[i].plan.workgroups):
                    self.ends[i] = self.now

    def admit(self):
        for key, g in sorted(
            self.waiting.items(), key=lambda item: (self.inv[item[0][0]].arrival_ns, item[0])
        ):
            i = key[0]
            if self.inv[i].arrival_ns > self.now:
                continue
            if any((i, k) not in self.retired for k in g.after):
                continue
            sms = self.placement.admit("/".join(key), g)
            if sms is None:
                continue
            self.running[key] = Window(g, i, sms)
            self.starts.setdefault(i, self.now)
            self.admission["/".join(key)] = self.now
            del self.waiting[key]

    def issue(self, w, op):
        if (op.event_id, "issued") in w.phases:
            return False
        if not all((p.event_id, p.phase) in w.phases for p in op.predecessors):
            return False
        key = f"{w.key}/{w.iteration}/{op.event_id}"
        queued = w.queued.setdefault(op.event_id, self.now)
        record = {
            "event_id": key,
            "action": op.action,
            "enqueue_ns": queued,
            "issue_ns": self.now,
            "admit_ns": self.admission[w.key],
            "charge_id": op.charge_id or key,
            "sms": w.sms,
            "coverage": [],
            "queue_wait_ns": self.now - queued,
        }
        if op.claim and not self.placement.acquire(w.key + "/" + op.claim.claim_id, [op.claim], w.sms):
            return False
        if op.release:
            self.placement.release(w.key + "/" + op.release)
        if op.state:
            self.state.apply(op)
        if op.access and op.access.cache_policy != "bypass":
            tensor = self.tensors[w.invocation][op.access.tensor.tensor_id]
            if "device.l2" in self.owners:
                return False
            prepared = self.memory.prepare(op.access, tensor)
            if prepared is None:
                return False
            self.traffic.submit(op.access, tensor)
            self.enqueue_memory(self.memory.start(key, op.access, prepared))
            self.admit_memory()
            record["transactions"] = []
            record["wait_for"] = sorted(self.memory.jobs[key].outstanding)
        elif op.service or op.access:
            domain = domain_key(op.service.resource) if op.service else "device." + op.access.route_id
            instance = instances(op.service.resource, w.sms)[0] if op.service else domain
            d = self.hw.domains[domain]
            requests = self.active[instance]
            if instance in self.owners or (
                d.policy in ("fixed_slots", "exclusive_compound") and len(requests) >= d.slots
            ):
                return False
            spec = op.service
            if op.access:
                spec = self.traffic.submit(
                    op.access, self.tensors[w.invocation][op.access.tensor.tensor_id]
                )
            covered = [k for r in spec.covered_resources for k in instances(r, w.sms)]
            if any(self.active.get(k) or k in self.owners for k in covered):
                return False
            for k in covered:
                self.owners[k] = key
            record.update(resource_instance=instance, unit=d.unit, work=spec.quantity, coverage=covered)
            self.submit(
                instance,
                d,
                Request(key, spec.quantity, spec.weight, spec.issue_limit or inf),
                self.now - queued,
            )
        self.records[key] = (w, op, record)
        w.phases.add((op.event_id, "issued"))
        if op.delay_ns:
            heappush(self.timers, (self.now + op.delay_ns, key, "complete"))
        elif not op.service and not op.access:
            self.finish(key)
        return True

    def advance(self):
        next_time = self.timers[0][0] if self.timers else inf
        for x in self.inv.values():
            if x.arrival_ns > self.now:
                next_time = min(next_time, x.arrival_ns)
        speeds = {}
        for instance, requests in self.active.items():
            if not requests:
                continue
            rates = allocate(self.domains[instance], list(requests.values()))
            speeds[instance] = rates
            for k, v in rates.items():
                if v > 0:
                    next_time = min(next_time, self.now + requests[k].remaining / v)
        if next_time == inf:
            return False
        if next_time <= self.now:
            raise ValueError("time resolution exhausted")
        dt = next_time - self.now
        self.placement.integrate(dt)
        completed = []
        for instance, rates in speeds.items():
            ledger = self.ledgers[instance]
            ledger.busy_ns += dt
            requests = self.active[instance]
            limit = capacity_rate(self.domains[instance], len(requests))
            require(sum(rates.values()) <= limit * (1 + 1e-12), "resource exceeds capacity")
            ledger.capacity_work += limit * dt
            for k, r in requests.items():
                speed = rates.get(k, 0.0)
                if not speed:
                    ledger.queue_wait_ns += dt
                    self.records[k][2]["queue_wait_ns"] += dt
                    continue
                record = self.records[k][2]
                record.setdefault("start_ns", self.now)
                if self.trace == "full":
                    record.setdefault("rates", []).append([self.now, next_time, speed])
                if self.now + r.remaining / speed <= next_time:
                    ledger.served += r.remaining
                    completed.append((k, instance))
                else:
                    ledger.served += speed * dt
                    r.remaining -= speed * dt
                    require(r.remaining > 0, "invalid remaining service")
        self.now = next_time
        for k, instance in sorted(completed):
            del self.active[instance][k]
            self.finish(k)
        return True

    def wait_graph(self):
        graph = {}
        for (i, g), spec in self.waiting.items():
            graph[i + "/" + g] = (
                [i + "/" + k for k in spec.after if (i, k) not in self.retired]
                or [pool for pool, used in self.placement.used.items() if used > 0]
                or ["placement"]
            )
        for w in self.running.values():
            for e in w.spec.program.events:
                if (e.event_id, "issued") in w.phases:
                    continue
                blockers = [
                    w.key + "/" + p.event_id
                    for p in e.predecessors
                    if (p.event_id, p.phase) not in w.phases
                ]
                if not blockers and e.claim:
                    blockers = list(instances(e.claim.resource, w.sms))
                graph[w.key + "/" + e.event_id] = blockers or ["resource"]
        for k, v in self.placement.held.items():
            for pool in v:
                group, _, claim = k.rpartition("/")
                if group.count("/") and tuple(group.split("/")) in self.running:
                    program = self.running[tuple(group.split("/"))].spec.program
                    holder = next(group + "/" + e.event_id for e in program.events if e.release == claim)
                else:
                    holder = k
                graph.setdefault(pool, []).append(holder)
        return graph

    def run(self):
        if self.native:
            from .windows import Windows

            return Windows(self, *self.native, self.speed).run()
        while True:
            self.settle()
            if len(self.ends) == len(self.inv):
                break
            self.admit()
            progressed = False
            # All completions settle before admission. Release already-ready credits first.
            events = [
                (e.action != "release", w.key, e.event_id, w, e)
                for w in self.running.values()
                for e in w.spec.program.events
            ]
            for _, _, _, w, e in sorted(events):
                if self.issue(w, e):
                    progressed = True
            self.admit_memory()
            if progressed:
                continue
            if not self.advance():
                return {
                    "status": "no_progress",
                    "latency_us": None,
                    "makespan_us": None,
                    "wait_graph": self.wait_graph(),
                }
        require(not self.records and not self.placement.held and not self.owners, "leaked resources")
        for ledger in self.ledgers.values():
            require(
                ledger.served <= ledger.capacity_work * (1 + 1e-9) + 1e-9, "integrated capacity exceeded"
            )
            require(isclose(ledger.served, ledger.submitted, rel_tol=1e-10, abs_tol=1e-10), "lost work")
        traffic = self.traffic.report(self.memory if self.memory.serial else None)
        if self.memory.serial:
            require(
                self.memory_volume["device.l2"] == traffic["transaction_bytes"]
                and self.memory_volume["device.hbm"]
                == traffic["dram_fill_bytes"]
                + traffic["dram_writeback_bytes"]
                + traffic["direct_store_bytes"],
                "memory service mismatch",
            )
        calls = {
            i: {
                "arrival_ns": x.arrival_ns,
                "start_ns": self.starts[i],
                "finish_ns": self.ends[i],
                "latency_us": (self.ends[i] - x.arrival_ns) / 1000,
                "work": asdict(x.plan.accounting),
            }
            for i, x in self.inv.items()
        }
        span = (max(self.ends.values()) - self.first) / 1000
        return {
            "status": "estimated",
            "latency_us": span if len(calls) == 1 else None,
            "makespan_us": span,
            "invocations": calls,
            "resources": {
                "capacity": self.placement.report(),
                "service": {k: asdict(v) for k, v in self.ledgers.items()},
            },
            "event_count": self.events,
            "timeline": self.timeline if self.trace == "full" else None,
            "traffic": traffic,
            "state_delta": self.state.report(),
        }
