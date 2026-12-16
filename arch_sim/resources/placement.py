"""Atomic reservations across selected SMs. Group resources live past local tile steps."""

from collections import Counter

from arch_sim.core.validate import require

from .service import MissingEvidence


def domain_key(ref):
    return ref.scope + "." + ref.kind


def instances(ref, sms):
    if ref.scope == "device":
        return ("device." + ref.kind,)
    return tuple(f"sm[{i}].{ref.kind}" for i in sms)


class Placement:
    def __init__(self, hw):
        self.hw = hw
        self.held = {}
        self.used = Counter()
        self.peak = Counter()
        self.area = Counter()
        self.limits = {}

    def demand(self, c):
        pool = self.hw.pools.get(domain_key(c.resource))
        if pool is None:
            raise MissingEvidence(f"missing pool {c.resource.kind}")
        require(c.unit == pool.unit, "capacity unit mismatch")
        amount = (c.amount + pool.quantum - 1) // pool.quantum * pool.quantum
        require(amount <= min(pool.capacity, pool.per_group or pool.capacity), "claim exceeds capacity")
        return amount, pool.capacity

    def acquire(self, key, claims, sms):
        require(key not in self.held, "duplicate live reservation")
        request = Counter()
        for c in claims:
            amount, capacity = self.demand(c)
            for instance in instances(c.resource, sms):
                request[instance] += amount
                self.limits[instance] = capacity
        if any(self.used[k] + v > self.limits[k] for k, v in request.items()):
            return False
        self.held[key] = request
        self.used.update(request)
        for k in request:
            self.peak[k] = max(self.used[k], self.peak[k])
        return True

    def admit(self, key, group):
        if group.affinity:
            require(max(group.affinity) < self.hw.sm_count, "illegal SM placement")
            choices = [group.affinity]
        else:
            choices = (tuple(range(i, i + group.width)) for i in range(self.hw.sm_count - group.width + 1))
        for sms in choices:
            if self.acquire(key, group.claims, sms):
                return sms
        return None

    def retire_members(self, key, sms, elapsed):
        held = self.held[key]
        for sm in sms:
            names = [name for name in held if name.startswith(f"sm[{sm}].")]
            require(names and sm != key, "invalid partial retirement")
            for name in names:
                amount = held.pop(name)
                self.area[name] += amount * elapsed
                self.used[name] -= amount

    def release(self, key):
        self.used.subtract(self.held.pop(key))

    def integrate(self, dt):
        for key, used in self.used.items():
            self.area[key] += used * dt

    def report(self):
        return {
            key: {
                "limit": self.limits[key],
                "peak": v,
                "quantity_ns": self.area[key],
                "live": self.used[key],
            }
            for key, v in self.peak.items()
        }
