"""Exact Python specializations for isolated resident windows."""

from functools import lru_cache

from ..engine.windows import Port, Windows
from ..resources.placement import Placement


class Reservations(Placement):
    """The exclusive worker FIFO hands out disjoint SMs for each allocation."""

    def __init__(self, hw):
        super().__init__(hw)
        self.requests = {}

    def acquire(self, key, claims, sms):
        identity = id(claims), sms
        if identity not in self.requests:
            if not super().acquire(key, claims, sms):
                return False
            self.requests[identity] = self.held[key]
            # Live quantities are zero at report time. Held tracks occupancy.
            self.used.subtract(self.held[key])
        else:
            self.held[key] = self.requests[identity]
        return True

    def release(self, key):
        del self.held[key]


class SummaryPort(Port):
    def span(self, resource, start, end, step=-1):
        self.rt.events += 1
        self.rt.service[resource] += end - start
        self.call.phase_ns[self.kernel.label, resource] += end - start
        return end

    def addr(self, key):
        c = self.call
        if not c.bank and not c.activation:
            return c.id, 0, key
        return super().addr(key)


class ExactWindows(Windows):
    port_type = SummaryPort

    def __init__(self, *args):
        from ..operators.recipes import recipes

        super().__init__(*args)
        self.engine.placement = Reservations(self.engine.hw)
        # The closed max-plus recurrence is pure between the operand read
        # and the next shared operation. Never memoize a FIFO/cache result.
        self.stream_ns = lru_cache(maxsize=256)(recipes(self.engine.hw).stream_ns)
