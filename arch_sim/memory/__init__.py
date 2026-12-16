"""Physical byte accounting is distinct from cached transaction accounting."""

from collections import defaultdict
from math import prod

from arch_sim.core.plan import ResourceDemand, ResourceRef
from arch_sim.resources.service import MissingEvidence

from .cache import size, union


def check_access(a, hw):
    if a.cache_policy == "bypass" and a.transaction_rule == "exact":
        return
    if a.cache_policy not in ("c1", "streaming") or a.transaction_rule not in ("exact", "aligned"):
        raise MissingEvidence("unknown cache or transaction policy")
    if a.mode == "atomic" or a.route_id != "l2":
        raise MissingEvidence("C1 requires L2 read, prefetch or write")
    for name in ("l2", "hbm"):
        d = hw.domains.get("device." + name)
        if (
            not d
            or d.unit != "byte"
            or d.primitive_id != name
            or d.policy not in ("fifo_dynamic", "processor_share")
        ):
            raise MissingEvidence("C1 requires L2 and HBM byte domains")


class Traffic:
    def __init__(self):
        self.intervals = defaultdict(list)
        self.requested = 0
        self.logical = {}
        self.allocated = {}
        self.bypass = 0

    def submit(self, access, tensor):
        ref = access.tensor
        key = (ref.allocation_id, ref.generation)
        n = 0
        for offset, length in access.spans:
            lo = tensor.view_offset_bytes + offset
            self.intervals[key].append((lo, lo + length))
            n += length
        self.requested += n
        self.allocated[key] = max(
            self.allocated.get(key, 0), tensor.view_offset_bytes + tensor.storage_bytes
        )
        logical = prod(tensor.logical_shape)
        storage = prod(tensor.storage_shape)
        self.logical[(ref, tensor.view_offset_bytes, tensor.logical_shape)] = (
            logical * 2
            if tensor.encoding == "bf16"
            else tensor.storage_bytes
            if storage == logical
            else None
        )
        if access.cache_policy == "bypass":
            self.bypass += n
        return ResourceDemand(ResourceRef(access.route_id), access.route_id, n, "byte")

    def report(self, memory=None):
        unique = sum(size(union(ranges)) for ranges in self.intervals.values())
        report = {
            "unique_bytes": unique,
            "requested_bytes": self.requested,
            "served_bytes": self.requested,
            "cache_hits": None,
            "dram_fill_bytes": None,
        }
        if memory is not None:
            report.update(memory.report())
            report.update(
                logical_bytes=None if None in self.logical.values() else sum(self.logical.values()),
                allocated_bytes=sum(self.allocated.values()),
                exact_bypass_bytes=self.bypass,
                served_bytes=self.bypass + report["transaction_bytes"],
            )
        return report
