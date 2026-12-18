"""Read and validate a device's static inputs once per prediction instance."""

from ..core.errors import MissingEvidence, Unsupported
from ..hardware.calibration import SERVICES, auxiliary_bandwidth
from ..hardware.profile import inspect
from ..hardware.registry import hardware, source_spec
from ..native import BoundProfile
from ..operators.recipes import recipes
from ..transfer.mapping import map_profile, resolve
from ..transfer.solve import bind, simulate, templates


class Resident:
    def __init__(self, device, scenario):
        self.device, _ = resolve(device, scenario)
        self.hw = hardware(self.device)
        self.source = source_spec()
        self.capacity = min(self.source["memory_capacity_bytes"], self.device["memory_capacity_bytes"])
        catalog = self.catalog = recipes(self.hw)
        base = SERVICES.parent
        self.vector = catalog.vector.supply(inspect(base / "common/vector.json"), self.device)
        self.windows = {}
        for production, name in ((False, "fixed"), (True, "production")):
            bound = BoundProfile(base / "common" / (name + ".json"))
            _, mapped, _ = map_profile(bound.doc, self.device)
            self.windows[production, False] = bound, mapped
            _, mapped, _ = map_profile(bound.doc, self.device, attention=True)
            self.windows[production, True] = bound, mapped

        self.worker = inspect(base / "attention/production.json")
        self.worker_rates = catalog.attention.prepare_services(self.worker, self.device)
        self.layer = inspect(base / "attention/layer.json")
        self.components = catalog.families.prepare_services(self.layer, self.source, self.device)
        self.linear = {}
        self.experts = {}
        bandwidth = auxiliary_bandwidth(base / "common/fixed.json")
        for dtype in catalog.linear.KINDS:
            p = dict(inspect(base / "gemm" / (dtype + ".json")), aux_hbm=bandwidth)
            catalog.linear.profile_check(p, dtype)
            self.linear[dtype] = p, catalog.linear.supply(p, self.device)
        for dtype in catalog.experts.DTYPES:
            path = base / "moe" / (dtype + ".json")
            p = dict(inspect(path), aux_hbm=bandwidth)
            try:
                rates = catalog.experts.supply(p, self.device)
            except Unsupported:
                # Some targets do not have a verified low-precision service.
                continue
            self.experts[dtype] = p, rates, catalog.experts.routes(path, p)

    def latency_us(self, q, uniform=None):
        catalog = self.catalog
        if q.kind in catalog.vector.KINDS:
            return catalog.vector.latency_us(q, self.device, self.vector, self.capacity)
        if q.kind not in catalog.FIXED:
            raise Unsupported("unregistered operator")
        stage = catalog.stage_recipe(q)
        if stage is catalog.linear:
            return stage.latency_us(q, *self.linear[q.precision], self.capacity)
        if stage is catalog.experts:
            if q.precision not in self.experts:
                raise Unsupported(f"unverified {q.precision} expert service on {self.hw.device_id}")
            return stage.latency_us(q, *self.experts[q.precision], self.hw, self.capacity)
        if stage is catalog.attention:
            return stage.latency_us(q, self.worker, self.device, self.worker_rates, self.capacity, uniform)
        if stage is catalog.families:
            return stage.latency_us(q, self.layer, self.source, self.device, self.components)
        if stage is not None:
            raise MissingEvidence("no resident profile for recipe")
        bound, mapped = self.windows[catalog.production.matches(q), q.kind == "attention"]
        inputs = templates([q], bound)
        calls, programs, _, _ = bind(inputs, self.hw, mapped, self.device, detail=False)
        return simulate(calls, programs, self.hw, mapped, solver="exact_fast", latency_only=True)
