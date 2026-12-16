from pathlib import Path

import pytest

from arch_sim.core.plan import (
    CapacityDemand,
    EventRef,
    EventSpec,
    ExecutionPlan,
    ResourceDemand,
    ResourceRef,
    TileProgram,
    WorkgroupSpec,
)
from arch_sim.hardware import DeviceSpec, Domain, Pool

ROOT = Path(__file__).resolve().parents[1]


def dev(policy="processor_share", rate=2.048, sm=2):
    return DeviceSpec(
        "test",
        "synthetic",
        sm,
        {
            "sm.cta": Pool("slot", 2),
            "sm.smem": Pool("byte", 96 * 1024, 128),
            "sm.rf": Pool("register", 65536),
            "sm.tmem": Pool("column", 512),
            "device.slot": Pool("credit", 2),
        },
        {
            "device.l2": Domain("l2", "byte", policy, rate),
            "device.copy": Domain("copy", "event", "fixed_slots", slots=2, duration_ns=3000),
            "sm.mma": Domain("mma", "event", "fixed_slots", duration_ns=4000),
            "device.fused": Domain("fused", "event", "exclusive_compound", duration_ns=1000),
        },
    )


def service(key, kind="l2", qty=1, deps=(), **kw):
    return EventSpec(
        key,
        "service",
        tuple(EventRef(k) if isinstance(k, str) else k for k in deps),
        service=ResourceDemand(
            ResourceRef(kind, "sm" if kind == "mma" else "device"),
            kind,
            qty,
            "byte" if kind == "l2" else "event",
            **kw,
        ),
    )


def group(*events, key="worker", repeat=1, **kw):
    return WorkgroupSpec(key, TileProgram(tuple(events), repeat), **kw)


def plan(*events, **kwargs):
    return ExecutionPlan("test", "kernel", (group(*events, **kwargs),))


def claim(k, r, n, unit="slot", scope="sm", lifetime="group"):
    return CapacityDemand(k, ResourceRef(r, scope), n, unit, lifetime)


@pytest.fixture
def hw():
    return dev()


from math import isclose


def compare(a, b, path=""):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError((path, a.keys() ^ b.keys()))
        for k in a:
            compare(a[k], b[k], path + "." + k)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise ValueError(path)
        for i, x in enumerate(a):
            compare(x, b[i], path + f".{i}")
    elif isinstance(a, float):
        if not isclose(a, b, rel_tol=1e-9, abs_tol=1e-9 if "us" in path else 1e-6):
            raise ValueError((path, a, b))
    elif a != b:
        raise ValueError((path, a, b))
