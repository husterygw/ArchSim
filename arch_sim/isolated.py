"""Execute an isolated, already scheduled service DAG with either exact solver."""

import os
from dataclasses import replace

from arch_sim.hardware.registry import resource_model
from arch_sim.memory.cache import RegionCache

from .core.plan import (
    EventRef,
    EventSpec,
    ResourceDemand,
    ResourceRef,
    TaskProviderSpec,
    TileProgram,
    WorkgroupSpec,
)
from .engine.binding import Invocation
from .engine.reference import Engine
from .hardware import Domain


def reference(nodes, hw, plan, trace, call, group_id="moe", state_ops=None):
    ops = []
    domains = {}
    for key, ns, parents in nodes:
        deps = tuple(EventRef(nodes[j][0]) for j in dict.fromkeys(parents))
        if state_ops and key in state_ops:
            action, ref = state_ops[key]
            ops.append(EventSpec(key, action, deps, state=ref))
        elif ns and not key.endswith((".handoff", ".ready", ".repeat_and_turn")):
            domains["device." + key] = Domain(key, "event", "fixed_slots", duration_ns=ns)
            request = ResourceDemand(ResourceRef(key), key, 1, "event")
            ops.append(EventSpec(key, "service", deps, service=request))
        else:
            ops.append(EventSpec(key, "delay", deps, delay_ns=ns))
    group = WorkgroupSpec(group_id, TileProgram(tuple(ops)), kind="measured_cohort")
    static = replace(plan, provider=TaskProviderSpec(), workgroups=(group,), primitive_requirements=())
    device = replace(hw, domains=domains)
    return Engine(
        [Invocation(call, static)],
        device,
        (),
        (),
        trace,
        RegionCache(hw.l2_bytes, resource_model(hw).sector_bytes),
    ).run()


def fast(nodes):
    if os.getenv("ARCHSIM_DISABLE_NATIVE") != "1":
        try:
            from .fast._native import critical_path
        except (ImportError, OSError):
            pass
        else:
            return "cpp", critical_path([t for _, t, _ in nodes], [d for _, _, d in nodes])
    ends = []
    for _, time, parents in nodes:
        ends.append(time + max((ends[i] for i in parents), default=0.0))
    return "python", ends
