"""Replay the actual isolated schedules, independently perturbing each numerical leaf."""

from copy import deepcopy

from arch_sim.hardware import load_device
from arch_sim.operators.attention.recipes.sm100 import worker
from arch_sim.operators.attention.recipes.sm100.critical import compile_work
from arch_sim.operators.gemm.recipes.sm100 import low
from arch_sim.operators.moe.recipes.sm100 import runtime as native_moe
from arch_sim.registry import problem
from arch_sim.transfer.mapping import inventory

from .catalog import CAL, FAMILY, category, leaves
from .routes import ATT, FAM, device, path

SRC = inventory()["b200"]


def split(k):
    if k in (ATT, FAM):
        return k
    return k.split("/")[0]


def barrier(stages):
    nodes = []
    parents = ()
    for stage, lanes in stages.items():
        start = len(nodes)
        for lane, t in lanes.items():
            nodes.append((stage + "." + lane, t * 1000, parents))
        parents = tuple(range(start, len(nodes))) or parents
    return nodes


def longest(nodes):
    end = []
    prev = []
    for _, ns, deps in nodes:
        j = max(deps, key=end.__getitem__, default=None)
        prev.append(j)
        end.append(ns + (end[j] if j is not None else 0))
    j = max(range(len(end)), key=end.__getitem__)
    route = []
    while j is not None:
        route.append(j)
        j = prev[j]
    return max(end) / 1000, route[::-1]


def runner(k, s, p):
    q = problem(s)
    mode = split(k)
    if mode == "moe":
        _, inputs = native_moe.build(q, load_device(), path(k), p)
    elif mode == "gemm":
        shape = tuple(q.workload[x] for x in "mnk")

    def run(pr, change="", graph=False):
        d, factor = device(change)
        if factor != 1:
            pr = deepcopy(pr)
            if mode == "moe":
                pr["peak"]["b200"] *= factor
            elif mode == FAM:
                d["tensor_factor"] = factor
            elif mode == ATT:
                # Perturb only the target peak, keeping the source denominator fixed.
                pr["peaks"]["audit"] = {
                    k: v * factor if k in ("fp8", "fp4") else v for k, v in pr["peaks"]["b200"].items()
                }
                d["device_id"] = "audit"
        if mode == "gemm":
            if change == "l2":
                pr = dict(pr, l2_bw=pr["l2_bw"] * 1.2)
            rates = low.supply(pr, d)
            rates["tensor"] *= factor
            rates["peak"] *= factor
            # Only the explicit L2 floor changes. Other fitted service terms stay fixed.
            g, stages = low.schedule(pr, shape, rates)
            if graph:
                return [barrier(stages)]
            return low.elapsed(stages), tuple(v for a in stages.values() for v in a.values())
        if mode == "moe":
            rates = native_moe.supply(pr, d, "l2" if change == "l2" else "")
            out = native_moe.schedule(inputs, pr, rates)
            if graph:
                return [native_moe.events(r["stages"]) for r in out["routes"]]
            return out["us"], tuple(
                v
                for r in out["routes"]
                for a in r["stages"]
                for v in (
                    a["us"],
                    a["overlap"],
                    *a.get("lanes", {}).values(),
                    *(z[t] for z in a.get("waves", []) for t in ("mma", "copy", "ready")),
                )
            )
        if mode == ATT:
            g = worker.lower(q, pr, d, boost="l2" if change == "l2" else "")
            if graph:
                return [g.nodes()]
            return g.us, tuple(t for _, t, _ in g.nodes())
        if change == "l2":
            pr = deepcopy(pr)
            for z in pr["hardware"]["memory"]["l2"].values():
                for j, v in z.items():
                    z[j] = v * 1.2
            for z in (pr["projection"]["parameters"], pr["v41"]["v41_resources"]["parameters"]["rates"]):
                for j in ("l2_peak", "l2_one"):
                    z[j] *= 1.2
        r, raw = compile_work(q.workload, q.boundary, pr, SRC, d)
        return [raw] if graph else (r["latency_us"], tuple(ns for _, ns, _ in raw))

    return run


def params(k, p):
    for label, obj, j in leaves(p):
        src = k
        if k == FAM and label.split(".")[0] not in ("batch", "critical"):
            src = FAMILY
        if category(src, label) in CAL:
            yield label, obj, j
