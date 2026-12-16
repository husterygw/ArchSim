"""Partial production services on the shared SM allocator and memory queues."""

from math import ceil

from arch_sim.core.errors import MissingEvidence
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.attention.recipes.sm100.sparse import PhysicalSparse, Sparse
from arch_sim.operators.common import Unsupported

from .matmul import ProductionMatrix
from .production import physical
from .program import Kernel, Sequence


def candidate(m, n, k):
    # A two-CTA 256-square wave only pays off at high tile utilization.
    groups = ceil(m / 256) * ceil(n / 256)
    return (
        n % 256 == 0
        and m >= 256
        and k >= 256
        and m * n >= 0.9 * groups * 256**2
        and groups >= source_spec()["num_sms"] // 2
    )


def verify(p, doc):
    q = p.workload
    if p.kind == "gemm" and not q.get("leaf") and not candidate(q["m"], q["n"], q["k"]):
        raise MissingEvidence("no supported inferred library leaf")
    if p.kind == "moe":
        if q.get("signature") not in doc["signatures"]:
            raise Unsupported("requires observed BF16 graph signature")
        if [q["num_experts"], q["num_tokens"]] not in doc["signatures"][q["signature"]]:
            raise Unsupported("signature outside expert domain")


class Graph(Sequence):
    def setup(self, s, index):
        key = self.kernels[index].template
        if key == "dsa":
            return s["sparse_launch"], 0
        if key == "nvjet":
            return s["launch"], 0
        return s["launch"], 0

    def before(self, port, index, t):
        if index:
            return t
        s = port.s
        if port.kernel.template == "gate":
            channels = self.tokens * self.experts
            return port.phase("routing", t, s["routing_setup"] + channels * s["alu_ns"])
        if port.kernel.template == "dsa":
            floor = s["map_setup"] + (len(port.kernel.tasks) - 1) * s["map_step"]
            if isinstance(port.kernel.visitor, PhysicalSparse):
                return port.kernel.visitor.mapping(port, t, floor)
            return port.phase("mapping", t, floor)
        return t

    def after(self, port, index, t):
        if index == 1:
            return port.phase(
                "combine", t, port.s["combine_setup"] + self.tokens * 8 * self.h * 2 / port.rt.rate["l2"]
            )
        return t


def production(plan, a, sm_count, physical_rows=None):
    cfg = {"repeats": 1, "warmup_cycles": 0, "weight_sequence": [0], "reuse_activation": True}
    q = plan.provider.parameters["problem"]["workload"]
    if "leaf" in a:
        cfg.update(weight_sequence=list(range(6)), repeats=6, warmup_cycles=1)
        m, n, k = a["m"], a["n"], a["k"]
        mt, nt = a["grid"]
        tasks = [
            (0, r, c, min(256, m - 256 * r), min(256, n - 256 * c))
            for start in range(0, mt, 8)
            for c in range(nt)
            for r in range(start, min(mt, start + 8))
        ]
        return Graph(
            [Kernel("linear", "nvjet", ProductionMatrix("linear", k), tasks, width=2)], "rotating", cfg
        )
    if "batch" in a:
        rows = physical_rows if physical_rows is not None else list(enumerate(physical(q)))
        visitor = (
            PhysicalSparse(len(rows), a["batch"] * ceil(a["n"] / 64), q.get("cache_state", "warm"))
            if a.get("physical")
            else Sparse()
        )
        return Graph(
            [Kernel("attention", "dsa", visitor, rows, width=2)],
            "warm",
            cfg,
        )
    kernels = []
    for label, spec in a["stages"].items():
        gate = label == "w13"
        cols = spec["n"] // (256 if gate else 128)
        tasks = [
            (e, r, c, min(8, count - 8 * r), 128)
            for e, count in enumerate(a["histogram"])
            for r in range(ceil(count / 8))
            for c in range(cols)
        ]
        kernels.append(
            Kernel(label, "gate" if gate else "down", ProductionMatrix(label, spec["k"]), tasks, sm_count)
        )
    seq = Graph(kernels, "warm", cfg)
    seq.tokens = a["tokens"]
    seq.experts = len(a["histogram"])
    seq.h = a["hidden"]
    return seq


def describe(result, plan):
    spec = plan.provider.parameters["problem"]
    kind = spec["kind"]
    g = plan.provider.parameters["geometry"]
    rec = next(iter(result["invocations"].values()))
    result.update(
        model_kind="native_partial",
        recipe_id=plan.recipe_id,
        coverage=["cluster_residency", "panel_fifo", "production_bf16"],
        selection=g.get("selection", "observed_signature"),
        opaque={
            "attention": ["mapping", "row_shell"],
            "gemm": ["cooperative_mainloop", "epilogue"],
            "moe": ["routing", "fused_swiglu", "combine"],
        }[kind],
    )
    result["assumptions"] += [
        "isolated graph, no external overlap",
        "exclusive TMEM reservation",
        "six-slot K ring with aggregated transfer requests"
        if "traffic_by_buffer" in result and kind == "gemm"
        else "compressed contiguous K panels",
    ]
    if kind == "gemm" and "traffic_by_buffer" in result:
        result["coverage"] += ["six_slot_ring", "asynchronous_store_drain"]
        result["worker_phase_us"] = {k: v / 1000 for k, v in rec["phases_ns"]["linear"].items()}
    if kind == "attention" and g.get("physical"):
        result["coverage"] += ["physical_indices", "mapping_traffic"]
        result["cache_state"] = spec["workload"].get("cache_state", "warm")
    if kind == "attention":
        mapping = rec["phases_ns"]["attention"]["mapping"] / 1000
        result["service_us"] = {"mapping": mapping, "attention": result["latency_us"] - mapping}
    elif kind == "moe":
        services = {
            "routing": rec["phases_ns"]["w13"]["routing"] / 1000,
            "combine": rec["phases_ns"]["w2"]["combine"] / 1000,
        }
        for s in rec["stages"]:
            services[s["stage"]] = (s["end_ns"] - s["start_ns"]) / 1000
        services["w13"] -= services["routing"]
        result["service_us"] = services
