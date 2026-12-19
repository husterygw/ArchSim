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


def verify(p, doc, geometry):
    q = p.workload
    if p.kind == "gemm" and not q.get("leaf") and not candidate(q["m"], q["n"], q["k"]):
        raise MissingEvidence("no supported inferred library leaf")
    if p.kind == "moe" and "execution" not in geometry:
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
            ready = port.phase(
                "routing", t, s["routing_setup"] + channels * s["alu_ns"] + self.extra_routes * s["launch"]
            )
            self.gate_start = ready
            return ready
        if port.kernel.template == "dsa":
            floor = s["map_setup"] + (len(port.kernel.tasks) - 1) * s["map_step"]
            if isinstance(port.kernel.visitor, PhysicalSparse):
                return port.kernel.visitor.mapping(port, t, floor)
            return port.phase("mapping", t, floor)
        return t

    def after(self, port, index, t):
        if port.kernel.template in ("gate", "down") and not port.kernel.tasks:
            # The generic grid skips empty stages. A captured MoE graph
            # still launches routing, both empty kernels and the combine.
            t = self.before(port, index, t)
            t = port.phase("launch", t, port.s["launch"])
            port.call.stages[-1]["end_ns"] = t
        if port.kernel.template == "gate" and self.cache == "cold" and port.kernel.tasks:
            # With a cold W13, even a single tile must deliver both gate and up
            # panels. Check the per-SM packet stream against the shared bus
            # completion. Each cooperative ring refill joins the two producers.
            s = port.s
            visitor = port.kernel.visitor
            packets = 4 * 128 * visitor.k / (s["packet_bytes_ns"] * s.speed.get("copy", 1))
            refills = ceil(visitor.k / (128 * visitor.depth))
            ready = s["ready_ns"] + s["miss_ns"]
            stream = packets + ready * refills if port.kernel.width > 1 else max(packets, ready * refills)
            deadline = self.gate_start + s["launch"] + stream
            if deadline > t:
                end = port.span("packet_wait", t, deadline)
                port.call.stages[-1]["end_ns"] = end
                return end
        if index == 1:
            return port.phase(
                "combine",
                t,
                port.s["combine_setup"] + self.tokens * self.topk * self.h * 2 / port.rt.rate["l2"],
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
    height = a["tile"][0]
    for label, spec in a["stages"].items():
        gate = label == "w13"
        width = spec.get("cluster", (1, 1, 1))[1]
        cols = ceil(spec["n"] / ((256 if gate else 128) * width))
        tasks = [
            (e, r, c, min(height, count - height * r), 128 * width)
            for e, count in enumerate(a["histogram"])
            for r in range(ceil(count / height))
            for c in range(cols)
        ]
        kernels.append(
            Kernel(
                label,
                "gate" if gate else "down",
                ProductionMatrix(label, spec["k"], height, spec.get("depth", a["depth"])),
                tasks,
                None if spec.get("scheduling") == "static" else sm_count // width,
                width=width,
            )
        )
    # The small block router does not guarantee that W13 weights survive
    # across graph calls. Charge their first touch, retaining intra-call reuse.
    seq = Graph(kernels, "cold" if a.get("cold_entry") else "warm", cfg)
    seq.topk = a.get("topk", 8)
    seq.extra_routes = max(0, len(a.get("signatures", [[]])[0]) - 4) if seq.cache == "cold" else 0
    seq.tokens = a["tokens"]
    seq.experts = a.get("global_num_experts", len(a["histogram"]))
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
        result["signature"] = g["signature"]
        if "execution" in g:
            result.update(
                execution=g["execution"],
                signatures=g["signatures"],
                balanced_assumption=g["balanced_assumption"],
                dispatch_basis="vLLM BF16 routing, K unroll and tile rules"
                if g["selection"] == "inferred"
                else "explicit signature",
            )
        services = {
            "routing": rec["phases_ns"]["w13"]["routing"] / 1000,
            "combine": rec["phases_ns"]["w2"]["combine"] / 1000,
        }
        for s in rec["stages"]:
            services[s["stage"]] = (s["end_ns"] - s["start_ns"]) / 1000
        services["w13"] -= services["routing"]
        result["service_us"] = services
