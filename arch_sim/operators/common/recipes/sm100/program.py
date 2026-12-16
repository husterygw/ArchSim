"""Visitor order, bank identity and kernel boundaries for native providers."""

from dataclasses import dataclass
from math import ceil, log2

from arch_sim.operators.attention.recipes.sm100.online import Dense
from arch_sim.operators.moe.recipes.sm100.fixed import tiles

from .matmul import MatmulTileProgram


@dataclass
class Kernel:
    label: str
    template: str
    visitor: object
    tasks: list
    workers: int | None = None
    width: int = 1


@dataclass
class Sequence:
    kernels: list
    cache: str
    config: dict

    def bank(self, kernel, key, weight, activation):
        if key[1] == "b":
            return weight
        if key[1] == "a" and kernel is self.kernels[0]:
            return activation
        return 0

    def setup(self, s, index):
        k = self.kernels[index]
        if k.template == "grouped":
            setup = s["launch"]
            # A single pair of timing events encloses a graph of repeated calls.
            if not index:
                setup += s["cold"] * (1 / self.config["repeats"] - 1 / 8)
            reserve = 0 if k.workers else s["reserve"]
        else:
            setup = s[k.template + "_setup"]
            if k.template in ("prefill", "decode"):
                reserve = max(0, setup - s["launch"])
            else:
                reserve = s["reserve"]
                if self.cache == "cold":
                    setup += s["cold"]
        return max(0, setup - reserve), reserve

    def transition(self, port, t):
        # One device-wide streaming transform, preserving the allocation used by W2.
        k = self.kernels[1]
        finish = t
        items = 0
        for task in self.kernels[0].tasks:
            key, n = self.kernels[0].visitor.output(task)
            end, _ = port.read(t, ((key, n),))
            finish = max(finish, end)
        for task in k.tasks:
            if task[3] != 0:
                continue
            for i in range((k.visitor.k + 63) // 64):
                key, n = k.visitor.panels(task, i)[0]
                finish = max(finish, port.store(t, key, n, n))
                items += n // 2
        if items:
            finish = max(finish, port.phase("alu", t, port.s["act_launch"] + items * port.s["act_step"]))
        return "swiglu", finish


def program(plan, sm_count, physical_rows=None):
    a = plan.provider.parameters["geometry"]
    if plan.provider.policy.startswith("native.production."):
        from .workers import production

        return production(plan, a, sm_count, physical_rows)
    cache = a["cache"]
    single = {"repeats": 1, "warmup_cycles": 0, "weight_sequence": [0], "reuse_activation": True}
    if "grid" in a:
        m, k = plan.tensors[0].logical_shape
        n = plan.tensors[1].logical_shape[0]
        mt, nt = a["grid"]
        tasks = [
            (0, 0, r, c, min(128, m - 128 * r), min(64, n - 64 * c)) for r in range(mt) for c in range(nt)
        ]
        loop = MatmulTileProgram("matrix", a["stages"], k)
        return Sequence([Kernel("matrix", f"s{a['stages']}", loop, tasks)], cache, single)
    if "kv_steps" in a:
        loop = Dense(a)
        return Sequence([Kernel("core", a["route"], loop, list(loop.tiles()))], cache, single)
    kernels = []
    levels = ceil(log2(len(a["experts"]))) if a["mapping"] == "lookup" else 0
    for stage in ("w13", "w2"):
        if stage not in a["stages"]:
            continue
        g = a["stages"][stage]
        tasks = list(tiles(a["experts"], g["n"], a["order"]))
        workers = (a["workers"] or a["sm_count"]) if a["schedule"] == "static_strided" else None
        kernels.append(
            Kernel(stage, "grouped", MatmulTileProgram(stage, 2, g["k"], True, levels), tasks, workers)
        )
    return Sequence(kernels, cache, a["execution"])
