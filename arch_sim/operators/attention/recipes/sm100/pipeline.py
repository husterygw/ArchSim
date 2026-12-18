"""SM100 attention services. Counts are issued work on one critical CTA.

A measured steady interval is a constraint on the maximum, not a second
cost to add to it. With no isolated timing for a lane, keep its relative
share from independent service probes. No endpoint or target timings.
"""

from dataclasses import dataclass
from math import isfinite

from arch_sim.core.scaling import DeviceScaling


def supplies(p, source, target):
    scale = DeviceScaling.between(target, source)
    ratios = scale.resources(target)
    for name, peak in (("fp8_block", "fp8"), ("nvfp4", "fp4")):
        ratios[name] = scale.peak(p["peaks"], peak) / p["peaks"]["b200"][peak]
    # No distinct block-scaled target peak is published.
    ratios["mxfp8"] = ratios["fp8"] = ratios["fp8_block"]
    if "tensor_factor" in target:
        # Counterfactual BF16 is already represented in the device spec.
        for key in ("fp8", "fp8_block", "mxfp8", "nvfp4"):
            ratios[key] *= target["tensor_factor"]
    return ratios


@dataclass(frozen=True)
class Tile:
    rows: int
    keys: int
    qk: int
    value: int
    payload: int
    precision: str = "bf16"

    @property
    def scores(self):
        return self.rows * self.keys

    def work(self):
        return {
            "qk_flops": 2 * self.scores * self.qk,
            "pv_flops": 2 * self.scores * self.value,
            "exp2": self.scores if self.value else 0,
            "scalar_ops": self.scores * 3 if self.value else 2 * self.scores,
            "copy_bytes": self.keys * self.payload,
            "precision": self.precision,
        }

    def reference(self, rates):
        """Return parallel constraints in us. QK and PV share the MMA pipe.

        The packet probe bounds ingress to SMEM. TMEM/SMEM internal
        handoffs remain inside the observed interval, without an invented
        independent peak. Index logits have no softmax or PV.
        """
        w = self.work()
        src = {
            "qk_pv": (w["qk_flops"] + w["pv_flops"]) * rates["tc_ns"] / 1048576 / 1000,
            "scalar": w["scalar_ops"] * rates["alu_ns"] / 1000,
            "copy": w["copy_bytes"] / rates["copy_bytes_us"],
        }
        if self.precision != "bf16":
            src["qk_pv"] /= rates["fp8_ratio"]
        if self.value:
            src["sfu"] = w["exp2"] * rates["exp2_ns"] / 1000
        return src

    def scale(self, src, ratios, sms):
        return {k: t * (sms / ratios[self.precision if k == "qk_pv" else k]) for k, t in src.items()}

    def split_first(self, setup, rates, ratios, sms):
        ref = self.reference(rates)
        total = sum(ref.values())
        credit = min(setup, total)
        return self.scale(ref, ratios, sms), credit, total

    def first(self, setup, rates, ratios, sms):
        """Exchange the identified work in a shell containing the first tile.

        No prior tile can hide ingress -> QK -> normalization -> PV. Keep
        the unidentifiable residual fixed and cap exposure by the shell.
        """
        work, credit, total = self.split_first(setup, rates, ratios, sms)
        return setup + credit * (sum(work.values()) / total - 1), work, credit

    def lanes(self, rates, ratios, sms, *, interval=None, online=None):
        src = self.reference(rates)

        def normalize(keys, time):
            if not isfinite(time) or time < 0:
                raise ValueError("invalid tile interval")
            roof = max(src[k] for k in keys)
            for k in keys:
                src[k] = time * (src[k] / roof)

        if online is not None:
            # Paged GQA measured the online and producer intervals separately.
            normalize(("scalar", "sfu"), online)
            normalize(("qk_pv", "copy"), interval)
        elif interval is not None:
            normalize(src, interval)
        return self.scale(src, ratios, sms)


def pipeline_rates(p):
    pr = p["projection"]
    pr = pr.get("parameters", pr)
    return dict(p["tile_rates"], copy_bytes_us=pr["l2_one"], fp8_ratio=pr["fp8_block"] / pr["bf16"])


@dataclass(frozen=True)
class DecodePipeline:
    """One critical split, with pipelined issue slots and data-ready latencies.

    A service interval limits successive issues on one resource. It is
    distinct from the startup latency seen by a dependent instruction.
    In particular QK and PV share ONE Tensor reservation per iteration.
    """

    depth: int
    latency: dict

    @classmethod
    def from_tile(cls, depth, tile, work, fraction):
        if depth < 1 or not 0 <= fraction <= 1:
            raise ValueError("invalid decode pipeline")
        tc = work["qk_pv"] * fraction
        qk = tc * tile.qk / (tile.qk + tile.value)
        return cls(
            depth,
            {
                "copy": work["copy"] * fraction,
                "qk": qk,
                "scalar": work["scalar"] * fraction,
                "sfu": work["sfu"] * fraction,
                "pv": tc - qk,
            },
        )

    def duration(self, lanes):
        # Uniform critical split. HBM and L2 supply one tile before the
        # first issue. Each further issue waits for the slowest resource.
        memory = max(lanes["hbm"], lanes["l2"])
        steady = max(lanes.get(k, 0) for k in ("qk_pv", "copy", "scalar", "sfu"))
        return sum(self.latency.values()) + max(memory, memory / self.depth + steady)

    def emit(self, nodes, prefix, root, lanes):
        """Expand the exact recurrence, including online and output order."""
        gates = {}
        previous_pv = root
        for i in range(self.depth):

            def event(name, us, *parents, index=i):
                nodes.append((f"{prefix}.tile{index}.{name}", us * 1000, tuple(dict.fromkeys(parents))))
                return len(nodes) - 1

            for tier in ("hbm", "l2"):
                gates[tier] = event(tier, lanes[tier] / self.depth, gates.get(tier, root))
            ready = (gates["hbm"], gates["l2"])
            for op, delay in self.latency.items():
                if op == "pv":
                    # PV accumulates the normalized output in tile order.
                    previous_pv = event("pv.ready", delay, *ready, previous_pv)
                    continue
                lane = "qk_pv" if op == "qk" else op
                issue = event(op + ".issue", 0, *ready, gates.get(lane, root))
                if i + 1 < self.depth:
                    gates[lane] = event(lane, lanes[lane] / (self.depth - 1), issue)
                ready = (event(op + ".ready", delay, issue),)
        return (previous_pv,)
