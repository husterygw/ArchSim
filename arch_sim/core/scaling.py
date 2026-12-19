"""Device-wide ratios measured relative to an explicit source protocol."""

from dataclasses import dataclass
from math import isfinite

from ..core.errors import MissingEvidence


@dataclass(frozen=True)
class DeviceScaling:
    sku: str
    sms: float
    tensor: float
    scalar: float
    hbm: float
    capacity: float
    hbm_base_Bps: float

    @classmethod
    def between(cls, target, source):
        base = target.get("source_hbm_Bps", source["hbm_bandwidth_Bps"])

        def ratio(key, denom=None):
            top = target[key]
            bottom = source[key] if denom is None else denom
            if not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (top, bottom)):
                raise MissingEvidence("invalid scaling input " + key)
            return top / bottom

        name = target.get("rate_key", target["device_id"])
        return cls(
            name,
            ratio("num_sms"),
            ratio("bf16_tensor_flops_s"),
            ratio("scalar_flops_s"),
            ratio("hbm_bandwidth_Bps", base),
            ratio("l2_capacity_bytes"),
            base,
        )

    @property
    def tensor_per_sm(self):
        return self.tensor / self.sms

    @property
    def clock(self):
        """Per-SM scalar throughput proxy. Target clocks and L2 rates remain assumptions."""
        return self.scalar / self.sms

    def resources(self, target):
        """Device-wide ratios. Optional independent supplies are relative to B200.

        Without measurements, assume the same on-chip throughput per
        scalar FLOP. Keep the override separate from a changed SM count.
        """
        rates = {
            "bf16": self.tensor,
            "scalar": self.scalar,
            "hbm": self.hbm,
            "clock": self.clock,
            "l2": self.scalar,
            "sfu": self.scalar,
            "copy": self.scalar,
        }
        for key, value in target.get("service_ratios", {}).items():
            if (
                key not in ("sfu", "copy", "l2")
                or type(value) not in (int, float)
                or not isfinite(value)
                or value <= 0
            ):
                raise MissingEvidence("invalid conditional service ratio " + str(key))
            rates[key] = value
        return rates

    def moe_factor(self, target, key):
        """BF16 MoE. Copy and output services are local, L2 is card-wide."""
        if key in {
            "grouped_issue",
            "grouped_readout",
            "s2_ready",
            "s3_ready",
            "ready_ns",
            "masked_store",
            "scalar_store",
            "linear_store",
        }:
            return self.resources(target)["copy"] / self.sms
        if key in {"lookup", "visit", "map_step", "act_step"}:
            return self.clock
        return self.attention_factor(target, key)

    def gemm_factor(self, target, key):
        if key in {
            "miss_ns",
            "linear_store",
            "ready_ns",
            "s2_ready",
            "s3_ready",
            "s2_issue",
            "s3_issue",
            "readout",
        }:
            return self.resources(target)["copy"] / self.sms
        return self.attention_factor(target, key)

    def attention_factor(self, target, key):
        """Shared per-SM local services and device-wide L2 for window recipes."""
        rates = self.resources(target)
        if key == "l2_bytes_ns":
            return rates["l2"]
        if key in ("scores_ns", "exp2_ns"):
            return rates["sfu"] / self.sms
        if key in (
            "cp_latency",
            "gather_bytes_ns",
            "packet_bytes_ns",
            "stream_bytes_ns",
            "write_bytes_ns",
            "store_bytes_ns",
        ):
            return rates["copy"] / self.sms
        return 1.0

    def peak(self, rates, kind=None):
        if self.sku not in rates:
            raise MissingEvidence("missing precision peak for " + self.sku)
        peak = rates[self.sku] if kind is None else rates[self.sku].get(kind)
        if type(peak) not in (int, float) or not isfinite(peak) or peak <= 0:
            raise MissingEvidence("invalid precision peak")
        return peak


def equivalent_load(active, per_lane, aggregate):
    """Map demand into a measured saturation curve by injection / total supply.

    An HBM channel is shared by the device. Adding idle SMs alone cannot lower
    the request rate of a fixed set of CTAs. L2 supply may scale with SMs.
    """
    if active < 0 or min(per_lane, aggregate) <= 0:
        raise ValueError("invalid activity or supply")
    return active * per_lane / aggregate
