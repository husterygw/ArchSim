"""Device-wide ratios measured relative to an explicit source protocol."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from types import MappingProxyType

from ..core.codec import load
from ..core.errors import MissingEvidence

# Read specifications once. Neither a runtime benchmark nor a mutable profile.
B200 = MappingProxyType(load(Path(__file__).parents[1] / "transfer" / "targets.json")["b200"])
# Auxiliary MoE traffic was calibrated at this sustained service, in B/µs.
AUX_HBM_BYTES_US = 7.7e6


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
    def between(cls, target, source=B200):
        base = target.get("source_hbm_Bps", source["hbm_bandwidth_Bps"])

        def ratio(key, denom=None):
            top = target[key]
            bottom = source[key] if denom is None else denom
            if not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (top, bottom)):
                raise MissingEvidence("invalid scaling input " + key)
            return top / bottom

        name = target["device_id"]
        return cls(
            "b300" if name == "b300_148" else name,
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
