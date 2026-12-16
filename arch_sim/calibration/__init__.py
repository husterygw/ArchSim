"""Select an offline primitive builder only for measured architectures."""

from arch_sim.core.errors import Unsupported
from arch_sim.hardware.registry import DEFAULT_DEVICE, specification

SUPPORTED = ("b200",)


def build(raw, imports, out, device=DEFAULT_DEVICE):
    if device not in SUPPORTED or specification(device)["resource_arch"] != "sm100":
        raise Unsupported(f"no primitive calibration for {device}")
    from .sm100 import build as build_sm100

    return build_sm100(raw, imports, out)
