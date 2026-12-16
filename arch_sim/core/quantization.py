"""One activation, independent of the duration model. Counts include logical
scale writes and distinguish allocation padding from data transferred."""

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Quantization:
    elements: int
    input_bytes: int
    payload_bytes: int
    scale_bytes: int
    global_bytes: int
    scale_storage_bytes: int
    reductions: int
    packed_storage_bytes: int = 0

    @property
    def encoded_bytes(self):
        return self.payload_bytes + self.scale_storage_bytes + self.global_bytes

    def counts(self):
        return {
            "quant_conversions": self.elements,
            "quant_reduce_elements": self.reductions,
            "quant_input_bytes": self.input_bytes,
            "quant_payload_bytes": self.payload_bytes,
            "quant_scale_bytes": self.scale_bytes,
            "quant_scale_storage_bytes": self.scale_storage_bytes,
            "quant_global_bytes": self.global_bytes,
            "pack_input_bytes": self.scale_bytes if self.packed_storage_bytes else 0,
            "pack_storage_bytes": self.packed_storage_bytes,
        }


def quantization(fmt, rows, k, *, groups=1, fused=False):
    """One format identifies a scale layout, never a time coefficient."""
    if min(rows, k) < 0 or groups < 1:
        raise ValueError("invalid activation dimensions")
    n = rows * k * groups
    payload, global_bytes, reduce, packed = n, 0, n, 0
    if fmt == "fp8_static":
        scale = storage = 0
        global_bytes, reduce = 4 * groups, 0
    elif fmt == "fp8_token":
        scale = storage = 4 * rows * groups
    elif fmt in ("fp8_block", "fp8_deep", "fp8_ue8m0"):
        blocks = ceil(k / 128)
        scale = storage = rows * blocks * groups * (1 if fmt == "fp8_ue8m0" else 4)
        if fmt == "fp8_deep":
            packed = groups * ceil(rows / 4) * 4 * ceil(blocks / 4) * 4
    elif fmt in ("nvfp4_linear", "nvfp4_swizzled"):
        if k % 16:
            raise ValueError("incomplete FP4 scale group")
        payload = n // 2
        scale = storage = n // 16
        global_bytes = 4 * groups
        if fmt == "nvfp4_swizzled":
            storage = groups * ceil(rows / 128) * 128 * ceil(k / 64) * 4
    elif fmt in ("mxfp8", "mxfp8_swizzled"):
        scale = storage = groups * rows * ceil(k / 32)
        if fmt == "mxfp8_swizzled":
            storage = groups * ceil(rows / 128) * 128 * ceil(k / 128) * 4
    else:
        raise ValueError("unknown activation layout " + fmt)
    return Quantization(n, n * (4 if fused else 2), payload, scale, global_bytes, storage, reduce, packed)


def linear_quantization(dt, g):
    fmt = {
        "fp8": "fp8_token",
        "fp8_block": "fp8_deep" if g["family"] == "deep" else "fp8_block",
        "nvfp4": "nvfp4_swizzled",
    }[dt]
    return quantization(fmt, g["m"], g["k"])
