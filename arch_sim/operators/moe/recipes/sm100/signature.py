"""Decode TRTLLM symbols using the production contract of the pinned MoeSim."""

import re
from dataclasses import dataclass

from arch_sim.operators.common import Unsupported as UnsupportedKernel

TRTLLM_TILE = re.compile(
    r"_[tT](?P<a>\d+)x(?P<b>\d+)x(?P<k>\d+)[a-z\d]*_s(?P<stages>\d+).*?"
    r"_c(?P<c0>\d+)x(?P<c1>\d+)x(?P<c2>\d+)"
)


@dataclass(frozen=True)
class Stage:
    kind: str
    symbol: str
    tile: tuple[int, int, int] | None = None
    cluster: tuple[int, int, int] | None = None
    stages: int = 0
    scheduling: str = ""
    fused_activation: bool = False
    instruction: tuple[int, int, int] | None = None
    routed: bool = False
    dual_scale_tma: bool = False
    split_k: bool = False


INSTRUCTION = re.compile(r"_m(\d+)x(\d+)x(\d+)_c")
LOCAL_EXPERT_BOUNDARY = "prepared_mxfp8_to_local_combined_tokens"
ROUTED_BOUNDARY = "prepared_routing_to_combined_tokens"
BOUNDARIES = {
    "prepared_router_logits_to_combined_tokens",
    ROUTED_BOUNDARY,
    LOCAL_EXPERT_BOUNDARY,
}


def lower_kernels(names, boundary):
    if boundary not in BOUNDARIES:
        raise UnsupportedKernel(f"unhandled execution boundary {boundary}")
    projections = [i for i, name in enumerate(names) if "bmm_" in name.lower()]
    if len(projections) != 2:
        raise UnsupportedKernel(f"expected two projections, observed {len(projections)}")
    projection_stages = dict(zip(projections, ("w13", "w2")))
    result = []
    for pos, name in enumerate(names):
        symbol = name.split("<", 1)[0].removeprefix("void ")
        lower = symbol.lower()
        if pos in projection_stages:
            match = TRTLLM_TILE.search(name)
            instruction = INSTRUCTION.search(name)
            if boundary == LOCAL_EXPERT_BOUNDARY and "MxE2m1MxE4m3" not in name:
                raise UnsupportedKernel(f"expected an MXFP4×MXFP8 projection: {symbol[:120]}")
            if not match or not instruction:
                raise UnsupportedKernel(f"projection lacks SM100 TRTLLM tile evidence: {symbol[:120]}")
            transposed = "_transOut_" in name
            a, b, k = (int(match[key]) for key in ("a", "b", "k"))
            c0, c1, c2 = (int(match[key]) for key in ("c0", "c1", "c2"))
            if "_schPd" in name:
                scheduling = "persistent"
            elif "_schedS_" in name:
                scheduling = "static"
            else:
                raise UnsupportedKernel(f"unknown TRTLLM scheduler: {symbol[:160]}")
            result.append(
                Stage(
                    projection_stages[pos],
                    symbol,
                    (b, a, k) if transposed else (a, b, k),
                    (c1, c0, c2) if transposed else (c0, c1, c2),
                    int(match["stages"]),
                    scheduling,
                    "swiglu" in lower,
                    tuple(map(int, instruction.groups())),
                    "_rgTma_" in symbol,
                    "_tma_tmaSf_" in symbol,
                    f"_splitK{c2}_" in symbol,
                )
            )
            continue
        if "finalize" in lower or "moe_sum" in lower:
            kind = "weighted_combine"
        elif "routing" in lower or "expertmap" in lower:
            kind = "routing"
        elif "activationdeepseek" in lower:
            kind = "activation_and_quantization"
        elif "act_and_mul" in lower:
            kind = "activation"
        elif any(key in lower for key in ("quant", "absmax_reduction", "cvt_fp16_to_fp4")):
            kind = "input_quantization" if pos < projections[0] else "intermediate_quantization"
            if boundary == LOCAL_EXPERT_BOUNDARY and kind == "input_quantization":
                raise UnsupportedKernel("the local expert trace starts after MXFP8 input quantization")
        elif pos < projections[0] and ("elementwise_kernel" in lower or "memset" in lower):
            kind = "routing_workspace"
        else:
            raise UnsupportedKernel(f"unclassified executed kernel: {symbol[:140]}")
        result.append(Stage(kind, symbol))
    if not any(stage.kind == "weighted_combine" for stage in result):
        raise UnsupportedKernel("missing observed weighted output combination")
    return tuple(result)


def stages_for(c, names, boundary, catalog=None):
    stages = lower_kernels(names, boundary)
    p = c["precision"]
    kinds = [s.kind for s in stages]
    prefix = [] if p == "mxfp4_mxfp8" else ["input_quantization"]
    if p == "fp8_block" and kinds[1:2] == ["routing_workspace"]:
        prefix.append("routing_workspace")
    suffix = (
        ["w13"] + (["activation_and_quantization"] if p == "fp8_block" else []) + ["w2", "weighted_combine"]
    )
    if not any(kinds == prefix + ["routing"] * n + suffix for n in (1, 2)):
        raise UnsupportedKernel("unverified routing, fusion or combine order")
    for s in stages:
        if catalog is not None and s.symbol not in catalog.get(s.kind, ()):
            raise UnsupportedKernel("unverified " + s.kind + " signature: " + s.symbol)
        if not s.tile:
            continue
        marker = {
            "mxfp4_mxfp8": "MxE2m1MxE4m3",
            "nvfp4": "E2m1E2m1",
            "fp8": "E4m3E4m3",
            "fp8_block": "E4m3E4m3",
        }[p]
        if marker not in s.symbol or ("_dsFp8_" in s.symbol) != (p == "fp8_block"):
            raise UnsupportedKernel("kernel dtype mismatch")
    return stages
