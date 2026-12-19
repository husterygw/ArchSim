"""SM100 BF16 production dispatch: compose observed vLLM kernels by stage."""

from functools import lru_cache
from math import ceil

from arch_sim.core.codec import digest
from arch_sim.core.errors import Unsupported
from arch_sim.hardware.registry import source_spec

from .dispatch import inventory, routing
from .precision import BOUNDARY
from .signature import lower_kernels
from .templates import choose


def wrapper_keys(h, t, total):
    # TRTLLM specializes the routing shared buffers by expert and token bounds.
    bucket = next((b for b in (4, 16, 64, 128, 256) if t <= b), 2048 if total >= 160 and t > 1024 else 1024)
    route = f"route.{max(total, 128)}.{bucket}"
    return route, f"combine.{int(ceil(h / 256) * t >= 1184)}"


@lru_cache(maxsize=8192)
def select(h, i, e, t, total, topk=8, sms=None):
    if total > 2048 or topk > min(32, total) or i % 128 or h % 128:
        raise Unsupported("outside TRTLLM BF16 alignment or routing limits")
    bank = inventory()["bf16"]
    route, combine = wrapper_keys(h, t, total)
    gate, down = choose("bf16", h, i, e, topk, t, sms or source_spec()["num_sms"])
    # Keep full C++ signatures where known. New routing specializations
    # are represented by ordered base symbols, not invented C++ names.
    prefix = bank.get(route) if topk == 8 else None
    if prefix is None:
        prefix = routing(t, total, False)
    names = (*prefix, gate.symbol, down.symbol, *bank[combine])
    stages = lower_kernels(names, BOUNDARY)
    gate, down = stages[-3:-1]
    if not gate.fused_activation or any(
        s.cluster not in ((1, 1, 1), (1, 2, 1))
        or s.tile[1:] != (128, 128)
        or s.tile[0] not in (8, 16, 32, 64)
        for s in (gate, down)
    ):
        raise Unsupported("unsupported BF16 projection geometry")
    return digest(names), tuple(s.symbol for s in stages), gate, down
