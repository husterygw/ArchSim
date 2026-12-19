"""Resolve model-level parallelism before building the local expert program."""

from dataclasses import dataclass

from arch_sim.core.errors import Unsupported
from arch_sim.core.validate import integer


@dataclass(frozen=True, slots=True)
class LocalMoEWorkload:
    global_experts: int
    local_experts: int
    offset: int
    hidden: int
    intermediate: int
    dtype: str

    def __post_init__(self):
        if integer(self.offset, 0) + integer(self.local_experts) > integer(self.global_experts):
            raise ValueError("local experts outside global range")
        integer(self.hidden)
        integer(self.intermediate)

    @classmethod
    def shard(cls, total, hidden, intermediate, dtype, tp, ep, rank):
        tp, ep = integer(tp), integer(ep)
        if integer(rank, 0) >= ep or integer(total) < ep or integer(intermediate) % tp:
            raise ValueError("invalid MoE parallel partition")
        if tp > 1 and ep > 1:
            raise Unsupported("use effective vLLM MoE parallelism or explicit local dimensions")
        each, extra = divmod(total, ep)
        return cls(
            total,
            each + int(rank < extra),
            each * rank + min(rank, extra),
            hidden,
            intermediate // tp,
            dtype,
        )

    def physical(self):
        # vLLM TRTLLM allocates padded BF16 and MX weights before dispatch.
        h, i = self.hidden, self.intermediate
        if self.dtype == "mxfp4_mxfp8":
            h = (h + 255) // 256 * 256
        if self.dtype in ("bf16", "mxfp4_mxfp8"):
            i = (i + 127) // 128 * 128
        return h, i
