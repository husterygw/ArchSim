"""Capture launch boundaries of direct vLLM fusion targets, outside any model."""

import argparse
from pathlib import Path

from arch_sim.core.codec import save

from .vector_trace import launches


def capture(out):
    import torch
    import vllm
    from vllm import _custom_ops as ops

    with torch.inference_mode(), torch.device("cuda"):
        torch.manual_seed(42)
        rows, width = 128, 4096
        x = torch.randn(rows, width, dtype=torch.bfloat16)
        residual = torch.randn_like(x)
        w = torch.ones(width, dtype=x.dtype)
        gate_up = torch.randn(rows, 2 * width, dtype=x.dtype)
        fp8 = torch.float8_e4m3fn
        packed = torch.empty(rows, width // 2, dtype=torch.uint8)
        scales = torch.empty(rows, width // 64, dtype=torch.int32)
        global_scale = torch.ones(1, 1, dtype=torch.float32)
        # MiniMax-M3 dense geometry and a synthetic TP shard on one rank.
        positions = torch.arange(rows)
        qkv = torch.randn(rows, (64 + 2 * 4) * 128, dtype=x.dtype)
        cos_sin = torch.randn(rows, 64, dtype=x.dtype)
        q_weight, k_weight = torch.ones(2, 128, dtype=x.dtype)
        ids = positions * 16
        shard = torch.randn(1024, width, dtype=x.dtype)
        targets = {
            "minimax_m3_dense": lambda: ops.fused_minimax_m3_qknorm_rope_kv_insert(
                qkv, q_weight, k_weight, cos_sin, positions, 64, 4, 64, 1e-6
            ),
            "tp_embedding_local": lambda: ops.vocab_parallel_embedding(ids, shard, 0, 1024, 0, 2048, 2048),
            "add_rmsnorm": lambda: ops.fused_add_rms_norm(x, residual, w, 1e-6),
            "add_rmsnorm_fp8_token": lambda: ops.rms_norm_dynamic_per_token_quant(
                x, w, 1e-6, fp8, residual=residual
            ),
            "add_rmsnorm_fp8_block": lambda: ops.rms_norm_per_block_quant(
                x, w, 1e-6, fp8, [1, 128], residual=residual
            ),
            "silu_mul_fp8_block": lambda: ops.silu_and_mul_per_block_quant(gate_up, 128, fp8),
            "silu_mul_nvfp4": lambda: torch.ops._C.silu_and_mul_nvfp4_quant(
                packed, scales, gate_up, global_scale
            ),
        }
        for call in targets.values():
            call()
        records = launches("direct_fusion", list(targets.items()))
        save(
            out,
            {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "vllm": vllm.__version__,
                "input_dtype": str(x.dtype),
                "rows": rows,
                "width": width,
                "minimax_m3_dense": {"q_heads": 64, "kv_heads": 4, "head_dim": 128, "rope_dim": 64},
                "tp_embedding_local": {"shard_rows": 1024, "owned_tokens": 64, "allreduce": False},
                "kernels": {r["shape"]: r["kernels"] for r in records},
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    capture(parser.parse_args().out)
