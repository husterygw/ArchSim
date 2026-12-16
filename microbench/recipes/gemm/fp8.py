import os


def configure_compiler():
    for key in ("OMP_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS"):
        if os.environ.setdefault(key, "1") != "1":
            raise ValueError(f"{key}=1 is required for the calibrated FP8 protocol")


def configure_block_compiler():
    # A mixed shape sweep specializes the shared QuantFP8.forward_native graph.
    # Eager fallback changes the quantized tensor's row stride for a padded K.
    from torch._dynamo import config

    config.recompile_limit = 128
    config.accumulated_recompile_limit = 512
    config.fail_on_recompile_limit_hit = True
    return {
        "recompile_limit": config.recompile_limit,
        "accumulated_recompile_limit": config.accumulated_recompile_limit,
        "fail_on_recompile_limit_hit": config.fail_on_recompile_limit_hit,
    }


def warm_fp8_quant():
    """Prime dynamic quantization with the same decode and prefill layouts on each shard."""
    import torch
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    op = QuantFP8(static=False, group_shape=GroupShape.PER_TOKEN)
    for m, k in ((1, 4096), (64, 4096), (64, 2048)):
        op(torch.ones((m, k), device="cuda", dtype=torch.bfloat16), None, None)
    torch.cuda.synchronize()
    return op


def geometry(m, k):
    # Logical output tile per hardware cluster: swapAB changes the logical axes.
    if m <= 16:
        return "swap32", 32, 256, 128, 4
    if m == 64 and k < 4096:
        return "direct64", 64, 64, 128, 1
    if m <= 64:
        return "swap64", 64, 256, 256, 4
    if m <= 256:
        return "direct128", 128, 128, 128, 2
    return "direct256", 256, 256, 128, 4
