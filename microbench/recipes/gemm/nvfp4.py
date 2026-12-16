"""B200 vLLM compressed-tensors NVFP4 W4A4 operator and isolated service probes."""

import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from microbench.common.measurement import snapshot
from microbench.recipes.gemm.fp8 import configure_compiler


def setup(stack, device):
    configure_compiler()
    state = snapshot(device)
    os.environ["CUDA_VISIBLE_DEVICES"] = state["uuid"]
    import torch
    import vllm
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )

    if (
        state["name"] != "NVIDIA B200"
        or vllm.__version__ != "0.32.0"
        or os.environ.get("VLLM_BATCH_INVARIANT", "0") != "0"
    ):
        raise ValueError("expected B200 vLLM 0.32.0 default dispatch")
    torch.set_default_dtype(torch.bfloat16)
    tmp = stack.enter_context(TemporaryDirectory())
    cfg = VllmConfig()
    stack.enter_context(set_current_vllm_config(cfg))
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method="file://" + tmp + "/init",
        backend="nccl",
    )
    stack.callback(destroy_distributed_environment)
    ensure_model_parallel_initialized(1, 1)
    stack.callback(destroy_model_parallel)
    cfg.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(model_type=""),
        model="collector_dummy",
        is_moe=False,
    )
    stack.enter_context(torch.inference_mode())
    return state, tmp


def layers_for(n, k, count, check_scales=False):
    import torch
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    args = {
        "num_bits": 4,
        "type": "float",
        "strategy": "tensor_group",
        "group_size": 16,
        "symmetric": True,
        "dynamic": False,
    }
    config = CompressedTensorsConfig.from_config(
        {
            "quant_type": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "global_compression_ratio": 1.0,
            "config_groups": {
                "group_0": {
                    "weights": args,
                    "input_activations": args,
                    "targets": ["Linear"],
                    "output_activations": None,
                }
            },
        }
    )
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
    layers = []
    refs = []
    for _ in range(count):
        with torch.device("cuda"):
            layer = RowParallelLinear(
                k,
                n,
                bias=False,
                skip_bias_add=True,
                params_dtype=torch.bfloat16,
                quant_config=config,
                return_bias=True,
                disable_tp=True,
                prefix="",
            )
        layer.weight_packed.random_(0, 256)
        layer.input_global_scale.fill_(4 if check_scales else 1)
        layer.weight_global_scale.fill_(2 if check_scales else 1)
        layer.weight_scale.copy_(
            torch.randint(-2, 2, layer.weight_scale.shape, device="cuda", dtype=torch.int8).float().exp2()
        )
        cols = [0, n // 2, n - 1]
        w = layer.weight_packed[cols].long()
        ref = torch.stack([lut[w % 16], lut[w // 16]], -1).flatten(1) * layer.weight_scale.float()[
            cols
        ].repeat_interleave(16, 1)
        refs.append(ref / 2 if check_scales else ref)
        layer.quant_method.process_weights_after_loading(layer)
        layers.append(layer)
    return layers, torch.stack(refs).double()
