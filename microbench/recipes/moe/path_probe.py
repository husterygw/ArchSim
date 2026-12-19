"""Rank-local FusedMoE controls for vLLM 0.32 and the 0.24 archive."""

import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import flashinfer
import torch
import vllm
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state as ps
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.fused_moe import layer
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.v1.worker.workspace import init_workspace_manager

from .graph import timed, trace_graph

DEVICE = torch.device("cuda", 0)
OLD = vllm.__version__ == "0.24.0"
COUNTS = (512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384)


class ControlRouter(FusedTopKRouter):
    @property
    def routing_method_type(self):
        return RoutingMethodType.Renormalize


def environment(stack, use_worker):
    if torch.cuda.get_device_name(0) != "NVIDIA B200" or vllm.__version__ not in ("0.32.0", "0.24.0"):
        raise ValueError("unverified platform")
    torch.cuda.set_device(0)
    torch.set_default_dtype(torch.bfloat16)
    tmp = stack.enter_context(TemporaryDirectory())
    cfg = worker_config(tmp) if use_worker else VllmConfig()
    stack.enter_context(set_current_vllm_config(cfg))
    ps.init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method="file://" + tmp + "/init",
        backend="nccl",
    )
    stack.callback(ps.destroy_distributed_environment)
    ps.ensure_model_parallel_initialized(1, 1)
    stack.callback(ps.destroy_model_parallel)
    init_workspace_manager(DEVICE)
    if not use_worker:
        cfg.model_config = SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(model_type="qwen3_moe"),
            model="moe_probe",
            quantization_config=None,
            is_moe=True,
        )
    cfg.scheduler_config.max_num_batched_tokens = max(COUNTS)
    stack.enter_context(torch.inference_mode())
    return cfg


def nvfp4():
    args = {
        "num_bits": 4,
        "type": "float",
        "strategy": "tensor_group",
        "group_size": 16,
        "symmetric": True,
        "dynamic": False,
    }
    fmt = "nvfp4-pack-quantized"
    group = {
        "format": fmt,
        "weights": args,
        "input_activations": args,
        "output_activations": None,
        "targets": ["Linear"],
    }
    return CompressedTensorsConfig.from_config(
        {"quant_method": "compressed-tensors", "format": fmt, "config_groups": {"group_0": group}}
    )


def quantization(dtype):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config

    if dtype == "fp8_block":
        return Fp8Config(
            is_checkpoint_fp8_serialized=True, activation_scheme="dynamic", weight_block_size=[128, 128]
        )
    if dtype == "fp8":
        return ModelOptFp8Config(
            quant_method="FP8",
            is_checkpoint_fp8_serialized=True,
            kv_cache_quant_method=None,
            exclude_modules=[],
        )
    if dtype != "nvfp4":
        raise ValueError(dtype)
    return nvfp4()


def build(control, h=6144, i=2560, e=160, k=8, dtype="nvfp4", modular=False):
    factory = layer.FusedMoE if OLD else layer.FusedMoEFactory
    torch.manual_seed(4863)
    mod = (
        factory(
            num_experts=e,
            top_k=k,
            hidden_size=h,
            intermediate_size=i,
            params_dtype=torch.bfloat16,
            renormalize=not modular,
            router=ControlRouter(k, e) if control else None,
            quant_config=quantization(dtype),
            tp_size=1,
            dp_size=1,
            pcp_size=1,
            prefix=f"probe_{control}_{dtype}_{e}_{h}_{i}_{k}",
            activation="silu",
        )
        .to(DEVICE)
        .eval()
    )
    ex = mod.routed_experts
    for name, param in sorted(ex.named_parameters(recurse=False)):
        if "scale" in name:
            param.fill_(1.0)
        elif param.dtype == torch.uint8:
            param.random_(0, 256)
        elif param.is_floating_point():
            param.fill_(0.01)
        else:
            raise ValueError((name, param.dtype))
    ex.quant_method.process_weights_after_loading(ex)
    return mod


def inputs(t, h=6144, e=160, k=8):
    torch.manual_seed(10000 + t)
    x = torch.randn((t, h), device=DEVICE) * 0.25
    row = torch.arange(t, device=DEVICE)[:, None]
    ids = (row + torch.arange(k, device=DEVICE)[None, :] * ((e + k - 1) // k)) % e
    logits = torch.full((t, e), -80.0, dtype=torch.float32, device=DEVICE)
    logits.scatter_(1, ids, 0.0)
    return x, logits, torch.bincount(ids.flatten(), minlength=e).tolist()


def bind(mod, x, logits, direct):
    ex = mod.routed_experts
    if not ex.quant_method.is_monolithic:
        weights, ids = logits.softmax(1).topk(8, dim=1)
        ids = ids.int()
        return lambda: ex.forward_modular(x, weights, ids)
    if direct:
        kernel = ex.quant_method.moe_kernel
        return lambda: kernel.apply_monolithic(
            hidden_states=x,
            w1=ex.w13_weight,
            w2=ex.w2_weight,
            router_logits=logits,
            activation=ex.activation,
            global_num_experts=ex.global_num_experts,
            expert_map=ex.expert_map,
            apply_router_weight_on_input=False,
            routing_sink=None,
        )

    def call():
        get_forward_context().moe_layer_index = 0
        return mod(x, logits)

    return call


def worker_config(tmp):
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig

    config = {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "num_hidden_layers": 1,
        "num_attention_heads": 96,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_size": 6144,
        "moe_intermediate_size": 2560,
        "num_experts": 160,
        "num_experts_per_tok": 8,
        "norm_topk_prob": True,
        "max_position_embeddings": 32768,
    }
    Path(tmp, "config.json").write_text(json.dumps(config))
    model = ModelConfig(
        model=tmp, tokenizer=tmp, skip_tokenizer_init=True, dtype="bfloat16", max_model_len=max(COUNTS)
    )
    return VllmConfig(
        model_config=model,
        cache_config=CacheConfig(block_size=16),
        scheduler_config=SchedulerConfig(
            max_model_len=max(COUNTS),
            max_num_batched_tokens=max(COUNTS),
            max_num_seqs=8,
            is_encoder_decoder=False,
        ),
    )


class SingleLayer(torch.nn.Module):
    """Skip unrelated layers. The real runner supplies the forward context."""

    def __init__(self, mod):
        super().__init__()
        self.mod = mod
        self.x, self.logits, _ = inputs(max(COUNTS))
        self.measure = None

    def forward(self, input_ids, **kwargs):
        n = len(input_ids)
        if self.measure:
            return self.measure()
        return self.mod(self.x[:n], self.logits[:n])


def worker(cfg, mod):
    from vllm.model_executor.warmup.kernel_warmup import flashinfer_autotune
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    runner = GPUModelRunner(cfg, DEVICE)
    runner.model = SingleLayer(mod)
    runner._dummy_run(512, skip_eplb=True, is_profile=True)
    assert cfg.kernel_config.enable_flashinfer_autotune
    flashinfer_autotune(runner)
    return runner


def measure(call):
    torch.cuda._sleep(100_000_000)
    torch.cuda.synchronize()
    start = time.time()
    _, samples = timed(call, 18, 1)
    return start, time.time(), samples


def measure_worker(runner, call, shape):
    captures = []

    def inside():
        trace = trace_graph(call, shape, 1)
        captures.append((trace, measure(call)))
        return trace[2]

    runner.model.measure = inside
    try:
        runner._dummy_run(shape[0], skip_eplb=True, is_profile=True)
    finally:
        runner.model.measure = None
    (result,) = captures
    return result


def run(cfg, mode, path, counts):
    if mode not in ("AB", "C", "D", "E", "M", "F") or (OLD and mode != "C"):
        raise ValueError("unsupported control")
    mod = build(mode == "AB", dtype="fp8_block" if mode == "F" else "nvfp4", modular=mode in ("M", "F"))
    method = mod.routed_experts.quant_method
    kernel = method.moe_kernel
    if method.is_monolithic == (mode in ("M", "F")):
        raise ValueError("inconsistent expert interface")
    backend = method.fp8_backend if mode == "F" else method.nvfp4_backend
    print(vllm.__version__, backend, type(kernel.fused_experts), mod.moe_config.routing_method, flush=True)
    runner = worker(cfg, mod) if mode == "E" else None
    with set_forward_context({}, cfg), path.open("x") as out:
        if mode == "D":
            import vllm.utils.flashinfer as fi_utils

            x, logits, _ = inputs(max(COUNTS))
            buckets = fi_utils.flashinfer_get_hybrid_num_tokens_buckets(max(COUNTS))
            print("tuning", buckets, flush=True)
            with fi_utils.autotune(tuning_buckets=buckets, round_up=True):
                bind(mod, x, logits, False)()
        for t in counts:
            time.sleep(0.25)
            x, logits, hist = inputs(t)
            prev = None
            for arm in mode:
                call = bind(mod, x, logits, arm == "A")
                if runner:
                    (trace, graph, y), timing = measure_worker(runner, call, x.shape)
                else:
                    trace, graph, y = trace_graph(call, x.shape, 1)
                if prev is not None:
                    torch.testing.assert_close(y, prev, rtol=0.015, atol=0.0005)
                prev = y.clone()
                start, stop, samples = timing if runner else measure(call)
                row = {
                    "arm": arm,
                    "t": t,
                    "histogram": hist,
                    "vllm": vllm.__version__,
                    "torch": torch.__version__,
                    "flashinfer": flashinfer.__version__,
                    "backend": backend.value,
                    "experts": type(kernel.fused_experts).__name__,
                    "routing": mod.moe_config.routing_method.name,
                    "trace": trace[0],
                    "samples_us": samples,
                    "start_s": start,
                    "end_s": stop,
                    "uuid": str(torch.cuda.get_device_properties(0).uuid),
                }
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(
                    arm,
                    t,
                    round(median(samples), 2),
                    [a["name"][:55] for a in trace[0] if "bmm_" in a["name"]],
                    flush=True,
                )
                del graph, y


if __name__ == "__main__":
    with ExitStack() as stack:
        run(
            environment(stack, sys.argv[1] == "E"),
            sys.argv[1],
            Path(sys.argv[2]),
            tuple(map(int, sys.argv[3:])) or COUNTS,
        )
