"""Local MXFP4 expert setup and timing."""

from copy import copy
from dataclasses import asdict
from statistics import median
from types import SimpleNamespace

import flashinfer
import torch
import vllm
from vllm.config import VllmConfig, get_current_vllm_config_or_none, set_current_vllm_config
from vllm.config.kernel import FLASHINFER_MOE_EP_BACKENDS
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import TrtLlmMxfp4ExpertsModular
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    convert_weight_to_mxfp4_moe_kernel_format,
    make_mxfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.models.deepseek_v4.quant_config import DeepseekV4FP8Config

from arch_sim.core.codec import load

from .graph import capture, timed

MASTER_SEED = 6848


def checkpoint(model):
    data = load("configs/recipes/experts.json")[model]
    return data["config"], data["source_sha256"]


def make_config(config, ep, rank, backend="auto", transport="allgather_reducescatter", tp=1):
    parallel = FusedMoEParallelConfig(
        tp_size=tp,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=ep,
        dp_rank=rank,
        ep_size=ep,
        ep_rank=rank,
        sp_size=1,
        use_ep=ep > 1,
        all2all_backend=transport,
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=config["n_routed_experts"],
        experts_per_token=config["num_experts_per_tok"],
        hidden_dim=config["hidden_size"],
        intermediate_size=config["moe_intermediate_size"] * tp,
        num_local_experts=config["n_routed_experts"] // ep,
        num_logical_experts=config["n_routed_experts"],
        in_dtype=torch.bfloat16,
        activation=MoEActivation.SILU,
        routing_method=RoutingMethodType.DeepseekV4,
        device="cuda",
        moe_parallel_config=parallel,
        moe_backend=backend,
    )


def audit(model, ep, rank=0, geometry=None, transport="allgather_reducescatter", tp=1):
    config, digest = checkpoint(model)
    if geometry is not None:
        config.update(hidden_size=geometry[0], moe_intermediate_size=geometry[1])
    moe = make_config(config, ep, rank, transport=transport, tp=tp)
    current = get_current_vllm_config_or_none()
    runtime = copy(current) if current is not None else VllmConfig()
    runtime.model_config = SimpleNamespace(hf_config=SimpleNamespace(**config))
    quant_config = DeepseekV4FP8Config.from_config(config["quantization_config"])
    # Selection only needs the RoutedExperts type and its MoE config.
    layer = object.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = moe
    with set_current_vllm_config(runtime):
        method = quant_config.get_quant_method(layer, "model.layers.3.mlp.experts")
    return (
        config,
        moe,
        method,
        {
            "model": f"DeepSeek-V4-{model}",
            "checkpoint_sha256": digest,
            "vllm": vllm.__version__,
            "flashinfer": flashinfer.__version__,
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(),
            "hidden_size": moe.hidden_dim,
            "intermediate_size": moe.intermediate_size_per_partition,
            "global_experts": moe.num_experts,
            "local_experts": moe.num_local_experts,
            "global_topk": moe.experts_per_token,
            "shared_experts": config["n_shared_experts"],
            "weight_format": "MXFP4",
            "activation_format": (
                "MXFP8" if method.mxfp4_backend == Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8 else None
            ),
            "requested_moe_backend": "auto",
            "quant_config": type(quant_config).__name__,
            "quant_method": type(method).__name__,
            "moe_backend": method.mxfp4_backend.value,
            "expert_class": method.experts_cls.__name__,
            "parallel": asdict(moe.moe_parallel_config),
            "explicit_fused_backends": [
                {"backend": "deep_gemm_mega_moe", "scope": "native DeepseekV4MegaMoEExperts with EP"},
                *(
                    {
                        "backend": name,
                        "scope": "FlashInfer MoE-EP, owns dispatch and combine",
                        "transport": "passthrough",
                    }
                    for name in sorted(FLASHINFER_MOE_EP_BACKENDS)
                ),
            ],
        },
    )


def setup_experts(config, moe, method, device):
    if (
        method.experts_cls is not TrtLlmMxfp4ExpertsModular
        or method.mxfp4_backend != Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8
    ):
        raise RuntimeError(f"no prepared-routed probe for auto backend {method.mxfp4_backend}")
    e, h, i = moe.num_local_experts, moe.hidden_dim, moe.intermediate_size_per_partition
    gen = torch.Generator(device=device).manual_seed(MASTER_SEED)
    w13 = torch.randint(256, (e, 2 * i, h // 2), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(256, (e, h, i // 2), dtype=torch.uint8, device=device, generator=gen)
    s13 = torch.full((e, 2 * i, h // 32), 122, dtype=torch.uint8, device=device)
    s2 = torch.full((e, h, i // 32), 122, dtype=torch.uint8, device=device)
    w13, w2, s13, s2, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
        method.mxfp4_backend,
        torch.nn.Module(),
        w13,
        w2,
        s13,
        s2,
        _cache_permute_indices={},
        activation=moe.activation,
    )
    quant = make_mxfp4_moe_quant_config(method.mxfp4_backend, s13, s2, swiglu_limit=config["swiglu_limit"])
    return w13, w2, quant


def local_compute(experts, x, scale, w13, w2, ids, weights):
    out = torch.empty_like(x, dtype=torch.bfloat16)
    empty = torch.empty(0, device=x.device)
    experts.apply(
        out,
        x,
        w13,
        w2,
        weights,
        ids,
        experts.moe_config.activation,
        experts.moe_config.num_experts,
        None,
        scale,
        None,
        empty,
        empty,
        None,
        False,
    )
    return out


def routing_inputs(tokens, moe, device, skewed=False):
    ep_rank = moe.moe_parallel_config.ep_rank
    e, topk, global_e = moe.num_local_experts, moe.experts_per_token, moe.num_experts
    row = torch.arange(tokens, device=device, dtype=torch.int32)
    columns = torch.arange(topk, device=device, dtype=torch.int32)
    offset = ep_rank * e
    # Select two local experts per token and preserve six distinct global routes.
    remote_start = (row[:, None] * topk + columns) % (global_e - e)
    remote = (offset + e + remote_start) % global_e
    first = torch.zeros_like(row) if skewed else row % e
    second = (1 + row % (e - 1)) if skewed else (first + 1) % e
    ids = torch.cat(((offset + first)[:, None], (offset + second)[:, None], remote[:, : topk - 2]), dim=1)
    weights = torch.full_like(ids, 1 / topk, dtype=torch.float32)
    return ids.contiguous(), weights


def histogram(ids, moe):
    offset = moe.moe_parallel_config.ep_rank * moe.num_local_experts
    assert ids.ndim == 2 and ids.size(1) == moe.experts_per_token
    assert ids.min().item() >= 0 and ids.max().item() < moe.num_experts
    sorted_ids = ids.sort(dim=-1).values
    assert not (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any().item()
    mask = (ids >= offset) & (ids < offset + moe.num_local_experts)
    hist = torch.bincount(ids[mask] - offset, minlength=moe.num_local_experts).tolist()
    assert sum(hist) == mask.sum().item()
    return hist, mask


def time_call(call, samples, expected_shape):
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            output = call()
        graph.replay()
        torch.cuda.synchronize()
    except RuntimeError as error:
        if "captur" not in str(error).lower():
            raise
        times = []
        for _ in range(samples):
            start, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            output = call()
            finish.record()
            finish.synchronize()
            times.append(start.elapsed_time(finish) * 1000)
        trace = capture([call])[0]
        evidence = {"protocol": "eager_diagnostic", "capture_error": str(error)}
    else:
        trace = capture([graph.replay])[0]
        _, times = timed(call, samples=samples, repeats=1)
        evidence = {"protocol": "cuda_graph"}
    if output.shape != expected_shape or not torch.isfinite(output.float()).all().item():
        raise ValueError("invalid benchmark output")
    return evidence | {"median_us": median(times), "samples_us": times, "trace": trace}
