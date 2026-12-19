"""Run the installed vLLM selection and executor without model weights."""

from dataclasses import asdict

import torch
from vllm import __version__
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    MoEActivation,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEExpertsMonolithic
from vllm.model_executor.layers.fused_moe.oracle import fp8, nvfp4, unquantized
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8DynamicTensorSym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
    kNvfp4Dynamic,
    kNvfp4Static,
)


def select(
    dtype,
    hidden,
    intermediate,
    experts,
    topk,
    routing="Renormalize",
    activation="SILU",
    backend_request="auto",
    tp=1,
    ep=1,
    dp=1,
    allow_vllm_cutlass=False,
    transport="allgather_reducescatter",
):
    if experts % ep or (ep > 1 and tp > 1):
        raise ValueError("fixture requires divisible expert count and either TP or EP")
    parallel = FusedMoEParallelConfig(
        tp_size=tp,
        pcp_size=1,
        dp_size=dp,
        ep_size=ep,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=ep > 1,
        all2all_backend=transport,
        enable_eplb=False,
    )
    config = FusedMoEConfig(
        num_experts=experts,
        experts_per_token=topk,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        num_local_experts=experts // ep,
        num_logical_experts=experts,
        in_dtype=torch.bfloat16,
        activation=MoEActivation[activation],
        routing_method=RoutingMethodType[routing],
        device="cuda",
        moe_parallel_config=parallel,
        moe_backend=backend_request,
    )
    if dtype == "bf16":
        backend, experts_class = unquantized.select_unquantized_moe_backend(config)
    elif dtype == "nvfp4":
        backend, experts_class = nvfp4.select_nvfp4_moe_backend(config, kNvfp4Static, kNvfp4Dynamic)
    else:
        weight, act = {
            "fp8": (kFp8StaticTensorSym, kFp8StaticTensorSym),
            "fp8_dynamic": (kFp8StaticTensorSym, kFp8DynamicTensorSym),
            "fp8_block": (kFp8Static128BlockSym, kFp8Dynamic128Sym),
        }[dtype]
        backend, experts_class = fp8.select_fp8_moe_backend(
            config, weight, act, allow_vllm_cutlass=allow_vllm_cutlass
        )
    mode = "monolithic" if issubclass(experts_class, FusedMoEExpertsMonolithic) else "modular"
    route = {
        "requested_backend": backend_request,
        "selected_backend": backend.value,
        "expert_class": experts_class.__name__,
        "implementation": mode,
        "precision": dtype,
        "activation": activation,
        "routing_method": routing,
        "parallel": asdict(parallel),
        "allow_vllm_cutlass": allow_vllm_cutlass,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_experts": experts,
        "top_k": topk,
        "vllm": __version__,
        "source": "installed_vllm_oracle",
    }
    return config, backend, experts_class, route


def prepare(
    dtype, w13, w2, top_k, *, allow_vllm_cutlass=False, disposable=False, ep=1, tp=1, dp=1, storage=None
):

    e, h, i = w2.shape
    config, backend, experts_class, route = select(
        dtype, h, i * tp, e * ep, top_k, ep=ep, tp=tp, dp=dp, allow_vllm_cutlass=allow_vllm_cutlass
    )
    layer = torch.nn.Module()
    layer.moe_config = config
    layer.activation = config.activation
    layer.intermediate_size_per_partition = i
    if dtype == "bf16":
        a, b = unquantized.convert_to_unquantized_kernel_format(
            backend, config, w13 if disposable else w13.clone(), w2 if disposable else w2.clone()
        )
        kernel = unquantized.make_unquantized_moe_kernel(
            FUSED_MOE_UNQUANTIZED_CONFIG, config, backend, experts_class
        )
    elif dtype == "nvfp4":
        from flashinfer import SfLayout
        from flashinfer.quantization import nvfp4_quantize

        scale = torch.tensor([1 / (448 * 6)], device=w13.device)
        s2a = scale.expand(e).contiguous()
        s2b = s2a.clone()
        sa = s2a.clone()
        sb = s2b.clone()

        def weights(w):
            experts, n, k = w.shape
            packed = torch.empty((experts, n, k // 2), device=w.device, dtype=torch.uint8)
            scales = torch.empty((experts, n, k // 16), device=w.device, dtype=torch.float8_e4m3fn)
            chunk = max(1, (32 << 20) // (n * k))
            for start in range(0, experts, chunk):
                stop = min(start + chunk, experts)
                q, sf = nvfp4_quantize(
                    w[start:stop].flatten(0, 1), 1 / scale, sfLayout=SfLayout.layout_linear
                )
                packed[start:stop].copy_(q.reshape(stop - start, n, -1))
                scales[start:stop].copy_(sf.view(torch.float8_e4m3fn).reshape(stop - start, n, -1))
            return packed, scales

        a, wa = weights(w13)
        b, wb = weights(w2)
        a, wa, s2a, sa, b, wb, s2b, sb = nvfp4.convert_to_nvfp4_moe_kernel_format(
            backend, layer, a, wa, s2a, sa, b, wb, s2b, sb, True
        )
        q = nvfp4.make_nvfp4_moe_quant_config(backend, wa, wb, s2a, s2b, sa, sb)
        # Exercise the selected local expert without instantiating an EP process group.
        kernel = None if dp > 1 else nvfp4.make_nvfp4_moe_kernel(q, config, experts_class, backend)
        experts = experts_class(config, q) if kernel is None else kernel.fused_experts
        for name, value in {
            "w13_weight_scale_2": s2a,
            "w2_weight_scale_2": s2b,
            "w13_input_scale": sa,
            "w2_input_scale": sb,
        }.items():
            layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
        experts.process_weights_after_loading(layer)
    else:
        block = dtype == "fp8_block"
        block_shape = [128, 128] if block else None
        if block:
            layer.weight_block_size = block_shape
        a, wa = fp8_weight(w13, block)
        b, wb = fp8_weight(w2, block)
        sa = torch.tensor(0.003, device=w13.device) if dtype == "fp8" else None
        sb = torch.tensor(0.001, device=w13.device) if dtype == "fp8" else None
        a, b, wa, wb = fp8.convert_to_fp8_moe_kernel_format(backend, layer, a, b, wa, wb, sa, sb)
        q = fp8.make_fp8_moe_quant_config(backend, wa, wb, sa, sb, block_shape=block_shape)
        kernel = fp8.make_fp8_moe_kernel(q, config, experts_class, backend)

    if storage is not None and dtype != "bf16":
        for name, tensor in (("w13", a), ("w2", b), ("scale13", wa), ("scale2", wb)):
            storage[name] = {
                "shape": list(tensor.shape),
                "bytes": tensor.nbytes,
                "dtype": str(tensor.dtype),
            }
    monolithic = route["implementation"] == "monolithic"
    route["boundary"] = (
        "prepared_router_logits_to_combined_tokens" if monolithic else "prepared_routing_to_combined_tokens"
    )
    route["prepare_finalize_class"] = (
        type(kernel.impl.prepare_finalize).__name__ if kernel else "local_nvfp4"
    )

    def bind(x, ids=None, router=None, logits=None):
        kwargs = {
            "hidden_states": x,
            "w1": a,
            "w2": b,
            "activation": config.activation,
            "global_num_experts": e * ep,
            "expert_map": None,
            "apply_router_weight_on_input": False,
        }
        if monolithic:
            if logits is None:
                logits = torch.full((x.size(0), e * ep), -80, device=x.device, dtype=torch.float32)
                logits.scatter_(1, ids.long(), 0.0)
            return lambda: kernel.apply_monolithic(**kwargs, router_logits=logits, routing_sink=None)
        if dtype == "nvfp4" and dp > 1:
            from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
                _quantize_and_setup_dispatch,
                _unwrap_scale_and_prepare_for_moe,
            )

            def local():
                xq, scales, _ = _quantize_and_setup_dispatch(x, q)
                sf = _unwrap_scale_and_prepare_for_moe(scales, q)
                out = torch.empty_like(x)
                empty = torch.empty(0, device=x.device)
                experts.apply(
                    out,
                    xq,
                    a,
                    b,
                    router,
                    ids,
                    config.activation,
                    e * ep,
                    None,
                    sf,
                    None,
                    empty,
                    empty,
                    None,
                    False,
                )
                return out

            return local
        if logits is not None and ids is None:
            from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

            router, ids, _ = fused_topk(x, logits, top_k, renormalize=True)
        return lambda: kernel.apply(**kwargs, topk_weights=router, topk_ids=ids)

    return bind, route


def fp8_weight(weight, block):
    experts, n, k = weight.shape
    packed = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scale_shape = (experts, n // 128, k // 128) if block else (experts,)
    scales = torch.empty(scale_shape, device=weight.device, dtype=torch.float32)
    chunk = max(1, (32 << 20) // (n * k))
    for start in range(0, experts, chunk):
        stop = min(start + chunk, experts)
        part = weight[start:stop]
        if block:
            tiles = part.view(stop - start, n // 128, 128, k // 128, 128)
            scale = tiles.abs().amax(dim=(2, 4)).float().clamp_min(1e-10) / 448
            values = (tiles.float() / scale[:, :, None, :, None]).clamp_(-448, 448).view_as(part)
        else:
            scale = part.abs().amax(dim=(1, 2)).float().clamp_min(1e-10) / 448
            values = (part.float() / scale[:, None, None]).clamp_(-448, 448)
        packed[start:stop].copy_(values)
        scales[start:stop].copy_(scale)
    return packed, scales
