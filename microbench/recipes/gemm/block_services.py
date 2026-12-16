"""Isolated B200 block-scaled services. All GEMM inputs are already quantized."""

import argparse
import os
from itertools import product
from math import ceil
from pathlib import Path

from arch_sim.core.codec import save as write
from microbench.common.measurement import output_path, snapshot
from microbench.recipes.gemm.fp8 import configure_block_compiler, configure_compiler

from .fp8_services import cold_delta


def window(fn):
    import torch

    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(6):
            fn()
    for _ in range(3):
        graph.replay()
    samples = []
    for _ in range(5):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(8):
            graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000 / 48)
    return samples


def pack(scale, m, k, activation=True):
    from vllm.utils.deep_gemm import transform_sf_into_required_layout

    return transform_sf_into_required_layout(
        sf=scale, mn=m, k=k, recipe=(1, 128, 128), num_groups=None, is_sfa=activation
    )


def quantizer(deep):
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    return QuantFP8(static=False, group_shape=GroupShape(1, 128), use_ue8m0=deep, column_major_scales=True)


def stage_rows(family, full_grid=False):
    import torch

    deep = family == "deep"
    from .grids import input_points

    if family == "triton":
        raise ValueError(
            "Triton shares the CUTLASS activation quantizer; use --family cutlass for input probes"
        )
    quant_points, pack_points = input_points(family) if not full_grid else (set(), set())
    op = quantizer(deep)
    widths = (
        (128, 256, 512, 1536, 4096, 8192, 16384, 32768, 65536)
        if deep
        else (32, 64, 128, 192, 512, 1536, 4096, 16384, 65536)
    )
    for k in widths:
        for m in (1, 4, 32, 33, 128, 256, 257, 1024, 4096, 4097, 8192, 16384):
            do_quant = full_grid or (m, k) in quant_points
            do_pack = deep and (full_grid or (m, k) in pack_points)
            if not (do_quant or do_pack):
                continue
            x = torch.ones((m, k), dtype=torch.bfloat16, device="cuda")

            def quant(x=x):
                return op(x, None, None, use_triton=False)

            q, scale = quant()
            if q.shape != x.shape or scale.numel() != m * ceil(k / 128):
                raise ValueError("unexpected activation shape")
            row = {"m": m, "k": k}
            if do_quant:
                row["quant"] = window(quant)
            if do_pack:
                packed = pack(scale, m, k)
                if packed.dtype != torch.int32:
                    raise ValueError("unexpected scale representation")
                row["pack"] = window(lambda k=k, m=m, scale=scale: pack(scale, m, k))
            yield row


def core_shapes(family):
    if family == "deep":
        shapes = list(product((8, 48, 160, 528, 2048, 8192), (128, 1024, 4096, 16384), (256, 1536, 6144)))
        shapes += list(product((16, 256, 2048), (256, 8192, 32768), (128, 24576)))
    elif family == "cutlass":
        # Exercise narrow projections, short reductions and non-DeepGEMM aligned large matrices.
        shapes = list(product((8, 48, 160, 528, 2048, 8192), (16, 48, 96), (256, 1536, 6144, 24576)))
        shapes += list(product((8, 48, 160, 528, 2048, 8192), (64, 1024, 8192, 32768), (32, 64)))
        shapes += list(product((8, 160, 2048), (288, 1056, 4128), (256, 1536, 6144)))
    else:
        shapes = list(product((8, 128, 1024, 8192), (7, 63, 119), (32, 64, 128)))
    return sorted(set(shapes), key=lambda s: (s[1], s[2], s[0]))


def core_rows(family, index, count):
    import torch
    from vllm import _custom_ops
    from vllm.utils.deep_gemm import fp8_gemm_nt

    deep = family == "deep"
    flush = torch.zeros(80 << 20, device="cuda", dtype=torch.int32)
    for m, n, k in core_shapes(family)[index::count]:
        # Constant operands allow independent verification without allocating an FP32 GEMM.
        a = torch.full((m, k), 0.125, device="cuda", dtype=torch.float8_e4m3fn)
        b = torch.full((n, k), 0.125, device="cuda", dtype=torch.float8_e4m3fn)
        sa = torch.ones((ceil(k / 128), m), device="cuda", dtype=torch.float32).T
        sb = torch.ones((ceil(n / 128), ceil(k / 128)), device="cuda", dtype=torch.float32)
        if deep:
            sa, sb = pack(sa, m, k), pack(sb, n, k, False)
            out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

            def gemm(a=a, b=b, out=out, sa=sa, sb=sb):
                fp8_gemm_nt((a, sa), (b, sb), out)
                return out
        else:

            def gemm(a=a, b=b, sa=sa, sb=sb):
                return _custom_ops.cutlass_scaled_mm(
                    a, b.T, out_dtype=torch.bfloat16, scale_a=sa, scale_b=sb.T
                )

        result = gemm()
        if result[0, 0].item() != torch.tensor(k / 64, dtype=torch.bfloat16).item():
            raise ValueError(f"incorrect primitive at {(m, n, k)}")
        hot = window(gemm)
        warm_event, cold_event = cold_delta(gemm, flush)
        yield {"m": m, "n": n, "k": k, "hot": hot, "warm_event": warm_event, "cold_event": cold_event}


def main(a):
    configure_compiler()
    state = snapshot(a.device)
    a.out = output_path(a.out, state, "block_services.json")
    os.environ["CUDA_VISIBLE_DEVICES"] = state["uuid"]
    import torch
    import vllm
    from vllm.config import VllmConfig, set_current_vllm_config

    if state["name"] != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires B200 and vLLM 0.32.0")
    torch.set_default_dtype(torch.bfloat16)
    data = {
        "start": state,
        "block_compiler": configure_block_compiler(),
        "family": a.family,
        "stage": a.stage,
        "shard": a.shard,
        "shards": a.shards,
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "rows": [],
    }
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        source = (
            stage_rows(a.family, a.full_grid)
            if a.stage == "input"
            else core_rows(a.family, a.shard, a.shards)
        )
        for row in source:
            data["rows"].append(row)
            write(a.out, data)
    data["end"] = snapshot(a.device)
    write(a.out, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True)
    p.add_argument("--stage", choices=["input", "core"], required=True)
    p.add_argument("--family", choices=["deep", "cutlass", "triton"], required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--full-grid", action="store_true", help="collect the original dense input grid")
    main(p.parse_args())
