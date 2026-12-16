"""Measure the individual vLLM NVFP4 kernels outside the full linear operator."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from arch_sim.core.codec import save as write
from microbench.common.measurement import output_path, snapshot
from microbench.common.timing import graph, timing
from microbench.recipes.gemm.nvfp4 import layers_for, setup


def shapes():
    rows = [1, 16, 64, 128, 256, 512, 1024, 4096, 16384, 32768]
    for n in [32, 128, 512, 2048, 8192, 32768]:
        for k in [128, 512, 2048, 8192, 32768, 65536]:
            if n * k > 2**29:
                continue
            for m in rows:
                if m * n * k <= 2**42 and m * k <= 2**29:
                    yield m, n, k
    # Non-grid primitive validation and explicit copy cases.
    for n, k in [(1537, 1040), (4095, 2064), (6144, 3072), (3072, 6144), (96, 12288)]:
        for m in [1, 24, 96, 192, 768, 3072, 12288]:
            yield m, n, k


def calibration_shape(shape, compact):
    m, n, _ = shape
    if n in (4095, 6144, 3072, 96):
        return False
    return not compact or (m not in (16, 256, 4096) and n != 512)


def measure(m, n, k, layers):
    import torch
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        flashinfer_scaled_fp4_mm,
        nvfp4_weight_padding_bytes,
        pad_nvfp4_activation_for_cutlass,
        scaled_fp4_quant,
        slice_nvfp4_output,
    )

    x = torch.full((m, k), 1.0, device="cuda", dtype=torch.bfloat16)
    layer = layers[0]

    def quant():
        return scaled_fp4_quant(
            x,
            layer.input_global_scale_inv,
            is_sf_swizzled_layout=True,
            backend="flashinfer-cutedsl",
        )

    packed, scales = quant()
    padding = nvfp4_weight_padding_bytes(layer)

    def pad():
        return pad_nvfp4_activation_for_cutlass(packed, padding)

    a = pad()

    def core(l):
        return flashinfer_scaled_fp4_mm(
            a,
            l.weight,
            scales,
            l.weight_scale,
            l.alpha,
            torch.bfloat16,
            backend="cute-dsl",
        )

    y = core(layer)

    def copy():
        return slice_nvfp4_output(y, n)

    torch.testing.assert_close(copy()[:1, :8], layer(x)[0][:1, :8], rtol=0, atol=0)
    times = {}

    def sample(key, fn, count=1):
        times[key] = timing(graph(fn), count)

    def repeat(fn):
        for _ in range(6):
            fn()

    sample("quant", lambda: repeat(quant), 6)
    if padding:
        sample("pad", lambda: repeat(pad), 6)
    if y.shape[-1] != n and m > 1:
        sample("copy", lambda: repeat(copy), 6)
    sample("core_hot", lambda: repeat(lambda: core(layer)), 6)
    for count in (1, 6):

        def cores(count=count):
            for layer in layers[:count]:
                core(layer)

        sample(f"core{count}", cores, count)
    return times


def run(args):
    with ExitStack() as stack:
        state, _ = setup(stack, args.device)
        args.out = output_path(args.out, state, "nvfp4_services.jsonl")
        import torch

        grid = [s for s in shapes() if not args.compact or calibration_shape(s, True)]
        pairs = sorted({(n, k) for m, n, k in grid})
        mine = set(pairs[args.shard :: args.shards])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", buffering=1) as stream:
            last = None
            for m, n, k in grid:
                if (n, k) not in mine:
                    continue
                if (n, k) != last:
                    torch.manual_seed(n + k)
                    layers, _ = layers_for(n, k, 6)
                    last = n, k
                samples = measure(m, n, k, layers)
                stream.write(json.dumps({"shape": [m, n, k], "samples": samples}) + "\n")
        write(
            args.out.with_suffix(".meta.json"),
            {
                "start": state,
                "end": snapshot(args.device),
                "shard": args.shard,
                "shards": args.shards,
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--compact",
        action="store_true",
        help="measure just the published training grid",
    )
    p.add_argument("--device", required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    run(p.parse_args())
