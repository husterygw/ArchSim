"""Single-rank B200 vLLM Linear validation. Use microbench.common.clocks around this process."""

import argparse
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from microbench.common.measurement import kernel_events
from microbench.common.timing import graph, timing

# Independently chosen local projections and dispatch boundaries, including small decode.
DIMS = (
    (4096, 4096),
    (1024, 7168),
    (7168, 2048),
    (8192, 4096),
    (1536, 3072),
    (3072, 1536),
    (2112, 2048),
    (3200, 4096),
    (1600, 2048),
    (2576, 1536),
    (4112, 2048),
    (2560, 2064),
    (512, 512),
    (1024, 512),
    (256, 4096),
    (768, 1024),
)
ROWS = (1, 4, 8, 15, 16, 17, 32, 63, 64, 65, 127, 128, 129, 256, 257, 512)


def panel():
    return [(m, n, k) for n, k in DIMS for m in ROWS]


def config(dt):
    if dt == "bf16":
        return None
    if dt != "nvfp4":
        from vllm.model_executor.layers.quantization.fp8 import Fp8Config

        return Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128] if dt == "fp8_block" else None,
        )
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
    return CompressedTensorsConfig.from_config(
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


def create(dt, n, k):
    import torch
    from vllm.model_executor.layers.linear import RowParallelLinear

    quant = config(dt)
    layers = []
    for _ in range(6):
        with torch.device("cuda"):
            l = RowParallelLinear(
                k,
                n,
                bias=False,
                skip_bias_add=True,
                params_dtype=torch.bfloat16,
                quant_config=quant,
                return_bias=True,
                disable_tp=True,
                prefix="",
            )
        if dt == "nvfp4":
            l.weight_packed.random_(0, 256)
            for scale in (l.input_global_scale, l.weight_global_scale, l.weight_scale):
                scale.fill_(1)
        else:
            l.weight.copy_(torch.randn(n, k, device="cuda", dtype=torch.bfloat16))
            if dt != "bf16":
                (l.weight_scale_inv if dt == "fp8_block" else l.weight_scale).fill_(1)
        l.quant_method.process_weights_after_loading(l)
        layers.append(l)
    assert len({l.weight.data_ptr() for l in layers}) == 6
    method = l.quant_method
    backend = (
        method._gemm_impl.__name__
        if dt == "bf16"
        else type(l.scheme.kernel if dt == "nvfp4" else method.fp8_linear).__name__
    )
    return layers, backend


def measure(layers, shape, tmp):
    import torch

    m, n, k = shape
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)

    def run():
        for l in layers:
            l(x)

    y = layers[0](x)[0]
    if y.shape != (m, n) or not y.isfinite().all():
        raise ValueError("bad output")
    g = graph(run)
    torch.cuda.synchronize()
    # First cover power-state ramp. Measure independently of profiling.
    for phase in range(2):
        until = time.monotonic() + 0.025
        while time.monotonic() < until:
            for _ in range(12):
                g.replay()
            torch.cuda.synchronize()
        if phase == 0:
            start = time.time()
    samples = timing(g, 6)
    end = time.time()
    events = kernel_events(g.replay, tmp)
    if not events or len(events) % 6:
        raise ValueError("incomplete six-weight graph")
    nodes = [
        {
            "name": e["name"],
            "grid": e["args"]["grid"],
            "block": e["args"]["block"],
            "registers": e["args"].get("registers per thread"),
            "shared": e["args"].get("shared memory"),
            "cluster": e["args"].get("cluster dim"),
        }
        for e in events
    ]
    count = len(nodes) // 6
    return {
        "shape": shape,
        "samples_us": samples,
        "us": median(samples),
        "nodes": nodes[:count],
        "same_launch": nodes[:count] * 6 == nodes,
        "start_s": start,
        "end_s": end,
    }


def holdout():
    """Different M, N and K combinations, excluded from the dispatch sweep."""
    dims = (
        (1280, 4096),
        (3072, 7168),
        (7168, 3072),
        (8192, 2560),
        (1024, 3584),
        (2048, 6144),
        (2240, 4096),
        (2816, 3584),
        (1792, 2560),
        (3088, 2048),
        (3600, 1536),
        (4096, 2576),
        (640, 1024),
        (768, 1536),
        (384, 2048),
        (1536, 1024),
    )
    return [
        (m, n, k)
        for n, k in dims
        for m in (2, 5, 11, 14, 18, 25, 34, 48, 61, 72, 95, 111, 144, 248, 288, 576)
    ]


def rotation():
    return [
        (m, n, k)
        for n, k in (
            (1024, 2048),
            (4096, 4096),
            (4096, 7168),
            (6144, 6144),
            (8192, 6144),
            (8192, 8192),
            (12288, 6144),
            (12288, 8192),
            (16384, 8192),
            (24576, 8192),
        )
        for m in (1, 8, 32, 64, 96, 128, 192, 256)
    ]


def confirmation():
    return [
        (m, n, k)
        for n, k in (
            (2048, 3584),
            (3584, 7168),
            (5120, 7168),
            (7168, 7168),
            (9216, 6144),
            (11264, 7168),
            (12288, 7168),
            (14336, 7168),
        )
        for m in (4, 16, 48, 80, 112, 144)
    ]


def main():
    import torch
    import vllm
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("dtype")
    parser.add_argument("out", type=Path)
    parser.add_argument("--rotation", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--holdout", action="store_true")
    group.add_argument("--shapes", type=Path)
    args = parser.parse_args()
    dt = args.dtype
    assert vllm.__version__ == "0.32.0" and torch.cuda.get_device_name(0) == "NVIDIA B200"
    torch.set_default_dtype(torch.bfloat16)
    torch.manual_seed(4139)
    torch._dynamo.config.recompile_limit = 128
    torch._dynamo.config.accumulated_recompile_limit = 512
    with ExitStack() as stack:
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
        out = stack.enter_context(args.out.open("x", buffering=1))
        current = None
        for m, n, k in (
            json.loads(args.shapes.read_text())
            if args.shapes
            else rotation()
            if args.rotation
            else holdout()
            if args.holdout
            else panel()
        ):
            if current != (n, k):
                layers, backend = create(dt, n, k)
                current = n, k
            if args.rotation:
                # Keep six launches in both graphs, changing only weight identity.
                a, b, b2, a2 = [
                    measure(layers if count == 6 else [layers[0]] * 6, (m, n, k), tmp)
                    for count in (1, 6, 6, 1)
                ]
                if not all(x["same_launch"] and x["nodes"] == a["nodes"] for x in (a, b, b2, a2)):
                    raise ValueError("rotation changed dispatch")
                row = dict(
                    a,
                    end_s=a2["end_s"],
                    samples1=a["samples_us"] + a2["samples_us"],
                    samples6=b["samples_us"] + b2["samples_us"],
                )
                del row["samples_us"], row["us"]
            else:
                row = measure(layers, (m, n, k), tmp)
            row.update(
                uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                dtype=dt,
                backend=backend,
                torch=torch.__version__,
                vllm=vllm.__version__,
                protocol="rotation_abba" if args.rotation else "six_weight_graph",
            )
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    main()
