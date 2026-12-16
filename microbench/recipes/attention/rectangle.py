"""Production default prefill selector and prepared first-prompt MLA core on B200."""

import json
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from vllm.config import set_current_vllm_config
from vllm.v1.attention.backends.mla.flashinfer_mla import FlashInferMLAImpl

from .common import make_config


@contextmanager
def environment(quant_config=None):
    from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized

    if "B200" not in torch.cuda.get_device_name():
        raise ValueError("requires B200")
    with TemporaryDirectory() as folder:
        config = make_config(Path(folder), 32768, quant_config=quant_config)
        with set_current_vllm_config(config):
            if not is_workspace_manager_initialized():
                init_workspace_manager(torch.device("cuda:0"))
            yield config


FP8 = torch.float8_e4m3fn
KS = 0.25
OPTS = {"device": "cuda", "dtype": torch.bfloat16}


def samples(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            fn()
    for _ in range(3):
        graph.replay()
    values = []
    for _ in range(7):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        values.append(start.elapsed_time(stop) * 1000 / 8)
    return values


def trace(run, repetitions=7):
    """Device kernels in warmed graph replays; CUDA events time the core separately."""
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    with TemporaryDirectory() as tmp:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            for _ in range(repetitions):
                graph.replay()
            torch.cuda.synchronize()
        path = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(path))
        events = sorted(
            (e for e in json.loads(path.read_text())["traceEvents"] if e.get("cat") == "kernel"),
            key=lambda e: e["ts"],
        )
    stages = {}
    for event in events:
        name = event["name"]
        stage = next(
            (
                stage
                for marker, stage in (
                    ("FlashPrepareScheduler", "prepare"),
                    ("FlashAttentionForwardSm100", "forward"),
                    ("FlashAttentionForwardCombine", "combine"),
                )
                if marker.lower() in name.lower()
            ),
            None,
        )
        if not stage:
            raise ValueError(f"unexpected kernel {name}")
        item = stages.setdefault(stage, {"name": name, "grid": event["args"]["grid"], "samples_us": []})
        item["samples_us"].append(event["dur"])
    if not stages or any(len(s["samples_us"]) != repetitions for s in stages.values()):
        raise ValueError("incomplete CUDA trace")
    return stages


def update(latent, rope, cache, slots, scale, fp8):
    FlashInferMLAImpl.do_kv_cache_update(
        None, latent, rope, cache, slots, "fp8_e4m3" if fp8 else "auto", scale
    )


def tensors(n, h):
    return (
        torch.randn(n, h, 192, **OPTS),
        torch.randn(n, h, 192, **OPTS),
        torch.randn(n, h, 256, **OPTS)[..., 128:],
    )


def convert(inputs):
    return tuple(x.to(FP8) for x in inputs)


def write_inputs(b, q):
    n = b * q
    packed = torch.randn(n, 576, **OPTS)
    pages = ceil(q / 64)
    ids = torch.randperm(b * pages, device="cuda").view(b, pages)
    pos = torch.arange(q, device="cuda")
    slots = (ids[:, pos // 64] * 64 + pos % 64).flatten()
    return packed, slots


def writer(b, q, fp8, source=None):
    n = b * q
    pages = ceil(q / 64)
    packed, slots = source or write_inputs(b, q)
    latent, rope = packed.split([512, 64], -1)
    scale = torch.tensor(KS, device="cuda")
    cache = torch.empty(b * pages, 64, 576, device="cuda", dtype=FP8 if fp8 else torch.bfloat16)

    def run():
        update(latent, rope.unsqueeze(1), cache, slots, scale, fp8)

    def check():
        run()
        idx = [0, n // 2, n - 1]
        expected = (packed[idx] / KS).to(FP8) if fp8 else packed[idx]
        actual = cache.view(-1, 576).view(torch.uint8)[slots[idx]]
        if not torch.equal(actual, expected.view(torch.uint8)):
            raise ValueError("invalid latent cache write")

    return run, check
