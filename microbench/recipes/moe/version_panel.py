"""Replay paired rows under both software stacks without importing archive times."""

import gzip
import json
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import flashinfer
import torch
import vllm
from vllm.forward_context import set_forward_context

from .graph import trace_graph
from .path_probe import DEVICE, bind, build, environment


def panel(dtype):
    groups = defaultdict(list)
    with gzip.open("data/raw/paired/workers.json.gz") as f:
        for idx, (name, _, q, *_) in enumerate(json.load(f)):
            if name == "moe." + dtype:
                w = q["workload"]
                shape = tuple(w[k] for k in ("hidden_size", "inter_size", "num_experts", "topk"))
                groups[shape].append((idx, w["num_tokens"], w["histograms"]))
    return groups


def logits(hist, t, k):
    # Make a realizable token assignment from the frozen local histogram.
    # Every expert occupies <= t consecutive slots, hence no repeated ID per token.
    e = len(hist)
    assert sum(hist) == t * k and max(hist) <= t
    stride = (e + k - 1) // k
    row = torch.arange(t)
    ids = ((row if t >= stride else row * stride // t)[:, None] + torch.arange(k)[None, :] * stride) % e
    if torch.bincount(ids.flatten(), minlength=e).tolist() != hist:
        ids = torch.arange(e).repeat_interleave(torch.tensor(hist)).view(k, t).T
    x = torch.zeros((t, e), device=DEVICE)
    x.scatter_(1, ids.to(DEVICE), 1.0)
    return x.softmax(1)


def measure(mod, t, h, k, hists, collect_trace):
    torch.manual_seed(10000 + t)
    x = torch.randn((t, h), device=DEVICE) * 0.25
    calls = [bind(mod, x, logits(hist, t, k), False) for hist in hists]

    def batch():
        for call in calls:
            y = call()
        return y

    balanced = len(calls) == 1
    for _ in range(3 if balanced else 1):
        batch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = batch()
    n = 6 if balanced else 1
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # Keep the collector replay group size intact. Repeat short groups to allow NVML sampling.
    samples = []
    graph.replay()
    torch.cuda.synchronize()
    start = time.time()
    while len(samples) < 3 or time.time() - start < 0.015:
        a.record()
        for _ in range(n):
            graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000 / n / len(calls))
    stop = time.time()
    if not torch.isfinite(y).all().item() or min(samples) <= 0:
        raise ValueError("invalid module result")
    names = []
    if collect_trace:
        events, _, _ = trace_graph(batch, x.shape, len(calls))
        names = [[x["name"].split("<")[0].removeprefix("void ") for x in seq] for seq in events]
    return samples, start, stop, names


def run(cfg, dtype, out):
    collect_trace = dtype == "nvfp4_trace"
    if collect_trace:
        dtype = "nvfp4"
    for shape, rows in panel(dtype).items():
        h, i, e, k = shape
        print(shape, flush=True)
        try:
            mod = build(False, h, i, e, k, dtype)
            method = mod.routed_experts.quant_method
            cls = type(method.moe_kernel.fused_experts).__name__
            with set_forward_context({}, cfg):
                for idx, t, hists in rows:
                    samples, start, stop, names = measure(mod, t, h, k, hists, collect_trace)
                    print(
                        json.dumps(
                            {
                                "idx": idx,
                                "names": names,
                                "cls": cls,
                                "routing": mod.moe_config.routing_method.name,
                                "samples_us": samples,
                                "start_s": start,
                                "end_s": stop,
                            }
                        ),
                        file=out,
                        flush=True,
                    )
        except (ValueError, NotImplementedError, RuntimeError, AssertionError) as exc:
            if "CUDA error" in str(exc):
                raise
            print("failed", shape, repr(exc), flush=True)
        finally:
            cfg.compilation_config.static_forward_context.clear()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    with ExitStack() as stack, Path(sys.argv[1]).open("x") as out:
        cfg = environment(stack, False)
        print(
            json.dumps(
                {
                    "vllm": vllm.__version__,
                    "torch": torch.__version__,
                    "flashinfer": flashinfer.__version__,
                    "uuid": str(torch.cuda.get_device_properties(0).uuid),
                }
            ),
            file=out,
            flush=True,
        )
        for dtype in sys.argv[2:]:
            run(cfg, dtype, out)
