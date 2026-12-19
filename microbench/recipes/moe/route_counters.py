"""Nsight Compute payload for the first W13 in a steady-state graph."""

import gzip
import json
import sys
from contextlib import ExitStack

import torch
from vllm.forward_context import set_forward_context

from .path_probe import DEVICE, bind, build, environment
from .version_panel import logits


def run(n):
    with gzip.open("data/raw/paired/workers.json.gz") as f:
        w = json.load(f)[4141][2]["workload"]
    h, i, e, k, t = [w[key] for key in ("hidden_size", "inter_size", "num_experts", "topk", "num_tokens")]
    mod = build(False, h, i, e, k, "nvfp4")
    torch.manual_seed(t + 10000)
    x = torch.randn((t, h), device=DEVICE) * 0.25
    calls = [bind(mod, x, logits(hist, t, k), False) for hist in w["histograms"][:n]]

    def batch():
        return [fn() for fn in calls]

    batch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = batch()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert all(torch.isfinite(x).all() for x in outputs)


if __name__ == "__main__":
    with ExitStack() as stack:
        cfg = environment(stack, False)
        with set_forward_context({}, cfg):
            run(int(sys.argv[1]))
