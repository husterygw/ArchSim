"""Replay a single routing input and a sequence under identical graph conditions."""

import gzip
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import flashinfer
import torch
import vllm
from vllm.forward_context import set_forward_context

from .graph import capture, split_graph_trace, timed
from .path_probe import DEVICE, bind, build, environment
from .version_panel import logits


def check(calls, reference):
    def batch():
        return [fn() for fn in calls]

    batch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ys = batch()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    seq = split_graph_trace(capture([graph.replay])[0], len(calls))
    for y, want in zip(ys, reference, strict=True):
        torch.testing.assert_close(y, want, atol=0.0005, rtol=0.015)
    time.sleep(0.25)
    torch.cuda._sleep(110_000_000)
    torch.cuda.synchronize()
    start = time.time()
    outputs, samples = timed(batch, 18, 1)
    stop = time.time()
    for y, want in zip(outputs, reference, strict=True):
        torch.testing.assert_close(y, want, atol=0.0005, rtol=0.015)
    return {"trace": seq, "samples_us": [x / len(calls) for x in samples], "start_s": start, "end_s": stop}


def collect(cfg, stream, only=None):
    with gzip.open("data/raw/paired/workers.json.gz") as f:
        paired = json.load(f)
    info = {
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "flashinfer": flashinfer.__version__,
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
    }
    for dt, ids in [
        ("nvfp4", [4126, 4135, 4141, 4144]),
        ("nvfp4", [3658]),
        ("fp8", [1372, 1381, 1387]),
        ("fp8_block", [2911, 2920, 2926]),
    ]:
        if only is not None and only not in ids:
            continue
        w = paired[ids[0]][2]["workload"]
        h, i, e, k = (w[z] for z in ("hidden_size", "inter_size", "num_experts", "topk"))
        mod = build(False, h, i, e, k, dt)
        with set_forward_context({}, cfg):
            for idx in ids:
                name, _, q, *_ = paired[idx]
                w = q["workload"]
                t = w["num_tokens"]
                assert name == "moe." + dt and (h, i, e, k) == tuple(
                    w[z] for z in ("hidden_size", "inter_size", "num_experts", "topk")
                )
                torch.manual_seed(t + 10000)
                x = torch.randn((t, h), device=DEVICE) * 0.25
                scores = [logits(hist, t, k) for hist in w["histograms"]]
                for mode in ("single", "repeat", "shuffle", "two", "three", "five"):
                    data = {
                        "single": scores[:1],
                        "repeat": [scores[0]] * 5,
                        "two": scores[:2],
                        "three": scores[:3],
                        "five": scores,
                    }.get(mode)
                    if data is None:
                        data = [scores[0][torch.randperm(t)] for _ in range(5)]
                    calls = [bind(mod, x, z, False) for z in data]
                    reference = [fn().clone() for fn in calls]
                    row = info | {"idx": idx, "mode": mode} | check(calls, reference)
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    del calls, reference
        del mod
        cfg.compilation_config.static_forward_context.clear()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with ExitStack() as stack, Path(sys.argv[1]).open("x") as stream:
        collect(environment(stack, False), stream, int(sys.argv[2]) if len(sys.argv) > 2 else None)
