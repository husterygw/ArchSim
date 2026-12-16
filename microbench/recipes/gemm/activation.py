"""Probe identical vLLM QuantFP8 graphs, recording kernel topology separately."""

import json
from tempfile import TemporaryDirectory

from . import probe
from .probe import ROOT, grid


def nodes(call, folder):
    import torch

    from microbench.common.measurement import kernel_events

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(6):
            call()
    g.replay()
    torch.cuda.synchronize()
    events = kernel_events(g.replay, folder)
    width, extra = divmod(len(events), 6)
    assert width and not extra
    result = []
    for j, e in enumerate(events[:width]):
        seq = events[j::width]
        assert all(v["name"] == e["name"] for v in seq)
        result.append(
            {
                "name": e["name"],
                "grid": e["args"]["grid"],
                "block": e["args"]["block"],
                "us": [v["dur"] for v in seq],
            }
        )
    return result


def probe_grid(branch):
    import torch
    import vllm
    from vllm.config import VllmConfig, set_current_vllm_config

    assert torch.cuda.get_device_name(0) == "NVIDIA B200" and vllm.__version__ == "0.32.0"

    torch.manual_seed(1152)
    torch.set_default_dtype(torch.bfloat16)
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()), TemporaryDirectory() as tmp:
        kind = "cutlass" if branch in ("single", "padded") else "deep" if branch == "column" else branch
        op = probe.make(kind)
        if kind != "token":
            for m in (1, 4, 32):
                op(torch.ones((m, 128 if kind == "deep" else 32), device="cuda"))
        flush = torch.ones(64 * 1024**2, device="cuda", dtype=torch.float32)
        path = ROOT / (branch + ".jsonl")
        done = (
            [(r["m"], r["k"]) for r in map(json.loads, path.read_text().splitlines())]
            if path.exists()
            else []
        )
        shapes = list(grid(branch))
        assert shapes[: len(done)] == done
        with path.open("a", buffering=1) as stream:
            for m, k in shapes:
                x = torch.randn((m, k), device="cuda")

                def call(x=x):
                    return op(x)

                for _ in range(4):
                    call()
                if (m, k) in done:
                    continue
                values, out = probe.window(call, 1, flush)
                values.update(probe.window(call, 16)[0])
                r = dict(
                    m=m,
                    k=k,
                    kind=kind,
                    uuid=str(torch.cuda.get_device_properties(0).uuid),
                    vllm=vllm.__version__,
                    torch=torch.__version__,
                    dtype=str(x.dtype),
                    nodes=nodes(call, tmp),
                    outputs=[
                        {
                            "shape": list(t.shape),
                            "stride": list(t.stride()),
                            "size": t.nbytes,
                            "dtype": str(t.dtype),
                        }
                        for t in out
                    ],
                    **values,
                )
                stream.write(json.dumps(r, allow_nan=False) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("branch", choices=["column", "single", "token", "padded", "deep", "cutlass"])
    branch = parser.parse_args().branch
    ROOT.mkdir(parents=True, exist_ok=True)
    if branch in ("deep", "cutlass"):
        import torch
        from vllm.config import VllmConfig, set_current_vllm_config

        torch.set_default_dtype(torch.bfloat16)
        with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
            probe.multigroup(branch)
    else:
        probe_grid(branch)
