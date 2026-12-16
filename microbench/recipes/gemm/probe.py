"""B200 activation probes. Timed graph events exclude the preceding cache treatment."""

import json
from pathlib import Path

ROOT = Path("outputs/probes/gemm/activation")


def grid(name):
    axes = json.loads(Path("configs/recipes/activation.json").read_text())
    yield from map(tuple, axes[name])


def make(kind):

    if kind in ("token", "deep", "cutlass"):
        from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
        from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

        from microbench.recipes.gemm import fp8

        fp8.configure_block_compiler()
        if kind == "token":
            op = fp8.warm_fp8_quant()
            return lambda x: op(x, None, None)
        op = QuantFP8(
            static=False, group_shape=GroupShape(1, 128), use_ue8m0=kind == "deep", column_major_scales=True
        )
        return lambda x: op(x, None, None, use_triton=False)
    raise ValueError(kind)


def window(fn, reps, flush=None):
    """No external marker nodes. Queue graph before the GPU reaches the clock."""
    import torch

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            out = fn()
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    results = {}
    for key in ("chain",) if reps > 1 else ("hot", "cold") if flush is not None else ("pack",):
        vals = []
        for _ in range(11):
            torch.cuda._sleep(250000)
            g.replay()
            if key == "cold":
                flush.sum()
            a.record()
            g.replay()
            b.record()
            b.synchronize()
            vals.append(a.elapsed_time(b) * 1000 / reps)
        results[key] = vals[2:]
    if not torch.isfinite(out[0].float()).all().item():
        raise ValueError("nonfinite output")
    return results, out


def trace(fn):
    import torch

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        graph.replay()
        torch.cuda.synchronize()
    return [e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]


def sample(kind, x, op, flush):
    import torch

    m, k = x.shape

    def call():
        return op(x)

    for _ in range(4):
        call()
    torch.cuda.synchronize()
    values, out = window(call, 1, flush)
    names = trace(call)
    row = dict(
        m=m,
        k=k,
        **values,
        kernels=names,
        outputs=[
            {
                "shape": list(t.shape),
                "stride": list(t.stride()),
                "dtype": str(t.dtype),
                "size": t.nbytes,
                "allocated": t.untyped_storage().nbytes(),
            }
            for t in out
        ],
    )
    row.update(window(call, 16)[0])
    return row


def multigroup(kind):
    import torch
    import vllm

    assert torch.cuda.get_device_name(0) == "NVIDIA B200" and vllm.__version__ == "0.32.0"
    torch.manual_seed(551)
    op = make(kind)
    if kind in ("deep", "cutlass"):
        for n in (1, 4, 32):
            op(torch.ones((n, 128 if kind == "deep" else 32), device="cuda", dtype=torch.bfloat16))
    flush = torch.ones(64 * 1024**2, device="cuda", dtype=torch.float32)
    flush.sum()
    path = ROOT / (kind + ".jsonl")
    done = (
        {(r["m"], r["k"]) for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    info = {
        "default_dtype": str(torch.get_default_dtype()),
        "kind": kind,
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "split": "cal",
    }
    with path.open("a", buffering=1) as f:
        for m, k in grid(kind):
            if (m, k) in done:
                continue
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            r = sample(kind, x, op, flush)
            f.write(json.dumps(dict(r, **info), allow_nan=False) + "\n")
            print(m, k, r["kernels"][0][:54], flush=True)
