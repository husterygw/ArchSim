"""Isolated B200 quantization and prequantized CUTLASS wave probes.

All CUTLASS probes receive already-quantized operands. No linear layer or
operator timing ledger participates in calibration.
"""

import argparse
import math
import os
from pathlib import Path

from arch_sim.core.codec import save as write
from microbench.common.measurement import output_path, snapshot

from .fp8 import geometry


def timed(fn):
    import torch

    for _ in range(3):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(8):
            fn()
    for _ in range(3):
        g.replay()
    samples = []
    for _ in range(7):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(5):
            g.replay()
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e) * 1000 / 40)
    return samples


def cold_delta(fn, flush):
    import torch

    # Matched embedded events, changing only the preconditioning operation.
    def measure(previous):
        s = torch.cuda.Event(enable_timing=True, external=True)
        e = torch.cuda.Event(enable_timing=True, external=True)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            previous()
            s.record()
            fn()
            e.record()
        vals = []
        for _ in range(9):
            g.replay()
            e.synchronize()
            vals.append(s.elapsed_time(e) * 1000)
        return vals

    return measure(fn), measure(lambda: flush.add_(1))


def acquire(a):
    from microbench.recipes.gemm.fp8 import configure_compiler, warm_fp8_quant

    configure_compiler()
    state = snapshot(a.device)
    a.out = output_path(a.out, state, "fp8_services.json")
    os.environ["CUDA_VISIBLE_DEVICES"] = state["uuid"]
    import torch
    import vllm
    from vllm import _custom_ops as ops
    from vllm.config import VllmConfig, set_current_vllm_config

    if state["name"] != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("wrong runtime")
    torch.manual_seed(1234)
    data = {
        "environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS")},
        "start": state,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "vllm": vllm.__version__,
        "quant": [],
        "wave": [],
        "copy": [],
    }
    torch.set_default_dtype(torch.bfloat16)
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        quant = warm_fp8_quant()
        from .grids import input_points

        points = input_points("fp8") if not a.full_grid else None
        for k in (32, 128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
            for m in (1, 16, 128, 512, 2048, 8192, 16384):
                if points is not None and (m, k) not in points:
                    continue
                x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")

                def op(x=x):
                    return quant(x, None, None)

                q, s = op()
                if q.shape != x.shape or s.numel() != m:
                    raise ValueError("unexpected quantizer")
                data["quant"].append({"m": m, "k": k, "samples": timed(op)})
        flush = torch.zeros(80 << 20, dtype=torch.int32, device="cuda")
        for m in (8, 40, 64, 128, 512):
            for k in (128, 512, 1536, 3072):
                family, tm, tn, _, cluster = geometry(m, k)
                # A fixed number of cluster waves, independent of any inference suite.
                for target in (cluster, 36, 148, 592):
                    rows = math.ceil(m / tm)
                    n = max(1, target // (rows * cluster)) * tn
                    aa = torch.randn(m, k, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
                    bb = torch.randn(n, k, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn).T
                    sa = torch.ones(m, 1, dtype=torch.float32, device="cuda")
                    sb = torch.ones(1, dtype=torch.float32, device="cuda")

                    def op(aa=aa, bb=bb, sa=sa, sb=sb):
                        return ops.cutlass_scaled_mm(
                            aa, bb, out_dtype=torch.bfloat16, scale_a=sa, scale_b=sb
                        )

                    out = op()
                    if not torch.isclose(
                        out[0, 0].float(), aa[0].float() @ bb[:, 0].float(), atol=0.1, rtol=0.01
                    ):
                        raise ValueError("prequantized probe error")
                    hot, cold = cold_delta(op, flush)
                    data["wave"].append(
                        {
                            "family": family,
                            "m": m,
                            "n": n,
                            "k": k,
                            "blocks": rows * (n // tn) * cluster,
                            "hot": timed(op),
                            "hot_event": hot,
                            "cold_event": cold,
                        }
                    )
        for elements in (128, 8192, 262144, 4194304):
            x = torch.randn(elements, 2, dtype=torch.bfloat16, device="cuda")[:, 0]
            data["copy"].append({"elements": elements, "samples": timed(lambda x=x: x.contiguous())})
    data["end"] = snapshot(a.device)
    write(a.out, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--full-grid", action="store_true", help="collect the original dense input grid")
    acquire(p.parse_args())
