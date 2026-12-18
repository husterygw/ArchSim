"""Isolated packed quantization and single-weight projections on SM100."""

import argparse
import json
from contextlib import ExitStack
from math import ceil
from pathlib import Path

from microbench.common.measurement import kernel_events
from microbench.common.timing import graph, timing

from .block_services import pack
from .nvfp4 import layers_for, setup

# Only the 768 and 3072 token probes enter the quantizer slopes.
ROWS = (8, 24, 32, 48, 80, 96, 112, 144, 192, 224, 256, 320, 384, 512, 768, 1152, 1536, 2304, 3072)
DIMS = ((2112, 7168), (24576, 1536), (32768, 512), (7168, 16384))


def functions(dt, x, weight, n, k):
    import torch

    m = len(x)
    if dt == "fp8_block":
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            per_token_group_quant_fp8_packed_for_deepgemm,
        )
        from vllm.utils.deep_gemm import fp8_gemm_nt

        def quant():
            return per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)

        packed = quant()
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)

        def core():
            fp8_gemm_nt(packed, weight, out)
            return out
    else:
        from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
            flashinfer_scaled_fp4_mm,
            scaled_fp4_quant,
        )

        def quant():
            return scaled_fp4_quant(
                x, weight.input_global_scale_inv, is_sf_swizzled_layout=True, backend="flashinfer-cutedsl"
            )

        a, scale = quant()

        def core():
            return flashinfer_scaled_fp4_mm(
                a,
                weight.weight,
                scale,
                weight.weight_scale,
                weight.alpha,
                torch.bfloat16,
                backend="cute-dsl",
            )

    return quant, core


def collect(device, dt, out):
    import pynvml as nv

    nv.nvmlInit()
    with ExitStack() as stack:
        state, folder = setup(stack, device)
        import torch

        handle = nv.nvmlDeviceGetHandleByUUID(state["uuid"])

        def clock():
            return nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM)

        with out.open("x") as stream:
            for n, k in DIMS:
                if dt == "fp8_block":
                    b = torch.full((n, k), 0.125, device="cuda", dtype=torch.float8_e4m3fn)
                    scale = torch.ones(ceil(n / 128), k // 128, device="cuda", dtype=torch.float32)
                    weight = b, pack(scale, n, k, False)
                else:
                    weight = layers_for(n, k, 1)[0][0]
                for m in ROWS:
                    x = torch.full((m, k), 1.0, device="cuda", dtype=torch.bfloat16)
                    quant, core = functions(dt, x, weight, n, k)
                    if not torch.isfinite(core()).all():
                        raise ValueError("nonfinite projection")
                    row = {"uuid": state["uuid"], "dtype": dt, "mnk": [m, n, k]}
                    for label, fn in [("quant", quant), ("core", core)]:

                        def batch(fn=fn):
                            for _ in range(6):
                                fn()

                        g = graph(batch)
                        events = kernel_events(g.replay, folder)
                        if len(events) != 6 or len({e["name"] for e in events}) != 1:
                            raise ValueError("expected six identical launches")
                        event = events[0]
                        torch.cuda._sleep(2000000)
                        torch.cuda.synchronize()
                        before = clock()
                        samples = timing(g, 6)
                        row[label] = {
                            "sm_mhz": [before, clock()],
                            "kernel": event["name"],
                            "grid": event["args"]["grid"],
                            "block": event["args"]["block"],
                            "samples_us": samples,
                        }
                    print(json.dumps(row), file=stream, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("device")
    cli.add_argument("dtype", choices=["fp8_block", "nvfp4"])
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    collect(args.device, args.dtype, args.out)
