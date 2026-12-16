"""Independent single-weight CUDA Graph probes for SM100 projection services."""

from argparse import ArgumentParser
from math import ceil

from arch_sim.core.codec import save as write

from .block_services import pack, window


def shapes(dtype, validation, *, holdout=False):
    if dtype == "mxfp8" and not validation:
        # One CUTLASS cluster wave, then four, with distinct reduction lengths.
        for m in (16, 128):
            for n in (2048, 4096, 16384):
                for k in (256, 4096):
                    yield m, n, k
        return
    if not validation:
        yield from ((16, 4096, 128), (16, 1024, 4096), (4096, 4096, 4096))
        return
    for n, k in {
        "bf16": ((64, 4096), (12288, 4096), (7168, 12288), (32768, 512)),
        "fp8_block": ((1536, 4096), (32768, 1024), (4096, 8192), (8192, 1024)),
        "mxfp8": ((1792, 5120), (32768, 1280), (8192, 1280), (5120, 8192)),
    }[dtype]:
        for m in (3, 12, 32, 80, 112, 192) if holdout else (1, 8, 24, 64, 128, 256):
            yield m, n, k


def run(validation=False, mx_only=False, holdout=False):
    import torch
    import vllm
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.utils.deep_gemm import fp8_gemm_nt

    if torch.cuda.get_device_name() != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires B200 with vLLM 0.32.0")
    torch.manual_seed(412)
    rows = []
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        dtypes = ("bf16", "fp8_block", "mxfp8") if validation else ("bf16", "fp8_block")
        for dtype in ("mxfp8",) if mx_only else dtypes:
            # Small K establishes pipeline startup. A square core measures throughput.
            for m, n, k in shapes(dtype, validation, holdout=holdout):
                a = torch.full((m, k), 0.125, device="cuda", dtype=torch.bfloat16)
                b = torch.full((n, k), 0.125, device="cuda", dtype=torch.bfloat16)
                if dtype == "bf16":

                    def op(a=a, b=b):
                        return torch.nn.functional.linear(a, b)
                elif dtype == "mxfp8":
                    import flashinfer

                    x, y = flashinfer.mxfp8_quantize(a), flashinfer.mxfp8_quantize(b)
                    c = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)

                    def op(c=c, x=x, y=y):
                        flashinfer.mm_mxfp8(x[0], y[0].T, x[1], y[1], out=c, backend="cutlass")
                        return c
                else:
                    a, b = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
                    sa = pack(torch.ones(k // 128, m, device="cuda").T, m, k)
                    sb = pack(torch.ones(ceil(n / 128), k // 128, device="cuda"), n, k, False)
                    c = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)

                    def op(a=a, b=b, c=c, sa=sa, sb=sb):
                        fp8_gemm_nt((a, sa), (b, sb), c)
                        return c

                samples = window(op)
                if not (op() == k / 64).all():
                    raise ValueError("invalid projection")
                rows.append({"dtype": dtype, "m": m, "n": n, "k": k, "samples_us": samples})
    return {"device": "b200", "torch": torch.__version__, "vllm": vllm.__version__, "rows": rows}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--validation", action="store_true")
    group.add_argument("--mx", action="store_true")
    group.add_argument("--holdout", action="store_true")
    args = cli.parse_args()
    write(args.out, run(args.validation or args.holdout, args.mx, args.holdout))
