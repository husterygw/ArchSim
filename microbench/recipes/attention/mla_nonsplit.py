"""Match FA4 entry boundaries and measure rectangular private-KV work across CTA waves."""

import argparse
from pathlib import Path

import torch
import vllm
from vllm.vllm_flash_attn.cute import interface

from .common import persist, sha
from .rectangle import samples, trace


def inputs(b, h, q, k, shared):
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.randn(b * q, h, 192, **opts)
    g = 1 if shared else h
    key = torch.randn(b * k, g, 192, **opts).expand(-1, h, -1)
    v = torch.randn(b * k, g, 256, **opts)[..., 128:].expand(-1, h, -1)
    cu = torch.arange(b + 1, dtype=torch.int32, device="cuda")
    return x, key, v, cu * q, cu * k


def direct(x, key, v, cq, ck, q, k, out=None):
    return interface._flash_attn_fwd(
        x,
        key,
        v,
        cu_seqlens_q=cq,
        cu_seqlens_k=ck,
        max_seqlen_q=q,
        max_seqlen_k=k,
        softmax_scale=192**-0.5,
        causal=True,
        num_splits=1,
        out=out,
    )[0]


def check(tensors, output, b, h, q, k):
    x, key, v, _, _ = tensors
    for t in (0, q // 2, q - 1):
        visible = max(0, k - q + t + 1)
        i = b - 1
        if visible:
            p = (
                key[i * k : i * k + visible, h - 1].double() @ x[i * q + t, h - 1].double() * 192**-0.5
            ).softmax(0)
            ref = p @ v[i * k : i * k + visible, h - 1].double()
        else:
            ref = torch.zeros(128, device="cuda", dtype=torch.float64)
        torch.testing.assert_close(output[i * q + t, h - 1].double(), ref, atol=0.009, rtol=0.025)


def calibration_shapes():
    specs = set()
    for q, k in ((24, 32), (72, 96), (120, 128), (248, 224)):
        for n in (
            1,
            16,
            64,
            128,
            147,
            148,
            149,
            295,
            296,
            297,
            591,
            592,
            593,
            1024,
            2048,
            8192,
        ):
            factors = [b for b in range(1, min(256, n) + 1) if n % b == 0]
            # Probe both layouts at identical logical work and concurrency.
            for b in {
                min(factors, key=lambda b: abs(n / b - 64)),
                min(factors, key=lambda b: abs(n / b - 4)),
            }:
                specs.add((b, n // b, q, k, False))
        for b, h in ((1, 128), (4, 32), (16, 8), (16, 128), (128, 16), (64, 128)):
            specs.add((b, h, q, k, False))
    for q in (384, 768, 1536, 3584, 7168, 14336, 28672):
        for k in (q // 2 + 96, q + 640, 5 * q // 4 + 32):
            for b, h in (
                (1, 1),
                (2, 2),
                (1, 8),
                (8, 1),
                (1, 32),
                (4, 8),
                (16, 2),
                (1, 128),
                (4, 32),
                (8, 16),
                (4, 128),
                (32, 16),
                (8, 128),
            ):
                if b * h * q <= 2**21 and b * h * q * k <= 2**38:
                    specs.add((b, h, q, k, False))
                    if h > 1 and q in (768, 3584, 7168) and k == q + 640:
                        specs.add((b, h, q, k, True))
    return sorted(specs, key=lambda x: (x[2], x[3], x[0] * x[1], x[0], x[4]))


def collect(out):
    props = torch.cuda.get_device_properties(0)

    torch.manual_seed(211671)
    rows = []
    for i, (b, h, q, k, shared) in enumerate(calibration_shapes()):
        args = inputs(b, h, q, k, shared)

        def run(args=args, q=q, k=k):
            return direct(*args, q, k)

        check(args, run(), b, h, q, k)
        rows.append(
            {
                "shape": [b, h, q, k],
                "shared": shared,
                "samples_us": samples(run),
                "kernel": trace(run)["forward"],
                "verified": True,
            }
        )
        del run, args
        if i % 40 == 0:
            print("rectangles", i + 1, flush=True)
    persist(
        out,
        {
            "device": props.name,
            "uuid": str(props.uuid),
            "sm": props.multi_processor_count,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "vllm": vllm.__version__,
            "fa4_sha256": sha(interface.__file__),
            "probe_sha256": sha(__file__),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    collect(parser.parse_args().out)
