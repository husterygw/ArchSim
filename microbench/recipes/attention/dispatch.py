"""Probe FlashInfer scheduling inputs on B200. No target timings are collected."""

import argparse
from pathlib import Path
from unittest.mock import patch

from .common import kernel_timings, persist, require_b200


def mla(batch, length, fp8):
    import torch
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla

    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    pages = 8192 // 32
    query = torch.zeros((batch, 1, 128, 576), device="cuda", dtype=dtype)
    cache = torch.full((batch * pages, 1, 32, 576), 0.125, device="cuda", dtype=dtype)
    workspace = torch.zeros(128 << 20, device="cuda", dtype=torch.uint8)
    table = torch.arange(batch * pages, device="cuda", dtype=torch.int32).view(batch, pages)
    lengths = torch.full((batch,), length, device="cuda", dtype=torch.int32)

    def run():
        return trtllm_batch_decode_with_kv_cache_mla(
            query, cache, workspace, 128, 512, 64, table, lengths, 8192
        )

    return run


def collect(kind):
    import flashinfer
    import torch

    from .worker_paged_decode import Fixture

    device = require_b200()
    dense = kind == "dense"
    module = "flashinfer.decode" if dense else "flashinfer.mla._core"
    rows = []
    for kv in ("bf16", "fp8"):
        fp8 = kv == "fp8"
        for b in (1, 4, 8, 16) if dense else range(1, 33):
            n = min(2048, 8192 // b)
            run = Fixture(b, n, fp8=fp8).run if dense else mla(b, n, fp8)
            for sms in (148, 80, 160):
                with patch(module + ".get_device_sm_count", return_value=sms) as query:
                    out = run().float()
                    torch.testing.assert_close(out, torch.full_like(out, 0.125), rtol=0.03, atol=0.001)
                    events = kernel_timings(run, launch_details=True)
                    if not query.called:
                        raise ValueError("SM count input bypassed")
                kernels = [
                    {"kernel": e["kernel"], "launch": e["launch"]}
                    for e in events
                    if "fmha" in e["kernel"].lower()
                ]
                if not kernels or "fmhaSm" not in kernels[0]["kernel"]:
                    raise ValueError("unexpected dispatch", events)
                rows.append({"kv": kv, "batch": b, "length": n, "sms": sms, "kernels": kernels})
                print(
                    kv,
                    b,
                    sms,
                    kernels[0]["launch"]["grid"],
                    kernels[0]["kernel"].split("PagedKv")[-1],
                    len(kernels),
                    flush=True,
                )
    return {
        "device": device,
        "flashinfer": flashinfer.__version__,
        "family": kind,
        "capture_max_length": 8192,
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("dense", "mla"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    persist(args.out, collect(args.family))
