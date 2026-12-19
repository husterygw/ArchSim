"""Isolated single-tile service probes. No model, projections or worker timings."""

import sys
import time
from pathlib import Path

from arch_sim.core.codec import save

from .common import kernel_timings, require_b200


def csr(core=False):
    import torch
    from vllm.third_party.fmha_sm100.sparse import build_k2q_csr

    ix = torch.full((17, 4, 16), -1, device="cuda", dtype=torch.int32)
    ix[:, :, 0] = 0
    offsets = torch.tensor([0, 17], device="cuda", dtype=torch.int32)

    def op():
        return build_k2q_csr(
            ix.transpose(0, 1),
            offsets,
            offsets,
            128,
            total_k=0,
            max_seqlen_k=17,
            max_seqlen_q=17,
            total_rows=1,
            qhead_per_kv=16,
            return_schedule=True,
        )

    if core:
        from vllm.third_party.fmha_sm100.sparse import sparse_atten_func

        ptr, items, schedule = op()
        q = torch.ones((17, 64, 128), device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(q)
        kv = torch.ones((1, 4, 128, 256), device="cuda", dtype=torch.bfloat16)
        k, v = kv.split(128, dim=-1)
        table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
        used = offsets[1:]

        def attention():
            return sparse_atten_func(
                q,
                k,
                v,
                ptr,
                items,
                topK=16,
                blk_kv=128,
                causal=True,
                softmax_scale=128**-0.5,
                cu_seqlens_q=offsets,
                cu_seqlens_k=offsets,
                max_seqlen_q=17,
                max_seqlen_k=17,
                page_table=table,
                seqused_k=used,
                schedule=schedule,
                out=out,
            )

        return kernel_timings(attention, launch_details=True)
    op()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op()
    for _ in range(8):
        graph.replay()
    samples = []
    for _ in range(7):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(256):
            graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000 / 256)
    return [{"kernel": "build_k2q_csr", "samples_us": samples}]


def split_reduction(b):
    import torch
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    q = torch.randn((b, 16, 192), device="cuda", dtype=torch.bfloat16)
    kv = torch.randn((b * 8, 16, 4, 192), device="cuda", dtype=torch.bfloat16)
    table = torch.arange(b * 8, dtype=torch.int32, device="cuda").reshape(b, 8)
    lens = torch.full((b,), 123, dtype=torch.int32, device="cuda")
    offsets = torch.arange(b + 1, dtype=torch.int32, device="cuda")

    def op():
        return flash_attn_varlen_func(
            q, kv, kv, 1, offsets, 8192, seqused_k=lens, causal=True, block_table=table, fa_version=2
        )

    return kernel_timings(op, launch_details=True)


def score(b):
    import torch
    from vllm.models.minimax_m3.nvidia.ops import minimax_m3_index_decode_score_cutedsl

    q = torch.ones((b, 4, 128), dtype=torch.bfloat16, device="cuda")
    kv = torch.ones((b, 128, 128), dtype=torch.bfloat16, device="cuda")
    table = torch.arange(b, device="cuda", dtype=torch.int32).view(-1, 1)
    lens = torch.full((b,), 17, dtype=torch.int32, device="cuda")
    out = torch.empty((b, 4, 8192), device="cuda").transpose(0, 1)

    def op():
        return minimax_m3_index_decode_score_cutedsl(q, kv, table, lens, 8192, 0, 1, 4, 1, 1, score_out=out)

    return kernel_timings(op, launch_details=True)


def probe():
    from .worker_paged_decode import dense

    meta = require_b200()
    rows = []

    def measure(case, fn):
        fn()
        start = time.time()
        result = fn()
        while time.time() - start < 0.08:
            result = fn()
        rows.append({"case": case, "start": start, "end": time.time(), "kernels": result})

    for dim in (128, 256, 512):
        case = {
            "phase": "decode",
            "b": 1,
            "q": 1,
            "p": 127,
            "heads": 12,
            "kv_heads": 3,
            "dim": dim,
            "cache": "bf16",
        }
        measure(case, lambda case=case: dense(case, "cold", launch_details=True))
    measure({"role": "k2q"}, csr)
    measure({"role": "m3_core"}, lambda: csr(True))
    for b in (1, 8):
        measure({"role": "combine", "b": b}, lambda b=b: split_reduction(b))
    for b in (3, 48):
        measure({"role": "score", "b": b}, lambda b=b: score(b))
    return dict(meta, rows=rows)


def publish(path, clock):
    from arch_sim.core.codec import load
    from microbench.common.clocks import check_device, trace

    from .series_evidence import ROOT, write

    doc = load(path)
    monitor = trace(clock)
    check_device(monitor, doc)
    doc["samples"] = [
        a for a in monitor["samples"] if any(r["start"] < a[0] <= r["end"] for r in doc["rows"])
    ]
    write(ROOT.parent / "attention" / "first_tile.json.gz", doc)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        publish(*sys.argv[1:])
    else:
        save(Path(sys.argv[1]), probe())
