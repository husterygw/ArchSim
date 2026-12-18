"""Independent B200 validation of vLLM packed GDN and native KDA kernels, never used for fitting."""

import argparse
import csv
import json
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .common import persist, require_b200

BATCHES = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64)
PANELS = {
    "gdn": (1, 2, 4, 8, 12, 16, 24, 28, 29, 31, 32, 33, 40, 44, 46, 48, 49, 56, 64),
    "kda": (1, 2, 4, 7, 8, 9, 10, 12, 14, 15, 16, 17, 19, 20, 21, 22, 24, 32, 48, 64),
}
KERNELS = {
    "gdn": "fused_recurrent_gated_delta_rule_packed_decode_kernel",
    "kda": "kda_decode_fusion_many_heads_kernel",
}
MODES = ("hot", "rotating", "cold")
METRICS = (
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__t_sectors.sum",
    "lts__t_sector_hit_rate.pct",
)


def fixture(family, b, slots, ids):
    import torch

    opts = {"dtype": torch.bfloat16, "device": "cuda"}
    heads = 32 if family == "gdn" else 96
    d = heads * 128
    state = torch.randn((slots * b + 1, heads, 128, 128), device="cuda")
    decay = torch.zeros(heads, device="cuda")
    if family == "gdn":
        from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
            fused_recurrent_gated_delta_rule_packed_decode as packed,
        )

        x = torch.randn((b, 8192), **opts)
        a, beta = (torch.randn((b, heads), **opts) for _ in range(2))
        bias = torch.randn(heads, **opts)
        out = torch.empty((b, 1, heads, 128), **opts)

        def run():
            packed(x, a, beta, decay, bias, 128**-0.5, state, out, ids, True)
    else:
        from vllm import _custom_ops as ops

        # Preserve the row stride of the packed projection (including the low rank gate).
        mixed, gate, _, beta = torch.randn((b, 4 * d + 128 + heads), **opts).split(
            [3 * d, d, 128, heads], -1
        )
        weight = torch.randn(3, 4, d, device="cuda") * 0.2
        conv = torch.randn(slots * b + 1, 3, 3 * d, **opts).transpose(1, 2)
        raw = torch.randn(1, b, heads, 128, **opts)
        norm = torch.ones(128, device="cuda")
        bias = torch.zeros(d, device="cuda")
        out = torch.empty_like(raw)

        def run():
            ops.fused_kda_decode(
                mixed,
                weight,
                None,
                conv,
                raw,
                beta.unsqueeze(0),
                decay,
                bias,
                ids,
                state,
                out=out,
                lower_bound=-5.0,
                output_gate=gate.view(b, heads, 128),
                norm_weight=norm,
                norm_eps=1e-5,
            )

    return run, out


def collect(counters, family="gdn", batches=BATCHES):
    import torch

    device = require_b200()
    torch.manual_seed(42)
    sweep = torch.randn(96 << 20, device="cuda")
    rows = []
    for b in batches:
        # Use an independent rotating pool larger than twice L2.
        slots = max(3, 160 // b + 1)
        ids = torch.arange(1, b + 1, device="cuda", dtype=torch.int32)
        run, out = fixture(family, b, slots, ids)
        indices = [ids + j * b for j in range(slots)]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run()
            for mode in MODES:
                context = (
                    nullcontext()
                    if counters
                    else torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ]
                    )
                )
                with context as prof:
                    for j in range(-slots - 8, 1 if counters else 31):
                        ids.copy_(indices[j % slots if mode == "rotating" else 0])
                        if mode == "cold":
                            sweep.sum()
                        if counters and j == 0:
                            stream.synchronize()
                            torch.cuda.cudart().cudaProfilerStart()
                        graph.replay()
                    stream.synchronize()
                    if counters:
                        torch.cuda.cudart().cudaProfilerStop()
                if not counters:
                    with TemporaryDirectory() as tmp:
                        path = Path(tmp) / "trace.json"
                        prof.export_chrome_trace(str(path))
                        events = json.loads(path.read_text())["traceEvents"]
                    samples = [
                        e["dur"]
                        for e in sorted(events, key=lambda e: e.get("ts", 0))
                        if e.get("cat") == "kernel" and KERNELS[family] in e["name"]
                    ]
                    if len(samples) != 31 + slots + 8 or not torch.isfinite(out).all().item():
                        raise ValueError("invalid packed replay")
                    samples = samples[-31:]
                    rows.append({"batch": b, "cache": mode, "us": median(samples), "samples_us": samples})
        stream.synchronize()
    return {"device": device, "rows": rows}


def parse(path, family="gdn", batches=BATCHES):
    with path.open() as f:
        table = csv.DictReader(s for s in f if s.startswith('"'))
        records = [r for r in table if r["ID"]]
    keys = [(b, m) for b in batches for m in MODES]
    result = []
    for (b, m), r in zip(keys, records, strict=True):
        if KERNELS[family] not in r["Kernel Name"]:
            raise ValueError("unexpected kernel")
        result.append(dict(batch=b, cache=m, **{k: float(r[k].replace(",", "")) for k in METRICS}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--counters", action="store_true")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--family", choices=PANELS, help="dense sampling at L2 capacity transitions")
    args = parser.parse_args()
    config = (args.family, PANELS[args.family]) if args.family else ()
    if not args.counters and args.out is None:
        parser.error("--out is required to save results")
    if args.counters:
        collect(True, *config)
    else:
        persist(args.out, parse(args.csv, *config) if args.csv else collect(False, *config))
