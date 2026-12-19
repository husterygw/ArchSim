"""Keep the measured GPU spans and launch witnesses, never use them for calibration."""

import gzip
import json
from pathlib import Path

from arch_sim.core.codec import encode
from microbench.common.clocks import check_device, histogram, trace

ROOT = Path("data/raw/b200/validation")
LOCAL = ROOT / "attention_series.json.gz"
HOLDOUT = ROOT / "attention_confirmation.json.gz"
SHAPES = ROOT / "attention_shapes.json.gz"


def write(path, obj):
    path.write_bytes(gzip.compress(encode(obj), mtime=0))


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def crop(nodes, family, decode):
    names = [x[0].lower() for x in nodes]
    if family == "dense":
        a = next(i for i, n in enumerate(names) if "fmhasm100" in n or "flash::flash_fwd" in n)
        b = a + 1
        while b < len(nodes) and ("combine_kernel" in names[b] or "fmhareduction" in names[b]):
            b += 1
        return nodes[a:b], "FLASHINFER" if "fmhasm100" in names[a] else "FLASH_ATTN"
    if family == "dsa":
        a = next(i for i, n in enumerate(names) if "_fused_embed_norm" in n)
        b = next(i for i, n in enumerate(names) if i > a and "fused_add_rms_norm" in n)
        name = " ".join(names[a + 1 : b])
        if "sparse_mla_index_remap" in name:
            if "sparse_fwd" in name:
                return nodes[a + 1 : b], "FLASHMLA_SPARSE"
            if "fmhasm100" in name:
                return nodes[a + 1 : b], "FLASHINFER_MLA_SPARSE"
        if "flashattentionforward" in name:
            return nodes[a + 1 : b], "FLASH_ATTN"
        raise ValueError("unknown DSA backend")
    norms = [i for i, n in enumerate(names) if "rms_norm" in n or "flashinfernormkernels" in n]
    a, b = norms[:2]
    layer = nodes[a + 1 : b]
    name = " ".join(names[a + 1 : b])
    if family == "msa":
        if not all(k in name for k in ("minimax_m3_fused", "sparse_topk")):
            raise ValueError("missing M3 fusion or selection")
        if "_gqa_sparse_decode" in name and "_merge_topk_attn" in name:
            return layer, "M3_TRITON_SPLIT_K"
        if "k2q_" in name and "sparseattentionforward" in name:
            return layer, "M3_SPARSE_SM100"
    elif "concat_and_cache_mla" in name:
        if "flashattentionforward" in name:
            return layer, "FLASH_ATTN"
        if "fmhasm100" in name:
            return layer, "FLASHINFER_MLA" if decode else "TRTLLM_RAGGED"
    raise ValueError((family, name[:300]))


def collect(paths, heldout=False):
    records = []
    names = {}
    seen = set()
    for path in paths:
        monitor = trace(path.with_suffix(".clock"))
        for line in path.open():
            r = json.loads(line)
            r.setdefault("proj", "bf16")
            check_device(monitor, r)
            clocks = histogram(monitor, start=r["start"], end=r["end"])
            # Some graph-only sweeps repeat a short shape. Keep the first
            # capture in input order, independently of the measured latency.
            key = (r["family"], r["proj"], r["kv"], tuple(r["heads"]), r["n"], r["b"])
            if key in seen:
                continue
            seen.add(key)
            reps = r.pop("samples")
            if len(reps) != 3 or r["device"] != "NVIDIA B200" or r["vllm"] != "0.32.0":
                raise ValueError("wrong worker protocol")
            for decode, steps in enumerate(zip(*reps, strict=True)):
                samples = []
                routes = set()
                for step in steps:
                    nodes, backend = crop(step["nodes"], r["family"], decode)
                    routes.add(backend)
                    samples.append(
                        [
                            [
                                names.setdefault(n[0], len(names)),
                                *n[1:5],
                                round(n[-2] - nodes[0][-2], 5),
                                n[-1],
                            ]
                            for n in nodes
                        ]
                    )
                (backend,) = routes
                (graphs,) = {s["graphs"] for s in steps}
                records.append(
                    dict(
                        r,
                        heldout=heldout,
                        backend=backend,
                        graphs=graphs,
                        clocks=clocks,
                        samples=samples,
                        phase="decode" if decode else "prefill",
                    )
                )
    return {"kernels": list(names), "rows": records}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--heldout", action="store_true")
    args = parser.parse_args()
    write(args.output, collect(args.runs, args.heldout))
