"""Untimed BF16 F.linear dispatch probe for the default CUDA vLLM backend."""

import json
import sys
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from microbench.common.measurement import kernel_events

from .inventory import SHAPES, read
from .linear import panel


def collect(out):
    import torch
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

    assert dispatch_unquantized_gemm().__name__ == "default_unquantized_gemm"
    assert torch.cuda.get_device_name(0) == "NVIDIA B200"

    def dims(shape):
        return tuple(shape[1:])

    shapes = sorted(set(map(tuple, read(SHAPES))) | set(panel()), key=lambda s: (dims(s), s[0]))
    with torch.inference_mode(), TemporaryDirectory() as tmp, out.open("x", buffering=1) as stream:
        for (n, k), group in groupby(shapes, dims):
            rows = list(group)
            x = torch.zeros(rows[-1][0], k, device="cuda", dtype=torch.bfloat16)
            w = torch.zeros(n, k, device="cuda", dtype=torch.bfloat16)

            def call(rows=rows, x=x, w=w):
                for m, _, _ in rows:
                    torch.nn.functional.linear(x[:m], w)

            torch.nn.functional.linear(x[:1], w)
            torch.cuda.synchronize()
            launches = []
            for event in kernel_events(call, tmp):
                a = event["args"]
                if "splitKreduce_kernel" in event["name"] and launches:
                    launches[-1]["reducer"] = event["name"]
                else:
                    launches.append(
                        {
                            "name": event["name"],
                            "grid": a["grid"],
                            "block": a["block"],
                            "shared": a.get("shared memory"),
                            "registers": a.get("registers per thread"),
                        }
                    )
            if len(rows) != len(launches):
                print("ambiguous", n, k, len(rows), len(launches), flush=True)
                continue
            for shape, node in zip(rows, launches, strict=True):
                print(json.dumps([shape, node]), file=stream)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
