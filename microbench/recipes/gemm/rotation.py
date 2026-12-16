"""Isolate the dynamic FP8 core with identical graph length and 1 vs 6 panels."""

import json
import sys
from pathlib import Path

from harness.calibrate.sm100.gemm import grid


def run(device):
    import torch
    import vllm
    from vllm import _custom_ops as ops
    from vllm.config import VllmConfig, set_current_vllm_config

    from microbench.common.measurement import snapshot
    from microbench.common.timing import graph, timing

    root = Path("outputs/probes/gemm")
    root.mkdir(parents=True, exist_ok=True)
    meta = {"start": snapshot(device), "vllm": vllm.__version__, "torch": torch.__version__}
    assert meta["start"]["name"] == "NVIDIA B200" and vllm.__version__ == "0.32.0"
    torch.set_default_dtype(torch.bfloat16)
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        (root / "rotation.jsonl").open("x", buffering=1) as f,
    ):
        for m, n, k in grid():
            a = torch.ones(m, k, device="cuda").to(torch.float8_e4m3fn)
            b = torch.ones(6, n, k, device="cuda").to(torch.float8_e4m3fn)
            sa = torch.ones(m, 1, device="cuda", dtype=torch.float32)
            sb = torch.ones(1, device="cuda", dtype=torch.float32)

            def op(i, a=a, b=b, sa=sa, sb=sb):
                return ops.cutlass_scaled_mm(a, b[i].T, out_dtype=torch.bfloat16, scale_a=sa, scale_b=sb)

            assert op(0)[0, 0].item() == k
            row = {"shape": [m, n, k]}
            for count in (1, 6):

                def launch(op=op, count=count):
                    for i in range(6):
                        op(i % count)

                handle = graph(launch)
                row[str(count)] = timing(handle, 6)
                del handle
            f.write(json.dumps(row) + "\n")
    meta["end"] = snapshot(device)
    (root / "rotation.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
