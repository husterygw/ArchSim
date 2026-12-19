"""Paired FlashInfer programmatic dependent launch controls on independent shapes."""

import json
import sys
import time
from itertools import product

from .collect import ROOT


def main(dt):
    import flashinfer
    import torch
    import vllm
    from vllm.v1.worker.workspace import init_workspace_manager

    from .cases import case
    from .graph import pdl_control
    from .precision import bind_group

    device = torch.device("cuda", 0)
    assert vllm.__version__ == "0.32.0" and torch.cuda.get_device_name(0) == "NVIDIA B200"
    assert dt in ("fp8", "fp8_block", "nvfp4", "mxfp4_mxfp8")
    torch.cuda.set_device(device)
    init_workspace_manager(device)
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / f"pdl_{dt}.jsonl"
    with torch.inference_mode(), path.open("x", buffering=1) as out:
        for e in (4, 6, 32) if dt == "mxfp4_mxfp8" else (4, 6, 32, 64):
            bind = None
            for t, dist in product((13, 173, 647, 2129), ("balanced", "skewed")):
                c = case(dt, (3584, 1536), e, t, dist, "pdl_control")
                if bind is None:
                    route, _, bind = bind_group(c, device)
                rng = torch.Generator(device=device).manual_seed(int(c["id"][:15], 16))
                x = (
                    torch.randn((t, c["hidden_size"]), device=device, dtype=torch.bfloat16, generator=rng)
                    * 0.25
                )
                hist, call = bind(x, dist == "skewed")
                call()
                torch.cuda.synchronize()
                start = time.time()
                samples = pdl_control(call, x.shape, dt, 18)
                row = {
                    "case": c,
                    "start_s": start,
                    "end_s": time.time(),
                    "histogram": hist,
                    "boundary": route["boundary"],
                    "samples": samples,
                    "vllm": vllm.__version__,
                    "flashinfer": flashinfer.__version__,
                    "uuid": str(torch.cuda.get_device_properties(0).uuid),
                }
                out.write(json.dumps(row, allow_nan=False) + "\n")
                del call
            del bind


if __name__ == "__main__":
    main(sys.argv[1])
