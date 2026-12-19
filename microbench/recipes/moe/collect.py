"""Local vLLM probes. CUDA dependencies are loaded only for measurement."""

import json
import sys
import time
from itertools import groupby, product
from pathlib import Path

ROOT = Path("outputs/probes/moe")
DTYPES = ("fp8", "fp8_block", "nvfp4", "mxfp4_mxfp8")
MX = DTYPES[-1]


def cases():
    from .cases import case

    for dt in DTYPES:
        for dims in ((4608, 2048), (5376, 2304)):
            for e in (4, 6, 32) if dt == MX else (4, 6, 32, 64):
                for t, dist in product((64, 192, 512, 1024), ("balanced", "skewed")):
                    yield case(dt, dims, e, t, dist, "blind")
                if dims == (4608, 2048) and e in (4, 32):
                    for t, dist in product(
                        (1, 63, 65, 127, 128, 129, 255, 256, 257), ("balanced", "skewed")
                    ):
                        yield case(dt, dims, e, t, dist, "intervention")


def confirmation():
    from .cases import case

    for dt in DTYPES:
        for dims in ((6144, 3072), (7680, 2560)):
            for e in (4, 6, 32) if dt == MX else (4, 6, 32, 64):
                for t, dist in product((17, 103, 321, 977), ("balanced", "skewed")):
                    yield case(dt, dims, e, t, dist, "confirmation")


def final_cases():
    from .cases import case

    for dt in DTYPES:
        for dims in ((5120, 3072), (6656, 2048)):
            for e in (4, 6, 32) if dt == MX else (4, 6, 32, 64):
                for t, dist in product((23, 117, 379, 911), ("balanced", "skewed")):
                    yield case(dt, dims, e, t, dist, "final")


def large_nvfp4():
    from .cases import case

    for e in (64, 160):
        for t, dist in product((256, 1024, 2048, 4096, 8192), ("balanced", "skewed")):
            yield case("nvfp4", (6144, 2560), e, t, dist, "large")


def capture(call, x, v4):
    import torch

    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = call()
    graph.replay()
    torch.cuda.synchronize()
    if out.shape != x.shape or not torch.isfinite(out).all().item():
        raise ValueError("output validation failed")
    return [event["name"] for event in v4.capture([graph.replay])[0]]


def run(phase, dt):
    if phase not in ("time", "routes", "confirm", "large", "final"):
        raise ValueError(phase)
    import flashinfer
    import torch
    import vllm
    from vllm.v1.worker.workspace import init_workspace_manager

    from .precision import bind_group, v4

    device = torch.device("cuda", 0)
    if torch.cuda.get_device_name(device) != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise RuntimeError("wrong device or vLLM")
    torch.cuda.set_device(device)
    init_workspace_manager(device)
    path = ROOT / f"{phase}_{dt}.jsonl"
    panel = confirmation() if phase == "confirm" else json.loads((ROOT / "cases.json").read_text())
    if phase == "large":
        panel = large_nvfp4()
    if phase == "final":
        panel = final_cases()
    rows = [c for c in panel if c["precision"] == dt]
    done = {json.loads(s)["case"]["id"] for s in path.read_text().splitlines()} if path.exists() else set()
    info = {
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "flashinfer": flashinfer.__version__,
        "gpu": str(torch.cuda.get_device_properties(0).uuid),
    }
    with torch.inference_mode(), path.open("a", buffering=1) as stream:
        for key, batch in groupby(
            rows, key=lambda c: (c["hidden_size"], c["inter_size"], c["num_experts"])
        ):
            bind = None
            torch.cuda.empty_cache()
            print(dt, key, flush=True)
            for c in batch:
                if c["id"] in done:
                    continue
                if bind is None:
                    route, storage, bind = bind_group(c, device)
                    # Keep allocation / weight conversion transients out of
                    # the timed windows of a new weight group.
                    torch.cuda.synchronize()
                    torch.cuda._sleep(300_000_000)
                    torch.cuda.synchronize()
                rng = torch.Generator(device=device).manual_seed(int(c["id"][:15], 16))
                x = (
                    torch.randn(
                        (c["num_tokens"], c["hidden_size"]),
                        dtype=torch.bfloat16,
                        device=device,
                        generator=rng,
                    )
                    * 0.25
                )
                h, call = bind(x, c["distribution"] == "skewed")
                r = dict(case=c, histogram=h, route=route, storage=storage, **info)
                if phase == "routes":
                    r["names"] = capture(call, x, v4)
                else:
                    if phase == "large":
                        time.sleep(0.25)
                        torch.cuda._sleep(100_000_000)
                    # Warm up outside the measured graph. Pair each row with NVML.
                    for _ in range(4):
                        call()
                    torch.cuda.synchronize()
                    r["start_s"] = time.time()
                    values = v4.time_call(call, 18, x.shape)
                    r["end_s"] = time.time()
                    if values["protocol"] != "cuda_graph":
                        raise ValueError("expected CUDA Graph")
                    r.update(values)
                stream.write(json.dumps(r, allow_nan=False) + "\n")
                del call
            del bind


if __name__ == "__main__":
    if sys.argv[1] == "register":
        rows = list(cases())
        assert len({r["id"] for r in rows}) == 384
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "cases.json").write_text(json.dumps(rows, indent=2) + "\n")
    else:
        run(*sys.argv[1:])
