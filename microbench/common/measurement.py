"""GPU inventory, stable suite sharding and six-layer CUDA graph traces."""

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from arch_sim.core.codec import load as read

GPU_FIELDS = "index,uuid,name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,memory.used,utilization.gpu"


def snapshot(device):
    command = [
        "nvidia-smi",
        "-i",
        str(device),
        "--query-gpu=" + GPU_FIELDS,
        "--format=csv,noheader,nounits",
    ]
    fields = subprocess.check_output(command, text=True).strip().split(", ")
    return dict(zip(GPU_FIELDS.split(","), fields))


def kernel_events(replay, folder):
    import torch

    # Capture outside the profiler. Only an unmodified graph replay is traced.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        replay()
        torch.cuda.synchronize()
    path = Path(folder) / "trace.json"
    prof.export_chrome_trace(str(path))
    return sorted((e for e in read(path)["traceEvents"] if e.get("cat") == "kernel"), key=lambda e: e["ts"])


def output_path(explicit, state, filename=None):
    if explicit is not None:
        return explicit
    if state["name"] != "NVIDIA B200":
        raise ValueError(f"no measurement protocol for {state['name']}")
    sku = "b200"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path("outputs/probes") / sku / state["uuid"] / f"{stamp}-{uuid4().hex[:12]}"
    path = folder / filename if filename else folder
    print(f"Measurement output: {path}", flush=True)
    return path
