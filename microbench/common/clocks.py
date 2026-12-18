"""Record a probe's NVML clock trace without changing GPU clock settings."""

import argparse
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

from arch_sim.core.codec import encode, load


def monitor(gpu, command):
    import pynvml as nv

    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(gpu)
        uuid = nv.nvmlDeviceGetUUID(handle)
        if nv.nvmlDeviceGetUtilizationRates(handle).gpu >= 5:
            raise RuntimeError(f"GPU {gpu} is busy")
        samples = []
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
        with subprocess.Popen(command, env=env) as child:
            try:
                while child.poll() is None:
                    samples.append(
                        [
                            time.time(),
                            nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
                            nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                            nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_MEM),
                            nv.nvmlDeviceGetCurrentClocksThrottleReasons(handle),
                        ]
                    )
                    time.sleep(0.01)
            finally:
                if child.poll() is None:
                    child.terminate()
        return {"uuid": uuid, "samples": samples, "returncode": child.returncode}
    finally:
        nv.nvmlShutdown()


def trace(path):
    record = load(path)
    if record.get("returncode", 0) or not record["samples"] or not record["uuid"]:
        raise ValueError(f"failed or empty measurement: {path}")
    return record


def check_device(record, row):
    if not row["uuid"] or row["uuid"].removeprefix("GPU-") != record["uuid"].removeprefix("GPU-"):
        raise ValueError("probe and clock trace refer to different devices")


def histogram(record, *, start=None, end=None):
    """Count SM samples in (start, end], or during nonzero GPU activity."""
    if (start is None) != (end is None):
        raise ValueError("both window bounds are required")
    return Counter(
        str(mhz)
        for ts, mhz, util, *_ in record["samples"]
        if (util > 0 if start is None else start < ts <= end)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("gpu", type=int)
    cli.add_argument("out", type=Path)
    cli.add_argument("command", nargs="+")
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        result = monitor(args.gpu, args.command)
        f.write(encode(result))
    raise SystemExit(result["returncode"])
