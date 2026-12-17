"""Check operator dispatch outside the timing loop using CUPTI launch records."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from arch_sim.core.codec import save

from .vector import INDUCTOR, OPS, compiled, make


def launches(op, samples):
    import torch

    result = []
    with TemporaryDirectory() as tmp:
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            for i, (_, call) in enumerate(samples):
                with torch.profiler.record_function(f"vector_{i}"):
                    call()
        trace = Path(tmp) / "dispatch.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
        ranges = [
            e for e in events if e.get("cat") == "user_annotation" and e["name"].startswith("vector_")
        ]
        kernels = [e for e in events if e.get("cat") == "kernel"]
        for event in ranges:
            w = samples[int(event["name"].split("_")[1])][0]
            ids = {
                e["args"].get("correlation")
                for e in events
                if e.get("cat") in ("cuda_runtime", "cuda_driver")
                and event["ts"] <= e["ts"] <= event["ts"] + event["dur"]
            }
            records = [
                {
                    "name": e["name"],
                    "grid": e["args"]["grid"],
                    "block": e["args"]["block"],
                    "registers": e["args"].get("registers per thread"),
                }
                for e in kernels
                if e["args"].get("correlation") in ids
            ]
            if not records:
                raise ValueError((op, w, len(kernels)))
            result.append({"op": op, "shape": w, "kernels": records})
        if len(ranges) != len(samples):
            raise ValueError("missing annotations")
    return result


def capture(root):
    import torch

    torch._dynamo.config.recompile_limit = 128
    result = []
    with torch.inference_mode():
        inductor = json.loads((root / "source.json").read_text()).get("inductor", False)
        for op in INDUCTOR if inductor else OPS:
            if not (root / (op + ".jsonl")).exists():
                continue
            fn = compiled(op, inductor)
            seen = set()
            samples = []
            for row in (root / (op + ".jsonl")).read_text().splitlines():
                w = json.loads(row)[0]
                n = w["rows"]
                if (
                    n not in (1, 16, 32, 1024)
                    or n != 32
                    and op not in ("embedding", "rmsnorm", "qk_norm_rope", "sigmoid_mul")
                ):
                    continue
                key = (n, w.get("width"), w.get("q_heads"), w.get("kv_heads"), w.get("head_dim"))
                if key in seen:
                    continue
                seen.add(key)
                call = make(op, w, fn)
                call()
                samples.append((w, call))
            result.extend(launches(op, samples))
            print(op, len(samples), flush=True)
            save(root / "dispatch.json", result)
            del samples, call


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    capture(parser.parse_args().root)
