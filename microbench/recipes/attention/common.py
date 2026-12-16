"""Shared graph event, evidence and vLLM environment helpers for attention measurements."""

import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from arch_sim.core.codec import digest


def persist(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified(path):
    """Verify a plain or losslessly packed evidence document by its content ID."""
    path = Path(path)
    if path.suffix == ".json" and not path.exists():
        path = path.with_suffix(".json.gz")
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    if data["id"] != digest({k: v for k, v in data.items() if k != "id"}):
        raise ValueError(f"digest mismatch: {path}")
    return data


def require_b200():
    import torch
    import vllm

    device = torch.cuda.get_device_properties(0)
    if (vllm.__version__, device.name, device.multi_processor_count) != ("0.32.0", "NVIDIA B200", 148):
        raise ValueError("this campaign requires vLLM 0.32.0 and B200")
    return {
        "device": device.name,
        "uuid": str(device.uuid),
        "vllm": vllm.__version__,
        "torch": torch.__version__,
    }


def make_config(folder, max_model_len=8192, quant_config=None):
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig

    config = {
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "num_attention_heads": 128,
        "num_hidden_layers": 1,
        "hidden_size": 7168,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "max_position_embeddings": 131072,
    }
    (folder / "config.json").write_text(json.dumps(config))
    model = ModelConfig(
        model=str(folder),
        tokenizer=str(folder),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=max_model_len,
    )
    return VllmConfig(
        model_config=model,
        quant_config=quant_config,
        cache_config=CacheConfig(block_size=64, cache_dtype="auto"),
        scheduler_config=SchedulerConfig(
            max_model_len=max_model_len,
            max_num_batched_tokens=8192,
            max_num_seqs=8,
            is_encoder_decoder=False,
        ),
    )


def sample(fn):
    import torch

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            fn()
    for _ in range(3):
        graph.replay()
    values = []
    for _ in range(7):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda._sleep(2000000)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000 / 8)
    return values


def kernel_timings(operation, prefix=None, *, launch_details=False, timeline=False):
    """Replay the same primitive as the worker and retain per-kernel activity."""
    import torch

    operation()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        if prefix:
            prefix()
        operation()
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
    with TemporaryDirectory() as folder:
        trace = Path(folder) / "trace.json"
        prof.export_chrome_trace(str(trace))
        data = json.loads(trace.read_text())["traceEvents"]
    gpu = sorted(
        (x for x in data if x.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
        key=lambda x: x["ts"],
    )
    if not gpu or len(gpu) % 5:
        raise ValueError("incomplete primitive replay")
    stride = len(gpu) // 5
    per_kernel = []
    for i in range(stride):
        times = gpu[i::stride]
        if len({e["name"] for e in times}) != 1:
            raise ValueError("primitive replay sequence changed")
        item = {"kernel": times[0]["name"], "us": median(t["dur"] for t in times)}
        if launch_details:
            item["launch"] = launch_geometry(times[0])
            item["samples_us"] = [t["dur"] for t in times]
        if timeline:
            item["starts_us"] = [t["ts"] - gpu[j * stride]["ts"] for j, t in enumerate(times)]
        per_kernel.append(item)
    return per_kernel


def launch_geometry(event):
    args = event.get("args", {})
    return {
        key: args[key] for key in ("grid", "block", "shared memory", "registers per thread") if key in args
    }
