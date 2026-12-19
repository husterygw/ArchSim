"""Single-layer shape sweeps, using the installed vLLM runner and its default dispatch."""

import argparse
import gzip
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import require_b200
from .mla import EXECUTE


def config(family, h, v, d):
    if family == "dsa":
        from .mla import DIMS

        return dict(
            DIMS,
            architectures=["DeepseekV32ForCausalLM"],
            model_type="deepseek_v32",
            index_head_dim=128,
            index_n_heads=64,
            index_topk=2048,
            num_attention_heads=h,
            num_key_value_heads=h,
            intermediate_size=2048,
        )
    if family == "mla":
        from .mla import DIMS

        if (v, d) != (1, 576):
            raise ValueError("invalid latent geometry")
        return dict(DIMS, num_attention_heads=h, num_key_value_heads=h, intermediate_size=2048)
    if family == "msa":
        return {
            "model_type": "minimax_m3_text",
            "architectures": ["MiniMaxM3SparseForCausalLM"],
            "vocab_size": 1024,
            "hidden_size": 6144,
            "num_attention_heads": h,
            "num_key_value_heads": v,
            "num_hidden_layers": 1,
            "head_dim": d,
            "moe_layer_freq": [0],
            "num_mtp_modules": 0,
            "dense_intermediate_size": 2048,
            "sparse_attention_config": {
                "use_sparse_attention": True,
                "sparse_index_dim": 128,
                "sparse_num_index_heads": v,
                "sparse_topk_blocks": 16,
                "sparse_block_size": 128,
                "sparse_disable_index_value": [1],
                "sparse_score_type": "max",
                "sparse_init_block": 0,
                "sparse_local_block": 1,
                "sparse_attention_freq": [1],
            },
        }
    with gzip.open("data/raw/b200/validation/state_decode.json.gz") as stream:
        model = json.load(stream)["gqa"]["bf16"]["model"]
    return dict(model, num_attention_heads=h, num_key_value_heads=v, head_dim=d, intermediate_size=2048)


def extract(trace, b, n):
    with gzip.open(trace) as f:
        events = json.load(f)["traceEvents"]
    steps = sorted(
        (e["ts"], e["ts"] + e["dur"], tuple(map(int, m.groups())))
        for e in events
        if e.get("cat") == "user_annotation"
        and (m := EXECUTE.fullmatch(e["name"]))
        and any(map(int, m.groups()))
    )
    if [s[2] for s in steps] != [(b, b * n, 0, 0), (0, 0, b, b)]:
        raise ValueError((b, n, steps))
    phases = []
    for start, end, _ in steps:
        launches = [
            e for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver") and start <= e["ts"] < end
        ]
        ids = {e["args"]["correlation"] for e in launches if "correlation" in e.get("args", {})}
        gpu = sorted(
            (e for e in events if e.get("cat") == "kernel" and e["args"].get("correlation") in ids),
            key=lambda e: e["ts"],
        )
        nodes = []
        for e in gpu:
            a = e["args"]
            nodes.append(
                [
                    e["name"],
                    a["grid"],
                    a["block"],
                    a.get("registers per thread"),
                    a.get("shared memory"),
                    e["ts"] - gpu[0]["ts"],
                    e["dur"],
                ]
            )
        phases.append({"graphs": sum(e["name"] == "cudaGraphLaunch" for e in launches), "nodes": nodes})
    return phases


def panel():
    return [
        (b, n)
        for b in (1, 2, 4, 8, 16, 32, 64)
        for n in (64, 255, 512, 1023, 2048, 4095, 6144)
        if b * n <= 65536
    ]


def collect(args):
    from vllm import LLM, SamplingParams

    meta = require_b200()
    if args.family == "msa":
        from transformers import AutoConfig
        from vllm.transformers_utils.configs.minimax_m3 import MiniMaxM3TextConfig

        AutoConfig.register("minimax_m3_text", MiniMaxM3TextConfig, exist_ok=True)
    cases = json.loads(args.shapes.read_text()) if args.shapes else panel()
    family, dt = args.family, args.kv
    h, v, d = args.heads
    model = config(family, h, v, d)
    if args.proj != "bf16":
        from .mla import QUANT

        model["quantization_config"] = QUANT[args.proj]
    with TemporaryDirectory() as tmp, args.out.open("x", buffering=1) as stream:
        root = Path(tmp)
        (root / "config.json").write_text(json.dumps(model))
        traces = root / "traces"
        llm = LLM(
            model=tmp,
            load_format="dummy",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=8192,
            max_num_seqs=64,
            max_num_batched_tokens=65536,
            enable_prefix_caching=False,
            kv_cache_dtype="auto" if dt == "bf16" else dt,
            kv_cache_memory_bytes=3 << 30,
            profiler_config={
                "profiler": "torch",
                "torch_profiler_dir": str(traces),
                "ignore_frontend": True,
                "torch_profiler_with_stack": False,
                "torch_profiler_dump_cuda_time_total": False,
            },
        )
        engine = llm.llm_engine.engine_core
        try:
            params = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True, detokenize=False)
            for b, n in cases:
                prompts = [
                    {"prompt_token_ids": [2 + (j + 37 * i) % 1000 for j in range(n)]} for i in range(b)
                ]
                samples = []
                for rep in range(-1, 3):
                    if rep >= 0:
                        llm.start_profile(profile_prefix=f"{b}-{n}-{rep}")
                    engine.call_utility("pause_scheduler", "keep", False)
                    try:
                        llm.enqueue(prompts, params, use_tqdm=False)
                    finally:
                        engine.call_utility("resume_scheduler")
                    llm.wait_for_completion(use_tqdm=False)
                    if rep >= 0:
                        end = time.time()
                        llm.stop_profile()
                        (trace,) = traces.rglob("*.pt.trace.json.gz")
                        samples.append(extract(trace, b, n))
                        trace.unlink()
                    elif rep == -1:
                        start = time.time()
                print(
                    json.dumps(
                        dict(
                            meta,
                            proj=args.proj,
                            family=family,
                            heads=args.heads,
                            kv=dt,
                            b=b,
                            n=n,
                            samples=samples,
                            start=start,
                            end=end,
                        )
                    ),
                    file=stream,
                )
        finally:
            engine.shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("family", choices=["dense", "msa", "mla", "dsa"])
    cli.add_argument("kv")
    cli.add_argument("heads", type=int, nargs=3)
    cli.add_argument("out", type=Path)
    cli.add_argument("--proj", default="bf16", choices=["bf16", "fp8_block", "nvfp4"])
    cli.add_argument("--shapes", type=Path)
    collect(cli.parse_args())
