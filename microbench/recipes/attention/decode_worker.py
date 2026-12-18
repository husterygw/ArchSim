"""Repeat one recorded B200 worker cohort with local vLLM and dummy weights."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import persist, require_b200
from .mla import EXECUTE
from .state_validation import KERNELS


def measure(path, family, b, length):
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    steps = sorted(
        (e["ts"], e["ts"] + e["dur"], tuple(map(int, m.groups())))
        for e in events
        if e.get("cat") == "user_annotation"
        and (m := EXECUTE.fullmatch(e["name"]))
        and any(map(int, m.groups()))
    )
    if [step[2] for step in steps] != [(b, b * (length - 1), 0, 0), (0, 0, b, b)]:
        raise ValueError("unexpected decode schedule")
    start, end, _ = steps[-1]
    launches = [
        e for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver") and start <= e["ts"] < end
    ]
    if sum(e["name"] == "cudaGraphLaunch" for e in launches) != 1:
        raise ValueError("expected one decode graph")
    ids = {e["args"]["correlation"] for e in launches if "correlation" in e.get("args", {})}
    gpu = sorted(
        (
            e
            for e in events
            if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
            and e.get("args", {}).get("correlation") in ids
        ),
        key=lambda e: e["ts"],
    )
    (core,) = [e for e in gpu if KERNELS.get(family, "fmhaSm") in e["name"]]
    launch = {k: core["args"][k] for k in ("grid", "block", "shared memory", "registers per thread")}
    sample = {"us": core["dur"]}
    if family in KERNELS:
        first = next(i for i, e in enumerate(gpu) if "nvjet" in e["name"])
        stop = next(
            i
            for i, e in enumerate(gpu)
            if i > first and ("fused_add_rms_norm" in e["name"] or "std::enable_if" in e["name"])
        )
        if core not in gpu[first:stop]:
            raise ValueError("incomplete projection window")
        sample["module"] = [
            {"kernel": e["name"], "start_us": e["ts"] - gpu[first]["ts"], "duration_us": e["dur"]}
            for e in gpu[first:stop]
        ]
    else:
        (update,) = [e for e in gpu if "reshape_and_cache" in e["name"]]
        sample["update_us"] = update["dur"]
    return core["name"], launch, sample


def collect(family, out):
    if family == "mla":
        from .mla import collect as collect_mla

        with gzip.open("data/raw/b200/validation/dispatch.json.gz") as f:
            cases = [row["case"] for row in json.load(f)["workers"]["mla"]]
        collect_mla(cases, out, 3, 32, 2 << 30)
        return

    from vllm import LLM, SamplingParams

    meta = require_b200()
    with gzip.open("data/raw/b200/validation/state_decode.json.gz") as f:
        data = json.load(f)
    cohort = data[family]["module"] if family in KERNELS else data["gqa"][family]
    rows = cohort["rows"]
    seqs = max(r["b"] for r in rows)
    budget = max(r["length"] * r["b"] for r in rows)
    options = {"mamba_ssm_cache_dtype": "float32"} if family == "gdn" else {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "config.json").write_text(json.dumps(cohort["model"]))
        traces = folder / "traces"
        llm = LLM(
            model=tmp,
            load_format="dummy",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=8192,
            max_num_seqs=seqs,
            max_num_batched_tokens=max(8192, budget + seqs),
            enable_prefix_caching=False,
            kv_cache_dtype="fp8" if family == "fp8" else "auto",
            kv_cache_memory_bytes=max(
                512 << 20, (budget + 32 * seqs) * 2048 * (1 if family == "fp8" else 2) + (64 << 20)
            ),
            profiler_config={
                "profiler": "torch",
                "torch_profiler_dir": str(traces),
                "ignore_frontend": True,
                "torch_profiler_with_stack": False,
                "torch_profiler_dump_cuda_time_total": False,
            },
            **options,
        )
        engine = llm.llm_engine.engine_core
        try:
            params = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True, detokenize=False)
            for r in sorted(rows, key=lambda x: (x["b"], x["length"])):
                b, n = r["b"], r["length"]
                prompts = [
                    {"prompt_token_ids": [2 + (j + 37 * i) % 1000 for j in range(n - 1)]} for i in range(b)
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
                        llm.stop_profile()
                        (trace,) = traces.rglob("*.pt.trace.json.gz")
                        kernel, launch, sample = measure(trace, family, b, n)
                        trace.unlink()
                        if kernel != r["kernel"] or launch != r["launch"]:
                            raise ValueError("local dispatch changed")
                        samples.append(sample)
                persist(
                    out / f"{b}-{n}.json",
                    dict(meta, b=b, length=n, kernel=kernel, launch=launch, samples=samples),
                )
        finally:
            engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=(*KERNELS, "bf16", "fp8", "mla"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    collect(args.family, args.out)
