"""Profile B200 V4.1 bounded SWA replay under native PIECEWISE graphs."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def engine(trace_dir):
    from vllm import LLM

    from .common import require_b200

    require_b200()
    with TemporaryDirectory(prefix="archsim-replay-") as folder:
        (Path(folder) / "config.json").write_bytes(Path("configs/recipes/v41_replay.json").read_bytes())
        llm = LLM(
            model=folder,
            load_format="dummy",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=24576,
            max_num_batched_tokens=8192,
            max_num_seqs=8,
            kv_cache_memory_bytes=12 << 30,
            enable_prefix_caching=True,
            kv_cache_dtype="auto",
            language_model_only=True,
            compilation_config={"cudagraph_capture_sizes": SIZES},
            kernel_config={"enable_jit_warmup": False, "enable_flashinfer_autotune": False},
            profiler_config={
                "profiler": "torch",
                "torch_profiler_dir": str(trace_dir),
                "ignore_frontend": True,
                "torch_profiler_with_stack": False,
                "torch_profiler_dump_cuda_time_total": False,
            },
            worker_extension_cls="microbench.recipes.attention.fixture_replay.ReplayAudit",
        )
        try:
            yield llm
        finally:
            llm.llm_engine.engine_core.shutdown()


def batch(llm, prompts, count):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, max_tokens=count, ignore_eos=True, detokenize=False)
    core = llm.llm_engine.engine_core
    core.call_utility("pause_scheduler", "keep", False)
    try:
        llm.enqueue(prompts, params, use_tqdm=False)
    finally:
        core.call_utility("resume_scheduler")
    outputs = llm.wait_for_completion(use_tqdm=False)
    if len(outputs) != len(prompts) or any(len(r.outputs[0].token_ids) != count for r in outputs):
        raise ValueError("unexpected worker completion count")


SIZES = [
    1,
    2,
    4,
    8,
    64,
    128,
    160,
    192,
    256,
    384,
    512,
    640,
    736,
    768,
    800,
    896,
    1024,
    1280,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
]


def panel():
    rows = [
        ([n], 0)
        for n in (
            76,
            115,
            150,
            189,
            235,
            369,
            490,
            610,
            720,
            751,
            795,
            870,
            1000,
            1260,
            1500,
            2010,
            2900,
            4000,
            6030,
            8030,
        )
    ]
    rows += [
        ([n] * b, 0)
        for n, b in (
            (100, 2),
            (108, 4),
            (98, 8),
            (310, 2),
            (390, 2),
            (306, 4),
            (209, 8),
            (975, 4),
            (502, 8),
            (779, 8),
            (983, 8),
        )
    ]
    rows += [
        ([n], h)
        for n, h in (
            (1264, 1024),
            (2050, 1792),
            (4097, 3840),
            (8130, 7808),
            (3270, 2048),
            (4200, 2048),
            (7680, 4096),
            (8110, 2048),
        )
    ]
    return rows


def collect(mode, path, frozen=None):
    import random

    import torch
    import vllm

    from arch_sim.core.codec import digest

    from .common import persist

    if (mode == "holdout" and frozen is None) or (mode == "smoke" and frozen is not None):
        raise ValueError("holdout requires a forecast, smoke does not accept one")

    work = path.parent
    work.mkdir(exist_ok=True, parents=True)
    wanted = [([128], 0), ([768], 0), ([1024], 512), ([4096], 2048), ([8192], 0)]
    if mode == "probe":
        wanted = panel()
    if frozen:
        wanted = [(r["lengths"], r["hit"]) for r in frozen["rows"]]
    else:
        random.Random(817).shuffle(wanted)
    rows = []
    with engine(work) as llm:
        (config,) = llm.collective_rpc("setup_replay")
        print("CFG", config, flush=True)
        llm.collective_rpc("finite_weights")
        for lengths, h in wanted:
            llm.reset_prefix_cache()
            prompts = [[3 + (j + i * 41) % 1000 for j in range(n)] for i, n in enumerate(lengths)]
            if h:
                batch(llm, [{"prompt_token_ids": t[:h]} for t in prompts], 1)
                llm.collective_rpc("inspect_replay")
            batch(llm, [{"prompt_token_ids": t} for t in prompts], 1)
            (steps,) = llm.collective_rpc("inspect_replay", args=("probe" if mode == "smoke" else mode,))
            row = steps[-1]
            print(
                "NATIVE",
                lengths,
                h,
                row["past"],
                row["query"],
                row["padded"],
                row["graph"],
                row.get("evidence"),
                flush=True,
            )
            rows.append({"lengths": lengths, "hit": h, "steps": steps})
    body = {
        "protocol": "v41_replay_" + mode,
        "config": config,
        "rows": rows,
        "vllm": vllm.__version__,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "scratch": "zero_before_warmup",
        "rope_positions": 32768,
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "frozen_id": frozen["id"] if frozen else None,
    }
    persist(path, dict(body, id=digest(body)))


if __name__ == "__main__":
    import argparse

    from .common import verified

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["smoke", "probe", "holdout"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--frozen", type=Path)
    a = ap.parse_args()
    collect(a.mode, a.out, verified(a.frozen) if a.frozen else None)
