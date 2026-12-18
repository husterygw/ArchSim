"""Replay the B200 decode controls independently from profile construction."""

from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median

from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import source_spec
from arch_sim.isolated import fast
from arch_sim.operators.attention.recipes.sm100.worker import lower
from arch_sim.registry import problem

from .accuracy import read, stats, table
from .attention_resources import mla_query, requests
from .routes import path


def replay():
    data = read("data/raw/b200/validation/decode.json.gz")
    profile = inspect(path("attention/production"))
    device = source_spec()
    results = defaultdict(list)
    clocks = [r["sm_mhz_counts"] for r in [*data["gqa"], data["mla"]]]
    if data["vllm"] != "0.32.0" or any(set(c) != {"1965"} or not c["1965"] for c in clocks):
        raise ValueError("decode probe protocol drift")

    def simulate(query):
        g = lower(query, profile, device)
        if not isclose(max(fast(g.nodes())[1]) / 1000, g.us, abs_tol=1e-9):
            raise ValueError("decode pipeline drift")
        return g

    samples = defaultdict(list)
    for run in data["gqa"]:
        for r in run["rows"]:
            for cache, values in r["samples"].items():
                key = (r["kv"], r["b"], r["length"], r["eviction"], cache)
                if len(values) != 5:
                    raise ValueError("incomplete graph replay")
                samples[key].append((r["kernel"], r["grid"], values))
    for (kv, b, n, eviction, cache), runs in samples.items():
        g = simulate(
            problem(
                {
                    "kind": "attention",
                    "boundary": "core",
                    "precision": "bf16",
                    "workload": {
                        "family": "dense",
                        "phase": "decode",
                        "execution": "vllm_worker",
                        "kv_dtype": kv,
                        "cache": cache,
                        "requests": requests(b, 1, n - 1),
                    },
                }
            )
        )
        card = g.info["dispatch"]
        if len(runs) != 3 or any(k != card["kernel"] or grid != card["grid"] for k, grid, _ in runs):
            raise ValueError("unmatched GQA graph")
        (stage,) = [s for s in g.stages if s["kind"] == "attention"]
        # On this memory-limited panel the new first-read dependency
        # should not increase the critical path over the bandwidth bound.
        stream = max(stage["lanes"]["hbm"], stage["lanes"]["l2"])
        if not isclose(stage["us"], sum(g.decode_pipeline.latency.values()) + stream):
            raise ValueError("GQA control no longer memory bound")
        actual = median(t for _, _, values in runs for t in values)
        results[f"GQA.{kv}.{eviction}.{cache}"].append((g.us, actual))

    for r in data["mla"]["rows"]:
        g = simulate(mla_query(r["case"]))
        times = []
        for sample in r["samples"]:
            (main,) = sample["timeline"]
            if (
                not sample["graph_launches"]
                or sample["page_size"] != 32
                or sample["backend"] != g.info["backend"]
                or main["kernel"] != profile["absorbed"]["dispatch"][str(r["case"]["b"])]["main_kernel"]
            ):
                raise ValueError("unmatched MLA dispatch")
            times.append(main["duration_us"])
        if len(times) != 3:
            raise ValueError("incomplete worker replay")
        (core,) = [s["us"] for s in g.stages if s["kind"] == "core"]
        results["MLA.BF16.main"].append((core, median(times)))
        results["MLA.BF16.module"].append((g.us, median(s["busy_us"] for s in r["samples"])))
    if sorted(map(len, results.values())) != [14, 14] + [24] * 12:
        raise ValueError("incomplete decode controls")
    return results, sum(c["1965"] for c in clocks)


def report():
    results, count = replay()
    failed = [k for k, v in results.items() if any(x >= y for x, y in zip(stats(v), (15, 30), strict=True))]
    text = f"""# 解码流水线独立验证

本地 B200、vLLM 0.32.0，测量窗口内 NVML 共 {count} 次 SM 频率采样，均为 1965 MHz。所有[原始计时](../data/raw/b200/validation/decode.json.gz)只用于验证。按组报告绝对百分比误差，未达到 P50 < 15%、P90 < 30% 的组为 {"、".join(failed) or "无"}。

{table(results)}

## 协议和边界

MLA 使用 GPU 5 的 DeepSeek V3 单层 worker 和 CUDA Graph 解码。输入 BF16、页长 32，覆盖 B=1、2、4、8、16、32，最深串行 4 个 tile。每组重复三次。main 只统计注意力主核，module 取输入投影到输出投影的 GPU 忙碌区间并集，两者各自取中位数。独立归约计入整层。

GQA 使用 GPU 3 的 FlashInfer TRTLLM-gen 独立核心。32 个 Q 头、8 个 KV 头、头维 128、页长 16。B 取 1、4、8、16，含新增 token 的长度取 159、881、1793、3311、5121、7457。同步核对 kernel 与网格。每组使用三个进程各重放五次，取 15 个计时的中位数。

read 对两倍 L2 大小的缓冲求和，write 对相同大小的缓冲做原地加法。cold 在驱逐后调用，after_kv_write 在驱逐后追加 KV 再调用。warm 仅预跑同一核心，两个标签对应独立重复，没有执行驱逐。准备操作位于计时范围外。两种驱逐实验共用相同的预测输入，未对外加驱逐流量设置补偿参数。

所有 GQA 控制形状均受 HBM 或 L2 限制。逐条核对后，首批数据依赖没有延长这些形状的关键路径。[写回计数器和真实 worker 对照](state_decode.md)显示，外部写驱逐增加了主核执行期间的 DRAM 写入。该干预仅用于诊断。

运行 `python -m harness.validate.decode` 可重放本报告。采集入口为 `worker_paged_decode.Fixture` 和 `timed_states`，MLA 使用 `mla.collect`，按样本 case 调用，重复 3 次，KV 预算 2 GiB。
"""
    Path("reports/decode.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    report()
