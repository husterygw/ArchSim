"""Local B200 measurements and paired archive data are never calibration inputs."""

import argparse
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from arch_sim import predict, predict_target
from arch_sim.core.codec import load
from arch_sim.hardware.profile import inspect
from arch_sim.operators.attention.recipes.sm100.worker import lower
from arch_sim.operators.gemm.recipes.sm100 import low
from arch_sim.operators.moe.recipes.sm100 import precision, waves
from arch_sim.registry import problem
from arch_sim.transfer.mapping import resolve

from .routes import path
from .sparse import spec


def read(file):
    with gzip.open(file) as f:
        return json.load(f)


def local(row):
    key, profile, q, actual = row
    if key == "production.dsa":
        q = spec(*q)
        q["workload"]["cache_state"] = "warm"
    result = predict(q, profile=path(profile), solver="exact_fast")
    if result["status"] != "estimated":
        raise ValueError((key, result.get("reason")))
    if key == "worker.module.module":
        key = "worker.mla.module"
    return key, result["latency_us"], actual


def stats(pairs):
    x, y = np.array(pairs).T
    if not np.all((x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)):
        raise ValueError("Invalid timing")
    return np.percentile(100 * np.abs(x / y - 1), [50, 90])


def table(groups):
    lines = ["| 分组 | 数量 | P50 | P90 |", "|---|---:|---:|---:|"]
    for key, rows in sorted(groups.items()):
        a, b = stats(rows)
        lines.append(f"| {key} | {len(rows)} | {a:.2f}% | {b:.2f}% |")
    return "\n".join(lines)


def measure(workers):
    groups = defaultdict(list)
    root = Path("data/raw/b200/validation")
    rows = [row for name in ("bf16", "families", "workers") for row in read(root / (name + ".json.gz"))]
    if len(rows) != 4985:
        raise ValueError("Incomplete B200 panel")
    with ProcessPoolExecutor(workers) as pool:
        for k, x, y in pool.map(local, rows, chunksize=8):
            groups[k].append((x, y))
            if k.startswith("mla.module."):
                groups["mla.module.all"].append((x, y))
            if k.startswith("moe."):
                groups["moe.all." + k.split(".")[-1]].append((x, y))
    activation = defaultdict(list)
    for dt, branch, shape, actual, quant in read(root / "activation.json.gz"):
        p, rates, _ = inputs("gemm/" + dt)
        _, stages = low.schedule(p, shape, rates[0])
        for label in [branch, "confirmation"] if branch != "aligned" else [branch]:
            activation[label + " 整次"].append((low.elapsed(stages), actual))
            activation[label + " 量化"].append((stages["activation_quant"]["quant"], quant))
    if len(activation["confirmation 整次"]) != 580:
        raise ValueError("Incomplete activation panel")
    text = """# B200 单算子准确度

表中 P50、P90 为 |预测耗时 / 实测耗时 − 1| 的百分位数。目标为 P50 < 15%、P90 < 30%，分组独立判定。固定模板、生产库、核心计算、KV 写入、整层和 rank 内执行的计时边界不同。MoE 的 auto 和 observed 共享实测，分别用自动分派和实测 kernel 序列。all 行是对应子组汇总。

输入来自本地 B200 留存的实测记录。worker.mla.module 为 360 个 worker 输入，mla.module.all 为另行采集的 240 个分支验证输入。Linear 三组各含 128 个独立验证输入。各组样本使用采集时的统计量，含重复采样中位数和 CUDA Graph 计时。主表通过公开预测入口重放，激活量化附表通过同一底层调度器分解阶段。CPU 结构用例不参与误差统计。

"""
    text += (
        table(groups)
        + "\n\n## 激活量化\n\n整次使用六权重 CUDA Graph 事件时间，量化使用图内相应 kernel 的实测时间。confirmation 汇总 token、padded、deep、single，aligned 单列。\n\n"
    )
    Path("reports/accuracy.md").write_text(text + table(activation) + "\n", encoding="utf-8")


@lru_cache(None)
def inputs(profile):
    p = inspect(path(profile))
    devices = [resolve(k, True)[0] for k in ("b200", "b300_148", "b300_160")]
    if profile.startswith("gemm/"):
        return p, [low.supply(p, d) for d in devices], None
    if profile.startswith("moe/"):
        return p, [waves.supply(p, d) for d in devices], load(path(profile + "_routes"))
    return p, devices, None


def archive(file):
    groups = defaultdict(list)
    kind = file.name.split(".")[0]

    for row in read(file):
        if kind == "other":
            k, profile, q, a, b = row
            x = []
            for target in ("b200", "b300_148", "b300_160"):
                result = predict_target(
                    q, source_profile=path(profile), target=target, scenario=True, solver="exact_fast"
                )
                if result["status"] != "estimated":
                    raise ValueError((k, target, result.get("reason")))
                x.append(result["latency_us"])
        elif kind == "workers":
            k, profile, q, a, b = row
            p, rates, dispatch = inputs(profile)
            if dispatch is None:
                x = [lower(problem(q), p, d).us for d in rates]
            else:
                inp = precision.normalize(problem(q), p, dispatch)
                x = [waves.schedule(inp, p, d)["us"] for d in rates]
        else:
            k = "linear." + kind
            *shape, a, b = row
            p, rates, _ = inputs("gemm/" + kind)
            x = [low.elapsed(low.schedule(p, shape, d)[1]) for d in rates]
        groups[k + " B200"].append((x[0], a))
        for name, t in zip(("B300 148 SM", "B300 160 SM"), x[1:]):
            groups[k + " " + name].append((t, b))
            groups[k + " " + name + " 耗时比"].append((t / x[0], b / a))
    return groups


def transfer(workers):
    from .protocols import report

    groups = {}
    files = sorted(Path("data/raw/paired").glob("*.gz"))
    if {p.name.split(".")[0] for p in files} != {"fp8", "fp8_block", "nvfp4", "workers", "other"}:
        raise ValueError("Incomplete paired panel")
    with ProcessPoolExecutor(workers) as pool:
        for part in pool.map(archive, files):
            groups.update(part)
    text = """# 跨芯片条件预测

使用 ops_simu 与 AIConfigurator 的 B200、B300 配对归档重算。BF16 配对缺少相同 kernel、图和重放协议的证据，仅用于诊断。归档协议与本地验证有差异，特别是 vLLM 栈、量化和缓存状态。两种 SM 数均为情景假设。耗时比为 B300 / B200，偏差可能相消。表中为绝对百分比误差，DV100P、DV105 暂无实测。

本表保留原始配对。MLA 的 B200 和 B300 采集协议有差异。另见[同期归档对照和其他算子核验](protocols.md)。

"""
    report()
    Path("reports/transfer.md").write_text(text + table(groups) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    (transfer if args.archive else measure)(args.workers)
