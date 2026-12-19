"""CPU-only GEMM validation. Neither launch observations nor timings are fitted here."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import prod
from pathlib import Path
from statistics import median

from arch_sim import ArchSim
from arch_sim.operators.gemm.recipes.sm100 import low
from microbench.recipes.gemm.inventory import (
    FIXED,
    FRESH,
    HOLDOUT,
    LOCAL,
    PAIRED,
    ROTATION,
    SHAPES,
    TYPES,
    read,
    sha,
)
from microbench.recipes.gemm.linear import confirmation
from microbench.recipes.gemm.linear_archive import KERNELS

from .accuracy import inputs, table
from .moe_resources import direction


@lru_cache(None)
def sim(device="b200"):
    return ArchSim(device, scenario=device != "b200", cache_size=0)


def replay(shape):
    times = [sim().gemm(*shape, dtype=dt) * 1e6 for dt in TYPES]
    target = []
    for d in ("b300_148", "b300_160"):
        target.extend(sim(d).gemm(*shape, strategy=s) * 1e6 for s in ("source_fixed", "search"))
    return times, target


def interventions():
    result = defaultdict(Counter)
    errors = defaultdict(list)
    held = set(confirmation())

    def score(key, a, b, x, y):
        count = result[key]
        count["all"] += 1
        sign = direction(a, b)
        if sign:
            count["resolved"] += 1
            errors[key].append(abs((y - x) - (median(b) - median(a))))
            if abs(y - x) < 1e-9:
                count["ties"] += 1
            elif (y - x) * sign > 0:
                count["hits"] += 1

    fixed = read(FIXED)
    abba = defaultdict(list)
    predictions = {}
    for r in fixed["rows"]:
        j = r["job"]
        w = j["args"]
        shape = tuple(w[k] for k in "mnk")
        key = shape, w["cache"], j["stage"]
        if r["manifest"]["stages"] != key[2]:
            raise ValueError("wrong fixed kernel")
        abba[key].extend(r["samples_us"])
        if key not in predictions:
            request = {
                "kind": "gemm",
                "boundary": "fixed",
                "workload": dict(zip("mnk", shape), cache=key[1], stages=key[2]),
            }
            predictions[key] = sim().latency(request) * 1e6
    for shape in sorted({s for s, _, _ in abba}):
        for cache in ("hot", "cold"):
            a, b = [(shape, cache, stage) for stage in (2, 3)]
            score("BF16 2→3 stage " + cache, abba[a], abba[b], predictions[a], predictions[b])
        for stage in (2, 3):
            a, b = [(shape, cache, stage) for cache in ("hot", "cold")]
            score(f"BF16 hot→cold {stage} stage", abba[a], abba[b], predictions[a], predictions[b])
    panel = read(ROTATION)
    p, rates = inputs("gemm/nvfp4")
    for r in panel["rows"]:
        if set(r["clocks"]) != {"1965"}:
            raise ValueError("unstable rotation")
        times = [low.elapsed(low.schedule(p, r["shape"], rates[0], weights=n)[1]) for n in (1, 6)]
        score(
            "NVFP4 一份→六份权重" + (" 复核" if tuple(r["shape"]) in held else " 首批"),
            r["samples1"],
            r["samples6"],
            *times,
        )
    rows = [
        "| 干预 | 配对 | 可分辨 | 预测持平 | 判对 | 方向准确率 | 变化量绝对误差中位数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, c in result.items():
        acc = f"{100 * c['hits'] / c['resolved']:.2f}%" if c["resolved"] else "—"
        mag = f"{median(errors[k]):.3f} µs" if errors[k] else "—"
        rows.append(f"| {k} | {c['all']} | {c['resolved']} | {c['ties']} | {c['hits']} | {acc} | {mag} |")
    return "\n".join(rows), len(panel["excluded"])


def signature(row):
    first, *rest = row["nodes"]
    return (
        first["name"],
        first["block"],
        first["registers"],
        first["shared"],
        rest[0]["name"] if len(rest) == 1 else None,
        first["grid"],
    )


def panels():
    groups = defaultdict(list)
    raw = read(KERNELS)
    index = {(m, n, k): (*raw["templates"][i], grid) for m, n, k, i, grid in raw["rows"]}
    checks = []
    for label, path in [("首批", FRESH), ("留出", HOLDOUT)]:
        for dt, rows in read(path).items():
            backend = exact = known = unknown = 0
            for r in rows:
                shape = tuple(r["shape"])
                if set(r["clocks"]) != {"1965"} or not r["same_launch"]:
                    raise ValueError("unstable launch")
                pair = (sim().gemm(*shape, dtype=dt) * 1e6, r["us"])
                groups[label + " " + dt].append(pair)
                if dt == "bf16":
                    backend += r["backend"] == "default_unquantized_gemm"
                    if shape in index:
                        known += 1
                        exact += signature(r) == index[shape]
                    else:
                        groups["留出 bf16 无精确记录"].append(pair)
                        ctx = sim()._runtime.bf16
                        pick, _ = ctx.resolve(dict(zip("mnk", shape)))
                        name, _, _, _, reducer = ctx.bank.templates[pick[0]]
                        node = r["nodes"][0]
                        _, g = ctx.cost(dict(zip("mnk", shape)), pick)
                        unknown += (
                            name == node["name"]
                            and g["ctas"] == prod(node["grid"])
                            and reducer == signature(r)[4]
                        )
                else:
                    f = low.family(dt, *shape)
                    wrapper = {
                        "fp8": "CutlassFP8ScaledMMLinearKernel",
                        "nvfp4": "FlashInferCuteDslNvFp4LinearKernel",
                        "fp8_block": "DeepGemmFp8BlockScaledMMKernel"
                        if f == "deep"
                        else "CutlassFp8BlockScaledMMKernel",
                    }[dt]
                    backend += wrapper == r["backend"]
                    if dt == "fp8_block":
                        groups[f"{label} {dt} {f}"].append(pair)
            checks.append(
                f"| {label} {dt} | {backend}/{len(rows)} | "
                + (
                    f"{exact}/{known} | {unknown}/{len(rows) - known}"
                    if dt == "bf16" and known < len(rows)
                    else f"{exact}/{known} | —"
                    if dt == "bf16"
                    else "— | —"
                )
                + " |"
            )
    return table(groups), "\n".join(checks)


def report(workers):
    local = read(LOCAL)
    pairs = read(PAIRED)
    if sha(SHAPES) != local["shapes"] or local["shapes"] != pairs["shapes"]:
        raise ValueError("shape mismatch")
    shapes = read(SHAPES)
    if len(shapes) != len(set(map(tuple, shapes))) or len(shapes) != 35742:
        raise ValueError("invalid shape inventory")
    groups = defaultdict(list)
    transfer = defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(replay, shapes, chunksize=32)
        for i, ((m, n, k), (times, target)) in enumerate(zip(shapes, results, strict=True)):
            for dt, time in zip(TYPES, times, strict=True):
                pair = time, local["us"][dt][i]
                groups[dt].append(pair)
                groups[dt + (" M≤128" if m <= 128 else " M>128")].append(pair)
            a, b = (r[i] for r in pairs["us"])
            transfer["B200 auto"].append((times[0], a))
            for key, t in zip(("148 固定", "148 重选", "160 固定", "160 重选"), target, strict=True):
                transfer[key].append((t, b))
                transfer[key + " 耗时比"].append((t / times[0], b / a))
    controls, excluded = interventions()
    fresh, checks = panels()
    return f"""# GEMM 单算子验收

运行 `python -m harness.validate.gemm`。输入为本地单卡 TN Linear，包含精度所需的量化、打包、补齐和输出处理。使用六权重 CUDA Graph。所有表格统计逐形状绝对百分比误差，目标为 P50 < 15%、P90 < 30%。耗时仅用于验收。

## B200 本地 vLLM 0.32

从 ops_simu 的四精度交集取 35,742 个唯一 M/N/K，每形状权重相同。计时来自本地已有测量，历史频率未核验。BF16 使用独立采集的 F.linear 调度信息，覆盖率与未知形状泛化能力需分开看。

{table(groups)}

## B200 新采集

通过 RowParallelLinear 调用本地 vLLM，每形状取五次测量中位数，要求 NVML 窗口内采样均为 1965 MHz。首批用于开发检查。留出批次未参与调度扫描，部分形状与原始清单重合。两批都没有参与服务参数拟合。

{fresh}

| 分组 | 后端匹配 | 有记录的 BF16 签名与网格匹配 | 未记录的 BF16 符号、CTA 总数与归约匹配 |
|---|---:|---:|---:|
{checks}

后端命中只核对入口或包装类。BF16 有记录组核对主核名称、block、寄存器、共享内存、grid 和归约名称。未知组使用候选成本推断，仅用于估计耗时。低精度尚未验证所有内部模板。

## 固定执行路径的干预

BF16 使用本地保留的 128×64×64 直接调度 ABBA 数据，历史频率未核验。NVFP4 在两边都重放含六次调用的 CUDA Graph，按一、六、六、一顺序改变权重份数，核对实际 launch 相同。首批 80 对用来排查等待时间被完全隐藏的问题，补入第一次 TMA 未命中的就绪差后，另采集 48 对复核。两批共排除 {excluded} 对频率不稳定的测量。两组均以中位数差大于基准的 5% 且大于两组 MAD 之和的三倍为可分辨。可分辨时预测持平按未命中计。样本不足或方向准确率低于 85% 时，不据此推荐调度改动。

{controls}

## BF16 跨芯片诊断

ops_simu 的 vLLM 0.24 配对数据。对 B300 分别假定 148、160 个 SM，固定 B200 调度和按目标资源重选两种情景均不读取目标用时。耗时比用 B300 / B200，对应分母为 B200 auto。缺少目标库调度与同协议实测，绝对误差和耗时比均只供诊断。其他精度见[归档迁移](transfer.md)。DV100P、DV105 只有规格情景。

{table(transfer)}
"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=6)
    Path("reports/gemm.md").write_text(report(cli.parse_args().workers), encoding="utf-8")
