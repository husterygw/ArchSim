"""CPU replay of frozen CUDA Graph samples. No fitting and no GPU imports."""

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from numpy import percentile

from arch_sim import ArchSim, predict, predict_target
from arch_sim.hardware.calibration import SERVICES
from harness.calibrate.sm100.vector import holdout
from microbench.recipes.vector import PANELS

PROFILE = SERVICES.parent / "common/vector.json"
DATA = Path("data/raw/b200/vector/validation.json.gz")
DEVICES = ("b200", "b300_148", "b300_160", "dv100p", "dv105")


def problem(op, w):
    kind = "normalization" if "norm" in op else "embedding" if op == "embedding" else "elementwise"
    return {"kind": kind, "workload": dict(op=op, **w)}


def label(op, w):
    if op == "qk_norm_rope":
        return op + (" + gate" if w["copy_gate"] else "")
    return op + (" / " + w["backend"] if "backend" in w else "")


def compare():
    raw = json.loads(gzip.decompress(DATA.read_bytes()))
    sim = ArchSim(cache_size=0)
    errors = defaultdict(list)
    examples = {}
    for part, op, w, times in raw["measurements"]:
        key = label(op, w)
        q = problem(op, w)
        ref = predict(q, profile=PROFILE)
        fast = predict(q, profile=PROFILE, solver="exact_fast")
        pred = sim.latency(q) * 1e6
        if any(
            r["status"] != "estimated" or not math.isclose(r["latency_us"], pred, rel_tol=1e-12)
            for r in (ref, fast)
        ):
            raise AssertionError((q, ref.get("reason"), fast.get("reason")))
        if ref["traffic"] != fast["traffic"] or ref["work"] != fast["work"]:
            raise AssertionError(q)
        us = median(times)
        errors[part, key].append(
            (100 * abs(pred / us - 1), abs(pred - us), ref["parameter_count"], w["rows"])
        )
        if w["rows"] == 4096 and (
            key not in examples or w.get("width", 0) > examples[key]["workload"].get("width", 0)
        ):
            examples[key] = q
    if {p for p, _ in errors} != PANELS.keys():
        raise ValueError("unexpected verification panels")
    for (part, key), entries in errors.items():
        if {e[-1] for e in entries} != set(PANELS[part]):
            raise ValueError(f"unexpected row coverage in {part}/{key}")
    for part in PANELS:
        if {key for split, key in errors if split == part} != set(examples) or len(examples) != 20:
            raise ValueError(f"Incomplete route coverage in {part}")
    return raw["meta"], errors, examples


def benchmark(q):
    t = perf_counter_ns()
    sim = ArchSim()
    init = perf_counter_ns() - t
    first = sim.latency(q)
    cold = perf_counter_ns() - t - init

    def batch(instance):
        trials = []
        for _ in range(7):
            start = perf_counter_ns()
            for _ in range(500):
                result = instance.latency(q)
            trials.append((perf_counter_ns() - start) / 500)
            assert result == first
        return median(trials)

    return (init / 1e6, cold / 1e3, batch(ArchSim(cache_size=0)) / 1e3, batch(sim) / 1e3)


def report():
    meta, errors, examples = compare()
    lines = [
        "# BF16 通用算子验证",
        "",
        f"{meta['gpu']}，PyTorch {meta['torch']}，vLLM {meta['vllm']}。每个 Shape 在预热的 CUDA Graph 中计时，使用五组样本的中位数。所有样本均对比参考求解、快速求解与常驻秒级接口。",
        "",
        "主集、补充集及首轮留出集用于评估精简方案。新增验证集使用另外 11 种行数，未用于选择参数。每条执行路径按绝对百分比误差 P50 ≤ 15%、P90 ≤ 30% 单独判定。绝对误差单位为 µs。不同后端分开计数。",
        "",
    ]

    def pair(values):
        a, b = percentile(values, [50, 90])
        return f"{a:.2f} / {b:.2f}"

    probes = [100 * abs(pred / us - 1) for _, _, us, pred in holdout()]
    lines += [f"公共探针留出 {len(probes)} 点，P50 / P90 为 {pair(probes)} %。", ""]
    failed = []
    if any(percentile(probes, [50, 90]) > [10, 20]):
        failed.append("primitives")
    for part, title in (
        ("audit", "新增验证集"),
        ("blind", "首轮留出集"),
        ("main", "主集"),
        ("holdout", "补充集"),
    ):
        group = {k: a for (p, k), a in errors.items() if part == p}
        if not group:
            raise ValueError("missing " + part)
        total = [x for a in group.values() for x in a]
        lines += [
            f"## {title}",
            "",
            f"共 {len(total)} 次对照，整体 P50 / P90 为 {pair([v[0] for v in total])} %。",
            "",
            "| 路径 | 样本 | P50 / P90 (%) | 绝对误差 P50 / P90 | ≤32 行绝对误差 P90 | 校准项 | 结果 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for key, a in sorted(group.items()):
            perc, delta, count, rows = zip(*a)
            passed = all(percentile(perc, [50, 90]) <= [15, 30])
            if not passed:
                failed.append((part, key))
            small = percentile([d for d, n in zip(delta, rows) if n <= 32], 90)
            span = str(min(count)) if min(count) == max(count) else f"{min(count)}–{max(count)}"
            lines.append(
                f"| {key} | {len(a)} | {pair(perc)} | {pair(delta)} | {small:.2f} | {span} | {'通过' if passed else '诊断'} |"
            )
        lines.append("")
    lines += [
        "## 迁移示例",
        "",
        "使用主集各路径 4096 行样例，按最大宽度或首组头数选取。单位为 µs，非 B200 列均为情景预测，尚无实测精度结论。",
        "",
        "| 路径 | 本地宽度或 Q/KV 头数 | " + " | ".join(DEVICES) + " |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    sims = {d: ArchSim(d, scenario=True) for d in DEVICES}
    for key, q in sorted(examples.items()):
        w = q["workload"]
        shape = w["width"] if "width" in w else f"{w['q_heads']}/{w['kv_heads']} × {w['head_dim']}"
        values = []
        for d, sim in sims.items():
            t = sim.latency(q) * 1e6
            r = predict_target(q, target=d, scenario=True, source_profile=PROFILE, sensitivity=True)
            if r["status"] != "estimated" or not math.isclose(t, r["latency_us"], rel_tol=1e-12):
                raise AssertionError((d, q))
            if not all(x["speedup"] >= 1 - 1e-12 for x in r["counterfactuals"].values()):
                raise AssertionError((d, q, "nonmonotonic resource sensitivity"))
            values.append(f"{t:.3f}")
        lines.append(f"| {key} | {shape} | " + " | ".join(values) + " |")
    lines += [
        "",
        "## CPU 调用开销",
        "",
        "同一进程已导入依赖。构造实例与首次预测分别计时。常驻路径每组 500 次，报告 7 组的单次均值中位数。未命中测量关闭结果缓存。",
        "",
        "| 路径 | 实例初始化 ms | 首次 µs | 未缓存 µs | 命中 µs |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in ("add_rmsnorm", "qk_norm_rope + gate", "silu_mul / inductor", "embedding"):
        lines.append(f"| {key} | " + " | ".join(f"{x:.2f}" for x in benchmark(examples[key])) + " |")
    return "\n".join(lines) + "\n", failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/vector/report.md"))
    args = parser.parse_args()
    text, failed = report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(args.out, "failed", failed)
    if failed:
        raise SystemExit(1)
