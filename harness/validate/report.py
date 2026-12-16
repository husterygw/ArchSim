"""Summarize calibrated values across public recipes and local rank PDL observations."""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def overlap_fraction(nodes):
    duration = sum(x["duration_us"] for x in nodes)
    end = busy = 0
    for x in nodes:
        a = x["start_us"]
        b = a + x["duration_us"]
        busy += max(0, b - max(end, a))
        end = max(b, end)
    return (duration - busy) / duration


def pdl():
    text = """
## 单个 MoE 内的重叠

在同一个 rank 的一次调用中切换 FlashInfer PDL，每组 32 对。重叠占比为 1 − kernel 时间区间并集长度 / kernel 时长总和。开关也会改变 kernel 签名，这组观测只能说明有交叠，无法单独证明重叠系数。MX 没有配对观测。

| 精度 | PDL 开启中位数 | PDL 关闭中位数 |
|---|---:|---:|
"""
    for dt in ("fp8", "fp8_block", "nvfp4"):
        with gzip.open(Path("data/raw/b200/moe") / f"pdl_{dt}.jsonl.gz") as f:
            rows = list(map(json.loads, f))
        if len({r["case"]["id"] for r in rows}) != 32 or len(rows) != 32:
            raise ValueError("incomplete PDL pairs")
        times = {True: [], False: []}
        for r in rows:
            if [v["enable_pdl"] for v in r["samples"]] != [True, False]:
                raise ValueError("missing PDL control")
            for s in r["samples"]:
                if not s["comparable_output"] or len(s["samples_us"]) != 18:
                    raise ValueError("invalid paired sample")
                times[s["enable_pdl"]].append(overlap_fraction(s["trace"]))
        text += f"| {dt} | {median(times[True]):.2%} | {median(times[False]):.2%} |\n"
    return text


def parameters(report):
    summary = report["summary"]
    text = f"""# 单算子参数与敏感性

{summary["n"]} 个输入覆盖 {summary["recipes"]} 条执行配方。{summary["fields"]} 个校准字段经共享绑定后对应 {summary["slots"]} 个存储值。逐项扰动时，有 {summary["stage_sensitive"]} 个值至少影响一例的阶段耗时，{summary["end_sensitive"]} 个值至少影响一例的总耗时。有限输入下未触发响应的值仍可能被其它合法形状使用。

API 列统计单次预测返回的参数数目。阶段和总耗时列按去重后有响应的存储值统计。三列均给出最小值、中位数、最大值。范围限于本次 CPU 输入，不能用三个数相加估算单次仿真开销。

| 分组 | 输入数 | API | 阶段 | 总耗时 |
|---|---:|---:|---:|---:|
"""
    from .ledger import group

    groups = defaultdict(list)
    for row in report["cases"].values():
        groups[group(row)].append(
            [row["api_count"], row["counts"]["stage_slots"], row["counts"]["end_slots"]]
        )
    for name, rows in sorted(groups.items()):
        values = " | ".join(f"{min(x)} / {median(x):g} / {max(x)}" for x in zip(*rows))
        text += f"| {name} | {len(rows)} | {values} |\n"
    return text + "\n[逐例明细](cases.csv) · [参数来源和迁移规则](parameters.csv)\n" + pdl()
