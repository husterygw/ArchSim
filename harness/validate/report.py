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

在同一个 rank 的一次调用中切换 FlashInfer PDL，MX 24 对，其余每组 32 对。重叠占比为 1 − kernel 时间区间并集长度 / kernel 时长总和。开关也会改变 kernel 签名，这组观测只能说明有交叠，无法单独证明重叠系数。

| 精度 | PDL 开启中位数 | PDL 关闭中位数 |
|---|---:|---:|
"""
    for dt in ("fp8", "fp8_block", "nvfp4", "mxfp4_mxfp8"):
        expected = 24 if dt == "mxfp4_mxfp8" else 32
        with gzip.open(Path("data/raw/b200/moe") / f"pdl_{dt}.jsonl.gz") as f:
            rows = list(map(json.loads, f))
        if len({r["case"]["id"] for r in rows}) != expected or len(rows) != expected:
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

{summary["n"]} 个输入覆盖 {summary["recipes"]} 条执行配方。{summary["fields"]} 个校准字段经共享绑定后对应 {summary["slots"]} 个存储值。本组输入读取了其中 {summary["read"]} 个。逐项扰动时，有 {summary["stage_sensitive"]} 个值至少影响一例的阶段耗时，{summary["end_sensitive"]} 个值至少影响一例的总耗时。有限输入下未触发响应的值仍可能被其它合法形状使用。

API 列是诊断接口报告的参数数目，各配方的统计口径可能不同。读取列按单次调度实际访问的校准值去重。窗口引擎采用参考执行器的服务记录，阶段图在参数扰动前回放一次，计入批量复制的表项，排除加载配置和调度搜索。它描述求解时使用的配置范围，不等于每次从磁盘读取的数量。

逐项增加非零校准值 0.01%，阶段列统计改变任一阶段服务的值，总耗时列统计改变最终延迟的值。共享服务按存储位置去重。各列依次给出最小值、中位数、最大值。没有触发的路径不能据此裁剪。

| 分组 | 输入数 | API | 读取 | 阶段 | 总耗时 |
|---|---:|---:|---:|---:|---:|
"""
    from .ledger import group

    groups = defaultdict(list)
    precision = defaultdict(list)
    for row in report["cases"].values():
        c = row["counts"]
        counts = row["api_count"], c["read_slots"], c["stage_slots"], c["end_slots"]
        name = group(row)
        groups[name].append(counts)
        if name.startswith("worker/"):
            w = row["request"]["workload"]
            kv = w.get("kv_dtype", "bf16")
            projection = w.get("projection_dtype", "bf16") if row["boundary"] == "module" else "—"
            precision[name, kv, projection].append(counts)

    def values(rows):
        return " | ".join(f"{min(x)} / {median(x):g} / {max(x)}" for x in zip(*rows, strict=True))

    for name, rows in sorted(groups.items()):
        text += f"| {name} | {len(rows)} | {values(rows)} |\n"
    text += """
## Attention Worker 精度明细

下表细分上表的 Worker 输入，不重复计入总量。投影列仅用于整层计时。

| 分组 | KV | 投影 | 输入数 | API | 读取 | 阶段 | 总耗时 |
|---|---|---|---:|---:|---:|---:|---:|
"""
    for (name, kv, proj), rows in sorted(precision.items()):
        text += f"| {name} | {kv} | {proj} | {len(rows)} | {values(rows)} |\n"
    return text + "\n[逐例明细](cases.csv) · [参数来源和迁移规则](parameters.csv)\n" + pdl()
