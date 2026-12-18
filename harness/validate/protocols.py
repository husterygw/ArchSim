"""Paired archive validation. No historical device timings enter the model."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

from arch_sim.core.codec import digest
from arch_sim.operators.attention.recipes.sm100.worker import lower
from arch_sim.registry import problem

from .accuracy import inputs, read, stats
from .paired_sources import CURRENT, EVIDENCE, OLD, PAIR, mla_key


def replay():
    data = read(EVIDENCE)
    if data["panels"] != {p.name: sha256(p.read_bytes()).hexdigest() for p in PAIR.glob("*.json.gz")}:
        raise ValueError("paired inputs differ from the protocol audit")
    old = data["mla"].copy()
    groups = defaultdict(list)
    for label, profile, q, a, b in read(PAIR / "workers.json.gz"):
        if label != "mla":
            continue
        w = q["workload"]
        historical, backend = old.pop(digest(mla_key(w)))
        p, devices, _ = inputs(profile)
        programs = [lower(problem(q), p, d) for d in devices]
        if any(g.info["backend"] != backend for g in programs):
            raise ValueError("MLA backend mismatch")
        x, y, z = [g.us for g in programs]
        for key in ("all", w["phase"], w["phase"] + "." + w["projection_dtype"]):
            groups[key].append((a, historical, b, x, y, z))
    if old or len(groups["all"]) != 837:
        raise ValueError("incomplete historical MLA replay")
    return groups, data["controls"]


def metrics(rows, target, historical):
    series = [[], [], []]
    for a, old, b, x, y, z in rows:
        base = old if historical else a
        t = {148: y, 160: z}[target]
        for group, point in zip(series, ((x, base), (t, b), (t / x, b / base)), strict=True):
            group.append(point)
    return [stats(group) for group in series]


def report():
    groups, controls = replay()
    rows = groups["all"]
    ratio = median(b / a for a, _, b, *_ in rows)
    past = median(b / old for _, old, b, *_ in rows)
    text = f"""# MLA 跨芯片配对与采集协议

同一组 {len(rows)} 个形状，固定模拟器、B300 归档、精度、后端和计时单位。只更换 B200 的实测参照。原配对中 {sum(b > a for a, _, b, *_ in rows)} 组 B300 耗时更长，逐对 B300/B200 中位数为 {ratio:.4f}。改用同期历史表后为 {past:.4f}。

AIConfigurator 的 `c56db49f` 更新了 B200 的两张 MLA 表，元数据记录 RMSNorm 使用 vllm_c 单 kernel 代理。B300 两张表与 `d5bad971` 逐字节相同。历史采集器推断使用 native 链，缺少当时的 kernel trace。同期归档只能用于诊断，无法量化 RMSNorm 单项的因果贡献。

vLLM 0.24.0 归档为 TP1、128 个本地头、64 token 页、独立模块 CUDA Graph 平均耗时。回放采用 ArchSim 已验证的 32 token 页 worker 配方，输入投影之前的量化在计时窗外。本地 vLLM 0.32.0 的[验证](accuracy.md)单列。不能用旧归档的耗时比误差证明生产路径的绝对精度。

## 分组结果

每格为绝对百分比误差 P50 / P90。耗时比按每对样本的 (预测 B300 / 预测 B200) 除以 (实测 B300 / 实测 B200) 计算相对偏差。两种 SM 数是独立情景。

| 配对 | 组别 | 数量 | SM | B200 | B300 | 耗时比 |
|---|---|---:|---:|---:|---:|---:|"""
    for historical in (False, True):
        for name, items in sorted(groups.items()):
            for sm in (148, 160):
                values = " | ".join(f"{a:.2f}% / {b:.2f}%" for a, b in metrics(items, sm, historical))
                text += (
                    f"\n| {'同期' if historical else '原表'} | {name} | {len(items)} | {sm} | {values} |"
                )
    text += """

## 其他配对核验

按两卡的形状、精度和归档计时定位记录，检查 kernel_source 与对应的路由分布、头配置或模型字段是否有唯一的共同取值。表中为可同时复核的对数。该检查无法确认图重放、缓存状态、时钟或内部 kernel 序列一致。

| 分支 | 总对数 | 历史版本 | 后续版本 |
|---|---:|---:|---:|"""
    for key, c in sorted(controls.items()):
        text += f"\n| {key} | {c['pairs']} | {c[OLD]} | {c[CURRENT]} |"
    text += f"""

GEMM、MoE 与 V4 的选中样本可在两个版本核对。GDN 的 21 对仅与历史表匹配，保持历史诊断标记。两次归档均无证据支持对当前 worker 作全局时延修正。

[核验输入](../{EVIDENCE})保存历史 B200 时延、后端、两版 Parquet 的 SHA-256 和现有配对文件摘要，复用原表的形状和 B300 时延。历史提交为 `{OLD}`，后续提交为 `{CURRENT}`。运行 `python -m harness.validate.protocols` 可用 CPU 重放。仅重新提取归档时需要 PyArrow 和含两个提交的 AIConfigurator 仓库，命令为 `python -m harness.validate.paired_sources ../aiconfigurator`。
"""
    Path("reports/protocols.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    report()
