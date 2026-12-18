"""Replay complete vLLM prefill traces. No trace timing enters calibration."""

import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.attention.recipes.sm100.worker import Program, lower
from arch_sim.operators.gemm.recipes.sm100.projection import projection

from .accuracy import read, stats, table
from .attention_resources import mla_query
from .routes import path

ROOT = Path("data/raw/b200/validation")
ROLES = ("input_proj", "q_proj", "current_kv_proj", "output_proj")


def match_kernel(kernel, stage):
    if stage["dtype"] == "fp8_block":
        if "deep_gemm::sm100_fp8_fp4" not in kernel:
            return False
        fields = list(map(int, re.findall(r"(\d+)u,", kernel)))
        if len(fields) != 19 or fields[4:6] != stage["mnk"][1:]:
            return False
        tm, tn = fields[6:8]
        cluster = fields[17]
        swap = kernel.split("148u, ")[-1].startswith("true")
        tile = [tm, tn * cluster] if swap else [tm * cluster, tn]
        return (tile, cluster, swap) == (stage["cluster_tile"], stage["cluster"], stage["swap_ab"])
    return "Sm100BlockScaledPersistentDenseGemmKernel" in kernel and f"ThrID{stage['cluster']}_" in kernel


def observed(row, program):
    # Preserve additivity by attributing the union in start order on the
    # median-busy repetition. Per-kernel medians need not sum to that value.
    labels = [
        "input_proj",
        "dual_norm",
        "dual_norm",
        "q_proj_quant",
        "q_proj",
        "rope",
        "kv_update",
        "current_kv_proj_quant",
        "current_kv_proj",
        "current_concat",
        "core",
        "prefill_output_copy",
        "output_proj_quant",
        "output_proj",
    ]
    if row["case"]["compute"] == "fp8":
        labels[7:7] = ["qkv_convert"]
        labels[11:11] = ["qkv_convert"] * 2
    if row["backend"] != program.info["backend"] or row["clock_mhz"] != 1965 or len(row["busy"]) != 3:
        raise ValueError("Unexpected worker protocol")
    kernels = row["kernels"]
    for label, kernel in zip(labels, kernels, strict=True):
        if label.endswith("_quant"):
            token = "packed_register" if row["case"]["gemm"] == "fp8_block" else "cvt_fp16_to_fp4"
            if token not in kernel:
                raise ValueError("Quantizer mismatch")
    measured = defaultdict(float)
    for busy, events in zip(row["busy"], row["times"], strict=True):
        end = 0
        parts = defaultdict(float)
        for label, (start, duration) in zip(labels, events, strict=True):
            stop = start + duration
            parts[label] += max(0, stop - max(end, start))
            end = max(end, stop)
        if abs(busy - sum(parts.values())) > 0.02:
            raise ValueError("Broken worker trace")
        if busy == median(row["busy"]):
            measured = parts
    return measured, dict(zip(labels, kernels, strict=True))


def replay():
    profile = inspect(path("attention/production"))
    source = source_spec()
    checks = Counter()
    pairs = defaultdict(list)
    errors = defaultdict(list)
    previous = read(ROOT / "frequency.json.gz")["context"]
    prior = {(r["uuid"], tuple(sorted(r["case"].items()))): r["busy_us"] for r in previous}
    seen = set()
    for cohort, size in (("mla_attribution", 96), ("mla_holdout", 72)):
        rows = read(ROOT / (cohort + ".json.gz"))
        if len(rows) != size:
            raise ValueError("Incomplete panel")
        for row in rows:
            c = row["case"]
            key = tuple(sorted(c.items()))
            if c["q"] in (768, 3072) or key in seen:
                raise ValueError("Overlapping shapes")
            seen.add(key)
            if cohort == "mla_attribution" and prior.pop((row["uuid"], key)) != row["busy"]:
                raise ValueError("Changed reference measurement")
            prog = lower(mla_query(c), profile, source)
            actual, kernels = observed(row, prog)
            pred = defaultdict(float)
            for stage in prog.stages:
                name = stage["kind"]
                if name in ROLES:
                    checks[c["gemm"], match_kernel(kernels[name], stage)] += 1
                pred[name.removesuffix("_drain")] += stage["us"]
            if actual.keys() != pred.keys():
                raise ValueError("Unmatched stages")
            group = cohort + "." + c["gemm"]
            busy = median(row["busy"])
            pairs[group].append((prog.us, busy))
            for role in actual:
                errors[group, role].append(100 * (actual[role] - pred[role]) / busy)
    if prior or checks != Counter({("fp8_block", True): 336, ("nvfp4", True): 336}):
        raise ValueError(f"Incomplete reference or projection dispatch mismatch: {checks}")
    return pairs, checks, errors


def quantizer_controls():
    profile = inspect(path("attention/production"))
    probes = read(ROOT.parent / "gemm/projection/worker.json.gz")
    pairs = defaultdict(list)
    for dtype, rows in probes.items():
        for row in rows:
            m, n, k = row["mnk"]
            if m in (768, 3072) and k in (7168, 16384):
                continue
            plan = Program(profile, source_spec(), "prefill")
            projection(plan, "projection", m, n, k, dtype)
            stage = plan.stages[0]
            actual = median(row["quant"]["samples_us"])
            memory = max(stage["lanes"][tier] for tier in ("l2", "hbm"))
            pairs[dtype + ".memory"].append((stage["setup"] + memory, actual))
            pairs[dtype + ".packed"].append((stage["us"], actual))
    return pairs


def report():
    pairs, checks, errors = replay()
    rows = ["| 组别 | 投影 | 量化 | 主核 | 其他 |", "|---|---:|---:|---:|---:|"]
    for group in sorted(pairs):
        parts = Counter()
        for (label, role), xs in errors.items():
            if label == group:
                name = (
                    "projection"
                    if role in ROLES
                    else "quant"
                    if role.endswith("_quant")
                    else "core"
                    if role == "core"
                    else "other"
                )
                parts[name] += mean(xs)
        rows.append(
            f"| {group} | "
            + " | ".join(f"{parts[k]:+.2f}" for k in ("projection", "quant", "core", "other"))
            + " |"
        )
    text = f"""# MLA 低精度 prefill 整层验证

本地 B200、vLLM 0.32.0，单层 DeepSeek V3 worker，TP1、B=1，KV 页长 32，最大长度 8192。两组均覆盖 BF16 KV 与 BF16 计算、FP8 KV 与 BF16 计算、FP8 KV 与 FP8 计算。每个形状重复三次，取首个输入投影至输出投影之间 GPU 忙碌区间并集的中位数。编译模式为 FULL_AND_PIECEWISE，这些 prefill 步骤未观测到 CUDA Graph 重放。测量窗口 SM 采样均为 1965 MHz。

[原始主表](accuracy.md)按历史样本单列。mla_attribution 使用频率审计的同一组 96 个样本，逐条核对 UUID、输入与计时。mla_holdout 覆盖 72 个新增形状。两组均不参与校准。P50、P90 是绝对百分比误差。

{table(pairs)}

## 执行路径

每次调用含四个投影和三个动态量化 kernel。输入投影的量化在计时边界之前。FP8 Block 的 DeepGEMM tile、转置和 CTA 协作方式匹配 {checks["fp8_block", True]}/336。NVFP4 的 FlashInfer CUTLASS 单或双 CTA 标识匹配 {checks["nvfp4", True]}/336。NVFP4 worker 符号无法证明完整 tile，与独立探针的启动网格另行核对。

## 独立量化探针

每种精度从 76 个形状中剔除用于计算速率的 4 个形状。memory 仅含启动、L2 与 HBM，packed 加入该精度的融合量化执行速率。下表仅衡量单个量化 kernel。

{table(quantizer_controls())}

## 剩余误差

各列为（实测阶段耗时 − 预测阶段耗时）占实测整层耗时的平均百分比，正数表示低估。对中位数所在的一次调用按时间顺序分摊重叠区间。投影含末波写出，量化仅含投影输入量化，其他含归一化、RoPE、KV 写入、拼接、QKV 转换与复制。

{chr(10).join(rows)}
"""
    Path("reports/mla_prefill.md").write_text(text, encoding="utf-8")
    if any(a >= 15 or b >= 30 for a, b in map(stats, pairs.values())):
        raise ValueError("MLA prefill gate failed")


if __name__ == "__main__":
    report()
