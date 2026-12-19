"""Reproduce shape-to-latency results, dispatch and paired direction tests on CPU."""

import itertools
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import median

from arch_sim import ArchSim
from arch_sim.core.plan import ProblemSpec
from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.attention.recipes.sm100.worker import lower
from microbench.recipes.attention.series_evidence import HOLDOUT, LOCAL, ROOT, read

from .accuracy import stats
from .routes import ATT, path


def busy(sample):
    end = total = 0
    for *_, start, us in sample:
        if us <= 0 or start < 0:
            raise ValueError("invalid kernel interval")
        stop = start + us
        total += max(0, stop - max(end, start))
        end = max(end, stop)
    return total


def request(x):
    h, v, d = x["heads"]
    dec = x["phase"] == "decode"
    q = 1 if dec else x["n"]
    past = x["n"] if dec else 0
    w = {
        "family": x["family"],
        "phase": x["phase"],
        "execution": "vllm_worker",
        "q_heads": h,
        "kv_heads": v,
        "head_dim": d,
        "kv_dtype": x["kv"],
        "projection_dtype": x["proj"],
    }
    boundary = "core" if x["family"] == "dense" else "module"
    return ProblemSpec("attention", w, boundary), (x["b"], q, past)


def branch(x):
    h, v, d = x["heads"]
    family = x["family"].upper()
    if family == "DENSE":
        family = "MHA" if h == v else "MQA" if v == 1 else "GQA"
    return f"{family} H{h}/{v} D{d} · {x['kv']} · {x['proj']} · {x['phase']}"


def pair_stats(values):
    changes = hits = 0
    for a, b in itertools.pairwise(values):
        _, x, y = a
        _, u, v = b
        if abs(v / y - 1) >= 0.1:
            changes += 1
            hits += (u - x) * (v - y) > 0
    return hits, changes


def measure(doc, heldout, seen):
    sim = ArchSim(cache_size=0)
    profile = inspect(path(ATT))
    source = source_spec()
    results = defaultdict(list)
    tests = defaultdict(list)
    counts = Counter()
    for x in doc["rows"]:
        if x["heldout"] != heldout or x["vllm"] != "0.32.0" or x["device"] != "NVIDIA B200":
            raise ValueError("unexpected validation source")
        if len(x["samples"]) != 3 or any(not s for s in x["samples"]):
            raise ValueError("incomplete repetitions")
        if any(not 0 <= n[0] < len(doc["kernels"]) for s in x["samples"] for n in s):
            raise ValueError("missing kernel name")
        counts["all"] += 1
        if set(x["clocks"]) != {"1965"} or x["clocks"]["1965"] <= 0:
            counts["excluded"] += 1
            continue
        q, shape = request(x)
        b, t, p = shape
        tag = branch(x)
        key = tag, b, t, p
        if key in seen:
            raise ValueError(("duplicate geometry", key))
        seen.add(key)
        g = lower(q, profile, source, uniform=shape)
        latency = sim.attention(**q.workload, boundary=q.boundary, batch_size=b, q_len=t, past_len=p) * 1e6
        if not isclose(latency, g.us, rel_tol=1e-10):
            raise ValueError("resident and stage costs differ")
        hit = g.info["backend"] == x["backend"]
        actual = median(busy(s) for s in x["samples"])
        graph = bool(x["graphs"])
        if not graph and x["phase"] == "decode":
            raise ValueError("uncaptured decode")
        results[graph, tag].append((latency, actual, hit))
        tests[graph, tag, b].append((x["n"], latency, actual))
    groups = defaultdict(list)
    rows = []
    for (graph, tag), cases in sorted(results.items(), key=lambda r: (not r[0][0], r[0][1])):
        for family in (tag.split()[0], "合计"):
            groups[graph, family].extend((x, y) for x, y, _ in cases)
        a, b = stats([(x, y) for x, y, _ in cases])
        rate = 100 * sum(hit for _, _, hit in cases) / len(cases)
        pairs = [
            pair_stats(sorted(v)) for (mode, key, _), v in tests.items() if (mode, key) == (graph, tag)
        ]
        hit, total = map(sum, zip(*pairs, strict=True))
        if graph:
            counts["correct"] += hit
            counts["pairs"] += total
            counts["matched"] += sum(hit for _, _, hit in cases)
        direction = f"{hit}/{total}" if total else "—"
        label = "通过" if a < 15 and b < 30 and rate >= 95 else "未达标"
        if not graph or len(cases) < 24:
            label = "诊断"
        if graph:
            counts["branches"] += 1
            counts["passed"] += label == "通过"
        rows.append(
            f"| {'图内' if graph else '未捕获'} | {tag} | {len(cases)} | {a:.2f}% | {b:.2f}% | {rate:.1f}% | {direction} | {label} |"
        )
    return counts, rows, groups


def replay():
    groups = defaultdict(list)
    sim = ArchSim(cache_size=0)
    for _, _, q, actual in read(ROOT / "families.json.gz"):
        if q["boundary"] == "module":
            groups["历史回放", q["workload"]["family"]].append((sim.latency(q) * 1e6, actual))
    return groups


def summary(groups):
    rows = []
    for (mode, family), pairs in sorted(groups.items(), key=lambda x: (x[0][0] is False, x[0][1])):
        a, b = stats(pairs)
        label = {True: "图内", False: "未捕获"}.get(mode, mode)
        rows.append(f"| {label} | {family} | {len(pairs)} | {a:.2f}% | {b:.2f}% |")
    return "\n".join(rows)


def main():
    seen = set()
    a, dev, _ = measure(read(LOCAL), False, seen)
    b, confirm, groups = measure(read(HOLDOUT), True, seen)
    text = f"""# Attention 分系列实测

本地 B200、vLLM 0.32.0、单层 dummy 权重，真实 V1 Worker 分派。开发集 {a["all"]} 条，独立确认集 {b["all"]} 条。每条重复三次。按测量窗口过滤，非全程 1965 MHz 或缺少采样的记录分别排除 {a["excluded"]}、{b["excluded"]} 条。两集在系列、精度、头数、维度、批量与长度组合上无重复。

Dense 统计核心与必要的分割归并，MLA、DSA、MiniMax M3 MSA 统计从输入投影到输出投影。计时为各 GPU 内核区间并集的中位数，不计 CPU 提交空隙。图内表示对应 Worker 步存在图回放，Prefill 可能为分段捕获。默认 Worker 未捕获的步骤保留作诊断。

每行按系列、Q/KV 头、头维、KV 精度、投影精度和阶段分组。Dense 不含投影。耗时验收要求至少 24 个不同形状、绝对百分比误差 P50 < 15%、P90 < 30%，且实测后端类别命中率 ≥ 95%。后端命中不代表精确网格命中。方向另行报告，固定批量改变长度，对相邻实测变化至少 10% 的形状对统计方向一致数，目标 ≥ 85%。没有显著变化的组无法判断方向。该实验不验证跨设备迁移或硬件瓶颈因果性。

## 分系列汇总

独立确认中，图内耗时验收通过 {b["passed"]}/{b["branches"]} 组，后端类别匹配 {b["matched"]}/{len(groups[True, "合计"])} 条，长度变化方向一致 {b["correct"]}/{b["pairs"]} 对。方向样本数很少的分支应单看分母。

独立确认按样本合并后重新计算分位数。历史回放仅统计现有整层实测，单独列出，不进入确认集合计。

| 来源 | 系列 | 数量 | P50 | P90 |
|---|---|---:|---:|---:|
{summary(groups)}
{summary(replay())}

"""
    header = "| 捕获 | 分支 | 数量 | P50 | P90 | 后端 | 方向 | 耗时验收 |\n|---|---|---:|---:|---:|---:|---:|---|\n"
    text += (
        "## 独立确认明细\n\n"
        + header
        + "\n".join(confirm)
        + "\n\n## 开发及诊断\n\n"
        + header
        + "\n".join(dev)
    )
    text += "\n\nV4、V4.1、GDN、KDA 沿用[单算子独立实测](accuracy.md)及[状态控制](state_decode.md)。这些是原有数据的重新回放，本表不重复计数。[归档形状及迁移诊断](attention_shapes.md)单列。\n"
    Path("reports/attention_series.md").write_text(text)


if __name__ == "__main__":
    main()
