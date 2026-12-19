"""End-to-end CPU audit of shape-only dispatch against held-out B200 traces."""

import operator
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, reduce
from math import isclose
from pathlib import Path
from statistics import median

from arch_sim import ArchSim, predict
from arch_sim.core.codec import digest, load
from arch_sim.core.errors import MissingEvidence, Unsupported
from microbench.recipes.moe.automatic_archive import BANK, DEST, TYPES, catalogue, development
from microbench.recipes.moe.path_evidence import BUCKETS, RAW, symbols
from microbench.recipes.moe.shape_inventory import DEST as SHAPES

from .accuracy import read, stats
from .moe_paths import clean, error, query
from .routes import path


@lru_cache
def resident():
    return ArchSim(cache_size=0)


def request(r):
    c = r["case"]
    return {
        "dtype": c["precision"],
        "num_tokens": c["num_tokens"],
        "hidden_size": c["hidden_size"],
        "intermediate_size": c["inter_size"] * c.get("tp", 1),
        "tp": c.get("tp", 1),
        "topk": c["topk"],
        "global_num_experts": c["global_num_experts"],
        "ep": c["ep"],
        "histogram": r["histogram"],
    }


def problem_spec(r):
    c = r["case"]
    w = {k: v for k, v in c.items() if k not in ("precision", "split", "id", "distribution", "dp")}
    w["inter_size"] *= c.get("tp", 1)
    return {
        "kind": "moe",
        "precision": c["precision"],
        "boundary": r["route"]["boundary"],
        "workload": dict(w, histogram=r["histogram"]),
    }


def evaluate(r, manual=False):
    if not clean(r):
        raise ValueError("mixed clocks")
    c = r["case"]
    dt = c["precision"]
    spec = problem_spec(r)
    if manual:
        spec["workload"]["signature"] = digest([n["name"] for n in r["trace"]])
        us = resident().latency(spec) * 1e6
    else:
        us = resident().moe(**request(r)) * 1e6
    profile = "common/production" if dt == "bf16" else "moe/" + dt
    detail = predict(spec, profile=path(profile), solver="exact_fast")
    if detail["status"] != "estimated" or not isclose(us, detail["latency_us"], rel_tol=1e-10):
        raise ValueError((c, detail.get("reason")))
    match = detail["signatures"][0] == symbols(r)
    if dt == "bf16":
        match &= detail["signature"] == digest([n["name"] for n in r["trace"]])
    return us, median(r["samples_us"]), match


def worker(r):
    spec = query(r)
    w = spec["workload"]
    del w["routing_method"], w["autotune"]
    result = predict(spec, profile=path("moe/nvfp4"), solver="exact_fast")
    seconds = resident().moe(
        dtype="nvfp4",
        num_tokens=w["num_tokens"],
        hidden_size=w["hidden_size"],
        intermediate_size=w["inter_size"],
        global_num_experts=w["num_experts"],
        topk=w["topk"],
        histogram=w["histogram"],
    )
    if result["selection"] != "worker_bucket" or not isclose(
        seconds * 1e6, result["latency_us"], rel_tol=1e-10
    ):
        raise ValueError("worker not selected")
    return result["latency_us"], median(r["samples_us"]), result["signatures"][0] == symbols(r)


def coverage(shape):
    dt, h, i, e, k, tp, ep, t = shape
    try:
        resident().moe(
            dtype=dt,
            num_tokens=t,
            hidden_size=h,
            intermediate_size=i,
            global_num_experts=e,
            topk=k,
            tp=tp,
            ep=ep,
            distribution="balanced",
        )
        return "estimated"
    except MissingEvidence:
        return "missing"
    except Unsupported:
        return "unsupported"


def diagnostic(r):
    c = r["case"]
    return c["precision"] == "bf16" and c["ep"] == 64


def check_group(group, minimum=0.9):
    p50, p90 = stats([(x, y) for x, y, _ in group])
    if sum(r[2] for r in group) < minimum * len(group) or p50 >= 15 or p90 >= 30:
        raise ValueError(f"MoE dispatch regression with {len(group)} samples, P50={p50}, P90={p90}")


def confirmed(data):
    return [
        r
        for key in ("check", "extend", "small", "cluster", "epcheck")
        for r in data[key]
        if not diagnostic(r)
    ]


def main():
    data = read(DEST)
    if catalogue(development(data)) != load(BANK):
        raise ValueError("selector differs from development traces")
    rows = confirmed(data)
    out = [
        "# MoE 自动选核验收",
        "",
        "## 本地 B200 独立确认",
        "",
        "vLLM 0.32.0、FlashInfer 0.7.0.post1、单 rank、TP1、CUDA Graph，每行取 18 次中位数，计时窗口 NVML 只采到 1965 MHz。预测只输入 shape、精度、并行配置和实测直方图。BF16 比对完整图签名，低精度比对去除 C++ 模板参数后的有序符号。百分比为绝对误差 P50 / P90。",
        "",
        "| 精度 | 样本 | 签名命中 | 整体 | 均衡 | 幂律偏斜 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    groups = defaultdict(list)
    with ProcessPoolExecutor(6) as pool:
        for r, result in zip(rows, pool.map(evaluate, rows, chunksize=3), strict=True):
            c = r["case"]
            groups[c["precision"], c["distribution"]].append(result)
            groups[c["precision"], "all"].append(result)
            if c["split"] in ("epcheck", "cluster"):
                groups[c["precision"], f"EP{c['ep']}" if c["ep"] > 1 else "双 SM"].append(result)
            if c["precision"] == "bf16" and c["num_tokens"] <= 4:
                groups["bf16", "small"].append(result)

        def report(g):
            return error([(x, y) for x, y, _ in g])

        for dt in TYPES:
            g = groups[dt, "all"]
            if len(g) < 60:
                raise ValueError("incomplete dispatch panel")
            for label in ("balanced", "power", "all"):
                check_group(groups[dt, label])
            out.append(
                f"| {dt} | {len(g)} | {sum(x[2] for x in g)} | {report(g)} | {report(groups[dt, 'balanced'])} | {report(groups[dt, 'power'])} |"
            )
        all_rows = reduce(operator.iadd, [groups[dt, "all"] for dt in TYPES], [])
        out.extend(
            [
                "",
                f"合计 {len(rows)} 条，签名命中 {sum(r[2] for r in all_rows)} 条，耗时误差 {report(all_rows)}。BF16 的 1 至 4 token 另采 64 条确认，误差 {report(groups['bf16', 'small'])}。不同精度的输入边界见[模型说明](../docs/moe.md)。",
                "",
                "## BF16 大批量及 Top-8 专家分区",
                "",
                "| 精度 | 分支 | 样本 | 签名命中 | 耗时误差 |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for (dt, key), g in sorted(groups.items()):
            if key.startswith("EP") or key in ("双 SM", "small"):
                check_group(g)
                out.append(f"| {dt} | {key} | {len(g)} | {sum(x[2] for x in g)} | {report(g)} |")
        ep64 = [evaluate(r) for r in data["epcheck"] if diagnostic(r)]
        dev = [
            evaluate(r)
            for r in data["epdev"]
            if r["case"]["ep"] == 64 and r["case"]["precision"] == "fp8_block"
        ]
        out.extend(
            [
                "",
                f"BF16 EP64 的 {len(ep64)} 条独立复查耗时误差 {report(ep64)}，已开放普通接口。Block FP8 EP64 在开发组的误差为 {report(dev)}，即使确认组达标，仍存在跨形状偏差风险。两组均未计入上表。",
                "",
                "## NVFP4 Worker 默认选择",
                "",
                "复用已有的 GPUModelRunner 对照。移除显式选核和调优选项后预测，排除建桶锚点。",
                "",
                "| 组 | 命中 / 样本 | 耗时误差 |",
                "|---|---:|---:|",
            ]
        )
        controls = read(RAW / "paths.json.gz")["controls"]
        for key, label in (("buckets", "同一调优缓存"), ("worker2", "独立调优")):
            g = [
                worker(r) for r in controls[key] if clean(r) and (key != "buckets" or r["t"] not in BUCKETS)
            ]
            if key == "buckets":
                check_group(g, 0.95)
            out.append(f"| {label} | {sum(x[2] for x in g)}/{len(g)} | {report(g)} |")
        out.extend(
            [
                "",
                "## ops_simu 形状覆盖",
                "",
                "取 B200 归档中五种精度的唯一形状，包含 TP 和 EP，假设 rank 0 均衡分配。逐项调用公开接口，不读取归档延迟。可预测数量仅衡量支持范围。缺证据包括没有匹配的模板、分区或调优依据。本次未覆盖的 FP8 行均为 TP 切分后本地中间维度不满足 64 对齐。",
                "",
                "| 精度 | TP / EP | 总数 | 可预测 | 缺证据 | 不支持 |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        shapes = read(SHAPES)
        counts = defaultdict(Counter)
        for shape, label in zip(shapes, pool.map(coverage, shapes, chunksize=32), strict=True):
            dt, _, _, _, _, tp, ep, _ = shape
            counts[dt, "TP>1" if tp > 1 else "TP1 EP1" if ep == 1 else "TP1 EP>1"][label] += 1
        for (dt, group), v in sorted(counts.items()):
            out.append(
                f"| {dt} | {group} | {v.total()} | {v['estimated']} | {v['missing']} | {v['unsupported']} |"
            )
    out.extend(
        [
            "",
            f"共 {len(shapes)} 个形状，其中 {sum(v['estimated'] for v in counts.values())} 个可预测。BF16 的大规模诊断覆盖至 16384 token。跨芯片结果采用源模板假设或在已知目录内按目标 SM 数重新选择，未验证目标设备的真实调优结果。",
        ]
    )
    Path("reports/moe_auto.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
