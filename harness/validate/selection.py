"""Audit attention dispatch separately from target latency and B200 worker timing."""

from collections import Counter, defaultdict
from math import ceil, isclose
from pathlib import Path
from statistics import median

from arch_sim import ArchSim, predict_target
from arch_sim.core.codec import load
from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.attention.recipes.sm100 import dispatch
from arch_sim.operators.attention.recipes.sm100.worker import lower
from arch_sim.registry import problem
from arch_sim.transfer.mapping import resolve

from .accuracy import read, stats, table
from .attention_resources import mla_query, requests
from .routes import ATT, FAM, TARGETS, path
from .state_decode import check_clocks, layer_time, simulate

DATA = "data/raw/b200/validation/dispatch.json.gz"


def probes(data):
    profile = inspect(path(ATT))
    counts = Counter()
    seen = set()
    for cohort in data["dispatch"]:
        family = cohort["family"]
        if (
            cohort["device"]["vllm"] != "0.32.0"
            or cohort["flashinfer"] != "0.7.0.post1"
            or cohort["capture_max_length"] != 8192
        ):
            raise ValueError("unexpected dispatch protocol")
        for r in cohort["rows"]:
            n, b, kv = r["sms"], r["batch"], r["kv"]
            device = resolve({80: "dv100p", 148: "b200", 160: "b300"}[n], True)[0]
            if family == "mla":
                card, _, sel = dispatch.absorbed(
                    device, profile["absorbed"], b, r["length"], 1 if kv == "fp8" else 2
                )
                names = [card["main_kernel"]]
                if card["reducer_kernel"]:
                    names.append(card["reducer_kernel"])
            else:
                card, sel = dispatch.dense(device, profile["paged"][kv], b)
                names = [card["kernel"]]
            seen.add((family, n, b, kv))
            for i, (name, event) in enumerate(zip(names, r["kernels"], strict=True)):
                attr = event["launch"]
                details = sel["reducer"] if i else sel
                if details["grid"] != attr["grid"]:
                    raise ValueError("grid drift")
                if name != event["kernel"]:
                    if not (
                        family == "dense"
                        and n == 80
                        and b == 1
                        and sel["fallback"]
                        and "KvCga" in event["kernel"]
                    ):
                        raise ValueError("kernel drift")
                    counts["fallback"] += 1
                elif (
                    details["threads"] != attr["block"][0]
                    or details["shared_bytes"] != attr["shared memory"]
                    or details["registers_per_cta"]
                    != attr["block"][0] * 8 * ceil(attr["registers per thread"] / 8)
                ):
                    raise ValueError(("launch resource drift", details, attr))
            counts[family] += 1
    if len(seen) != 216 or counts["dense"] != 24 or counts["mla"] != 192:
        raise ValueError("incomplete scheduling probes")
    return counts


def worker(data):
    profile, layer = inspect(path(ATT)), inspect(path(FAM))
    groups = defaultdict(list)
    for kind, expected in {"bf16": 24, "fp8": 23, "mla": 14, "gdn": 22, "kda": 24}.items():
        rows = data["workers"][kind]
        if len(rows) != expected:
            raise ValueError("incomplete worker timing cohort: " + kind)
        for r in rows:
            check_clocks(r)
            if r["vllm"] != "0.32.0" or len(r["samples"]) != 3:
                raise ValueError("unexpected worker protocol")
            if kind == "mla":
                g = lower(mla_query(r["case"]), profile, source_spec())
                card = g.info["dispatch"]
                kernels = [card["main_kernel"]]
                if card["reducer_kernel"]:
                    kernels.append(card["reducer_kernel"])
                for s in r["samples"]:
                    if not s["graph_launches"] or [e["kernel"] for e in s["timeline"]] != kernels:
                        raise ValueError("MLA worker mismatch")
                (main,) = [s["us"] for s in g.stages if s["kind"] == "core"]
                groups["mla.main"].append(
                    (main, median(s["timeline"][0]["duration_us"] for s in r["samples"]))
                )
                groups["mla.module"].append((g.us, median(s["busy_us"] for s in r["samples"])))
                continue
            b = r["b"]
            if kind in ("bf16", "fp8"):
                w = {
                    "family": "dense",
                    "phase": "decode",
                    "execution": "vllm_worker",
                    "kv_dtype": kind,
                    "cache": "after_kv_write",
                    "requests": requests(b, 1, r["length"] - 1),
                }
                g = lower(
                    problem({"kind": "attention", "precision": "bf16", "boundary": "core", "workload": w}),
                    profile,
                    source_spec(),
                )
                card = g.info["dispatch"]
                if card["kernel"] != r["kernel"] or card["grid"] != r["launch"]["grid"]:
                    raise ValueError("GQA worker mismatch")
                time = g.us
            else:
                module = simulate(layer, kind, b, "worker", "module")
                c = module["core"]
                if (
                    r["length"] != 65
                    or c["backend"] not in r["kernel"]
                    or c["geometry"]["grid"] != r["launch"]["grid"]
                ):
                    raise ValueError("state worker mismatch")
                time = c["latency_us"]
                groups[kind + ".module"].append(
                    (module["latency_us"], median(map(layer_time, r["samples"])))
                )
            groups[kind + ".core"].append((time, median(s["us"] for s in r["samples"])))
    return groups


def audit():
    rows = load("data/suites/single.json")
    totals = defaultdict(Counter)
    base = {}
    if sum(row["problem"]["kind"] == "attention" for row in rows.values()) != 308:
        raise ValueError("incomplete attention suite")
    for target in TARGETS:
        sim = ArchSim(target, scenario=True, cache_size=0)
        for name, row in rows.items():
            q = row["problem"]
            if q["kind"] != "attention":
                continue
            family = q["workload"].get("family", "mha")
            params = {"target": target, "source_profile": path(row["profile"]), "scenario": True}
            r = predict_target(q, **params, solver="exact_fast")
            ref = predict_target(q, **params, solver="reference")
            if ref["status"] != r["status"] or ref.get("state_delta") != r.get("state_delta"):
                raise ValueError((name, target, "reference status or state mismatch"))
            expected = row["targets"][target]
            if r["status"] != expected["status"] or r.get("latency_us") != expected.get("latency_us"):
                raise ValueError((name, target, "target drift"))
            if r["status"] != "estimated":
                totals[family, target]["unsupported"] += 1
                continue
            for solver, value in (("exact_fast", r["latency_us"]), ("resident", sim.latency(q) * 1e6)):
                if not isclose(value, ref["latency_us"], rel_tol=1e-10, abs_tol=1e-9):
                    raise ValueError((name, target, solver, value, ref["latency_us"]))
            sel = r["recipe_selection"]
            key = "reselected" if sel["target_recipe"] != sel["source_recipe"] else "retained"
            if target == "b200":
                base[name] = sel
            if key == "retained" and sel.get("splits") != base[name].get("splits"):
                totals[family, target]["resplit"] += 1
            totals[family, target][key] += 1
            totals[family, target]["fallback"] += int(bool(sel["fallback"]))

    return totals


def report():
    data = read(DATA)
    counts = probes(data)
    groups = worker(data)
    failed = [
        k for k, v in groups.items() if any(m >= limit for m, limit in zip(stats(v), (15, 30), strict=True))
    ]
    totals = audit()
    rows = []
    for family in sorted({k[0] for k in totals}):
        columns = []
        for target in TARGETS:
            c = totals[family, target]
            columns.append(f"{c['retained']} / {c['reselected']} / {c['unsupported']}")
        rows.append("| " + family + " | " + " | ".join(columns) + " |")
    extra = []
    for target in TARGETS:
        counts_by_target = sum((c for (_, t), c in totals.items() if t == target), Counter())
        extra.append(
            f"| {target} | {counts_by_target['reselected']} | {counts_by_target['resplit']} | {counts_by_target['fallback']} |"
        )
    text = f"""# Attention 目标设备派发验证

## 本地后端规则

本机 B200、vLLM 0.32.0、FlashInfer 0.7.0.post1。保持捕获长度 8192，分别向 FlashInfer 传入 80、148、160 个 SM。BF16 和 FP8 各测试 GQA 的 4 个批量及 MLA 的 1 至 32 批量。[记录](../data/raw/b200/validation/dispatch.json.gz)保留内核、网格、线程、寄存器和共享内存。所有干预仍在物理 B200 上运行，不能验证目标卡的时延或实际集群驻留。

{counts["dense"] + counts["mla"]} 组主核及相应归约网格全部一致，内核匹配 {counts["dense"] + counts["mla"] - counts["fallback"]} 组。80 SM、GQA B=1 的两种精度在 B200 上都选到 10 CTA 集群。仿真遵守 8 CTA 可移植上限，保留 10 个分片，回退到全局归约。160 SM 的 B=4 在本地走 5 分片全局归约，目标卡集群拓扑仍有不确定性。

MLA B=2 在 80 SM 上改为双 CTA 加独立归约。B=21 至 32 时仅一个 KV 分片，改用 persistent 双 CTA，去除归约及其临时空间。主核复用相同 2-CTA tile 的服务，缺少独立的 persistent 启动测量。

## 单算子回归

每格依次为保留配方、换配方、未开放的输入数量。保留配方时仍重算目标网格和波次。每个可运行输入均对照参考求解器、exact_fast 和关闭缓存的轻量接口，耗时相对容差 1e-10，绝对容差 1e-9 µs。完整求解器还对照状态变化。V4、V4.1 及部分融合路径复用源片上资源限制，未获得全部二进制的逐 CTA 占用量。DV 的 V4.1 精度协议仍未开放。

| 系列 | B200 | B300 148 SM | B300 160 SM | DV100P | DV105 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

换配方和仅改分片数按源配方与目标配方对照。回退标记可以和前两列重叠，包括集群驻留不确定时选择全局归约，以及 MLA persistent 主核复用已有服务。

| 目标 | 换配方 | 配方相同但分片数变化 | 标记回退 |
|---|---:|---:|---:|
{chr(10).join(extra)}

## 真实 worker 复测

单层 dummy 权重、真实推理派发，取三次 GPU 计时的中位数。NVML 约每 10 ms 采样，按形状输出时间划分窗口，首条记录前取 1 秒。只采用窗口读数均为 1965 MHz 的首个有效批次，短内核的瞬时频率仍不可知。GQA FP8 的 B=16、KV=5121 在四轮中均出现混频，未纳入时延统计。MLA 主核单独计时，整层包括投影和归约。GDN 和 KDA 整层从首个输入投影至输出投影完成。P50 < 15%、P90 < 30% 未通过组为{"、".join(failed) or "无"}。

{table(groups)}

[配对归档](transfer.md)单独列出目标设备历史数据。DV 无实测。运行 `python -m harness.validate.selection` 重放。
"""
    Path("reports/selection.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    report()
