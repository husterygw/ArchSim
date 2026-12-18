"""Recompute single-token state and GQA controls without updating any profile."""

from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median

from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import source_spec
from arch_sim.isolated import fast
from arch_sim.operators.attention.recipes.sm100.critical import compile_work
from arch_sim.operators.attention.recipes.sm100.worker import lower
from arch_sim.registry import problem
from arch_sim.transfer.mapping import resolve
from microbench.recipes.attention.state_validation import MODES, PANELS

from .accuracy import read, stats, table
from .attention_resources import requests
from .routes import TARGETS, path

SOURCE = source_spec()
MIB = 1 << 20


def check_clocks(run):
    if set(run["sm_mhz_counts"]) != {"1965"} or run["sm_mhz_counts"]["1965"] <= 0:
        raise ValueError("unexpected active clock")


def simulate(profile, family, b, cache, boundary="core", target=SOURCE):
    w = {"family": family, "phase": "decode", "requests": requests(b, 1, 64)}
    if cache == "worker":
        w.update(execution="vllm_worker")
    else:
        w.update(cache=cache)
    result, nodes = compile_work(w, boundary, profile, SOURCE, target)
    if not isclose(max(fast(nodes)[1]) / 1000, result["latency_us"]):
        raise ValueError("decode event accounting drift")
    return result


def layer_time(sample):
    timeline = sample["module"]
    if sum("nvjet" in e["kernel"] or "cutlass::Kernel" in e["kernel"] for e in timeline) != 3:
        raise ValueError("unexpected projection boundary")
    return max(e["start_us"] + e["duration_us"] for e in timeline)


def recurrent(data, profile):
    groups, errors = defaultdict(list), defaultdict(list)
    for family, batches in PANELS.items():
        runs = data[family]
        for run in runs.values():
            check_clocks(run)
        if runs["prepared"]["uuid"] != runs["counters"]["uuid"]:
            raise ValueError("counter and timing devices differ")
        keys = [(b, m) for b in batches for m in MODES]
        for (b, m), row, c in zip(keys, runs["prepared"]["rows"], runs["counters"]["rows"], strict=True):
            if any((x["batch"], x["cache"]) != (b, m) for x in (row, c)) or len(row["samples_us"]) != 31:
                raise ValueError("invalid state replay")
            r = simulate(profile, family, b, m)
            key = family + "." + m
            groups[key].append((r["latency_us"], median(row["samples_us"])))
            t = r["traffic"]
            errors[key].append(
                tuple(
                    abs(t[f"estimated_hbm_{op}_bytes"] - c[f"dram__bytes_{op}.sum"])
                    / t["state_footprint_bytes"]
                    for op in ("read", "write")
                )
            )
            if c["lts__t_sectors.sum"] <= 0 or not 0 <= c["lts__t_sector_hit_rate.pct"] <= 100:
                raise ValueError("invalid L2 counters")
        for boundary in ("core", "module"):
            rows = runs[boundary]["rows"]
            if len({r["b"] for r in rows}) != len(rows) or len(rows) != {"gdn": 22, "kda": 24}[family]:
                raise ValueError("incomplete worker panel")
            for row in rows:
                b = row["b"]
                r = simulate(profile, family, b, "worker", boundary)
                core = r if boundary == "core" else r["core"]
                g = core["geometry"]
                if (
                    core["backend"] not in row["kernel"]
                    or row["length"] != 65
                    or len(row["samples"]) != 3
                    or row["launch"]
                    != {
                        "block": g["block"],
                        "grid": g["grid"],
                        "shared memory": g["shared_bytes"],
                        "registers per thread": g["registers"],
                    }
                ):
                    raise ValueError("unmatched state kernel")
                times = [s["us"] for s in row["samples"]]
                name = ".worker.core" if boundary == "core" else ".worker.module.core"
                groups[family + name].append((core["latency_us"], median(times)))
                if boundary == "module":
                    groups[family + ".worker.module"].append(
                        (r["latency_us"], median(map(layer_time, row["samples"])))
                    )
    return groups, errors


def eviction(data):
    profile = inspect(path("attention/production"))
    groups = defaultdict(list)
    keys = {}
    controls = defaultdict(list)
    for kv in ("bf16", "fp8"):
        for row in data[kv]["rows"]:
            b, n = row["b"], row["length"]
            w = {
                "family": "dense",
                "phase": "decode",
                "execution": "vllm_worker",
                "kv_dtype": kv,
                "cache": "after_kv_write",
                "requests": requests(b, 1, n - 1),
            }
            g = lower(
                problem({"kind": "attention", "boundary": "core", "precision": "bf16", "workload": w}),
                profile,
                SOURCE,
            )
            dispatch = g.info["dispatch"]
            key = (kv, b, n)
            if (
                key in keys
                or row["page"] != 16
                or len(row["samples"]) != 3
                or any(s["update_us"] <= 0 for s in row["samples"])
                or dispatch["grid"] != row["launch"]["grid"]
                or dispatch["kernel"] != row["kernel"]
            ):
                raise ValueError("GQA worker drift")
            groups[kv].append((g.us, median(s["us"] for s in row["samples"])))
            keys[key] = dispatch, w
    times = {}
    for run in data["runs"]:
        check_clocks(run)
        for row in run["rows"]:
            key = (row["kv"], row["b"], row["length"])
            if any(row[k] != keys[key][0][k] for k in ("kernel", "grid")):
                raise ValueError("eviction kernel mismatch")
            for cache, v in row["samples"].items():
                if len(v) != 5:
                    raise ValueError("invalid replay count")
                times[key, cache, row["eviction"]] = median(v)
                w = dict(keys[key][1], cache=cache)
                q = problem({"kind": "attention", "boundary": "core", "precision": "bf16", "workload": w})
                controls[f"{key[0]}.{cache}.{row['eviction']}"].append(
                    (lower(q, profile, SOURCE).us, median(v))
                )
    counters = {}
    check_clocks(data["counters"])
    for c in data["counters"]["rows"]:
        key = (c["kv"], c["b"], c["length"])
        if c["kernel"] != keys[key][0]["kernel"]:
            raise ValueError("eviction counter kernel mismatch")
        counters[key, c["cache"], c["eviction"]] = c
    if len(keys) != 48 or len(times) != 288 or len(counters) != 192:
        raise ValueError("incomplete GQA controls")
    effects = defaultdict(list)
    for key in keys:
        for cache in ("cold", "after_kv_write", "warm"):
            ratio = times[key, cache, "write"] / times[key, cache, "read"]
            delta = []
            if cache != "warm":
                for op in ("read", "write"):
                    field = f"dram__bytes_{op}.sum"
                    delta.append(
                        (counters[key, cache, "write"][field] - counters[key, cache, "read"][field]) / MIB
                    )
            effects[key[0] + "." + cache].append((ratio, *delta))
    return groups, effects, controls


def report():
    data = read("data/raw/b200/validation/state_decode.json.gz")
    if data["vllm"] != "0.32.0" or data["graph_mode"] != "FULL_AND_PIECEWISE":
        raise ValueError("unexpected protocol")
    profile = inspect(path("attention/layer"))
    groups, errors = recurrent(data, profile)
    failed = [k for k, v in groups.items() if any(x >= y for x, y in zip(stats(v), (15, 30), strict=True))]
    workers, effects, controls = eviction(data["gqa"])
    lines = [
        f"""# 单 token 状态解码与缓存驱逐

本地 B200、vLLM 0.32.0，TP1，BF16、FP32 状态。使用[独立验证记录](../data/raw/b200/validation/state_decode.json.gz)重放，发布参数固定。GDN、KDA 的计时和独立计数器运行中，GPU 利用率非零时 NVML 读数均为 1965 MHz，采样周期约 10 ms，无法证明锁频。

## GDN 和 KDA

单层 dummy 权重，历史长度 64，每个形状取 3 次真实 worker 的中位数。worker.core 是独立 worker 轨迹的主核，worker.module.core 是另一张卡上整层轨迹中的主核，worker.module 从首个输入投影开始，到输出投影含 split-K 归约结束，计入间隙，排除残差和 MLP。GDN 的卷积和输出门位于主核外，KDA 主核包括两者。独立 CUDA Graph 的 hot、rotating、cold 每个形状取 31 次独立主核计时的中位数。各组按形状统计绝对百分比误差。未达到 P50 < 15%、P90 < 30% 的组为{"、".join(failed) or "无"}。

{table(groups)}

## DRAM 计数器

NCU 独立采样，每形状和缓存状态各一次。表中为读写字节预测与硬件计数的绝对差除以单份状态占用量，再对形状取中位数。计数包含向量和背景流量。L2 扇区和命中率保留在记录中，查找扇区与模型的传输载荷口径不同。

| 分组 | 读偏差 | 写偏差 |
|---|---:|---:|"""
    ]
    for k, rows in sorted(errors.items()):
        x, y = map(median, zip(*rows, strict=True))
        lines.append(f"| {k} | {x:.2%} | {y:.2%} |")
    lines.append("""
## 同架构迁移

B=16，64 个历史 token，单位 µs。保留同一内核布局，按目标 SM 数、每 SM 标量吞吐、L2 带宽与容量、HBM 带宽重算。B300 两种 SM 配置及 DV 为条件预测。[跨芯片归档](transfer.md)的 GDN 21 对仅作历史诊断，归档 B200 自身偏差也很大。ops_simu 的 KDA 目录仅有旧栈 B200 记录，无法验证 B300。

| 路径 | B200 | B300 148 SM | B300 160 SM | DV100P | DV105 |
|---|---:|---:|---:|---:|---:|""")
    for family in PANELS:
        for boundary in ("core", "module"):
            values = [
                simulate(profile, family, 16, "worker", boundary, resolve(k, True)[0])["latency_us"]
                for k in TARGETS
            ]
            lines.append(f"| {family}.{boundary} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    lines.append(f"""
## GQA 诊断

32/8 头、维度 128、页长 16。B 为 1、4、8、16，每组 6 种长度。真实 worker 取更新 KV 后的主核，按 3 次计时的中位数计算。长请求期间 NVML 活跃采样存在降频，以下两组单列，不纳入 1965 MHz 验收。

{table(workers)}

独立重放沿用[上一轮的形状](decode.md)，活跃采样为 1965 MHz。对每个形状分别取 5 次主核计时的中位数，计算写驱逐相对读驱逐的比值，再跨形状取中位数。字节差同样先逐形状相减，再取中位数。计数器仅覆盖主核，排除驱逐操作和 KV 更新。warm 无驱逐，未采计数器。

| 独立重放 | 耗时比 | DRAM 读差 MiB | DRAM 写差 MiB |
|---|---:|---:|---:|""")
    for k, rows in sorted(effects.items()):
        ratio, *delta = map(median, zip(*rows, strict=True))
        diffs = " | ".join(f"{d:+.3f}" for d in delta) or "— | —"
        lines.append(f"| {k} | {ratio:.3f} | {diffs} |")
    lines.append(f"""
独立重放与同一默认预测的误差如下。

{table(controls)}

写驱逐后主核期间的 DRAM 写流量增加，读取量接近。该对照支持脏行写回与额外耗时相关。真实 worker 没有外部写驱逐步骤，也没有逐请求脏行计数，因此 GQA 默认预测保持不变。

运行 `python -m harness.validate.state_decode` 可重放本报告。
""")
    Path("reports/state_decode.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    report()
