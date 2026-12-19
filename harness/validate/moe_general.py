"""Independent CPU checks of the rank API, software rules, selection and transfer."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import isclose
from pathlib import Path

from arch_sim import ArchSim, Unsupported
from arch_sim.core.codec import digest
from arch_sim.operators.moe.partition import LocalMoEWorkload
from arch_sim.operators.moe.recipes.sm100 import precision, templates, waves
from arch_sim.registry import problem
from microbench.recipes.moe.general_archive import DEST
from microbench.recipes.moe.software import shapes

from .accuracy import inputs, read
from .moe_auto import TYPES, check_group, error, evaluate, request, resident


def sample(r):
    c = r["case"]
    kw = request(r)
    kw["tp"] = c["tp"]
    sim = resident()
    auto = sim.moe(**kw)
    kw.pop("tp")
    kw.pop("ep")
    kw.update(intermediate_size=c["inter_size"], local_num_experts=c["num_experts"])
    if sim.moe_local(**kw) != auto:
        raise ValueError("local partition changed latency")
    x, y, match = evaluate(r)
    if not isclose(x, auto * 1e6, rel_tol=1e-10):
        raise ValueError("different automatic latency")
    return x, y, match


def software(data):
    rows = shapes()
    if digest(rows) != data["shapes"] or data["software"] != templates.bank()["digest"]:
        raise ValueError("software audit is stale")
    backend = 0
    for dt, h, i, e, k, tp, ep, name, impl, _ in data["oracle"]:
        modular = dt == "mxfp4_mxfp8" or (dt == "nvfp4" and ep > 1)
        backend += name.lower().replace(" ", "_").startswith("flashinfer_trtllm") and impl == (
            "modular" if modular else "monolithic"
        )
    legal = hit = valid = 0
    mismatch = Counter()
    for shape, r in zip(rows, data["valid"], strict=True):
        dt, h, i, e, k, tp, ep, t = shape
        local = LocalMoEWorkload.shard(e, h, i, dt, tp, ep, 0)
        h, i = local.physical()
        if r == ["alignment"] and i % 64:
            continue
        if r[0] != "ok":
            raise ValueError(shape)
        valid += 1
        count = sum(
            len(templates.legal(dt, m, 0, h)) * len(templates.legal(dt, m, 1, i))
            for m in templates.tiles(t, k, local.local_experts, dt)
        )
        if count != r[1]:
            raise ValueError(("candidate count changed", shape))
        legal += not (r[2] or r[3])
        pair = templates.choose(dt, h, i, local.local_experts, k, t, 148)
        if [x.index for x in pair] == r[4]:
            hit += 1
        else:
            mismatch[dt] += 1
    if backend != 718 or len(data["oracle"]) != 718 or valid != 19224 or legal != valid or hit != 19205:
        raise ValueError("software dispatch gate failed")
    return f"本地 vLLM 后端和接口核对 {backend}/{len(data['oracle'])} 组。B200 归档共 {len(rows)} 个唯一形状，{valid} 个满足对齐要求。FlashInfer 合法候选集合完全一致 {legal}/{valid}，首选 tile 的默认投影对命中 {hit}/{valid}（{hit / valid:.2%}）。其中 NVFP4 差 {mismatch['nvfp4']} 个，MX 差 {mismatch['mxfp4_mxfp8']} 个。该检查不读取归档延迟。"


def paired():
    groups = defaultdict(list)
    for name, profile, q, a, b in read(Path("data/raw/paired/workers.json.gz")):
        if not name.startswith("moe."):
            continue
        p, rates = inputs(profile)
        # Derive both policies from identical untimed shapes and histograms.
        spec = problem(q)
        spec.workload.pop("kernel_names")
        base = precision.normalize(spec, p)
        source = waves.schedule(base, p, rates[0], detail=False)["us"]
        for target, d in zip((148, 160), rates[1:], strict=True):
            same = waves.schedule(base, p, d, detail=False)["us"]
            new = precision.normalize(spec, p, sms=d["sm"]) if base[3] == "inferred" else base
            moved = new[2] != base[2]
            result = waves.schedule(new, p, d, detail=False)["us"] if moved else same
            groups[name, target].append((same, result, b, result / source, b / a, moved))
    return groups


def main():
    data = read(DEST)
    lines = [
        "# MoE 通用分派与迁移复核",
        "",
        software(data),
        "",
        "## B200 实测",
        "",
        "vLLM 0.32.0 和 FlashInfer 0.7.0.post1，单 rank CUDA Graph。每条取 18 次中位数，计时窗内 NVML 只采到 1965 MHz。报告相对实测的绝对百分比误差 P50 / P90。五种精度各验收 120 条，另列 BF16 Top-2 诊断。BF16 的 Top-2 诊断组只有标准化路由名，20 条完整 C++ 签名按未命中处理。",
        "",
        "| 精度 | 组 | 签名命中 | 总体 | 均衡 | 幂律 |",
        "|---|---|---:|---:|---:|---:|",
    ]

    def metric(g):
        return error([(a, b) for a, b, _ in g])

    all_rows = []
    with ProcessPoolExecutor(6) as pool:
        for split in ("general", "fresh", "top2"):
            groups = defaultdict(list)
            for r, x in zip(data[split], pool.map(sample, data[split], chunksize=4), strict=True):
                c = r["case"]
                groups[c["precision"], "all"].append(x)
                groups[c["precision"], c["distribution"]].append(x)
            for dt in TYPES:
                g = groups[dt, "all"]
                if not g:
                    continue
                final = split != "top2"
                parts = [groups[dt, key] for key in ("all", "balanced", "power")]
                if final:
                    if len(g) != 120:
                        raise ValueError("incomplete holdout")
                    for part in parts:
                        check_group(part, 0.95)
                    all_rows.extend(g)
                lines.append(
                    f"| {dt} | {'验收' if final else '诊断'} | {sum(x[2] for x in g)}/{len(g)} | "
                    + " | ".join(map(metric, parts))
                    + " |"
                )
    if len(all_rows) != 600:
        raise ValueError("incomplete MoE holdout")
    lines += [
        "",
        f"验收合计 {len(all_rows)} 条，误差 {metric(all_rows)}。TP 只对中间维切分，EP 只计本地专家执行，未计通信。",
        "",
        "## B300 配对归档",
        "",
        "同一组本地直方图，移除归档指定的 kernel，分别固定 B200 自动模板和按目标设备重新选择。耗时比为 B300 / B200。归档软件及重放方式与本地样本有差异。BF16 仅有 4 条旧签名配对，MX 未提供同口径数据。",
        "",
        "| 精度 | SM | 改选 / 配对 | 固定源 | 目标选择 | 目标耗时比误差 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for (dt, sm), group in sorted(paired().items()):
        cols = [error([(r[i], r[j]) for r in group]) for i, j in ((0, 2), (1, 2), (3, 4))]
        lines.append(
            f"| {dt} | {sm} | {sum(r[-1] for r in group)}/{len(group)} | " + " | ".join(cols) + " |"
        )
    lines += [
        "",
        "## 同架构情景示例",
        "",
        "T=128、H=4096、全局 I=4096、TP=2、E=128、Top-8，均衡，单位 µs。DV 没有实测精度结论。",
        "",
        "| 精度 | B200 | B300 148 | B300 160 | DV100P | DV105 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    sims = [ArchSim(d, scenario=True) for d in ("b200", "b300_148", "b300_160", "dv100p", "dv105")]
    for dt in TYPES:
        row = []
        for sim in sims:
            try:
                us = (
                    sim.moe(
                        num_tokens=128,
                        hidden_size=4096,
                        intermediate_size=4096,
                        tp=2,
                        global_num_experts=128,
                        topk=8,
                        distribution="balanced",
                        dtype=dt,
                    )
                    * 1e6
                )
                row.append(f"{us:.2f}")
            except Unsupported:
                if dt != "mxfp4_mxfp8" or not sim.device.startswith("dv"):
                    raise
                row.append("缺少服务依据")
        lines.append(f"| {dt} | " + " | ".join(row) + " |")
    Path("reports/moe_general.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
