"""Evaluate low precision MoE without importing the GPU collection environment."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median

from arch_sim.operators.moe.recipes.sm100 import precision, waves
from arch_sim.registry import problem
from microbench.recipes.moe.imbalance_archive import DEST, PAIRS

from .accuracy import inputs, read
from .expert_waves import replay
from .moe_paths import clean, error
from .moe_resources import direction, sample


def estimate(row):
    if not clean(row):
        raise ValueError("mixed clocks")
    q, obs = sample(row)
    p, rates = inputs("moe/" + q.precision)
    a, b = [precision.normalize(z, p) for z in (q, obs)]
    auto, known = [waves.schedule(z, p, rates[0]) for z in (a, b)]
    ref = replay(row["histogram"], known["routes"][0], p, rates[0], known["miss_fraction"])
    return auto["us"], known["us"], ref, a[2] == b[2], len(auto["parameters"])


def distribution(rows, out):
    groups = defaultdict(list)
    directions = defaultdict(Counter)
    pairs = {}
    with ProcessPoolExecutor(8) as pool:
        for row, (x, y, z, match, n) in zip(rows, pool.map(estimate, rows, chunksize=2), strict=True):
            c = row["case"]
            dt = c["precision"]
            t = median(row["samples_us"])
            mode = "均衡" if c["distribution"] == "balanced" else "偏斜"
            groups[dt, mode].append((x, y, z, t, match, n))
            key = dt, c["hidden_size"], c["inter_size"], c["num_experts"], c["num_tokens"]
            if mode == "均衡":
                pairs[key] = (x, row["samples_us"])
            else:
                base, anchor = pairs.pop(key)
                sign = direction(anchor, row["samples_us"])
                if sign:
                    directions[dt]["total"] += 1
                    directions[dt]["hits"] += int((x - base) * sign > 0)
    if pairs:
        raise ValueError("unpaired intervention")
    out.extend(
        [
            "| 精度 | 分布 | 数量 | 签名命中 | 自动预测 | 同签名预测 | 逐 Cluster 预测 | 同签名快速 / 逐 Cluster | 校准项上限 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for (dt, mode), g in sorted(groups.items()):
        cells = [error([(r[j], r[k]) for r in g]) for j, k in ((0, 3), (1, 3), (2, 3), (1, 2))]
        out.append(
            f"| {dt} | {mode} | {len(g)} | {sum(r[4] for r in g)} | "
            + " | ".join(cells)
            + f" | {max(r[5] for r in g)} |"
        )
    out.extend(
        [
            "",
            "方向判定仅统计变化超过基线 5% 且超过两侧绝对中位差之和三倍的配对。快速与详细求解器固定相同签名，按精度合并两种分布计算差异。",
            "",
            "| 精度 | 方向正确 / 可分辨 | 快速 / 逐 Cluster |",
            "|---|---:|---:|",
        ]
    )
    for dt in precision.DTYPES:
        g = groups[dt, "均衡"] + groups[dt, "偏斜"]
        v = directions[dt]
        out.append(f"| {dt} | {v['hits']}/{v['total']} | {error([(r[1], r[2]) for r in g])} |")
    all_auto = [(row[0], row[3]) for group in groups.values() for row in group]
    hits = sum(d["hits"] for d in directions.values())
    resolved = sum(d["total"] for d in directions.values())
    out.extend(
        [
            "",
            f"合计 {len(all_auto)} 条自动预测的 P50 / P90 为 {error(all_auto)}，方向判对 {hits}/{resolved}。各精度的执行边界不同，合计只描述本批样本。",
        ]
    )
    return groups, directions


def probes(data, out):
    out.extend(
        [
            "",
            "## 固定物理工作量的对照",
            "",
            "每个配置比较均匀尾块、尾块重分配、整块重分配及两者同时变化。每种再对 token 顺序做一次随机置换。只有同一签名、相同物理分块数和发射 FLOP 的样本才直接比较。",
            "",
            "| 精度 | 样本 | 相同工作量对照数 | 改变专家分布的实测差异 | 仅打乱 token 的实测差异 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    offsets = {}
    changes = defaultdict(list)
    order = defaultdict(list)
    counts = Counter()
    for r in data["probe"]:
        c = r["case"]
        dt = c["precision"]
        counts[dt] += 1
        p, _ = inputs("moe/" + dt)
        q = sample(r)[1]
        config, hist, stages, *_ = precision.normalize(q, p)
        work = [precision.geometry(config, hist[0], s, p["catalog"]) for s in stages[0] if s.tile]
        key = (
            dt,
            c["hidden_size"],
            c["num_experts"],
            c["num_tokens"],
            stages[0],
            tuple((s["cluster_count"], s["issued_flops"]) for s in work),
        )
        label, seq = c["distribution"].split("_")
        t = median(r["samples_us"])
        offsets[key, label, seq] = t
        if label != "uniform" and (key, "uniform", seq) in offsets:
            changes[dt].append((t, offsets[key, "uniform", seq]))
        if seq == "random" and (key, label, "linear") in offsets:
            order[dt].append((t, offsets[key, label, "linear"]))
    for dt in precision.DTYPES:
        out.append(
            f"| {dt} | {counts[dt]} | {len(changes[dt])} | {error(changes[dt])} | {error(order[dt])} |"
        )


def sequences(data, out):
    paired = read(PAIRS)
    out.extend(
        [
            "",
            "## 共用路由工作区的对照",
            "",
            "每次重新捕获图。固定第一条路由，比较独立执行、重复五次、保持直方图但打乱 token 五次，以及轮换 2、3、5 组专家直方图。所有输出与逐次参考输出核对。每格是图内每次调用的中位耗时，单位 µs。时钟窗口不合格的格子标为 —。",
            "",
            "| 配对行 | 精度 | T | 单次 | 重复 | 打乱 | 轮换 2 | 轮换 3 | 轮换 5 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    groups = defaultdict(dict)
    errors = defaultdict(list)
    for r in data["sequence"]:
        idx = r["idx"]
        _, profile, q, *_ = paired[idx]
        w = q["workload"]
        mode = r["mode"]
        n = {"single": 1, "repeat": 5, "shuffle": 5, "two": 2, "three": 3, "five": 5}[mode]
        if n != len(r["trace"]):
            raise ValueError("missing routed call")
        if not clean(r):
            groups[idx][mode] = "—"
            continue
        y = median(r["samples_us"])
        groups[idx][mode] = f"{y:.2f}"
        p, rates = inputs(profile)
        names = [[evt["name"] for evt in trace] for trace in r["trace"]]
        hist = w["histograms"][:n] if mode not in ("shuffle", "repeat") else [w["histograms"][0]] * n
        new = problem(dict(q, workload=dict(w, histograms=hist, kernel_names=names)))
        result = waves.schedule(precision.normalize(new, p), p, rates[0])
        errors[q["precision"]].append((result["us"], y))
    for idx, entries in groups.items():
        q = paired[idx][2]
        out.append(
            f"| {idx} | {q['precision']} | {q['workload']['num_tokens']} | "
            + " | ".join(entries[k] for k in ("single", "repeat", "shuffle", "two", "three", "five"))
            + " |"
        )
    out.extend(
        [
            "",
            "相同签名预测误差为 "
            + "，".join(f"{dt}（{len(rows)} 行）{error(rows)}" for dt, rows in errors.items())
            + "。这些实验用于辨别机制，未作为独立验收样本。",
        ]
    )
    if "counters" not in data:
        return
    out.extend(
        [
            "",
            "## W13 硬件计数器",
            "",
            "Nsight Compute 单独采样第 4141 行首个 W13，不改变频率或缓存控制。两次捕获采用相同输入和 kernel。计数器只作机制核对，不并入 Graph 计时。",
            "",
            "| 路由数 | 耗时 µs | HBM 读 MB | L2 读 sector | 最忙分区 / 平均 | Tensor 活跃 | Long scoreboard |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    if len({r["kernel"] for r in data["counters"]}) != 1:
        raise ValueError("unmatched kernel")
    for row in data["counters"]:
        m = row["metrics"]
        out.append(
            f"| {row['routes']} | {m['gpu__time_duration.sum'] / 1000:.2f} | {m['dram__bytes_read.sum'] / 1e6:.2f} | {m['lts__t_sectors_op_read.sum']:.0f} | {m['lts__t_sectors_op_read.max'] / m['lts__t_sectors_op_read.avg']:.2f} | {m['sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active']:.2f}% | {m['smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct']:.2f}% |"
        )
    out.extend(
        [
            "",
            "分区读取更均匀与等待下降同时出现。未直接观测无效行的地址。模型把整张图从未写入有效映射的位置数量作为集中访问的代理量。",
        ]
    )


def main():
    data = read(DEST)
    if sha256(PAIRS.read_bytes()).hexdigest() != data["paired_sha256"]:
        raise ValueError("paired data mismatch")
    out = [
        "# 低精度 MoE 专家负载验证",
        "",
        "## B200 新留出集",
        "",
        "vLLM 0.32.0，FlashInfer 0.7.0.post1，单 rank CUDA Graph，每行 18 次取中位数，计时窗口 NVML 仅采到 1965 MHz。偏斜覆盖单热点与幂律路由。表中误差为绝对百分比误差 P50 / P90。",
        "",
    ]
    out.extend(
        [
            "每次调用使用一组直方图。小规模覆盖每 rank 4、6、32 个专家，大规模覆盖 128、160 个专家，MX 只测小规模。各精度采用[实际执行边界](../docs/moe.md)。自动预测只给形状、直方图和执行边界，同签名列额外给实测 kernel。逐 Cluster 列是离线模型。",
            "",
            "各精度分开验收。自动预测在两种分布分别要求 P50 < 15%、P90 < 30%。每种精度合并两组后，方向正确率要求至少 85%，相同签名下快速与逐 Cluster 的差异 P90 要求不超过 5%。",
            "",
        ]
    )
    distribution(data["confirm"], out)
    out.extend(
        [
            "",
            "## 第一批回归",
            "",
            "首批 600 个样本用于识别 Block FP8 的 scale 传输与 FP8 的 W2 权重复用误差。以下为改动后回放结果，不计作新留出。",
            "",
        ]
    )
    distribution(data["holdout"], out)
    probes(data, out)
    sequences(data, out)
    Path("reports/moe_imbalance.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
