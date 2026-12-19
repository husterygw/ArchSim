"""Recompute the MoE evidence without any GPU or calibration changes."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from arch_sim import predict
from arch_sim.operators.moe.recipes.sm100 import precision, waves
from arch_sim.registry import problem

from .accuracy import inputs, read, stats
from .expert_waves import replay
from .routes import path

ROOT = Path("data/raw/b200/moe")


def direction(a, b):
    # Exclude weak signals and overlapping timing noise. A prediction of
    # zero change counts as a miss for a resolved hardware intervention.
    ma, mb = median(a), median(b)
    noise = sum(median(abs(v - median(x)) for v in x) for x in (a, b))
    if abs(ma - mb) <= max(0.05 * ma, 3 * noise):
        return 0
    return 1 if mb > ma else -1


def locality():
    doc = read(ROOT / "locality.json.gz")
    assert set(doc["clocks"]) == {"1965"}
    result = defaultdict(Counter)
    for row in doc["rows"]:
        q = {"kind": "moe", "boundary": "prepared_w13", "workload": row["workload"]}
        r = predict(q, profile=path("common/fixed"), solver="exact_fast")
        if r["status"] != "estimated":
            raise ValueError(r)
        y = row["samples_us"]
        t = r["latency_us"]
        axis = row["axis"]
        if axis == "baseline":
            base, actual = t, y
            continue
        sign = direction(actual, y)
        result[axis]["total"] += 1
        if sign:
            result[axis]["resolved"] += 1
            result[axis]["correct"] += int(sign * (t - base) > 1e-9)
    return result


def sample(row):
    c = row["case"]
    w = {
        k: v
        for k, v in c.items()
        if k not in ("id", "split", "distribution", "precision", "counts", "tile_probe")
    }
    # These expert-interface controls never run Worker autotuning, even
    # when a model uses an identical shape with a different route.
    if row["route"].get("routing_method"):
        w["routing_method"] = row["route"]["routing_method"]
    w["histogram"] = row["histogram"]
    q = {
        "kind": "moe",
        "precision": c["precision"],
        "workload": w,
        "device_scope": "device0",
        "boundary": row["route"]["boundary"],
    }
    a = problem(q)
    o = problem(dict(q, workload=dict(w, kernel_names=[v["name"] for v in row["trace"]])))
    return a, o


def panel():
    result = defaultdict(list)
    match = Counter()
    pairs = {}
    direction_counts = defaultdict(Counter)
    for row in read(ROOT / "validation.json.gz") + read(ROOT / "large.json.gz"):
        c = row["case"]
        if set(row["clocks"]) != {"1965"} or row["protocol"] != "cuda_graph":
            raise ValueError("invalid MoE window")
        dt = c["precision"]
        key = c["split"], dt
        p, rates = inputs("moe/" + dt)
        s = rates[0]
        a, o = [precision.normalize(q, p) for q in sample(row)]
        match[key] += int(a[2] == o[2])
        auto, obs = [waves.schedule(z, p, s) for z in (a, o)]
        candidate = replay(row["histogram"], obs["routes"][0], p, s, obs["miss_fraction"])
        y = row["samples_us"]
        t = (auto["us"], obs["us"], candidate)
        result[key].append((*t, median(y), len(auto["parameters"])))
        pair = tuple(c[k] for k in ("precision", "num_experts", "hidden_size", "inter_size", "num_tokens"))
        if c["distribution"] == "balanced":
            pairs[pair] = (y, t)
        else:
            anchor, base = pairs.pop(pair)
            sign = direction(anchor, y)
            counts = direction_counts[key]
            counts["total"] += 1
            if sign:
                counts["resolved"] += 1
                for j in range(3):
                    counts[j] += int(sign * (t[j] - base[j]) > 1e-9)
    assert not pairs
    return result, match, direction_counts


def errors(rows, j):
    a, b = stats([(r[j], r[3]) for r in rows])
    return f"{a:.2f}% / {b:.2f}%"


def report():
    data, match, counts = panel()
    lines = [
        "# B200 MoE 资源验收",
        "",
        "vLLM 0.32.0，TP1，单 Rank CUDA Graph。每行取 18 次计时的中位数。逐样本 NVML 窗口读数均为 1965 MHz，不能证明短 kernel 全程锁频。各批次按精度记录设备 UUID，未用这些计时校准。MX 从准备好的 MXFP8 输入与 Top-K 开始，其他精度从准备好的路由 logits 开始。",
        "",
        "首批 240 个留出样本、144 个边界样本和随后 240 个确认样本用于验证与消融。large 单列 20 个 NVFP4 大规模诊断样本。final 的 240 个样本在资源参数冻结后首次留出，后续用于核对分派规则，现作为回归集。每格为绝对百分比误差 P50 / P90。签名匹配要求整个阶段序列一致。动态对照固定实际 kernel，按专家优先顺序分配 Cluster，使用权重 panel LRU 和共享 L2/HBM 服务。实际 CTA 顺序未知。",
        "",
        "| 组 | 精度 | 数量 | 签名匹配 | 自动 | 已知签名 | 动态对照 | 自动参数上限 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, rows in sorted(data.items()):
        label, dt = key
        a, b, d = (errors(rows, i) for i in range(3))
        lines.append(
            f"| {label} | {dt} | {len(rows)} | {match[key]} | {a} | {b} | {d} | {max(r[-1] for r in rows)} |"
        )
    lines.extend(
        [
            "",
            "## 干预方向",
            "",
            "硬件中位数变化超过基准的 5% 且超过两侧绝对中位差之和的 3 倍才计入。预测不变计为未命中。低精度对比均衡与倾斜输入，固定 BF16 对照只计 W13，采用相同的 indexed 映射。",
            "",
            "| 组 | 精度或干预 | 配对 | 有效 | 自动正确 | 已知签名正确 | 动态正确 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for (label, dt), x in sorted(counts.items()):
        lines.append(f"| {label} | {dt} | {x['total']} | {x['resolved']} | {x[0]} | {x[1]} | {x[2]} |")
    local = locality()
    for axis, x in sorted(local.items()):
        lines.append(f"| BF16 | {axis} | {x['total']} | {x['resolved']} | — | {x['correct']} | — |")
    final = [item for (label, _), group in data.items() if label == "final" for item in group]
    directions = sum((v for (label, _), v in counts.items() if label == "final"), Counter())
    all_bf = sum(local.values(), Counter())
    lines.extend(
        [
            "",
            f"final 自动预测合计 {len(final)} 条，P50 / P90 为 {errors(final, 0)}。分布干预正确 {directions[0]}/{directions['resolved']}。固定 BF16 调度干预正确 {all_bf['correct']}/{all_bf['resolved']}。两种干预各自验收。",
            "",
            "## NVFP4 大规模路由对照",
            "",
            "本地 vLLM 计算包含路由和输出合并，EP=1，Top-K=8，H=6144，I=2560。相同形状更换路由后，专家尾块、权重复用及 Gather 暴露一同改变。归档输入的同形状不能保证相同的直方图和计时边界。",
            "",
            "| 专家 | Token | 分布 | 填充行 | 自动 µs | 实测 µs |",
            "|---:|---:|---|---:|---:|---:|",
        ]
    )
    for row in read(ROOT / "large.json.gz"):
        q = sample(row)[0]
        p, rates = inputs("moe/" + q.precision)
        out = waves.schedule(precision.normalize(q, p), p, rates[0])
        w = next(x for x in out["routes"][0]["stages"] if x["stage"] == "w13")
        c = row["case"]
        lines.append(
            f"| {c['num_experts']} | {c['num_tokens']} | {c['distribution']} | {w['padding']} | {out['us']:.2f} | {row['median_us']:.2f} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("reports/moe_resources.md").write_text(report(), encoding="utf-8")
