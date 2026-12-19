"""CPU replay of matched software controls. No tuning or calibration."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

from arch_sim.operators.moe.recipes.sm100 import precision, waves
from arch_sim.operators.moe.recipes.sm100.dispatch import worker_tactics
from arch_sim.operators.moe.recipes.sm100.signature import ROUTED_BOUNDARY, lower_kernels
from arch_sim.registry import problem
from microbench.recipes.moe.path_evidence import BUCKETS, DIMS, PAIRS, RAW, symbols, tactics

from .accuracy import inputs, read, stats


def clean(r):
    return set(r["clocks"]) == {"1965"}


def error(pairs):
    a, b = stats(pairs)
    return f"{a:.2f}% / {b:.2f}%"


def query(r):
    prepared = r["arm"] in ("M", "F")
    return {
        "kind": "moe",
        "precision": "fp8_block" if r["arm"] == "F" else "nvfp4",
        "boundary": ROUTED_BOUNDARY if prepared else precision.BOUNDARY,
        "workload": dict(
            **DIMS,
            num_tokens=r["t"],
            histogram=r["histogram"],
            autotune=r["arm"] == "E",
            routing_method="prepared" if prepared else r["routing"],
        ),
    }


def controls(out, groups, paired):
    out.extend(
        [
            "## 同卡入口对照",
            "",
            "NVFP4，4096 token，H=6144，I=2560，160 专家，Top-8。TP1、EP1，合成权重与预制 logits。图内 18 次计时取中位数，W13 是另一次 profiler 采样，不能直接做阶段差分。所有行的 NVML 窗口只读到 1965 MHz。",
            "",
            "| 路径 | vLLM | 路由 | W13 token tile | W13 µs | 图 µs |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    anchors = []
    for key in ("ab1", "new2", "tune1", "worker2", "old2"):
        for r in groups[key]:
            if r["t"] != 4096:
                continue
            anchors.append(r)
            node = next(s for s in lower_kernels(symbols(r), precision.BOUNDARY) if s.kind == "w13")
            duration = next(x["duration_us"] for x in r["trace"] if "bmm_" in x["name"])
            out.append(
                f"| {r['arm']} | {r['vllm']} | {r['routing']} | {node.tile[0]} | {duration:.2f} | {median(r['samples_us']):.2f} |"
            )
    if (
        len({r["uuid"] for r in anchors}) != 1
        or not all(clean(r) for r in anchors)
        or symbols(anchors[0]) != symbols(anchors[1])
    ):
        raise ValueError("unmatched A/B or unstable control")
    a, b = next(
        (a, b)
        for k, _, q, a, b in paired
        if k == "moe.nvfp4"
        and len(q["workload"]["histograms"]) == 1
        and q["workload"]["num_tokens"] == 4096
        and all(q["workload"][f] == DIMS[f] for f in ("hidden_size", "inter_size", "num_experts", "topk"))
    )
    out.extend(
        [
            "",
            f"相同几何的均衡归档 B200 为 {a:.2f} µs，B300 为 {b:.2f} µs。A 直接调用专家，B 由模块进入相同专家，逐形状核对输出。C 用 Qwen3 风格的路由。D 在 C 上启用 FlashInfer 调优。E 通过 GPUModelRunner 的预热和调优路径执行单层 MoE。只计 rank 内算子，排除门控投影、通信与其他层。此例 A/B 接近，C 到 D/E 的变化集中在 W13。旧栈 C 也换了模板，不能将差距单独归因于 vLLM。",
            "",
        ]
    )


def replay(out, groups):
    if worker_tactics() != tactics(groups["buckets"]):
        raise ValueError("tactics differ from recorded buckets")
    out.extend(
        [
            "## 分派和耗时回归",
            "",
            "仅保留 1965 MHz 窗口。匹配比较去除 C++ 模板参数后的整个符号序列。预测只输入形状、直方图和执行选项。每格误差为绝对百分比误差 P50 / P90。",
            "",
            "| 组 | 样本 | 签名匹配 | 自动预测 | 使用实测签名 | 最多校准项 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key, label in (
        ("new2", "C 未调优"),
        ("buckets", "E 同一调优缓存，非锚点"),
        ("worker2", "E 独立调优"),
        ("modular", "NVFP4 预选 Top-K"),
        ("modularfp", "Block FP8 预选 Top-K"),
    ):
        auto = []
        observed = []
        hit = budget = 0
        for r in groups[key]:
            if not clean(r) or (key == "buckets" and r["t"] in BUCKETS):
                continue
            q = query(r)
            p, rates = inputs("moe/" + q["precision"])
            case = precision.normalize(problem(q), p)
            hit += [s.symbol for s in case[2][0]] == symbols(r)
            model = waves.schedule(case, p, rates[0])
            budget = max(budget, len(model["parameters"]))
            actual = median(r["samples_us"])
            auto.append((model["us"], actual))
            if key != "worker2":
                q["workload"]["kernel_names"] = symbols(r)
                obs = precision.normalize(problem(q), p)
                observed.append((waves.schedule(obs, p, rates[0])["us"], actual))
        out.append(
            f"| {label} | {len(auto)} | {hit} | {error(auto)} | {error(observed) if observed else '—'} | {budget} |"
        )
    out.extend(
        [
            "",
            "13 个上界桶只保存签名。同缓存的 33 个非锚点验证取桶和资源模型。独立调优可能生成库外符号，故只检验冻结配置，不把另一次调优结果补进配置。预选 Top-K 从已准备的权重和 ID 开始，不含 router。",
            "",
        ]
    )


def versions(out, panels, paired):
    out.extend(["## 同卡双栈回放", ""])
    for name in ("oldsame", "newsame"):
        info = panels[name]["info"]
        out.append(f"* vLLM {info['vllm']}、FlashInfer {info['flashinfer']}、PyTorch {info['torch']}")
    out.extend(
        [
            "",
            "按归档的形状与专家直方图重建输入。两栈均为 FusedMoE、RenormalizeNaive、TRTLLM Monolithic、未显式调优。均衡分布每组重放 6 次，偏斜分布每组重放一次含 5 个路由的图，按每路平均值取组间中位数。原始 token 顺序、权重和归档实际内核未知。全量用于诊断，双稳频表示两侧都有采样且窗口内均只读到 1965 MHz。",
            "",
            "| 精度 | 窗口 | 数量 | 旧栈 / B200 归档 | 新栈 / B200 归档 | 新栈 / 旧栈 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    old, new = ({r["idx"]: r for r in panels[name]["rows"]} for name in ("oldsame", "newsame"))
    if old.keys() != new.keys() or len(old) != 3807:
        raise ValueError("incomplete replay")
    pairs = defaultdict(list)
    by_route = defaultdict(list)
    for i, r in old.items():
        k, profile, q, a, _ = paired[i]
        s = new[i]
        if r["cls"] != s["cls"] or r["routing"] != s["routing"]:
            raise ValueError("changed expert interface")
        x, y = (median(z["samples_us"]) for z in (r, s))
        stable = clean(r) and clean(s)
        if stable:
            p, rates = inputs(profile)
            case = precision.normalize(problem(q), p)
            pred = waves.schedule(case, p, rates[0])
            by_route[k, len(case[1])].append((pred["us"], y))
        for label in ("全量", "双稳频") if stable else ("全量",):
            pairs[k, label].append(((x, a), (y, a), (y, x)))
    for (key, label), rows in sorted(pairs.items()):
        out.append(f"| {key} | {label} | {len(rows)} | " + " | ".join(map(error, zip(*rows))) + " |")
    out.extend(
        [
            "",
            "在双稳频子集上，使用配对文件中的签名和实际直方图预测，比较对象为本地 0.32.0 的图计时。单路由为均衡，五路由为偏斜。该组用于诊断，无法单独区分路由分布和重放方式。",
            "",
            "| 精度 | 图内路由数 | 数量 | 本地预测误差 |",
            "|---|---:|---:|---:|",
        ]
    )
    for (key, count), rows in sorted(by_route.items()):
        out.append(f"| {key} | {count} | {len(rows)} | {error(rows)} |")
    out.append("")


def transfer(out, panels, paired):
    out.extend(
        [
            "## NVFP4 历史模板诊断",
            "",
            "另采两套软件栈在 B200 的完整投影签名。每个版本对相同的 1296 行做离线重放，额外列出原始新栈 W13 采用 192 分块的子集。每行按对应版本替换整条符号序列，用相同资源供给计算 B200 与两个 B300 情景。未用 B300 计时选择模板。旧版含额外计数初始化，只允许离线解码。",
            "",
            "| 样本 | 签名来源 | 数量 | B200 | B300 148 SM | 耗时比 | B300 160 SM | 耗时比 | 等速基线 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    expected = {i for i, (k, *_) in enumerate(paired) if k == "moe.nvfp4"}
    large = {
        i
        for i in expected
        if any("_t128x192x" in s for seq in paired[i][2]["workload"]["kernel_names"] for s in seq)
    }
    counts = defaultdict(Counter)
    matched = defaultdict(list)
    residuals = defaultdict(list)
    local = {k: {r["idx"]: r for r in panels[k]["rows"]} for k in ("newsame", "oldsame")}
    for name in ("newfull", "oldfull"):
        rows = panels[name]["rows"]
        if len(rows) != 1296 or {r["idx"] for r in rows} != expected or len(large) != 240:
            raise ValueError("missing matched signatures")
        errors = defaultdict(list)
        version = panels[name]["info"]["vllm"]
        for r in rows:
            _, profile, q, a, b = paired[r["idx"]]
            p, rates = inputs(profile)
            c, h, *_ = precision.normalize(problem(q), p)
            seq = [lower_kernels(names, q["boundary"]) for names in r["names"]]
            if len(h) != len(seq):
                raise ValueError("missing trace")
            if name == "newfull" and r["names"] != q["workload"]["kernel_names"]:
                raise ValueError("unexpected change in reference signature")
            x, y, z = [waves.schedule((c, h, seq, "observed", False), p, s)["us"] for s in rates]
            if all(clean(m[r["idx"]]) for m in local.values()):
                measured = local[name.replace("full", "same")][r["idx"]]
                if measured["cls"] != r["cls"] or measured["routing"] != r["routing"]:
                    raise ValueError("trace and timing use different interfaces")
                actual = median(measured["samples_us"])
                matched[version].append((x, actual))
                if name == "newfull":
                    # Counterfactuals for diagnosis only. Keep physical bytes and padding.
                    case = (c, h, seq, "observed", False)
                    no_mask = waves.schedule(case, dict(p, mask_us=0), rates[0])["us"]
                    no_l2_adjust = waves.schedule(case, dict(p, l2_exposure=1), rates[0])["us"]
                    group = "均衡" if len(h) == 1 else "偏斜"
                    independent = waves.schedule(
                        (dict(c, route_replay="independent"), h, seq, "observed", False), p, rates[0]
                    )["us"]
                    residuals[group].append(
                        ((x, actual), (no_mask, actual), (no_l2_adjust, actual), (independent, actual))
                    )
                    tile = next(node.tile[0] for node in seq[0] if node.kind == "w13")
                    if tile == 64:
                        residuals[group + "，W13 分块 64"].append(residuals[group][-1])
                    if r["idx"] in large:
                        residuals[group + "，W13 分块 192"].append(residuals[group][-1])
            sample = ((x, a), (y, b), (y / x, b / a), (z, b), (z / x, b / a), (1, b / a))
            errors["全部"].append(sample)
            if r["idx"] in large:
                errors["192 子集"].append(sample)
                counts[version][next(s.tile[0] for s in seq[0] if s.kind == "w13")] += 1
        for label, group in errors.items():
            out.append(
                f"| {label} | {version} | {len(group)} | " + " | ".join(map(error, zip(*group))) + " |"
            )
    out.extend(
        [
            "",
            "同版本签名预测与本地 B200 双稳频实测的误差为 "
            + "，".join(f"{v}（{len(rows)} 行）{error(rows)}" for v, rows in matched.items())
            + "。符号与计时分次采集。",
        ]
    )
    out.extend(
        [
            "",
            "以下仅比较 0.32.0 未调优路径和本地 B200 实测。分别关闭一项修正，或改用独立工作区。所有对照保留相同的实际 MMA 发射量。分块 64 和 192 的行是各分布的子集。",
            "",
            "| 路由分布 | 数量 | 完整预测 | 关闭掩码修正 | 关闭 L2 修正 | 独立工作区 | 误差超 30% 的行数 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, rows in sorted(residuals.items()):
        misses = sum(abs(x / y - 1) > 0.3 for (x, y), *_ in rows)
        out.append(f"| {label} | {len(rows)} | " + " | ".join(map(error, zip(*rows))) + f" | {misses} |")
    out.extend(
        [
            "",
            "均衡组为单路由，偏斜组为同图五路由。分布和重放方式存在混杂。见[固定路由与轮换路由对照](moe_imbalance.md)。",
        ]
    )
    tiles = "，".join(
        f"{version} 的 W13 分块为 " + "、".join(f"{k}（{v} 行）" for k, v in c.items())
        for version, c in counts.items()
    )
    out.extend(
        [
            "",
            f"在 192 子集中，{tiles}。耗时比按 B300 / B200 计算，等速基线固定为 1。归档没有确认 B300 的实际签名和 SM 配置。这里不能作为迁移达标证据，完整归档结果仍以[跨芯片表](transfer.md)为准。",
            "",
        ]
    )


def main():
    data = read(RAW / "paths.json.gz")
    if sha256(PAIRS.read_bytes()).hexdigest() != data["paired_sha256"]:
        raise ValueError("paired archive changed")
    paired = read(PAIRS)
    out = ["# MoE 执行路径审计", ""]
    controls(out, data["controls"], paired)
    replay(out, data["controls"])
    versions(out, data["panels"], paired)
    transfer(out, data["panels"], paired)
    oracle = data["oracle"]["rows"]
    out.extend(
        [
            "## vLLM 0.32 后端选择",
            "",
            "配置查询覆盖 TP1，DP=EP，EP 取 1、8、64 中能整除专家数的值。只调用选择器，未启动多卡通信。每格按配置计数，不能据此推断实际流量或内核命中率。",
            "",
            "| 路由配置 | 传输 | Monolithic | Modular | 选择失败 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    groups = defaultdict(Counter)
    for r in oracle:
        groups[r["model"], r["transport"]][r.get("implementation")] += 1
    for (m, t), c in sorted(groups.items()):
        out.append(f"| {m} | {t} | {c['monolithic']} | {c['modular']} | {c[None]} |")
    out.extend(
        [
            "",
            "Qwen3-Coder 的 EP1 配置中，BF16、静态 FP8、Block FP8 与 NVFP4 选 TRTLLM Monolithic，动态逐张量 FP8 选 Triton Modular。EP8 使用 allgather_reducescatter 时，Qwen3-Coder 的 NVFP4 转为 TRTLLM Modular。选择失败的配置和库外实现不能回退到静态 FP8。逐条选择和异常保存在 data/raw/b200/moe/paths.json.gz 的 oracle 中。",
        ]
    )
    Path("reports/moe_paths.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
