"""Replay archive inputs with automatic dispatch; endpoints are diagnostic only."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from arch_sim import ArchSim
from microbench.recipes.attention.series_evidence import SHAPES, read

from .routes import TARGETS


def dtype(value):
    return "bf16" if value == "bfloat16" else value


def shape(name, r):
    op = r["kernel_source"]
    if name in ("gdn", "kda"):
        # A convolution-only or gate-only timing is not a state update.
        if op not in (
            "chunk_gated_delta_rule_triton",
            "fused_recurrent_gated_delta_rule_packed_decode",
            "flashkda_fwd",
            "fused_kda_decode",
            "fused_recurrent_kda",
        ):
            return None
        phase = {"context": "prefill", "generation": "decode", "verify": "speculative"}[r["phase"]]
        args = {
            "family": name,
            "phase": phase,
            "batch_size": r["batch_size"],
            "q_len": r["seq_len"],
            "past_len": int(phase != "prefill"),
            "heads": r["num_v_heads"],
        }
        if phase == "speculative":
            args["draft_tokens"] = r["seq_len"] - 1
        return args
    if "generation" not in name and "context" not in name:
        return None
    family = "dense" if name.endswith("_attention") else name.split("_")[0]
    decode = "generation" in name
    past = r["step"] - int(decode and family in ("mla", "dsa"))
    phase = "decode" if decode else "chunk" if past else "prefill"
    args = {
        "phase": phase,
        "batch_size": r["batch_size"],
        "q_len": r["isl"],
        "past_len": past,
        "q_heads": r["num_heads"],
    }
    if family == "dsv4":
        if phase != "decode" or args["q_heads"] != 64 or args["batch_size"] > 128 or past > 8190:
            return None
        return dict(
            args,
            family="deepseek_v4",
            boundary="module",
            variant=name.split("_")[1],
            projection_dtype=r["gemm_type"],
        )
    args.update(family=family, kv_dtype=dtype(r["kv_cache_dtype"]))
    if family == "dense":
        return dict(
            args, kv_heads=r["num_key_value_heads"], head_dim=r["head_dim"], window_size=r["window_size"]
        )
    args.update(boundary="module", projection_dtype=dtype(r["gemm_type"]), tp=r["tp_size"])
    if family == "mla":
        args["prefill_compute_dtype"] = dtype(r["mla_dtype"])
    return args


def evaluate(target):
    sim = ArchSim(target, scenario=True, cache_size=0)
    result = {}
    for panel in read(SHAPES):
        name = panel["name"]
        causes = Counter()
        errors = []
        for row in panel["rows"]:
            args = shape(name, dict(zip(panel["columns"], row[:-2], strict=True)))
            if not args:
                causes["boundary"] += 1
                continue
            try:
                pred = sim.attention(**args) * 1e6
            except ValueError as exc:
                causes[str(exc)] += 1
                continue
            actual = row[-2] if target == "b200" else row[-1] if target.startswith("b300") else None
            if actual and args["family"] in ("msa", "mla", "dsa"):
                errors.append(100 * abs(pred / actual - 1))
        result[name] = (
            len(panel["rows"]),
            len(panel["rows"]) - sum(causes.values()),
            dict(causes),
            (len(errors), *np.percentile(errors, [50, 90])) if errors else None,
        )
    return result


def main():
    with ProcessPoolExecutor(len(TARGETS)) as pool:
        panels = dict(zip(TARGETS, pool.map(evaluate, TARGETS), strict=True))
    lines = [
        "# Attention 跨设备形状回放",
        "",
        "输入来自 ops_simu 的 Attention、MLA、MSA、GDN、KDA，以及 AIConfigurator 的稀疏注意力表。分母是 B200 归档行数。使用本地头数和真实边界调用公开接口，目标设备重算供给和容量。表中显示可返回耗时的行数。覆盖率不代表精度。",
        "",
        "| 输入 | 总行数 | " + " | ".join(TARGETS) + " |",
        "|---|---:|" + "---:|" * len(TARGETS),
    ]
    for name, (total, *_) in panels["b200"].items():
        lines.append(f"| {name} | {total} | " + " | ".join(str(panels[k][name][1]) for k in TARGETS) + " |")
    lines += [
        "",
        "## 归档对照",
        "",
        "仅比较可配对的 MLA、DSA 和 MSA 模块。旧版接口、并行、缓存和图捕获协议可能不同。B300 同时列两种 SM 假设，DV 无实测。每列为数量及绝对百分比误差 P50 / P90。",
        "",
        "| 模块 | B200 | B300 148 | B300 160 |",
        "|---|---:|---:|---:|",
    ]
    for name, (_, _, _, errors) in panels["b200"].items():
        if errors:
            cells = []
            for target in TARGETS[:3]:
                err = panels[target][name][3]
                cells.append(f"{err[0]} · {err[1]:.2f}% / {err[2]:.2f}%" if err else "—")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 未覆盖行",
        "",
        "boundary 包含独立辅助内核、没有整层模型的 V4 上下文和超出 V4 模板的形状。GDN 与 KDA 只映射对应的状态计算，不把独立卷积计入模块。",
    ]
    groups = defaultdict(list)
    for device, tables in panels.items():
        for name, (_, _, reasons, _) in tables.items():
            for reason, n in reasons.items():
                groups[name, reason, n].append(device)
    for (name, reason, n), devices in groups.items():
        lines.append(f"- {name} · {', '.join(devices)} · {n} · {reason}")
    Path("reports/attention_shapes.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
