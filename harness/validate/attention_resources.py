"""CPU replay of reserved vLLM worker and packed measurements. Never used in calibration."""

from collections import defaultdict
from pathlib import Path
from statistics import median

from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.attention.recipes.sm100.families.compile import compile_work
from arch_sim.operators.attention.recipes.sm100.worker import lower
from arch_sim.registry import problem

from .accuracy import read, table
from .routes import path


def requests(b, q, p):
    return [{"id": str(i), "query_tokens": q, "past_tokens": p} for i in range(b)]


def mla_query(case):
    return problem(
        {
            "kind": "attention",
            "boundary": "module",
            "precision": "bf16",
            "workload": {
                "family": "mla",
                "execution": "vllm_worker",
                "page_size": 32,
                "kv_dtype": case["cache"],
                "projection_dtype": case["gemm"],
                "prefill_compute_dtype": case["compute"],
                "phase": "decode" if case["phase"] == "generation" else "prefill",
                "requests": requests(case["b"], case["q"], case["p"]),
            },
        }
    )


def mla(rows):
    p = inspect(path("attention/production"))
    groups = defaultdict(list)
    for row in rows:
        case, samples = row["case"], row["samples"]
        if len(samples) != 3 or row["vllm"] != "0.32.0" or row["cudagraph_mode"] != "FULL_AND_PIECEWISE":
            raise ValueError("unexpected worker protocol")
        program = lower(mla_query(case), p, source_spec())
        main = []
        for sample in samples:
            if sample["backend"] != program.info["backend"]:
                raise ValueError("MLA backend mismatch")
            (kernel,) = [
                e
                for e in sample["timeline"]
                if "fmhaSm" in e["kernel"] or "flashattentionforward" in e["kernel"].lower()
            ]
            if program.phase == "decode":
                name = kernel["kernel"]
                mode = (
                    "separate"
                    if "GmemSep" in name
                    else "internal_split_v"
                    if "HVPerCta256" in name
                    else "internal_full_v"
                )
                if mode != program.info["core_mode"] or ("QkvE4m3" in name) != (case["cache"] == "fp8"):
                    raise ValueError("MLA dispatch mismatch")
            main.append(kernel["duration_us"])
        label = f"GPU{row['index']} {program.phase}"
        (core,) = [s["us"] for s in program.stages if s["kind"] == "core"]
        groups[label + " 主核"].append((core, median(main)))
        groups[label + " 整层"].append((program.us, median(s["busy_us"] for s in samples)))
    if len(rows) != 48:
        raise ValueError("incomplete MLA campaign")
    return groups


def gdn(rows):
    p = inspect(path("attention/layer"))
    base = source_spec()
    groups = defaultdict(list)
    notes = []
    for row in rows:
        gpu = row["gpu"]
        warp, packed = row["warp"], row["packed"]
        if warp["uuid"] != packed["device"]["uuid"] or packed["device"]["vllm"] != "0.32.0":
            raise ValueError("probe and validation must use the same GPU")
        times = warp["samples_us"]
        step = (median(times["3"]) - median(times["1"])) / 16
        ratio = p["delta"]["recurrent_warp"]["sm_issue_us"] / step
        adjusted = dict(base, scalar_flops_s=base["scalar_flops_s"] * ratio)
        notes.append(f"GPU{gpu} 的独立单 warp 发射间隔为 {step:.4f} µs，推导出的相对速率为 {ratio:.3f}。")

        def compare(b, cache, actual, gpu=gpu, adjusted=adjusted):
            w = {
                "family": "gdn",
                "phase": "decode",
                "cache": cache,
                "requests": requests(b, 1, 64),
                "execution": "vllm_worker" if cache == "worker" else "prepared",
            }
            for label, device in (("固定", base), ("独立探针", adjusted)):
                pred = compile_work(w, "core", p, base, device)[0]
                groups[f"GPU{gpu} {cache} {label}"].append((pred["latency_us"], actual))

        if len(row["workers"]) != 11 or len(packed["rows"]) != 36:
            raise ValueError("incomplete GDN campaign")
        for data in row["workers"]:
            b = data["case"]["b"]
            for e in data["samples"]:
                launch = e["launch"]
                if (
                    "packed_decode_kernel" not in e["kernel"]
                    or launch["grid"] != [4, 32 * b, 1]
                    or launch["block"] != [32, 1, 1]
                    or launch["registers per thread"] != 211
                ):
                    raise ValueError("unexpected packed dispatch")
            compare(b, "worker", median(e["duration_us"] for e in data["samples"]))
        for data in packed["rows"]:
            compare(data["batch"], data["cache"], median(data["samples_us"]))
    return groups, notes


def report():
    doc = read("data/raw/b200/validation/attention_resources.json.gz")
    groups, notes = gdn(doc["gdn"])
    counters = ["| B | 缓存 | DRAM 读 MiB | DRAM 写 MiB | L2 查询 MiB |", "|---:|---|---:|---:|---:|"]
    for row in doc["counters"]:
        if row["batch"] in (16, 32, 48, 64):
            counters.append(
                f"| {row['batch']} | {row['cache']} | {row['dram__bytes_read.sum'] / 2**20:.2f} | {row['dram__bytes_write.sum'] / 2**20:.2f} | {row['lts__t_sectors.sum'] / 2**15:.2f} |"
            )
    text = f"""# Attention 资源验证

本地 B200，vLLM 0.32.0，单层 dummy 权重，TP1。表格为逐形状绝对百分比误差，分别统计设备和计时边界。不同卡上的相同形状不合并。这批数据不参与发布参数生成。

## GDN 单 token 解码

FP32 状态，32 个值头，维度 128，每个 CTA 一个 warp、32 行，每 SM 最多驻留 8 个 CTA。worker 走 Qwen3.5 真实推理，取三次 packed 主核的中位数。独立 CUDA Graph 测试取 31 次主核中位数，排除状态轮换、预热和清缓存操作。B=12 仅在独立测量中使用。

{"".join(notes)}

固定列使用发布参数。独立探针列只用同卡的合成 warp 测量对每 SM 的标量供给做情景干预，L2 沿用相同比例的假设。HBM 和设备规格表保持不变。该干预不能证明差异完全来自时钟。

{table(groups)}

## GPU2 硬件计数

Nsight Compute 采用应用级重放，关闭缓存和时钟控制。每行一次采样，L2 查询按 32 B 扇区折算，包含读、写和额外查询。模型的 L2 流量指有效载荷，带宽探针也使用有效载荷。冷缓存下，测量窗口结束时脏行可能尚未写回。计数与计时分开采集。

{chr(10).join(counters)}

## MLA

使用 DeepSeek V3 的单层 worker，按三个解码形状与三个预填充形状，交叉 BF16/BF16、Block FP8/FP8、Block FP8/BF16、NVFP4/BF16 四种投影和 KV 组合。预填充的计算精度为 BF16。每个输入重复三次。主核只统计 attention 主 kernel，外部归约单列在模型中。整层取输入投影到输出投影的 GPU 忙碌区间并集。这里的主核是整层内的主核，与独立 core 的缓存条件不同。

{table(mla(doc["mla"]))}
"""
    Path("reports/attention_resources.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    report()
