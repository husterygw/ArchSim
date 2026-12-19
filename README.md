# ArchSim

ArchSim 在 CPU 上预测单个 rank 上一次 GEMM、Attention、MoE、归一化、逐元素或 Embedding 调用。B200 使用预先校准的参数。B300、DV100P 和 DV105 通过目标硬件规格重新计算资源供给与任务分配。输入应描述实际调用边界和精度。

校准和 GPU 探针均在本仓库内运行，无需把三个原算子工程放在相邻目录。用 `python -m harness.calibrate --out outputs/b200` 可从留存的测量和组件数据生成独立配置。只做预测时无需校准或 GPU。详见[校准与复现](docs/calibration.md)。

已为 A800、H200 和 RTX PRO 6000 预留设备与校准目录，这些设备暂未开放预测。参见[架构与设备支持表](arch_sim/hardware/arch/README.md)和[多架构目录](docs/architecture.md#多架构目录)。

架构与设备分开管理。以 B200 为例，[SM100 架构](arch_sim/hardware/arch/sm100)定义合法的指令与资源分配，[设备规格](configs/devices/b200/device.json)提供 SM 数、容量和峰值，[算子配方](arch_sim/operators/common/recipes/sm100/catalog.py)选择执行模板，[校准配置](profiles/sm100/b200)提供实际服务速率。B300 和 DV 情景在这些源配方的适用条件下重新计算目标资源供给。

## 安装与使用

在工程根目录运行 `python -m pip install .`。Python 3.10 及以上配合 NumPy 即可使用轻量接口。运行时从安装包读取设备规格、分派表和固化参数。仓库内的测量与校准工具供开发和验收使用。

| 单算子 | 推荐输入 | B200 验收 | 已知限制 |
|---|---|---|---|
| [GEMM](docs/gemm.md) | 本地 M、N、K、精度 | [四种精度各 35,742 个形状](reports/gemm.md)，各组 P50 < 15%、P90 < 30% | 未记录的 BF16 形状按成本推断调度 |
| [Attention](docs/attention.md) | 系列、阶段、本地头数、请求长度和边界 | [图内确认集](reports/attention_series.md) 1,920 条，P50 / P90 为 6.72% / 17.51% | 29/30 组通过。未捕获 Prefill、V4 HCA 与上下文整层另有边界限制 |
| [MoE](docs/moe.md) | 全局形状、精度、TP、EP、rank 和本地分布 | [五种精度共 600 条](reports/moe_general.md)，P50 / P90 为 5.34% / 14.58% | 只计本地专家执行，不含通信与跨卡等待 |

上表按各自的计时边界验收。B300 两种配置使用归档配对进行诊断，部分分支误差较大。DV100P 和 DV105 只有规格情景。[迁移范围](docs/transfer.md)与 [420 个冻结用例的参数审计](reports/parameters.md)分开报告。

## 只取耗时

在每个模拟 worker 初始化时创建一个 `ArchSim` 实例，后续传入单个 rank 的实际形状，返回 GPU 预测耗时，单位为秒。配置与路由表随安装包发布。

```python
from arch_sim import ArchSim

sim = ArchSim("b200")
decode_s = sim.gemm(1, 4096, 4096)
latency_s = sim.gemm(128, 4096, 7168, dtype="fp8")
attention_s = sim.attention(
    family="msa", phase="decode", boundary="module", batch_size=2,
    q_len=1, past_len=4096, q_heads=64, kv_heads=4, projection_dtype="fp8_block",
)
norm_s = sim.norm(128, 7168, residual=True)
moe_s = sim.moe(
    num_tokens=64, hidden_size=4096, intermediate_size=1536,
    global_num_experts=128, topk=8, dtype="bf16", distribution="balanced",
)

target = ArchSim("dv105", scenario=True)
target_s = target.gemm(128, 4096, 7168, dtype="fp8")
```

参见[轻量接口与接入示例](docs/latency.md)和[五种设备配置的 CPU 调用开销](reports/latency.md)。

## 完整诊断示例

在工程根目录执行，Python 需要 3.10 或更新版本。日常预测仅需要 NumPy 和运行包。完整诊断接口使用显式的配置路径，在工程外调用时可提供配置文件的绝对路径，并保留完整的配置目录。发布配置和离线重建目录都自带 `services.json`。优先读取配置目录内的共享服务，旧目录缺少该文件时可使用包内副本。

```bash
python -m pip install -e '.[test]'
P=profiles/sm100/b200
archsim predict --problem configs/workloads/production_gemm.json --profile "$P/common/production.json" --solver exact_fast
archsim predict --problem configs/workloads/attention_mla_module_decode.json --profile "$P/attention/production.json"
archsim predict --problem configs/workloads/moe_nvfp4.json --profile "$P/moe/nvfp4.json"
archsim predict-target --problem configs/workloads/fp8_block.json --source-profile "$P/gemm/fp8_block.json" --target b300_148 --scenario
```

首例为 BF16、M=1792、N=2560、K=5120，提供了实测 NVJet kernel 名。B200 的 `latency_us` 约为 32.84，`parameter_count` 为 10。先检查 `status`，只有 `estimated` 才有可用预测。`missing_evidence` 表示缺少分派或校准依据，`unsupported` 表示超出执行范围，`invalid` 表示输入或配置不合法。

| 调用 | 输入示例，位于 configs/workloads | 配置，位于 profiles/sm100/b200 |
|---|---|---|
| BF16 通用算子 | vector_norm.json | common/vector.json |
| 固定 BF16 模板 | gemm.json、attention.json、moe.json | common/fixed.json |
| BF16 库、稀疏 DSA、专家 | production_gemm.json、production_dsa.json、production_moe.json | common/production.json |
| 低精度 Linear | fp8.json、fp8_block.json、nvfp4.json | gemm/同名文件 |
| Dense、MLA、DSA 和 MiniMax M3 MSA Worker | attention_dense_bf16_core.json、attention_mla_module_decode.json、msa_module.json | attention/production.json |
| DeepSeek V4、V4.1、GDN、KDA | family_v4.json、family_v41.json、family_gdn_chunk.json、family_kda_chunk.json | attention/layer.json |
| 低精度 MoE | moe_fp8.json、moe_fp8_block.json、moe_nvfp4.json、moe_mxfp4_mxfp8.json | moe/去掉 moe_ 前缀的同名文件 |

## 读懂模型和结果

先读[执行架构](docs/architecture.md)，再按需查看 [GEMM](docs/gemm.md)、[Attention](docs/attention.md)、[MoE](docs/moe.md)、[校准与复现](docs/calibration.md)和[跨芯片迁移](docs/transfer.md)。

- [通用算子原理与接口](docs/vector.md)和[实测对照](reports/vector.md)覆盖归一化、旋转编码、激活、门控、加法和查表。接入前请核对 [vLLM 融合边界](docs/fusion.md)。
- [Attention 分系列实测](reports/attention_series.md)区分新采样本、未捕获步骤和历史回放。[形状覆盖与迁移诊断](reports/attention_shapes.md)列出各设备的覆盖及归档误差。
- [GDN 和 KDA 状态解码](reports/state_decode.md)覆盖主核、整层和状态读写实测，另列 GQA 驱逐对照。
- [Paged GQA 与 MLA 解码](reports/decode.md)覆盖逐块流水线、缓存驱逐对照与整层实测。
- [低精度 MLA prefill 验证](reports/mla_prefill.md)列出两种投影精度的独立样本、调度核对和误差分解。
- [B200 校准频率审计](reports/frequency.md)记录历史频率证据、独立微基准复测和同卡验证。
- [GEMM 四精度验收](reports/gemm.md)分开报告 35,742 个本地形状、新采集的两批形状、BF16 调度命中率、固定路径干预及 B300 迁移。
- [本地 B200 实测对照](reports/accuracy.md)按边界、精度和执行分支分别计算 P50 与 P90。
- [Attention 目标派发验证](reports/selection.md)列出跨设备配方变化、资源限制和 B200 本机复测结果。
- [Attention 资源模型](docs/attention.md)和[分卡验证](reports/attention_resources.md)区分固定参数、独立微基准和真实 vLLM worker 的计时边界。
- [参数报告](reports/parameters.md)区分全局存储量、单次调用和敏感性，附有单次 MoE 内部的重叠观测。
- [MoE 通用分派与迁移](reports/moe_general.md)覆盖全局 TP 与 EP 分片、本地接口、五精度实测、自动选核和 B300 配对验证。
- [MoE 自动选核](reports/moe_auto.md)列出五种精度的实测命中率、误差、分区限制和归档形状覆盖。
- [MoE 执行路径审计](reports/moe_paths.md)对比 vLLM 模块、专家入口、Worker 调优和跨版本回放。
- [低精度 MoE 负载验证](reports/moe_imbalance.md)涵盖四种精度的均衡与偏斜路由、图内工作区和硬件计数器。
- [MoE 资源验收](reports/moe_resources.md)分别报告自动分派、已知签名、逐 Cluster 对照和固定 BF16 调度干预。
- [跨芯片对照](reports/transfer.md)使用独立归档，保留两种 B300 情景及其误差。[采集协议核验](reports/protocols.md)区分原有配对与同期归档。DV 暂无实测。

### 微架构详解

[统一架构](docs/ArchSim_V1_Unified_Microarchitecture_Code_Aligned.md)说明输入、求解与状态契约。按需阅读各算子的详细模型。

| 算子 | Markdown | 离线 HTML |
|---|---|---|
| GEMM | [建模原理](docs/ArchSim_GEMM_Microarchitecture_Modeling_Detailed.md) | [图文版](docs/ArchSim_GEMM_Microarchitecture_Modeling_Detailed.html) |
| Attention | [建模原理](docs/ArchSim_Attention_Microarchitecture_Modeling_Detailed.md) | [图文版](docs/ArchSim_Attention_Microarchitecture_Modeling_Detailed.html) |
| MoE | [建模原理](docs/ArchSim_MoE_Microarchitecture_Modeling_Detailed.md) | [图文版](docs/ArchSim_MoE_Microarchitecture_Modeling_Detailed.html) |

## 工程文件

运行时使用 `arch_sim/`、`configs/` 和 `profiles/`。校准与验证使用 `microbench/`、`harness/` 和 `data/`。已发布的结果位于 `reports/`。本地生成的 `outputs/` 不参与预测和离线复现。新测量在核验、归档之前应保留原始文件和时钟记录，详见[频率采集与归档](docs/calibration.md#频率采集与归档)。

## 检查工程

```bash
python -m harness.release
python -m harness.calibrate
python -m pytest -q
python -m harness.validate --workers 4
python -m harness.benchmark --repeat 1
python -m harness.benchmark.latency --target b200 --repeat 5
```

`harness.validate` 会在 `outputs/audit` 生成逐例报告。`harness.benchmark` 以毫秒报告完整调用开销，`harness.benchmark.latency` 以微秒报告轻量调用开销。可选 C++ 加速需要支持协程的 C++20 编译器和 pybind11。本机默认 GCC 10 无法直接编译，已用 GCC 11 验证。未安装扩展时 `exact_fast` 自动使用 Python。

```bash
python -m pip install pybind11
CXX=g++-11 ARCHSIM_BUILD_NATIVE=1 python setup.py build_ext --inplace
python -m pytest -q
ARCHSIM_DISABLE_NATIVE=1 python -m pytest -q
```
