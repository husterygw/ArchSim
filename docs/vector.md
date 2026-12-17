# BF16 通用算子

一次调用描述一个 rank 上的一段独立 GPU 工作。常驻接口返回预测秒数。归一化、旋转编码、逐元素变换和查表共用同一套资源服务。推理框架决定调用顺序、分片和通信。接入时先按[实际融合边界](fusion.md)选择调用，避免为同一段 GPU 工作重复计时。

## 如何调用

```python
from arch_sim import ArchSim

sim = ArchSim("b200")
norm_s = sim.norm(128, 7168, residual=True)
gemma_s = sim.norm(128, 4096, residual=True, gemma=True)
qk_s = sim.qk_norm_rope(128, 32, 2, 256, 64, copy_gate=True)
rope_s = sim.elementwise("rope", 128, q_heads=64, kv_heads=8,
                         head_dim=128, rope_dim=128)
act_s = sim.elementwise("silu_mul", 128, 18432)
custom_s = sim.elementwise("silu_mul", 128, 18432, backend="vllm_c")
lookup_s = sim.embedding(128, 7168, 129280, unique_tokens=96)
```

| 入口 | 执行边界 |
|---|---|
| `norm(rows, width, residual=False, gemma=False)` | 一次 RMSNorm。残差模式输出归一化结果和相加后的残差。Gemma 使用带偏移的权重。四种组合调用编译后的 vLLM 原生 IR |
| `qk_norm_rope(tokens, q_heads, kv_heads, head_dim, rope_dim, copy_gate=False)` | 无 Gate 使用打包 QKV 的原位全旋转路径，当前支持头维 128。带 Gate 使用单独的 Triton 融合路径，可部分旋转并复制原始 Gate，后面的 Sigmoid 由调用者按实际融合边界处理 |
| `elementwise("rope", rows, ...)` | 传本地 Q 头数、KV 头数、头维和旋转维。编译版按 Q、K 两次启动累计，显式 CUDA 版原位更新。仅有总宽度无法确定头几何 |
| `elementwise(kind, rows, width)` | width 为输出宽度。支持 silu_mul、silu_mul_clamp、swiglu_oai、situ_mul、sigmoid_mul、sigmoid_broadcast_mul 和 add。广播门控每行只读一个权重 |
| `embedding(tokens, hidden_size, vocab_size, unique_tokens=None)` | 本地 BF16 词表查找，索引为 int64。默认不同索引数为 Token 数与词表大小的较小值。独立计入词表驻留容量与实际访问量，不计 TP 通信 |

RoPE 和四种激活默认选择 `backend="inductor"`，显式启用 vLLM 自定义算子时使用 `backend="vllm_c"`。SiTU 使用两个参数 4 和 25，SwiGLU OAI 使用 1.702 和 7，Clamp 上限为 7。Add 使用 ATen，Sigmoid 门控使用编译表达式。测试包含独立调用和已知的算子内融合。实际 worker 可能跨算子融合。已包含在 Attention 模块或 MoE 内的 RoPE、激活、量化等工作不得再次相加。

完整诊断使用 `ProblemSpec`，`kind` 可选 `normalization`、`elementwise`、`embedding`，边界为 `kernel`。工作负载使用 `op` 区分具体操作，行数统一叫 `rows`，Embedding 的隐藏维度叫 `width`。参考 [JSON 示例](../configs/workloads/vector_norm.json)。

```bash
P=profiles/sm100/b200/common/vector.json
Q=configs/workloads/vector_norm.json
python -m arch_sim.cli predict --problem "$Q" --profile "$P" --trace full --sensitivity
python -m arch_sim.cli predict-target --problem "$Q" --source-profile "$P" --target dv105 --scenario
```

## 从数据到耗时

独立 Add 只需要启动和访存。对于连续 BF16 张量，两个输入加一个输出共传输约 `6 × rows × width` 字节。预热后，模型按下面的公式估计耗时。

```text
T_add = launch_us + max(L2 字节 / l2, HBM 字节 / hbm)
```

当数据驻留在 L2 时，第二项中的 HBM 时间为零，无需读取外存速率。以 B200、128 行、宽度 4096 为例，3 MiB 流量仅使用启动和 L2 两项，预测为 1.644 µs。行数增至 8192 后用到第三项 HBM 速率，预测为 33.725 µs。若加法已并入下一次归一化，两种情况都只调用一次 `norm(..., residual=True)`。

以 128 行、宽度 7168 的 Add RMSNorm 为例。每个 BF16 元素占 2 字节。读取激活和残差共 3,670,016 字节，另读 14,336 字节权重。计算先逐元素相加，再按行求平方和，通过 Warp 内交换和跨 Warp 归并得到行均值。每行执行一次倒平方根，再逐元素缩放。两个结果共写回 3,670,016 字节。实测的独立编译调用返回不同的输出缓冲区。非持久归约在输出阶段还会重新加载输入，模型将其列入额外缓存流量。

```mermaid
flowchart LR
    A[本地形状与后端] --> B[SM100 配方]
    B --> C[张量布局及读写量]
    B --> D[CTA 网格与资源占用]
    B --> E[存在指令槽位估计的专用路径]
    B --> Z[归约和特殊函数计数仅供诊断]
    C --> F[LDST / L2 / HBM]
    D --> G[发射 / 驻留 / 分波]
    E --> H[指令槽位数 / 全芯片指令供给]
    F --> I[稳态服务时间取最大值]
    G --> I
    H --> I
    J[图内启动和首轮依赖] --> K[统一事件引擎]
    I --> K
    K --> L[耗时及资源敏感性]
```

1. [公共工作量](../arch_sim/operators/common/vector.py)保存逻辑张量、输出别名、读写量、索引、归约和指令需求。布局相关的发射槽位是按本机二进制的循环、向量宽度与主要分支估算的工作量，包含近似项，不能视作逐指令追踪。
2. [SM100 配方](../arch_sim/operators/common/recipes/sm100/vector.py)结合线程、Warp、寄存器分配上限计算每个 SM 的驻留 CTA 数。活跃 SM 数至多等于网格 CTA 数。仅当配方给出指令槽位需求时才计算指令吞吐上限。归约、倒平方根、指数、Warp 交换和同步保留工作量统计，均不单独计时。块级共享内存、编译器调度和尾波在这里采用聚合近似。
3. 读写按 32 字节扇区向上取整。预热且重复使用相同缓冲区时，沿用公共缓存压力模型。工作集在半个 L2 容量以内按驻留估算，超过整个 L2 按流式估算，中间线性过渡。Embedding 重复索引降低外存工作集。带 Gate 的 QK 路径沿 Token 维跨行读取并分两路写出，使用独立测得的跨步吞吐。
4. 整体耗时等于启动、首轮串行依赖和稳态资源时间最大值之和。两次启动的编译 RoPE 将网格合并统计。参考求解使用公共事件引擎，快速求解使用同一个阶段图。返回的 `bottleneck` 和 `counterfactuals` 表示模型判断与敏感性，未做硬件瓶颈干预验收。

## 参数与迁移

[固化配置](../profiles/sm100/b200/common/vector.json)有 8 个共享物理量。下表按单次预测实际读取的不同校准项计数。

| 调用 | 校准项数 | 在启动与 L2 之外可能用到的服务 |
|---|---:|---|
| Add | 2～3 | 连续 HBM |
| Embedding | 3～4 | 索引依赖、连续 HBM |
| Inductor 激活、门控和 RoPE | 3～4 | CTA 发射、连续 HBM |
| RMSNorm 系列 | 4～6 | CTA 发射、行读写、宽行依赖、连续 HBM |
| 融合 QK Norm 与 RoPE | 5～6 | CTA 发射、行读写。无 Gate 用指令供给和连续 HBM，带 Gate 用依赖间隔和跨步 HBM |
| 显式 CUDA 激活和 RoPE | 6～7 | CTA 发射、行读写、依赖、指令供给、连续 HBM |

两种外存服务按访问模式互斥使用。下表中的速率均由[独立微基准](../microbench/primitives/sm100/vector.cu)导出。启动包含小规模图内内存访问的固定成本。

| 参数 | 含义 | 同架构迁移 |
|---|---|---|
| launch_us | 图内单次启动基线 | 相同软件协议下固定 |
| dependent_us、row_us | 依赖读间隔、单块 32 KiB 读写迭代时间 | 按单 SM 标量吞吐比例反向缩放 |
| cta_per_sm | 每 SM 每微秒 CTA 发射量 | 按单 SM 标量速率缩放 |
| alu | 每 SM 每微秒 FP32 指令供给，近似专用路径的槽位速率 | 按单 SM 标量速率缩放 |
| l2 | 聚合缓存字节吞吐 | 以整芯片标量吞吐比近似，容量由目标设备决定 |
| hbm、strided | 连续与跨步流量的有效外存字节吞吐 | 保留各自效率，按目标 HBM 带宽缩放 |

7 种操作的 60 条编译调度记录共用 8 组布局。它们记录块大小、线程和寄存器数量，不包含耗时。校准项数不含这些元数据、硬件规格和配方内的指令工作量常数。对于未记录的编译宽度，使用通用网格估算，诊断输出 `geometry.dispatch=inferred`。记录命中只说明使用了源平台的网格，目标平台的编译选择仍需实测。B300 的两种 SM 配置及 DV100P、DV105 均为情景预测。

## 验证与复现

[实测报告](../reports/vector.md)包含 6,817 次对照。主集、补充集、首轮留出集共 5,189 次，用于评估精简方案。新增 1,628 次使用 11 种此前未测的行数，模型宽度仍来自同一批配置。计时基于独立 BF16 调用，覆盖 Token 数 1～8192 以及 TP1、2、4、8 的代表性本地宽度和头数。冷缓存、完整模型前向、实际多卡同步及不同软件版本需要另行验证。

```bash
python -m harness.calibrate
python -m harness.validate.vector
```

CPU 回放只读取本仓库的证据，默认报告写入 outputs/vector/report.md。新采集时在空闲 B200 上运行以下命令。采集工具默认使用已冻结的模型维度，可通过 `--models ../llminfersim/examples/models` 显式重新提取。CUPTI 仅用于独立采集启动信息。每组计时捕获 16 次调用，重复回放 6 次，共测 5 组。新样本先保存在输出目录，核对协议后再决定是否发布。

```bash
D=outputs/vector-capture
mkdir -p "$D/raw"
nvcc -O3 -arch=sm_100a -std=c++17 microbench/primitives/sm100/vector.cu -o "$D/probe"
"$D/probe" > "$D/raw/primitives.csv"
for split in main holdout blind audit; do
    flags=()
    if [ "$split" != main ]; then flags=("--$split"); fi
    python -m microbench.recipes.vector --out "$D/$split" "${flags[@]}"
    python -m microbench.recipes.vector --out "$D/$split-compiled" --inductor "${flags[@]}"
done
python -m microbench.recipes.vector_trace "$D/main"
python -m microbench.recipes.vector_trace "$D/main-compiled"
python -m microbench.recipes.vector_bundle "$D" "$D/raw"
python -m microbench.recipes.vector_fusion "$D/raw/fusion.json"
```

## 精简前后的预测变化

在完全相同的 5,189 个原始输入上，对每个设备比较精简前后预测值，变化率为 `abs(新耗时 / 原耗时 - 1)`。首轮留出集对 B200 实测的 P50 / P90 由 7.02% / 20.73% 变为 6.98% / 20.84%。本轮删除了特殊函数、Warp 交换和块级同步三项独立速率，并缩小普通逐元素操作使用的资源集合。下表仅反映预测变化，迁移设备的准确度仍需实测。

| 设备 | 变化 P50 | 变化 P90 | 最大变化 | 超过 10% 的样本 |
|---|---:|---:|---:|---:|
| B200 | 0% | 0% | 8.04% | 0 |
| B300 148 SM | 0% | 0% | 8.04% | 0 |
| B300 160 SM | 0% | 0.05% | 8.09% | 0 |
| DV100P | 0% | 0% | 8.43% | 0 |
| DV105 | 0% | 0% | 8.43% | 0 |
