# GEMM

`M × K` 激活与按 TN 约定存放的 `N × K` 权重生成 `M × N` 输出，逻辑工作量为 `2MNK`。满 tile 发射、边缘掩码、量化和补齐会改变实际成本。

```text
HBM ⇄ L2 ──TMA / copy──▶ SMEM 多级缓冲 ──就绪屏障──▶ Tensor Core
                             ▲                           │
                             └────消费完成后复用槽位──────┤
                                                        ▼
HBM ◀── L2 ◀── 输出写回 ◀── epilogue / 转换 ◀── TMEM 累加
```

固定 BF16 路径根据块数、每 SM 资源上限、复制首包等待、MMA 发射和读出成本推进事件。双缓冲与三缓冲的差别在于下一个数据块能提前多少轮进入 SMEM，以及增加的缓冲对驻留数的影响。上图描述 SM100 的主要数据流，专用库路径会把其中部分操作合并为一个服务时间。

## 输入和分派

输入是单个 rank 完成并行切分后的局部形状。默认模拟无 bias 的六权重 CUDA Graph。权重已经量化，低精度输入的在线量化包含在时延中。模型没有计入跨卡通信、模型调度或首次编译。

```python
from arch_sim import ArchSim

sim = ArchSim("b200")
seconds = sim.gemm(1, 4096, 4096)
block_seconds = sim.gemm(128, 4096, 7168, dtype="fp8_block")
target = ArchSim("b300_160", scenario=True)
fixed_s = target.gemm(128, 4096, 7168, strategy="source_fixed")
search_s = target.gemm(128, 4096, 7168, strategy="search")
```

| BF16 模式 | 选核依据 |
|---|---|
| `auto` | 默认使用 B200 调度记录。缺少记录时按设备供给估算候选耗时 |
| `strict` | 必须有可用的精确 B200 调度记录，否则返回缺证据 |
| `source_fixed` | 源端决定模板，目标重新计算供给和波次 |
| `search` | 跳过精确记录，按目标资源搜索 NVJet 候选 |
| 显式 `leaf` | 高级接口。拆分 K 时还需指定 `split_k`，要求库模板和拆分有依据 |

BF16 要求 N 和 K 均为 8 的倍数。NVFP4 要求 K 为 16 的倍数。Block FP8 按对齐情况选 DeepGEMM、CUTLASS 或有限的标量回退。未覆盖的布局、精度或执行边界会显式报错。见[分派规则](../arch_sim/operators/gemm/recipes/sm100/dispatch.py)和[低精度分支](../arch_sim/operators/gemm/recipes/sm100/low.py)。

## BF16 怎样估算耗时

在本地 vLLM 的默认非量化入口确认调用 F.linear。独立的无计时扫描记录 35,858 个形状的启动信息，编译成 888 个模板与形状索引。每条记录包含主核、网格规模、归约和资源占用信息。模板数不计入校准系数。已建模的双 CTA 协作 NVJet 继续用详细执行窗口，其余 NVJet 与少量 CUTLASS 采用波次估算。CUTLASS 借用 BF16 服务率。

缺少记录时按 M、N、K 分别向上取整到二次幂分组，优先使用同组观测过的分块与 K 拆分。空组选择三个指数距离之和最小的一组。筛掉超过寄存器、SMEM、TMEM、Cluster 限制和无效拆分的候选，无可用候选时再扩到全库的合法 NVJet 几何。用下列同一成本函数排序。此处预测的是可能的调度，不能保证重建 cuBLAS 的内部选择。

1. 将输出按 tile 和 Cluster 向上取整。分为 S 个 K 分片时，每个分片执行的长度为 `ceil(K / (S × BK)) × BK`。每波能放下的 CTA 数为 `floor(SM数 / Cluster大小) × Cluster大小`。
2. 每个 CTA 的发射量为 `2 × TM × TN × 分片长度`。按单 CTA 或双 CTA 微基准吞吐计算整波耗时，再乘波数。L2 读量按行列方向重复读取的激活和权重分别累计。六份权重的工作集决定冷访问比例，单个正在运行的权重决定激活和输出压力。
3. 主循环并行考虑 Tensor、局部复制、全卡 L2、HBM、发射间隔和流水缓冲不足的等待。阶段耗时取最大值。双 CTA 路径再计入探针测得的未隐藏部分。启动、首包、TMEM、排空和 Split-K 归约额外计时。拆分 K 还需要 FP32 临时空间。
4. 用 `predict` 查看估计的 `geometry`、`traffic`、`lanes_us`、`parameters` 和 `counterfactuals`。波次模型中的 `bottleneck` 是矩阵主循环最长的资源项，整次调用也可能受其他阶段限制。详细窗口的诊断字段按执行配方提供。

通用 BF16 使用 15 项可复用服务，单次只读取相关项。参数由[校准脚本](../harness/calibrate/sm100/dispatch.py)从独立矩阵、访存、拷贝与归约探针提取。执行公式见[候选代价](../arch_sim/operators/gemm/recipes/sm100/search.py)。

## 低精度如何共用硬件服务

动态 FP8 使用 CUTLASS 的分块与必要的转置、写回。Block FP8 对输入分组归约，DeepGEMM 额外打包 scale。NVFP4 对输入量化并按需填充，最后裁剪输出。每条路径都计算数据及 scale 的物理字节数。一个 scale 被多个 tile 读取时，交付量可大于实际存储量。

矩阵部分复用投影的分块规则或服务率，独立 Linear 保留各后端的启动和发射规则。每波 Tensor 服务按发射量、每 SM 的有效吞吐和 Cluster 大小计算。Copy 受活跃 CTA 数限制，L2 受全卡带宽限制，HBM 带宽取活跃 CTA 的总注入能力与全卡带宽的较小值。并行项取最大值，串行阶段相加。动态 FP8 与 Block FP8 的缓存缺失比例为 `clamp(2 × 工作集 / L2容量 − 1, 0, 1)`，NVFP4 使用 `clamp(工作集 / L2容量 − 0.5, 0, 1)`。这些是近似缓存模型。

NVFP4 首次 TMA 读取时还没有上一轮计算可以掩盖延迟。按缺失比例乘冷、热就绪差，作为首包等待。差值约 415 ns，取自 BF16 共用的访存微基准。后续流水仍按并行资源项求解。该修正解释了部分权重轮换的方向，不能直接证明变化幅度准确。

目标设备分别调整 SM 数、Tensor、标量、HBM、L2 容量与供给、局部 Copy。可通过设备的 `service_ratios.l2` 和 `service_ratios.copy` 指定相对于 B200 的全卡供给比。无独立值时借用全卡标量比，局部供给再除以 SM 数比例。同架构迁移假设后端可用，B300 和 DV 设备均未在本机实测。

## 测量与验收

- `python -m harness.validate.gemm` 从仓库内的压缩证据重放四种精度，生成[完整报告](../reports/gemm.md)。`python -m harness.validate.accuracy --archive` 复核低精度的[配对归档](../reports/transfer.md)。
- `microbench.recipes.gemm.inventory` 只用于首次从 ops_simu 与本地已有的 B200 测量导入形状和验证用时。校准脚本不读取这些时间。
- `microbench.recipes.gemm.dispatch` 只收集 F.linear 的调用元数据。新计时通过 `microbench.recipes.gemm.linear` 构造六个 vLLM RowParallelLinear 实例。用 `microbench.common.clocks` 包住进程，`linear_archive` 按 GPU UUID 和窗口采样值筛选结果。频率采样无法证明锁频。
- 干预结果按方向与变化量分别解读。双缓冲改成三缓冲的可分辨样本较少。NVFP4 单权重和六权重对照使用相同数量的图节点。两者均不能单独证明通用的计算或访存瓶颈判定能力。

## 覆盖范围与参数取舍

下表的调整前结果来自本轮开始时的 CPU 回放，工程清单 SHA-256 为 `fdc4b7c3e4e6cc241c20eb7167c0d960ddd9f0d57bfc12d32d924ba2bf42a287`。实测分母均为同一批本机 vLLM 0.32 记录。BF16 可运行集合发生变化，不能直接比较两列的误差高低。低精度两列均为相同的 35,742 个形状。

| 精度 | 调整前可预测数 | 调整后可预测数 | 调整前 P50 / P90 | 调整后 P50 / P90 |
|---|---:|---:|---:|---:|
| BF16 | 2,790 | 35,742 | 9.42% / 19.79% | 9.86% / 26.31% |
| 动态 FP8 | 35,742 | 35,742 | 4.90% / 16.54% | 5.09% / 14.82% |
| Block FP8 | 35,742 | 35,742 | 5.81% / 20.03% | 5.67% / 18.33% |
| NVFP4 | 35,742 | 35,742 | 8.66% / 21.40% | 9.45% / 22.69% |

三种低精度在固定回归用例中的单次参数中位数依次由 13、14、14 降至 11、10.5、13。NVFP4 在全量形状上的 P90 上升 1.29 个百分点。保留该方案的依据是它仍满足耗时目标，且可以独立调整缓存容量、带宽、局部复制和 Tensor 供给。详见[参数统计](../reports/parameters.md)。这些是回归用例中的中位数，具体调用可读取的参数数目取决于形状和分支。

## 调用开销

运行 `python -m harness.benchmark.latency --repeat 3`。本机 B200 配置下，29 个低精度用例的 CPU 单次开销 P50 / P90 约 40 / 45 µs，9 个 BF16 用例约 165 / 4,718 µs，均关闭结果缓存。BF16 包含逐事件执行的固定模板与详细生产窗口。重复形状命中缓存的两组中位数均约 2 µs。CPU 开销与预测的 GPU 执行时间分开计量。
