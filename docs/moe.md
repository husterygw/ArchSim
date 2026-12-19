# 单个 rank 的 MoE 预测

直接调用 `ArchSim.moe`，传入形状、精度、并行配置和 token 分布。返回单个 rank 的预测 GPU 耗时，单位为秒。跨 rank 的通信和等待由上层计算。每个设备建议复用一个实例。

```python
from arch_sim import ArchSim

sim = ArchSim("b200")
seconds = sim.moe(
    num_tokens=64, hidden_size=4096, intermediate_size=1536,
    global_num_experts=128, topk=8, dtype="bf16", distribution="balanced",
)
local_seconds = sim.moe(
    num_tokens=64, hidden_size=4096, intermediate_size=2048,
    global_num_experts=256, topk=8, dtype="fp8", tp=1, ep=8, rank=0,
    histogram=[6] * 8 + [1] * 16 + [0] * 8,
)
```

第二个例子中，256 个专家连续切到 8 个 rank，rank 0 有 32 个专家，共收到 64 次分配。`num_tokens` 为路由前的 token 数。`histogram` 按本地专家编号给出分配次数。没有实际直方图时，可显式选 `distribution="balanced"`，按全局专家序号轮流分配后取本地切片。二者只能提供一个。缺少分派证据时抛出 `MissingEvidence`，超出支持范围时抛出 `Unsupported`，错误输入抛出 `ValueError`。

## 全局和本地输入

`sim.moe` 接收全局中间维度。TP 只切中间维度，隐藏维度和专家数保持不变。EP 只切专家，令 `q, r = divmod(E, ep)`，前 r 个 rank 各有 q+1 个专家，其余各有 q 个。rank 从 0 开始。传入 vLLM 对专家层生效的 TP 或 EP。若模型的 TP 组已折入 EP，不能再把原 TP 用来切一次权重。全局入口拒绝同时大于 1 的 TP 和 EP。若已知实际分片，直接调用本地入口。

```python
shape = dict(num_tokens=128, hidden_size=4096, global_num_experts=128,
             topk=8, dtype="fp8", distribution="balanced")
seconds = sim.moe(**shape, intermediate_size=4096, tp=2)
assert seconds == sim.moe_local(**shape, intermediate_size=2048,
                                local_num_experts=128, expert_offset=0)
```

本地接口只做后端对齐。它接受连续的 `expert_ids` 或起点 `expert_offset`。非连续映射需要上游重排。一个 rank 没有分到 token 时仍估算路由、空投影启动和合并，投影发射 FLOP 为零。空分区仅经 CPU 一致性检查。单 rank 延迟不含 All-to-All、All-Reduce、等待其他 rank 或跨设备重叠。

## 自动选核的适用范围

[本地验证](../reports/moe_general.md)对应 vLLM 0.32.0 和 FlashInfer 0.7.0.post1 在 SM100 上的 FlashInfer TRTLLM 专家实现。脚本查询了归档中的 718 组非 token 配置。只有重新导出软件清单、复核分派和重测后才能将结果推广到新软件栈。预测不启动 GPU。

| dtype | 默认输入 | 本地投影要求 |
|---|---|---|
| `bf16` | BF16 激活和 logits | H 为 128 的倍数，中间维向上补齐到 128 |
| `fp8` | BF16 激活和 logits，静态量化 | H 按 128 对齐，中间维按 64 对齐 |
| `fp8_block` | BF16 激活和 logits，128 分块 | 两维均按 128 对齐，全局专家数为 4 的倍数且至多 512 |
| `nvfp4` | EP1 使用激活和 logits，EP 分片使用激活及已准备的 Top-K | H 按 128 对齐，中间维按 64 对齐 |
| `mxfp4_mxfp8` | MXFP8 激活和 Top-K 结果 | H 和中间维分别向上补齐到 256 和 128，DV 尚无服务依据 |

[软件清单](../configs/recipes/moe_sm100.json)保存每个精度和 token tile 的 W13、W2 符号、合法配对和同优先级顺序，不保存任何形状耗时。[选择器](../arch_sim/operators/moe/recipes/sm100/templates.py)根据 T × Top-K 与本地专家数的比值决定 tile 范围，按 K 深度、展开条件、切分后末段非空和 scale 读取对齐过滤候选，再用预计并行块数和目标 SM 数选择调度方式。路由还受全局专家数、Top-K、接口和 token 数限制。满足对齐只是必要条件。软件可执行、预测选中同一内核、耗时误差达标分别验收。

| `strategy` | 选择依据 |
|---|---|
| `auto` | 默认。优先回放命中的 NVFP4 Worker 调优桶，其余执行软件启发式规则 |
| `heuristic` | 跳过已记录的 Worker 调优，按软件规则选择 |
| `replay` | 必须匹配已有调优桶，缺失则抛出 `MissingEvidence` |
| `source_fixed` | 固定 B200 自动选中的内核，在目标资源供给上重算耗时 |

[Worker 调优记录](../configs/recipes/moe_tactics.json)用于回放 NVFP4 的已知选择。[BF16 符号表](../configs/recipes/moe_dispatch.json)只保存路由和合并符号。投影由软件清单和分派规则决定。实例会缓存相同输入的预测结果。

### BF16 分派与执行

[BF16 分派器](../arch_sim/operators/moe/recipes/sm100/bf16.py)按全局专家数和 token 数选路由，再组合两次投影与输出合并。能复原时使用完整 C++ 签名，其余保留标准化符号。独立的 20 条 Top-2 诊断记录只有标准化路由名，完整签名按未命中处理，不计入 600 条验收。每个专家的真实行数决定尾块填充，事件引擎按签名中的 M 高度、流水深度和单 SM 或双 SM 分组执行。

EP 分片和小块路由按冷启动读取 W13 权重，调用内仍模拟 L2 复用。冷读时间同时受到共享总线与单 SM 面板搬运速率约束，取两者完成时间的较晚者。协作面板补充 K 环时增加就绪等待。双路由内核多算一次启动。这里复用了已有的 packet、ready、miss 和 launch 服务。四专家分片已开放，见 [EP64 复查](../reports/moe_auto.md)。

## 高级分析与路径复现

用 `predict` 查看选核依据、签名与分阶段耗时。需要复现实测路径时，在完整请求的 `workload` 中提供 BF16 的 `signature` 或低精度的 `kernel_names`，用 `sim.latency(spec)` 可只取秒数。参见 [BF16 签名示例](../configs/workloads/production_moe.json) 和 [NVFP4 输入](../configs/workloads/moe_nvfp4.json)。

同一个 FusedMoE 模块会根据量化格式、路由和并行配置选择不同专家。即使专家类相同，FlashInfer 预热调优仍可能改变两次投影的内核。应先确定上层提供的是 logits、Top-K 还是已量化输入，再给出对应的执行选项。详细对照见[执行路径审计](../reports/moe_paths.md)。

| 已准备的输入 | 低精度边界 | 计入的工作 |
|---|---|---|
| BF16 激活和 logits | `prepared_router_logits_to_combined_tokens` | 输入量化、选专家、排列、两次投影、激活与合并 |
| BF16 激活、Top-K ID 和权重 | `prepared_routing_to_combined_tokens` | NVFP4 或 Block FP8 的输入量化、排列、投影、激活与合并，排除 Top-K |
| MXFP8 激活、Top-K ID 和权重 | `prepared_mxfp8_to_local_combined_tokens` | MXFP4 权重的本地专家路径，排除输入量化和 Top-K |

完整请求显式指定 `boundary`。下列调试选项放在 `workload` 中，显式路由或调优设置优先于默认的 Worker 选择。

- `backend` 可填 `auto` 或 `flashinfer_trtllm`。自动选择仅在已验证的 TRTLLM 范围内生效。默认 `all2all_backend` 为 `allgather_reducescatter`。其他传输、Triton 和 CUTLASS 暂未开放。
- `quantization` 随精度默认为 `bf16`、`static`、`block128`、`group16` 或 `mx_group32`。动态逐张量 FP8 不能用静态 FP8 的模型代替。
- logits 入口为 `monolithic`，默认 `routing_method="Renormalize"`。Qwen3 对照用 `RenormalizeNaive`。预选入口用 `implementation="modular"`，路由方式默认为 `prepared`，MX 为 `DeepseekV4`。NVFP4 与 Block FP8 的预选入口只支持 EP1 本地对照。Block FP8 此路径的 12 条实测误差 P50 / P90 为 3.82% / 8.91%。NVFP4 在 Qwen3 EP8 配置下选 Modular，多卡布局尚未验证，预测会拒绝该请求。
- `autotune=True` 只接受 H=6144、I=2560、160 个专家、Top-8 的 NVFP4 Worker、RenormalizeNaive 路由和 512 至 16384 个 token。[调优配置](../configs/recipes/moe_tactics.json)按上界取桶，13 个桶共用 7 组符号序列，不含耗时。预测过程不启动 vLLM。投影模板超出原校准目录时仍计算填充和物理访问量，停用该目录专用的掩码与 L2 修正。迁移时保留源卡调优选择，不能保证目标卡会选相同内核。
- 详细结果的 `execution`、`selection` 和 `dispatch_basis` 分别记录执行选项、签名来源和选核依据。相同缓存的 33 个非锚点全部命中，独立调优的 25 个稳频样本只命中 15 个。签名匹配按去掉模板实参后的符号序列计算。

## 低精度路径如何从直方图计算耗时

1. [分派](../arch_sim/operators/moe/recipes/sm100/precision.py)核对已知 kernel 序列。自动模式使用冻结的模板目录与分块规则。迁移时按目标供给重选，显式签名和已回放的 Worker 桶保留源模板。完整签名能否匹配与耗时误差分开统计。
2. [专家分块](../arch_sim/operators/moe/recipes/sm100/panels.py)分别按 W13 和 W2 的 M 高度记录每个非空专家的编号、完整块数和尾块有效行。一个专家的行数为 $r_e$，每个 Cluster 覆盖 $M_c$ 行和一个 N 分块，故行块数 $b_e=\lceil r_e/M_c\rceil$。若有 $N_t$ 个 N 分块，它产生 $b_e N_t$ 个 Cluster。即使尾块只有一行有效，仍按完整 tile 计入发射 FLOP 和激活读取。比例和输出按有效数据量计算。
3. [投影流水](../arch_sim/operators/moe/recipes/sm100/waves.py)按目标 SM 数和 Cluster 大小计算并行槽数，压缩重复满波并单算尾波。每波先计算访存服务，再按环形缓冲深度、复制、就绪与 MMA 的依赖推进各 K 步，最后计入启动和排空。
4. [辅助阶段](../arch_sim/operators/moe/auxiliary.py)将排序、量化、激活和输出合并分解为读写字节与操作数。exp2 使用 SFU，其余操作使用标量供给。保留启动、部分依赖与相邻阶段重叠项。MX 的 24 对 [PDL 开关对照](../reports/parameters.md)显示重叠中位数为 19.93% 和 0.26%。开关同时改变了签名，因而无法独立确定重叠系数。

Block FP8 激活量化的依赖长度按路由工作区容量 T × Top-K × 本地中间维计算，读写和算术仍按本地有效行计算。已准备 Top-K 的 NVFP4 使用本波活跃 SM 比例估计掩码访问竞争，融合路由仍按工作区覆盖估计等待。

### 长短专家如何共享带宽

同一专家的不同 M 块读取同一组权重。模型将首次访问和容量不足导致的重复读取分别记为 `first_touch_bytes` 和 `refetch_bytes`。冷读量由工作集、单个专家的权重大小、重复次数与目标 L2 容量估计。静态 FP8 的 W2 直接消费刚写出的中间结果，用权重冷读比例估算额外就绪时间。Block FP8 的 W13 在 `_tma_tmaSf_` 模板中同时搬运两侧数据和两侧比例。估算 L2 并行请求时将流水深度分给这四条流，其他模板按两条流计算。流数来自模板，未增设带宽系数。

设一波的 L2 服务加 Gather 等待为 $H$，HBM 服务为 $C$，非空专家数为 $E$，总行块数为 $B$，驻留槽数为 $S$。模型按行块分配片上访问，按专家均分首次冷读，用下面的近似估算两者重叠后的耗时。

$$
T=\max\left(H,\ C+\sum_e
\max(0,H b_e/B-C/E)\max(0,1-S/(b_e N_t))\right)
$$

短专家能与其他专家同时驻留，长专家中超过一组驻留槽的连续工作更难和其他专家的冷读重叠。块数相等时退化为 $\max(H,C)$。详细结果中的 `expert_exposure` 给出额外等待。这个近似使用专家连续发射的假设。[逐 Cluster 对照](../harness/validate/expert_waves.py)在离线验证时跟踪每个专家的权重分块、LRU 替换、动态入场与 L2/HBM 带宽共享。两者共用 K 步流水与掩码等待模型，实际 CTA 顺序未知。

### Masked Gather 为什么与图内路由有关

每个专家先写入一段有效 token 映射，块尾留下填充位置。单路由图重复执行时，同一批位置始终空缺。若多条不同路由反复使用同一个工作区，某次调用的填充位置可能在另一次调用中写过有效映射。模型合并所有有效区间，仅将每个专家尾部始终未覆盖的槽位计入集中访问等待。物理填充、发射量、比例和读写字节不随这项修正改变。

以[第 4141 行对照](../reports/moe_imbalance.md)为例，同一路由重复五次和只打乱 token 顺序的单次耗时均约 2308 µs，轮换五组直方图降到 583 µs。单独采样第一条路由的同一 W13 时，最忙 L2 分区与平均读 sector 数之比由 6.72 降至 1.25，长记分牌等待占比由 90.09% 降至 53.55%。这是集中访问的间接证据，未直接观测填充地址。

- 完整请求中的 `workload.histogram` 默认为独立路由。`workload.histograms` 含多组时默认 `route_replay="shared_graph"`，表示预热后反复执行同一张图，返回每次调用的平均耗时。若路由工作区互相独立，设置 `route_replay="independent"`。这个选项只控制掩码等待，权重工作集仍取整个请求中活跃专家的并集。完全独立的调用应分别预测。
- 共享区间只作用于相同 W13 模板、已有掩码校准的 Monolithic NVFP4。单路由、重复同一直方图以及 MX 保留各自的填充等待，FP8 和 Block FP8 不套用 NVFP4 修正。模型不会跨请求记忆路由。详查投影时可对比 `padding`、`exposed_by_expert`、`gather_slots` 和每波的 `gather`。

## Tensor Core 与校准边界

低精度每个 K 步的服务时间为 `max(发射 FLOP / 单 SM 峰值, 指令数 × 发射间隔)`。两项限制同一份工作。B200 的 [tcgen05 微基准](../microbench/primitives/sm100/moe/mma.cu)用 16 与 64 条指令的批次差估计稳态间隔。单 SM、K-major、M=128 时，N=8/16/32 共用 21.59 ns，N=64 用 26.36 ns。同一累加器和双累加器交替的结果接近，未据此推断单条指令的依赖延迟。没有对应探针的指令形状只用峰值约束。

NVFP4 和 MX 的比例组分别为 16 和 32 个元素。每步向 TMEM 成对送入两侧比例的次数为 `ceil(tile_K / (4 × 组大小))`，每对 22.13 ns。该时间作为就绪等待下限。全局与 L2 的比例读取已计入字节量。固定 BF16 仍用独立校准的分组模板和事件引擎，未将上述低精度公式套到 BF16。

[校准器](../harness/calibrate/sm100/expert_tensor.py)将两个发射间隔和一个比例传送时间固化为共享服务。FP8 与 NVFP4 仍各保留一个 L2 暴露系数。启动、排空、掩码和部分辅助项仍含模板相关代价，来源包括既有 W13/W2 分阶段测量。新增整算子计时只用于验证和模型选择，最后一批在模型冻结后采集。预测时无需 GPU 或动态校准。

## 同架构迁移

[DeviceScaling](../arch_sim/core/scaling.py)接受相对 B200 的全卡 `service_ratios.l2`、`copy`、`sfu`。未提供独立数值时按全卡标量吞吐比估算。L2 保持全卡口径，Copy 和 SFU 用于局部服务时再除以 SM 数量比。例如 DV105 默认 L2 比为 0.44，局部 Copy 和 SFU 比为 0.44 × 148 / 80 ≈ 0.814。这些数值属于情景假设。HBM 使用目标带宽，Tensor 使用目标精度单 SM 峰值，发射间隔按单 SM 标量吞吐比推算。冷读额外等待和启动时间在中心情景保持不变。

低精度诊断中的 `resource_basis` 标记资源比的来源，`dispatch_basis` 标记分派依据。敏感性结果反映加快一项服务 20% 的模型收益。DV100P 和 DV105 缺少 MX 能力依据，保持未开放。

## 验证结论与限制

- [通用输入和跨芯片验证](../reports/moe_general.md)的五精度独立验收共 600 条，误差 5.34% / 14.58%。[原有自动分派组](../reports/moe_auto.md)的 752 条回归为 4.57% / 11.06%。两组均不用于生成硬件服务参数。

- [独立确认集](../reports/moe_imbalance.md)覆盖 600 个新的单路由输入。四种精度各自的均衡、偏斜组都通过 P50 < 15%、P90 < 30%。可分辨的分布变化判对 194/202。固定签名后，快速模型与逐 Cluster 对照的 P90 差异按精度合并两种分布为 0.61% 至 4.87%，其中静态 FP8 偏斜组单看为 5.46%。
- [原有 330 条自动预测](../reports/accuracy.md)为 5.85% / 17.67%。[资源验证](../reports/moe_resources.md)的 final 回归集 240 条为 4.42% / 18.55%，签名匹配 240 条，分布干预判对 82/85。固定 BF16 的调度干预判对 18/23，仍低于 85%。
- [本地双稳频回放](../reports/moe_paths.md)的 715 条 NVFP4 五路由偏斜输入为 8.45% / 27.78%。改用独立工作区时 P90 为 72.80%。364 条单路由均衡输入的 P90 为 22.28%，直接关闭掩码修正会升至 30.36%。计时窗口的 NVML 采样只读到 1965 MHz，无法证明每条指令执行时均锁频。
- [B300 归档](../reports/transfer.md)缺少原始路由顺序和目标内核证据。160 SM 情景下 NVFP4 耗时比误差 P90 为 6.94%，绝对耗时误差 P90 为 36.84%。其中 W13 分块 192 子集绝对误差 P90 仍有 93.40%。迁移仅可用于给定签名和重放条件的情景分析。
