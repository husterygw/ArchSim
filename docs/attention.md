# Attention

先确定请求列表，每个请求都有独立的 query 长度和已缓存长度。普通 prefill 从空缓存开始，chunk 还要读取前缀，decode 常见为每请求一个新 token。页表、KV 精度、头数、分割策略与实际图批量共同决定搬运量和可用并行度。

| 输入边界 | 计时范围 |
|---|---|
| core | 以已准备的输入执行注意力核心 |
| kv_update | 新增 KV 的写入和相应状态操作 |
| forward_mha | 对应 worker 的 MHA 前向子路径 |
| module | 对应模块配方定义的投影、准备、注意力、输出和状态更新 |

仅比较相同边界。投影融合、重叠和缓存状态会影响总时间。MLA 使用压缩历史或者展开后的临时数据，分别计算读取、重排、投影、核心和归并。投影几何由 [GEMM 投影配方](../arch_sim/operators/gemm/recipes/sm100/projection.py)提供。Dense、MLA、DSA 与 MSA 的 vLLM Worker 使用 `attention/production.json`。显式指定 selected_ids 和页表的 BF16 DSA 预备核心通过 `common/production.json` 读取实际索引和页布局。

DeepSeek V4、V4.1、GDN 与 KDA 使用 `attention/layer.json`，它通过摘要绑定同目录的 `families.json`。V4 模块按图批量计算辅助投影、窗口更新和反向 RoPE，CSA 还计算主分支、索引分支、压缩发布和资源等待的关键路径。V4.1 使用自身的执行配方。Delta 路径单独处理状态读写、chunk 和推测长度。对推测结果的提交由 `commit_speculative` 处理。

[实测报告](../reports/accuracy.md)中 worker 的原始模块集和分支验证集分别统计。[低精度 MLA 整层报告](../reports/mla_prefill.md)另外核对 1965 MHz 复测、新形状和分阶段偏差。

## 从形状到耗时

先把输入换成单个 rank 的本地头数。给定一条请求的历史长度 P 和本次查询长度 Q，第 j 个新 token（从 1 开始）最多能看到 P+j 个位置。先按请求计算可见对数和页数，再把同长度请求作为一组计算。窗口、索引和尾块分别限制有效工作量。启动网格仍需覆盖取整后的 tile，因而有效 token 数相同的批次可能有不同耗时。

默认按实际 Worker 的执行条件分派。Dense 和 MLA 在已有捕获范围内复用验证过的调度，范围外按头维、页大小、精度、批量和阶段选择可用实现。通用路径的诊断结果会标记外推。下表给出主要区别。

| 系列 | 影响耗时的执行过程 |
|---|---|
| MHA、GQA、MQA | Q 头数决定计算量，共享 KV 的头数决定数据复用。按 head_dim、窗口和分页布局选择 FlashInfer 或 FlashAttention，拆分 KV 时另计归并。 |
| MLA | Decode 可在压缩空间计算，Prefill 可展开 KV。投影、重排、分块读写和输出归并由实际路径决定。 |
| DSA | 按 token 做稀疏选择，分开计算打分、Top-K、索引转换和 FlashMLA 或 FlashInfer 的稀疏核心。满足密集回退条件时跳过稀疏打分。 |
| MiniMax M3 MSA | 按 128 个 token 一块选择历史，默认保留最多 16 块，包含当前块。单独计算索引缓存、块选择和稀疏 GQA。 |
| V4、V4.1 | 分开处理原始窗口、压缩记录、选择、投影及发布依赖。V4 的压缩比 0、4、128 分别对应 SWA、CSA、HCA。 |
| GDN、KDA | 从本地头数、阶段和推测长度推导 chunk 或递推工作量，并对状态读取、写回和提交分别计费。 |

### MiniMax M3

输入投影同时产生主路径与索引路径的数据。融合准备后写入 KV 和索引缓存，计算索引得分，再执行块 Top-K。Decode 打分沿历史切为 256 份，按可用 SM 计算波次数。稀疏核心用 Triton split-K 和归并。Prefill 则构造从 KV 块到查询的反向 CSR 索引，调用 SM100 稀疏核心和归并。最后进行输出投影。两种缓存随执行完成一起发布。只算核心时，不能再把索引器或投影算进去。

显式传入 `indices` 时，MSA 的每个元素是逻辑块号，DSA 则是 token 位置。每行必须满足因果关系、数量和去重约束。省略时按可见长度、Top-K 上限和连续页复用估算，离散访问和末块利用率可能有偏差。整层输入示例见 [msa_module.json](../configs/workloads/msa_module.json)。

### 校准与迁移

投影复用 GEMM 服务。其余阶段从读写字节数、运算量、分块和分波推导资源需求，按阶段依赖叠加启动、流水线与归并。B200 固化配置新增 8 个独立微基准值，覆盖宽头首块、分割归并、MSA 反向索引、稀疏首块、归并和打分波次。它们按执行路径使用。目标设备按计算、缓存、带宽、时钟与 SM 数重新计算供给，容量不足会拒绝预测。没有使用验证集的端到端耗时生成这些值。

[本地分系列验收](../reports/attention_series.md)区分独立确认、未捕获步骤和历史回放。[跨设备归档回放](../reports/attention_shapes.md)记录真实输入的覆盖缺口和归档误差。V4 未验证的 HCA 缓存发布、V4 上下文整层、V4.1 在 DV 上的未验证路径仍受限。GDN、KDA 的独立卷积没有并入状态算子。

### 复现

在仓库根目录运行下面的命令即可从已保留的证据重建报告。校准校验与这两份报告彼此独立。

```bash
python -m harness.calibrate
python -m harness.validate.attention_series
python -m harness.validate.attention_inventory
```

重新采集时需本地 B200 和 vLLM 0.32.0。以下示例使用空闲的 GPU 2，时钟监视器只记录频率。每条形状包含批量和提示长度，Worker 各执行一次 Prefill 与 Decode，预热后采集三轮。

```bash
D=$(mktemp -d)
echo '[[2,4096],[4,1024]]' > "$D/shapes.json"
python -m microbench.common.clocks 2 "$D/m3.clock" -- python -m microbench.recipes.attention.series_worker msa bf16 64 4 128 "$D/m3.jsonl" --proj fp8_block --shapes "$D/shapes.json"
python -m microbench.recipes.attention.series_evidence "$D/check.json.gz" "$D/m3.jsonl" --heldout
python -m microbench.common.clocks 2 "$D/tile.clock" -- python -m microbench.recipes.attention.first_tile "$D/tile.json"
```

仅在更新校准源时运行 `python -m microbench.recipes.attention.first_tile "$D/tile.json" "$D/tile.clock"`，它会覆盖 `data/raw/b200/attention/first_tile.json.gz`。再用 `python -m harness.calibrate --out "$D/profile"` 重建。验证文件位于 `data/raw/b200/validation/attention_*.json.gz`。只有重新导入归档时才需要相邻的 ops_simu、aiconfigurator 数据和 DuckDB，入口为 `python -m microbench.recipes.attention.inventory`。

## 低精度 MLA prefill

对于 Block FP8 和 NVFP4，计时从输入投影开始，到输出投影结束。输入量化由上游完成。模型拆出两次归一化、Q 投影、RoPE、压缩 KV 写入、当前 KV 展开投影、拼接、Attention、输出复制和输出投影。后三次投影各含一次动态量化。KV 写入和拼接复用 expanded 的 writer 与 concat，FP8 计算另计 QKV 转换。BF16、decode 和独立 Linear 保持原执行配方。

**投影调度**。设 M 为本轮 token 总数，N 为输出宽度，K 为归约宽度。FP8 按 DeepGEMM 的候选 tile 和多播方向选择布局，NVFP4 按 FlashInfer 默认未调优的 M 分桶策略选择布局。分桶只影响选型，实际工作量仍用真实 M 计算。NVFP4 的 worker 符号只能核实单或双 CTA，完整启动网格另用独立探针核对。若启用 autotune 或切换库，需重新验证分派。

**计算与搬运**。一个协作组含 C 个 CTA，负责一个高 H、宽 W 的输出 tile。令 R = ceil(M/H)，S = ceil(N/W)。每波可并行 floor(SM/C) 个组，波数向上取整，末波不满仍须完成整块 MMA。Tensor 时间按每组每波 2HWK 次运算估算，K 流水时间也按波计。两者与 L2、HBM 服务取最大值，前加流水填充，后加末波输出写回。L2 读量按 S 份激活和 R 份权重计算，均含相应的 scale 与对齐填充。HBM 按一次冷权重读取，加激活与输出超过 L2 容量的部分估算。缓存命中与写回重叠使用近似规则，投影仍是整层低估的主要来源。

**量化与迁移**。量化耗时为启动与固定开销，加执行、L2 和 HBM 三项的最大值。执行时间按元素数除以活跃 SM 数和单 SM 速率计算。仅新增两个速率，Block FP8 为 5923.43，NVFP4 为 20432.12，单位均为元素/µs/SM。每次只使用其中一项。目标设备重新计算波次、活跃 SM、缓存溢出和带宽，按单 SM 供给比换算量化速率。适用前提为同架构、同精度及相同分派规则。详见[校准流程](calibration.md)与[迁移结果](../reports/transfer.md)。

**参数代价**。在 18 个受影响的 CPU 输入上，对总耗时有响应的去重参数由 10–15 项变为 Block FP8 16–21 项、NVFP4 17–22 项。除各自的一项速率外，增加的响应来自已有服务。这个范围只描述[参数审计](../reports/parameters.md)中的样本。

## SM100 上如何拆解一块 Attention

以一次解码为例，先按 kernel 把请求切成 CTA，确定每个 CTA 处理的 Q 行数、KV 列数、V 分片和必须串行执行的轮数。再把一个 tile 的工作分给不同资源。下图只表示一个算子内部的依赖。

```text
KV 页表、索引或状态 ──► 物理布局、有效记录、重复请求和缓存命中
                                  │
                          HBM 缺失与 L2 请求
                                  │
                     Copy / TMA 把操作数送到 SMEM
                                  │
                     Tensor 计算 QK，累加到 TMEM
                                  │
                      Scalar 归约与 SFU 指数运算
                                  │
                    Tensor 计算 PV，更新局部输出
                                  │
                       局部归并或独立归约内核
```

在 [tile 实现](../arch_sim/operators/attention/recipes/sm100/pipeline.py) 中，令 Q 行数为 m，KV 列数为 n，点积宽度和单片输出宽度分别为 d 和 v。QK 和 PV 共用 Tensor 管线，工作量分别为 2mnd、2mnv FLOP。每个分数计 3 次标量操作和 1 次 exp2，索引打分只算 QK 和标量处理。搬运量为 n 乘每个 KV 记录的字节数。读取索引、空页、归约缓冲和写回在各自配方中另算。

- 首块按搬运、QK、在线归一化和 PV 的先后关系估算。源设备的启动项已含首块，先从中扣除已识别的部分，最多扣到零，再按目标速率换回。首块不会重复收费。
- 后续块可跨轮重叠。先用独立微基准算各资源的占用时间 $d_i$。若有同一路径的稳态实测间隔 $I$，使用 $t_i=I d_i/\max_j d_j$ 保留其相对比例。若无对应间隔，直接用各自的资源时间。按每 SM 供给比 $r_i$ 换算后，单轮取 $\max_i(t_i/r_i)$。已测间隔只约束最慢的一项，不能唯一反推出所有分项耗时。
- [共享服务表](../profiles/sm100/b200/services.json) 中的 `attention_tile` 从现有固定微基准复制 MMA、ALU、exp2 三个测量值。单 SM 搬运使用现有 L2 单流吞吐作代理。FP8 的源端效率比借用 Block FP8 与 BF16 的投影吞吐比。独立的 TMEM、SMEM 交接和冲突耗时缺少可辨识证据，保留在首块和稳态测量里。没有新增按形状调整的倍率。
- 压缩记录的数据格式和 MMA 执行精度分别处理。V4 和 V4.1 解压后使用 BF16，后者按窗口和压缩记录的实际组成计算平均载荷。MXFP8 与 Block FP8 缺少独立目标规格时共用 FP8 峰值，NVFP4 用 FP4 峰值。没有独立目标探针时，SFU、Copy 和 L2 使用标量吞吐比作条件假设。固定 MHA 的 exp2 与 DSA 的打分使用同一种供给迁移规则，各自保留原有工作单位。窗口级事件引擎与融合阶段的解析求解仍有不同粒度。

### 同一套资源怎样用于不同路径

| 路径 | 计算与重叠 | 仍需保留的边界 |
|---|---|---|
| Paged GQA | 分开处理生产和在线归一化的实测间隔，重叠抵扣只作用于生产侧一次 | 页表、追加 KV 后的就绪时间、尾波和缓存 |
| MLA 解码 | 独立 core 和 module 共用调度与工作量。B=1 每个 CTA 处理 256 个 V 通道，QK 重复两份。B=2 处理完整 V。B≥3 的整层按双 CTA 外部归约估计 | 启动、编译融合、页表和部分结果发布按边界保留。整层的有效字节系数与计算和 L2 并行比较 |
| MLA 展开 | 当前与历史块按因果或矩形网格计数，整层保留 FlashAttention 与 ragged 调度 | KV 展开投影、格式转换和历史归并 |
| V4、V4.1 | SWA、CSA、HCA 与 MegaAttention 的主核和索引扫描按各自的 tile 与有效记录计算 | 映射、Top-K、发布、压缩、独立归约和融合图依赖 |
| GDN、KDA | 计算、L2、HBM 在不同 CTA 间重叠。GDN 另有单 warp 发射限制 | 每个流的状态、已发射 CTA、空槽与图批量分开计数 |

### GDN 与 KDA 的单 token 状态更新

每个请求的每个值头保存一张 128 × 128 的 FP32 矩阵，一份占 64 KiB。解码时先对历史矩阵做衰减，再用键向量读出旧值，计算当前值和旧值的残差，用残差与键的外积更新矩阵。输出需要用查询向量读取**更新后**的矩阵。状态写入和输出读出可以同时开始。所有波次结束后才允许发布新版本。

```mermaid
flowchart LR
  A[HBM 读缺失] --> B[L2 读]
  B -->|GDN| R[寄存器]
  B -->|KDA| M[SMEM 双缓冲] --> R
  R --> Q[卷积或向量准备与归一化]
  Q --> D[状态衰减] --> V[矩阵乘键] --> E[残差] --> U[秩一更新]
  U --> O[乘查询并输出] --> J[波次完成]
  U --> L[L2 写] --> H[本次发生的 HBM 写回] --> J
  W[GDN 单 warp 发射约束] --> J
  J --> P[最后一波完成后发布版本]
```

- GDN packed 每个 CTA 用一个 warp 处理 32 行，每个头 4 个 CTA。图补齐的空槽跳过状态读取。卷积和输出门位于主核外。
- KDA native fused 每个 CTA 用 256 个线程处理一个头。128 行拆成 4 个 32 行片段，每片 16 KiB。先预取两片，将第 $j$ 片搬进寄存器后才允许第 $j+2$ 片复用槽位。卷积、三个向量的历史状态和输出门都计入主核。补齐的 CTA 仍发射，重复空槽只占一份额外状态。

寄存器、共享内存、线程和硬件块数限制每个 SM 的驻留 CTA 数。每一波取每个活跃 SM 的首个 CTA 展开依赖，其他 CTA 按片合并为读写流量，与首批 CTA 的计算重叠。同一级存储的读写共用带宽，尾波按实际 CTA 数重算。波次边界使用整体同步近似。资源时间从首批填充、每 SM 混合算术服务、GDN 单 warp 发射间隔和 16 KiB 流带宽探针推导。填充探针已经包含一次算术迭代，因此只扣除一次对应的服务时间。计算阶段按操作量分摊每波服务，尚不能独立验证每条指令的延迟。

热重放的占用量 $F$ 包含去重状态和向量。L2 容量 $C$ 乘独立微基准的 `hot_fraction` 得到读缺失中点 $R$，乘 `deferred_fraction` 得到写回窗口 $W$。将 $W$ 作为热写回的近似中点。两种转折共用半宽 $h=\min(R-W,C-R,W)$。对 $m=R,W$ 分别计算 $x=\operatorname{clip}((F-m+h)/(2h),0,1)$，状态读缺失或写回量等于单份状态字节乘 $x^2(3-2x)$。这个平滑近似沿用两个独立测量值。冷缓存读完整状态，只写回超过窗口的部分。轮换池与 worker 假设流式读写。模型没有逐缓存组模拟替换次序。

以 KDA 热缓存 B=14 为例，独立重放计数器显示读 43.3 MiB、写 81.9 MiB，模型估计读 37.6 MiB、写 86.4 MiB。主核实测 31.39 µs，预测 27.83 µs。硬件计数包含向量及背景流量。更多分组、对照与迁移见[状态解码报告](../reports/state_decode.md)。

### Paged GQA 与 MLA 解码的逐块事件

模型选择耗时最长的 KV 分片，按该分片串行处理的 tile 数 D 生成事件。Paged GQA 保留页表、冷数据就绪、分片和尾波开销。MLA 独立主核和整层共用分片几何，整层保留编译后的启动边界。外部归约等所有局部结果完成后执行。MLA prefill、chunk 和单独的 KV 更新沿用各自配方。

```text
第 i 块   HBM ─┐
              ├─ Copy ─ QK ─ 标量处理 ─ exp2 ─ PV ─┐
         L2 ──┘     │     │      │       │        │
                    ↓     ↓      ↓       ↓        ↓
第 i+1 块 访存 ─── Copy ─ QK ─ 标量处理 ─ exp2 ─ PV ─→ 末块完成后归约
```

横向依赖表示数据就绪。纵向依赖分别限制同一资源的发射间隔和 PV 累加顺序。HBM 与 L2 各自按序供数。第 i 块的 Copy 等待这一块的两项带宽需求完成，后续访存可与之前的计算重叠。QK 与 PV 按 FLOP 拆分就绪时间，两个矩阵乘法合占一次 Tensor 发射间隔。标量和 exp2 按各自间隔推进。

令 M 为 HBM、L2 整段服务时间的较大值，F 为从启动开销中扣出的首块工作在目标设备上的延迟，I 为 Copy、Tensor、标量、SFU 单轮发射间隔的最大值。等间隔供给下，启动剩余部分之外的关键路径为

```text
T = F + M/D + (D−1) × max(M/D, I)
```

单块只支付 F 和 M。多块时首批数据必须先到达。若供数速度最慢，关键路径仍为 F + M。计算较慢时，首批数据到达时间会增加总耗时。事件图只在同一算子的关键分片内限制资源发射，没有模拟每条指令、每个 CTA 的硬件仲裁或多个算子并发。

`predict` 的 `geometry.decode_pipeline` 给出深度、就绪延迟和发射间隔。`trace="full"` 展开每轮事件，`ArchSim.latency` 直接使用等价公式。首块工作已从原启动项移入解码核心，解读 `stages[].us` 时应连同启动项查看。已有校准值完全复用。检查方法与测量结果见[独立解码验证](../reports/decode.md)。

### 目标设备怎样选择执行配方

同一批请求换到 SM 数更少的设备上，每条请求能并行处理的 KV 分片可能减少。一个分片内要串行处理的 tile 变多，多个分片之间的归约却可能消失。因此先选择内核和网格，再按这些工作量求时间。派发规则只读取形状、捕获上限、硬件规格和已核对的启动属性。

| 路径 | 目标设备上的处理 |
|---|---|
| Paged GQA decode | TP1、8 个 KV 头、捕获上限 8192 时，分片数为 `min(16, max(1, SM数 // (8 × B)))`。单分片使用 persistent。多分片按本机验证的网格和可移植集群上限选择集群内归约或全局归约。 |
| MLA decode | 每条请求按 8 组查询头检查内核内归约的分片预算，每片最多覆盖 1024 个位置。预算不足时用双 CTA。双 CTA 仅有一片时直接输出，多片时另启动归约核并预留局部结果空间。 |
| GDN、KDA | 根据目标寄存器、共享内存和线程限制计算驻留 CTA 和波次。保留状态布局和投机解码的提交规则。prefill 沿用对应后端的分段策略。 |
| MHA、DSA | 使用已编译模板的资源需求，按目标设备重算可用工作组及波次。 |
| V4、V4.1 和其余融合路径 | 重算已知的网格、分片和临时空间。缺少完整启动属性的内核要求目标片上资源至少达到源设备限制。DV 仍未开放 V4.1 的缓存精度协议。 |

以 MLA 的 B=32 为例，双 CTA 每片占用 2 个 SM。148 个 SM 可分配 `148 // (2 × 32) = 2` 片，80 个 SM 只有一片。后一种情况同时去掉局部结果读写、临时空间及归约事件。主核的服务时间借用相同双 CTA tile 的测量，仍需在目标卡验证。

完整结果的 `recipe_selection` 给出源配方、目标配方、选择原因、已检查的约束、假设和回退原因。具体路径还提供网格、驻留量或分阶段信息。`tmem_columns=null` 表示 TMEM 用量未知，要求保留源容量。已知违反约束且无合法替代时返回 `unsupported`，缺少关键证据时返回 `missing_evidence`。轻量接口仍只返回秒数。

[派发验证报告](../reports/selection.md)将派发和耗时分开验证。下面前两条命令在 B200 上仅改变 FlashInfer 看到的 SM 数，保存启动信息。第三条命令用归档数据在 CPU 上重放。目标芯片的实际集群拓扑、编译选择和耗时仍需独立测量。

```bash
python -m microbench.recipes.attention.dispatch dense outputs/dense_dispatch.json
python -m microbench.recipes.attention.dispatch mla outputs/mla_dispatch.json
python -m harness.validate.selection
```

### 只求耗时的执行路径

常驻实例按目标规格和捕获上限预计算可用的 GQA、MLA 启动配置及 GDN、KDA 的固定 CTA 驻留量。单次调用仍根据实际长度计算活跃分片、KV 流量、串行深度和归约。显式页表仍逐项检查。未能提前确认的启动配置会在请求到达时执行完整的合法性检查。

- GQA、MLA worker 的阶段串行衔接。普通阶段的时间为启动耗时加最长资源服务时间，解码核心使用前文的闭式解，KV 版本切换不占 GPU 时间。轻量路径直接累加阶段时间，同时用与完整路径相同的分配规则检查容量。
- V4、V4.1、GDN 和 KDA 保留有依赖的事件图。轻量路径省去诊断记录，直接传递零耗时状态事件的前驱。分段同步、读写版本和投机解码的提交、回滚仍会校验。
- V4.1 的 SWA replay 对每个 tile 边界统计超过该边界的 token 数。若压缩比例为 r，位置 p 对应的已选条目为 `min(TopK, floor(p/r))`。第 i 个条目从位置 `i × r` 起生效，因此用等差数列即可计算选中总数。该计算保留窗口起点和压缩余数。
- MHA、DSA 继续执行窗口级事件求解。完整预测和诊断接口保留原有事件、资源和派发解释。

[常驻调用示例](latency.md#连续生成)与[性能报告](../reports/latency.md#attention-轻量接口)分别说明调用方法和复测条件。

### 核对结果

在 `predict` 的 worker 输出中查看 `geometry.core_tile`、`geometry.first_tile_us` 和 `stages[].lanes`。V4 系列的融合内核在 `tile_pipelines` 中报告工作量、轮数和资源时间。只有对应阶段执行时才会返回这些字段。GDN 和 KDA 解码主核在 `traffic` 中报告状态流量。`tile_pipelines.recurrent` 给出波次数、缓冲深度、首块扣减和资源约束。整层复用同一主核事件。

例如 BF16 MLA 整层、B=2、每个请求含新 token 共 4096 个位置，固定其它资源，只将 Tensor 供给减半，主核预测从 29.37 µs 变为 30.98 µs。仅将 Copy 减半则变为 37.59 µs。该例的结果是资源干预预测，尚无独立硬件干预验证。

```bash
python -m harness.validate.attention_resources
python -m harness.validate.decode
python -m harness.validate.state_decode
python -m pytest tests/operator/test_attention_resources.py -q
```

[专项报告](../reports/attention_resources.md) 单独列出同一形状在不同 B200 卡上的结果。重放只读 [独立验证记录](../data/raw/b200/validation/attention_resources.json.gz)。重新做 GPU 实验时，`microbench.recipes.attention.mla.collect` 负责 MLA worker，`microbench.recipes.attention.recurrent_warp` 负责独立探针，`microbench.recipes.attention.state_validation` 负责独立主核。下列命令按 GDN 运行，替换为 `kda` 可采另一组。worker 从本项目的验证记录中读取模型配置和输入，重新执行本机 vLLM 并核对内核和启动几何。改用 `bf16` 或 `fp8` 可采 GQA worker。[NVML 频率记录和打包命令](calibration.md#频率采集与归档)与 NCU 计数器、正常计时分开保存。建议按 GPU UUID 和活跃时钟分组。

```bash
python -m microbench.recipes.attention.decode_worker gdn outputs/worker_gdn
python -m microbench.recipes.attention.state_validation --family gdn --out outputs/gdn.json
ncu --replay-mode application --target-processes all --profile-from-start off \
    --cache-control none --clock-control none --csv --page raw --print-units base \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors.sum,lts__t_sector_hit_rate.pct \
    --log-file outputs/state.csv python -m microbench.recipes.attention.state_validation --family gdn --counters
python -m microbench.recipes.attention.state_validation --family gdn --csv outputs/state.csv --out outputs/counters.json
python -m microbench.recipes.attention.worker_paged_decode --eviction-panel outputs/eviction.json
```

采集 GQA 驱逐计数时，将上方 NCU 命令中的输出路径改为新文件，执行模块改为 `microbench.recipes.attention.worker_paged_decode --eviction-panel --counters`。只统计 `fmhaSm` 主核，排除 workspace 清零操作。
