# ArchSim MoE — 微架构性能建模原理、仿真实现与跨芯片预测

> **Microbenchmark-Driven, Resource-Aware, Expert- and Precision-Aware MoE Microarchitecture Performance Modeling**

<div class="meta-strip"><span>详细讲解版 · 2026-12-17</span><span>ArchSim 0.1.0</span><span>单设备 · Rank-local · BF16 / FP8 / FP4</span></div>

**本文定位。** 这是可独立阅读、用于开发和维护 ArchSim MoE 模型的完整技术文档，合并并替代原 MoE-Sim V1/V1.1 数学与建模方案和 V2 资源化升级方案；不需要另外查阅这些历史文档。旧独立工程的拟议接口、目录和未实现设计不再作为当前实现契约。全文按 workload → geometry → physical execution → resource service → makespan 的逻辑推导；不仅说明实现位置，更解释每个子模型的输入、工作量、参数、公式、执行机制、数值例子与适用范围。

**源码依据。** 本次重新解包 `ArchSim.rar`，SHA-256 `937671fbf43a5a796ea39203e26cf1605bcf4188ba778768db32120a7d3f8467`，包版本 0.1.0。所有路径相对于 `ArchSim/`，行文中 `operators/`、`engine/`、`core/` 等省略前缀 `arch_sim/`。重新阅读核心 Python、校准脚本、profile 和配置，并禁用 C++ 后端复算 fixed BF16、production BF16、NVFP4 三个仓库样例；本次扩展又执行单 tile full trace 以及 FP8、Block FP8、MXFP4×MXFP8 三个配置。归档 GPU 测量、跨设备误差并非本次重测。本次未重新运行全量回归或编译 C++；此前同一源码归档的验证为 560 文件 release 校验通过、214 CPU tests 通过、1 个 GEMM FP8/Block FP8 离线重建 hash 一致性测试失败，非本次新测试结论。

**建模主线。** MoE 的物理代价由 expert 分布、实际模板、指令几何、数据布局、任务调度、资源服务与依赖共同决定。当前固定 BF16 共享 GEMM 的 MatmulTileProgram、SM placement、PanelStore 和 device FIFO，进行逐 worker/tile 事件求解；生产 BF16 压缩 K stream；四种低精度生产路径使用真实签名、聚合 sector/wave ring 和辅助 stage DAG。三种执行粒度不是同等精细的资源模型。所有路径只计本地计算与 GPU 内访存，跨卡 TP/EP 通信在本文边界之外。

**阅读导引。** 本文采用统一的五章体系：第 1 章研究与技术定位；第 2 章总体架构、语义、物理几何、资源与执行契约；第 3 章完整模型推导；第 4 章源码、Microbenchmark、参数辨识与验证；第 5 章跨芯片映射、复现与研究方向。第 3 章先讲 fixed BF16 的 grouped geometry、visitor、shared matmul、panel cache 与 worker 事件，再推导 production BF16、FP8、Block FP8、NVFP4、MXFP4×MXFP8 的 geometry、wave ring、辅助算子和 PDL。 每个核心子模型优先回答为什么建模、输入是什么、参数怎样得到、公式如何推导、执行依赖怎样求解，以及假设在哪些条件下成立。数值例明确区分人工教学值、冻结 profile CPU 模型输出与归档 GPU 实测；三者不可混用。

## 1. 相关研究、技术定位与创新空间

### 1.1 相关研究：GPU 性能建模、Grouped GEMM 与 MoE 专项研究

ArchSim MoE 的研究对象是**在给定数值语义、专家路由、kernel 实现和设备资源条件下的单卡本地执行时间**。它位于三个研究领域的交叉处：①GPU 微架构性能分析与预测，②不规则专家计算的高效 kernel 实现，③从可访问的参考硬件向目标硬件外推。前两者提供预测机制和真实执行模板，第三者决定模型的应用价值。这里保留历史研究文档 V1.1 的完整研究主线（包括论文、开源实现和专利），并结合 ArchSim 当前实现重新评估差异化问题；对关键论文和专利补充核对公开摘要、官方项目页面或公开文本，日期为 2026-12-17。不是完整系统性综述，也不宣称复现过这些工作的实验。

#### 1.1.1 GPU 性能建模及跨设备预测

| 研究（年份） | 核心建模机制 | 对 ArchSim MoE 的意义、差异和局限 |
|---|---|---|
| [Roofline](https://doi.org/10.1145/1498765.1498785)，Williams 等，2009 | 将算术强度与峰值算力、内存带宽联系起来，确定理想性能上界 | 是最基本的物理约束，不应省略。但有效 FLOPs 与一次逻辑读取无法体现 expert fragmentation、CTA 调度、cache 重复请求、pipeline fill/drain。适合作为下界或对照，而非本模型的最终时延公式。 |
| [Accel-Sim](https://engineering.purdue.edu/tgrogers/publication/khairy-isca-2020/)，ISCA 2020 | 使用 GPU 指令 trace 与可配置微架构模型，进行细粒度性能仿真和硬件计数器验证 | 说明真实执行和硬件校准的重要性。ArchSim 不追求逐条 SASS、每周期 warp scheduler 或任意 GPU kernel 功能模拟；以 tile/panel/stream 或组合服务为粒度，降低输入与计算成本。需要在同支持域对照误差、成本及证据要求。 |
| [Habitat](https://www.usenix.org/conference/atc21/presentation/yu)，ATC 2021 | 借助已有 GPU 的测量，使用 wave scaling 或学习模型外推其它设备的 DNN 训练计算时间 | 跨硬件预测与 wave 规模缩放已经存在。MoE 的不规则 M、合法模板变化、不同 expert 的局部性及精度异构需单独处理，不应把源 GPU 的每个 wave 时间直接复制到目标设备。 |
| [NeuSight](https://arxiv.org/abs/2407.13853)，2024 预印本 / ASPLOS 2025 | 将 kernel 延迟分解为 tile 子问题，通过性能定律约束的学习式估计聚合预测新模型和新 GPU | tile 粒度及未见设备的泛化是直接先例。ArchSim fixed 路径的差异在于已知 tile 的缓存访问时序和资源队列；low precision 路径仍是聚合 wave，需通过同分布留出实验检验它是否比学习式 tile 预测更稳健。 |
| [Microbenchmark-Driven Analytical Performance Modeling Across Modern GPU Architectures](https://arxiv.org/abs/2605.04178)，2026 预印本 | 针对 Blackwell B200 和 AMD CDNA3 实测原语，纳入 TMA、TMEM、Tensor Core、cache、occupancy 等，并探讨资源配置迁移 | 与 ArchSim 的微基准底座高度相关。不能把独占原语测量、Blackwell 片上存储分析或按硬件资源重算当作原创；需展示 grouped 特有的参数如何可辨识、何时可复用。 |
| [TileSight](https://arxiv.org/abs/2607.22432)（[Microsoft Research 项目页](https://www.microsoft.com/en-us/research/publication/tilesight-a-first-principles-tile-centric-analytical-gpu-performance-model-from-cores-to-clusters/)），2026 预印本 | 以 tile 作为分析单位，结合计算/数据移动的需求、依赖及存储层次，面向从 core 到 cluster 的建模 | **最直接的通用对照之一**。ArchSim 的任务窗口、资源计数和缓存复用在概念上有重合；MoE 的 expert identity、真实签名对应的融合及 mask、实测 service 的可信迁移是重点，而非重新发明 tile DAG。 |
| [ForeSight: Exploiting What NVIDIA Profilers Hide: Fast and Accurate Analytical GPU Performance Modeling](https://arxiv.org/abs/2611.13762)，2026-11 预印本 | 借助 UnitSight 补充资源计数器，复用固定等待，在目标配置上重新估计因资源压力产生的排队等待 | 与 ArchSim 将固有 ready floor 与共享队列区分的思想有交集。研究要比较真实 worker retirement、expert switching、cache fill 是否可以用稳定源参数重算；同时承认现有 Windows 以固定速率 FIFO 近似，未完成任意资源的完整压力模型。 |

同一 kernel 允许在不同研究工具中采用不同粒度：指令级工具通常能回答 warp stall 和 instruction issue 的细节，但需要更多架构/trace 信息；tile 级与 wave 级模型更容易在 CPU 侧覆盖大量 shape 和未知硬件情景，却不能无条件输出未模拟的物理事件。选用何种粒度必须匹配研究问题。ArchSim 当前尤其需要避免把 native_partial 和精确到当前模型的 exact_fast 误认为真实硬件的 cycle accuracy。

#### 1.1.2 MoE 计算、分布与 kernel 优化

| 研究（年份） | 核心机制 | 对 MoE 仿真的具体启示 |
|---|---|---|
| [MegaBlocks](https://arxiv.org/abs/2211.15841)，2022 预印本 / MLSys 2023 | 以 block-sparse 计算处理动态专家负载，减少因容量约束造成的无效工作或丢 token | 必须区分 valid assignment、allocated capacity、issued MMA；某种 backend 的对齐规则不是所有 MoE 的语义。固定 BF16 目前为 pointer array，不等于 MegaBlocks 的 block-sparse 执行。 |
| [ScatterMoE](https://arxiv.org/abs/2403.08245)，2024 | ParallelLinear 结合重排与 expert linear，降低额外 padding 和 materialization | 提醒模型须跟随实际 layout、gather 和融合边界。外部存储不 padding 不代表 Tensor Core 边界不发完整 MMA；ArchSim 的 low geometry 正是把两类计数分开。 |
| [Toward Efficient Inference for Mixture of Experts](https://proceedings.neurips.cc/paper_files/paper/2024/hash/98bf3b8505c611ac21055dd9d355c66e-Abstract-Conference.html)，NeurIPS 2024 | 表征部署瓶颈，研究动态 gating、专家缓存及负载均衡 | expert 热度和调度已有公开研究。ArchSim 使用给定 histogram 预测本地 cache/访存代价，不修改 gating，也不将 CPU offload 当作 GPU L2。 |
| [MoE-Inference-Bench](https://www.pnnl.gov/publications/moe-inference-bench-performance-evaluation-mixture-expert-large-language-and-vision)，2025 | 在 H100 上考察不同 batch、专家维度、数量、融合、量化和并行策略 | 提供 workload matrix 的参考；ArchSim 不只记录某卡上某 shape 的耗时，还需以机制参数解释并预测独立输入。 |
| [SonicMoE](https://arxiv.org/abs/2512.14080)，2025 预印本 / [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6ed5bf446f59e2c6646d23058c86424b-Abstract-Conference.html) | 面向细粒度 MoE 的 IO 优化、流水线及 tile-aware token rounding | 提示 padding 与访存/流水机制耦合。训练 forward/backward 的收益不直接等于当前推理模型的准确率；当前 ArchSim 不修改 token assignment，可比较合法输入及模板变化后的预测。 |
| [DA-MoE: Decoding the Skew](https://arxiv.org/abs/2607.23099)，2026 预印本 | 通过 Effective Experts 分布指标和 Dirichlet 生成受控路由，进行分布感知 benchmark 与 GPU 端自适应 dispatch | **最直接的 MoE 专项对照**。routing skew、tile padding、reuse、kernel 选择已有先例。当前 ArchSim auto catalog 实际不以 histogram 作直接选择键；histogram 在物理 geometry 与时延计算中起作用。因此应该比较“真实分布驱动的资源预测”和“分布感知的选核”两类任务，不能称自己已实现 DA-MoE 式 GPU dispatch。 |
| [MonoMoE](https://arxiv.org/abs/2609.04244)，2026 预印本 | 量化 Decode 采用 weight-major persistent megakernel，把 routing、量化、两级投影、激活及 reduction 放在单 launch，利用就绪标记重叠 | 反例说明传统 token-major grouped tile 的模型不能覆盖任意 fused MoE。现有 low TRTLLM 采用已观测签名的阶段图，不具备 MonoMoE 的 weight-major 全融合物理执行，需要新 lowering 与参数验证。 |

**系统级对照：** [Vidur](https://proceedings.mlsys.org/paper_files/paper/2024/hash/b74a8de47d2b3c928360e0a011f48351-Abstract-Conference.html)（MLSys 2024）与 [InferSim](https://github.com/alibaba/InferSim)（开源工程）可作为 serving/算子级性能建模的研究线索。它们与本地 kernel 的粒度不同；本文不以端到端 TTFT、TPOT 或训练 iteration 误差直接与单设备 MoE APE 比较，也不声称已经完整复现这些框架。

#### 1.1.3 公开 kernel 实现和架构文档

| 资料 | 可利用的执行证据 | 使用原则 |
|---|---|---|
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)、[scale format](https://github.com/deepseek-ai/DeepGEMM/blob/main/docs/scaling-factor-format.md) | M-grouped contiguous/masked 的 shape、对齐、scale 排布和执行要求 | 用于开发实际 backend adapter；不能仅凭同一数学 GEMM 假设支持所有布局。 |
| [CUTLASS Grouped Kernel Schedulers](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/grouped_scheduler.html) | problem visitor、grid-stride/persistent task 分配 | 是 grouped task 映射的一种真实实现，版本和具体 kernel 要冻结；不把它的遍历规则强加于所有 TRTLLM kernel。 |
| [PyTorch/Triton persistent cache-aware grouped GEMM](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/) | 调度顺序与 cache 重用的相互作用 | 支持 matched task-order 消融，不能把 cache-aware 排序本身当成预测方法的新颖性。 |
| [Transformer Engine MoE](https://docs.nvidia.com/deeplearning/transformer-engine/features/mixture_of_experts/mixture_of_experts.html)、[FlashInfer](https://github.com/flashinfer-ai/flashinfer) | grouped linear、padding、精度、融合及真实 kernel 入口 | 作为实际计算边界、合法精度与 layout 的证据来源，不是已实现的任意后端支持声明。 |
| [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)、[CUTLASS Blackwell](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html) | tcgen05、TMA、TMEM、CTA group 等指令/资源语义 | 确认模型中工作量计量、operand path、barrier 及占用的合理性；具体时间须来自 matched probe。 |

以上资料用于建立技术谱系和真实 kernel 的证据来源。未在本次对所有链接逐篇全文复现或重新核对最新版本；尤其研究预印本的正式发表状态、公开实现的最新 commit 与具体 benchmark 适用范围，需要在正式论文写作时固定。

### 1.2 公开专利与技术边界

现阶段将专利对照分为通用的算子性能评估、跨设备性能预测和 MoE 专有调度/缓存。以下以公开文本的技术要素为基础，不对权利有效性或实施自由作结论。

| 公开文本 | 主要技术要素 | ArchSim MoE 需重点区分的机制 |
|---|---|---|
| [CN120448238B](https://patents.google.com/patent/CN120448238B/zh)，AI 芯片中的算子性能评估方法、装置、设备及介质，2025-09-23 授权文本 | 依据目标芯片资源特征得到切分策略，结合分级带宽、计算核性能以及计算/搬运隐藏估算各策略耗时 | 高相关。分块、分级访存、计算搬运重叠和选择最优策略本身不能作为宽泛创新点。需要比较不规则 expert workload 如何产生物理任务、访问和 worker 生命周期，以及是否通过可辨识参数和目标重求解得到更可靠的预测。 |
| [CN121349818A](https://patents.google.com/patent/CN121349818A/zh)，一种面向 GEMM 负载的 GPU 建模方法，2026-01-16 公开 | 缓存加权带宽、访存指令感知的计算强度、资源上界、SM 利用率及耗时预测 | 与 GEMM/Grouped GEMM 的分层资源模型有交集。比较按真实专家 panel 身份驱动的请求与在途 fill、FIFO 等待及 worker 退役，区别于命中率/利用率组合预测。 |
| [US20240061972A1](https://patents.google.com/patent/US20240061972A1/en)，Method and apparatus with performance modeling，2024-02-22 公开 | 将源硬件 profile 与目标硬件属性关联，估计替换硬件后的性能 | 高相关。源 profile 与目标规格分开、利用源数据外推已有先例；研究应聚焦模板合法域、expert geometry 与 cache/并发重算以及可量化的迁移风险。 |
| [CN120806131A](https://patents.google.com/patent/CN120806131A/zh)，有限资源下大规模 MoE 模型本地推理加速方法及系统，2025-10-17 公开 | 离线 MoE 模块性能建模、路由预测、滑动窗口和专家模块调度 | 说明性能模型与专家执行调度联合已有研究。ArchSim 当前固定已知路由，只预测单设备内部执行；不承担 CPU/GPU 层级 offload。这是研究对象差异，不是侵权判定。 |
| [US20250356164A1](https://patents.google.com/patent/US20250356164A1/en)，Methods and apparatus for mixture of experts inference with full and partial hot expert buffers，2025-11-20 公开 | 依据专家访问频率保存整份/部分专家权重，并按缓存状态执行计算、预取未缓存部分 | 热专家缓存与局部权重读取已有先例。ArchSim 的 PanelStore 预测给定访问次序引起的 L2/HBM 流量，不等于发明一种 hot-expert HBM/offload 缓存机制。 |

本次对照从 V1.1 的五项公开文本出发，重新检查了相应公开页面；并未完成全部同族、引证、未公开申请或逐条权利要求比对。进一步检索可按 `grouped GEMM / 不规则矩阵乘`、`MoE / 混合专家`、`performance estimation / 微架构仿真`、`persistent / cache / expert scheduling`、`cross-device / 跨芯片` 组合，形成明确 claim chart，逐条核对必要技术特征、对照实验和适用域。公开申请 A/A1 或授权文本 B 只是文本种类，不是当前法律状态证明。本文不是专利查新、可专利性或 FTO 意见。

### 1.3 研究定位与可能的创新贡献

研究目标并不是为每种 MoE 精度构造越来越复杂的端到端拟合，而是建立以明确物理工作量、可辨识服务参数和合法执行机制为基础的预测方法。既要分析在给定 kernel 中为什么某个 histogram 比另一个慢，也要预测当目标芯片的资源比例与参考芯片不同时，延迟及瓶颈如何变化。当前 fixed、生产 BF16 与低精度模型处于不同资源建模深度，不能把未来期望的通用资源化能力作为现有研究成果。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 365" role="img" aria-label="研究交叉点：已有方法、当前模型与待验证贡献" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>研究交叉点：已有方法、当前模型与待验证贡献</title><defs><marker id="moe-1-moefull_research" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="363" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">研究交叉点：已有方法、当前模型与待验证贡献</text>
<rect x="20" y="48" width="290" height="70" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="165.0" y="71.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">GPU 性能预测</text>
<text x="165.0" y="87.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">Roofline / Accel-Sim / NeuSight</text>
<text x="165.0" y="103.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">TileSight / ForeSight</text>
<path d="M165 118V136H480V153" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-1-moefull_research)"/>
<rect x="335" y="48" width="290" height="70" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="480.0" y="71.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">MoE 物理执行</text>
<text x="480.0" y="87.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">MegaBlocks / ScatterMoE</text>
<text x="480.0" y="103.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">DA-MoE / MonoMoE</text>
<path d="M480 118V136H480V153" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-1-moefull_research)"/>
<rect x="650" y="48" width="290" height="70" rx="6" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.12"/>
<text x="795.0" y="71.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">目标资源映射</text>
<text x="795.0" y="87.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">Habitat / 微基准建模</text>
<text x="795.0" y="103.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">源设备 → 目标设备</text>
<path d="M795 118V136H480V153" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-1-moefull_research)"/>
<rect x="135" y="154" width="690" height="59" rx="6" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.12"/>
<text x="480.0" y="179.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">ArchSim MoE</text>
<text x="480.0" y="195.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">expert-aware geometry · matched service · target re-execution</text>
<path d="M480 213V233H165V249" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-1-moefull_research)"/>
<rect x="20" y="250" width="290" height="64" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="165.0" y="278.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">A · 分布与物理状态</text>
<text x="165.0" y="294.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">不同 histogram / order</text>
<path d="M480 213V233H480V249" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-1-moefull_research)"/>
<rect x="335" y="250" width="290" height="64" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="480.0" y="278.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">B · 参数可辨识性</text>
<text x="480.0" y="294.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">matched probe / holdout</text>
<path d="M480 213V233H795V249" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-1-moefull_research)"/>
<rect x="650" y="250" width="290" height="64" rx="6" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.12"/>
<text x="795.0" y="278.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">C · 资源失配迁移</text>
<text x="795.0" y="294.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">目标合法性 / blind test</text>
<text x="480" y="345" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">论文和专利创新性需要独立对照；不能将已有机制本身作为原创证明</text></svg>
<figcaption>图 1　研究交叉点：已有方法、当前模型与待验证贡献</figcaption>
</figure>

#### 主线 A：Expert-aware 物理执行建模与跨分布性能预测

设定相同总 assignments A、相同 H/I、相同精度，改变 expert histogram、实际 tile、raster 或 weight identity。总逻辑 FLOPs 不变，实际发射量、L2 请求、DRAM fill、worker 末尾和 ready stall 可能改变。可以用简单分布指标作对照，例如 $E_a=\sum_e\mathbf1(m_e>0)$，以及 $E_{eff}=A^2/\sum_e m_e^2$（这里选择的逆集中度，不声称是 DA-MoE 的精确定义）。这些统计量不足以唯一确定访问顺序、真实 tile 和缓存。例如 $[64,64]$ 与 $[32,96]$ 在 BM32 下 padded rows 相同，换到 BM64 则不同；相同 histogram 换成共享/独立 weight object 又产生不同的 HBM 访问。

已有实现基础：fixed 路径具备完整 expert task identity、两类 task order、direct/persistent worker、PanelStore、可计算的 read/fill/merge/writeback ledger 和 K-step 事件。生产 BF16 具有 signature 约束的共享 native 窗口；低精度路径具备专家级 geometry、first-touch exposure、mask 与 wave ring，但尚无逐 expert panel 的动态缓存调度。因此应以实际 fixed/production 域验证“工作量、访问次序、资源状态共同决定时间”的收益，并对低精度的压缩表达注明其边界。若未来实现新的低精度 native lowering，必须证明更细的资源模型确实改善流量、等待与 held-out 预测，而不仅是多了事件类名。

#### 主线 B：Matched Microbenchmark 与可辨识的服务参数

一个常见误区是观察到 E 增加、MoE 变慢，就拟合一个 `expert_switch_us`。实际上 E 增加可能同时改变 padding、权重 working set、problem lookup、TMA 请求序列、warp 尾部及真实 kernel 选择。如果所有因素均变化，仅靠完整 kernel latency 无法识别哪项是原因。设计匹配工作量的微基准，保持其它因素固定：比较 lookup/indexed、expert/interleaved、共享/独立 weight、short/long K、相同签名及实际 MMA 数下的 full/masked row、PDL on/off 与 graph shape。将观测时间、DRAM/L2 流量及指令计数共同用于参数辨识，而不是只比较总 latency。

令观测向量 $y_i$ 含 timing 和物理计数，参数 $\theta$ 含 primitive 或 scoped composite：

$$\hat\theta=\arg\min_{\theta\in\Theta}\sum_i\left\|D_i(\hat y_i(\theta)-y_i)\right\|^2.$$

这里 $D_i$ 归一化单位及噪声，$\Theta$ 为正值、容量、服务率等约束。可使用局部敏感度 $J_{ij}=\partial\hat y_i/\partial\theta_j$ 检查列相关性、秩、条件数，决定是否能分别发布 issue、ready、barrier、gather；不可辨识就保留复合服务。**这是一条研究方法，而不是声称现有所有校准均实现了上述优化。** 当前代码已有独立/差分 probes、受控 stage trace、mask 对照与分组 profile；部分 low projection 使用阶段观测校准，不能声称所有参数仅来自单条指令。

#### 主线 C：资源失配感知的跨芯片预测

对源硬件 $H_s$ 和目标 $H_t$，区分模板 $K_s,K_t$。若同一源模板在目标仍合法，可以比较 $T(H_s,K_s)$ 与 $T(H_t,K_s)$；目标模板重优化时再测 $T(H_t,K_t)$。若 $K_t$ 在源设备同样合法，可补 $T(H_s,K_t)$ 检查硬件与 schedule 的交互，不能把两个差值机械当成独立贡献。源 profile 不应包含 target holdout。现有同机制迁移具备重新计算目标 SM slots、容量、cache pressure、服务率、worker 或 wave；但保留部分源 ready/drain/mask/dispatch 假设，尚非任意 ISA 的自动最优模板重建。跨 B300 的绝对时延误差与 speedup/耗时比误差必须同时报告。

| 待验证假设 | 对照与消融 | 需要的独立证据 |
|---|---|---|
| A1：完整物理 geometry 优于总量或分布指标 | Aggregate Roofline、只用 A/Ea、Effective Experts 统计、均匀 histogram | 同一校准预算，留出不同 E、BM 边界、skew 与实际 issued work。 |
| A2：任务调度与缓存耦合带来额外预测价值 | 固定总权重 bytes、working-set miss proxy、去掉 pending fill、固定 wave 近似 | 相同 task set 的合法 order/worker/weight alias，比较 latency、L2/HBM traffic 和末尾 worker。 |
| B：匹配 probe 提高参数可复用性 | 端到端 grouped latency 拟合、只复用 GEMM 服务、去掉 grouped 控制或 mask 项 | 采样预算一致，检查 parameter stability、短 K、满块/尾块、缓存变化及目标迁移。 |
| C：目标资源重算优于直接缩放 | source latency 单比例缩放、固定源 MFU/命中率、关闭目标 geometry/slots 重算 | 冻结源 profile、合法 route、目标 blind 数据；绝对时延、耗时比、瓶颈转折与失效场景。 |
| D：快速求解保持物理契约 | Reference vs exact_fast vs 直接 stage 近似 | 对相同 plan/profile/initial state 逐项比较 latency、traffic、state，另外计 CPU cost。 |

可以把论文方向概括为：**Microbenchmark-Driven Performance Prediction for Irregular Expert Workloads under GPU Resource Mismatch**。研究贡献须通过以上实验建立。当前工程已经提供部分物理模型与实验基础，但 DA-MoE、TileSight、ForeSight 等尚未进行同预算、同边界的系统复现实验，不能宣称已经超越这些工作。统一架构、可追溯证据和模型等价加速是重要工程能力，不独立等同于专利创新。

### 1.4 技术定位与基本建模思想：从数学工作量到硬件执行时间

令 token t 的专家集合为 $\mathcal E_t$、routing weight 为 $g_{t,e}$。每个 expert 的有效计算是 $z_{t,e}=\mathrm{SiLU}(x_tW_{gate,e}^T)\odot(x_tW_{up,e}^T)$，$y_{t,e}=z_{t,e}W_{down,e}^T$，本地 combine 为 $\sum_{e\in\mathcal E_t\cap\mathcal E_{local}}g_{t,e}y_{t,e}$。ArchSim 不计算其数值结果，而是计算对应物理工作。EP 已经体现在 rank-local histogram 中时不再除以 EP；通信完成、同步以及多 rank 等待由外部系统处理。

为什么需要完整 histogram？例如 BM64 下，[64,64] 和 [32,96] 同为 128 assignments，却分别需要 2 和 3 个 M tiles；[128,0] 和 [64,64] 都需两个 M tiles，却分别访问一份和两份不同的权重。这两个反例分别隔离了 fragmentation 和 locality。即使均匀随机 routing 的单 expert 边缘分布近似为 $\mathrm{Binomial}(T,k/E_g)$，也不能用期望行数取代实际行数，因为 $\mathbb E[\lceil M/B_M\rceil]\ne\lceil\mathbb E[M]/B_M\rceil$。当前低精度路径只实现显式 balanced fallback；建议从 serving trace 提取整数 histogram，研究随机分布时由外层生成多个样本并分别预测。

理论资源下界 $T\ge\max_r W_r/C_r$ 中 $C_r$ 必须是相同作用域的真实速率上限；它不能描述首包 ready、容量、流水反压与 cache。实际模型可概括为 $G=\mathrm{Lower}(X,Recipe,H)$、$(T,Accounting,State)=\mathrm{Execute}(G,H,S_0)$。这里 Execute 是抽象总称，fixed/production/low 的实际资源深度不同。逻辑 FLOPs、issued FLOPs、storage、requested/sector bytes、served traffic 是五种不同口径。固定 native 路径内部 ns 和 B/ns；低精度 wave 内 µs 和 B/µs，进入 isolated DAG 时乘 1000。1 TB/s = 1000 B/ns = $10^6$ B/µs。公开 latency_us 是设备预测时间，不是 CPU wall time。

**项目目标与范围。** 以可测参考 GPU 的资源服务预测单设备本地专家计算，支持 B200 上已经证实的固定 BF16 与生产路径，逐步向 B300、自研芯片以及其它合法架构扩展。重点分析有效/实发计算、expert fragmentation、scheduler、数据局部性、精度和融合；不做模型功能仿真、逐 SASS cycle 仿真或卡间 TP/EP 网络性能。针对未知架构仅在合法模板及参数假设下预测；目标 CModel 的功能结果不等于硬件 timing。

## 2. 总体建模方案：从 Expert Workload 到物理执行

### 2.1 总体建模架构：离线参数生产、在线 Lowering 与多粒度求解

ArchSim 是单一工程、统一安装包 `arch_sim`，MoE 并不是又建一个独立的 MoeSim。架构设计应从三条彼此独立但相互关联的链路理解：①离线建立参考硬件的可测资源与服务证据；②在线将一次 MoE invocation 转换为实际后端对应的 physical workload 并求解；③跨设备按目标规格重建或缩放合法资源与工作量，再通过相同路径执行。统一的是语义、资源接口、硬件与证据、结果和部分事件执行机制，**不是把所有算子、所有精度强制降低成一种事件粒度**。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 565" role="img" aria-label="ArchSim MoE 总体架构：一个物理契约，多种执行粒度" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>ArchSim MoE 总体架构：一个物理契约，多种执行粒度</title><defs><marker id="moe-2-moefull_overall" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="563" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">ArchSim MoE 总体架构：一个物理契约，多种执行粒度</text>
<rect x="20" y="49" width="920" height="54" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="480.0" y="72.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">L0 · Problem / Semantics</text>
<text x="480.0" y="88.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">rank-local histogram · H/I · precision · boundary · cache / graph</text>
<path d="M480 103L480 119" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-2-moefull_overall)"/>
<rect x="20" y="120" width="920" height="54" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="480.0" y="143.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">L1 · Recipe &amp; Geometry</text>
<text x="480.0" y="159.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">固定模板 / 生产 BF16 signature / low precision catalog</text>
<path d="M480 174L480 190" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-2-moefull_overall)"/>
<rect x="20" y="191" width="920" height="57" rx="6" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.12"/>
<text x="480.0" y="215.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">L2 · ExecutionPlan</text>
<text x="480.0" y="231.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">TaskProviderSpec · TensorDesc · WorkAmount · ComputePrecision · Evidence</text>
<path d="M480 248V263H170V282" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-2-moefull_overall)"/>
<path d="M480 248V282" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-2-moefull_overall)"/>
<path d="M480 263H790V282" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-2-moefull_overall)"/>
<rect x="20" y="282" width="290" height="75" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="165.0" y="307.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Fixed BF16</text>
<text x="165.0" y="323.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">MatmulTileProgram</text>
<text x="165.0" y="339.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">direct / static_strided</text>
<rect x="335" y="282" width="290" height="75" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="480.0" y="307.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Production BF16</text>
<text x="480.0" y="323.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">ProductionMatrix</text>
<text x="480.0" y="339.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">persistent K-stream</text>
<rect x="650" y="282" width="290" height="75" rx="6" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.12"/>
<text x="795.0" y="307.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">FP8 / Block / FP4 / MX</text>
<text x="795.0" y="323.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">waves.schedule / events</text>
<text x="795.0" y="339.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">sector + ring + aux DAG</text>
<path d="M165 357V375H315V392" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-2-moefull_overall)"/>
<path d="M480 357V375H315V392" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-2-moefull_overall)"/>
<path d="M795 357L795 392" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-2-moefull_overall)"/>
<rect x="20" y="393" width="590" height="63" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="315.0" y="420.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Native Windows</text>
<text x="315.0" y="436.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">SM placement · panel cache · shared FIFO · event timing</text>
<rect x="630" y="393" width="310" height="63" rx="6" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.12"/>
<text x="785.0" y="420.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Isolated DAG</text>
<text x="785.0" y="436.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">独立 service domain · exact/fast</text>
<path d="M315 456V471H480V490" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-2-moefull_overall)"/>
<path d="M785 456V471H480V490" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-2-moefull_overall)"/>
<rect x="20" y="491" width="920" height="50" rx="6" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.12"/>
<text x="480.0" y="512.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">L5 · PredictionResult</text>
<text x="480.0" y="528.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">makespan · work/traffic · timeline · hash · model coverage · evidence</text>
<text x="480" y="559" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">L3 hardware/profile 与 L4 solver 绑定；两条执行路径不是任意算子共享一个时钟的证明</text></svg>
<figcaption>图 2　ArchSim MoE 总体架构：一个物理契约，多种执行粒度</figcaption>
</figure>

#### 2.1.1 六层建模及责任边界

| 层次 | 主要输入 | 中间结果 | 职责与不承担的事情 |
|---|---|---|---|
| L0 — Problem / Semantics | local/global experts、T、topk、histogram、H/I、precision、boundary | `ProblemSpec`、已校验的本地 assignment、TensorDesc | 确定执行什么；不生成平均效率，不替代 router 数值计算。 |
| L1 — Recipe & Geometry | 实际 signature 或受限 route catalog、合法 tile、cluster、dtype/layout、profile | 各 stage 的有效 M/N/K、issued work、packed storage、output tasks | 确定用什么 kernel 机制执行；不把 signature 解析成功等同于真实 scheduler 已知。 |
| L2 — Physical Plan | geometry、模板、task order、状态与证据 | `ExecutionPlan`、`TaskProviderSpec`、`ComputePrecision`、`WorkAmount` | 表达物理任务、数据身份和执行契约。fixed/production 由 provider 物化任务；低精度以 wave 参数为计划，不虚构逐地址事件。 |
| L3 — Hardware & Service | `device.json`、架构能力、footprint、primitive/compound profile | placement constraints、资源 scope、L2/HBM 服务率、copy/ready、MMA/辅助服务 | 容量与服务分开；已测的 primitive、推断的 composite 与目标 scenario 分开。 |
| L4 — Execution | `ExecutionPlan` + profile + 初态 | worker/slot/copy/MMA 时间、cache 状态、DAG 节点完成时刻 | native windows 处理资源准入与共享 FIFO；low wave 则以预计算的 service interval 和依赖求解，不宣称相互任意竞争。 |
| L5 — Result & Verification | 时间线、计数、profile 与 plan hash、独立 GPU 测量 | `PredictionResult`、coverage、APE、资源干预 | 返回设备时间与支持域；将编译/host dispatch、未实现的状态和卡间通信排除，不能用 GPU profile 误差覆盖所有机制缺失。 |

从数学上，将整个仿真抽象为：

$$P=\mathrm{Validate}(W,B),\quad R=\mathrm{Select}(P,H,\mathcal E),\quad G=\mathrm{Lower}(P,R,H),\quad (T,\Lambda,S')=\mathrm{Solve}_{R}(G,H,S_0).$$

这里 $W$ 是数学 workload，$B$ 是 boundary，$H$ 是 inventory、资源与 service profile，$\mathcal E$ 是已观测的模板和参数证据，$R$ 是 recipe，$G$ 是物理计划，$\Lambda$ 是统计/trace，$S_0,S'$ 为模型初态和终态。下标 R 强调当前不同 recipe 有不同的求解粒度；统一计划不意味着所有路径共享同一动态事件主循环。

#### 2.1.2 离线：如何把真实 GPU 变成可计算的模型参数

离线阶段在真实设备上采集 architecture inventory、kernel signature、microbench 控制、实际 kernel per-stage 时间和 counter。原始记录经 `harness/calibrate` 中各模型生产脚本转换为共享及专用 profile，经过 digest/manifest 校验，再供 CPU 预测使用。区分四类数据：①设备规格，例如 SM 数、显存/L2 容量、nominal precision peak；②相同指令或资源域的 measured primitive，例如 copy/ready 和辅助算术吞吐；③包含不可独立辨识开销的 template service，例如 grouped_commit、mask/gather、fused drain；④后端 route catalog，它记录实际 dispatch 和 signature，不是时间查表。归档独立完整 kernel 数据用于验证，阶段 trace 参与部分组合服务的校准。Profile 由该证据链约束，不是任意修改常数使预测贴近每个样本。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 405" role="img" aria-label="离线参数生产与在线预测：实测证据进入模型的路径" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>离线参数生产与在线预测：实测证据进入模型的路径</title><defs><marker id="moe-3-moefull_offline" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="403" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">离线参数生产与在线预测：实测证据进入模型的路径</text>
<text x="240" y="53" font-size="15" text-anchor="middle" font-weight="650" fill="#3276b5">离线 · 测量与辨识</text>
<text x="720" y="53" font-size="15" text-anchor="middle" font-weight="650" fill="#168476">在线 · 物理执行与求解</text>
<rect x="25" y="68" width="430" height="57" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="240.0" y="92.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Inventory + microbench</text>
<text x="240.0" y="108.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">MMA / copy / visitor / retention</text>
<rect x="505" y="68" width="430" height="57" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="720.0" y="92.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">ProblemSpec</text>
<text x="720.0" y="108.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">histogram · precision · boundary</text>
<path d="M240 125L240 146" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-3-moefull_offline)"/>
<path d="M720 125L720 146" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-3-moefull_offline)"/>
<rect x="25" y="146" width="430" height="57" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="240.0" y="170.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Raw data + stage traces</text>
<text x="240.0" y="186.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">GPU time / correctness / signature</text>
<rect x="505" y="146" width="430" height="57" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="720.0" y="170.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Recipe lowering</text>
<text x="720.0" y="186.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">geometry / tile / wave / worker</text>
<path d="M240 203L240 224" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-3-moefull_offline)"/>
<path d="M720 203L720 224" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-3-moefull_offline)"/>
<rect x="25" y="224" width="430" height="57" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="240.0" y="248.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">harness.calibrate</text>
<text x="240.0" y="264.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">controls / flow / auxiliary / dispatch</text>
<rect x="505" y="224" width="430" height="57" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="720.0" y="248.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Bind target resource profile</text>
<text x="720.0" y="264.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">placement / capacity / rate / ready</text>
<path d="M240 281L240 302" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-3-moefull_offline)"/>
<path d="M720 281L720 302" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-3-moefull_offline)"/>
<rect x="25" y="302" width="430" height="57" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="240.0" y="326.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Frozen profiles + catalog</text>
<text x="240.0" y="342.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">scope · hash · evidence</text>
<rect x="505" y="302" width="430" height="57" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="720.0" y="326.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Solve + report</text>
<text x="720.0" y="342.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">native Windows 或 isolated DAG</text>
<path d="M455 330H480V251H505" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-3-moefull_offline)"/>
<text x="480" y="395" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">完整 kernel holdout 与迁移盲测独立于参数校准</text></svg>
<figcaption>图 3　离线参数生产与在线预测：实测证据进入模型的路径</figcaption>
</figure>

当前发布路径中 fixed BF16 与 production BF16 共同消费 `profiles/sm100/b200/common/{fixed,production}.json`，因此没有两份独立且互不一致的“MoE 整卡 HBM 带宽”。四个低精度 profile 位于 `profiles/sm100/b200/moe/`，带相同架构/设备标识和单独精度/签名 catalog；其中 low L2/HBM service 折入了对应阶段的有效 exposure，不能直接作为 fixed native FIFO 的速率参数。见第 4 章实际参数来源与校准方法。

#### 2.1.3 在线：从 API 到三种实际执行形态

`arch_sim.api.predict` 规范化 ProblemSpec，交给 `registry.lower` 选择注册 recipe，构造 `ExecutionPlan`；`api.execute` 包装为独立 `Invocation` 并通过 `Session.run` 绑定硬件、profile、初态、solver。Native schema 由 设备 recipe runner 或 `native.run` 调用实现；low schema 进入 `runtime.build/run/estimate`，采用 `waves.schedule/events` 和 `isolated.reference/fast`。轻量 `ArchSim.latency()` 可以走专门快速路径，减少详细 plan/result 构造，其返回值单位为秒，不能和详细 API 的 µs 混用。

| 执行形态 | 当前 MoE 使用方式 | 能够表达 | 不应从其结果推断 |
|---|---|---|---|
| 通用显式 Resource DAG (`engine/reference.py`) | 统一底座支持显式 EventSpec / ResourceDemand / AccessDemand、capacity、state；low isolated 将已计算好的服务节点包装为独立域 | 对显式资源域可推进依赖、rate demand 与容量约束；`isolated` 特例可求真实模型的 DAG critical path | 低精度 stage 节点已被折算为 fixed duration，不能由通用 engine 重新计算其内部 HBM/TC 争用。 |
| Native worker windows (`engine/windows.py`) | fixed grouped、受限 production BF16 | 真实模型 task 顺序、每 SM 放置、事件时钟、panel LRU/pending/dirty、共享 FIFO 与 K-ring 或 K-stream | 固定 FIFO 不做任意动态重分 rate；复合阶段不能解释到每条 SASS 或 bank；native graph-local cache 非跨任意层共享状态。 |
| Isolated wave/stage DAG (`isolated.py`) | FP8、Block FP8、NVFP4、MXFP4×MXFP8 | 实际签名 geometry、wave 内 copy/MMA/ready 依赖、精度/scale/sector、aux lane、局部 graph overlap | 无逐 expert panel LRU、无任意 worker 退役、无相邻 kernel 全资源竞争；PDL 比例是校准先验。 |

三条路径的共同原则为：都必须拥有明确的 boundary、work/traffic 口径、profile、template 假设和状态；相同数学输入并不保证相同模型结果。如果更精细的机制缺乏数据，可以保留有证据的 composite 而不是伪造独立原语。`native_partial` 与 `diagnostic` 表示覆盖和证据限制，不能以名称判断预测准确率。

#### 2.1.4 公共硬件模型及作用域

在架构语义层，SM100 模板通过 capability registry 验证 TMA、TMEM、tcgen05 等需求；设备层使用 num_sms、cache capacity、peak、memory capacity 等实际配置。Native placement 为每个工作组绑定 SM、资源池与模板 footprint；通用 explicit reference 中容量/服务是不同资源对象。当前 B200 MoE fixed 使用每 SM 的 local tensor/commit/copy/readout lane 和整卡共享 L2/HBM（必要时 ingress）FIFO。多 CTA 的 L2/HBM 请求进入**同一个**总线预约域，而非每 CTA 各拥有整卡带宽。低精度 wave 则将活跃 cluster 数映射到实测聚合 rate，未在同一个 FIFO 上逐请求推进。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 377" role="img" aria-label="Native fixed / BF16 的资源作用域：局部执行与整卡共享访存" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Native fixed / BF16 的资源作用域：局部执行与整卡共享访存</title><defs><marker id="moe-4-moefull_hardware" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="375" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">Native fixed / BF16 的资源作用域：局部执行与整卡共享访存</text>
<rect x="20" y="50" width="290" height="83" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="165.0" y="79.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">SM 0 · local</text>
<text x="165.0" y="95.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">TC / commit / copy / readout</text>
<text x="165.0" y="111.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">RF · SMEM · TMEM · CTA slot</text>
<path d="M165 133V148H480V164" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none"/>
<rect x="335" y="50" width="290" height="83" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="480.0" y="79.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">SM 1 · local</text>
<text x="480.0" y="95.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">TC / commit / copy / readout</text>
<text x="480.0" y="111.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">RF · SMEM · TMEM · CTA slot</text>
<path d="M480 133V148H480V164" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none"/>
<rect x="650" y="50" width="290" height="83" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="795.0" y="79.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">SM … · local</text>
<text x="795.0" y="95.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">TC / commit / copy / readout</text>
<text x="795.0" y="111.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">RF · SMEM · TMEM · CTA slot</text>
<path d="M795 133V148H480V164" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none"/>
<rect x="20" y="165" width="920" height="55" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="480.0" y="188.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">L2 shared FIFO + PanelStore</text>
<text x="480.0" y="204.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">read/sector store · resident / pending / dirty · shared service rate</text>
<path d="M480 220L480 242" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-4-moefull_hardware)"/>
<rect x="20" y="243" width="920" height="53" rx="6" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.12"/>
<text x="480.0" y="265.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">HBM shared FIFO</text>
<text x="480.0" y="281.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">miss fill · eviction writeback · aggregate device service</text>
<text x="480" y="322" font-size="13" text-anchor="middle" font-weight="650" fill="currentColor">Native：多个 worker 竞争同一 FIFO；low precision：按 wave load 估计聚合带宽</text>
<text x="480" y="346" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">资源作用域示意，非真实 GPU 分区、cache bank 或 NoC 拓扑</text></svg>
<figcaption>图 4　Native fixed / BF16 的资源作用域：局部执行与整卡共享访存</figcaption>
</figure>

上图仅表示模拟器资源作用域及数据路径，不代表 NVIDIA 真实 L2 slices、GPC/NoC 或 HBM channel 内部拓扑。物理容量（RF、SMEM、TMEM、CTA slots）、服务带宽（TC、copy、L2/HBM）、控制依赖（slot reuse、ready、commit、release）不能混为一个效率。对于另一个架构，如果没有相同 instruction、copy/accumulator 语义，应新增合法 recipe，不能仅改设备字符串。

#### 2.1.5 当前工程目录与实际模块责任

下面列出与 MoE 直接关联的路径，不是未来拟议目录。为简洁省略 GEMM/Attention 专有实现及大部分 raw files。

| 路径（相对于 `ArchSim/`） | 主要对象/职责 |
|---|---|
| `arch_sim/api.py`, `registry.py`, `latency.py` | `predict/lower/execute`、Session、轻量统一 API，recipe 选择及错误状态 |
| `arch_sim/core/{plan,validate,physical,quantization,scaling,result}.py` | IR、单位与合法性、工作量/sector、量化编码、设备映射、结果契约 |
| `arch_sim/operators/moe/{__init__,routing,auxiliary}.py` | expert 身份/本地 histogram、Graph execution 协议、量化/路由/combine demand |
| `arch_sim/operators/moe/recipes/sm100/{fixed,precision,signature,waves,runtime}.py` | fixed geometry、低精度边界与选签名、wave 服务、plan 与结果绑定 |
| `arch_sim/operators/common/recipes/sm100/{catalog,program,matmul,production,workers,tiles,compiled}.py` | 共享 MatmulTileProgram、native provider、生产 BF16、实际 worker 生成与专项加速适配 |
| `arch_sim/hardware/{registry,profile,allocation}.py`, `hardware/arch/sm100/` | device/capability、模板 footprint、allocation rounding、profile service |
| `arch_sim/engine/{binding,reference,windows}.py`, `resources/{placement,service}.py` | 显式 DAG、native windows、资源容量及服务仲裁 |
| `arch_sim/memory/{cache,panels}.py` | generic RegionCache 与 native PanelStore，维护 LRU、pending 和 dirty |
| `arch_sim/isolated.py`, `arch_sim/fast/`, `arch_sim/native.py` | 独立 stage DAG、同契约关键路径、可选 C++ 执行/快速路径 |
| `microbench/primitives/sm100/{moe,fixed,gemm}/`, `microbench/recipes/moe/` | 固定 grouped、公共原语、真实库执行、精度、PDL/graph/cases 采集 |
| `harness/calibrate/sm100/`, `harness/validate/`, `harness/release/` | profile 构造、独立评分与发布完整性 |
| `data/raw/b200/{fixed,production,moe}/`, `data/sources/`, `profiles/`, `reports/` | 原始样本、归档参数证据、冻结配置、验证与跨设备报告 |

工程依赖的设计意图是 operator 生成语义和模板，公共模块处理硬件与执行；当前实际 `common/recipes/sm100/program.py` 会 import MoE 的 `tiles` 及 Attention `Dense`，`workers.py` 也 import 专有 sparse provider。这是**公共配方装配层中的实际依赖**，不可将它说成完全算子无关的通用 core。若要接入 ElementWise/Norm 或自研芯片，应该新建合法 lowering 和共享原语，而不是在 MoE 复制独立全局调度器。当前所有 native API 每次只允许一个 invocation、无外部 dependency；跨算子计算/通信资源调度属于后续工作。

#### 2.1.6 当前 MoE 路径及适用域

| 路径 | 执行机制 | 支持边界 | 当前限制 |
|---|---|---|---|
| `moe.sm100.grouped_fixed_bf16` | `moe.grouped` geometry → common `MatmulTileProgram` → `Windows` | 已准备本地专家，W13/W2 或两者加 SwiGLU | 128×64×64 BF16，2 slots，单 CTA/SM；不是库任意选核 |
| 生产 BF16 | `common/production.py::expert` → `workers.production` → `ProductionMatrix` | prepared router logits → combined tokens | TRTLLM 已观测图签名、TP1/EP1、有限 T/E |
| FP8、Block FP8、NVFP4 | `moe/recipes/sm100/runtime.py::build` → `waves.schedule/events` | prepared router logits → combined tokens | 已观测或受限 inferred dispatch，aggregate sector/wave |
| MXFP4×MXFP8 | 同一 low runtime，独立 precision/storage/route | `prepared_mxfp8_to_local_combined_tokens` | 全局 top-k 与输入量化已在边界外；不计 EP 传输 |

公共执行底座用 `core/plan.py`、`hardware/registry.py`、`resources/placement.py`、`memory/panels.py`、`engine/windows.py`、`isolated.py`。统一发生在 WorkAmount、TensorDesc、ExecutionPlan、profile 绑定及部分真正执行底座；MoE 保留独立 histogram、visitor、签名识别、量化和 routing/combine lowering。`Session` 及 native low runtime 拒绝多 invocation/dependency，不能据此宣称可模拟 MoE 与 Attention 同时争抢整卡资源。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-label="图　MoE 当前实际软件架构" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　MoE 当前实际软件架构</title><defs><marker id="moe-5-mo1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　MoE 当前实际软件架构</text>
<path d="M170.7 115 V129.0 H170.7 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-5-mo1a)"/>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-5-mo1a)"/>
<path d="M789.3 115 V129.0 H789.3 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-5-mo1a)"/>
<path d="M170.7 209 V223.0 H248.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-5-mo1a)"/>
<path d="M480.0 209 V223.0 H248.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-5-mo1a)"/>
<path d="M789.3 209 V223.0 H712.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-5-mo1a)"/>
<path d="M248.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-5-mo1a)"/>
<path d="M712.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-5-mo1a)"/>
<rect x="24.0" y="49" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">本地专家 BF16</text>
<text x="170.7" y="93" text-anchor="middle" font-size="11" fill="currentColor">histogram / experts / stage shapes</text>
<rect x="333.3" y="49" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">生产 BF16</text>
<text x="480.0" y="93" text-anchor="middle" font-size="11" fill="currentColor">router logits / 签名 / local shapes</text>
<rect x="642.7" y="49" width="293.3" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="789.3" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">低精度</text>
<text x="789.3" y="93" text-anchor="middle" font-size="11" fill="currentColor">4 precision × signature catalog</text>
<rect x="24.0" y="143" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Fixed grouped lowering</text>
<text x="170.7" y="187" text-anchor="middle" font-size="11" fill="currentColor">Tile / bank / visitor</text>
<rect x="333.3" y="143" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Production expert lowering</text>
<text x="480.0" y="187" text-anchor="middle" font-size="11" fill="currentColor">持久 worker / fused W13</text>
<rect x="642.7" y="143" width="293.3" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="789.3" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Low runtime build</text>
<text x="789.3" y="187" text-anchor="middle" font-size="11" fill="currentColor">geometry / quantization / waves</text>
<rect x="24.0" y="237" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="248.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">共享 native Windows</text>
<text x="248.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">MatmulTileProgram / ProductionMatrix / PanelStore</text>
<rect x="488.0" y="237" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="712.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Isolated service DAG</text>
<text x="712.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">wave recurrence / stage service</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">统一 PredictionResult / ArchSim</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">计时边界、计数、profile hash、限制与 trace</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">当前代码有不同执行形态，不把 stage DAG 标成全路径动态资源竞争</text></svg>
<figcaption>图 5　MoE 当前实际软件架构。当前代码有不同执行形态，不把 stage DAG 标成全路径动态资源竞争</figcaption>
</figure>

### 2.2 数学工作量、rank-local 分布与计时边界

以 H 为 hidden size、I 为本地 FFN intermediate size，专家 e 处理 $m_e$ 个 assignment，$A=\sum_e m_e$。W13 合并 gate/up，W2 下投影：

$$ (N_{13},K_{13})=(2I,H),\quad (N_2,K_2)=(H,I),\qquad F_{valid}=2\sum_e m_e(N_{13}K_{13}+N_2K_2)=6AHI. $$

若已给 TP 后的 N/K，则按实际 local shape 计；**不再除一次 EP**。固定模板输入直接提供本地 expert workload；低精度生产输入还含 `num_tokens=T`、`global_num_experts=E_g`、`num_experts=E_l`、`topk=k`、`expert_offset=o`、`ep`、`tp`。`routing.py::histograms` 校验 $E_l EP=E_g$（partition 检查位于 `precision.normalize`）、$0\le m_e\le T$，以及

$$ T\max(0,k-E_g+E_l)\le A\le T\min(E_l,k). $$

无有效专家的低精度输入返回 unsupported，不拿零耗时替代。`distribution='balanced'` 才允许生成 $m_j=\lfloor(Tk+E_g-1-o-j)/E_g\rfloor$；否则必须输入实际 histogram/histograms。多个 route 的 latency/service 取均值，work/traffic 为各 route 的总量，不能拿总量除均值估计单 route MFU。不同长度 histogram 是任务分布而非全局请求序列。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-label="图　从全局 Top-K 到本地专家物理任务" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　从全局 Top-K 到本地专家物理任务</title><defs><marker id="moe-6-mo2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　从全局 Top-K 到本地专家物理任务</text>
<path d="M480.0 115 V129.0 H170.7 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-6-mo2a)"/>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-6-mo2a)"/>
<path d="M480.0 115 V129.0 H789.3 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-6-mo2a)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-6-mo2a)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-6-mo2a)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">T tokens × global top-k</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">外部路由 / 传输不由本仿真器完成</text>
<rect x="24.0" y="143" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Rank 0</text>
<text x="170.7" y="187" text-anchor="middle" font-size="11" fill="currentColor">E_l 个专家 / local histogram</text>
<rect x="333.3" y="143" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Rank r</text>
<text x="480.0" y="187" text-anchor="middle" font-size="11" fill="currentColor">E_l 个专家 / local histogram</text>
<rect x="642.7" y="143" width="293.3" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="789.3" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">其他 rank</text>
<text x="789.3" y="187" text-anchor="middle" font-size="11" fill="currentColor">各自输入与网络时序</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">本次仅选一个 rank</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">W13 → SwiGLU / quant → W2 → local combine</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">有效 FLOP / 物理 tile / padding / bytes</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">不把 EP 再除一次；不把本地 combine 等同 AllToAll</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">rank-local 输入是已确定分布或明确 balanced 假设</text></svg>
<figcaption>图 6　从全局 Top-K 到本地专家物理任务。rank-local 输入是已确定分布或明确 balanced 假设</figcaption>
</figure>

| Boundary | 包含 | 不包含 |
|---|---|---|
| `prepared_local_experts_to_uncombined_rows` | 本地专家 W13、SwiGLU、W2 | router、weighted combine、网络 |
| `prepared_w13` / `prepared_w2` | 单固定 grouped projection | 其他 kernel |
| `prepared_router_logits_to_combined_tokens` | 本地 routing/准备、投影、量化（按精度）、本地 combine | router logits 计算与卡间网络 |
| `prepared_mxfp8_to_local_combined_tokens` | 已准备 MXFP8 输入、indices/weights、本地 mapping、专家及 combine | 全局 top-k、输入量化和 EP 网络 |

签名 parser 中另有 `prepared_routing_to_combined_tokens`，但当前 low `normalize` 不接受该外部边界；不能把 parser 的识别范围视为 API 支持范围。

## 3. MoE 核心子模型、参数与完整仿真求解

### 3.1 输入、geometry、逻辑与实发

`operators/moe/__init__.py::experts` 接受 `histogram` 或 `experts`（互斥）；显式 expert 包含 `id,rows,weight,capacity`，weight string 可以表达物理权重共享，capacity≥rows。`fixed.geometry` 的 `intermediate_size` 与 production 的 `inter_size` 不同。只接受 BF16 pointer_array；stage_shapes 的 N/K 为 8 倍数，完整 local boundary 必须使用默认 W13/W2 shape。`local_assignments` 必须与有效行数一致，allocated capacity 参与 footprint 而不自动作为有效工作。

令 $B_M=128,B_N=B_K=64,k_a=16$，对每个 projection：

$$ q_m=\sum_e\lceil m_e/B_M\rceil,\quad q_n=\lceil N/B_N\rceil,\quad S=\lceil K/B_K\rceil,\quad Q=q_mq_n. $$
$$ F_{issued}=2QSB_MB_NB_K,\qquad I_{mma}=4QS,\qquad F_{logical}=2AN K. $$

`fixed.geometry` 的 padded_rows=$128q_m$，有效 work/issued ratio 不是 utilization；SMEM fill 计完整 $(128+64)64\cdot2 QS$；`requested_bytes` 为逻辑 panel 参考 $2K(q_n A+q_m N)$，并不等于 actual L2 sectors。storage 为 $2(\sum capacity_e K + E_w NK + AN)$，其中 $E_w$ 是不同 weight ID 数（包含不活跃 expert）；`logical_weight_bytes` 仅活跃唯一 weight ID。真实 `MatmulTileProgram.panels` 对末尾 K 按 16 BF16 elements 向上对齐，输出实际有效 m/n。不能因 M 尾小而减少完整 tile MMA。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-label="图　不规则专家行数如何形成物理 tile" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　不规则专家行数如何形成物理 tile</title><defs><marker id="moe-7-mo3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　不规则专家行数如何形成物理 tile</text>
<path d="M170.7 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-7-mo3a)"/>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-7-mo3a)"/>
<path d="M789.3 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-7-mo3a)"/>
<path d="M480.0 209 V223.0 H248.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-7-mo3a)"/>
<path d="M480.0 209 V223.0 H712.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-7-mo3a)"/>
<path d="M248.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-7-mo3a)"/>
<path d="M712.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-7-mo3a)"/>
<rect x="24.0" y="49" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">E0: 1 行</text>
<text x="170.7" y="93" text-anchor="middle" font-size="11" fill="currentColor">1 × BM128；127 padded</text>
<rect x="333.3" y="49" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">E1: 128 行</text>
<text x="480.0" y="93" text-anchor="middle" font-size="11" fill="currentColor">1 × BM128；满 tile</text>
<rect x="642.7" y="49" width="293.3" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="789.3" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">E2: 165 行</text>
<text x="789.3" y="93" text-anchor="middle" font-size="11" fill="currentColor">2 × BM128；91 padded</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">q_m = 4</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">每个专家独立向上取整，不能将 A 合并除 BM</text>
<rect x="24.0" y="237" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">W13</text>
<text x="248.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">N=2I, K=H</text>
<rect x="488.0" y="237" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="712.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">W2</text>
<text x="712.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">N=H, K=I</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Q = q_m × ceil(N/64)</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">每 tile ceil(K/64) 个 K-step，每步 4 MMA</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">示例只展示 geometry，实际任务顺序与 cache 由 visitor 决定</text></svg>
<figcaption>图 7　不规则专家行数如何形成物理 tile。示例只展示 geometry，实际任务顺序与 cache 由 visitor 决定</figcaption>
</figure>

复算示例 H=4096、I=1536、hist=[1,7,16,31,64,100,128,165]：A=512、$q_m=9$、padded=1152。W13 有 432 tiles、64 K-steps、110592 MMA；W2 576 tiles、24 steps、55296 MMA；逻辑 19.327352832 GFLOP、实发 43.486543872 GFLOP，44.44% 有效几何比。改变 BM 或 expert 分布必须重新计算，不用该比值乘任意 kernel peak。

### 3.2 Task provider、visitor 和 placement

`fixed.tiles` 返回 `[expert_id,weight_id,m_tile,n_tile,valid_m,valid_n]`。支持 `order=expert,mapping=lookup`、`expert/indexed`、`interleaved/indexed`。expert-major 遍历 expert → M → N；interleaved 按 M → N → expert 跳过空 tile。`program.py::program` 对 lookup 取 $\lceil\log_2 E_l\rceil$，每 tile visitor 时间为 `visit + levels*lookup`；indexed 无 lookup 层数。`schedule=direct` 每个 CTA 退役释放，`static_strided` worker 固定 stride，workers 需≤SM 数，默认取当前 SM 数。当前固定 profile 1 CTA/SM，不能通过增大 `workers` 模拟任意 occupancy 或 cluster。每次 admission 受 `Placement` 的模板容量检查；空 worker 或少量尾 tile 不会得到虚假的整卡带宽。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-label="图　同一 task set 的两种 worker 策略" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　同一 task set 的两种 worker 策略</title><defs><marker id="moe-8-mo4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　同一 task set 的两种 worker 策略</text>
<path d="M248.0 115 V129.0 H248.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-8-mo4a)"/>
<path d="M248.0 115 V129.0 H712.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-8-mo4a)"/>
<path d="M712.0 115 V129.0 H248.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-8-mo4a)"/>
<path d="M712.0 115 V129.0 H712.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-8-mo4a)"/>
<path d="M248.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-8-mo4a)"/>
<path d="M712.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-8-mo4a)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-8-mo4a)"/>
<rect x="24.0" y="49" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Expert-major</text>
<text x="248.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">E0 E0 E1 E1 E2 E2</text>
<rect x="488.0" y="49" width="448.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="712.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Interleaved</text>
<text x="712.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">E0 E1 E2 E0 E1 E2</text>
<rect x="24.0" y="143" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Direct</text>
<text x="248.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">tile 结束 → 释放 / 新 claim</text>
<rect x="488.0" y="143" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="712.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Static strided</text>
<text x="712.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">p, p+P, p+2P ...</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">共享 PanelStore 和 L2/HBM FIFO</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">访问顺序、weight ID、活跃队列决定流量与等待</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Kernel end</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">最后一个 tile/store drain 完成</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">不同序列可能拥有相同 FLOPs 但不同 cache 和 makespan</text></svg>
<figcaption>图 8　同一 task set 的两种 worker 策略。不同序列可能拥有相同 FLOPs 但不同 cache 和 makespan</figcaption>
</figure>

### 3.3 共享 MatmulTileProgram：双槽、copy-ready、MMA 与写回

核心不再是 V1.2 的固定全段 rate，而是 `operators/common/recipes/sm100/matmul.py::MatmulTileProgram.execute` 和 `engine/windows.py`。对每 tile 及 step i，A identity=(stage,a,expert,m,i)，B=(stage,b,weight,n,i)，payload 分别为 valid rows/cols 乘 $32\lceil k_i/16\rceil$ B。`Sequence.bank` 将 B 映射到 weight bank，首 kernel A 可用 activation bank，其他中间对象固定 bank。相同 weight string 与 bank 是模型级共享身份，不等于真实物理地址。

每个 K-step 的 `port.read(t, panels)` 经 cache hit/pending/miss、共享 L2/HBM 请求给出 deadline 和是否发生 miss / pending 等待的二值标志（不是字节 miss fraction）。固定 grouped 读取 `s2_ready`,`s2_miss`、`grouped_wait`,`grouped_issue`,`tc_ns`：首两槽可在 t 同时提出；第 i≥2 步的 refill latency floor 扣去已支付 issue 时间，且实际 copy 需要等待 memory deadline。若 profile pipeline 开启、depth=2，则还检查 ingress，和普通 fixed GEMM 的 matched hot refill 不是同一规则。

设 $d_i$ 为 memory/ingress 约束，$L_i=\max(0,L_{ready}+\mu_iL_{miss}-\mathbb{1}_{i\ge2}I_{issue})$（grouped 路径），copy 发起时刻 $a_i$，数据可用时间至少

$$ r_i\ge\max(d_i,a_i+L_i),\quad b_i\ge\max(r_i,c_{i-1}),\quad c_i=b_i+T_{tc}+T_{wait}. $$

普通 Python reference `Port` 不提供 detach/attach，故可选 ticket 分支不执行。slot ready 直接取该次请求的 FIFO deadline 和 ready floor 的最大值。若尚有 i+2，先收 `grouped_issue` 后才能 refill，最后一轮不再多收费。末尾 TMEM 读出 `grouped_readout`，有效 payload 为 $2m_i n_j$，scalar output 按 probe 的 4×sector traffic 写入 L2；写回与 `masked_store/scalar_store` 取完成 join。不同资源的 port span 是测量/执行约束，尚非每条 tcgen05 指令或 RF/TMEM bank 精确仿真。

<figure class="diagram"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 252" role="img" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%"><title>图　固定 grouped 两槽的因果顺序</title><rect x="1" y="1" width="958" height="250" rx="12" stroke="currentColor" stroke-opacity=".22" fill="currentColor" fill-opacity=".025"/><text x="24" y="28" font-size="18" font-weight="700" fill="currentColor">图　固定 grouped 两槽的因果顺序</text>
<path d="M172.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="172.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">0</text>
<path d="M211.5 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="211.5" y="45" font-size="10" text-anchor="middle" fill="currentColor">1</text>
<path d="M250.9 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="250.9" y="45" font-size="10" text-anchor="middle" fill="currentColor">2</text>
<path d="M290.4 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="290.4" y="45" font-size="10" text-anchor="middle" fill="currentColor">3</text>
<path d="M329.9 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="329.9" y="45" font-size="10" text-anchor="middle" fill="currentColor">4</text>
<path d="M369.4 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="369.4" y="45" font-size="10" text-anchor="middle" fill="currentColor">5</text>
<path d="M408.8 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="408.8" y="45" font-size="10" text-anchor="middle" fill="currentColor">6</text>
<path d="M448.3 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="448.3" y="45" font-size="10" text-anchor="middle" fill="currentColor">7</text>
<path d="M487.8 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="487.8" y="45" font-size="10" text-anchor="middle" fill="currentColor">8</text>
<path d="M527.3 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="527.3" y="45" font-size="10" text-anchor="middle" fill="currentColor">9</text>
<path d="M566.7 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="566.7" y="45" font-size="10" text-anchor="middle" fill="currentColor">10</text>
<path d="M606.2 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="606.2" y="45" font-size="10" text-anchor="middle" fill="currentColor">11</text>
<path d="M645.7 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="645.7" y="45" font-size="10" text-anchor="middle" fill="currentColor">12</text>
<path d="M685.2 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="685.2" y="45" font-size="10" text-anchor="middle" fill="currentColor">13</text>
<path d="M724.6 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="724.6" y="45" font-size="10" text-anchor="middle" fill="currentColor">14</text>
<path d="M764.1 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="764.1" y="45" font-size="10" text-anchor="middle" fill="currentColor">15</text>
<path d="M803.6 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="803.6" y="45" font-size="10" text-anchor="middle" fill="currentColor">16</text>
<path d="M843.1 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="843.1" y="45" font-size="10" text-anchor="middle" fill="currentColor">17</text>
<path d="M882.5 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="882.5" y="45" font-size="10" text-anchor="middle" fill="currentColor">18</text>
<path d="M922.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="922.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">19</text>
<text x="24" y="81" font-size="13" font-weight="600" fill="currentColor">slot 0</text>
<rect x="172.0" y="61" width="118.4" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="231.2" y="81" text-anchor="middle" font-size="11" fill="currentColor">K0 copy</text>
<rect x="448.3" y="61" width="118.4" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="507.5" y="81" text-anchor="middle" font-size="11" fill="currentColor">K2 copy</text>
<text x="24" y="130" font-size="13" font-weight="600" fill="currentColor">slot 1</text>
<rect x="172.0" y="110" width="118.4" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="231.2" y="130" text-anchor="middle" font-size="11" fill="currentColor">K1 copy</text>
<rect x="606.2" y="110" width="118.4" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="665.4" y="130" text-anchor="middle" font-size="11" fill="currentColor">K3 copy</text>
<text x="24" y="179" font-size="13" font-weight="600" fill="currentColor">MMA + wait</text>
<rect x="290.4" y="159" width="157.9" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="369.4" y="179" text-anchor="middle" font-size="11" fill="currentColor">K0</text>
<rect x="448.3" y="159" width="157.9" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="527.3" y="179" text-anchor="middle" font-size="11" fill="currentColor">K1</text>
<rect x="606.2" y="159" width="157.9" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="685.2" y="179" text-anchor="middle" font-size="11" fill="currentColor">K2</text>
<rect x="764.1" y="159" width="157.9" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="843.1" y="179" text-anchor="middle" font-size="11" fill="currentColor">K3</text>
<text x="480" y="220" text-anchor="middle" font-size="12" fill="currentColor">时间（µs；仅示意）</text><text x="480" y="239" text-anchor="middle" font-size="12" fill="currentColor">人工例：忽略额外 refill issue、FIFO 争用与尾部；实际时长由 profile 和窗口求解</text></svg><figcaption>图 9　固定 grouped 两槽的因果顺序。人工例：忽略额外 refill issue、FIFO 争用与尾部；实际时长由 profile 和窗口求解</figcaption></figure>

### 3.4 PanelStore、动态图执行与 Graph 重复

`memory/panels.py` 的模型维护 region/panel 粒度的 ordered residency、pending fill、dirty；相同 pending key 可共享 fill，不能先算为已驻留 hit。L2/HBM 共享 FIFO 不是每 CTA 私有带宽；`Windows` 用完成事件推进 worker；Python reference 的 `bus()` 按固定 rate 预约 FIFO 时刻，读写共享同一域，不能称为随 active CTA 动态重分带宽。SM 放置和退役改变请求到达顺序。与通用 `engine/reference.py` 的显式 demand 仲裁不同，native window 的资源路径是限定模板的专门实现，不具备任意资源拓扑/任意 CTA 配置。L2 逻辑读量、sector read、DRAM fill/writeback、cache footprint 分开报告。

`execution` 支持 hot/cold/rotating，cold 必须无 warmup 且 repeats=1；rotating 必须 banks>1；weight_sequence 合法索引且序列长度整除 repeats。`reuse_activation` 明确是否复用输入，Graph 默认 hot 8 repeats、3 warmup cycles。固定 W13/W2 的 `Sequence.transition` 在 W13 结束后读取实际输出 panel，生成 W2 activation panels（按唯一 M/K 片）；ALU service `act_launch + items*act_step` 与读写完成 join。这里是单个全设备 streaming transform，不假装实现逐 tile 跨 kernel PDL。固定路径 `Sequence.setup` 首 kernel 还按 repeat 协议调整 launch/cold 项，direct 收 reserve，persistent 保留 worker。

`Windows.graph` 记录重复调用，具备缓存 signature 周期重复压缩；只在相同有序 residency/dirty 等状态下跳过重复周期（模型内部），并返回测量 invocation 的平均 latency。预热改变状态，不应把预热总时间直接加到平均单次 latency。计数的 route/graph scope 需从结果 `accounting`、`invocations` 等实际字段读取；缓存命中比例不等同于 serving prefix hit。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" role="img" aria-label="图　Graph 内物理 identity 与 W13→W2 转换" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　Graph 内物理 identity 与 W13→W2 转换</title><defs><marker id="moe-10-mo6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　Graph 内物理 identity 与 W13→W2 转换</text>
<path d="M248.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-10-mo6a)"/>
<path d="M712.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-10-mo6a)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-10-mo6a)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-10-mo6a)"/>
<path d="M480.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-10-mo6a)"/>
<rect x="24.0" y="49" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Weight banks</text>
<text x="248.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">B 的 identity 随 bank / expert weight 变化</text>
<rect x="488.0" y="49" width="448.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="712.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Activation bank</text>
<text x="712.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">首层 A 可复用或轮换</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">W13 tile windows</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">共享 PanelStore / L2 / HBM</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">SwiGLU streaming transition</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">读 W13 out → 写 W2 A；ALU + memory join</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">W2 tile windows</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">消耗同一 stage A identity</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Measured repeats</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">warmup 独立；平均每调用 latency</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">本地 Graph 内部依赖真实存在，不允许任意跨算子 overlap</text></svg>
<figcaption>图 10　Graph 内物理 identity 与 W13→W2 转换。本地 Graph 内部依赖真实存在，不允许任意跨算子 overlap</figcaption>
</figure>

### 3.5 固定 BF16 的逐事件推导：容量、FIFO、ring 与生命周期

**放置与容量。** `hardware/allocation.py::claims` 依据 template footprint 构造 CapacityDemand，`resources/placement.py::Placement` 检查单位、allocation quantum、per-group 与 pool 上限，原子申请并在 worker 退役时释放。归档 common/fixed.json 中 grouped footprint 为 128 threads、72 registers/thread、49,280 B SMEM、64 TMEM columns；B200 profile pool 为 2,048 threads、65,536 registers、233,472 B SMEM、512 TMEM columns、32 CTA slots。虽然单看 SMEM 容量可容纳 4 个此类 CTA，当前 `Windows.free` 与 fixed recipe 的 `resident_limit=1` 只允许每 SM 一个 worker。容量上界并不等于实际模型驻留数，更不能乘成多份整卡带宽。

设 $P=\min(Q,workers\ or\ SM)$。direct 每个任务生成一个 CTA，退役后释放 SM，新任务可在其他 SM 仍忙时进入；static_strided 建立 P 个 worker，第 p 个依次执行 p,p+P,p+2P；worker 跨任务保持资源。direct 支付 reserve，persistent 不重复支付。人工例（无共享争用）：7 个任务耗时 [6,1,1,6,1,1,6] µs、3 worker，static_strided 的任务负载 [18,2,2] µs，makespan 18 µs；direct 到达顺序逐个领取得到 9 µs。真实模型中 FIFO 和 cache 会反过来改变任务耗时。执行器以 `(time, insertion_order, action, args)` heap 先处理同 timestamp 事件，再 admission；不是 wave barrier。

<figure>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 300" role="img" aria-label="固定 BF16 共享访存路径" width="100%"><defs><marker id="moe-11-mfifo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><g font-family="system-ui, sans-serif" fill="currentColor" text-anchor="middle"><rect x="25" y="12" width="850" height="43" rx="6" fill="#3977b0" fill-opacity=".12" stroke="#3977b0"/><text x="450" y="38" font-size="16" font-weight="bold">Worker / A、B panel 请求 → PanelStore lookup</text><path d="M450 55V72H155V91M450 72V91M450 72H745V91" stroke="currentColor" fill="none" marker-end="url(#moe-11-mfifo)"/><g font-size="14"><rect x="25" y="92" width="260" height="50" rx="6" fill="#16806f" fill-opacity=".12" stroke="#16806f"/><text x="155" y="113" font-weight="bold">HIT</text><text x="155" y="131">touch LRU</text><rect x="320" y="92" width="260" height="50" rx="6" fill="#b97a2b" fill-opacity=".12" stroke="#b97a2b"/><text x="450" y="113" font-weight="bold">PENDING</text><text x="450" y="131">等待已有 fill</text><rect x="615" y="92" width="260" height="50" rx="6" fill="#8057a4" fill-opacity=".12" stroke="#8057a4"/><text x="745" y="113" font-weight="bold">MISS</text><text x="745" y="131">提交 HBM FIFO fill</text></g><path d="M155 142V160H450M450 142V175M745 142V160H450" stroke="currentColor" fill="none" marker-end="url(#moe-11-mfifo)"/><rect x="25" y="176" width="850" height="43" rx="6" fill="#3977b0" fill-opacity=".12" stroke="#3977b0"/><text x="450" y="202" font-size="16" font-weight="bold">所有消费者请求进入 L2 FIFO；读写共享域</text><path d="M450 219V236" stroke="currentColor" marker-end="url(#moe-11-mfifo)"/><rect x="25" y="237" width="850" height="46" rx="6" fill="#16806f" fill-opacity=".12" stroke="#16806f"/><text x="450" y="257" font-size="15" font-weight="bold">Operand ready = max(FIFO deadline, ingress, ready floor)</text><text x="450" y="274" font-size="12">固定服务率 + 动态请求顺序；非真实内存控制器的动态仲裁</text></g></svg>
<figcaption>图 11　固定 BF16：panel identity、cache 状态和共享 FIFO 联合决定数据就绪</figcaption>
</figure>

**访存模型。** `Windows.bus` 为每个资源域维护一个 `bus_end`；对在 $t_j$ 到达的 $B_j$ bytes，按固定 profile rate $\mu_r$ 计算 $s_j=\max(t_j,e_{j-1})$、$e_j=s_j+B_j/\mu_r$、queue wait $q_j=s_j-t_j$。不同域各自预约，因此 HBM 与 L2 的 deadline 可以重叠；当前模型不是逐 hop 的严格串行 packet 仿真。Cache 物理身份为 `(invocation_id,bank,key)`；B key 通过 weight string 共享，A 按 expert、M tile 和 K-step，W13/W2 stage 区分权重。同 key in-flight miss 只注册一次 fill，`settle(t)` 才安装 LRU；第二消费者等待 pending，不提前算 hit，仍须消耗 L2 服务。Dirty output 可驻留，eviction 才走 HBM writeback，同 key overwrite 单列 dirty_replaced。它是合成 region/panel 状态，不是实际 cache set 或物理地址 trace。

人工例：cache 8 KiB，A/B panel 各 8 KiB，HBM=4 KiB/µs、L2=8 KiB/µs。两个 worker 在 t=0 同时读 A，第一次 HBM [0,2] µs，第二次 merge 到同一个 fill，两个 L2 request 分别 [0,1] 与 [1,2]；两者都不早于 2 µs ready。t=3 再读 A 命中，仍需要 L2；若随后读 B，B fill 完成驱逐 A，若 A dirty 则另有 HBM writeback。注意请求合并只减少 HBM，不消除消费者下游服务。

当前程序检查流量守恒：

$$B_{reads}=B_{hit}+B_{merged}+B_{dram,fill},\qquad B_{HBM}=B_{dram,fill}+B_{dram,writeback},$$
$$B_{L2}=B_{reads}+B_{store,sectors}+B_{fill,sectors}+B_{tail,sectors},$$
$$D_{initial}+D_{created}=D_{resident}+D_{writeback}+D_{replaced}.$$

这些是模型账本守恒，不能直接当实际 Nsight counter 定义。

**K-step 递推。** 固定 BM128/BN64/BK64，一完整 step 含 4 条 K16 MMA，实发 $2\cdot128\cdot64\cdot64=1,048,576$ FLOPs。A/B 完整 payload 16,384/8,192 B；尾 tile 使用有效 m,n，K panel 按 16 elements 对齐。令 $a_i$ 为 copy 提交时刻、$d_i$ 为 FIFO/ingress deadline、$\chi_i$ 为 miss/pending 二值，slot depth=2：

$$L_i=\max(0,p_{s2\_ready}+\chi_i p_{s2\_miss}-\mathbf 1_{i\ge2}p_{grouped\_issue}),\quad r_i=\max(d_i,a_i+L_i),$$
$$b_i=\max(t_{worker,i},r_i),\quad c_i=b_i+p_{tc}+p_{grouped\_wait}.$$

若 i+2 存在，则 $t_{worker,i+1}=c_i+p_{grouped\_issue}$ 且 $a_{i+2}=t_{worker,i+1}$，否则 $t_{worker,i+1}=c_i$。initial 两槽同一 worker 时间提交（仍会受到 FIFO 限制）。当前不是 GEMM V5 的 virtual clock ρ 公式；这里实际 FIFO deadline + ready floor 约束 copy 等待，不应再乘另一个 overlap。归档参数：`tc_ns=100.0215`、`grouped_wait=196.4946`、`grouped_issue=77.8710`、`s2_ready=512`、`s2_miss=384`、`visit=234.0645`、`lookup=85.725`、`grouped_readout=1654`（均 ns）；L2/HBM rate 16914.3591/6994.60252 B/ns，ingress 6721.2105 B/ns。这些是同模板测得或辨识的有效服务，不能视作任意 GPU 的独立硬件常数。

人工例：忽略共享 FIFO，ready=3 µs，Tensor+commit=4 µs，refill issue=1 µs，4 steps。initial 两槽 0 时发出、3 时 ready；K0 [3,7]、issue [7,8]，K1 [8,12]、issue [12,13]，K2 ready=10、MMA [13,17]，K3 ready=15、MMA [17,21]。最终 body=21 µs，而忽略 issue 的简化图为 19 µs。若 K2 FIFO deadline 到 15 µs，body 再增加 2 µs。这展示为什么不能简单把每次 ready latency 加给每次 MMA。

**输出与 kernel 边界。** 有效输出 $B_o=2mn$，先 TMEM readout，再 `port.store` 生成 $4B_o$ L2 sector bytes 与必要 HBM writeback；scalar duration=$masked\_store+(scalar\_store-masked\_store)B_o/16384$，与 store deadline 取 join。`Sequence.transition` 读 W13 output、给 W2 每个唯一 expert/M/K panel 写 activation；ALU time=`act_launch+act_step*items`，与读写完成取 join。W13→SwiGLU→W2 真正串行，因此 $T_{call}=T_{W13}+T_{act}+T_{W2}$ 合法。独立 SwiGLU 理论 BF16 payload=6AI B，实际以 panel alignment 与实际请求为准。`Windows.graph` 只在整个 ordered residency/dirty signature 重复且非 full trace 时精确复用一个 cycle；latency 为 measured repeats 平均，traffic 统计包含执行的 warmup、排除 skipped cycle，不能直接除平均单次 latency 得实际 BW。


### 3.6 深入理解 physical tile：有效载荷、实发指令与资源占用

#### 3.6.1 W13 / W2 任务数如何从 expert rows 产生

固定模板每个输出 tile 负责一个专家的一块 M/N 区域。这里输出 tile 和 K-step 是不同概念。以第 e 个专家第 r 个 M tile、第 c 个 N tile、第 j 个 K-step 为例，定义有效宽度：

$$m_{e,r}=\min(128,m_e-128r),\quad n_c=\min(64,N-64c),\quad k_j=\min(64,K-64j).$$

MMA 仍以完整 BM128/BN64/BK64 进行，即使只有 1 行有效；A/B 的实际请求长度分别使用有效 m/n，K 维对齐为 $\tilde k_j=16\lceil k_j/16\rceil$。因此每步：

$$B^A_{e,r,j}=2m_{e,r}\tilde k_j,\quad B^B_{w_e,c,j}=2n_c\tilde k_j,\quad F_{step}=2\cdot128\cdot64\cdot64.$$

从代码 `MatmulTileProgram.panels` 可知 A key 不含 N tile，B key 不含 M tile；同一专家不同 N tile 会重复请求 A，同一 weight 的不同 M tile 会重复请求 B。完整 A/B request 不意味着每个 tile 必须从 HBM 读取；cache 可能命中，或同时挂在同一 pending fill。MMA 占用完整片上 tile，而部分逻辑有效字节与 SMEM 填充、padding、store sectors 均分开记账。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 370" role="img" aria-label="固定 BF16：一个 expert 的物理 M/N/K tile 与重复 B panel" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>固定 BF16：一个 expert 的物理 M/N/K tile 与重复 B panel</title><defs><marker id="moe-12-moefull_tilephysical" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="368" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">固定 BF16：一个 expert 的物理 M/N/K tile 与重复 B panel</text>
<text x="130" y="58" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">A[e, 165×K]</text>
<text x="420" y="58" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">B[weight, 64×K]</text>
<text x="740" y="58" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Output[e,165×64]</text>
<rect x="40" y="80" width="180" height="120" rx="3" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="130" y="144.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">128 valid rows</text>
<rect x="40" y="205" width="180" height="35" rx="3" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="130" y="226.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">37 valid rows</text>
<rect x="40" y="245" width="180" height="86" rx="3" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.12"/>
<text x="130" y="292.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">91 pad rows</text>
<rect x="337" y="80" width="166" height="120" rx="6" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.17"/>
<text x="420" y="127" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">same B panel</text>
<text x="420" y="149" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">64×64 BF16</text>
<text x="420" y="167" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">8192 B</text>
<rect x="640" y="80" width="200" height="120" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.15"/>
<text x="740" y="134" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Tile 0 · 128×64</text>
<text x="740" y="156" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">4 MMA atoms / step</text>
<rect x="640" y="205" width="200" height="126" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.1"/>
<rect x="640" y="205" width="200" height="35" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.25"/>
<text x="740" y="226" font-size="12" text-anchor="middle" font-weight="650" fill="currentColor">37 valid rows</text>
<text x="740" y="272" font-size="13" text-anchor="middle" font-weight="400" fill="currentColor">Tile 1 · same issued work</text>
<text x="740" y="293" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">4 MMA atoms / step</text>
<path d="M220 140L337 140" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-12-moefull_tilephysical)"/>
<path d="M503 140L640 140" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-12-moefull_tilephysical)"/>
<path d="M503 164H565V264H640" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-12-moefull_tilephysical)"/>
<path d="M220 222H280V310H640" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-12-moefull_tilephysical)" stroke-dasharray="5 4"/>
<text x="480" y="350" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">有效 A request：16384 / 4736 B；同 B key 仍有两次下游请求；尾部 issued 不减少</text></svg>
<figcaption>图 12　固定 BF16：一个 expert 的物理 M/N/K tile 与重复 B panel</figcaption>
</figure>

例如 W13 使用 H=4096,I=1536、一个有 165 行的 expert，M tile0 为 128 行、tile1 为 37 行。对完整 K-step，A 两块请求分别 16,384 B 和 4,736 B，而 B（N tile 完整）均 8,192 B；两个 M tile 各发 4 条 K16 MMA。两者请求同一 B panel 的身份相同，因此在 cache/在途 fill 允许时共享上游供数，但其两次 L2→SM 需求仍存在。若 E0 和 E1 `weight` 相同，B panel 还可以跨专家共享；A/输出不共享。改变 capacity 只改变 allocation footprint，不强制空 capacity 行进入实际 task set。

下面按同一个 512-assignment 例子，复算常用统计口径。对于 W13/W2 分别 $q_m=9$、有效 E=8（独立权重），BN64、BK64 且 H/I 整除：

| 项 | W13 | W2 | 两投影合计 |
|---|---:|---:|---:|
| Output tile 数 | 432 | 576 | 1008 |
| K-step 数（所有 tile） | 27,648 | 13,824 | 41,472 |
| MMA 指令数（模型 atom） | 110,592 | 55,296 | 165,888 |
| 逻辑 FLOPs | 12,884,901,888 | 6,442,450,944 | 19,327,352,832 |
| 实发 FLOPs | 28,991,029,248 | 14,495,514,624 | 43,486,543,872 |
| Active unique BF16 weight | 192 MiB | 96 MiB | 288 MiB |
| panel requested（逻辑） | 427,819,008 B | 213,909,504 B | 641,728,512 B |
| 有效输出 | 3,145,728 B | 4,194,304 B | 7,340,032 B |
| SMEM nominal full tile fill | 679,477,248 B | 339,738,624 B | 1,019,215,872 B |

例如 W13 的 request = $2\times4096\times(48\times512+9\times3072)$，表示每个 A panel 被不同 N tile 消费、每个 B panel 被不同 M tile 消费；独立权重 footprint 是 $8\times2\times3072\times4096$。表格的 requested 和 SMEM nominal 是 geometry 统计，不是实际 DRAM traffic。由于 cache 可以复用、请求可以合并、dirty 可以保留到 kernel 边界之后，要得到实际服务量和时间仍需执行模型。SwiGLU 的有效数据移动（按 BF16 的最小逻辑 payload）另为 $6AI=4,718,592$ B，不并入两个 GEMM 的 nominal SMEM fill。

#### 3.6.2 Expert visitor 与 persistent scheduler 的实际作用

`moe.grouped` lowering 输出 `order`、`mapping` 与 `schedule` 三组正交配置。order 决定 task set 的遍历次序；mapping 决定如何找到 task 的 expert/offset；schedule 决定 worker 如何领取。expert-major 的某个 task flat ID 可以写为

$$O_e=\sum_{j<e}\lceil m_j/128\rceil q_n,\quad x=O_e+r q_n+c.$$

Indexed 路径假定 task 对应的 expert 坐标已准备，仍有 base visitor 开销，但无对数 lookup 项。Lookup 路径以 $\lceil\log_2 E\rceil$ 表达查找层数（E 含非活跃专家），这是一种经过探针约束的控制服务模型，不是对所有 grouped 库逐指令的真实搜索算法。worker 每处理一个 tile 支付 base `visit`（以及 lookup 时的 `levels*lookup`）；没有再独立加任意“每切换一次专家”的惩罚。权重切换引起的访存差异由 PanelStore 与共享总线决定。

固定 direct 是模拟中的 task→CTA 生命周期：获取空 SM、reserve、执行一个 tile、retire、归还 SM，允许下一个 task 在仍有其它 SM 工作时进入，不设虚构全局 wave barrier。static_strided 的 worker 按 P 间隔处理 task，第一次准入时申请静态容量；下一 task 不重复申请 reserve。静态映射不依赖未来完成时刻，因此同一 task order 的 worker 分布稳定。对比时需要固定相同 task set 与计时协议，否则区别可能来自 cache、expert lookup 而不是 scheduler。

#### 3.6.3 资源容量为何不能与吞吐直接相乘

当前 grouped footprint 的 registers/thread=72，threads=128（4 warp）。若按 profile 的 SM100 分配粒度（256 registers/warp）进行 rounding，则每 warp $\lceil72\times32/256\rceil\times256=2304$ registers，共 9,216 registers/CTA。单看 65,536 registers 的容量上界为 7 个 CTA，49,280 B SMEM 对 233,472 B 上界为 4，64 TMEM columns 对 512 上界为 8；实际固定 recipe 限制每 SM 一个 worker，并通过 `allocation.claims` 检查 footprint 与各 pool。这就是**容量检查通过**与**当前 recipe 真的允许那种 occupancy**的区别。多 resident CTA 的 Tensor/copy/SMEM 服务可能相互争用，若未测得相应资源服务和放置规则，不能将当前 one-worker 模型直接推广为 4×吞吐。改变 BM/BN/BK 或 stage 深度还会改变片上分配与 ring credit，需要新的合法模板和 matched probes。

#### 3.6.4 同样的 assignments，为什么 expert 分布改变实际工作量

假设两个活跃专家、总 assignments=256，H/I 与其它参数固定。真实 fixed 模板 BM=128。分布 A=[128,128]，M tiles=1+1=2，padded M=256；分布 B=[64,192]，M tiles=1+2=3，padded M=384。两者的逻辑 expert FLOPs 都是 $6HI×256$，但固定 tile 完整发射的 M 维效率分别为100%与66.67%（N/K 没有其它 padding 时）。W13、W2 的 output tile 数和指令量随之改变。另一方面两个专家仍各有一份独立权重，不能因此宣称 B 的 HBM weight bytes 必为 A 的1.5倍：第二个专家的多个 M tile 共享相同 B panel，实际 DRAM fill 由访问顺序、cache identity、pending merge 与容量决定。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="等量 token-assignment 下的物理不均匀性" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>等量 token-assignment 下的物理不均匀性</title><defs><marker id="moe-13-fig1008a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">等量 token-assignment 下的物理不均匀性</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">A：[128,128]</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">256 有效 rows</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">B：[64,192]</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">256 有效 rows</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">2 个 M tiles</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">padded=256</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">3 个 M tiles</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">padded=384</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">W13 / W2 work</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">相同逻辑 FLOPs；不同 issued FLOPs</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Worker admission &amp; panel cache</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">更多 tiles 可能提高并发，也可能增加 tail、复用与等待</text><path d="M248.0 107 V119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-13-fig1008a)"/><path d="M712.0 107 V119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-13-fig1008a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-13-fig1008a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-13-fig1008a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">只用总 tokens、平均 expert M 或统一 MFU 都会丢失信息。</text></svg>
<figcaption>图 13　等量 token-assignment 下的物理不均匀性</figcaption>
</figure>

这里的 assignment 不是 global token；EP rank 内的 histogram 只包含该 rank 持有/接收的 expert 工作。已是 rank-local 时不能再除以 EP。源 `weight_id` 明确相同物理权重的复用条件，不能根据 expert 数值相同自行将独立专家合并。合成直方图能用于模型探索，但要预测生产推理中的偏斜和热点，最好从实际 router traces 记录每层、每 rank 的 valid rows、容量、路由/模板以及 cold/hot 初态。

### 3.7 完整固定 BF16 示例：一个 tile 的真实 Reference Trace

为了展示从物理工作量到延迟的每一步，而不仅是给出模型公式，本版新增一个最小 CPU 仿真案例，使用当前 ArchSim source profile。它是**人工构造的合法输入、实际模型执行结果，非 GPU 实测**。选择一个专家满 128 行，H=256、I=32，boundary 仅 W13，故 N=64、K=256、恰好一个 CTA tile 和四个 K-step。cold、单次执行，无 warmup。命令如下（在仓库根目录运行）：

```python
from arch_sim import predict

q = {
    'kind': 'moe', 'boundary': 'prepared_w13',
    'workload': {'hidden_size': 256, 'intermediate_size': 32,
                 'histogram': [128], 'cache': 'cold'}
}
r = predict(q, profile='profiles/sm100/b200/common/fixed.json', trace='full')
assert r['status'] == 'estimated'
print(r['latency_us'], r['work'], r['traffic'])
```

本版在 `ARCHSIM_DISABLE_NATIVE=1` 下执行。Geometry：4,194,304 logical/issued FLOPs（几何比 100%），16 MMA atoms，A/B 每 step 16,384/8,192 B；四步总 panel read 98,304 B，全冷 cache 因此 DRAM fill=98,304 B。有效 output 16,384 B，模拟 L2 store sectors=65,536 B；dirty resident=16,384 B，尚未发生 eviction/writeback。这个场景验证了 HBM read、L2 request、L2 store 与物理 output 四者不同。

#### 3.7.1 时间推进的实际数值

首 CTA setup 按 `Sequence.setup` 计算：`launch=2206 ns`，`cold=4962 ns`，repeat=1，因此 $setup=2206+4962(1-1/8)=6547.75$ ns。direct 预留 `reserve=2671.1666 ns` 已包含在这一 setup 切分中，故 engine 的 launch lane 为 3876.5834 ns、reserve 为 2671.1666 ns，而非再额外加 reserve。随后 visitor=234.0645 ns（E=1，lookup levels=0），第一批 copy request 到达 6781.8145 ns。实际 B200 profile 里 ready=512 ns、miss=384 ns，初始 copy ready floor=896 ns；L2、HBM、ingress FIFO 此处服务在更早时刻结束，所以等待由 ready floor 决定。K0/K1 在同一个 timestamp 发起，但两个 L2/HBM 请求各自排队。

| K-step | slot | TMA issue (ns) | TMA ready (ns) | Tensor start (ns) | Tensor end (ns) | Commit end (ns) | Refill issue end (ns) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 6781.815 | 7677.815 | 7677.815 | 7777.836 | 7974.331 | 8052.202 |
| 1 | 1 | 6781.815 | 7677.815 | 8052.202 | 8152.223 | 8348.718 | 8426.589 |
| 2 | 0 | 8052.202 | 8870.331 | 8870.331 | 8970.352 | 9166.847 | — |
| 3 | 1 | 8426.589 | 9244.718 | 9244.718 | 9344.739 | 9541.234 | — |

以 K2 为例，slot0 只有 K0 Tensor+commit 完成并支付 refill issue=77.8710 ns 后才可以提交。其 miss ready floor 为 $512+384-77.871=818.129$ ns，因此 ready=8052.202+818.129=8870.331 ns。K1 结束且提交 K3 时，worker 处于 8426.589 ns，需要再等 443.742 ns 才能使用 K2 的 buffer；K3 再额外等 77.871 ns。初始和 refill 的 ready 等待并不独立相加，因为 K1 的计算可以隐藏 K2 的一部分。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 342" role="img" aria-label="实际 Python reference trace：单 CTA / 4 K-steps 的局部时序" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>实际 Python reference trace：单 CTA / 4 K-steps 的局部时序</title><defs><marker id="moe-14-moefull_fixedtrace" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="340" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">实际 Python reference trace：单 CTA / 4 K-steps 的局部时序</text>
<path d="M212.0 52V280" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="212.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">7</text>
<path d="M290.0 52V280" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="290.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">8</text>
<path d="M368.0 52V280" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="368.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">9</text>
<path d="M446.0 52V280" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="446.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">10</text>
<path d="M524.0 52V280" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="524.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">11</text>
<path d="M602.0 52V280" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="602.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">12</text>
<path d="M680.0 52V280" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="680.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">13</text>
<path d="M758.0 52V280" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="758.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">14</text>
<path d="M836.0 52V280" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="836.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">15</text>
<text x="17" y="96" font-size="13" text-anchor="start" font-weight="650" fill="currentColor">Copy / slot0</text>
<text x="17" y="130" font-size="13" text-anchor="start" font-weight="650" fill="currentColor">Copy / slot1</text>
<text x="17" y="164" font-size="13" text-anchor="start" font-weight="650" fill="currentColor">Tensor + commit</text>
<text x="17" y="198" font-size="13" text-anchor="start" font-weight="650" fill="currentColor">Refill issue</text>
<text x="17" y="232" font-size="13" text-anchor="start" font-weight="650" fill="currentColor">TMEM readout</text>
<text x="17" y="266" font-size="13" text-anchor="start" font-weight="650" fill="currentColor">Scalar store</text>
<rect x="194.98157" y="82" width="69.88799999999995" height="24" rx="3" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.24"/>
<text x="229.92557" y="98" font-size="10" text-anchor="middle" font-weight="400" fill="currentColor">K0</text>
<rect x="194.98157" y="116" width="69.88799999999995" height="24" rx="3" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.24"/>
<text x="229.92557" y="132" font-size="10" text-anchor="middle" font-weight="400" fill="currentColor">K1</text>
<rect x="294.07175599999994" y="82" width="63.81406200000009" height="24" rx="3" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.24"/>
<text x="325.978787" y="98" font-size="10" text-anchor="middle" font-weight="400" fill="currentColor">K2</text>
<rect x="323.273942" y="116" width="63.81406200000009" height="24" rx="3" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.24"/>
<text x="355.180973" y="132" font-size="10" text-anchor="middle" font-weight="400" fill="currentColor">K3</text>
<rect x="264.86956999999995" y="150" width="23.1282480000001" height="24" rx="3" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.24"/>
<rect x="294.07175599999994" y="150" width="23.128248000000212" height="24" rx="3" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.24"/>
<rect x="357.88581800000003" y="150" width="23.128248000000042" height="24" rx="3" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.24"/>
<rect x="387.08800400000007" y="150" width="23.128247999999985" height="24" rx="3" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.24"/>
<rect x="287.99781800000005" y="184" width="6.073937999999885" height="24" rx="3" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.24"/>
<rect x="317.20000400000015" y="184" width="6.073937999999828" height="24" rx="3" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.24"/>
<rect x="410.21625200000005" y="218" width="129.01200000000006" height="24" rx="3" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.24"/>
<text x="474.7222520000001" y="234" font-size="10" text-anchor="middle" font-weight="400" fill="currentColor">readout</text>
<rect x="539.2282520000001" y="252" width="340.62599999999986" height="24" rx="3" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.24"/>
<text x="709.541252" y="268" font-size="10" text-anchor="middle" font-weight="400" fill="currentColor">scalar output</text>
<text x="480" y="302" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">图从 6.5 µs 放大；之前 launch/reserve 6.54775 µs，最后完成 15.562234 µs</text>
<text x="480" y="324" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">模型 trace，不是实机波形；细窄条为 TC/commit、refill issue</text></svg>
<figcaption>图 14　实际 Python reference trace：单 CTA / 4 K-steps 的局部时序</figcaption>
</figure>

| 模型阶段 | 起止 (ns) | 说明 |
|---|---|---|
| Launch + reserve | 0 → 6547.750 | 计时协议与 CTA admission |
| Visitor | 6547.750 → 6781.815 | 固定控制服务 |
| Mainloop | 6781.815 → 9541.234 | 4 次 TC + commit、2 次 refill issue、初始和暴露等待 |
| TMEM readout | 9541.234 → 11195.234 | grouped_readout=1654 ns |
| Output L2 service | 11195.234 → 11199.108 | 65,536 B / L2 rate |
| Scalar output | 11195.234 → 15562.234 | full output 的 scalar_store=4367 ns（含模型定义的输出路径服务） |

`port.store` 同时还有 `payload/write_bytes_ns` 约束，此例 265.1 ns，比 scalar_store 短，因此最终由后者决定。最后 makespan 为 **15.562233596 µs**，与 Python reference trace 一致。累计 TC busy 只有 400.086 ns，但这不是错误：只有一个 CTA，且 kernel 极小，固定控制、首数据就绪和输出占主导。不能用 logical FLOPs / 全卡峰值估算这个例子的绝对时间，也不能将所有 span 的 duration 相加，因为 HBM、L2、TMA 和 Tensor 的局部活动存在重叠。

#### 3.7.2 从单 tile 推广到多个专家

如果增加第二个 expert，不应把上述 15.56 µs 直接乘 2：两个 CTA 可以在不同 SM 并行执行；它们的 visitor、TC、commit、readout 是各自 local lane，L2/HBM/ingress 是共享 FIFO。若两个 expert weight ID 相同，在途合并/缓存命中会减少 HBM fill；若不同，则产生独立权重 panel。同样 A=256，可以是一个 256 行专家（2 个 M tiles，共用 B）或两个 128 行专家（各 1 个 M tile，独立 B）；两者 issued work 相同但权重流量不同。可用以下匹配干预逐项运行，而不是按同一 latency 比例推断：

```python
base = {'hidden_size': 256, 'intermediate_size': 32, 'cache': 'cold'}
for expert_set in ([{'id': 0, 'rows': 256}],
                   [{'id': 0, 'rows': 128}, {'id': 1, 'rows': 128}],
                   [{'id': 0, 'rows': 128, 'weight': 'shared'},
                    {'id': 1, 'rows': 128, 'weight': 'shared'}]):
    q = {'kind': 'moe', 'boundary': 'prepared_w13',
         'workload': {**base, 'experts': expert_set, 'mapping': 'indexed'}}
    # 仅给出可执行对照方法；不将结果当作真实硬件观测。
    out = predict(q, profile='profiles/sm100/b200/common/fixed.json')
    print(out.get('latency_us'), out.get('traffic'))
```

### 3.8 固定路径的 Cache 与 Graph：跨访问时序而非独立 miss fraction

#### 3.8.1 读、fill、合并与写回的状态机

PanelStore 使用 `OrderedDict` 保存区域大小（正为 clean、负为 dirty）、pending 字典保存 fill deadline，并在按时间推进时将完成的 fill 安装到 LRU。访问发生前先 `settle(t)`；在途请求合并仍需要 L2 服务，未完成的 fill 不算 resident hit。安装新 panel 若超过 capacity，驱逐最旧区域，dirty bytes 经 HBM 写回；写同一个 key 先检查尺寸一致，旧 dirty replacement 单独计量（被覆盖的数据不应当额外回写）。Key 属于模型地址身份，不会因相同 tensor shape 就自动共享，也不具备真实物理 cache set、hashing、partition 和 warp sector merge 的精确行为。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 360" role="img" aria-label="PanelStore：命中、在途合并、写回与时间推进" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>PanelStore：命中、在途合并、写回与时间推进</title><defs><marker id="moe-15-moefull_cachemachine" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="358" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">PanelStore：命中、在途合并、写回与时间推进</text>
<rect x="20" y="53" width="920" height="53" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="480.0" y="75.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Access at model time t</text>
<text x="480.0" y="91.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">settle 已完成 fill → 查询 physical panel key</text>
<path d="M480 106V124H165V140" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-15-moefull_cachemachine)"/>
<rect x="20" y="141" width="290" height="62" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="165.0" y="168.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Resident hit</text>
<text x="165.0" y="184.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">更新 LRU / 下游 L2</text>
<path d="M480 106V124H480V140" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-15-moefull_cachemachine)"/>
<rect x="335" y="141" width="290" height="62" rx="6" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.12"/>
<text x="480.0" y="168.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Pending hit</text>
<text x="480.0" y="184.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">join 已有 HBM fill / L2</text>
<path d="M480 106V124H795V140" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-15-moefull_cachemachine)"/>
<rect x="650" y="141" width="290" height="62" rx="6" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.12"/>
<text x="795.0" y="168.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Miss</text>
<text x="795.0" y="184.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">发起 HBM fill / L2</text>
<path d="M795 203V221H480V235" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-15-moefull_cachemachine)"/>
<path d="M480 203V235" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-15-moefull_cachemachine)"/>
<path d="M165 203V221H480V235" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-15-moefull_cachemachine)"/>
<rect x="20" y="236" width="920" height="56" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="480.0" y="260.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Data ready / cache update</text>
<text x="480.0" y="276.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">fill 完成才 resident；capacity 超出驱逐，dirty → HBM writeback</text>
<text x="480" y="324" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">cache 命中不等于消除 L2 请求；同址 pending fill 不重复发起同一 HBM read</text>
<text x="480" y="345" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">Panel/region 近似：不模拟 set-associative L2 的每条 sector 替换</text></svg>
<figcaption>图 15　PanelStore：命中、在途合并、写回与时间推进</figcaption>
</figure>

假设三个完整 8 KiB panel，cache capacity=16 KiB。已完成 A、B fill 后访问 A，LRU 顺序变为 [B,A]；随后 C fill 完成，B 被淘汰。如果 B 为 dirty，则写回 8 KiB。若一个 panel 本身大于 cache capacity，安装后会按模型规则驱逐，不是永久驻留。对于真实运行中的两个消费者同址 miss，第一笔 fill 登记 pending，第二笔不再发同一 HBM read，但两者分别产生 L2 需求；这种共享发生在**时间推进中的访问顺序**，不能仅按静态 histogram 去重得到正确值。

#### 3.8.2 Graph 重复为何会改变性能

cold 代表清空/无预热的单次模型执行；hot 代表同一 weight bank 的 Graph warmup/replay；rotating 每次使用不同 weight bank，从而增大有效 working set。`execution` 的 `weight_sequence` 和 `reuse_activation` 独立控制权重/首输入 identity，W13/W2 权重依靠 stage key 区分。改变 `repeats` 还可能因 Graph timing envelope 修改 setup（见 §3.7）。不能简单将 cold/hot latency 的差额归为“HBM 变成 L2”而忽略固定开销与实际 warm state。Graph 模型执行预热序列，使后续 cache 状态真实进入预测；发现完全相同的 ordered cache signature 后可以跳过等价周期，但 full trace 不省略。报告平均 GPU latency、真实执行的 traffic 及被复用的周期需分别读，避免用全部重复的 bytes 除单次平均时间。

#### 3.8.3 为什么 native 资源化程度仍有边界

固定 native 每 SM 一个 worker、各本地阶段以实测组合服务推进，`Windows.bus` 的各域采用单总线 FIFO 固定服务率。在两条请求竞争时，后到者等待前者完成；这与 `engine/reference` 可选的 dynamic rate-sharing 不同。当前不会对每个 pending request 根据同时活跃的 warp 或 outstanding 数动态改变已预约的服务率。也没有完整 per-bank RF/SMEM/TMEM 仲裁、multi-resident CTA 的局部服务或硬件 NoC 拓扑。它已经能回答真实建模 task 的先后、队列等待、cache 和 makespan，但不能称为任意硬件真实周期仿真。下一步若引入动态 service curve，应通过正交测量区分 resident、eligible、in-flight 和 queue depth，而不是把旧 blocks 轴直接改名为 outstanding。

### 3.9 指定生产 BF16：真实 signature 的压缩 persistent worker 模型

`common/recipes/sm100/production.py::expert` 只支持 TP1/EP1 BF16、topk=8、T∈{16,64}、E∈{64,128}，H/I 对齐 128；histogram sum=T×8。`workers.verify` 按 profile 的 signature 和 `[num_experts,num_tokens]` 验证，超域拒绝。M tile 8、N tile 128、K step 128、depth 6。令 $q_m=\sum_e\lceil m_e/8\rceil$，issued=$6(8q_m)HI$。`expert` geometry 的 tasks 为投影计数，而实际 `workers.production` 中 W13 gate/up paired，每 task 覆盖两片 N128（fused output N128），因此 runtime tasks W13 为 $q_m(2I/256)$、W2 为 $q_m(H/128)$；不可把前者再次乘 2 计算 flops。

`ProductionMatrix.operands` 以整条 contiguous K panel 压缩，W2 读取 fused W13 的 128-column strips；B gate 每 task 双倍权重。`ProductionMatrix.execute` 先提交 memory read，首包 ready `ready_ns+miss*miss_ns`，有限 6 credit 的返回下界 $t+\lceil S/6\rceil L_{ready}$，计算耗时 $2\cdot8\cdot128\cdot (2\text{ if gate else }1)\cdot S\cdot128/P_{tc,ns}$，最后 join ready 与 Tensor end，再 store。`Graph.before` routing = `routing_setup + T*E*alu_ns`；`Graph.after` combine = `combine_setup + T*8*H*2/l2_rate`。fused SwiGLU 由 gate template 的服务覆盖，不额外插一份 fixed transition。这里的六槽流量/ready 是压缩服务约束，不是逐包或逐 K-step 的完整 TRTLLM producer/consumer trace。`model_kind=native_partial`，opaque 包括 routing、fused_swiglu、combine。

### 3.10 低精度生产：dispatch 不是 kernel 搜索

`signature.lower_kernels` 识别真实 TRTLLM symbol：两条 `bmm_` 为 W13/W2；`_transOut_` 对调 M/N 及 cluster M/N；`_schPd`、`_schedS_` 记录 persistent/static；解析 `_m..._c` instruction shape、tile、stages、cluster、SwiGLU fusion。`stages_for` 校验完整阶段顺序、precision marker 和 catalog。normal FP8/NVFP4 有 input_quantization，Block FP8 可有 routing_workspace，随后 1 或 2 个 routing、W13、Block FP8 独立 activation_and_quantization、W2、weighted_combine；MX 省略 input quant。仅解析符号不代表该 kernel 已被真实支持，未知 symbol 会拒绝。

`precision.normalize` 要求 cuda_graph 的 `b200.moe.low.1` precision profile、device0、TP1、H%128=0、I%64（FP8/NVFP4）或 %128（Block/MX）；Block FP8 E_g 为 4 的倍数、≤512 且 >topk。若明确传入 `kernel_names`，以 observed 序列计时；否则从 `<precision>_routes.json` 按 `(E_l,E_g,k)` 分组，在 token 与 H/I 的 log2 距离上选择邻近条目。精确 T/H/I 为 recorded；允许 inferred 需 token log2 距离≤4、H/I log2 距离和≤2；`u2` 变体只在 K tile 数为偶数且 catalog 已独立观测时替换。profile 的 dispatch_hash 校验避免静默使用不匹配 catalog。Histogram 影响几何和耗时，但不是 route selection 的直接键；自动分派误差与服务误差需分开。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-label="图　低精度 MoE：由输入到可验证 stage 序列" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　低精度 MoE：由输入到可验证 stage 序列</title><defs><marker id="moe-16-mo7a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　低精度 MoE：由输入到可验证 stage 序列</text>
<path d="M248.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-16-mo7a)"/>
<path d="M712.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-16-mo7a)"/>
<path d="M480.0 209 V223.0 H170.7 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-16-mo7a)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-16-mo7a)"/>
<path d="M480.0 209 V223.0 H789.3 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-16-mo7a)"/>
<path d="M170.7 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-16-mo7a)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-16-mo7a)"/>
<path d="M789.3 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-16-mo7a)"/>
<rect x="24.0" y="49" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="248.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Observed</text>
<text x="248.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">用户给 kernel_names</text>
<rect x="488.0" y="49" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="712.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Auto</text>
<text x="712.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">E_l / E_g / k；T/H/I 近邻</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">signature.lower_kernels / stages_for</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">tile / cluster / instruction / scheduling / fusion</text>
<rect x="24.0" y="237" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">FP8 / NVFP4</text>
<text x="170.7" y="281" text-anchor="middle" font-size="11" fill="currentColor">quant → routing → fused W13 → W2</text>
<rect x="333.3" y="237" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Block FP8</text>
<text x="480.0" y="281" text-anchor="middle" font-size="11" fill="currentColor">quant → routing → W13 → act+quant → W2</text>
<rect x="642.7" y="237" width="293.3" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="789.3" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">MXFP4×MXFP8</text>
<text x="789.3" y="281" text-anchor="middle" font-size="11" fill="currentColor">local mapping → fused W13 → W2</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">weighted combine</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">每条 route 独立服务求解</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">超出已观测签名或归档 dispatch 有效域，明确 missing_evidence / unsupported</text></svg>
<figcaption>图 16　低精度 MoE：由输入到可验证 stage 序列。超出已观测签名或归档 dispatch 有效域，明确 missing_evidence / unsupported</figcaption>
</figure>

### 3.11 Storage、量化、sector 和 cluster 几何

区分实际 tensor allocation、logical bytes、sector_read、推定 HBM weight bytes。`core/quantization.py` 统一量化 work（elements, input_bytes, payload, scale, global, storage）。`auxiliary.activation_bytes` 使用 encoded_bytes。对于 aligned shape R×K activation、N×K 每 expert weight：

| 精度 | A encoded bytes | B 每 expert bytes | 说明 |
|---|---:|---:|---|
| FP8 | $RK+4$ | $NK+4$ | static / per tensor，非 GEMM linear per-token FP8 |
| Block FP8 | $RK+4R\lceil K/128\rceil$ | $NK+4\lceil N/128\rceil\lceil K/128\rceil$ | A row groups；B block128 |
| NVFP4 | $RK/2+RK/16+4$ | $N(K/2+K/16)+4$ | packed E2M1，group16 + global |
| MXFP4×MXFP8 | $RK+R\lceil K/32\rceil$ | $N(K/2+K/32)$ | MX8 A、MX4 B，group32 scale |

`runtime.allocations` 记录 weight、scale、x/logits 或 indices/router_weights、input/intermediate/y；低精度容量核查用全部专家存储，不只是 active weight，最大 route 行数用于 intermediate allocation。实际 B block storage layout 和 scale encoding 见 TensorDesc；不要从逻辑 payload 推断真实 DRAM 事务。`quantization` 的输入读取为 2RK 或 fused SwiGLU 的 4RK；FP8 static 不计 reduction；量化 work 与 time coefficient 分离。

`precision.geometry` 对 tile $(b_m,b_n,b_k)$、cluster $(c_m,c_n,c_k)$、真实 instruction $(a_m,a_n,a_k)$，设 $b_e=\lceil m_e/(b_m c_m)\rceil$（只取活跃专家），$B=\sum b_e$，$q_n=\lceil N/(b_n c_n)\rceil$，$S=\lceil K/(b_k c_k)\rceil$，$R_p=B b_m c_m$。则

$$ Q=Bq_n,\quad F_{issued}=2R_p q_n b_n c_n\lceil K/b_k\rceil b_k,\quad I_{mma}=\left\lfloor F_{issued}/(2a_m a_n a_k)\right\rfloor. $$

`k_steps_by_partner` 按 stride c_k 计算，c_k>1 必须有 `_splitK{ck}_` 签名，不能用普通 split-K 向任意 shape 扩展。令 $\sigma(x)=32\lceil x/32\rceil$，$W$ 每 expert weight、$s$ A scale/global bytes、$d$=2（NVFP4）或 1，$J=q_n\times(1\text{ if MX and }b_m>b_n\text{ else }c_n)$：

$$ D_{sector}=B c_m\sigma(W)+J[\sigma(R_p K/d)+\sigma(s)]. $$

这是 aggregate sector 压力模型，不逐地址执行。W13 fused activation output 用精度编码后 R×I，其他 output 2RN bytes。`masked` 仅对真实 `_rgTma_` W13 fused 且 MX wide M 或 NVFP4 wide/特定 cluster 条件开启。`empty_by_expert=(-m_e) mod (b_m c_m)`，精度决定 gather/scale 计费，而不是假定所有 FP4 路径共享同样峰值。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-label="图　低精度 projection 访问与执行计数" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　低精度 projection 访问与执行计数</title><defs><marker id="moe-17-mo8a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　低精度 projection 访问与执行计数</text>
<path d="M248.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-17-mo8a)"/>
<path d="M712.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-17-mo8a)"/>
<path d="M480.0 209 V223.0 H170.7 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-17-mo8a)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-17-mo8a)"/>
<path d="M480.0 209 V223.0 H789.3 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-17-mo8a)"/>
<path d="M170.7 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-17-mo8a)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-17-mo8a)"/>
<path d="M789.3 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-17-mo8a)"/>
<rect x="24.0" y="49" width="448.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="248.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Expert histogram</text>
<text x="248.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">有效行 / padded rows / cluster blocks</text>
<rect x="488.0" y="49" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="712.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Precision &amp; signature</text>
<text x="712.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">packed / scales / atom / fusion</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Geometry</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">M/N macro tile、K partner、issued FLOPs</text>
<rect x="24.0" y="237" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Logical bytes</text>
<text x="170.7" y="281" text-anchor="middle" font-size="11" fill="currentColor">A、active B、output</text>
<rect x="333.3" y="237" width="293.3" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Sector pressure</text>
<text x="480.0" y="281" text-anchor="middle" font-size="11" fill="currentColor">padded A、B 重复、scale</text>
<rect x="642.7" y="237" width="293.3" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="789.3" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">HBM footprint</text>
<text x="789.3" y="281" text-anchor="middle" font-size="11" fill="currentColor">权重 first-touch 与复用估计</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Wave service</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">L2/HBM/gather → bounded ring → drain</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">低精度流量由几何和压力推定，不是 PanelStore 逐 cache 事务</text></svg>
<figcaption>图 17　低精度 projection 访问与执行计数。低精度流量由几何和压力推定，不是 PanelStore 逐 cache 事务</figcaption>
</figure>

### 3.12 Cache footprint 与带宽供给：真实公式

`waves.footprint` 取多个 route 中出现过的 expert 联集的 W13+W2 weight bytes。非 MX 再加 $2T(H+Ik)$，MX 则加 input encoded、BF16 out、最大 route intermediate encoded。用共享 `core/physical.py::streaming_miss`：$\mu(W,C)=\mathrm{clip}(2W/C-1,0,1)$（有效 working-set proxy，不是实际 L2 LRU）。对某 projection 每 expert weight w、活跃数 E_a、M-block 总数 B，推定 HBM 读量：

$$ D_H=w\{E_a\mu(W_{set},C)+(Bc_m-E_a)(1-E_a/B)\mu(w,C)\}. $$

`waves.supply` 从目标 device 得 SM、L2 capacity、Tensor peak（按每 SM 换算 FLOP/µs）、L2 scale（SM ratio）、HBM BW ratio、per-SM scalar throughput ratio（名为 clock 的代理，不是实测频率比）、`equivalent_load` 并发压力换算、aux bandwidth。profile 按 SKU 查 `peak`，缺失（例如无证实 MX 能力）不猜测。服务曲线为 low/high 两点与 load proxy，设每 wave w 个 cluster、capacity slots=$\lfloor SM/(c_m c_n c_k)\rfloor$，

$$ u=w c_m c_n c_k\max(1,\min(S,d_p)/2)/SM $$

（$d_p$ 为 stage depth）。对于 L2/HBM 供给（HBM 还乘 `hbm_load`）令 $u'$ 为对应 load：

$$ BW(u')=s_{tier}\begin{cases}u'\,b_{low}&u'\le1\\ b_{low}+\min(1,(u'-1)/2)(b_{high}-b_{low})&u'>1.\end{cases} $$

低精度每种 wave 以 share=w/Q 乘总流量：$L=(D_{sector}+D_{out})share/BW_{L2}$，$H_c=D_H share/BW_{HBM}$。mask gather $G=padding\cdot q_n\cdot span\cdot share\cdot p_{mask}/[\min(Q,slots)s_{gather}]$；NVFP4 限制 $span=\min(S,mask\_span\_k/b_k)$，并减去 $L$ 乘有 empty rows 的专家数/B（非负截断）。于是 hot=L+G，link=max(hot,H_c)。FP8/NVFP4 冷且 expert block 数异质时，使用 $\sum_e\max(hot\,b_e/B,H_c/E_a)$，将无法隐藏的 expert exposure 计入 link。它不是通过共享 FIFO 随 CTA 退役实时调整速率，而是基于 full/tail wave 的聚合服务。

### 3.13 Uniform wave ring、turn、辅助 kernel 以及 PDL

`waves.projection` 由 `ready` 或 static_ready 的 L2/HBM 两个值 l/r 得 $L_r=[l+(r-l)\mu+\log_2(c_k)l/\lceil S/d_p\rceil]/s_{ready}$。MMA step $M=2b_mb_nb_k/P_{SM}$，copy step $A=link/S$，turn=$4b_mb_n p_{drain}/s_{drain}$。定义 $p=\max(A,M)$、$f=\max(A,L_r)+M$，$(q,r)=\operatorname{divmod}(S-1,d_p)$：

$$ span=f+q\max(d_p p,f)+rp. $$

这是 `pipeline()` 的 exact recurrence（同质服务与有界 ring），不是从真实任意生产 worker trace 拟合出的精确硬件周期。`events` 的显式形式每 step 的 producer 与 ready 都依赖前一 producer 和 slot release，MMA 等待两者和前一 MMA；MMA 完成归还该 slot。FP8/NVFP4 fused 路径 `period=max(turn,span)`，其他 period=span；同宽重复 wave group 的时长为 count×period，最后 wave 减掉 period-span。projection 最终 setup+turn+各 wave duration。ready、drain 为合成服务，不给它们重复附加未证实的独立 TC/TMA 时延。

<figure class="diagram"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 252" role="img" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%"><title>图　低精度同质 ring 的 copy / ready / MMA</title><rect x="1" y="1" width="958" height="250" rx="12" stroke="currentColor" stroke-opacity=".22" fill="currentColor" fill-opacity=".025"/><text x="24" y="28" font-size="18" font-weight="700" fill="currentColor">图　低精度同质 ring 的 copy / ready / MMA</text>
<path d="M172.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="172.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">0</text>
<path d="M222.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="222.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">1</text>
<path d="M272.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="272.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">2</text>
<path d="M322.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="322.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">3</text>
<path d="M372.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="372.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">4</text>
<path d="M422.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="422.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">5</text>
<path d="M472.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="472.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">6</text>
<path d="M522.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="522.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">7</text>
<path d="M572.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="572.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">8</text>
<path d="M622.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="622.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">9</text>
<path d="M672.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="672.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">10</text>
<path d="M722.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="722.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">11</text>
<path d="M772.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="772.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">12</text>
<path d="M822.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="822.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">13</text>
<path d="M872.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="872.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">14</text>
<path d="M922.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="922.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">15</text>
<text x="24" y="81" font-size="13" font-weight="600" fill="currentColor">producer</text>
<rect x="172.0" y="61" width="100.0" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="222.0" y="81" text-anchor="middle" font-size="11" fill="currentColor">P0</text>
<rect x="272.0" y="61" width="100.0" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="322.0" y="81" text-anchor="middle" font-size="11" fill="currentColor">P1</text>
<rect x="472.0" y="61" width="100.0" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="522.0" y="81" text-anchor="middle" font-size="11" fill="currentColor">P2</text>
<rect x="622.0" y="61" width="100.0" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="672.0" y="81" text-anchor="middle" font-size="11" fill="currentColor">P3</text>
<text x="24" y="130" font-size="13" font-weight="600" fill="currentColor">ready</text>
<rect x="172.0" y="110" width="150.0" height="30" rx="4" fill="#8760b1" fill-opacity=".2" stroke="#8760b1"/><text x="247.0" y="130" text-anchor="middle" font-size="11" fill="currentColor">R0</text>
<rect x="272.0" y="110" width="150.0" height="30" rx="4" fill="#8760b1" fill-opacity=".2" stroke="#8760b1"/><text x="347.0" y="130" text-anchor="middle" font-size="11" fill="currentColor">R1</text>
<rect x="472.0" y="110" width="150.0" height="30" rx="4" fill="#8760b1" fill-opacity=".2" stroke="#8760b1"/><text x="547.0" y="130" text-anchor="middle" font-size="11" fill="currentColor">R2</text>
<rect x="622.0" y="110" width="150.0" height="30" rx="4" fill="#8760b1" fill-opacity=".2" stroke="#8760b1"/><text x="697.0" y="130" text-anchor="middle" font-size="11" fill="currentColor">R3</text>
<text x="24" y="179" font-size="13" font-weight="600" fill="currentColor">consumer</text>
<rect x="322.0" y="159" width="150.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="397.0" y="179" text-anchor="middle" font-size="11" fill="currentColor">M0</text>
<rect x="472.0" y="159" width="150.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="547.0" y="179" text-anchor="middle" font-size="11" fill="currentColor">M1</text>
<rect x="622.0" y="159" width="150.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="697.0" y="179" text-anchor="middle" font-size="11" fill="currentColor">M2</text>
<rect x="772.0" y="159" width="150.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="847.0" y="179" text-anchor="middle" font-size="11" fill="currentColor">M3</text>
<text x="480" y="220" text-anchor="middle" font-size="12" fill="currentColor">时间（µs；仅示意）</text><text x="480" y="239" text-anchor="middle" font-size="12" fill="currentColor">人工例：depth=2, A=2, Lr=3, M=3；span=15，release 由 MMA end 决定</text></svg><figcaption>图 18　低精度同质 ring 的 copy / ready / MMA。人工例：depth=2, A=2, Lr=3, M=3；span=15，release 由 MMA end 决定</figcaption></figure>

辅助服务 `auxiliary.demand` 按真实 kernel 分类：normal routing 读 4TE_g logits、reduce work T E_g k、atomic Tk（CoopKernel 用 prefix 输入）；MX index 读 8Tk indices/weights，写 8A+4E_g，atomic A，不重复全局 topk；routing_workspace 写 4(E_g+A)；quantization 的 convert/reduce/exp2/fma、fused SwiGLU 输入与 encoded output；weighted_combine 读 2AH+8A、写 2TH，FMA=AH。`auxiliary.service` 把每类 operation 按 256 单位对每 SM 向上舍入（scores dependency 特例），用 profile `rates_per_sm`, `per_sm_us`, `setup_us`, `stream_factor` 得 lanes，$T_{aux}=T_{setup}+\max(T_{memory},T_{atomic},T_{convert},T_{dependency},...)$。这是边界明确的阶段服务，不是 scalar/LDST/SFU 真实 warp 级仲裁；时间和 traffic 不要重复计。

`waves.schedule` 对相邻 stage 采用 `aux.overlap` × min(previous_us,current_us)（当前为 routing_workspace 时不重叠）；因此 $start_j=end_{j-1}-\delta_j$，$end_j=start_j+T_j$。这个局部手交是 graph 内测量先验，不是通用 PDL token，也不能把该比例用于跨 rank 或 Attention 与 MoE。归档 `reports/parameters.md` 的开关 PDL 配对（每组 32）仅说明观测交叠，开关改变 kernel signature，不能独立证明该模型系数；MX 未配对。

| 精度 | PDL 开启观测 overlap 中位数 | 关闭 |
|---|---:|---:|
| FP8 | 5.48% | 0.39% |
| Block FP8 | 10.23% | 0.21% |
| NVFP4 | 13.40% | 0.19% |

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" role="img" aria-label="图　生产低精度 graph 的边界与局部重叠" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　生产低精度 graph 的边界与局部重叠</title><defs><marker id="moe-19-mo10a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　生产低精度 graph 的边界与局部重叠</text>
<path d="M248.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-19-mo10a)"/>
<path d="M712.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-19-mo10a)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-19-mo10a)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-19-mo10a)"/>
<path d="M480.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#moe-19-mo10a)"/>
<rect x="24.0" y="49" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Input quant / routing</text>
<text x="248.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">auxiliary work + measured lanes</text>
<rect x="488.0" y="49" width="448.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="712.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">MX prepared</text>
<text x="712.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">local index，不计 input quant</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">W13 projection</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">full/tail wave、mask、fused turn</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Block FP8: act+quant</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">其他精度：依签名 fused</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">W2 projection</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">重新生成 N/K geometry</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Weighted combine</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">本地结果；不含卡间通信</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">每相邻 stage 只按模型记录的 overlap 启动；opaque 域没有独立动态竞争</text></svg>
<figcaption>图 19　生产低精度 graph 的边界与局部重叠。每相邻 stage 只按模型记录的 overlap 启动；opaque 域没有独立动态竞争</figcaption>
</figure>

### 3.14 从物理几何到 latency：完整可复算的生产 BF16 与 NVFP4 例子

#### 3.14.1 生产 BF16：压缩 K-stream 与 persistent worker 的边界

生产 BF16 task 每个有效 m≤8、n=128，W13 gate/up paired 的 B bytes 为 $4nK$、A bytes 为 $2mK$，输出 fused strip $2mn$。W2 读取这些 fused strip，每个 BK128 请求 $256m$ B，权重 $2nK$ B。令 $t$ 为 worker task start、$D_{mem}$ 为一次 `port.read` 的 FIFO deadline、$L=ready\_ns+\chi\cdot miss\_ns$、$K_s=K/128$，$\chi$ 为 miss/pending 二值。`ProductionMatrix.execute` 的模型为

$$D_{ready}=\max(D_{mem},t+\lceil K_s/6\rceil L),\quad D_{tensor}=t+L+F_{issued,task}/P_{tc,ns},$$
$$D_{task}=\operatorname{StoreFinish}(\max(D_{ready},D_{tensor}),2mn).$$

所有 persistent workers 都完成并释放容量后，stage 才完成。真实 signature 路径的六槽是聚合供给约束，而非逐包事件；W13 fused SwiGLU 已被该 template 覆盖，不另加 fixed `Sequence.transition`。外层 routing 与 combine 为组合服务，整体按真实串行 stage 边界计时。

仓库 `production_moe.json` 例：T=16、E=64、topk=8、hist=[2]*64、H=2048、I=768，A=128，M tiles=64，padded=512，几何比 25%。W13 投影几何计数 64×12=768，而 runtime gate paired tasks=384；W2 tasks=1024。几何总计 1792、runtime 共 1408 tasks。有效 1.207959552 GFLOP、实发 4.831838208 GFLOP、活跃权重 603,979,776 B（576 MiB）；小 M 与大 weight footprint 同时存在，必须让 cache 与 worker 共同求解。

#### 3.14.2 NVFP4：真实 signature 的 geometry、scale 与 sector

使用 `configs/workloads/moe_nvfp4.json`：H=4608、I=2048、T=512、E=6、topk=2，hist=[171,171,171,171,170,170]，A=1024。实际分派为 inferred。W13 `tile=(192,128,256), cluster=(1,2,1), depth=3`，W2 tile 相同但 cluster=(1,1,1)，depth=3。

| 几何量 | W13 | W2 |
|---|---:|---:|
| N / K | 4096 / 4608 | 4608 / 2048 |
| padded rows | 1152 | 1152 |
| N macro blocks | 16 | 36 |
| cluster count | 96 | 216 |
| K steps / cluster | 18 | 8 |
| useful FLOPs | 38,654,705,664 | 19,327,352,832 |
| issued FLOPs | 43,486,543,872 | 21,743,271,936 |
| instruction count | 6912 | 6912 |
| weight bytes/expert | 10,616,836 | 5,308,420 |
| sector_read bytes | 158,074,048 | 79,037,760 |
| output bytes | 1,179,652 | 9,437,184 |

W13 每 expert 权重 $4096(4608/2+4608/16)+4=10,616,836$ B；A 量化为 $1024(4608/2+4608/16)+4=2,654,212$ B，其中 scale/global=294,916 B。令 $\sigma(x)=32\lceil x/32\rceil$，$J=16\cdot2=32$，则 $D_{sector}=6\sigma(10,616,836)+32[\sigma(1152\cdot4608/2)+\sigma(294,916)]=158,074,048$ B。注意 padded activation 与 valid scale 不使用相同 M；这是当前模型的聚合请求定义，不是真实逐地址 counter。W13 fused output 是编码后的 1024×2048，而不是 BF16 1024×4096 中间张量。

Graph working set 为活跃权重 $6(10,616,836+5,308,420)$ 加 $2T(H+Ik)$，共 104,464,432 B。以源 profile L2=132,644,864 B 得 pressure=$2W/C-1=0.57509954$；每个专家恰一 M block，重复权重项消失，W13/W2 HBM 权重需求分别约 36,634,425/18,317,219 B。这是 working-set proxy，而不是 PanelStore 实际 cache hit。W13 两 CTA cluster 只有 74 slots，96 clusters 分成 full 74、tail 22；W2 有 148 slots，分为 148+68。各 wave 根据活动 cluster 和 depth 重算带宽，不能直接用 ceil(Q/slots) 乘满 wave latency。

<figure>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 285" role="img" aria-label="实际 NVFP4 wave 几何" width="100%"><g font-family="system-ui, sans-serif" fill="currentColor"><text x="25" y="30" font-size="17" font-weight="bold">NVFP4 · B200 148 SM · full / tail wave</text><text x="25" y="73" font-size="14" font-weight="bold">W13 · 2 CTA cluster</text><rect x="220" y="48" width="490" height="36" rx="5" fill="#3977b0" fill-opacity=".22" stroke="#3977b0"/><text x="465" y="71" text-anchor="middle" font-size="14">Full: 74 clusters</text><rect x="716" y="48" width="145" height="36" rx="5" fill="#16806f" fill-opacity=".22" stroke="#16806f"/><text x="788" y="71" text-anchor="middle" font-size="13">Tail: 22</text><text x="25" y="128" font-size="14" font-weight="bold">W2 · 1 CTA cluster</text><rect x="220" y="104" width="439" height="36" rx="5" fill="#3977b0" fill-opacity=".22" stroke="#3977b0"/><text x="440" y="127" text-anchor="middle" font-size="14">Full: 148 clusters</text><rect x="665" y="104" width="196" height="36" rx="5" fill="#16806f" fill-opacity=".22" stroke="#16806f"/><text x="763" y="127" text-anchor="middle" font-size="13">Tail: 68</text><rect x="25" y="164" width="850" height="45" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="450" y="191" font-size="15" font-weight="bold" text-anchor="middle">各 wave 单独计算 load → L2 / HBM / gather → copy interval</text><rect x="25" y="225" width="850" height="43" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="450" y="251" font-size="15" text-anchor="middle">同质 K-ring 求 span，最后一 wave 不重复计 turn</text></g></svg>
<figcaption>图 20　实际 NVFP4 fixture 的 full / tail wave 划分；条宽按各 projection 的相对 cluster 数</figcaption>
</figure>

#### 3.14.3 同质 ring 为什么可以闭式求解

对当前 `waves.events`，producer i 需前一 producer 与同 slot 上一 consumer 完成；ready 使用相同 predecessor；MMA 需 producer、ready 和前一 consumer。记 u_i 为 copy completion，v_i 为 MMA completion，d 为 depth，A/L/M 为 copy interval/ready/MMA，初始完成时间为零，则

$$a_i=\max(u_{i-1},v_{i-d}),\quad u_i=a_i+A,\quad r_i=a_i+L,\quad v_i=\max(u_i,r_i,v_{i-1})+M.$$

同质间隔 $p=\max(A,M)$，首链 $f=\max(A,L)+M$。每 d 步至少经过 $dp$ 与 slot 依赖链 f 的较大者；从 v_0=f 递推，$(q,r)=\operatorname{divmod}(S-1,d)$，得到 $v_{S-1}=f+q\max(dp,f)+rp$。如果 f>dp 则 credit / ready 成为限制；否则主要是 copy 或 Tensor interval。人工例 A=2、L=3、M=3、S=5：d=2 时 span=18 µs，d=1 时 span=30 µs。它是当前 homogeneous ring 的精确解，不证明生产硬件逐 K-step 时间完全符合该模型。

实际 NVFP4 reference 结果（µs）：

| Wave | active | L2 | HBM | gather | copy / step | ready | MMA / step | span |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W13 full | 74 | 8.135316 | 4.420389 | 5.901865 | 0.779843 | 0.601482 | 0.206919 | 14.244100 |
| W13 tail | 22 | 6.969491 | 3.049828 | 0 | 0.387194 | 0.601482 | 0.206919 | 7.390699 |
| W2 full | 148 | 4.017470 | 1.964618 | 0 | 0.502184 | 0.601482 | 0.206919 | 4.323688 |
| W2 tail | 68 | 3.441750 | 1.355480 | 0 | 0.430219 | 0.601482 | 0.206919 | 3.819933 |

W13 full $A=(8.135316+5.901865)/18=0.779843$，$p=A,f=A+M=0.986762$，q=5、r=2，span=14.2441。W13 tail 的 mask 附加项被 L2 exposure 减项截断为 0，并不意味着空 slot 不再存在。startup=4.347458、turn=8.0，所以 W13=$4.347458+8+14.244100+7.390699=33.982257$ µs；W2=$4.347458+8+4.323688+3.819933=20.491079$ µs（四舍五入）。W13 尾 wave period=max(turn,span)=8，但作为最后 wave 只收 span，最后再收一次 turn。

##### 数值例：逐步 DAG 与同质 ring 闭式如何得到相同答案

取 depth=2、steps=5，copy service=0.4 µs、ready=1.4 µs、MMA=0.5 µs（均是假设）。`waves.events` 里 copy、ready 节点从同一旧 producer 和 slot token 出发，consumer 需等待 copy、ready 及前一个 consumer 全部完成。注意 ready 与 copy 不是两个串行累加的延迟。

| K step | slot | copy/ready begin | copy end | ready end | MMA start | MMA done |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.00 | 0.40 | 1.40 | 1.40 | 1.90 |
| 1 | 1 | 0.40 | 0.80 | 1.80 | 1.90 | 2.40 |
| 2 | 0 | 1.90 | 2.30 | 3.30 | 3.30 | 3.80 |
| 3 | 1 | 2.40 | 2.80 | 3.80 | 3.80 | 4.30 |
| 4 | 0 | 3.80 | 4.20 | 5.20 | 5.20 | 5.70 |

按 `waves.pipeline`：$f=\max(0.4,1.4)+0.5=1.9$，$p=\max(0.4,0.5)=0.5$；$steps-1=4=2×2+0$。最终 $span=f+2\max(2p,f)=1.9+2×1.9=5.7$ µs，与展开的逐步 DAG 一致。这里的 `max(2p,f)` 表示每次复用同一 buffer 必须满足从发起到 consumer 完成的完整依赖，并不是简单的 max(Tensor总时间, HBM总时间)。在 production 模型中再根据 full/tail wave 规则、turn、drain、setup 组合；不应在这一层再次支付已经包含于 copy/ready 的服务。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="同质 wave 内的两个 producer 约束与 consumer" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>同质 wave 内的两个 producer 约束与 consumer</title><defs><marker id="moe-21-fig1009a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">同质 wave 内的两个 producer 约束与 consumer</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">previous producer</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">copy admission</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">same-slot previous consumer</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">buffer release</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">copy</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">0.4 µs</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">ready</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">1.4 µs</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">MMA start</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">等待 copy、ready、previous MMA</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">consumer done</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">0.5 µs 后释放 slot；供下一轮使用</text><path d="M248.0 107 V119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-21-fig1009a)"/><path d="M712.0 107 V119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-21-fig1009a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-21-fig1009a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-21-fig1009a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">人工参数；每个 wave 的 service 已聚合，非逐 CTA 的共享 HBM 排队。</text></svg>
<figcaption>图 21　同质 wave 内的两个 producer 约束与 consumer</figcaption>
</figure>

#### 3.14.4 辅助阶段与最终 makespan

辅助 operation V_o 的每 SM 向上舍入工作量 $256\lceil V_o/(256G)\rceil$，除以 profile `rates_per_sm[o]` 及 scalar multiplier；memory lane 是 read+write 除 aux BW（pack/vector_sum 再乘 stream_factor）；scores dependency 用 ceil(T/G)，其余适用 dependency 用 units(items)。setup+max(lanes) 得组合 kernel 服务；routing/workspace 再应用 routing multiplier。PDL 局部 overlap 从上一段的开始时刻和 duration 生成 handoff，不是任意跨 kernel 竞争的真实资源调度。

同一次 CPU prediction 的最终 graph：

| Stage | Start (µs) | Duration (µs) | Overlap (µs) | End (µs) |
|---|---:|---:|---:|---:|
| Input quant | 0 | 3.466058 | 0 | 3.466058 |
| Routing scores | 3.237719 | 6.510343 | 0.228340 | 9.748062 |
| Routing coop | 9.347519 | 6.080000 | 0.400543 | 15.427519 |
| W13 | 15.026976 | 33.982256 | 0.400543 | 49.009232 |
| W2 | 47.659306 | 20.491078 | 1.349927 | 68.150384 |
| Weighted combine | 67.591202 | 8.488051 | 0.559182 | 76.079253 |

总服务和 79.017787 µs，交叠约 2.938534 µs，最终 76.079253 µs。上述所有预测数据来自本次读取并运行实际配置，未重采 GPU timing。`isolated.reference` 给不同 service node 建独立 fixed_slots domain，不能将其称作 W13、W2、路由及量化在同一物理 TC/L2/HBM 域的动态竞争。


#### 3.14.5 辅助阶段从实际工作量到 service lane 的详细推导

固定一个教学输入：global experts=64，local histogram 有 $A=96$ assignments，$T=32,H=4096,I=1536,k=4$（rank-local 不要求 A=Tk）。若是非 MX 的 score/select routing，`auxiliary.demand` 统计 read=$4TE_g=8192$ B、write=$8A=768$ B、reduce ops=$TE_gk=8192$、atomic ops=$Tk=128$；CoopKernel prefix 路径改为读 $8Tk=1024$ B，不再支付完整 score reduce。MX local index 则 read=1024 B、write=$8A+4E_g=1024$ B、atomic=$A=96$。这三个 boundary 的输入已经准备到不同阶段，不能比较单个 `routing` 名称就断言真实算法效率。

对于 Block FP8 的 fused activation_and_quantization，$E=AI=147,456$，输入是 W13 的两份 BF16 值，read=$4E=589,824$ B，encoded output 为 $E+4A\lceil I/128\rceil=152,064$ B；exp2=$E$，fma=$2E$，convert=$E$，reduce=$E$。这里的 `operations` 是模型工作单位，不是 hardware counters。对 combine，read=$2AH+8A=787,200$ B，write=$2TH=262,144$ B，FMA=$AH=393,216$；它只表示 rank-local 加权聚合，不计跨卡交换。

令 G=148，operation lane 的工作量归一化为 $U(x)=256\lceil x/(256G)\rceil$。fused quant 中 $U(E)=1024$，$U(2E)=2048$。假设 per-SM exp2=1024 ops/µs、FMA=4096 ops/µs、convert=2048 ops/µs、reduce=1024 ops/µs，scalar ratio=1，memory=200,000 B/µs，setup=1.5 µs，省略 family-specific dependency lane，则 lane 分别是1、0.5、0.5、1、3.70944 µs。$T_{aux}=1.5+\max(1,0.5,0.5,1,3.70944)=5.20944$ µs。真实 `service()` 还对 pack/vector_sum 使用 `stream_factor`、对 profile 中有 per_sm_us 的 family 增加 dependency lane，本例只用于展示单位、量化与 max 的数学含义，不能当 B200 实测或完整生产输出。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="MoE 辅助算子：数值工作、访存与服务约束" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>MoE 辅助算子：数值工作、访存与服务约束</title><defs><marker id="moe-22-fig1010a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">MoE 辅助算子：数值工作、访存与服务约束</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">routing / quant / combine</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">symbol 决定真实 family 和计时边界</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">read / write bytes</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">输入输出数值格式</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">ops / items</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">exp2、fma、reduce、convert、atomic</text><rect x="24.0" y="215" width="293.3333333333333" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="170.66666666666666" y="238" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Memory service</text><text x="170.66666666666666" y="258" fill="currentColor" text-anchor="middle" font-size="11">bytes / bandwidth</text><rect x="333.3333333333333" y="215" width="293.3333333333333" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Scalar service</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="11">U(ops) / per-SM rate</text><rect x="642.6666666666666" y="215" width="293.3333333333333" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="789.3333333333333" y="238" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Dependency lane</text><text x="789.3333333333333" y="258" fill="currentColor" text-anchor="middle" font-size="11">匹配 family 的已测 service</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Setup + max(lanes)</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">isolated stage 完成，随后按依赖与 PDL handoff 求解</text><path d="M480.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-22-fig1010a)"/><path d="M480 119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-22-fig1010a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H170.66666666666666 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-22-fig1010a)"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-22-fig1010a)"/><path d="M480 202 H789.3333333333333 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-22-fig1010a)"/><path d="M170.66666666666666 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M789.3333333333333 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#moe-22-fig1010a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">此阶段的 lane 并非通用动态共享硬件队列；不得重复计算已融合的服务。</text></svg>
<figcaption>图 22　MoE 辅助算子：数值工作、访存与服务约束</figcaption>
</figure>

### 3.15 逐精度详解：同样是 Grouped GEMM，为什么不能共享一个 FP8/FP4 效率

本节把 §3.10–3.13 的公共公式放回真实的数值路径。低精度的核心区别有四个：A/B 数据的存储与 scale 契约、W13 后的激活是否融合、所选 tile/cluster/depth、以及访问模式对应的 ready/traffic/turn 模型。输入、权重、激活中间量、最终 BF16 输出应分别统计，不把所有 tensor 都按同一 dtype 计费。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 390" role="img" aria-label="生产精度路径：数值格式、融合边界与本地 MoE 阶段" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>生产精度路径：数值格式、融合边界与本地 MoE 阶段</title><defs><marker id="moe-23-moefull_precisionpaths" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="388" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">生产精度路径：数值格式、融合边界与本地 MoE 阶段</text>
<text x="103.0" y="48" font-size="13" text-anchor="middle" font-weight="650" fill="currentColor">输入准备</text>
<text x="287.0" y="48" font-size="13" text-anchor="middle" font-weight="650" fill="currentColor">Routing</text>
<text x="471.0" y="48" font-size="13" text-anchor="middle" font-weight="650" fill="currentColor">W13</text>
<text x="655.0" y="48" font-size="13" text-anchor="middle" font-weight="650" fill="currentColor">Activation / Quant</text>
<text x="839.0" y="48" font-size="13" text-anchor="middle" font-weight="650" fill="currentColor">W2 → Combine</text>
<text x="18" y="62" font-size="11" text-anchor="start" font-weight="650" fill="currentColor">Static FP8</text>
<rect x="18" y="64" width="170" height="54" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="103.0" y="87.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">BF16→E4M3</text>
<text x="103.0" y="103.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">per-tensor scale</text>
<rect x="202" y="64" width="170" height="54" rx="6" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.12"/>
<text x="287.0" y="95.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">logits → mapping</text>
<rect x="386" y="64" width="170" height="54" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="471.0" y="87.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">FP8 grouped</text>
<text x="471.0" y="103.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">fused SwiGLU</text>
<rect x="570" y="64" width="170" height="54" rx="6" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.12"/>
<text x="655.0" y="87.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">W13 内融合</text>
<text x="655.0" y="103.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">量化 intermediate</text>
<rect x="754" y="64" width="170" height="54" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="839.0" y="87.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">FP8 W2</text>
<text x="839.0" y="103.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">BF16 combine</text>
<path d="M188 91L202 91" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M372 91L386 91" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M556 91L570 91" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M740 91L754 91" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<text x="18" y="137" font-size="11" text-anchor="start" font-weight="650" fill="currentColor">Block FP8</text>
<rect x="18" y="139" width="170" height="54" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="103.0" y="162.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">BF16→FP8</text>
<text x="103.0" y="178.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">group128 scale</text>
<rect x="202" y="139" width="170" height="54" rx="6" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.12"/>
<text x="287.0" y="170.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">workspace / logits</text>
<rect x="386" y="139" width="170" height="54" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="471.0" y="162.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Block FP8</text>
<text x="471.0" y="178.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">BF16 gate/up</text>
<rect x="570" y="139" width="170" height="54" rx="6" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.12"/>
<text x="655.0" y="162.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">独立 SwiGLU</text>
<text x="655.0" y="178.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">group quant</text>
<rect x="754" y="139" width="170" height="54" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="839.0" y="162.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Block W2</text>
<text x="839.0" y="178.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">BF16 combine</text>
<path d="M188 166L202 166" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M372 166L386 166" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M556 166L570 166" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M740 166L754 166" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<text x="18" y="212" font-size="11" text-anchor="start" font-weight="650" fill="currentColor">NVFP4</text>
<rect x="18" y="214" width="170" height="54" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="103.0" y="237.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">BF16→FP4</text>
<text x="103.0" y="253.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">group16 + global</text>
<rect x="202" y="214" width="170" height="54" rx="6" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.12"/>
<text x="287.0" y="245.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">logits → mapping</text>
<rect x="386" y="214" width="170" height="54" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="471.0" y="237.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">wide M / mask</text>
<text x="471.0" y="253.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">fused SwiGLU</text>
<rect x="570" y="214" width="170" height="54" rx="6" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.12"/>
<text x="655.0" y="237.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">W13 内融合</text>
<text x="655.0" y="253.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">packed intermediate</text>
<rect x="754" y="214" width="170" height="54" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="839.0" y="237.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">FP4 W2</text>
<text x="839.0" y="253.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">BF16 combine</text>
<path d="M188 241L202 241" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M372 241L386 241" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M556 241L570 241" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M740 241L754 241" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<text x="18" y="287" font-size="11" text-anchor="start" font-weight="650" fill="currentColor">MX4×MX8</text>
<rect x="18" y="289" width="170" height="54" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="103.0" y="312.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">MXFP8 已准备</text>
<text x="103.0" y="328.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">group32 scale</text>
<rect x="202" y="289" width="170" height="54" rx="6" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.12"/>
<text x="287.0" y="312.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">indices / weights</text>
<text x="287.0" y="328.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">本地 mapping</text>
<rect x="386" y="289" width="170" height="54" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="471.0" y="312.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">MX4×MX8</text>
<text x="471.0" y="328.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">fused + wide mask</text>
<rect x="570" y="289" width="170" height="54" rx="6" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.12"/>
<text x="655.0" y="312.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">W13 内融合</text>
<text x="655.0" y="328.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">MXFP8 intermediate</text>
<rect x="754" y="289" width="170" height="54" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="839.0" y="312.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">MX4×MX8 W2</text>
<text x="839.0" y="328.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">BF16 combine</text>
<path d="M188 316L202 316" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M372 316L386 316" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M556 316L570 316" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<path d="M740 316L754 316" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-23-moefull_precisionpaths)"/>
<text x="480" y="378" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">按本次实际 fixture 路径绘制；不能将所有后端的 activation 融合假设成同一种</text></svg>
<figcaption>图 23　生产精度路径：数值格式、融合边界与本地 MoE 阶段</figcaption>
</figure>

#### 3.15.1 Static FP8：W13 fused SwiGLU 与 W2 的不同物理计划

当前 FP8 是 TRTLLM MoE 路径，采用 E4M3 payload 和 per-tensor scale；它不是 GEMM-Sim 的 per-token 动态 FP8 linear。独立 input quant 的主要 work 是把 BF16 输入转换为 FP8 payload（每个元素一次 convert），写出 global scale；静态量化没有 block reduction 的工作量。W13 的签名包含 `swiGlu` 时，直接输出 W2 消费的量化 intermediate，避免独立 BF16 gate/up materialization 与单独 SwiGLU kernel。W2 输出 BF16。即使 W13/W2 使用相同 precision，它们的 K、MMA atom、tile、stage depth 和 turn 可能不同。

取仓库 `moe_fp8.json`，H=4608、I=2048、T=512、local/global E=6、topk=2、hist=[171,171,171,171,170,170]。A=1024；输入 BF16 有 4,718,592 B，量化后为 2,359,296+4 B。W13 每专家权重=4096×4608+4=18,874,372 B；W2=9,437,188 B。W13 tile 64×128×256，cluster 1×2×1，depth=5；W2 tile 64×128×128，cluster 1×2×1，depth=8。每 expert 需要 3 个 M blocks，合计 18；两者 padded rows=1152。Q13=18×16=288 clusters、Q2=18×18=324 clusters，SM 数 148 时可容纳 74 个 cluster，因此 W13 为 3×74+66，W2 为 4×74+28。W13 的 K-step 18，W2 为 16，合计 62,208 模型 Tensor 指令；有效计算 57.982058496 GFLOP、实发 65.229815808 GFLOP。

W13 的 activation request 按 padded M 与 cluster copy 数：$32(1152\cdot4608+32)$ B，其中 32 B 为对 4 B scale 的 sector rounding；权重 request 是 $18\sigma(18,874,372)$，两者合计 509,609,536 B。W2 对应 254,805,696 B。工作集 178,782,256 B 超出模型的有效 L2 容量，pressure=1；因此上游 HBM weight 约 169.87 MB，而 L2 sector read 为 764.42 MB。三倍的 weight request 不意味着 HBM weight 被读三遍，当前 cold estimate 区分 first-touch 和 repeated M blocks。

W13 full wave 有 L2=5.405778 µs、HBM=4.429140 µs、mask=0，$A=5.405778/18=0.300321$ µs，ready=0.616263，MMA=0.137946，故 $f=0.754209$、$p=0.300321$、$q=3,r=2$，span=5.859667 µs；三个 full wave 合计 17.579000 µs，tail 5.720173 µs，加 setup 4.044068 与 drain 2.666667，W13=30.009908 µs。W2 full/tail span 为 2.701673/1.959931 µs，W2=19.477357 µs。最终 MoE 并不是这两段简单相加，还包含 routing、input quant、combine 与邻接 overlap（见 §3.16）。以上数值来自本版实际 CPU reference 运行，不是 GPU 测量。

#### 3.15.2 Block FP8：分组量化与单独激活为何成为独立 kernel

Block FP8 的 A 每行每 128 列配 FP32 scale，B 按 128×128 块配 FP32 scale；量化前需要统计组内幅值，因此 `quant_reduce_elements=quant_conversions`，不再是仅 convert 的 static FP8。设 R 行、K 列，A payload=RK B，scale=$4R\lceil K/128\rceil$ B；B scale 为 $4\lceil N/128\rceil\lceil K/128\rceil$ B。两份 scale 的广播/加载语义不同，不能按相同 per-element cost 推断访存。

当前样例的 W13 签名没有 fused SwiGLU，输出 BF16 的 R×2I，随后的 `activationDeepSeekKernel` 计算 SwiGLU 和 grouped quantization，形成 W2 的 FP8+scale 输入。单独 activation 的模型工作量为 exp2=RI、FMA=2RI、convert=RI、reduce=RI，读取 BF16 gate/up=4RI B，写出 RI+scale bytes。这些是辅助 stage 的建模操作计数，不等于 SASS 指令精确数目。W13 与 W2 有完全独立的 stage 边界；不能再把整个 SwiGLU 成本重复叠到 W13 的 epilogue 上。

实例 `moe_fp8_block.json`：T=512，H=4608、I=2048，E_g=384、E_l=6、EP=64、topk=2、hist=[86,86,85,85,85,85]，A=512；不再除以 64。W13/W2 均用 64×128×128，cluster 1×1×1，depth=6，合计 12 M blocks、padded rows=768。W13 384 clusters、36 K steps；W2 432 clusters、16 K steps。W13 2×148+88，W2 2×148+136。每个 expert W13 weight=18,874,368+4608=18,878,976 B；W2=9,437,184+2304=9,439,488 B。输入量化读取 4,718,592 B，写出 2,359,296+73,728=2,433,024 B。独立 activation_and_quantization 读 4,194,304 B，写 1,081,344 B；其中 32,768 B 为 group scale。该 stage 的模型 lane 中 exp2=6.401160 µs 大于 memory=0.685149、FMA=0.100858、convert=0.086096、reduce=0.095164 µs，再加 6.044723 µs setup，总时长 12.445883 µs。这说明融合边界不仅改变逻辑 bytes，也改变启动/计算路径；单纯按 FP8 峰值无法解释。

W13 每个满 wave 的 L2=10.873988 µs、HBM=6.205781 µs、MMA/step=0.068973、ready=0.456799。36 steps、depth=6，A=0.302055，span=11.097705 µs；两轮满 wave 与一个 tail 9.824179 µs 加 setup/drain 得 41.764221 µs。W2=25.040090 µs。额外存在 routing_workspace（3,584 B write）。这是实际样例的签名和阶段构成，不能推广为所有 Block FP8 库都必然分离 activation。

#### 3.15.3 NVFP4：宽 M、packed payload、mask 与 drain

NVFP4 的 A/B 数据 payload 按两个 FP4 元素每 byte 打包，16 个元素一组 scale，再有 4 B global scale。固定 logical matrix 的 payload 比 FP8 小，但 scale/layout、tile shape 和模板中的 gather 机制会改变供数。§3.14 已逐项计算当前 NVFP4 真实 fixture，特别注意 W13 使用 192×128×256 的宽 M 物理 tile。即使每个 expert 仅有少量 token，整个 M tile 仍可能发射。模型对 `rgTma` 且 fused W13 的特定 tile/cluster 组合才建立 mask exposure；并非所有 FP4、所有 W13 都使用同一个尾块系数。

设每专家 padded-empty slots 为 $u_e=(-m_e)\bmod(b_m c_m)$。在同一 signature、相同 M block 数下，减小有效行数会让 $\sum u_e$ 增加，而 issued FLOPs 和 weight footprint 可以不变。当前 mask 模型先将 empty slots×N blocks×受限 K span 按 wave share 与活跃 cluster 归一化成服务量，再减去已被 L2 服务覆盖的一部分。其参数由 matched projection 观测辨识；它不是已经拆清楚的 warp 指令、地址生成、zero fill、scale load 或 barrier 各自的延迟。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 335" role="img" aria-label="同 signature、相同物理 tile：有效行减少与 mask 暴露" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>同 signature、相同物理 tile：有效行减少与 mask 暴露</title><defs><marker id="moe-24-moefull_maskmechanism" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="333" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">同 signature、相同物理 tile：有效行减少与 mask 暴露</text>
<text x="245" y="61" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">171 valid + 21 empty</text>
<rect x="45" y="78" width="400" height="40" rx="6" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.18"/>
<rect x="45" y="78" width="356.25" height="40" rx="4" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.35"/>
<text x="245" y="141" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">issued M=192；weight panel 不变</text>
<text x="710" y="61" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">24 valid + 168 empty</text>
<rect x="510" y="78" width="400" height="40" rx="6" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.18"/>
<rect x="510" y="78" width="50.0" height="40" rx="4" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.35"/>
<text x="710" y="141" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">issued M=192；weight panel 不变</text>
<path d="M245 148V167H480V179" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-24-moefull_maskmechanism)"/>
<path d="M710 148V167H480V179" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-24-moefull_maskmechanism)"/>
<rect x="20" y="180" width="920" height="56" rx="6" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.12"/>
<text x="480.0" y="204.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">mask work proxy = empty slots × N blocks × K span</text>
<text x="480.0" y="220.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">按 wave share / 活跃 cluster 归一化；NVFP4 减去已覆盖的 L2 exposure</text>
<path d="M480 236L480 253" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-24-moefull_maskmechanism)"/>
<rect x="20" y="254" width="920" height="51" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="480.0" y="275.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">copy interval 与 ring span 重新求解</text>
<text x="480.0" y="291.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">少量有效 token 可能更慢；不可唯一归因于某一 gather/scale/barrier 指令</text>
<text x="480" y="325" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">例子仅表达机制；两种 M 的真实延迟需同 signature matched probe 验证</text></svg>
<figcaption>图 24　同 signature、相同物理 tile：有效行减少与 mask 暴露</figcaption>
</figure>

例如 §3.14 的每 expert 170/171 rows，width=192，每个 expert 只有一个 M block；W13 full wave 的 L2=8.135316、mask=5.901865，mask 使 hot path 增为 14.037181 µs。尾 wave 并发更低，模型的 L2 subtraction 把新增 mask 截至 0；mask slots 数没有消失，只是**按当前模型不再产生额外暴露时间**。此外 fused W13 的 drain=8 µs，W13 的 steady wave period 是 max(span,turn) 而不是所有 wave 各自加一次 drain；最后仍有一次 drain。此处 turn 是由 tile 输出面积与已校准组合参数定义的服务，不是芯片 TMEM 端口峰值的直接推导。

历史低精度实验中曾观察到同 signature、同发射量时较小有效 M 反而更慢。要解释该现象，必须把相同 issued work 下的 gather/metadata、scale、TMA ready、buffer credit 和 epilogue 做独立干预。当前模型将其中不可辨识部分保留为 mask/ready/drain 复合服务。因此应以 measured matched pair 和新 shape holdout 检查误差，不把 mask 参数视为所有架构恒定的硬件属性，也不要再加旧 V2 尾块修正造成双计。

#### 3.15.4 MXFP4×MXFP8：不同 A/B 精度与 rank-local 边界

此路径不是 NVFP4 的另一种名字：W13/W2 的权重为 MXFP4，激活为 MXFP8，逻辑 storage 中采用 group32 scale，profile 独立。对 aligned K，权重每专家 $N(K/2+K/32)$ B，激活 $RK+RK/32$ B。输入已是 MXFP8，indices/router weights 已准备，不计算 input quant、全局 routing logits/Top-K；只处理 index 到本地专家的映射和 combine。局部 assignments 并不一定等于 T×topk，甚至同一全局 token 分配到多个本地专家都可能发生。

`moe_mxfp4_mxfp8.json` 实例 T=512、E_g=384、E_l=6、EP=64、topk=6、hist=[171,172,171,170,170,170]、A=1024，H/I 与上例相同。这个 histogram 仅代表本地执行，不代表全局 3072 assignments 都在该卡。输入 payload 2,359,296 B，group32 scale=73,728 B；W13 每专家 10,027,008 B、W2 5,013,504 B，fused W13 中间量=2,162,688 B（含 65,536 B scale）。两 projection 都为 192×128×256、cluster 1×2×1、depth=3。W13 clusters=96，W2=108，分别 74+22、74+34；wide-M 规则下 A copy multiplier 为 nt 而不是 nt×c_n。W13/W2 sector read 分别 147,456,000/73,728,000 B。该规则是当前 template 的聚合近似，不代表所有 MX4 kernel 都具备相同 multicast。

工作集=99,557,376 B，pressure=0.501111660；推定 HBM 权重需求=45,221,855.62 B，MX 的 mask 为全 K steps 的聚合服务，无 NVFP4 的 mask_span/subtraction。W13 full wave：L2=10.068043、HBM=2.698873、mask=2.557765 µs，$A=(10.068043+2.557765)/18=0.701434$ µs；ready=0.831502、MMA=0.413838，span=13.169714，tail span=10.109581，加 setup 6.471186、turn 8，W13=37.750481 µs。W2=25.043460 µs。MMA rate 是源/目标 profile 给出的 MX4×MX8 对应 `peak`（当前 B200 数值与 FP8 路径相同），而不是假设“只要权重 4-bit，Tensor 就必然按 FP4 峰值”。MX 的 stage overlap 也采用独立先验，不可直接等同于 NVFP4 的 PDL 测量。

### 3.16 生产路径完整示例与结果如何复算

下表为本次扩展额外使用 Python reference 运行的三个真实 workload 配置，与前一节的 NVFP4 一起形成生产低精度完整复算组。三条新增配置均返回 `estimated`、`selection=inferred`，有不同的 histogram 或计时边界；不把该表解释为同一 workload 的 dtype 性能横评。

| 指标 | FP8 | Block FP8 | NVFP4 | MXFP4×MXFP8 |
|---|---:|---:|---:|---:|
| A local | 1024 | 512 | 1024 | 1024 |
| E global/local | 6/6 | 384/6 | 6/6 | 384/6 |
| topk | 2 | 2 | 2 | 6 |
| input quant (µs) | 3.644115 | 4.981807 | 3.466058 | 边界外 |
| routing workspace (µs) | — | 2.423622 | — | — |
| routing (µs) | 12.590343 | 12.590343 | 12.590343 | 6.080000 |
| W13 (µs) | 30.009908 | 41.764221 | 33.982256 | 37.750481 |
| activation+quant (µs) | 融合 | 12.445883 | 融合 | 融合 |
| W2 (µs) | 19.477357 | 25.040090 | 20.491078 | 25.043460 |
| combine (µs) | 8.488051 | 7.673373 | 8.488051 | 8.488051 |
| 独立 stage 服务和 (µs) | 74.209774 | 106.919340 | 79.017786 | 77.361993 |
| 最终 latency (µs) | **71.326292** | **103.813238** | **76.079253** | **67.238041** |
| Logical/issued (GFLOP) | 57.982/65.230 | 28.991/43.487 | 57.982/65.230 | 57.982/65.230 |
| sector read (B) | 764,415,232 | 513,229,824 | 237,111,808 | 221,184,000 |
| HBM weights (B，模型值) | 169,869,360 | 169,910,784 | 54,951,644 | 45,221,856 |

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 345" role="img" aria-label="生产低精度样例：阶段 start/end 及邻接 overlap（CPU 预测）" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>生产低精度样例：阶段 start/end 及邻接 overlap（CPU 预测）</title><defs><marker id="moe-25-moefull_productiontimeline" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="343" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">生产低精度样例：阶段 start/end 及邻接 overlap（CPU 预测）</text>
<path d="M167.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="167.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">0</text>
<path d="M235.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="235.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">10</text>
<path d="M303.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="303.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">20</text>
<path d="M371.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="371.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">30</text>
<path d="M439.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="439.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">40</text>
<path d="M507.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="507.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">50</text>
<path d="M575.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="575.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">60</text>
<path d="M643.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="643.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">70</text>
<path d="M711.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="711.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">80</text>
<path d="M779.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="779.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">90</text>
<path d="M847.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="847.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">100</text>
<path d="M915.0 53V263" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" stroke-dasharray="5 4"/>
<text x="915.0" y="46" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">110</text>
<text x="15" y="89" font-size="14" text-anchor="start" font-weight="650" fill="currentColor">FP8</text>
<rect x="167.0" y="65" width="24.77997955822593" height="26" rx="3" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.23"/>
<rect x="190.1475054863398" y="80" width="44.27033360630464" height="26" rx="3" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.23"/>
<text x="212.28267228949213" y="97" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">Route</text>
<rect x="231.69414806338148" y="65" width="41.34400000000028" height="26" rx="3" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.23"/>
<text x="252.36614806338162" y="82" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">Route</text>
<rect x="270.3144570341188" y="80" width="204.0673719002745" height="26" rx="3" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.23"/>
<text x="372.348142984256" y="97" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">W13</text>
<rect x="465.65645039210926" y="65" width="132.44602510946714" height="26" rx="3" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.23"/>
<text x="531.8794629468429" y="82" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">W2</text>
<rect x="594.3000364209422" y="80" width="57.7187499098542" height="26" rx="3" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.23"/>
<text x="623.1594113758694" y="97" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">Comb</text>
<text x="935" y="117" font-size="12" text-anchor="end" font-weight="650" fill="currentColor">71.326 µs</text>
<text x="15" y="158" font-size="14" text-anchor="start" font-weight="650" fill="currentColor">Block FP8</text>
<rect x="167.0" y="134" width="33.87628959153855" height="26" rx="3" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.23"/>
<rect x="200.87628959153855" y="149" width="16.48062761768094" height="26" rx="3" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.23"/>
<rect x="216.2711940668312" y="134" width="44.27033360630464" height="26" rx="3" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.23"/>
<text x="238.40636086998353" y="151" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">Route</text>
<rect x="257.81783664387285" y="149" width="41.34400000000028" height="26" rx="3" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.23"/>
<text x="278.489836643873" y="166" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">Route</text>
<rect x="296.4381456146102" y="134" width="283.99670405126926" height="26" rx="3" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.23"/>
<text x="438.43649764024485" y="151" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">W13</text>
<rect x="574.8593988683854" y="149" width="84.63200682273137" height="26" rx="3" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.23"/>
<text x="617.1754022797511" y="166" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">Act+Q</text>
<rect x="653.9159548936227" y="134" width="170.2726104086683" height="26" rx="3" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.23"/>
<text x="739.0522600979568" y="151" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">W2</text>
<rect x="820.75108217068" y="149" width="52.17893698896707" height="26" rx="3" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.23"/>
<text x="846.8405506651635" y="166" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">Comb</text>
<text x="935" y="186" font-size="12" text-anchor="end" font-weight="650" fill="currentColor">103.813 µs</text>
<text x="15" y="227" font-size="14" text-anchor="start" font-weight="650" fill="currentColor">MX4×MX8</text>
<rect x="167.0" y="203" width="41.34400000000028" height="26" rx="3" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.23"/>
<text x="187.67200000000014" y="220" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">Route</text>
<rect x="197.77725674045814" y="218" width="256.70327152057865" height="26" rx="3" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.23"/>
<text x="326.1288925007475" y="235" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">W13</text>
<rect x="410.9562164710327" y="203" width="170.2955302733376" height="26" rx="3" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.23"/>
<text x="496.1039816077015" y="220" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">W2</text>
<rect x="566.4999275793368" y="218" width="57.7187499098542" height="26" rx="3" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.23"/>
<text x="595.359302534264" y="235" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">Comb</text>
<text x="935" y="255" font-size="12" text-anchor="end" font-weight="650" fill="currentColor">67.238 µs</text>
<text x="480" y="285" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">横轴为 GPU latency 模型时间（µs）；分两行显示邻接 overlap，非两条真实 stream</text>
<text x="480" y="312" font-size="12" text-anchor="middle" font-weight="650" fill="currentColor">不同 histogram、EP 与计时边界；不可直接按此图比较精度 speedup</text></svg>
<figcaption>图 25　生产低精度样例：阶段 start/end 及邻接 overlap（CPU 预测）</figcaption>
</figure>

上述不同路径里，`service_us` 记录 stage 耗时而非互斥的 wall-time attribution。若每相邻 stage 的 overlap 为 $\delta_j$，则单 route $T=\sum_j T_j-\sum_{j>0}\delta_j$（当前 stage 序列）。例如 MX 的相邻 overlap 比较大，routing→W13 1.553933、W13→W2 6.400634、W2→combine 2.169385 µs，总共 10.123952 µs；这来自所用模型的 graph handoff，不是新测 GPU 的 overlap。若要预测任意 stream/kernel 竞争，必须由可组合物理资源状态求解，不能搬用此比例。

针对每个结果，至少检查：`selection` 是 observed/recorded/inferred 中哪一种；route 中 W13/W2 kernel 名与设备适配是否正确；`rows`、`blocks`、`nt`、`steps`、`cluster_count`、`slots` 是否匹配输入；`scale_bytes`、`sector_read`、`hbm_bytes` 的计数口径；每个 wave 的 `copy`、`ready`、`mma`、`span`、`period`、`duration` 是否满足递推；以及 `model_kind`、`opaque` 标示的未独立资源化范围。多个 route 的 stage service 与 latency 取平均，work/traffic 的计数累加，不使用不同口径估计 MFU。比较 FP8/NVFP4 时务必固定实际 kernel 边界、local histogram、shape 与缓存协议，再分解模型的 tile geometry、stage data path 和服务差异。

## 4. Solver、证据体系与独立验证

### 4.1 公共 IR 与调用链

固定 BF16 的 `TaskProviderSpec` policy 为 `moe.grouped`（外层 native provider 由 common recipe 封装），带 experts/stages/order/mapping/schedule/worker/cache/execution、task_hash、SM、tile/depth。生产 BF16 为 native production provider。低精度 `runtime.build` 构造 `ExecutionPlan`，provider `native.moe.low` 参数包括 canonical ProblemSpec、profile ID、histograms、signature symbols、projections、selection、balanced_assumption。`WorkAmount` 汇总 logical/issued FLOPs、route count、active rows、clusters、padded rows、tensor instructions、quant work、tensor storage。`run` 重新 build 且核验 plan hash，执行时硬件与 profile 必须匹配；target path 另走 transfer，不能直接修改 source plan hash 冒充目标。

低精度 reference 将 stage/wave DAG 交给 `isolated.reference`；exact_fast 使用 `isolated.fast` 关键路径；轻量 latency 路径可以 compact 同质 ring。`runtime.estimate` 校验 graph duration 与 schedule 结果在浮点容差内相等；`trace=full` 回到 reference 输出实际建模节点。低精度返回 native_partial/diagnostic、isolated_rank，traffic route totals、latency/stage mean、working_set/miss_fraction、selection、evidence、parameter_count。`sensitivity` 分别提高 tensor/hbm/l2/ready/gather/drain/routing/auxiliary 20% 后重新 schedule，表示**在当前 proxy 内**的干预，不是芯片因果实测。固定窗口的 native C++ fast 若启用，是相同限定契约的加速；Python fallback 和通用 DAG 仍需区分。未重新验证 C++ 性能。

### 4.2 Profile、原语和实验来源

| 参数族 | 当前源码/归档位置 | 证据性质 |
|---|---|---|
| 共享 fixed compute/copy/cache | `profiles/sm100/b200/common/fixed.json`、`common/` primitive probes | 固定 ring、grouped wait/issue、visitor、readout，需匹配模板；不能视为任意 ISA 的独立原语 |
| 生产 BF16 | `common/production.json`、`common/recipes/sm100/workers.py` | 有限签名、6-slot stream 与 auxiliary service |
| 低精度 | `moe/{fp8,fp8_block,nvfp4,mxfp4_mxfp8}.json`、各 routes JSON | 独立 precision，startup/ready/bandwidth/drain/mask/aux 等组合证据 |
| 量化及共享服务 | `services.json`、`core/quantization.py`、`hardware/calibration.py` | 共享 work 语义与部分 service；低精度仍保留自己的辅助参数 |
| 离线校准与发布 | `harness/calibrate/sm100/{moe,dispatch,auxiliary,fixed,production}.py`、`data/raw`、`data/sources` | 源数据/已校准导入、冻结 hash、独立 validation；不是每一项都独立微测 |

当前 profile 对参数记录 `reports/parameters.csv` 及 `reports/parameters.md`；应按测量口径（graph repeats、冷热、输入是否已 quant、local boundary、signature）解释。建议新增但尚未完成的机制实验：A. 固定短 K 扫 K/worker/issue-ready、末尾 output 和 visitor，区分启动截距和依赖等待；B. 以相同 task set 改 expert-major/interleaved、shared weight bank、worker count，测 L2/DRAM bytes、pending、尾部与 cache 暖态；C. 低精度控制相同 issued FLOPs 和 active expert 但改 mask/scale/访存 locality，分离 gather 与 L2 服务；D. PDL 配对保持相同 kernel signature，单独辨识 handoff。不能以整算子回归拟合同时辨识所有未知机制。

#### 4.2.1 参数辨识的实际算法与证据边界

固定 BF16 关键参数不是从完整 MoE latency 直接拟合。`microbench/primitives/sm100/moe/grouped.cu` 对应 `harness/calibrate/sm100/controls.py` 中 grouped 差分：

$$p_{visit}=(t_{idle}(32)-t_{idle}(1))/31,$$
$$p_{lookup}=(t_{lookup}(32,lookup)-t_{lookup}(32,indexed))/(32\cdot5),$$
$$p_{grouped\_wait}=t_{mma\_step}-p_{tc},\quad p_{grouped\_issue}=\max(0,t_{ring\_step}-t_{mma\_step}),$$
$$p_{grouped\_readout}=t_{output}-t_{lookup}.$$

lookup depth=5 对应 32 expert 的对照。这里差分只有在实际匹配模板、访存、时钟与编译资源的条件下才具有对应物理含义，不能解释成任意指令延迟。`harness/calibrate/sm100/fixed.py` 进一步读取 `data/raw/b200/pipeline/probes.json`，校验 UUID、样本数≥30 和正确性；使用 8/48 K-step 的时延差分、24-step 中间点核查、多个 blocks 的中位数，辨识固定 s2/s3 wait、issue、cold refill 和 ingress 服务率。retention probe 的 matching binary/device 提供 `warm_window_bytes`。这些与 grouped 专项参数共同发布在 `common/fixed.json`；普通 GEMM 的 s2/s3 与 grouped 的 wait/issue/readout 不混用。

低精度 `harness/calibrate/sm100/flow.py` 读取 `data/raw/b200/moe/projections.json.gz` 中的 seed、waves 和 matched 观测。拟合的是独立 W13/W2 kernel trace duration 而非整 MoE latency。定义 $r=|\log(\max(0.1,\hat t)/t)|$，目标为稳健分段损失：

$$J=\operatorname{mean}\begin{cases}r^2&r<0.2\\0.4r-0.04&r\ge0.2.\end{cases}$$

先由 `seed_fit` 多初值 coordinate search 获得 startup、L2/HBM exposure、ready、mask 或 static_ready；再 `fit` 用 wave 特征做 refined 搜索，并从多个 drain candidates 选各 precision loss 之和最小者。`fit_mask` 对 NVFP4 matched tail pair 使用未 mask anchor 的 bias、候选 K span、mask rate，拒绝缺少 gather saturation 的数据。`moe.py::build` 将归档 bandwidth 点除以 exposure factor，将 tma_ready_us 与对应 ready 系数组合，产生实际低精度 profile。**这些是有 scope 的复合有效参数，不是独立 L2、HBM、TMA、MMA 原语的唯一辨识。**

`harness/calibrate/sm100/auxiliary.py` 读取 `services.jsonl` 91 条控制，每条 17 个样本：以 saturated differential slope 测算 FMA/exp2/convert/reduce/atomic，再除以 148 得每 SM 服务率。`stages.json.gz` 提供 per-kernel trace，用两侧稳健中心计算 memory/dependency 斜率与截距，发布 `stream_factor`、`setup_us`、`per_sm_us`；fused SwiGLU 依赖 throughput cap 合入 exp2 rate，避免重复计费。普通低精度 overlap 从所选相邻 stage 的 trace 取中位数；MX 使用独立先验，并未通过相同 PDL 开关实验独立确认。真实 route catalog 与时间 profile 分开且 hash 绑定，不能用完整 MoE latency 作为 dispatch lookup 表。

| 参数类型 | 实际生产过程 | 迁移限制 |
|---|---|---|
| 固定 footprint / geometry | 模板、资源规格与编译证据 | 仅同机制合法模板 |
| fixed MMA/copy/BW/ready | matched 原语与组合 probe | scope、dtype、并发、时钟必须匹配 |
| lookup/issue/wait/readout | fixed grouped 差分 | 不直接当任意芯片独立指令时延 |
| low ready、L2/HBM、mask/drain | 独立 memory 证据与 projection trace 联合辨识 | 包含暴露服务与模板依赖 |
| auxiliary、PDL | operation sweep 与 per-stage trace | 依赖真实 graph、精度及后端 |
| route catalog | 真实 symbol、shape 和 expert partition | 不是 target 自动最优 kernel 搜索 |

#### 4.2.2 实验与模型验证方法

建立新 profile 时，先固定模板、GPU clock/power、软件版本、cache/graph 边界、输入布局与正确性，使用重复测量中位数和分布；分离 GPU event time 和 CPU enqueue/JIT。不要把同 shape 重复样本拆成校准/验证；按 histogram/geometry/signature 或独立 trace session 分组。Debug worker 插桩验证执行次序，未插桩 kernel 用于 latency。建议的补测（不是当前已有命令）：

| 实验 | 正交控制与观测 | 模型问题 |
|---|---|---|
| Fragmentation | 固定 H/I 与 A，扫描 BM−1/BM/BM+1，不同 expert 分配 | issued atom 与实际 launch 是否吻合 |
| Weight locality | 同 task set 的 expert-major/interleaved、shared/unique weight 与 bank；L2/HBM bytes | 相同 FLOPs 是否能预测不同流量 |
| Short K / Worker tail | 固定 tile，扫 K step、direct/persistent 与 worker count，分离 output | 访存与启动、尾部等待、固定 FIFO 假设 |
| Mask / gather / scale | 同 signature 与 issued MMA，valid 与 padded rows、地址及 scale | NVFP4/MXFP4 暴露等待是否可辨识 |
| PDL | 相同 payload、signature，单/多次 Graph、PDL 开关 | producer-ready 与 graph overlap 的证据 |
| Cross device | 冻结源 profile，目标独立微测/盲验 | 绝对时延与加速比误差分别评估 |

APE 定义 $100|\hat t/t-1|$；附 signed error、absolute µs、P50/P90、覆盖和失败样本。精度指标是路径、边界、软件协议匹配时的评价；不能由较低 APE 推出真实资源建模粒度更高。独立实验也应检查 traffic、MMA geometry、worker 顺序、capacity、cache trend 与干预方向。对短 kernel 要同时看 absolute error，防止分母过小夸大误差。


### 4.3 当前归档 B200 验证：不是旧 V1.2 指标

| 分组 | 样本 | P50 APE | P90 APE |
|---|---:|---:|---:|
| fixed.moe | 48 | 6.96% | 12.04% |
| moe.all.auto | 330 | 6.78% | 21.81% |
| moe.all.observed | 330 | 5.74% | 18.67% |
| moe.fp8.auto | 88 | 4.39% | 12.12% |
| moe.fp8.observed | 88 | 4.51% | 11.86% |
| moe.fp8_block.auto | 88 | 4.52% | 23.42% |
| moe.fp8_block.observed | 88 | 4.00% | 14.67% |
| moe.mxfp4_mxfp8.auto | 66 | 14.58% | 32.87% |
| moe.mxfp4_mxfp8.observed | 66 | 14.28% | 22.33% |
| moe.nvfp4.auto | 88 | 6.75% | 19.82% |
| moe.nvfp4.observed | 88 | 4.74% | 12.91% |
| production.moe | 48 | 5.31% | 10.77% |

目标为 P50<15%、P90<30%（分组独立）。低精度 observed 与 auto 共享测量，前者输入真实 kernel names，后者由 catalog 选择；MX auto P90 32.87% 未达门槛，observed P90 22.33%，应优先检查 dispatch 与 wide-M/scale/mask 模型，不直接修改整个 precision 的效率系数。fixed.moe、production.moe 与低精度边界不同，不能直接比较 APE 判断哪种 kernel 实际更快。报告为仓库留存结果，本次不重新采 GPU。

### 4.4 Microbenchmark 实验设计：由硬件行为辨识模型

#### 4.4.1 参数生产层级与实际证据链

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 344" role="img" aria-label="微基准证据链：独立控制、组合辨识、冻结参数、盲验" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>微基准证据链：独立控制、组合辨识、冻结参数、盲验</title><defs><marker id="moe-26-moefull_benchchain" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="342" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">微基准证据链：独立控制、组合辨识、冻结参数、盲验</text>
<rect x="20" y="48" width="290" height="65" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="165.0" y="76.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">L0 · 独占原语</text>
<text x="165.0" y="92.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">MMA / Copy / Memory</text>
<path d="M165 113V132H480V150" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-26-moefull_benchchain)"/>
<rect x="335" y="48" width="290" height="65" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="480.0" y="76.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">L1/L2 · Matched probes</text>
<text x="480.0" y="92.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">Ring / Visitor / Cache</text>
<path d="M480 113V132H480V150" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-26-moefull_benchchain)"/>
<rect x="650" y="48" width="290" height="65" rx="6" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.12"/>
<text x="795.0" y="76.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">L3 · 生产阶段</text>
<text x="795.0" y="92.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">Projection / Aux / Dispatch</text>
<path d="M795 113V132H480V150" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-26-moefull_benchchain)"/>
<rect x="20" y="151" width="920" height="52" rx="6" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.12"/>
<text x="480.0" y="173.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">辨识器与 profile</text>
<text x="480.0" y="189.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">差分斜率 · matched anchor · robust log loss · SHA / validity</text>
<path d="M480 203L480 218" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-26-moefull_benchchain)"/>
<rect x="20" y="219" width="920" height="53" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="480.0" y="241.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">独立留出验证</text>
<text x="480.0" y="257.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">geometry · traffic · latency APE · observed vs inferred · target ratio</text>
<text x="480" y="304" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">只将独立可辨识项视为 primitive；不可辨识项保留 composite 及适用域</text>
<text x="480" y="326" font-size="12" text-anchor="middle" font-weight="650" fill="currentColor">不得用最终 holdout latency 反向校准后仍称盲测</text></svg>
<figcaption>图 26　微基准证据链：独立控制、组合辨识、冻结参数、盲验</figcaption>
</figure>

| 层级 | 归档测量/采集实现 | 参数提取 | 消费位置 |
|---|---|---|---|
| L0 memory/copy | `microbench/primitives/sm100/memory.cu`、`data/raw/b200/` 的 copy、memory、retention 记录 | packet/并发点、L2/HBM 服务、first-ready、cold increment | `common/fixed.json` 及生产 profile |
| L1 fixed tile | `data/raw/b200/fixed/{controls,pressure,detached}.json` | s2/s3 wait、issue、setup、reserve、output、footprint | `harness/calibrate/sm100/{controls,fixed}.py`；`MatmulTileProgram` |
| L2 grouped | `microbench/primitives/sm100/moe/grouped.cu`、`data/raw/b200/fixed/visitor.json` | visit、lookup、grouped wait/issue/readout | fixed grouped native worker |
| L3 projection | `microbench/recipes/moe/{precision,production,collect,graph}.py`、`data/raw/b200/moe/projections.json.gz` | startup、bandwidth exposure、ready、mask、drain | `harness/calibrate/sm100/{flow,moe}.py`；`waves.projection` |
| L3 auxiliary | `microbench/primitives/sm100/moe/auxiliary.cu`、`data/raw/b200/moe/{services.jsonl,stages.json.gz}` | per-SM op rates、stream factor、setup、dependency、overlap | `auxiliary.service` |
| L3 dispatch | `data/raw/b200/moe/dispatch.json.gz` | observed symbol catalog、token/shape partition | `harness/calibrate/sm100/dispatch.py`；`precision.select` |
| L4 验证 | `reports/accuracy.md`、`reports/transfer.md` 及对应留出数据 | latency APE、paired ratio、覆盖 | 独立发布评估 |

对固定 grouped，`grouped.cu` 的匹配模式使用多点差分。令 $t_x^{(b)}(n)$ 为 b 个 CTA 的 n-step 中位时间，取

$$s_x=\operatorname{median}_{b\in\{1,32,148\}}\frac{t_x^{(b)}(32)-t_x^{(b)}(1)}{31}.$$

MMA-only 每步执行一组 MMA 和相应 commit；burst 在同一 commit 前执行四组。则 $p_{tc}=(s_{burst}-s_{mma})/3$，$p_{wait}=s_{mma}-p_{tc}$，$p_{issue}=[s_{ring}-s_{mma}]_+$。n=8 的中间点用于核查线性假设。这里 $p_{tc}$ 是固定 K-step 的有效 TC service，不是任意单条 tcgen05 指令的 latency。若某组 matched probe 得到 mma-only slope=300 ns/step、burst=600 ns/step、joint=380 ns/step（人工参数），则 TC=100 ns、commit/wait=200 ns、refill issue=80 ns。如果再将 380 ns 当额外 TMA 时间加上去，会重复计算同一联合服务。实际 `MatmulTileProgram` 把 first-ready、共享 FIFO、refill issue、commit 放在不同依赖边上，以 slot 约束重算暴露等待。

对低精度 projection，`flow` 的拟合目标以 log residual 减轻长/短 kernel 的绝对时间差异，`fit_mask` 使用未 mask 的 matched anchor 及候选 K span 辨识复合 mask service。如果只有总体 MoE latency，没有 W13/W2 stage trace 和 matched empty slots，mask、ready、drain 可互相补偿，无法唯一辨识。当前将其作为有 scope 的组合参数，下一步需要更独立的 gather-only/full-mask 对照，而不是无限增加 residual 系数。

#### 4.4.2 面向新芯片的正交测量矩阵（研究计划）

以下是后续实验方法，不等于仓库中所有 probe 已实现。先在 B200 验证；目标 ISA 不支持源模板时应建立目标合法 template。

| 实验目的 | 固定条件 | 扫描 / 采集 | 判断标准 |
|---|---|---|---|
| 逻辑、padding、实发 | dtype、N/K、tile、kernel ID | m=0/1/BM−1/BM/BM+1；实际 MMA/输出 | 核对整数 geometry；不从 elapsed 反推 issued |
| Tensor 吞吐和依赖 | 指令形状、operand path | 独立 accumulator 数、K-step、commit、并发 | 分离 dependency、issue/saturation，注明复合测量 |
| Copy ready / rate | 路径、payload、对齐、stage | hot/cold、outstanding、active CTA、cache sweep | 独立确认 first-ready、rate、credit 及横轴 |
| Group visitor | fixed task set、cache hot、相同权重 footprint | lookup/indexed、expert count、worker 顺序 | 对照 metadata 与访存 counter，不重复算 switch/miss |
| 权重 locality | same total FLOPs/issued/tile | 独立/共享 weight IDs、order、cold/hot/rotating | 同时验证 DRAM/L2 bytes 和 latency 趋势 |
| Mask / gather | 相同 observed symbol、发射量 | 有效 M、slot、间接地址、scale layout、K | 匹配对照及 scoreboard；不把单一 counter 当唯一因果证明 |
| Resource capacity | 编译资源、launch、正确性 | RF/SMEM/TMEM/stage/cluster | 先合法性、再 residency、再 timing；不按驻留数线性乘峰值 |
| PDL/Graph | 同 shape/weight/route/clock | PDL 开关、single/multi route、timeline | signature 变化单列；核对重叠 |
| End-to-end local | 同 boundary、真实 signature 与 histogram | Prefill/Decode 路由、E/M/K 分桶 | 独立 holdout，不用于逐 shape 校准 |

建议对称、可重复的 matched pair，必要时随机化测量顺序；每组记录样本数、中位数、分位数、MAD、合法性/正确性、计数器口径、实际 kernel、时钟与计时协议。极短 kernel 在一个 GPU timing envelope 内重复，明确摊销方式；debug 插桩验证 task 顺序，未插桩 kernel 单独测时。校准/验证按 shape group、histogram、模板、cache/graph 或设备分离，避免重复样本泄漏。

### 4.5 统一误差分析与验收

定义 $APE_i=100|\hat T_i/T_i-1|$，$SE_i=100(\hat T_i/T_i-1)$，$AE_i=|\hat T_i-T_i|$（µs）。P50/P90 APE 是误差分布，不是每条 case 的置信区间；signed error 区分系统性偏差。boundary、kernel 或精度不一致时不直接配对，unsupported/采集失败不写成零耗时。跨设备 absolute APE 与 paired latency ratio APE 分开，源目标误差可能同向抵消。

诊断从 boundary 与 EP-local assignment 开始；检查真实 symbol 与 auto catalog，先 observed replay 排除选核误差；再核对 geometry/issued、cache、DRAM/L2 traffic、placement、full/tail、ready/credit；最后使用 per-wave lane 与 matched probes 区分 aggregate rate、mask、ready、turn 和 stage overlap 假设，检查目标资源映射。不能用全局效率统一补偿。每条 recipe 分开评估建模深度、latency accuracy、覆盖、host 求解成本；更丰富的事件不自动保证更准。当前分组 release 目标 P50<15%、P90<30% 仅适用于明确的评分域，不能以门槛代替结果。后续 native 低精度应先用同模板 matched 对照核实 work/traffic/时序，再比较 held-out APE。

## 5. 跨设备预测、复现与演进

### 5.1 目标硬件映射

固定/生产 BF16 按 target capability、SM/placement、cache capacity 和带宽重新运行 native program；低精度 `waves.supply` 用目标 inventory 重新计算 slots、波尾、tensor per SM、cache pressure 和 bandwidth，部分服务（如 ready/drain）保持源模型的条件先验。源 profile 的 clock/peak/SM 比不是单一总体 latency 比例。合法性、精度及目标内存容量必须满足；B300 两种 SM 情景是明确配置，DV100/DV105 缺 MX 指令证据时拒绝，A800/H200/PRO6000 未交付同等级 MoE 路径。无目标实测时结果只是 scenario，不是置信区间。CModel 若非 timing model，其 host wall time 不作为芯片 latency。

| 分组 | 配对样本 | P50 APE | P90 APE |
|---|---:|---:|---:|
| bf16.moe B200 | 4 | 4.46% | 5.73% |
| bf16.moe B300 148 SM | 4 | 2.73% | 3.60% |
| bf16.moe B300 148 SM 耗时比 | 4 | 1.64% | 2.08% |
| bf16.moe B300 160 SM | 4 | 3.30% | 4.17% |
| bf16.moe B300 160 SM 耗时比 | 4 | 1.12% | 1.48% |
| moe.fp8 B200 | 1134 | 9.03% | 29.87% |
| moe.fp8 B300 148 SM | 1134 | 8.95% | 29.66% |
| moe.fp8 B300 148 SM 耗时比 | 1134 | 1.75% | 4.23% |
| moe.fp8 B300 160 SM | 1134 | 8.11% | 31.56% |
| moe.fp8 B300 160 SM 耗时比 | 1134 | 2.36% | 5.08% |
| moe.fp8_block B200 | 1377 | 5.78% | 12.80% |
| moe.fp8_block B300 148 SM | 1377 | 6.51% | 14.78% |
| moe.fp8_block B300 148 SM 耗时比 | 1377 | 2.15% | 5.40% |
| moe.fp8_block B300 160 SM | 1377 | 5.37% | 13.76% |
| moe.fp8_block B300 160 SM 耗时比 | 1377 | 1.98% | 5.57% |
| moe.nvfp4 B200 | 1296 | 17.20% | 104.67% |
| moe.nvfp4 B300 148 SM | 1296 | 16.71% | 115.50% |
| moe.nvfp4 B300 148 SM 耗时比 | 1296 | 2.08% | 6.89% |
| moe.nvfp4 B300 160 SM | 1296 | 14.77% | 100.66% |
| moe.nvfp4 B300 160 SM 耗时比 | 1296 | 2.90% | 5.80% |

以上为归档跨设备配对评估；耗时比 APE 与绝对耗时 APE 是不同量，尤其 NVFP4 B300 148 SM P90 115.50% vs 耗时比 P90 6.89%，比例准确并不能证明绝对时间可靠。BF16 只有四对，不能一般化。FP8 B300 160 SM P90 31.56% 也超分组目标。迁移评估应报告 shape、signature、真实设备和目标配置、precision、局部 boundary 与 paired latency ratio。

### 5.2 可执行入口

```bash
P=profiles/sm100/b200
python -m arch_sim.cli predict --problem configs/workloads/moe.json --profile "$P/common/fixed.json" --solver reference
python -m arch_sim.cli predict --problem configs/workloads/production_moe.json --profile "$P/common/production.json"
python -m arch_sim.cli predict --problem configs/workloads/moe_fp8.json --profile "$P/moe/fp8.json"
python -m arch_sim.cli predict --problem configs/workloads/moe_fp8_block.json --profile "$P/moe/fp8_block.json"
python -m arch_sim.cli predict --problem configs/workloads/moe_nvfp4.json --profile "$P/moe/nvfp4.json"
python -m arch_sim.cli predict --problem configs/workloads/moe_mxfp4_mxfp8.json --profile "$P/moe/mxfp4_mxfp8.json"
```

轻量 API 见 `arch_sim/latency.py` 和 `docs/moe.md`；支持域明确的 request 才能调用。例如从仓库读取完整 spec，避免固定/生产字段名不一致：

```python
import json
from pathlib import Path
from arch_sim import ArchSim
sim = ArchSim('b200')
spec = json.loads(Path('configs/workloads/moe_nvfp4.json').read_text())
latency_s = sim.latency(spec)
```

详细诊断改用 `arch_sim.predict`/CLI，注意输出 latency_us 与轻量接口 seconds。不要把没有返回 latency 的 unsupported 当零延迟。profile rebuild 用 `python -m harness.calibrate --out <directory>`，发布 hash 验证用 `python -m harness.release`；保留原始证据不覆盖发布 profile。

#### 5.2.1 基础三路径的仓库配置 CPU 复算

前一轮在同一解包源码根目录用 `ARCHSIM_DISABLE_NATIVE=1`、`--solver reference` 运行以下三个输入（本版另有 §3.7 单 tile 与 §3.16 三条低精度复算），成功得到预测。均不是 GPU 实测，且不同输入的 H/I、expert 分布及计时边界不相同，不能直接拿它们比较不同精度 speedup。

| 输入 | 路径 | latency (µs) | Logical / issued FLOPs (GFLOP) | 执行口径 |
|---|---|---:|---:|---|
| `configs/workloads/moe.json` | fixed BF16 | 34.158591 | 0.332513 / 4.152361 | 8 measured repeats 平均，makespan 273.268728 µs |
| `configs/workloads/production_moe.json` | observed production BF16 | 103.725860 | 1.207960 / 4.831838 | 1 invocation，压缩 K stream |
| `configs/workloads/moe_nvfp4.json` | inferred NVFP4 | 76.079253 | 57.982058 / 65.229816 | 1 route，185 个模型事件 |

固定 fixture 的 H=1920、I=704、hist=[6,11,16,8]，A=41、M tiles=4、padded rows=512。W13 有 88 output tiles、30 K steps；W2 有 120 tiles、11 steps；总 208 tiles，15,840 MMA。每 plan 的 geometry requested_bytes=37,635,840。实际执行窗口 read=226,507,776 B，DRAM fill=65,038,080 B，merge=3,306,240 B，hit=158,163,456 B，store sectors=6,895,872 B，writeback=0；前面 §3.5 的 read 守恒式正好成立。由于含执行的 warmup 且 13 个周期被 exact reuse，这些 traffic 不能除单次平均 latency 得实际单次带宽。

生产 BF16 的 routing=5.604812、W13=59.866039、W2=31.919012、combine=6.335997 µs；加和 103.725860 µs。DRAM fill=604,700,672 B、dirty writeback=376,320 B；不能将逻辑活跃 weight bytes 直接当 DRAM fill。NVFP4 的详细 geometry、wave、最终 graph 推导见 §3.14；`traffic.hbm_weights=54,951,644.21 B` 为模型推定量，并非整数真实 DRAM transaction counter。

#### 5.2.2 目标资源映射与预测结果的正确解释

`core/scaling.py::DeviceScaling.between` 实际计算 $r_G=G_t/G_s$、$r_P=P_{BF16,t}/P_{BF16,s}$、$r_{scalar}=C_{scalar,t}/C_{scalar,s}$、$r_H=BW_{H,t}/BW_{H,base}$、$r_C=C_{L2,t}/C_{L2,s}$。`clock=r_{scalar}/r_G` 是 per-SM scalar throughput 代理，不是已测目标 core frequency；`tensor_per_sm=r_P/r_G`。对 low precision，Tensor rate 从 profile `peak[rate_key]` 取对应目标精度，除以 $10^6G_t$，并非直接用 BF16 比例替代 FP4/FP8。L2 service 采用 SM 比例假设，HBM 使用独立带宽比例，注入压力 `equivalent_load=r_G*clock/r_H`。目标 capacity 单独用于 pressure 与 placement。ready、drain、gather 的默认倍率未自动按 scalar clock 缩放，保留源组合先验；因此 target scenario 不等于已实现目标 kernel。

`transfer` 保持 B200 合法签名并重新计算目标 slots、full/tail、workload/cache pressure 和各资源服务；不搜索任意目标优化 kernel。`scenario_us` 中 low/high 对应 factor=0.8/1.2 的服务假设，标签不是时延数值的排序，也不是统计置信区间。未流片芯片应区分：合法 ported template 的条件预测（当前路径）；目标候选优化（需合法 catalog）；实际自研实现（需编译 lowering、指令和 timing evidence）。功能 CModel 可验证 work/访问/依赖，但 host wall time 不代表目标芯片时延。

#### 5.2.3 如何使用结果及后续系统对接

先读取 `status`、`model_kind`、`release`、`boundary`、`selection`、`accounting_scope` 和 profile hash，再使用 latency、work、traffic。固定 BF16 适合研究实际 worker/访存；生产 BF16 要求指定观测签名；低精度支持已校验的 catalog 和 local/global histogram，适合生产范围的条件预测。超出支持域的缺失值不填零。LLMInferSim 目前可使用单算子 latency 或详细结果，但 isolated stage 不能自动转化为可与其它算子/通信任意交错的 ResourceDemand。未来系统级统一资源求解需要扩展可共享的 physical plan 和 endpoint domain，而非在 MoE 再复制全局引擎。


### 5.3 跨资源设计空间预测：固定模板干预与合法模板重建

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 390" role="img" aria-label="目标资源映射：源证据、目标合法模板、重求解及验证" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>目标资源映射：源证据、目标合法模板、重求解及验证</title><defs><marker id="moe-27-moefull_transferflow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="388" rx="11" fill="none" stroke="currentColor" stroke-opacity=".19"/>
<text x="22" y="27" font-size="18" text-anchor="start" font-weight="650" fill="currentColor">目标资源映射：源证据、目标合法模板、重求解及验证</text>
<rect x="20" y="50" width="445" height="59" rx="6" stroke="#3276b5" stroke-width="1.15" fill="#3276b5" fill-opacity="0.12"/>
<text x="242.5" y="75.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Source profile</text>
<text x="242.5" y="91.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">scope / clock / service / evidence</text>
<rect x="495" y="50" width="445" height="59" rx="6" stroke="#b77a2a" stroke-width="1.15" fill="#b77a2a" fill-opacity="0.12"/>
<text x="717.5" y="75.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Target device</text>
<text x="717.5" y="91.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">SM / precision peak / L2 / HBM / capability</text>
<path d="M242 109V129H480V147" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-27-moefull_transferflow)"/>
<path d="M718 109V129H480V147" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-27-moefull_transferflow)"/>
<rect x="20" y="148" width="920" height="58" rx="6" stroke="#8058ac" stroke-width="1.15" fill="#8058ac" fill-opacity="0.12"/>
<text x="480.0" y="173.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Legality + DeviceScaling</text>
<text x="480.0" y="189.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">验证同机制；重新 placement、cache / pressure、full/tail 与服务</text>
<path d="M480 206L480 225" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-27-moefull_transferflow)"/>
<rect x="20" y="226" width="920" height="56" rx="6" stroke="#168476" stroke-width="1.15" fill="#168476" fill-opacity="0.12"/>
<text x="480.0" y="250.0" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Target solve</text>
<text x="480.0" y="266.0" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">Native Windows 或 low wave / ring / stage DAG</text>
<path d="M480 282L480 301" stroke="currentColor" stroke-opacity=".65" stroke-width="1.4" fill="none" marker-end="url(#moe-27-moefull_transferflow)"/>
<rect x="20" y="302" width="920" height="53" rx="6" stroke="#64748b" stroke-width="1.15" fill="#64748b" fill-opacity="0.12"/>
<text x="480.0" y="324.5" font-size="15" text-anchor="middle" font-weight="650" fill="currentColor">Conditional result → blind validation</text>
<text x="480.0" y="340.5" font-size="12" text-anchor="middle" font-weight="400" fill="currentColor">ported · source assumptions · absolute latency &amp; paired ratio</text>
<text x="480" y="377" font-size="11" text-anchor="middle" font-weight="400" fill="currentColor">没有目标 kernel 或参数证据时，标记 conditional/unsupported；不直接迁移源时延</text></svg>
<figcaption>图 27　目标资源映射：源证据、目标合法模板、重求解及验证</figcaption>
</figure>

跨芯片预测的根本不是 $T_t=T_s(P_s/P_t)$，而是将源端可辨识的服务证据映射到目标资源，再重算物理任务。若同机制下每资源 r 可独立归一化，概念上 $q_r=P_{r,s}/(n_{r,s}f_{r,s})$，$P_{r,t}=q_r n_{r,t} f_{r,t}\gamma_r$；$\gamma_r$ 是目标每周期能力 ratio，需目标规格或测量。这个公式解释通用研究目标；实际实现使用 `DeviceScaling` 的明确规则（§5.2.2），未为所有服务构建独立 per-cycle 映射。

| 资源 | 当前重算方式 | 额外证据要求 |
|---|---|---|
| SM / cluster | fixed 重新 placement；low 重算 slots/full/tail | 合法 cluster topology、真实目标 occupancy |
| Tensor | 目标 precision peak / SM 及 fixed per-SM scaling | 相同指令、operand supply、累加/同步机制 |
| HBM | 独立 HBM ratio 与 load proxy | 通道、读写竞争、访问模式 |
| L2 | capacity 重算 cache/pressure；low rate 依 SM ratio | 分区与服务率比例为条件假设，需目标验证 |
| TMEM/SMEM/RF | fixed footprint 检查；low 使用已记录模板 | 目标 allocation granularity、真实占用、ISA |
| Ready/turn/mask/PDL | 多数保留源复合服务及 scenario/boost | 强迁移风险，优先短 K、masked gather、epilogue 与图交接 |
| Route | 源 catalog 固定/邻域推断 | 不代表目标库最优/实际 dispatch |

人工示例：148 SM 的源设备运行 216 个单 CTA cluster tasks，两个 wave 148+68；目标 80 SM 为 80+80+56。若双 CTA cluster，slots 从 74 变 40，96 个 tasks 从 74+22 变为 40+40+16。即使目标每 SM 算力翻倍，也不能只将源时间除 2：尾部比例、active load、ready 摊销、cache pressure 都可能改变。low 由 `waves.projection` 重算各 wave，fixed 由 task 退役和 FIFO 重新求解。此处不是任何目标芯片实测。

建议比较同 workload 的 $T(H_s,K_s)$、$T(H_t,K_s)$、$T(H_t,K_t)$：分别是源实现、合法同模板移植、目标新模板。第一对隔离固定模板资源差异，第二对反映目标 kernel 与资源交互，不宜无条件可加。若源模板在目标不合法，第二项应为 unsupported；不能换模板后仍称固定模板对比。当前 MoE 主要提供同模板条件映射，任意目标自动选核/生成新 kernel 仍不是已交付能力。

#### 5.3.1 目标微基准优先级与敏感性

固定合法模板设资源能力 x，局部弹性 $E_x=-\ln[T(x(1+\delta))/T(x)]/\ln(1+\delta)$；越大表示在当前模型和干预附近越敏感。容量、SM count、stage/tile 等离散变量直接扫合法配置。low `supply` 的 20% boost 改变相应服务 multiplier，只是模型条件敏感性，不是 profiler 直接测得的瓶颈。mask/ready 比 Tensor 干预敏感时优先安排 matched gather/first-ready probes；改变 L2 后 pressure 从 1 降为 0.5，需要核对真实 working set/weight banks/cache behavior。真机出现后冻结 source profile、目标 inventory、recipe、预测输出：先 zero-target blind，再少量原语校准（few-shot），用独立第二批目标样本评分。**预硅预测应输出明确假设下的条件值与设计敏感性，而不是声称目标芯片实测精度。**

### 5.4 下一阶段（尚未实现）

当前最重要的工作不是再次拆成三个独立工程，而是在统一 ArchSim 中逐步提高真实物理建模深度：固定 grouped 先完善共享资源可辨识性与 worker/placement；生产 BF16 扩充真实观测签名和 EP-local 边界；低精度优先解决 MX auto 的分派误差与 NVFP4 跨设备绝对耗时，逐步由 wave pressure 迁到实际 expert task、地址/pending cache 与 credit 竞争。严格保留 baseline 并对比相同计时边界；性能结果和仿真深度两条轴独立。若未来需要任意计算/通信共享 TC/L2/HBM/NIC，则应在公共 runtime 与系统级 rank program 上扩展，不在 MoE 子系统再复制一套全局求解器。

### 5.5 公开参考及维护原则

保留原研究文档中已列出的参考链接： [Roofline](https://escholarship.org/uc/item/5tz795vq)、[Habitat](https://www.usenix.org/conference/atc21/presentation/yu)、[NeuSight](https://arxiv.org/abs/2407.13853)、[CUTLASS Grouped Kernel Schedulers](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/grouped_scheduler.html)、[DeepGEMM Grouped GEMM](https://github.com/deepseek-ai/DeepGEMM/blob/main/README.md)、[Scaling factor format](https://github.com/deepseek-ai/DeepGEMM/blob/main/docs/scaling-factor-format.md)、[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)。完整相关研究与公开专利对照见 §1.1–1.3；这些链接用于技术背景，不是全面的论文或专利查新；不将 tile / microbenchmark / persistent 调度本身视为创新。

**源码核对索引：** `operators/moe/{__init__,routing,auxiliary}.py`、`operators/moe/recipes/sm100/{fixed,signature,precision,waves,runtime}.py`、`operators/common/recipes/sm100/{matmul,program,production,workers}.py`、`core/{quantization,physical,scaling,plan}.py`、`engine/windows.py`、`memory/panels.py`、`isolated.py`、`transfer/`、`docs/moe.md`、`reports/{accuracy,transfer,parameters}.md`。
