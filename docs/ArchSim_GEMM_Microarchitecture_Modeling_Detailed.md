# ArchSim GEMM — 微架构性能建模原理、仿真实现与跨芯片预测

> **Microbenchmark-Driven, Precision-Aware, Tile-Level GEMM Microarchitecture Modeling**

<div class="meta-strip"><span>详细讲解版 · 2026-12-17</span><span>arch-sim 0.1.0</span><span>单 GPU / 单 rank</span></div>

**文档定位。** 本文取代上传的 `GEMM_Sim_Modeling_V5(1).md` 作为当前实现说明；源码以此次 `ArchSim.rar` 解包后的 `ArchSim/` 为唯一事实基线，所有文件路径均相对该根目录；算子部分为便于阅读，`operators/`、`core/`、`engine/` 等短路径省略前缀 `arch_sim/`。归档 SHA-256：`937671fbf43a5a796ea39203e26cf1605bcf4188ba778768db32120a7d3f8467`。旧独立工程的设计、公式及数据仅用于解释历史演进，不当作当前接口或实测。文中“归档实测”指仓库 `data/raw` 和 `reports` 留存的结果；本次未重新采集 GPU 数据。标为研究方向的内容不是实现承诺。

**源码快照既有核对与验证（2026-12-17）。** 对解包源码进行 CPU 回归，`python -m harness.release` 校验通过（560 个文件）。在 Python 3.13.5 / NumPy 2.3.5 下执行 `ARCHSIM_DISABLE_NATIVE=1 python -m pytest -q`，214 passed、1 failed。失败项 `tests/release/test_release.py::test_offline_rebuild`：离线重建 31 个 profile/config 文件成功，但 `gemm/fp8.json` 和 `gemm/fp8_block.json` 的 core 拟合系数及相应 profile_id 与发布版存在微小数值差异；最大绝对系数差分别约为 1.01×10⁻¹⁵、7.82×10⁻¹⁴。尚未确认数值差异根因，不视为严格逐值重建通过，也未篡改原发布文件。此前源码对齐工作中的 CLI 与轻量 API 进行了 CPU 冒烟验证。本完整版另外从同一源码快照运行了 五条主预测路径及单 tile 全 trace，并补充四个小矩阵对齐/路由用例，共 10 个 Reference 调用；正文中的新数值明确标为 CPU 模型结果。未构建或独立复验 C++ native backend，也未重新采集 GPU 参数或完整刷新归档误差报告。

**当前结论。** GEMM 不再是独立 `gemm_sim` package；在 ArchSim 中，固定 BF16 采用共享 `MatmulTileProgram` 与 resident window，生产 BF16 改为已知 NVJet 2-CTA kernel 的物理 replay；低精度采用统一 stage graph，Attention 中的投影服务直接复用 GEMM 配方。原 V5 的 dual-clock $\rho$ ring、预计算多容量 LRU、BF16 全 catalog 最小候选搜索均**不是当前在线实现**。保留原 V5 的数学讲解风格，重新从实际几何、访存、资源与求解链推导公式。

**阅读导引。** 本文采用统一的五章体系：第 1 章研究与技术定位；第 2 章总体架构、语义、物理几何、资源与执行契约；第 3 章完整模型推导；第 4 章源码、Microbenchmark、参数辨识与验证；第 5 章跨芯片映射、复现与研究方向。第 3 章由 fixed BF16 的 panel、FIFO、K-step ring 与生产 NVJet 2-CTA 逐步推进，接着推导 FP8、Block FP8、NVFP4 的独立阶段、服务参数及完整复算。 每个核心子模型优先回答为什么建模、输入是什么、参数怎样得到、公式如何推导、执行依赖怎样求解，以及假设在哪些条件下成立。数值例明确区分人工教学值、冻结 profile CPU 模型输出与归档 GPU 实测；三者不可混用。

## 1. 相关研究、技术定位与创新空间

本章将 GEMM 微架构预测放到已有 GPU 性能研究体系中理解。沿用 V5 的研究线索，另在 2026-12-17 核对了 NeuSight、TileSight、GPU-Tile-Sim、ForeSight、Jarmusch 等论文的公开摘要及三项相关专利公开文本入口；其余文献沿用既有引用，未逐篇复现或完成全面查新。公开研究仅作技术对照，不是本工程参数或性能证据。

### 1.1 公开论文：我们在什么技术谱系中

从基础性能上界、指令微基准，到 tile 级执行和跨设备迁移，已有研究较丰富。下表只概括公开资料明确支持的机制；不直接比较不同测试口径下的误差，也不假设已经复现这些论文。

| 研究（公开时间） | 核心方法 | 与本工程的关系 |
|---|---|---|
| Williams 等，[Roofline](https://escholarship.org/uc/item/5tz795vq)，2009 | 算术强度与峰值计算/带宽上界 | 是最基础的下界模型；不能单独表达 tile 流水、尾部、同步和缓存 |
| [Habitat](https://www.usenix.org/conference/atc21/presentation/yu)，2021 | 利用源 GPU 测量，结合 wave scaling 与学习模型预测其他 GPU | 跨设备迁移与并行度缩放已有先例；我们的迁移单位进一步细化到路径、服务参数和实验协议 |
| [Dissecting Tensor Cores via Microbenchmarks](https://doi.org/10.1109/TPDS.2022.3217824)，2023（期刊） | 测量 MMA 延迟、吞吐、数值行为及相关指令 | 提供指令参数辨识思路；独立测量 Tensor Core 不是新概念 |
| [NeuSight](https://arxiv.org/abs/2407.13853)，2024 | tile 粒度、带物理约束的性能预测，在未见 GPU 上泛化 | tile 分解和跨设备预测已公开；不应以 tile 本身主张创新 |
| [Microbenchmarking NVIDIA's Blackwell Architecture](https://arxiv.org/abs/2512.02189)，2025 | 以微基准考察 Blackwell 计算与存储结构 | 支持区分低精度指令、片上存储与异步执行路径；具体机制仍需以实际指令和实验为准 |
| [Microbenchmark-Driven Analytical Performance Modeling Across Modern GPU Architectures](https://arxiv.org/abs/2605.04178)，2026 | 现代 GPU 的 TMA、TMEM、Tensor Core 和内存行为测量及解析建模 | 与本工程非常接近，说明 microbenchmark 驱动的现代 GPU 性能建模已有先例 |
| [GPU-Tile-Sim](https://arxiv.org/abs/2607.11262)，2026 | warp-level tile graph、依赖/同步关系与性能仿真 | 与当前统一工程的 Physical IR 接近；当前固定 ring 求解并不是完整的同类图仿真 |
| [TileSight](https://arxiv.org/abs/2607.22432)，2026；[机构页面](https://www.microsoft.com/en-us/research/publication/tilesight-a-first-principles-tile-centric-analytical-gpu-performance-model-from-cores-to-clusters/) | tile 资源向量、依赖调度、缓存复用、计算/存储/通信建模 | 整体概念重合度很高；后续需在参数辨识、精度路径和跨芯片资源失配实验上寻找实质差异 |
| [ForeSight](https://arxiv.org/abs/2611.13762)，2026 | 源 GPU 的固定时延与目标 GPU 的排队时延分离 | 跨配置预测、重新计算等待也有先例；本工程不能把这一思想直接主张为原创 |

辅助实现参考：[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)、[CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)、[CUTLASS Blackwell functionality](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)、[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)、[cuBLASLt](https://docs.nvidia.com/cuda/cublas/)。这些资料用来确认合法执行机制，而非用作本工程数值参数。部分近期论文的原 V5 复核限于公开摘要与工程说明，仍需要逐篇全文对照和复现实验。

### 1.2 公开专利：重点对照范围

| 公开文本 | 已公开技术范围（概述） | 需要重点对照的本方案内容 |
|---|---|---|
| [CN121349818A，一种面向 GEMM 负载的 GPU 建模方法](https://patents.google.com/patent/CN121349818A/zh)，2026 年公开 | 多级缓存、指令感知计算强度、性能与利用率建模 | 分层流量、计算/存储服务建模；需比较具体缓存估计、执行依赖和参数来源 |
| [CN120448238B，AI 芯片中的算子性能评估方法、装置、设备及介质](https://patents.google.com/patent/CN120448238B/zh)，2025 年授权文本 | 分块策略、分层带宽测量、计算核性能及流水重叠 | 高相关；分块、microbench、重叠、选核等宽泛概念不宜作为新颖性主张 |
| [US20240061972A1，Method and apparatus with performance modeling](https://patents.google.com/patent/US20240061972A1/en)，2024 年公开 | 根据源硬件 profiling 及操作类别等信息推断目标硬件性能 | 参数迁移、源/目标设备分离；需要对照迁移适用条件、重建执行路径和少量目标测试算法 |

这是**初步公开资料对照**，不是完整的专利查新、权利要求比对或 FTO 法律意见。A/A1 为公开申请文本标记，B 为授权文本标记；不据此断言当前权利有效性、保护地域或实施自由。申请前应扩充检索式、同族及引证，按最终实现逐项制作 claim chart。

### 1.2.1 技术定位与潜在研究贡献

GEMM 看似只有三个维度，实际执行状态却由 tile 的几何、硬件可用的工作组、不同层次的数据访问、缓冲深度和 accumulator 生命周期共同确定。两个矩阵乘即使同为 $2MNK$ FLOPs，也可能一个依赖持续流式读权重，一个由于 M 维不足而大部分 Tensor Core 原子被 padding 消耗；某个 kernel 的 CTA 很多也不代表其 cache 复用和端口服务相同。因此 ArchSim 的建模输入不是 shape 加一张效率表，而是三部分：数学问题 $W$、真实执行 recipe $R$ 与硬件/profile $H$。

$$G=\mathrm{Lower}(W,R,H),\qquad \widehat T=\mathrm{Execute}(G,H,\theta_H,S_0).$$

其中 $S_0$ 是明确的 cold/hot/Graph 权重轮换协议初态，$\theta_H$ 是具有单位和来源的原语及组合服务。`Lower` 决定要做什么、访问哪些对象、怎样获得资源；`Execute` 决定等待与重叠。在固定 BF16 中，这个分解比较接近真实资源窗口；在低精度生产路径中，`G` 包含按探针识别的组合服务，不能宣称所有内部依赖已被恢复。

| 对照体系 | 主要可解释性 | 与 ArchSim 的差异及验证任务 |
|---|---|---|
| Roofline | 工作量和理想供给上界 | 用相同 FLOPs 不同 M/N raster、冷/热、阶段深度的配对测试，检验何时超过资源下界以及为什么 |
| Accel-Sim（ISCA 2020，[入口](https://engineering.purdue.edu/tgrogers/publication/khairy-isca-2020/)） | 指令/trace 级细粒度 GPU 仿真 | ArchSim 牺牲指令级细节以换取 CPU 快速预测；在共同支持的 kernel 上比较误差、速度和参数预算，不声称周期精确 |
| NeuSight、Habitat | tile 或 wave 级预测、未见设备泛化 | 重点比较物理 panel 流量、真实依赖与模板合法性，不能把换卡本身主张为创新 |
| TileSight、GPU-Tile-Sim | tile 资源向量或 warp-level tile graph，依赖与缓存/带宽 | 与本项目高度相关，需以相同硬件及 tile/编译证据对照；单纯采用物理 IR、事件或 reuse distance 不是新颖性 |
| ForeSight | 测量固定等待、重算资源压力相关等待 | 固定模板 ready floor 与全卡 FIFO 分离有相近研究动机，但 ArchSim 目前并非 UnitSight 式计数器恢复工具 |
| 现代 GPU 微基准解析模型 | TMA、TMEM、Tensor Core、occupancy 的可测建模 | 验证统一 Dense/Grouped GEMM/Attention 投影的参数是否能在同机制模板间复用，而非重新拟合各算子 |

**研究主线 A：物理执行与资源窗口耦合。** 将真实 tile、A/B panel 物理身份、slot 生命周期、MMA 与 epilogue 依赖纳入一个执行过程。重点不是更多事件，而是验证资源干预时模型能同时预测 traffic、暴露等待、tail 和 latency。当前固定 GEMM 与 MoE 共享 `MatmulTileProgram` 提供了可检验的工程基础；生产 NVJet 和低精度路径仍存在压缩服务边界。

**研究主线 B：可辨识的微基准服务。** 相同 A/B 数据、相同 instruction geometry，改变 stage、K steps、并发和缓存协议；用 copy-only、MMA-only、joint、store/readout 等配对探针，区分固定 ready、稳态 service 与实际排队。若参数只在完整 kernel 上一起可见，就发布复合服务而非虚假的独立 MMA/TMA latency。与只用预量化整体时间拟合的基线比较预测误差、参数稳定性和跨模板迁移能力。

**研究主线 C：资源失配下的跨芯片重求解。** 保持相同数学/数值工作，改变 SM、内存带宽、cache 容量、局部执行服务，检查工作组、cache、pipeline、瓶颈转换。对可以映射的 $R_s$，分别比较 $T(H_s,R_s)$ 与 $T(H_t,R_s)$；目标有合法新模板 $R_t$ 时再评估 $T(H_t,R_t)$。没有目标编译与探针支持的候选不得包装为已测 kernel。现有 B300/DV 情景是此主线的条件实现，非泛化精度的证明。

| 假设 | 最小可证伪实验 | 不能作为成功证明的情形 |
|---|---|---|
| A：实际 panel 与排队比聚合字节更有解释力 | 同一 logical/issued FLOPs，改变 cache 容量、raster 或合法 producer 顺序，比较 DRAM/L2、timeline、makespan | 只有总时间更准而 traffic 反而偏离 |
| B：matched probes 提升参数复用性 | 固定预算，比较独立/联合探针与整次拟合；留出 K、M、stage 及独立 kernel | 通过增大训练参数数目压低训练误差 |
| C：重求解优于峰值比例 | 冻结源参数，目标仅输入规格；分别比较绝对 latency 与配对 speedup，后续少样本另行评估 | 两设备相同偏差抵消后 ratio 很准，却声称绝对时间可信 |

这些是待验证研究假设；发表论文或申请专利需以正式权利要求对照及同口径实验为依据，不能由软件模块数量、模型名称或已知技术组合直接得出原创性。

### 1.3 路径分类与实际输入范围

| 路径 | recipe / profile | 模型粒度与计时边界 |
|---|---|---|
| Fixed BF16 | `gemm.sm100.fixed_bf16` / `common/fixed.json` | 128×64×64、2/3 stages、1 CTA/SM、TN，直接 tile，kernel |
| Production BF16 | `gemm.sm100.nvjet_bf16` / `common/production.json` | 特定 NVJet 2-CTA 6-stage leaf，六权重 Graph，按真实/记录/有限推断路由 |
| Dynamic FP8 | `gemm.sm100.library.fp8` / `gemm/fp8.json` | BF16 输入动态 per-token quant + E4M3 core + pad/copy |
| Block FP8 | `gemm.sm100.library.fp8_block` / `gemm/fp8_block.json` | group 128、scale pack/量化、DeepGEMM/CUTLASS/Triton 受限路由 |
| NVFP4 | `gemm.sm100.library.nvfp4` / `gemm/nvfp4.json` | packed FP4，scale layout，量化 + pad + GEMM + copy |
| 模块投影 / grouped head BMM | `gemm/recipes/sm100/{projection,grouped,tiling}.py` | 供 Attention family/worker 使用的 projection service，非独立任意 GEMM boundary |

固定路径不支持 split-K/persistent/group>1；生产 BF16 不再枚举所有库候选，也不声称支持所有 cuBLASLt 分派。通用 standalone dtype 不包括 MXFP8/MXFP4 或 W4A16；family 内 projection 的 MX 是另一计时契约，不等于公共 GEMM API 支持。`reference` 与 `exact_fast` 只要求在相同建模抽象下等价。跨芯片 B200 源与 B300/DV 场景分离，A800/H200/PRO6000 尚未校准。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" role="img" aria-label="图　GEMM 在 ArchSim 中的执行分派" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　GEMM 在 ArchSim 中的执行分派</title><defs><marker id="gemm-1-ggarcha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　GEMM 在 ArchSim 中的执行分派</text>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-1-ggarcha)"/>
<path d="M480.0 209 V223.0 H170.7 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-1-ggarcha)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-1-ggarcha)"/>
<path d="M480.0 209 V223.0 H789.3 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-1-ggarcha)"/>
<path d="M170.7 303 V317.0 H248.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-1-ggarcha)"/>
<path d="M480.0 303 V317.0 H248.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-1-ggarcha)"/>
<path d="M789.3 303 V317.0 H712.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-1-ggarcha)"/>
<path d="M248.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-1-ggarcha)"/>
<path d="M712.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-1-ggarcha)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">TN problem</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">M / N / K / dtype / boundary</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">registry + SM100 recipe catalog</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">校验形状、profile、capability、route</text>
<rect x="24.0" y="237" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">固定 BF16</text>
<text x="170.7" y="281" text-anchor="middle" font-size="11" fill="currentColor">gemm.raster → MatmulTileProgram</text>
<rect x="333.3" y="237" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">NVJet BF16</text>
<text x="480.0" y="281" text-anchor="middle" font-size="11" fill="currentColor">production.gemm → ProductionMatrix</text>
<rect x="642.7" y="237" width="293.3" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="789.3" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">低精度 Linear</text>
<text x="789.3" y="281" text-anchor="middle" font-size="11" fill="currentColor">native.low → stage lanes</text>
<rect x="24.0" y="331" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="248.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">共享 Windows / Placement / PanelStore</text>
<text x="248.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">物理 task / FIFO / K pipeline</text>
<rect x="488.0" y="331" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="712.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">isolated stage barriers</text>
<text x="712.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">量化、GEMM、padding、copy</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Result / latency API</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">work、traffic、coverage、latency</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">不是五条旧 V5 solver 原封不动并入</text></svg>
<figcaption>图 1　GEMM 在 ArchSim 中的执行分派。不是五条旧 V5 solver 原封不动并入</figcaption>
</figure>

## 2. 总体建模方案：从 GEMM 到硬件执行

### 2.1 总体建模架构：统一工程而非统一成一个时延公式

ArchSim 是单设备微架构性能模拟器。固定 GEMM、生产 NVJet、低精度 Linear 和模块内 projection 并不共享完全相同的时间递推；共同的是语义、精度、执行计划、设备资源契约、证据与结果。设计必须让同一数学 GEMM 能选择真实 recipe，而不是强行把所有 kernel 转成同一个固定 tile。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 600" role="img" aria-label="GEMM 在 ArchSim 中的总体建模架构" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>GEMM 在 ArchSim 中的总体建模架构</title><defs><marker id="gemm-2-fig1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="598" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">GEMM 在 ArchSim 中的总体建模架构</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L0 · Semantic workload</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">形状、数值语义、状态、计时边界</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L1 · Recipe &amp; physical geometry</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">真实模板 / route；逻辑工作量与实发工作量分离</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L2 · ExecutionPlan / WorkAmount</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">native provider 或组合 stage；tensor identity 与依赖</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L3 · Device / primitive profile</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">SM、容量、Tensor、Copy、L2/HBM；证据与单位</text><rect x="24.0" y="381" width="293.3333333333333" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="170.66666666666666" y="404" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Fixed BF16</text><text x="170.66666666666666" y="424" fill="currentColor" text-anchor="middle" font-size="11">MatmulTileProgram / Windows</text><rect x="333.3333333333333" y="381" width="293.3333333333333" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Production BF16</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="11">NVJet cooperative / bounded ring</text><rect x="642.6666666666666" y="381" width="293.3333333333333" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="789.3333333333333" y="404" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Low precision</text><text x="789.3333333333333" y="424" fill="currentColor" text-anchor="middle" font-size="11">Isolated Stage DAG</text><rect x="24.0" y="464" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="487" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L5 · PredictionResult</text><text x="480.0" y="507" fill="currentColor" text-anchor="middle" font-size="12">latency、trace、traffic、state、coverage、profile hash</text><path d="M480.0 107 V119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-2-fig1a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-2-fig1a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-2-fig1a)"/><path d="M480.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 368 H170.66666666666666 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-2-fig1a)"/><path d="M480 368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-2-fig1a)"/><path d="M480 368 H789.3333333333333 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-2-fig1a)"/><path d="M170.66666666666666 439 V451 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480.0 439 V451 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M789.3333333333333 439 V451 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 451 H480.0 V464" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-2-fig1a)"/><text x="480" y="584" font-size="11.8" text-anchor="middle" fill="currentColor">L4 的不同求解粒度不能互换；所有路径使用共同的预测契约。</text></svg>
<figcaption>图 2　GEMM 在 ArchSim 中的总体建模架构</figcaption>
</figure>

| 层级 | 输入 → 输出 | 当前具体职责 |
|---|---|---|
| L0 数学与计时边界 | M/N/K、TN、precision、cache、boundary → ProblemSpec | 逻辑 FLOPs、输入/输出含义；不预设整卡利用率 |
| L1 模板与物理几何 | shape、leaf、目标能力 → tile/cluster、K steps、scale、有效载荷 | fixed 明确几何；production 观察/记录/受限推断；low precision 按受限分派 |
| L2 物理 IR | geometry、recipe → ExecutionPlan、TaskProviderSpec、TensorDesc、WorkAmount | 统一地址/规模/单位、物理计数；native provider 为 lazy window；opaque stage 在执行时生成独立 DAG |
| L3 设备与原语 | inventory、footprint、primitive profile → placement、local phases、global FIFO/cache | 作用域、容量、服务、证据；不同模型粒度不能假装相同物理竞争 |
| L4 求解 | provider / stage graph、profile → finish/traffic | Native Windows 以事件推进；isolated 以已计算的 stage service 执行；exact_fast 只压缩支持路径 |
| L5 结果与验证 | 运行记录 → latency/trace/work/traffic/evidence | 对同边界的 GPU 数据评分；返回 unsupported/missing_evidence 等诊断，不编造零耗时 |

### 2.2 两条链路：离线参数生产与在线求解

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="GEMM：离线证据与在线求解的联系" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>GEMM：离线证据与在线求解的联系</title><defs><marker id="gemm-3-fig2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">GEMM：离线证据与在线求解的联系</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Microbenchmark / counters</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">同模板、时钟、缓存与计时协议</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">ProblemSpec</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">合法 shape、precision、state、boundary</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">校准 / imported evidence</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">服务曲线、组合服务、容量、参数适用域</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Recipe lowering</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">tile、task、访问、执行依赖</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Profile + ExecutionPlan</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">由匹配的 device/profile 与实际计划构成输入</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Reference / exact_fast</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">同一抽象，按已证实的求解方式推进</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">预测、盲验与误差诊断</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">先校验 geometry / traffic，再校验 latency</text><path d="M248.0 107 V119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-3-fig2a)"/><path d="M712.0 107 V119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-3-fig2a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-3-fig2a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-3-fig2a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-3-fig2a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">冻结验证集不参与参数拟合；不把未测资源自动标为 measured。</text></svg>
<figcaption>图 3　GEMM：离线证据与在线求解的联系</figcaption>
</figure>

离线采集不等于在线仿真。离线通过 CUDA kernel、实际库探针、编译资源信息、counter 等得到 `common/fixed.json`、`common/production.json`、`gemm/{fp8,fp8_block,nvfp4}.json` 与 `services.json`。例如 fixed 的 Tensor 步时、readout、copy ready 与两/三槽 refill 必须绑定同一模板；生产 NVJet 要用其双 CTA packet、writeout 与 Graph 协议，低精度 quant 与预量化 core 分开辨识。高层 validation 的完整 linear 作为独立检查，不能反推每个待测 shape 的效率。

在线调用大体经过 `arch_sim.api.predict` → `registry.lower` → recipe lower → `execute` → 对应运行时。`ExecutionPlan` 带 `recipe_id`、`boundary`、`provider`、`tensors`、`accounting`、`precision`、`initial_state`、`required_capabilities`、`primitive_requirements`、`evidence`、schema 与 hash。固定 GEMM 的 plan 主要以 provider 保存任务几何；不需要提前构造几百万个 K-step。已排好 stage 的 low precision 先根据目标 profile 计算 stage/lane，然后编译为 `isolated.reference` 的独立 domain。这种统一接口允许公共验证与结果消费，但不意味着 low precision 能和另一算子自由共享同一 Tensor/HBM 资源。

### 2.3 实际源码组织与共享矩阵乘机制

| 目录（相对 `arch_sim/`） | 当前内容 | 建模角色 |
|---|---|---|
| `operators/gemm/recipes/sm100/` | `fixed`, `dispatch`, `runtime`, `low`, `activation`, `projection`, `grouped`, `tiling` | GEMM 专属语义、几何、精度、模板及 stage |
| `operators/common/recipes/sm100/` | `program`, `workers`, `production`, `matmul`, `tiles` | Dense/Grouped task provider，固定及生产矩阵乘共享实现 |
| `core/plan.py`, `core/quantization.py`, `core/scaling.py` | `ProblemSpec`, `ExecutionPlan`, `TensorDesc`, `WorkAmount`, `ComputePrecision`, `ResourceDemand`, `AccessDemand`, `CapacityDemand` | 公共数据契约与跨设备参数语义 |
| `engine/windows.py`, `memory/panels.py` | `Port`, `Windows`, `PanelStore` | native window、访存队列、panel cache、事件 trace |
| `engine/reference.py`, `isolated.py`, `fast/` | explicit resource engine，stage graph，快速执行 | 显式 DAG 与 scoped native/isolated solver |
| `hardware/`, `transfer/`, `resources/` | footprint、资源、服务、profile、目标映射 | 设备配置、合法性、rate 与条件预测 |
| `microbench/`, `harness/`, `data/`, `profiles/`, `reports/`（仓库根） | 采集、校准、验证、发布 | 冻结证据和复现入口 |

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="同一 MatmulTileProgram，Dense 与 Grouped 的差异留在 provider" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>同一 MatmulTileProgram，Dense 与 Grouped 的差异留在 provider</title><defs><marker id="gemm-4-fig3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">同一 MatmulTileProgram，Dense 与 Grouped 的差异留在 provider</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">GEMM raster</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">(m_tile,n_tile) / 单权重</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">MoE grouped</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">(expert,m_tile,n_tile) / weight alias</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">共享 TileProgram</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">有效 panel、K-step、slot、MMA、commit、readout</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Windows / Port</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">worker placement、时间推进、L2/HBM FIFO、cache</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">共同统计语义</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">logical / issued / requested / filled / writeback</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-4-fig3a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-4-fig3a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-4-fig3a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">共享模板不等于所有生产 GEMM/MoE 都已使用同一底层指令模型。</text></svg>
<figcaption>图 4　同一 MatmulTileProgram，Dense 与 Grouped 的差异留在 provider</figcaption>
</figure>

### 2.4 从逻辑矩阵到物理 task

TN 语义 $D=AB^T$，$A\in\mathbb R^{M\times K}, B\in\mathbb R^{N\times K}$，逻辑 FLOPs=$2MNK$。固定模板每 tile 为 $(128,64,64)$，指令 K=16；$Q_M=\lceil M/128\rceil,Q_N=\lceil N/64\rceil,Q=Q_MQ_N,S=\lceil K/64\rceil$。

$$F_{issued}=2Q S\,128\cdot64\cdot64,\quad N_{mma}=4QS.$$

`gemm/recipes/sm100/fixed.py::geometry` 生成 `gemm.raster` provider、grid、K-step、cache、resident_limit=1、`order=m_then_n`，账本中 `waves=ceil(Q/SM)` 是几何说明，并非强制每 wave 结束才开始下一 wave。`common/recipes/sm100/program.py` 构造每个 tile 的 valid rows/cols；native window 遇到空 SM 可继续 admission。尾 tile 有效 FLOPs 下降，实际 MMA 原子仍满 tile 发出。

**例：** `configs/workloads/gemm.json`，M=16,N=4096,K=4096, stages=3。$Q_M=1,Q_N=64,Q=64,S=64$，逻辑 0.536871 GFLOP，实发 4.294967 GFLOP，几何比 12.5%，MMA 16384 条；A 请求 $2MKQ_N=8$ MiB，B 请求 $2NKQ_M=32$ MiB。此为 geometry 逻辑请求账本，不代表相同 HBM fill。64 个 tile 只占 B200 148 SM 的一部分；不能用整卡峰值/逻辑 FLOP 直接估算。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-label="图　单输出 tile 的 K 方向物理工作" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　单输出 tile 的 K 方向物理工作</title><defs><marker id="gemm-5-ggtilea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　单输出 tile 的 K 方向物理工作</text>
<path d="M248.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-5-ggtilea)"/>
<path d="M712.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-5-ggtilea)"/>
<path d="M480.0 209 V223.0 H248.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-5-ggtilea)"/>
<path d="M480.0 209 V223.0 H712.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-5-ggtilea)"/>
<path d="M248.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-5-ggtilea)"/>
<path d="M712.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-5-ggtilea)"/>
<rect x="24.0" y="49" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">A [M,K]</text>
<text x="248.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">A panel：valid m × K-step</text>
<rect x="488.0" y="49" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="712.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">B [N,K]</text>
<text x="712.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">B panel：valid n × K-step</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">K step i</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">128×64×64；4 个 K16 atom；slot i mod depth</text>
<rect x="24.0" y="237" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">SMEM stage / ready</text>
<text x="248.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">实际 panel 请求与 cache fill</text>
<rect x="488.0" y="237" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="712.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Tensor / TMEM</text>
<text x="712.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">完整发射，FP32 累加</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">D [M,N]</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">TMEM readout → scalar/store；只写有效范围</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">几何、物理 sector、逻辑 payload 和缓存填充各自记账</text></svg>
<figcaption>图 5　单输出 tile 的 K 方向物理工作。几何、物理 sector、逻辑 payload 和缓存填充各自记账</figcaption>
</figure>

#### 2.4.1 从逻辑 shape 到真实面板请求：一组可以手算的边界矩阵

令 $M=192,N=128,K=160$，固定模板 $B_M=128,B_N=B_K=64$，K atom=16。首先求输出平面：$Q_M=2,Q_N=2$；K steps 为 $S=3$，有效 K 长度分别为 64、64、32。每个输出 tile 有自己的 `(m_tile,n_tile)`，但 A 由 M 坐标索引，B 由 N 坐标索引。这是为何密集 GEMM 的相邻输出 tile 可以共享输入面板，而不能把它们当成互不相关的矩阵乘。

| tile | valid M × N | 前两步各自 A/B (KiB) | 末步 A/B (KiB) | 输出 (KiB) |
|---|---:|---:|---:|---:|
| (0,0) | 128×64 | 16 / 8 | 8 / 4 | 16 |
| (0,1) | 128×64 | 16 / 8 | 8 / 4 | 16 |
| (1,0) | 64×64 | 8 / 8 | 4 / 4 | 8 |
| (1,1) | 64×64 | 8 / 8 | 4 / 4 | 8 |

本例 K 尾为 32，已满足 atom 对齐。$F_{logical}=2×192×128×160=7,864,320$ FLOPs；$F_{issued}=2×4×3×128×64×64=12,582,912$ FLOPs；$N_{MMA}=4×3×4=48$，几何有效率 62.5%。四个 tile 的 A 请求合计 $2MKQ_N=122,880$ B，B 请求 $2NKQ_M=81,920$ B，共 204,800 B，而 A+B 唯一有效字节只有 102,400 B。O=49,152 B。不能将 62.5% 直接当实际计算单元利用率，也不能把 102,400 B 直接当每次 L2 流量。相同逻辑计算可以由不同 tile/placement/cache 导致不同 elapsed。

再考虑 $M=128,N=64,K=136$。末步只剩 8 个 K 元素，每有效行逻辑 payload 16 B，但 `panels()` 按一个 K=16 atom 对齐为 32 B。所以逻辑 A+B 请求是 $(128+64)×272=52,224$ B，物理 panel request 是 $(128+64)×(128+128+32)=55,296$ B。三步仍发 12 个完整 MMA atom。该差异应交给后续 Port/PanelStore，而非在 FLOPs 分母中塞一个额外效率。当前固定 recipe 的 admission 是每个空闲 SM 领取 tile；假设教学设备仅有 3 个合法槽位，第四个 tile 等任一槽释放即可入场，并没有强制 barrier 让首批 3 个 CTA 同时退出。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="从 M/N/K 边界生成真实 tile 与 panel" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>从 M/N/K 边界生成真实 tile 与 panel</title><defs><marker id="gemm-6-fig1001a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">从 M/N/K 边界生成真实 tile 与 panel</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">192×128×160</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">逻辑矩阵；不是已定的物理工作</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">M tiles：128 + 64</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">每一行组复用 A</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">N tiles：64 + 64</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">每一列组复用 B</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">4 个输出 tile</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">每 tile 三个 K steps；48 个 atom</text><rect x="24.0" y="298" width="293.3333333333333" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="170.66666666666666" y="321" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">有效 payload</text><text x="170.66666666666666" y="341" fill="currentColor" text-anchor="middle" font-size="11">A+B 请求 200 KiB</text><rect x="333.3333333333333" y="298" width="293.3333333333333" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">实际发射</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="11">12,582,912 FLOPs</text><rect x="642.6666666666666" y="298" width="293.3333333333333" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="789.3333333333333" y="321" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">资源准入</text><text x="789.3333333333333" y="341" fill="currentColor" text-anchor="middle" font-size="11">空 SM 可领取下一 tile</text><path d="M480.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-6-fig1001a)"/><path d="M480 119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-6-fig1001a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-6-fig1001a)"/><path d="M480.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H170.66666666666666 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-6-fig1001a)"/><path d="M480 285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-6-fig1001a)"/><path d="M480 285 H789.3333333333333 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-6-fig1001a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">逻辑工作与物理服务、容量和等待是不同账本。</text></svg>
<figcaption>图 6　从 M/N/K 边界生成真实 tile 与 panel</figcaption>
</figure>

### 2.5 固定 BF16 的硬件路径、容量与精度

SM100 资源能力来自 `hardware/arch/sm100`：RF 按 warp 粒度申请，SMEM、TMEM columns、threads、CTA claim 由 profile 中已编译 footprint 检查。2/3 stages 的 footprint 不同，不能假设 3 stage 无额外资源。当前 native 每个 free SM 仅放置一个模板成员；没有对所有 kernel 动态求最优 residency 的功能。`MatmulTileProgram` 中 SMEM slot、copy ready、Tensor、commit、refill issue、readout、scalar 分别具有时序，但 `tc_ns` 等为校准模板服务，不是每条 SASS 的独立发射/完成参数。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" role="img" aria-label="图　SM100 固定 BF16 执行数据流" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　SM100 固定 BF16 执行数据流</title><defs><marker id="gemm-7-ggpatha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　SM100 固定 BF16 执行数据流</text>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-7-ggpatha)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-7-ggpatha)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-7-ggpatha)"/>
<path d="M480.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-7-ggpatha)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">HBM fill</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">miss / pending 合并 / dirty eviction</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">L2 FIFO</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">重复请求仍计下游 bytes；共享单域</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">TMA / SMEM stage</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">ready floor；s2/s3；ingress 限制</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">MMA / commit</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">每 K-step tc_ns + wait；consumer 后 refill</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">TMEM readout → RF / scalar store</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">输出 payload 与 sector 放大；L2 dirty install</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">该图适用于固定 recipe；低精度库 core 仍为组合服务</text></svg>
<figcaption>图 7　SM100 固定 BF16 执行数据流。该图适用于固定 recipe；低精度库 core 仍为组合服务</figcaption>
</figure>

### 2.6 统一 precision 与 storage

`core/quantization.py` 和 `gemm/recipes/sm100/low.py::geometry` 将 logical dtype 与 storage/scales 区分。FP8 N,K 按 16 对齐；NVFP4 N,K 按 32 对齐，但要求 K%16=0；Block FP8 N/K 原值（某些路由有对齐限制）。令 $p_n,p_k$ 是 padded 尺寸，低精度 A/B payload 与 scales 如下：

| 类型 | A / W payload | W scale storage（当前 geometry） | 备注 |
|---|---|---|---|
| BF16 | $2MK,2NK$ | 无 | FP32 accumulator；BF16 output |
| FP8 | $Mp_k,p_np_k$ | 4 B | A dynamic per-token scale，`linear_quantization` 产生 |
| Block FP8 | $MK,NK$ | Deep: $align(N,4)align(K,512)/128$；其它 $4\lceil N/128\rceil\lceil K/128\rceil$ | A 组量化、Deep scale pack |
| NVFP4 | $Mp_k/2,p_np_k/2$ | $align(p_n,128)align(p_k,64)/16$ | A scale swizzle/pack；另有 quantization work |

输出 core bytes=$2Mp_n$；low runtime 为六份 weight 与 scratch 构造 TensorDesc，检查显存容量。`WorkAmount.issued_flops=None`，另存 `padded_flops=2Mp_np_k`；这不等于 opaque library 真实 MMA 指令数。量化计算、数据移动、存储对齐都必须分开。低精度 core 已包含 MMA/TMA/epilogue 的组合服务时，独立 roof 只能作为同阶段下界，不再串行加一次。

### 2.7 计算、存储、容量和服务量的严格区分

令 $B_M,B_N,B_K$ 为模板规定的 tile，$m_i=\min(B_M,M-iB_M)$、$n_j=\min(B_N,N-jB_N)$、$k_t=\min(B_K,K-tB_K)$。在固定 BF16 上，每个 $128\times64\times64$ step 有 4 个 K=16 的 MMA 原子；有效工作量是 $2m_in_jk_t$，完整原子消耗的工作量是 $2B_MB_NB_K$，不因矩阵边缘有无效元素而自动缩小。$F_{logical}$ 与 $F_{issued}$ 的比值只反映几何，不是 MFU；MFU 还受 SM 利用率、带宽、等待和启动影响。

对于 M=N=K=128 与 M=16,N=1024,K=128，逻辑 FLOPs 同为 4,194,304；前者固定模板只需要 2 个输出 tile，几何有效率 100%，后者 16 个 tile，几何有效率 12.5%。实际独占 kernel latency 不一定严格相差 8 倍，因为第二种能占用更多 SM、A/B 复用与启动也不同。这个反例说明仅看逻辑 FLOPs 不能判定性能，甚至只看发射量也不充分。

| 量 | 口径 | 在固定模型的去向 |
|---|---|---|
| Logical bytes | 真实数值张量的有效元素 | 数学、显存预算参考 |
| Storage bytes | packed、alignment、scale、scratch、轮换权重 | TensorDesc / 设备容量检查 |
| Requested bytes | 每次 tile consumer 发出的 payload 或事务请求 | Port.read/store，含重复读取 |
| Served bytes | L2、DRAM、ingress 实际模型服务账本 | 队列占用，可能有放大/合并 |
| Logical FLOPs | 有效乘加 $2MNK$ | 模型 workload |
| Issued FLOPs | 所选模板实际完整原子工作量（可知时） | 计算资源压力 |
| Lane/stage service | 当前局部原语或组合探针耗时 | 依赖推进或同 stage max；不能与 FLOPs 混加 |

固定模板每个 SM 必须同时容纳 threads、RF、SMEM、TMEM 与 CTA slots。可行上界通常写成

$$r_{CTA}\le \min\left(r_{max},\left\lfloor\frac{R}{R_c}\right\rfloor,\left\lfloor\frac{S}{S_c}\right\rfloor,\left\lfloor\frac{U}{U_c}\right\rfloor,\left\lfloor\frac{W}{W_c}\right\rfloor\right).$$

这里 $U$ 是 TMEM columns；各分母需按 allocation quantum rounding，且零需求不参与。**这是理论容量判定的表达，不是当前实现已经对任意 template 搜索 occupancy。** 固定模型的 placement 保持每 SM 一个 workgroup，使用 profile 中测得/编译的 footprint 调用 `hardware.allocation.claims`。Production 双 CTA 对资源做联合合法性检查；`resident_limit` 与实际服务速率分别控制。对目标芯片减少 TMEM 或 SMEM 时，合法性可能突然变化，不能用平均 efficiency 修正。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 351" role="img" aria-label="容量与服务分开：可放置不代表能够同时使用满峰值" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>容量与服务分开：可放置不代表能够同时使用满峰值</title><defs><marker id="gemm-8-fig4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="349" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">容量与服务分开：可放置不代表能够同时使用满峰值</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Resource capacities</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">CTA slots、threads、RF、SMEM、TMEM columns</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Service supplies</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">Tensor、copy、L2/HBM、writeout</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Placement / admission</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">按 footprint 检查；固定 1-CTA 或 2-CTA cluster</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Port / FIFO</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">按作用域消耗测得的速率、局部 delay</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">执行进度</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">依赖满足 + 数据就绪 + 容量释放 → 后续 task 准入</text><path d="M248.0 107 V119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-8-fig4a)"/><path d="M712.0 107 V119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-8-fig4a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-8-fig4a)"/><text x="480" y="335" font-size="11.8" text-anchor="middle" fill="currentColor">不能把每 SM resident CTA 数当作 Tensor 速率倍数。</text></svg>
<figcaption>图 8　容量与服务分开：可放置不代表能够同时使用满峰值</figcaption>
</figure>

### 2.8 硬件数据通路与微架构层次

以 SM100 BF16 代表性模板为例，A/B 从 global/L2 经 TMA 进入 SMEM 环形缓冲，Tensor Core 从片上取操作数；accumulator 在 TMEM 保留，末尾读出、cast 到 BF16 并写回。Tensor Core 的独占峰值只在满足指令、有效发射与供数条件时有意义。每个 service domain 具有不同 scope：MMA 是本地 worker/协作组，L2/HBM 是设备共享队列，cache 容量不是吞吐，stage slot 是数据生命周期而非 HBM 并发线程数。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 600" role="img" aria-label="SM100 fixed GEMM 数据路径与资源作用域" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>SM100 fixed GEMM 数据路径与资源作用域</title><defs><marker id="gemm-9-fig5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="598" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">SM100 fixed GEMM 数据路径与资源作用域</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">HBM</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">miss fill / dirty writeback</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L2</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">panel resident / pending / FIFO</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">TMA / ingress</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">per-step copy ready floor 与共享供给</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">SMEM slots</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">A_i、B_i；被消费前不得覆盖</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Tensor / commit</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">K=16 atom × 4；校准 K-step 服务</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">TMEM readout</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">accumulator 读出、局部 epilogue</text><rect x="24.0" y="464" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="487" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Scalar + L2 store</text><text x="480.0" y="507" fill="currentColor" text-anchor="middle" font-size="12">有效输出、事务放大、dirty cache</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-9-fig5a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-9-fig5a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-9-fig5a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-9-fig5a)"/><path d="M480.0 439 V451 H480.0 V464" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-9-fig5a)"/><text x="480" y="584" font-size="11.8" text-anchor="middle" fill="currentColor">图为被建模的路径，不主张模拟全部 cache bank、warp scheduler 或内部 NoC。</text></svg>
<figcaption>图 9　SM100 fixed GEMM 数据路径与资源作用域</figcaption>
</figure>

统一速率定义内部时刻为 ns；如果原始带宽是 byte/s，则除以 $10^9$ 得 bytes/ns；如果用 µs 则除以 $10^6$。同一个参数可能是全设备聚合带宽、每 SM 服务或特定 tile cohort 的 ns/step；它们不能互换。独占服务下界 $T\ge \max(W_r/C_r)$ 只有在 $W_r$ 与 $C_r$ 是同一层级、同一计量单位且 $C_r$ 确实是上界时才成立。现有 profile 中某些有效速率是测得的服务近似，不是理论上界。

## 3. GEMM 核心子模型、参数与完整仿真求解

### 3.1 固定 BF16：panel identity、L2/HBM FIFO 与缓存

实际 `MatmulTileProgram.panels(tile,i)` 对 $k_i=\min(64,K-64i)$ 取每行 $w_i=32\lceil k_i/16\rceil$ bytes（BF16 K atom 对齐）。A panel key=`(stage,'a',expert,m_tile,i)`；B panel key=`(stage,'b',weight,n_tile,i)`；尺寸 $m_iw_i$、$n_jw_i$。`Port.addr` 额外包含 call id、bank；dense matrix weight/activation bank 由 Sequence 统一。A 同 m tile 跨 n 复用，B 同 n tile 跨 m 复用。`PanelStore` 按 region 容量 LRU、pending fill、dirty eviction，hot 从 visitor.warm 按顺序 prime；不是旧 V5 的多容量 weighted LRU，也不在 lowering 提前算完整 miss trace。

`Windows.bus` 对 L2/HBM 等域固定聚合 FIFO：$f_r=\max(a_r,f_r^{prev})+B_r/R_r$。读时 cache miss 单独排 HBM，pending 合并；所有消费者仍提交 L2。ready 是 L2 end、HBM fill/pending deadline 和配方 floor 的最大值。输出 `store` 写入 dirty；固定模板 `sectors=4×payload`，并加 scalar store/读出服务（该放大系数来自模板，非所有 GPU 全局写放大）。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" role="img" aria-label="图　Panel 复用及不同流量口径" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　Panel 复用及不同流量口径</title><defs><marker id="gemm-10-ggmema" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　Panel 复用及不同流量口径</text>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-10-ggmema)"/>
<path d="M480.0 209 V223.0 H248.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-10-ggmema)"/>
<path d="M480.0 209 V223.0 H712.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-10-ggmema)"/>
<path d="M248.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-10-ggmema)"/>
<path d="M712.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-10-ggmema)"/>
<path d="M480.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-10-ggmema)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">M tile i, N tile j</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">A(i,k) / B(j,k)，按 bank 区分</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">PanelStore</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">same key resident / pending / miss</text>
<rect x="24.0" y="237" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="248.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">L2 resident hit</text>
<text x="248.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">重复下游 request</text>
<rect x="488.0" y="237" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="712.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">HBM fill</text>
<text x="712.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">新 miss 才提交；pending join</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">operand-ready</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">max(L2 completion, HBM completion, ready floor)</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">output store</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">dirty resident / eviction；sector ≠ payload</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">读流量守恒；冷/热态与 graph 轮换影响实际 fills</text></svg>
<figcaption>图 10　Panel 复用及不同流量口径。读流量守恒；冷/热态与 graph 轮换影响实际 fills</figcaption>
</figure>

#### 3.1.1 为什么模型必须根据实际执行顺序处理 L2，而不是固定命中率

A panel 标识由 `(m_tile,k_step)` 决定，同一输出行的不同 n_tile 重复读取它；B panel 由 `(n_tile,k_step)` 决定，同一输出列的不同 m_tile 重复读取。以 M=256,N=128,K=64 的固定模板为例，一共有 4 个 output tiles。每 tile 请求 A=16 KiB、B=8 KiB；合计 L2 read 请求为 96 KiB。唯一 A 两个各 16 KiB、B 两个各 8 KiB，合计 48 KiB。在初始 cold 且 cache 足够并可合并同时到达的 miss 时，HBM fill 可以为 48 KiB；L2 下游仍需为所有 4 个 tile 提供 96 KiB。改变访问顺序或有效容量，HBM 读取可能增加，但数学 FLOPs 不变。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="A/B 面板的重复消费和 fill 合并" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>A/B 面板的重复消费和 fill 合并</title><defs><marker id="gemm-11-fig6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">A/B 面板的重复消费和 fill 合并</text><rect x="24.0" y="49" width="216.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="132.0" y="72" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Tile(0,0)</text><text x="132.0" y="92" fill="currentColor" text-anchor="middle" font-size="11">A0+B0</text><rect x="256.0" y="49" width="216.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="364.0" y="72" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Tile(0,1)</text><text x="364.0" y="92" fill="currentColor" text-anchor="middle" font-size="11">A0+B1</text><rect x="488.0" y="49" width="216.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="596.0" y="72" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Tile(1,0)</text><text x="596.0" y="92" fill="currentColor" text-anchor="middle" font-size="11">A1+B0</text><rect x="720.0" y="49" width="216.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="828.0" y="72" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Tile(1,1)</text><text x="828.0" y="92" fill="currentColor" text-anchor="middle" font-size="11">A1+B1</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Port.read</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">每消费者仍提交 L2 请求；相同 key 查 cache</text><rect x="24.0" y="215" width="293.3333333333333" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="170.66666666666666" y="238" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">resident hit</text><text x="170.66666666666666" y="258" fill="currentColor" text-anchor="middle" font-size="11">touch LRU</text><rect x="333.3333333333333" y="215" width="293.3333333333333" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">pending fill</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="11">join 先前 completion</text><rect x="642.6666666666666" y="215" width="293.3333333333333" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="789.3333333333333" y="238" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">miss</text><text x="789.3333333333333" y="258" fill="currentColor" text-anchor="middle" font-size="11">提交 HBM fill，完成后 install</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Operand ready</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">max(L2 completion, fill/pending completion, recipe floor)</text><path d="M132.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M364.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M596.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M828.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-11-fig6a)"/><path d="M480.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H170.66666666666666 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-11-fig6a)"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-11-fig6a)"/><path d="M480 202 H789.3333333333333 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-11-fig6a)"/><path d="M170.66666666666666 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M789.3333333333333 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-11-fig6a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">该示例 96 KiB 请求、48 KiB 唯一；并发时合并与 eviction 由实际事件决定。</text></svg>
<figcaption>图 11　A/B 面板的重复消费和 fill 合并</figcaption>
</figure>

#### 3.1.2 Cache 与 FIFO 的实际算法

`PanelStore.entries` 是 ordered LRU；值的符号标识 dirty，绝对值为面板大小。`pending` 保存未完成 fill 的时间；`settle(t)` 在新请求前安装已完成 fill，并处理逐出写回。不是在任务开始便假装所有 miss 已经命中。`Port.read` 对三种状态分别更新 hit/merged/fill 账本；所有读量继续走 L2 bus。对于新 miss i，若某共享队列此前服务到 $F_r$，固定聚合速率 $R_r$，本次到达 $a_i$、字节 $b_i$，则

$$s_i=\max(a_i,F_r),\quad e_i=s_i+b_i/R_r,\quad F_r=e_i,\quad w_i=s_i-a_i.$$

队列忙时，排队等待自然进入 ready；此路径是 FIFO 固定速率模型，不使用通用 processor-sharing 动态重分带宽。对于同一 miss 被两个 consumer 读，第二 consumer 只等待 pending token，不再增加 HBM fill；该 consumer 的 L2 请求仍收费。输出写入 `PanelStore`，dirty eviction 请求 HBM，kernel 结束并不必然将所有 dirty L2 写回。`PanelStore.check()` 检查

$$D_{initial}+D_{created}=D_{resident}+D_{evicted}+D_{replaced}.$$

`dirty_replaced_bytes` 是同一物理 key 被覆盖的旧 dirty 数据，不当作实际 HBM 写回；`replaced` 与 `writeback` 不能混为一谈。若将输出 storage bytes 全部等同于当次 HBM write，可能重复收费。底层 cache 使用已对齐的 region/panel 而非真实 set/way；真实 GPU 部分行写回/sector merge 机制未全部模拟。

**人工对照（不是 B200 测量）：** 单 HBM 队列速率 16 KiB/µs，请求 A0=16 KiB 与 B0=8 KiB 同在 t=0 到达，A0 先服务至 1 µs、B0 至 1.5 µs；另一个 tile 在 t=0.5 请求 A0，等待 A0 到 1 µs，新的 L2 consumer 仍消耗 16 KiB 下游服务。若 cache 仅能保留一个 panel，则后续访问是否命中还取决于 fill 完成与 eviction 的实际次序。不是对 4 个 tile 直接分别计算 HBM 时间后相加，也不是每 tile 使用整卡峰值并行执行。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="PanelStore 状态转换与脏数据守恒" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>PanelStore 状态转换与脏数据守恒</title><defs><marker id="gemm-12-fig7a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">PanelStore 状态转换与脏数据守恒</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Missing</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">cache.entries 与 pending 都没有 key</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Pending fill</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">HBM FIFO；后来的 consumer join deadline</text><rect x="24.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="248.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Resident clean</text><text x="248.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">settle(t) 安装；LRU touch</text><rect x="488.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="712.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Resident dirty</text><text x="712.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">store 生成或覆盖</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Eviction / replacement</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">dirty eviction → HBM；same-key replacement 单独计数</text><path d="M480.0 107 V119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-12-fig7a)"/><path d="M480.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H248.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-12-fig7a)"/><path d="M480 202 H712.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-12-fig7a)"/><path d="M248.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-12-fig7a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">warm 通过相同访问 visitor prime；跨 Graph invocation 的 bank 决定是否复用。</text></svg>
<figcaption>图 12　PanelStore 状态转换与脏数据守恒</figcaption>
</figure>

#### 3.1.3 逐笔求共享 FIFO 与 pending fill 的完成时刻

下述数字是假设教学平台，并非 B200 带宽或时序。设设备 L2 read FIFO rate=8 KiB/µs、HBM fill FIFO rate=4 KiB/µs，P/Q 均为 8 KiB；初态 cold 且缓存足够。三个请求按到达顺序提交，前两个 worker 同时读取同一物理 panel P，第三个读取 Q。省略额外 copy floor 及 ingress，专门观察共享队列。

| 请求 | 到达 | L2 服务 | HBM fill / 依赖 | 该请求 ready |
|---|---:|---:|---:|---:|
| W0: P | 0 | 0→1 | 新 fill 0→2 | 2 |
| W1: P | 0 | 1→2 | 合并 pending，等到 2 | 2 |
| W2: Q | 1.5 | 2→3 | 新 fill 2→4 | 4 |

时间单位 µs。W1 没有产生新的 HBM fill，却仍要等待 pending token 和自身 L2 服务。W2 虽在 1.5 到达，HBM 队列先前已排到 2，因而只能在 2 开始；L2 的服务与 HBM 可以重叠。三次消费者读取共 24 KiB；实际 fill 16 KiB；若 ready floor 再要求从 W2 请求起 3 µs 才允许 consumer 使用，其 ready 会变成 max(4,4.5)=4.5 µs，而不是 4+3=7 µs。这个 max 表达同一数据的多个完成约束，不是独立资源时长的经验叠加。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 351" role="img" aria-label="共享读取的三种时间边界" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>共享读取的三种时间边界</title><defs><marker id="gemm-13-fig1002a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="349" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">共享读取的三种时间边界</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">W0 P / W1 P</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">相同物理 key、pending fill 合并</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">W2 Q</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">新 panel，1.5 µs 到达</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L2 FIFO</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">P: 0→1、1→2；Q: 2→3</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">HBM FIFO</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">P: 0→2；Q: 2→4</text><rect x="24.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="248.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Join P</text><text x="248.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">ready=2 µs</text><rect x="488.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="712.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Join Q</text><text x="712.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">ready=4 µs</text><path d="M248.0 107 V119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-13-fig1002a)"/><path d="M712.0 107 V119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-13-fig1002a)"/><path d="M248.0 190 V202 H248.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-13-fig1002a)"/><path d="M712.0 190 V202 H712.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-13-fig1002a)"/><text x="480" y="335" font-size="11.8" text-anchor="middle" fill="currentColor">人工例；额外 ready floor、ingress 和缓存逐出均未启用。</text></svg>
<figcaption>图 13　共享读取的三种时间边界</figcaption>
</figure>

### 3.2 固定 BF16：K ring 的真实服务递推

`common/recipes/sm100/matmul.py::MatmulTileProgram.execute` 共享给 GEMM 和 grouped MoE。设 depth $d$、步数 $S$，`tc=tc_ns`，`wait=s{d}_wait`，`issue=s{d}_issue`，`latency=s{d}_ready`，`cold=s{d}_miss`；`period=tc+wait+issue`。首批预取 min(S,d) steps。对第 i 步在 $a_i$ 提交 panel 访问，`port.read` 给出 $b_i$ 与 miss/pending flag $m_i$。若 pipeline 且 depth=2，还要同 ingress deadline join。

$$r_i=\max(b_i, a_i+L_i),\quad L_i=\max(0,\ell+\Delta\ell\,m_i) \quad(i<d).$$

对后续 fixed GEMM refill（`matched=s.pipeline and not grouped`）：miss 时使用测得 `s{d}_refill`；hot 时 $L_i=\max(0,\min(\ell-issue,(d-1)period))$。非 matched 则从初始 delay 扣 issue。`Port.phase` 对资源干预时按指定 speed 比缩放。若启用 audit/fast bridge 的 detach ticket，还需 join 实际 data_ready。消费：

$$u_i=\max(t_{i-1},r_i),\quad c_i=u_i+tc+wait,$$
$$t_i=\begin{cases}c_i+issue,&i+d<S\\c_i,&\text{否则}\end{cases},\quad a_{i+d}=t_i.$$

循环末尾 `tmem` readout，store L2/HBM 与 scalar duration join；若 $O$ 为有效输出 bytes，scalar 采用 `masked_store+(scalar_store-masked_store)*O/16384`。`Sequence.setup` 用模板 setup、reserve、cold，按设备事件分配；不是旧 V5 每 wave skeleton 求和。整体单 call finish 由最后一个退役/写回决定；不同 tile 在 SM 上可不同时结束。`copy_wait` 是暴露等待，不等于 copy 的全部服务。

<figure class="diagram"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 301" role="img" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%"><title>图　固定双 stage K ring（机制示意）</title><rect x="1" y="1" width="958" height="299" rx="12" stroke="currentColor" stroke-opacity=".22" fill="currentColor" fill-opacity=".025"/><text x="24" y="28" font-size="18" font-weight="700" fill="currentColor">图　固定双 stage K ring（机制示意）</text>
<path d="M172.0 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="172.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">0</text>
<path d="M218.9 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="218.9" y="45" font-size="10" text-anchor="middle" fill="currentColor">1</text>
<path d="M265.8 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="265.8" y="45" font-size="10" text-anchor="middle" fill="currentColor">2</text>
<path d="M312.6 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="312.6" y="45" font-size="10" text-anchor="middle" fill="currentColor">3</text>
<path d="M359.5 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="359.5" y="45" font-size="10" text-anchor="middle" fill="currentColor">4</text>
<path d="M406.4 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="406.4" y="45" font-size="10" text-anchor="middle" fill="currentColor">5</text>
<path d="M453.2 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="453.2" y="45" font-size="10" text-anchor="middle" fill="currentColor">6</text>
<path d="M500.1 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="500.1" y="45" font-size="10" text-anchor="middle" fill="currentColor">7</text>
<path d="M547.0 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="547.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">8</text>
<path d="M593.9 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="593.9" y="45" font-size="10" text-anchor="middle" fill="currentColor">9</text>
<path d="M640.8 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="640.8" y="45" font-size="10" text-anchor="middle" fill="currentColor">10</text>
<path d="M687.6 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="687.6" y="45" font-size="10" text-anchor="middle" fill="currentColor">11</text>
<path d="M734.5 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="734.5" y="45" font-size="10" text-anchor="middle" fill="currentColor">12</text>
<path d="M781.4 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="781.4" y="45" font-size="10" text-anchor="middle" fill="currentColor">13</text>
<path d="M828.2 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="828.2" y="45" font-size="10" text-anchor="middle" fill="currentColor">14</text>
<path d="M875.1 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="875.1" y="45" font-size="10" text-anchor="middle" fill="currentColor">15</text>
<path d="M922.0 52V245" stroke="currentColor" stroke-opacity=".12"/><text x="922.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">16</text>
<text x="24" y="81" font-size="13" font-weight="600" fill="currentColor">slot 0</text>
<rect x="172.0" y="61" width="93.8" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="218.9" y="81" text-anchor="middle" font-size="11" fill="currentColor">K0 copy</text>
<rect x="453.2" y="61" width="93.8" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="500.1" y="81" text-anchor="middle" font-size="11" fill="currentColor">K2 refill</text>
<text x="24" y="130" font-size="13" font-weight="600" fill="currentColor">slot 1</text>
<rect x="172.0" y="110" width="93.8" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="218.9" y="130" text-anchor="middle" font-size="11" fill="currentColor">K1 copy</text>
<rect x="640.8" y="110" width="93.8" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="687.6" y="130" text-anchor="middle" font-size="11" fill="currentColor">K3 refill</text>
<text x="24" y="179" font-size="13" font-weight="600" fill="currentColor">Tensor / commit</text>
<rect x="265.8" y="159" width="140.6" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="336.1" y="179" text-anchor="middle" font-size="11" fill="currentColor">K0</text>
<rect x="453.2" y="159" width="140.6" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="523.6" y="179" text-anchor="middle" font-size="11" fill="currentColor">K1</text>
<rect x="640.8" y="159" width="140.6" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="711.1" y="179" text-anchor="middle" font-size="11" fill="currentColor">K2</text>
<rect x="781.4" y="159" width="140.6" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="851.7" y="179" text-anchor="middle" font-size="11" fill="currentColor">K3</text>
<text x="24" y="228" font-size="13" font-weight="600" fill="currentColor">refill issue</text>
<rect x="406.4" y="208" width="46.9" height="30" rx="4" fill="#b47b35" fill-opacity=".2" stroke="#b47b35"/><text x="429.8" y="228" text-anchor="middle" font-size="11" fill="currentColor">i</text>
<rect x="593.9" y="208" width="46.9" height="30" rx="4" fill="#b47b35" fill-opacity=".2" stroke="#b47b35"/><text x="617.3" y="228" text-anchor="middle" font-size="11" fill="currentColor">i</text>
<text x="480" y="269" text-anchor="middle" font-size="12" fill="currentColor">相对时间（示意）</text><text x="480" y="288" text-anchor="middle" font-size="12" fill="currentColor">示意中首批并行提交；实际 FIFO 可能延后 ready；最后一步不必再 issue</text></svg><figcaption>图 14　固定双 stage K ring（机制示意）。示意中首批并行提交；实际 FIFO 可能延后 ready；最后一步不必再 issue</figcaption></figure>

旧 V5 $dv/dt=\rho$ 与 joint ring deadline 是历史模型。本实现没有沿用该 dual virtual clock 或原来的 max-plus homogeneous solver。如今 `tc/wait/issue`、ready floor、共享 bus 和 cache 分开计时；若希望进一步拆成真实硬件指令 issue+latency，需新的独立 probe 和资源绑定。原图中的任意 `rho` overlap 不能直接作为当前固定模型参数。

#### 3.2.1 从局部 ring 到整卡时间线：为什么不是 wave 数乘单 CTA

`Windows` 仅保持有限数目的 resident workgroup，工作组的程序以 generator 推进，遇到下一共享资源请求或必须等待事件时挂起；局部计算可以在确定的依赖关系下提前记录 span，但不能跳过可能影响其他 SM 的共享请求。多个 worker 有独立 local now，却共享 device FIFO 和 cache；由 runtime timer heap 以最早事件推进。已经记录的局部 service 不是 global elapsed。若当前 wave 中一个 tile 比其他 tile 早结束，下一 tile 可以使用释放的 SM，不需要等待所有 worker 完成。这和旧固定 wave 串行模型有实质区别。

```python
# 解释性伪码，符号对应 MatmulTileProgram.execute / Windows / Port；非新增 API
while not all_tiles_retired:
    t, worker = earliest_valid_worker_event()
    update_completed_fills(t)
    advance_worker_until_next_yield(worker, t)  # read / phase / store / completion
    if worker.retired:
        release_placement(worker)
        admit_next_task_if_legal(t)
    else:
        push_next_wakeup(worker)
```

Q、K steps 与 stage depth 决定本地状态：两/三槽预取，槽的 overwrite 时刻由前一 consumer 完成与 commit、refill issue 决定。对于 stage=2，第 i+2 步的 copy 只能在 i 步消费且支付 refill issue 后提交；对于 stage=3，第 i+3 步才受 slot 限制。MMA 的 `tc_ns`、wait、issue、copy floor 已来自匹配探针，不能将 $K/16$ 乘每条硬件指令的 theoretical latency 后再附加同一份 `tc_ns`。

#### 3.2.2 一个完整的可复现 Reference 仿真（cold，一 CTA，4 K-steps）

本次在 CPU 上直接使用 `common/fixed.json`，禁用 native C++ 后运行真实源码：

```json
{"kind":"gemm","boundary":"fixed","workload":{"m":128,"n":64,"k":256,"stages":2,"cache":"cold"}}
```

$Q=1$，$S=4$，logical=issued=4,194,304 FLOPs，16 个 K=16 MMA 原子。每步 A=16,384 B、B=8,192 B，合计读取 98,304 B；输出 16,384 B。Cold 下模型 HBM fill=98,304 B，L2 served=163,840 B（98,304 读 + 65,536 store sector）；无 dirty eviction，16,384 B 输出仍是 dirty resident。这里四倍 store sector 是固定模板采用的实测协议模型，不是所有输出写回的普遍规律。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 350" role="img" aria-label="单 CTA 的实际 fixed GEMM 时间线" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>单 CTA 的实际 fixed GEMM 时间线</title><defs><marker id="gemm-15-fig8a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="348" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">单 CTA 的实际 fixed GEMM 时间线</text><path d="M157.0 56 V313" stroke="currentColor" stroke-opacity=".1"/><text x="157.0" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">0</text><path d="M243.1 56 V313" stroke="currentColor" stroke-opacity=".1"/><text x="243.1" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">2</text><path d="M329.2 56 V313" stroke="currentColor" stroke-opacity=".1"/><text x="329.2" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">4</text><path d="M415.3 56 V313" stroke="currentColor" stroke-opacity=".1"/><text x="415.3" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">6</text><path d="M501.4 56 V313" stroke="currentColor" stroke-opacity=".1"/><text x="501.4" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">8</text><path d="M587.4 56 V313" stroke="currentColor" stroke-opacity=".1"/><text x="587.4" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">10</text><path d="M673.5 56 V313" stroke="currentColor" stroke-opacity=".1"/><text x="673.5" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">12</text><path d="M759.6 56 V313" stroke="currentColor" stroke-opacity=".1"/><text x="759.6" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">14</text><path d="M845.7 56 V313" stroke="currentColor" stroke-opacity=".1"/><text x="845.7" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">16</text><text x="22" y="88" fill="currentColor" font-size="13" font-weight="600">Launch / reserve</text><rect x="157.000" y="68" width="248.703" height="28" rx="2" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"><title>launch 0.000000–5.777833 µs</title></rect><text x="281.4" y="86" text-anchor="middle" fill="currentColor" font-size="10.5">launch</text><rect x="405.703" y="68" width="114.979" height="28" rx="2" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"><title>reserve 5.777833–8.449000 µs</title></rect><text x="463.2" y="86" text-anchor="middle" fill="currentColor" font-size="10.5">reserve</text><text x="22" y="138" fill="currentColor" font-size="13" font-weight="600">TMA ready</text><rect x="520.682" y="118" width="38.568" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>tma 0 8.449000–9.345000 µs</title></rect><rect x="520.682" y="118" width="38.568" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>tma 1 8.449000–9.345000 µs</title></rect><rect x="575.302" y="118" width="28.094" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>tma 2 9.717925–10.370600 µs</title></rect><rect x="591.355" y="118" width="28.094" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>tma 3 10.090850–10.743525 µs</title></rect><text x="22" y="188" fill="currentColor" font-size="13" font-weight="600">Exposed wait</text><rect x="520.682" y="168" width="38.568" height="28" rx="2" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"><title>copy_wait 0 8.449000–9.345000 µs</title></rect><rect x="591.355" y="168" width="12.042" height="28" rx="2" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"><title>copy_wait 2 10.090850–10.370600 µs</title></rect><rect x="616.288" y="168" width="3.161" height="28" rx="2" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"><title>copy_wait 3 10.670100–10.743525 µs</title></rect><text x="22" y="238" fill="currentColor" font-size="13" font-weight="600">Tensor / commit</text><rect x="559.250" y="218" width="4.305" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>tensor 0 9.345000–9.445022 µs</title></rect><rect x="563.555" y="218" width="8.586" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>commit 0 9.445022–9.644500 µs</title></rect><rect x="572.142" y="218" width="3.161" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>copy 0 9.644500–9.717925 µs</title></rect><rect x="575.302" y="218" width="4.305" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>tensor 1 9.717925–9.817947 µs</title></rect><rect x="579.608" y="218" width="8.586" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>commit 1 9.817947–10.017425 µs</title></rect><rect x="588.194" y="218" width="3.161" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>copy 1 10.017425–10.090850 µs</title></rect><rect x="603.396" y="218" width="4.305" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>tensor 2 10.370600–10.470622 µs</title></rect><rect x="607.702" y="218" width="8.586" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>commit 2 10.470622–10.670100 µs</title></rect><rect x="619.449" y="218" width="4.305" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>tensor 3 10.743525–10.843547 µs</title></rect><rect x="623.754" y="218" width="8.586" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>commit 3 10.843547–11.043025 µs</title></rect><text x="22" y="288" fill="currentColor" font-size="13" font-weight="600">Readout / store</text><rect x="632.340" y="268" width="106.685" height="28" rx="2" fill="#708299" fill-opacity=".55" stroke="#708299"><title>tmem 11.043025–13.521509 µs</title></rect><text x="685.7" y="286" text-anchor="middle" fill="currentColor" font-size="10.5">tmem</text><rect x="739.025" y="268" width="187.975" height="28" rx="2" fill="#708299" fill-opacity=".55" stroke="#708299"><title>scalar 13.521509–17.888508 µs</title></rect><text x="833.0" y="286" text-anchor="middle" fill="currentColor" font-size="10.5">scalar</text><text x="480" y="337" font-size="11.5" text-anchor="middle" fill="currentColor">完成于 17.888508；各 lane 可重叠（µs）</text></svg>
<figcaption>图 15　单 CTA 的实际 fixed GEMM 时间线 — 本次 CPU reference trace；不是硬件 profiler 时间线。</figcaption>
</figure>

下表由实际 `timeline` 选择事件生成，时间为相对 invocation 开始的 µs，四舍五入到 6 位小数。TMA 行是 request-to-ready span 而不是独占整段的 TMA 引擎占用。

| 事件 | step | start (µs) | end (µs) | duration (µs) |
| --- | --- | --- | --- | --- |
| launch | -1 | 0.000000 | 5.777833 | 5.777833 |
| reserve | -1 | 5.777833 | 8.449000 | 2.671167 |
| tma | 0 | 8.449000 | 9.345000 | 0.896000 |
| tma | 1 | 8.449000 | 9.345000 | 0.896000 |
| copy_wait | 0 | 8.449000 | 9.345000 | 0.896000 |
| tensor | 0 | 9.345000 | 9.445022 | 0.100022 |
| commit | 0 | 9.445022 | 9.644500 | 0.199478 |
| copy | 0 | 9.644500 | 9.717925 | 0.073425 |
| tma | 2 | 9.717925 | 10.370600 | 0.652675 |
| tensor | 1 | 9.717925 | 9.817947 | 0.100022 |
| commit | 1 | 9.817947 | 10.017425 | 0.199478 |
| copy | 1 | 10.017425 | 10.090850 | 0.073425 |
| tma | 3 | 10.090850 | 10.743525 | 0.652675 |
| copy_wait | 2 | 10.090850 | 10.370600 | 0.279750 |
| tensor | 2 | 10.370600 | 10.470622 | 0.100022 |
| commit | 2 | 10.470622 | 10.670100 | 0.199478 |
| copy_wait | 3 | 10.670100 | 10.743525 | 0.073425 |
| tensor | 3 | 10.743525 | 10.843547 | 0.100022 |
| commit | 3 | 10.843547 | 11.043025 | 0.199478 |
| tmem | -1 | 11.043025 | 13.521509 | 2.478484 |
| scalar | -1 | 13.521509 | 17.888508 | 4.367000 |

手工复算：launch 5.777833、reserve 2.671167 后首批 K0/K1 同时提交于 8.449000。两者 ready floor 都到 9.345000；K0 Tensor/commit 后支付 refill issue 到 9.717925 并提交 K2。K1 的操作数早已就绪，所以在 9.717925 直接开始，随后提交 K3。K2 ready 为 10.370600，因此从 10.090850 至该时刻的等待为 0.279750 µs；K3 在 10.743525 就绪，也造成约 0.073425 µs 暴露等待。四步计算+commit+两次 refill issue 合计约 1.344850 µs；暴露 copy_wait 为 1.249175 µs。完成 MMA/commit 时刻 11.043025，之后 TMEM 读出 2.478484 与 scalar epilogue 4.367000（与 store 队列取 join），最终 17.888508 µs。

该例从小矩阵可以清晰看出：虽然固定 tile issued FLOPs 不大，启动、reserve、readout 与短 K 下的等待占主导。不是所有 GEMM 都 compute bound，也不能把 Tensor 峰值翻倍直接当整次 latency 减半。完整 `gemm.json` 中 M=16,N=K=4096、3 stages、hot，共 64 个 tiles 与 64 个 K steps，本次预测 36.122789 µs；总读请求 41,943,040 B 全部命中该模型 hot cache，真实 device bandwidth 仍被消耗。这与 cold 单 tile 的时间没有直接可比性。

#### 3.2.3 2-stage 与 3-stage 的实际差异

2-stage 首次只有两个 K-step 在途，且在 `pipeline` 协议中增加 ingress queue；3-stage 首次有三个 K-step，具有不同的 footprint、ready/refill/commit/issue 曲线。若 K steps 小于 stage 数，多余的 slot 不产生任何额外 K-step，理论上也没有稳态 refill；增加 stage 的优势主要体现在较长 K 中。比较两种深度必须重新绑定对应 `s2_*` 或 `s3_*` 参数、cache 与 occupancy，不允许仅把同一 K-step ready 延迟除以 3/2。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="K-ring slot 的生命周期" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>K-ring slot 的生命周期</title><defs><marker id="gemm-16-fig9a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">K-ring slot 的生命周期</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Initial prefetch</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">min(depth, K steps) 个 slot</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Read / ingress / floor</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">产生 ready 时间；等待实际共享路径</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">MMA / commit</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">消费当前 slot；局部 accumulator 依赖</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Refill issue</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">若 i+depth&lt;S，释放并提交下一 panel</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Drain</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">TMEM readout、store、retire</text><path d="M480.0 107 V119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-16-fig9a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-16-fig9a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-16-fig9a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-16-fig9a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">同一规则的前后阶段 overlap 来自数据依赖，不靠最终全局折扣。</text></svg>
<figcaption>图 16　K-ring slot 的生命周期</figcaption>
</figure>

#### 3.2.4 从参数变化推导反压：在相同服务参数下比较 ring 深度

设 K steps=5，$tc=0.40$、$wait=0.10$、$issue=0.05$、首批 $L=0.90$、cold refill=$0.75$ µs。为了只看 buffer 的作用，假定共享 bus deadline 不超过 copy floor、同一冷 refill 参数对两种假设深度均成立，省略 ingress、launch、读出、写回。真实 2/3-stage 的参数并不相同，本例仅解释递推。下表中 submit 是数据请求时刻；consumer start 是前一步完成与数据 ready 的 join；complete 包含 tensor 和 commit，但 refill issue 另付。

| depth | K-step | copy submit | ready | consumer start | commit done | refill submit |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 0 | 0.00 | 0.90 | 0.90 | 1.40 | 1.45 |
| 2 | 1 | 0.00 | 0.90 | 1.45 | 1.95 | 2.00 |
| 2 | 2 | 1.45 | 2.20 | 2.20 | 2.70 | 2.75 |
| 2 | 3 | 2.00 | 2.75 | 2.75 | 3.25 | — |
| 2 | 4 | 2.75 | 3.50 | 3.50 | 4.00 | — |
| 3 | 0 | 0.00 | 0.90 | 0.90 | 1.40 | 1.45 |
| 3 | 1 | 0.00 | 0.90 | 1.45 | 1.95 | 2.00 |
| 3 | 2 | 0.00 | 0.90 | 2.00 | 2.50 | — |
| 3 | 3 | 1.45 | 2.20 | 2.50 | 3.00 | — |
| 3 | 4 | 2.00 | 2.75 | 3.00 | 3.50 | — |

双槽主体完成于 4.00 µs，三槽于 3.50 µs；同样的 5 步计算与 commit 各需 2.50 µs，差别来自预取 credit、暴露等待以及实际 refill issue 次数。例如双槽 K2 必须等 K0 消费后提交，ready 落在前一 consumer 之后；三槽首批多预取 K2，减少了这一等待。对真实目标，depth=3 也需要更多 SMEM、不同编译 footprint 和 `s3_*` 参数，不能把上述差值当实际 3-stage 加速比。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 181" role="img" aria-label="同一假设服务参数下的 ring body" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>同一假设服务参数下的 ring body</title><defs><marker id="gemm-17-fig1003a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="179" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">同一假设服务参数下的 ring body</text><text x="25" y="67" fill="currentColor" font-size="13">depth=2</text><rect x="222" y="48" width="620.000" height="26" rx="3" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"/><text x="852.000" y="67" fill="currentColor" font-size="13">4.0000</text><text x="25" y="110" fill="currentColor" font-size="13">depth=3</text><rect x="222" y="91" width="542.500" height="26" rx="3" fill="#16806f" fill-opacity=".55" stroke="#16806f"/><text x="774.500" y="110" fill="currentColor" font-size="13">3.5000</text><text x="480" y="169" font-size="12" text-anchor="middle" fill="currentColor">教学例；时间 µs，仅含 mainloop。</text></svg>
<figcaption>图 17　同一假设服务参数下的 ring body</figcaption>
</figure>

### 3.3 NVJet BF16：指定真实 leaf、合作 CTA 与路由

`common/recipes/sm100/production.py::linear` 只接受 `nvjet_sm100_tst_128x256_64x6_2x1_2cta_v_bz_TNT`（或无 leaf 并通过证据路由），BF16、TN、no bias、`six_weight_graph`、N/K%8=0。每个 cluster 2 CTA，宏 tile 256×256×64、每 CTA 几何记录 `[256,128,64]`、6 stages。$Q=\lceil M/256\rceil\lceil N/256\rceil$，$S=\lceil K/64\rceil$，$F_{issued}=2Q\cdot256^2\cdot S\cdot64$，CTA=2Q，waves=ceil(Q/floor(SM/2))。无需再把 cooperative MMA FLOPs 乘 2。`workers.production` 按 M tile 每 8 个一组、再 N tile、组内 M raster 构造任务；Graph 6 weights、6 repeats、1 warmup cycle、reuse_activation=True。`gemm/dispatch.py::select`：显式 observed leaf 优先；路由表匹配 shape 后仅认可记录为该 leaf 的项；表内其他 kernel 直接 missing evidence；若 `infer` 开启，`confident` 要求 M/N 为 256 倍数、M∈[256,32768]、N∈[256,65536]、K∈[256,10240]，且两 CTA cluster waves occupancy≥94%。推断不是搜索全候选，某些 inferred 仅支持源设备。

`production_gemm.json` 的 M=1792,N=2560,K=5120：$Q=7×10=70$ clusters、140 CTA、80 K-step；B200 的 74 pair 可放一波，完整 six-weight graph 平均预测约 32.84 µs（仓库 README 例，非新 GPU 实测）。NVJet footprint 256 threads/255 regs 每线程，RF 65536 每 CTA，资源 checks 来自 `hardware/arch/sm100/allocation.py`。

### 3.4 生产 BF16：6-slot ring、cooperative throughput、store drain

`common/recipes/sm100/matmul.py::ProductionMatrix.execute` 将连续 K panels 作为压缩区域读取；`dual`（profile 有 ring）使用聚合 operand-ready 与每个 K packet 的局部 pipeline。记 $L=ready\_ns+miss\_ns×miss$，$I=(m+n)K/S/packet\_bytes\_ns$；每 step cooperative 工作量按代码 `work=256*256*64` 计算 burst=$work/peak$、steady=$work/tensor\_flops\_ns$（此处 work 是代码服务口径，逻辑 issued FLOPs 在 geometry 中按 2× 算）。`packet_steps` 递推：

$$r_j=\max(jI,free[j\bmod 6])+L,\quad b_j=\max(r_j,e_{j-1}),\quad e_j=b_j+\begin{cases}C_b&j<6\\C_s&j\ge6\end{cases}.$$

`free[j%6]=e_j`；`stream_ns` 当 $L\le5\min(C_b,C_s)$ 时可用 affine 闭式，否则逐步。令 $n_0=\min(S,6)$，$E_0=L+(n_0-1)\max(I,C_b)+C_b$，若 S>6：

$$E=\max\{\max(E_0,L+6I)+(S-6)C_s,\ L+(S-1)I+C_s\}.$$

额外暴露 stall=$(1-dual\_overlap)\max(0,S-6)\min(I,C_s)$；最终等待实际 aggregate read ready 加末 MMA 服务。TMEM/writeout 与 L2 store 分别求完成，cluster release 取局部 readout/writeout，`call.drain=max(drain,bus_store_end)` 保证 kernel 结束前 store drain 完成。不是旧 V5 `min(candidate)`，也不将独立 Tensor/L2/HBM 简单取 max；但 ring 内部 packet 压缩和 overlap 是校准近似，不是完整每 CTA 指令模拟。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" role="img" aria-label="图　生产 BF16 的双 CTA cooperative ring" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　生产 BF16 的双 CTA cooperative ring</title><defs><marker id="gemm-18-ggduala" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　生产 BF16 的双 CTA cooperative ring</text>
<path d="M480.0 115 V129.0 H248.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-18-ggduala)"/>
<path d="M480.0 115 V129.0 H712.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-18-ggduala)"/>
<path d="M248.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-18-ggduala)"/>
<path d="M712.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-18-ggduala)"/>
<path d="M480.0 303 V317.0 H248.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-18-ggduala)"/>
<path d="M480.0 303 V317.0 H712.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-18-ggduala)"/>
<path d="M248.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-18-ggduala)"/>
<path d="M712.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-18-ggduala)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">NVJet task</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">256×256 macro tile / 2 SM / 6 slot</text>
<rect x="24.0" y="143" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="248.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">聚合 operand read</text>
<text x="248.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">L2/HBM FIFO、真实 cache 状态</text>
<rect x="488.0" y="143" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="712.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">局部 6-slot recurrence</text>
<text x="712.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">packet interval / first ready / burst / steady</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">cooperative mainloop finish</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">join aggregate ready + last MMA；overlap stall</text>
<rect x="24.0" y="331" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="248.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">TMEM / writeout</text>
<text x="248.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">cluster 可释放</text>
<rect x="488.0" y="331" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="712.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">L2 store drain</text>
<text x="712.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">kernel finish 仍需等待</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Graph call completion</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">六权重轮转，平均 measured latency</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">六 slot 与固定 GEMM 2/3 stage 不是同一服务参数</text></svg>
<figcaption>图 18　生产 BF16 的双 CTA cooperative ring。六 slot 与固定 GEMM 2/3 stage 不是同一服务参数</figcaption>
</figure>

#### 3.4.1 NVJet 为什么不是两个独立的 1-CTA GEMM

宏 tile 是 256×256，对一个 K step 的完整输出区域做一次协作累加。双 CTA 参与同一物理计算，在 occupancy、operand 的复用/供给、同步、store 时序方面存在关联。`ProductionMatrix` 使用 macro tile 作为工作单元，每个工作单元由宽度 2 的 placement 约束；在 profile 中的 Tensor 服务量使用 half-FLOP 口径（乘加作为一次操作的 `work`），几何账本仍使用 2 FLOPs/FMA。此区分很重要：若同时将 macro tile 的 FLOPs 乘 2 和以两个 CTA 的吞吐各算一次，会把 cooperative 指令工作重复计费。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="NVJet cooperative macro tile 与双 CTA 生命周期" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>NVJet cooperative macro tile 与双 CTA 生命周期</title><defs><marker id="gemm-19-fig10a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">NVJet cooperative macro tile 与双 CTA 生命周期</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">CTA-group 0</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">共同处理 256×256 输出 tile</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">CTA-group 1</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">同一宏 tile 的另一个成员</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">共享 K-packet stream</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">连续 A/B panel 压缩访问；6 个 ready slots</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Burst then steady</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">最初 6 步用 burst，后续使用测得 tensor service</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">TMEM / writeout</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">局部 readout 与输出写服务 join</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Global L2 store drain</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">cluster 可释放；kernel 必须等待最后 store 完成</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-19-fig10a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-19-fig10a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-19-fig10a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-19-fig10a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">单 macro tile = 2 CTA placement；不是两个完整宏 tile。</text></svg>
<figcaption>图 19　NVJet cooperative macro tile 与双 CTA 生命周期</figcaption>
</figure>

6-slot `packet_steps` 与 fixed 双槽递推不同。这里的连续 K panels 在一个 aggregate read 中计入共享 L2/HBM（避免每 step 再算相同 bytes）；`interval`、`latency`、`burst`、`mma` 用于计算本地 K 流。第 j 步只有 packet cadence 与 slot free 都满足才 ready；再同前一 MMA 完成 join。前 6 步按 burst 服务，后续 steady 可能更慢，因为 refill 与计算并发。代码仅在 $L\le5\min(C_b,C_s)$ 条件下使用 `stream_ns` 的 affine shortcut；否则逐步运行。trace 或短 K 则显式循环。这里精确性是**相对于这条 packet 递推**，不是硬件真实逐周期调度。

#### 3.4.2 真实生产配置复算：70 个 cluster、六权重图

实际 `production_gemm.json` 输入 M=1792,N=2560,K=5120、显式已知 NVJet leaf。$Q_M=7,Q_N=10,Q=70$，$S=80$，logical=issued=46,976,204,800 FLOPs，A requested=183,500,800 B，B requested=183,500,800 B（单次 geometry），输出 9,175,040 B。148 SM 下 cluster slot 上界为 74，本次 70 clusters，无额外几何 wave。

实际 CPU Reference latency=32.841252 µs（图协议的计时返回口径）。`traffic.read_bytes=4,404,019,200 B`，是当前执行窗口含预热、6 权重轮转的统计总和，不能拿它除以单次 32.84 µs 当带宽。`traffic.dram_fill_bytes=332,922,880 B`、`merged_bytes=2,052,587,520 B`、`hit_bytes=2,018,508,800 B`，三者在此统计下合计等于 read_bytes；输出 dirty 创建 110,100,480 B，same-key replacement 100,925,440 B，保留 9,175,040 B，未发生 HBM dirty writeback。`worker_phase_us.tensor` 是所有 worker 累计服务而非 wall time。实际 launch/retire 以及 `calls_us` 由 `invocations` 返回，重复图的统计与单次 geometry 必须分开。

对新的矩阵形状，只有 `dispatch.select` 支持的 recorded 或 observed leaf 才是有效预测；推断 route 是严格范围内的条件支持。没有匹配的 cuBLASLt kernel，不应该拿这条 6-stage 2CTA 配方假装预测真实库选核。原 V5 的通用候选搜索是历史方案，不作为当前实现。

#### 3.4.3 六槽 packet 递推的手算、闭式与共享队列 join

以下使用设备无关的教学参数：8 个 K steps、$L=0.30$ µs、$I=0.10$ µs、$C_b=0.20$ µs、$C_s=0.25$ µs，slot=6。初始 `free` 和 `end` 均为 0。每步取 packet cadence 与 slot release 的较晚者，然后加 ready 延迟；MMA 还必须等待前步完成。

| step | slot | issue | ready | MMA start | MMA done |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.00 | 0.30 | 0.30 | 0.50 |
| 1 | 1 | 0.10 | 0.40 | 0.50 | 0.70 |
| 2 | 2 | 0.20 | 0.50 | 0.70 | 0.90 |
| 3 | 3 | 0.30 | 0.60 | 0.90 | 1.10 |
| 4 | 4 | 0.40 | 0.70 | 1.10 | 1.30 |
| 5 | 5 | 0.50 | 0.80 | 1.30 | 1.50 |
| 6 | 0 | 0.60 | 0.90 | 1.50 | 1.75 |
| 7 | 1 | 0.70 | 1.00 | 1.75 | 2.00 |

逐步结果 $E=2.00$ µs；由于 $0.30\le5\min(0.20,0.25)=1.0$，可以用闭式：前 6 步结束 $E_0=0.3+5×0.2+0.2=1.50$ µs，随后 $E=\max(\max(1.50,0.3+6×0.1)+2×0.25,0.3+7×0.1+0.25)=2.00$ µs。若另假设 `dual_overlap`=0.8，则残余 stall=$0.2×2×0.10=0.04$ µs。假定真实 aggregate operand-ready（同一起始坐标）=1.90 µs，consumer 的最后一步还需 0.25，最后 done=$\max(2.04,1.90+0.25)=2.15$ µs。随后才开始 store/readout，设备级 store drain 有可能比 cluster release 更晚。该例区分了**局部 packet 节奏、共享访存实际 ready、refill exposed stall、cluster 生命周期、call 完成**五个量，避免用一次带宽相除替代整个时序。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="NVJet 的局部与全局完成约束" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>NVJet 的局部与全局完成约束</title><defs><marker id="gemm-20-fig1004a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">NVJet 的局部与全局完成约束</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">压缩 operand read</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">L2/HBM 共享队列</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">6-slot packet stream</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">局部 recurrence 或精确闭式</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Aggregate ready</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">最后 operand 就绪</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Local MMA end</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">burst + steady + overlap residual</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Final MMA join</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">max(end+stall, ready+last MMA)</text><rect x="24.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="248.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">TMEM / writeout</text><text x="248.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">cluster 可复用</text><rect x="488.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="712.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Device store drain</text><text x="712.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">enclosing call 不提前返回</text><path d="M248.0 107 V119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-20-fig1004a)"/><path d="M712.0 107 V119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-20-fig1004a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-20-fig1004a)"/><path d="M480.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H248.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-20-fig1004a)"/><path d="M480 285 H712.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-20-fig1004a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">示意；不是任意两个资源 service time 相加。</text></svg>
<figcaption>图 20　NVJet 的局部与全局完成约束</figcaption>
</figure>

### 3.5 低精度 Linear：统一 stage 构造、独立 roofs 与防重复

`low.py::schedule` 使用共同几何、`DeviceScaling` 与 profile。$a,w,o$ 分别包括 activation+scale、weight+scale、output。FP8/Block FP8 的 streaming miss 以工作集 $W_c=cw+a+o+2MK$ 计算：$\mu(c)=clip(2W_c/C_{L2}-1,0,1)$。NVFP4 使用不同 `nv_features`：$\mu=clip((cw+a+o)/C_{L2}-0.5,0,1)$。c=6 是计时协议不是硬件特征。`scaled_gemm` stage 同时比较 measured cohort lanes、HBM lower bound $(a+w+o)\mu/(BW_Hs_H)$、L2 lower bound $(a+w+o)/(BW_Ls_L)$、tensor floor $2Mp_np_k/P_{target}$。`activation_quant`、`input_pad`（NVFP4）、`scale_packing`（Deep）、`pad_zero/pad_copy`（FP8）、`gemm_setup`、`scaled_gemm`、`output_copy` 按存在条件顺序合成。

$$T_{low}=\sum_{stage}\max_{lane}t_{stage,lane}.$$

`runtime.graph` 为 stage lane 建独立 fixed slot domain；`_barriers` 快速等价求和（C++ optional）；`service_us` 是阶段 max，`lanes_us` 保留各 lane。它不是统一动态竞争：同一 core 内 roofs 竞争的是下界解释，而非真实排队。`opaque` 明示量化 kernel 与 prequantized GEMM pipeline；不能把额外 TMA/MMA/epilogue 加在该复合时长上。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" role="img" aria-label="图　低精度 Linear 的串行 stage 与并行 lane" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　低精度 Linear 的串行 stage 与并行 lane</title><defs><marker id="gemm-21-gglowa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　低精度 Linear 的串行 stage 与并行 lane</text>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-21-gglowa)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-21-gglowa)"/>
<path d="M480.0 303 V317.0 H170.7 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-21-gglowa)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-21-gglowa)"/>
<path d="M480.0 303 V317.0 H789.3 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-21-gglowa)"/>
<path d="M170.7 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-21-gglowa)"/>
<path d="M480.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-21-gglowa)"/>
<path d="M789.3 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#gemm-21-gglowa)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">activation quant</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">dynamic / grouped / FP4 swizzle</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">可选 pad / scale packing</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">仅相应 precision/route</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">GEMM setup</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">启动、首包等已校准项</text>
<rect x="24.0" y="331" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="170.7" y="356" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">cohort</text>
<text x="170.7" y="375" text-anchor="middle" font-size="11" fill="currentColor">测得 core 服务</text>
<rect x="333.3" y="331" width="293.3" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">memory roofs</text>
<text x="480.0" y="375" text-anchor="middle" font-size="11" fill="currentColor">L2 / HBM</text>
<rect x="642.7" y="331" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="789.3" y="356" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">tensor roof</text>
<text x="789.3" y="375" text-anchor="middle" font-size="11" fill="currentColor">padded FLOPs / target peak</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">max(lanes) → optional output copy</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">阶段串行；内部取最大；不重复收费</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">此路径是 isolated barrier model，非逐 tile native window</text></svg>
<figcaption>图 21　低精度 Linear 的串行 stage 与并行 lane。此路径是 isolated barrier model，非逐 tile native window</figcaption>
</figure>

#### 3.5.1 低精度的数值、物理存储和服务边界

量化表示一般可写 $x\approx s_x q_x$，实际 scaled MMA 的语义、scale dtype/粒度和物理 layout 依 kernel。Per-token FP8 A 用每行尺度，W 为预量化；Block FP8 常见 A 1×128、W 128×128 的量化块；DeepGEMM 路由将 FP32 scale 转换为 UE8M0 排列，权重 scale 展开布局导致 physical scale bytes 与逻辑 scale 个数不同。NVFP4 打包 E2M1 为半字节，按 16 个元素组配 E4M3 scale，并有 global scale；scale 的物理布局有 swizzle 对齐。当前代码通过 `linear_quantization` 和 `runtime.tensors` 明确区分逻辑 shape、storage shape、scale refs、global scale 与 scratch。个别 core traffic 近似不包含每次 global scale 的额外独立事务，不能将其解释为精确事务计数。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 600" role="img" aria-label="低精度 Linear 的完整计时边界" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>低精度 Linear 的完整计时边界</title><defs><marker id="gemm-22-fig11a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="598" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">低精度 Linear 的完整计时边界</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">BF16 activation</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">原始输入：M×K</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">预量化 weights</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">六个轮换权重对象 + scale</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">activation quant</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">reduce、scale、convert、pack；按实际路由</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">必要的 pad / scale packing</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">K/N 对齐、物理布局与 copy</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">gemm_setup</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">实测启动与配方相关 setup</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">scaled_gemm</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">measured cohort lanes 与 L2/HBM/Tensor floor 并行取 max</text><rect x="24.0" y="464" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="487" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">output_copy（条件）</text><text x="480.0" y="507" fill="currentColor" text-anchor="middle" font-size="12">只有存在 N padding 且协议需要才单列</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-22-fig11a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-22-fig11a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-22-fig11a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-22-fig11a)"/><path d="M480.0 439 V451 H480.0 V464" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-22-fig11a)"/><text x="480" y="584" font-size="11.8" text-anchor="middle" fill="currentColor">同一低精度 core 内部不可辨识的 MMA/copy/epilogue 不再另行叠加。</text></svg>
<figcaption>图 22　低精度 Linear 的完整计时边界</figcaption>
</figure>

低精度 `core_bytes` 是 activation+scale + 一份 weight+scale + padded output 的服务近似，和六份 weight allocated footprint 不同。以相同 shape 为例，六份权重轮换可能使 FP8 工作集溢出 L2，而 NVFP4 的更小 payload 与特殊 scale 却仍有部分 resident；这就是精度影响 cache locality 的机制。不能从 FP8/NVFP4 名义峰值比例直接推导 latency：输入仍是 BF16，需要动态量化，output 往往仍是 BF16，还有 scale pack、启动及读写。当前模型的 `issued_flops=None` 是主动保留未知，`padded_flops` 只描述对齐后的逻辑工作量。

#### 3.5.2 Stage DAG 如何求最终时间

`low.schedule` 返回 `stages={stage:{lane:us}}`。runtime 为各 stage 创建独立固定 domain，前一个 stage 的所有 lane 完成才允许下一个 stage 开始；并行 lanes 的结束时间最大值为该 stage finish。以 quant、setup、core、output copy 为例：

$$T_{end,q}=T_q,\quad T_{end,s}=T_q+T_s,\quad T_{end,c}=T_{end,s}+\max(T_{cohort},T_H,T_L,T_{floor}),\quad T_{linear}=T_{end,c}+T_{copy}.$$

真实库可能在 core 内有多种 pipeline，但模型只将独立测量到的部分建立为单独的 stage。`isolated.reference` 的 DAG 是真实软件执行契约，不是所有 lane 都在一个可竞争的共享硬件上求解；`exact_fast` 的拓扑 critical path 对已固定时长的 DAG 是等价计算。若想未来合并低精度与通信资源，必须辨识 core 内实际服务占用，并用可组合的 ResourceDemand 替代 opaque 服务，不能直接将 stage latency 当通用 work。

### 3.6 FP8：per-token 量化与五种 core family

`family`：M≤16 swap32；M=64 且 align(K,16)<4096 direct64；其余 M≤64 swap64；M≤256 direct128；否则 direct256。相应 `TILES` 为 (32,256,128,4)、(64,64,128,1)、(64,256,256,4)、(128,128,128,2)、(256,256,128,4)（tm,tn,bk,ctas）。$b=\lceil M/t_m\rceil\lceil p_n/t_n\rceil c$、$s=\lceil p_k/b_k\rceil$、$e=\max(0,b/SM-1)$、$v=(M+p_n)p_k/10^6$。`dynamic_features` $x=(1,s,e,es,v,\mu v,2Mp_n/10^6)$。`coeff` 来自隔离预量化/轮换服务；setup=$c_0/clock$，total 是各特征按时钟、per-SM tensor、local/HBM rate 比缩放后的 dot；`rotating_panel=max(0,total-setup)` 与 roofs 取 max。

量化 `activation.py::activation`：$z=\lceil K/1024\rceil$，first=launch+tile_us×($z-1_{M=1}$)（满足代码条件），尾部 waves=$\max(0,M/SM-1)$，extra=waves×(row_wave+z·tile_wave)。量化 bytes=$5MK+4M$，issue、L2、可能 HBM bounds 取 max；HBM 条件工作集 $3MK+4M>C_{L2}$。这是归档 kernel 的 first-wave 与 traffic 模型，不是把 absmax、scale、FP8 cast 每条指令拆开。FP8 若 K pad，另收 zero/copy；N pad 且 M>1 则收 output copy。

#### 3.6.1 Per-token quantization：从元素到 GPU service

对于每行，量化的数学操作一般包含 reduce absmax、求 scale、元素转换与写出。`activation` 将 per-token 工作表示为 $M$ groups，$E=MK$ 个输入元素、K 方向 $z=\lceil K/1024\rceil$ 迭代、每行 CTA 的第一波和额外波服务；归档探针的 issue 包含与这些实际动作相关的组合开销。它统计 5E+4M bytes，而 encoded storage 仅 E+4M bytes，两者差别是模型使用的多 pass/读写 traffic。L2 与 HBM floor 与 issue lane 取 max，不能把 reduce、cast 等再逐条计费。

#### 3.6.2 实际数值复算：M=128,N=4096,K=7168

选择 `direct128`，tile=128×128×128，cluster_ctas=2，$b=1\times32\times2=64$，$S=56$，$e=\max(64/148-1,0)=0$。A=917,504 B，activation scale=512 B，W=29,360,128 B、weight scale=4 B，O=1,048,576 B，core 总量 31,326,724 B。$v=(128+4096)7168/10^6=30.277632$，$2MN/10^6=1.048576$，六权重工作集触发 miss_fraction=1。因 M<SM，quant 无尾部 wave；z=7，实际量化 issue 4.657776 µs，L2 0.271251 µs，HBM floor 0（该 quant 工作集条件），最终 quant lane 4.657776 µs。

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| activation_quant | 4.657776 | quant=4.657776 |
| gemm_setup | 3.677517 | setup=3.677517 |
| scaled_gemm | 6.883048 | rotating_panel=6.883048; hbm=4.478700; l2=1.852079; tensor_floor=1.670265 |

因此 $T=4.657776+3.677517+\max(6.883048,4.478700,1.852079,1.670265)=15.218341$ µs。logical FLOPs=7,516,192,768，issued 未知。即便理论 Tensor floor 约 1.67 µs，测量的 rotating panel 复合服务与量化/启动远大于该下界。若只用名义 FP8 峰值作估算，无法解释这条 Linear 的耗时。

#### 3.6.3 逐 token FP8 的完整不对齐 shape 推导（真实 CPU 复算）

取 $M=20,N=250,K=130$、TN、library、precision=fp8。代码先将 $N,K$ 按 16 对齐为 $256,144$，M=20 选择 swap64：$t_M=64,t_N=256,b_K=256,c=4$，故 blocks=4，steps=1，额外波 $e=0$。逻辑 FLOPs=$2×20×250×130=1,300,000$，padded FLOPs=$2×20×256×144=1,474,560$。它们都不是观测的实际 SASS issued count。

A payload=2,880 B，A scales=80 B（20×4），B payload=36,864 B，B scale=4 B，BF16 padded O=10,240 B，总 core traffic proxy=50,068 B。六权重工作集=$6×36,868+2,960+10,240+5,200=239,608$ B；B200 发布配置下 streaming miss=0。core 特征 $x=(1,1,0,0,0.039744,0,0.01024)$。quant 对原始 $E=2,600$ 元素，量化 traffic=$5E+4M=13,080$ B，$z=1$，无 extra wave。K pad 触发 `pad_zero` 和 `pad_copy`，N pad 触发 `output_copy`；它们不是 scaled MMA 本身。

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| activation_quant | 2.077354 | quant=2.077354 |
| pad_zero | 1.642679 | copy=1.642679 |
| pad_copy | 1.615790 | copy=1.615790 |
| gemm_setup | 3.421465 | setup=3.421465 |
| scaled_gemm | 0.109449 | rotating_panel=0.109449; hbm=0.000000; l2=0.002960; tensor_floor=0.000328 |
| output_copy | 1.846267 | copy=1.846267 |

**合计：10.713005 µs。**
<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 353" role="img" aria-label="FP8 不对齐 shape 的各阶段耗时" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>FP8 不对齐 shape 的各阶段耗时</title><defs><marker id="gemm-23-fig1005a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="351" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">FP8 不对齐 shape 的各阶段耗时</text><text x="25" y="67" fill="currentColor" font-size="13">activation_quant</text><rect x="222" y="48" width="376.435" height="26" rx="3" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"/><text x="608.435" y="67" fill="currentColor" font-size="13">2.0774</text><text x="25" y="110" fill="currentColor" font-size="13">pad_zero</text><rect x="222" y="91" width="297.668" height="26" rx="3" fill="#16806f" fill-opacity=".55" stroke="#16806f"/><text x="529.668" y="110" fill="currentColor" font-size="13">1.6427</text><text x="25" y="153" fill="currentColor" font-size="13">pad_copy</text><rect x="222" y="134" width="292.796" height="26" rx="3" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"/><text x="524.796" y="153" fill="currentColor" font-size="13">1.6158</text><text x="25" y="196" fill="currentColor" font-size="13">gemm_setup</text><rect x="222" y="177" width="620.000" height="26" rx="3" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"/><text x="852.000" y="196" fill="currentColor" font-size="13">3.4215</text><text x="25" y="239" fill="currentColor" font-size="13">scaled_gemm</text><rect x="222" y="220" width="19.833" height="26" rx="3" fill="#708299" fill-opacity=".55" stroke="#708299"/><text x="251.833" y="239" fill="currentColor" font-size="13">0.1094</text><text x="25" y="282" fill="currentColor" font-size="13">output_copy</text><rect x="222" y="263" width="334.560" height="26" rx="3" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"/><text x="566.560" y="282" fill="currentColor" font-size="13">1.8463</text><text x="480" y="341" font-size="12" text-anchor="middle" fill="currentColor">发布 B200 profile 的 CPU reference 预测，单位 µs。</text></svg>
<figcaption>图 23　FP8 不对齐 shape 的各阶段耗时</figcaption>
</figure>

此例真正的决定项是多个短 kernel、对齐 copy 与 setup，而非逻辑 Tensor FLOPs。`rotating_panel=0.109449`、HBM=0、L2=0.002960、tensor_floor=0.000328 µs，共同进入同一 stage max。不能把四个 lane 相加。预测值是对已实现服务曲线的复算，不是该小 shape 的 GPU 实测精度证明。

### 3.7 Block FP8：分派、输入分组、预量化 GEMM

路由 `family`：N%64=K%128=0 选 deep；否则 N/K 都 16 对齐时 max(N,K)≤128 为 cutlass_scalar，否则 cutlass；其它仅 max(N,K)≤128 的 triton scalar broadcast fallback，超出拒绝。`block_features`：deep tm=min(128,max(16,next_power_of_two(M)))、tn=128；cutlass 从 tm=64/128/256 按 M/tiles 与 SM 选择，tn=128；其它 32×64。$w=\max(1,\lceil M/t_m\rceil\lceil N/t_n\rceil/SM)$，$s=\lceil K/128\rceil$，特征 $(1,s,w,ws,MK/10^6,NK/10^6,2MN/10^6,2MNK/10^9)$。hot=系数与缩放特征 dot；cold 增量=$c_{cold}(M+N)K\max(0,\mu(6)-\mu(1))/s_H$；core lane=`hot-setup+cold`。不将 cold bytes 再当独立时间串行收费；同 stage 加物理 floors。

量化分支：K>128 且 K%128=0 使用 `multigroup`，groups=$MK/128$、launches=1+1(M>1)，volume=原始输入+encoded bytes；按 groups/SM、elements/SM 算 reduction/conversion，L2/HBM lanes 同时取 max 后加 launch。短组或不整组 `activation()` 分 reduce、convert、transpose（M=1 且 K<128 fused；其它按真实分支），每个 kernel 用 first-wave + tail、traffic floors。deep scale pack 按 single/strided/aligned layout 的 surface/系数计算（`surface` 插值和边界外限制）。这些分支来自 `low.py`/`activation.py`；不能再按原 V5 一条量化拟合线解释全部 shape。

#### 3.7.1 Block FP8 的两种 scale 口径与路线为何不同

A 的每个 row 每 128 元素共享一个 scale；W 以二维块为逻辑 quantization 单元。对 $M=128,K=7168$，共有 7,168 个 A scale，FP32 中间态占 28,672 B；DeepGEMM 所用 `mn_major_int32` layout 打包后为 7,168 B，而实际 W scale 使用 expanded layout，归档 core 中每份为 229,376 B。不能直接拿 $\lceil N/128\rceil\lceil K/128\rceil\times4$ 当所有 backend 的物理 W scale。对 CUTLASS fallback，scale layout、conversion/transpose、core 的参数来源不同；shape 触发 route 后要重算全部几何和服务。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="Block FP8 分派与量化数据路径" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Block FP8 分派与量化数据路径</title><defs><marker id="gemm-24-fig12a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Block FP8 分派与量化数据路径</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Shape / alignment</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">N%64=0 且 K%128=0 → deep；其他按实际分支</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">DeepGEMM</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">group quant + packed scale</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">CUTLASS / small fallback</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">FP32 block scale / scalar broadcast</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Quant service</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">整组 K&gt;128：multigroup；否则 reduce/convert/transpose</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Core hot service + refill</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">按实际 route feature 与 cache 增量；独立 roofs</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">最终 stage join</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">只在 deep 单列 scale_packing</text><path d="M480.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-24-fig12a)"/><path d="M480 119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-24-fig12a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-24-fig12a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-24-fig12a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-24-fig12a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">路由来自代码条件与探针，不是任意 kernel 搜索。</text></svg>
<figcaption>图 24　Block FP8 分派与量化数据路径</figcaption>
</figure>

#### 3.7.2 实际数值复算：相同 M/N/K 的 Deep 路径

`fp8_block.json` 选择 deep。$B_M=128,B_N=128$，32 个输出 macro tiles，$w=\max(1,32/148)=1$，$S=56$。groups=7168，$\lceil7168/148\rceil=49$；quant 两次 launch，setup=3.547656 µs；reduction 1.226348、conversion 1.212270、L2 0.164427、HBM 0，故 quant=4.774003 µs。A storage=917,504+7,168 B，W=29,360,128+229,376 B，输出=1,048,576 B，总 core 31,562,752 B；miss=1。hot core coefficients 与 cold difference 是预量化探针约束，cold 增量只在六权重 miss 相对单权重增加时收费。

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| activation_quant | 4.774003 | quant=4.774003 |
| scale_packing | 1.881101 | pack=1.881101 |
| gemm_setup | 2.942067 | setup=2.942067 |
| scaled_gemm | 11.970593 | hot_plus_refill=11.970593; hbm=4.512444; l2=1.866033; tensor_floor=1.670265 |

$T=4.774003+1.881101+2.942067+11.970593=21.567764$ µs。相对于普通 FP8，逻辑 FLOPs 完全相同、名义低精度 Tensor floor 也相同，实际模型差异来自更复杂的 scale 处理与不同 backend/core 服务。需要指出当前跨卡 paired Block FP8 验证存在较高 absolute error（§4），不能把本案例的 source prediction 当 target 确定精度。若目标算子实际 backend 发生改变，必须重新测量/建立 route-specific 模型。

#### 3.7.3 DeepGEMM 的 scale packing 与三阶段独立计时

取 $M=20,N=256,K=256$，符合 deep route（N%64=0、K%128=0）。A 逻辑 FP8 payload=5,120 B，逻辑 FP32 activation scales=20×2×4=160 B；pack 后 `fp8_deep` 使用 $align(M,4)×align(\lceil K/128\rceil,4)=20×4=80$ B；B payload=65,536 B，B packed scales=$align(256,4)×align(256,512)/128=1,024$ B；O=10,240 B。A+B+O 物理核心共 82,000 B。这里逻辑 scale 的 160 B 与 pack 之后的 80 B 属于不同阶段，不能直接将二者都当同一个 GEMM input。

$t_M=32,t_N=128$，K steps=2，$waves=\max(1,2/148)=1$；hot feature vector $(1,2,1,2,0.00512,0.065536,0.01024,0.00262144)$。core 的非负系数 dot 拆出 setup，冷态增量为 $c_{cold}(M+N)K[\mu_6-\mu_1]_+/s_H$，此例两种 miss 都为 0。量化由 `multigroup` 计算：40 groups，两次 launch；实测参数映射后的 setup=3.547656 µs，reduction=0.025028、conversion=0.006843、L2=0.000918、HBM=0 µs，取最大 lane 后为 3.572683 µs。M%4=0 选 aligned packing；单独的 pack 服务只在 deep 执行。

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| activation_quant | 3.572683 | quant=3.572683 |
| scale_packing | 1.878573 | pack=1.878573 |
| gemm_setup | 2.942067 | setup=2.942067 |
| scaled_gemm | 0.187594 | hot_plus_refill=0.187594; hbm=0.000000; l2=0.004848; tensor_floor=0.000583 |

**合计：8.580917 µs。**

#### 3.7.4 Cutlass fallback 为什么不应沿用 DeepGEMM 的参数

另取 $M=20,N=80,K=160$，N/K 均对齐 16 但不满足 deep，且 K>128，因此选 cutlass 而非 cutlass_scalar。A scales=160 B，B scales=8 B；核心 19,368 B，无需 deep packing。量化走 padded group 路径，实际 CPU 结果为三段 reduce、convert、transpose，各 1.722667 µs，合计 5.168 µs。此时 K 不整除 128，不能用 `multigroup` 的整分组整数式来替代它。

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| activation_quant | 5.168000 | quant=5.168000 |
| gemm_setup | 2.599436 | setup=2.599436 |
| scaled_gemm | 2.143192 | hot_plus_refill=2.143192; hbm=0.000000; l2=0.001145; tensor_floor=0.000114 |

**合计：9.910628 µs。**
<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 224" role="img" aria-label="不同 block FP8 route 的模型阶段差异" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>不同 block FP8 route 的模型阶段差异</title><defs><marker id="gemm-25-fig1006a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="222" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">不同 block FP8 route 的模型阶段差异</text><text x="25" y="67" fill="currentColor" font-size="13">Deep quant</text><rect x="222" y="48" width="428.611" height="26" rx="3" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"/><text x="660.611" y="67" fill="currentColor" font-size="13">3.5727</text><text x="25" y="110" fill="currentColor" font-size="13">Deep packing</text><rect x="222" y="91" width="225.371" height="26" rx="3" fill="#16806f" fill-opacity=".55" stroke="#16806f"/><text x="457.371" y="110" fill="currentColor" font-size="13">1.8786</text><text x="25" y="153" fill="currentColor" font-size="13">CUTLASS quant</text><rect x="222" y="134" width="620.000" height="26" rx="3" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"/><text x="852.000" y="153" fill="currentColor" font-size="13">5.1680</text><text x="480" y="212" font-size="12" text-anchor="middle" fill="currentColor">两组不同 shape；展示 stage 边界差异，不作为后端速度对比。</text></svg>
<figcaption>图 25　不同 block FP8 route 的模型阶段差异</figcaption>
</figure>

### 3.8 NVFP4：量化、pad、core 双 lane 与输出拷贝

`family='cute'`；K%16=0，N/K pad 到 32。`quant_features=(1,M/1024,MK/10^6,max(0,2.5625MK-C_{L2})/10^6)`，对应 launch/local/HBM 比。若 K pad 则 `input_pad` 使用独立系数。令 $x=(1,p_k/1024,op_k/10^9,(a+w+o)/10^6,\mu w/10^6,o/10^6)$（$o$ 为 core output bytes），setup=$b_0/clock+x_1b_1/per\_sm$；MMA lane=$b_2x_2/s_T$；data lane=$b_3x_3/s_{local}+(b_4x_4+b_5x_5)/s_H$。与 HBM/L2/tensor floors 一起取 max；N pad 且 M>1 再用 output copy 系数。该实现没有给 NVFP4 每个 scale load、MMA 指令、SMEM/TMEM bank 建独立事件；不能把名义 FP4 4×BF16 当作预测倍数。

#### 3.8.1 NVFP4：为什么更低的 storage 仍可能有显著固定成本

E2M1 payload 只需要半字节，但每 16 元素 group 的 scale、实际 swizzle/packing、global scale 和 BF16 输出并没有按相同倍率缩小。`runtime.tensors` 构造 `sa/sw` 的 swizzle128×4、`global_a/global_w` 以及必要的 unpad/padded A scratch。对于 K%16 非零，不能建立完整 scale group，当前路径拒绝；K%32 非零但整 16 group，则先量化并对齐到 32，额外 pad copy；N%32 非零且 M>1 需要 output copy。若 M=1 特定协议可以保留 padded output storage 而不另收 copy，不能无条件计入。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="NVFP4 从 BF16 到 packed core 的三种数据对象" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>NVFP4 从 BF16 到 packed core 的三种数据对象</title><defs><marker id="gemm-26-fig13a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">NVFP4 从 BF16 到 packed core 的三种数据对象</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">BF16 input</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">2MK bytes</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">预量化 W</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">packed E2M1</text><rect x="24.0" y="132" width="293.3333333333333" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="170.66666666666666" y="155" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">FP4 payload</text><text x="170.66666666666666" y="175" fill="currentColor" text-anchor="middle" font-size="11">ceil storage / 2 bytes per element</text><rect x="333.3333333333333" y="132" width="293.3333333333333" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">E4M3 group scale</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="11">16 元素组，swizzle alignment</text><rect x="642.6666666666666" y="132" width="293.3333333333333" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="789.3333333333333" y="155" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Global scale</text><text x="789.3333333333333" y="175" fill="currentColor" text-anchor="middle" font-size="11">FP32 元数据</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">必要 K-pad</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">copy 独立收费，shape 合法性检查</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">GEMM core</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">MMA lane、data lane、独立 roofs</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">BF16 output</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">N-pad 及条件 output_copy</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H170.66666666666666 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-26-fig13a)"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-26-fig13a)"/><path d="M480 119 H789.3333333333333 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-26-fig13a)"/><path d="M170.66666666666666 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M789.3333333333333 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-26-fig13a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-26-fig13a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-26-fig13a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">scale 和 payload 由同一 scaled GEMM 消费；不虚构每个 scale 指令 latency。</text></svg>
<figcaption>图 26　NVFP4 从 BF16 到 packed core 的三种数据对象</figcaption>
</figure>

#### 3.8.2 实际数值复算：相同 M/N/K 的 NVFP4

A payload=458,752 B、A scale=57,344 B、W payload=14,680,064 B、W scale=1,835,008 B、O=1,048,576 B，合计 core operand 18,079,744 B。权重轮换工作集相比 FP8 小，当前 `nv_features` 得 miss_fraction=0.2588315，预计 DRAM bytes≈4,679,608 B（不是 counter）。模型量化与核心共用数值和存储 work，setup 使用 `core[0]` 和 K 相关 `core[1]`，不是零开销。

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| activation_quant | 2.091758 | quant=2.091758 |
| gemm_setup | 5.859623 | setup=5.859623 |
| scaled_gemm | 1.368333 | mma=1.303436; data=1.368333; hbm=0.669031; l2=1.068899; tensor_floor=0.835133 |

最终 $T=2.091758+5.859623+\max(1.303436,1.368333,0.669031,1.068899,0.835133)=9.319714$ µs。核心 data lane 略大于 MMA lane，整次 setup 却占比最高；这说明若只加速 Tensor Core，整体收益可能很有限。这里不据此认定所有 NVFP4 kernel 的真实瓶颈都是 setup；需结合目标 probe 和独立完整 kernel 观测验证。

#### 3.8.3 NVFP4 对齐、swizzled scale 和附加操作：逐项复算

取 $M=20,N=250,K=144$，K 整除16；核心 N/K 按32对齐为256/160。A payload=$20×160/2=1,600$ B，而 A scale 根据原始 K 的 swizzle storage，$align(20,128)×align(144,64)/16=1,536$ B。B payload=20,480 B，B scales=$align(256,128)×align(160,64)/16=3,072$ B；O=10,240 B，核心合计36,928 B。`geometry` 的 core bytes 口径不额外展开每个全局 scale 的读取事务；`quantization` 另有 global_bytes=4。注意 A 的 packed payload 已采用 padded K，而其 scale storage 来自原始量化问题。

六权重工作集=$6×23,552+3,136+10,240=154,688$ B。在冻结 B200 profile 下 $\mu=0$。核心特征为 $(1,0.15625,0.0016384,0.036928,0,0.01024)$。量化特征使用原始 $MK=2880$，$x_Q=(1,20/1024,0.00288,0)$。分别用 `services.quant`、`services.core`、`services.pad` 与 `services.copy` 的冻结系数映射；源设备的 scale ratio 为1。

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| activation_quant | 1.790377 | quant=1.790377 |
| input_pad | 3.967344 | copy=3.967344 |
| gemm_setup | 2.593614 | setup=2.593614 |
| scaled_gemm | 0.003249 | mma=0.000284; data=0.003249; hbm=0.000000; l2=0.002183; tensor_floor=0.000182 |
| output_copy | 2.935156 | copy=2.935156 |

**合计：11.289740 µs。**
<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 310" role="img" aria-label="NVFP4 小矩阵：对齐与转换可能超过核心" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>NVFP4 小矩阵：对齐与转换可能超过核心</title><defs><marker id="gemm-27-fig1007a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="308" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">NVFP4 小矩阵：对齐与转换可能超过核心</text><text x="25" y="67" fill="currentColor" font-size="13">activation_quant</text><rect x="222" y="48" width="279.793" height="26" rx="3" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"/><text x="511.793" y="67" fill="currentColor" font-size="13">1.7904</text><text x="25" y="110" fill="currentColor" font-size="13">input_pad</text><rect x="222" y="91" width="620.000" height="26" rx="3" fill="#16806f" fill-opacity=".55" stroke="#16806f"/><text x="852.000" y="110" fill="currentColor" font-size="13">3.9673</text><text x="25" y="153" fill="currentColor" font-size="13">gemm_setup</text><rect x="222" y="134" width="405.319" height="26" rx="3" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"/><text x="637.319" y="153" fill="currentColor" font-size="13">2.5936</text><text x="25" y="196" fill="currentColor" font-size="13">scaled_gemm</text><rect x="222" y="177" width="1.000" height="26" rx="3" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"/><text x="232.508" y="196" fill="currentColor" font-size="13">0.0032</text><text x="25" y="239" fill="currentColor" font-size="13">output_copy</text><rect x="222" y="220" width="458.694" height="26" rx="3" fill="#708299" fill-opacity=".55" stroke="#708299"/><text x="690.694" y="239" fill="currentColor" font-size="13">2.9352</text><text x="480" y="298" font-size="12" text-anchor="middle" fill="currentColor">发布 B200 profile 的 CPU reference 预测，单位 µs。</text></svg>
<figcaption>图 27　NVFP4 小矩阵：对齐与转换可能超过核心</figcaption>
</figure>

core lane 分别为 MMA=0.000284、data=0.003249、HBM=0、L2=0.002183、tensor_floor=0.000182 µs；取最大得到 0.003249 µs。大部分时间来自独立量化、pad、core setup 和 output copy，不能将 nominal FP4 计算峰值的提升直接映射成端到端 Linear 加速。FP8 例与此例 K 原值不同、route 与服务不同；即使输入 FLOPs 非常接近也不能当作严格同负载 GPU 性能对比。

### 3.9 共享投影服务：供 Attention 使用的不同 boundary

`gemm/recipes/sm100/projection.py::projection` 使用 `tiling.projection_work` 产生 tiles/issued/storage/scales；$a=\min(tiles,SM)$，tensor lane=$issued·SM/(aP)$，L2=$total/BW(a)$，HBM=$weight+scale$/BW(a)，pipeline=$K·step/clock$；fill+max(lanes)。可另生成 `role_quant`，当量化已经由上游融合则 `quantize=False`。MLA output fp8_block decode 特殊 streaming service；grouped head BMM 补 bmm_io。V4/V4.1 family 有 `grouped.py` 等独立 projection component 服务。它不直接调用 public `sim.gemm`，因此不误收六权重协议/量化两次。下面的投影子模型和计时边界给出完整解释；可独立阅读。

### 3.10 Projection、融合与普通 GEMM 的边界差异

Attention worker 的 input projection、MLA q_proj/output_proj、V4/V4.1 grouped projection 共享矩阵乘的 shape、scale 和 rate 工具，但测量边界不同：公开 `sim.gemm` 的 low precision 默认为动态量化 + 六权重轮转；module projection 则由上游提供特定 activation/quantization 状态和输出消费者。如果上游已经得到 FP8 activation，重复调用整次 low precision Linear 会重复支付 activation quant。若采用 MLA absorb 的 per-head BMM，head 是独立的 weight/计算组，不能把全部 head 当同一大权重 GEMM 或把单 head latency 乘 head 数。`projection.py`/`grouped.py` 对这种局部计算另行构造 geometry 与服务；共享的是原语证据与计算量单位，不是外层 library latency。

在 projection 中，$a=\min(Q_{tile},G)$ 近似活跃 SM 数，$P$ 是相应 precision 的设备级聚合服务率，则局部总 Tensor lane 采用 $F_{issued}G/(aP)$，这显式考虑并行度不足；如果 $a=G$，退化为 $F/P$。同样，L2 与 HBM 使用各自 rate 与相应 bytes；pipeline 相关启动/step 由已证实的 projection profile 给出。`role_quant` 是可选独立 stage；prequantized 情形关闭，以保证计时边界不重叠。后续若需要真正 fused GEMM-Softmax 或多个 kernel 共同竞争，应使用实际 operator-specific lowering，而非将 public latency 强行嵌入另一个内核。

#### 3.10.1 资源量、服务率与 bottleneck 的读法

同一个 projection 的模型至少要区分三个不同问题：(a) valid/issued 计算量比例；(b) 资源本地服务时长和并发度；(c) 最终暴露在 critical path 上的等待。以教学例 $F_{issued}=8×10^9$ FLOPs、设备聚合服务 $P=10^{15}$ FLOP/s、G=100、a=25 为例，纯 Tensor lane 为 $F G/(aP)=32$ µs，而不是 $F/P=8$ µs。若 a=100 则为 8 µs；若实际 memory lane=20 µs、fill=2 µs，projection 组合模型分别为 34 与 22 µs。该例只说明 projection 的独立服务近似；如果 a 随合法 tile 改变，实际 bytes、fill 和 issued work 也要重算。它不能替代 Native Window 中的 FIFO 与 worker admission 计算。

对某条路径做资源反事实时，先固定 recipe，再改变一个明确的 service parameter，定义 $E_r=-\ln(T'/T)/\ln(s_r)$（服务率乘 $s_r$）。这个局部弹性不等于直接测量 utilization。只有实际模板、计时边界和其它资源假设保持一致，才能解释该差异；native 与 isolated stage 的反事实深度不同，不能把相同的 `dominant` 标签当严格等价。

### 3.11 五条主路径的统一复算结果

以下是本次在 `/ArchSim` 根目录对仓库配置执行 `--solver reference` 的结果；只预测 CPU 模型，不重新测量 GPU。不同 shape/计时协议间不可直接对比速度。

| 仓库配置 | 模型边界 | latency_us | 逻辑 FLOPs | 实发 FLOPs/口径 |
| --- | --- | --- | --- | --- |
| gemm | fixed | 36.122789 | 536,870,912 | 4294967296 |
| production_gemm | library | 32.841252 | 46,976,204,800 | 46976204800 |
| fp8 | library | 15.218341 | 7,516,192,768 | 未知；另报 padded_flops |
| fp8_block | library | 21.567764 | 7,516,192,768 | 未知；另报 padded_flops |
| nvfp4 | library | 9.319714 | 7,516,192,768 | 未知；另报 padded_flops |

对于相同 M=128,N=4096,K=7168 的三种低精度 Linear，应首先比较 stage 组成，再解释 core 和 scale/miss 差异。对于 fixed 和 production 的流量，只能使用相同统计 scope；`work` 是每个问题的几何，`traffic` 可能含整个 Graph warmup/轮换，`resources.service_ns` 可能是多 worker 累计时长。用 `latency_us` 作为最终预测时，应核对 `boundary`, `selection`, `profile_hash`, `assumptions`, `coverage`。

## 4. Microbenchmark、求解器与实验验证

### 4.1 Profile 与关键参数来源

| 参数族 | 目录 / 实现 | 使用边界 |
|---|---|---|
| fixed ring tc/wait/issue/ready/refill | `common/fixed.json`、`calibration/sm100.py`、`microbench/primitives/sm100/fixed` | 模板、stage、编译 footprint；非通用指令 latency |
| L2/HBM/ingress/cache | common primitive components、固定/生产 probe | 聚合服务/sector；真实地址和 bank 非逐硬件 cache line |
| production BF16 ring/store | `common/production.json`、`routes.json`、production raw | NVJet 真实 leaf、Graph、packet/dual overlap、writeout |
| FP8/Block/NVFP4 coefficients | `harness/calibrate/sm100/gemm.py`、`data/raw/b200/gemm`、`gemm/*.json` | 量化、预量化核心、六权重轮转、pack/copy；非完整 GEMM 验证集 |
| shared projection | `services.json`、`microbench/recipes/gemm/projection` | 供 worker/family；NVFP4 独立 190 校准 shapes（归档协议） |

同一 profile 的 source/target 使用对应缩放字段；`low.schedule` 统计实际引用的 `parameter_keys`，包含 curve 点、系数与 bandwidth；不是按 operator 预设固定参数数。`harness.calibrate` 使用归档输入重建，`harness.validate.accuracy` 独立评分。真实新 kernel 的 route、precision/layout 与 Graph 协议不一致时不应只重拟合全局效率。

#### 4.1.1 参数生产的层级与实验协议

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="GEMM microbenchmark 到冻结 profile 的证据链" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>GEMM microbenchmark 到冻结 profile 的证据链</title><defs><marker id="gemm-28-fig14a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">GEMM microbenchmark 到冻结 profile 的证据链</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L0 primitives</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">memory、TMA、Tensor、scalar、TMEM、capacity</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L1 matched template</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">s2/s3 ring、first-ready、refill、readout、store</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L2 production probes</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">NVJet 双 CTA / low precision quant、pack、prequantized core</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Calibration / freeze</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">独立辨识、校验、hash、记录失败项</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Holdout</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">完整 fixed / production / Linear 只在独立样本上评估</text><path d="M480.0 107 V119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-28-fig14a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-28-fig14a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-28-fig14a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-28-fig14a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">注意 profile 中有直接测量、导入证据及复合拟合；不可统称全部为独立硬件常数。</text></svg>
<figcaption>图 28　GEMM microbenchmark 到冻结 profile 的证据链</figcaption>
</figure>

| 参数或证据 | 探针需固定/扫描 | 提取方法及作用域 | 当前源码/数据入口 |
|---|---|---|---|
| memory/transport rate | 同 packet、cache hot/streaming、outstanding、blocks、方向 | bytes / elapsed(ns)，多并发点曲线；全设备聚合 | `microbench/primitives/sm100/{memory,transport}.cu`、`calibration/sm100.py::stream/transports` |
| first ready | s2/s3、同 24,576 B/step、冷/热 | 入口到首个数据 ready 的 ns，包含 ring priming | `axes/first_ready.json` |
| Tensor 和 ring | 固定 compiled tile、MMA-only、copy-only、joint、steps/CTA | repeat 斜率、相同模板服务与等待；保持原测量 scope | `microbench/primitives/sm100/fixed`、`calibration/sm100.py::kernels` |
| store/readout | payload、有效 rows/cols、局部写服务、真实输出 | 独立写出与 TMEM 读出；避免把同一写出又算 HBM full write | `store_burst.cu`, `writeout.py` |
| production | 真实 NVJet leaf、cooperative CTA、6 slots、burst/steady | packet、ready、Tensor、writeout、overlap | `microbench/primitives/sm100/gemm`、`common/production.json` |
| dynamic FP8 | 量化、copy、预量化 core，1 与 6 权重 | 路由分组、相对最小二乘和曲线 | `microbench/recipes/gemm/{fp8,fp8_services,rotation}.py` |
| Block FP8 | deep/cutlass/triton、hot/cold、A scale 形态 | 独立 route hot fit、cold delta、pack surface | `block_services.py`、`data/raw/b200/gemm/probes` |
| NVFP4 | quant、input_pad、core_hot/core6、output_copy | 非负拟合与 core two-lane 正值搜索 | `nvfp4_services.py` |

采集原则：GPU 独占、固定或记录 clock/power，预编译、预分配、warmup 后再测；每次 probe 保留 workload、template、precision、时钟、layout、GPU event window、samples、compiled resources、counter scope。不要将 CPU enqueue、首次 JIT 和 GPU body 混入同一测量。硬件计数器另一次运行以避免 replay 扰动正常时间。对时延 $t(R)=a+R\ell$，一般可通过多点 slope 识别 $\ell$，但只有重复段不改变 cache/并发/依赖时才可将 slope 当作独立 service。对于 `copy-ready`，从完整 measured latency 中拆除已由共享 FIFO 收取的同一份服务需要匹配探针，当前 ring 的 floor 使用 max 而非再串行加一份同一 copy。

`arch_sim/calibration/sm100.py::transports` 实际按 `(transport,packet_bytes,outstanding,hot/stream)` 分组，`probe_blocks` 是实测横轴而非任意 outstanding count。训练点与 holdout 点显式检查，某个 tma.32768.q3 路径的失败初始曲线保留 audit，再使用 neighborhood 数据重建；不能在揭盲后把原失败点无标记地塞回训练。`stream` 使用 16/512 MiB 读写/copy 与 rotation 数据，单位由 byte/µs 转到 byte/ns。容量与 footprint 由 inventory/compile 报告约束；不是把 nominal L2 大小当直接预测命中率。

#### 4.1.2 低精度阶段参数的实际数学辨识

`harness/calibrate/sm100/gemm.py::nonnegative_fit` 将每个观测 $y_i$ 归一化，求解非负相对最小二乘：

$$\widehat c=\arg\min_{c\ge0}\sum_i\left(\frac{X_i c-y_i}{y_i}\right)^2.$$

实现将 $D_{ij}=X_{ij}/y_i$ 的列按二范数归一，初始化系数为零与 residual 全 1；逐列更新 $z_j' = \max(0,z_j + d_j^T r)$、$r\leftarrow r-(z_j'-z_j)d_j$，最多 5000 轮或最大变化小于 $10^{-10}$，最后恢复列尺度。该目标是相对误差平方，不是完整 kernel APE 的逐 case 拟合。`dynamic()` 从 `rotation.jsonl` 的 1/6 weight 预量化测量按 family 训练；N=3328/13568 留出。`block()` 由独立 hot samples 拟合不同 family，`i%10==4` 留出 hot fit；cold coefficient 取符合 size 范围的 positive `(cold_event−warm_event)/bytes` 中位数（这是另一辨识集合，不能笼统宣称所有留出都完全没参与任何参数生产）。`nv()` 过滤 N∈{4095,6144,3072,96} 的 holdout shapes。

NVFP4 的 `fit_core` 对 $\widehat y=X_{0:2}c_{0:2}+\max(X_2c_2,X_{3:}c_{3:})$ 优化 $\mathrm{mean}|\ln(\widehat y/y)|$，从正值种子开始，按 2、1.4、1.15、1.05、1.01 的倍率做坐标搜索。它辨识的是两个 lane 与启动/K pipeline 的组合服务，不是从实测直接恢复每个 MMA 或 load 的独立时延。预测时另以 Tensor/L2/HBM floors 约束，不能将 fit 的两个 lane 同时串行加上全部 floors。

**参数可辨识性**：多组特征可能高度相关，例如 K steps 与 tensor FLOPs、cold working set 与 W bytes；非负拟合只能约束系数为正，不能证明每个系数是唯一硬件参数。应当补充同工作量改变单一因素的 probes，并检查列相关性、残差和 held-out 结果。后续研究可用 $J_{ij}=\partial\widehat y_i/\partial\theta_j$ 的奇异值与协方差检查是否有足够独立观测。上述 J 分析是建议，并非当前已实现自动实验设计。

#### 4.1.3 Reference、exact_fast 与三种实际执行形态

`core/plan.py` 的 `EventSpec` 支持 service/access/claim/release/state/delay，显式 DAG 使用 common `Engine`；native 的 `TaskProviderSpec` 则展开为 `Windows`，只保持当前活跃 worker 的有界状态。低精度 `isolated.reference` 根据已计算的 `nodes=(key,ns,parents)` 构建独立 fixed_slots domain，并运行同一通用 Engine，快路径计算 $E_i=t_i+\max_{j\in pred(i)}E_j$。两者对相同节点拓扑和固定 duration 应等价。Native 的快速执行采用受条件约束的 stream/重复窗口及可选 C++ 后端；规则 pipeline 的压缩要求原状态、输入协议和依赖等价，不应把原 GEMM-V5 的双时钟 max-plus 当作现在的通用 fast。当前没有任意多 GEMM/Attention/MoE 调用的可共享完全展开 IR；不能将 stage max 当作跨算子竞争求解。

| 类型 | 正确性检验 | 可解释性限制 |
|---|---|---|
| explicit DAG | dependency、capacity、rate、state/charge 守恒 | 仅适用可显式 lower 的资源计划 |
| native windows | tile/K-step、placement、cache/FIFO、trace、cycle reuse parity | local phase 有复合参数；固定聚合速率而非任意动态仲裁 |
| isolated DAG | 节点依赖、lane max、critical path、边界一致 | 内部服务不可自由同其他 kernel 重叠 |

### 4.2 归档 B200 验证

| 分组 | 样本 | P50 APE | P90 APE |
|---|---:|---:|---:|
| fixed.gemm | 96 | 4.14% | 12.73% |
| linear.fp8 | 128 | 5.87% | 12.85% |
| linear.fp8_block | 128 | 8.12% | 20.59% |
| linear.nvfp4 | 128 | 10.72% | 22.04% |
| production.gemm | 310 | 9.20% | 22.09% |

归档另外给 activation quant 独立计时：confirmation 580 个整次 P50/P90=4.79/15.88%，对应量化 3.19/9.74%；aligned 48 个整次 4.44/15.34%，量化 3.44/9.62%。不能将阶段误差与完整 Linear 误差混用。各组目标 P50<15%、P90<30%。

| 分组 | 配对样本 | P50 APE | P90 APE |
|---|---:|---:|---:|
| bf16.gemm B200 | 70 | 5.68% | 15.18% |
| bf16.gemm B300 148 SM | 70 | 14.43% | 23.72% |
| bf16.gemm B300 148 SM 耗时比 | 70 | 8.49% | 13.67% |
| bf16.gemm B300 160 SM | 70 | 20.33% | 28.21% |
| bf16.gemm B300 160 SM 耗时比 | 70 | 10.43% | 20.71% |
| linear.fp8 B200 | 35742 | 10.30% | 35.31% |
| linear.fp8 B300 148 SM | 35742 | 8.92% | 27.95% |
| linear.fp8 B300 148 SM 耗时比 | 35742 | 3.99% | 14.80% |
| linear.fp8 B300 160 SM | 35742 | 10.44% | 29.29% |
| linear.fp8 B300 160 SM 耗时比 | 35742 | 5.52% | 15.88% |
| linear.fp8_block B200 | 35742 | 88.37% | 94.78% |
| linear.fp8_block B300 148 SM | 35742 | 88.81% | 94.99% |
| linear.fp8_block B300 148 SM 耗时比 | 35742 | 4.25% | 10.87% |
| linear.fp8_block B300 160 SM | 35742 | 88.82% | 94.91% |
| linear.fp8_block B300 160 SM 耗时比 | 35742 | 4.36% | 11.13% |
| linear.nvfp4 B200 | 35742 | 26.31% | 37.44% |
| linear.nvfp4 B300 148 SM | 35742 | 32.27% | 41.75% |
| linear.nvfp4 B300 148 SM 耗时比 | 35742 | 8.64% | 24.20% |
| linear.nvfp4 B300 160 SM | 35742 | 32.20% | 41.62% |
| linear.nvfp4 B300 160 SM 耗时比 | 35742 | 8.20% | 23.90% |

跨卡 paired 数据协议与本地六权重图不同。Block FP8 两卡绝对误差极高，ratio 小是共同偏差抵消；NVFP4 也有明显偏差；BF16 70 个匹配样本缺相同 kernel/graph 证据。以上来自 `reports/accuracy.md`、`reports/transfer.md`，不是此次新采样。

## 5. 跨芯片性能预测、复现与研究方向

### 5.1 迁移语义

固定/production 先核对目标 `resource_arch` 能力和 footprint；重新构造 grid、SM admission、cache/带宽、K ring；非通用 legal retune。`DeviceScaling.tensor_per_sm` 与 `clock` 分别表示 per-SM Tensor、per-SM scalar throughput proxy。低精度 `supply` 从目标 rate_key 的 precision peak 表读取，局部服务按 SM/clock/HBM 比及 shape 重算；不对整 kernel latency 统一缩放。B300 148/160 两场景，DV100P/DV105 假设沿用 SM100。BF16 route 不足可能 missing_evidence；无目标 GPU 实测时低/中/高是条件假设。

#### 5.1.1 资源映射如何影响不同路径

`DeviceScaling.between` 定义 $s_G=G_t/G_s$、$s_T=P_{BF16,t}/P_{BF16,s}$、$s_A=P_{scalar,t}/P_{scalar,s}$、$s_H=BW_{HBM,t}/BW_{HBM,base}$、$s_C=C_{L2,t}/C_{L2,s}$。`tensor_per_sm=s_T/s_G`，`clock=s_A/s_G` 是每 SM scalar throughput proxy，**不是测得的目标频率**。`low.supply` 使用 precision rates[target]，其 `tensor` 是该 precision 总峰值比；`local=s_G`（乘干预 factor），`hbm=s_H`，`clock` 在 core 中是 intervention factor，`quant_clock` 才为 per-SM scalar proxy×factor。它不等于完整物理 clock/voltage 模型，跨架构无法仅凭 nominal BF16 峰值推断 FP8 或 NVFP4。若 precision rate 缺失则应拒绝。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="跨芯片：源参数、目标约束与重新求解" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>跨芯片：源参数、目标约束与重新求解</title><defs><marker id="gemm-29-fig15a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">跨芯片：源参数、目标约束与重新求解</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">B200 profiles</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">模板服务、容量、packet、scoped coefficients</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Target device config</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">SM、precision peaks、HBM、L2、能力与假设</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Mapping / legality</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">检查 source recipe 是否可移植；明确未测字段</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">重新 Lower / Execute</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">更新 grid、cluster、footprint、cache、服务或 stage feature</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Conditional prediction</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">时延、流量、assumptions；实机后独立验证</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-29-fig15a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-29-fig15a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#gemm-29-fig15a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">不把整次 latency 统一乘算力或带宽比。</text></svg>
<figcaption>图 29　跨芯片：源参数、目标约束与重新求解</figcaption>
</figure>

固定/production 主要重新分配工作组和模拟实际访问，对 cache capacity 与 HBM rate 改动直接反映在队列与 fill。对于 FP8/Block FP8/NVFP4，则重新计算几何、工作集 miss、量化 wave、精度峰值 floor 和每项系数缩放，属于受限 stage-level transfer。目标实际 backend 不同或没有对应资源语义时，必须建立新 profile/recipe。不能因为目标硬件标记同属于 Blackwell-like 就自动假定支持 TMEM、TMA、2CTA 或 scaled MMA。

### 5.2 可复现调用

```bash
P=profiles/sm100/b200
python -m arch_sim.cli predict --problem configs/workloads/gemm.json --profile "$P/common/fixed.json" --solver reference
python -m arch_sim.cli predict --problem configs/workloads/production_gemm.json --profile "$P/common/production.json" --solver exact_fast
python -m arch_sim.cli predict --problem configs/workloads/fp8.json --profile "$P/gemm/fp8.json"
python -m arch_sim.cli predict --problem configs/workloads/fp8_block.json --profile "$P/gemm/fp8_block.json"
python -m arch_sim.cli predict --problem configs/workloads/nvfp4.json --profile "$P/gemm/nvfp4.json"
python -m arch_sim.cli predict-target --problem configs/workloads/fp8_block.json --source-profile "$P/gemm/fp8_block.json" --target b300_148 --scenario
```

```python
from arch_sim import ArchSim
s = ArchSim('b200')
latency_s = s.gemm(m=128,n=4096,k=7168,dtype='fp8')
```

固定 BF16 使用 `sim.latency(spec)` 或 full diagnostic API（`sim.gemm` 默认 library）。诊断区分 `selection=observed/recorded/inferred`、`work`、`traffic`、`resources.queue_ns`、`worker_phase_us`（支持路径）、`service_us`、`lanes_us` 与 `opaque`。`trace='full'` 对应参考求解，stage trace 仅是组合 stage graph；不能当真实硬件 timeline。Graph warmup 与 exact cycle reuse 使统计 scope 不同。源代码 trace/资源单位 ns，公开 latency µs，轻量秒；禁止再乘两次 SM 或做错单位换算。

#### 5.2.1 自研芯片的三个预测口径与可复现流程

| 口径 | 需要什么 | 当前 ArchSim 能做到什么 |
|---|---|---|
| Ported | 同一数值/合法模板、目标资源参数 | 已有同机制情景下重新求解；须保留 profile/target 假设 |
| Retuned | 目标合法 tile、stage、编译/dispatch 证据、候选集合 | 当前不提供所有 GEMM kernel 的自动选核；需新增受证据约束的候选体系 |
| Actual implementation | 自研编译器生成真实执行几何与 footprint、原语服务/时序 | 可通过明确 recipe/target profile 接入，未知 TMA/TMEM/指令语义不能伪造 |

执行顺序：从源 B200 profile 冻结 recipe 和 raw evidence；对目标硬件用真实设计数据设置 SM、精度峰值、L2/HBM、RF/SMEM/TMEM、合法指令及服务通路；目标无真机时以设计证据或时序 CModel/RTL 约束未知参数。功能性 CModel host wall-clock 不是芯片执行时延。运行 `predict-target --scenario` 得到条件估计；真机到来先独立盲验，再 few-shot 补测，分别报告。对改动资源 $x$ 的局部敏感度可用

$$E_x=-\frac{\ln T(x(1+\epsilon))-\ln T(x)}{\ln(1+\epsilon)}.$$

该式是实验定义；当前 `--sensitivity` 的具体干预由 recipe 实现，不能认为已对所有 capacity/clock 自动求导。连续 rate 适合局部扰动，SM/cluster/SMEM/route 为离散配置，应重新 lower 并扫描临界点。若用户只知道名义 HBM 或 BF16 峰值，不应发布伪精确百分比；明确 low/center/high 假设而非统计置信区间。

#### 5.2.2 验证与误差诊断的顺序

误差 $APE_i=100|\widehat T_i/T_i-1|$，同时报告 signed residual、绝对 µs、P50/P90 和覆盖率。短 kernel 启动成本比例大，绝对误差尤其重要。目标设备配对速度比 $R_i=T_{s,i}/T_{t,i}$ 的误差与两个绝对预测误差不同；例如两卡都低估 50%，ratio 可能恰好正确，不证明 absolute accuracy。分桶按 M/N/K、precision、route、cold/hot、boundary、SM/cluster、K tail 与 shape 对齐；不混合不同库、不同图或不同 quant 状态。

首先检查输入计时边界与真实 route（库是否真的选 NVJet、是否含 quant），再检查 geometry、padding、cluster、footprint 与 logical/issued bytes。对 fixed 检查 fill/writeback、L2 served、copy_wait 与 worker retire；对 low precision 检查 quant/pack/core lanes、miss proxy、padded shape 与数据路径。最后才重新辨识参数。仅用整体误差回填 `efficiency` 会把 cache、调度、同步、量化路径失配混到一起，降低目标迁移可信度。

### 5.3 下一步，区别于已完成实现

保持 NVJet/固定路径归档回归，研究是否可用同一动态 service runtime 统一 native windows 与显式 DAG，逐步将固定 `tc/wait/issue` 或低精度 cohort 拆成有证据的可共享服务；在相同逻辑 FLOPs 下以 tile/order/容量/并发干预验证等待与流量；扩展实际库 leaf catalog 时先补 footprint、instruction、layout、kernel route 与独立采样，不回到无限制最小值搜索；实现真实多算子/计算通信 overlap 需上层共同执行契约。原 V5 的双时钟/Max-plus 作为历史对照，不能直接声称已迁移。研究创新及专利尚需正式验证。

**源码核对索引：** `operators/gemm/recipes/sm100/{fixed,dispatch,low,activation,runtime,tiling,projection,grouped}.py`；`operators/common/recipes/sm100/{production,workers,program,matmul,tiles}.py`；`engine/windows.py`；`memory/panels.py`；`core/quantization.py`；`hardware/arch/sm100/allocation.py`；`fast/`；`harness/calibrate/sm100/gemm.py`；`reports/accuracy.md`。
