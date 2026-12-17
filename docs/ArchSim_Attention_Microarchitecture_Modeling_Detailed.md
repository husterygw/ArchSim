# ArchSim Attention — 微架构性能建模原理、仿真实现与跨芯片预测

> **Resource-Demand-Driven, State- and Precision-Aware Attention Microarchitecture Simulator**

<div class="meta-strip"><span>详细讲解版 · 2026-12-17</span><span>arch-sim 0.1.0</span><span>单 GPU / 单 rank</span></div>

**文档定位。** 本文取代上传的 `Attention_Sim_V3_Resource_Architecture_Upgrade(2).md` 作为当前实现说明；源码以此次 `ArchSim.rar` 解包后的 `ArchSim/` 为唯一事实基线，所有文件路径均相对该根目录；算子部分为便于阅读，`operators/`、`core/`、`engine/` 等短路径省略前缀 `arch_sim/`。归档 SHA-256：`937671fbf43a5a796ea39203e26cf1605bcf4188ba778768db32120a7d3f8467`。旧独立工程的设计、公式及数据仅用于解释历史演进，不当作当前接口或实测。文中“归档实测”指仓库 `data/raw` 和 `reports` 留存的结果；本次未重新采集 GPU 数据。标为研究方向的内容不是实现承诺。

**源码快照既有核对与验证（2026-12-17）。** 对解包源码进行 CPU 回归，`python -m harness.release` 校验通过（560 个文件）。在 Python 3.13.5 / NumPy 2.3.5 下执行 `ARCHSIM_DISABLE_NATIVE=1 python -m pytest -q`，214 passed、1 failed。失败项 `tests/release/test_release.py::test_offline_rebuild`：离线重建 31 个 profile/config 文件成功，但 `gemm/fp8.json` 和 `gemm/fp8_block.json` 的 core 拟合系数及相应 profile_id 与发布版存在微小数值差异；最大绝对系数差分别约为 1.01×10⁻¹⁵、7.82×10⁻¹⁴。尚未确认数值差异根因，不视为严格逐值重建通过，也未篡改原发布文件。此前源码对齐工作中的 CLI 与轻量 API 进行了 CPU 冒烟验证。本完整版另外从同一源码快照运行了 固定 Dense、DSA、worker、V4/V4.1、GDN/KDA 等 30 个仓库/单 tile Reference 调用（含不同边界）；正文中的新数值明确标为 CPU 模型结果。未构建或独立复验 C++ native backend，也未重新采集 GPU 参数或完整刷新归档误差报告。

**当前结论。** Attention 已集成 `arch_sim/operators/attention/`，不再有独立 `attention_sim` 的 V3 backend。固定 dense 与指定 DSA 走共享 native windows，页式 Dense/MLA worker 与 V4/V4.1/GDN/KDA 使用经校准的专用阶段图。家族状态、物理布局、projection 复用和 trace 已落实；所有 family 迁移到完全共享的 TC/SFU/Copy/L2/HBM 动态资源引擎并未完成。本文从可见集合、真实执行配方、物理访问、pipeline 到 state publication 逐一解释当前路径，不把旧设计中的新类型、方法和候选接口当成源码。

**阅读导引。** 本文采用统一的五章体系：第 1 章研究与技术定位；第 2 章总体架构、语义、物理几何、资源与执行契约；第 3 章完整模型推导；第 4 章源码、Microbenchmark、参数辨识与验证；第 5 章跨芯片映射、复现与研究方向。第 3 章先从 fixed Dense、DSA 的 tile/worker 事件开始，再逐条推导 paged Dense、MLA、V4、V4.1、GDN/KDA 的生产/状态模型。 每个核心子模型优先回答为什么建模、输入是什么、参数怎样得到、公式如何推导、执行依赖怎样求解，以及假设在哪些条件下成立。数值例明确区分人工教学值、冻结 profile CPU 模型输出与归档 GPU 实测；三者不可混用。

## 1. 相关研究、技术定位与创新空间

### 1.1 研究对照与创新候选

继承原研究线索，并补充核对部分论文及公开专利入口。以下是建模方法的技术对照，不是穷尽的学术查新、性能复现实验或正式专利权利要求比对。公开技术已经涵盖 tile DAG、IO-aware attention、online softmax、warp specialization、sparse attention 与 recurrent algorithms。不要将这些机制本身宣称为创新。

| 研究/开源方向 | 相关机制 | 差异化验证任务 |
|---|---|---|
| FlashAttention [1–4] | IO-aware tiling、并行划分、异步 MMA 与非对称计算资源 | 从真实 tile 执行重构 TC/SFU/片上搬运共享、buffer 与 barrier；独立服务参数预测资源失配 |
| FlashInfer [5] | paged/ragged、attention state 与 merge | 将逻辑 KV 与物理访问、页面版本及分层流量明确绑定 |
| DeepSeek MLA/DSA/V4 [6–9] | latent cache、全候选 indexer、压缩与稀疏 gather、跨层复用 | 在同一资源模型上对比 expanded/absorbed、indexer/main、压缩与窗口状态 |
| Kimi Linear/FlashKDA [10–11] | chunkwise delta、矩阵 recurrence | 用版本化 state dependency 复用底层资源原语，不将其强行转化为 Softmax |
| 原文研究线索：TileSight、GPU-Tile-Sim、Sim-FA、MLA hardware-centric study [12–15] | 通用 tile-centric simulation、Attention 微架构及 MLA 性能研究 | 以固定且可证实的 kernel 路径、跨家族 resource IR、目标硬件独立验证为对照 |

研究创新候选应具体到可实施机制：

- **状态与精度约束的统一物理 IR**：把 latent/KV alias、压缩条目可见性、index version 与 recurrent state 表达为执行依赖与物理访问；保证 valid/issued work、真实流量与状态版本守恒。
- **可辨识资源服务与混合竞争模型**：通过独占与混合 Microbench 区分 SFU、Tensor Core、TMA、L2/HBM 服务及复合原语覆盖，研究参数复用性与误差来源。
- **可迁移调度重构**：针对目标芯片的 ISA、资源容量、频率、cache/NoC 重新进行 admission 与 lowering，明确合法 fixed port、retuned 与 unsupported 的区别。
- **事件精确参考 + 可证实 fast 降阶**：规则流水线使用等价 Max-plus，复杂稀疏/状态边界使用事件求解，比较两者误差和仿真开销；对目标未知参数使用敏感性与实验信息价值选取下一轮测试。

以上均是候选研究方向，需通过消融、跨 GPU holdout 和正式专利权利要求对比证明价值，不能据此声称已经具备专利新颖性。

#### 1.1.1 GPU 性能建模与 Attention 专项研究

| 研究 | 主要机制 | 与当前 ArchSim Attention 的关系 |
|---|---|---|
| [Roofline](https://doi.org/10.1145/1498765.1498785)、[Accel-Sim](https://engineering.purdue.edu/tgrogers/publication/khairy-isca-2020/) | 资源上界；基于指令 trace 的可配置 GPU 仿真 | 前者作下界/基线，后者作细粒度对照。ArchSim 使用受验证 tile、panel、stage 服务降低仿真开销，不追求 SASS 功能/周期模拟。 |
| [Habitat](https://www.usenix.org/conference/atc21/presentation/yu)、[NeuSight](https://arxiv.org/abs/2407.13853) | wave/tile 级预测与跨设备泛化 | 验证相同资源预算下，显式可见集合、访问身份及 buffer 依赖能否改善新 context length、新 GQA 比例与新硬件预测。 |
| [TileSight](https://arxiv.org/abs/2607.22432)、[GPU-Tile-Sim](https://arxiv.org/abs/2607.11262) | Tile 资源需求、数据重用、图依赖；warp-level tile graph | 通用 tile DAG、资源/缓存建模本身已有先例。重点是稀疏 page identity、压缩发布、recurrent state 与多精度路径如何决定物理工作。 |
| [Microbenchmark-Driven Analytical Performance Modeling Across Modern GPU Architectures](https://arxiv.org/abs/2605.04178)、[ForeSight](https://arxiv.org/abs/2611.13762) | 实测 GPU 原语；区分固定与资源压力相关等待 | 对比 Copy/MMA/SFU/片上 handoff 的可辨识性、目标资源失配下重算等待。当前 ArchSim 没有实现 ForeSight 式硬件计数器恢复。 |
| [FlashAttention](https://arxiv.org/abs/2205.14135)、[FlashAttention-2](https://arxiv.org/abs/2307.08691)、[FlashAttention-3](https://arxiv.org/abs/2407.08608) | IO-aware tiling、并行化、异步流水线与 online softmax | 不 materialize 完整 score；建模 QK、PV 共享计算资源、统计依赖、K/V 预取和尾块。须使用真实 recipe，而非把不同版本视为相同实现。 |
| [FlashAttention-4](https://arxiv.org/abs/2603.05451) | 面向 Blackwell 的非对称硬件性能扩展，重新组织 softmax、访存与计算 | 即使 Tensor throughput 提高，SFU、片上搬运和同步也可能限制吞吐；验证精确干预下 bottleneck 转移。 |
| [Sim-FA](https://arxiv.org/abs/2605.00555) | 以细粒度观测及仿真分析 FlashAttention pipeline | 直接专项对照：native window 事件顺序和有效服务是否能预测流水停顿；比较所需观测量、仿真速度、保留的硬件细节。 |
| [FlashInfer](https://arxiv.org/abs/2501.01005)、[Recursive attention](https://docs.flashinfer.ai/tutorials/recursive_attention.html) | Paged/ragged kernel、attention state merge | 真实请求的页物理身份、split/merge 及 GQA pack 必须参与物理几何，不用平均序列长度代替。 |
| [DeepSeek-V2](https://arxiv.org/abs/2405.04434)、[Hardware-centric MLA analysis](https://arxiv.org/abs/2506.02523) | latent KV 压缩、MLA 执行的硬件与存储权衡 | Expanded 与 absorbed 的算术量、KV 物理存储、q_absorb/v_up 及投影边界不同；独立测 core 和 module。 |
| [DeepSeek-V3.2](https://arxiv.org/html/2512.02556v1)、[FlashMLA](https://github.com/DeepSeek-ai/FlashMLA) | DSA 全候选 indexer、Top-K、稀疏 latent gather | 同 Top-K 不保证相同访存，匹配有效索引与访问顺序；prepared DSA core 不包含完整 indexer。 |
| DeepSeek V4/V4.1（模型公开实现入口见 §5.3） | SWA、压缩 pool、候选与索引发布 | 分离 window、compressed main/index pool、Full/Reindex/Reuse 的状态与服务。不能由模型家族名称推断当前 kernel 支持域。 |
| [Kimi Linear](https://arxiv.org/abs/2510.26692)、[FlashKDA](https://github.com/MoonshotAI/FlashKDA)、[FLA](https://github.com/fla-org/flash-linear-attention) | chunkwise delta、gated state recurrence | 建立独立 recurrence、UT/solve、state propagation、checkpoint 语义，不能复用 softmax 可见 pair 作为工作量。 |

#### 1.1.2 公开专利的技术交集

| 公开文本 | 相关技术要素 | 对本工程的约束与研究问题 |
|---|---|---|
| [CN120448238B](https://patents.google.com/patent/CN120448238B/zh) | 芯片算子切分、分级带宽、计算核性能与搬运隐藏 | 分块、独立带宽与 overlap 本身不是新颖点；比较合法 Attention 任务、状态版本及共享服务的重求解机制。 |
| [CN121349818A](https://patents.google.com/patent/CN121349818A/zh) | GEMM 负载下的缓存、算术强度及性能预测 | Attention 中 QK/PV、projection 的分层流量和指令工作量与之交叉；需区分真实 page/region identity 和缓存加权近似。 |
| [US20240061972A1](https://patents.google.com/patent/US20240061972A1/en) | 源硬件 profile 及目标硬件预测 | 跨设备迁移已有先例，专项重点是精度、状态、合法配方和资源失配。 |
| [US20250342555A1](https://patents.google.com/patent/US20250342555A1/en) | 硬件感知的 Attention 工作分配 | 与 hardware-aware schedule 有交集；本项目预测指定路径，不等于发明实际动态 workload distribution 算法。 |

这只是公开技术要素的初步对照。A/A1/B 为公开文本标识，不认定当前权利有效性、保护范围、新颖性或 FTO。正式研究应对最终实现的权利要求特征、同族、引用关系及公开时间逐项核对。

#### 1.1.3 三条可验证的研究主线

**A. 状态与精度约束的 Attention 物理执行模型。** 同样的 context length 和 Top-K 可以具有不同的物理页、跨头共享、访问顺序以及 compressed pool 的状态。有效 pair、实际发射、每消费者请求、unique allocation 和 served traffic 必须分离。保留同一 logical workload，在固定有效索引/配方下改变物理 locality 或 graph padding，同时检验流量和 latency。对比 FlashAttention/FlashInfer、Sim-FA 与 TileSight 的适用粒度。

**B. 用匹配微基准识别共享与复合服务。** 例如固定 QK/PV 的指令几何及有效 score tile，单独测 SFU/ALU、TMA、TMEM handoff 和 joint pipeline；固定 DSA row set，仅改变排列、active clusters、cache 协议。若独立参数不可辨识，保留明确 scope 的复合服务。以误差、流量计数、暴露等待的方向与 held-out 一起验证，而非新增一个整体 efficiency 消除残差。

**C. 资源失配感知的目标重求解。** 在同一合法模板下改变 SM 数、HBM、L2 与 scalar/Tensor 相对能力，重新计算 tile/cluster、page 访问、split 与依赖；在目标配方改变时另做 retuned 实验。比较绝对延迟、瓶颈转换及配对速度比，不能只报告速度比。

| 验证假设 | 同口径对照/消融 | 最低证据 |
|---|---|---|
| 状态和访问身份提供额外预测能力 | 固定 logical FLOPs/Top-K；去掉物理 page、排序、压缩可见性 | work、L2/HBM、state version、latency 一起校验；同长度不自动共享 |
| 资源模型改善 pipeline 解释 | aggregate Roofline、独立阶段 max、去除 slot/ready 约束 | matched dependency trace、资源干预与新 shape holdout |
| 原语复用跨家族 | 不同路径独立拟合 vs 共享同机制服务与证据 | 同资源作用域、实验预算、precision/operand path；不将总 kernel time 当 primitive |
| 源目标重建可泛化 | 峰值比例、固定源效率/命中率、关闭目标几何重建 | 目标数据揭盲前冻结，独立 absolute APE 与 speedup error |

这些研究假设并不等于 ArchSim 已经完成全家族统一的物理资源求解或证明优于论文。当前资源窗口、stage graph 与版本化状态具有实现基础，下一步的验证需按支持域开展。

### 1.2 实际路径、profile 与边界

| 路径 | 入口 / profile | 当前粒度 |
|---|---|---|
| Fixed dense BF16 | `fixed.py::geometry`、`online.py::Dense` / `common/fixed.json` | contiguous causal，uniform batch，prefill/decode tile windows |
| Production DSA | `common/recipes/sm100/production.py::sparse`、`sparse.py::PhysicalSparse` / `common/production.json` | prepared first prompt，physical sparse row cluster，native windows |
| Dense paged worker | `worker.py::decode` / `attention/production.json` | BF16/FP8 KV，decode core/kv_update，校准 fork/join |
| MLA paged/expanded worker | `worker.py::{decode,expanded}` | absorbed BF16 decode core/kv_update；expanded prefill/chunk，core/forward_mha/kv_update 支持域不同 |
| MLA module | `worker.py::module` + GEMM projection | BF16、FP8 block、NVFP4 projection；实际模块边界与图协议 |
| V4 | `families/v4/` / `attention/layer.json` + `families.json` | SWA、CSA、HCA；core/indexer/compressor/module stage DAG |
| V4.1 | `families/v41/` / 同上 | MegaAttention、compressed pool、indexer/compressor、full/reindex/reuse/swa、swa_replay |
| GDN/KDA | `families/delta/` / 同上 | recurrent decode、chunk/prefill、module/speculative；FP32 state |

最外层 `ProblemSpec.kind='attention', precision='bf16'` 不等于所有内部计算和 KV 都是 BF16。`workload.kv_dtype, projection_dtype, prefill_compute_dtype, family, phase, execution` 表达不同路径，不能由名义 dtype 直接推断 MMA。`boundary` 从 outer spec 传入，core 不重复投影或 KV 更新；`module` 只覆盖已实现实际模块配方，不能将所有 prefill/chunk 都称为整层支持。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-label="图　Attention 家族与实际执行形态" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　Attention 家族与实际执行形态</title><defs><marker id="attention-1-atarcha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　Attention 家族与实际执行形态</text>
<path d="M132.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-1-atarcha)"/>
<path d="M364.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-1-atarcha)"/>
<path d="M596.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-1-atarcha)"/>
<path d="M828.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-1-atarcha)"/>
<path d="M480.0 209 V223.0 H248.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-1-atarcha)"/>
<path d="M480.0 209 V223.0 H712.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-1-atarcha)"/>
<path d="M248.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-1-atarcha)"/>
<path d="M712.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-1-atarcha)"/>
<rect x="24.0" y="49" width="216.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="132.0" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Fixed Dense</text>
<text x="132.0" y="93" text-anchor="middle" font-size="11" fill="currentColor">contiguous / causal</text>
<rect x="256.0" y="49" width="216.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="364.0" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Prepared DSA</text>
<text x="364.0" y="93" text-anchor="middle" font-size="11" fill="currentColor">FlashMLA sparse prefill</text>
<rect x="488.0" y="49" width="216.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="596.0" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Dense / MLA worker</text>
<text x="596.0" y="93" text-anchor="middle" font-size="11" fill="currentColor">paged / expanded / module</text>
<rect x="720.0" y="49" width="216.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="828.0" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">V4 / V4.1 / Delta</text>
<text x="828.0" y="93" text-anchor="middle" font-size="11" fill="currentColor">family + state</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">arch_sim.registry / recipe catalog</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">problem → geometry / boundary / profile</text>
<rect x="24.0" y="237" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="248.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Native Windows</text>
<text x="248.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">Dense / PhysicalSparse + Port / PanelStore</text>
<rect x="488.0" y="237" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="712.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Stage DAG</text>
<text x="712.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">Program / compile_work / family_state.bind</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">PredictionResult</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">work / traffic / timeline / StateDelta / evidence</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">固定与 DSA 共享 tile 运行底座；worker/family 并非全部共享动态 TC 仲裁</text></svg>
<figcaption>图 1　Attention 家族与实际执行形态。固定与 DSA 共享 tile 运行底座；worker/family 并非全部共享动态 TC 仲裁</figcaption>
</figure>

### 1.3 实际源码组织

```text
arch_sim/operators/attention/
  __init__.py, family_state.py, family_work.py, layouts.py, speculative.py
  recipes/sm100/
    fixed.py, online.py, sparse.py
    runtime.py, worker.py, worker_geometry.py
    family_runtime.py, critical.py, batch.py
    families/{compile,services,scan}.py
    families/v4/{decode,csa,csa_indexer,compressor,worker_module}.py
    families/v41/{decode,indexer,compressor,replay,resources,worker_module}.py
    families/delta/{recurrent,chunk,speculative,module,projection}.py
```

固定/DSA provider 由 `common/recipes/sm100/{production,program,workers}.py` 统一实例化 `Sequence/Kernel`；`engine/windows.py` 处理 admission、timer、L2/HBM queue、cache/retire；worker/家族使用 `isolated.py` 与公共 IR、GEMM projection。不存在原 V3 拟议的 `predict_v3`、统一 `SemanticPlan`/`KernelPlan` 公共接口；实际公共契约及各路径的实现粒度在下文完整说明。

## 2. 总体建模方案：数学、状态与执行架构

### 2.1 总体架构：统一底座、多种执行粒度

Attention 的特殊性在于数学运算不仅取决于 shape，还取决于状态可见性、索引集合、数据布局与实际访问路径。固定 Dense、DSA 的局部事件执行、生产 paged worker 和 V4/V4.1/Delta 的阶段图都从同一工程输入和结果接口进入，但**不能把统一 API 误称为全部路径共享同一套物理服务模型**。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 600" role="img" aria-label="Attention 在 ArchSim 中的总体建模架构" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Attention 在 ArchSim 中的总体建模架构</title><defs><marker id="attention-2-fig16a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="598" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Attention 在 ArchSim 中的总体建模架构</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L0 · Semantic workload</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">形状、数值语义、状态、计时边界</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L1 · Recipe &amp; physical geometry</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">真实模板 / route；逻辑工作量与实发工作量分离</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L2 · ExecutionPlan / WorkAmount</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">native provider 或组合 stage；tensor identity 与依赖</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L3 · Device / primitive profile</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">SM、容量、Tensor、Copy、L2/HBM；证据与单位</text><rect x="24.0" y="381" width="293.3333333333333" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="170.66666666666666" y="404" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Native Windows</text><text x="170.66666666666666" y="424" fill="currentColor" text-anchor="middle" font-size="11">Fixed Dense / prepared DSA</text><rect x="333.3333333333333" y="381" width="293.3333333333333" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Worker Program</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="11">Paged Dense / MLA / projections</text><rect x="642.6666666666666" y="381" width="293.3333333333333" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="789.3333333333333" y="404" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">State-aware Family DAG</text><text x="789.3333333333333" y="424" fill="currentColor" text-anchor="middle" font-size="11">V4 / V4.1 / GDN / KDA</text><rect x="24.0" y="464" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="487" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L5 · PredictionResult</text><text x="480.0" y="507" fill="currentColor" text-anchor="middle" font-size="12">latency、trace、traffic、state、coverage、profile hash</text><path d="M480.0 107 V119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-2-fig16a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-2-fig16a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-2-fig16a)"/><path d="M480.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 368 H170.66666666666666 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-2-fig16a)"/><path d="M480 368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-2-fig16a)"/><path d="M480 368 H789.3333333333333 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-2-fig16a)"/><path d="M170.66666666666666 439 V451 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480.0 439 V451 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M789.3333333333333 439 V451 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 451 H480.0 V464" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-2-fig16a)"/><text x="480" y="584" font-size="11.8" text-anchor="middle" fill="currentColor">L4 的不同求解粒度不能互换；所有路径使用共同的预测契约。</text></svg>
<figcaption>图 2　Attention 在 ArchSim 中的总体建模架构</figcaption>
</figure>

| 层 | 主要对象 | 建模职责 |
|---|---|---|
| L0 语义 | ProblemSpec、requests、family、boundary | 定义算法、精度、可见集合、逻辑 work 与状态消费 |
| L1 物理几何 | recipe、head pack、q/kv tiles、cluster、splits、page layout | 决定 kernel geometry、issued work、读写规模和合法性 |
| L2 计划与证据 | ExecutionPlan、TensorDesc、WorkAmount、TaskProviderSpec 或阶段 graph | 定义执行契约、物理 identity、资源或阶段需求；不把 opaque 段伪装成独立原语 |
| L3 设备服务 | DeviceSpec、profile、footprint、PanelStore、FIFO、scalar/tensor service | 容量、速率、ready floor、组合服务；native 和 stage 模型作用域有差异 |
| L4 求解 | Windows / Engine / isolated DAG | 事件准入、局部时钟、cache、queue 或 stage fork/join，得到实际模型 makespan |
| L5 结果与状态 | PredictionResult、StateDelta、versions、evidence | latency、traffic、trace、归档对照、状态发布；不实际更新上层 serving allocator |

### 2.2 离线证据与在线预测

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="Attention：离线证据与在线求解的联系" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Attention：离线证据与在线求解的联系</title><defs><marker id="attention-3-fig17a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Attention：离线证据与在线求解的联系</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Microbenchmark / counters</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">同模板、时钟、缓存与计时协议</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">ProblemSpec</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">合法 shape、precision、state、boundary</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">校准 / imported evidence</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">服务曲线、组合服务、容量、参数适用域</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Recipe lowering</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">tile、task、访问、执行依赖</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Profile + ExecutionPlan</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">由匹配的 device/profile 与实际计划构成输入</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Reference / exact_fast</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">同一抽象，按已证实的求解方式推进</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">预测、盲验与误差诊断</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">先校验 geometry / traffic，再校验 latency</text><path d="M248.0 107 V119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-3-fig17a)"/><path d="M712.0 107 V119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-3-fig17a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-3-fig17a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-3-fig17a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-3-fig17a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">冻结验证集不参与参数拟合；不把未测资源自动标为 measured。</text></svg>
<figcaption>图 3　Attention：离线证据与在线求解的联系</figcaption>
</figure>

离线工作是建立可重复的 GPU 计时、geometry 和资源服务证据，并冻结 source profile。在线执行不需要目标 GPU 当场运行：由真实 workload 生成合法 recipe，根据硬件与证据求解。以抽象数学式表示：

$$G=\operatorname{Lower}(W,S,R,H),\quad \widehat{T}=\operatorname{Solve}(G,\theta_H,S_{\rm cache}),\quad S'=\operatorname{Publish}(G,S).$$

这里 $S$ 是逻辑版本/可见状态，$S_{\rm cache}$ 是模型缓存初态，$R$ 为具体实现的配方而非模型名称。第三个函数只描述返回的 state delta/版本契约，不是执行真实浮点 Attention 得到新张量。Native 由 lazy worker 执行物理事件；worker/family 将测得的局部服务或几何推导需求组织为 stage DAG，通过 reference 或 fast 求关键路径。硬件 profile 不等价于整算子的 latency table。共享 GEMM projection 在明确 boundary 的条件下重用 shape、量化和服务；跨调用共享资源仍需要更深的 runtime 组合能力。

### 2.3 Causal/SWA/sparse：有效工作不是 issued work

请求 r 的历史 $p_r$、本步 $q_r$，第 j 个 token 位置 $t=p_r+j$。对集合型 Attention 的可见集合 $A_{r,h}(t)$，有效 pair $C=\sum_{r,j,h}|A_{r,h}(t)|$。普通 causal=$H_q\sum_r(q_r p_r+q_r(q_r+1)/2)$，SWA 使用 $\min(t,W)$，DSA/CSA 使用实际索引或明确的合成选择。有效 FLOPs=$2C(d_{qk}+d_v)$。Issued work 由 tile、padding、mask、head pack、cooperative 规则决定；不能用有效 FLOPs 直接当真实发射量。V4.1 的 graph padding 仍消耗 tile work，未必读额外真实 KV。Delta 不采用该 pair 公式。

Online softmax 数学维护每行 $(m,l,u)$：

$$m'=\max(m,\max s),\quad a=e^{m-m'},\quad P=e^{s-m'},\quad l'=al+\sum P,\quad u'=au+PV.$$

QK、online reduction、PV、accumulator 有数据依赖；split KV 还需稳定 merge。实现中 fixed `online.Dense` 用两个 score slot 和同一 tensor lane 保持 QK/PV 顺序，部分 scalar/SFU/同步为校准时长；worker 中这些可能融合为 `tensor_online` lane，不单独暴露。不要将两个独立 GEMM latency 相加，或者把 softmax 作为全局 $L×L$ materialization。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" role="img" aria-label="图　Attention tile 的数值依赖与物理资源" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　Attention tile 的数值依赖与物理资源</title><defs><marker id="attention-4-atqka" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　Attention tile 的数值依赖与物理资源</text>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-4-atqka)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-4-atqka)"/>
<path d="M480.0 303 V317.0 H712.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-4-atqka)"/>
<path d="M248.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-4-atqka)"/>
<path d="M712.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-4-atqka)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Q resident / K load</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">request / head / page / slot</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">QK</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">Tensor lane</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Score handoff / statistics</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">TMEM / ALU / SFU / reduce；m,l</text>
<rect x="24.0" y="331" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">V load</text>
<text x="248.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">与 K/QK 交错；共享 memory</text>
<rect x="488.0" y="331" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="712.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">PV / accumulator</text>
<text x="712.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">同一 tensor lane，等待 P/V</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">O / LSE / merge</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">最后依赖；buffer 释放</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">数学依赖共通；具体 credit、lane 与 merge 由 recipe 决定</text></svg>
<figcaption>图 4　Attention tile 的数值依赖与物理资源。数学依赖共通；具体 credit、lane 与 merge 由 recipe 决定</figcaption>
</figure>

#### 2.3.1 从 MHA 到 GQA、MQA 与滑动窗口

标准单头计算为 $S=QK^T/\sqrt{d}$、$O=\operatorname{softmax}(S+M)V$，$M$ 为 causal/sparse mask。MHA 中 $H_q=H_{kv}$；GQA 在每组 $g=H_q/H_{kv}$ 个 query heads 之间共享 KV；MQA 是 $H_{kv}=1$ 的特例。单个 KV head 的物理 identity 可与多个 Q head 关联，但只有真实 kernel pack/片上复用才减少下游请求。SWA 的可见域仅为末尾 $\min(W,t)$ 个位置；窗口状态的物理 ring wrap 可能改变 page/sector 分布，即使数学可见数不变。Sparse attention 的有效集合必须来自合法选中 indices，不能用 topk 代表真实地址。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="MHA、GQA 与逻辑/物理复用的区别" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>MHA、GQA 与逻辑/物理复用的区别</title><defs><marker id="attention-5-fig18a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">MHA、GQA 与逻辑/物理复用的区别</text><rect x="24.0" y="49" width="293.3333333333333" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="170.66666666666666" y="72" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">MHA</text><text x="170.66666666666666" y="92" fill="currentColor" text-anchor="middle" font-size="11">Q0→KV0、Q1→KV1</text><rect x="333.3333333333333" y="49" width="293.3333333333333" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">GQA</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="11">Q0…Q3→KV0</text><rect x="642.6666666666666" y="49" width="293.3333333333333" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="789.3333333333333" y="72" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">MQA</text><text x="789.3333333333333" y="92" fill="currentColor" text-anchor="middle" font-size="11">所有 Q head→KV0</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Mathematical work</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">每个 Q head 的实际可见 key/value pair</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Physical lowering</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">per-head tile 或 grouped head pack；page / row identity</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Memory requests</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">不同 consumer 的 L2 请求；按 cache 模型得到 HBM fill</text><path d="M170.66666666666666 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M789.3333333333333 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-5-fig18a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-5-fig18a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-5-fig18a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">共享逻辑 KV 不等于每个 kernel 都实现同等片上复用。</text></svg>
<figcaption>图 5　MHA、GQA 与逻辑/物理复用的区别</figcaption>
</figure>

#### 2.3.2 稳定 online softmax 与 split-KV merge

对于两个分片 A、B，各自有 $(m_a,l_a,u_a)$ 和 $(m_b,l_b,u_b)$（$u$ 为未除以归一化和的加权 V）。合并时

$$m=\max(m_a,m_b),\quad l=e^{m_a-m}l_a+e^{m_b-m}l_b,\quad u=e^{m_a-m}u_a+e^{m_b-m}u_b,\quad O=u/l.$$

每片可以独立计算，而最终必须等各片 partial ready；split 数提高并行度，却增加 partial accumulator、LSE、归约、launch/同步。当前 fixed Dense 不支持 split-KV；paged worker、V4 split 路径按实测配方估计其额外依赖。不能仅以 split 数整除原时延。

#### 2.3.3 资源需求与性能下界

设同一资源域内工作量为 $W_r$、有证据的最大供给为 $C_r$，则 $T\ge\max_r W_r/C_r$，并有依赖链下界。这不是总 latency 的充分条件：score slot 未释放或 V 尚未 ready 时，TC 即使空闲也不能推进相应 PV；SMEM/TMEM capacity 会限制驻留；多个 workgroup 同时访问 L2/HBM 会竞争。对校准 proxy、工作集 miss 模型等非严格上界，不能宣称数学下界成立。模型内部时间单位需统一（native ns、部分 stage µs），绝不能用整卡峰值计算一个 tile 再乘 SM 数两次。

#### 2.3.4 Online softmax 为什么不能拆成两个独立 GEMM：一次完整手算

为理解 state 更新，取一个 query head、$d_v=1$，忽略实际 QK 点积生成步骤，令两批 score 分别为 $s_0=(0,\ln2)$ 与 $s_1=(\ln4)$，对应 value=(1,3) 与 (5)。首块初态 $m=-\infty,l=u=0$，新 max=$\ln2$，权重=(0.5,1)，$l=1.5,u=0.5×1+1×3=3.5$。第二块 max 升为 $\ln4$，旧状态必须 rescale $a=e^{\ln2-\ln4}=0.5$；新权重1，故 $l'=0.5×1.5+1=1.75$，$u'=0.5×3.5+5=6.75$，结果 $o=6.75/1.75=27/7$。直接全量 softmax 给出 $(1×1+2×3+4×5)/(1+2+4)=27/7$，完全一致。若第二块只累加 PV 而没有 rescale，结果会错误。

对 split-KV 的两个 partial，若分别输出 $(m_i,l_i,u_i)$，merge 同样先求 $m=\max_i m_i$，$l=\sum_i e^{m_i-m}l_i$、$u=\sum_i e^{m_i-m}u_i$。若 partial 输出已经归一化为 $o_i=u_i/l_i$，则合并需要相应 LSE 或 $l_i$，不是直接对 $o_i$ 求平均。实际 Fixed Dense 的 QK、online scalar、PV、slot 生命周期包含此依赖；部分生产 worker 的 `tensor_online` 已涵盖这些动作，不能再次附加独立 Softmax service。下图以数学状态为主，不宣称当前模型真的运行这三个 score 的数值 attention（它预测工作量和时间，不计算真实 tensor 值）。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="Online softmax 的状态与数据依赖" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Online softmax 的状态与数据依赖</title><defs><marker id="attention-6-fig1011a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Online softmax 的状态与数据依赖</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">K/V tile 0</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">scores=(0, ln2)，values=(1,3)</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">K/V tile 1</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">scores=(ln4)，value=5</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">State 0</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">m=ln2, l=1.5, u=3.5</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">New scores</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">m′=ln4，P=1</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Rescale + merge</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">α=0.5；l′=1.75；u′=6.75</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Final normalized output</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">u′/l′=27/7；无需 materialize 全 score matrix</text><path d="M248.0 107 V119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-6-fig1011a)"/><path d="M712.0 107 V119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-6-fig1011a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-6-fig1011a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-6-fig1011a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">数学教学例；真实 kernel 的 buffer/warp 映射与服务参数由配方决定。</text></svg>
<figcaption>图 6　Online softmax 的状态与数据依赖</figcaption>
</figure>

### 2.4 State vs cache vs layout

`TensorRef` 分配 identity 与 version；family 的 `family_state.bind` 生成初始状态 TensorDesc、read、publish、commit 及后续消费依赖，`family_work.accounting/traffic` 汇总有效工作、allocated bytes、requested bytes 等。Native `PanelStore` 用 request/head/row/latent keys（加 bank）模拟 cache；worker 以显式页 ID 或合成页统计 unique count；family 多为 sector/pool footprint 和服务量，不与 `PanelStore` 共享实时 cache。相同长度不代表共享物理页；显式 state version 与物理 L2 hit 不是同一个事实。

| 口径 | 举例 | 当前实现来源 |
|---|---|---|
| logical work | causal pairs，QK/PV FLOP，Delta recurrence FLOP | geometry / family_work |
| physical issued | padded tile/graph，mask，cooperative | fixed/sparse/worker_geometry/family geometry |
| allocation | KV/latent/state 容量，scale、workspace、权重 | TensorDesc、layouts、memory checks |
| requested / unique | 每消费者实际请求或去重物理页/sector | Port / worker / family 统计 |
| DRAM/L2 served | native FIFO fill/store/evict；stage 路径估算 traffic | PanelStore 或已校准 aggregate model |

例如 causal decode B=1,Q=1,L=4096,Hq=32,Hkv=8,D=128,BF16：有效 pairs=131072，QK+PV 67,108,864 FLOPs；唯一 K/V payload=$8×4096×512=16$ MiB。若 4 Q heads 各读一次同 KV，则 L2 请求可达 64 MiB；若合并为 KV head group，复用会减少请求。实际 fixed decode 的 `heads=Hkv`、bq=128/bk=64，issued 几何另算。这个手算只解释数学与逻辑数据，不是 benchmark 结果。

#### 2.4.1 地址、版本、缓存是三套状态

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="Attention 的状态与数据路径" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Attention 的状态与数据路径</title><defs><marker id="attention-7-fig19a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Attention 的状态与数据路径</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Logical state</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">request、position、main/index/conv/recurrent version</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Storage layout</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">dtype、page table、allocation、scale、alias</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Visible set / physical mapping</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">合法 token / sparse selection → physical object / offset</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Read requests</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">每 CTA、head、tile 或 sector；记录 unique 与重复</text><rect x="24.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="248.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Native PanelStore</text><text x="248.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">hit、pending fill、dirty、FIFO</text><rect x="488.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="712.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Stage-model traffic</text><text x="712.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">page/sector footprint、曲线、复合 ready</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Completion &amp; publication</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">state read / pending / commit；更新结果版本</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-7-fig19a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-7-fig19a)"/><path d="M480.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H248.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-7-fig19a)"/><path d="M480 285 H712.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-7-fig19a)"/><path d="M248.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-7-fig19a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">Stage-model traffic 不是逐请求共享 L2 的实际事件日志。</text></svg>
<figcaption>图 7　Attention 的状态与数据路径</figcaption>
</figure>

在 native path，若两个消费者请求相同 physical key 且首次读取仍在途，后一个可能挂在同一 fill；否则需重新产生 miss。逻辑 state 版本更新不是必然增加物理内存分配或清空整个缓存。生产 worker 的合成页只用于指定 locality 协议；显式物理页允许按规则统计 unique，而逻辑 append 的合法性仍必须独立校验。压缩 state 的主 cache 与 index cache 可拥有不同 epoch；speculative state 的私有 checkpoint 在 accepted prefix 明确前不可成为 canonical state。

#### 2.4.2 精度和布局

| 路径 | 存储/数值区别 | 需要计入的服务 |
|---|---|---|
| Fixed dense | BF16 Q/K/V/O，FP32/模板特定的累加与统计 | Q/K/V panel、TC、ALU/SFU、TMEM/slot、输出 |
| Dense worker BF16/FP8 KV | 2/1 B per element；KV dtype 独立于 outer spec | page allocation、append/update、KV 读入、实际 kernel pipe/merge |
| MLA absorbed | 576 维 latent（512 latent + 64 RoPE），V 为 512 latent | latent 共享；q_absorb、q_prepare、v_up 与 core 分边界 |
| MLA expanded | 展开 K/V 与 latent cache 不同，BF16/FP8 compute 有专用 route | gather/dequant、KV projection、concat、current/history attention、merge |
| V4/V4.1 | 分别按各自 SWA/压缩/index record 格式与 scales | compressed visible range、sector、mapping、store/publish；不得互换布局 |
| GDN/KDA | FP32 matrix state、输入/输出 projection 及卷积历史 | recurrent/chunk、state I/O、gating、private draft slots |

具体 record/scale 几何在各家族章节给出；例如 FP8 KV 不是 FP8 MMA 的充分条件，packed weight 也不保证整个 module 用 FP4 TC。对压缩记录，payload、padding、page allocation、读取事务是不同单位。

### 2.5 输入边界与状态生命周期

`core` 只算 prepared core；`kv_update` 写入；`forward_mha` 可包含 expanded gather/projection 等子路径；`module` 由已验证实际配方决定整层边界。V4/V4.1 的 `compressor/indexer/swa_replay` 是各自独立计时契约。Dense/MLA worker 只接受 uniform request shape、特定页大小/头几何/TP1、图 cap；不对变长输入取均值。DSA explicit `page_table/selected_ids` 需校验 causality、唯一性、padding 与物理 alias。GDN/KDA 的 speculative q>1 是 verify，状态更新不能直接当 prefill。

## 3. Attention 核心子模型、参数与完整仿真求解

### 3.1 Fixed Dense BF16 geometry

`fixed.py::geometry` 仅 contiguous causal、Dqk=Dv=128、BF16、split_kv=1、无 window、uniform lengths；`auto_fixed` 新 token=1 选 decode，否则 prefill，decode 要求 Hq/Hkv≤32。`cache=warm/cold`。Prefill tile `(bq,bk)=(256,128)`，每 Q head 一组；decode `(128,64)`，每 KV head 一组。设 $L_j=p+\min(q_0+b_q,q)$，$S_j=\lceil L_j/b_k\rceil$，`heads=Hq` 或 `Hkv`。

$$F_{issued}=B\cdot heads\sum_j S_j\cdot2b_qb_k\cdot256,$$
$$B_{KV,req}=B\cdot heads\cdot512\sum_j \min(p+q,S_jb_k),\quad B_{KV,uniq}=B H_{kv}(p+q)512.$$

`kv_requested_bytes` 是 geometry payload，后续 panel 读取、事务和 cache 另计；allocated/requested 不等于 HBM。`online.Dense.tiles` 构造 request/head/q-tile、K steps；`region` 将 prefill Q head 按 group 映射 KV head，K/V 各 256 B/token。`warm` 用相同 visitor 对 Q/K/V prime；不像旧固定模型只统计 wave HBM floor。每 workgroup 一个 SM；admission 由 `Windows` 管理，容量由 footprint 查验。

#### 3.1.1 Q/K tile 与 causal 边界的具体计数

以实际小例 q=129,p=0,Hq=Hkv=1,D=128 为例，prefill 只需一个 Q tile，却有两个 K tiles。第一块含 128×129/2+128=8384 个可见 pair（第 129 行仍读取前 128 个 key），第二块只有第 129 个 query 的对角 pair；整个有效三角区域为 $129\times130/2=8385$。两次物理 QK/PV 按完整 bq=256、bk=128 的几何发射（模型记录为 issued FLOP）。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="Fixed causal Attention 的有效与发射几何" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Fixed causal Attention 的有效与发射几何</title><defs><marker id="attention-8-fig20a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Fixed causal Attention 的有效与发射几何</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Logical requests</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">q=129，past=0，1 query / KV head</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Q tile</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">物理 bq=256，有效 129 rows</text><rect x="24.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="248.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">K/V tile 0</text><text x="248.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">128 valid rows，causal 可见集合</text><rect x="488.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="712.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">K/V tile 1</text><text x="712.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">1 valid row；其余 padding</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Issued tensor work</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">2 steps × QK/PV，按 256×128×128</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Online statistics</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">只合并可见分数；输出仅有效 Q rows</text><path d="M480.0 107 V119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-8-fig20a)"/><path d="M480.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H248.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-8-fig20a)"/><path d="M480 202 H712.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-8-fig20a)"/><path d="M248.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-8-fig20a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-8-fig20a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">图为实际模板几何；不把无效 padding 当作等量 HBM payload。</text></svg>
<figcaption>图 8　Fixed causal Attention 的有效与发射几何</figcaption>
</figure>

| 项 | 算法/数值 |
|---|---:|
| 有效 pair | 8385 |
| Logical FLOPs | 8385×512 = 4,293,120 |
| Issued FLOPs | 2×2×256×128×256 = 33,554,432 |
| Q 与 O | 各 129×256 = 33,024 B |
| Unique/req KV | 129×512 = 66,048 B |
| Workgroup | 1 CTA；2 KV steps |

同一个 q=129 若改成 GQA，会改变 Q heads、KV group 与请求量；若改 decode 路由，bq/bk、packet credit 与在线服务的有效元素数也变化。不能仅通过逻辑 FLOPs 比例预测另一路径的时延。

### 3.2 Fixed Dense pipeline：copy credits、score slots 与共享 tensor

`online.py::Dense.execute`：decode 初次投递最多 8 个 packet，顺序 K0，K1,V0，K2,V1，...，Vlast；prefill 初投 3 个 packet，顺序 K0,V0,K1,V1...。`refill` 向 `Port.read` 提交 region，再取数据与 ready floor 最大值。Q ready 是整个 tile gate。MMA per QK/PV step=$tc\_ns×(2b_qb_k128/1048576)$；statistics：TMEM barrier→ALU=$elements×3×alu\_ns$→SFU=$elements×exp2\_ns$→剩余 reduction=`max(0,online-exp-alu)`→TMEM handoff。`elements=(Hq/Hkv if decode else bq)×bk`；decode wide online 随 log2(head ratio) 插值。Prefill 在 pipeline 协议下有 occupancy 相关 pressure 与长短 CTA 混合 skew 项。这是匹配 probe 的条件服务，不表示实际 warp scheduler 精确行为。

循环第 i 次先 QK_i（依赖 K_i 与 score slot i%2 的前次释放），触发 score；随后若 i>0，PV_{i-1} 等待 score/V/当前 tensor lane，PV commit 后释放旧 score slot 并 refill。末次只 drain PV。QK/PV 共享 `now`，softmax 以独立时钟推进；不是完全自由并行。最终 store O（L2/HBM dirty）。真实 trace 依赖 profile 的 ready、pv_sync、pressure 等，图为机制示意。

<figure class="diagram"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 252" role="img" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%"><title>图　固定 Attention QK/PV 交错（示意）</title><rect x="1" y="1" width="958" height="250" rx="12" stroke="currentColor" stroke-opacity=".22" fill="currentColor" fill-opacity=".025"/><text x="24" y="28" font-size="18" font-weight="700" fill="currentColor">图　固定 Attention QK/PV 交错（示意）</text>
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
<text x="24" y="81" font-size="13" font-weight="600" fill="currentColor">K/V copy</text>
<rect x="172.0" y="61" width="100.0" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="222.0" y="81" text-anchor="middle" font-size="11" fill="currentColor">K0/V0</text>
<rect x="272.0" y="61" width="150.0" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="347.0" y="81" text-anchor="middle" font-size="11" fill="currentColor">K1/V1</text>
<rect x="422.0" y="61" width="150.0" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="497.0" y="81" text-anchor="middle" font-size="11" fill="currentColor">K2/V2</text>
<text x="24" y="130" font-size="13" font-weight="600" fill="currentColor">共享 Tensor</text>
<rect x="272.0" y="110" width="100.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="322.0" y="130" text-anchor="middle" font-size="11" fill="currentColor">QK0</text>
<rect x="422.0" y="110" width="100.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="472.0" y="130" text-anchor="middle" font-size="11" fill="currentColor">QK1</text>
<rect x="522.0" y="110" width="100.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="572.0" y="130" text-anchor="middle" font-size="11" fill="currentColor">PV0</text>
<rect x="622.0" y="110" width="100.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="672.0" y="130" text-anchor="middle" font-size="11" fill="currentColor">QK2</text>
<rect x="722.0" y="110" width="100.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="772.0" y="130" text-anchor="middle" font-size="11" fill="currentColor">PV1</text>
<rect x="822.0" y="110" width="100.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="872.0" y="130" text-anchor="middle" font-size="11" fill="currentColor">PV2</text>
<text x="24" y="179" font-size="13" font-weight="600" fill="currentColor">statistics</text>
<rect x="372.0" y="159" width="100.0" height="30" rx="4" fill="#8760b1" fill-opacity=".2" stroke="#8760b1"/><text x="422.0" y="179" text-anchor="middle" font-size="11" fill="currentColor">S0</text>
<rect x="522.0" y="159" width="100.0" height="30" rx="4" fill="#8760b1" fill-opacity=".2" stroke="#8760b1"/><text x="572.0" y="179" text-anchor="middle" font-size="11" fill="currentColor">S1</text>
<rect x="722.0" y="159" width="100.0" height="30" rx="4" fill="#8760b1" fill-opacity=".2" stroke="#8760b1"/><text x="772.0" y="179" text-anchor="middle" font-size="11" fill="currentColor">S2</text>
<text x="480" y="220" text-anchor="middle" font-size="12" fill="currentColor">相对时间（示意）</text><text x="480" y="239" text-anchor="middle" font-size="12" fill="currentColor">score slot 两槽；PV 完成才能复用旧槽；示意非实测</text></svg><figcaption>图 9　固定 Attention QK/PV 交错（示意）。score slot 两槽；PV 完成才能复用旧槽；示意非实测</figcaption></figure>

#### 3.2.1 数据就绪、双 score slot 与在线统计时钟的数学抽象

设 $K_i,V_i$ 是 `Port.read` 完成且相应 ready floor 满足的时刻；$A$ 是共享 tensor lane 可用时刻，$R_{i\bmod2}$ 为 score slot 上次 PV 消费完成的时刻。$Q_r$ 为 Q 就绪 gate。QK 的发射和完成满足

$$b_i=\max(A,K_i,Q_r,R_{i\bmod2}),\qquad q_i=b_i+C_{QK,i},\quad A\leftarrow q_i.$$

局部在线时钟 $U$ 独立推进，$S_i=\max(U,q_i)+L_{stat,i}$，其中 $L_{stat}$ 由 barrier、ALU、SFU、剩余 reduction、handoff 等组成（见源码，特殊 pressure/skew 与 wide decode 插值按配方启用）。当 PV 所属 step j 在固定调度顺序上可消费时：

$$v_j=\max(A,S_j,V_j),\quad f_j=v_j+C_{PV,j}+L_{commit},\quad A\leftarrow f_j,\quad R_{j\bmod2}\leftarrow f_j.$$

固定循环不是“所有 QK 都先完成再执行 PV”：每次先尝试 QK_i，然后消费 PV_(i−1)，最后 drain。初始 copy credits 与每次 refill 约束何时能提交新的 K/V；真实 `Port` 还受共享 L2/HBM 队列和 cache fill 状态约束。上式是依赖解释，不额外叠加未测的每 hop TMA 或 barrier latency。模型中 $C_{QK}=C_{PV}=tc_{ns}(2b_qb_k128/1048576)$，已包含匹配模板的 Tensor service，不能再给同一事件附一份 GEMM 总时延。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="双 score slot 的 steady-state 执行机制" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>双 score slot 的 steady-state 执行机制</title><defs><marker id="attention-10-fig21a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">双 score slot 的 steady-state 执行机制</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Initial packets</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">Prefill 3；decode 最多 8；Q ready gate</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">QK i</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">等待 K_i、TC、score slot i mod 2</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Previous PV</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">PV_(i−1) 消费此前 score 和 V</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Online statistics</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">TMEM → ALU → SFU → reduction → handoff</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">PV i</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">P ready ∧ V_i ready ∧ shared tensor lane</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Commit &amp; refill</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">释放 slot；补充下一 packet；尾部 store O</text><path d="M480.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-10-fig21a)"/><path d="M480 119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-10-fig21a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-10-fig21a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-10-fig21a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-10-fig21a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">图示因果关系；QK/PV 共享同一局部 lane，不代表图中分支可同时使用满额 TC。</text></svg>
<figcaption>图 10　双 score slot 的 steady-state 执行机制</figcaption>
</figure>

#### 3.2.2 完整 Reference 仿真复算：从 launch 到 O 写回

本次在 CPU 使用发布 B200 common/fixed profile 执行上节 q=129 的 cold case，`reference`、`trace=full`。以下时间来自此次仿真输出，不是 GPU profiler。初始 launch 2.206 µs，随后 reserve 结束于 10.165333 µs，初始 K0/V0/K1 的 ready floor 至 11.157333 µs，Q 到 12.917333 µs 才可消费。QK0 结束立即让出 TC 给 QK1，在线统计可同时推进；这正是为什么整段不是 QK、softmax、PV 三个独立 kernel time 的串行和。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 500" role="img" aria-label="q=129：实际 Reference 事件时间线" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>q=129：实际 Reference 事件时间线</title><defs><marker id="attention-11-fig22a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="498" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">q=129：实际 Reference 事件时间线</text><path d="M157.0 56 V463" stroke="currentColor" stroke-opacity=".1"/><text x="157.0" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">0</text><path d="M232.3 56 V463" stroke="currentColor" stroke-opacity=".1"/><text x="232.3" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">2</text><path d="M307.7 56 V463" stroke="currentColor" stroke-opacity=".1"/><text x="307.7" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">4</text><path d="M383.0 56 V463" stroke="currentColor" stroke-opacity=".1"/><text x="383.0" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">6</text><path d="M458.4 56 V463" stroke="currentColor" stroke-opacity=".1"/><text x="458.4" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">8</text><path d="M533.7 56 V463" stroke="currentColor" stroke-opacity=".1"/><text x="533.7" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">10</text><path d="M609.0 56 V463" stroke="currentColor" stroke-opacity=".1"/><text x="609.0" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">12</text><path d="M684.4 56 V463" stroke="currentColor" stroke-opacity=".1"/><text x="684.4" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">14</text><path d="M759.7 56 V463" stroke="currentColor" stroke-opacity=".1"/><text x="759.7" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">16</text><path d="M835.1 56 V463" stroke="currentColor" stroke-opacity=".1"/><text x="835.1" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">18</text><path d="M910.4 56 V463" stroke="currentColor" stroke-opacity=".1"/><text x="910.4" y="49" font-size="10.5" text-anchor="middle" fill="currentColor">20</text><text x="22" y="88" fill="currentColor" font-size="13" font-weight="600">Launch / reserve</text><rect x="157.000" y="68" width="83.099" height="28" rx="2" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"><title>launch 0.000000–2.206000 µs</title></rect><text x="198.5" y="86" text-anchor="middle" fill="currentColor" font-size="10.5">launch</text><rect x="240.099" y="68" width="299.824" height="28" rx="2" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"><title>reserve 2.206000–10.165333 µs</title></rect><text x="390.0" y="86" text-anchor="middle" fill="currentColor" font-size="10.5">reserve</text><text x="22" y="138" fill="currentColor" font-size="13" font-weight="600">HBM</text><rect x="539.923" y="118" width="0.800" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>hbm 10.165333–10.170018 µs</title></rect><rect x="540.100" y="118" width="0.800" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>hbm 10.170018–10.174703 µs</title></rect><rect x="540.276" y="118" width="0.800" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>hbm 10.174703–10.174739 µs</title></rect><rect x="540.278" y="118" width="0.800" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>hbm 10.174739–10.179461 µs</title></rect><rect x="673.732" y="118" width="0.800" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>hbm 13.717505–13.717542 µs</title></rect><text x="22" y="188" fill="currentColor" font-size="13" font-weight="600">L2</text><rect x="539.923" y="168" width="0.800" height="28" rx="2" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"><title>l2 10.165333–10.167271 µs</title></rect><rect x="539.996" y="168" width="0.800" height="28" rx="2" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"><title>l2 10.167271–10.169208 µs</title></rect><rect x="540.069" y="168" width="0.800" height="28" rx="2" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"><title>l2 10.169208–10.169223 µs</title></rect><rect x="540.070" y="168" width="0.800" height="28" rx="2" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"><title>l2 10.169223–10.171175 µs</title></rect><rect x="673.732" y="168" width="0.800" height="28" rx="2" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"><title>l2 13.717505–13.717521 µs</title></rect><rect x="906.870" y="168" width="0.800" height="28" rx="2" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"><title>l2 19.906523–19.908476 µs</title></rect><text x="22" y="238" fill="currentColor" font-size="13" font-weight="600">Copy / ready</text><rect x="539.923" y="218" width="37.368" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>tma 0 10.165333–11.157333 µs</title></rect><rect x="539.923" y="218" width="37.368" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>tma 0 10.165333–11.157333 µs</title></rect><rect x="539.923" y="218" width="37.368" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>tma 1 10.165333–11.157333 µs</title></rect><rect x="539.923" y="218" width="103.667" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>q_ready 10.165333–12.917333 µs</title></rect><text x="591.8" y="236" text-anchor="middle" fill="currentColor" font-size="10.5">q_ready</text><rect x="673.732" y="218" width="37.368" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>tma 1 13.717505–14.709505 µs</title></rect><rect x="764.883" y="218" width="0.800" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>copy 0 16.137253–16.143928 µs</title></rect><rect x="863.016" y="218" width="0.800" height="28" rx="2" fill="#ba782a" fill-opacity=".55" stroke="#ba782a"><title>copy 1 18.742342–18.749018 µs</title></rect><text x="22" y="288" fill="currentColor" font-size="13" font-weight="600">TC (QK / PV)</text><rect x="643.590" y="268" width="30.142" height="28" rx="2" fill="#708299" fill-opacity=".55" stroke="#708299"><title>tensor 0 12.917333–13.717505 µs</title></rect><rect x="673.732" y="268" width="30.142" height="28" rx="2" fill="#708299" fill-opacity=".55" stroke="#708299"><title>tensor 1 13.717505–14.517677 µs</title></rect><rect x="771.865" y="268" width="30.142" height="28" rx="2" fill="#708299" fill-opacity=".55" stroke="#708299"><title>tensor 0 16.322595–17.122767 µs</title></rect><rect x="869.997" y="268" width="30.142" height="28" rx="2" fill="#708299" fill-opacity=".55" stroke="#708299"><title>tensor 1 18.927685–19.727857 µs</title></rect><text x="22" y="338" fill="currentColor" font-size="13" font-weight="600">TMEM / commit</text><rect x="673.732" y="318" width="23.101" height="28" rx="2" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"><title>tmem 0 13.717505–14.330753 µs</title></rect><rect x="765.134" y="318" width="6.730" height="28" rx="2" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"><title>tmem 0 16.143928–16.322595 µs</title></rect><rect x="771.865" y="318" width="23.101" height="28" rx="2" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"><title>tmem 1 16.322595–16.935842 µs</title></rect><rect x="802.007" y="318" width="6.730" height="28" rx="2" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"><title>commit 0 17.122767–17.301434 µs</title></rect><rect x="863.267" y="318" width="6.730" height="28" rx="2" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"><title>tmem 1 18.749018–18.927685 µs</title></rect><rect x="900.139" y="318" width="6.730" height="28" rx="2" fill="#3977b0" fill-opacity=".55" stroke="#3977b0"><title>commit 1 19.727857–19.906523 µs</title></rect><text x="22" y="388" fill="currentColor" font-size="13" font-weight="600">ALU / SFU</text><rect x="696.833" y="368" width="17.403" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>alu 0 14.330753–14.792753 µs</title></rect><rect x="714.236" y="368" width="50.647" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>sfu 0 14.792753–16.137253 µs</title></rect><rect x="794.965" y="368" width="17.403" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>alu 1 16.935842–17.397842 µs</title></rect><rect x="812.369" y="368" width="50.647" height="28" rx="2" fill="#16806f" fill-opacity=".55" stroke="#16806f"><title>sfu 1 17.397842–18.742342 µs</title></rect><text x="22" y="438" fill="currentColor" font-size="13" font-weight="600">PV exposed wait</text><rect x="703.874" y="418" width="67.990" height="28" rx="2" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"><title>pv_wait 0 14.517677–16.322595 µs</title></rect><text x="737.9" y="436" text-anchor="middle" fill="currentColor" font-size="10.5">pv_wait 0</text><rect x="808.737" y="418" width="61.260" height="28" rx="2" fill="#8057a4" fill-opacity=".55" stroke="#8057a4"><title>pv_wait 1 17.301434–18.927685 µs</title></rect><text x="480" y="487" font-size="11.5" text-anchor="middle" fill="currentColor">总时延 20.440916（µs）</text></svg>
<figcaption>图 11　q=129：实际 Reference 事件时间线 — 本次 CPU reference trace；不是硬件 profiler 时间线。</figcaption>
</figure>

以下保留核心事件（同一 stage 的非重叠和重叠区间均以全 trace 时间为准）：

| 事件 | step | start (µs) | end (µs) | duration (µs) |
| --- | --- | --- | --- | --- |
| launch | -1 | 0.000000 | 2.206000 | 2.206000 |
| reserve | -1 | 2.206000 | 10.165333 | 7.959333 |
| q_ready | -1 | 10.165333 | 12.917333 | 2.752000 |
| tensor | 0 | 12.917333 | 13.717505 | 0.800172 |
| tmem | 0 | 13.717505 | 14.330753 | 0.613247 |
| tensor | 1 | 13.717505 | 14.517677 | 0.800172 |
| alu | 0 | 14.330753 | 14.792753 | 0.462000 |
| pv_wait | 0 | 14.517677 | 16.322595 | 1.804918 |
| sfu | 0 | 14.792753 | 16.137253 | 1.344500 |
| tmem | 0 | 16.143928 | 16.322595 | 0.178667 |
| tmem | 1 | 16.322595 | 16.935842 | 0.613247 |
| tensor | 0 | 16.322595 | 17.122767 | 0.800172 |
| alu | 1 | 16.935842 | 17.397842 | 0.462000 |
| commit | 0 | 17.122767 | 17.301434 | 0.178667 |
| pv_wait | 1 | 17.301434 | 18.927685 | 1.626251 |
| sfu | 1 | 17.397842 | 18.742342 | 1.344500 |
| tmem | 1 | 18.749018 | 18.927685 | 0.178667 |
| tensor | 1 | 18.927685 | 19.727857 | 0.800172 |
| commit | 1 | 19.727857 | 19.906523 | 0.178667 |

第一块 QK 12.917333→13.717505，第二块 QK 13.717505→14.517677。第一块 score 在 TMEM/ALU/SFU 与 handoff 后 16.322595 µs 就绪；PV0 因此等到 16.322595 才发射（V0 更早 ready），完成及 commit 至 17.301434。第二块 online 更新至 18.927685；PV1 才能在 18.927685 开始，完成/commit 至 19.906523；最后 O store 至 **20.440916 µs**。TC 忙、SFU 忙、HBM 忙和 PV wait 有重叠，不能把各栏 duration 全部加总。

数据账本：Q+KV 读=99,072 B；cold 下同数的 DRAM fill；O store=33,024 B，作为 dirty resident 保留，无强制最终 DRAM writeback；服务字节需结合每条资源记录，不能把逻辑 O 写入直接当即时 HBM 写。模型可解释这个特例的等待与流量，但 `reserve`、TMEM、pressure 等服务仍带归档校准，不是精确硬件逐周期观测。

### 3.3 DSA：实际索引到 latent region、cluster geometry

`common/recipes/sm100/production.py::sparse` 只接受 prepared BF16 first-prompt，128 Q heads、latent QK=576、V=512、TopK=2048、page=64、2-SM cluster、tile=128 selections。uniform n、past=0、batch≤128、B·n≤8192，且当前排除 1024<n≤2048 及 n=4096。不是任意 DSA decode/indexer 或任意序列。`physical` 由 selected_ids 及 page_table 映射 $id_{phys}=page[id//64]·64+id\bmod64$；每行有效 count=min(i+1,2048)，后续 padding 必须 -1；实际物理 slot 不能重复。缺显式索引时使用有标识的 ordered_suffix 合成序列。

令 $C=B\sum_{i=1}^n\min(i,2048)$、$\hat C=B\sum_{i=1}^n128\lceil\min(i,2048)/128\rceil$，有效/发射 FLOP 分别为 $C/\hat C×2×128×(576+512)$。此处 C 不含 head；`kv_requested_bytes=C×2176`，index=$8\hat C+4Bn$；unique latent 只需按共享记录计算，不将 K/V 两份物理存储相加。row cluster 数 Bn；148 SM 模型上最多 74 cluster 位置，具体在 placement/free SM 中求解。

**复算：** `production_dsa.json` B=1,n=65；C=2145，$\hat C=8320$，每行一个 padded tile，65 个 cluster（130 CTA）。即使 TopK 固定，真实有效索引与 panel 请求也会随 row 增长。对 n=65 实际 QK+PV 有效 FLOPs=597,442,560；发射=2,317,352,960（按 geometry 公式）；ordered suffix 大量重用 latent，随机/显式物理页会改变 gather 与 cache，不能只看 TopK。

### 3.4 DSA 执行：mapping、gather、局部竞争与 tail

`PhysicalSparse.mapping` 先读逻辑 index padded 8192B/row 与 metadata，再写 16×512B mapped 区域/row；后续每 cluster 两半读取同份 128 physical indices（2×512B）。Warm/pressure 初始化由前次 row sweep 最后 touch 顺序构造，包含 logical/mapped/query/latent/output，pressure 另注入 32 MiB；cold 不 warm。普通 `Sparse` 和 `PhysicalSparse` 共享执行主体，后者绑定 `production.json` 的 physical 协议。DSA gather 先等待 index ready，再分别读 K 1152B/record、V 1024B/record（同 latent key，V 是子视图）。连续度以 tile 内非 32 边界 gap 的比例 `scattered` 表达；K gather deadline=max(memory finish, index_t+1152·size/gather_rate·(1+scattered·layout_extra))，V 同样以 1024·size/gather_rate lower floor。QK/PV 共享 local tensor lane，QK 份额=$576/(576+512)$，score SFU 依赖；两个 score/value 槽。Shell、exposed first tile、gather service 是复合校准。每个 row 结果写 128×1032B，native FIFO 共同竞争 L2/HBM；没有单独全局 Tensor 动态 PS 分配。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" role="img" aria-label="图　DSA 物理索引与双 CTA row pipeline" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　DSA 物理索引与双 CTA row pipeline</title><defs><marker id="attention-12-atdsaa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　DSA 物理索引与双 CTA row pipeline</text>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-12-atdsaa)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-12-atdsaa)"/>
<path d="M480.0 303 V317.0 H248.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-12-atdsaa)"/>
<path d="M480.0 303 V317.0 H712.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-12-atdsaa)"/>
<path d="M248.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-12-atdsaa)"/>
<path d="M712.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-12-atdsaa)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">逻辑 selected_ids</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">causal / -1 padding / page table</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">mapping</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">physical slots；mapped buffer writes</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">cluster row task</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">index → K/V gather；同 latent identity</text>
<rect x="24.0" y="331" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">K/QK</text>
<text x="248.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">scattered gather / 576维</text>
<rect x="488.0" y="331" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="712.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">V/PV</text>
<text x="712.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">同 key 子视图 / 512维</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">shared FIFO + state</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">L2 request、HBM fill、output store；退役释放 2 SM</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">真实 sparse locality 进入 native window；尚非 sector/NoC 精确仿真</text></svg>
<figcaption>图 12　DSA 物理索引与双 CTA row pipeline。真实 sparse locality 进入 native window；尚非 sector/NoC 精确仿真</figcaption>
</figure>

#### 3.4.1 DSA 的数学选择与数据物理化

DSA 将对所有可见候选的 index scoring/Top-K 与 sparse main attention 分开。一般可写为 $I_j=\operatorname{TopK}_{i\in A_j}(\operatorname{score}_{idx}(j,i))$，main 只对 $i\in I_j$ 进行 latent QK/PV。index score 的精度/维度与 main 不同，候选数量常大于 K；不允许把索引器 FLOPs 按最终 selected slots 计算。当前 native DSA 的输入是已准备的 selection，**mapping 是本地索引到物理行，不是 indexer 算法**。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 600" role="img" aria-label="Prepared DSA：两阶段物理访问与 cluster 执行" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Prepared DSA：两阶段物理访问与 cluster 执行</title><defs><marker id="attention-13-fig23a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="598" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Prepared DSA：两阶段物理访问与 cluster 执行</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Visible / selected logical ids</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">每行有效 min(i,2048)，其余 -1</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Physical page table</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">page 64 records，检查 alias 与 causality</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Mapping kernel</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">逻辑索引+metadata → mapped physical indices</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Cluster admission</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">2 SM 一组；每行一个 workgroup</text><rect x="24.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="248.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Indexed gather</text><text x="248.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">K 1152 B/row、V 1024 B/row；共享 latent key</text><rect x="488.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="712.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Index / metadata</text><text x="712.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">两半 cluster 读取 mapped indices</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Shared tensor lane</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">QK + score SFU + PV；gather floor / score slots</text><rect x="24.0" y="464" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="487" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Store / retire</text><text x="480.0" y="507" fill="currentColor" text-anchor="middle" font-size="12">L2/HBM FIFO、dirty、下一 cluster</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-13-fig23a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-13-fig23a)"/><path d="M480.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H248.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-13-fig23a)"/><path d="M480 285 H712.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-13-fig23a)"/><path d="M248.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-13-fig23a)"/><path d="M480.0 439 V451 H480.0 V464" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-13-fig23a)"/><text x="480" y="584" font-size="11.8" text-anchor="middle" fill="currentColor">不包括选出 Top-K 的算法；其计时在其他家族 indexer boundary 中单列。</text></svg>
<figcaption>图 13　Prepared DSA：两阶段物理访问与 cluster 执行</figcaption>
</figure>

访问关系以 `physical_id` 区分记录。请求 K/V 时，V 为同一 latent allocation 的子视图，因此 $B_{uniq}$ 不应把同一记录重复计入；但两个消费者的实际请求和 L2 service 仍可能重复。令一个 tile 的有效记录数为 $m$，代码的 gather floor 可解释为

$$t^K_{ready}=\max(t^K_{memory},t_{index}+1152m(1+s\lambda)/R_g),\quad t^V_{ready}=\max(t^V_{memory},t_{index}+1024m(1+s\lambda)/R_g).$$

$s$ 为路径中的 scattered 比例，$\lambda$ 由同协议 layout probe 给出，$R_g$ 为该 recipe 的有效 gather rate；不是通用随机访存带宽。物理映射可以使两个 logical workloads 在相同 selected count 下具有不同连续性、pending fill 与 L2 miss，因而不同 ready times。

#### 3.4.2 真实配置复算及服务边界

`production_dsa.json`（B=1,past=0,n=65，warm 协议）：65 个 query row，65 个双 SM clusters，模型可用 74 个 cluster 位置；每行不足 128 个选择，仍发出一整 tile。有效/issued pair（不含 heads）=2145/8320；计算量=597,442,560/2,317,352,960 FLOPs，KV payload 请求=4,667,520 B，index request=66,820 B，O=8,586,240 B。此次 reference 输出：

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| mapping | 3.831199 | 见该路径定义 |
| attention | 9.229619 | 见该路径定义 |

Mapping 与 attention 是有明确先后的两个执行段，故 3.831199+9.229619=13.060819 µs。归档 warm replay 模型下全次 `read_bytes=14,851,488` 且 hit_bytes 同值、DRAM fill 为 0；包含 mapping、query 与 native 请求，不等同于仅 KV 的 4,667,520 B。`dirty_initial_bytes`、`dirty_replaced_bytes` 和输出驻留需单独理解，不能用该 warm 结果推断冷 cache 或实际随机索引的延迟。Cluster capacity 或可见域改变时，应重建任务与访存，而非将 13.060819 按 token 数线性缩放。

### 3.5 Native Windows 与共享访存资源运行时

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 600" role="img" aria-label="Native window：局部执行与设备级资源竞争" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Native window：局部执行与设备级资源竞争</title><defs><marker id="attention-14-fig24a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="598" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Native window：局部执行与设备级资源竞争</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">TileProvider</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">Dense q/head tile 或 DSA row cluster</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Placement</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">按 verified footprint 接纳合法 SM/cluster</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Windows event clock</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">按最早事件恢复 worker，局部 lane 与 credit</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Port.read / store</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">生成访问请求；检查 identity、hit、pending、dirty</text><rect x="24.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="248.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L2 FIFO</text><text x="248.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">按聚合带宽和队列进度服务</text><rect x="488.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="712.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">HBM FIFO</text><text x="712.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">fill、必要 writeback 与共享竞争</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Ready token / consumer</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">等待路径完成及 ready floor；发布数据可消费事件</text><rect x="24.0" y="464" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="487" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Retire / next task</text><text x="480.0" y="507" fill="currentColor" text-anchor="middle" font-size="12">归还容量；最终 makespan / traffic / trace</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-14-fig24a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-14-fig24a)"/><path d="M480.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H248.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-14-fig24a)"/><path d="M480 285 H712.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-14-fig24a)"/><path d="M248.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-14-fig24a)"/><path d="M480.0 439 V451 H480.0 V464" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-14-fig24a)"/><text x="480" y="584" font-size="11.8" text-anchor="middle" fill="currentColor">当前 native FIFO 为特定资源配置的聚合服务，不是通用 per-bank NoC 或真实 GPU 公平仲裁。</text></svg>
<figcaption>图 14　Native window：局部执行与设备级资源竞争</figcaption>
</figure>

对 FIFO 域 r 的简化服务，若请求 i 进入时间 $a_i$，字节 $b_i$，当时有效服务率 $R_r$，串行域的 $s_i=\max(a_i,f_{i-1})$、$f_i=s_i+b_i/R_r$。对于实际 `Port`，多个域有各自队列及事务、fill join、ready floor；不是把同一字节的全部 peak-rate 时间直接相加。Native 本地 TC/SFU 服务以 recipe 时钟保持依赖，不能把其视为能够在任意外部 kernel 间进行全局公平分享。`PanelStore` 支持 pending/dirty 等聚合状态，实际 set/sector/partition 拓扑未精确模拟；当前目标资源配置改变会改变这些聚合服务与容量。通用 `engine/reference.py` 有 explicit service/claim/access graph 求解功能，和 native `Windows` 执行协议并不等价：固定 Dense/DSA 使用后者；生产 family 多使用 isolated graph。所有资源原语都统一于通用动态仲裁仍是研究方向。

### 3.6 Worker 的公共服务与 Dense paged decode

`worker.py::Program` 管理 stage `setup,lanes,work`，$T_{stage}=setup+\max lanes$，nodes 将 setup→并行 lane→下一 stage join，`isolated` 执行。`rate` 读取 packet/active load 曲线，saturated group 使用 min(one×active,peak)，HBM load 使用 target/source injection ratio；不是 native window cache。`worker.lower` 限制 1..32 requests、uniform shape、TP1，Dense Hq=32/Hkv=8/D=128/page=16，MLA Hq=128/Hkv=1/D=576/page=32；module 或 decode cap=8192，其他=16384，实际另有限制。Dense 仅 decode core/kv_update；历史长度必须非零，past+1<cap。Dense KV 支持 BF16/FP8，显式 `pages` 可共享历史但 append 要求最后页私有；MLA pages 必须私有。

Dense decode 令 L=p+1、每 token KV bytes=$2048×width$（width=2/1），pages=ceil(L/16)，unique allocation=$unique_pages×16×token$，requested=$B×pages×16×token$。`after_kv_write` 保留 B·token；warm 若 size≤L2 则 min(size,profile.resident_kv_bytes)，cold 为 0；$B_H=size-retained$，$B_L=requested+B_H·l2_miss_requests_per_byte$。dispatch card 给 splits，tiles=ceil(L/256)，serial=ceil(tiles/splits)，active=min(SM,8Bmin(splits,tiles))。`tensor_online` lane 取 online tail 和 pipe-credit 表达式较大值，并乘 grid pressure；setup/shell、page table service、first ready（append credit 调整）串接；attention=max(HBM,B_L/L2,pipe)；必要时 tail correction。kv_update 单独用 update_us[batch] 与写 bytes。各项来源是 `attention/production.json` 对应 route、cache 与 packet；不是把独立算子时延直接套到任意 KV layout。

#### 3.6.1 从 page table 到物理字节：三种容量、两种复用

设请求数 B，page 长度 P，逻辑可见长度 L，存储每元素 d 字节。Dense GQA 的单 token KV payload 是 $b_{tok}=2H_{kv}D d$；如果每个请求有 $p=\lceil L/P\rceil$ 页，则分配及请求以完整页计，不等同于有效 token 数。令 $U$ 是所有请求 page table 的 distinct physical page 数，则

$$B_{allocated}=U P b_{tok},\quad B_{req}=B pP b_{tok},\quad B_{retained}=\begin{cases}B b_{tok}&\text{after\_kv\_write},\\\min(B_{allocated},C_{resident})&\text{warm 且可容纳},\\0&\text{其他}.\end{cases}$$
$$B_H=B_{allocated}-B_{retained},\quad B_L=B_{req}+\lambda_{miss}B_H.$$

这里页共享减少 unique allocation，不自动减少每个消费者的请求；`after_kv_write` 表示有 append 的专门协议及 credit，并非全热。若两请求 L=33、P=16，各自 3 页，前两页共享、第三页各自私有，则 U=4、请求总 6 页。以 Hkv=8、D=128、BF16 为例，每页 65,536 B，分配 262,144 B，重复请求 393,216 B；最后一页如果也共享，不能在需要 append 的路径中当成合法写入。这里是几何教学例，非所有 batch/dispatch 都支持；实际 shape 检查见 `worker.lower`。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="Paged GQA：逻辑请求和物理页共享" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Paged GQA：逻辑请求和物理页共享</title><defs><marker id="attention-15-fig25a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Paged GQA：逻辑请求和物理页共享</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Request A</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">页 p0、p1、p2</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Request B</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">页 p0、p1、p3</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Physical page table</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">unique = 4，request = 6；尾页私有</text><rect x="24.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="248.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Memory demand</text><text x="248.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">HBM cold bytes = allocated − retained</text><rect x="488.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="712.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">L2 demand</text><text x="712.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">每次请求 + 校准 miss 增量</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Worker dispatch</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">split、active、serial、shell / ready</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Stage fork/join</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">max(HBM, L2, tensor-online) + setup / tail</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-15-fig25a)"/><path d="M480.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H248.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-15-fig25a)"/><path d="M480 202 H712.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-15-fig25a)"/><path d="M248.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-15-fig25a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-15-fig25a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">该路径按聚合 page service 估计；不产生逐页 FIFO 时间线。</text></svg>
<figcaption>图 15　Paged GQA：逻辑请求和物理页共享</figcaption>
</figure>


#### 3.6.2 从 CTA 签名到 pipeline 服务

`paged[precision].dispatch[str(B)]` 固定实际观察到的 card，含 grid 和 mode。若 $s=grid_x$，$k=\lceil L/256\rceil$，$a=\min(s,k)$，$j=\lceil k/s\rceil$，有效 CTA $c=\min(G,8Ba)$。注意 launch grid 中保留的 split 数可能大于实际有数据的 split；这并不表示执行同样数量的 MMA。若 $j>1$，源码从 source 并发点取 `online`, `pipe`, `credit`，并以目标 clock、per-SM precision service ratio $r_T$、grid pressure 重新计算：

$$T_{pipe}=\max\left((j-1)\frac{c_{online}}{r_f},\frac{(j-1)c_{pipe}-c_{credit}}{r_T}\right)\max(1,8Ba/G).$$

若 j=1，则 pipe=0，第一 tile 的时间在 shell/ready 中；不能再加同一 first-tile MMA。rate 由 `Program.rate` 对 payload/load 曲线插值，超过测点取端点；特定饱和路径使用 min(one×load,peak)。最终

$$T_{decode}=T_{shell}+\frac{4Bp}{R_{L2}(c)}+T_{ready}+\max(B_H/R_H(c),B_L/R_L(c),T_{pipe})+T_{tail}.$$

append credit 先抵消 first-ready；超过 first 的部分从 shell 扣除并 clip。若存在按 grid 匹配的 tail curve，$T_{tail}=(j-k/s)c_{tail}(L)/r_f$。这不是独立物理 tail 队列的直接计数，需保持其匹配协议。

#### 3.6.3 完整数值复算：实际 B200 Dense BF16/FP8 core

仓库配置 `attention_dense_bf16_core.json` 为 B=1,L=33，page=16，3 页，共 48 allocated rows，独立 KV pages。BF16 $b_{tok}=4096$ B，$B_{req}=B_{alloc}=196608$ B，retain=4096 B，cold=192512 B。实际 grid [16,8,1]，k=1、a=1、j=1、active=8；逻辑 QK/PV=540,672 FLOPs，按实际固定发行 tile 的模型计为 8,388,608 FLOPs。页面索引仅 12 B；从 profile 的附加 miss 系数得 L2 demand=292,421.5664 B。以下 CPU 预测使用发布 profile（不是 GPU 测量）：

| 阶段 | BF16 (µs) | FP8 (µs) |
| --- | --- | --- |
| setup | 7.105642 | 6.242367 |
| pages | 0.000008 | 0.000022 |
| ready | 0.000000 | 0.000000 |
| attention | 0.223984 | 0.271281 |
| 总时间 | 7.329634 | 6.513670 |


BF16 core lane 分别是 0.223984(HBM)、0.189217(L2)、0(tensor-online)，故选择 0.223984 而不是两者相加。FP8 将页 payload 降为 98,304 B、retain=2,048 B；该 route 的 HBM=0.182768、L2=0.271281，反而 L2 lane 主导。总时间 7.329634 对 6.513670 µs；即使 KV payload 减半，固定 shell、不同 layout/服务曲线限制了短上下文收益。这里的 `tensor_online=0` 不代表没有计算，而是首块已包含在固定服务内。对于长 L，serial tile 与 tail 项需要重新求解，不可据此线性外推。

### 3.7 MLA absorbed decode、expanded prefill/chunk 与 module

MLA latent cache storage=576×width/token；absorbed QK=576，V=512；paged prepared MLA decode 仅 BF16 KV，B·L≤8192，`worker_geometry.work` 从 dispatch card 的 partner/CTA/split/tile 统计 unique_kv、L2 operand、partial read、merge grid 与 issued FLOPs。基于 first-row shell 扣除已包含的 baseline L2 demand，HBM cold/ready 与 append credit 区分；core stage 用 HBM、exposed L2、steady tile×(serial−1) 三 lane，存在 reducer 时附 merge。`expanded` 为非 Dense、B∈{1,2,4,8}、Bq≤8192 的 prefill/chunk，workspace_tokens 默认 65536、32 对齐；history_chunks 按历史与 workspace 分块，forward_mha 路径计历史 gather/dequant、latent projection、current/历史 core、merge，core 不重复这些 prepared 外的工作；FP8 KV 的 kv_update 不支持该 expanded boundary。

MLA `module` 是 vLLM FULL_AND_PIECEWISE 计时协议下真实 shape（7168 hidden 等），TP1，非 chunk，B(q+p)≤8192；projection_dtype BF16/fp8_block/nvfp4，compute BF16 或符合限制的 FP8。真实阶段：input_proj(2112,7168，quantize=False) → dual_norm → q_proj(24576,1536) → rope → kv_update；decode 走 q_absorb grouped 128 heads → q_prepare → absorbed core（b≥3 external reduction）→ v_up → output_proj(7168,16384)；prefill 走 current_kv_proj(32768,512) → concat → BF16 FLASH_ATTN 或 FP8 TRTLLM_RAGGED core → output copy → output_proj。`projection.py` 共享 geometry 与服务，量化边界 upstream 时不重复计。Module `Program` 的 stage service 是复合测量与物理 roofs，不是逐一共享 TC 的全局 event solver。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-label="图　MLA module 两种执行路径" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　MLA module 两种执行路径</title><defs><marker id="attention-16-atmlaa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　MLA module 两种执行路径</text>
<path d="M480.0 115 V129.0 H248.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-16-atmlaa)"/>
<path d="M480.0 115 V129.0 H712.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-16-atmlaa)"/>
<path d="M248.0 209 V223.0 H248.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-16-atmlaa)"/>
<path d="M712.0 209 V223.0 H712.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-16-atmlaa)"/>
<path d="M248.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-16-atmlaa)"/>
<path d="M712.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-16-atmlaa)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Input projection / norm / q projection</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">共享 GEMM projection；RoPE / KV update</text>
<rect x="24.0" y="143" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Decode：absorbed</text>
<text x="248.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">q_absorb / q_prepare</text>
<rect x="488.0" y="143" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="712.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Prefill：expanded</text>
<text x="712.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">current_kv_proj / concat / convert</text>
<rect x="24.0" y="237" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">FLASHINFER_MLA</text>
<text x="248.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">latent core；可选 external merge</text>
<rect x="488.0" y="237" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="712.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">FLASH_ATTN / TRTLLM_RAGGED</text>
<text x="712.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">核心、复制；按 dtype 路由</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">V up（decode） / output projection</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">只计 module 一次</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">prepared core、forward_mha、module 的计时边界不同</text></svg>
<figcaption>图 16　MLA module 两种执行路径。prepared core、forward_mha、module 的计时边界不同</figcaption>
</figure>

#### 3.7.1 MLA 的数学变换与访问模型：为什么 latent 并不等于普通 GQA

设压缩向量 $c_j\in\mathbb R^{d_c}$，$k_j^C=W_K c_j,v_j=W_V c_j$。对不含 RoPE 的部分，$q_i^T W_Kc_j=(W_K^Tq_i)^Tc_j$，而 $\sum_j p_{ij}W_Vc_j=W_V\sum_jp_{ij}c_j$。因此 decode 可把 K-up 吸收进 q_absorb，把 V-up 移到 softmax 加权之后。RoPE 部分独立保留 $q_i^R,k_j^R$，不能和 content 无条件折叠。当前代表性路径 $d_c=512,d_R=64$，QK 维度 576、latent V=512；expanded 使用 QK=192,V=128 的几何。二者数学语义等价的前提是对应的 projection、数值和 RoPE 正确，性能模型不仿真模型数值误差。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="MLA：Absorbed 与 Expanded 的数据路径" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>MLA：Absorbed 与 Expanded 的数据路径</title><defs><marker id="attention-17-fig26a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">MLA：Absorbed 与 Expanded 的数据路径</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Compressed KV record</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">512 latent + 64 rotary；每 token 共享</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Decode absorbed</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">q_absorb → 576-d QK，512-d PV</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Prefill expanded</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">gather / KV-up → 192-d K、128-d V</text><rect x="24.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="248.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Online softmax</text><text x="248.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">累加 latent；再 v_up</text><rect x="488.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="712.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Online softmax</text><text x="712.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">展开 K/V 的 FA core；合并历史块</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Output projection</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">module 边界才收费</text><path d="M480.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-17-fig26a)"/><path d="M480 119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-17-fig26a)"/><path d="M248.0 190 V202 H248.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-17-fig26a)"/><path d="M712.0 190 V202 H712.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-17-fig26a)"/><path d="M248.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-17-fig26a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">core、forward_mha、module 的输入状态不同；不能对同一次 projection 重复计时。</text></svg>
<figcaption>图 17　MLA：Absorbed 与 Expanded 的数据路径</figcaption>
</figure>


给定 B=1,L=4096，BF16 latent unique payload 为 $4096\times576\times2=4.5$ MiB；128 个 head 的完全展开 K/V payload 是 $4096\times128\times(192+128)\times2=320$ MiB（不含 RoPE 共享优化）。这说明 decode 可以用较大的 QK/PV 计算换取内存；实际 L2 仍会按 head group / V partition 重复读 latent。存储量不等于物理 bandwidth，更不等于 latency 比例。

#### 3.7.2 Absorbed worker：保留 split 与实际 active split

`worker_geometry.work` 从 card 的 head tile $h_t$、partner $p_c$、V partitions $v$、KV tile $k_t$ 计算 $h_g=128/h_t$。当 external (partners=2) 时 base grid x/y=(2,1)，否则 (1,$h_gv$)。令 $n=\lceil L/k_t\rceil$，$z=\min(\lceil8192/(2k_t)\rceil,\lfloor G/(base_xbase_yB)\rfloor)$，$a=\min(z,n)$，$j=\lceil n/z\rceil$。若 n>z，发行 tile 数 $\hat n=zj$，否则为 n。这样把最后一轮真实发射与有效 tile 分开：

$$F_{logical}=2B\cdot128\cdot L(576+512),\quad F_{issued}=2B\cdot128\cdot\hat n k_t(576v+512).$$

V partition=2 时 QK 工作可能重复；不能仅将 logical FLOPs 按 KV 长度补齐。unique KV=$B\lceil L/32\rceil32\cdot1152$，requested 再乘 $h_gv$；L2 operand 用 issued tile 及 query head fragment 生成。external reducer 的 partial O 和 stats bytes=$B\cdot128\cdot a(512\times2+8)$，workspace 按 reserved z 而非 active a 分配。若 split 不产生 external partial，不另加 reducer。

`decode` 计算 `demand(qty)`=operand×校准读比例+partial×write ratio，再减 first geometry 的 baseline（按 L2 rate 比归一），得到 exposed L2 demand；steady tile service 按 serial−1；cold ready 减 append credit 和 serial overlap。公式为

$$T=T_{warm\_shell}+T_{page}+\max(0,L_{cold}-L_{append}-L_{overlap}\mathbf1_{j>1})+\max(T_H,T_{L,exposed},(j-1)t_{tile}/r_f)+T_{merge}.$$

例如 `attention_mla_paged_bf16_core.json`，B=1,L=34，page=32，card q_tile=16、v_parts=2、kv_tile=256、partners=1；h_g=8，z=9，active splits=1、active CTAs=16。unique 73,728 B，requested 1,179,648 B，logical 9,469,952 FLOPs，issued 109,051,904 FLOPs。CPU 得 shell=10.24、page≈0.000003、ready=9.453650、attention=0.042220（HBM 主导）、无 merge，共 **19.735873 µs**。这说明在特定 very-short-L profile 上 ready/shell 的组合服务远比 logical FLOPs 重要；不能拿其直接估算新库版本的启动。

#### 3.7.3 Expanded：history workspace 分块与 softmax 合并

当前 chunk 路径先处理本步 causal 区间，再处理历史的 rectangle。`history_chunks` 按 workspace token 容量及 page=32 对齐逐段打包各请求。教学例 B=2,p=96,workspace=128，则 chunk0=(request0 的 96, request1 前 32)，chunk1=(request1 后 64)；实际 `history_chunks` 保存 starts,lengths。各 history chunk 都与本步全部 Q 形成矩形，不把 q 的 causal mask 再套历史。每个 chunk 独立计算 `(m,l,u)`，merge 采用稳定 softmax：对两个块 $m=\max(m_a,m_b)$，$l=e^{m_a-m}l_a+e^{m_b-m}l_b$，$u=e^{m_a-m}u_a+e^{m_b-m}u_b$。不能将两个已归一化的 O 直接平均。

`expanded.consume` 的 `forward_mha` 对历史先 gather latent（FP8 时含 dequant），`gather` 用分段流量系数、36 MB kink；对 current/history 都计算 `kv_expand`：$F=2rows\cdot512\cdot32768$，第一 128 rows 被 first service 覆盖，额外 tensor work $2[rows-128]_+\cdot512\cdot32768$ 除有效 rate。concat 单独按 bytes。随后根据 current causal schedule 或 history rectangle 生成 tile $m,k$ 与 count T，issued=640Tmk。设 $Q_r=nq\cdot128$，unique=(Qr+128rows)×640，L2=(Qr+Tk)×640，cold 若工作集超过容量则为 unique。核心为

$$T_{rect}=x+y\,n\lceil q/m\rceil/r_f+\max(zF_{issued}/(10^9r_T)+uQ_r/(10^4r_S),B_L/R_L,B_H/R_H).$$

`core` 边界不收 gather/expand/concat；`forward_mha` 包含相应操作。若实际 route 需要未验证 FA4 split，拒绝。`transfer` 以实际中间输出及 LSE 体量和次数估计 merge/copy；不使用全局 score matrix 流量。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="Chunk MLA 的 workspace、current 与 history 合并" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Chunk MLA 的 workspace、current 与 history 合并</title><defs><marker id="attention-18-fig27a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Chunk MLA 的 workspace、current 与 history 合并</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Current q rows</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">当前 latent → expand、concat</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">History p rows</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">page-aligned chunks → gather、dequant、expand、concat</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Causal core</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">current causal pairs</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Rectangular core</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">每个历史块与本步 Q 计算</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">LSE / partial output</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">按 producer-consumer 关系 copy / merge</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Final O</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">归一化合并结果；module 另含其他 projection</text><path d="M248.0 107 V119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-18-fig27a)"/><path d="M712.0 107 V119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-18-fig27a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-18-fig27a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-18-fig27a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">当前 Program 按真实阶段序列串行 join；图分支表示数据依赖，不承诺并行 kernel。</text></svg>
<figcaption>图 18　Chunk MLA 的 workspace、current 与 history 合并</figcaption>
</figure>


实际 `attention_chunk_bf16_forward_mha`：B=1,q=63,p=128，一个 history chunk。current 有效 pairs/head=2016，history=8064，逻辑 core 总 $640\times128\times(2016+8064)=825,753,600$ FLOPs；profile CPU 结果（同名阶段合计）：

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| kv_expand | 11.328000 | 见该路径定义 |
| concat | 9.548796 | 见该路径定义 |
| current | 6.672797 | 见该路径定义 |
| gather | 7.285610 | 见该路径定义 |
| history | 6.672797 | 见该路径定义 |
| merge | 3.356169 | 见该路径定义 |


上述服务按 Program stage 顺序实际串行，合计 44.864169 µs。`kv_expand` 和 `concat` 分别有 current 与 history 两次，不能只根据总 q 计费。对应 `attention_chunk_bf16_core` 只预测已展开数据的 core 和其合并，计时不同。

#### 3.7.4 MLA module：从 hidden state 到输出

实际 H=7168 的 module input projection $(M,2112,7168)$ 输出 latent 与 query 低秩输入，dual norm 后 q projection $(M,24576,1536)$。RoPE、kv_update 为不同 data paths。decode grouped q_absorb、latent core 和 V-up，prefill current KV expansion 与 output copy。`projection` 复用 GEMM 的独立 projection service，注意 `input_quantization=upstream` 的边界，而不是逐次都计量化。B=4,L=512、FP8 KV、FP8 block weights 的仓库 module CPU latency=80.314969 µs；详细 stage 服务：

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| input_proj | 7.965377 | 见该路径定义 |
| dual_norm | 2.048000 | 见该路径定义 |
| q_proj_quant | 2.048000 | 见该路径定义 |
| q_proj | 8.454032 | 见该路径定义 |
| rope | 3.900876 | 见该路径定义 |
| kv_update | 2.048000 | 见该路径定义 |
| q_absorb | 4.387794 | 见该路径定义 |
| q_prepare | 2.048000 | 见该路径定义 |
| core | 9.114182 | 见该路径定义 |
| core_reduction | 3.860055 | 见该路径定义 |
| v_up | 4.387794 | 见该路径定义 |
| output_proj_quant | 5.444072 | 见该路径定义 |
| output_proj | 24.608787 | 见该路径定义 |


这里有 external reduction，module 的 stage 不是 standalone absorbed prepared kernel 简单重放；后者的 BF16 KV 路径与这个 FP8 KV/module 边界不等同。对应的源代码 `worker.module`、`gemm/recipes/sm100/projection.py`；`worker_geometry.static_features/varlen_features/ragged` 为 prefill actual dispatch 的几何与组合服务特征，不能把 coefficient 当独立硬件峰值。

### 3.8 V4 SWA/CSA/HCA：压缩发布、索引与 module critical path

`family_runtime.matches` 选择 `deepseek_v4`；`families/compile.py::dispatch` 按 boundary 调用 v4.decode/csa/csa_indexer/compressor/worker_module。`layouts.py` 管理专有模型 shape、cache records 与 projection；V4 ratio 按 SWA=0、CSA=4、HCA=128，逻辑可见范围需独立区分 window 与已提交 compressed rows。V4 core `decode.py` 建 tile 数、split/merge geometry、cache memory terms 与 tile/first service；CSA `csa.py` 另外从实际或合成选择生成 sparse sector/row locality；indexer `csa_indexer.py` 区分 sampled、filtered、cooperative 等扫描/选择路由，扫描可见压缩候选而非只扫描最终 top-k；compressor `compressor.py` 按 ratio、past、是否跨 commit boundary 生成状态读写/投影/有效 publish payload，C4 可能用当前和前一窗口，C128 用当前窗口。不能将 compressor 当每 token 都写完整压缩 cache。

Module `worker_module.py` 生成各 projection、norm、RoPE、SWA 更新与压缩、indexer、core、output 等 stage DAG。`batch.apply_batch` 按实际 graph batch 计算辅助投影/窗口更新等。CSA `critical.compile_work` 替换 main/index compressor 与 prepare_resource_wait 的 service：由有效 rows、读写字节、竞争 CTA pressure、冷/热 commit 测量求各支路 timing；`pressure=min(1,(query_projection+index_query contenders)/SM)`；最后 finish=max(前驱结束)+duration，`last_branch` 表示主/索引 compressor、window update、index RoPE 中最后就绪者。存在经过测量的资源干扰项，但不是全局动态仲裁。注意 graph-batch padding、可见 state 版本与请求数分开。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-label="图　V4 CSA 模块的准备分叉与发布关键路径（简化）" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　V4 CSA 模块的准备分叉与发布关键路径（简化）</title><defs><marker id="attention-19-atv4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　V4 CSA 模块的准备分叉与发布关键路径（简化）</text>
<path d="M480.0 115 V129.0 H170.7 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-19-atv4a)"/>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-19-atv4a)"/>
<path d="M480.0 115 V129.0 H789.3 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-19-atv4a)"/>
<path d="M789.3 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-19-atv4a)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-19-atv4a)"/>
<path d="M170.7 209 V270.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-19-atv4a)"/>
<path d="M480.0 209 V270.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-19-atv4a)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">input projection / norm</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">graph batch、shared projection</text>
<rect x="24.0" y="143" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">query / SWA</text>
<text x="170.7" y="187" text-anchor="middle" font-size="11" fill="currentColor">window update / RoPE</text>
<rect x="333.3" y="143" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">main compressor</text>
<text x="480.0" y="187" text-anchor="middle" font-size="11" fill="currentColor">state read/write / main publish</text>
<rect x="642.7" y="143" width="293.3" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="789.3" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">index compressor + query</text>
<text x="789.3" y="187" text-anchor="middle" font-size="11" fill="currentColor">index publish / index RoPE</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">indexer</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">依赖 index ready，scan / select</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">CSA main attention</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">依赖 main、SWA、selected IDs；再 output projection</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">compile_work 按已测 pressure 修正准备阶段；不是所有支路完全独立</text></svg>
<figcaption>图 19　V4 CSA 模块的准备分叉与发布关键路径（简化）。compile_work 按已测 pressure 修正准备阶段；不是所有支路完全独立</figcaption>
</figure>

#### 3.8.1 SWA/CSA/HCA 的可见性和状态更新

设已有 p 个 token，当前第 p+1 个 token 到达，窗口 W=128。SWA 可见 $v=\min(p+1,W)$。HCA 压缩比例 r=128，已发布记录数 $c=\lfloor(p+1)/r\rfloor$，CSA 比例4，main core 使用 selection $I\subseteq\{0,\ldots,c-1\}$。这里是两种数据池：raw window 和 compressed history；其逻辑记录不是简单去重的原始 token，不能把两套输出分别 softmax 后相加。对 compressor，只有跨 group boundary 才发布完整压缩记录；例如 p=127→128 时生成一个 HCA record，p=128→129 时没有新 record（仍有中间状态服务）。源码 `compressor.geometry/traffic` 决定 ring 读写及 publish。并非每个 token 都写一份完整压缩历史。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="V4：Window、Compressed Pool 和索引分支" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>V4：Window、Compressed Pool 和索引分支</title><defs><marker id="attention-20-fig28a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">V4：Window、Compressed Pool 和索引分支</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">当前 token / query</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">p → p+1，Q projection，SWA append</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">SWA raw window</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">固定窗口内的 raw records</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Compressor</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">group 状态更新，commit 时发布 record</text><rect x="24.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="248.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Window selection</text><text x="248.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">合法最近 token</text><rect x="488.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="712.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">CSA indexer / HCA full</text><text x="712.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">CSA 全候选扫描 → selected；HCA 可见 compressed</text><rect x="24.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="248.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Sparse core</text><text x="248.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">联合归一化；raw 与 extra 两类 tile</text><rect x="488.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="712.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Publication dependencies</text><text x="712.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">读取相应版本，必要等待 main/index</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Output projection</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">module 才含所有前后 projection</text><path d="M480.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-20-fig28a)"/><path d="M480 119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-20-fig28a)"/><path d="M248.0 190 V202 H248.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-20-fig28a)"/><path d="M712.0 190 V202 H712.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-20-fig28a)"/><path d="M248.0 273 V285 H248.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-20-fig28a)"/><path d="M712.0 273 V285 H712.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-20-fig28a)"/><path d="M248.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-20-fig28a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">V4 的 r=4/128 与 V4.1 的 r=1/2 是不同 layout 和 recipe。</text></svg>
<figcaption>图 20　V4：Window、Compressed Pool 和索引分支</figcaption>
</figure>


#### 3.8.2 HCA/SWA prepared decode：从 raw/extra tile 到 split/reducer

`decode.geometry` 按请求 $t_i=\lceil v_i/TILE\rceil+\lceil c_i/TILE\rceil$，按 `schedule` 得 split、critical tiles、active main/combine 与 partial。memory_terms 计算 main reads/writes、unique input 与 replay footprint F。cold 的 resident=0，hot resident=$\min(1,C_{L2}/F)$；misses=unique×(1−resident)。服务公式（源 `decode.estimate`）：

$$T_{main}=t_{setup}+ (t_{critical}-1)t_{tile}+\alpha_L B_{main}/R_L +\mu t_{first}+B_{miss}[1/R_H-1/R_L]_+.$$

若 split dispatch，combine PDL 可在 main 尾部提前一个校准 overlap（不大于 main）；tail=$t_{setup,c}+(\max s_i-1)t_{per\_split}+\alpha_c B_{combine}/R_L$（empty partial 走专门项）。总 makespan=$T_{main}+T_{combine}-T_{overlap}$。这是实际阶段依赖与协议近似，不是 runtime 动态共享 HBM 竞争。`family_split.json` 输入 p=65713，visible=65714、raw=128、compressed=513，TILE=64，因此 tile count=2+9=11，split=11、critical=1、partial=11。该 CPU core 结果为 **16.972503 µs**，服务组成：

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| main | 10.629091 | 见该路径定义 |
| combine | 10.151045 | 见该路径定义 |
| pdl_overlap | 3.807633 | 见该路径定义 |


#### 3.8.3 CSA module：分支 critical path 不是分项总和

`family_v4.json` p=4096，CSA module 的 main/index compressor 及 query/index 分支同时具备 publication 依赖；新压缩 record 数由实际 p+1 决定。CPU 结果 90.895143 µs；下表为模块高层服务聚合（不是每一支独立硬件资源时间）：

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| input_projection | 10.962462 | 见该路径定义 |
| rmsnorm | 2.048000 | 见该路径定义 |
| prepare | 28.203869 | 见该路径定义 |
| core | 24.750895 | 见该路径定义 |
| output_projection | 24.929918 | 见该路径定义 |


代码 `critical.compile_work` 的 `prepare_resource_wait` 是基于已测 pressure/branch contention 的校准调整，故 prepare 是关键路径相关服务，不是把 main/index compressor 的独占测量直接相加。若研究新的 compressor 与 indexer 互相竞争，先用匹配的并发干预 probe 辨识，而不是仅调 prepare 总耗时。

### 3.9 V4.1：MegaAttention、C1/C2、模式与缓存物理 sector

`families/v41/decode.py` 根据 ratio、page tables、graph batch、SWA/压缩选中位置生成 `physical_rows/geometry`。SWA record 528B、compressed 288B（layout 中 payload + scales），按 pool/block/stride 及 32B sector 去重 scale；不同 page 上同数量 selected slots 的 sector visits 可不同。每 request tile 数按窗口+extra（compressed 路径）或有效 raw rows 取 ceil；graph padding 另计 issued slots。逻辑 valid FLOPs=$4HEADS·DIM·(valid_swa+valid_selected)$，issued=$4HEADS·DIM·TILE·sum(tiles)$。`memory_service` 以 active=min(SM,graph_batch)，用 L2 requested+Q/O、HBM unique+Q 两种 volume。Prepared core 估计：

$$T= T_{map}+setup+\max(tile\_us(maxTiles-1),T_{L2})+pagePlacement+refill.$$

`pagePlacement` 是 hot C1 完整 tile 与 page 的经验项；cold refill 包括 variant/low-CTA/曝光 HBM/page visit 项。`map` 仅压缩路径；fused RoPE/sparse attention/output quant 是组合服务。Index `indexer.py` 按 compressed visible、candidate capacity、scan grid、topk/cluster、mapping 算工作；Full 发布 candidate/main/index，Reindex 只在已有 candidate 域筛选，Reuse 不重复 indexer；压缩 store 与 SWA replay 是独立计时路径（`replay.py` 针对 prefill，记录 c1_append/c2_append/swa_rebuild）。

Module `v41/resources.py` 不直接相加 standalone core/compressor/indexer 的测得时间。其 `geometry` 重用 core/index/store 工作量，`services` 重算 MXFP8 与 BF16 split-K projection、norm、SWA、save/main_store/index_store，权重 cold proxy=$\max(0,1-C_{L2}/\sum W)$；projection=$launch+overhead+max(compute,memory)$。index scan=max(L2 read/tile rate, issued FLOP/rate, scan_wave service)，之后 candidate publish/mask/topk。core terms 含 waves=ceil(graph_batch/SM)、tail=max(max tiles,ceil(sum tiles/SM))−1、compressed flag、page visits、refill；core=$launch+waves(first+flag·extra)+max(tile·tail,L2)+page·visits+exposure·refill$，压缩分支另计 index mapping。`worker_module.schedule` 依 mode 构建实际 fork/join；不把 V4 与 V4.1 共用同一 state/layout。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" role="img" aria-label="图　V4.1 模式与状态数据路径" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　V4.1 模式与状态数据路径</title><defs><marker id="attention-21-atv41a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　V4.1 模式与状态数据路径</text>
<path d="M248.0 115 V129.0 H170.7 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-21-atv41a)"/>
<path d="M248.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-21-atv41a)"/>
<path d="M248.0 115 V129.0 H789.3 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-21-atv41a)"/>
<path d="M712.0 115 V129.0 H170.7 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-21-atv41a)"/>
<path d="M712.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-21-atv41a)"/>
<path d="M712.0 115 V129.0 H789.3 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-21-atv41a)"/>
<path d="M170.7 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-21-atv41a)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-21-atv41a)"/>
<path d="M789.3 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-21-atv41a)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-21-atv41a)"/>
<path d="M480.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-21-atv41a)"/>
<rect x="24.0" y="49" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">SWA pool</text>
<text x="248.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">新 token / window state</text>
<rect x="488.0" y="49" width="448.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="712.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">compressed pool</text>
<text x="712.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">main/index / C1,C2 / ring</text>
<rect x="24.0" y="143" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="170.7" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Full</text>
<text x="170.7" y="187" text-anchor="middle" font-size="11" fill="currentColor">更新压缩、候选、index</text>
<rect x="333.3" y="143" width="293.3" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Reindex</text>
<text x="480.0" y="187" text-anchor="middle" font-size="11" fill="currentColor">已有候选上重新选择</text>
<rect x="642.7" y="143" width="293.3" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="789.3" y="168" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Reuse</text>
<text x="789.3" y="187" text-anchor="middle" font-size="11" fill="currentColor">引用已发布版本</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">physical selected rows</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">SWA + selected compressed；page/scale sectors</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">MegaAttention</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">mapping + fused core + output quant</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">State publication</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">main / index / topk / candidates；下一层消费</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">模式改变工作与版本，不代表物理 cache 一定命中</text></svg>
<figcaption>图 21　V4.1 模式与状态数据路径。模式改变工作与版本，不代表物理 cache 一定命中</figcaption>
</figure>

#### 3.9.1 V4.1 的物理 sector：为什么相同 top-k 不代表相同字节

`v41.decode.geometry` 对每个 raw/compressed tile 分别枚举物理 slot；设 page block $b_p$，stride s，payload per record d，scale per record v，某 slot x 的 scale sector 编号

$$\sigma(x)=\left\lfloor\frac{\lfloor x/b_p\rfloor s+b_p d+(x\bmod b_p)v}{32}\right\rfloor.$$

单 tile 请求 $|I|d+32|\{\sigma(x):x\in I\}|$，跨 tile/request 的 unique 对 data slot 和 scale sector 分别去重。代码使用池内各自的 identity，不将 raw 与 compressed 合并。记录 count、allocated pages、请求 sector 与 unique sector 分开。以 compressed d=256、scale=32（record=288）为例应以源码的 DATA/RECORD 分解计算；如果选中两个 scale 位于同一 32B sector，去重只影响 scale 请求，payload 仍分别计入。**一般公式适用于该代码布局；不把示例拆分当作所有格式。**

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="V4.1：物理索引决定 sector 与 page visits" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>V4.1：物理索引决定 sector 与 page visits</title><defs><marker id="attention-22-fig29a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">V4.1：物理索引决定 sector 与 page visits</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Selected logical IDs</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">SWA recent + compressed top-k</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Page mapping</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">pool、block、stride、physical slot</text><rect x="24.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="248.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Payload demand</text><text x="248.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">每条实际 record 的 data bytes</text><rect x="488.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="712.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Scale demand</text><text x="712.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">同 tile 内去重 32B sector</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Requested / unique</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">跨消费者重复请求、跨对象物理去重</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Core service</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">L2/HBM、max tiles、page visit、hot/cold refill</text><path d="M480.0 107 V119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-22-fig29a)"/><path d="M480.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H248.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-22-fig29a)"/><path d="M480 202 H712.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-22-fig29a)"/><path d="M248.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-22-fig29a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-22-fig29a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">tile 内和全调用 unique 的去重作用域不同。</text></svg>
<figcaption>图 22　V4.1：物理索引决定 sector 与 page visits</figcaption>
</figure>


仓库 `family_v41.json` 是 C1 full module，B=1,p=128，visible=129，raw=128，compressed selected=129；tile=64、physical issued slots=320，logical=33,685,504 FLOPs，issued=41,943,040 FLOPs。记录名义 payload=67,584+37,152=104,736 B，而模型 sector requests=104,800 B、unique=104,768 B。page visits=9，compressed visits=3；graph 另计 query read=65,536 B、output=33,792 B、mapping=4,096 B。差异来自真实 layout 和 sector 去重口径，不是额外产生逻辑 token。Prepared core 公式中 serial = $(\max tiles-1)t_{tile}$，与 L2 服务取 max；hot C1 page placement 与 cold refill 是对应 profile 的增量，不同 cache 协议不可同时收取。

#### 3.9.2 Full、Reindex、Reuse：索引器如何真正重算

C1 Full 发布 candidate blocks 与 top-k；Reindex 只在已有候选域筛选，但当前实现仍按 **全部可见 compressed lengths** 构造 scan splits 和 tensor FLOPs，不等于只对候选 token 执行 QK。`v41.indexer.geometry` 的 $n_i$ 为 compressed visible，scan splits $s=\sum_i\lceil n_i/SPLIT\rceil$，active=min(s,SM)，waves=ceil(s/SM)。$F_{scan}=2\sum_i n_iH_{idx}128$。Reindex 的 eligible count 由 candidate blocks 每个有效长度求和，selected=min(eligible,TOPK)；workspace 按预留 logits width 计算，非 selected count。Full/C1 另产生候选 score/位置，Reindex 则生成 mask。Reuse 不再扫描，直接引用已有选择（仍有索引引用字节记录）。

$$T_{index}=\sum_{s\in stages}\theta_s^T x_s,$$

x_clear=(1)，x_scan=(1, [waves−1]_+, scan_l2_us)，x_publish 或 x_mask=(1,B/32)，topk feature 按 visible n 与 TOPK、16384 分段、cluster 校准。实际 `family_index1reindex.json` n=649，eligible=649，selected=512，3 scan splits、1 wave，index_scan_requested=108,696 B，logits workspace=98,304 B，candidate mask workspace=3073 B，tensor work=5,316,608 FLOPs；各阶段 CPU 服务为：

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| clear | 0.981307 | 见该路径定义 |
| scan | 3.455772 | 见该路径定义 |
| mask_candidates | 3.366186 | 见该路径定义 |
| topk | 3.369167 | 见该路径定义 |


共 11.172431 µs。Reuse prepared indexer 的零扫描时间是该边界的语义，不意味着 module 没有 main core、mapping 或 output 成本。

#### 3.9.3 Compressor、C1/C2 的 publish boundary

`compressor.geometry` $c_i=\lfloor(p_i+1)/r\rfloor$，当 $(p_i+1)\bmod r=0$ 发布 $c_i-1$，否则只更新内部状态。实际 save CTA=$m+\lceil m/2\rceil$（C2）或 m（C1），main/index store 按 graph batch m 启动；wk 的 issued=$2m512\cdot128$，useful 只按 publish_count。`family_ring.json` r=2,p=282→283，因此 visible compressed=141，publish=0，state write=1、read=0，但 launch save=2、main_store=1、index_store=1，wk issued=131,072、useful=0。CPU 结果 6.585086 µs，不能以 publish_count=0 判为零时间。对 p=283→284，才发布第 141 条（0-based）记录。

#### 3.9.4 Module 的实际 DAG 与独立 core 的不同

`v41/resources.py` 的 projection resource 与 family core/scan 几何重建成 `worker_module.schedule` 的 graph。`input_qkv`、`compressor_projection` 与 `input_index_weight` 分支由 input_join 连接；norm/query/SWA/save/main_store/index_store/index_q 等形成 query 和 publication 的必要依赖。Indexer 读取已发布状态，main core 需要 mapping、SWA 与 compressed state；output_grouped 和 output_b 只在 core 结束后推进。具体 overlap 和共享资源近似由 recipe 决定，不能从同名分支的 service_us 直接相加。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="V4.1 Full module：publication 与 index-to-core" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>V4.1 Full module：publication 与 index-to-core</title><defs><marker id="attention-23-fig30a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">V4.1 Full module：publication 与 index-to-core</text><rect x="24.0" y="49" width="293.3333333333333" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="170.66666666666666" y="72" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Input QKV</text><text x="170.66666666666666" y="92" fill="currentColor" text-anchor="middle" font-size="11">query / KV projection</text><rect x="333.3333333333333" y="49" width="293.3333333333333" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Compressor projection</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="11">main/index 的输入</text><rect x="642.6666666666666" y="49" width="293.3333333333333" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="789.3333333333333" y="72" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Index weight</text><text x="789.3333333333333" y="92" fill="currentColor" text-anchor="middle" font-size="11">full indexer input</text><rect x="24.0" y="132" width="293.3333333333333" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="170.66666666666666" y="155" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Norm / query</text><text x="170.66666666666666" y="175" fill="currentColor" text-anchor="middle" font-size="11">query prepare</text><rect x="333.3333333333333" y="132" width="293.3333333333333" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">SWA / save</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="11">raw append / compressor</text><rect x="642.6666666666666" y="132" width="293.3333333333333" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="789.3333333333333" y="155" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Main / index store</text><text x="789.3333333333333" y="175" fill="currentColor" text-anchor="middle" font-size="11">publication / wk / index_q</text><rect x="24.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="248.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Full or Reindex</text><text x="248.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">candidate/scan/top-k；reuse 跳过</text><rect x="488.0" y="215" width="448.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="712.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">State publication</text><text x="712.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">必要的 main/index/SWA 版本</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Core</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">mapping + sparse tile service</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Output grouped / B</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">真实 module 输出路径</text><path d="M170.66666666666666 107 V119 H170.66666666666666 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-23-fig30a)"/><path d="M480.0 107 V119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-23-fig30a)"/><path d="M789.3333333333333 107 V119 H789.3333333333333 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-23-fig30a)"/><path d="M170.66666666666666 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M789.3333333333333 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H248.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-23-fig30a)"/><path d="M480 202 H712.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-23-fig30a)"/><path d="M248.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-23-fig30a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-23-fig30a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">示意 DAG 的逻辑分支；实际节点、join 与服务以 family_v41.json 的 timeline 为准。</text></svg>
<figcaption>图 23　V4.1 Full module：publication 与 index-to-core</figcaption>
</figure>


同一 C1 full module 的 CPU latency=135.915298 µs；以下逐 stage 服务方便定位，**不能全部加总**：

| 阶段 | service (µs) | lane / 解释 |
| --- | --- | --- |
| input_qkv | 10.472992 | 见该路径定义 |
| compressor_projection | 6.139475 | 见该路径定义 |
| input_index_weight | 5.357235 | 见该路径定义 |
| input_join | 1.897250 | 见该路径定义 |
| input_context | 0.000000 | 见该路径定义 |
| norm | 2.048000 | 见该路径定义 |
| query | 4.649875 | 见该路径定义 |
| swa | 2.048000 | 见该路径定义 |
| save | 2.048000 | 见该路径定义 |
| query_join | 1.897250 | 见该路径定义 |
| main_store | 2.048000 | 见该路径定义 |
| wk | 0.938320 | 见该路径定义 |
| index_store | 2.048000 | 见该路径定义 |
| index_q | 3.961498 | 见该路径定义 |
| publication_join | 1.897250 | 见该路径定义 |
| prepare_context | 0.000000 | 见该路径定义 |
| indexer | 50.346320 | 见该路径定义 |
| index_to_core | 0.895500 | 见该路径定义 |
| core | 29.291762 | 见该路径定义 |
| output_grouped | 7.841094 | 见该路径定义 |
| output_b | 15.682187 | 见该路径定义 |
| output_join | 0.000000 | 见该路径定义 |
| output_context | 0.000000 | 见该路径定义 |


`replay.py` 的 SWA replay 另一个 prefill boundary：根据 prefix hit、scheduled tokens、真实需要重算的 token 及 layer mode，生成 c1_append/c2_append/swa_rebuild 等工作与 layer graph；并非简单增加相同 decode core。`family_replay.json` p=0,query=1084,prefix_hit=512，CPU 总 1350.379759 µs（该特定 replay 计时图）。Graph padding、decoder graph tokens、cache delta 是独立字段；不能用 1084−512 的差替代所有层的 state workload。仅在当前源码支持的布局与模式内使用。

### 3.10 GDN/KDA：递归、chunk、speculative state

数学上 delta rule 基于每 head 的矩阵 state $S_t$、衰减、$S_t k_t$、残差与 rank-one update，再由 $q_t$ 读出；具体 GDN/KDA gate、norm、conv 不完全相同。它不形成传统 QK/PV 可见序列；状态 $128×128×4=65536$ bytes/head。`delta/recurrent.py::geometry` 区分 graph padding、state tile rows、threads/register/SMEM 容量与 active CTA；`demand` 计算 state footprint、L2 state read/write + vector I/O，hot fraction 决定 resident，cold 时仅有限 dirty writeback credit。对于 n=issued heads、D=128，work 分 `decay=nD²`,`matvec=nD(2D−1)`,`residual=2nD`,`rank_one=2nD²`,`readout=nD(2D−1)`，另有 qk_norm、KDA conv/output norm gate；SFU 不强行换算成 FMA。`estimate` 使用 per-SM scalar proxy、状态 tile probe 与 HBM packet service，fill→并行 steady demands→publication；不套 causal pair/GEMM roofline。

`delta/chunk.py` 的 GDN/KDA 分别根据 chunk geometry 构造 prefix/state, intra/UT/solve, propagation/output 等 stage 需求，KDA/GDN 的具体 kernel sequence、checkpoint 与可见 state 由各自配方确定。`delta/module.py` 把实际 input/output projection、convolution、vector/state services 组成图；分步输入按 state_chain 更新而非仅根据总 tokens 计时。`delta/speculative.py` 处理 q∈归档支持长度的 verify、padded batch 与 private checkpoint slots；`family_state.bind` 创建 recurrent/conv 的 read、每个 draft slot 的 publish/commit、正式 state 对 accepted prefix 更新，pending slot 与 visible canonical state 区分。`commit_speculative(result,accepted)` 对 pending request ids 必须逐一提供 accepted 数，`decision` 要求 1≤accepted≤q，version=past+accepted，slot=accepted−1，discard suffix；返回下一请求字段，不重新运行 kernel、不直接改变上层 KV 管理器。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" role="img" aria-label="图　Delta 状态依赖与 speculative 提交" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" width="100%">
<title>图　Delta 状态依赖与 speculative 提交</title><defs><marker id="attention-24-atdeltaa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图　Delta 状态依赖与 speculative 提交</text>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-24-atdeltaa)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-24-atdeltaa)"/>
<path d="M480.0 303 V317.0 H248.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-24-atdeltaa)"/>
<path d="M480.0 303 V317.0 H712.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-24-atdeltaa)"/>
<path d="M248.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-24-atdeltaa)"/>
<path d="M712.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#attention-24-atdeltaa)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">state S_p / conv</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">版本 p；FP32 recurrent matrix</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">decode / chunk / verification</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">decay → matvec/residual → rank-one → readout</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">输出 token / draft checkpoints</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">各 draft slot 有独立版本</text>
<rect x="24.0" y="331" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="248.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">accepted prefix</text>
<text x="248.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">commit p+a；slot a−1</text>
<rect x="488.0" y="331" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="712.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">discarded suffix</text>
<text x="712.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">丢弃后缀 slot；不重算 kernel</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">next request state</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">上层持有 ownership；按 version 检查</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">rollback 是逻辑版本决策，不代表已消耗访存服务被撤销</text></svg>
<figcaption>图 24　Delta 状态依赖与 speculative 提交。rollback 是逻辑版本决策，不代表已消耗访存服务被撤销</figcaption>
</figure>

#### 3.10.1 Delta rule 的矩阵状态：为什么不需要全量历史 KV

用一条 head 的通用列向量符号说明（不是 GDN/KDA 全部 gate 公式）：$S^-_t=D_t\odot S_{t-1}$，$\hat v_t=S^-_tk_t$，$e_t=\beta_t(v_t-\hat v_t)$，$S_t=S^-_t+e_t k_t^T$，$o_t=S_tq_t$。GDN 与 KDA 的 decay、gate、conv 和 layout 不同，但状态依赖 $S_{t-1}\to S_t$ 是共同的。D=128 的 FP32 state 每 head 65,536 B；32 heads 的单请求为 2 MiB；这不是每生成一个 token 就增加 2 MiB 的 KV cache，而是状态读写与更新。实际 scratch、conv、spec checkpoints 需要额外容量。

按 `recurrent.demand` 的工作量，D=128、单 issued head：decay=16,384 scalar work，matvec=32,640，residual=256，rank-one=32,768，readout=32,640（合计 114,688，尚不含 norm/conv/gate 等）。状态 read+write 最小 logical volume=131,072 B/head；若 hot，HBM 可能更少但 L2 状态服务仍发生。算术工作量必须按各自的 scalar/tensor/SFU service 来解释，不要直接把这 114,688 全部作为同类 Tensor FLOPs。实际 `geometry` 考虑 launched/active heads、SM 及 state tile；`pipeline` 使用匹配的 state tile 与 vector service、memory 竞争近似，不按历史 L 乘 FLOPs。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="Delta Attention：状态版本与本地资源" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Delta Attention：状态版本与本地资源</title><defs><marker id="attention-25-fig31a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Delta Attention：状态版本与本地资源</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">State S(t−1)</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">FP32 matrix + conv state</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">New token</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">Q/K/V、gate、decay</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Decay + matvec</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">读状态；预测 v̂</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Residual / rank-one update</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">e kᵀ 更新状态</text><rect x="24.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="248.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Readout</text><text x="248.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">S(t) q；output gate / projection</text><rect x="488.0" y="298" width="448.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="712.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">State publish</text><text x="712.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">写新版本；speculative 则私有</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Next token</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">消费已提交状态；不扫描全历史 KV</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-25-fig31a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-25-fig31a)"/><path d="M480.0 273 V285 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 285 H248.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-25-fig31a)"/><path d="M480 285 H712.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-25-fig31a)"/><path d="M248.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 356 V368 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-25-fig31a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">GDN/KDA gate 与 chunk 算法各自定义；这是共同依赖的数学示意。</text></svg>
<figcaption>图 25　Delta Attention：状态版本与本地资源</figcaption>
</figure>


#### 3.10.2 Chunk KDA/GDN：从 token recurrence 到实际并行算法

KDA `chunk.kda` 使用 inner=16 的 prepare 与 propagate；streams=B·h，active=sum ceil(q_i/16)·h，scratch=active×WORKSPACE_TILE。`split` 当 2streams≤SM 时使用不同 value_rows 与 probe。波数用 ceil(streams/SM) 再分双驻留与单驻留，`wave(q,prefix)` 将 first、完整 step 与尾部组合，checkpoint 时乘对应 service ratio。prepare stage 数据量=$n(3\cdot256+2)+scratch$，propagate=$scratch+512n+(2+checkpoint)state$，其中 n=总 token×heads。每 stage 的 `schedule` 用 pipeline、HBM、L2 lane 最大值，kernel barrier 串行 join：

$$T_{KDA}=\sum_{s\in\{prepare,propagate\}}\max(C_s,B_s/R_H,B_s/R_L).$$

GDN inner=64，若 streams×4≥SM，走 `flashinfer_chunked`，waves=ceil(streams/SM)，steps=ceil(max q/64)，service 含 UT、readout、额外 streams 和 step。否则 `flashinfer_cp` 分 UT、transfer、fixup、readout，cp 长度由源几何 rule 决定；短 segment 通过 heap earliest-free 分配避免虚假整 wave tail。`scratch` 是真实中间 state/workspace 口径，不能等于单一 recurrent state。依赖上 chunk prepare/scan 对应合法的 prefix/state 传播，分段之间用 state_chain 连接；并不把 Softmax 的 LSE merge 当作 recurrence merge。

实际 `family_kda_chunk.json` B=1,q=4,p=384，module CPU 总 207.896163 µs（包含 projection/conv/state/gate 等）。KDA core `prepare.pipeline=5.165467`，HBM=0.252866，L2=0.164904；`propagate.pipeline=13.856`，HBM=2.198131，L2=1.433485。按 fork/join，核心两 kernel =19.021467 µs，不是六项相加。GDN `family_gdn_chunk.json` B=8,q=64,p=384，当前 recipe 分步执行，module CPU 总=269.592159 µs；每步 `chunked.pipeline=36.058` 与对应 HBM/L2 lanes join，不能将 q×单 token decode latency 当作 chunk 结果。

#### 3.10.3 Speculative：可见状态与 pending checkpoint

`family_gdn_spec_4.json` p=112、q=4（draft_tokens=3），得到 4 个私有状态版本 113..116；CPU module 58.502790 µs。假设 accepted prefix=2（此处包含本次必接受 token，按实际 API 约定），`commit_speculative` 选择 slot=1、版本 114，丢弃 115/116；不能把整个 verify 的最终状态 116 提交给下一步。图中的四条 checkpoint 是存储/状态生命周期，而非表示四个完整独立 GPU kernel。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 434" role="img" aria-label="Speculative verify：提交 accepted prefix 而不是最后版本" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Speculative verify：提交 accepted prefix 而不是最后版本</title><defs><marker id="attention-26-fig32a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="432" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Speculative verify：提交 accepted prefix 而不是最后版本</text><rect x="24.0" y="49" width="912.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="480.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Canonical state</text><text x="480.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">version=112</text><rect x="24.0" y="132" width="216.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="132.0" y="155" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Private slot 0</text><text x="132.0" y="175" fill="currentColor" text-anchor="middle" font-size="11">113</text><rect x="256.0" y="132" width="216.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="364.0" y="155" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Private slot 1</text><text x="364.0" y="175" fill="currentColor" text-anchor="middle" font-size="11">114</text><rect x="488.0" y="132" width="216.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="596.0" y="155" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Private slot 2</text><text x="596.0" y="175" fill="currentColor" text-anchor="middle" font-size="11">115</text><rect x="720.0" y="132" width="216.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="828.0" y="155" fill="currentColor" text-anchor="middle" font-size="13" font-weight="650">Private slot 3</text><text x="828.0" y="175" fill="currentColor" text-anchor="middle" font-size="11">116</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Accepted prefix = 2</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">选 slot 1，canonical → 114；discard suffix</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Next request</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">past=114；重建正确的 state version</text><path d="M480.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H132.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-26-fig32a)"/><path d="M480 119 H364.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-26-fig32a)"/><path d="M480 119 H596.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-26-fig32a)"/><path d="M480 119 H828.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-26-fig32a)"/><path d="M132.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M364.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M596.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M828.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-26-fig32a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-26-fig32a)"/><text x="480" y="418" font-size="11.8" text-anchor="middle" fill="currentColor">示例 accepted=2；commit API 校验 pending request 和 accepted 范围，不重新运行 kernel。</text></svg>
<figcaption>图 26　Speculative verify：提交 accepted prefix 而不是最后版本</figcaption>
</figure>


Model 的 state events 是版本语义；它不真的生成 KDA/GDN 数值矩阵，也不替上层管理实际地址或提交请求。错误的 state version 必须拒绝，而不是把不同分支的状态当成相同 cache hit。

### 3.11 家族执行编译与状态校验（实际接口）

`family_runtime.prepare` → `critical.compile_work` → `batch.apply_batch` → `families.compile`，将专属 graph flatten 为 (node,duration_ns,parents)；`family_state.bind` 插入状态节点。`initial_state` 保存必要版本，若给 `state_versions` 必须覆盖所有 request 且与预期一致。`isolated.reference` 为每个 duration 构造固定 domain，state op 零时长；fast 执行拓扑 critical path，再 replay state。`estimate` 检查与 recipe 原有 latency 的数值一致性；按实际微小扰动找 active parameters。`StateDelta` 的 read/publish/commit/checkpoint 是真实软件契约，stage 时间仍为 opaque/composite，不说明所有 family 已使用通用 `AccessDemand` 缓存。Native windows graph-local state 与显式 Session 可保留的 state 不同。用户若需要跨层 Full/Reindex/Reuse 上层正确性，仍需传实际版本及索引/状态，不能只凭相同序列长复用 latency。

## 4. 工程实现、Microbenchmark 与验证

### 4.1 校准体系

| 机制 | 归档数据 / profile | 代码 |
|---|---|---|
| fixed dense / DSA | `common/fixed.json`, `common/production.json`, primitive 与 fixed/production probes | `calibration/sm100.py`、common native window |
| worker | `attention/production.json`；native KV write、paged/MLA rectangle、shell/pipeline/merge | `harness/calibrate/sm100/attention.py`（校准模块）、worker geometry/Program |
| V4/V4.1/Delta | `attention/layer.json` 绑定 `families.json`；压缩、索引、state、module probes 与导入 components | `families/compile.py`、family_runtime、family_state |
| shared projection | `services.json`，GEMM projection / 独立低精度探针 | `gemm/.../projection.py`、`families/services.py` |

归档 B200 可从 raw 和已校准组件重建；不能将导入参数当新设备实测。具体 source ID、digest、采样协议、适用 shape 与 runtime 参数见 profile、`reports/parameters.csv`；归档 docs 记录 `microbench/recipes/attention/worker`, `mla_nonsplit`, `worker_paged_decode` 等采集入口，CUDA/FlashMLA/CUTLASS/vLLM 版本须匹配。独立 validation 不用于直接拟合整算子 latency。

#### 4.1.1 微基准怎样辨识服务而不是拟合整层

对于独占重复操作，设 $t(R)=a+R\ell$，取不同重复次数的中位数差估计 slope：$\ell=(med(t(R_2))-med(t(R_1)))/(R_2-R_1)$。若一次操作处理 W byte 或 F FLOP，则有效 rate=W/ell 或 F/ell；单位与 scope 必须匹配。联合 probe 固定几何、layout 和 cache，对比 pure TC、pure online、copy-only、联合 ring，以区分首块、稳态、queue/credit 与 epilogue。在无法独立观测的路径，只发布组合服务。现有校准器有不同参数族、导入的已校准组件与路径内特征；下面的实验设计用于解释参数与补测方向，不声称所有实验命令均已实现。

| 参数族 | 受控微基准 | 使用方式 | 不能误认 |
|---|---|---|---|
| fixed TC、ALU、exp2、online | 固定 bq/bk、head ratio、不同 K steps；isolated 与 joint | per-tile 局部 lane / ready | 任意 ISA 的单指令 latency |
| copy/ready/pressure | packet/depth/并发、cold/hot、短长 CTA 对照 | native Port 和局部 online timing | 通用 TMA credit 上限 |
| worker page/rate/shell | 观测 kernel dispatch、B/L sweep、after-write vs hot/cold | setup、L2/HBM、pipeline/merge | 任意 ragged layout 性能 |
| MLA projection / gather | 预量化 projection、latent expansion、不同 workspace | module 与 forward_mha stages | 完整模块效率参数 |
| V4/V4.1 index/compress | 控制可见域、selection order、page、publish boundary、graph padding | sector demand、scan/topk、ready | 每层独立真实 L2 trace |
| GDN/KDA | head/state size、单/双驻留、q/chunk、checkpoint | state read/write、first/step、prefix/scan | Softmax attention FLOPs |

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="Attention：离线证据与在线求解的联系" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>Attention：离线证据与在线求解的联系</title><defs><marker id="attention-27-fig33a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">Attention：离线证据与在线求解的联系</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Microbenchmark / counters</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">同模板、时钟、缓存与计时协议</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">ProblemSpec</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">合法 shape、precision、state、boundary</text><rect x="24.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="248.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">校准 / imported evidence</text><text x="248.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">服务曲线、组合服务、容量、参数适用域</text><rect x="488.0" y="132" width="448.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="712.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Recipe lowering</text><text x="712.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">tile、task、访问、执行依赖</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Profile + ExecutionPlan</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">由匹配的 device/profile 与实际计划构成输入</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Reference / exact_fast</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">同一抽象，按已证实的求解方式推进</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">预测、盲验与误差诊断</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">先校验 geometry / traffic，再校验 latency</text><path d="M248.0 107 V119 H248.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-27-fig33a)"/><path d="M712.0 107 V119 H712.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-27-fig33a)"/><path d="M248.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 190 V202 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-27-fig33a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-27-fig33a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-27-fig33a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">冻结验证集不参与参数拟合；不把未测资源自动标为 measured。</text></svg>
<figcaption>图 27　Attention：离线证据与在线求解的联系</figcaption>
</figure>


**建议独立干预矩阵**：固定 q/L/head，仅改变 cache 协议与 page sharing；固定 logical pairs，仅改变 tile padding；固定 selected count，改变 contiguous/scattered 地址；固定 p，比较 publish/no-publish；固定有效 q、改变 graph batch；固定 verified state 布局，扫 chunk/heads/checkpoint。每项保存实际 kernel、GPU event、计数器、profile ID 与测量边界，先验证工作量与 traffic，再验证 latency。校准与 held-out 按 workload/route 成组划分，不能把同 shape 重复测量随机拆成训练与验证。预热、clock/power、编译版本、独占或 overlap 必须记录；GPU counter replay 不作为正常 latency，clock64 不能无条件跨 SM 比较。

#### 4.1.2 Reference 与 exact_fast：同一模型的两种求解方式

Native windows 根据 tile/worker 事件推进，保持 cache/placement/FIFO；通用 explicit DAG 的 Reference 则按 resource demand、capacity 和 remaining work 推进。Worker/family 使用 isolated stage graph：对节点 i，$s_i=\max_{j\in pred(i)}e_j$、$e_i=s_i+t_i$；一个 stage 的并行 lane 由 setup 后分支、下一 stage 的 AND join 完成。exact_fast 对该图以拓扑递推求同样的 makespan 并 replay state。所有路径共用 `PredictionResult` 契约，但不共享完全相同的物理资源竞争机制。

教学例 setup=2，TC=5，L2=3，HBM=4，下一 merge=1 µs，makespan 2+max(5,3,4)+1=8 µs；若两个独立 kernel 同时竞争 HBM，不能把此公式当真正的统一资源调度。对于 native path，检查同 plan/profile、流量与时间 parity，不能为快求解另建一套效率参数。当前 fast/native backend 的独立构建与实机验证仍需完成；当前资料只证明既有归档及 CPU 路径。

### 4.2 归档 B200 准确度（保留详细分组）

| 分组 | 样本 | P50 APE | P90 APE |
|---|---:|---:|---:|
| family.c1 | 24 | 3.83% | 6.52% |
| family.cooperative | 24 | 2.93% | 8.10% |
| family.csa | 24 | 2.06% | 2.22% |
| family.csa_index | 24 | 3.68% | 4.46% |
| family.csa_main | 24 | 1.74% | 3.85% |
| family.filtered | 24 | 5.04% | 7.90% |
| family.gdn_chunk | 24 | 13.99% | 19.73% |
| family.gdn_decode | 24 | 10.22% | 12.64% |
| family.gdn_prefill | 24 | 10.06% | 16.13% |
| family.gdn_spec_2 | 24 | 6.26% | 9.49% |
| family.gdn_spec_3 | 24 | 5.14% | 10.89% |
| family.gdn_spec_4 | 24 | 3.74% | 7.76% |
| family.gdn_spec_5 | 24 | 4.40% | 9.39% |
| family.gdn_spec_8 | 24 | 3.59% | 7.72% |
| family.hca | 24 | 3.54% | 6.93% |
| family.hca_main | 24 | 2.02% | 10.91% |
| family.index1full | 24 | 2.08% | 6.23% |
| family.index1reindex | 24 | 1.56% | 8.54% |
| family.index2full | 24 | 3.05% | 6.86% |
| family.kda_chunk | 24 | 5.82% | 11.55% |
| family.kda_decode | 24 | 6.73% | 9.70% |
| family.kda_prefill | 24 | 5.59% | 10.61% |
| family.kda_spec_2 | 24 | 7.23% | 7.91% |
| family.kda_spec_3 | 24 | 8.00% | 9.22% |
| family.kda_spec_4 | 24 | 7.97% | 9.14% |
| family.kda_spec_5 | 24 | 8.88% | 11.57% |
| family.kda_spec_8 | 24 | 8.87% | 12.03% |
| family.mega0 | 24 | 7.32% | 7.57% |
| family.mega1 | 24 | 4.37% | 8.72% |
| family.mega2 | 24 | 2.06% | 7.95% |
| family.publish | 24 | 2.54% | 8.40% |
| family.replay | 24 | 2.89% | 5.08% |
| family.ring | 24 | 4.31% | 7.55% |
| family.sampled | 24 | 1.30% | 1.83% |
| family.split | 24 | 2.69% | 7.53% |
| family.swa | 24 | 2.93% | 3.36% |
| family.v4 | 48 | 1.42% | 3.00% |
| family.v41 | 288 | 5.25% | 9.06% |
| fixed.attention | 96 | 7.46% | 13.41% |
| layer.v4 | 312 | 1.79% | 3.14% |
| layer.v41 | 768 | 5.31% | 9.63% |
| mla.module.all | 240 | 13.02% | 24.32% |
| mla.module.bf16.context | 48 | 4.64% | 17.43% |
| mla.module.bf16.generation | 32 | 11.23% | 17.17% |
| mla.module.fp8_block.context | 48 | 22.70% | 28.35% |
| mla.module.fp8_block.generation | 32 | 10.44% | 15.79% |
| mla.module.nvfp4.context | 48 | 16.53% | 20.65% |
| mla.module.nvfp4.generation | 32 | 14.55% | 19.87% |
| production.dsa | 79 | 6.82% | 10.46% |
| worker.chunk_bf16.core | 24 | 4.98% | 9.79% |
| worker.chunk_bf16.forward_mha | 24 | 6.29% | 14.83% |
| worker.chunk_bf16.kv_update | 24 | 8.62% | 22.36% |
| worker.chunk_fp8.core | 24 | 4.35% | 8.31% |
| worker.chunk_fp8.forward_mha | 24 | 3.37% | 12.46% |
| worker.dense_bf16.core | 24 | 3.69% | 8.23% |
| worker.dense_bf16.kv_update | 24 | 7.12% | 10.29% |
| worker.dense_fp8.core | 24 | 3.92% | 12.08% |
| worker.dense_fp8.kv_update | 24 | 9.18% | 12.37% |
| worker.mla.module | 360 | 9.39% | 20.52% |
| worker.mla_paged_bf16.core | 24 | 3.91% | 7.37% |
| worker.mla_paged_bf16.kv_update | 24 | 6.38% | 15.93% |
| worker.prefill_bf16.core | 24 | 4.98% | 17.06% |
| worker.prefill_bf16.forward_mha | 24 | 6.72% | 18.61% |
| worker.prefill_bf16.kv_update | 24 | 5.11% | 15.76% |
| worker.prefill_fp8.core | 24 | 4.95% | 16.51% |
| worker.prefill_fp8.forward_mha | 24 | 6.33% | 19.06% |

目标 P50<15%、P90<30%（分组）。MLA 分支独立验证 `fp8_block.context` P50 22.70%，`nvfp4.context` 16.53%，未达目标；worker.mla.module 360 与 mla.module.all 240 是不同测试集。Family/layer 低误差属于特定图批、backend、state/shape 的归档结果，不证明任意 LLM 模型/TP 或 ragged batch 同样准确。

| 分组 | 配对样本 | P50 APE | P90 APE |
|---|---:|---:|---:|
| gdn B200 | 21 | 43.73% | 103.75% |
| gdn B300 148 SM | 21 | 50.06% | 118.52% |
| gdn B300 148 SM 耗时比 | 21 | 13.19% | 20.40% |
| gdn B300 160 SM | 21 | 50.13% | 118.70% |
| gdn B300 160 SM 耗时比 | 21 | 13.27% | 20.06% |
| mla B200 | 837 | 14.19% | 24.37% |
| mla B300 148 SM | 837 | 38.80% | 51.05% |
| mla B300 148 SM 耗时比 | 837 | 33.11% | 41.96% |
| mla B300 160 SM | 837 | 35.72% | 50.68% |
| mla B300 160 SM 耗时比 | 837 | 31.14% | 41.39% |
| v4 B200 | 120 | 11.35% | 16.35% |
| v4 B300 148 SM | 120 | 7.04% | 12.57% |
| v4 B300 148 SM 耗时比 | 120 | 4.30% | 6.76% |
| v4 B300 160 SM | 120 | 3.84% | 8.90% |
| v4 B300 160 SM 耗时比 | 120 | 8.61% | 11.67% |

## 5. 跨芯片性能预测、复现与研究方向

### 5.1 目标迁移及限制

Native dense/DSA 经 target footprint、资源和 memory profile 重绑定，目标 SM 数变化引起 cluster/admission/尾部与 cache 重算。Worker `supply` 按 DeviceScaling 调整 HBM、scalar/L2、BF16/低精度 peak、per-SM proxy，按目标 geometry 再算 stage；V4/V4.1 `components` 将 projection、memory/core 等服务映射至 target，Delta 直接使用 source/target ratio。V4.1 的 MXFP8/NVFP4 cache protocol 在 DV 两情景明确未验证（unsupported），不能默认 FP4/TMA 路径相同；B300 两个场景也不等于独立 calibrated profile。A800/H200/PRO6000 仅预留，目标实测是独立放行条件。MLA/GDN 跨设备绝对误差偏大，不能以 B200 的本地误差作为迁移精度保证。

#### 5.1.1 如何迁移资源而不是整体缩放时间

设 source/target 对应资源服务率比 $r_H,r_L,r_T,r_S,r_f$。`DeviceScaling` 分别映射硬件；目标 worker `rate` 使用 `equivalent_load` 将 active pressure 映射至 source probe 坐标，再调整相应服务率。它不是任意跨 ISA 参数生成器。对 native tile，改变 SM count/容量要重新 admission、cache 与队列；对 stage DAG，使用同 route 的已辨识 service ratio 重新构造 stage durations。对于 profile 中含复合固定 shell、ready、pipeline 的参数，不应一律乘 Tensor 峰值倒数。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 517" role="img" aria-label="目标芯片预测：同机制映射、重新几何、重新求解" style="display:block;width:100%;max-width:960px;height:auto;margin:auto" font-family="system-ui, Microsoft YaHei, sans-serif" width="100%"><title>目标芯片预测：同机制映射、重新几何、重新求解</title><defs><marker id="attention-28-fig34a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="515" rx="10" fill="none" stroke="currentColor" stroke-opacity=".18"/><text x="24" y="30" fill="currentColor" font-size="17" font-weight="700">目标芯片预测：同机制映射、重新几何、重新求解</text><rect x="24.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="248.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Source profile</text><text x="248.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">测量证据、scope、clock、service</text><rect x="488.0" y="49" width="448.0" height="58" rx="7" fill="#3977b0" fill-opacity=".10" stroke="#3977b0"/><text x="712.0" y="72" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Target device</text><text x="712.0" y="92" fill="currentColor" text-anchor="middle" font-size="12">容量、SM、精度支持、时钟、HBM/L2</text><rect x="24.0" y="132" width="912.0" height="58" rx="7" fill="#16806f" fill-opacity=".10" stroke="#16806f"/><text x="480.0" y="155" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Transfer &amp; legality</text><text x="480.0" y="175" fill="currentColor" text-anchor="middle" font-size="12">匹配 recipe，映射原语，标记缺失</text><rect x="24.0" y="215" width="912.0" height="58" rx="7" fill="#8057a4" fill-opacity=".10" stroke="#8057a4"/><text x="480.0" y="238" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Rebuild geometry</text><text x="480.0" y="258" fill="currentColor" text-anchor="middle" font-size="12">target split、cluster、cache、graph padding</text><rect x="24.0" y="298" width="912.0" height="58" rx="7" fill="#ba782a" fill-opacity=".10" stroke="#ba782a"/><text x="480.0" y="321" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Solve</text><text x="480.0" y="341" fill="currentColor" text-anchor="middle" font-size="12">native event 或同 stage DAG 重新计算</text><rect x="24.0" y="381" width="912.0" height="58" rx="7" fill="#708299" fill-opacity=".10" stroke="#708299"/><text x="480.0" y="404" fill="currentColor" text-anchor="middle" font-size="15" font-weight="650">Conditional result</text><text x="480.0" y="424" fill="currentColor" text-anchor="middle" font-size="12">假设、误差、敏感度与独立目标盲验</text><path d="M248.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M712.0 107 V119 H480" fill="none" stroke="currentColor" stroke-opacity=".55"/><path d="M480 119 H480.0 V132" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-28-fig34a)"/><path d="M480.0 190 V202 H480.0 V215" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-28-fig34a)"/><path d="M480.0 273 V285 H480.0 V298" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-28-fig34a)"/><path d="M480.0 356 V368 H480.0 V381" fill="none" stroke="currentColor" stroke-opacity=".55" marker-end="url(#attention-28-fig34a)"/><text x="480" y="501" font-size="11.8" text-anchor="middle" fill="currentColor">目标规格、迁移结果和实测 profile 三者严格分开。</text></svg>
<figcaption>图 28　目标芯片预测：同机制映射、重新几何、重新求解</figcaption>
</figure>


假设一个 prepared core（教学数据）setup=3、Tensor lane=12、HBM=8、L2=6 µs，join 后 15 µs。若目标 Tensor 2×、其他不变，结果为 3+max(6,8,6)=11 µs，非 7.5；若 target SM 减少触发 split 与 tail 变化，还需要重新 lowering。若目标不同 ISA 或不支持当前 TMEM、quant/cache layout，必须先建立合法 recipe；仅知道峰值时最多发布资源下界/条件情景。A800/H200/PRO6000 与自研芯片的真实路径需要单独 probe 和编译证据；B200→B300 的 MLA/GDN 归档误差已明确高，不能作为普适迁移保证。

对自研芯片分别报告 ported（同合法 recipe）、optimized（明确候选集内重选）、actual implementation（目标编译与时序证据）。若 source 参数冻结、目标无测量，标为 zero-target；未来实机揭盲后再做 few-shot。以 $E_r=-\Delta\ln T/\Delta\ln R_r$ 做单资源干预，在改变容量/shape 时重新生成计划；它是模型敏感度，不是硬件因果证明。

### 5.2 使用方式与下一步

```bash
P=profiles/sm100/b200
python -m arch_sim.cli predict --problem configs/workloads/attention.json --profile "$P/common/fixed.json" --solver reference
python -m arch_sim.cli predict --problem configs/workloads/production_dsa.json --profile "$P/common/production.json" --solver exact_fast
python -m arch_sim.cli predict --problem configs/workloads/attention_mla_module_decode.json --profile "$P/attention/production.json"
python -m arch_sim.cli predict --problem configs/workloads/family_v41.json --profile "$P/attention/layer.json"
python -m arch_sim.cli predict --problem configs/workloads/family_gdn_spec_4.json --profile "$P/attention/layer.json"
```

```python
from arch_sim import ArchSim
sim = ArchSim('b200')
latency_s = sim.attention(family='dense', phase='decode', boundary='core',
                          batch_size=8, q_len=1, past_len=4095,
                          q_heads=32, kv_heads=8, head_dim=128, kv_dtype='bf16')
```

其它 family 优先复制 `configs/workloads` 的完整 spec（尤其 explicit pages/indices、state versions、graph batch），通过 `sim.latency(spec)` 或 `predict` 获得诊断。相同 shape 的结果缓存不是 KV cache，显式 DSA index 绕过轻量缓存；真实状态归属上层。输出 `status` 不是 estimated 时保留 reason，不把失败写零。`trace='full'` 对固定/DSA 是 window service events，对 worker/family 是 stage service timeline；注意 units ns/µs/s。Resource sensitivity 是模型局部干预，不是 GPU 计数器因果证据。

**后续研究（未实现）**：在 fixed/DSA 上将可辨识局部 TC/SFU/TMA 等逐步迁到共同资源服务，保持 tile/状态/访存守恒；worker 优先改善 MLA 低精度 context 误差，按同 boundary 增加独立 probe；family 保持状态语义不变，逐步物理化 opaque stage 与多 branch 竞争；跨算子及通信重叠需要公共 runtime 并放宽单 invocation 约束，不额外建设另一独立 Attention-Sim core。原 V3 的广义 ResourceGraph、通用 coupled allocator、全面跨芯片 retune 均不能称为已经交付。

**源码核对索引：** `operators/attention/recipes/sm100/{fixed,online,sparse,runtime,worker,worker_geometry,family_runtime,batch,critical}.py`；`operators/attention/family_state.py`、`family_work.py`、`speculative.py`；`families/{compile,services,scan}.py` 与 `families/{v4,v41,delta}`；`common/recipes/sm100/{production,workers}.py`；`engine/windows.py`；`isolated.py`；`docs/attention.md`；`reports/{accuracy,transfer}.md`。

### 5.3 参考资料（沿用旧版研究入口）

**参考资料**（沿用原设计的研究入口，仅作为技术背景，本次仅核对部分公开资料，未复现论文或核验全部文献版本/可用性；如用于论文/专利提交，应重新查新并核对正式题录和权利要求）：

| 编号 | 参考入口 |
|---|---|
| [1] | FlashAttention — <https://arxiv.org/abs/2205.14135> |
| [2] | FlashAttention-2 — <https://arxiv.org/abs/2307.08691> |
| [3] | FlashAttention-3 — <https://arxiv.org/abs/2407.08608> |
| [4] | FlashAttention-4（原文引用） — <https://arxiv.org/abs/2603.05451> |
| [5] | FlashInfer — <https://arxiv.org/abs/2501.01005>；<https://docs.flashinfer.ai/tutorials/recursive_attention.html> |
| [6] | DeepSeek-V2 MLA — <https://arxiv.org/abs/2405.04434> |
| [7] | DeepSeek-V3.2 DSA — <https://arxiv.org/html/2512.02556v1>；<https://github.com/DeepSeek-ai/FlashMLA> |
| [8] | DeepSeek-V4-Flash reference — <https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py> |
| [9] | DeepSeek-V4.1-Flash — <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash> |
| [10] | Kimi Linear — <https://arxiv.org/abs/2510.26692> |
| [11] | FlashKDA / FLA — <https://github.com/MoonshotAI/FlashKDA>；<https://github.com/fla-org/flash-linear-attention> |
| [12] | TileSight（原文研究线索） — <https://arxiv.org/abs/2607.22432> |
| [13] | GPU-Tile-Sim（原文研究线索） — <https://arxiv.org/abs/2607.11262> |
| [14] | Sim-FA（原文研究线索） — <https://arxiv.org/abs/2605.00555> |
| [15] | Hardware-centric MLA study（原文研究线索） — <https://arxiv.org/abs/2506.02523> |
| [16] | 公开专利检索入口（沿用原文，非 FTO 结论） — <https://patents.google.com/patent/US20250342555A1/en> |
