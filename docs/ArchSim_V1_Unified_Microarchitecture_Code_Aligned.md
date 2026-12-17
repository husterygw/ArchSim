# ArchSim V1 — 统一 GPU 微架构仿真工程：架构、实现与跨芯片预测

> **Microbenchmark-Driven, Resource-Driven, Precision- and State-Aware GPU Microarchitecture Simulator**

<div class="meta-strip"><span>源码对齐版 · 2026-12-17</span><span>arch-sim 0.1.0</span><span>单 GPU / 单 rank</span></div>

**文档定位。** 本文取代上传的 `ArchSim_V1_Unified_Microarchitecture_Design(1).md` 作为当前实现说明；源码以此次 `ArchSim.rar` 解包后的 `ArchSim/` 为唯一事实基线，所有文件路径均相对该根目录；算子部分为便于阅读，`operators/`、`core/`、`engine/` 等短路径省略前缀 `arch_sim/`。归档 SHA-256：`937671fbf43a5a796ea39203e26cf1605bcf4188ba778768db32120a7d3f8467`。旧独立工程的设计、公式及数据仅用于解释历史演进，不当作当前接口或实测。文中“归档实测”指仓库 `data/raw` 和 `reports` 留存的结果；本次未重新采集 GPU 数据。标为研究方向的内容不是实现承诺。

**本次核对与验证结果（2026-12-17）。** 对解包源码进行 CPU 回归，`python -m harness.release` 校验通过（560 个文件）。在 Python 3.13.5 / NumPy 2.3.5 下执行 `ARCHSIM_DISABLE_NATIVE=1 python -m pytest -q`，214 passed、1 failed。失败项 `tests/release/test_release.py::test_offline_rebuild`：离线重建 31 个 profile/config 文件成功，但 `gemm/fp8.json` 和 `gemm/fp8_block.json` 的 core 拟合系数及相应 profile_id 与发布版存在微小数值差异；最大绝对系数差分别约为 1.01×10⁻¹⁵、7.82×10⁻¹⁴。尚未确认数值差异根因，不视为严格逐值重建通过，也未篡改原发布文件。四篇文档中 GEMM/Attention/MoE 的 17 条预测 CLI 示例及 3 个轻量 API 示例均在该 CPU 环境成功返回（含 B300 条件预测）；这是功能冒烟验证，不是 GPU 精度复测。未构建或独立复验 C++ native backend，也未重新采集 GPU 参数或完整刷新归档误差报告。

**核心结论。** ArchSim 已经不是三个独立模拟器的聚合 wrapper：实际运行代码位于同一个 `arch_sim` 包，源 profile、共享服务、设备规格、IR、放置检查、两个事件执行形态与快速入口已统一。但是“统一软件契约”和“每种算子均由统一动态资源竞争求解”不能画等号。当前产品定位仍是 **single-operator, single-rank**，同时保留三种建模粒度：显式 DAG 的通用资源引擎、固定 BF16/指定生产 BF16 的原生执行窗口、低精度和 worker/family 的 isolated stage DAG。后两者有明显不同的资源抽象。V1 原设计中多算子共享 Session、全路径通用 MemoryRuntime、任意目标合法配方搜索及 LLMInferSim/FabricSim 系统级调度尚不是发布能力。

## 1. 系统定位、实现范围与总体架构

### 1.1 从原设计到代码的状态矩阵

| 旧设计目标 | 当前源码 | 实现状态及含义 |
|---|---|---|
| 独立统一工程 | `pyproject.toml`，`arch_sim/`，`microbench/`，`harness/` | 已实现，包版本 0.1.0；不需要三个旧包安装 |
| 通用物理 IR | `core/plan.py`、`core/validate.py`、`core/codec.py` | 已实现 versioned dataclass 和 provider；具体服务仍随 recipe/profile 绑定 |
| 资源、容量、服务分离 | `hardware/device.py`、`resources/{service,placement}.py` | 显式 DAG 动态仲裁、SM pool、claim；native window 采用模板限制和聚合 FIFO |
| 缓存、pending fill、dirty | `memory/cache.py`、`memory/panels.py` | 两种实现共享容量概念，粒度及地址语义不同，不能视为一个通用物理 cache |
| 一个事件底座 | `engine/reference.py`、`engine/windows.py`、`isolated.py` | 共用 API 和部分机制；不是一个对所有 recipe 动态仲裁的时间循环 |
| Fast Solver | `fast/{python,compiled,resident,inputs}.py`、`fast/native/` | 已实现 exact_fast 与 resident latency API；阶段路径可使用闭式/关键路径 |
| 统一参数与离线校准 | `profiles/sm100/b200/services.json`、`harness/calibrate` | 已实现在仓库内重建；部分组件输入为已校准导入证据 |
| 多架构、目标预测 | `hardware/arch/`、`transfer/`、`configs/devices` | B200 本地；B300、DV 条件迁移；A800/H200/PRO6000 仅目录 |
| 多 invocation 共享资源 | `api.py::Session.run` | 明确拒绝 len != 1 或 deps；不能拿公开 API 模拟跨算子 overlap |
| 完整诊断和敏感性 | `core/result.py`、各 recipe estimate、`harness/validate` | 按路径支持；未计算字段为 null/缺省，计数不是全局常数 |

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" width="100%" role="img" aria-label="图 1　当前统一软件架构（非拟议图）" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif">
<title>图 1　当前统一软件架构（非拟议图）</title><defs><marker id="ar0a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图 1　当前统一软件架构（非拟议图）</text>
<path d="M170.7 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#ar0a)"/>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#ar0a)"/>
<path d="M789.3 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#ar0a)"/>
<path d="M480.0 209 V223.0 H170.7 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#ar0a)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#ar0a)"/>
<path d="M480.0 209 V223.0 H789.3 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#ar0a)"/>
<path d="M170.7 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#ar0a)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#ar0a)"/>
<path d="M789.3 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#ar0a)"/>
<rect x="24.0" y="49" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">GEMM</text>
<text x="170.7" y="93" text-anchor="middle" font-size="11" fill="currentColor">固定 / NVJet / 量化</text>
<rect x="333.3" y="49" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Attention</text>
<text x="480.0" y="93" text-anchor="middle" font-size="11" fill="currentColor">Dense / DSA / MLA / V4 / Delta</text>
<rect x="642.7" y="49" width="293.3" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="789.3" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">MoE</text>
<text x="789.3" y="93" text-anchor="middle" font-size="11" fill="currentColor">固定 / BF16 / 低精度</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">registry.lower + ExecutionPlan</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">ProblemSpec / provider / geometry / evidence</text>
<rect x="24.0" y="237" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">显式 DAG</text>
<text x="170.7" y="281" text-anchor="middle" font-size="11" fill="currentColor">Engine + Placement / Service</text>
<rect x="333.3" y="237" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">原生窗口</text>
<text x="480.0" y="281" text-anchor="middle" font-size="11" fill="currentColor">Windows + Port / PanelStore</text>
<rect x="642.7" y="237" width="293.3" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="789.3" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">阶段 DAG</text>
<text x="789.3" y="281" text-anchor="middle" font-size="11" fill="currentColor">isolated / 专用 stage service</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">PredictionResult / ArchSim</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">diagnostics：µs；轻量接口：s</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">三个执行形态共享契约，但资源仲裁深度不同</text></svg>
<figcaption>图 1　当前统一软件架构（非拟议图）。三个执行形态共享契约，但资源仲裁深度不同</figcaption>
</figure>

### 1.2 实际源码树与分层职责

```text
ArchSim/
  arch_sim/
    api.py, registry.py, latency.py, native.py, isolated.py, cli.py
    core/{plan,validate,codec,physical,quantization,scaling,result,errors}.py
    hardware/{device,profile,registry,allocation,calibration}.py
    hardware/arch/{sm100,sm103,sm80,sm90,sm120,custom}/
    resources/{placement,service}.py
    memory/{cache,panels}.py
    engine/{binding,reference,windows}.py
    operators/{gemm,attention,moe,common}/recipes/sm100/
    fast/{inputs,resident,python,compiled}.py + native/
    transfer/{mapping,solve,production}.py
    calibration/sm100.py
  configs/{devices,recipes,workloads}/
  profiles/sm100/b200/{common,gemm,attention,moe}/ + services.json
  data/{raw,sources,suites}/
  microbench/{common,primitives,recipes}/
  harness/{calibrate,validate,release,benchmark}/
  tests/{unit,engine,operator,transfer,release}/
  docs/  reports/  manifest.json
```

`registry.py::problem/lower` 是 operator dispatcher；架构 recipe registry 为 `operators/recipes.py`、`operators/common/recipes/sm100/catalog.py`；设备注册和架构能力来自 `hardware/registry.py` 与 `hardware/arch/sm100/`。GEMM/Attention/MoE 目录中预留其它架构不是已注册 kernel。固定 GEMM 与固定 grouped MoE 直接共享 `common/recipes/sm100/matmul.py::MatmulTileProgram`；BF16 生产 GEMM/MoE 共享 `ProductionMatrix`，Attention module 共享 GEMM projection lowering；这些是代码层真实复用，而非跨算子调用旧模拟器得到 latency 再相加。

### 1.3 三个层级不可混淆

| 粒度 | 当前适用路径 | 求解的量 | 未表达的量 |
|---|---|---|---|
| 显式 `EventSpec` | 手工/诊断 plan，资源机制测试 | claim、token、剩余 work、动态 PS/FIFO、state、区域访问 | 未提供对应 primitive 的真实生产 kernel |
| Resident tile/window | fixed GEMM/Attention/MoE；指定 BF16 NVJet/DSA/TRTLLM | workgroup retire、实际 tile 顺序、panel reuse、FIFO queue、局部 pipeline | 所有 SM warp/port 动态仲裁、任意 CTA 多驻留、跨 kernel 重叠 |
| isolated stage graph | FP8/FP8-block/NVFP4 Linear，低精度 MoE，Dense/MLA worker、V4/V4.1/Delta | 已校准服务、工作量/容量、分叉合并、局部 overlap/关键路径 | 跨 stage/算子实时争抢 TC/L2/HBM 的细粒度事件 |

`model_kind=native` 或 `native_partial` 由各路径返回，不能仅由名字决定精度或资源化成熟度；特别是 stage path 可能返回 native_partial，仍以组合 service 为主。`exact_fast` 表示相对于已定义模型的等价加速，不是硬件真值，也不是通用调度准确率保证。

## 2. 公共接口、物理 IR、资源图与状态

### 2.1 可执行 API 和真实输入

```python
from arch_sim import ArchSim, predict, lower, execute, predict_target, Session
import json
from pathlib import Path
P = Path('profiles/sm100/b200')
spec = json.loads(Path('configs/workloads/production_gemm.json').read_text())
plan = lower(spec, profile=P/'common/production.json')
r = execute(plan, profile=P/'common/production.json', solver='reference', trace='full')
assert r['status'] == 'estimated'
# 快速完整诊断
r = predict(spec, profile=P/'common/production.json', solver='exact_fast')
# 轻量入口返回秒（独立调用，不保留物理状态）
sim = ArchSim('b200')
latency_s = sim.gemm(128, 4096, 7168, dtype='fp8')
tgt = ArchSim('dv105', scenario=True)
latency_s_target = tgt.gemm(128, 4096, 7168, dtype='fp8')
```

`ProblemSpec(kind, workload, boundary, device_scope='device0', precision='bf16')` 中 `workload` 是 dict，而不是旧设计的 discriminated union。`kind` 仅 GEMM、Attention、MoE。`mode` 仅 native/native_partial；对固定模板要求 native；production BF16 可用相应 native 路径；低精度路由另有模式检查。没有发布 legacy/compat 执行入口。GEMM 的 `m/n/k`、Attention 的 `requests`、MoE 的 rank-local histogram 等保留各自边界。

### 2.2 实际 IR（字段摘录，不是新增提案）

```python
# arch_sim/core/plan.py (缩写，省略默认值和部分字段)
@dataclass(frozen=True)
class ResourceDemand:
    resource: ResourceRef      # kind, scope
    primitive_id: str
    quantity: float
    unit: str
    issue_limit: float | None = None
    weight: float = 1
    covered_resources: tuple[ResourceRef, ...] = ()

@dataclass(frozen=True)
class EventSpec:
    event_id: str
    action: str
    predecessors: tuple[EventRef, ...] = ()
    service: ResourceDemand | None = None
    access: AccessDemand | None = None
    claim: CapacityDemand | None = None
    release: str | None = None
    state: TensorRef | None = None
    delay_ns: float = 0
    ready_ns: float = 0
    evidence_ids: tuple[str, ...] = ()
    charge_id: str | None = None
    uses: tuple[str, ...] = ()
```

`TensorRef(tensor_id,allocation_id,generation,version)` 分离物理身份与逻辑可见版本；`TensorDesc` 保存 logical/storage shape、encoding、storage bytes、layout、view offset、strides、scale refs；`ComputePrecision` 分 instruction、A/B、acc/output 和 scale contract。`WorkAmount` 的 logical_flops/issued_flops/counts/tensor_bytes 是账本，`issued_flops=None` 表示未知，而不是零。`AccessDemand` 具有 `(offset,length)` spans、mode、route_id、consumer、transaction_rule/cache_policy；`CapacityDemand` 有 claim_id/amount/unit/lifetime。`TileProgram(events,repeat)` 是有界、迭代局部依赖窗口；`WorkgroupSpec(group_id,program,kind,claims,width,affinity,after)`；`TaskProviderSpec(policy,parameters)` 保存特定 provider 参数。`ExecutionPlan` 有 `recipe_id,boundary,workgroups,accounting,tensors,provider,workload_hash,precision,initial_state,required_capabilities,primitive_requirements,evidence,schema_version=1`。

`lower` 对 native fixed/production 通常生成 geometry/provider，而不物化全部 workgroups；`native.bind` 将原 provider 改为 `native.*` 并绑定 profile ID、问题和几何；运行时 `program` 构造 `Sequence/Kernel/visitor/tasks`。Stage recipe 自己生成 provider 和 stage DAG。对于真正 explicit plan，`core/validate.py` 验证事件依赖、单位、claim lifetime、charge_id 等。`ExecutionPlan.export/parse` 计算 canonical digest 并验证；profile 绑定 native 计划会检查重新 lowering 后的 hash。数据类 frozen 不等价于深层 dict 不可变，外部勿改 provider 参数；合法变更应重新 lower。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" width="100%" role="img" aria-label="图 2　计划、profile、运行状态的边界" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif">
<title>图 2　计划、profile、运行状态的边界</title><defs><marker id="arira" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图 2　计划、profile、运行状态的边界</text>
<path d="M248.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arira)"/>
<path d="M712.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arira)"/>
<path d="M480.0 209 V223.0 H170.7 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arira)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arira)"/>
<path d="M480.0 209 V223.0 H789.3 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arira)"/>
<path d="M170.7 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arira)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arira)"/>
<path d="M789.3 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arira)"/>
<path d="M480.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arira)"/>
<rect x="24.0" y="49" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">ProblemSpec</text>
<text x="248.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">kind / precision / workload / boundary</text>
<rect x="488.0" y="49" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="712.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Profile / Device</text>
<text x="712.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">capability / measured services / inventory</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">ExecutionPlan</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">tensors / WorkAmount / provider / requirements</text>
<rect x="24.0" y="237" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Workgroup + EventSpec</text>
<text x="170.7" y="281" text-anchor="middle" font-size="11" fill="currentColor">显式 DAG / claim / access</text>
<rect x="333.3" y="237" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">native provider</text>
<text x="480.0" y="281" text-anchor="middle" font-size="11" fill="currentColor">geometry → Sequence / visitor</text>
<rect x="642.7" y="237" width="293.3" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="789.3" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">stage provider</text>
<text x="789.3" y="281" text-anchor="middle" font-size="11" fill="currentColor">geometry → service DAG</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Runtime state</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">queue / remaining work / placement / cache / state</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Result</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">latency / accounting / evidence / trace</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">plan 不保存当前队列；原生计划仍绑定 profile ID</text></svg>
<figcaption>图 2　计划、profile、运行状态的边界。plan 不保存当前队列；原生计划仍绑定 profile ID</figcaption>
</figure>

### 2.3 硬件作用域和容量

`hardware/arch/sm100/{capabilities,instructions,resources,allocation}.py` 将架构、设备 SKU、kernel capability 分离。`configs/devices/b200/device.json` 在本归档定义 148 SM，BF16 峰值 2.25 PFLOP/s，HBM nominal 8 TB/s，L2 effective 132644864 B（126.5 MiB），inventory 为 132120576 B（126 MiB）。这些是文件中的模型规格，而非本次查询硬件。微基准服务速率与 nominal peak 不等价。Profile 还包含特定协议的 reference HBM（例如辅助服务 7.7 TB/s），须按协议使用。

每 SM pool 有 CTA slots、threads、RF registers、SMEM byte、TMEM columns。SM100 `allocate` 先把 threads 转 warp 数，再按 256-register 粒度 rounding：

$$W=\lceil t/32\rceil,\quad R=W\left\lceil32r/256\right\rceil256.$$

例如 NVJet footprint 256 threads、255 regs/thread，则 $W=8,R=65536$。检查 per-thread/per-block/per-SM 上限及 SMEM、TMEM；`Placement.acquire` 对所需 SM 上的 claims 原子核对再占用，退休后释放。显式 DAG 可在容量允许时按 `affinity,width` 放置；native `Windows` 基于 free SM deque，按 width=1/2 选空闲 SM，当前 resident 模板至多一个占用组成员/SM，并不穷举同 SM 多 CTA 或真实 GPC 拓扑。原设计的通用 `ResourceGraph` 现在具体表现为 device pools/domains、资源引用、架构 checks，不存在独立 `ResourceGraph` 类作为已发布 API。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" width="100%" role="img" aria-label="图 3　架构限制、放置与共享路径" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif">
<title>图 3　架构限制、放置与共享路径</title><defs><marker id="arcapa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图 3　架构限制、放置与共享路径</text>
<path d="M170.7 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arcapa)"/>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arcapa)"/>
<path d="M789.3 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arcapa)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arcapa)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arcapa)"/>
<rect x="24.0" y="49" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="170.7" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">SM / cluster A</text>
<text x="170.7" y="93" text-anchor="middle" font-size="11" fill="currentColor">RF / SMEM / TMEM / threads</text>
<rect x="333.3" y="49" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">SM / cluster B</text>
<text x="480.0" y="93" text-anchor="middle" font-size="11" fill="currentColor">独立容量；模板限定 worker</text>
<rect x="642.7" y="49" width="293.3" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="789.3" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">SM / cluster …</text>
<text x="789.3" y="93" text-anchor="middle" font-size="11" fill="currentColor">原子 claim / release</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">局部执行</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">Tensor / scalar / SFU / copy / barrier / readout</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">聚合 L2</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">explicit: RegionCache + domain</text>
<text x="480.0" y="295" text-anchor="middle" font-size="12" fill="currentColor">native: PanelStore + FIFO</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">聚合 HBM</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">fill / writeback / modeled bandwidth</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">不声称真实 NoC 或 L2 slice/channel 级映射</text></svg>
<figcaption>图 3　架构限制、放置与共享路径。不声称真实 NoC 或 L2 slice/channel 级映射</figcaption>
</figure>

## 3. 核心运行机制与求解器

### 3.1 显式事件引擎：动态服务进度

`engine/reference.py::Engine` 管理 Window、Ledger、State、placement、memory job 与 service queue。对 EventSpec 的 action，依赖完成、容量及 uses 合法后 issue；service 按实例入队，fixed delay/ready 使用时间事件；access 可通过 exact bypass 或 C1 生成访存请求；publish/commit/rollback/read 使用逻辑 state。处理同刻事件、release、admit、issue，再由 `advance` 选择下一定时事件或资源完成。遇到无法前进的执行返回等待图/错误。已发的工作只能按其 progress 计一次。

`resources/service.py::allocate` 对以下 policy 实现真实可调用的模型：`fixed_slots`/`exclusive_compound`（每活动请求 1/duration）；`fifo_dynamic`（队首受 issue_limit 限制）；其它共享路径按 weight 分配并将 cap 释放给未饱和请求。曲线用 active request 数查值，超范围时若没有 clamp 则缺证据。`hardware/profile.py::bind_profile` 特别只取 B200 已测 32KiB×3、148 probe CTA operating point 作为 PS envelope，**不**把 probe_blocks 曲线的横轴当作 queue depth。组合覆盖需要 validator 检查，当前没有通用混合 TC/SFU 可行域求解器。

$$\sum_i v_i\le C,\quad W_i(t+\Delta)=W_i(t)-v_i\Delta,\quad \Delta=\min(\Delta_{timer},\min_{i:v_i>0} W_i/v_i).$$

人工例：A=4KiB，B=12KiB 同时进入 2KiB/µs 的 PS 域；前 4µs 各 1KiB/µs，A 完成后 B 获 2KiB/µs 再用 4µs。不是初始速率固定 B=12µs。此例解释**显式 DAG**机制，不是 native `Windows.bus` 的 FIFO 规则。

<figure class="diagram"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 252" width="100%" role="img" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif"><title>图 4　显式 PS service 的动态再分配</title><rect x="1" y="1" width="958" height="250" rx="12" stroke="currentColor" stroke-opacity=".22" fill="currentColor" fill-opacity=".025"/><text x="24" y="28" font-size="18" font-weight="700" fill="currentColor">图 4　显式 PS service 的动态再分配</text>
<path d="M172.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="172.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">0</text>
<path d="M265.8 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="265.8" y="45" font-size="10" text-anchor="middle" fill="currentColor">1</text>
<path d="M359.5 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="359.5" y="45" font-size="10" text-anchor="middle" fill="currentColor">2</text>
<path d="M453.2 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="453.2" y="45" font-size="10" text-anchor="middle" fill="currentColor">3</text>
<path d="M547.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="547.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">4</text>
<path d="M640.8 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="640.8" y="45" font-size="10" text-anchor="middle" fill="currentColor">5</text>
<path d="M734.5 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="734.5" y="45" font-size="10" text-anchor="middle" fill="currentColor">6</text>
<path d="M828.2 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="828.2" y="45" font-size="10" text-anchor="middle" fill="currentColor">7</text>
<path d="M922.0 52V196" stroke="currentColor" stroke-opacity=".12"/><text x="922.0" y="45" font-size="10" text-anchor="middle" fill="currentColor">8</text>
<text x="24" y="81" font-size="13" font-weight="600" fill="currentColor">A 4 KiB</text>
<rect x="172.0" y="61" width="375.0" height="30" rx="4" fill="#3178b8" fill-opacity=".2" stroke="#3178b8"/><text x="359.5" y="81" text-anchor="middle" font-size="11" fill="currentColor">1 KiB/µs</text>
<text x="24" y="130" font-size="13" font-weight="600" fill="currentColor">B 12 KiB</text>
<rect x="172.0" y="110" width="375.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="359.5" y="130" text-anchor="middle" font-size="11" fill="currentColor">1 KiB/µs</text>
<rect x="547.0" y="110" width="375.0" height="30" rx="4" fill="#168477" fill-opacity=".2" stroke="#168477"/><text x="734.5" y="130" text-anchor="middle" font-size="11" fill="currentColor">2 KiB/µs</text>
<text x="24" y="179" font-size="13" font-weight="600" fill="currentColor">总 service</text>
<rect x="172.0" y="159" width="750.0" height="30" rx="4" fill="#8760b1" fill-opacity=".2" stroke="#8760b1"/><text x="547.0" y="179" text-anchor="middle" font-size="11" fill="currentColor">2 KiB/µs</text>
<text x="480" y="220" text-anchor="middle" font-size="12" fill="currentColor">时间（µs）</text><text x="480" y="239" text-anchor="middle" font-size="12" fill="currentColor">人工参数；A 于 4 µs 完成，B 于 8 µs 完成</text></svg><figcaption>图 4　显式 PS service 的动态再分配。人工参数；A 于 4 µs 完成，B 于 8 µs 完成</figcaption></figure>

### 3.2 原生 window：与显式 Engine 不同的资源时间语义

`native.run` → `recipes.program` → `Engine(native=(doc,providers))` → `Windows`。各 kernel 持 `visitor` 和 task list；worker 是 Python generator，在共享访问或关键依赖处 `yield`，定时器堆按时间/顺序恢复。固定/direct 每任务后退役；persistent worker 按 grid stride 领下一任务。每个 kernel 的 setup、reserve、任务完成、drain、transition 由 Sequence/Graph 决定。相同 SM 的局部计算通过 `Port.phase/compute` 使用已校准 duration 或 scope-rate，不为每条 warp 指令建队列。

`Windows.bus` 是固定速率 FIFO 聚合服务（ns）：

$$s_j=\max(a_j,e_{j-1}),\quad e_j=s_j+B_j/R,\quad Q_j=s_j-a_j.$$

不同 L2/HBM/ingress 域分别记 bus_end、bytes、queue_ns。`Port.read` 同时计算 cache settle/lookup、HBM fill 与 L2 下游请求，返回 join deadline；pending fill 被复用，不能提前称为 resident hit。`Port.store` 安装 dirty panel，计 L2 sectors 和必要 HBM dirty eviction。最后 cluster retirement 可能早于异步 store drain；kernel 完成需等待 drain。`Windows` 不使用 `resources.service.allocate` 来动态重分所有活跃带宽，不能用显式 PS 示例描述其原生轨迹。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" width="100%" role="img" aria-label="图 5　Native Window 调度循环" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif">
<title>图 5　Native Window 调度循环</title><defs><marker id="arwina" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图 5　Native Window 调度循环</text>
<path d="M480.0 115 V129.0 H248.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arwina)"/>
<path d="M480.0 115 V129.0 H712.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arwina)"/>
<path d="M248.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arwina)"/>
<path d="M712.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arwina)"/>
<path d="M480.0 303 V317.0 H248.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arwina)"/>
<path d="M480.0 303 V317.0 H712.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arwina)"/>
<path d="M248.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arwina)"/>
<path d="M712.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arwina)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Sequence / Kernel</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">任务列表、模板、缓存和 graph 协议</text>
<rect x="24.0" y="143" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">admit</text>
<text x="248.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">free SM / footprint / worker</text>
<rect x="488.0" y="143" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="712.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">timers</text>
<text x="712.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">稳定顺序的完成与恢复</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">visitor.execute(port,tile,t)</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">局部计算、read / store、yield 下一依赖</text>
<rect x="24.0" y="331" width="448.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="248.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">PanelStore</text>
<text x="248.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">resident / pending / dirty</text>
<rect x="488.0" y="331" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="712.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Windows.bus</text>
<text x="712.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">L2 / HBM / ingress FIFO</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">retire / drain / next task</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">释放 SM；stage 完成后进入下一 kernel 或 graph repeat</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">已证明状态重复的 graph cycle 可以跳过，完整 trace 不跳过</text></svg>
<figcaption>图 5　Native Window 调度循环。已证明状态重复的 graph cycle 可以跳过，完整 trace 不跳过</figcaption>
</figure>

### 3.3 两种内存实现与账本守恒

| 项 | 显式 MemoryRuntime（`memory/cache.py`） | 原生 PanelStore（`memory/panels.py` + `Windows.Port`） |
|---|---|---|
| 身份 | allocation_id + generation，view offset 与 span union | invocation + bank + recipe key（panel/latent/region） |
| 粒度 | granule，aligned 或 exact 事务；C1/full associative LRU | recipe 规定 panel/sector 字节，region 整体 LRU |
| 在途 | pending token，重叠 ranges 合并 | 同 key pending fill，settle 后 install |
| 写 | 完整覆盖免 RFO，部分写可能 fill；dirty eviction/bypass | store 安装 dirty；sector 访问可大于 payload |
| 跨调用 | 非 native Session 成功后保留 cache/visible state | native graph-local state，每次独立；图内 repeat 可重用 |

显式 runtime 检查 lookup=hit+miss+pending merge，dirty 初态+dirty added=结束 dirty+writeback+superseded。Native 检查 `read_bytes=hit_bytes+merged_bytes+dram_fill_bytes`，`HBM served=fill+writeback`，`L2 served=read+store sectors+fill sectors+tail sectors`，`dirty_initial+dirty_created=dirty_resident+writeback+dirty_replaced`。这些恒等式来自源码，不是实际 GPU counter 的完全等价。原生结果 `accounting_scope` 明确为 executed windows including warmup, excluding exact cycle reuse；重复图 `latency_us` 是 measured calls 均值，`makespan_us` 为 measured calls 求和，账本不能机械地除以重复次数（warmup 与周期跳过会改变计数）。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" width="100%" role="img" aria-label="图 6　原生 panel 访问与填充合并" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif">
<title>图 6　原生 panel 访问与填充合并</title><defs><marker id="armema" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图 6　原生 panel 访问与填充合并</text>
<path d="M480.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#armema)"/>
<path d="M480.0 209 V223.0 H170.7 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#armema)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#armema)"/>
<path d="M480.0 209 V223.0 H789.3 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#armema)"/>
<path d="M170.7 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#armema)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#armema)"/>
<path d="M789.3 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#armema)"/>
<path d="M480.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#armema)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Port.read</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">panel key + bytes + bank</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">PanelStore lookup</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">settle 完成 fill / 查 LRU / pending</text>
<rect x="24.0" y="237" width="293.3" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="170.7" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">resident hit</text>
<text x="170.7" y="281" text-anchor="middle" font-size="11" fill="currentColor">计 downstream L2</text>
<rect x="333.3" y="237" width="293.3" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">pending fill</text>
<text x="480.0" y="281" text-anchor="middle" font-size="11" fill="currentColor">等待共享 completion</text>
<rect x="642.7" y="237" width="293.3" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="789.3" y="262" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">miss</text>
<text x="789.3" y="281" text-anchor="middle" font-size="11" fill="currentColor">提交 HBM fill</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">L2 FIFO 与 HBM join</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">实际 consumer deadline = max(路径完成)</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">store / dirty evict</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">必要 HBM writeback；退役可晚于计算</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">该图不等同于通用 AccessDemand 的区间 cache</text></svg>
<figcaption>图 6　原生 panel 访问与填充合并。该图不等同于通用 AccessDemand 的区间 cache</figcaption>
</figure>

### 3.4 Isolated stage DAG：为何仍有 max 与 sum

对量化 Linear，`operators/gemm/recipes/sm100/runtime.py::graph` 将每个 stage 的 lanes 建为不同 fixed duration domain，再串接前一 stage 的全部 completion。Fast `_barriers` 直接 $T=\sum_s\max_l t_{s,l}$。MoE `waves.events` 表达均匀 K-step、turn、相邻阶段 overlap，Attention worker `Program.nodes` 生成 setup 与 lanes 的 join，V4/Delta 家族生成通用拓扑 DAG，由 `isolated.reference` 或 `isolated.fast` 求解：

$$E_i=d_i+\max_{j\in pred(i)}E_j,\qquad T=\max_i E_i.$$

这里的 duration 是配方已求出的服务量，不是全局可竞争的动态 request；`isolated.reference` 为每个服务节点构造独立 fixed-slot domain。节点名称即便包含 `tensor` 或 `hbm`，也不代表与另一个独立算子共用相同硬件实例。当前 native_partial 的价值是有明确的几何、精度、状态、因果、边界和参数迁移；尚不应宣称完全资源驱动。Stage latency 不得与它已经覆盖的 TC/TMA/epilogue 原语重复收费。

### 3.5 Fast、轻量 API 与复用边界

`fast/__init__.py::FastEligibility` 检查 fixed/production 协议（production 必须同时有 ring、physical）；`trace=full` 回到 reference；无 C++ 或 `ARCHSIM_DISABLE_NATIVE=1` 使用 `ExactWindows`；C++ contract=1 且 architecture 匹配才启用 `Compiled`。`fast/native/` 内 memory、SM100 matrix/attention/dispatch/stage 代码实现等价算法，不是新的校准模型。`stream_ns` 对均匀 6-slot 流可用闭式，条件不成立则逐步。`fast/resident.py::Resident` 缓存已加载 profile、dispatch、target rates；`latency.py::ArchSim` 用 OrderedDict 缓存成功结果（默认 8192），key 覆盖 kind/precision/boundary/device_scope/uniform/workload，`selected_ids`/`page_table`、长数组等绕过缓存；输入相同的两层可复用预测值，并不共享真实 L2 或 KV ownership。更换设备/profile 要创建新实例；失败抛 `MissingEvidence/Unsupported`，不能填 0。

归档 `reports/latency.md`：阶段路径 B200 CPU cache-off P50 GEMM 38.94µs、Attention 114.59µs、MoE 167.90µs；cache hit P50 1.90/3.20/4.29µs。BF16 逐事件路径明显更慢，不能拿阶段路径开销宣传所有算子；CPU 仿真时间不参与 GPU latency 误差统计。归档报告声称 346 输入×5 设备，1662 有耗时、4 missing、64 unsupported，Python/C++ 等价容差 rel 1e-10、abs 1e-9µs；这是归档记录，非此次重新跑的计时。

## 4. 参数校准、精度路径和跨设备迁移

### 4.1 参数生产与共享服务

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 564" width="100%" role="img" aria-label="图 7　可复现的参数生产与在线预测" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif">
<title>图 7　可复现的参数生产与在线预测</title><defs><marker id="arprofa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="562" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图 7　可复现的参数生产与在线预测</text>
<path d="M248.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arprofa)"/>
<path d="M712.0 115 V129.0 H480.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arprofa)"/>
<path d="M480.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arprofa)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arprofa)"/>
<path d="M480.0 397 V411.0 H480.0 V425" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arprofa)"/>
<rect x="24.0" y="49" width="448.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="248.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Microbench</text>
<text x="248.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">独占 / 联合 / 计数器 / kernel 观测</text>
<rect x="488.0" y="49" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="712.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">已校准组件输入</text>
<text x="712.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">data/sources；保留适用协议</text>
<rect x="24.0" y="143" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">harness.calibrate</text>
<text x="480.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">SM100 extraction / recipe coefficients / route catalog</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">profiles/sm100/b200</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">common / gemm / attention / moe + services.json</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">predict / predict_target</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">profile digest 校验；device scaling；重新几何与求解</text>
<rect x="24.0" y="425" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="450" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">harness.validate.accuracy</text>
<text x="480.0" y="469" text-anchor="middle" font-size="12" fill="currentColor">独立完整 kernel 归档 / 分组 APE</text>
<text x="480" y="547" text-anchor="middle" font-size="12" fill="currentColor">校准不读整算子 validation 或 paired archive；部分组件不是 raw 重采集</text></svg>
<figcaption>图 7　可复现的参数生产与在线预测。校准不读整算子 validation 或 paired archive；部分组件不是 raw 重采集</figcaption>
</figure>

`data/raw/b200/{primitives,fixed,production,gemm,attention,moe}` 保存采集输入；`data/sources` 保留已校准导入组件。`harness/calibrate/sm100` 及 `arch_sim/calibration/sm100.py` 提取服务参数并编译 route catalog（不使用完整 kernel latency 作为 dispatch 表）。共享服务在 `services.json` 中提取 Linear bandwidth/projection/访存包/expert HBM/aux reference rate；profile loader 校验引用摘要和展开后的 profile_id，`inspect_profile`/`lookup_primitive` 还校验 component digest、轴、单位和适用范围。归档 docs 描述校准重建 30 份 profile/config 加一份 shared services。完整模块误差来自 `data/raw/b200/validation`，跨卡来自 `data/raw/paired`；不要混用校准和独立验证。这里的“microbenchmark-driven”包括原语、组合探针、stage 计时和既有组件导入，不表示所有参数均为独立硬件原语。

```bash
python -m harness.release
python -m harness.calibrate
python -m harness.calibrate --device b200 --out outputs/b200
python -m pytest -q
python -m harness.validate --workers 4
python -m harness.validate.accuracy --workers 4
python -m harness.benchmark.latency --target b200 --repeat 5
```

GPU 探针入口 `microbench/primitives/sm100/{build.sh,collect.py,verify.py,counters.py}`、`fixed/build.sh`、`microbench/recipes/{gemm,attention,moe}`；重采集需匹配 CUDA、CUTLASS/FlashMLA、vLLM/后端版本及图协议，原采集不自动覆盖发布 profile。详细入口见仓库 `docs/calibration.md`。`reports/parameters.csv` 保存逐字段来源、单位及缩放规则；`parameter_count` 因路径、shape、实际引用参数而变，非全 profile 参数数。Family diagnostics 的 active 参数通过微小扰动检查服务变化（不是简单数 JSON key）。

### 4.2 当前覆盖矩阵

| 入口 | profile（相对 B200） | 核心执行模型 |
|---|---|---|
| fixed GEMM / dense / grouped MoE | `common/fixed.json` | native window |
| BF16 NVJet / DSA / TRTLLM MoE | `common/production.json` + routes | native window，指定 signature |
| GEMM fp8 / fp8_block / nvfp4 | `gemm/<dtype>.json` | stage barriers |
| Dense/MLA vLLM worker | `attention/production.json` | setup + lane DAG |
| DeepSeek V4/V4.1、GDN/KDA | `attention/layer.json` + `families.json` | 专有 stage DAG + state events |
| MoE fp8/fp8_block/nvfp4/mxfp4_mxfp8 | `moe/<dtype>.json` + `<dtype>_routes.json` | homogeneous waves + K-step DAG |

详细数学、支持域及例子见同批 `GEMM_Sim_Modeling_V5_Code_Aligned.md`、`Attention_Sim_V3_Resource_Architecture_Code_Aligned.md`、`MoE_Sim_V2_Resource_Microarchitecture_Code_Aligned.md`。

### 4.3 跨芯片：资源供给重算，而非整 latency 统一比例

`core/scaling.py::DeviceScaling` 定义 $s_N=N_t/N_s,s_T=P_t/P_s,s_S=S_t/S_s,s_H=BW_t/BW_{base},s_C=C_{L2,t}/C_{L2,s}$；`tensor_per_sm=s_T/s_N`，`clock=s_S/s_N` 是 per-SM scalar throughput proxy，非真实目标频率。`equivalent_load(a,p,g)=ap/g` 表达注入/供给比，避免仅因增加闲置 SM 而降低 HBM load。不同精度使用 rate_key 对应峰值表；缺失不能自动用 BF16 比例替代。`transfer/mapping.py` 核对 target spec、footprint、capability；`transfer/solve.py` 重新计算 geometry、capacity、rates、cache/graph；各低精度/worker/family 配方自己的 transfer 路径负责服务映射。对缺少目标 L2、ready、clock 等证据，按协议明确假设，并生成 center/low/high 条件预测（rate 变化非概率置信区间）。

| 配置 | 归档 SM / L2 | 支持及证据 |
|---|---|---|
| b200 | 148 / 126.5 MiB | 发布本地校准 |
| b300_148 | 148 / 见 `configs/devices/b300/148.json` | 假设沿用 SM100；与 160 版本区分 |
| b300 / b300_160 | 160 / 126 MiB | 288 GB、8 TB/s 为归档 spec；非独立 profile |
| dv100p | 80 / 64 MiB | 128 GB、1.826 TB/s、BF16 600 TFLOP/s，归档假设 |
| dv105 | 80 / 64 MiB | 64 GB、614.4 GB/s、BF16 300 TFLOP/s，归档假设 |
| A800/H200/RTX PRO 6000 | 预留 | 尚无可用预测注册；目录不等于可预测 |

这里特别保留源码中的 DV100P/DV105 数字，不将它们替换成另一次讨论的 DV100/X7105 规格。若实际自研芯片设计已改变，应先更新设备规格、证据与合法模板，然后重新计算。B300 148 与 160 均属情景。DV 未验证 V4.1 MXFP8/NVFP4 cache 和 MXFP4×MXFP8 MoE。

归档 CPU suite 可运行性（不是准确度）：B200 346/0/0，B300 两配置各 345/1/0，DV 两配置各 313/1/32（estimated/missing/unsupported）。一条 BF16 推断 route 只允许源；DV 的 32 项包括 V4.1 18、MX MoE 14。完整 API `predict_target(spec,source_profile=...,target='b300_148',scenario=True,solver='exact_fast')`；返回 `scenario_us['center']`，`source_us`、speedup 等视路径；`ArchSim(target,scenario=True)` 仅中心情景，返回秒。

## 5. 验证、诊断与后续发展边界

### 5.1 归档准确度摘要

APE=$100|T_{pred}/T_{obs}-1|$，P50/P90 按分组统计。仓库目标 P50<15%、P90<30%，不是所有路径统一通过。以下仅摘录归档 `reports/accuracy.md`，完整逐组数据在原仓库。

| 分组 | 样本 | P50 APE | P90 APE |
|---|---:|---:|---:|
| fixed.attention | 96 | 7.46% | 13.41% |
| fixed.gemm | 96 | 4.14% | 12.73% |
| fixed.moe | 48 | 6.96% | 12.04% |
| layer.v4 | 312 | 1.79% | 3.14% |
| layer.v41 | 768 | 5.31% | 9.63% |
| linear.fp8 | 128 | 5.87% | 12.85% |
| linear.fp8_block | 128 | 8.12% | 20.59% |
| linear.nvfp4 | 128 | 10.72% | 22.04% |
| mla.module.all | 240 | 13.02% | 24.32% |
| mla.module.fp8_block.context | 48 | 22.70% | 28.35% |
| mla.module.nvfp4.context | 48 | 16.53% | 20.65% |
| moe.all.auto | 330 | 6.78% | 21.81% |
| moe.all.observed | 330 | 5.74% | 18.67% |
| moe.mxfp4_mxfp8.auto | 66 | 14.58% | 32.87% |
| moe.mxfp4_mxfp8.observed | 66 | 14.28% | 22.33% |
| production.dsa | 79 | 6.82% | 10.46% |
| production.gemm | 310 | 9.20% | 22.09% |
| production.moe | 48 | 5.31% | 10.77% |
| worker.mla.module | 360 | 9.39% | 20.52% |

跨设备必须同时报告绝对误差与比例误差。Block FP8 paired B300 148 的绝对 P50/P90=88.81/94.99%，B200 同归档=88.37/94.78%，比值误差仅 4.25/10.87%；不能以比例好替代绝对可信度。MLA 837 对 B300 148 为 38.80/51.05%，GDN 21 对为 50.06/118.52%。BF16 GEMM 70 对、MoE 4 对缺 kernel/graph/protocol 一致性证明。DV 无 GPU 真值。

### 5.2 输出如何读

先看 `status`（estimated 才可用；missing_evidence、unsupported、invalid 保留 reason，显式无进展另有 wait_graph）；再看 `boundary`,`selection`,`model_kind`,`profile_hash`,`coverage`,`assumptions`,`opaque`；随后查看 `latency_us`、`work`、`traffic`、`resources`、`timeline`、`state_delta`。不同路径的 `service_us` 可能是阶段 wall time、lane duration 或 worker 累计，不能直接求和解释 makespan。对 `sensitivity=True` 的 +20% 局部资源干预，native 路径重新跑 fresh runtime；其它路径按 recipe 重新生成阶段供给，指标可能为降幅百分数或 speedup 对象。不是对真实 GPU 因果瓶颈的证明；比较前核对参数种类、作用域和初态。

### 5.3 与 LLMInferSim / FabricSim 的边界

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" width="100%" role="img" aria-label="图 8　当前可接入的层次与未来扩展（区分实线契约与建议）" style="display:block;width:100%;height:auto;max-width:960px;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif">
<title>图 8　当前可接入的层次与未来扩展（区分实线契约与建议）</title><defs><marker id="arllma" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="currentColor"/></marker></defs><rect x="1" y="1" width="958" height="468" rx="12" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".22"/><text x="24" y="31" font-size="18" font-weight="700" fill="currentColor">图 8　当前可接入的层次与未来扩展（区分实线契约与建议）</text>
<path d="M480.0 115 V129.0 H248.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arllma)"/>
<path d="M480.0 115 V129.0 H712.0 V143" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arllma)"/>
<path d="M248.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arllma)"/>
<path d="M712.0 209 V223.0 H480.0 V237" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arllma)"/>
<path d="M480.0 303 V317.0 H480.0 V331" fill="none" stroke="currentColor" stroke-opacity=".65" stroke-width="1.5" marker-end="url(#arllma)"/>
<rect x="24.0" y="49" width="912.0" height="66" rx="8" fill="#8760b1" fill-opacity=".12" stroke="#8760b1" stroke-width="1.4"/><text x="480.0" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">LLMInferSim</text>
<text x="480.0" y="93" text-anchor="middle" font-size="12" fill="currentColor">rank-local shape / request / histogram / state ownership</text>
<rect x="24.0" y="143" width="448.0" height="66" rx="8" fill="#168477" fill-opacity=".12" stroke="#168477" stroke-width="1.4"/><text x="248.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">当前 ArchSim latency API</text>
<text x="248.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">一次本地算子，独立预测，返回 seconds</text>
<rect x="488.0" y="143" width="448.0" height="66" rx="8" fill="#b47b35" fill-opacity=".12" stroke="#b47b35" stroke-width="1.4"/><text x="712.0" y="168" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">外部 FabricSim（建议）</text>
<text x="712.0" y="187" text-anchor="middle" font-size="12" fill="currentColor">通信需求 / topology / collective</text>
<rect x="24.0" y="237" width="912.0" height="66" rx="8" fill="#78879a" fill-opacity=".12" stroke="#78879a" stroke-width="1.4"/><text x="480.0" y="262" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">上层 rank program</text>
<text x="480.0" y="281" text-anchor="middle" font-size="12" fill="currentColor">当前应显式组织依赖；不假设可预测 compute-comm contention</text>
<rect x="24.0" y="331" width="912.0" height="66" rx="8" fill="#3178b8" fill-opacity=".12" stroke="#3178b8" stroke-width="1.4"/><text x="480.0" y="356" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">未来：共同事件与资源绑定</text>
<text x="480.0" y="375" text-anchor="middle" font-size="12" fill="currentColor">需要跨子系统 service contract、endpoint/L2/HBM 共享及验证</text>
<text x="480" y="453" text-anchor="middle" font-size="12" fill="currentColor">ArchSim 当前不包含通信、serving scheduler 或多算子 Session</text></svg>
<figcaption>图 8　当前可接入的层次与未来扩展（区分实线契约与建议）。ArchSim 当前不包含通信、serving scheduler 或多算子 Session</figcaption>
</figure>

现阶段上层可以可靠调用形状到秒 API，保留各边界，按依赖编排 rank-local workload；EP/TP collective 另行建模。不能把计算和通信的孤立 latency 在任意 overlap 比例下当作资源竞争结果。真正系统级统一需导出可共享的 resource demands、endpoint DMA/SM copy、同 L2/HBM 竞争、外部 arrival tokens 及 lifecycle，并放宽 `Session.run` 单调用限制；对 opaque stage 明确独占/覆盖，不能直接混入动态仲裁。当前没有实现该集成，亦未对 LLMInferSim/FabricSim 工程源码做审计。

### 5.4 研究与下一阶段（非当前实现）

保留原设计三个重要方向：统一参数证据和跨精度物理几何；通过独占与联合 microbench 逐步分解 composite；以动态资源竞争和状态/容量干预验证跨资源配置泛化。优先把 native window FIFO 与显式 service domain 的语义打通，同时保留可复现基线；其次让 stage path 逐步输出真实可绑定的 demand/coverage，避免纯 stage 合成；再做跨算子和计算/通信统一执行。新增架构必须具备合法 ISA、tile、placement、资源规格和独立 probe，不把已有目录当作支持。原方案中 exact max-plus、adaptive experiment selection、跨算子共享等概念并非全部落地。论文/专利新颖性仍需要独立检索与验证，本文仅做源码对齐，不重新查新。

**源码核对索引：** `api.py::Session.run/predict`；`registry.py::lower`；`core/plan.py`；`engine/reference.py::Engine/State`；`engine/windows.py::Port/Windows`；`resources/service.py::allocate`；`memory/cache.py::MemoryRuntime`；`memory/panels.py::PanelStore`；`native.py::bind/run`；`fast/__init__.py::FastEligibility/solve`；`isolated.py::reference/fast`；`transfer/solve.py::predict_target`；`latency.py::ArchSim`；`docs/architecture.md`、`docs/calibration.md`、`docs/transfer.md`、`reports/{accuracy,transfer,latency}.md`。
