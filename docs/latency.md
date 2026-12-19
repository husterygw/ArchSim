# 推理仿真中的单算子耗时

每个 worker 在初始化时为目标设备创建一个实例。一次调用只估算一个 rank 的一个算子，返回 Python `float`，单位为秒，可直接赋给 `latency_s`。硬件规格、校准服务、路由表和目标速率在实例内复用。更换设备或更新配置后应创建新实例。

## 选择芯片

```python
from arch_sim import ArchSim

sim = ArchSim("b200")
b300 = ArchSim("b300", scenario=True)
b300_148 = ArchSim("b300_148", scenario=True)
dv100p = ArchSim("dv100p", scenario=True)
dv105 = ArchSim("dv105", scenario=True)
```

`b300` 和 `b300_160` 都采用 160 SM。迁移设备必须显式启用 `scenario=True`。它们沿用已验证的 B200 模板和校准依据，按目标设备重算资源供给、工作量与分波，只求解中心情景。配置假设和未覆盖路径见[迁移说明](transfer.md)。B200 的预测对应 `predict`，迁移的预测对应 `predict_target` 的 `scenario_us["center"]`，从微秒转换为秒。

## 按 Shape 调用

```python
from arch_sim import ArchSim

sim = ArchSim("dv105", scenario=True)

gemm_s = sim.gemm(m=128, n=4096, k=7168, dtype="fp8")
attn_s = sim.attention(
    family="dense", phase="decode", boundary="core",
    batch_size=8, q_len=1, past_len=4095,
    q_heads=32, kv_heads=8, head_dim=128, kv_dtype="bf16",
)
moe_s = sim.moe(
    num_tokens=512, hidden_size=4608, intermediate_size=2048,
    global_num_experts=6, topk=2, ep=1, rank=0,
    dtype="fp8", distribution="balanced",
)
```

- **GEMM** 默认使用 BF16、TN 布局和库调用边界。可指定 `fp8`、`fp8_block` 或 `nvfp4`。保留六权重 CUDA Graph 协议和输入量化。BF16 默认优先使用 B200 记录，未见形状在合法候选中估计。可指定 `strategy="strict"` 要求精确记录，或使用 `source_fixed` 和 `search` 对比固定源调度与按目标资源重选。详见 [GEMM](gemm.md)。
- **Attention** 的 `past_len` 是本次调用前的历史长度，上例可见 4096 个 token。阶段由调用者传入。边界默认为 `core`。MLA 等已包含投影和 KV 更新的 `module` 应只计一次。显式 `requests` 与等长参数二选一，通用 Worker 按查询和历史长度分组。头数为单 rank 本地值，传 tp 不会再次除以并行度。未支持的布局或执行边界会被拒绝。
- **MoE** 的 `rank` 为 EP 组内从零开始的序号。专家按 rank 连续切分，余数分给前几个 rank。传入本地专家的 `histogram`，或显式选择 `distribution="balanced"`。全局分布应按实际分片切出本地部分。五种精度均由 ArchSim [自动选核](moe.md)，全局入口按有效 TP 切分中间维度。已经切分的形状用 `sim.moe_local`，输入本地中间维度、专家数和起始编号。算子不包含跨 rank 通信。

```python
from arch_sim import ArchSim

sim = ArchSim("b200")
mla_s = sim.attention(
    family="mla", phase="decode", boundary="module", kv_dtype="fp8",
    projection_dtype="fp8_block",
    requests=[{"id": str(i), "query_tokens": 1, "past_tokens": 511} for i in range(4)],
)
msa_s = sim.attention(
    family="msa", phase="decode", boundary="module",
    batch_size=2, q_len=1, past_len=4096, q_heads=64, kv_heads=4,
    kv_dtype="bf16", projection_dtype="fp8_block",
)
local_s = sim.moe(
    num_tokens=64, hidden_size=4608, intermediate_size=2048,
    global_num_experts=256, topk=2, ep=8, rank=1,
    histogram=[2] * 32, dtype="fp8_block",
)
```

上例 MSA 整层在 B200 的估计耗时约 46.67 µs，用到 10 项参数。默认由 ArchSim 选核。对分页及稀疏 Worker，`strategy="strict"` 限制为已有捕获，`strategy="explicit"` 需同时传 `kernel` 并匹配当前分派。手动指定仅用于核验，无法强制运行任意后端。详见[分系列执行过程](attention.md#从形状到耗时)。

复杂输入可以直接使用 `sim.latency(spec)`，其中 `spec` 是已有的 `ProblemSpec` 或相同字段的字典。可参考[工作负载示例](../configs/workloads)。固定模板、稀疏索引、显式状态版本、多个专家路由样本等均沿用原来定义的计费边界。每次调用独立，状态推进、KV 所有权和通信编排留给上层。

### 连续生成

每个目标设备在进程内复用同一个实例。以下示例在 B200 配置下模拟连续 128 步。每步的历史长度都不同，结果缓存不会命中。固定派发信息仍可复用。

```python
from arch_sim import ArchSim

sim = ArchSim("b200")
seconds = [
    sim.attention(family="dense", phase="decode", batch_size=8, q_len=1, past_len=n)
    for n in range(4096, 4224)
]
```

均匀 GQA 和 MLA 使用批量、查询长度和历史长度直接计算。显式请求仍检查 ID、页面、版本及适用的路由条件。关闭结果缓存不会关闭设备资源和派发预计算。参见[当前 CPU 调用开销](../reports/latency.md#attention-轻量接口)。

## 通用算子

```python
norm_s = sim.norm(rows=128, width=7168, residual=True)
gate_s = sim.qk_norm_rope(128, 32, 2, 256, 64, copy_gate=True)
act_s = sim.elementwise("silu_mul", rows=128, width=18432)
lookup_s = sim.embedding(tokens=128, hidden_size=7168, vocab_size=129280)
```

以上调用均返回秒。编译与显式 CUDA 路径的选择、RoPE 的本地头数和去重规则见[通用算子](vector.md)。完整诊断使用 `common/vector.json`。按 [vLLM 融合边界](fusion.md)决定是否单独调用，常驻接口不自动合并相邻调用。

## 缓存、失败和诊断

每个实例默认缓存最近使用的 8192 个成功预测，只保留输入键和耗时。键覆盖算子、精度、计费边界、设备范围、形状和完整工作负载选项。逐请求列表会按内容构造不可变键。显式稀疏索引、物理页表字段 `page_table` 及超长数组等输入会绕过缓存。输入相同的各层可复用耗时，各层的权重和运行状态仍独立维护。

- `sim.cache_info()` 提供命中、未命中、容量与当前条目数。绕过缓存的调用计入未命中。
- `sim.clear_cache()` 清空结果和计数，保留设备配置。构造参数 `cache_size=0` 可禁用结果缓存。
- 缺少校准或分派依据时抛出 `arch_sim.MissingEvidence`，超出当前建模能力时抛出 `arch_sim.Unsupported`。两者均继承 `ValueError`。调用方应保留失败原因，不能把失败当成零耗时。
- 需要参数清单、状态发布细节、时间线、B200 对照或迁移上下界时，使用[完整诊断接口](../README.md#完整诊断示例)。轻量路径不做逐参数扰动，也不额外求解高低速率情景。
