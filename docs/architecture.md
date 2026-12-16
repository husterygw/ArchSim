# 单算子执行架构

输入描述一次调用。比如 BF16 矩阵乘，M 和 N 决定输出块数量，K 决定每块要完成的乘加轮数。库实际选用的 tile 和流水级数决定发射的指令、需要搬运的字节和能同时驻留的线程块数。最后一波可能只占用部分 SM。即使总 FLOP 相同，分块和访存顺序也会改变耗时。

```mermaid
flowchart TD
    Q[ProblemSpec 形状、精度、边界、状态] --> R[registry 选配方并检查实际分派]
    P[离线配置与共享服务] --> R
    H[B200 或目标规格] --> R
    R --> W[ExecutionPlan 工作量、张量、依赖、容量约束]
    W --> F[固定模板与生产 BF16 执行窗口]
    W --> G[低精度或 worker 的阶段依赖图]
    W --> D[显式工作组和访存事件]
    F --> E[驻留分配、流水与服务时钟]
    G --> C[计算、传输、辅助阶段与关键路径]
    D --> E
    E --> M[存储层次与资源释放]
    E --> T[耗时、工作量、资源与状态变化]
    M --> T
    C --> T
```

## 从输入到耗时

1. `arch_sim/registry.py` 根据类型、精度、执行边界和硬件能力选择配方。显式路由优先。证据不足的组合返回状态和原因。
2. `core` 记录逻辑工作量、实际发射量、张量布局及事件依赖。填充和对齐会增加实际字节与指令。调度前验证资源、依赖和状态版本。
3. 固定模板和生产 BF16 通过 `engine/windows.py` 展开流水。显式事件由 `engine/reference.py` 推进，`resources` 负责放置和服务，`memory` 维护区域缓存、填充和写回。一个工作组只有取得所需资源后才能启动。
4. 已知 kernel 序列的专用配方计算阶段需求，用 `isolated.py` 执行依赖图。阶段开始时间受最晚前驱限制。共享同一时间段的资源需求通常取最大值，串行阶段相加。有实测重叠依据时按配方显式处理。每种路径的建模粒度有差别，阶段图无法提供逐指令或逐地址的精确轨迹。
5. `predict` 负责生成计划并执行。需要检查单个事件时可用 `lower`、`execute` 和 `trace="full"`。使用 `Session` 可在单次调用之间保留支持的显式缓存与状态，每次只接受一个独立调用。worker 的 KV 发布、回滚及推测解码应服从各自状态契约。

执行计划的 `plan_hash` 覆盖配方声明的硬件能力要求。若保存过缺少这些要求的计划，请使用原始输入和配置重新调用 `lower` 生成计划。

## 多架构目录

以 B200 上的 BF16 GEMM 为例，算子层从形状计算逻辑乘加量，配方层结合实际库分派确定 tile、流水级数和每个工作组占用的 SM 数。硬件层核对指令和片上资源，再由求解器按校准速率推进计算和访存。

```mermaid
flowchart TD
    A[算子语义与形状] --> B[按架构和算子选择配方]
    H[SM100 指令能力与分配规则] --> B
    B --> C[物理工作量与资源需求]
    C --> V[校验能力、容量与驻留条件]
    H --> V
    D[设备规格与情景假设] --> V
    P[校准服务] --> E[执行窗口或阶段依赖图]
    V --> E
    E --> R[参考求解]
    E --> F[快速求解]
```

| 层次 | B200 实现 | 管理内容 |
|---|---|---|
| 架构 | [SM100](../arch_sim/hardware/arch/sm100) | 指令、Warp 和访存粒度、寄存器、SMEM、TMEM、Cluster 限制 |
| 设备 | [设备规格](../configs/devices/b200/device.json) | 148 个 SM、显存、带宽、L2 与计算峰值 |
| 配方 | [GEMM](../arch_sim/operators/gemm/recipes/sm100)、[Attention](../arch_sim/operators/attention/recipes/sm100)、[MoE](../arch_sim/operators/moe/recipes/sm100) | 具体 kernel 的分块、搬运路径、调度和编译协议 |
| 校准 | [微基准](../microbench/primitives/sm100)与[校准结果](../profiles/sm100/b200) | 采样点、服务曲线、流水和启动开销 |
| 执行 | [资源申请](../arch_sim/hardware/allocation.py)与[事件引擎](../arch_sim/engine) | 执行前检查、分配、排队、释放和统计 |

例如 NVJet 每个 CTA 有 256 个线程，每线程使用 255 个寄存器。每个 Warp 有 32 个线程，按 256 个寄存器的粒度向上取整，每个 Warp 申请 8192 个寄存器，8 个 Warp 共需 65536 个。原生执行、迁移和 C++ 加速都采用这一分配结果。只有提供编译资源占用的模板才能做这类逐 CTA 检查。仅有阶段耗时的配方仍按阶段建模。

B200 采用本地测得的 126.5 MiB L2 容量，设备文件中的 `inventory_l2_bytes` 保留归档规格的 126 MiB。源数据的采样横坐标保持原值。迁移时根据目标的 SM 数、容量和带宽重新计算需求与供给。详见[跨芯片迁移](transfer.md)。

### 新设备接入

以 H200 为例，先在 `arch_sim/hardware/arch/sm90/` 定义硬件能力与约束，在 `configs/devices/h200/` 提供实测设备清单，再注册实际可用的算子配方。专用探针归入 `microbench/primitives/sm90/`，测量存入 `data/raw/h200/`，校准结果和设备验证报告分别存入 `profiles/sm90/h200/` 和 `reports/h200/`。公共探针和算子采集入口继续使用 `microbench/common/` 和 `microbench/recipes/`。

[硬件注册入口](../arch_sim/hardware/registry.py)、[配方注册入口](../arch_sim/operators/recipes.py)和[校准入口](../harness/calibrate/__main__.py)分别管理硬件、执行模板和测量协议。仅预留目录不会启用预测。当前支持范围见[架构与设备支持表](../arch_sim/hardware/arch/README.md)。

## 如何解释瓶颈

以可重叠的乘加和传输为例，计算下界为发射 FLOP 除以有效吞吐，传输下界为实际传输字节除以有效带宽。两者之外还要计入启动、同步和末波。若增加 HBM 带宽只缩短了非关键阶段，整次耗时可能不变。可查看 [CPU 干预表](../reports/cases.csv) 中各资源增加 20% 后的耗时降幅，正值代表加速。它反映模型局部敏感性，仍需硬件干预实验才能验证瓶颈方向。

`reference` 提供参考执行。`exact_fast` 使用同一组参数和依赖，复用等价计算或调用可选 C++ 扩展。完整轨迹在需要时回到参考执行。测试比较时延、状态和资源明细，CPU 用时不参与 GPU 精度评分。
