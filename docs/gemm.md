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

生产 BF16 路径按显式 kernel 或 `common/routes.json` 中的路由确定是否具备预测条件。校准项包含双 CTA 重叠、Tensor 吞吐、TMA 就绪、L2 包速率和写回速率。固定模板的参数不能直接代替库分派。

低精度 Linear 采用六权重轮换的 CUDA Graph 协议。动态 FP8 与 Block FP8 用工作集相对 L2 容量估算流式缺失比例，`clamp(2 × 字节数 / L2容量 − 1, 0, 1)`。动态量化按行和 K 方向迭代计算。Block FP8 按 K 是否超过 128、是否整组对齐选择归约、转换、转置或多组吞吐公式，DeepGEMM 还计算 scale 打包。NVFP4 分开计算量化、补齐、矩阵乘和输出复制。每阶段内部取各并行资源耗时的最大值。

实现见 [low.py](../arch_sim/operators/gemm/recipes/sm100/low.py)。[低精度校准](../harness/calibrate/sm100/gemm.py)使用探针和非负拟合。部分参数包含特定库与编译器的执行开销，目标芯片的 kernel 变化需另外验证。
