# Attention

先确定请求列表，每个请求都有独立的 query 长度和已缓存长度。普通 prefill 从空缓存开始，chunk 还要读取前缀，decode 常见为每请求一个新 token。页表、KV 精度、头数、分割策略与实际图批量共同决定搬运量和可用并行度。

| 输入边界 | 计时范围 |
|---|---|
| core | 以已准备的输入执行注意力核心 |
| kv_update | 新增 KV 的写入和相应状态操作 |
| forward_mha | 对应 worker 的 MHA 前向子路径 |
| module | 对应模块配方定义的投影、准备、注意力、输出和状态更新 |

仅比较相同边界。投影融合、重叠和缓存状态会影响总时间。MLA 使用压缩历史或者展开后的临时数据，分别计算读取、重排、投影、核心和归并。投影几何由 [GEMM 投影配方](../arch_sim/operators/gemm/recipes/sm100/projection.py)提供。Dense 与 MLA worker 使用 `attention/production.json`。BF16 DSA 稀疏核心通过 `common/production.json` 读取实际索引和页布局。

DeepSeek V4、V4.1、GDN 与 KDA 使用 `attention/layer.json`，它通过摘要绑定同目录的 `families.json`。V4 模块按图批量计算辅助投影、窗口更新和反向 RoPE，CSA 还计算主分支、索引分支、压缩发布和资源等待的关键路径。V4.1 使用自身的执行配方。Delta 路径单独处理状态读写、chunk 和推测长度。对推测结果的提交由 `commit_speculative` 处理。

[实测报告](../reports/accuracy.md)中 worker 的原始模块集和分支验证集分别统计。分支验证中 Block FP8、NVFP4 的 MLA 上下文阶段仍有超过 15% 的中位误差。联合使用模型与性能诊断时应保留精度、请求分布和实际 kernel 的信息。
