# MoE

模拟单个 rank 内已经确定的路由与专家计算。相同 token 总数下，专家分布越不均匀，尾部工作块的数量、SM 利用率和权重访问模式就越可能不同。输入应提供本地专家、全局专家、Top-K、隐藏维度、中间维度、精度以及实际 token 直方图。具体字段以 [NVFP4 输入](../configs/workloads/moe_nvfp4.json)为例。

1. 校验直方图、路由边界和权重布局。已提供 kernel 序列时核对签名，自动模式使用同精度路由目录。
2. 按各专家的有效行数确定 gate/up 与 down 投影分块、对齐和分波。按活动并行度和缓存压力计算读取、等待与计算服务，累计首波、稳态和尾波。
3. 根据实际 kernel 边界加入排序、量化、激活与合并等辅助工作。相邻阶段允许重叠的部分按较短阶段耗时乘以对应系数估算。路由工作区等特例单独处理。
4. 返回本地延迟与阶段信息。EP 会通过本地专家数、token 分布和 kernel 改变计算时间。跨 rank 的 dispatch、combine 通信和最慢 rank 等待需要在分布式框架中单独处理。

[PDL 对照](../reports/parameters.md)验证了单次调用内确有重叠。该证据不覆盖 MX。MXFP4 × MXFP8 自动路由在本地分支验证集的 P90 为 32.87%，仍超过目标。见 [waves.py](../arch_sim/operators/moe/recipes/sm100/waves.py)和[辅助阶段](../arch_sim/operators/moe/auxiliary.py)。
