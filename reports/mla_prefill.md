# MLA 低精度 prefill 整层验证

本地 B200、vLLM 0.32.0，单层 DeepSeek V3 worker，TP1、B=1，KV 页长 32，最大长度 8192。两组均覆盖 BF16 KV 与 BF16 计算、FP8 KV 与 BF16 计算、FP8 KV 与 FP8 计算。每个形状重复三次，取首个输入投影至输出投影之间 GPU 忙碌区间并集的中位数。编译模式为 FULL_AND_PIECEWISE，这些 prefill 步骤未观测到 CUDA Graph 重放。测量窗口 SM 采样均为 1965 MHz。

[原始主表](accuracy.md)按历史样本单列。mla_attribution 使用频率审计的同一组 96 个样本，逐条核对 UUID、输入与计时。mla_holdout 覆盖 72 个新增形状。两组均不参与校准。P50、P90 是绝对百分比误差。

| 分组 | 数量 | P50 | P90 |
|---|---:|---:|---:|
| mla_attribution.fp8_block | 48 | 13.08% | 18.86% |
| mla_attribution.nvfp4 | 48 | 8.12% | 14.25% |
| mla_holdout.fp8_block | 36 | 13.39% | 19.42% |
| mla_holdout.nvfp4 | 36 | 7.41% | 13.61% |

## 执行路径

每次调用含四个投影和三个动态量化 kernel。输入投影的量化在计时边界之前。FP8 Block 的 DeepGEMM tile、转置和 CTA 协作方式匹配 336/336。NVFP4 的 FlashInfer CUTLASS 单或双 CTA 标识匹配 336/336。NVFP4 worker 符号无法证明完整 tile，与独立探针的启动网格另行核对。

## 独立量化探针

每种精度从 76 个形状中剔除用于计算速率的 4 个形状。memory 仅含启动、L2 与 HBM，packed 加入该精度的融合量化执行速率。下表仅衡量单个量化 kernel。

| 分组 | 数量 | P50 | P90 |
|---|---:|---:|---:|
| fp8_block.memory | 72 | 29.58% | 65.18% |
| fp8_block.packed | 72 | 9.06% | 18.27% |
| nvfp4.memory | 72 | 13.06% | 28.95% |
| nvfp4.packed | 72 | 9.70% | 20.42% |

## 剩余误差

各列为（实测阶段耗时 − 预测阶段耗时）占实测整层耗时的平均百分比，正数表示低估。对中位数所在的一次调用按时间顺序分摊重叠区间。投影含末波写出，量化仅含投影输入量化，其他含归一化、RoPE、KV 写入、拼接、QKV 转换与复制。

| 组别 | 投影 | 量化 | 主核 | 其他 |
|---|---:|---:|---:|---:|
| mla_attribution.fp8_block | +10.39 | +1.05 | -0.22 | +1.48 |
| mla_attribution.nvfp4 | +5.84 | +0.17 | -0.99 | +1.29 |
| mla_holdout.fp8_block | +9.88 | +1.06 | -0.14 | +1.64 |
| mla_holdout.nvfp4 | +5.75 | +0.13 | -0.83 | +1.51 |
