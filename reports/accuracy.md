# B200 单算子准确度

表中 P50、P90 为 |预测耗时 / 实测耗时 − 1| 的百分位数。目标为 P50 < 15%、P90 < 30%，分组独立判定。固定模板、生产库、核心计算、KV 写入、整层和 rank 内执行的计时边界不同。MoE 的 auto 和 observed 共享实测，分别用自动分派和实测 kernel 序列。all 行是对应子组汇总。

输入来自本地 B200 留存的实测记录。worker.mla.module 为 360 个 worker 输入，mla.module.all 为另行采集的 240 个分支验证输入。Linear 三组各含 128 个独立验证输入。另见[四精度全量及留出验证](gemm.md)。各组样本使用采集时的统计量，含重复采样中位数和 CUDA Graph 计时。主表通过公开预测入口重放，激活量化附表通过同一底层调度器分解阶段。CPU 结构用例不参与误差统计。

| 分组 | 数量 | P50 | P90 |
|---|---:|---:|---:|
| family.c1 | 24 | 3.83% | 6.52% |
| family.cooperative | 24 | 2.93% | 8.10% |
| family.csa | 24 | 2.06% | 2.22% |
| family.csa_index | 24 | 3.68% | 4.46% |
| family.csa_main | 24 | 1.74% | 3.85% |
| family.filtered | 24 | 5.04% | 7.90% |
| family.gdn_chunk | 24 | 13.99% | 19.73% |
| family.gdn_decode | 24 | 10.63% | 12.99% |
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
| family.kda_decode | 24 | 6.91% | 9.23% |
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
| family.v4 | 48 | 1.31% | 2.97% |
| family.v41 | 288 | 5.25% | 9.06% |
| fixed.attention | 96 | 7.46% | 13.41% |
| fixed.gemm | 96 | 4.14% | 12.73% |
| fixed.moe | 48 | 6.96% | 12.04% |
| layer.v4 | 312 | 1.72% | 3.15% |
| layer.v41 | 768 | 5.31% | 9.63% |
| linear.fp8 | 128 | 5.43% | 12.66% |
| linear.fp8_block | 128 | 7.88% | 21.03% |
| linear.nvfp4 | 128 | 7.49% | 16.69% |
| mla.module.all | 240 | 10.45% | 17.36% |
| mla.module.bf16.context | 48 | 4.64% | 17.43% |
| mla.module.bf16.generation | 32 | 10.84% | 16.99% |
| mla.module.fp8_block.context | 48 | 12.96% | 17.83% |
| mla.module.fp8_block.generation | 32 | 10.05% | 14.58% |
| mla.module.nvfp4.context | 48 | 8.30% | 16.34% |
| mla.module.nvfp4.generation | 32 | 13.90% | 18.75% |
| moe.all.auto | 330 | 5.85% | 17.67% |
| moe.all.observed | 330 | 5.85% | 17.67% |
| moe.fp8.auto | 88 | 5.78% | 13.81% |
| moe.fp8.observed | 88 | 5.78% | 13.81% |
| moe.fp8_block.auto | 88 | 4.81% | 12.07% |
| moe.fp8_block.observed | 88 | 4.81% | 12.07% |
| moe.mxfp4_mxfp8.auto | 66 | 10.73% | 22.60% |
| moe.mxfp4_mxfp8.observed | 66 | 10.73% | 22.60% |
| moe.nvfp4.auto | 88 | 5.05% | 17.59% |
| moe.nvfp4.observed | 88 | 5.05% | 17.59% |
| production.dsa | 79 | 6.82% | 10.46% |
| production.gemm | 310 | 9.20% | 22.09% |
| production.moe | 48 | 5.31% | 10.77% |
| worker.chunk_bf16.core | 24 | 4.98% | 9.79% |
| worker.chunk_bf16.forward_mha | 24 | 6.29% | 14.83% |
| worker.chunk_bf16.kv_update | 24 | 8.62% | 22.36% |
| worker.chunk_fp8.core | 24 | 4.35% | 8.31% |
| worker.chunk_fp8.forward_mha | 24 | 3.37% | 12.46% |
| worker.dense_bf16.core | 24 | 3.69% | 8.23% |
| worker.dense_bf16.kv_update | 24 | 7.12% | 10.29% |
| worker.dense_fp8.core | 24 | 3.92% | 12.08% |
| worker.dense_fp8.kv_update | 24 | 9.18% | 12.37% |
| worker.mla.module | 360 | 7.70% | 15.09% |
| worker.mla_paged_bf16.core | 24 | 3.91% | 7.37% |
| worker.mla_paged_bf16.kv_update | 24 | 6.38% | 15.93% |
| worker.prefill_bf16.core | 24 | 4.98% | 17.06% |
| worker.prefill_bf16.forward_mha | 24 | 6.72% | 18.61% |
| worker.prefill_bf16.kv_update | 24 | 5.11% | 15.76% |
| worker.prefill_fp8.core | 24 | 4.95% | 16.51% |
| worker.prefill_fp8.forward_mha | 24 | 6.33% | 19.06% |

## 激活量化

整次使用六权重 CUDA Graph 事件时间，量化使用图内相应 kernel 的实测时间。confirmation 汇总 token、padded、deep、single，aligned 单列。

| 分组 | 数量 | P50 | P90 |
|---|---:|---:|---:|
| aligned 整次 | 48 | 7.23% | 12.62% |
| aligned 量化 | 48 | 3.44% | 9.62% |
| confirmation 整次 | 580 | 6.02% | 15.47% |
| confirmation 量化 | 580 | 3.19% | 9.74% |
| deep 整次 | 36 | 8.72% | 19.67% |
| deep 量化 | 36 | 3.07% | 11.20% |
| padded 整次 | 144 | 8.15% | 20.86% |
| padded 量化 | 144 | 3.57% | 9.91% |
| single 整次 | 240 | 5.75% | 13.06% |
| single 量化 | 240 | 3.18% | 8.26% |
| token 整次 | 160 | 4.28% | 12.72% |
| token 量化 | 160 | 3.01% | 11.42% |
