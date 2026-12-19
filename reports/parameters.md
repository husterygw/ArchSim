# 单算子参数与敏感性

420 个输入覆盖 72 条执行配方。711 个校准字段经共享绑定后对应 592 个存储值。本组输入读取了其中 491 个。逐项扰动时，有 434 个值至少影响一例的阶段耗时，402 个值至少影响一例的总耗时。有限输入下未触发响应的值仍可能被其它合法形状使用。

API 列是诊断接口报告的参数数目，各配方的统计口径可能不同。读取列按单次调度实际访问的校准值去重。窗口引擎采用参考执行器的服务记录，阶段图在参数扰动前回放一次，计入批量复制的表项，排除加载配置和调度搜索。它描述求解时使用的配置范围，不等于每次从磁盘读取的数量。

逐项增加非零校准值 0.01%，阶段列统计改变任一阶段服务的值，总耗时列统计改变最终延迟的值。共享服务按存储位置去重。各列依次给出最小值、中位数、最大值。没有触发的路径不能据此裁剪。

| 分组 | 输入数 | API | 读取 | 阶段 | 总耗时 |
|---|---:|---:|---:|---:|---:|
| family/deepseek_v4 | 13 | 3 / 9 / 18 | 13 / 22 / 29 | 3 / 9 / 18 | 3 / 8 / 15 |
| family/deepseek_v41 | 18 | 2 / 10 / 16 | 13 / 21 / 23 | 2 / 10 / 16 | 2 / 9 / 16 |
| family/gdn | 31 | 5 / 6 / 14 | 18 / 21 / 31 | 5 / 6 / 14 | 3 / 4 / 13 |
| family/kda | 30 | 4 / 6 / 14 | 18 / 21 / 31 | 4 / 6 / 14 | 3 / 4 / 12 |
| fixed/attention | 4 | 14 / 14.5 / 15 | 14 / 14.5 / 15 | 11 / 14 / 15 | 8 / 8.5 / 9 |
| fixed/gemm | 2 | 15 / 15.5 / 16 | 15 / 15.5 / 16 | 10 / 12.5 / 15 | 8 / 9.5 / 11 |
| fixed/moe | 5 | 17 / 18 / 19 | 17 / 18 / 19 | 14 / 15 / 16 | 9 / 11 / 12 |
| gemm/fp8 | 18 | 9 / 11 / 14 | 9 / 11 / 14 | 8 / 10 / 13 | 5 / 7 / 10 |
| gemm/fp8_block | 6 | 9 / 10.5 / 13 | 9 / 10.5 / 13 | 7 / 9 / 11 | 4 / 5.5 / 8 |
| gemm/nvfp4 | 5 | 11 / 13 / 13 | 11 / 13 / 13 | 8 / 10 / 10 | 5 / 7 / 7 |
| moe/fp8 | 18 | 16 / 17 / 17 | 16 / 17 / 17 | 13 / 14 / 17 | 10 / 11 / 14 |
| moe/fp8_block | 18 | 16 / 18 / 18 | 17 / 18 / 18 | 14 / 16 / 18 | 10 / 12 / 14 |
| moe/mxfp4_mxfp8 | 14 | 10 / 14 / 14 | 11 / 14 / 14 | 10 / 11.5 / 13 | 9 / 10.5 / 12 |
| moe/nvfp4 | 18 | 16 / 18 / 18 | 17 / 18 / 18 | 13 / 16 / 16 | 10 / 13 / 14 |
| production/attention | 2 | 13 / 13 / 13 | 13 / 13 / 13 | 10 / 10 / 10 | 9 / 9 / 9 |
| production/gemm | 7 | 10 / 10 / 12 | 10 / 15 / 15 | 9 / 10 / 10 | 5 / 7 / 7 |
| production/moe | 1 | 9 / 9 / 9 | 9 / 9 / 9 | 9 / 9 / 9 | 9 / 9 / 9 |
| worker/dsa/core/decode | 1 | 2 / 2 / 2 | 12 / 12 / 12 | 6 / 6 / 6 | 2 / 2 / 2 |
| worker/dsa/core/prefill | 1 | 3 / 3 / 3 | 12 / 12 / 12 | 7 / 7 / 7 | 3 / 3 / 3 |
| worker/dsa/indexed_core/decode | 1 | 5 / 5 / 5 | 13 / 13 / 13 | 12 / 12 / 12 | 5 / 5 / 5 |
| worker/dsa/indexed_core/prefill | 1 | 8 / 8 / 8 | 13 / 13 / 13 | 12 / 12 / 12 | 8 / 8 / 8 |
| worker/dsa/indexer/decode | 1 | 3 / 3 / 3 | 12 / 12 / 12 | 9 / 9 / 9 | 3 / 3 / 3 |
| worker/dsa/indexer/prefill | 1 | 5 / 5 / 5 | 12 / 12 / 12 | 10 / 10 / 10 | 5 / 5 / 5 |
| worker/dsa/module/chunk | 4 | 9 / 9.5 / 11 | 15 / 16 / 18 | 15 / 16 / 18 | 9 / 9.5 / 11 |
| worker/dsa/module/decode | 4 | 7 / 7.5 / 14 | 15 / 16.5 / 22 | 15 / 16.5 / 22 | 7 / 7.5 / 13 |
| worker/dsa/module/prefill | 5 | 8 / 9 / 14 | 15 / 15 / 19 | 14 / 15 / 19 | 8 / 9 / 14 |
| worker/gqa/core/chunk | 4 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 7 | 3 / 3 / 3 |
| worker/gqa/core/decode | 36 | 2 / 10 / 14 | 10 / 20 / 23 | 7 / 13 / 18 | 2 / 6 / 8 |
| worker/gqa/core/prefill | 3 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 6 | 3 / 3 / 3 |
| worker/gqa/kv_update/decode | 8 | 1 / 1 / 1 | 7 / 7 / 7 | 1 / 1 / 1 | 1 / 1 / 1 |
| worker/mha/core/chunk | 1 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 6 | 3 / 3 / 3 |
| worker/mha/core/decode | 1 | 2 / 2 / 2 | 10 / 10 / 10 | 7 / 7 / 7 | 2 / 2 / 2 |
| worker/mha/core/prefill | 1 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 6 | 3 / 3 / 3 |
| worker/mla/core/chunk | 6 | 6 / 6 / 6 | 16 / 16 / 16 | 12 / 12 / 14 | 6 / 6 / 6 |
| worker/mla/core/decode | 25 | 5 / 11 / 14 | 14 / 19 / 20 | 8 / 12 / 16 | 5 / 8 / 11 |
| worker/mla/core/prefill | 7 | 3 / 4 / 4 | 10 / 14 / 14 | 7 / 10 / 10 | 3 / 4 / 4 |
| worker/mla/forward_mha/chunk | 6 | 11 / 12 / 12 | 22 / 22 / 22 | 17 / 18 / 20 | 11 / 12 / 12 |
| worker/mla/forward_mha/prefill | 6 | 9 / 10 / 10 | 19 / 19 / 19 | 15 / 15 / 16 | 9 / 10 / 10 |
| worker/mla/kv_update/chunk | 3 | 2 / 2 / 2 | 8 / 8 / 8 | 2 / 2 / 2 | 2 / 2 / 2 |
| worker/mla/kv_update/decode | 7 | 1 / 1 / 2 | 7 / 7 / 10 | 1 / 1 / 3 | 1 / 1 / 2 |
| worker/mla/kv_update/prefill | 4 | 2 / 2 / 2 | 8 / 8 / 10 | 2 / 2 / 3 | 2 / 2 / 2 |
| worker/mla/module/chunk | 4 | 8 / 8 / 8 | 15 / 15 / 16 | 14 / 14 / 14 | 8 / 8 / 8 |
| worker/mla/module/decode | 17 | 8 / 11 / 16 | 16 / 24 / 29 | 15 / 23 / 28 | 8 / 11 / 16 |
| worker/mla/module/prefill | 31 | 8 / 17 / 22 | 15 / 26 / 29 | 13 / 23 / 28 | 8 / 17 / 22 |
| worker/mqa/core/chunk | 1 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 6 | 3 / 3 / 3 |
| worker/mqa/core/decode | 1 | 2 / 2 / 2 | 10 / 10 / 10 | 6 / 6 / 6 | 2 / 2 / 2 |
| worker/mqa/core/prefill | 1 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 6 | 3 / 3 / 3 |
| worker/msa/core/decode | 1 | 5 / 5 / 5 | 13 / 13 / 13 | 10 / 10 / 10 | 5 / 5 / 5 |
| worker/msa/core/prefill | 1 | 4 / 4 / 4 | 15 / 15 / 15 | 10 / 10 / 10 | 4 / 4 / 4 |
| worker/msa/indexer/decode | 1 | 4 / 4 / 4 | 13 / 13 / 13 | 9 / 9 / 9 | 4 / 4 / 4 |
| worker/msa/indexer/prefill | 1 | 4 / 4 / 4 | 13 / 13 / 13 | 9 / 9 / 9 | 4 / 4 / 4 |
| worker/msa/kv_update/decode | 1 | 2 / 2 / 2 | 10 / 10 / 10 | 3 / 3 / 3 | 2 / 2 / 2 |
| worker/msa/kv_update/prefill | 1 | 2 / 2 / 2 | 10 / 10 / 10 | 3 / 3 / 3 | 2 / 2 / 2 |
| worker/msa/module/chunk | 4 | 11 / 11 / 11 | 18 / 18.5 / 19 | 17 / 17 / 17 | 11 / 11 / 11 |
| worker/msa/module/decode | 4 | 9 / 9 / 10 | 17 / 17 / 17 | 15 / 15 / 16 | 9 / 9 / 10 |
| worker/msa/module/prefill | 4 | 11 / 11.5 / 13 | 18 / 18.5 / 20 | 16 / 16.5 / 17 | 11 / 11.5 / 13 |

## Attention Worker 精度明细

下表细分上表的 Worker 输入，不重复计入总量。投影列仅用于整层计时。

| 分组 | KV | 投影 | 输入数 | API | 读取 | 阶段 | 总耗时 |
|---|---|---|---:|---:|---:|---:|---:|
| worker/dsa/core/decode | bf16 | — | 1 | 2 / 2 / 2 | 12 / 12 / 12 | 6 / 6 / 6 | 2 / 2 / 2 |
| worker/dsa/core/prefill | bf16 | — | 1 | 3 / 3 / 3 | 12 / 12 / 12 | 7 / 7 / 7 | 3 / 3 / 3 |
| worker/dsa/indexed_core/decode | bf16 | — | 1 | 5 / 5 / 5 | 13 / 13 / 13 | 12 / 12 / 12 | 5 / 5 / 5 |
| worker/dsa/indexed_core/prefill | bf16 | — | 1 | 8 / 8 / 8 | 13 / 13 / 13 | 12 / 12 / 12 | 8 / 8 / 8 |
| worker/dsa/indexer/decode | bf16 | — | 1 | 3 / 3 / 3 | 12 / 12 / 12 | 9 / 9 / 9 | 3 / 3 / 3 |
| worker/dsa/indexer/prefill | bf16 | — | 1 | 5 / 5 / 5 | 12 / 12 / 12 | 10 / 10 / 10 | 5 / 5 / 5 |
| worker/dsa/module/chunk | bf16 | bf16 | 1 | 9 / 9 / 9 | 15 / 15 / 15 | 15 / 15 / 15 | 9 / 9 / 9 |
| worker/dsa/module/chunk | bf16 | fp8_block | 1 | 10 / 10 / 10 | 17 / 17 / 17 | 17 / 17 / 17 | 10 / 10 / 10 |
| worker/dsa/module/chunk | bf16 | nvfp4 | 1 | 11 / 11 / 11 | 18 / 18 / 18 | 18 / 18 / 18 | 11 / 11 / 11 |
| worker/dsa/module/chunk | fp8 | bf16 | 1 | 9 / 9 / 9 | 15 / 15 / 15 | 15 / 15 / 15 | 9 / 9 / 9 |
| worker/dsa/module/decode | bf16 | bf16 | 1 | 7 / 7 / 7 | 15 / 15 / 15 | 15 / 15 / 15 | 7 / 7 / 7 |
| worker/dsa/module/decode | bf16 | fp8_block | 1 | 14 / 14 / 14 | 22 / 22 / 22 | 22 / 22 / 22 | 13 / 13 / 13 |
| worker/dsa/module/decode | bf16 | nvfp4 | 1 | 8 / 8 / 8 | 18 / 18 / 18 | 18 / 18 / 18 | 8 / 8 / 8 |
| worker/dsa/module/decode | fp8 | bf16 | 1 | 7 / 7 / 7 | 15 / 15 / 15 | 15 / 15 / 15 | 7 / 7 / 7 |
| worker/dsa/module/prefill | bf16 | bf16 | 2 | 8 / 8.5 / 9 | 15 / 15 / 15 | 14 / 14.5 / 15 | 8 / 8.5 / 9 |
| worker/dsa/module/prefill | bf16 | fp8_block | 1 | 12 / 12 / 12 | 18 / 18 / 18 | 18 / 18 / 18 | 12 / 12 / 12 |
| worker/dsa/module/prefill | bf16 | nvfp4 | 1 | 14 / 14 / 14 | 19 / 19 / 19 | 19 / 19 / 19 | 14 / 14 / 14 |
| worker/dsa/module/prefill | fp8 | bf16 | 1 | 9 / 9 / 9 | 15 / 15 / 15 | 15 / 15 / 15 | 9 / 9 / 9 |
| worker/gqa/core/chunk | bf16 | — | 4 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 7 | 3 / 3 / 3 |
| worker/gqa/core/decode | bf16 | — | 19 | 4 / 9 / 10 | 11 / 19 / 22 | 7 / 12 / 14 | 2 / 5 / 6 |
| worker/gqa/core/decode | fp8 | — | 17 | 2 / 13 / 14 | 10 / 20 / 23 | 9 / 16 / 18 | 2 / 7 / 8 |
| worker/gqa/core/prefill | bf16 | — | 3 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 6 | 3 / 3 / 3 |
| worker/gqa/kv_update/decode | bf16 | — | 4 | 1 / 1 / 1 | 7 / 7 / 7 | 1 / 1 / 1 | 1 / 1 / 1 |
| worker/gqa/kv_update/decode | fp8 | — | 4 | 1 / 1 / 1 | 7 / 7 / 7 | 1 / 1 / 1 | 1 / 1 / 1 |
| worker/mha/core/chunk | bf16 | — | 1 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 6 | 3 / 3 / 3 |
| worker/mha/core/decode | bf16 | — | 1 | 2 / 2 / 2 | 10 / 10 / 10 | 7 / 7 / 7 | 2 / 2 / 2 |
| worker/mha/core/prefill | bf16 | — | 1 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 6 | 3 / 3 / 3 |
| worker/mla/core/chunk | bf16 | — | 3 | 6 / 6 / 6 | 16 / 16 / 16 | 12 / 12 / 14 | 6 / 6 / 6 |
| worker/mla/core/chunk | fp8 | — | 3 | 6 / 6 / 6 | 16 / 16 / 16 | 12 / 12 / 14 | 6 / 6 / 6 |
| worker/mla/core/decode | bf16 | — | 25 | 5 / 11 / 14 | 14 / 19 / 20 | 8 / 12 / 16 | 5 / 8 / 11 |
| worker/mla/core/prefill | bf16 | — | 4 | 3 / 4 / 4 | 10 / 14 / 14 | 7 / 9.5 / 10 | 3 / 4 / 4 |
| worker/mla/core/prefill | fp8 | — | 3 | 4 / 4 / 4 | 14 / 14 / 14 | 9 / 10 / 10 | 4 / 4 / 4 |
| worker/mla/forward_mha/chunk | bf16 | — | 3 | 11 / 12 / 12 | 22 / 22 / 22 | 17 / 18 / 20 | 11 / 12 / 12 |
| worker/mla/forward_mha/chunk | fp8 | — | 3 | 11 / 12 / 12 | 22 / 22 / 22 | 17 / 18 / 20 | 11 / 12 / 12 |
| worker/mla/forward_mha/prefill | bf16 | — | 3 | 9 / 10 / 10 | 19 / 19 / 19 | 15 / 15 / 16 | 9 / 10 / 10 |
| worker/mla/forward_mha/prefill | fp8 | — | 3 | 9 / 10 / 10 | 19 / 19 / 19 | 15 / 15 / 16 | 9 / 10 / 10 |
| worker/mla/kv_update/chunk | bf16 | — | 3 | 2 / 2 / 2 | 8 / 8 / 8 | 2 / 2 / 2 | 2 / 2 / 2 |
| worker/mla/kv_update/decode | bf16 | — | 7 | 1 / 1 / 2 | 7 / 7 / 10 | 1 / 1 / 3 | 1 / 1 / 2 |
| worker/mla/kv_update/prefill | bf16 | — | 4 | 2 / 2 / 2 | 8 / 8 / 10 | 2 / 2 / 3 | 2 / 2 / 2 |
| worker/mla/module/chunk | bf16 | bf16 | 1 | 8 / 8 / 8 | 15 / 15 / 15 | 14 / 14 / 14 | 8 / 8 / 8 |
| worker/mla/module/chunk | bf16 | fp8_block | 1 | 8 / 8 / 8 | 15 / 15 / 15 | 14 / 14 / 14 | 8 / 8 / 8 |
| worker/mla/module/chunk | bf16 | nvfp4 | 1 | 8 / 8 / 8 | 16 / 16 / 16 | 14 / 14 / 14 | 8 / 8 / 8 |
| worker/mla/module/chunk | fp8 | bf16 | 1 | 8 / 8 / 8 | 15 / 15 / 15 | 14 / 14 / 14 | 8 / 8 / 8 |
| worker/mla/module/decode | bf16 | bf16 | 3 | 8 / 10 / 11 | 16 / 22 / 22 | 15 / 19 / 20 | 8 / 10 / 11 |
| worker/mla/module/decode | bf16 | fp8_block | 3 | 13 / 15 / 16 | 23 / 29 / 29 | 23 / 27 / 28 | 13 / 15 / 16 |
| worker/mla/module/decode | bf16 | nvfp4 | 3 | 9 / 11 / 12 | 19 / 25 / 25 | 18 / 22 / 23 | 9 / 11 / 12 |
| worker/mla/module/decode | fp8 | bf16 | 3 | 10 / 10 / 11 | 16 / 21 / 22 | 16 / 20 / 21 | 10 / 10 / 11 |
| worker/mla/module/decode | fp8 | fp8_block | 3 | 15 / 16 / 16 | 28 / 29 / 29 | 27 / 28 / 28 | 15 / 16 / 16 |
| worker/mla/module/decode | fp8 | nvfp4 | 2 | 11 / 11.5 / 12 | 24 / 24.5 / 25 | 23 / 23.5 / 24 | 11 / 11.5 / 12 |
| worker/mla/module/prefill | bf16 | bf16 | 4 | 8 / 10.5 / 11 | 15 / 20.5 / 22 | 13 / 18 / 19 | 8 / 10.5 / 11 |
| worker/mla/module/prefill | bf16 | fp8_block | 4 | 10 / 16.5 / 18 | 16 / 25.5 / 27 | 14 / 22.5 / 23 | 10 / 16.5 / 18 |
| worker/mla/module/prefill | bf16 | nvfp4 | 4 | 11 / 17.5 / 19 | 17 / 26.5 / 28 | 14 / 23 / 23 | 11 / 17.5 / 19 |
| worker/mla/module/prefill | fp8 | bf16 | 7 | 8 / 11 / 14 | 15 / 22 / 23 | 13 / 19 / 23 | 8 / 11 / 14 |
| worker/mla/module/prefill | fp8 | fp8_block | 6 | 16 / 18.5 / 21 | 25 / 27.5 / 28 | 22 / 24.5 / 27 | 16 / 18.5 / 21 |
| worker/mla/module/prefill | fp8 | nvfp4 | 6 | 17 / 19.5 / 22 | 26 / 28.5 / 29 | 23 / 25.5 / 28 | 17 / 19.5 / 22 |
| worker/mqa/core/chunk | bf16 | — | 1 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 6 | 3 / 3 / 3 |
| worker/mqa/core/decode | bf16 | — | 1 | 2 / 2 / 2 | 10 / 10 / 10 | 6 / 6 / 6 | 2 / 2 / 2 |
| worker/mqa/core/prefill | bf16 | — | 1 | 3 / 3 / 3 | 11 / 11 / 11 | 6 / 6 / 6 | 3 / 3 / 3 |
| worker/msa/core/decode | bf16 | — | 1 | 5 / 5 / 5 | 13 / 13 / 13 | 10 / 10 / 10 | 5 / 5 / 5 |
| worker/msa/core/prefill | bf16 | — | 1 | 4 / 4 / 4 | 15 / 15 / 15 | 10 / 10 / 10 | 4 / 4 / 4 |
| worker/msa/indexer/decode | bf16 | — | 1 | 4 / 4 / 4 | 13 / 13 / 13 | 9 / 9 / 9 | 4 / 4 / 4 |
| worker/msa/indexer/prefill | bf16 | — | 1 | 4 / 4 / 4 | 13 / 13 / 13 | 9 / 9 / 9 | 4 / 4 / 4 |
| worker/msa/kv_update/decode | bf16 | — | 1 | 2 / 2 / 2 | 10 / 10 / 10 | 3 / 3 / 3 | 2 / 2 / 2 |
| worker/msa/kv_update/prefill | bf16 | — | 1 | 2 / 2 / 2 | 10 / 10 / 10 | 3 / 3 / 3 | 2 / 2 / 2 |
| worker/msa/module/chunk | bf16 | bf16 | 1 | 11 / 11 / 11 | 18 / 18 / 18 | 17 / 17 / 17 | 11 / 11 / 11 |
| worker/msa/module/chunk | bf16 | fp8_block | 1 | 11 / 11 / 11 | 19 / 19 / 19 | 17 / 17 / 17 | 11 / 11 / 11 |
| worker/msa/module/chunk | bf16 | nvfp4 | 1 | 11 / 11 / 11 | 19 / 19 / 19 | 17 / 17 / 17 | 11 / 11 / 11 |
| worker/msa/module/chunk | fp8 | bf16 | 1 | 11 / 11 / 11 | 18 / 18 / 18 | 17 / 17 / 17 | 11 / 11 / 11 |
| worker/msa/module/decode | bf16 | bf16 | 1 | 9 / 9 / 9 | 17 / 17 / 17 | 15 / 15 / 15 | 9 / 9 / 9 |
| worker/msa/module/decode | bf16 | fp8_block | 1 | 10 / 10 / 10 | 17 / 17 / 17 | 16 / 16 / 16 | 10 / 10 / 10 |
| worker/msa/module/decode | bf16 | nvfp4 | 1 | 9 / 9 / 9 | 17 / 17 / 17 | 15 / 15 / 15 | 9 / 9 / 9 |
| worker/msa/module/decode | fp8 | bf16 | 1 | 9 / 9 / 9 | 17 / 17 / 17 | 15 / 15 / 15 | 9 / 9 / 9 |
| worker/msa/module/prefill | bf16 | bf16 | 1 | 11 / 11 / 11 | 18 / 18 / 18 | 16 / 16 / 16 | 11 / 11 / 11 |
| worker/msa/module/prefill | bf16 | fp8_block | 1 | 12 / 12 / 12 | 19 / 19 / 19 | 17 / 17 / 17 | 12 / 12 / 12 |
| worker/msa/module/prefill | bf16 | nvfp4 | 1 | 13 / 13 / 13 | 20 / 20 / 20 | 17 / 17 / 17 | 13 / 13 / 13 |
| worker/msa/module/prefill | fp8 | bf16 | 1 | 11 / 11 / 11 | 18 / 18 / 18 | 16 / 16 / 16 | 11 / 11 / 11 |

[逐例明细](cases.csv) · [参数来源和迁移规则](parameters.csv)

## 单个 MoE 内的重叠

在同一个 rank 的一次调用中切换 FlashInfer PDL，MX 24 对，其余每组 32 对。重叠占比为 1 − kernel 时间区间并集长度 / kernel 时长总和。开关也会改变 kernel 签名，这组观测只能说明有交叠，无法单独证明重叠系数。

| 精度 | PDL 开启中位数 | PDL 关闭中位数 |
|---|---:|---:|
| fp8 | 5.48% | 0.39% |
| fp8_block | 10.23% | 0.21% |
| nvfp4 | 13.40% | 0.19% |
| mxfp4_mxfp8 | 19.93% | 0.26% |
