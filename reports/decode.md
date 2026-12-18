# 解码流水线独立验证

本地 B200、vLLM 0.32.0，测量窗口内 NVML 共 1305 次 SM 频率采样，均为 1965 MHz。所有[原始计时](../data/raw/b200/validation/decode.json.gz)只用于验证。按组报告绝对百分比误差，未达到 P50 < 15%、P90 < 30% 的组为 GQA.bf16.write.after_kv_write。

| 分组 | 数量 | P50 | P90 |
|---|---:|---:|---:|
| GQA.bf16.read.after_kv_write | 24 | 5.98% | 13.18% |
| GQA.bf16.read.cold | 24 | 10.53% | 15.68% |
| GQA.bf16.read.warm | 24 | 10.20% | 15.84% |
| GQA.bf16.write.after_kv_write | 24 | 15.66% | 22.83% |
| GQA.bf16.write.cold | 24 | 12.30% | 19.13% |
| GQA.bf16.write.warm | 24 | 10.42% | 15.84% |
| GQA.fp8.read.after_kv_write | 24 | 11.23% | 21.33% |
| GQA.fp8.read.cold | 24 | 14.96% | 21.98% |
| GQA.fp8.read.warm | 24 | 13.77% | 23.57% |
| GQA.fp8.write.after_kv_write | 24 | 8.54% | 23.81% |
| GQA.fp8.write.cold | 24 | 5.54% | 17.74% |
| GQA.fp8.write.warm | 24 | 13.77% | 23.26% |
| MLA.BF16.main | 14 | 5.13% | 14.51% |
| MLA.BF16.module | 14 | 11.09% | 13.54% |

## 协议和边界

MLA 使用 GPU 5 的 DeepSeek V3 单层 worker 和 CUDA Graph 解码。输入 BF16、页长 32，覆盖 B=1、2、4、8、16、32，最深串行 4 个 tile。每组重复三次。main 只统计注意力主核，module 取输入投影到输出投影的 GPU 忙碌区间并集，两者各自取中位数。独立归约计入整层。

GQA 使用 GPU 3 的 FlashInfer TRTLLM-gen 独立核心。32 个 Q 头、8 个 KV 头、头维 128、页长 16。B 取 1、4、8、16，含新增 token 的长度取 159、881、1793、3311、5121、7457。同步核对 kernel 与网格。每组使用三个进程各重放五次，取 15 个计时的中位数。

read 对两倍 L2 大小的缓冲求和，write 对相同大小的缓冲做原地加法。cold 在驱逐后调用，after_kv_write 在驱逐后追加 KV 再调用。warm 仅预跑同一核心，两个标签对应独立重复，没有执行驱逐。准备操作位于计时范围外。两种驱逐实验共用相同的预测输入，未对外加驱逐流量设置补偿参数。

所有 GQA 控制形状均受 HBM 或 L2 限制。逐条核对后，首批数据依赖没有延长这些形状的关键路径。[写回计数器和真实 worker 对照](state_decode.md)显示，外部写驱逐增加了主核执行期间的 DRAM 写入。该干预仅用于诊断。

运行 `python -m harness.validate.decode` 可重放本报告。采集入口为 `worker_paged_decode.Fixture` 和 `timed_states`，MLA 使用 `mla.collect`，按样本 case 调用，重复 3 次，KV 预算 2 GiB。
