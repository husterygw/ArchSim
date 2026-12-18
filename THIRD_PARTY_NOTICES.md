# 数据与代码来源

ArchSim 的几何、执行规则、设备参数、测量协议和测试输入部分改编自以下工程。固定提交记录已移植的测量与校准实现来源，运行时无需检出这些工程。[导入记录](data/sources/imports)保留来源与内容标识。

| 工程 | 提交 | 使用范围 | 上游声明 |
|---|---|---|---|
| GemmSim | ee974c3f0c87e58142f8e96a6f4684f8f6e40d57 | 固定模板、低精度 Linear、投影、分组与复制服务 | THIRD_PARTY_NOTICES.md、third_party/cutlass/LICENSE.txt |
| AttentionSim | 5254f7ab2547981c90c1e76b24d6920c94cb3da7 | 分页注意力、MLA、V4、V4.1、Delta 和 worker 测量 | THIRD_PARTY_NOTICES.md、microbench/cuda/dsa/FlashMLA-LICENSE |
| MoeSim | ff0792b766dd6f149b13488c6ecf032db140646b | 专家分组、kernel 识别、布局、缓存、流量与辅助操作 | THIRD_PARTY_NOTICES.md、third_party/CUTLASS-LICENSE.txt |

固定模板改编自 NVIDIA CUTLASS Blackwell 示例，Attention 编译时使用示例 77。对应 CUTLASS 提交为 `098de2a652cf8f00fd70b2df54051c7eccbb855a`，见 [NVIDIA 许可证](microbench/licenses/CUTLASS-LICENSE.txt)。可选 DSA 探针改编自 vllm-project/FlashMLA 提交 `0eee43b12f034b657133cf2afca6a72ebb6efccf`，使用其配套的 CUTLASS 提交 `147f5673d0c1c3dcf66f78d677fd647e4a020219`，见 [FlashMLA MIT 许可证](microbench/licenses/FlashMLA-LICENSE)。

采集使用本地 CUDA、CUTLASS、PyTorch、vLLM、FlashInfer 和 Triton。MoE 专家测量配置摘自本地 AIConfigurator 的 DeepSeek V4 Flash 与 Pro 模型规格，保留原文件摘要。安装包不包含 GPU 探针、模型权重及上述第三方库的二进制文件。配对归档取自本地 ops_simu 和 AIConfigurator 数据，包括 vLLM 0.24.0 记录。对外分发代码、校准输入或测量数据前应核对相应来源和授权范围。

SM100 的低精度投影选型规则参考 DeepGEMM 的 `csrc/jit_kernels/heuristics/sm100.hpp` 和 FlashInfer 的 `flashinfer/gemm/kernels/utils.py`（Copyright (c) 2024 by FlashInfer team，Apache-2.0）。ArchSim 在 CPU 上按候选几何和设备规模计算默认布局，预测时无需加载这两个库。
