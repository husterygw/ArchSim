# vLLM 融合边界与耗时归属

接入推理仿真时，先确认每段工作由哪个调用计时。独立的 Add 才调用 `sim.elementwise("add", ...)`。残差已经进入 RMSNorm 时只调用 `sim.norm(..., residual=True)`。如果实测路径连量化或通信也融合了，需标记对应的覆盖缺口。ArchSim 的单算子接口看不到相邻调用，无法自动去重。

以本机 B200、BF16、128 行、宽度 4096 为例，残差归一化预测为 2.267 µs。若再独立加一次 Add，会多算 1.644 µs。这两个数字均为模型估计，实际误差见[分路径验证](../reports/vector.md)。

## 核对结果

本机环境为 vLLM 0.32.0 和 PyTorch 2.13.0+cu130。下表区分独立调用的 CUPTI 记录、根据本机源码确认的选择条件，以及尚未覆盖的执行方式。直接调用融合目标只能证明该入口的启动边界。实际 worker 是否命中，还取决于模型、量化配置、编译图和通信组。

| 场景 | 本地证据或条件 | 接入时计入 | 需要排除或另行验证 |
|---|---|---|---|
| 残差 Add 与 RMSNorm | 编译后的 vLLM 原生 IR 以及显式 CUDA 融合入口均观测到一次启动 | 残差路径用一次 `norm(residual=True)`，Gemma 另设 `gemma=True` | 不再加 Add 或普通 RMSNorm。当前耗时模型验证的是编译路径 |
| Q/K 归一化与 RoPE | 通用融合开关在本机默认优化级别中均关闭。手动调用全旋转融合入口为一次启动。独立 RoPE 的 Inductor 路径两次启动，显式 CUDA 一次 | 依据实际图选择 Q、K 分别归一化再旋转，或一次 `qk_norm_rope` | 不同时累计这两种拆分。无 Gate 的通用融合只覆盖头维 128、全旋转 |
| Qwen3.5 门控 Attention | 符合 Gate、NeoX 布局、数据类型和位置编码条件时，Triton 一次完成归一化、旋转和原始 Gate 复制 | 用 `qk_norm_rope(copy_gate=True)`，Attention 后独立出现的 Sigmoid 乘法用 `sigmoid_mul` | 复制 Gate 未执行 Sigmoid。若模块已含门控则跳过独立门控 |
| RoPE、KV 写入与索引 | 通用 RoPE 加 KV 写入的默认开关依赖 AITER。MiniMax M3 的 NVIDIA 稠密入口实测一次启动，稀疏实现还会传入主缓存、索引缓存和槽映射。MLA 也有专门的编译融合 | 按实际 Attention 边界分配 KV 写入。稠密 M3 本次直接调用未传缓存 | M3 的部分旋转和稀疏写入没有对应的通用耗时模型。验证集中借用了 M3 的头数，执行的是通用全旋转，不能当作 M3 模型验证 |
| MLP 激活与门控 | 四类激活的独立编译与 CUDA 入口均观测到各一次启动。编译的两类 Sigmoid 乘法也各为一次 | 独立 Dense MLP 按 Gate/Up GEMM、一次激活、Down GEMM 计算。共享专家按实际执行边界处理 | 不拆开 SiLU 和乘法。MoE 若含 `activation_and_quantization`，不另计同一专家激活和量化 |
| 归一化或激活加量化 | 残差归一化加动态逐 Token FP8、分块 FP8，以及 SiLU 乘法加分块 FP8、NVFP4，四个直接入口均实测为一次启动 | 独立量化由对应的低精度 `sim.gemm` 计入。融合图的量化需归入产生编码激活的同一调用 | 当前公开的 `gemm` 包含输入量化，未提供配套的预量化入口。不能将融合调用与完整低精度 GEMM 直接相加。未验证融合耗时 |
| TP AllReduce 加 RMSNorm | CUDA 候选要求 TP 大于 1、设备和 FlashInfer 支持、未开启 batch invariant，还受优化级别、消息长度和图匹配约束 | 确认拆分时分别计通信和归一化 | 已融合时按一个通信与计算联合边界处理。未做多卡实测，不能删除通信成本或把两个独立时间直接相加 |
| 分片 Embedding | TP1 直接查表。CUDA 未量化 TP 分片的本地掩码、编号转换、查表和清零合成一个 kernel，单卡模拟分片已确认 | 普通本地查表用 `embedding`。TP 分片根据 `reduce_results` 判断后续归约 | 本地查表模型未验证分片 kernel。单卡记录不含 AllReduce，分片掩码也不能重复累加 |

## 如何复核

- [常规调用记录](../data/raw/b200/vector/dispatch.json)包含 186 条基础路径和 48 条编译路径记录。每条保留输入、kernel 名、网格、线程和寄存器。编译元数据用于选择布局。
- [融合调用记录](../data/raw/b200/vector/fusion.json)包含 7 个直接入口，均为一次启动。量化与归一化使用 128 行、输出宽度 4096，FP8 分组为 128。M3 使用 64 个 Q 头、4 个 KV 头、头维 128 和旋转维 64。模拟词表分片只拥有输入中的 64 个 Token。记录由[采集脚本](../microbench/recipes/vector_fusion.py)生成，不含时间，不参与校准。
- vLLM 选择条件见安装包下的 `config/vllm.py`、`config/compilation.py` 和 `compilation/passes/pass_manager.py`。Inductor 下默认关闭一般自定义算子，具体模型仍可直接调用专用 kernel。量化模式及匹配规则见 `compilation/passes/fusion/{rms_quant_fusion,act_quant_fusion}.py`。FP4 模型会单独启用激活量化匹配。
- 模型特例见 `model_executor/models/qwen3_5.py` 复用的 `qwen3_next.py`、`models/minimax_m3/nvidia/model.py` 和 `model_executor/layers/vocab_parallel_embedding.py`。核对实际 worker 时需要使用相同的 TP、量化、batch 和编译选项，检查图重写后的 GPU 启动记录。

## 与 llminfersim 对照

| 调用位置，相对于 llm_sim | 注意事项 |
|---|---|
| `operators/norm.py`、`models/gqa_decoder.py` | 保留残差标记。通用 GQA 现在按 Q Norm、K Norm、RoPE 拆分，只有图确认融合时才替换整个序列 |
| `models/qwen35.py`、`models/minimax_m3.py` | 两者都描述 QK 准备，需区分 Gate 复制、部分旋转和写缓存。仅凭算子名无法决定边界 |
| `operators/mlp.py`、`operators/moe.py` | 区分 Dense、共享专家和路由专家的激活归属。广播门控与逐元素门控的输入流量不同 |
| `operators/gemm.py`、`operators/collective.py`、`operators/embedding.py` | 保留输入编码判断、通信归属和分片语义。例如输入已是目标编码时，原有的独立量化时间为零 |

本次只核对接口与执行边界，未改动推理框架。实际 worker 的融合命中率、联合通信耗时和完整推理误差仍需单独验证。
