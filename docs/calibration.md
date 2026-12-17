# 校准与验证

## 使用现有测量重建

在 ArchSim 根目录运行。CPU 校准需要 Python 和 NumPy，不需要 GPU、CUDA、三个原工程的源码或它们的 Python 包。预测只读固定配置。

```bash
python -m harness.calibrate
python -m harness.calibrate --device b200 --out outputs/b200
python -m arch_sim.cli predict --problem configs/workloads/fp8.json --profile outputs/b200/gemm/fp8.json
```

第一条在临时目录中生成 31 份配置及共享服务，再按 JSON 内容与发布版逐项比对。第二条要求输出目录为空或尚不存在。它只读取本仓库的校准输入，可在没有 `profiles` 和内置共享服务文件的环境运行。生成的目录包含 32 份 JSON，请连同根目录下的 `services.json` 一起保存。发布目录 [services.json](../profiles/sm100/b200/services.json) 和重建目录使用相同格式。辅助阶段原有的 7.7 TB/s 参考带宽由校准协议提供，写入共享服务的 `auxiliary.reference_hbm_bytes_us`，单位为 B/µs。共享服务的内容摘要和展开后的配置摘要均须通过校验。

[公共采集工具](../microbench/common)负责设备信息、样本检查和进程调用。[SM100 探针](../microbench/primitives/sm100)包含 CUDA 编译目标及 B200 采样网格。原语重建在 [SM100 原语校准](../arch_sim/calibration/sm100.py) 中实现。各算子的[离线校准](../harness/calibrate/sm100)共用[发布与绑定检查](../harness/calibrate/common)。当前只注册了 B200 校准协议，其他设备需要单独的探针、采样和验证证据。

## 参数怎样生成

| 部分 | 校准输入和计算 |
|---|---|
| 通用原语和固定模板 | 复制、等待、缓存、独立流水和计数器测量用于计算各阶段供给和启动代价 |
| GEMM | 低精度核心、轮换、输入量化及打包计时用于拟合服务项。投影采用单权重探针和单独的 NVFP4 190 个校准 shape |
| Attention | 原生写入、MLA 矩形探针、V4 压缩、V4.1 索引与回放、GDN/KDA 状态与分块等测量用于重建对应组件 |
| MoE | 独立指令探针和阶段事件用于拟合辅助服务。按 W13、W2 的工作量和耗时求解流水、排空及掩码代价 |
| 分派 | 根据无耗时的形状和 kernel 观测编译 Linear 命中表以及四种精度的专家分派表 |
| 共享服务 | 从组件结果统一提取 Linear 带宽、投影、访存包、专家 HBM、辅助服务，配置通过引用复用同一数值 |

**复现范围**　当前支持在仓库内复现 B200 发布配置。仍有部分硬件和算子组件以已校准的输入保存在 `data/sources`，例如 BF16 库和 DSA 服务、分页和 MLA 的部分分派与服务、V4 系列的部分设备与执行参数。分派观测从冻结目录中的无耗时记录整理得到。MoE 的 `projections.json.gz` 保存按原协议换算的工作量及分阶段计时。这些输入与采集平台有关。新硬件需要提供匹配的组件和观测，不能直接沿用这些 B200 输入作为新芯片实测。校准过程不读取整算子计时验证集或跨芯片归档。

## 数据边界

| 位置 | 用途 |
|---|---|
| `data/raw/b200/primitives` | 复制、等待、带宽、混合 warp 和计数器 |
| `data/raw/b200/fixed` | 固定模板的阶段控制、流水补充、缓存和空图测量 |
| `data/raw/b200/production` | BF16 分派、资源占用和写回控制 |
| `data/raw/b200/gemm` | 核心、轮换、输入量化与打包探针 |
| `data/raw/b200/attention` | 原生 KV 写入、MLA、V4、V4.1、GDN/KDA 探针 |
| `data/sources`、`configs/recipes` | 导入的组件校准、设备速率和实验轴 |
| `data/raw/b200/validation` | 精简后的实测输入与时间统计量 |
| `data/raw/b200/moe` | 分派、辅助服务、投影阶段测量及独立 PDL 对照 |
| `data/raw/paired` | 匹配过的 B200/B300 归档输入与耗时 |
| `data/suites/single.json` | 346 个 CPU 回归输入、配方、预期状态和时延 |

## 回归与发布

`python -m pytest -q` 运行单元测试。`python -m harness.validate --workers 4` 使用已发布配置检查冻结输入，在 `outputs/audit` 写出逐例结果和参数表。纯校准迁移不需要重跑精度采集。

需要重新计算精度时，`python -m harness.validate.accuracy --workers 4` 和带 `--archive` 的命令分别更新本地和跨芯片对照。确认配置、测试和报告后，用 `python -m harness.release --write` 更新根目录的 SHA-256 清单。普通验收只运行 `python -m harness.release`。

## GPU 编译和抽测

使用空闲 B200。固定探针使用 SM100a，需 CUDA、CMake、CUPTI 及指定版本的 CUTLASS。计数器采集另需 Nsight Compute。依赖提交和许可证见[来源说明](../THIRD_PARTY_NOTICES.md)。下面假定 `CUTLASS_ROOT` 已指向对应的 CUTLASS 源码，示例选择物理 GPU 2。

```bash
bash microbench/primitives/sm100/fixed/build.sh
bash microbench/primitives/sm100/build.sh
python -m microbench.primitives.sm100.smoke --gpu 2
```

抽测依次运行一次 GEMM 双阶段模板、MoE 分组流水和因果 Attention prefill。它检查结果正确性和采样有效性，不更新校准输入。DSA 的可选独立探针使用 FlashMLA 配套的 CUTLASS 头文件，两个 CUTLASS 版本不可混用。

```bash
bash microbench/primitives/sm100/dsa/build.sh "$FLASHMLA_ROOT" "$FLASHMLA_CUTLASS_ROOT" build/native/dsa.so
```

## 按需重新采集

以下为独立入口示例。示例选择物理 GPU 0，采集前确认它空闲。

```bash
python -m microbench.primitives.sm100.collect --gpu 0 --out outputs/probes/primitives/transport
python -m microbench.primitives.sm100.verify --gpu 0 --out outputs/probes/primitives/axes
python -m microbench.primitives.sm100.neighborhood --gpu 0 --out outputs/probes/primitives/mixed
python -m microbench.primitives.sm100.counters --gpu 0 --out outputs/probes/primitives/counters
CUDA_VISIBLE_DEVICES=0 python -m microbench.primitives.sm100.writeout
```

固定模板在设置 `CUTLASS_ROOT` 后运行 `bash microbench/primitives/sm100/fixed/build.sh`。依次使用 `microbench.primitives.sm100.fixed` 下的 calibrate、detached、visitor、pressure、probes、causal、retention 和 envelope 模块。低精度和 worker 探针需要与本地测量相同的 vLLM 0.32.0 及相应后端。以下给出各类入口。

```bash
bash microbench/recipes/gemm/probes.sh 0
CUDA_VISIBLE_DEVICES=0 python -m microbench.recipes.gemm.rotation 0
CUDA_VISIBLE_DEVICES=0 python -m microbench.recipes.gemm.activation token
CUDA_VISIBLE_DEVICES=0 python -m microbench.recipes.attention.worker 0
python -m microbench.recipes.moe.collect register
CUDA_VISIBLE_DEVICES=0 python -m microbench.recipes.moe.collect routes fp8
CUDA_VISIBLE_DEVICES=0 python -m microbench.recipes.moe.collect time fp8
CUDA_VISIBLE_DEVICES=0 python -m microbench.recipes.moe.pdl fp8
```

MLA worker 的位置参数选择精度组合。其余组件可按需采集。例如下列命令分别测量投影、MLA 矩形、分页 Attention 和 MoE 辅助服务。

```bash
mkdir -p outputs/probes/{gemm,attention,moe}
CUDA_VISIBLE_DEVICES=0 python -m microbench.recipes.gemm.projection outputs/probes/gemm/projection.json
CUDA_VISIBLE_DEVICES=0 python -m microbench.recipes.gemm.projection outputs/probes/gemm/mx.json --mx
CUDA_VISIBLE_DEVICES=0 python -m microbench.recipes.attention.mla_nonsplit outputs/probes/attention/nonsplit.json
CUDA_VISIBLE_DEVICES=0 python -m microbench.recipes.attention.worker_paged_decode outputs/probes/attention/paged.json --survey
CUDA_VISIBLE_DEVICES=0 build/native/moe/moe_auxiliary > outputs/probes/moe/services.jsonl
```

探针写入指定的输出目录。重建默认读取 `data/raw/b200` 和 `data/sources`。新采集结果需要先核对设备、软件栈、图、路由和计时边界，按相应输入格式整理后再替换校准输入。保留必要的 SHA-256 和采样协议。单独运行探针不会覆盖现行配置。

归一化、逐元素和 Embedding 的共用微基准与独立验证流程见[通用算子](vector.md)。
