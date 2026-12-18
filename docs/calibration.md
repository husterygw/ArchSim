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

## 频率采集与归档

离线校准和报告重放读取 `data/` 中已核验的记录。下面的命令仅用于在 B200 上重新采集。选择空闲 GPU 并安装 `nvidia-ml-py`。从工程根目录执行 Bash 命令，给每次测量使用新的输出目录。

`microbench.common.clocks` 按物理 GPU 编号选卡，用 UUID 限定子进程的可见设备，约每 10 ms 记录时间、SM 频率、利用率、显存频率与降频原因。它不改变 GPU 时钟。退出码非零、缺少有效采样或可核对的 UUID 不一致时，归档会失败。采样值无法证明短内核执行期间的瞬时频率。

```bash
set -e
gpu=0
mkdir -p outputs/probes
d=$(mktemp -d outputs/probes/decode.XXXXXXXX)
runs=()
for kind in bf16 fp8 mla gdn kda; do
    python -m microbench.common.clocks "$gpu" "$d/$kind.clocks" -- \
        python -m microbench.recipes.attention.decode_worker "$kind" "$d/$kind"
    runs+=(--run "$kind" initial "$d/$kind" "$d/$kind.clocks")
done
for family in dense mla; do
    CUDA_VISIBLE_DEVICES="$gpu" python -m microbench.recipes.attention.dispatch "$family" "$d/$family.json"
done
python -m microbench.recipes.attention.archive dispatch "$d/dispatch.json.gz" \
    "$d/dense.json" "$d/mla.json" "${runs[@]}"
```

每个形状的计时窗口从上一个结果文件写完开始，到当前文件写完结束，首个窗口向前取一秒。归档前请保留原始文件修改时间。只采纳窗口内所有 SM 读数均为 1965 MHz 的首个有效结果。混频和无样本窗口列入 `excluded_clocks`。需要复测时，使用新目录并按时间顺序追加 `--run`，将标签从 `initial` 换成唯一的复测名。打包不会覆盖已有文件。

新归档属于候选数据。先核对覆盖形状、精度、计时边界、内核和派发网格，再决定是否更新正式证据。历史频率审计和分卡实验可从压缩证据重放，逐次 NVML 日志及旧采集环境没有随工程发布。

## MLA 低精度 prefill

CPU 复核使用仓库内的压缩测量。运行 `python -m harness.validate.mla_prefill` 可重建[分组报告](../reports/mla_prefill.md)，核对执行路径、重叠区间并集、量化探针对照及两组整层误差。历史主表由 `python -m harness.validate.accuracy --workers 8` 单独生成。

在 B200 和 vLLM 0.32.0 上重新采集时，为每条命令提供空闲设备和新的输出路径。独立量化和投影使用单权重 CUDA Graph，worker 整层沿用真实编译分派。

```bash
set -e
gpu=0
mkdir -p outputs/probes
d=$(mktemp -d outputs/probes/mla.XXXXXXXX)
for dt in fp8_block nvfp4; do
    python -m microbench.common.clocks "$gpu" "$d/$dt.clocks" -- \
        python -m microbench.recipes.gemm.worker_projection "$gpu" "$dt" "$d/$dt.jsonl"
done
python -m microbench.common.clocks "$gpu" "$d/packing.clocks" -- \
    python -m microbench.recipes.attention.mla_packing "$d/packing.json"
python -m microbench.recipes.attention.archive projection "$d/worker.json.gz" "$d"
python -m microbench.recipes.attention.archive packing "$d/mla_packing.json.gz" "$d"
```

量化和投影各测 19 个 M 与 4 组 (N,K)。检查设备 UUID、kernel、频率、启动网格和五个计时窗口。两份 JSONL 按精度名映射到行列表，压缩存储于 `data/raw/b200/gemm/projection/worker.json.gz`。校准只读取其中的量化耗时。对 K 为 7168 和 16384 的两组，分别用 M 为 3072、768 的耗时中位数之差除以元素数之差。将这两个斜率的中位数乘 148 后取倒数，得到每 SM 执行速率。两端 SM 快照必须都是 1965 MHz。另用 NVML 采样核对负载期间频率，快照本身不能证明锁频。KV 写入及拼接探针保存在 `data/raw/b200/validation/mla_packing.json.gz`，供检查共享服务使用。

整层复测从 `mla_holdout.json.gz` 或 `mla_attribution.json.gz` 提取形状。每组投影、缓存和计算精度独立启动一个 worker 进程。以下示例采集新形状中的一组。

```bash
base=outputs/probes/mla/holdout_fp8_block_bf16_bf16
mkdir -p outputs/probes/mla
python -m microbench.common.clocks 0 "$base.clocks" -- \
    python -m microbench.recipes.attention.mla holdout fp8_block bf16 bf16 "$base"
```

所有组合完成后运行 `python -m microbench.recipes.attention.archive prefill outputs/probes/mla/holdout.json.gz outputs/probes/mla/holdout_*/`。每组目录旁保留同名的 `.clocks` 文件。按每次调用的 GPU 时间线核对后端、图重放与 kernel 次序。整层耗时、阶段残差以及 B300 归档均不参与校准。
