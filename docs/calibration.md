# 校准与验证

## 使用现有测量重建

在 ArchSim 根目录运行。CPU 校准需要 Python 和 NumPy，不需要 GPU、CUDA、三个原工程的源码或它们的 Python 包。预测只读固定配置。

```bash
python -m harness.calibrate
python -m harness.calibrate --device b200 --out outputs/b200
python -m arch_sim.cli predict --problem configs/workloads/fp8.json --profile outputs/b200/gemm/fp8.json
```

第一条在临时目录中生成 27 份配置及共享服务，再按 JSON 内容与发布版逐项比对。第二条要求输出目录为空或尚不存在。它只读取本仓库的校准输入，可在没有 `profiles` 和内置共享服务文件的环境运行。生成的目录包含 28 份 JSON，请连同根目录下的 `services.json` 一起保存。发布目录 [services.json](../profiles/sm100/b200/services.json) 和重建目录使用相同格式。辅助阶段原有的 7.7 TB/s 参考带宽由校准协议提供，写入共享服务的 `auxiliary.reference_hbm_bytes_us`，单位为 B/µs。共享服务的内容摘要和展开后的配置摘要均须通过校验。

[公共采集工具](../microbench/common)负责设备信息、样本检查和进程调用。[SM100 探针](../microbench/primitives/sm100)包含 CUDA 编译目标及 B200 采样网格。原语重建在 [SM100 原语校准](../arch_sim/calibration/sm100.py) 中实现。各算子的[离线校准](../harness/calibrate/sm100)共用[发布与绑定检查](../harness/calibrate/common)。当前只注册了 B200 校准协议，其他设备需要单独的探针、采样和验证证据。

## 参数怎样生成

| 部分 | 校准输入和计算 |
|---|---|
| 通用原语和固定模板 | 复制、等待、缓存、独立流水和计数器测量用于计算各阶段供给和启动代价 |
| GEMM | BF16 读取矩阵、复制和就绪探针。低精度从轮换、量化及打包探针提取后端服务，矩阵部分复用投影速率。参见 [GEMM 的测量与验收](gemm.md#测量与验收)。投影采用单权重探针和单独的 NVFP4 190 个校准 shape |
| Attention | 原生写入、MLA 矩形探针、V4 压缩、V4.1 索引与回放、GDN/KDA 状态与分块等测量用于重建对应组件 |
| MoE | 独立指令探针和阶段事件用于拟合辅助服务。按 W13、W2 的工作量和耗时求解流水、排空及掩码代价 |
| 分派 | 根据无耗时的形状和 kernel 观测编译 BF16 Linear 的模板、网格与分派记录以及四种精度的专家分派表 |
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
| `data/raw/b200/moe` | 分派、辅助服务、投影阶段测量、MMA 探针、独立 PDL 对照与验证数据 |
| `data/raw/paired` | 匹配过的 B200/B300 归档输入与耗时 |
| `data/suites/single.json` | 420 个 CPU 回归输入、配方、预期状态和时延 |

## 回归与发布

`python -m pytest -q` 运行单元测试。`python -m harness.validate --workers 4` 使用已发布配置检查冻结输入，在 `outputs/audit` 写出逐例结果和参数表。纯校准迁移不需要重跑精度采集。

需要重新计算精度时，`python -m harness.validate.accuracy --workers 4` 和带 `--archive` 的命令分别更新本地和跨芯片对照。确认配置、测试和报告后，用 `python -m harness.release --write` 更新根目录的 SHA-256 清单。普通验收只运行 `python -m harness.release`。

### 冻结检查

用例包含 350 条原始基线和 70 条通用 Worker 输入，分别覆盖 17 条 Dense、16 条 MLA、19 条 DSA 和 18 条 MSA。运行 `python -m harness.validate` 会逐项检查执行配方、接口参数量、总耗时敏感项以及五种设备的状态和耗时。读取审计在独立回放中执行，正常调用不会触发扰动。发布前比对 `outputs/audit` 中的 cases.csv、parameters.csv、parameters.md 与仓库报告。

以下命令只需要已保留的测量，运行时会覆盖对应报告。形状覆盖、CPU 一致性和实测误差分别判断。

```bash
python -m harness.validate.gemm
python -m harness.validate.attention_series
python -m harness.validate.attention_inventory
python -m harness.validate.selection
python -m harness.validate.moe_general
```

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

## MoE 资源复测

直接使用已发布数据时，运行 `python -m harness.calibrate` 核对配置，再运行 `python -m harness.validate.moe_resources` 生成[本地报告](../reports/moe_resources.md)。新增文件中，只有 `mma.json.gz` 参与服务校准。其余四份文件分别用于 BF16 调度、MX 重叠、低精度留出和大规模 NVFP4 诊断。已有分阶段校准数据仍需保留。

如需重新采集，在独立工作副本中从空的 `outputs/probes/moe` 开始。以下示例使用一张空闲 B200，GPU 编号可改。探针不设置频率，归档要求观测窗口内只有 1965 MHz。计时和时钟日志使用独占创建。执行 `locality` 和 `archive` 会更新副本中的原始数据。运行前核对 vLLM 0.32.0、FlashInfer、CUDA 与 NVML 环境。

```bash
set -e
gpu=2
d=outputs/probes/moe
python -m microbench.recipes.moe.collect register
cutlass=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("flashinfer").origin).parent / "data/cutlass")')
cmake -S microbench/primitives/sm100 -B "$d/native" -DCUTLASS_ROOT="$cutlass"
cmake --build "$d/native" --target moe_mma moe_fixed_grouped -j 4
cp "$d/native/moe/moe_fixed_grouped" "$d/grouped"
python -m microbench.common.clocks "$gpu" "$d/mma_clock.json" -- \
    "$d/native/moe/moe_mma" > "$d/mma.csv"
python -m microbench.recipes.moe.locality "$gpu"
python -m microbench.common.clocks "$gpu" "$d/mx_pdl.clock" -- \
    python -m microbench.recipes.moe.pdl mxfp4_mxfp8
for dt in fp8 fp8_block nvfp4 mxfp4_mxfp8; do
    for item in time:1 confirm:2 final:3; do
        python -m microbench.common.clocks "$gpu" "$d/${dt}${item#*:}.clock" -- \
            python -m microbench.recipes.moe.collect "${item%:*}" "$dt"
    done
done
python -m microbench.common.clocks "$gpu" "$d/large.clock" -- \
    python -m microbench.recipes.moe.collect large nvfp4
python -m microbench.recipes.moe.archive
python -m harness.calibrate --out outputs/rebuilt_moe
```

重新测量会产生新的配置摘要。`--out` 只生成候选配置，不切换默认预测。验证脚本仍读取工程发布配置，可用于将冻结模型与新实测比较。重新发布前需独立核对原始数据、校准差异和精度。

### MoE 执行路径对照

`python -m harness.validate.moe_paths` 在 CPU 读取冻结的采集结果，核对配对清单摘要、签名与调优桶，重建[路径报告](../reports/moe_paths.md)。核对硬件校准可运行 `python -m harness.calibrate`。两者均不需要 vLLM。

重新采集需空闲 B200 和两个独立 Python 环境。当前环境用 vLLM 0.32.0、FlashInfer 0.7.0.post1、PyTorch 2.13.0+cu130。另一个环境用 vLLM 0.24.0、FlashInfer 0.6.12、PyTorch 2.11.0+cu130。沿用上面的 DeepSeek-V4 本地配置。工作目录 `outputs/probes/moe/paths` 应为空。脚本按 UUID 选择设备并记录 NVML，不修改时钟。

```bash
bash microbench/recipes/moe/paths.sh "$gpu" "$old_python"
```

采集脚本只写工作目录。需要更新发布数据时，`python -m microbench.recipes.moe.path_evidence` 会校验同卡对照、采样窗口和配对覆盖，再写入 `data/raw/b200/moe/paths.json.gz` 和 `configs/recipes/moe_tactics.json`。后者只从 13 个锚点提取符号。独立调优可能选出不同模板，发布前要重新运行路径报告和单元测试。旧栈签名只用于诊断，不参与硬件参数校准或默认分派。

### 低精度 MoE 非均衡专家与掩码对照

在 CPU 上运行 `python -m harness.validate.moe_imbalance` 重建[分精度报告](../reports/moe_imbalance.md)，运行 `python -m pytest -q tests/operator/test_moe_imbalance.py` 检查分布、方向、压缩误差和工作区隔离。两者读取 `data/raw/b200/moe/imbalance.json.gz`，不改动任何硬件校准。历史多路由分组由 `python -m harness.validate.moe_paths` 复算。

重新采集使用上述 vLLM 0.32.0 环境、DeepSeek-V4 本地配置和空闲 B200。先设置 GPU 索引 `gpu`，从空工作目录开始。probe 固定物理工作量，holdout 用于模型诊断，confirm 使用不同形状和 token 数进行独立确认。修改过模型后再次使用 confirm 只算回归。

```bash
set -e
dir=outputs/probes/moe/skew
mkdir -p "$dir"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
for phase in probe holdout confirm; do
    for dt in fp8 fp8_block nvfp4 mxfp4_mxfp8; do
        stem="$dir/$dt-$phase"
        sleep 2
        python -m microbench.common.clocks "$gpu" "$stem.clock" -- \
            python -m microbench.recipes.moe.imbalance "$dt" "$phase" "$stem"
    done
done
sleep 2
python -m microbench.common.clocks "$gpu" "$dir/sequence.clock" -- \
    python -m microbench.recipes.moe.route_sequence "$dir/sequence.jsonl"
```

若某组存在非 1965 MHz 窗口，设置对应的 `dt` 和 `phase`，将上面循环中的文件前缀设为 `stem="$dir/$dt-$phase-retry"` 后重跑该组命令。采集器只重测原组中时钟不合格的输入。归档保留被替换的原时钟计数。序列对照可另存为 `sequence-repeat.clock` 和 `sequence-repeat.jsonl`，仍不合格的格子从误差统计中排除。

可选的 Nsight Compute 对照单独采集。使用同一张卡的 CUDA 索引以及可读取性能计数器的环境。

```bash
for n in 1 5; do
    CUDA_VISIBLE_DEVICES="$gpu" ncu --clock-control none --cache-control none \
        --profile-from-start off --kernel-name 'regex:.*bmm_E2m1.*' --launch-count 1 \
        --metrics gpu__time_duration.sum,dram__bytes_read.sum,lts__t_sectors_op_read.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active \
        --csv --page raw --log-file "$dir/counter$n.csv" \
        python -m microbench.recipes.moe.route_counters "$n"
done
```

运行 `python -m microbench.recipes.moe.imbalance_archive` 校验并覆盖发布的实测文件，随后重建报告。确认集和固定工作量对照需要完整覆盖，计时窗口必须有采样且只含 1965 MHz。

### MoE 自动选核

直接运行 `python -m harness.validate.moe_auto` 即可用归档重建[自动选核报告](../reports/moe_auto.md)。CPU 验证包括轻量与详细接口一致性、按精度及分布检查签名命中率和耗时误差、NVFP4 Worker 回放与归档形状覆盖。建议先构建可选 C++ 扩展以加快 BF16 事件求解。

重新采集时使用本地 B200 的 vLLM 0.32.0、FlashInfer 0.7.0.post1 环境和已有 MX 模型配置。选择空闲 GPU，在新的输出目录中采集。命令仅读取频率。

```bash
gpu=0
dir=outputs/probes/moe/auto
mkdir -p "$dir"
collect_moe_dispatch() {
    local dtype="$1" split="$2" stem="$dir/$1-$2${3:-}"
    python -m microbench.common.clocks "$gpu" "$stem.clock" -- \
        python -m microbench.recipes.moe.automatic "$dtype" "$split" "$stem"
}
for dtype in bf16 fp8 fp8_block nvfp4 mxfp4_mxfp8; do
    collect_moe_dispatch "$dtype" check
done
for split in dev edge wide small extend cluster; do
    collect_moe_dispatch bf16 "$split"
done
for dtype in bf16 fp8_block; do
    collect_moe_dispatch "$dtype" epdev
done
for dtype in bf16 fp8 fp8_block; do
    collect_moe_dispatch "$dtype" epcheck
done
python -m microbench.recipes.moe.automatic_archive
python -m harness.validate.moe_auto
```

归档要求每条计时窗口有采样且只出现 1965 MHz。若某组混频，可用 `collect_moe_dispatch bf16 cluster -retry` 这样的命令仅重测该组的异常行，再重新归档。BF16 完整路由符号取自 dev、edge、wide、epdev 的记录，投影候选来自下文的软件导出。BF16 不超过 4 个 token 的验收样本单独由 small 采集。epcheck 中的 BF16 EP64 使用普通接口单列复查。

形状清单可在安装 DuckDB 的环境中通过以下命令更新。查询只取精度、维度、专家数、Top-K、TP、EP 和 token 数。

```bash
python -m microbench.recipes.moe.shape_inventory \
    ../ops_simu/data/moe/calibration/b200_sxm/vllm/0.24.0/moe_perf.parquet
```

### MoE 本地分片与合法模板

CPU 复核使用 `python -m harness.validate.moe_general`。它读取已发布的 `data/raw/b200/moe/general.json.gz`，检查形状与软件清单摘要、重算分派和延迟，并生成[通用分派报告](../reports/moe_general.md)。运行时使用 `configs/recipes/moe_sm100.json` 中的 573 个符号和 5,026 个合法配对记录。记录中的索引与顺序只对锁定的软件栈有效。硬件校准参数不随模板数量增加。vLLM 的后端查询、FlashInfer 的候选集合核对和 GPU 计时彼此独立。

下面的离线流程需要空闲 B200、同一 vLLM 环境和对应的 FlashInfer cubin 包。重新发布会覆盖工程中的软件清单和验收数据。请在新的采集目录运行。GPU 编号按机器调整。

```bash
gpu=0
dir=outputs/probes/moe/general_new
mkdir -p "$dir"
header="$HOME/.cache/flashinfer/cubins/1d145b82ac60add55ea213863523f12d63005651/batched_gemm-09795a1-31ee4e5/include/flashinferMetaInfo.h"
CUDA_VISIBLE_DEVICES="$gpu" python -m microbench.recipes.moe.software backend "$dir/oracle.gz"
CUDA_VISIBLE_DEVICES="$gpu" python -m microbench.recipes.moe.software export "$header" "$dir/config.gz"
python -m microbench.recipes.moe.software publish "$dir/config.gz"
CUDA_VISIBLE_DEVICES="$gpu" python -m microbench.recipes.moe.software sweep "$dir/valid.gz"
for dtype in bf16 fp8 fp8_block nvfp4 mxfp4_mxfp8; do
    case "$dtype" in
        bf16) splits="general fresh" ;;
        nvfp4) splits=fresh ;;
        *) splits=general ;;
    esac
    for split in $splits; do
        stem="$dir/$dtype-$split"
        python -m microbench.common.clocks "$gpu" "$stem.clock" -- \
            python -m microbench.recipes.moe.general "$dtype" "$split" "$stem"
    done
done
python -m microbench.recipes.moe.general_archive "$dir"
python -m harness.validate.moe_general
python -m harness.validate.moe_auto
```

五种精度各验收 120 条。BF16 和 NVFP4 使用 `fresh`，其余三种精度使用 `general`。BF16 的 `general` 只保留 20 条 Top-2 签名诊断，独立于 600 条验收样本。各组按同一 GPU 的计时窗口检查频率。采样为 1965 MHz 不能证明每条指令的瞬时频率。

## B200 Linear 独立采集

日常回放只需 `python -m harness.validate.gemm`。下面命令仅用于在相同软件栈重新采集。调度扫描没有计时字段，计时文件放在独立的验证目录。选择空闲 B200 的物理编号作为 `gpu`。采集脚本只读时钟。

```bash
gpu=0
run_dir=$(mktemp -d)
mkdir "$run_dir/held" "$run_dir/rot"
CUDA_VISIBLE_DEVICES="$gpu" python -m microbench.recipes.gemm.dispatch "$run_dir/dispatch.jsonl"
collect_linear() {
    local prefix=$1 dtype=$2
    shift 2
    python -m microbench.common.clocks "$gpu" "$prefix.clock" -- \
        python -m microbench.recipes.gemm.linear "$dtype" "$prefix.jsonl" "$@"
}
for dtype in bf16 fp8 fp8_block nvfp4; do
    collect_linear "$run_dir/$dtype" "$dtype"
    collect_linear "$run_dir/held/$dtype" "$dtype" --holdout
done
collect_linear "$run_dir/rot/nvfp4" nvfp4 --rotation
python -c 'import json; from microbench.recipes.gemm.linear import confirmation; print(json.dumps(confirmation()))' > "$run_dir/confirm.json"
collect_linear "$run_dir/rot/nvfp4-confirm" nvfp4 --rotation --shapes "$run_dir/confirm.json"
```

`python -m microbench.recipes.gemm.linear_archive "$run_dir"` 会更新仓库中的调度和验证证据。首批及留出组缺少稳定样本时会列出缺失形状。重测时通过 `--shapes` 传入由 `[M,N,K]` 组成的 JSON 数组，使用同一目录下以精度开头的新文件名前缀。归档按文件名排序后保留每个形状首条满足频率要求的测量。旋转实验另列频率不合格的形状。更新调度后应重新编译配置并重做验收。
