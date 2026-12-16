# ArchSim

ArchSim 在 CPU 上预测一次 GEMM、Attention 或单个 rank 的 MoE 调用。B200 使用预先校准的参数。B300、DV100P 和 DV105 通过目标硬件规格重新计算资源供给与任务分配。输入应描述实际调用边界和精度。

校准和 GPU 探针均在本仓库内运行，无需把三个原算子工程放在相邻目录。用 `python -m harness.calibrate --out outputs/b200` 可从留存的测量和组件数据生成独立配置。只做预测时无需校准或 GPU。详见[校准与复现](docs/calibration.md)。

## 运行示例

在工程根目录执行，Python 需要 3.10 或更新版本。日常预测仅需要 NumPy、运行包和所选配置。安装包内含设备规格和共享服务，算子配置保留在工程的 `profiles` 目录。工程外调用时传入配置文件的绝对路径，并保留完整的配置目录。新生成的目录自带 `services.json`，原发布配置使用安装包里的共享服务。

```bash
python -m pip install -e '.[test]'
P=profiles/sm100/b200
archsim predict --problem configs/workloads/production_gemm.json --profile "$P/common/production.json" --solver exact_fast
archsim predict --problem configs/workloads/attention_mla_module_decode.json --profile "$P/attention/production.json"
archsim predict --problem configs/workloads/moe_nvfp4.json --profile "$P/moe/nvfp4.json"
archsim predict-target --problem configs/workloads/fp8_block.json --source-profile "$P/gemm/fp8_block.json" --target b300_148 --scenario
```

首例为 BF16、M=1792、N=2560、K=5120，提供了实测 NVJet kernel 名。B200 的 `latency_us` 约为 32.84，`parameter_count` 为 10。先检查 `status`，只有 `estimated` 才有可用预测。`missing_evidence` 表示缺少分派或校准依据，`unsupported` 表示超出执行范围，`invalid` 表示输入或配置不合法。

| 调用 | 输入示例，位于 configs/workloads | 配置，位于 profiles/sm100/b200 |
|---|---|---|
| 固定 BF16 模板 | gemm.json、attention.json、moe.json | common/fixed.json |
| BF16 库、稀疏 DSA、专家 | production_gemm.json、production_dsa.json、production_moe.json | common/production.json |
| 低精度 Linear | fp8.json、fp8_block.json、nvfp4.json | gemm/同名文件 |
| 分页 Dense 与 MLA | attention_dense_bf16_core.json、attention_mla_module_decode.json | attention/production.json |
| DeepSeek V4、V4.1、GDN、KDA | family_v4.json、family_v41.json、family_gdn_chunk.json、family_kda_chunk.json | attention/layer.json |
| 低精度 MoE | moe_fp8.json、moe_fp8_block.json、moe_nvfp4.json、moe_mxfp4_mxfp8.json | moe/去掉 moe_ 前缀的同名文件 |

## 读懂模型和结果

先读[执行架构](docs/architecture.md)，再按需查看 [GEMM](docs/gemm.md)、[Attention](docs/attention.md)、[MoE](docs/moe.md)、[校准与复现](docs/calibration.md)和[跨芯片迁移](docs/transfer.md)。

- [本地 B200 实测对照](reports/accuracy.md)按边界、精度和执行分支分别计算 P50 与 P90。
- [参数报告](reports/parameters.md)区分全局存储量、单次调用和敏感性，附有单次 MoE 内部的重叠观测。
- [跨芯片对照](reports/transfer.md)使用独立归档，保留两种 B300 情景及其误差。DV 暂无实测。

## 检查工程

```bash
python -m harness.release
python -m harness.calibrate
python -m pytest -q
python -m harness.validate --workers 4
python -m harness.benchmark --repeat 1
```

`harness.validate` 会在 `outputs/audit` 生成逐例报告。基准测试打印 CPU 求解时间，单位为毫秒。可选 C++ 加速需要支持协程的 C++20 编译器和 pybind11。本机默认 GCC 10 无法直接编译，已用 GCC 11 验证。未安装扩展时 `exact_fast` 自动使用 Python。

```bash
python -m pip install pybind11
CXX=g++-11 ARCHSIM_BUILD_NATIVE=1 python setup.py build_ext --inplace
python -m pytest -q
ARCHSIM_DISABLE_NATIVE=1 python -m pytest -q
```
