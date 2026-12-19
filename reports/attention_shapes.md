# Attention 跨设备形状回放

输入来自 ops_simu 的 Attention、MLA、MSA、GDN、KDA，以及 AIConfigurator 的稀疏注意力表。分母是 B200 归档行数。使用本地头数和真实边界调用公开接口，目标设备重算供给和容量。表中显示可返回耗时的行数。覆盖率不代表精度。

| 输入 | 总行数 | b200 | b300_148 | b300_160 | dv100p | dv105 |
|---|---:|---:|---:|---:|---:|---:|
| context_attention | 49980 | 49980 | 49980 | 49980 | 49980 | 49980 |
| generation_attention | 61810 | 61810 | 61810 | 61810 | 61810 | 61810 |
| mla_context_module | 8784 | 8784 | 8784 | 8784 | 8784 | 8784 |
| mla_generation_module | 8832 | 8832 | 8832 | 8832 | 8832 | 8832 |
| msa_context_module | 11712 | 11712 | 11712 | 11712 | 11712 | 11580 |
| msa_generation_module | 8832 | 8832 | 8832 | 8832 | 8823 | 8793 |
| gdn | 1670 | 830 | 830 | 830 | 830 | 830 |
| kda | 1203 | 580 | 580 | 580 | 580 | 580 |
| dsa_context_module | 14640 | 14640 | 14640 | 14640 | 14640 | 14640 |
| dsa_generation_module | 10999 | 10999 | 10999 | 10999 | 10999 | 10999 |
| dsv4_csa_context_module | 5840 | 0 | 0 | 0 | 0 | 0 |
| dsv4_csa_generation_module | 1544 | 240 | 240 | 240 | 240 | 240 |
| dsv4_hca_attn_module | 1959 | 0 | 0 | 0 | 0 | 0 |
| dsv4_hca_context_module | 5840 | 0 | 0 | 0 | 0 | 0 |
| dsv4_hca_generation_module | 1544 | 0 | 0 | 0 | 0 | 0 |
| dsv4_paged_mqa_logits_module | 1959 | 0 | 0 | 0 | 0 | 0 |

## 归档对照

仅比较可配对的 MLA、DSA 和 MSA 模块。旧版接口、并行、缓存和图捕获协议可能不同。B300 同时列两种 SM 假设，DV 无实测。每列为数量及绝对百分比误差 P50 / P90。

| 模块 | B200 | B300 148 | B300 160 |
|---|---:|---:|---:|
| mla_context_module | 8784 · 20.03% / 41.21% | 8784 · 50.21% / 64.44% | 8784 · 49.29% / 64.56% |
| mla_generation_module | 8832 · 18.93% / 58.69% | 8832 · 35.13% / 52.39% | 8832 · 32.61% / 51.52% |
| msa_context_module | 11712 · 22.75% / 61.87% | 11712 · 21.74% / 65.76% | 11712 · 21.06% / 66.32% |
| msa_generation_module | 8832 · 13.18% / 97.10% | 8832 · 13.91% / 110.53% | 8832 · 14.31% / 112.27% |
| dsa_context_module | 14640 · 79.84% / 95.35% | 14640 · 79.65% / 95.37% | 14640 · 79.53% / 95.22% |
| dsa_generation_module | 10999 · 56.90% / 68.09% | 10815 · 55.94% / 67.22% | 10815 · 54.04% / 66.77% |

## 未覆盖行

boundary 包含独立辅助内核、没有整层模型的 V4 上下文和超出 V4 模板的形状。GDN 与 KDA 只映射对应的状态计算，不把独立卷积计入模块。
- gdn · b200, b300_148, b300_160, dv100p, dv105 · 840 · boundary
- kda · b200, b300_148, b300_160, dv100p, dv105 · 623 · boundary
- dsv4_csa_context_module · b200, b300_148, b300_160, dv100p, dv105 · 5840 · boundary
- dsv4_csa_generation_module · b200, b300_148, b300_160, dv100p, dv105 · 1304 · boundary
- dsv4_hca_attn_module · b200, b300_148, b300_160, dv100p, dv105 · 1959 · boundary
- dsv4_hca_context_module · b200, b300_148, b300_160, dv100p, dv105 · 5840 · boundary
- dsv4_hca_generation_module · b200, b300_148, b300_160, dv100p, dv105 · 1304 · boundary
- dsv4_hca_generation_module · b200, b300_148, b300_160, dv100p, dv105 · 240 · default vLLM 0.32 FULL replay has no verified HCA cache publication
- dsv4_paged_mqa_logits_module · b200, b300_148, b300_160, dv100p, dv105 · 1959 · boundary
- msa_generation_module · dv100p · 9 · allocation exceeds capacity
- msa_context_module · dv105 · 132 · allocation exceeds capacity
- msa_generation_module · dv105 · 39 · allocation exceeds capacity
