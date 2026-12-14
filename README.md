# 3-Body · 直接 N 体模拟中的三体近遇

目标是用 ML 从双星–单星入射初态直接预测本次强相遇结束时的完整交接状态和持续时间 Δt，优先替代直接 N 体模拟中最耗时的近遇积分。默认保留内外轨道相位。当前仓库只有孤立近遇实验，尚未接入宿主。

[研究计划与验收标准](docs/direct-n.md) · [废弃路线的经验](docs/lessons.md) · [实验与复现入口](experiments/README.md)

## 数据规模与下一项实验

[六批数据盘点](data/validation/inventory.md) · [汇总 CSV](data/validation/inventory.csv) · [复核脚本](data/validation/inventory.py)

共 **2,152,244 组不同初值**。按各批选定的运行统计，1,731,583 组有出口，420,661 组未返回或缺少确认。历史加密版训练集有 661,802 条。跨批次共有 15,120 个 Brutus 确认出口。这些数字相互重叠，不能相加。

[按持续时间审计](experiments/duration_moe.csv)发现，旧带相位专家在 453 个同域测试例中，全部严格通过都来自短于 10 P₀ 的组。其余 69 例在三个种子下均为零通过。第一批百万数据里，达到 30 P₀ 才找到出口的 65,151 例中仅 7,351 例进入加密训练集。

**新主实验按初始参数逐层加密。** [九维候选序列](data/manifests/nested_v1.csv)从 256 组累积至 65,536 组，另设固定验证和测试。每个初值都进入精确积分队列，追踪到首次满足动力学交接条件。长寿命比例由动力学产生。[旧配额](docs/long-exit.md)只作偏差审计。

**当前使用 [handoff_v1](experiments/handoff.md)**。外星向外运动且扰动足够小时，允许把负能量外飞也交回传统积分。训练目标为第一次交接的 Δt 和完整三体状态。L0 已重算并训练离线基线，尚无通过严格接管验证的模型。[旧分离实验](experiments/l0.md)仅供对照，原始记录保留。

[CUDA 训练和 GPU 交接预实验](experiments/handoff_gpu.md)覆盖前 16,384 个训练初值，FP64 候选独立存放。正式标签继续由多精度积分确认。

## 900 例孤立近遇回归基线

按保存的状态重新评分。900 个独立初值中，708 个有 Brutus 确认的出口，含 253 次交换。以下三种方法都积分内轨道相位。步数包括全部 900 个初值及重算。

| 方法 | 通过 / 708 | 较宽组通过 / 128 | 全部 RK4 步数 |
| --- | ---: | ---: | ---: |
| 中等精度 | 679 | 123 | 3,112,641 |
| 中等精度，触发时从入口精细重算 | 708 | 128 | 23,694,009 |
| 全程精细 | 708 | 128 | 25,685,982 |

[逐组结果](experiments/direct_audit.csv)和[计算成本](experiments/direct_cost.csv)来自同一批输入。较宽组按参考出口的内轨道远心距大于 4 a₀ 划分，仅用于诊断。192 个未确认样本的精度未知。分级重算少用 7.8% 的步数，实际宿主耗时仍待测。

这里的通过条件是旧版孤立散射阈值。各方法在各自的出口时刻评分，允许时间差达一个初始周期。即使全部通过，也没有证明能在同一物理时刻安全回写。该表仅作数值对照。ML 预测出口后仍需检验事件时间、外场中断和逐粒子续积分误差。

## 数据与历史基线

[数据审计](data/validation/README.md)覆盖早期 10,000 个输入和 8,052 个已确认出口。[百万样本](experiments/million.md)和[加密积分](experiments/refined.md)提供数值训练标签。原始压缩包、模型权重和工作缓存保留在本地。早期报告中的计时未重跑，以下资料只用于复核历史结果。


## Historical isolated benchmark (legacy 2+1 only)

Start with an inward-moving single star at 5 a₀ from the initial binary's center of mass. Use Newtonian point masses with G = Mtot = a₀ = 1. The proposed encoding uses 12 inputs (three masses, three independent position components and six velocity components in an encounter frame) and 13 continuous targets (elapsed time, six relative position and six relative velocity components). Preserve the initial frame and body IDs through exchanges.

Check all three candidate pairs. Stop at the first outward crossing of 20 a₀ relative to the surviving binary, with negative inner and positive outer specific orbital energy. Brutus supplies the reference labels. Keep unresolved encounters at 100 P₀ and precision disagreements in the coverage denominator. Neither supplies a regression target.

## Evidence through Broad v1

| Campaign | Entries | Independent | Related neighbors | Accepted endpoints |
| --- | ---: | ---: | ---: | ---: |
| Before Stage A | 5,200 | 4,900 | 300 | 4,204 |
| [Stage A](docs/stage-a-validation-report.md) | 1,200 | 1,000 | 200 | 977 |
| [Broad v1](docs/broad-validation-report.md) | 3,600 | 3,600 | 0 | 2,871 |
| Total | 10,000 | 9,500 | 500 | 8,052 |

The first row follows by subtraction from the pre-Broad totals. The earlier 2,000-entry pilot is not counted as a separate campaign. Broad v1 held out 720 independent test entries. Of these, 453 in-domain and 124 heavier-intruder cases have accepted labels (577/720, 80.1%). Keep the other 143 in the coverage report.

| Full output | Reported time per case | Strict passes on scorable cases |
| --- | ---: | ---: |
| ML | ≈2.6 µs | 0/577 |
| AR-chain+ | ≈179 µs | 546/577 (94.6%) |

A strict pass requires the correct surviving pair and simultaneous errors within one initial binary period, one initial semimajor axis and 0.1 v₀ for time, position and velocity, respectively. The timing ratio does not establish a speedup at matched accuracy. These model results come from three-body-model-progress-zh.pdf. Confirm error norms, timing protocol and model revision before reproducing the benchmark.

Adding 1,597 in-domain labels brought the training set to 5,388 endpoints. On the same 453 in-domain test cases, median position error fell from 7.25 to 6.48 a₀ and loose passes increased from 74 to 84. Equal-size replacement with heavier intruders, direction-only training and local differences showed no consistent advantage. In Stage A, even with the correct pair, the typical direction error was about 26° versus a typical allowance of about 3.5°.
