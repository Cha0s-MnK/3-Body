# 实验索引

先读[直接 N 体研究计划](../docs/direct-n.md)和[历史经验](../docs/lessons.md)。以下均为孤立三体实验。

[长时与精度审计](l0_tail.md) · [L0 多精度运行与复核](l0.md) · [256 行状态快照](l0_snapshot.csv) · [独立复算](l0_independent.csv)

[嵌套采样计划](../docs/direct-n.md) · [末态判据](../docs/endpoints.md) · [历史长时审计](../docs/long-exit.md) · [原始出口与成本](duration_cost.csv) · [按真实持续时间的 ML 表现](duration_moe.csv)

| 问题 | 证据与入口 |
| --- | --- |
| 参考解与数据覆盖 | [Stage A](../docs/stage-a-validation-report.md)、[Broad v1](../docs/broad-validation-report.md)、[百万样本](million.md)、[加密标签](refined.md) |
| 完整末态能否直接预测 | [早期网络](train_mlp.md)、[相位监督](phase_v1.md)、[轨道推进](advance.md)、[带相位专家](moe_scores.csv) |
| 何时可以提前切换 | [开普勒尾段](kepler_tail.md)、[在线计时](online_gate.md)、[跨批次复核](replication.md)、[分段积分](stage_gpu.py) |
| 数值解是否可复核 | [按参考几何分组的结果](direct_audit.csv)、[全样本成本](direct_cost.csv)、[独立 300 例精度记录](direct_brutus.csv)、[旧筛选样本的精度记录](reference_audit.csv) |

## 复核保存的状态

在项目根目录使用 Python 3.12 和 NumPy 2.3.5。原始数组未上传。下列命令只读取本地缓存并生成评分表，无需重新训练或调用 GPU。

~~~powershell
$env:PYTHONPATH = "$PWD/data/validation;$PWD/data/generation"
python -B experiments/direct_audit.py --cost
python -B experiments/moe_score.py
~~~

首条命令打印 direct_audit.csv 的内容并更新 direct_cost.csv。第二条打印 moe_scores.csv 的内容并更新本地逐例记录。训练带相位专家依次使用 resonance_scan.py、moe_train.py 和 moe_replay.py，依赖 [advance](advance.md) 的缓存和 CUDA。blind_strict.csv 保留旧盲测中有物理相位的行，数值控制在三个种子下重复出现，只计一次。

- **Brutus900** 使用 local/blind 下的 input、reference、medium、cascade、fine 数组。数值输出先跳过 278 条验证行。见 [采样与参考](blind_reference.py)和[重算规则](blind_route.py)。中等精度 η=0.05，上限 32,768 步。缺失出口、历时至少 10 个初始周期或绝对能量漂移超过 1e−5 时，从入口以 η=0.00625、262,144 步上限重算。
- **fine60000** 使用 local/law 下的 x.npy 和 out_*.npz。用精细 GPU 输出作对照，中等精度上限为 16,384 步。[生成初值](direct_reference.py)和[数值控制](rk_exit.py)沿用旧缓存路径。learned 与 random 仅复核旧策略保存的数值输出。**Brutus300** 是同批前 300 条中经独立精度核验的子集，不能与 6 万条相加。
- **评分**沿用 [passes](refined_limits.py)。要求配对、束缚和外逃条件正确，时间差不超过 P₀，三颗星各自位置差不超过 a₀，速度差不超过 0.1 个代码速度单位。缺失预测计失败。small 和 wide 按参考出口远心距是否超过 4 a₀ 划分，exchange 和 retained 是另一种划分。两种分组不相加。未确认的输入留在成本和覆盖分母中。
