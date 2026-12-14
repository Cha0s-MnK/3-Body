# CUDA 训练和独立的 FP64 交接预实验

2026-12-14，RTX 5070 Ti Laptop GPU，PyTorch 2.9.1+cu128。[逐种子结果](handoff_gpu.csv)使用同一批 57 条 MPFR 开发集标签，另有 7 条未决。盲测未使用。正式标签协议见 [handoff_v1](handoff.md)。

## 训练

train_handoff.py 默认自动选择 CUDA，三个独立初始化的同类网络以批量矩阵乘法和 CUDA Graph 运行，保持 500 次 AdamW 更新和余弦学习率。使用 FP32，矩阵乘法关闭 TF32。权重存回 CPU。无 CUDA 或自动模式下 CUDA 运行失败会尝试 CPU，timings.json 记录实际设备。环境变量 HANDOFF_DEVICE 可设为 cpu、cuda（强制且失败时报错）或 auto。硬件和计算顺序改变后，训练结果会有浮点差异，应对照同一后端的学习曲线。

424 条正式训练标签，直接网络三个种子的热启动拟合含数据准备，GPU 两次约 0.184 和 0.192 秒，原单线程 CPU 路径约 2.66 和 2.65 秒。GPU 还共用了数据预处理。首次 CUDA 拟合曾包含约 19 秒初始化，小数据独立启动未必获益。CSV 的 fit_group_seconds 是同一模型三个种子合计的时间，每行重复记录，不可累加。测试比较五次更新后的逐参数结果及 CPU 高精度参考轨迹。

## GPU 数据生成

对 nested_v1 训练序列前 16,384 个初值单独执行轨迹预实验，输出在 local/fp64_preview。双精度四阶 RK 整步和两半步做 Richardson 外推，步长按三对中最短的距离与相对运动时标选取，按接受步端检测出口并二分。采用和主程序相同的交接条件，包含束缚外飞、临界及三星通道。两档候选的成员和通道须一致，时间、逐星位置和速度差均不超过 10⁻⁵，两档守恒漂移各不超过 10⁻⁸，再用 Python 复核出口。单次窗口 100 P₀。FP64 初值转换和舍入误差可能在不同步长下相关，步内事件仍可能漏检。FP64 不写入任何 MPFR 检查点、标签或正式学习曲线。

| 预积分 | 轨迹数 | 步长系数 | 每档步数上限 | 两档积分耗时 | 筛查后新增 |
|---|---:|---|---|---:|---:|
| 初轮 | 16,384 | 0.025 / 0.0125 | 65,536 | 6.94 s | 12,807 |
| 仅复算未通过者 | 3,577 | 0.0125 / 0.00625 | 131,072 / 262,144 | 15.49 s | 319 |

计时含搬运，未计编译、后处理、训练和 MPFR。加密后共 13,126 条候选，含束缚外飞 1,428 条、至少 10 P₀ 的 1,440 条。两组可重叠。与 L0 四档 224 条出口重合 207 条，与 1,024 前缀早期 MPFR 快照 819 条重合 807 条，重合部分均通过时间与位置速度误差检查。两次对照也有重叠，不能相加。未重合的轨迹没有从这项检查得到精度保证，困难样本可能被筛掉。

## 学习曲线

CSV 中 mpfr 是独立的正式早期标签，provisional 是初轮 FP64 候选，refined 补入了加密候选。以下是解析残差模型，时间列取各种子相对误差中位数再平均。分类需成员与通道同时正确。

| 标签 | 训练数 | 时间误差 | 束缚分类正确 / 8 | 长时分类正确 / 11 |
|---|---:|---:|---:|---:|
| MPFR 1,024 前缀 | 819 | 7.77% | 5、5、5 | 9、8、7 |
| FP64 初轮 1,024 前缀 | 807 | 7.55% | 6、4、6 | 9、8、9 |
| FP64 初轮 16,384 前缀 | 12,807 | 3.33% | 4、4、4 | 7、7、7 |
| FP64 补算后 16,384 前缀 | 13,126 | 3.47% | 4、4、4 | 7、7、7 |

所有模型均为 0/57 严格通过。时间误差整体下降，困难通道的改善不稳定，增加标签也有退步。不能由此推断实际直接 N 体净加速，模型仍不回写。

## 复现

在项目根目录使用现有 Windows 运行环境。需要 local/torchlib 中的 CUDA PyTorch 和 NVRTC、NVIDIA 驱动、nested_v1 初值和冻结的四档 100 P₀ 参考集。prepare 和训练分开启动以隔离驱动上下文。gpu_report.py 汇总本机已有运行，包括单独重训的 early_gpu/256、512 和 early_handoff/1024。

~~~powershell
$env:PYTHONPATH="local/torchlib"
python -B src/physics/l0/test_gpu.py
python -B src/physics/l0/preview.py
python -B src/physics/l0/preview_train.py prepare
python -B src/physics/l0/preview_train.py
python -B src/physics/l0/preview_refine.py
python -B src/physics/l0/preview_train.py refined
python -B src/physics/l0/gpu_report.py
~~~
