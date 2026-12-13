# 嵌套初值候选 v1

[九维设计和边界](../../docs/direct-n.md) · [分层摘要](nested_v1.csv) · [生成器](../generation/nested_v1.py)

在仓库根目录使用 Python 3.12、NumPy 2.3.5 和 PyTorch 2.9.1 CPU 上的 SobolEngine。默认重新生成并校验摘要。加 --save 将三份初值写入 local/nested_v1 并重建 CSV，未执行积分。每份 NPZ 中 u 为九维参数，x 为入口 x12。训练集第 N 层使用 train 文件前 N 行，行号从零开始。x12 按 10⁻⁹ 取整后以小端 int64 行优先计算 SHA-256。CSV 中能量正负为入口单极外轨道能量。

~~~powershell
$env:PYTHONPATH = "$PWD/local/torchlib"
python -B data/generation/nested_v1.py
~~~

旧的 8,000 组 Volume-only v2 设计单独保留。两个版本不合并。

# Volume-only v2 freeze

Run python /path/to/data/generation/freeze_v2.py in the four-ZIP directory. Compare stdout with v2_expected.txt. Tested with Python 3.12.16 and NumPy 2.3.5 on Windows. Small platform differences in floating-point operations may affect the rounded state hash. Role and ID hashes use only index and seed. This freezes initial conditions by a deterministic recipe, with an explicit role for every index. No Brutus labels are implied.

Index i starts at zero. ID and family ID are 2026112904- followed by i padded to six digits. The q bin is i modulo 3. The ith character after "roles " denotes the first training view (Q, H or F), validation (V), or test (T). The nested training views include Q, QH and QHF respectively. ID hashes use ascending indices with one LF after each ID. Validation and test are listed in v2_heldout.csv. No replacement of missing endpoints. The final line hashes x12 values formatted as comma-separated decimals with nine places and LF per row.

We checked seed and rounded feature uniqueness against the four prior archives and replayed all 2,880 Broad in-domain inputs within absolute tolerance 2e-13. No other prior runs were available for this check. The next integration step must use the frozen lists and the [Brutus protocol](../../docs/brutus-volume-only-handoff.md).