# Separate supervision for the final binary phase

## Frozen design and results

The training cohort combines 5,388 Brutus endpoints with 656,416 selected [GPU endpoints](million.md). The loader checks all 16 block hashes and fits normalization on the training partition. It reserves 278 validation, 453 original-range test and 124 heavier-intruder test encounters. All evaluation targets are Brutus solutions. Reuse of these test cases makes this an exploratory study.

The phase origin is the initial binary separation projected into the final binary plane. The positive direction follows the binary angular momentum. The target is the cosine and sine of the azimuth of the separation from the lower to the higher body ID. The phase is undefined if the projection vanishes. The loader checks for this singularity and verifies a round trip on every target. The network receives only initial conditions. For each candidate pair it emits a log duration and four three-vectors plus a separate two-component phase estimate. The model has 766,896 parameters including the phase head.

PyTorch 2.9.1+cu128 ran on an RTX 5070 Ti Laptop GPU with BF16 autocast and FP32 losses. We trained 60 epochs per run, batch size 8,192, with matched seeds 42, 73 and 104. We used fused AdamW, weight decay 0.01, gradient clipping at 2 and a four-epoch warmup with cosine decay. Classification uses cross-entropy. State loss sums 13 smooth L1 terms per encounter. Only the joint run optimizes the extra phase MSE. The untrained control head is ignored, including its logged loss. We reloaded all six checkpoints and reproduced their saved evaluation outputs.

[Final scores](phase_scores.csv) · [Learning curves](phase_history.csv) · [Figure code](plot_phase.py)

| Output on 453 test cases | Phase error (deg) | Position | Velocity | Strict passes by seed |
| --- | ---: | ---: | ---: | --- |
| Cartesian control | 40.44 | 1.906 | 0.4701 | 0, 1, 2 |
| Joint Cartesian state | 39.62 | 1.878 | 0.4709 | 0, 1, 0 |
| Joint with phase rotation | 35.95 | 2.051 | 0.4681 | 0, 0, 0 |

Errors are medians of per-seed medians. Only the phase diagnostic selects the true pair for all 453 rows. A constant training-mean direction yields 78.30 degrees. The rotated output preserves the predicted angular momentum, radius and speed but changes the apsidal orientation. All full-state metrics use the predicted pair. Better median phase accuracy did not improve strict performance. The original [ridge study](million_fit.csv) used the same data but a different architecture and loss.

## Reproduction

From the project root, make the four original ZIPs and 16 GPU blocks available. Use Python 3.12 with NumPy and ReportLab. Install the Windows CUDA wheel locally with pip targeting local/torchlib. Its SHA-256 is 3a01f0b64c10a82d444d9fd06b3e8c567b1158b76b2764b8f51bfd8f535064b0. The following commands use PowerShell.

```powershell
$env:PYTHONPATH = "$PWD/data/validation;$PWD/data/generation;$PWD/local/torchlib"
$env:CUDA_CACHE_DISABLE = "1"
python -B experiments/phase_data.py
python -B experiments/phase_train.py
python -B experiments/phase_replay.py
python -B experiments/phase_score.py
python -B experiments/plot_phase.py local/phase_v1/phase.pdf
```

Training skips existing complete checkpoints under local/phase_v1. The score and replay scripts print CSV. All labels used in training predate the independent audit.

## Independent integration

[Per-encounter comparison](brutus_spot.csv) · [Step refinements](brutus_refine.csv)

Use the [AMUSE checkout](https://github.com/amusecode/amuse/tree/0908fa872b8a1aaba90191d9df68e194d52fee34/src/amuse_brutus) and the build.py and driver.cpp files in brutus-broad-v1.zip. The build script exposes accepted steps for crossing detection. This run used Zig 0.14.1 C++ targeting x86_64-windows-gnu with MSYS2 UCRT64 dynamic MPFR 4.2.2 and GMP 6.3.0 libraries. The local executable SHA-256 was 23cd6541d1c4307d1246d5ba886c900dd06bdbc08bb7837fa711ab01e4e7530d. Place the executable at local/brutus_cpu/brutus.exe and its runtime DLLs alongside it. Run experiments/brutus_spot.py followed by experiments/brutus_refine.py with the same Python paths. The driver receives 17 significant digits from binary64 initial conditions. Higher precision controls integration error for those inputs.

After six archive replays, we selected 32 retained cases without replacement per block and per pericenter bin. Seed 2026121319, block and bin determine the sample. The first four in each stratum formed a 192-case pilot included in the final 1,536. Brutus ran at 96 and 144 bits with tolerances 1e-10 and 1e-14. The pair and all three absolute errors agreed at 1e-5 throughout, so no 192-bit fallback was needed. The comparison uses the 144-bit solution. The CSV records elapsed-time differences in initial periods. The absolute gate converts time back to code units and takes maximum Euclidean errors over the three bodies.

All 1,536 original GPU labels agreed at 1% of each model tolerance. At the tighter absolute gate, 251, 300 and 379 of 512 passed in the three bins, respectively. Equal stratum weights differ from the training distribution. The totals at step parameters 0.05, 0.025, 0.0125 and 0.00625 were 930, 1,494, 1,532 and 1,536. These refinements assess selected trajectories only and do not replace the full training set.
