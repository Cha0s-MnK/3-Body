# One million new binary–single encounters

[Generation audit](million_audit.csv) · [Resolution check](million_check.csv) · [Learning curve](million_fit.csv) · [Substitutions](million_limits.csv)

[Breen et al. (2020)](https://academic.oup.com/mnras/article/494/2/2465/5823775) sampled multiple times per trajectory in the planar problem. [Farhani Asl et al. (2026)](https://arxiv.org/abs/2607.16763) classified outcomes of 5.8 million scattering simulations. We predict a single escape event per accepted initial condition, including all three velocities. Classification accuracy alone cannot establish that a prediction is suitable for continuing a simulation.

## Campaign

Seed 2026121307 and block index 0 through 15 initialize independent NumPy streams. Within each block of 65,536, the row number identifies the input. The vectorized sampler draws log-uniform mass ratios over 0.1–1, uniform eccentricity over 0–0.8, uniform mean anomaly, and uniform asymptotic speed over 0.1–0.7. Pericenter cycles through the same three log-uniform bins as the pilot. After aligning the binary radius with x and fixing the incoming azimuth, we draw a uniform cosine and two uniform transverse angles. This preserves the three-dimensional orientation distribution. Every new x12 vector is distinct at nine decimal places from the other new inputs, the original 10,000, the frozen 8,000 and the 32,768 pilot inputs.

The RTX 5070 Ti Laptop GPU stepped the FP64 equations. The CPU refined candidate crossings. The coarse and fine runs used step parameters 0.10 and 0.05 and limits 4,096 and 8,192. Retention requires the same escaper, agreement to 0.01 times each strict tolerance and absolute energy drift below 1e-5 in both solutions. The 656,416 selected endpoints include 188,749 close, 208,159 intermediate and 259,508 distant encounters. This training pool favors larger pericenters. All input rows and both outputs remain in the local NPZ files, including rejected cases. No new Brutus labels were generated.

Of 16,384 inputs checked at half the fine step parameter, 10,242 passed the original filter. All retained rows agreed at the 0.01 threshold. Among accepted historical validation and test cases, the filter retained 234/278 and 470/577 respectively. All retained rows agreed with Brutus at the same threshold. This conditional check cannot establish accuracy on unresolved encounters.

## Fixed-feature scaling

Each orbit-frame ridge model uses 1,536 random features per fit and training-only normalization. GPU matrix products use FP32 with host FP64 accumulation and CPU solves. Blocks are nested prefixes. The 5,388 historical training examples remain fixed. The pilot is excluded. The same 453 accepted original-domain test cases are reused throughout, so these comparisons are exploratory.

| Training endpoints | Median position | Median velocity | Correct pair | Loose passes | Strict passes by seed |
|---:|---:|---:|---:|---:|---|
| 5,388 | 8.298 | 0.6161 | 336 | 43 | 0 / 0 / 0 |
| 46,231 | 5.755 | 0.5525 | 350 | 80 | 0 / 1 / 0 |
| 169,504 | 5.638 | 0.5496 | 347 | 87 | 0 / 0 / 0 |
| 661,804 | 5.574 | 0.5470 | 347 | 90 | 0 / 0 / 0 |

Values are medians over seeds 42, 73 and 104 unless listed separately. Each fit reports the median across encounters of the maximum stellar error in initial semimajor axis and speed units. The [scoring code](orbit_frame.py) requires the correct pair and a physically valid exit. Loose time, position and velocity limits are 2, 5 and 0.5, compared with 1, 1 and 0.1 for strict scoring. No validation or heavy-intruder case passed strictly. The largest fits passed 34–44 original-domain cases given the true inner state, 0–2 given the true outer state and 249–257 given both. These diagnostic substitutions retain predicted time and pair. The results constrain this representation and penalty. They do not establish a universal data ceiling.

## Reproduction

Run from the repository root with the four archived ZIPs, the saved pilot (see [pilot instructions](band_balance.md)), Windows, Python 3.12, NumPy, an NVIDIA driver supporting sm_80 PTX, and ReportLab for plotting. Raw blocks and trained weights stay local. The audit records SHA-256 for this run. GPU rounding can affect threshold cases.

```powershell
$env:PYTHONPATH = "$PWD/data/validation;$PWD/data/generation"
$env:OPENBLAS_NUM_THREADS = "4"
python -B experiments/million_v1.py
python -B experiments/million_audit.py
python -B experiments/million_check.py
python -B experiments/million_fit.py
python -B experiments/million_limits.py
python -B experiments/plot_million.py local/scale.pdf
```

The ridge archives store classifier and three regression weight pairs in order, feature means and scales, regression centers and held-out predictions. The figure reads the committed results. Keep the raw files separate from the frozen Brutus campaign.
