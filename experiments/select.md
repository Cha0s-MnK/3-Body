# Reliability, throughput and differentiable conservation

The best-ranked 600 of 300,000 new encounters yielded **597 phase-free passes** against Brutus. This is 99.5% at 0.2% coverage. Of these 600, 599 retained the original binary. Among a separate 320 highly ranked predicted exchanges, all 320 were exchanges and **310 passed** (96.88%). The filters identify small, atypical subsets. The million-row neural run took 4.23 seconds and the full GPU run took 35.45 seconds. Neither of the original two hybrid policies beat the full solver on that workload.

![Coverage and numerical reference scores](select.svg)

## What was tested

We retained the [previous free-phase criterion](manifold.md). The orbit must admit one common phase satisfying the individual position and velocity thresholds, with correct membership, flight time, binding and escape. The neural methods do not predict the true physical phase. Only the full numerical control has an additional strict score. A phase-free pass cannot justify restarting a trajectory at an arbitrary physical time.

[Generate](select_reference.py) one million fresh rows with the previous three-band sampler using entropy [2026121393, 0]. Indices below are zero-based with exclusive upper bounds. We used four nonoverlapping pools.

| Rows | Role |
| --- | --- |
| 0–299 | Unfiltered Brutus experiment with 100 draws per pericenter band |
| 300–100299 | First confidence screen, independent of the population experiment |
| 100300–699999 | Training the secondary reliability estimator from GPU labels only |
| 700000–999999 | Held-out secondary ranking and runtime comparisons |

The full prediction and GPU control ran before fitting the secondary estimator. Its features are restricted to entry information, neural outputs and their physical residuals. The network providing the actual state is the earlier separate escape model with seed 42. Each Brutus sample passed the original archive overlap check. [Reference settings](blind.md) are unchanged. We require two agreeing exits using 96 and 144 bits or 144 and 192 bits, with the same membership and maximum absolute errors ≤ 1e−5. The audit covers **1,540 unique rows**. The initial 320-row random audit of the top 600 is nested in the census and counted once.

## Selective prediction

The [first screen](select_gate.py) uses a ridge logistic fit on 278 old validation cases, including disagreement among three seeds. Predicted long encounters or inconsistent pair choices force numerical integration. At a model score of 0.99 there were zero qualifying validation cases and three qualifying rows in the first 100,000-row screen. As specified in code, we audited the best 320 when the cut yielded too few cases. Of 319 confirmed exits, 301 passed (94.36%). Model scores must not be interpreted as calibrated probabilities. Replaying the original five inference blocks reproduced all scores. Rebatching just the selected rows moved one score by about 0.000106. The audit retains the original scores and IDs.

The [second screen](select_rank.py) trains three small reliability networks on 599,700 rows. Each learns whether the seed-42 prediction passes against the η = 0.05, 16,384-step GPU control. Missing GPU exits are labeled failures. This estimates joint solver availability and agreement. It can favor numerically easy cases. [Coverage results](select_risk.csv) use all selected rows as denominators and charge missing exits as failures. At 1%, 10% and 50% coverage, GPU-reference pass rates were 99.2%, 95.24% and 67.31%. These rates are computational proxies.

For the independent [Brutus checks](select_rank_audit.py), the top 600 were defined by ranking without tuning the state network. The initial random 320 yielded 317 passes. The remaining 280 all passed. Of the 600, 599 were in the widest pericenter band and one in the middle band. Three retained cases failed. The separate exchange check selected the highest-ranked predicted exchanges outside the top 600 after inspecting the group imbalance. It tested 320 cases out of 113,472 predicted exchanges in the ranking pool. Its 310 successes cannot be extrapolated to all exchanges. Recomputing the top 600 during the timing run gave the same ordered IDs.

[Group statistics](select_groups.csv) · [Initial selector and population](select_audit.csv) · [Random 320](select_rank_audit.csv) · [All 600](select_census_audit.csv) · [Disjoint exchanges](select_exchange_audit.csv)

The 95% Wilson intervals as descriptive binomial guides are 98.54–99.83% for the census and 94.34–98.29% for selected exchanges. The census fraction itself is known exactly. Ranking, stratification and adaptive follow-ups limit the interpretation of these intervals for future draws. The experiment does not certify a 99% lower bound.

## Throughput and actual dispatch

[GPU batch code](select_scale.py) · [Raw timings](select_scale.csv) · [Secondary dispatch](select_dispatch.py) · [Dispatch timings](select_dispatch.csv)

All runs used a single RTX 5070 Ti Laptop GPU. The optional per-trajectory budget on the existing FP64 CUDA kernel prevents a nearly exhausted case from limiting every other trajectory in the launch. We compared the first 1,000 rows against the previous full solver and checked identical step counts and exit masks, plus Jacobi agreement at relative tolerance 1e−9 and absolute tolerance 1e−10. The maximum horizon is 100 periods. Host arrays are timed through output assembly with synchronization, including online features, routing and integration. Timings exclude training, imports, initialization, calibration, scoring and disk writes. Initialization and parity checks together took about 10.17 s in the primary timing process. We used blocks of at most 50,000. The 10,000 and 100,000 sizes use medians of three and two runs. One pass per method was timed at one million, in the table order. Treat small differences as provisional.

| Policy | 10k seconds | 100k seconds | 1M seconds | 1M RK4 requests | 1M outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate network | 0.037 | 0.438 | 4.23 | 0 | 1,000,000 |
| GPU RK4, η = 0.05 | 0.678 | 3.48 | 35.45 | 1,000,000 | 823,849 |
| First screen, threshold 0.9 | 0.775 | 4.78 | 52.03 | 960,068 | 824,218 |
| First screen, threshold 0.5 | 0.691 | 4.17 | 47.50 | 574,597 | 838,164 |

The network returned about 236,281 rows/s versus 28,211 for RK4. Outputs count returned states regardless of correctness. On the unfiltered 300 Brutus draws, 249 had confirmed exits (85 exchanges). The other 51 remain in the workload and lack scores. Among the 249, the timed neural model passed 128, full integration passed 239 (236 strictly), and the 0.9 and 0.5 hybrids passed 236 and 212 respectively. The numerical solver missed four confirmed exits. The marginal cost of three-network uncertainty estimation plus hard-case integration outweighed the saved steps.

The secondary policy reran the entire 300,000-row ranking pool. Full RK4 took 11.52 s. Accepting the top 0.2%, 10% and 50% neurally took 14.35, 13.65 and 11.08 s including ranking. At 0.2% the saved 505,000 steps represent only about 0.05% of the full workload. The 50% route saved approximately 3.8% wall time in one trial but took neural predictions from a much less reliable set. The evidence favors full RK4 for this accuracy-sensitive batch. Different hardware or solver implementations could change the balance.

## Training through the conservation equations

[Training](select_train.py) · [Loss history](select_train.csv) · [Scoring](select_score.py) · [Detailed metrics](select_scores.csv) · [Paired intervals](select_paired.csv)

Both continuations start from the [reduced model](manifold.md) and use the same 220,199 exchange training rows, 20 epochs, three seeds, batch order and reflections. The exchange gate, long and retained experts stay frozen. The control keeps the raw parameter objective. The new arm combines equal parts raw and decoded regression loss plus classification. The PyTorch FP64 layer computes the constrained plane, transverse velocity, full Newtonian potential at the zero-azimuth representative and positive radial energy root. Gradients pass through the selected continuous branch, including the selected scale. The integer retry decision and class selection remain discrete. We verified the output velocity against the NumPy implementation on 256 examples and checked gradients by finite differences on three. The decoded arm achieved maximum absolute representative energy and angular momentum errors below 8e−14 and 2e−14 on the scored sets. The energy equality applies at the chosen representative, not throughout the phase-free orbit.

| Three-seed mean | Unfiltered 249 | Exchanges (85) |
| --- | ---: | ---: |
| Separate network | 48.19% | 34.12% |
| Prior reduced model | 44.44% | 29.80% |
| Matched continuation | 44.44% | 29.80% |
| Differentiable decoder | 45.38% | 32.55% |

The new loss gained 0.94 percentage points overall (paired 95% interval −0.54 to 2.54) and 2.75 points in exchanges (−1.57 to 7.45). The estimates average differences across seeds per encounter before 10,000 bootstrap resamples. They include incorrect routing. On the earlier 708 the overall gain was 0.52 points. These changes are inconclusive. Large energy outliers remain in the unconstrained network. No selected-set accuracy is a guarantee of physical consistency.

## Reproduction

Use the previous models and [Brutus toolchain](phase_v1.md). Keep the machine idle during timing. The population and first selected reference runs may overlap training once their respective input files exist. The commands below are a serial reproduction from the project root.

```powershell
$env:PYTHONPATH = "$PWD/data/validation;$PWD/data/generation;$PWD/local/torchlib"
$env:CUDA_CACHE_DISABLE = "1"
python -B experiments/select_reference.py population
python -B experiments/select_gate.py
python -B experiments/select_reference.py trusted
python -B experiments/select_train.py
python -B experiments/select_scale.py
python -B experiments/select_score.py
python -B experiments/select_rank.py
python -B experiments/select_rank_audit.py
python -B experiments/select_dispatch.py
python -B experiments/select_rank_audit.py --census
python -B experiments/select_rank_audit.py --exchange
python -B experiments/select_report.py
```

The [report script](select_report.py) produces the tables and plot from local/select. Large arrays, compiled dependencies and checkpoints remain local.
