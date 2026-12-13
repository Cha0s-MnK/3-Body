# Can a scattering surrogate reproduce a population?

On 60,000 new initial conditions, a constrained mixture predicts an exchange fraction of **34.79%** among returned encounters. Fine GPU integration gives **34.88%** under the same radius-20 rule. The comparison changes much more when we require the emerging binary to be compact. The corresponding fractions are **25.43% and 25.61%**. These are rates for two explicitly defined computational catalogs. Neither is an estimate of an astrophysical cross section.

The previous [separate escape model](manifold.md) predicts one state for every input. The new model represents uncertainty in membership and in correlated scalar outcomes, including the possibility of no numerical return. It has no physical phase prediction and does not supply a time-resolved three-body trajectory.

![Exchange distributions for both exit rules](law.svg)

## What determines the catalog?

[Initial conditions](law_reference.py) use the prior sampler, entropy [2026121397, 0], with 20,000 independent draws per log-uniform pericenter band [0.05, 0.2), [0.2, 0.5) and [0.5, 1.5]. We checked for overlap with the training and previous test archives. Every method uses these same rows, with no replacement of failures. The fine FP64 GPU benchmark uses step parameter 0.00625 and 262,144 steps. The production control uses 0.05 and 16,384 steps. Both have a horizon of 100 initial binary periods.

* **Original rule.** The outer Jacobi separation crosses radius 20 outward, with a bound candidate pair and positive monopole escape energy. The geometry can still be poorly separated. In training, 20,176 of 494,123 returned states had binding energy less than 1e−7 above the monopole lower bound or below it. The exact three-body potential at finite separation can differ strongly from the monopole approximation.
* **Compact rule.** We additionally require the osculating binary apoapsis a(1+e) ≤ 4, a fivefold separation at the crossing. A rejected candidate continues in RK4 with the same budget until a subsequent eligible crossing or termination. This conservative sensitivity experiment can exclude genuine wide binaries. The cut was introduced after inspecting training geometry. It has no status as a unique physical definition of escape.

Of 49,763 fine exits under the original rule, 8,213 had no qualifying compact exit within budget, and 31 changed escaper. The compact catalog contains 41,550 exits. The original counted 17,357 exchanges and the compact catalog 10,641. The change in conditional exchange fraction is 9.27 percentage points. The [transition counts](law_transitions.csv) retain both unresolved and changed outcomes. Nonreturn is a computational status, not a permanent bound state.

[Brutus audit](law_brutus.csv) covers the first 300 inputs, exactly 100 per band. The [existing precision protocol](blind.md) confirmed 221 original-rule exits at 96/144 bits and 12 more at 144/192 bits. Of 67 unresolved cases, 47 had no confirmed crossing at all three tiers, 11 had mixed statuses, and nine failed agreement despite three exits. Fine GPU integration passed all 233 confirmed cases at the strict task tolerances. This does not certify the unconfirmed cases, the other 59,700 rows, or the compact rule. The compact fine solver returned 188 of those 233 original references and met the strict tolerances on those 188.

## Population models

We reuse rows [100300, 700000) of the [previous million](select.md) for training only. For the compact catalog, [replay](law_exit.py) restarted 84,330 disqualified trajectories from the initial conditions, recovering 586 later compact exits. Its first 3,000 outputs matched direct compact integration. The medium control supplied the targets for all four density ensembles. We used three seeds (42, 73, 104), 60 epochs, mirrored entry features and BF16 network evaluation during training. Each network outputs four probabilities for the three possible escapers and nonreturn. Given the escaper, it predicts eight mixture weights and one diagonal normal per component. A shared mixture component couples the coordinates. Status cross entropy and the log likelihood of returned outcomes form the loss.

The [direct model](law_train.py) predicts log binding energy magnitude B, logit eccentricity, log squared excess outer speed and log duration. It enforces scalar domains but does not tie the outputs by conservation. The [coupled model](law_infer.py) predicts log excess binding above max(−E₀, 0), logit eccentricity and log duration. Its labels use a 1e−7 floor on the excess, active on 20,176 original and 29 compact training exits. This floor and the representative geometry are meaningful restrictions for the original catalog. Both models cap flight time at 100 periods. No returned model assigns a physical time to a nonreturn.

For the coupled model we construct one physically admissible representative per returned draw in units G = M = 1. With masses i,j, escaper mass f, μ = 1 − f and c = fμ, set a = mᵢmⱼ/(2B). Choose the internal angular momentum parallel to the input total, of magnitude J = mᵢmⱼ sqrt(μ a (1−e²))/μ. Both separations point in the same direction perpendicular to the total angular momentum. This permits signed transverse escape speed (|L| − J)/(20c). The radial speed follows from the energy equation with the full pairwise potential. To avoid cancellation near parabolic periapsis we use radius max[a(1−e), min(a,1)] and include internal radial velocity. This representative serves to check existence. Its orientation and phase are not a learned distribution.

In the original model the pericenter cannot exceed 10. In the compact model apoapsis cannot exceed 4. We increase binding as needed to respect these limits or admit a real, unbound outward root. Of 1,184,301 original returned draws 1,271 needed an adjustment, compared with 13,428 of 986,375 compact draws. Reconstructing all states gives maximum absolute total energy discrepancies of 2.51e−10 and 1.76e−11, and angular momentum norm discrepancies below 6.1e−14. [State checks](law_checks.csv)

## Population results

We sample eight draws from each fitted seed for each input. Return fractions average the model probabilities. Exchange rates divide the summed exchange probability by summed return probability. Distributions condition on each method's own returns. This avoids requiring the true output class to select a prediction. Uncertainty in the model's fitted weights is not captured by case-level intervals. The same inputs recur across seeds and draws.

| Rule and method | Return | Exchange given return | Joint TV | Exchange TV | Energy score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, fine | 82.94% | 34.88% | 0 | 0 | 0 |
| Original, medium | 82.40% | 34.90% | 0.0076 | 0.0096 | 0.232 |
| Original, previous network | 100% | 37.47% | 0.2062 | 0.2855 | 1.194 |
| Original, direct mixture | 82.27% | 34.94% | 0.0407 | 0.0549 | 0.597 |
| Original, coupled mixture | 82.24% | 34.79% | 0.0440 | 0.1129 | 0.586 |
| Compact, fine | 69.25% | 25.61% | 0 | 0 | 0 |
| Compact, medium | 68.78% | 25.54% | 0.0088 | 0.0183 | 0.209 |
| Compact, previous network | 100% | 37.47% | 0.2550 | 0.4206 | 1.371 |
| Compact, direct mixture | 68.54% | 25.34% | 0.0296 | 0.0576 | 0.457 |
| Compact, coupled mixture | 68.46% | 25.43% | 0.0250 | 0.0527 | 0.421 |

**Aggregate versus conditional accuracy.** Total variation (TV) is half the sum of absolute frequency differences in a 5 × 5 × 5 histogram of B, eccentricity and outer speed at 20. Each axis uses reference quintiles for that group. It is sensitive to binning and finite samples. The conditional energy score is a multivariate predictive distance, distinct from physical energy error. It uses four class indicators and scaled log B, eccentricity, speed and log time, with zero continuous coordinates for nonreturns. We subtract half the mean distance between independent draws using balanced within- and across-seed pairs. Lower is better. The coupled model reduced the mean energy score versus direct prediction by 0.0110 on the original rule and 0.0367 on the compact rule. Approximate paired 95% intervals for the differences are [−0.0129, −0.0090] and [−0.0383, −0.0351]. Its original aggregate exchange histogram is nevertheless worse. Matching a fraction or a conditional score does not settle the population comparison.

**Residual biases.** The coupled original model underpredicts the return fraction by 0.70 ± 0.25 percentage points and the compact model by 0.79 ± 0.26 points. Exchange fraction differences are −0.09 ± 0.23 and −0.18 ± 0.24 points. The intervals use 1.96 standard errors of paired input differences, with a ratio influence function for the exchange fraction, and describe input sampling conditional on the fits. In the widest pericenter band the original model gives 17.23% exchanges versus 17.64% in the fine control. The return deficit at small pericenter exceeds one percentage point in both catalogs.

Among original exchanges, median outer speed is 0.532 for the coupled model versus 0.558 for fine integration. Under the compact rule the corresponding medians are 0.586 and 0.587. The compact exchange correlation between log B and speed is 0.575 versus 0.558. The compact 95th percentile of flight time is 67.53 periods versus 72.31 and the 99th percentile of B is 0.194 versus 0.181. The long-duration and hard-binary tails still require care.

[Status and calibration](law_status.csv) · [Correlations and TV](law_joint.csv) · [KS distances and quantiles](law_marginal.csv) · [Paired score differences](law_paired.csv)

## Computation and individual trajectories

The [cost model](law_cost.py) uses 180,000 previous rows. A two-output network estimates both the previous state predictor's chance of passing and the medium solver's expected step count. The cost-aware policy prioritizes higher expected work among sufficiently reliable results. It accepts 10% of rows neurally, matching the confidence-only quota. The exact ranking function is in [the benchmark](law_clock.py). The assisted integrator instead uses entry information to predict coarse-versus-medium agreement, including matching nonreturns, and expected work. It assigns η = 0.1 to the highest 65% by predicted agreement and 0.05 to the rest, in a single GPU batch. This changes the step parameter per trajectory at entry. The RK4 algorithm still selects each local step and determines escape. A random split uses the same 65% allocation.

| Method | Seconds per 60,000 | Strict passes | Free-phase passes |
| --- | ---: | ---: | ---: |
| Previous separate network | 0.253 | — | 21,295 |
| Confidence only | 2.269 | — | 45,550 |
| Cost aware | 2.283 | — | 45,552 |
| All coarse | 1.826 | 43,926 | 44,608 |
| Random two-step policy | 1.899 | 44,478 | 45,045 |
| Neural step policy | 2.080 | 45,300 | 45,763 |
| All medium | 2.002 | 45,527 | 45,902 |
| All fine | 9.231 | Reference | Reference |
| Original coupled mixture, 24 draws | 0.169 | — | — |
| Compact coupled mixture, 24 draws | 0.184 | — | — |
| Compact medium | 2.365 | 37,588 | 37,965 |
| Compact fine | 10.412 | Reference | Reference |

The denominator for point scores is 49,763 original or 41,550 compact fine exits. Misses count as failures. The free-phase test uses the [previous feasibility rule](moe.md). Neural and mixed point outputs omit physical phase. Distributions are assessed by population metrics and proper scores only. The compact 24-draw benchmark produces 1.44 million scalar outcome draws from 60,000 inputs about 13 times faster than compact medium integration. It cannot replace trajectory integration when timing, directions or actual individual states are required.

The cost policy saved 256,044 extra steps over confidence-only and gained two free-phase passes. The learned step policy gained 718 free-phase passes over random selection, but spent 177.8 million steps versus 143.1 million. Versus all medium it used about 14% fewer steps and took slightly longer. These results do not support deploying either policy for latency savings on this machine.

[Timings](law_timings.csv) · [Individual runs](law_time.csv) · [Point comparisons](law_point.csv)

## Reproduction

Use the prior Windows environment, local/select archives, Brutus and previous neural checkpoints described in [the selective study](select.md). Work from the project root. Wall-clock timing uses a synchronized RTX 5070 Ti Laptop GPU, with host input through host outputs. It includes feature preparation and decisions, excludes training, warm-up, file I/O and offline scoring. Models are loaded in memory. We report three-run medians except the two fine controls, each run once. Simulation latency and scalar sampling latency are different workloads.

```powershell
$env:PYTHONPATH = "$PWD/data/validation;$PWD/data/generation;$PWD/local/torchlib"
$env:CUDA_CACHE_DISABLE = "1"
python -B experiments/law_reference.py
python -B experiments/law_exit.py
python -B experiments/law_cost.py
python -B experiments/law_train.py
python -B experiments/law_train.py --compact
python -B experiments/law_train.py --direct
python -B experiments/law_train.py --direct --compact
python -B experiments/law_clock.py
python -B experiments/law_control.py --fine
python -B experiments/law_control.py
python -B experiments/law_control.py --compact
python -B experiments/law_stats.py
python -B experiments/law_report.py
```

[Analysis](law_stats.py) and [report generation](law_report.py) use local/law. The original and compact fits are independent training runs. The direct fits use four continuous targets, so the output widths differ. Their logged excess-floor count diagnoses the input catalog only. Negative log likelihoods in different target coordinates should not be compared. All results are exploratory, including the compact rule and post hoc control fits.
