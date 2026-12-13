# Do we need the binary phase at escape?

This exploratory study uses the [refined cohort](refined.md), the [earlier models](advance.md) and the original thresholds. It separates three effects. We change the scoring rule on fixed predictions, retrain without a phase loss, and compare pooled and routed models under the same scoring rule.

## Physical scope

The slow-down method in [Wang, Nitadori and Makino](https://arxiv.org/pdf/2002.07938) sacrifices synchronization of orbital phase with physical time in a weakly perturbed binary. The binary still evolves. This motivates a test of orbit recovery at escape. It does not establish that phase is irrelevant during resonant scattering, at the next close approach or when restarting a time-resolved integration.

The strict criterion keeps the original pair identity, a bound binary, outward monopole escape, absolute time error at most one initial period and maximum individual position and velocity errors of 1 and 0.1 in code units. The relaxed criterion asks whether any **single** anomaly on the predicted oriented ellipse satisfies all the same inequalities for all three stars. Neither the predicted epoch, the escaping star nor the center of mass can move. Periapsis direction, orbital plane and both orbital scales stay fixed. The anomaly is a nuisance parameter in the score. A phase-free success cannot provide the physical phase at the requested time.

[The search](free_phase.py) partitions true anomaly and tests midpoints. For semilatus rectum l, binary mass μ and anomaly f, the speeds of variation with f are bounded by l sqrt(2)/(1+e cos f)^(3/2) for relative position and sqrt(μ/l) for relative velocity. The position bound follows from 1+2e cos f+e² ≤ 2(1+e cos f). Each member's bound includes its Jacobi mass factor. If the whole interval violates any one tolerance, we discard it. We bisect remaining intervals until we find a witness or exclude all candidates. Unresolved cases raise an error. We cross-check 17 and 32 initial intervals, inclusion of every strict pass, recovery of reference ellipses, and identical relaxed classifications before and after the hybrid's phase-only correction. These are floating-point checks.

## Routing and phase targets

[GPU replay](resonance_scan.py) starts from the archived initial conditions. For durations ≥10 initial periods, we follow the sum of squared pair separations to the archived exit time with FP64 adaptive RK4 at η = 0.00625. Following the [multiple-minimum approach](https://orca.cardiff.ac.uk/id/eprint/178858/1/Published.pdf), we register a trough after a factor-two rise and rearm after a factor-two fall from the running peak. Two or more registered troughs define the long class. The duration cut and hysteresis are operational choices. Sampling every 8 instead of 32 adaptive steps changed none of the 855 evaluation labels. These trajectory labels are proxies. The replay can diverge for chaotic encounters and Brutus supplied reference endpoints, not the intermediate classifications.

Of 661,802 training examples, 9,532 go to the long expert, 432,071 of the rest retain the original pair and 220,199 exchange a member. The 453 original-range test examples split into 54, 264 and 135 respectively. The retained and exchange score rows (291 and 162) include their respective long cases. The short_ret and short_ex rows exclude the long class and can include long-duration single passages.

[Training](moe_train.py) uses a separate three-way cross-entropy gate and hard argmax assignment from the same 31 initial features as the pooled ballistic model. Only the diagnostic oracle rows use true routes at evaluation. Each expert predicts its own escaping star and state. Each has six hidden layers of width 384. Training uses AdamW with BF16 autocast, 60 epochs and seeds 42, 73 and 104 on the local RTX 5070 Ti Laptop GPU. The batch size is the smaller of 8,192 and the ceiling of the class size divided by 32. Each expert has its own weights. The mixture has more parameters and a different update budget than the pooled baseline.

For retained pairs we predict the ballistic mean longitude residual. For exchanges we predict the mean anomaly relative to the **new binary's periapsis**, adding the predicted periapsis longitude at inference. This resets the angular origin and does not infer an exchange epoch. The reference becomes ill-conditioned for nearly circular orbits. The old-origin controls use the incoming binary clock throughout. We re-train both affected experts with the old clock. The shared state layers can also change. Models ending in 0 drop phase supervision entirely. Their placeholder anomaly is never scored as a phase prediction. All models keep the bound Kepler decoder and outward, unbound radius-20 escape constraint. Exact three-body energy and angular momentum conservation are not enforced.

## Results

![Pass rates by outcome](moe.svg)

Counts on 453 accepted original-range test encounters are ordered by seed. The neural models above the last two rows operate on initial conditions alone. The hybrid rows require integration to an eligible crossing at radius 5 with direct fallback.

| Model | Strict | Free phase |
| --- | --- | --- |
| Direct orbital elements | 12 / 9 / 10 | 117 / 118 / 115 |
| Direct plus geometry | 20 / 15 / 24 | 143 / 138 / 153 |
| Ballistic plus geometry | 36 / 35 / 35 | 144 / 146 / 144 |
| Pooled without phase supervision | — | 165 / 158 / 151 |
| Experts with original clock | 45 / 58 / 59 | 161 / 156 / 155 |
| Experts with exchange reset | 45 / 55 / 59 | 166 / 151 / 160 |
| Experts without phase supervision | — | 179 / 169 / 173 |
| Kepler hybrid | 351 / 351 / 351 | 388 / 388 / 388 |
| Phase-corrected hybrid | 363 / 358 / 363 | 388 / 388 / 388 |

[Scores](moe_scores.csv) give cumulative counts for correct pair, correct pair plus timing, and both plus escaper position and velocity. Phase errors are median absolute azimuth differences in degrees conditional on correct membership. Free gains and losses use the pooled ballistic model as the comparator. [Paired intervals](moe_pairs.csv) resample encounter indices 10,000 times after averaging the paired differences across seeds. The percentile intervals describe case variation conditional on the fitted models. Repeated use of the test sets and model selection limit their interpretation.

* The reset experts improve strict accuracy over pooled ballistic by 3.90 percentage points (95% interval 2.13 to 5.67). Relaxing phase alone raises expert accuracy from 11.7% to 35.1%, a 23.40 point gain (20.38 to 26.49). Removing phase supervision adds 3.24 points (1.25 to 5.15). The resulting 38.3% exceeds pooled phase-free training by 3.46 points (1.03 to 5.89). On validation, strict, relaxed and retrained counts are 24/18/24, 92/96/83 and 96/90/94 out of 278. On the 124 heavier intruders they are 3/2/1, 15/16/15 and 16/13/17. Removing supervision gives zero mean gain there.
* With the exchange reset, the median angle error among correctly identified exchanges drops from 36.6/41.8/35.6 to 31.5/31.0/29.5 degrees. The correctly identified subsets can differ. Strict exchange passes change from 1/4/3 to 1/1/3. Across all 453 cases the strict effect is −0.22 points (−0.59 to 0.15). There is no clear endpoint gain from this reset.
* The phase-free experts recover 54.0% of retained cases and 10.3% of exchanges. Among 162 exchanges, 137–139 have correct membership, 102–105 also pass timing, only 30–35 also pass both escaper tolerances, and 14–18 pass the full relaxed criterion. The escape trajectory is a major source of error.
* The gate correctly routes 408–418 cases but identifies only 25–29 of 54 long encounters. Even oracle routing gives zero relaxed long passes. At most three long cases meet both membership and timing, and none of those meet both escaper tolerances. The previous corrected hybrid gains 5.89 points when phase is relaxed. Its 388/453 relaxed passes remain far ahead of every neural-only configuration.

## Selective integration

As a post hoc diagnostic, [reintegrate](moe_fallback.py) cases assigned to the long expert, keeping the neural prediction if no eligible exit is found. The [control table](moe_fallback.csv) uses the full integration on all cases to measure both the reference cost and the sum of steps consumed by the requested subset. Steps exclude routing and inference overhead and do not measure wall-clock speedup. Missing exits count as failures for the full control.

With η = 0.05 and a 32,768-step cap, the gate requests 29–31 of 453 integrations, consuming 131,448–150,924 of 772,016 full-control steps. The phase-free experts with this fallback pass 203/195/196 cases, including 22/24/18 long encounters. Full integration passes 429 strictly and 437 with free phase. The lower-cost η = 0.1, 4,096-step control reproduces 418 strict passes. Selective integration helps long interactions but misses many. Routing by estimated timing and escaper uncertainty merits a fresh test set.

## Reproduction

Use the Windows CUDA setup and local checkpoints from [the preceding experiment](advance.md). Run from the project root. The training run wrote 30 checkpoints beneath local/moe. [Replay](moe_replay.py) checks all evaluation outputs and matches membership and strict counts for 75 prior comparison rows. [History](moe_history.csv) samples epochs 1, 20, 40 and 60. The gate logs only classification. Phase losses with weight zero are inactive.

```powershell
$env:PYTHONPATH = "$PWD/data/validation;$PWD/data/generation;$PWD/local/torchlib"
$env:CUDA_CACHE_DISABLE = "1"
python -B experiments/resonance_scan.py
python -B experiments/moe_train.py
python -B experiments/moe_score.py > experiments/moe_scores.csv
python -B experiments/moe_pairs.py > experiments/moe_pairs.csv
python -B experiments/moe_fallback.py > experiments/moe_fallback.csv
python -B experiments/moe_replay.py > experiments/moe_history.csv
python -B experiments/moe_plot.py
```
