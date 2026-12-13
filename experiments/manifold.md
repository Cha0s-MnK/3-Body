# Predicting the escaper separately and measuring end-to-end runtime

![Independent escape benchmark](manifold.svg)

[Timing and score summary](manifold_summary.csv) · [Detailed scores](manifold_scores.csv) · [Paired comparisons](manifold_paired.csv) · [Training losses](manifold_loss.csv)

## What the rates measure

We revisited the [Brutus benchmark](blind.md) on an RTX 5070 Ti Laptop GPU. Timing includes all 900 input rows. Accuracy uses 708 confirmed exits, including 253 exchanges and 93 long interactions that can overlap exchanges. All missed exits in these 708 count as failures. The remaining 192 have no converged reference and still consume run time. This cohort is independent of training, but we have used it in previous comparisons. The additional budget tests are exploratory.

Strict scoring uses the returned state at the predicted exit time. Free-phase scoring asks whether any single anomaly on the fixed predicted ellipse makes all three stars meet the same position and velocity tolerances. Time, membership, orbital geometry and the escaper remain fixed. The [feasibility search](free_phase.py) runs only during evaluation. The current neural branches make no physical phase prediction. Early Kepler propagation and direct RK4 both return a physical phase estimate. Mixed methods have no strict rate because some rows use phase-free predictions.

For orientation, the previous [phase-predicting reset experts](blind_test.csv) passed 53, 66 and 57 of 708 strictly, versus 216, 222 and 234 after phase relaxation. These correspond to 8.3% and 31.6%. The previous reflected physics model was already trained without phase supervision.

## Separate escape network

[Training](manifold_train.py) uses the same 220,199 exchange-specialist examples, reflected incoming features, six hidden layers of width 384, seeds 42/73/104 and 100 epochs per branch. We train two disjoint sets of weights on paired BF16 batches. Each has a classification head and outputs conditional on the escaper index. No new test labels enter training.

The escape branch predicts log duration, exit direction n, specific outer angular momentum H and log speed. The transverse velocity is H × n / 20. We take the outgoing root for the radial velocity, imposing positive monopole energy. The reduced branch predicts log duration, log semimajor axis, a vector for the plane orientation, two eccentricity components and an outer direction. Its independent inner and outer velocity outputs are eliminated. The training losses use smooth L1 with a higher weight on direction. Analytic decoding is performed in FP64 after supervised learning of the parameters. We do not backpropagate through feasibility decisions.

The gate and the retained and long experts are frozen. The following comparisons include incorrect gate and pair choices.

| Mode | Exchange expert and decoder | All | Exchange |
| --- | --- | ---: | ---: |
| frame_phys | Prior reflected physics checkpoint | 39.45% | 21.21% |
| hard | Prior checkpoint with the exact decoder | 36.49% | 17.39% |
| separate | Prior binary and membership, new escape branch for time and outer orbit | 43.79% | 33.33% |
| reduced | Reduced network and exact decoder | 40.54% | 28.72% |
| joint | Reduced binary with separate time and direction, exact decoder supplies velocity | 40.77% | 29.38% |

The independent escape head raises the exchange pass count from 55/53/53 to 84/85/84. The gain is 12.12 percentage points with a paired percentile interval of 8.96 to 15.28. The counts passing membership, timing and both escaper tolerances rise from 83/94/92 to 137/149/144. The exchange timing counts alone fall slightly. The added model capacity and new loss targets are part of the comparison. Paired bootstrap intervals use 10,000 encounter resamples after averaging paired differences over seeds. The joint versus reduced gain is only 0.66 points on exchanges (−1.32 to 2.77). None of the neural-only arms pass a long encounter.

## Exact output parameterization

[The decoder](manifold_predict.py) works in the center-of-mass frame with G and total mass equal to one. Let f denote escaper mass, μ = 1 − f the binary mass, b its reduced mass, c = fμ the outer reduced mass, and L the initial angular momentum. The binary angular momentum magnitude is J = b sqrt(μ a (1 − e²)). For an exit direction n, the binary normal z must satisfy z · n = L · n / J. Its azimuth about n comes from the learned vector. We constrain n to the band |L · n| ≤ J and then reconstruct z. The outer transverse velocity follows directly as (L − Jz) × n / (20c).

We evaluate the complete Newtonian energy E* with that transverse velocity and zero radial speed. The outgoing speed along n is sqrt(2(E₀ − E*)/c). Eccentricity is capped at 0.999. For negative E₀ the initial axis cannot exceed 0.999 bμ/(−2E₀) in this implementation. We shrink an infeasible axis by 10% per retry until a real outgoing unbound solution exists. Both axis and tilt interventions are recorded. The joint arm changed about 81 axes and limited 47 directions per 708 cases. This is an explicit feasibility restriction that can bias the ellipse.

In the constrained arms the largest absolute energy and angular momentum errors on accepted cases were below 6e−14 and 2e−14 respectively. Checks apply to the constructed representative at zero separation azimuth. Changing anomaly at fixed outer coordinates can change the tidal energy. This construction does not recover a physical time-dependent phase. The separate arm has higher free-phase accuracy but retains severe outliers, including a maximum absolute energy discrepancy above 3,800 in code units. Its predictions are unsuitable for unconditional dynamical restarts.

## Numerical propagation

The [staged solver](stage_gpu.py) uses the previous FP64 CUDA RK4 kernel with CPU crossing refinement. It advances the detection radius from 5 to 10 to 20 at successive outward crossings. If the first crossing at a stage is unsuitable, it resumes from the existing RK4 step endpoint at the next detection radius. At 5 and 10 it permits analytic propagation to 20 only for bound pairs and outgoing unbound escapers with absolute energy drift below 1e−5, a below 0.4 times the radius R and (f/μ)(a/R)³ below the chosen threshold. The old [Kepler tail](kepler_tail.py) includes its energy correction. Terminal candidates beyond 100 periods are rejected. The labels stage05 and stage_safe use thresholds 0.003 and 0.0003, respectively. The tighter setting is still an approximation. An initial validation test on the 278 archived cases motivated these alternatives.

The new full control uses the same safeguarded Newton crossing solver and 1,024-step chunks as the staged solver. The legacy code uses bisection and 256-step chunks. Both full implementations reproduce the same pass counts at matched accuracy. With η = 0.05 and a cap of 32,768 steps, stage05 reduces aggregate steps from 3,112,641 to 2,728,393. It increases median batch time from 474 to 676 ms. The extra stage handling, separate batches and tail calculations are included. The timings do not isolate each overhead. All 685 free-phase passes match the full control row by row, but strict passes drop from 679 to 665. The tighter switch recovers 679 strict passes while still costing 659 ms. Median phase errors conditional on correct membership are 0.00021°, 0.247° and 0.0091° for full, stage05 and stage_safe.

Matched caps of 8,192 and 16,384 test the tradeoff with long trajectories. Full16 preserves the 685 free-phase passes in 365 ms, and full8 gives 678 in 233 ms. These caps are post hoc tests. Full16 returns 744 exits among all draws versus 748 for the 32,768 cap. Equal accepted-case accuracy says nothing about the omitted unconfirmed draws. Full fine uses η = 0.00625 and a cap of 262,144. It passes all 708 accepted cases strictly in 3.60 s, under the project tolerances. This does not demonstrate arbitrary-precision equality.

## End-to-end policies and timing

[Neural timings](manifold_neural_time.csv) · [RK4 timings](manifold_rk_time.csv) · [Budget timings](manifold_budget_time.csv) · [Hybrid timings](manifold_hybrid.csv)

Timers start with host input arrays and end with host Jacobi predictions and return flags. GPU calls synchronize before reading results. Timers include features, actual inference, decision logic and integration where applicable. They exclude imports, model loading, validation calibration, compilation, training, Brutus verification, scoring and storage. Shared model loading and kernel preparation are listed separately for individual benchmarks. The first neural invocation in the fresh timing process took 8.56 s including lazy initialization. The quoted medians omit round zero. This is a warmed batch benchmark, with 30 neural timings per mode, 3 primary RK4 timings, 5 matched-budget timings and 9 hybrid timings. These are separate sessions. Small timing differences should not be interpreted as stable speedups.

[Hybrid evaluation](manifold_hybrid.py) reruns all three networks for seed dispersion, calibrates on 278 validation rows and times the full three-seed proposals for each deployed seed policy. The 60th percentile threshold, forced long route and prior grid failure rule reproduce the previous masks and counts. New joint policies also force calls on axis or tilt interventions. Split16 uses the separate model without a hard feasibility flag. The hybrid integration budgets are 16,384 at η = 0.05 for new arms. The previous policy uses the legacy 32,768 solver. End-to-end differences therefore bundle several changes.

Split16 takes 362 ms and passes 84.75% overall versus 761 ms and 84.56% for the previous combined policy. Exchange accuracy falls from 89.86% to 84.06%. Full16 takes approximately the same time as split16 with 96.75% overall accuracy. The long subset still benefits most from fine integration. The stand-alone separate model costs 5.69 ms per 900 draws, with 43.79% overall accuracy. A new untouched cohort is needed before optimizing a deployment policy.

## Reproduction

Use the Windows environment, local reference data and checkpoints described in the [previous study](blind.md). Run from the project root with other GPU work idle. Do not overlap model training and timing.

```powershell
$env:PYTHONPATH = "$PWD/data/validation;$PWD/data/generation;$PWD/local/torchlib"
$env:CUDA_CACHE_DISABLE = "1"
python -B experiments/manifold_train.py
python -B experiments/stage_clock.py
python -B experiments/manifold_clock.py
python -B experiments/stage_budget.py
python -B experiments/manifold_hybrid.py
python -B experiments/manifold_report.py
```

Stage_budget calls [the scorer](manifold_score.py) for all numerical and neural arms. The [report script](manifold_report.py) checks key paired outcomes and produces the CSVs and SVG from local/manifold.
