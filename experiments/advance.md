# Can accumulated orbital phase improve escape-state predictions?

This experiment keeps the [refined cohort](refined.md), training order, strict tolerances and 453 original-range test encounters fixed. We also score the same 278 validation and 124 heavy-intruder encounters. The 291 nonexchanges and 162 exchanges partition the original-range test set by the reference outcome. This partition is only used for scoring. All comparisons are exploratory because earlier experiments used these sets.

## Phase evolution from initial conditions

We express the binary orientation as mean longitude λ = ϖ + E − e sin E. The angle ϖ locates periapsis from the projected initial separation in the orbital plane. The model predicts the cosine and sine of a residual. At inference we add the prescribed advance, solve Kepler's equation by bisection and recover the separation azimuth. The endpoint decoder enforces a bound binary and an outward unbound escape at 20 initial semimajor axes. It does not impose exact total energy or angular momentum conservation. The residual is circular, so the number of completed revolutions is not supervised.

Approximating the incoming orbit as a point-mass hyperbola gives the travel times Tin from radius 5 to periapsis and Tout from periapsis to radius 20. The clock uses the initial mean motion n0, initial longitude λ0 and, in one variant, the predicted final mean motion nf. For an exchange λ0 defines an angular origin only. The incoming binary and outgoing binary may contain different stars.

| CSV mode | Phase target |
| --- | --- |
| direct | Previous orbital-elements checkpoint predicting final separation azimuth |
| mean | Final mean longitude, without an analytic advance |
| split | Residual from λ0 + n0 Tin + nf max(0, T − Tin) |
| ballistic | Residual from λ0 + n0 (Tin + Tout) |
| direct_plus | Direct azimuth with eight extra inputs |
| ballistic_plus | Initial-orbit residual with the same eight extra inputs |

The split model uses reference escape time T and semimajor axis to define the training target. Deployment uses the model's own T and final semimajor axis. The analytic time Tin is a proxy for closest approach. The residual absorbs the interaction, projection changes and departure from this approximation. The ballistic model uses no predicted duration or semimajor axis in its clock. It still predicts both quantities for the full state.

Each new direct variant uses the previous six-layer 384-unit residual architecture, AdamW, 60 epochs, BF16 autocast and batch size 8,192 on the same 661,802 training endpoints. We pair seeds 42, 73 and 104. The two follow-up models extend the 23 inputs to 31. The extra inputs comprise unperturbed internal position and velocity at Tin in the incoming orbital frame and the sine and cosine of the ballistic longitude at exit. The expanded input layers share initialization with one another. They differ from the 23-input networks.

## Numerical encounter plus learned phase correction

For a separate hybrid test, the GPU performs FP64 RK4 steps with η = 0.1 and a limit of 4,096 steps to the first eligible outward crossing at radius 5. We propagate two osculating Kepler orbits from there to radius 20 using the existing outer energy correction. At the switch, the internal mean longitude advances by the instantaneous binary mean motion times the hyperbolic flight time. A three-layer network with 256 units per layer predicts a circular correction using 25 quantities computed at or before the analytical exit. It has no access to the reference solution at inference. The correction holds the binary elements, outer state, candidate pair and predicted duration fixed. It changes the binary position and velocity consistently along the same ellipse.

We trained this network for 40 epochs per seed on 634,965 training encounters with a switch candidate and matching pair. Reference membership filters training only. We never remove failures from the evaluation denominator. Both hybrid variants use the direct baseline when no eligible switch is found. The pure numerical control integrates to radius 20 at the same η and step cap, counting missing exits as failures. Step counts omit the cost of event localization, analytic propagation and neural inference. They cannot establish a wall-clock speedup.

## Results

![Strict pass counts across paired runs](advance_comparison.svg)

The [full-state scores](advance_scores.csv) include every encounter. Strict success requires correct binary membership, a bound binary and an outgoing unbound third star, time error at most one initial period, and maximum stellar position and velocity errors at most 1 and 0.1 in code units. Entries below give the strict counts in seed order 42, 73, 104. The errors are medians of the three per-seed medians for the original-domain set.

| Method | Validation / 278 | Original range / 453 | Heavy / 124 | Position | Velocity |
|---|---|---|---|---:|---:|
| Previous direct | 4, 3, 5 | 12, 9, 10 | 3, 1, 1 | 1.706 | 0.487 |
| Mean longitude | 5, 3, 8 | 9, 10, 11 | 1, 1, 2 | 1.628 | 0.526 |
| Split | 12, 8, 9 | 5, 8, 12 | 0, 5, 1 | 1.699 | 0.580 |
| Ballistic | 8, 13, 12 | 27, 23, 23 | 0, 2, 1 | 1.703 | 0.491 |
| Direct + geometry | 6, 8, 7 | 20, 15, 24 | 4, 5, 1 | 1.476 | 0.436 |
| Ballistic + geometry | 15, 13, 17 | 36, 35, 35 | 0, 0, 2 | 1.434 | 0.405 |
| Numerical encounter + Kepler | 218, 218, 218 | 351, 351, 351 | 90, 90, 90 | 0.0351 | 0.0200 |
| Numerical encounter + corrected Kepler | 231, 234, 232 | 363, 358, 363 | 97, 98, 98 | 0.0240 | 0.0128 |

The ballistic + geometry model gained 32, 32 and 30 strict passes and lost 8, 6 and 5 relative to the baseline. It passed 34, 35 and 33 of 291 nonexchanges and only 2, 0 and 2 of 162 exchanges. Its improvement does not extend to the heavy-intruder set. In the scores file, gained and lost compare with the direct baseline except for corrected Kepler, which is paired with plain Kepler.

The [clock diagnostic](advance_clock.csv) selects the reference pair output, so its phase errors are conditional diagnostics. On the original range the direct baseline gives a median 33.39 degrees, direct + geometry gives 28.90 degrees, and ballistic + geometry gives 35.76 degrees. For the latter model, the corresponding errors for nonexchanges and exchanges are 26.30 and 55.71 degrees. The split model gives 44.02 degrees. Substituting the true duration alone, true semimajor axis alone or both in the split clock gives 46.40, 39.72 and 10.90 degrees, respectively. Only the clock uses these substitutions. Its decoded eccentricity and phase residual remain predictions. The product of predicted mean motion and flight time is sensitive to errors in both factors. For small relative axis changes, the fractional mean motion change at fixed mass is approximately −1.5 times the fractional axis change.

The hybrid found 425 of 453 original-range switches and 806 of 855 overall. The 28 and 49 remaining cases, respectively, received direct fallback predictions. Among correctly identified pairs on the 453 cases, phase correction reduced median phase error from 1.145 to 0.575 degrees. Gains concentrate in nonexchanges (243 to 254–256 passes). Exchanges yielded 108 before correction and 104–108 after correction. The [full RK4 control](advance_control.csv) passed 418 of 453 using 383,461 steps, compared with 235,418 steps for the early switch. Across all 855 accepted reference cases, the control passed 808, plain Kepler 659 and corrected Kepler 690–693. These results leave a material accuracy gap. None of the counts measure reference coverage among inputs lacking an accepted endpoint.

## Reproduction

Use the local data, previous orbital-element checkpoints and Windows CUDA environment from the [refined experiment](refined.md). Run these scripts from the project root. The default GPU radius was checked against the earlier 20-radius integration on 256 refined rows. [Replay](advance_replay.py) checks the held-out outputs of 18 new models and three previous checkpoints, and compares the old direct scores with the published values. [Training history](advance_history.csv) records selected epochs for the six direct variants. The hybrid correction uses a separate three-layer network and training procedure.

```powershell
$env:PYTHONPATH = "$PWD/data/validation;$PWD/data/generation;$PWD/local/torchlib"
$env:CUDA_CACHE_DISABLE = "1"
python -B experiments/advance_train.py
python -B experiments/advance_geometry.py
python -B experiments/advance_crossings.py
python -B experiments/advance_tail.py
python -B experiments/advance_tail_train.py
python -B experiments/advance_control.py > experiments/advance_control.csv
python -B experiments/advance_score.py > experiments/advance_scores.csv
Copy-Item local/phase_advance/clock.csv experiments/advance_clock.csv
python -B experiments/advance_replay.py > experiments/advance_history.csv
python -B experiments/advance_plot.py
```

The local output directory is local/phase_advance. The direct training scripts reuse complete checkpoints. All three seeds reuse the same evaluation cases. The geometry extension was motivated by inspection of the earlier runs. A new independent test set would be needed to estimate out-of-sample gains after model selection.
