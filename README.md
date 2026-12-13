# 3-Body

Machine learning for accelerating three-body gravitational encounters.

Can a single forward pass predict the full outcome of an isolated binary–single encounter at the accuracy of direct integration?

## Research update · 2026-12-13

The [archive audit](data/validation/README.md) recovers 8,052 accepted endpoints from 10,000 entries. Original ZIPs remain external. New experiments use Python 3.12 and NumPy 2.3.5. The earlier ML and AR-chain+ timings below are historical reports, not reruns.

- [Random feature study](experiments/orbit_frame.md) and [trainable MLPs](experiments/train_mlp.md) reach zero strict passes in the direct prediction task.
- [Numerical control](experiments/budget_rk.md) and [Kepler propagation](experiments/kepler_tail.md) quantify the cost of neglecting residual tides.
- [Classifier study](experiments/switch_gate.md) and [online timings](experiments/online_gate.md) show when selective propagation saves steps and when screening costs erase the savings.

- [Component and phase diagnostics](experiments/diagnostics.md) identify sensitivity to the inner orbit and the outer direction.
- [Direction and magnitude tests](experiments/geometry_errors.md) isolate binary azimuth errors and compare two matched output layers across three seeds.
- [Full test population](experiments/all_entries.md) includes the 143 entries without accepted endpoints in timing.
- [Volume-only v2](data/manifests/README.md) has a frozen design and 8,000 reproducible initial conditions. No new reference labels yet.

## Repository guide

- [Data validation](data/validation/) checks published counts in the two reports against their individual sampling bins. Run `python data/validation/check_counts.py` with Python 3.9+ from the repository root. This check uses only the standard library and does not run Brutus.
- [Experiment index](experiments/README.md) links each data campaign to its protocol and results.
- [Benchmark](benchmark/README.md) separates label coverage, prediction accuracy and timing.
- `data/generation/`, `data/manifests/`, `src/{physics,models,training}/`, `plot/` and `paper/` are reserved for future imports.

## Prediction task

Start with an inward-moving single star at 5 a₀ from the initial binary's center of mass. Use Newtonian point masses with G = Mtot = a₀ = 1. The proposed encoding uses 12 inputs (three masses, three independent position components and six velocity components in an encounter frame) and 13 continuous targets (elapsed time, six relative position and six relative velocity components). Preserve the initial frame and body IDs through exchanges.

Check all three candidate pairs. Stop at the first outward crossing of 20 a₀ relative to the surviving binary, with negative inner and positive outer specific orbital energy. Brutus supplies the reference labels. Keep unresolved encounters at 100 P₀ and precision disagreements in the coverage denominator. Neither supplies a regression target.

## Evidence through Broad v1

| Campaign | Entries | Independent | Related neighbors | Accepted endpoints |
| --- | ---: | ---: | ---: | ---: |
| Before Stage A | 5,200 | 4,900 | 300 | 4,204 |
| [Stage A](docs/stage-a-validation-report.md) | 1,200 | 1,000 | 200 | 977 |
| [Broad v1](docs/broad-validation-report.md) | 3,600 | 3,600 | 0 | 2,871 |
| Total | 10,000 | 9,500 | 500 | 8,052 |

The first row follows by subtraction from the pre-Broad totals. The earlier 2,000-entry pilot is not counted as a separate campaign. Broad v1 held out 720 independent test entries. Of these, 453 in-domain and 124 heavier-intruder cases have accepted labels (577/720, 80.1%). Keep the other 143 in the coverage report.

| Full output | Reported time per case | Strict passes on scorable cases |
| --- | ---: | ---: |
| ML | ≈2.6 µs | 0/577 |
| AR-chain+ | ≈179 µs | 546/577 (94.6%) |

A strict pass requires the correct surviving pair and simultaneous errors within one initial binary period, one initial semimajor axis and 0.1 v₀ for time, position and velocity, respectively. The timing ratio does not establish a speedup at matched accuracy. These model results come from three-body-model-progress-zh.pdf. Confirm error norms, timing protocol and model revision before reproducing the benchmark.

Adding 1,597 in-domain labels brought the training set to 5,388 endpoints. On the same 453 in-domain test cases, median position error fell from 7.25 to 6.48 a₀ and loose passes increased from 74 to 84. Equal-size replacement with heavier intruders, direction-only training and local differences showed no consistent advantage. In Stage A, even with the correct pair, the typical direction error was about 26° versus a typical allowance of about 3.5°.

## Next experiment · planned

1. Recover the original Broad model weights and evaluation scripts against the [inventory](docs/inputs.md). Reproduce the baseline before comparing new runs.
2. Separate escaper direction and speed errors from the surviving binary's phase and relative velocity errors. Report results conditional on correct pair identification alongside the unconditional pass rate.
3. Follow the [volume-only v2 protocol](docs/brutus-volume-only-handoff.md). Use the frozen 8,000 independent in-domain entries (6,400 train, 800 validation, 800 test). Add accepted labels from nested 1,600 / 3,200 / 6,400 training entries to the same 5,388-label baseline. Keep the architecture and evaluation sets fixed. About 10,400 total training labels is a planning estimate.
4. Compare full-output latency at comparable accuracy and report coverage separately.

Earlier specifications describe [Stage A](docs/brutus-data-generation-handoff.md) and [Broad v1](docs/brutus-broad-expansion-handoff.md). The earlier Stage B proposal is not counted as completed.
