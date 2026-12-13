# Does balancing the incoming pericenter distribution improve prediction?

We compared two subsets of the same [GPU pilot](gpu_scale_audit.md) on the Broad v1 validation set. The 278 accepted endpoints include 215 original-range encounters and 63 heavier intruders. We did not score the test set in this comparison.

## Design

We reconstructed the osculating pericenter from the incoming relative position and velocity in the point-mass approximation. For the three bins with edges 0.05, 0.2, 0.5 and 1.5 in initial semimajor axes, the pilot retained 5,775, 6,563 and 8,098 endpoints. The equal allocation uses all 5,775 in the smallest pool and the same number from each other bin. The proportional allocation rounds the retained fractions times 17,325 to the nearest integer.

For each of five draws (NumPy seeds 131200 through 131204), each selection takes a prefix of the same permutation in each bin. The two arms share 16,235 extra examples and replace 1,090 distant encounters with 879 close and 211 intermediate encounters. We retained the original 5,388 Brutus training endpoints in every fit. Input scaling is recomputed on each training set. The CPU fits use 1,536 random ReLU features, seeds 42, 73 and 104, and the original orbital representation and ridge penalty. The reference-only arm is fitted once per seed.

## Validation results

Entries are means of per-fit median errors from [the 33 fits](band_balance.csv). Each error is the largest Euclidean error among the three stars. Position and velocity are in units of the initial semimajor axis and the corresponding speed for the total mass. Group medians do not combine linearly.

| Group | N | Reference position / velocity | Proportional | Equal |
|---|---:|---:|---:|---:|
| All | 278 | 9.533 / 0.6272 | 7.414 / 0.5507 | 7.311 / 0.5512 |
| Close | 97 | 13.344 / 0.6932 | 11.261 / 0.5964 | 11.198 / 0.5944 |
| Intermediate | 86 | 10.962 / 0.6009 | 8.998 / 0.5551 | 8.974 / 0.5522 |
| Distant | 95 | 4.684 / 0.5927 | 3.018 / 0.4989 | 3.032 / 0.5054 |

Equal minus proportional differences across the 15 pairs ranged from -0.447 to +0.640 for position and -0.0153 to +0.0135 for velocity. Position improved in 11 pairs overall and 8 pairs in the closest bin. Velocity improved in 7 pairs overall. No fit produced a strict pass. The draws share endpoints, so these counts are descriptive. Both augmented arms change training size and label source relative to the reference. Reweighting cannot recover missing trajectories within bins. Independent high-precision labels are needed to measure that bias.

## Reproduction

Run from the repository root with Python and NumPy and the four audited ZIPs. Generating the pilot requires the Windows CUDA driver and an NVIDIA GPU supporting the sm_80 target. The CPU analysis and figure only need the saved pilot and ZIPs for fitting, or the CSV alone for plotting. The plot uses ReportLab.

```powershell
$env:PYTHONPATH = "$PWD/data/validation;$PWD/data/generation"
python -B experiments/gpu_pilot.py local
python -B experiments/audit_gpu_scale.py
python -B experiments/band_balance.py > local/repeated_balance.csv
python -B experiments/plot_band_balance.py local/Fig.01_PericenterBalance.pdf
```

The archived pilot NPZ has SHA-256 a0fa466e85899bd4e0bb74d014c832548cd26cb5cd5ff1b4421f5972150e797d. Device arithmetic can change inclusion near thresholds. Verify the retained counts before comparing fits. The figure numbers draws from 1 through 5, corresponding to CSV indices 0 through 4.
