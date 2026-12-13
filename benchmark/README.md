# Broad v1 benchmark

Brutus provides reference endpoints. AR-chain+ is the independent timing and accuracy comparison. The model and integrator were evaluated on the same machine according to the supplied progress report.

| Test population | Frozen entries | Scorable | Coverage |
| --- | ---: | ---: | ---: |
| Original range | 576 | 453 | 78.6% |
| Heavier intruder | 144 | 124 | 86.1% |
| Combined | 720 | 577 | 80.1% |

The [validation report](../docs/broad-validation-report.md) accounts for every entry. The 143 without accepted endpoints comprise 121 unresolved encounters and 22 precision disagreements. For strict prediction accuracy, use only the 577 accepted endpoints. See the [results and thresholds](../README.md#evidence-through-broad-v1).

For a rerun, record the source revision, split and checkpoint hashes, units, error norms, hardware, thread count, batch size, warm-up and timing boundaries. Include coordinate transforms and reconstruction of all three bodies in full-output timing. Report the fraction passing all thresholds alongside latency. Measure exchange outcomes and long encounters separately where labels are available.
