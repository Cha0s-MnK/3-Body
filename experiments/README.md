# Experiment index

| Campaign | Question | Protocol | Data status |
| --- | --- | --- | --- |
| Stage A | Do local perturbations provide useful differences near deep encounters? | [Deep encounters](../docs/brutus-data-generation-handoff.md) | [977 accepted endpoints](../docs/stage-a-validation-report.md) |
| Broad v1 | Does a wider intruder mass range improve predictions at fixed training size? | [Broad expansion](../docs/brutus-broad-expansion-handoff.md) | [2,871 accepted endpoints](../docs/broad-validation-report.md) |
| Volume-only v2 | How does accuracy scale with independent samples in the original domain? | [Frozen design](../docs/brutus-volume-only-handoff.md) | Planned |

The protocols are historical specifications. Stage B in the first protocol was superseded by Broad v1. For v2, freeze the sample IDs before running Brutus. Save the accepted subset for each nested view separately. Keep the 5,388-label baseline and the evaluation IDs fixed across runs.
