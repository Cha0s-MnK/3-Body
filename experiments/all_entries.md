# Timing on the complete Broad test split

Run all_entries.py from the ZIP directory with the same environment as [the online benchmark](online_gate.md). Four runs alternate execution order. Classifier fitting and scoring are excluded. Validity checks, integration, analytic propagation and fallback are timed. The classifier only sees initial states and intermediate numerical features. Ground truth is used for training, threshold selection on validation, and final scoring on the 577 accepted references. No test outcome is used to filter the batch.

| Step factor | Direct steps | Selective steps | Direct seconds | Selective seconds |
| --- | ---: | ---: | ---: | ---: |
| 0.15 | 498460 | 442168 | 0.799829 | 0.786900 |
| 0.10 | 847351 | 795963 | 1.467624 | 1.377315 |

The 143 other entries have 121 unconfirmed escapes and 22 numerical disagreements. The conservative classifier selects none of them. Both methods return 10 and 11 candidate exits on unconfirmed entries for step factors 0.15 and 0.10 respectively. This conflict with the reference window warrants tighter integration. There are also 5 and 8 candidate exits in the disputed subset. None of these receives a strict endpoint score. A candidate satisfying the energy and radius checks can still be wrong.

The separate [repeat](bounded_gate_repeat.csv) from the checked-in code recovered every count on the 577 accepted examples. The small wall-time differences vary between runs. No matched-accuracy speedup over AR-chain+ has been measured. See [the complete rows](all_entries.csv).