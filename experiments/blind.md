# Phase-free scattering on a fresh, unfiltered cohort

This follow-up to the [expert study](moe.md) tests whether conservation helps exchanges and whether selectively integrating uncertain encounters improves endpoint recovery. All accuracy comparisons use the same independently drawn inputs. The main policies and the secondary diagnostics were specified before opening the new endpoint scores.

## Results

![Exchange accuracy and integration budgets](blind.svg)

### Reference coverage

Of 900 inputs, **708 (78.7%)** met the reference gate. We accepted 657 with the 96/144-bit pair and 51 after escalation to 144/192 bits. The pericenter bands contributed [225](blind_audit0.csv), [238](blind_audit1.csv) and [245](blind_audit2.csv) accepted cases. Of the other 192, all three runs failed to confirm an exit within the window for 151, statuses differed for 24, and all tiers found exits without satisfying the agreement criterion for 17. No subprocess results were missing. The 708 comprise 253 exchanges and 455 retained pairs. The long class covers 93 of the 708. Sampling every 8 instead of 32 adaptive steps changed no binary long labels.

The full fine GPU control agreed with the reference membership and passed the strict task tolerances on every accepted case. Only 664 also agreed within 1e−5 in all three absolute errors. The fine GPU run found 32 exits among the 192 inputs without a converged reference. Those 32 have no independent accuracy score. A 100% pass rate on accepted cases does not imply convergence on all draws.

### Neural-only results

| Model | All 708 | Exchanges (253) | Retained (455) |
| --- | ---: | ---: | ---: |
| Original direct elements | 23.2% | 6.6% | 32.5% |
| Previous phase-free experts | 34.7% | 7.9% | 49.6% |
| Extra training control | 34.9% | 8.6% | 49.6% |
| Extra training with conservation loss | 35.2% | 9.2% | 49.6% |
| Reflected frame | 38.9% | 19.8% | 49.6% |
| Reflected frame with conservation loss | 39.5% | 21.2% | 49.6% |
| Same plus single-phase projection | 35.5% | 18.3% | 45.0% |
| Same plus grid projection with raw fallback | 40.6% | 22.7% | 50.6% |

The reflected model without penalties gained 11.86 percentage points on exchanges over the old phase-free experts (paired 95% interval 8.70 to 15.02). This comparison bundles multiple training changes. Adding conservation losses to the reflected model produced a smaller estimated gain of 1.45 points (−1.05 to 3.95). The seed-averaged median absolute energy error for exchanges fell from 0.00481 to 0.00284 and median angular momentum error from 0.157 to 0.089. The median absolute log-axis error increased slightly from 0.096 to 0.097 and the orbital normal error rose from 6.62 to 7.28 degrees. Conservation improved more clearly than endpoint accuracy.

In the reflected physics arm, of 253 exchanges, an average of 235 passed membership, 190 also passed timing, 90 also passed both escaper tolerances and 54 passed the full phase-free test. The escaper remains a key limitation. No neural-only arm passed a long case.

Single-phase projection reduced overall reflected physics accuracy by 4.00 points (−5.32 to −2.73). On the standard physics branch, the number of successful projections increased from 580–595 to 641–652 of 708 using the grid. For single-phase successes, changing the representative around the orbit produced a median maximum energy discrepancy near 4e−6, with extremes up to 0.019. In the combined reflected branch the grid was feasible for 637–651 cases. The final combined policy always requests integration on projection failure.

### GPU results

| Policy | All | Exchanges | Long (93) | Mean requests / 900 | Mean steps, millions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous long gate | 39.9% | 14.0% | 36.6% | 111 | 0.93 |
| Previous radius-5 switch | 84.3% | 75.5% | 36.6% | 900 | 0.75 |
| Adaptive 40 | 69.4% | 81.3% | 87.8% | 438 | 19.38 |
| Adaptive 60 | 83.1% | 96.3% | 96.4% | 571 | 20.94 |
| Adaptive 80 | 94.7% | 98.9% | 98.9% | 744 | 22.44 |
| Economy | 82.4% | 93.9% | 72.0% | 574 | 2.53 |
| Combined reflected and capped | 84.6% | 89.9% | 73.8% | 575 | 2.63 |
| Full medium | 96.8% | 97.6% | 75.3% | 900 | 3.11 |
| Full cascade | 100% | 100% | 100% | 900 | 23.69 |
| Full fine | 100% | 100% | 100% | 900 | 25.69 |

Adaptive 60 passed 585/590/591 cases. Uniform random dispatch at each seed's request count would yield about 528/537/531 in expectation but would use fewer steps. The hard cases account for disproportionate work. Inputs without an accepted reference consumed 61.9% of all medium steps and 77.8% of full cascade steps. The extra coarse pass in fast60 cost an average 2.88 million steps with the same overall pass count as economy at 2.53 million.

For the overall benchmark, full medium offers higher accuracy than adaptive 80 at substantially lower step count. For long encounters adaptive 60 recovers 96.4% at considerable cost. The radius-5 switch remains attractive at low step budgets. Capping calls or counting requests alone can obscure the actual workload. A future study could target unresolved trajectories with a separately validated stopping policy. These are exploratory comparisons on one test draw.

## Independence and reference construction

[Generation](blind_reference.py) uses the [million-run sampler](million_v1.py), entropy [2026121381, 0], with 900 new draws, 300 per log-uniform pericenter interval [0.05, 0.2), [0.2, 0.5) and [0.5, 1.5]. There are no duplicate states or shared first-component masses with the original archives or the 16 old GPU blocks. We keep difficult inputs and draw no replacements. The stratification is an experimental design. Pass rates describe the mixture of accepted exits in this design, without a population cross-section weight.

The [Brutus executable and units](phase_v1.md) are unchanged. Every input gets 96- and 144-bit runs, with a 192-bit run when the first pair does not yield matching accepted exits. An accepted pair must agree on membership, absolute time in code units, maximum stellar position difference and maximum stellar velocity difference, with all three numerical errors ≤ 1e−5. We use the higher-precision member of that pair. Each run has a 100-initial-period window and a 160-second subprocess timeout. A missing result or unconfirmed window cannot establish a permanent bound state. [The audit](blind_audit.py) records every attempted input and the independent fine GPU comparison. A matching exit is required to report its numerical difference. Hashes are 16 hexadecimal digits of SHA-256 over the initial little-endian binary64 row.

We keep the [phase-free criterion](free_phase.py) fixed. The pair, escape and binding conditions and one-period time tolerance must hold. One common anomaly on the predicted ellipse must put **all** individual position and velocity errors within 1 and 0.1 respectively. The score can use the reference to test feasibility. Projection and dispatch use only information available before scoring. Multiple troughs and a duration of at least 10 periods define the [long proxy](resonance_scan.py) for reporting only. Long cases overlap exchange and retention. The proxy comes from a separate numerical replay and can be unstable for chaotic trajectories.

## Exchange experiments

All arms reuse the original training partition and seeds 42, 73 and 104. The original gate still predicts the expert from initial conditions. Only the exchange specialist is retrained. Evaluation by true exchange counts every reference exchange including routing errors. The 278 archived validation cases are reserved for calibration and diagnostics, and the previous test sets do not train these models.

* **direct**, **ballistic**, **reset**, **pooled** and **blind** reuse the prior element model, ballistic-plus-geometry model, reset experts, pooled model without phase loss and experts without phase loss. **switch** uses the prior radius-5 switch to two Kepler orbits with direct fallback. Its phase-free comparison is the same physical target as the previous phase-only correction. We replayed 18 seed/model combinations against old validation counts.
* **control** and **physics** continue the same phase-free exchange checkpoint on 220,199 training rows for 20 epochs with identical batches and learning-rate schedules. [The loss](blind_train.py) adds 3 times absolute energy error and 0.12 times the Euclidean error in the angular momentum vector for physics. For binary masses i and j, escaper mass f, binary mass μ = 1 − f, predicted axis a, surface radius 20 and outer Jacobi velocity V, the phase-independent energy approximation is −mᵢmⱼ/(2a) + fμ (|V|² − 0.1)/2. The angular momentum sums both Jacobi terms, each with its reduced mass. These are soft penalties. The energy approximation drops the phase-dependent tidal potential.
* **frame** and **frame_phys** are a separate [paired comparison](blind_frame.py) from scratch with 100 epochs. The incoming orbit sets the coordinates. Features include the binary position and velocity at entry and at the estimated unperturbed pericenter, energy and angular momentum. Reflection in the incoming orbital plane maps polar vectors by diag(1,1,−1) and axial vectors by diag(−1,−1,1). We randomly reflect training examples and average both orientations after transforming predictions back. Only frame_phys adds the conservation penalties. Comparison to the old expert also changes inputs and training budget.

### Exact constraints at a representative phase

[Projection](blind_predict.py) fixes positions, computes the inertia tensor I and splits velocities into rigid rotation and a zero-angular-momentum residual. We replace the rotation with angular velocity I⁺L₀ and rescale the residual to give the target kinetic energy at the full Newtonian potential. Orthogonality under the mass-weighted inner product preserves the target angular momentum during rescaling. Reconstructed states must satisfy both conservation checks and still describe an escaping single and a bound binary. The method does not change the predicted flight time or membership.

**project_only** applies this to blind and **project** applies it to physics across all gate outputs. The suffix **_proj** does the same for the frame experiments. Failed projections retain the uncorrected state in these diagnostic scores. **grid** searches 32 uniformly spaced azimuths including the original representative, then selects the feasible correction with the smallest maximum stellar velocity change, before scoring. Each correction can alter the ellipse. A grid failure retains the original prediction in the neural diagnostic and forces integration in the economy policy.

Energy conservation at the constructed representative does not guarantee exact conservation at any other phase. [Projection diagnostics](blind_test_projection.csv) measure the maximum absolute energy residual over 16 angles on each successful single-projection ellipse and summarize that maximum across events. The phase-free score does not impose an additional energy test at the matching anomaly.

## Adaptive integration

[The dispatch model](blind_route.py) is a ridge logistic regression fitted to the 278 old validation outcomes for project. It uses the expert and gate probabilities, predicted membership, projection failure, log time, log axis, log outer speed, a velocity correction and seed dispersion in time, outer position and velocity. Each seed therefore uses information from a three-network ensemble. A predicted long encounter always requests integration. For other encounters, route40, route60 and route80 integrate the bottom 40th, 60th and 80th validation-percentile scores including forced long calls. These labels refer to thresholds on validation. Dispatch fractions on new inputs can differ.

* **medium** integrates to radius 20 with η = 0.05 and at most 32,768 RK4 steps. **fine** uses 0.00625 and 262,144. **cascade** starts at medium, rerunning from entry at fine precision on a missing crossing, flight of at least ten periods or absolute energy drift above 1e−5. It charges both attempts. A missing final integration is a failed prediction on a confirmed reference.
* **route60** is the primary policy. We executed its requested batches independently for each seed and checked exact agreement with corresponding rows from the all-input cascade. **route40**, **route80** and **long_gate** (long only) replay selected rows and sum the associated costs. Unrequested inputs keep the project prediction. **prev_gate** is the prior blind-expert policy with medium integration on predicted long cases and neural fallback on missed exits.
* [Economy](blind_economy.py) keeps the route60 mask, adds every failed grid projection, and uses only medium integration. The [combined policy](blind_combined.py) uses the reflected physics model, the same grid procedure and a separately fitted validation reliability score with a 60th percentile cutoff. The new score uses gate probabilities, predicted exchange, projection failure, predicted time and speed, ensemble dispersion and velocity change. Both capped policies actually ran the selected GPU batches and checked them against full medium controls. The new branch was motivated by old validation performance.
* [Fast controls](blind_fast.csv) test a coarse attempt at η = 0.1 with 4,096 steps and the same retry conditions, escalating to medium. Predicted long cases skip the coarse stage on the selective policies. Fast60 and fast80 use the corresponding primary masks plus grid failures. Fullfast attempts coarse integration on all draws. The cost columns in this file and the all-prefixed columns in [combined](blind_combined.csv) cover every draw, repeated across score groups.

All-step comparisons include every requested input, even when the reference is missing. They exclude neural inference, feature preparation, CPU event refinement, GPU kernel launches and the independent reference integrations. A step ratio is not a measured runtime speedup. [Cost controls](blind_test_cost.csv) also include the expected result for a uniform random request subset with the same number of calls. This comparator can use a different number of steps because the hard cases are expensive. Missing requested crossings are recorded even for policies with a neural fallback.

## Data and reproduction

[Validation scores](blind_val_counts.csv) · [Exchange continuation](blind_history.csv) · [Reflection training](blind_frame_history.csv) · [Full test diagnostics](blind_test.csv) · [Counts](blind_test_counts.csv) · [Paired differences](blind_test_pairs.csv)

Scores are conditional on accepted exits. The pair, timed and outer counts add membership, time and individual escaper tolerances in sequence. Medians of absolute energy and angular momentum discrepancies cover all available outputs including wrong pairs. Element errors are conditional on the correct pair. The angle column measures the difference between orbital normals. Strict counts are blank for neural outputs without a physical phase and for mixed policies using them. Paired percentile intervals resample accepted row indices 10,000 times after averaging the three paired seed differences for each encounter. They quantify sample variation for fixed models, without adjustments for the multiple exploratory comparisons.

Use the previous [expert checkpoints](moe.md), the Windows GPU and Brutus environments and the project root. The reference and training programs may overlap once input.npz exists. All local outputs go under local/blind and the existing Brutus run cache. The test scores require the completed reference archive. Commands below show a serial reproduction.

```powershell
$env:PYTHONPATH = "$PWD/data/validation;$PWD/data/generation;$PWD/local/torchlib"
$env:CUDA_CACHE_DISABLE = "1"
python -B experiments/blind_reference.py
python -B experiments/blind_train.py
python -B experiments/blind_predict.py
python -B experiments/blind_route.py
python -B experiments/blind_frame.py
python -B experiments/blind_audit.py
python -B experiments/blind_economy.py
python -B experiments/blind_fast.py
python -B experiments/blind_combined.py
python -B experiments/blind_score.py
python -B experiments/blind_summary.py
python -B experiments/blind_publish.py
python -B experiments/blind_plot.py
```
