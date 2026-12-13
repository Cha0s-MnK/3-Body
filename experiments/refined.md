# Binary orbital elements on refined GPU labels

## Data and numerical checks

The primary run used a GeForce RTX 5070 Ti Laptop GPU and the existing FP64 adaptive RK4 implementation. The [manifest](refined_manifest.csv) covers every retained row in the [original campaign](million.md). Original block number and zero-based row index uniquely identify an input. We fixed the adaptive step parameter at 0.00625, capped each run at 100 initial binary periods and initially allowed 65,536 steps. The manifest describes the first attempts and hashes the new blocks. The source archive and initial-state hashes were checked before training.

Of 656,416 inputs, 656,413 produced eligible exits within the first budget. Two hit the step cap. Repeating them with the same step parameter and a 262,144-step budget recovered block 7 row 2960 at step 65,537. Block 12 row 5947 and block 15 row 7294 reached the time horizon without a confirmed exit. Brutus independently reproduced that status at 96, 144 and 192 bits. We retained their records, excluded both from every regression and made no replacement draws. The training set contains 656,414 GPU endpoints and the same 5,388 original Brutus labels. Validation and test IDs and labels match the prior phase experiment.

[Audit summary](refined_audit.csv) · [Flagged rows and exceptions](refined_exceptions.csv)

The independent sample uses 64 rows without replacement per block per pericenter bin, excluding all 1,536 prior checks. The seed sequence is (2026121327, block, bin). We compared the prior checks again and selected all 34 flagged rows. Flags include missing or changed escapers, failed exit checks, energy drift at least 1e-8 and differences from the original fine label greater than 1% of any prediction tolerance. One flag also belongs to a sampled group. The three disjoint source labels are fresh, prior and targeted. The all_alerts summary overlaps them. Equal bin weights differ from the full retained population.

Each comparison uses the [previously verified Brutus driver](phase_v1.md). We compare 96- and 144-bit solutions and escalate disagreements to 144 and 192 bits. The absolute gate requires the same pair and differences at most 1e-5 in code time, maximum position norm and maximum velocity norm. The one-percent gate instead uses 0.01 initial periods, 0.01 initial semimajor axes and 0.001 initial speed units. Error summaries condition on matched, converged exits. For the two unconfirmed cases the comparison script records missing endpoints as infinite differences. These cases have no measurable endpoint error. Reference checks are never substituted into the training labels.

## Paired learning experiment

All three training arms use the same [six-layer residual network](phase_train.py) and 766,896 parameters. Each seed (42, 73, 104) uses the same initial weights and batch order across arms. We used the fixed final epoch 60 and replayed all nine checkpoints. The validation set has 278 encounters. We report the original-domain and heavier-intruder test sets separately (453 and 124 accepted encounters). The repeated use of these test sets makes this exploratory.

- **control** predicts the Cartesian Jacobi state. The separate phase head has zero loss weight.
- **joint** adds the original independent phase supervision to the Cartesian targets.
- **elements** replaces only the six internal Cartesian outputs with log semimajor axis, three components of the unit angular momentum in the incoming orbital basis and two components of the eccentricity vector in the final plane. The latter encode eccentricity and periapsis direction without a singular angle for circular binaries. The plane basis starts at the projection of the initial binary separation. The phase head predicts cosine and sine of the separation azimuth in this basis. Phase is measured in the sense of orbital motion.

At inference we normalize the predicted normal and phase, exponentiate log semimajor axis and cap eccentricity below one. With the predicted separation direction d, angular momentum direction n, eccentricity vector e, binary mass mu and semilatus rectum p = a(1 - |e|²), the relative position is p d / (1 + e·d) and relative velocity is sqrt(mu/p) n × (e + d). We verified reconstruction on all train and evaluation states. This gives a bound binary by construction.

The **exit** variants project the outer state onto radius 20 with positive radial velocity and positive monopole escape energy. We apply the same operation to the joint baseline. A separate **energy** ablation rescales the outer speed to conserve the full Newtonian energy at the predicted geometry when an unbound solution exists. Otherwise it keeps the exit projection. The rescaled count records actual applications. This correction need not conserve angular momentum. Both corrections use only inputs and predictions.

[Scores](refined_scores.csv) · [Training histories](refined_history.csv) · [Reference substitutions](refined_limits.csv)

All full predictions use the predicted membership. Phase, semimajor axis, eccentricity and plane diagnostics select the true pair output to compare the same target. Relative semimajor-axis error conditions on bound predictions. The median Cartesian position and velocity errors use the worst of the three stars per encounter. Correct-pair identification, physical validity and all three error thresholds are jointly required for a strict pass. Substitution tests supply true phase, true elements or both to the elements_exit decoder. The predicted time, membership and outer state remain fixed. These tests require reference information and cannot serve as model scores.

## Results

![Full-state test comparison](refined_comparison.svg)

All [3,072 new checks](refined_rows.csv) met the absolute gate, as did all 1,536 previous checks. Of the 34 flagged rows, 24 met that gate, eight matched the pair and one-percent criterion only, and two had no confirmed exit. One flag overlaps the fresh group. Among 4,641 unique audited IDs there were 4,639 comparable exits, of which 4,631 met the absolute gate. The eight misses all passed when we halved the step parameter to 0.003125 and again at 0.0015625 in a [separate diagnostic](refined_outliers.csv). These targeted refinements did not enter the fits. The selected sample does not establish a full-population convergence rate.

For the same 453 original-domain test encounters, the table reports medians of three per-seed medians or counts. Strict counts are shown individually in seed order 42, 73, 104.

| Model | Correct pair | Position | Velocity | Phase (deg) | Strict |
|---|---:|---:|---:|---:|---|
| Cartesian | 418 | 1.739 | 0.4714 | 38.80 | 1, 3, 2 |
| Cartesian with phase | 421 | 1.889 | 0.4688 | 37.08 | 3, 4, 2 |
| Cartesian with phase and exit projection | 421 | 1.889 | 0.4705 | 37.08 | 3, 4, 2 |
| Elements | 423 | 1.706 | 0.4869 | 33.39 | 12, 9, 10 |
| Elements with exit projection | 423 | 1.706 | 0.4873 | 33.39 | 12, 9, 10 |
| Elements with exit and energy projections | 423 | 1.706 | 0.4956 | 33.39 | 12, 9, 12 |

The elements decoder with exit projection met the binding and escape conditions on all 453 cases, including misclassifications. Its median relative semimajor-axis error was 8.38%, compared with 51.49% for the Cartesian joint model. The median plane error fell from 45.76 to 8.36 degrees. The median velocity error increased despite more strict passes. Energy rescaling was feasible on 394–399 encounters and increased the strict count only for seed 104. On validation the elements model with exit projection passed 4, 3 and 5 of 278, compared with 4, 3 and 3 after energy rescaling. On the heavier-intruder test set both variants passed 3, 1 and 1 of 124. These results give little evidence for a consistent advantage from energy rescaling.

The elements decoder with exit projection passed 7–10 of the 291 nonexchange cases and 1–2 of the 162 exchanges. Supplying the reference phase raised total passes to 88, 91 and 95. Supplying only the other true elements yielded 13, 22 and 18 passes. With both supplied, 154, 164 and 162 passed. The effect of supplying phase was concentrated in nonexchanges. These diagnostic counts cannot be achieved without access to the reference solution. The three fits share the same encounters, so their counts should not be pooled as independent trials.

## Reproduction

Use the [phase environment and Brutus installation](phase_v1.md) and run from the project root. The original block archives, four historical ZIPs, previous prepared evaluation data and Brutus executable must be present. The new root is local/eta00625. Use a fresh output directory for a different campaign because existing blocks and completed checkpoints are reused. PowerShell commands follow.

```powershell
$env:PYTHONPATH = "$PWD/data/validation;$PWD/data/generation;$PWD/local/torchlib"
$env:CUDA_CACHE_DISABLE = "1"
python -B experiments/refined_gpu.py
python -B experiments/refined_retry.py
python -B experiments/refined_check.py
python -B experiments/refined_summary.py > experiments/refined_audit.csv
python -B experiments/refined_outliers.py > experiments/refined_outliers.csv
python -B experiments/refined_data.py
python -B experiments/refined_train.py
python -B experiments/refined_replay.py > experiments/refined_history.csv
python -B experiments/refined_score.py > experiments/refined_scores.csv
python -B experiments/refined_limits.py > experiments/refined_limits.csv
python -B experiments/refined_plot.py
```

The published manifest and row-level comparison are copies of local/eta00625/manifest.csv and local/eta00625/brutus.csv. The compact prepared training data include aligned block and row IDs. The per-block archives retain all initial attempts. Retry files preserve the extended integrations separately. The Brutus reference archive includes only converged exits and stores the corresponding original IDs.
