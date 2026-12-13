# Direction, speed and binary phase

Run from the archive directory as in [the orbit experiment](orbit_frame.md) with two OpenBLAS threads, Python 3.12.16 and NumPy 2.3.5. Use component_oracles.py --geometry and factorized.py. Skip the four archive audit lines in each CSV. Running component_oracles.py without flags reproduced all six original rows.

## Reference substitutions

[Geometry results](geometry_errors.csv) use the original 256-wide network. Only n and strict refer to all accepted cases per split. All other errors and component counts condition on correct membership. Angles are medians in degrees. Speed error is the median absolute difference in outer speeds. For each isolated component, keep the other Jacobi state exact and apply the largest body mass factor as in [the component tests](diagnostics.md).

Project the predicted inner separation onto the true orbital plane. The unsigned angle to the reference radius is phase_deg. With the reference ellipse fixed, the velocity difference is the cross product of the unit angular momentum with the change in unit radius, scaled by binary mass over specific angular momentum magnitude. This isolates azimuth without fitting a time shift. Only 32/342, 39/350 and 32/352 pass this velocity test in-domain. Errors can cancel, so these counts do not bound joint passes.

## Matched output dimensions

[Paired fits](factorized.csv) use 5,388 labels and the same training schedule as [the original MLP](train_mlp.md). Use 16 outputs per pair with three logits shared across pairs, for 85,043 parameters. The control adds three zero regression targets. The alternative uses these slots for log magnitudes of inner position, inner velocity and outer velocity and replaces those three vectors by unit directions. Both normalize the outer position to radius 20. The paired networks start with identical weights. The padding changes the original output layer and loss, so this control differs from the historical baseline.

The final three error columns are conditional medians on correctly identified pairs. All joint counts use all accepted cases. We cross-check strict counts by independently subtracting the center of mass and list every passing ID. For seeds 42, 73 and 104 the in-domain strict counts are 0/0/1 for the control and 0/1/1 for separate magnitudes. All three successes are different encounters. No validation or heavy case passes. Fewer invalid orbits and lower conditional outer speed errors coexist with worse median full-state velocity error in every in-domain fit. These exploratory results on a reused test split give no reliable improvement in strict accuracy.
