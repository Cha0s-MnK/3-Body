# Outgoing two-orbit approximation

Run as for orbit_frame.py with kepler_tail.py instead. Each row in [the CSV](kepler_tail.csv) counts every accepted reference in n. Exits count numerical candidates, including extrapolations beyond the deadline, which fail strict. Medians cover candidates only. Step counts omit root localization and Kepler solves. No timings are inferred.

The inner binary propagates on an ellipse while the outer hyperbola advances to 20 initial semimajor axes. The optional correction assigns the difference between the exact pairwise potential and the monopole potential at handoff to the outer kinetic energy, keeping its direction fixed. Fall back to uncorrected motion if that would bind the outer orbit. This approximation need not preserve total angular momentum. A positive outer energy at a small radius does not guarantee escape.

At eta 0.15 and radius 5, this correction raises the strict test count from 409 to 433 of 577. The full RK4 control reaches 526. At radius 12 both tail variants reach 501. A fixed early switch loses too many accurate solutions to replace direct integration. The next question is whether to switch selectively.
