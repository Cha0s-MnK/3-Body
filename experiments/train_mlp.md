# Trainable MLP scaling pilot

Use the same Python environment and working directory as orbit_frame.py. Run train_mlp.py. Columns follow orbit_frame.md. All three checkpoints are reported without selecting a test optimum.

A shared backbone has two learned ReLU layers of equal width. The 42 outputs are three logits plus three sets of 13 regression targets. Optimize cross-entropy and summed unit-transition Huber losses for the true pair with Adam, batch size 256, 40 epochs at 0.001 followed by 20 at 0.00025. The full and reduced training sets differ by 1,597 Broad in-domain labels. All 18 fits and the 10, 30 and 60 epoch checkpoints use the orbit features. The 512-wide model has 296,490 trainable parameters. This is a small-data, small-model pilot.

At 60 epochs on the full training set, the median across seeds of the in-domain median position error is 8.18, 7.59 and 8.00 for widths 64, 256 and 512. Median velocity errors are 0.564, 0.593 and 0.634. Every checkpoint has zero joint strict passes. The current regression task shows no monotonic improvement across these widths. This does not determine the behavior of larger architectures trained on much larger samples.

See [all runs](train_mlp.csv). No original network checkpoint was used.