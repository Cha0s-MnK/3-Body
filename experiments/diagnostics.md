# What limits full-state accuracy?

Use the same environment and four ZIPs as [the MLP pilot](train_mlp.md). Run component_oracles.py and phase_response.py separately. Both analyses deliberately access the reference state. Neither is a predictor.

## Component substitution

Use the 256-wide MLP at epoch 60 trained on all 5,388 examples. For correctly classified cases only, substitute the true outer or inner Jacobi state and retain the predicted time. Reconstruct all three bodies and rescore. The final four columns in [the results](component_oracles.csv) count strict passes without substitution, with exact outer coordinates, with exact inner coordinates and with both. The component columns test one error at a time with the other component exact. Scale the inner error by the larger binary component mass fraction and the outer error by the larger of the escaper and surviving pair mass fractions.

Among the 453 original-range cases the three seeds give 0, 1 and 0 strict passes with exact outer coordinates, versus 8, 5 and 11 with exact inner coordinates. With both exact the time and pair alone allow 180, 174 and 177 passes.

## Phase sensitivity

Keep the escaping star and the binary center of mass fixed. Advance the inner osculating ellipse by a positive time offset. The velocity error is measured in the three-body COM frame. [Results](phase_response.csv) are counterfactual sensitivities, not an empirical attribution of model errors. The zero-offset round trip checks all 577 cases. At 0.1 P0, only 164 pass the velocity threshold. Orbital recurrence makes the response nonmonotonic for individual systems.
