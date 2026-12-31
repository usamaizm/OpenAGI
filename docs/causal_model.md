# Provisional causal hypotheses

`CausalModel` stores a directed acyclic graph of sourced cause/effect
hypotheses. Each edge records provenance, confidence metadata, and whether
its evidence is observational, interventional, or experimental. Cycles are
rejected, and `effects_of` provides a bounded transitive graph traversal.

This is deliberately not causal discovery. The system does not infer edges
from raw data, estimate intervention effects, identify confounders, or perform
counterfactual simulation. A directed path is a stored hypothesis chain, not
proof that intervening on the first variable changes the last. Confidence is
not calibrated probability. Progress requires independent intervention
datasets and prediction scoring.
