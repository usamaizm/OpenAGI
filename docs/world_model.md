# Evidence-indexed world state

The `WorldModel` stores relational claims as subject/relation/object triples
with source, timestamp, and a confidence value. Claims are append-only: if two
sources disagree about a relation, both claims remain available and
`conflicts_for(subject, relation)` returns the disagreement pairs.

The agent can retrieve relevant claims into its reasoning context. These are
presented as sourced claims, not ground truth; confidence is metadata, not a
calibrated probability. A model must inspect sources and resolve contradictions
with additional evidence rather than silently selecting the newest claim.

This component is a persistent relational fact store. It is not yet a learned
causal model, simulator, predictive dynamics model, or general perception
system. Its usefulness must be tested on held-out entity/relation queries and
contradiction-resolution tasks.
