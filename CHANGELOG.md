# Changelog

## 0.2.0

- The nucleolus is computed by linear programming; the core search uses it.
- The ESS test is correct for mixed strategies.
- No sale in a first-price auction means no revenue. Revenue equivalence compares equilibrium bids; all-pay surplus and normal-distribution optimal auctions corrected.
- Kalai-Smorodinsky and other bargaining answers no longer stop at the disagreement point; axiom checks are computed.
- `analyze` lists Pareto-optimal pure profiles; `replicator_dynamics` reports convergence only at rest.
- Bad or oversized input gives an empty, NaN or `false` answer and no longer panics or loops.
- Signature changes: `set_payoff` returns `bool`; `is_dsic` and `check_revelation_principle` take slices.
