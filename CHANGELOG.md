# Changelog

## 0.2.1

- `support_enumeration`, `verify_nash`, `is_ess`, `nucleolus` and `is_in_core` give the same answer whatever units the payoffs are in. Very small payoffs gave false equilibria, and very large ones lost equilibria or the nucleolus.
- `dutch_auction` with a reserve uses the bid that allows for it, so a bidder who values the item above the reserve buys.
- A first-price bid equal to the reserve now wins, as in the second-price auction.

## 0.2.0

- The nucleolus is computed by linear programming; the core search uses it.
- The ESS test is correct for mixed strategies.
- No sale in a first-price auction means no revenue. Revenue equivalence compares equilibrium bids; all-pay surplus and normal-distribution optimal auctions corrected.
- Kalai-Smorodinsky and other bargaining answers no longer stop at the disagreement point; axiom checks are computed.
- `analyze` lists Pareto-optimal pure profiles; `replicator_dynamics` reports convergence only at rest.
- Bad or oversized input gives an empty, NaN or `false` answer and no longer panics or loops.
- Signature changes: `set_payoff` returns `bool`; `is_dsic` and `check_revelation_principle` take slices.
