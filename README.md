# lau-game-theory-agents

> Strategic reasoning for agents: Nash equilibria, mechanism design, auctions, bargaining, and evolutionary dynamics

## What This Does

This crate implements game theory for multi-agent strategic interaction. It covers normal form games, extensive form games (game trees with backward induction), Nash equilibrium computation, cooperative games (Shapley value, core, nucleolus), Bayesian games (incomplete information), mechanism design (VCG), auction theory, bargaining solutions, and evolutionary dynamics (replicator dynamics, ESS).

## The Key Idea

When agents share an environment, they need to reason about *each other*. Game theory provides the math: payoff matrices encode incentives, Nash equilibria identify stable outcomes where no agent wants to deviate, mechanism design lets you engineer the rules so selfish agents produce good outcomes, and evolutionary dynamics model how strategies evolve over time. This crate puts all of that in one place with a unified `AgentGame` API.

## Install

```toml
[dependencies]
lau-game-theory-agents = { git = "https://github.com/SuperInstance/lau-game-theory-agents" }
```

## Quick Start

```rust
use lau_game_theory_agents::{auction, bargaining, nash, AgentGame, BargainingProblem, CooperativeGame, NormalFormGame};

fn main() {
    // Normal form game
    let game = NormalFormGame::from_arrays(2, 2, &[3.0, 0.0, 5.0, 1.0], &[3.0, 5.0, 0.0, 1.0]);
    let equilibria = nash::support_enumeration(&game);
    assert_eq!(equilibria.len(), 1);

    // Cooperative game (Shapley value)
    let coop = CooperativeGame::from_fn(3, |mask| if mask.count_ones() == 3 { 1.0 } else { 0.0 });
    let shapley = coop.shapley_value();
    assert_eq!(shapley.len(), 3);

    // Auction (Vickrey / second price)
    let result = auction::second_price_sealed_bid(&[10.0, 8.0, 12.0], 5.0);
    assert_eq!(result.payment, 10.0);

    // Bargaining
    let problem = BargainingProblem::linear_frontier(100.0, [0.0, 0.0]);
    let sol = bargaining::nash_bargaining_solution(&problem);
    assert_eq!(sol, [50.0, 50.0]);

    // Unified API
    let agent_game = AgentGame::normal_form(game);
    let analysis = agent_game.analyze();
    assert_eq!(analysis.n_players, 2);
}
```

## API Reference

### `normal_form` — NormalFormGame, payoff matrices, dominance, best response, Pareto optimality
### `nash` — NashEquilibrium, support_enumeration()
### `extensive` — GameNode (Terminal/Decision/Chance), backward induction, subgame perfection
### `cooperative` — CooperativeGame, shapley_value(), find_core_allocation(), nucleolus()
### `bayesian` — BayesianGame, Harsanyi transformation, pure Bayesian equilibria
### `mechanism` — Mechanism, VCG, efficient_allocation(), incentive compatibility
### `auction` — first_price_sealed_bid(), second_price_sealed_bid(), revenue equivalence
### `bargaining` — nash_bargaining_solution(), kalai_smorodinsky_solution(), rubinstein_bargaining()
### `evolutionary` — replicator_dynamics(), ESS check, fitness landscapes
### `agent_game` — AgentGame unified API, StrategicAnalysis, StrategyRecommendation

## How It Works

- **Nash Equilibria**: Support enumeration — try all support sets, solve complementarity conditions.
- **Shapley Value**: Average marginal contribution over all permutations.
- **VCG**: Charge each agent the externality they impose on others.
- **Replicator Dynamics**: dxᵢ/dt = xᵢ(fᵢ − f̄) where fᵢ = (Ax)ᵢ.

## Limits

Empty, NaN or `false` can also mean "not computed":

- Support enumeration takes at most 20 strategies in total, and in degenerate games may not list every equilibrium.
- The nucleolus takes at most 10 players; Shapley and Banzhaf 20; superadditivity and convexity checks 16.
- `is_dsic` searches a fixed set of misreports. `true` is not a proof.
- Backward induction needs perfect information.

## Testing

80 tests covering all game types, equilibrium computation, mechanism design, and evolutionary dynamics.

## Links

- API docs: https://docs.rs/lau-game-theory-agents
- crates.io: https://crates.io/crates/lau-game-theory-agents
- Sibling crate: [lau-hodge-theory](https://crates.io/crates/lau-hodge-theory)
- Sibling crate: [lau-algebraic-geometry](https://crates.io/crates/lau-algebraic-geometry)
- Sibling crate: [lau-category-theory](https://crates.io/crates/lau-category-theory)
- Sibling crate: [lau-dg-algebra](https://crates.io/crates/lau-dg-algebra)

## License

MIT
