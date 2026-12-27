//! # lau-game-theory-agents
//!
//! Game theory for multi-agent strategic interaction — Nash equilibria,
//! mechanism design, cooperative games, and evolutionary dynamics.
//!
//! ## Modules
//! - `normal_form` — Normal form games, payoff matrices, dominance, best response
//! - `nash` — Nash equilibrium computation (support enumeration)
//! - `bayesian` — Bayesian games, incomplete information
//! - `extensive` — Extensive form games, game trees, backward induction
//! - `mechanism` — Mechanism design, VCG, incentive compatibility
//! - `cooperative` — Cooperative games, Shapley value, core, nucleolus
//! - `evolutionary` — Evolutionary game theory, replicator dynamics, ESS
//! - `auction` — Auction theory, first/second price, optimal auctions
//! - `bargaining` — Nash bargaining, Rubinstein, Kalai-Smorodinsky
//! - `agent_game` — Unified API for strategic reasoning
//!
//! # Example
//!
//! ```
//! //! Basic example for `lau-game-theory-agents`, from the README quick-start (verified as a doctest where the crate includes it).
//! #![allow(unused_variables, unused_mut)]
//!
//! use lau_game_theory_agents::{
//!     auction, bargaining, nash, AgentGame, BargainingProblem, CooperativeGame, NormalFormGame,
//! };
//!
//! fn main() {
//!     // Normal form game
//!     let game = NormalFormGame::from_arrays(2, 2, &[3.0, 0.0, 5.0, 1.0], &[3.0, 5.0, 0.0, 1.0]);
//!     let equilibria = nash::support_enumeration(&game);
//!     assert_eq!(equilibria.len(), 1);
//!
//!     // Cooperative game (Shapley value)
//!     let coop = CooperativeGame::from_fn(3, |mask| if mask.count_ones() == 3 { 1.0 } else { 0.0 });
//!     let shapley = coop.shapley_value();
//!     assert_eq!(shapley.len(), 3);
//!
//!     // Auction (Vickrey / second price)
//!     let result = auction::second_price_sealed_bid(&[10.0, 8.0, 12.0], 5.0);
//!     assert_eq!(result.payment, 10.0);
//!
//!     // Bargaining
//!     let problem = BargainingProblem::linear_frontier(100.0, [0.0, 0.0]);
//!     let sol = bargaining::nash_bargaining_solution(&problem);
//!     assert_eq!(sol, [50.0, 50.0]);
//!
//!     // Unified API
//!     let agent_game = AgentGame::normal_form(game);
//!     let analysis = agent_game.analyze();
//!     assert_eq!(analysis.n_players, 2);
//!     println!("lau-game-theory-agents basic example ok");
//! }
//! ```
//!

#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod agent_game;
pub mod auction;
pub mod bargaining;
pub mod bayesian;
pub mod cooperative;
pub mod evolutionary;
pub mod extensive;
mod lp;
// `!(a <= b)` is deliberate in places: a NaN must fail the check.

pub mod mechanism;
pub mod nash;
pub mod normal_form;

pub use agent_game::{AgentGame, GameSolution, GameType, StrategyRecommendation};
pub use auction::AuctionConfig;
pub use bargaining::BargainingProblem;
pub use cooperative::CooperativeGame;
pub use extensive::ExtensiveGame;
pub use mechanism::Mechanism;
pub use nash::NashEquilibrium;
pub use normal_form::NormalFormGame;
