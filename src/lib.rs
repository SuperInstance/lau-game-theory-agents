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
