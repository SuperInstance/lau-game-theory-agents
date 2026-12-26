//! Cooperative games: Shapley value, core, nucleolus.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A characteristic function cooperative game (N, v).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CooperativeGame {
    pub n_players: usize,
    /// Characteristic function: coalition -> value.
    /// Coalition represented as bitmask.
    pub characteristic_fn: HashMap<u64, f64>,
    pub player_names: Vec<String>,
}

impl CooperativeGame {
    /// Create a cooperative game from a characteristic function.
    pub fn new(n_players: usize, char_fn: HashMap<u64, f64>) -> Self {
        let names = (0..n_players).map(|i| format!("P{}", i)).collect();
        Self {
            n_players,
            characteristic_fn: char_fn,
            player_names: names,
        }
    }

    /// Tabulates `f` over all coalitions. Above 20 players nothing is
    /// tabulated and the analyses report no result.
    pub fn from_fn<F: Fn(u64) -> f64>(n_players: usize, f: F) -> Self {
        let mut char_fn = HashMap::new();
        if n_players <= MAX_PLAYERS {
            for mask in 0..(1u64 << n_players) {
                char_fn.insert(mask, f(mask));
            }
        }
        Self::new(n_players, char_fn)
    }

    /// Value of a coalition.
    pub fn value(&self, coalition: u64) -> f64 {
        self.characteristic_fn
            .get(&coalition)
            .copied()
            .unwrap_or(0.0)
    }

    /// Grand coalition value.
    pub fn grand_coalition_value(&self) -> f64 {
        if !self.usable(MAX_PLAYERS) {
            return f64::NAN;
        }
        self.value((1u64 << self.n_players) - 1)
    }

    /// At most `limit` players, a table, and only finite values.
    fn usable(&self, limit: usize) -> bool {
        (1..=limit).contains(&self.n_players)
            && !self.characteristic_fn.is_empty()
            && self.characteristic_fn.values().all(|v| v.is_finite())
    }

    /// The largest absolute value of any coalition, or 1 if all are zero.
    fn magnitude(&self) -> f64 {
        let largest = self
            .characteristic_fn
            .values()
            .fold(0.0_f64, |a, v| a.max(v.abs()));
        if largest > 0.0 {
            largest
        } else {
            1.0
        }
    }

    /// Check if a coalition S is empty.
    pub fn is_empty_coalition(&self, coalition: u64) -> bool {
        coalition == 0
    }

    /// NaN for every player if the game is too large or not finite.
    pub fn shapley_value(&self) -> Vec<f64> {
        let n = self.n_players;
        if !self.usable(MAX_PLAYERS) {
            return vec![f64::NAN; n.min(64)];
        }
        let mut shapley = vec![0.0; n];
        for (player, share) in shapley.iter_mut().enumerate() {
            let player_bit = 1u64 << player;
            for mask in 0..(1u64 << n) {
                if mask & player_bit != 0 {
                    continue;
                }
                let s_size = mask.count_ones() as usize;
                let marginal = self.value(mask | player_bit) - self.value(mask);
                let weight = factorial(s_size) * factorial(n - s_size - 1) / factorial(n);
                *share += weight * marginal;
            }
        }
        shapley
    }

    /// Check if an allocation is in the core.
    pub fn is_in_core(&self, allocation: &[f64]) -> bool {
        let n = self.n_players;
        if !self.usable(MAX_PLAYERS)
            || allocation.len() != n
            || allocation.iter().any(|a| !a.is_finite())
        {
            return false;
        }
        // Rounding grows with the size of the values.
        let slack = 1e-8 * self.magnitude().max(1.0);
        let total: f64 = allocation.iter().sum();
        if (total - self.grand_coalition_value()).abs() > slack {
            return false;
        }
        (1u64..(1u64 << n)).all(|mask| sum_over(allocation, mask) >= self.value(mask) - slack)
    }

    /// A point of the core. Above 10 players only the Shapley value is tried,
    /// so `None` then does not show that the core is empty.
    pub fn find_core_allocation(&self) -> Option<Vec<f64>> {
        // The nucleolus lies in the core whenever the core is not empty.
        let nucleolus = self.nucleolus();
        if self.is_in_core(&nucleolus) {
            return Some(nucleolus);
        }
        let shapley = self.shapley_value();
        self.is_in_core(&shapley).then_some(shapley)
    }

    /// False also when it cannot be checked (more than 16 players).
    pub fn is_superadditive(&self) -> bool {
        if !self.usable(16) {
            return false;
        }
        for s1 in 1u64..(1u64 << self.n_players) {
            // Every non-empty subset of the players outside s1.
            let rest = ((1u64 << self.n_players) - 1) & !s1;
            let mut s2 = rest;
            while s2 != 0 {
                if self.value(s1 | s2) < self.value(s1) + self.value(s2) - 1e-10 {
                    return false;
                }
                s2 = (s2 - 1) & rest;
            }
        }
        true
    }

    /// False also when it cannot be checked (more than 16 players).
    pub fn is_convex(&self) -> bool {
        let n = self.n_players;
        if !self.usable(16) {
            return false;
        }
        for s in 0u64..(1u64 << n) {
            for i in 0..n {
                for j in (i + 1)..n {
                    let (bi, bj) = (1u64 << i, 1u64 << j);
                    if s & (bi | bj) != 0 {
                        continue;
                    }
                    let alone = self.value(s | bi) - self.value(s);
                    let joined = self.value(s | bi | bj) - self.value(s | bj);
                    if joined < alone - 1e-10 {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// The nucleolus, by the sequence of linear programs that lower the largest
    /// excess, then the next largest, and so on. NaN for every player above 10
    /// players, or if there is no imputation.
    pub fn nucleolus(&self) -> Vec<f64> {
        let n = self.n_players;
        let unknown = vec![f64::NAN; n.min(64)];
        if !self.usable(10) {
            return unknown;
        }
        // Solved in units of the largest value, so that the tolerances below
        // and in the simplex method do not depend on the units of the game.
        let unit = self.magnitude();
        let value = |mask: u64| self.value(mask) / unit;
        let floor: Vec<f64> = (0..n).map(|i| value(1u64 << i)).collect();
        let grand = (1u64 << n) - 1;
        let spare = value(grand) - floor.iter().sum::<f64>();
        if spare < -1e-9 {
            return unknown;
        }
        // Coalitions with a settled payoff above the floor, and their span.
        let mut fixed = vec![(grand, spare.max(0.0))];
        let mut span = Vec::new();
        extend_span(&mut span, grand, n);
        let mut above = vec![spare.max(0.0) / n as f64; n];
        while span.len() < n {
            let open: Vec<(u64, f64)> = (1..grand)
                .filter(|&mask| !in_span(&span, mask, n))
                .map(|mask| (mask, value(mask) - sum_over(&floor, mask)))
                .collect();
            let Some((y, excess, duals)) = crate::lp::least_excess(n, &fixed, &open) else {
                return unknown;
            };
            above = y;
            // A positive dual means the constraint is tight in every optimum.
            let before = span.len();
            for (&(mask, value), dual) in open.iter().zip(duals) {
                if dual > 1e-7 {
                    fixed.push((mask, value - excess));
                    extend_span(&mut span, mask, n);
                }
            }
            if span.len() == before {
                return unknown;
            }
        }
        floor
            .iter()
            .zip(above)
            .map(|(f, y)| (f + y) * unit)
            .collect()
    }

    /// Compute the Banzhaf power index.
    pub fn banzhaf_index(&self) -> Vec<f64> {
        let n = self.n_players;
        if !self.usable(MAX_PLAYERS) {
            return vec![f64::NAN; n.min(64)];
        }
        let mut swings = vec![0.0; n];
        for mask in 0..(1u64 << n) {
            for (i, swing) in swings.iter_mut().enumerate() {
                if mask & (1u64 << i) == 0 {
                    *swing += self.value(mask | (1u64 << i)) - self.value(mask);
                }
            }
        }
        let total: f64 = swings.iter().sum();
        if total.abs() < 1e-12 {
            return vec![0.0; n];
        }
        swings.iter().map(|s| s / total).collect()
    }
}

fn factorial(n: usize) -> f64 {
    let mut result = 1.0;
    for i in 2..=n {
        result *= i as f64;
    }
    result
}

/// Simple voting game: coalition wins if total votes >= quota.
pub fn voting_game(weights: &[f64], quota: f64) -> CooperativeGame {
    let n = weights.len();
    CooperativeGame::from_fn(n, |mask| {
        let total: f64 = (0..n)
            .filter(|&i| mask & (1u64 << i) != 0)
            .map(|i| weights[i])
            .sum();
        if total >= quota {
            1.0
        } else {
            0.0
        }
    })
}

/// Glove game: left gloves and right gloves, value = min(lefts, rights).
pub fn glove_game(n_left: usize, n_right: usize) -> CooperativeGame {
    let n = n_left + n_right;
    CooperativeGame::from_fn(n, |mask| {
        let lefts = (0..n_left).filter(|&i| mask & (1u64 << i) != 0).count() as f64;
        let rights = (n_left..n).filter(|&i| mask & (1u64 << i) != 0).count() as f64;
        lefts.min(rights)
    })
}

const MAX_PLAYERS: usize = 20;

fn sum_over(x: &[f64], mask: u64) -> f64 {
    (0..x.len())
        .filter(|&i| mask & (1u64 << i) != 0)
        .map(|i| x[i])
        .sum()
}

/// The part of the coalition's indicator vector outside the span.
fn residual(span: &[Vec<f64>], mask: u64, n: usize) -> Vec<f64> {
    let mut v: Vec<f64> = (0..n).map(|i| ((mask >> i) & 1) as f64).collect();
    for basis in span {
        let dot: f64 = v.iter().zip(basis).map(|(a, b)| a * b).sum();
        v.iter_mut().zip(basis).for_each(|(a, b)| *a -= dot * b);
    }
    v
}

fn in_span(span: &[Vec<f64>], mask: u64, n: usize) -> bool {
    residual(span, mask, n).iter().all(|x| x.abs() < 1e-9)
}

fn extend_span(span: &mut Vec<Vec<f64>>, mask: u64, n: usize) {
    let v = residual(span, mask, n);
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-9 {
        span.push(v.iter().map(|x| x / norm).collect());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_game() -> CooperativeGame {
        let mut char_fn = HashMap::new();
        char_fn.insert(0b000, 0.0);
        char_fn.insert(0b001, 1.0);
        char_fn.insert(0b010, 2.0);
        char_fn.insert(0b011, 4.0);
        char_fn.insert(0b100, 3.0);
        char_fn.insert(0b101, 5.0);
        char_fn.insert(0b110, 6.0);
        char_fn.insert(0b111, 10.0);
        CooperativeGame::new(3, char_fn)
    }

    #[test]
    fn test_shapley_value() {
        let game = simple_game();
        let sv = game.shapley_value();
        // Sum should equal grand coalition value
        let sum: f64 = sv.iter().sum();
        assert!((sum - 10.0).abs() < 1e-8);
    }

    #[test]
    fn test_shapley_symmetry() {
        // Symmetric game: all players equal
        let game = CooperativeGame::from_fn(3, |mask| mask.count_ones() as f64 * 2.0);
        let sv = game.shapley_value();
        assert!((sv[0] - sv[1]).abs() < 1e-10);
        assert!((sv[1] - sv[2]).abs() < 1e-10);
    }

    #[test]
    fn test_core_check() {
        let game = simple_game();
        // (1, 2, 3) sums to 6, not 10 -> not efficient
        assert!(!game.is_in_core(&[1.0, 2.0, 3.0]));
    }

    #[test]
    fn test_superadditive() {
        let game = simple_game();
        assert!(game.is_superadditive());
    }

    #[test]
    fn test_voting_game_banzhaf() {
        let game = voting_game(&[50.0, 30.0, 20.0], 60.0);
        let bz = game.banzhaf_index();
        assert!(bz[0] >= bz[1]); // Largest player has most power
        assert!(bz[0] >= bz[2]);
    }

    #[test]
    fn test_glove_game() {
        let game = glove_game(1, 2);
        let sv = game.shapley_value();
        let sum: f64 = sv.iter().sum();
        assert!((sum - 1.0).abs() < 1e-8); // Value is min(1,2)=1
    }

    #[test]
    fn test_grand_coalition() {
        let game = simple_game();
        assert!((game.grand_coalition_value() - 10.0).abs() < 1e-8);
    }

    #[test]
    fn test_nucleolus() {
        let game = simple_game();
        let nuc = game.nucleolus();
        let sum: f64 = nuc.iter().sum();
        assert!((sum - 10.0).abs() < 1e-6);
    }

    #[test]
    fn test_find_core_allocation() {
        let game = simple_game();
        if let Some(alloc) = game.find_core_allocation() {
            assert!(game.is_in_core(&alloc));
        }
    }
}
