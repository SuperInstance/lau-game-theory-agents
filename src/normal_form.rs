//! Normal form games: payoff matrices, dominance, best response analysis.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use std::fmt;

/// A normal-form (strategic-form) game for N players.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NormalFormGame {
    /// Number of players.
    pub n_players: usize,
    /// Number of strategies per player.
    pub n_strategies: Vec<usize>,
    /// Payoff tensors: payoffs[player] is a matrix where rows are joint-strategy profiles.
    /// Stored as flat matrices for simplicity. For 2-player games, payoffs[p] is n_strat x n_strat.
    pub payoffs: Vec<DMatrix<f64>>,
    /// Strategy labels per player.
    pub strategy_labels: Vec<Vec<String>>,
}

impl NormalFormGame {
    /// Matrices of different shapes make a game of NaN payoffs, which has no
    /// equilibria and verifies none.
    pub fn two_player(row_payoffs: DMatrix<f64>, col_payoffs: DMatrix<f64>) -> Self {
        let (n_row, n_col) = row_payoffs.shape();
        let (row_payoffs, col_payoffs) = if col_payoffs.shape() == (n_row, n_col) {
            (row_payoffs, col_payoffs)
        } else {
            let unknown = DMatrix::from_element(n_row, n_col, f64::NAN);
            (unknown.clone(), unknown)
        };
        Self {
            n_players: 2,
            n_strategies: vec![n_row, n_col],
            payoffs: vec![row_payoffs, col_payoffs],
            strategy_labels: vec![
                (0..n_row).map(|i| format!("R{i}")).collect(),
                (0..n_col).map(|j| format!("C{j}")).collect(),
            ],
        }
    }

    /// A side above 1000 strategies gives an empty game; arrays of the wrong
    /// length give NaN payoffs.
    pub fn from_arrays(
        n_row: usize,
        n_col: usize,
        row_payoffs: &[f64],
        col_payoffs: &[f64],
    ) -> Self {
        let (n_row, n_col) = if n_row > 1000 || n_col > 1000 {
            (0, 0)
        } else {
            (n_row, n_col)
        };
        let matrix = |data: &[f64]| {
            if data.len() == n_row * n_col {
                DMatrix::from_row_slice(n_row, n_col, data)
            } else {
                DMatrix::from_element(n_row, n_col, f64::NAN)
            }
        };
        Self::two_player(matrix(row_payoffs), matrix(col_payoffs))
    }

    /// A two-player game with matching, finite payoff matrices.
    pub fn is_valid(&self) -> bool {
        self.n_players == 2
            && self.n_strategies.len() == 2
            && self.payoffs.len() == 2
            && self.n_strategies.iter().all(|&n| n > 0)
            && self.payoffs.iter().all(|p| {
                p.shape() == (self.n_strategies[0], self.n_strategies[1])
                    && p.iter().all(|v| v.is_finite())
            })
    }

    /// The same game with each player's payoffs moved and scaled onto
    /// [0, 1]. Equilibria are unchanged, and fixed tolerances then mean the
    /// same whatever units the payoffs were given in.
    pub(crate) fn normalised(&self) -> Self {
        let mut game = self.clone();
        game.payoffs.iter_mut().for_each(|p| *p = unit_range(p));
        game
    }

    /// Classic Prisoner's Dilemma.
    pub fn prisoners_dilemma() -> Self {
        Self::from_arrays(
            2,
            2,
            &[3.0, 0.0, 5.0, 1.0], // player 1
            &[3.0, 5.0, 0.0, 1.0], // player 2
        )
    }

    /// Matching Pennies.
    pub fn matching_pennies() -> Self {
        Self::from_arrays(2, 2, &[1.0, -1.0, -1.0, 1.0], &[-1.0, 1.0, 1.0, -1.0])
    }

    /// Battle of the Sexes.
    pub fn battle_of_the_sexes() -> Self {
        Self::from_arrays(2, 2, &[3.0, 0.0, 0.0, 2.0], &[2.0, 0.0, 0.0, 3.0])
    }

    /// Stag Hunt.
    pub fn stag_hunt() -> Self {
        Self::from_arrays(2, 2, &[4.0, 0.0, 3.0, 2.0], &[4.0, 3.0, 0.0, 2.0])
    }

    /// Chicken (Hawk-Dove).
    pub fn chicken() -> Self {
        Self::from_arrays(2, 2, &[0.0, -1.0, 3.0, -5.0], &[0.0, 3.0, -1.0, -5.0])
    }

    /// Rock-Paper-Scissors.
    pub fn rock_paper_scissors() -> Self {
        Self::from_arrays(
            3,
            3,
            &[0.0, -1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 1.0, 0.0],
            &[0.0, 1.0, -1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 0.0],
        )
    }

    /// NaN for a player or profile that does not exist, or a game that is not
    /// for two players.
    pub fn payoff(&self, player: usize, strategies: &[usize]) -> f64 {
        match (self.payoffs.get(player), strategies) {
            (Some(p), &[i, j]) if self.n_players == 2 => p.get((i, j)).copied().unwrap_or(f64::NAN),
            _ => f64::NAN,
        }
    }

    /// Check if strategy `s` for `player` is strictly dominated.
    pub fn is_strictly_dominated(&self, player: usize, s: usize) -> bool {
        let n_strats = self.n_strategies.get(player).copied().unwrap_or(0);
        (0..n_strats).any(|other| other != s && self.strictly_dominates(player, other, s))
    }

    /// Check if strategy `s1` strictly dominates `s2` for `player`.
    pub fn strictly_dominates(&self, player: usize, s1: usize, s2: usize) -> bool {
        if !self.is_valid() || player > 1 {
            return false;
        }
        let own = self.n_strategies[player];
        if s1 >= own || s2 >= own {
            return false;
        }
        (0..self.n_strategies[1 - player]).all(|opp| {
            let at = |s: usize| if player == 0 { [s, opp] } else { [opp, s] };
            self.payoff(player, &at(s1)) > self.payoff(player, &at(s2))
        })
    }

    /// Find all strictly dominated strategies for a player.
    pub fn dominated_strategies(&self, player: usize) -> Vec<usize> {
        (0..self.n_strategies.get(player).copied().unwrap_or(0))
            .filter(|&s| self.is_strictly_dominated(player, s))
            .collect()
    }

    /// Empty if the game or the mixed strategy does not fit.
    pub fn best_responses(&self, player: usize, opponent_mixed: &DVector<f64>) -> Vec<usize> {
        if !self.is_valid() || player > 1 || opponent_mixed.len() != self.n_strategies[1 - player] {
            return vec![];
        }
        let expected: Vec<f64> = (0..self.n_strategies[player])
            .map(|s| {
                opponent_mixed
                    .iter()
                    .enumerate()
                    .map(|(opp, &prob)| {
                        let profile = if player == 0 { [s, opp] } else { [opp, s] };
                        prob * self.payoff(player, &profile)
                    })
                    .sum()
            })
            .collect();
        let max_val = expected.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        expected
            .iter()
            .enumerate()
            .filter(|(_, &v)| (v - max_val).abs() < 1e-10)
            .map(|(i, _)| i)
            .collect()
    }

    /// Nothing is eliminated from a game that is not valid.
    pub fn iesds(&self) -> Vec<Vec<usize>> {
        let mut surviving: Vec<Vec<usize>> = self
            .n_strategies
            .iter()
            .map(|&n| (0..n.min(1000)).collect())
            .collect();
        let mut changed = self.is_valid();
        while changed {
            changed = false;
            for player in 0..2 {
                let dominated: Vec<usize> = surviving[player]
                    .iter()
                    .copied()
                    .filter(|&s| {
                        surviving[player].iter().any(|&other| {
                            other != s
                                && surviving[1 - player].iter().all(|&opp| {
                                    let at = |x: usize| {
                                        if player == 0 {
                                            [x, opp]
                                        } else {
                                            [opp, x]
                                        }
                                    };
                                    self.payoff(player, &at(other)) > self.payoff(player, &at(s))
                                })
                        })
                    })
                    .collect();
                if !dominated.is_empty() {
                    surviving[player].retain(|s| !dominated.contains(s));
                    changed = true;
                }
            }
        }
        surviving
    }

    /// NaN if the game, the player or the strategies do not fit.
    pub fn expected_payoff(&self, player: usize, mixed: &[DVector<f64>]) -> f64 {
        if !self.is_valid()
            || player > 1
            || mixed.len() != 2
            || mixed[0].len() != self.n_strategies[0]
            || mixed[1].len() != self.n_strategies[1]
        {
            return f64::NAN;
        }
        mixed[0].dot(&(&self.payoffs[player] * &mixed[1]))
    }
}

/// A finite matrix moved and scaled onto [0, 1]; all zeros if it is constant.
pub(crate) fn unit_range(m: &DMatrix<f64>) -> DMatrix<f64> {
    let (low, high) = (m.min(), m.max());
    // Halved first, so that the span of huge values does not overflow.
    let span = high / 2.0 - low / 2.0;
    if span > 0.0 {
        m.map(|v| (v / 2.0 - low / 2.0) / span)
    } else {
        m.map(|_| 0.0)
    }
}

impl fmt::Display for NormalFormGame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.n_players != 2 {
            return write!(f, "Multi-player game ({} players)", self.n_players);
        }
        let (nr, nc) = (self.n_strategies[0], self.n_strategies[1]);
        writeln!(f, "2-Player Normal Form Game ({}×{})\n", nr, nc)?;
        for i in 0..nr {
            for j in 0..nc {
                write!(
                    f,
                    "({:.1},{:.1}) ",
                    self.payoffs[0][(i, j)],
                    self.payoffs[1][(i, j)]
                )?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prisoners_dilemma_payoffs() {
        let g = NormalFormGame::prisoners_dilemma();
        assert_eq!(g.payoff(0, &[0, 0]), 3.0); // Both cooperate
        assert_eq!(g.payoff(0, &[1, 0]), 5.0); // P1 defects, P2 cooperates
        assert_eq!(g.payoff(1, &[0, 1]), 5.0); // P2 defects, P1 cooperates
        assert_eq!(g.payoff(0, &[1, 1]), 1.0); // Both defect
    }

    #[test]
    fn test_strict_dominance() {
        let g = NormalFormGame::prisoners_dilemma();
        assert!(g.is_strictly_dominated(0, 0)); // Cooperate is dominated by Defect
        assert!(!g.is_strictly_dominated(0, 1)); // Defect is not dominated
    }

    #[test]
    fn test_best_response() {
        let g = NormalFormGame::prisoners_dilemma();
        let opp_mixed = DVector::from_vec(vec![0.5, 0.5]);
        let br = g.best_responses(0, &opp_mixed);
        assert_eq!(br, vec![1]); // Always best to defect
    }

    #[test]
    fn test_iesds() {
        let g = NormalFormGame::prisoners_dilemma();
        let surviving = g.iesds();
        assert_eq!(surviving[0], vec![1]); // Only defect survives
        assert_eq!(surviving[1], vec![1]);
    }

    #[test]
    fn test_matching_pennies_no_dominance() {
        let g = NormalFormGame::matching_pennies();
        assert!(g.dominated_strategies(0).is_empty());
        assert!(g.dominated_strategies(1).is_empty());
    }

    #[test]
    fn test_expected_payoff() {
        let g = NormalFormGame::prisoners_dilemma();
        let mixed = vec![
            DVector::from_vec(vec![0.0, 1.0]),
            DVector::from_vec(vec![0.0, 1.0]),
        ];
        let val = g.expected_payoff(0, &mixed);
        assert!((val - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_game_display() {
        let g = NormalFormGame::prisoners_dilemma();
        let s = format!("{}", g);
        assert!(s.contains("2-Player"));
    }

    #[test]
    fn test_rock_paper_scissors() {
        let g = NormalFormGame::rock_paper_scissors();
        assert_eq!(g.n_strategies[0], 3);
        assert_eq!(g.payoff(0, &[0, 1]), -1.0); // Rock vs Paper
        assert_eq!(g.payoff(0, &[0, 2]), 1.0); // Rock vs Scissors
    }
}
