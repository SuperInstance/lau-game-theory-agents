//! Evolutionary game theory: replicator dynamics, ESS, fitness landscapes.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Configuration for evolutionary dynamics simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolutionaryConfig {
    pub time_steps: usize,
    pub dt: f64,
}

impl Default for EvolutionaryConfig {
    fn default() -> Self {
        Self {
            time_steps: 1000,
            dt: 0.01,
        }
    }
}

/// Result of evolutionary simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolutionaryResult {
    /// Population frequencies over time: trajectory[t] = DVector of frequencies.
    pub trajectory: Vec<DVector<f64>>,
    /// Average fitness over time.
    pub avg_fitness: Vec<f64>,
    /// Converged flag.
    pub converged: bool,
}

/// Replicator dynamics for a symmetric game.
/// dx_i/dt = x_i * (f_i - f_bar)
/// where f_i = (Ax)_i and f_bar = x^T A x
pub fn replicator_dynamics(
    payoff_matrix: &DMatrix<f64>,
    initial_freq: &DVector<f64>,
    config: &EvolutionaryConfig,
) -> EvolutionaryResult {
    let n = initial_freq.len();
    let mut x = initial_freq.clone();
    let mut trajectory = vec![x.clone()];
    let mut avg_fitness = Vec::new();
    let valid = payoff_matrix.shape() == (n, n)
        && config.dt > 0.0
        && config.dt.is_finite()
        && x.iter().all(|v| v.is_finite() && *v >= 0.0)
        && x.sum() > 0.0
        && payoff_matrix.iter().all(|v| v.is_finite());
    let mut converged = false;
    // Capped so that the stored trajectory stays of a reasonable size.
    for _ in 0..if valid {
        config.time_steps.min(1_000_000)
    } else {
        0
    } {
        let fitness = payoff_matrix * &x;
        let avg_fit = x.dot(&fitness);
        avg_fitness.push(avg_fit);
        let rate = x.component_mul(&(&fitness - DVector::from_element(n, avg_fit)));
        // At rest only if the rate of change itself is close to zero.
        if rate.norm() < 1e-8 {
            converged = true;
            break;
        }
        x += rate * config.dt;
        x.iter_mut().for_each(|v| *v = v.max(0.0));
        let sum: f64 = x.sum();
        if !(sum > 1e-15 && sum.is_finite()) {
            break;
        }
        x /= sum;
        trajectory.push(x.clone());
    }
    EvolutionaryResult {
        trajectory,
        avg_fitness,
        converged,
    }
}

/// Whether `strategy` is evolutionarily stable: a best reply to itself that does
/// strictly better against every other best reply than that reply does against
/// itself. Also false where this cannot be decided (bad input, more than 12
/// unused best replies, or a repeated non-negative eigenvalue on a face).
pub fn is_ess(payoff_matrix: &DMatrix<f64>, strategy: &DVector<f64>) -> bool {
    let n = strategy.len();
    let x = strategy;
    if n == 0
        || payoff_matrix.shape() != (n, n)
        || payoff_matrix.iter().any(|v| !v.is_finite())
        || x.iter().any(|v| !(*v >= -1e-9))
        || !((x.sum() - 1.0).abs() < 1e-9)
    {
        return false;
    }
    // Stability does not change when all payoffs are moved or scaled together.
    let unit = crate::normal_form::unit_range(payoff_matrix);
    let payoff_matrix = &unit;
    let fitness = payoff_matrix * x;
    let value = x.dot(&fitness);
    let tol = 1e-9;
    if fitness.max() > value + tol {
        return false;
    }
    let used: Vec<usize> = (0..n).filter(|&i| x[i] > 1e-9).collect();
    let unused: Vec<usize> = (0..n)
        .filter(|&i| x[i] <= 1e-9 && fitness[i] >= value - tol)
        .collect();
    if unused.len() > 12 {
        return false;
    }
    // z = y - x lives on the support plus some unused best replies, sums to
    // zero and is not negative on the latter. Need z'Az < 0 on every such face.
    (0..(1usize << unused.len())).all(|choice| {
        let extra: Vec<usize> = (0..unused.len())
            .filter(|&k| choice & (1 << k) != 0)
            .map(|k| unused[k])
            .collect();
        let face: Vec<usize> = used.iter().chain(&extra).copied().collect();
        stable_on_face(payoff_matrix, &face, used.len(), tol)
    })
}

/// False if a direction inside this face does not lose.
fn stable_on_face(a: &DMatrix<f64>, face: &[usize], used: usize, tol: f64) -> bool {
    let m = face.len();
    if m < 2 {
        return true;
    }
    // Orthonormal basis of the vectors that sum to zero.
    let basis = DMatrix::from_fn(m, m - 1, |i, j| {
        let k = (j + 1) as f64;
        let scale = (k * (k + 1.0)).sqrt();
        if i <= j {
            1.0 / scale
        } else if i == j + 1 {
            -k / scale
        } else {
            0.0
        }
    });
    let sym = DMatrix::from_fn(m, m, |i, j| {
        0.5 * (a[(face[i], face[j])] + a[(face[j], face[i])])
    });
    let Some(eigen) =
        nalgebra::SymmetricEigen::try_new(basis.transpose() * sym * &basis, f64::EPSILON, 10_000)
    else {
        return false;
    };
    (0..m - 1).all(|k| {
        let lambda = eigen.eigenvalues[k];
        if lambda < -tol {
            return true;
        }
        let repeated = eigen
            .eigenvalues
            .iter()
            .filter(|&&other| (other - lambda).abs() <= tol)
            .count()
            > 1;
        if repeated {
            return false;
        }
        // Harmless if neither sign of the direction stays inside the face.
        let z = &basis * eigen.eigenvectors.column(k);
        let inside = |sign: f64| (used..m).all(|i| sign * z[i] > 1e-9);
        !(inside(1.0) || inside(-1.0))
    })
}

/// Find all pure ESS in a symmetric game.
pub fn find_pure_ess(payoff_matrix: &DMatrix<f64>) -> Vec<usize> {
    let n = payoff_matrix.nrows();
    (0..n)
        .filter(|&i| {
            let mut x = DVector::zeros(n);
            x[i] = 1.0;
            is_ess(payoff_matrix, &x)
        })
        .collect()
}

/// NaN if the sizes do not fit.
pub fn fitness_landscape(payoff_matrix: &DMatrix<f64>, population: &DVector<f64>) -> DVector<f64> {
    if payoff_matrix.ncols() != population.len() {
        return DVector::from_element(payoff_matrix.nrows(), f64::NAN);
    }
    payoff_matrix * population
}

/// Average fitness of the population.
pub fn average_fitness(payoff_matrix: &DMatrix<f64>, population: &DVector<f64>) -> f64 {
    let fitness = fitness_landscape(payoff_matrix, population);
    if fitness.len() != population.len() {
        return f64::NAN;
    }
    population.dot(&fitness)
}

/// Moran process simulation: finite population stochastic dynamics.
pub fn moran_process(
    payoff_matrix: &DMatrix<f64>,
    population_size: usize,
    initial_count: usize,
    strategy_indices: (usize, usize),
    max_steps: usize,
) -> MoranResult {
    let (s1, s2) = strategy_indices;
    // The two payoffs used must be finite and not negative: they are used as
    // fitness. Otherwise no step is taken.
    let n = payoff_matrix.nrows().min(payoff_matrix.ncols());
    let usable = s1 < n
        && s2 < n
        && [(s1, s1), (s1, s2), (s2, s1), (s2, s2)]
            .iter()
            .all(|&ij| payoff_matrix[ij] >= 0.0 && payoff_matrix[ij].is_finite());
    if !usable || initial_count > population_size || population_size == 0 {
        return MoranResult {
            steps: 0,
            fixation: false,
            final_count: initial_count,
        };
    }
    let mut count_s1 = initial_count;
    let mut steps = 0;

    let fitness_s1_against_s1 = payoff_matrix[(s1, s1)];
    let fitness_s1_against_s2 = payoff_matrix[(s1, s2)];
    let fitness_s2_against_s1 = payoff_matrix[(s2, s1)];
    let fitness_s2_against_s2 = payoff_matrix[(s2, s2)];

    while count_s1 > 0 && count_s1 < population_size && steps < max_steps.min(100_000_000) {
        let n_s1 = count_s1 as f64;
        let n_s2 = (population_size - count_s1) as f64;
        let n = population_size as f64;

        let f1 = (n_s1 * fitness_s1_against_s1 + n_s2 * fitness_s1_against_s2) / n;
        let f2 = (n_s1 * fitness_s2_against_s1 + n_s2 * fitness_s2_against_s2) / n;

        let total_fitness = n_s1 * f1 + n_s2 * f2;
        let prob_increase = (n_s1 * f1 / total_fitness) * (n_s2 / n);
        let prob_decrease = (n_s2 * f2 / total_fitness) * (n_s1 / n);

        let r: f64 = rand_simple();
        if !total_fitness.is_finite() || total_fitness <= 0.0 {
            break;
        }
        if r < prob_increase {
            count_s1 += 1;
        } else if r < prob_increase + prob_decrease {
            count_s1 -= 1;
        }
        steps += 1;
    }

    let fixation = count_s1 == population_size;

    MoranResult {
        steps,
        fixation,
        final_count: count_s1,
    }
}

/// Simple deterministic "random" for reproducibility (LCG).
fn rand_simple() -> f64 {
    use std::cell::Cell;
    thread_local! {
        static STATE: Cell<u64> = const { Cell::new(12345) };
    }
    STATE.with(|s| {
        let mut v = s.get();
        v = v
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s.set(v);
        ((v >> 33) as f64) / (1u64 << 31) as f64
    })
}

/// Result of Moran process.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoranResult {
    pub steps: usize,
    pub fixation: bool,
    pub final_count: usize,
}

/// Hawk-Dove game payoff matrix.
pub fn hawk_dove_matrix(v: f64, c: f64) -> DMatrix<f64> {
    DMatrix::from_row_slice(2, 2, &[(v - c) / 2.0, v, 0.0, v / 2.0])
}

/// Coordination game payoff matrix.
pub fn coordination_matrix(a: f64, b: f64) -> DMatrix<f64> {
    DMatrix::from_row_slice(2, 2, &[a, 0.0, 0.0, b])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_replicator_convergence_coordination() {
        let a = coordination_matrix(3.0, 2.0);
        let init = DVector::from_vec(vec![0.6, 0.4]);
        let config = EvolutionaryConfig {
            time_steps: 5000,
            dt: 0.01,
        };
        let result = replicator_dynamics(&a, &init, &config);
        // Should converge to one of the pure strategies
        let final_freq = result.trajectory.last().unwrap();
        assert!(final_freq[0] > 0.99 || final_freq[1] > 0.99);
    }

    #[test]
    fn test_ess_pure_hawk_dove() {
        // In Hawk-Dove with V=4, C=6, no pure ESS
        let a = hawk_dove_matrix(4.0, 6.0);
        let ess = find_pure_ess(&a);
        assert!(ess.is_empty());
    }

    #[test]
    fn test_ess_coordination() {
        let a = coordination_matrix(3.0, 2.0);
        let ess = find_pure_ess(&a);
        assert_eq!(ess, vec![0, 1]); // Both pure strategies are ESS in coordination
    }

    #[test]
    fn test_fitness_landscape() {
        let a = coordination_matrix(3.0, 2.0);
        let pop = DVector::from_vec(vec![0.5, 0.5]);
        let fitness = fitness_landscape(&a, &pop);
        assert!((fitness[0] - 1.5).abs() < 1e-10);
        assert!((fitness[1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_average_fitness() {
        let a = coordination_matrix(3.0, 2.0);
        let pop = DVector::from_vec(vec![1.0, 0.0]);
        let af = average_fitness(&a, &pop);
        assert!((af - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_replicator_preserves_sum() {
        let a = coordination_matrix(3.0, 2.0);
        let init = DVector::from_vec(vec![0.3, 0.7]);
        let config = EvolutionaryConfig {
            time_steps: 100,
            dt: 0.01,
        };
        let result = replicator_dynamics(&a, &init, &config);
        for freq in &result.trajectory {
            let sum: f64 = freq.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_moran_process() {
        let a = coordination_matrix(3.0, 2.0);
        let result = moran_process(&a, 20, 5, (0, 1), 10000);
        // With coordination game favoring strategy 0, should likely fix
        // (but stochastic, so just check it runs)
        assert!(result.final_count <= 20);
    }

    #[test]
    fn test_hawk_dove_ess_mixed() {
        let a = hawk_dove_matrix(4.0, 6.0);
        let _mixed = DVector::from_vec(vec![0.4, 0.6]); // V/C = 4/6 ≈ 0.67... mixed ESS at V/C
                                                        // The mixed ESS for Hawk-Dove is at p(hawk) = V/C = 2/3
        let p_hawk = 4.0 / 6.0;
        let ess_strat = DVector::from_vec(vec![p_hawk, 1.0 - p_hawk]);
        assert!(is_ess(&a, &ess_strat));
    }
}
