use lau_game_theory_agents::auction::*;
use lau_game_theory_agents::bargaining::*;
use lau_game_theory_agents::cooperative::*;
use lau_game_theory_agents::evolutionary::*;
use nalgebra::{dmatrix, dvector};

fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-7, "{got:?} != {want:?}");
    }
}

#[test]
fn nucleolus_of_known_games() {
    close(&glove_game(1, 2).nucleolus(), &[1.0, 0.0, 0.0]);
    // Three-player games with v(i) = 0: the Talmud's estate of 200 against
    // claims 100, 200, 300 divides as (50, 75, 75) (Aumann and Maschler, 1985).
    let claims = [100.0, 200.0, 300.0];
    let bankruptcy = CooperativeGame::from_fn(3, |mask| {
        let outside: f64 = (0..3)
            .filter(|i| mask & (1 << i) == 0)
            .map(|i| claims[i])
            .sum();
        f64::max(200.0 - outside, 0.0)
    });
    close(&bankruptcy.nucleolus(), &[50.0, 75.0, 75.0]);
}

#[test]
fn hawk_dove_mixture_is_stable() {
    let m = hawk_dove_matrix(2.0, 4.0);
    assert!(is_ess(&m, &dvector![0.5, 0.5]));
    assert!(!is_ess(&m, &dvector![1.0, 0.0]));
    // All payoffs equal: nothing is stable.
    assert!(!is_ess(&dmatrix![1.0, 1.0; 1.0, 1.0], &dvector![0.5, 0.5]));
}

#[test]
fn no_sale_means_no_revenue() {
    let r = first_price_sealed_bid(&[1.0, 2.0], 5.0);
    assert!(r.winner.is_none());
    assert_eq!((r.payment, r.revenue), (0.0, 0.0));
}

#[test]
fn kalai_smorodinsky_leaves_the_disagreement_point() {
    let p = BargainingProblem::new([0.0, 0.0], vec![[0.0, 0.0], [4.0, 4.0], [8.0, 0.0]]);
    assert_eq!(kalai_smorodinsky_solution(&p), [4.0, 4.0]);
}

#[test]
fn first_price_revenue_uses_equilibrium_bids() {
    let r = revenue_equivalence_check(&[0.9, 0.3]);
    close(
        &[r.first_price_revenue, r.second_price_revenue],
        &[0.45, 0.3],
    );
}
