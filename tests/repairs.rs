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

#[test]
fn equilibria_do_not_depend_on_the_units_of_the_payoffs() {
    use lau_game_theory_agents::nash::{support_enumeration, verify_nash};
    use lau_game_theory_agents::normal_form::NormalFormGame;
    for scale in [1e-12, 1.0, 1e12] {
        // Matching pennies, shifted: the only equilibrium is half and half.
        let a = [3.0, 1.0, 1.0, 3.0].map(|v| v * scale);
        let b = [1.0, 3.0, 3.0, 1.0].map(|v| v * scale);
        let game = NormalFormGame::from_arrays(2, 2, &a, &b);
        let found = support_enumeration(&game);
        assert_eq!(found.len(), 1, "scale {scale}");
        for s in &found[0].strategies {
            close(s.as_slice(), &[0.5, 0.5]);
        }
        assert!((found[0].expected_payoffs[0] / scale - 2.0).abs() < 1e-9);
        assert!(verify_nash(&game, &found[0]));
        let mut pure = found[0].clone();
        pure.strategies = vec![dvector![1.0, 0.0], dvector![1.0, 0.0]];
        assert!(!verify_nash(&game, &pure), "scale {scale}");
        assert!(is_ess(
            &(hawk_dove_matrix(2.0, 4.0) * scale),
            &dvector![0.5, 0.5]
        ));
    }
}

#[test]
fn nucleolus_of_a_game_in_large_units() {
    let v = [0.0, 6.0, 9.0, 4.0, 0.0, 16.0, 10.0, 18.0];
    let game = CooperativeGame::from_fn(3, |mask| v[mask as usize] * 1e9);
    let share: Vec<f64> = game.nucleolus().iter().map(|x| x / 1e9).collect();
    close(&share, &[7.0, 9.0, 2.0]);
}

#[test]
fn dutch_auction_bids_allow_for_the_reserve() {
    // Two bidders, values uniform on [0, 1], reserve 1/2: b(v) = v/2 + 1/(8v).
    let r = dutch_auction(&[0.8, 0.3], 0.5);
    assert_eq!(r.winner, Some(0));
    close(&[r.payment], &[0.4 + 0.25 / 1.6]);
    // A single bidder pays the reserve.
    close(&[dutch_auction(&[0.9], 0.5).payment], &[0.5]);
}
