//! Proving-ground harness for `lau-game-theory-agents`: runs the README quick-start workload
//! 10 times, asserting its checks every iteration, and prints a deterministic
//! iteration count plus measured wall time. Same count on every machine;
//! elapsed time is the measured part. See docs/THOR-PROVING-GROUND.md.
#![allow(unused_variables, unused_mut)]

use lau_game_theory_agents::{
    auction, bargaining, nash, AgentGame, BargainingProblem, CooperativeGame, NormalFormGame,
};

fn main() {
    let iterations: u64 = 10;
    let start = std::time::Instant::now();
    let mut count_checksum: u64 = 0;
    for i in 0..iterations {
        count_checksum += i + 1;
        // Normal form game
        let game = NormalFormGame::from_arrays(2, 2, &[3.0, 0.0, 5.0, 1.0], &[3.0, 5.0, 0.0, 1.0]);
        let equilibria = nash::support_enumeration(&game);
        assert_eq!(equilibria.len(), 1);

        // Cooperative game (Shapley value)
        let coop =
            CooperativeGame::from_fn(3, |mask| if mask.count_ones() == 3 { 1.0 } else { 0.0 });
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
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "proving_ground crate=lau-game-theory-agents iterations={iterations} count_checksum={count_checksum} elapsed_ms={elapsed_ms:.3}"
    );
}
