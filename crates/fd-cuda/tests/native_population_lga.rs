#![deny(unsafe_code)]

#[path = "../../../device/fd-cuda-kernels/src/population_lga.rs"]
mod population_lga;

use fd_core::{wrap_angle_pi, UnitQuaternion, Vec3};
use fd_optim::lga::LgaConfig;
use fd_optim::mc_search::{derive_stream_rng, RngPhase};
use population_lga::{
    compare_fitness, crossover_root, crossover_torsion, score_branch, tournament, ScoreBranch,
};
use std::cmp::Ordering;
use std::f64::consts::PI;

#[test]
fn tournament_matches_cpu_fitness_and_selection_stream() {
    // Entries are in CPU fitness order. Both signed zeros fall through to the ID.
    let population = [
        (true, -0.0_f64, (1, 2, 3)),
        (true, 0.0, (1, 2, 4)),
        (true, 1.0, (0, 0, 1)),
        (false, -9.0, (0, 0, 2)),
        (false, -8.0, (0, 0, 3)),
    ];
    let rank = |left: usize, right: usize| {
        let (_, lhs_energy, lhs_ids) = population[left];
        let (_, rhs_energy, rhs_ids) = population[right];
        (lhs_energy + 0.0)
            .total_cmp(&(rhs_energy + 0.0))
            .then_with(|| lhs_ids.cmp(&rhs_ids))
    };
    let cpu_fitness = |left: usize, right: usize| {
        population[right]
            .0
            .cmp(&population[left].0)
            .then_with(|| rank(left, right))
    };
    let device_fitness = |left: usize, right: usize| {
        compare_fitness(population[left].0, population[right].0, || {
            rank(left, right)
        })
    };

    for left in 0..population.len() {
        for right in 0..population.len() {
            assert_eq!(device_fitness(left, right), cpu_fitness(left, right));
        }
    }

    for seed in 0..32 {
        let mut cpu_rng = derive_stream_rng(seed, 42, 1, RngPhase::MoveSelection, 2, 0);
        let mut device_rng = cpu_rng.clone();
        for _ in 0..2 {
            let cpu_winner = (0..3)
                .map(|_| cpu_rng.next_u64() as usize % population.len())
                .min_by(|&left, &right| cpu_fitness(left, right));
            let device_winner = tournament(
                population.len(),
                3,
                || device_rng.next_u64(),
                device_fitness,
            );
            assert_eq!(device_winner, cpu_winner);
        }
        assert_eq!(device_rng.next_u64(), cpu_rng.next_u64());
    }
}

#[test]
fn tournament_uses_full_words_retains_first_tie_and_draws_when_underfilled() {
    let words = [1_u64 << 32, 2, 0, u64::MAX];
    let mut words = words.into_iter();
    assert_eq!(
        tournament(3, 4, || words.next().unwrap(), |_, _| Ordering::Equal),
        Some(1)
    );
    assert_eq!(words.next(), None);

    let mut calls = 0;
    assert_eq!(
        tournament(
            1,
            3,
            || {
                calls += 1;
                42
            },
            |_, _| Ordering::Equal,
        ),
        Some(0)
    );
    assert_eq!(calls, 3);

    let unexpected_word = || panic!("empty tournament consumed a draw");
    assert_eq!(
        tournament(0, 3, unexpected_word, |_, _| Ordering::Equal),
        None
    );
    assert_eq!(
        tournament(3, 0, unexpected_word, |_, _| Ordering::Equal),
        None
    );
}

#[test]
fn root_crossover_matches_cpu_translation_and_shortest_hemisphere() {
    let left_translation = Vec3::new(1.0, -2.0, 4.0);
    let right_translation = Vec3::new(5.0, 6.0, -4.0);
    let left = UnitQuaternion::new_normalized(1.0, 4.0, 1.0, 0.0).unwrap();
    let right = UnitQuaternion::new_normalized(1.0, -4.0, 0.0, 1.0).unwrap();
    let opposite = left.as_array().map(|component| -component);

    for right in [opposite, right.as_array(), [0.0, 0.0, 0.0, 1.0]] {
        for draw in [0.0, 0.25, 0.5, 0.75] {
            let expected_translation = left_translation * (1.0 - draw) + right_translation * draw;
            let a = left.as_array();
            let right_sign = if a.iter().zip(right).map(|(x, y)| x * y).sum::<f64>() < 0.0 {
                -1.0
            } else {
                1.0
            };
            let expected_blend =
                core::array::from_fn(|i| (1.0 - draw) * a[i] + draw * (right_sign * right[i]));
            let (translation, quaternion) = crossover_root(
                [left_translation.x, left_translation.y, left_translation.z],
                a,
                [
                    right_translation.x,
                    right_translation.y,
                    right_translation.z,
                ],
                right,
                draw,
            );
            assert_eq!(
                translation,
                [
                    expected_translation.x,
                    expected_translation.y,
                    expected_translation.z,
                ]
            );
            assert_eq!(quaternion, expected_blend);
            if right == opposite {
                let [w, x, y, z] = quaternion;
                assert_eq!(UnitQuaternion::new_normalized(w, x, y, z).unwrap(), left);
            } else if right == [0.0, 0.0, 0.0, 1.0] {
                assert_eq!(quaternion[3], draw);
            }
        }
    }
}

#[test]
fn torsion_crossover_matches_cpu_at_wrap_and_half_turn_boundaries() {
    for (left, right) in [
        (PI - 0.125, -PI + 0.125),
        (-PI + 0.125, PI - 0.125),
        (PI, -PI),
        (-PI, PI),
        (0.0, PI),
        (0.0, -PI),
        (0.0, -0.0),
    ] {
        for draw in [0.0, 0.25, 0.5, 0.75] {
            let expected = wrap_angle_pi(left + draw * wrap_angle_pi(right - left).unwrap())
                .unwrap()
                .to_bits();
            assert_eq!(
                crossover_torsion(left, right, draw).unwrap().to_bits(),
                expected
            );
        }
    }
    assert_eq!(crossover_torsion(PI - 0.125, -PI + 0.125, 0.5), Some(PI));
    assert_eq!(crossover_torsion(0.0, -PI, 0.5), Some(PI * 0.5));
    assert_eq!(crossover_torsion(f64::MAX, -f64::MAX, 0.5), None);
    assert_eq!(crossover_torsion(0.0, f64::NAN, 0.5), None);
}

#[test]
fn score_branch_matches_cpu_strict_rate_comparison() {
    let rate = LgaConfig::default().local_search_rate;
    assert_eq!(rate, 0.25);
    let draws = [
        0.0,
        f64::from_bits(rate.to_bits() - 1),
        rate,
        f64::from_bits(rate.to_bits() + 1),
        f64::from_bits(1.0_f64.to_bits() - 1),
    ];
    for rate in [0.0, rate, 1.0] {
        for draw in draws {
            assert_eq!(
                score_branch(draw, rate) == ScoreBranch::LocalSearch,
                draw < rate
            );
        }
    }
    assert_eq!(score_branch(rate, rate), ScoreBranch::ValueOnly);
}
