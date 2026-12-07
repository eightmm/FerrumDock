//! Allocation-free LGA decisions for the device population controller.

use core::cmp::Ordering;
use core::f64::consts::{PI, TAU};

/// Compare fitness using the caller's objective and stable candidate ID order.
pub fn compare_fitness(
    left_feasible: bool,
    right_feasible: bool,
    compare_rank: impl FnOnce() -> Ordering,
) -> Ordering {
    right_feasible.cmp(&left_feasible).then_with(compare_rank)
}

/// Draw with replacement from the current population in fitness-sorted order.
/// An underfilled population still consumes every tournament draw.
pub fn tournament(
    population_len: usize,
    draw_count: usize,
    mut next_word: impl FnMut() -> u64,
    mut compare: impl FnMut(usize, usize) -> Ordering,
) -> Option<usize> {
    if population_len == 0 || draw_count == 0 {
        return None;
    }

    let mut winner = (next_word() % population_len as u64) as usize;
    for _ in 1..draw_count {
        let contender = (next_word() % population_len as u64) as usize;
        if compare(contender, winner).is_lt() {
            winner = contender;
        }
    }
    Some(winner)
}

/// Blend translation and quaternion with the same draw. The quaternion is in
/// (w, x, y, z) order and needs normalization and canonicalization before use.
pub fn crossover_root(
    left_translation: [f64; 3],
    left_quaternion: [f64; 4],
    right_translation: [f64; 3],
    mut right_quaternion: [f64; 4],
    draw: f64,
) -> ([f64; 3], [f64; 4]) {
    let dot: f64 = left_quaternion
        .iter()
        .zip(&right_quaternion)
        .map(|(left, right)| left * right)
        .sum();
    if dot < 0.0 {
        right_quaternion = right_quaternion.map(|value| -value);
    }
    let left_weight = 1.0 - draw;
    let translation =
        core::array::from_fn(|i| left_weight * left_translation[i] + draw * right_translation[i]);
    let quaternion =
        core::array::from_fn(|i| left_weight * left_quaternion[i] + draw * right_quaternion[i]);
    (translation, quaternion)
}

pub(crate) fn wrap_angle(angle: f64) -> Option<f64> {
    if !angle.is_finite() {
        return None;
    }
    let angle = angle % TAU;
    Some(if angle <= -PI {
        angle + TAU
    } else if angle > PI {
        angle - TAU
    } else {
        angle
    })
}

/// Blend one torsion along the shortest periodic arc using its own draw.
/// An exact half-turn difference takes the positive arc.
pub fn crossover_torsion(left: f64, right: f64, draw: f64) -> Option<f64> {
    let difference = wrap_angle(right - left)?;
    wrap_angle(left + draw * difference)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScoreBranch {
    ValueOnly,
    LocalSearch,
}

/// Route one start using a unit draw and the validated local-search rate.
pub fn score_branch(draw: f64, local_search_rate: f64) -> ScoreBranch {
    if draw < local_search_rate {
        ScoreBranch::LocalSearch
    } else {
        ScoreBranch::ValueOnly
    }
}
