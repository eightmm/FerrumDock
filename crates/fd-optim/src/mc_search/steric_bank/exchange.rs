//! Exchange schedule independent of scoring, RNG and walker state.
use super::WIDTH;

/// Left endpoints of disjoint adjacent edges, alternating across sweeps.
pub(super) fn edges(round: usize) -> impl Iterator<Item = usize> {
    (round % 2..WIDTH - 1).step_by(2)
}

/// Keep one call for the walker after charging the destination cross score.
pub(super) fn eligible(initialized: bool, phase_remaining: usize) -> bool {
    initialized && phase_remaining > 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternating_edges_and_phase_reserve() {
        for round in [0, 6] {
            assert!(edges(round).eq([0, 2]));
            assert!(edges(round + 1).eq([1]));
        }
        assert!(eligible(true, 2));
        assert!(!eligible(false, 2));
        assert!(!eligible(true, 1));
        assert!(!eligible(true, 0));
    }
}
