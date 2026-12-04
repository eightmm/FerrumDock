//! Integer stage quotas and deterministic selection at the global MC barrier.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use fd_chem::ensemble::{LigandEnsemble, PairId, ReceptorEnsemble};

use crate::ensemble_output::StartRecord;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) enum Stage {
    Equal,
    Broad,
    Focused,
}

impl Stage {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Equal => "grid-search",
            Self::Broad => "stage1",
            Self::Focused => "stage2",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AdaptiveQuotas {
    pub(crate) starts: usize,
    pub(crate) pairs: usize,
    pub(crate) exploratory: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BroadRank {
    pub(crate) energy: f64,
    pub(crate) basin: usize,
    pub(crate) ordinal: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Decision {
    Protected,
    Ranked,
    Exploratory,
    Pruned,
    BroadMiss,
    Failed,
    Unsupported,
}

impl Decision {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Protected => "protected",
            Self::Ranked => "ranked",
            Self::Exploratory => "exploratory",
            Self::Pruned => "pruned",
            Self::BroadMiss | Self::Failed => "failed",
            Self::Unsupported => "unsupported",
        }
    }
}

pub(crate) struct PairDecision {
    pub(crate) id: PairId,
    pub(crate) receptor: usize,
    pub(crate) ligand: usize,
    pub(crate) rank: Option<BroadRank>,
    pub(crate) decision: Decision,
    pub(crate) status: Option<&'static str>,
}

impl PairDecision {
    pub(crate) fn kept(&self) -> bool {
        matches!(
            self.decision,
            Decision::Protected | Decision::Ranked | Decision::Exploratory
        )
    }

    pub(crate) fn finish(&mut self, starts: &[StartRecord]) {
        let kept = self.kept();
        let mut focused_completed = false;
        let mut failed = false;
        for start in starts
            .iter()
            .filter(|s| s.receptor_index == self.receptor && s.ligand_index == self.ligand)
        {
            if start.unsupported {
                self.status = Some("unsupported");
                return;
            }
            // Stage 1 misses remain charged and visible even when a kept
            // pair recovers a valid pose in Stage 2.
            let recoverable_miss = kept && start.stage == Stage::Broad && start.bounded_pose_miss();
            failed |= start.error.is_some() && !recoverable_miss;
            focused_completed |= start.stage == Stage::Focused
                && start.direct_evaluations == 1
                && start.error.is_none();
        }
        let status = if failed || (kept && !focused_completed) {
            "failed"
        } else if kept {
            "completed"
        } else {
            self.decision.name()
        };
        self.status = Some(status);
    }
}

pub(crate) fn select_pairs(
    starts: &[StartRecord],
    broad_starts: usize,
    receptors: &ReceptorEnsemble,
    ligands: &LigandEnsemble,
    ranks: &BTreeMap<(usize, usize), BroadRank>,
    quota: AdaptiveQuotas,
) -> Vec<PairDecision> {
    let mut observations = vec![(0, 0); receptors.members.len()];
    let mut pairs: Vec<_> = starts
        .chunks_exact(broad_starts)
        .map(|group| {
            let first = &group[0];
            let hits = group
                .iter()
                .filter(|s| s.error.is_none() && s.direct_evaluations == 1)
                .count();
            let misses = group.iter().filter(|s| s.bounded_pose_miss()).count();
            observations[first.receptor_index].0 += hits;
            observations[first.receptor_index].1 += hits + misses;
            let rank = ranks
                .get(&(first.receptor_index, first.ligand_index))
                .copied();
            let id = first.id.pair_id.clone();
            let decision = if id.receptor_member_id == receptors.reference_member_id
                && id.ligand_member_id == ligands.reference_member_id
            {
                Decision::Protected
            } else if rank.is_some() {
                Decision::Pruned
            } else if group.iter().any(|s| s.unsupported) {
                Decision::Unsupported
            } else if misses == group.len() {
                Decision::BroadMiss
            } else {
                Decision::Failed
            };
            PairDecision {
                id,
                receptor: first.receptor_index,
                ligand: first.ligand_index,
                rank,
                decision,
                status: None,
            }
        })
        .collect();
    let reference = pairs
        .iter()
        .position(|p| p.decision == Decision::Protected)
        .expect("validated reference members");
    allocate(&mut pairs, reference, &observations, quota);
    pairs
}

fn rank_order(a: Option<BroadRank>, b: Option<BroadRank>, basins: &BTreeSet<usize>) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => basins
            .contains(&a.basin)
            .cmp(&basins.contains(&b.basin))
            .then_with(|| a.energy.total_cmp(&b.energy)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn allocate(
    pairs: &mut [PairDecision],
    reference: usize,
    observations: &[(usize, usize)],
    quota: AdaptiveQuotas,
) {
    let reference_state = pairs[reference].receptor;
    let mut kept_per_state = vec![0; observations.len()];
    kept_per_state[reference_state] = 1;
    let mut remaining = vec![0; observations.len()];
    for p in pairs
        .iter()
        .filter(|p| matches!(p.decision, Decision::Pruned | Decision::BroadMiss))
    {
        remaining[p.receptor] += 1;
    }
    let mut basins = BTreeSet::new();
    if let Some(rank) = pairs[reference].rank {
        basins.insert(rank.basin);
    }
    let mut explored = BTreeSet::new();
    let mut open_seats = quota.pairs - 1;
    // Reserve distinct-state seats before returning any that stay empty
    // to the same ranked selection used for the original exploitation seats.
    for (limit, decision, reserved_states) in [
        (
            open_seats - quota.exploratory,
            Decision::Ranked,
            quota.exploratory,
        ),
        (quota.exploratory, Decision::Exploratory, 0),
        (open_seats, Decision::Ranked, 0),
    ] {
        let exploration = decision == Decision::Exploratory;
        for _ in 0..limit.min(open_seats) {
            let available_states = remaining
                .iter()
                .enumerate()
                .filter(|(r, n)| *r != reference_state && **n > 0)
                .count();
            let best = pairs
                .iter_mut()
                .filter(|p| {
                    let r = p.receptor;
                    if exploration {
                        matches!(p.decision, Decision::Pruned | Decision::BroadMiss)
                            && r != reference_state
                            && !explored.contains(&r)
                    } else {
                        // Leave a state's last eligible pair for its reserved seat.
                        p.decision == Decision::Pruned
                            && !(r != reference_state
                                && remaining[r] == 1
                                && available_states <= reserved_states)
                    }
                })
                .min_by(|a, b| {
                    let coverage = |r| (kept_per_state[r], observations[r]);
                    let representation = if exploration {
                        coverage(a.receptor).cmp(&coverage(b.receptor))
                    } else {
                        Ordering::Equal
                    };
                    representation
                        .then_with(|| rank_order(a.rank, b.rank, &basins))
                        .then_with(|| a.id.cmp(&b.id))
                });
            let Some(p) = best else { break };
            open_seats -= 1;
            kept_per_state[p.receptor] += 1;
            remaining[p.receptor] -= 1;
            if let Some(rank) = p.rank {
                basins.insert(rank.basin);
            }
            if exploration {
                explored.insert(p.receptor);
            }
            p.decision = decision;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(receptor: usize, ligand: usize, energy: f64, basin: usize) -> PairDecision {
        PairDecision {
            id: PairId {
                receptor_member_id: format!("r{receptor}"),
                ligand_member_id: format!("l{ligand}"),
            },
            receptor,
            ligand,
            rank: Some(BroadRank {
                energy,
                basin,
                ordinal: 2 * receptor + ligand,
            }),
            decision: Decision::Pruned,
            status: None,
        }
    }

    #[test]
    fn protected_and_exploratory_slots_reach_states_missed_by_broad_energy_order() {
        // In this counterexample the two best broad energies are tied in r1.
        // Only focused starts in r0/l1 and r2/l0 could recover the two deeper minima.
        let run = |reverse| {
            let mut pairs = vec![
                pair(0, 0, -8., 1),
                pair(0, 1, 20., 1),
                pair(1, 0, -10., 2),
                pair(1, 1, -10., 2),
                pair(2, 0, 6., 3),
                pair(2, 1, 7., 3),
            ];
            if reverse {
                pairs.reverse();
            }
            let reference = pairs
                .iter()
                .position(|p| (p.receptor, p.ligand) == (0, 1))
                .unwrap();
            pairs[reference].decision = Decision::Protected;
            allocate(
                &mut pairs,
                reference,
                &[(2, 2), (2, 2), (2, 2)],
                AdaptiveQuotas {
                    starts: 1,
                    pairs: 3,
                    exploratory: 1,
                },
            );
            pairs
                .into_iter()
                .filter(PairDecision::kept)
                .map(|p| ((p.receptor, p.ligand), p.decision))
                .collect::<BTreeMap<_, _>>()
        };
        let expected = BTreeMap::from([
            ((0, 1), Decision::Protected),
            ((1, 0), Decision::Ranked),
            ((2, 0), Decision::Exploratory),
        ]);
        assert_eq!(run(false), expected);
        assert_eq!(run(true), expected);
        let stage2_minima = BTreeMap::from([
            ((0, 1), -30),
            ((1, 0), -10),
            ((1, 1), -11),
            ((0, 0), -9),
            ((2, 0), -40),
        ]);
        let rank_only = [(1, 0), (1, 1), (0, 0)];
        assert_eq!(rank_only.iter().map(|p| stage2_minima[p]).min(), Some(-11));
        assert_eq!(run(false).keys().map(|p| stage2_minima[p]).min(), Some(-40));
    }

    #[test]
    fn reserve_last_eligible_state_and_prefer_new_basins_and_fewer_valid_broad_starts() {
        let mut pairs = vec![
            pair(0, 0, -10., 1),
            pair(0, 1, -9., 1),
            pair(1, 0, -8., 2),
            pair(2, 0, 3., 3),
            pair(3, 0, -7., 4),
            pair(3, 1, -6., 4),
        ];
        pairs[0].decision = Decision::Protected;
        allocate(
            &mut pairs,
            0,
            &[(2, 2), (1, 1), (1, 1), (2, 2)],
            AdaptiveQuotas {
                starts: 1,
                pairs: 4,
                exploratory: 2,
            },
        );
        assert_eq!(pairs[2].decision, Decision::Ranked);
        assert_eq!(pairs[3].decision, Decision::Exploratory);
        assert_eq!(pairs[4].decision, Decision::Exploratory);
        assert_eq!(pairs[1].decision, Decision::Pruned);

        let mut last = vec![pair(0, 0, 0., 1), pair(0, 1, 0., 1), pair(1, 0, -20., 2)];
        last[0].decision = Decision::Protected;
        allocate(
            &mut last,
            0,
            &[(2, 2), (1, 1)],
            AdaptiveQuotas {
                starts: 1,
                pairs: 3,
                exploratory: 1,
            },
        );
        assert_eq!(last[1].decision, Decision::Ranked);
        assert_eq!(last[2].decision, Decision::Exploratory);
    }

    #[test]
    fn unfillable_exploration_returns_seats_to_ranked_pairs() {
        let mut pairs = vec![
            pair(0, 0, 0., 1),
            pair(0, 1, -10., 1),
            pair(0, 2, -5., 2),
            pair(0, 3, -4., 3),
            pair(1, 0, -20., 4),
            pair(2, 0, -30., 5),
        ];
        pairs[0].decision = Decision::Protected;
        pairs[5].decision = Decision::Unsupported;
        pairs[5].rank = None;
        allocate(
            &mut pairs,
            0,
            &[(4, 4), (1, 1), (0, 0)],
            AdaptiveQuotas {
                starts: 1,
                pairs: 4,
                exploratory: 2,
            },
        );
        assert_eq!(
            pairs.iter().map(|p| p.decision).collect::<Vec<_>>(),
            [
                Decision::Protected,
                Decision::Pruned,
                Decision::Ranked,
                Decision::Ranked,
                Decision::Exploratory,
                Decision::Unsupported,
            ]
        );
    }
}
