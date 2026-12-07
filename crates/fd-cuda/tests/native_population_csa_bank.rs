#![deny(unsafe_code)]

#[path = "../../../device/fd-cuda-kernels/src/population_csa.rs"]
mod population_csa;

use fd_core::{Pose, Vec3};
use fd_optim::csa::{BankDecision, CsaBank, ParentSelection};
use fd_optim::mc_search::{CandidatePose, LocalTermination, Pcg64, PoseEnergy};
use fd_optim::rmsd::{direct_rmsd, RmsdMetric};
use population_csa::{
    bank_offer, select_parent, CsaBankError, CsaOffer, CsaParentSelection, CsaRank,
};

fn candidate(x: f64, search_objective: f64, key: (usize, usize, u64)) -> CandidatePose {
    let coords = Vec3::new(x, 0.0, 0.0);
    CandidatePose {
        candidate_id: key.2,
        chain_id: key.0,
        proposal_index: key.1,
        pose: Pose {
            translation: coords,
            ..Pose::identity(0)
        },
        energy: PoseEnergy {
            search_objective,
            ..PoseEnergy::default()
        },
        heavy_coords: vec![coords],
        atom_coords: vec![coords],
        local_termination: LocalTermination::GradientConverged,
        local_truncated: false,
        local_evaluations: 1,
        local_iterations: 0,
        max_box_violation_angstrom: 0.0,
        feasible: true,
    }
}

fn rank(candidate: &CandidatePose) -> CsaRank {
    CsaRank {
        search_objective: candidate.energy.search_objective,
        chain_id: candidate.chain_id as u64,
        proposal_index: candidate.proposal_index as u64,
        candidate_id: candidate.candidate_id,
    }
}

fn ranks(bank: &CsaBank) -> Vec<CsaRank> {
    bank.members().iter().map(rank).collect()
}

fn offer(cpu: &mut CsaBank, child: CandidatePose, cutoff: f64, expected: CsaOffer) {
    let distances: Vec<_> = cpu
        .members()
        .iter()
        .map(|member| direct_rmsd(&child.heavy_coords, &member.heavy_coords).unwrap())
        .collect();
    let device = bank_offer(
        &ranks(cpu),
        cpu.capacity(),
        rank(&child),
        &distances,
        cutoff,
    )
    .unwrap();
    assert_eq!(device, expected);

    let mut expected_members = cpu.members().to_vec();
    let expected_cpu = match device {
        CsaOffer::Inserted(_) => BankDecision::Inserted,
        CsaOffer::ReplacedNearest { rmsd_angstrom, .. } => {
            BankDecision::ReplacedNearest { rmsd_angstrom }
        }
        CsaOffer::ReplacedWorst(_) => BankDecision::ReplacedWorst,
        CsaOffer::Rejected => BankDecision::Rejected,
    };
    if let Some(slot) = device.slot() {
        if slot == expected_members.len() {
            expected_members.push(child.clone());
        } else {
            expected_members[slot] = child.clone();
        }
    }
    assert_eq!(cpu.offer(child, cutoff).unwrap(), expected_cpu);
    assert_eq!(cpu.members(), expected_members);
}

#[test]
fn bank_underfills_for_near_duplicates_and_uses_a_strict_cutoff() {
    let mut bank = CsaBank::new(3, RmsdMetric::DirectAtomOrder).unwrap();
    offer(
        &mut bank,
        candidate(0.0, 5.0, (0, 0, 1)),
        1.0,
        CsaOffer::Inserted(0),
    );
    offer(
        &mut bank,
        candidate(0.5, 6.0, (0, 0, 2)),
        1.0,
        CsaOffer::Rejected,
    );
    offer(
        &mut bank,
        candidate(0.5, 4.0, (0, 0, 3)),
        1.0,
        CsaOffer::ReplacedNearest {
            slot: 0,
            rmsd_angstrom: 0.5,
        },
    );
    offer(
        &mut bank,
        candidate(1.5, 8.0, (0, 0, 4)),
        1.0,
        CsaOffer::Inserted(1),
    );
    offer(
        &mut bank,
        candidate(4.0, 7.0, (0, 0, 5)),
        1.0,
        CsaOffer::Inserted(2),
    );
    offer(
        &mut bank,
        candidate(5.0, 6.0, (0, 0, 6)),
        1.0,
        CsaOffer::ReplacedWorst(1),
    );
    offer(
        &mut bank,
        candidate(9.0, 9.0, (0, 0, 7)),
        1.0,
        CsaOffer::Rejected,
    );
}

#[test]
fn nearest_distance_tie_uses_the_first_slot() {
    let mut bank = CsaBank::new(2, RmsdMetric::DirectAtomOrder).unwrap();
    offer(
        &mut bank,
        candidate(-1.0, 5.0, (0, 0, 1)),
        1.5,
        CsaOffer::Inserted(0),
    );
    offer(
        &mut bank,
        candidate(1.0, -2.0, (0, 0, 2)),
        1.5,
        CsaOffer::Inserted(1),
    );
    offer(
        &mut bank,
        candidate(0.0, 4.0, (0, 0, 3)),
        1.5,
        CsaOffer::ReplacedNearest {
            slot: 0,
            rmsd_angstrom: 1.0,
        },
    );
}

#[test]
fn rank_ties_use_stable_ids_and_worst_keeps_the_last_equal_slot() {
    let mut bank = CsaBank::new(2, RmsdMetric::DirectAtomOrder).unwrap();
    let key = (4, 4, 4);
    offer(
        &mut bank,
        candidate(0.0, 0.0, key),
        1.0,
        CsaOffer::Inserted(0),
    );
    offer(
        &mut bank,
        candidate(2.0, -0.0, key),
        1.0,
        CsaOffer::Inserted(1),
    );
    offer(
        &mut bank,
        candidate(4.0, -0.0, key),
        1.0,
        CsaOffer::Rejected,
    );
    offer(
        &mut bank,
        candidate(4.0, 0.0, (4, 4, 3)),
        1.0,
        CsaOffer::ReplacedWorst(1),
    );
    for key in [(4, 3, 9), (3, 9, 9)] {
        offer(
            &mut bank,
            candidate(4.0, -0.0, key),
            1.0,
            CsaOffer::ReplacedNearest {
                slot: 1,
                rmsd_angstrom: 0.0,
            },
        );
    }
}

fn compare_parent_round(
    bank: &mut CsaBank,
    used: &mut [bool],
    rng: &mut Pcg64,
    cpu_rng: &mut Pcg64,
    mode: ParentSelection,
    requested: usize,
) -> Vec<usize> {
    let ranks = ranks(bank);
    let mut parents = Vec::new();
    for _ in 0..requested.min(ranks.len()) {
        let mode = match mode {
            ParentSelection::LowestEnergyUnused => CsaParentSelection::LowestEnergyUnused,
            ParentSelection::RandomUnused => CsaParentSelection::RandomUnused(rng.next_u64()),
        };
        parents.push(
            select_parent(&ranks, used, &parents, mode)
                .unwrap()
                .unwrap(),
        );
    }
    assert_eq!(parents, bank.select_parents(requested, cpu_rng, mode));
    assert_eq!(rng, cpu_rng);
    let mut unique = parents.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), parents.len());
    parents
}

#[test]
fn parent_picks_follow_the_cpu_sweep_and_preserve_random_draws() {
    for mode in [
        ParentSelection::LowestEnergyUnused,
        ParentSelection::RandomUnused,
    ] {
        let mut bank = CsaBank::new(4, RmsdMetric::DirectAtomOrder).unwrap();
        for (slot, (energy, key)) in [
            (-0.0, (3, 0, 1)),
            (0.0, (0, 1, 2)),
            (0.0, (0, 1, 2)),
            (2.0, (0, 0, 0)),
        ]
        .into_iter()
        .enumerate()
        {
            offer(
                &mut bank,
                candidate(2.0 * slot as f64, energy, key),
                1.0,
                CsaOffer::Inserted(slot),
            );
        }

        let mut used = [false; 4];
        let mut rng = Pcg64::from_splitmix(47, 13);
        let mut cpu_rng = rng.clone();
        for requested in [0, 2, 3, 1, usize::MAX, 4] {
            compare_parent_round(
                &mut bank,
                &mut used,
                &mut rng,
                &mut cpu_rng,
                mode,
                requested,
            );
        }
        assert_eq!(used, [true; 4]);

        let decision = CsaOffer::ReplacedWorst(3);
        offer(&mut bank, candidate(8.0, 1.0, (0, 0, 8)), 1.0, decision);
        used[decision.slot().unwrap()] = false;
        assert_eq!(
            compare_parent_round(&mut bank, &mut used, &mut rng, &mut cpu_rng, mode, 1),
            [3]
        );
    }
}

#[test]
fn bank_distinguishes_malformed_inputs_from_rejected_offers() {
    let mut cpu = CsaBank::new(2, RmsdMetric::DirectAtomOrder).unwrap();
    offer(
        &mut cpu,
        candidate(0.0, 5.0, (0, 0, 1)),
        1.0,
        CsaOffer::Inserted(0),
    );
    offer(
        &mut cpu,
        candidate(4.0, 6.0, (0, 0, 2)),
        1.0,
        CsaOffer::Inserted(1),
    );

    let incumbents = ranks(&cpu);
    let child = candidate(0.0, 8.0, (0, 0, 3));
    let child_rank = rank(&child);
    assert_eq!(
        bank_offer(&incumbents, 2, child_rank, &[0.0], 1.0),
        Err(CsaBankError::InvalidShape)
    );
    for invalid in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
        assert_eq!(
            bank_offer(&incumbents, 2, child_rank, &[0.0, 4.0], invalid),
            Err(CsaBankError::InvalidCutoff)
        );
        assert!(cpu.offer(child.clone(), invalid).is_err());
    }
    for invalid in [f64::NAN, f64::INFINITY, -1.0] {
        assert_eq!(
            bank_offer(&incumbents, 2, child_rank, &[0.0, invalid], 1.0),
            Err(CsaBankError::InvalidDistance)
        );
    }
    let invalid = candidate(1.0, f64::NAN, (0, 0, 4));
    assert_eq!(
        bank_offer(&incumbents, 2, rank(&invalid), &[1.0, 3.0], 1.0),
        Err(CsaBankError::NonFiniteObjective)
    );
    assert!(cpu.offer(invalid, 1.0).is_err());

    assert_eq!(
        select_parent(&[], &mut [], &[], CsaParentSelection::LowestEnergyUnused),
        Ok(None)
    );
}
