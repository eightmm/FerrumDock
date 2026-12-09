#![deny(unsafe_code)]

#[path = "../../../device/fd-cuda-kernels/src/ferrum_mc_bank.rs"]
mod ferrum_mc_bank;

use fd_core::Vec3;
use fd_optim::rmsd::{cluster_top_k, ClusteringConfig, DiversePoseCandidate, RmsdMetric};
use ferrum_mc_bank::{replay_bank, BankConfig, BankError, BankResult, CandidateRef, Emission};

#[derive(Clone)]
struct HostCandidate {
    reference: CandidateRef,
    chain: usize,
    proposal: usize,
    objective: f64,
    coords: Vec<Vec3>,
}

impl DiversePoseCandidate for HostCandidate {
    fn sort_energy(&self) -> f64 {
        self.objective
    }

    fn heavy_coords(&self) -> &[Vec3] {
        &self.coords
    }

    fn tie_break_key(&self) -> (usize, usize, u64) {
        (self.chain, self.proposal, self.reference.candidate_id)
    }
}

fn emitted(objective: f64, feasible: bool) -> Emission {
    Emission {
        objective,
        feasible,
        attempted: true,
        eligible: true,
    }
}

fn reference(
    config: BankConfig,
    rows: &[Emission],
    coordinates: &[[f64; 3]],
) -> (Vec<u64>, Vec<CandidateRef>, usize) {
    let mut ids = vec![0; rows.len()];
    let mut pool = Vec::new();
    let mut next = 1;
    let mut prune_count = 0;
    let capacity = config.modes.max(64);
    let mut selection = ClusteringConfig {
        rmsd_cutoff: 2.0,
        max_modes: capacity,
        energy_window: None,
        metric: RmsdMetric::DirectAtomOrder,
    };
    for (round, cohort) in rows.chunks_exact(config.chains).enumerate() {
        for (chain, offer) in cohort.iter().enumerate() {
            let row = round * config.chains + chain;
            let coords = &coordinates[row * config.heavy_atoms..(row + 1) * config.heavy_atoms];
            if !offer.attempted
                || !offer.eligible
                || !offer.objective.is_finite()
                || coords.iter().flatten().any(|v| !v.is_finite())
            {
                continue;
            }
            ids[row] = next;
            next += 1;
            if offer.feasible {
                pool.push(HostCandidate {
                    reference: CandidateRef {
                        receipt_index: row,
                        candidate_id: ids[row],
                    },
                    chain,
                    proposal: round.saturating_sub(config.init_attempts - 1),
                    objective: offer.objective,
                    coords: coords.iter().map(|&[x, y, z]| Vec3::new(x, y, z)).collect(),
                });
            }
        }
        if round >= config.init_attempts
            && cohort.iter().any(|offer| offer.attempted)
            && pool.len() > 4 * capacity
        {
            pool = cluster_top_k(&pool, &selection).unwrap();
            prune_count += 1;
        }
    }
    selection.max_modes = config.modes;
    let ranked = cluster_top_k(&pool, &selection)
        .unwrap()
        .into_iter()
        .map(|item| item.reference)
        .collect();
    (ids, ranked, prune_count)
}

fn replay(
    config: BankConfig,
    rows: &[Emission],
    coordinates: &[[f64; 3]],
) -> Result<(BankResult, Vec<u64>, Vec<CandidateRef>), BankError> {
    let spans = config.spans()?;
    let mut ids = vec![0; spans.receipts];
    let mut pool = vec![CandidateRef::default(); spans.pool];
    let mut ranked = vec![CandidateRef::default(); spans.ranked];
    let mut output = vec![CandidateRef::default(); spans.output];
    let result = replay_bank(
        config,
        rows,
        coordinates,
        &mut ids,
        &mut pool,
        &mut ranked,
        &mut output,
    )?;
    output.truncate(result.output_len);
    Ok((result, ids, output))
}

#[test]
fn replay_matches_cpu_order_cutoff_ids_and_infeasible_best() {
    let config = BankConfig {
        chains: 4,
        init_attempts: 2,
        proposals_per_chain: 1,
        heavy_atoms: 2,
        modes: 9,
    };
    let empty = Emission::default();
    let rows = [
        emitted(-0.0, true),
        empty,
        emitted(-30.0, false),
        emitted(-0.0, true),
        empty,
        emitted(0.0, true),
        empty,
        empty,
        emitted(0.0, true),
        emitted(2.0, true),
        emitted(f64::NAN, true),
        emitted(0.0, true),
    ];
    let coords: Vec<_> = [
        0.0,
        7.0,
        8.0,
        1.99,
        7.0,
        2.0,
        8.0,
        9.0,
        4.0,
        f64::NAN,
        6.0,
        10.0,
    ]
    .into_iter()
    .flat_map(|x| [[x, 0.0, 0.0], [x, 5.0, 0.0]])
    .collect();
    let (result, ids, ranked) = replay(config, &rows, &coords).unwrap();
    let (host_ids, host_ranks, _) = reference(config, &rows, &coords);
    assert_eq!(ids, host_ids);
    assert_eq!(ranked, host_ranks);
    assert_eq!(result.best.unwrap().receipt_index, 2);
    assert_eq!(ids, vec![1, 0, 2, 3, 0, 4, 0, 0, 5, 0, 0, 6]);
    assert_eq!(result.next_candidate_id, 7);
    assert!(ranked.iter().any(|r| r.receipt_index == 5));
    assert!(!ranked.iter().any(|r| r.receipt_index == 3));
}

#[test]
fn replay_matches_cpu_on_strict_rolling_threshold_and_multiple_prunes() {
    let config = BankConfig {
        chains: 128,
        init_attempts: 1,
        proposals_per_chain: 6,
        heavy_atoms: 1,
        modes: 9,
    };
    let spans = config.spans().unwrap();
    assert_eq!(spans.pool, 4 * 64 + 128);
    let coords: Vec<_> = (0..spans.receipts)
        .map(|r| [r as f64 * 2.01, 0.0, 0.0])
        .collect();
    let rows: Vec<_> = (0..spans.receipts)
        .map(|r| emitted(((r * 73) % 107) as f64, true))
        .collect();
    let (_, ids, ranks) = replay(config, &rows, &coords).unwrap();
    let (host_ids, host_ranks, prunes) = reference(config, &rows, &coords);
    assert_eq!(prunes, 3);
    assert_eq!(ids, host_ids);
    assert_eq!(ranks, host_ranks);

    // An early prune at equality removes chain 64 before round 1 ends.
    // Later offers cluster with the retained prefix but would let that chain
    // survive the host's first actual prune at round 2.
    let config = BankConfig {
        modes: 64,
        ..config
    };
    let mut rows = vec![Emission::default(); spans.receipts];
    let mut coords = vec![[0.0; 3]; spans.coordinates];
    for i in 0..257 {
        rows[i] = emitted(i as f64, true);
        coords[i] = [i as f64 * 3.0, 0.0, 0.0];
    }
    rows[256] = emitted(-1.0, true);
    coords[256] = [4.5, 0.0, 0.0];
    let (_, _, ranks) = replay(config, &rows, &coords).unwrap();
    let (_, host_ranks, prunes) = reference(config, &rows, &coords);
    assert_eq!(prunes, 1);
    assert_eq!(ranks, host_ranks);
    assert!(ranks.iter().any(|r| r.receipt_index == 64));
}

#[test]
fn replay_holds_a_wide_initialization_and_first_proposal_before_pruning() {
    let config = BankConfig {
        chains: 257,
        init_attempts: 5,
        proposals_per_chain: 1,
        heavy_atoms: 1,
        modes: 9,
    };
    let spans = config.spans().unwrap();
    assert_eq!(spans.pool, 514);
    let mut rows = vec![Emission::default(); spans.receipts];
    for chain in 0..config.chains {
        rows[chain] = emitted(chain as f64, true);
        rows[5 * config.chains + chain] = emitted(-(chain as f64), true);
    }
    let coords: Vec<_> = (0..spans.receipts)
        .map(|row| [row as f64 * 3.0, 0.0, 0.0])
        .collect();
    let (result, ids, ranks) = replay(config, &rows, &coords).unwrap();
    let (host_ids, host_ranks, prunes) = reference(config, &rows, &coords);
    assert_eq!(prunes, 1);
    assert_eq!(result.next_candidate_id, 515);
    assert_eq!(ids, host_ids);
    assert_eq!(ranks, host_ranks);
}

#[test]
fn replay_checks_workspace_shape_overflow_and_receipt_order() {
    let config = BankConfig {
        chains: 1,
        init_attempts: 2,
        proposals_per_chain: 1,
        heavy_atoms: 1,
        modes: 1,
    };
    assert_eq!(
        (BankConfig {
            chains: usize::MAX,
            ..config
        })
        .spans(),
        Err(BankError::Overflow)
    );
    assert_eq!(
        (BankConfig {
            heavy_atoms: usize::MAX,
            ..config
        })
        .spans(),
        Err(BankError::Overflow)
    );
    assert_eq!(
        (BankConfig { modes: 0, ..config }).spans(),
        Err(BankError::Shape)
    );
    let empty = Emission::default();
    let valid = emitted(0.0, true);
    let xyz = [[0.0; 3]; 3];
    assert_eq!(replay(config, &[valid, empty], &xyz), Err(BankError::Shape));
    assert_eq!(
        replay(config, &[valid, valid, empty], &xyz),
        Err(BankError::DuplicateInitialization)
    );
    assert_eq!(
        replay(config, &[empty, empty, valid], &xyz),
        Err(BankError::ProposalWithoutInitialization)
    );
    assert_eq!(
        replay_bank(
            config,
            &[valid, empty, valid],
            &xyz,
            &mut [0; 3],
            &mut [CandidateRef::default(); 2],
            &mut [CandidateRef::default(); 3],
            &mut [CandidateRef::default(); 1]
        ),
        Err(BankError::Shape)
    );
}

#[test]
fn replay_rejects_overflowed_rmsd_instead_of_accepting_the_pair() {
    let config = BankConfig {
        chains: 2,
        init_attempts: 1,
        proposals_per_chain: 0,
        heavy_atoms: 1,
        modes: 2,
    };
    let rows = [emitted(0.0, true); 2];
    let coords = [[1.0e308, 0.0, 0.0], [-1.0e308, 0.0, 0.0]];
    assert_eq!(
        replay(config, &rows, &coords),
        Err(BankError::NonfiniteDistance)
    );
}
