#![deny(unsafe_code)]

#[allow(dead_code)]
#[path = "../../../device/fd-cuda-kernels/src/population_csa.rs"]
mod population_csa;
#[path = "../../../device/fd-cuda-kernels/src/population_csa_moves.rs"]
mod population_csa_moves;
#[allow(dead_code)]
#[path = "../../../device/fd-cuda-kernels/src/population_rng.rs"]
mod population_rng;

use fd_core::{wrap_angle_pi, EvalError, Pose, UnitQuaternion, Vec3};
use fd_optim::csa::{run_csa_search, CsaConfig, OperatorWeights, ParentSelection};
use fd_optim::mc_search::{
    CountedLocalOptResult, LocalOptConfig, LocalOptOutcome, LocalOptWork, LocalTermination,
    PoseEnergy, PoseEvaluation, PoseSearchEvaluator, SearchBoxBounds, SearchConfig, SearchError,
};
use population_csa::{CsaBankError, CsaRank};
use population_csa_moves::{CsaChildMove, CsaMoveConfig, CsaSphereSample, CsaStreams};
use std::cell::RefCell;
use std::f64::consts::PI;

struct TraceStarts {
    torsions: usize,
    batches: RefCell<Vec<Vec<Pose>>>,
}

fn initial_energy(slot: usize) -> f64 {
    (slot % 2) as f64
}

impl PoseSearchEvaluator for TraceStarts {
    fn active_torsions(&self) -> usize {
        self.torsions
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }

    fn evaluate_pose(&self, _: &Pose) -> Result<PoseEvaluation, EvalError> {
        unreachable!("the test supplies batch receipts")
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        _: &LocalOptConfig,
        _: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        let mut batches = self.batches.borrow_mut();
        let initializing = batches.is_empty();
        batches.push(starts.to_vec());
        // Freeze the pre-round poses while the reference advances its parent sweep.
        Ok(starts
            .iter()
            .enumerate()
            .map(|(slot, pose)| {
                let result = if initializing {
                    Ok(LocalOptOutcome {
                        pose: pose.clone(),
                        atom_coords: vec![pose.translation],
                        energy: PoseEnergy {
                            search_objective: initial_energy(slot),
                            ..PoseEnergy::default()
                        },
                        gradient_norm: 0.0,
                        iterations: 0,
                        evaluations: 1,
                        termination: LocalTermination::GradientConverged,
                    })
                } else {
                    Err(SearchError::Evaluation(EvalError::OutOfDomain(
                        "fixture discards children",
                    )))
                };
                CountedLocalOptResult::complete(result, LocalOptWork::joint(1))
            })
            .collect())
    }
}

fn move_config(search: &SearchConfig, csa: &CsaConfig) -> CsaMoveConfig {
    CsaMoveConfig {
        mutation_weight: csa.operator_weights.mutation,
        crossover_weight: csa.operator_weights.crossover,
        translation_probability: search.mutation_probs.translation,
        rotation_probability: search.mutation_probs.rotation,
        torsion_probability: search.mutation_probs.torsion,
        translation_step_angstrom: search.translation_step_angstrom,
        rotation_step_rad: search.rotation_step_rad,
        torsion_step_rad: search.torsion_step_rad,
    }
}

fn unit_axis(sample: CsaSphereSample) -> Vec3 {
    let factor = 2.0 * (1.0 - sample.s).sqrt();
    Vec3::new(sample.x * factor, sample.y * factor, 1.0 - 2.0 * sample.s)
}

fn apply_move(bank: &[Pose], parent: usize, child_move: CsaChildMove) -> Pose {
    let mut pose = bank[parent].clone();
    match child_move {
        CsaChildMove::Crossover { partner_slot } => {
            assert_ne!(partner_slot, parent);
            pose.torsions.clone_from(&bank[partner_slot].torsions);
        }
        CsaChildMove::Translation {
            direction,
            max_distance_angstrom,
            radial_unit,
        } => {
            pose.translation = pose.translation
                + unit_axis(direction) * (max_distance_angstrom * radial_unit.cbrt());
        }
        CsaChildMove::Rotation { axis, angle_rad } => {
            pose.orientation = UnitQuaternion::from_rotation_vector(unit_axis(axis) * angle_rad)
                .unwrap()
                .mul(pose.orientation)
                .canonicalize();
        }
        CsaChildMove::Torsion {
            torsion_slot,
            delta_rad,
        } => {
            pose.torsions[torsion_slot] =
                wrap_angle_pi(pose.torsions[torsion_slot] + delta_rad).unwrap();
        }
    }
    pose
}

fn compare_reference_trace(
    torsions: usize,
    bank_size: usize,
    mode: ParentSelection,
    weights: OperatorWeights,
) -> [bool; 4] {
    let csa = CsaConfig {
        bank_size,
        rounds: 5,
        seeds_per_round: 3,
        children_per_seed: 16,
        initial_cutoff_angstrom: 1.0,
        parent_selection: mode,
        operator_weights: weights,
        ..CsaConfig::default()
    };
    let bank: Vec<Pose> = (0..csa.bank_size)
        .map(|slot| Pose {
            translation: Vec3::new(5.0 * slot as f64, 0.0, 0.0),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(
                0.0,
                0.1 * slot as f64,
                0.2,
            ))
            .unwrap(),
            torsions: (0..torsions)
                .map(|j| PI - 0.05 * (slot + j + 1) as f64)
                .collect(),
        })
        .collect();
    let mut search =
        SearchConfig::new(SearchBoxBounds::new(Vec3::ZERO, Vec3::new(80.0, 80.0, 80.0)).unwrap());
    search.seed = 0xfedc_ba98_7654_3210;
    search.ligand_identity_hash = 0x0123_4567_89ab_cdef;
    search.initial_poses = Some(bank.clone());
    search.max_init_retries_per_chain = 0;

    let evaluator = TraceStarts {
        torsions,
        batches: RefCell::default(),
    };
    let result = run_csa_search(&evaluator, &search, &csa, None).unwrap();
    assert_eq!(result.accounting.chains_initialized, csa.bank_size);
    let batches = evaluator.batches.into_inner();
    assert_eq!(batches.len(), csa.rounds + 1);
    assert_eq!(batches[0], bank);

    let ranks: Vec<_> = (0..bank_size)
        .map(|slot| CsaRank {
            search_objective: initial_energy(slot),
            chain_id: slot as u64,
            proposal_index: 0,
            candidate_id: slot as u64 + 1,
        })
        .collect();
    let streams = CsaStreams::new(search.seed, search.ligand_identity_hash);
    let config = move_config(&search, &csa);
    let mut used = vec![false; bank_size];
    let mut selected = vec![usize::MAX; csa.seeds_per_round];
    let mut seen = [false; 4];
    for (round, reference) in batches.iter().enumerate().skip(1) {
        let count = streams
            .plan_parents(
                round as u64,
                &ranks,
                &mut used,
                mode == ParentSelection::RandomUnused,
                &mut selected,
            )
            .unwrap();
        assert_eq!(count, csa.seeds_per_round.min(bank_size));
        assert_eq!(reference.len(), count * csa.children_per_seed);
        for (parent_index, &parent) in selected[..count].iter().enumerate() {
            // Reconstruct in reverse dispatch order to exercise logical IDs.
            for child in (1..=csa.children_per_seed).rev() {
                let child_move = streams
                    .plan_child(
                        round as u64,
                        parent,
                        child as u64,
                        bank_size,
                        torsions,
                        &config,
                    )
                    .unwrap();
                let kind = match child_move {
                    CsaChildMove::Crossover { .. } => 0,
                    CsaChildMove::Translation { .. } => 1,
                    CsaChildMove::Rotation { .. } => 2,
                    CsaChildMove::Torsion { .. } => 3,
                };
                seen[kind] = true;
                assert_eq!(
                    apply_move(&bank, parent, child_move),
                    reference[parent_index * csa.children_per_seed + child - 1],
                    "round {round}, parent slot {parent}, child {child}, {child_move:?}"
                );
            }
        }
    }
    seen
}

#[test]
fn csa_proposals_match_the_cpu_for_both_parent_policies() {
    for mode in [
        ParentSelection::LowestEnergyUnused,
        ParentSelection::RandomUnused,
    ] {
        assert_eq!(
            compare_reference_trace(3, 5, mode, OperatorWeights::default()),
            [true; 4]
        );
    }
}

#[test]
fn csa_skips_the_operator_draw_when_crossover_is_unavailable() {
    let weights = OperatorWeights {
        mutation: 0.0,
        crossover: 1.0,
    };
    assert_eq!(
        compare_reference_trace(0, 5, ParentSelection::RandomUnused, weights),
        [false, true, true, false]
    );
    assert_eq!(
        compare_reference_trace(3, 1, ParentSelection::RandomUnused, weights),
        [false, true, true, true]
    );
}

#[test]
fn csa_rejects_invalid_proposal_coordinates() {
    let streams = CsaStreams::new(42, 17);
    let search =
        SearchConfig::new(SearchBoxBounds::new(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).unwrap());
    let config = move_config(&search, &CsaConfig::default());
    assert_eq!(streams.plan_child(1, 0, 1, 0, 0, &config), None);
    assert_eq!(streams.plan_child(1, 2, 1, 2, 0, &config), None);
    assert_eq!(streams.plan_child(0, 0, 1, 2, 0, &config), None);
    assert_eq!(streams.plan_child(1, 0, 0, 2, 0, &config), None);
    let mut parent = [usize::MAX];
    assert_eq!(
        streams.plan_parents(1, &[], &mut [], true, &mut parent),
        Ok(0)
    );
    assert_eq!(
        streams.plan_parents(1, &[], &mut [false], true, &mut parent),
        Err(CsaBankError::InvalidShape)
    );
    assert_eq!(parent, [usize::MAX]);
}
