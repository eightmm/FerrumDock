#![deny(unsafe_code)]

use fd_cuda::coop_dispatch::{
    select_execution_mapping, verify_cooperative_reduction_f32, verify_vec3_reduction_f32,
    CoopWorkloadSpec, DeviceLaunchProfile, ExecutionMapping,
};
use fd_cuda::resident_mc::{
    BoundedMcChunkConfig, BoundedMcChunkDriver, CandidateArchiveRing, LocalOptWorkspaceBounds,
    McCancellationFlag, McChainTermination, McMutationConfig, McPoseSnapshot, McProposalMinimizer,
    ProposalMinimizeOutcome, ResidentMcChainState,
};
use fd_cuda::{CudaError, CudaLocalOptimizerVariant, LocalOptPoseF32, LocalOptTermination};

#[test]
fn mapping_dispatch_responds_to_complexity_batch_and_optimizer() {
    let device = DeviceLaunchProfile::default();

    // Small rigid-like ligand at huge saturating batch (65_536 poses across 64 SMs) -> ThreadPerPose
    let small_huge =
        CoopWorkloadSpec::new(14, 2, 6, 65_536, CudaLocalOptimizerVariant::Opt00Bfgs).unwrap();
    let plan_small = select_execution_mapping(small_huge, device).unwrap();
    assert_eq!(plan_small.selected, ExecutionMapping::ThreadPerPose);
    assert!(plan_small.selected_metrics.estimated_occupancy > 0.25);
    assert!(
        plan_small.selected_metrics.grid_dim_x * plan_small.selected_metrics.poses_per_block
            >= small_huge.pose_batch_size
    );

    // Same small ligand at tiny batch -> cooperative mapping to saturate SMs
    let small_tiny =
        CoopWorkloadSpec::new(14, 2, 6, 8, CudaLocalOptimizerVariant::Opt00Bfgs).unwrap();
    let plan_tiny = select_execution_mapping(small_tiny, device).unwrap();
    assert_ne!(plan_tiny.selected, ExecutionMapping::ThreadPerPose);

    // Moderate flexible ligand -> WarpPerPose
    let medium =
        CoopWorkloadSpec::new(42, 8, 96, 128, CudaLocalOptimizerVariant::Opt01Lbfgs).unwrap();
    let plan_med = select_execution_mapping(medium, device).unwrap();
    assert_eq!(plan_med.selected, ExecutionMapping::WarpPerPose);

    // Complex macro-ligand -> BlockPerPose
    let complex =
        CoopWorkloadSpec::new(130, 22, 420, 64, CudaLocalOptimizerVariant::Opt00Bfgs).unwrap();
    let plan_complex = select_execution_mapping(complex, device).unwrap();
    assert_eq!(plan_complex.selected, ExecutionMapping::BlockPerPose);
    assert!(plan_complex.selected_metrics.dynamic_shared_bytes > 0);

    // Optimizer sensitivity at borderline dimension (opt_dim = 12) on a saturating batch:
    // Dense BFGS O(dim^2) local state shifts out of ThreadPerPose while lightweight ADADELTA stays ThreadPerPose.
    let borderline_bfgs =
        CoopWorkloadSpec::new(16, 6, 14, 65_536, CudaLocalOptimizerVariant::Opt00Bfgs).unwrap();
    let borderline_ada =
        CoopWorkloadSpec::new(16, 6, 14, 65_536, CudaLocalOptimizerVariant::Opt03Adadelta).unwrap();
    let plan_bfgs = select_execution_mapping(borderline_bfgs, device).unwrap();
    let plan_ada = select_execution_mapping(borderline_ada, device).unwrap();
    assert_ne!(plan_bfgs.selected, ExecutionMapping::ThreadPerPose);
    assert_eq!(plan_ada.selected, ExecutionMapping::ThreadPerPose);
    assert!(plan_bfgs.per_pose_aux_floats > plan_ada.per_pose_aux_floats);

    // Invalid opt_dim != 6 + active_torsion_count is rejected.
    let bad_dim = CoopWorkloadSpec {
        opt_dim: 7,
        ..small_huge
    };
    assert!(matches!(
        select_execution_mapping(bad_dim, device),
        Err(CudaError::InvalidInput(_))
    ));
}

#[test]
fn cooperative_reduction_matches_serial_within_fp32_tolerance() {
    for len in [1usize, 17, 33, 129, 513] {
        let scalars: Vec<f32> = (0..len)
            .map(|i| {
                let x = (i as f32 + 1.0) * 0.137;
                if i % 3 == 0 {
                    -0.42 * x.sin()
                } else {
                    0.31 * x.cos() + 0.05
                }
            })
            .collect();

        for block_dim_x in [64u32, 128, 256] {
            let report =
                verify_cooperative_reduction_f32(&scalars, block_dim_x, 1e-5, 1e-5).unwrap();
            assert!(
                report.within_tolerance,
                "len={len} block={block_dim_x}: {report:?}"
            );
            assert!(report.max_abs_diff_vs_fp64 < 5e-4);
        }
    }

    let vecs: Vec<[f32; 3]> = (0..97)
        .map(|i| {
            let t = i as f32 * 0.25;
            [t.sin() * 1.3, -t.cos() * 0.9, ((i % 7) as f32 - 3.0) * 0.2]
        })
        .collect();
    let vec_reports = verify_vec3_reduction_f32(&vecs, 128, 1e-5, 1e-5).unwrap();
    assert!(vec_reports.iter().all(|r| r.within_tolerance));

    assert!(matches!(
        verify_cooperative_reduction_f32(&[1.0, f32::NAN], 128, 1e-5, 1e-5),
        Err(CudaError::InvalidInput(_))
    ));
}

struct DeterministicLandscapeMinimizer {
    fail_on_proposal: Option<u64>,
}

impl McProposalMinimizer for DeterministicLandscapeMinimizer {
    fn minimize_proposal(
        &mut self,
        _chain_id: u32,
        proposal_index: u64,
        candidate_pose: &LocalOptPoseF32,
        bounds: &LocalOptWorkspaceBounds,
        reserved_eval_budget: u32,
    ) -> Result<ProposalMinimizeOutcome, CudaError> {
        let evals = reserved_eval_budget.min(6);
        let iters = evals.saturating_sub(1);
        if self.fail_on_proposal == Some(proposal_index) {
            return Ok(ProposalMinimizeOutcome {
                pose: candidate_pose.clone(),
                heavy_atom_coords: vec![candidate_pose.translation],
                inter_energy: 0.0,
                intra_energy: 0.0,
                box_penalty: 0.0,
                total_energy: 0.0,
                gradient_norm: 1.0,
                max_box_violation: 0.0,
                iterations: iters,
                evaluations: evals,
                energy_only_evaluations: 0,
                line_search_steps: evals,
                termination: LocalOptTermination::LineSearchFailed,
            });
        }

        // Pull pose slightly toward a harmonic minimum at [1, -1, 0.5] and 0 torsions.
        let mut out = candidate_pose.clone();
        let target = [1.0f32, -1.0, 0.5];
        for (c, t) in out.translation.iter_mut().zip(target) {
            *c += 0.35 * (t - *c);
        }
        for ang in &mut out.torsions {
            *ang *= 0.7;
        }
        let d2: f32 = out
            .translation
            .iter()
            .zip(target)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let tor_e: f32 = out.torsions.iter().map(|a| 0.1 * a * a).sum();
        let inter = -8.0 + 0.4 * d2;
        let intra = 0.2 + tor_e;
        let max_v = (out.translation[0].abs() - 4.0).max(0.0);
        let box_pen = 5.0 * max_v * max_v;

        let term = if evals < bounds.max_evaluations_per_proposal {
            LocalOptTermination::MaximumEvaluations
        } else {
            LocalOptTermination::GradientConverged
        };

        Ok(ProposalMinimizeOutcome {
            heavy_atom_coords: vec![out.translation],
            pose: out,
            inter_energy: inter,
            intra_energy: intra,
            box_penalty: box_pen,
            total_energy: inter + intra + box_pen,
            gradient_norm: 1e-4,
            max_box_violation: max_v,
            iterations: iters,
            evaluations: evals,
            energy_only_evaluations: 0,
            line_search_steps: evals.saturating_mul(2),
            termination: term,
        })
    }
}

fn build_chains(num_chains: u32, max_evals_per_proposal: u32) -> Vec<ResidentMcChainState> {
    let bounds = LocalOptWorkspaceBounds::new(
        28,
        3,
        24,
        12,
        20,
        max_evals_per_proposal,
        16,
        7,
        CudaLocalOptimizerVariant::Opt01Lbfgs,
        num_chains.max(1),
    )
    .unwrap();
    assert!(bounds.per_chain_device_bytes > 0);

    (0..num_chains)
        .map(|chain_id| {
            let pose = LocalOptPoseF32 {
                translation: [chain_id as f32 * 0.4, -0.5, 0.25],
                orientation: [1.0, 0.0, 0.0, 0.0],
                torsions: vec![0.2, -0.3, 0.1],
            };
            let init_coord = pose.translation;
            let snap = McPoseSnapshot::from_evaluated(
                pose,
                -5.0,
                0.3,
                0.0,
                -4.7,
                1e-4,
                0.0,
                1e-4,
                0,
                Some(LocalOptTermination::GradientConverged),
            )
            .unwrap()
            .with_heavy_atom_coords(vec![init_coord])
            .unwrap();
            let archive = CandidateArchiveRing::new(8, 0.35, Some(5.0)).unwrap();
            ResidentMcChainState::new(
                chain_id,
                snap,
                2026,
                0xdead_beef_cafe_0001,
                McMutationConfig::default(),
                bounds,
                archive,
            )
            .unwrap()
        })
        .collect()
}

#[test]
fn chunked_checkpoint_resume_matches_unchunked_accounting_exactly() {
    let total_proposals = 9u64;
    let total_evals = 60u64;
    let max_evals_per_proposal = 8u32;

    // 1. Monotonic unchunked reference run.
    let unchunked_cfg = BoundedMcChunkConfig {
        max_proposals_per_chunk: total_proposals as u32,
        max_evals_per_chunk: total_evals as u32,
        total_proposals_per_chain: total_proposals,
        total_evals_per_chain: total_evals,
        max_consecutive_local_failures: 0,
        check_cancel_between_proposals: true,
    };
    let mut unchunked =
        BoundedMcChunkDriver::new(unchunked_cfg, build_chains(3, max_evals_per_proposal)).unwrap();
    let mut min_a = DeterministicLandscapeMinimizer {
        fail_on_proposal: Some(4),
    };
    let outcomes_a = unchunked
        .run_all(&mut min_a, &McCancellationFlag::new())
        .unwrap();
    assert_eq!(outcomes_a.len(), 1);
    assert!(unchunked.all_done());

    // 2. Bounded small chunks (2 proposals / 14 evals per chunk) with mid-run checkpoint & resume.
    let chunked_cfg = BoundedMcChunkConfig {
        max_proposals_per_chunk: 2,
        max_evals_per_chunk: 14,
        total_proposals_per_chain: total_proposals,
        total_evals_per_chain: total_evals,
        max_consecutive_local_failures: 0,
        check_cancel_between_proposals: true,
    };
    let mut part1 =
        BoundedMcChunkDriver::new(chunked_cfg, build_chains(3, max_evals_per_proposal)).unwrap();
    let mut min_b = DeterministicLandscapeMinimizer {
        fail_on_proposal: Some(4),
    };
    let cancel_b = McCancellationFlag::new();
    let c0 = part1.step_chunk(&mut min_b, &cancel_b).unwrap();
    let c1 = part1.step_chunk(&mut min_b, &cancel_b).unwrap();
    assert!(!c0.all_done && !c1.all_done);

    let checkpoint = part1.checkpoint();
    let mut part2 = BoundedMcChunkDriver::from_checkpoint(checkpoint).unwrap();
    let rest = part2.run_all(&mut min_b, &cancel_b).unwrap();
    assert!(!rest.is_empty());
    assert!(part2.all_done());

    for (ref_chain, res_chain) in unchunked.chains().iter().zip(part2.chains()) {
        assert_eq!(ref_chain.current_pose, res_chain.current_pose);
        assert_eq!(ref_chain.candidate_pose, res_chain.candidate_pose);
        assert_eq!(ref_chain.best_pose, res_chain.best_pose);
        assert_eq!(ref_chain.rng, res_chain.rng);
        assert_eq!(ref_chain.mutation_state, res_chain.mutation_state);
        assert_eq!(ref_chain.archive, res_chain.archive);
        assert_eq!(ref_chain.termination, res_chain.termination);
        assert_eq!(
            ref_chain.counters.proposals_completed,
            res_chain.counters.proposals_completed
        );
        assert_eq!(
            ref_chain.counters.proposals_accepted,
            res_chain.counters.proposals_accepted
        );
        assert_eq!(
            ref_chain.counters.proposals_rejected_metropolis,
            res_chain.counters.proposals_rejected_metropolis
        );
        assert_eq!(
            ref_chain.counters.proposals_rejected_local_failure,
            res_chain.counters.proposals_rejected_local_failure
        );
        assert_eq!(
            ref_chain.counters.joint_evaluations,
            res_chain.counters.joint_evaluations
        );
        assert_eq!(
            ref_chain.counters.line_search_steps,
            res_chain.counters.line_search_steps
        );
        assert_eq!(ref_chain.counters.proposals_rejected_local_failure, 1);
        assert!(ref_chain.counters.chunks_executed == 1);
        assert!(res_chain.counters.chunks_executed > 1);
        assert!(ref_chain.counters.joint_evaluations <= total_evals);
    }
}

#[test]
fn cancellation_and_strict_eval_budget_stop_cleanly() {
    // Cooperative cancellation between chunks preserves completed state and rejects further work.
    let cfg = BoundedMcChunkConfig {
        max_proposals_per_chunk: 2,
        max_evals_per_chunk: 16,
        total_proposals_per_chain: 20,
        total_evals_per_chain: 200,
        max_consecutive_local_failures: 0,
        check_cancel_between_proposals: true,
    };
    let mut driver = BoundedMcChunkDriver::new(cfg, build_chains(2, 8)).unwrap();
    let mut minimizer = DeterministicLandscapeMinimizer {
        fail_on_proposal: None,
    };
    let cancel = McCancellationFlag::new();

    let first = driver.step_chunk(&mut minimizer, &cancel).unwrap();
    assert_eq!(first.proposals_executed, 4);
    assert_eq!(first.evaluations_consumed, 24);
    assert!(!first.cancelled);

    cancel.cancel();
    let second = driver.step_chunk(&mut minimizer, &cancel).unwrap();
    assert!(second.cancelled);
    assert!(second.all_done);
    assert_eq!(second.proposals_executed, 0);
    assert_eq!(second.evaluations_consumed, 0);
    for c in driver.chains() {
        assert_eq!(c.termination, McChainTermination::CancelledAtCheckpoint);
        assert_eq!(c.counters.proposals_completed, 2);
        assert_eq!(c.counters.joint_evaluations, 12);
        assert!(c.best_pose.valid);
    }

    // Strict evaluation cap smaller than total_proposals * per_proposal_cost terminates cleanly.
    let tight_cfg = BoundedMcChunkConfig {
        max_proposals_per_chunk: 4,
        max_evals_per_chunk: 10,
        total_proposals_per_chain: 20,
        total_evals_per_chain: 15,
        max_consecutive_local_failures: 0,
        check_cancel_between_proposals: true,
    };
    let mut tight_driver = BoundedMcChunkDriver::new(tight_cfg, build_chains(1, 8)).unwrap();
    let _ = tight_driver
        .run_all(&mut minimizer, &McCancellationFlag::new())
        .unwrap();
    let c = &tight_driver.chains()[0];
    assert_eq!(c.termination, McChainTermination::ExhaustedEvaluationBudget);
    assert!(c.counters.joint_evaluations <= 15);
    assert_eq!(c.counters.proposals_completed, 3);
    assert_eq!(c.counters.joint_evaluations, 15);
}

#[test]
fn archive_uses_heavy_atom_rmsd_and_error_rolls_back_rng() {
    let mut ring = CandidateArchiveRing::new(8, 2.0, Some(10.0)).unwrap();
    let p0 = LocalOptPoseF32 {
        translation: [0.0, 0.0, 0.0],
        orientation: [1.0, 0.0, 0.0, 0.0],
        torsions: vec![],
    };
    let angle = 0.5f32;
    let p_rot = LocalOptPoseF32 {
        translation: [0.0, 0.0, 0.0],
        orientation: [(0.5 * angle).cos(), 0.0, 0.0, (0.5 * angle).sin()],
        torsions: vec![],
    };
    // 10 Å lever arm rotated by 0.5 rad produces ~4.95 Å RMSD (> 2.0 Å cutoff) and must NOT be discarded.
    let s0 = McPoseSnapshot::from_evaluated(
        p0.clone(),
        -6.0,
        0.0,
        0.0,
        -6.0,
        1e-4,
        0.0,
        1e-4,
        0,
        Some(LocalOptTermination::GradientConverged),
    )
    .unwrap()
    .with_heavy_atom_coords(vec![[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0]])
    .unwrap();
    let r = 10.0f32;
    let s1 = McPoseSnapshot::from_evaluated(
        p_rot,
        -5.5,
        0.0,
        0.0,
        -5.5,
        1e-4,
        0.0,
        1e-4,
        1,
        Some(LocalOptTermination::GradientConverged),
    )
    .unwrap()
    .with_heavy_atom_coords(vec![
        [r * angle.cos(), r * angle.sin(), 0.0],
        [-r * angle.cos(), -r * angle.sin(), 0.0],
    ])
    .unwrap();
    let s_near_worse = McPoseSnapshot::from_evaluated(
        p0,
        -5.0,
        0.0,
        0.0,
        -5.0,
        1e-4,
        0.0,
        1e-4,
        2,
        Some(LocalOptTermination::GradientConverged),
    )
    .unwrap()
    .with_heavy_atom_coords(vec![[10.1, 0.0, 0.0], [-10.1, 0.0, 0.0]])
    .unwrap();
    assert!(ring.offer(0, &s0));
    assert!(ring.offer(0, &s1));
    assert!(!ring.offer(0, &s_near_worse));
    // Missing or atom-count-mismatched heavy-atom coordinates cannot bypass RMSD deduplication.
    let s_empty = McPoseSnapshot::from_evaluated(
        LocalOptPoseF32 {
            translation: [0.0, 0.0, 0.0],
            orientation: [1.0, 0.0, 0.0, 0.0],
            torsions: vec![],
        },
        -9.0,
        0.0,
        0.0,
        -9.0,
        1e-4,
        0.0,
        1e-4,
        3,
        Some(LocalOptTermination::GradientConverged),
    )
    .unwrap();
    assert!(!ring.offer(0, &s_empty));
    assert!(s_empty.clone().with_heavy_atom_coords(Vec::new()).is_err());
    let s_mismatch = s_empty
        .with_heavy_atom_coords(vec![[0.0, 0.0, 0.0]])
        .unwrap();
    assert!(!ring.offer(0, &s_mismatch));
    assert_eq!(ring.entries.len(), 2);

    struct ErrMinimizer;
    impl McProposalMinimizer for ErrMinimizer {
        fn minimize_proposal(
            &mut self,
            _chain_id: u32,
            _proposal_index: u64,
            _candidate_pose: &LocalOptPoseF32,
            _bounds: &LocalOptWorkspaceBounds,
            _reserved_eval_budget: u32,
        ) -> Result<ProposalMinimizeOutcome, CudaError> {
            Err(CudaError::InvalidInput("simulated device launch error"))
        }
    }
    let cfg = BoundedMcChunkConfig {
        max_proposals_per_chunk: 2,
        max_evals_per_chunk: 16,
        total_proposals_per_chain: 4,
        total_evals_per_chain: 32,
        max_consecutive_local_failures: 0,
        check_cancel_between_proposals: true,
    };
    let chains = build_chains(1, 8);
    let orig_rng = chains[0].rng;
    let orig_mut = chains[0].mutation_state;
    let mut driver = BoundedMcChunkDriver::new(cfg, chains).unwrap();
    assert!(driver
        .step_chunk(&mut ErrMinimizer, &McCancellationFlag::new())
        .is_err());
    assert_eq!(driver.chains()[0].rng, orig_rng);
    assert_eq!(driver.chains()[0].mutation_state, orig_mut);
}
