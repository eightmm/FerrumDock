#![deny(unsafe_code)]
#![cfg(all(target_os = "linux", target_pointer_width = "64"))]

mod cr_support;

use std::sync::atomic::AtomicBool;

use cr_support::{assert_pose_energy, cpu_grid_for, load_complex, to_core_pose};
use fd_core::Vec3;
use fd_cuda::population::{
    run_resident_csa, ResidentCsaCandidate, ResidentCsaOptions, ResidentCsaParentSelection,
    ResidentCsaResult, ResidentCsaStop, ResidentCsaWork,
};
use fd_cuda::{
    CudaScoringProfile, CudaSession, GpuLocalOptWorkspace, LocalOptOptions, LocalOptPoseF32,
};
use fd_optim::{csa::CsaConfig, mc_search::SearchBoxBounds, rmsd::direct_rmsd};
use fd_scoring::{GridEvalScratch, PreparedGridEvaluator};

fn assert_work(result: &ResidentCsaResult, budget: u64, joint_evaluations: u64) {
    assert_eq!(
        result.work,
        ResidentCsaWork {
            joint_evaluations,
            remaining: budget - joint_evaluations,
            ..ResidentCsaWork::default()
        }
    );
}

fn assert_same_candidate(left: &ResidentCsaCandidate, right: &ResidentCsaCandidate) {
    assert_eq!(
        (left.candidate_id, left.chain_id, left.proposal_index),
        (right.candidate_id, right.chain_id, right.proposal_index),
    );
    assert_eq!(left.pose, right.pose);
    assert_eq!(left.summary, right.summary);
    assert_eq!(left.box_violation, right.box_violation);
}

fn assert_same_search(left: &ResidentCsaResult, right: &ResidentCsaResult) {
    assert_eq!(left.stop, right.stop);
    assert_eq!(left.rounds_completed, right.rounds_completed);
    assert_eq!(left.work, right.work);
    assert_eq!(left.best_feasible, right.best_feasible);
    let accounting = |result: &ResidentCsaResult| {
        let a = &result.accounting;
        [
            a.init_attempts,
            a.chains_initialized,
            a.proposals_attempted,
            a.local_failures,
            a.truncated,
            a.infeasible,
            a.accepted,
            a.rejected,
        ]
    };
    assert_eq!(accounting(left), accounting(right));
    assert_eq!(left.bank.len(), right.bank.len());
    for (left, right) in left.bank.iter().zip(&right.bank) {
        assert_same_candidate(left, right);
    }
    assert_same_candidate(left.best.as_ref().unwrap(), right.best.as_ref().unwrap());
}

#[test]
#[ignore = "requires one visible NVIDIA GPU and libcuda.so.1"]
fn live_native_csa_matches_host_init_and_preserves_chunked_work() {
    let session = CudaSession::new(0).expect("create CUDA session");
    let profile = CudaScoringProfile::Vina;
    let fixture = load_complex(&session, "3ptb", profile);
    let grid = &fixture.gpu_grid;
    let weights = profile.default_weights();
    assert_eq!(fixture.lig_desc.joints.len(), 1);
    let starts = [
        ([0.0, 0.0, 0.0], 0.0),
        ([0.375, -0.125, 0.125], 0.1),
        ([-0.375, 0.25, -0.125], -0.1),
    ]
    .map(|(translation, torsion)| LocalOptPoseF32 {
        translation,
        orientation: [1.0, 0.0, 0.0, 0.0],
        torsions: vec![torsion],
    });
    let heavy_indices = fixture
        .system
        .ligand_sites
        .iter()
        .map(|site| u32::try_from(site.atom_index).unwrap())
        .collect::<Vec<_>>();
    let box_bounds = SearchBoxBounds::new(
        fixture.system.search_box.center,
        fixture.system.search_box.size,
    )
    .unwrap();
    let xyz = |v: Vec3| [v.x, v.y, v.z];
    let policy = CsaConfig {
        bank_size: starts.len(),
        rounds: 5,
        seeds_per_round: 2,
        children_per_seed: 2,
        cutoff_decay_rounds: 3,
        initial_cutoff_angstrom: 0.02,
        final_cutoff_angstrom: 0.01,
        ..CsaConfig::default()
    };
    let cutoff = |round| policy.cutoff_for_round(round);
    let short = LocalOptOptions {
        max_iterations: 1,
        max_evaluations: 3,
        initial_step: 1e-3,
        ..LocalOptOptions::default()
    };
    let init_options = ResidentCsaOptions {
        task_id: 17,
        attempt_id: 3,
        seed: 42,
        ligand_identity_hash: 0x3abc_78af,
        local_opt: short,
        total_evaluations: 128,
        max_device_bytes: 32 << 20,
        chunk_rounds: 1,
        search_min: xyz(box_bounds.min_corner()),
        search_max: xyz(box_bounds.max_corner()),
        feasibility_tolerance: box_bounds.feasibility_tolerance_angstrom,
        rounds: 0,
        initial_cutoff: policy.initial_cutoff_angstrom,
        cutoff_for_round: &cutoff,
        seeds_per_round: policy.seeds_per_round,
        children_per_seed: policy.children_per_seed,
        parent_selection: ResidentCsaParentSelection::LowestEnergyUnused,
        mutation_weight: policy.operator_weights.mutation,
        crossover_weight: policy.operator_weights.crossover,
        translation_probability: 0.45,
        rotation_probability: 0.35,
        torsion_probability: 0.2,
        translation_step_angstrom: 0.15,
        rotation_step_rad: 0.1,
        torsion_step_rad: 0.15,
    };
    let cancelled = AtomicBool::new(true);
    let run = |options, cancel| {
        let result = run_resident_csa(
            grid,
            &fixture.lig_desc,
            weights,
            &starts,
            &heavy_indices,
            &options,
            cancel,
        )
        .expect("native CUDA CSA");
        assert_eq!(result.grid_id, grid.grid_id());
        assert_eq!(result.ptx_source, "rust-bundled");
        result
    };

    let mut host =
        GpuLocalOptWorkspace::new(grid, &fixture.lig_desc, weights, starts.len()).unwrap();
    let host = host.minimize_batch(grid, &starts, short).unwrap();
    assert_eq!(host.timing.ptx_source, "rust-bundled");
    let init = run(init_options, None);
    assert_eq!(init.stop, ResidentCsaStop::Completed);
    assert_eq!(init.rounds_completed, 0);
    assert_eq!(init.batches_executed, 1);
    assert_eq!(init.accounting.init_attempts, starts.len() as u64);
    assert_eq!(init.accounting.chains_initialized, starts.len() as u64);
    assert_eq!(init.accounting.proposals_attempted, 0);
    assert_eq!(init.accounting.local_failures, 0);
    assert_eq!(init.bank.len(), starts.len());
    assert!(init.best_feasible && init.device_bytes > 0);
    assert_work(
        &init,
        init_options.total_evaluations,
        host.results
            .iter()
            .map(|pose| u64::from(pose.evaluations))
            .sum(),
    );

    let (system, cpu_grid) = cpu_grid_for(&fixture);
    let cpu = PreparedGridEvaluator::new(&system, &cpu_grid).unwrap();
    let mut scratch = GridEvalScratch::default();
    let coords = |pose: &LocalOptPoseF32| {
        let mut coordinates = vec![Vec3::ZERO; fixture.lig_desc.atoms.len()];
        system
            .kinematics
            .apply_pose(&to_core_pose(pose), &mut coordinates)
            .unwrap();
        heavy_indices
            .iter()
            .map(|&index| coordinates[index as usize])
            .collect::<Vec<_>>()
    };
    for (i, (native, host)) in init.bank.iter().zip(&host.results).enumerate() {
        let label = format!("3ptb Vina seed {i}");
        assert_eq!(
            (native.chain_id, native.proposal_index, native.candidate_id),
            (i as u64, 0, i as u64 + 1),
            "{label}"
        );
        assert_eq!(native.summary.evaluations, host.evaluations, "{label}");
        assert_eq!(native.summary.iterations, host.iterations, "{label}");
        assert_eq!(
            native.summary.line_search_steps, host.line_search_steps,
            "{label}"
        );
        assert!(
            (native.summary.total_energy - host.total_energy).abs() < 1e-3,
            "{label}"
        );
        let heavy = coords(&native.pose);
        let rmsd = direct_rmsd(&heavy, &coords(&host.pose)).unwrap();
        assert!(rmsd < 1e-4, "{label}: host/native accepted RMSD {rmsd} Å");
        let cpu_violation = box_bounds.max_violation(&heavy);
        assert!(
            (native.box_violation - cpu_violation).abs() < 1e-4,
            "{label}"
        );
        let expected = cpu
            .evaluate_pose_with_scratch(&to_core_pose(&native.pose), &mut scratch)
            .unwrap()
            .breakdown;
        assert_pose_energy(
            [
                native.summary.inter_energy,
                native.summary.intra_energy,
                native.summary.box_penalty,
                native.summary.total_energy,
            ],
            expected,
            &label,
        );
    }
    let best = init
        .bank
        .iter()
        .min_by(|left, right| {
            left.summary
                .total_energy
                .total_cmp(&right.summary.total_energy)
                .then(left.chain_id.cmp(&right.chain_id))
        })
        .unwrap();
    assert_same_candidate(init.best.as_ref().unwrap(), best);

    // One joint call per admitted row makes the campaign budgets independently checkable.
    let full_options = ResidentCsaOptions {
        rounds: policy.rounds,
        local_opt: LocalOptOptions {
            max_evaluations: 1,
            ..short
        },
        ..init_options
    };
    let full = run(full_options, None);
    let chunked_options = ResidentCsaOptions {
        chunk_rounds: 4,
        ..full_options
    };
    let chunked = run(chunked_options, None);
    assert_eq!(full.stop, ResidentCsaStop::Completed);
    assert_eq!(full.rounds_completed, policy.rounds as u64);
    assert_eq!((full.batches_executed, chunked.batches_executed), (6, 3));
    assert_same_search(&full, &chunked);
    let proposals = (policy.rounds * policy.seeds_per_round * policy.children_per_seed) as u64;
    assert_eq!(full.accounting.proposals_attempted, proposals);
    assert_eq!(full.accounting.local_failures, 0);
    assert_work(
        &full,
        full_options.total_evaluations,
        starts.len() as u64 + proposals,
    );

    let limit = starts.len() as u64 + 1;
    let limited_options = ResidentCsaOptions {
        total_evaluations: limit,
        ..full_options
    };
    let limited = run(limited_options, None);
    let limited_chunked = run(
        ResidentCsaOptions {
            chunk_rounds: 4,
            ..limited_options
        },
        None,
    );
    assert_same_search(&limited, &limited_chunked);
    assert_eq!(limited.stop, ResidentCsaStop::EvaluationBudgetExhausted);
    assert_eq!(limited.rounds_completed, 1);
    assert_eq!(limited.accounting.init_attempts, starts.len() as u64);
    assert_eq!(limited.accounting.proposals_attempted, 1);
    assert_work(&limited, limit, limit);

    let stopped = run(full_options, Some(&cancelled));
    assert_eq!(stopped.stop, ResidentCsaStop::Cancelled);
    assert_eq!(stopped.batches_executed, 0);
    assert_eq!(stopped.device_bytes, 0);
    assert!(stopped.bank.is_empty() && stopped.best.is_none());
    assert_work(&stopped, full_options.total_evaluations, 0);
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_direct_s0_resident_csa_seed_child_and_budget() {
    use fd_core::{MolecularKinematics, Pose};
    use fd_cuda::ferrum::S0Opt00BatchRequest;
    use fd_cuda::population::run_resident_s0_csa;
    use fd_scoring::ferrum::{evaluate_s0, FerrumAtom};
    use fd_scoring::SearchBox;
    let session = CudaSession::new(0).unwrap();
    let site = |position| FerrumAtom {
        atomic_number: 6,
        position,
    };
    let anchor = Vec3::new(1e9, -1e9, 5e8);
    let ligand = [site(Vec3::new(3.0, 0.0, 0.0))];
    let receptor = [site(anchor)];
    let mol =
        MolecularKinematics::new(vec![ligand[0].position], ligand[0].position, vec![]).unwrap();
    let mut starts = [Pose::identity(0), Pose::identity(0)];
    starts[0].translation = anchor;
    starts[1].translation = anchor + Vec3::new(2.0, 0.0, 0.0);
    let search_box =
        SearchBox::new(anchor + Vec3::new(4.0, 0.0, 0.0), Vec3::new(8.0, 8.0, 8.0)).unwrap();
    let local = LocalOptOptions {
        max_evaluations: 1,
        ..Default::default()
    };
    let batch = S0Opt00BatchRequest {
        receptor: &receptor,
        ligand: &ligand,
        heavy_atoms: &[0],
        pairs: &[],
        kinematics: &mol,
        poses: &starts,
        search_box: Some(search_box),
        options: local,
    };
    let xyz = |v: Vec3| [v.x, v.y, v.z];
    let options = ResidentCsaOptions {
        task_id: 17,
        attempt_id: 0,
        seed: 42,
        ligand_identity_hash: 102,
        local_opt: local,
        total_evaluations: 3,
        max_device_bytes: 1 << 20,
        chunk_rounds: 1,
        search_min: xyz(search_box.min_corner()),
        search_max: xyz(search_box.max_corner()),
        feasibility_tolerance: 1e-4,
        rounds: 1,
        initial_cutoff: 0.02,
        cutoff_for_round: &|_| 0.02,
        seeds_per_round: 1,
        children_per_seed: 1,
        parent_selection: ResidentCsaParentSelection::LowestEnergyUnused,
        mutation_weight: 1.0,
        crossover_weight: 0.0,
        translation_probability: 1.0,
        rotation_probability: 0.0,
        torsion_probability: 0.0,
        translation_step_angstrom: 0.25,
        rotation_step_rad: 0.1,
        torsion_step_rad: 0.1,
    };
    let result = run_resident_s0_csa(&session, &batch, &options, None).unwrap();
    assert_eq!(result.translation_origin, anchor);
    let search = result.search;
    assert_eq!(search.rounds_completed, 1);
    assert_eq!(search.accounting.init_attempts, 2);
    assert_eq!(search.accounting.proposals_attempted, 1);
    assert_eq!(search.accounting.accepted + search.accounting.rejected, 1);
    assert_eq!(
        search.work,
        ResidentCsaWork {
            joint_evaluations: 3,
            ..Default::default()
        }
    );
    assert!(search.best_feasible);
    for row in search.bank.iter().chain(search.best.iter()) {
        let t = row.pose.translation;
        let position =
            ligand[0].position + anchor + Vec3::new(t[0].into(), t[1].into(), t[2].into());
        let expected = evaluate_s0(&receptor, &[site(position)], &[])
            .unwrap()
            .terms
            .total()
            + search_box.penalty(position).0;
        assert!(
            (f64::from(row.summary.total_energy) - expected).abs() <= 5e-5 + 3e-5 * expected.abs()
        );
    }
    let failure = run_resident_s0_csa(
        &session,
        &batch,
        &ResidentCsaOptions {
            max_device_bytes: search.device_bytes - 1,
            ..options
        },
        None,
    )
    .unwrap_err();
    assert_eq!(
        failure.work,
        ResidentCsaWork {
            remaining: 3,
            ..Default::default()
        }
    );
}
