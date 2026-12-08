#![deny(unsafe_code)]
#![cfg(all(target_os = "linux", target_pointer_width = "64"))]

mod cr_support;

use std::sync::atomic::AtomicBool;

use cr_support::{assert_pose_energy, cpu_grid_for, load_complex, to_core_pose};
use fd_core::{Pose, Vec3};
use fd_cuda::population::{
    run_resident_lga, ResidentLgaAccounting, ResidentLgaCandidate, ResidentLgaOptions,
    ResidentLgaResult, ResidentLgaStop, ResidentLgaWork,
};
use fd_cuda::{
    CudaScoringProfile, CudaSession, GpuLocalOptWorkspace, LocalOptOptions, LocalOptPoseF32,
};
use fd_optim::mc_search::{derive_stream_rng, RngPhase, SearchBoxBounds};
use fd_optim::rmsd::direct_rmsd;
use fd_scoring::{GridEvalScratch, PreparedGridEvaluator};

const LGA_STREAM_DOMAIN: u64 = 0x16a0_0000_0000_0001;

fn expected_work(options: ResidentLgaOptions, attempts: usize) -> ResidentLgaWork {
    assert_eq!(options.local_opt.max_evaluations, 1);
    let seeds = (0..options.population_size).map(|slot| (slot, RngPhase::Initialization, 0));
    let offspring = (1..=options.generations).flat_map(|generation| {
        (options.elite_count..options.population_size)
            .map(move |slot| (slot, RngPhase::Acceptance, generation))
    });
    let joint_evaluations = seeds
        .chain(offspring)
        .take(attempts)
        .filter(|&(slot, phase, generation)| {
            derive_stream_rng(
                options.seed,
                options.ligand_identity_hash ^ LGA_STREAM_DOMAIN,
                slot,
                phase,
                generation,
                0,
            )
            .next_f64_unit()
                < options.local_search_rate
        })
        .count() as u64;
    ResidentLgaWork {
        joint_evaluations,
        energy_only_evaluations: attempts as u64 - joint_evaluations,
        remaining: options.total_evaluations - attempts as u64,
        ..ResidentLgaWork::default()
    }
}

fn accounting(a: &ResidentLgaAccounting) -> [u64; 7] {
    [
        a.init_attempts,
        a.chains_initialized,
        a.proposals_attempted,
        a.proposals_scored,
        a.proposals_accepted,
        a.local_failures,
        a.infeasible,
    ]
}

fn assert_same_candidate(left: &ResidentLgaCandidate, right: &ResidentLgaCandidate) {
    assert_eq!(
        (left.candidate_id, left.chain_id, left.proposal_index),
        (right.candidate_id, right.chain_id, right.proposal_index),
    );
    assert_eq!(left.pose, right.pose);
    assert_eq!(left.summary, right.summary);
    assert_eq!(
        left.search_objective.to_bits(),
        right.search_objective.to_bits()
    );
    assert_eq!(left.box_violation.to_bits(), right.box_violation.to_bits());
    assert_eq!(left.feasible, right.feasible);
    assert_eq!(left.value_only, right.value_only);
}

fn assert_same_search(left: &ResidentLgaResult, right: &ResidentLgaResult) {
    assert_eq!(left.stop, right.stop);
    assert_eq!(left.generations_completed, right.generations_completed);
    assert_eq!(left.work, right.work);
    assert_eq!(accounting(&left.accounting), accounting(&right.accounting));
    assert_eq!(left.archive.len(), right.archive.len());
    for (left, right) in left.archive.iter().zip(&right.archive) {
        assert_same_candidate(left, right);
    }
    assert_same_candidate(left.best.as_ref().unwrap(), right.best.as_ref().unwrap());
}

#[test]
#[ignore = "requires one visible NVIDIA GPU and libcuda.so.1"]
fn live_native_lga_matches_host_init_and_preserves_mixed_chunked_work() {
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
        ([0.25, 0.125, -0.25], 0.05),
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
    let bounds = SearchBoxBounds::new(
        fixture.system.search_box.center,
        fixture.system.search_box.size,
    )
    .unwrap();
    let xyz = |v: Vec3| [v.x, v.y, v.z];
    // One evaluation per admitted row gives independent exact branch counts.
    let short = LocalOptOptions {
        max_iterations: 1,
        max_evaluations: 1,
        initial_step: 1e-3,
        ..LocalOptOptions::default()
    };
    let options = ResidentLgaOptions {
        task_id: 17,
        attempt_id: 3,
        seed: 46,
        ligand_identity_hash: 0x3abc_78af,
        local_opt: short,
        total_evaluations: 128,
        max_device_bytes: 32 << 20,
        chunk_rounds: 1,
        search_min: xyz(bounds.min_corner()),
        search_max: xyz(bounds.max_corner()),
        feasibility_tolerance: bounds.feasibility_tolerance_angstrom,
        population_size: starts.len(),
        generations: 4,
        tournament_size: 3,
        crossover_rate: 0.8,
        mutation_rate: 0.3,
        local_search_rate: 0.25,
        elite_count: 1,
        translation_sigma_angstrom: 0.15,
        rotation_sigma_rad: 0.1,
        torsion_sigma_rad: 0.15,
        archive_capacity: 6,
        rmsd_cutoff: 0.02,
        energy_window: None,
    };
    let run = |options, cancel| {
        let result = run_resident_lga(
            grid,
            &fixture.lig_desc,
            weights,
            &starts,
            &heavy_indices,
            &options,
            cancel,
        )
        .expect("resident CUDA LGA");
        assert_eq!(result.grid_id, grid.grid_id());
        assert_eq!(result.ptx_source, "rust-bundled");
        result
    };

    let mut workspace =
        GpuLocalOptWorkspace::new(grid, &fixture.lig_desc, weights, starts.len()).unwrap();
    let host = workspace.minimize_batch(grid, &starts, short).unwrap();
    assert_eq!(host.timing.ptx_source, "rust-bundled");
    let init_options = ResidentLgaOptions {
        total_evaluations: starts.len() as u64,
        local_search_rate: 1.0,
        ..options
    };
    let init = run(init_options, None);
    assert_eq!(init.stop, ResidentLgaStop::EvaluationBudgetExhausted);
    assert_eq!(init.generations_completed, 0);
    assert_eq!(init.batches_executed, 1);
    assert_eq!(accounting(&init.accounting), [4, 4, 0, 0, 0, 0, 0]);
    assert_eq!(init.work, expected_work(init_options, starts.len()));
    assert_eq!(init.archive.len(), starts.len());

    let (system, cpu_grid) = cpu_grid_for(&fixture);
    let cpu = PreparedGridEvaluator::new(&system, &cpu_grid).unwrap();
    let mut scratch = GridEvalScratch::default();
    let heavy_coords = |pose: &Pose| {
        let mut coordinates = vec![Vec3::ZERO; fixture.lig_desc.atoms.len()];
        system
            .kinematics
            .apply_pose(pose, &mut coordinates)
            .unwrap();
        heavy_indices
            .iter()
            .map(|&idx| coordinates[idx as usize])
            .collect::<Vec<_>>()
    };
    let mut assert_reference = |candidate: &ResidentLgaCandidate, label: &str| {
        assert!(candidate.feasible, "{label}");
        assert!(candidate.search_objective.is_finite(), "{label}");
        assert_eq!(
            candidate.search_objective,
            f64::from(candidate.summary.total_energy),
            "{label}"
        );
        let pose = to_core_pose(&candidate.pose);
        pose.validate().unwrap();
        let heavy = heavy_coords(&pose);
        let cpu_violation = bounds.max_violation(&heavy);
        assert!(
            (candidate.box_violation - cpu_violation).abs() < 1e-4,
            "{label}"
        );
        let expected = cpu
            .evaluate_pose_with_scratch(&pose, &mut scratch)
            .unwrap()
            .breakdown;
        assert_pose_energy(
            [
                candidate.summary.inter_energy,
                candidate.summary.intra_energy,
                candidate.summary.box_penalty,
                candidate.summary.total_energy,
            ],
            expected,
            label,
        );
        heavy
    };
    for (i, (native, host)) in init.archive.iter().zip(&host.results).enumerate() {
        let label = format!("3ptb seed {i}");
        assert_eq!(
            (native.chain_id, native.proposal_index, native.candidate_id),
            (i as u64, 0, i as u64 + 1),
            "{label}"
        );
        assert!(!native.value_only, "{label}");
        assert_eq!(native.pose, starts[i], "{label}");
        assert_eq!(native.pose, host.pose, "{label}");
        assert_eq!(native.summary.evaluations, host.evaluations, "{label}");
        assert_eq!(native.summary.iterations, host.iterations, "{label}");
        assert_eq!(
            native.summary.line_search_steps, host.line_search_steps,
            "{label}"
        );
        assert_eq!(native.summary.status, host.termination as u32, "{label}");
        assert!(
            (native.summary.total_energy - host.total_energy).abs() < 1e-3,
            "{label}"
        );
        assert_reference(native, &label);
    }
    let init_best = init
        .archive
        .iter()
        .min_by(|left, right| {
            (left.search_objective + 0.0)
                .total_cmp(&(right.search_objective + 0.0))
                .then(left.chain_id.cmp(&right.chain_id))
        })
        .unwrap();
    assert_same_candidate(init.best.as_ref().unwrap(), init_best);

    let full = run(options, None);
    let chunked_options = ResidentLgaOptions {
        chunk_rounds: 3,
        ..options
    };
    let chunked = run(chunked_options, None);
    assert_same_search(&full, &chunked);
    assert_eq!(full.stop, ResidentLgaStop::Completed);
    assert_eq!(full.generations_completed, options.generations as u64);
    assert_eq!((full.batches_executed, chunked.batches_executed), (5, 3));
    let proposals = options.generations * (starts.len() - options.elite_count);
    assert_eq!(full.work, expected_work(options, starts.len() + proposals));
    assert_eq!(
        (
            full.work.joint_evaluations,
            full.work.energy_only_evaluations
        ),
        (6, 10)
    );
    assert_eq!(accounting(&full.accounting), [4, 4, 12, 12, 12, 0, 0]);

    let best = full.best.as_ref().unwrap();
    let best_heavy = assert_reference(best, "3ptb mixed-rate incumbent");
    assert!(best.search_objective <= init_best.search_objective + 1e-3);
    let native_rmsd = direct_rmsd(&best_heavy, &heavy_coords(&Pose::identity(1))).unwrap();
    assert!(
        native_rmsd <= 2.0,
        "3ptb native-frame incumbent RMSD {native_rmsd} Å"
    );
    assert!(!full.archive.is_empty() && full.archive.len() <= options.archive_capacity);
    for candidate in &full.archive {
        assert_reference(candidate, "3ptb mixed-rate archive");
        assert!(candidate.search_objective >= best.search_objective);
        if candidate.value_only {
            assert_eq!(
                (
                    candidate.summary.evaluations,
                    candidate.summary.iterations,
                    candidate.summary.line_search_steps
                ),
                (1, 0, 0),
            );
        }
    }

    // Exhaust the cap in the first offspring generation. The wider chunk
    // contains already queued empty cohorts, which must preserve the incumbent.
    let limit = starts.len() + 1;
    let limited_options = ResidentLgaOptions {
        total_evaluations: limit as u64,
        ..options
    };
    let limited = run(limited_options, None);
    let limited_chunked = run(
        ResidentLgaOptions {
            chunk_rounds: 4,
            ..limited_options
        },
        None,
    );
    assert_same_search(&limited, &limited_chunked);
    assert_eq!(limited.stop, ResidentLgaStop::EvaluationBudgetExhausted);
    assert_eq!(limited.generations_completed, 1);
    assert_eq!(
        (limited.batches_executed, limited_chunked.batches_executed),
        (2, 2)
    );
    assert_eq!(accounting(&limited.accounting), [4, 4, 1, 1, 1, 0, 0]);
    assert_eq!(limited.work, expected_work(limited_options, limit));
    assert_eq!(
        (
            limited.work.joint_evaluations,
            limited.work.energy_only_evaluations
        ),
        (3, 2)
    );
    assert_eq!(limited.archive.len(), limit);

    let cancelled = AtomicBool::new(true);
    let stopped = run(options, Some(&cancelled));
    assert_eq!(stopped.stop, ResidentLgaStop::Cancelled);
    assert_eq!(stopped.batches_executed, 0);
    assert_eq!(stopped.generations_completed, 0);
    assert_eq!(stopped.device_bytes, 0);
    assert_eq!(accounting(&stopped.accounting), [0; 7]);
    assert_eq!(stopped.work, expected_work(options, 0));
    assert!(stopped.archive.is_empty() && stopped.best.is_none());
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_direct_s0_resident_lga_scores_and_settles_mixed_generations() {
    use fd_core::MolecularKinematics;
    use fd_cuda::{ferrum::S0Opt00BatchRequest, population::run_resident_s0_lga};
    use fd_scoring::{
        ferrum::{evaluate_s0, FerrumAtom, IntraPair, IntraScale},
        SearchBox,
    };
    let session = CudaSession::new(0).unwrap();
    let origin = Vec3::new(1e9, -1e9, 5e8);
    let xyz = |v: Vec3| [v.x, v.y, v.z];
    let site = |position| FerrumAtom {
        atomic_number: 6,
        position,
    };
    let ligand = [
        site(Vec3::new(3.0, 0.0, 0.0)),
        site(Vec3::new(4.0, 2.0, 0.0)),
    ];
    let receptor = [site(origin)];
    let pairs = [IntraPair {
        a: 0,
        b: 1,
        scale: IntraScale::OneFour,
    }];
    let mol = MolecularKinematics::new(
        vec![ligand[1].position, ligand[0].position],
        ligand[0].position,
        vec![],
    )
    .unwrap();
    let starts = [0.0, 0.25, 1.0, 2.0].map(|x| Pose {
        translation: origin + Vec3::new(x, 0.0, 0.0),
        ..Pose::identity(0)
    });
    let search_box = SearchBox::new(origin, Vec3::new(32.0, 32.0, 32.0)).unwrap();
    let local = LocalOptOptions {
        max_evaluations: 1,
        ..Default::default()
    };
    let batch = S0Opt00BatchRequest {
        receptor: &receptor,
        ligand: &ligand,
        heavy_atoms: &[1, 0],
        pairs: &pairs,
        kinematics: &mol,
        poses: &starts,
        search_box: Some(search_box),
        options: local,
    };
    let options = ResidentLgaOptions {
        task_id: 17,
        attempt_id: 2,
        seed: 46,
        ligand_identity_hash: 0x3abc_78af,
        local_opt: local,
        total_evaluations: 10,
        max_device_bytes: 1 << 20,
        chunk_rounds: 2,
        search_min: xyz(search_box.min_corner()),
        search_max: xyz(search_box.max_corner()),
        feasibility_tolerance: 1e-4,
        population_size: 4,
        generations: 2,
        tournament_size: 3,
        crossover_rate: 0.8,
        mutation_rate: 0.3,
        local_search_rate: 0.5,
        elite_count: 1,
        translation_sigma_angstrom: 0.15,
        rotation_sigma_rad: 0.1,
        torsion_sigma_rad: 0.15,
        archive_capacity: 8,
        rmsd_cutoff: 0.02,
        energy_window: None,
    };
    for local_rate in [0.0, 0.5, 1.0] {
        let options = ResidentLgaOptions {
            local_search_rate: local_rate,
            ..options
        };
        let result = run_resident_s0_lga(&session, &batch, &options, None).unwrap();
        assert_eq!(result.translation_origin, origin);
        let search = result.search;
        assert_eq!(search.generations_completed, 2);
        assert_eq!(search.accounting.init_attempts, 4);
        assert_eq!(search.accounting.proposals_attempted, 6);
        assert_eq!(search.accounting.proposals_scored, 6);
        assert_eq!(search.work, expected_work(options, 10));
        if local_rate == 0.5 {
            assert!(search.work.joint_evaluations > 0 && search.work.energy_only_evaluations > 0);
        }
        assert!(search.best.is_some());
        for candidate in search.archive.iter().chain(search.best.iter()) {
            let mut pose = to_core_pose(&candidate.pose);
            pose.translation = result.translation_origin + pose.translation;
            let mut coords = [Vec3::ZERO; 2];
            mol.apply_pose(&pose, &mut coords).unwrap();
            let ligand = [site(coords[1]), site(coords[0])];
            let expected = evaluate_s0(&receptor, &ligand, &pairs)
                .unwrap()
                .terms
                .total()
                + coords.iter().map(|&x| search_box.penalty(x).0).sum::<f64>();
            assert!((candidate.search_objective - expected).abs() <= 5e-5 + 3e-5 * expected.abs());
            if local_rate == 0.0 || local_rate == 1.0 {
                assert_eq!(candidate.value_only, local_rate == 0.0);
            }
        }
        let denied = run_resident_s0_lga(
            &session,
            &batch,
            &ResidentLgaOptions {
                max_device_bytes: search.device_bytes - 1,
                ..options
            },
            None,
        )
        .unwrap_err();
        assert_eq!(
            denied.work,
            ResidentLgaWork {
                remaining: 10,
                ..Default::default()
            }
        );
    }
}
