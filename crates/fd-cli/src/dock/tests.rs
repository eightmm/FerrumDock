use super::*;

#[test]
fn resident_empty_time_counts_only_closed_gaps_once() {
    let mut pool = ResidentPool::default();
    assert!(pool.mark().is_none());
    pool.profile = true;
    let t = Instant::now();
    pool.before_submission(Some(t));
    assert!(pool.stages.is_empty());
    pool.drained_at = Some(t);
    pool.before_submission(Some(t + Duration::from_millis(4)));
    pool.before_submission(Some(t + Duration::from_millis(9)));
    assert_eq!(pool.stages["resident_no_pending"], Duration::from_millis(4));
}

#[test]
fn only_the_ordered_trial_budgets_pair_staging() {
    let ordered = ResidentTrial::Ordered;
    let opt01 = ResidentTrial::Opt01 {
        history: 7,
        policy: Default::default(),
    };
    let bytes = |trial: ResidentTrial, chains| {
        trial
            .estimate_workspace_device_bytes(chains, 30, 6, 60, 128)
            .unwrap()
    };
    let default = GpuMcWorkspace::estimate_workspace_device_bytes(64, 30, 6, 60, 128).unwrap();
    assert_eq!(bytes(ResidentTrial::Standard, 64), default);
    assert_eq!(bytes(opt01, 64), default);
    // One shared plan: round count, six round ends, 60 (joint, atom) pairs.
    let plan_bytes = (1 + 6 + 2 * 60) * size_of::<u32>();
    for chains in [16, 64] {
        let base = bytes(ResidentTrial::Standard, chains);
        let extra = u64::try_from(chains * 128 * 12 + plan_bytes).unwrap();
        assert_eq!(bytes(ordered, chains), base + extra);
    }
    assert!(ordered
        .estimate_workspace_device_bytes(usize::MAX, 1, 0, 1, 1)
        .is_none());

    // A budget that exactly holds four default tasks splits ordered ones.
    let budget = bytes(ResidentTrial::Standard, 4 * 16);
    let tasks = |trial: ResidentTrial| {
        max_tasks_for_device_budget(4, 16, budget, |chains| {
            trial.estimate_workspace_device_bytes(chains, 30, 6, 60, 128)
        })
        .unwrap()
    };
    assert_eq!(tasks(ResidentTrial::Standard), 4);
    assert_eq!(tasks(ordered), 2);
}

#[test]
fn workspace_profile_merges_attempts_but_not_overlapping_owner_peaks() {
    let mut profile = WorkspaceProfile {
        fresh_attempts: 2,
        fresh_failures: 1,
        peak_idle_bytes: 80,
        ..Default::default()
    };
    profile.merge(WorkspaceProfile {
        fresh_attempts: 1,
        fresh_failures: 0,
        rebind_attempts: 4,
        rebind_failures: 1,
        idle_discards: 2,
        peak_idle_bytes: 60,
        peak_retired_count: 3,
        peak_retired_bytes: 90,
        retired_flushes: 2,
    });
    assert_eq!(profile.peak_retired_count, 3);
    assert_eq!(profile.peak_retired_bytes, 90);
    assert_eq!(profile.retired_flushes, 2);
    assert_eq!((profile.fresh_attempts, profile.fresh_failures), (3, 1));
    assert_eq!((profile.rebind_attempts, profile.rebind_failures), (4, 1));
    assert_eq!((profile.idle_discards, profile.peak_idle_bytes), (2, 80));
    let mut pool = ResidentPool {
        profile: true,
        ..Default::default()
    };
    pool.clear_idle("empty");
    assert!(pool.stages.is_empty());
}

#[test]
fn retired_workspaces_are_count_bounded_even_under_a_roomy_byte_budget() {
    for limit in [1, 2, 4, 16, 32] {
        let mut pool = ResidentPool {
            profile: true,
            ..Default::default()
        };
        let mut pending = Vec::new();
        let token = std::rc::Rc::new(());
        for i in 1..=1000 {
            retire_workspace(&mut pending, &mut pool, limit, 5_000_000, token.clone());
            assert_eq!(pending.len(), i % limit);
            assert_eq!(std::rc::Rc::strong_count(&token), 1 + pending.len());
        }
        flush_retired(&mut pending, &mut pool);
        flush_retired(&mut pending, &mut pool);
        assert_eq!(std::rc::Rc::strong_count(&token), 1);
        let p = pool.workspace_profile;
        assert_eq!(p.peak_retired_count, limit);
        assert_eq!(p.peak_retired_bytes, 5_000_000 * limit as u64);
        assert_eq!(p.retired_flushes, 1000usize.div_ceil(limit));
    }
}

#[test]
fn retirement_uses_post_return_pool_even_when_retired_bytes_are_small() {
    let pending = [(2, ())];
    let returned = [IdleWorkspace {
        bytes: 5,
        storage: ResidentWorkspaceStorage::Ordered,
        workspace: (),
    }];
    assert!(!retired_over_budget(5, &[], &pending, 11));
    assert!(retired_over_budget(5, &returned, &pending, 11));
    assert!(!retired_over_budget(5, &returned, &pending, 12));
    assert!(retired_over_budget(1, &[], &pending, 7));
    assert!(!retired_over_budget(1, &[], &pending, 8));
    assert!(!retired_over_budget(5, &returned, &[], 9));
}

#[test]
fn idle_workspace_selection_never_crosses_staging_modes() {
    let entry = |bytes, storage, staged| IdleWorkspace {
        bytes,
        storage,
        workspace: staged,
    };
    let idle = [
        entry(100, ResidentWorkspaceStorage::Ordinary, false),
        entry(130, ResidentWorkspaceStorage::Ordered, true),
        entry(120, ResidentWorkspaceStorage::Ordered, true),
        entry(90, ResidentWorkspaceStorage::Ordinary, false),
        entry(115, ResidentWorkspaceStorage::StagedOpt00, true),
        entry(125, ResidentWorkspaceStorage::StagedOpt00, true),
    ];
    let select = |trial, required, group, slack, fits: bool| {
        select_idle_workspace(
            &idle,
            trial,
            required,
            group,
            slack,
            |staged| *staged,
            |_| fits,
        )
    };
    let ordered = ResidentTrial::Ordered;
    let staged = ResidentTrial::StagedOpt00;
    assert_eq!(select(ResidentTrial::Standard, 90, 200, 100, true), Some(3));
    assert_eq!(select(ordered, 90, 200, 100, true), Some(2));
    assert_eq!(select(staged, 90, 200, 100, true), Some(4));
    assert_eq!(select(ResidentTrial::Standard, 101, 200, 100, true), None);
    assert_eq!(select(ordered, 125, 200, 100, true), Some(1));
    assert_eq!(select(staged, 120, 200, 100, true), Some(5));
    // Ordered and StagedOpt00 both report pair staging, yet never cross-reuse.
    let staged_only = [entry(115, ResidentWorkspaceStorage::StagedOpt00, true)];
    assert_eq!(
        select_idle_workspace(&staged_only, ordered, 90, 200, 100, |s| *s, |_| true),
        None
    );
    let ordered_only = [entry(120, ResidentWorkspaceStorage::Ordered, true)];
    assert_eq!(
        select_idle_workspace(&ordered_only, staged, 90, 200, 100, |s| *s, |_| true),
        None
    );
    // Capacity, group budget, wave slack and ligand fit still apply.
    assert_eq!(select(ordered, 131, 200, 100, true), None);
    assert_eq!(select(staged, 126, 200, 100, true), None);
    assert_eq!(select(ordered, 90, 119, 100, true), None);
    assert_eq!(select(ordered, 90, 200, 29, true), None);
    assert_eq!(select(ordered, 90, 200, 100, false), None);
}

#[test]
fn staged_opt00_estimates_buckets_and_oom_retry_match_fd_cuda() {
    let staged = ResidentTrial::StagedOpt00;
    let ordered = ResidentTrial::Ordered;
    assert_eq!(
        staged.mapping(),
        "ordered-pair-staged-opt00-warp4-per-chain"
    );
    assert_ne!(staged.mapping(), ordered.mapping());

    // Small-atom bucket (<=64 atoms) omits per-chain global atom scratch.
    let chains = 64;
    let small_atoms = 30;
    let staged_small = staged
        .estimate_workspace_device_bytes(chains, small_atoms, 6, 60, 128)
        .unwrap();
    let ordered_small = ordered
        .estimate_workspace_device_bytes(chains, small_atoms, 6, 60, 128)
        .unwrap();
    assert_eq!(
        staged_small,
        GpuMcWorkspace::estimate_staged_opt00_bytes(chains, small_atoms, 6, 60, 128).unwrap()
    );
    let saved_scratch =
        u64::try_from((chains * small_atoms - 1) * 2 * size_of::<fd_cuda::FdVec3F32>()).unwrap();
    assert_eq!(ordered_small - staged_small, saved_scratch);

    // Above 64 atoms, staged OPT00 matches ordered storage exactly.
    let large_atoms = 65;
    assert_eq!(
        staged.estimate_workspace_device_bytes(chains, large_atoms, 6, 60, 128),
        ordered.estimate_workspace_device_bytes(chains, large_atoms, 6, 60, 128)
    );
    assert!(staged
        .estimate_workspace_device_bytes(usize::MAX, 1, 0, 1, 1)
        .is_none());

    // Bucket planning uses staged OPT00 estimates and stays within the <=64 atom bucket.
    let actual = [30, 6, 60, 128];
    let expected_bucket = [32, 8, 128, 256];
    let bucket_bytes = staged
        .estimate_workspace_device_bytes(
            chains,
            expected_bucket[0],
            expected_bucket[1],
            expected_bucket[2],
            expected_bucket[3],
        )
        .unwrap();
    let ordered_bucket_bytes = ordered
        .estimate_workspace_device_bytes(
            chains,
            expected_bucket[0],
            expected_bucket[1],
            expected_bucket[2],
            expected_bucket[3],
        )
        .unwrap();
    assert!(bucket_bytes < ordered_bucket_bytes);
    assert_eq!(
        plan_fresh_bucket(
            staged,
            true,
            chains,
            actual,
            staged_small,
            bucket_bytes,
            bucket_bytes,
            0,
        ),
        (Some(expected_bucket), bucket_bytes)
    );
    // Tight budget between exact and bucket falls back to exact capacity without error.
    assert_eq!(
        plan_fresh_bucket(
            staged,
            true,
            chains,
            actual,
            staged_small,
            bucket_bytes - 1,
            bucket_bytes - 1,
            0,
        ),
        (None, staged_small)
    );
    // Reuse disabled or Standard trial never requests a bucket.
    assert_eq!(
        plan_fresh_bucket(
            staged,
            false,
            chains,
            actual,
            staged_small,
            bucket_bytes,
            bucket_bytes,
            0,
        ),
        (None, staged_small)
    );
    assert_eq!(
        plan_fresh_bucket(
            ResidentTrial::Standard,
            true,
            chains,
            actual,
            staged_small,
            ordered_bucket_bytes,
            ordered_bucket_bytes,
            0,
        ),
        (None, staged_small)
    );

    // Exact OOM retry after bucket allocation OOM charges staged exact bytes.
    let mut resident = ContinuousResident::new(2);
    let mut pool = ResidentPool {
        enabled: true,
        profile: true,
        trial: staged,
        ..Default::default()
    };
    let mut seen_caps = Vec::new();
    let (ws, charged) = resident
        .allocate_fresh(
            &mut pool,
            Some(expected_bucket),
            staged_small,
            bucket_bytes,
            |cap| {
                seen_caps.push(cap);
                if cap.is_some() {
                    Err(fd_cuda::CudaError::DriverCallFailed {
                        fn_name: "cuMemAlloc_v2",
                        code: 2,
                    })
                } else {
                    Ok(99)
                }
            },
        )
        .unwrap();
    assert_eq!(seen_caps, [Some(expected_bucket), None]);
    assert_eq!((ws, charged), (99, staged_small));
    assert_eq!(pool.workspace_oom_exact_retries, 1);
    assert_eq!(pool.workspace_oom_splits, 0);
}

#[test]
fn only_explicit_block_mapping_budgets_the_incident_pair_index() {
    let ligand = fixture("pdb_complexes/1hsg/ligand.fdmol");
    let receptor = fixture("pdb_complexes/1hsg/receptor.fdmol");
    let box_path = fixture("pdb_complexes/1hsg/box.json");
    let cfg = parse_dock_args(
        &[
            "--backend",
            "cuda",
            "--receptor",
            receptor.to_str().unwrap(),
            "--ligand",
            ligand.to_str().unwrap(),
            "--box-json",
            box_path.to_str().unwrap(),
            "--out-dir",
            "unused-block-budget",
        ]
        .map(str::to_owned),
    )
    .unwrap();
    let mut prepared = PreparedDock::prepare(&cfg).unwrap();
    let auto = prepared.cuda_workspace_device_bytes().unwrap();
    prepared.cfg.cuda_mapping = CudaMappingKind::Thread;
    assert_eq!(prepared.cuda_workspace_device_bytes(), Some(auto));
    prepared.cfg.cuda_mapping = CudaMappingKind::Block;
    let pairs = prepared.system.intra_pairs.len();
    assert!(pairs > 0);
    let index = 4 * (prepared.ligand.atoms.len() + 1 + 2 * pairs) as u64;
    assert_eq!(prepared.cuda_workspace_device_bytes(), Some(auto + index));
}

#[test]
fn screen_admission_adds_pair_staging_only_for_ordered_resident_mc() {
    let ligand = fixture("pdb_complexes/1hsg/ligand.fdmol");
    let receptor = fixture("pdb_complexes/1hsg/receptor.fdmol");
    let box_path = fixture("pdb_complexes/1hsg/box.json");
    let cfg = parse_dock_args(
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--receptor",
            receptor.to_str().unwrap(),
            "--ligand",
            ligand.to_str().unwrap(),
            "--box-json",
            box_path.to_str().unwrap(),
            "--out-dir",
            "unused-screen-admission",
        ]
        .map(str::to_owned),
    )
    .unwrap();
    let mut prepared = PreparedDock::prepare(&cfg).unwrap();
    assert!(!prepared.cfg.opt_ins.resident_workspace_trial.is_ordered());
    let default = crate::screen::task_spec(0, &prepared, "grid", false).unwrap();
    prepared.cfg.opt_ins.resident_workspace_trial = ResidentTrial::Ordered;
    let ordered = crate::screen::task_spec(0, &prepared, "grid", false).unwrap();

    let pairs = prepared.system.intra_pairs.len() as u64;
    assert!(pairs > 0);
    let stage = prepared.cfg.exhaustiveness as u64 * pairs * 12;
    let joints = prepared.system.kinematics.joints();
    let moving: u64 = joints.iter().map(|j| j.moving_atoms.len() as u64).sum();
    let plan = 4 * (1 + joints.len() as u64 + 2 * moving);
    assert_eq!(
        ordered.work.device_bytes,
        default.work.device_bytes + stage + plan
    );
    prepared.cfg.exhaustiveness *= 2;
    let wide = crate::screen::task_spec(0, &prepared, "grid", false).unwrap();
    prepared.cfg.opt_ins.resident_workspace_trial = ResidentTrial::Standard;
    let plain = crate::screen::task_spec(0, &prepared, "grid", false).unwrap();
    assert_eq!(
        wide.work.device_bytes,
        plain.work.device_bytes + 2 * stage + plan
    );
    assert_eq!(wide.budget, plain.budget);
    println!("stage={stage} plan={plan} moving={moving}");
    assert_eq!(ordered.work.host_bytes, default.work.host_bytes);
    assert_eq!(ordered.budget, default.budget);

    // Staged OPT00 matches ResidentTrial::StagedOpt00 estimator in both
    // PreparedDock::cuda_workspace_device_bytes and screen::task_spec.
    prepared.cfg.opt_ins.resident_workspace_trial = ResidentTrial::StagedOpt00;
    let staged_ws = prepared.cuda_workspace_device_bytes().unwrap();
    let expected_staged = ResidentTrial::StagedOpt00
        .estimate_workspace_device_bytes(
            prepared.cfg.exhaustiveness,
            prepared.ligand.atoms.len(),
            prepared.ligand.active_torsion_count,
            moving as usize,
            pairs as usize,
        )
        .unwrap();
    assert_eq!(staged_ws, expected_staged);
    let staged_spec = crate::screen::task_spec(0, &prepared, "grid", false).unwrap();
    assert!(prepared.ligand.atoms.len() <= 64);
    let saved_scratch = (prepared.cfg.exhaustiveness as u64 * prepared.ligand.atoms.len() as u64
        - 1)
        * (2 * size_of::<fd_cuda::FdVec3F32>() as u64);
    assert_eq!(
        wide.work.device_bytes - staged_spec.work.device_bytes,
        saved_scratch
    );
    assert_eq!(staged_spec.work.host_bytes, plain.work.host_bytes);
    assert_eq!(staged_spec.budget, plain.budget);
}

#[test]
fn oversized_reuse_bucket_oom_retries_once_at_exact_ligand_size_before_initialization() {
    let mut resident = ContinuousResident::new(2);
    let mut pool = ResidentPool {
        profile: true,
        ..Default::default()
    };
    let bucket = Some([32, 8, 128, 256]);
    let oom = || fd_cuda::CudaError::DriverCallFailed {
        fn_name: "cuMemAlloc_v2",
        code: 2,
    };
    let mut calls = Vec::new();
    let result = resident.allocate_fresh(&mut pool, bucket, 80, 128, |cap| {
        calls.push(cap);
        if cap.is_some() {
            Err(oom())
        } else {
            Ok(17)
        }
    });
    assert_eq!(calls, [bucket, None]);
    assert_eq!(result.unwrap(), (17, 80));
    assert_eq!(pool.workspace_profile.fresh_attempts, 2);
    assert_eq!(pool.workspace_profile.fresh_failures, 1);
    assert_eq!(pool.workspace_oom_splits, 0);
    assert_eq!(pool.workspace_oom_exact_retries, 1);
    for (cap, bytes, name, code, attempts) in [
        (bucket, 128, "cuMemAlloc_v2", 2, 2),
        (None, 80, "cuMemAlloc_v2", 2, 1),
        (bucket, 128, "cuMemAllocHost_v2", 2, 1),
        (bucket, 128, "cuStreamSynchronize", 2, 1),
        (bucket, 128, "cuMemAlloc_v2", 700, 1),
    ] {
        let mut count = 0;
        let result = resident.allocate_fresh(&mut pool, cap, 80, bytes, |_| {
            count += 1;
            Err::<(), _>(fd_cuda::CudaError::DriverCallFailed {
                fn_name: name,
                code,
            })
        });
        assert!(result.is_err());
        assert_eq!(count, attempts);
    }
}

#[test]
fn wave_oom_reclaims_only_unstarted_reservations_before_one_exact_retry() {
    use std::rc::Rc;
    let owner = Rc::new(());
    let cached = || {
        Some(IdleWorkspace {
            bytes: 80,
            storage: ResidentWorkspaceStorage::Ordered,
            workspace: Rc::clone(&owner),
        })
    };
    let error = |code| fd_cuda::CudaError::DriverCallFailed {
        fn_name: "cuMemAlloc_v2",
        code,
    };
    for (first, second, has_cache, profile) in [
        (2, 0, true, true),
        (2, 2, true, true),
        (2, 700, true, false),
        (2, 0, false, true),
        (700, 0, true, true),
    ] {
        let mut pool = ResidentPool {
            profile,
            ..Default::default()
        };
        let mut reserved = if has_cache {
            vec![cached(), None, cached(), None, cached()]
        } else {
            vec![cached(), None, None, None, None]
        }
        .into_iter();
        let active = reserved.next().unwrap().unwrap();
        assert!(reserved.next().unwrap().is_none());
        let retry = first == 2 && has_cache;
        let mut calls = 0;
        let result = pool.allocate_wave_fresh(reserved.as_mut_slice(), || {
            calls += 1;
            if calls == 1 {
                return Err(error(first));
            }
            assert!(Rc::ptr_eq(&active.workspace, &owner));
            assert_eq!(Rc::strong_count(&owner), 2, "cached allocations still held");
            if second == 0 {
                Ok(Rc::clone(&owner))
            } else {
                Err(error(second))
            }
        });
        assert_eq!(calls, 1 + usize::from(retry));
        assert_eq!(
            reserved.map(|c| c.is_some()).collect::<Vec<_>>(),
            [has_cache && !retry, false, has_cache && !retry]
        );
        assert_eq!(pool.workspace_oom_exact_retries, usize::from(retry));
        assert_eq!(
            pool.workspace_profile.idle_discards,
            2 * usize::from(profile && retry)
        );
        assert_eq!(
            pool.stages.contains_key("resident_drop_oom"),
            profile && retry
        );
        assert_eq!(
            pool.workspace_profile.fresh_attempts,
            calls * usize::from(profile)
        );
        assert_eq!(
            pool.workspace_profile.fresh_failures,
            (calls - usize::from(result.is_ok())) * usize::from(profile)
        );
        if retry && second == 0 {
            assert!(result.is_ok());
        } else {
            let e = result.unwrap_err();
            assert_eq!(
                defer_workspace_oom(&e, 1),
                (if retry { second } else { first }) == 2
            );
            assert!(!defer_workspace_oom(&e, 0));
        }
    }
}

#[test]
fn workspace_retry_requires_a_releasable_prefix_and_device_allocation_oom() {
    let failure = |fn_name, code| fd_cuda::CudaError::DriverCallFailed { fn_name, code };
    let oom = failure("cuMemAlloc_v2", 2);
    assert!(defer_workspace_oom(&oom, 1));
    assert!(!defer_workspace_oom(&oom, 0));
    for e in [
        failure("cuMemAlloc_v2", 700),
        failure("cuMemAllocHost_v2", 2),
        failure("cuEventSynchronize", 2),
        failure("cuLaunchKernel", 2),
    ] {
        assert!(!defer_workspace_oom(&e, 4));
    }
}
use crate::scratch::Scratch;

#[test]
fn dock_and_research_api_resolve_identical_scientific_config() {
    use fd_cli::research_api::{
        Backend as ApiBackend, BoxSpec as ApiBox, DockRequest, MoleculeSource,
    };
    use fd_cli::scientific_policy::FieldOrigin;
    let (center, size) = (Vec3::new(1.0, -2.0, 3.5), Vec3::new(12.0, 14.0, 16.0));
    let cfg = DockArgs {
        receptor_path: "r".into(),
        ligand_path: "l".into(),
        out_dir: "o".into(),
        box_spec: BoxSpec::Explicit { center, size },
        backend: BackendKind::Cpu,
        cuda_mapping: CudaMappingKind::Auto,
        resident_mc: false,
        search_strategy: SearchStrategyKind::Mc,
        rmsd_metric: RmsdMetricKind::Direct,
        device_ordinal: 0,
        seed: 7,
        exhaustiveness: 3,
        num_modes: 4,
        mc_steps: BudgetValue::Explicit(5),
        local_evals: BudgetValue::Explicit(64),
        cpu_budget: CpuThreadBudget {
            threads: 1,
            source: CpuThreadSource::Explicit,
        },
        optimizer: OptimizerVariant::Opt00Bfgs,
        auto_optimizer: false,
        scoring: ScoringKind::Vina,
        spacing: 0.5,
        overwrite: false,
        opt_ins: SearchOptIns::default(),
    };
    let search_box = SearchBox::new(center, size).unwrap();
    let from_dock = cfg
        .scientific_config(search_box, 5, 64, RefineDirectMode::None, None)
        .unwrap();
    let mut req = DockRequest::new(
        MoleculeSource::Manifest("r".into()),
        MoleculeSource::Manifest("l".into()),
        ApiBox { center, size },
    );
    req.backend = ApiBackend::Cpu;
    req.seed = 7;
    req.exhaustiveness = 3;
    req.num_modes = 4;
    req.mc_steps = 5;
    req.local_evals = 64;
    req.grid_spacing_angstrom = 0.5;
    let from_api = req.scientific_config().unwrap();
    assert_eq!(from_dock, from_api);
    assert_eq!(from_dock.digest(), from_api.digest());

    // Auto budgets are Preset, never Explicit; resolved values still digest equally.
    let mut auto = cfg.clone();
    auto.mc_steps = BudgetValue::Auto;
    let from_auto = auto
        .scientific_config(search_box, 5, 64, RefineDirectMode::None, None)
        .unwrap();
    assert_eq!(from_auto.origin("mc_steps"), Some(FieldOrigin::Preset));
    assert_eq!(from_auto.origin("local_evals"), Some(FieldOrigin::Explicit));
    assert_eq!(from_auto.digest(), from_dock.digest());

    // Fail closed: top-k without refinement, oversized CUDA local_evals.
    assert!(cfg
        .scientific_config(search_box, 5, 64, RefineDirectMode::None, Some(2))
        .is_err());
    let mut cuda = cfg;
    cuda.backend = BackendKind::Cuda;
    assert!(cuda
        .scientific_config(
            search_box,
            5,
            u32::MAX as usize + 1,
            RefineDirectMode::None,
            None
        )
        .is_err());
}

use fd_chem::build_molecular_system;
use fd_cli::cpu_runtime::{shift_pose_to_kinematics, to_pose_evaluation};
use fd_core::UnitQuaternion;

fn cpu_3ptb_args(num_modes: usize, local_evals: BudgetValue) -> DockArgs {
    let path = |name: &str| {
        let path = fixture(&format!("pdb_complexes/3ptb/{name}"));
        path.to_str().unwrap().to_owned()
    };
    DockArgs {
        receptor_path: path("receptor.fdmol"),
        ligand_path: path("ligand.fdmol"),
        out_dir: "unused".to_owned(),
        box_spec: BoxSpec::JsonFile(path("box.json")),
        backend: BackendKind::Cpu,
        cuda_mapping: CudaMappingKind::Auto,
        resident_mc: false,
        search_strategy: SearchStrategyKind::Mc,
        rmsd_metric: RmsdMetricKind::Direct,
        device_ordinal: 0,
        seed: 42,
        exhaustiveness: 1,
        num_modes,
        mc_steps: BudgetValue::Explicit(1),
        local_evals,
        cpu_budget: CpuThreadBudget {
            threads: 1,
            source: CpuThreadSource::Explicit,
        },
        optimizer: OptimizerVariant::Opt00Bfgs,
        auto_optimizer: false,
        scoring: ScoringKind::Vina,
        spacing: 0.5,
        overwrite: false,
        opt_ins: SearchOptIns::default(),
    }
}

#[test]
fn cooperative_output_replays_on_the_unmodified_hard_grid() {
    let mut cfg = cpu_3ptb_args(9, BudgetValue::Explicit(48));
    cfg.exhaustiveness = STERIC_COOPERATIVE_WALKERS;
    cfg.mc_steps = BudgetValue::Auto;
    cfg.opt_ins.search_evaluation_budget = Some(4096);
    cfg.opt_ins.auto_budget = AutoBudgetPolicy::StericCooperativeV1 {
        auto_exhaustiveness: true,
        evaluation_cap: 4096,
    };
    let limit = MAX_BFGS_DIMENSION - 6;
    cfg.optimizer = OptimizerVariant::Opt01Lbfgs;
    assert!(cfg.optimizer_for_ligand(0).is_err());
    cfg.optimizer = OptimizerVariant::Opt00Bfgs;
    assert_eq!(
        cfg.optimizer_for_ligand(limit).unwrap(),
        OptimizerVariant::Opt00Bfgs
    );
    let (code, message) = cfg.optimizer_for_ligand(limit + 1).unwrap_err();
    assert_eq!(code, 2);
    assert!(message.contains(STERIC_COOPERATIVE_V1) && message.contains("opt00"));
    assert!(!message.contains("--optimizer"));
    let prepared = PreparedDock::prepare(&cfg).unwrap();
    let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
    let run = prepared.search(&grid, None, grid.charge).unwrap();
    let diag = &run.cooperative.as_ref().unwrap().diagnostics;
    assert!(diag.soft_promotions_qualified > 0);
    let GridData::Cpu(cpu) = &grid.data else {
        panic!("expected a CPU grid")
    };
    let repulsion = fd_scoring::RepulsionGrid::build(&prepared.system, cpu, 1).unwrap();
    let incompatible = prepared
        .cpu_grid_evaluator(cpu)
        .unwrap()
        .with_steric(&repulsion, 0.8)
        .unwrap()
        .with_diagonal_precondition();
    assert!(!run.search.candidates.is_empty());
    let first = &run.search.candidates[0].pose;
    assert!(matches!(
        incompatible.optimize_batch_counted(
            std::slice::from_ref(first),
            &prepared.search_cfg.local_opt,
            &[1]
        ),
        Err(SearchError::InvalidConfig(_))
    ));
    assert_eq!(incompatible.evaluations(), 0);
    let hard = prepared.cpu_grid_evaluator(cpu).unwrap();
    for candidate in &run.search.candidates {
        let replay = hard.evaluate_pose(&candidate.pose).unwrap();
        assert_eq!(replay.atom_coords, candidate.atom_coords);
        assert_eq!(replay.energy, candidate.energy);
        assert!(candidate.feasible);
    }
}

#[test]
fn cpu_mc_batch_reports_indeterminate_evaluations_only_for_the_affected_task() {
    use fd_optim::mc_search::{optimize_pose_local_counted, LocalOptWork};

    #[derive(Default)]
    struct InterruptedBatch {
        joint_calls: Cell<usize>,
    }

    impl PoseSearchEvaluator for InterruptedBatch {
        fn active_torsions(&self) -> usize {
            0
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            self.joint_calls.set(self.joint_calls.get() + 1);
            Ok(PoseEvaluation {
                energy: PoseEnergy::default(),
                atom_coords: vec![pose.translation],
                param_gradient: vec![0.0; 6],
            })
        }

        fn optimize_batch_counted(
            &self,
            starts: &[Pose],
            config: &LocalOptConfig,
            budgets: &[usize],
        ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
            assert_eq!(starts.len(), 4);
            assert_eq!(budgets, [4, 4, 4, 4]);
            let completed = optimize_pose_local_counted(self, &starts[0], config, budgets[0]);
            assert!(completed.result.is_ok());

            self.evaluate_pose(&starts[1]).unwrap();
            for _ in 0..budgets[2] {
                self.evaluate_pose(&starts[2]).unwrap();
            }
            let error = SearchError::InvalidConfig("CPU search worker thread panicked");
            Ok(vec![
                completed,
                CountedLocalOptResult::indeterminate(
                    error.clone(),
                    LocalOptWork {
                        energy_only_evaluations: 1,
                        joint_evaluations: 1,
                        other_evaluations: 1,
                    },
                ),
                CountedLocalOptResult::indeterminate(
                    error.clone(),
                    LocalOptWork::joint(budgets[2]),
                ),
                CountedLocalOptResult::complete(Err(error), LocalOptWork::default()),
            ])
        }
    }

    let mut config =
        SearchConfig::new(SearchBoxBounds::new(Vec3::ZERO, Vec3::new(40.0, 40.0, 40.0)).unwrap());
    config.num_chains = 1;
    config.max_init_retries_per_chain = 0;
    config.initial_poses = Some(vec![Pose::identity(0)]);
    config.local_opt.max_evaluations = 4;
    let mut configs = vec![config; 4];

    let evaluator = InterruptedBatch::default();
    let (runs, launches) = search_cpu_mc_batch(&evaluator, &configs, GridCharge::default());
    assert_eq!(launches, 0);
    assert_eq!(runs.len(), configs.len());
    for (run, (expected_total, expected_complete)) in
        runs.into_iter()
            .zip([(1, true), (3, false), (4, false), (0, true)])
    {
        let failure = run.err().expect("the interrupted batch fails");
        assert!(
            failure
                .message
                .contains("CPU search worker thread panicked"),
            "{}",
            failure.message
        );
        assert_eq!(failure.total_evaluations, expected_total);
        assert_eq!(failure.evaluations_complete, expected_complete);
    }
    assert_eq!(evaluator.joint_calls.get(), 6);

    configs[1].local_opt.max_evaluations = 3;
    let (runs, launches) = search_cpu_mc_batch(&evaluator, &configs, GridCharge::default());
    assert_eq!(launches, 0);
    assert_eq!(runs.len(), configs.len());
    assert_eq!(evaluator.joint_calls.get(), 6);
    for run in runs {
        let failure = run.err().expect("the mismatched batch fails validation");
        assert!(failure.message.contains("matching local_opt configuration"));
        assert_eq!(failure.total_evaluations, 0);
        assert!(failure.evaluations_complete);
    }
}

#[test]
fn cpu_search_failure_keeps_observed_work_and_marks_overflow_incomplete() {
    for (unresolved, observed, total, complete) in [
        (true, 4, 4, false),
        (false, 4, 4, false),
        (false, 3, 3, true),
    ] {
        let failure = cpu_search_failure(
            1,
            String::new(),
            LocalOptWork::joint(3),
            unresolved,
            Some(observed),
            0.0,
        );
        assert_eq!(failure.total_evaluations, total);
        assert_eq!(failure.evaluations_complete, complete);
    }

    let overflow = cpu_search_failure(
        1,
        String::new(),
        LocalOptWork {
            joint_evaluations: usize::MAX,
            energy_only_evaluations: 1,
            other_evaluations: 0,
        },
        false,
        None,
        0.0,
    );
    assert_eq!(overflow.total_evaluations, usize::MAX);
    assert!(!overflow.evaluations_complete);
}

#[test]
fn ensemble_mc_evaluator_keeps_failed_solve_work_and_remaining_budget() {
    use fd_optim::mc_search::{optimize_pose_batch_local_counted, run_mc_search_batch_counted};

    #[derive(Default)]
    struct ObservedEvaluator {
        calls: Cell<usize>,
        dispatches: RefCell<Vec<(usize, usize)>>,
    }

    impl PoseSearchEvaluator for ObservedEvaluator {
        fn active_torsions(&self) -> usize {
            0
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            match call {
                2 => return Err(EvalError::OutOfDomain("reject line-search trial")),
                3 => return Err(EvalError::SingularGeometry("abort local solve")),
                _ => {}
            }
            let x = pose.translation;
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    search_objective: x.norm_sq(),
                    ..PoseEnergy::default()
                },
                atom_coords: vec![x],
                param_gradient: vec![2.0 * x.x, 2.0 * x.y, 2.0 * x.z, 0.0, 0.0, 0.0],
            })
        }

        fn optimize_batch_counted(
            &self,
            starts: &[Pose],
            config: &LocalOptConfig,
            budgets: &[usize],
        ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
            assert_eq!(starts.len(), 1);
            self.dispatches
                .borrow_mut()
                .push((self.calls.get(), budgets[0]));
            optimize_pose_batch_local_counted(self, starts, config, budgets)
        }
    }

    let inner = ObservedEvaluator::default();
    let evaluator = EnsembleMcEvaluator {
        inner: &inner,
        local_solves: Cell::new(0),
    };
    let mut config =
        SearchConfig::new(SearchBoxBounds::new(Vec3::ZERO, Vec3::new(40.0, 40.0, 40.0)).unwrap());
    config.num_chains = 1;
    config.max_init_retries_per_chain = 0;
    config.initial_poses = Some(vec![Pose::identity(0)]);
    config.max_total_evaluations = Some(5);
    config.local_opt.max_evaluations = 5;
    config.proposals_per_chain = 4;
    config.mutation_probs.translation = 1.0;
    config.mutation_probs.rotation = 0.0;
    config.mutation_probs.torsion = 0.0;

    let mut results = run_mc_search_batch_counted(&evaluator, &[config], None).unwrap();
    let result = results.pop().unwrap();
    assert_eq!(*inner.dispatches.borrow(), [(0, 5), (1, 4), (4, 1)]);
    assert_eq!(inner.calls.get(), 5);
    assert_eq!(result.work.joint_evaluations, inner.calls.get());
    assert_eq!(
        result.result.accounting.total_joint_evaluations,
        inner.calls.get()
    );
    assert_eq!(result.result.accounting.proposals_rejected_local_failure, 1);
    assert_eq!(result.result.accounting.proposals_attempted, 2);
    assert_eq!(evaluator.local_solves.get(), 3);
    assert_eq!(
        result.result.stop_reason,
        SearchStopReason::EvaluationBudgetExhausted
    );
}

#[test]
fn prepared_cpu_evaluators_match_the_checked_paths_bit_for_bit() {
    let receptor = load_prepared_molecule(&fixture("pdb_complexes/1stp/receptor.fdmol")).unwrap();
    let ligand = load_prepared_molecule(&fixture("pdb_complexes/1stp/ligand.fdmol")).unwrap();
    let box_path = fixture("pdb_complexes/1stp/box.json");
    let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
    let system =
        build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default()).unwrap();
    let grid = ReceptorGrid::build(
        &system,
        &receptor.provenance.input_sha256,
        &receptor.provenance.typing_policy,
        0.5,
    )
    .unwrap();
    let heavy: Vec<usize> = (0..ligand.atoms.len()).collect();
    let grid_eval = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
    let direct_eval = CpuDirectEvaluator::new(&system, &heavy);
    assert!(grid_eval.prepared.is_some() && direct_eval.prepared.is_some());
    let pivot = system.kinematics.pivot_ref();
    for k in 0..12 {
        let t = k as f64;
        let pose = Pose {
            translation: pivot + Vec3::new(0.3 * t.sin(), 0.4 * t.cos(), 0.2 * t - 1.0),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.2 * t, -0.1 * t, 0.3))
                .unwrap(),
            torsions: (0..ligand.active_torsion_count)
                .map(|i| 0.4 * t - 0.3 * i as f64)
                .collect(),
        };
        let shifted = shift_pose_to_kinematics(&system, &pose);
        let checked_grid = to_pose_evaluation(system.evaluate_grid(&grid, &shifted).unwrap());
        let checked_direct = to_pose_evaluation(system.evaluate_direct(&shifted).unwrap());
        for (prepared, checked) in [
            (grid_eval.evaluate_pose(&pose).unwrap(), checked_grid),
            (direct_eval.evaluate_pose(&pose).unwrap(), checked_direct),
        ] {
            assert_eq!(prepared.energy, checked.energy);
            assert_eq!(prepared.atom_coords, checked.atom_coords);
            assert_eq!(
                prepared
                    .param_gradient
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                checked
                    .param_gradient
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
    // An invalid system is not prepared; evaluation reports the checked error.
    let mut broken = system.clone();
    broken.intra_pairs.push((1, 1));
    let fallback = CpuDirectEvaluator::new(&broken, &heavy);
    assert!(fallback.prepared.is_none());
    let pose = Pose::identity(ligand.active_torsion_count);
    assert!(fallback.evaluate_pose(&pose).is_err());
}

#[test]
fn diagonal_preconditioned_local_solve_matches_the_contract_and_restraints_stay_opt_in() {
    use fd_cli::cpu_runtime::optimize_pose_local_diagonal;
    let receptor = load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
    let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
    let box_path = fixture("pdb_complexes/3ptb/box.json");
    let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
    let system =
        build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default()).unwrap();
    let grid = ReceptorGrid::build(
        &system,
        &receptor.provenance.input_sha256,
        &receptor.provenance.typing_policy,
        0.5,
    )
    .unwrap();
    let heavy = heavy_atom_indices(&ligand);
    let start = Pose {
        translation: system.kinematics.pivot_ref() + Vec3::new(0.6, -0.4, 0.5),
        orientation: UnitQuaternion::IDENTITY,
        torsions: vec![0.4],
    };
    for variant in [OptimizerVariant::Opt00Bfgs, OptimizerVariant::Opt01Lbfgs] {
        let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
        let before = evaluator.evaluate_pose(&start).unwrap();
        let config = LocalOptConfig {
            variant,
            ..LocalOptConfig::default()
        };
        let spent_before = evaluator.evaluations();
        let outcome =
            optimize_pose_local_diagonal(&evaluator, &system, &start, &config, 200).unwrap();
        assert!(outcome.pose.validate().is_ok());
        assert!(outcome.energy.search_objective < before.energy.search_objective);
        assert!(outcome.gradient_norm.is_finite());
        // Every objective call and the final re-evaluation are counted.
        assert_eq!(
            evaluator.evaluations() - spent_before,
            outcome.evaluations,
            "{variant:?}"
        );
        assert!(outcome.evaluations <= 200);
    }
    // The budget is exact, down to a single evaluation.
    for budget in [1usize, 2, 3] {
        let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
        let outcome = optimize_pose_local_diagonal(
            &evaluator,
            &system,
            &start,
            &LocalOptConfig::default(),
            budget,
        )
        .unwrap();
        assert!(outcome.evaluations <= budget, "budget {budget}");
        assert_eq!(evaluator.evaluations(), outcome.evaluations);
    }
    // A fresh evaluator rejects optimizers the metric does not support.
    let config = LocalOptConfig {
        variant: OptimizerVariant::Opt02CautiousLbfgs,
        ..LocalOptConfig::default()
    };
    let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
    assert!(optimize_pose_local_diagonal(&evaluator, &system, &start, &config, 50).is_err());

    // Restraints are opt-in: none reproduces the plain evaluator exactly,
    // an empty set adds exactly zero and an active one only adds penalty.
    let plain = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
    let empty = RestraintSet::default();
    let with_empty = CpuGridEvaluator::new(&system, &grid, &heavy, 1)
        .with_restraints(&empty)
        .unwrap();
    let a = plain.evaluate_pose(&start).unwrap();
    let b = with_empty.evaluate_pose(&start).unwrap();
    assert_eq!(a, b);
    let set = RestraintSet::new(vec![fd_scoring::DistanceRestraint {
        ligand_atom: 0,
        target: fd_scoring::RestraintTarget::Point(Vec3::new(40.0, 40.0, 40.0)),
        lower_angstrom: 0.0,
        upper_angstrom: 1.0,
        force_constant: 2.0,
    }]);
    let held = CpuGridEvaluator::new(&system, &grid, &heavy, 1)
        .with_restraints(&set)
        .unwrap();
    let c = held.evaluate_pose(&start).unwrap();
    assert!(c.energy.constraint_penalty > 0.0);
    assert_eq!(c.energy.intermolecular, a.energy.intermolecular);
    assert_eq!(
        c.energy.search_objective,
        a.energy.search_objective + c.energy.constraint_penalty
    );
    let bad = RestraintSet::new(vec![fd_scoring::DistanceRestraint {
        ligand_atom: 10_000,
        ..set.restraints()[0]
    }]);
    assert!(CpuGridEvaluator::new(&system, &grid, &heavy, 1)
        .with_restraints(&bad)
        .is_err());
}

/// 1-D energy along the x translation of the chart: `f(x) = x + a x^2 / 2`.
struct QuadraticAlongX {
    origin: Vec3,
    curvature: f64,
    dof: usize,
    calls: Cell<usize>,
}

impl PoseSearchEvaluator for QuadraticAlongX {
    fn active_torsions(&self) -> usize {
        self.dof - 6
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }
    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.calls.set(self.calls.get() + 1);
        let x = pose.translation.x - self.origin.x;
        let energy = x + 0.5 * self.curvature * x * x;
        let mut param_gradient = vec![0.0; self.dof];
        param_gradient[0] = 1.0 + self.curvature * x;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: energy,
                intramolecular: 0.0,
                box_penalty: 0.0,
                constraint_penalty: 0.0,
                search_objective: energy,
            },
            atom_coords: vec![pose.translation],
            param_gradient,
        })
    }
}

/// Energy `-angle`: the optimizer always wants to rotate further.
struct SpinReward {
    max_angle: Cell<f64>,
}

impl PoseSearchEvaluator for SpinReward {
    fn active_torsions(&self) -> usize {
        1
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }
    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        let angle = 2.0 * pose.orientation.w().abs().clamp(0.0, 1.0).acos();
        self.max_angle.set(self.max_angle.get().max(angle));
        let mut param_gradient = vec![0.0; 7];
        param_gradient[3] = -1.0;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: -angle,
                intramolecular: 0.0,
                box_penalty: 0.0,
                constraint_penalty: 0.0,
                search_objective: -angle,
            },
            atom_coords: vec![pose.translation],
            param_gradient,
        })
    }
}

#[test]
fn diagonal_solve_keeps_the_accepted_point_across_armijo_rejections_and_the_rotation_radius() {
    use fd_cli::cpu_runtime::optimize_pose_local_diagonal;
    let receptor = load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
    let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
    let box_path = fixture("pdb_complexes/3ptb/box.json");
    let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
    let system =
        build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default()).unwrap();
    let start = Pose {
        translation: system.kinematics.pivot_ref(),
        orientation: UnitQuaternion::IDENTITY,
        torsions: vec![0.0],
    };
    let evaluator = QuadraticAlongX {
        origin: start.translation,
        // With the metric scale 1/sqrt(1.001), the first trial lowers the
        // raw energy yet fails the Armijo bound, so the accepted point is
        // the start (z = 0), which a lowest-energy-only cache would drop.
        curvature: 2.0018999,
        dof: 7,
        calls: Cell::new(0),
    };
    let config = LocalOptConfig::default();
    let outcome = optimize_pose_local_diagonal(&evaluator, &system, &start, &config, 2).unwrap();
    assert!(outcome.evaluations <= 2);
    assert_eq!(evaluator.calls.get(), outcome.evaluations);
    assert_eq!(outcome.pose.translation, start.translation);
    assert_eq!(outcome.energy.search_objective, 0.0);

    // The chart radius is enforced exactly like `FixedChartObjective`.
    let tight = LocalOptConfig {
        rotation_chart_radius: 0.1,
        ..LocalOptConfig::default()
    };
    let spinning = SpinReward {
        max_angle: Cell::new(0.0),
    };
    let _ = optimize_pose_local_diagonal(&spinning, &system, &start, &tight, 50);
    let seen = spinning.max_angle.get();
    assert!(seen > 0.0 && seen < 0.1 + 1e-9, "evaluated rotation {seen}");
    let wide = LocalOptConfig::default();
    let spinning = SpinReward {
        max_angle: Cell::new(0.0),
    };
    let _ = optimize_pose_local_diagonal(&spinning, &system, &start, &wide, 50);
    assert!(
        spinning.max_angle.get() > 0.1,
        "the default radius is wider"
    );
}

#[test]
fn cpu_grid_evaluator_aligns_world_anchor_and_lowers_energy() {
    let receptor = load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
    let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
    let box_path = fixture("pdb_complexes/3ptb/box.json");
    let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
    let system =
        build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default()).unwrap();
    let grid = ReceptorGrid::build(
        &system,
        &receptor.provenance.input_sha256,
        &receptor.provenance.typing_policy,
        0.5,
    )
    .unwrap();
    let heavy_indices: Vec<usize> = ligand
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element != Element::H)
        .map(|(i, _)| i)
        .collect();
    let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy_indices, 1);
    let crystal_world = Pose {
        translation: system.kinematics.pivot_ref(),
        orientation: UnitQuaternion::IDENTITY,
        torsions: vec![0.0],
    };
    let eval0 = evaluator.evaluate_pose(&crystal_world).unwrap();
    for (actual, atom) in eval0.atom_coords.iter().zip(&ligand.atoms) {
        assert!((*actual - atom.raw.position_angstrom).norm() < 1e-12);
    }
    let outcome =
        optimize_pose_local(&evaluator, &crystal_world, &LocalOptConfig::default(), 64).unwrap();
    assert!(outcome.energy.search_objective <= eval0.energy.search_objective);
    // Every executed evaluation is observed, so a later failure in a search
    // still reports the work already spent instead of zero.
    let observed = evaluator.observed_evaluations.load(Ordering::Relaxed);
    assert!(observed > 1, "optimizer evaluations must be counted");
    assert_eq!(observed, 1 + outcome.evaluations);
    let failure = SearchFailure {
        resident_proposals: None,
        evaluations_complete: true,
        exit_code: 1,
        message: "later batch failed".into(),
        total_evaluations: observed,
        search_ms: 0.0,
        cuda_kernel_ms: 0.0,
        cuda_htod_ms: 0.0,
        cuda_dtoh_ms: 0.0,
    };
    assert_eq!(failure.total_evaluations, observed);
    let (code, msg): (u8, String) = failure.into();
    assert_eq!((code, msg.as_str()), (1, "later batch failed"));
}

#[test]
fn cuda_grid_and_ligand_desc_match_cpu_system_contract() {
    let receptor = load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
    let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
    let box_path = fixture("pdb_complexes/3ptb/box.json");
    let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
    let system =
        build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default()).unwrap();
    let (header, nodes) = cuda_grid_header(&system, 0.5).unwrap();
    assert_eq!(header.nx as usize, nodes[0]);
    let cpu = ReceptorGrid::build(&system, "hash", "policy", 0.5).unwrap();
    assert_eq!(cpu.node_counts(), nodes);
    assert_eq!(header.num_types as usize, XS_TYPE_COUNT);
    let desc = build_cuda_ligand_desc(&ligand, &system, ScoringKind::Vina.profile()).unwrap();
    assert_eq!(desc.atoms.len(), ligand.atoms.len());
    let non_xs = desc
        .atoms
        .iter()
        .filter(|a| a.type_id == FD_NO_XS_TYPE)
        .count();
    assert_eq!(non_xs, 3);
    assert_eq!(desc.joints.len(), 1);
}

fn base_args(extra: &[&str]) -> Vec<String> {
    let mut args: Vec<String> = [
        "--receptor",
        "r.fdmol",
        "--ligand",
        "l.fdmol",
        "--out-dir",
        "out",
        "--center",
        "0,0,0",
        "--size",
        "20,20,20",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    args.extend(extra.iter().map(|s| (*s).to_owned()));
    args
}

#[test]
fn final_pose_selection_validates_before_restraint_io_and_keeps_archive_defaults() {
    for (flag, value) in [
        ("--rmsd-cutoff", "0"),
        ("--rmsd-cutoff", "NaN"),
        ("--energy-window", "-1"),
        ("--energy-window", "inf"),
    ] {
        let (code, message) = parse_dock_args(&base_args(&[
            "--backend",
            "cpu",
            "--restraints-json",
            "does-not-exist.json",
            flag,
            value,
        ]))
        .err()
        .unwrap();
        assert_eq!(code, 2);
        assert!(message.contains(flag), "{message}");
    }
    let baseline = parse_dock_args(&base_args(&[])).unwrap();
    assert!(baseline.opt_ins.pose_selection.is_default());
    let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(20., 20., 20.)).unwrap();
    let mut cfg = base_search_config(bounds, 42, 1, 1, 1, 9);
    let original = cfg.final_clustering();
    baseline.opt_ins.pose_selection.apply(&mut cfg);
    assert_eq!(original, cfg.final_clustering());
    for window in ["-0.0", "0"] {
        let explicit = parse_dock_args(&base_args(&[
            "--rmsd-cutoff",
            "0.75",
            "--energy-window",
            window,
        ]))
        .unwrap();
        explicit.opt_ins.pose_selection.apply(&mut cfg);
        assert_eq!(cfg.final_clustering().rmsd_cutoff, 0.75);
        assert_eq!(cfg.final_clustering().energy_window.unwrap().to_bits(), 0);
        assert_eq!(cfg.archive_rmsd_cutoff, DEFAULT_RMSD_CUTOFF_ANGSTROM);
        assert_eq!(cfg.energy_window, None);
    }
}

#[test]
fn policy_preset_resident_wide_matches_resident_mc_flag() {
    let preset = parse_dock_args(&base_args(&[
        "--backend",
        "cuda",
        "--policy-preset",
        "resident-wide@1",
    ]))
    .unwrap();
    let flag = parse_dock_args(&base_args(&["--backend", "cuda", "--resident-mc"])).unwrap();
    assert!(preset.resident_mc);
    assert_eq!(preset.exhaustiveness, flag.exhaustiveness);
    assert_eq!(preset.opt_ins.auto_budget, flag.opt_ins.auto_budget);
    assert!(parse_dock_args(&base_args(&["--policy-preset", "legacy@1"])).is_ok());
}

#[test]
fn cooperative_lineage_flag_is_confined_to_one_cooperative_seed() {
    let coop = [
        "--policy-preset",
        STERIC_COOPERATIVE_V1,
        SEARCH_EVALUATION_BUDGET_FLAG,
        "4096",
    ];
    let with = |extra: &[&str]| {
        let args = [&coop[..], &[steric_cooperative::LINEAGE_FLAG], extra].concat();
        parse_dock_args(&base_args(&args))
    };
    let origins = with(&[]).unwrap().opt_ins;
    assert!(origins.audit_steric_lineage && !origins.audit_steric_hard_poses);
    let poses = steric_cooperative::HARD_POSES_FLAG;
    assert!(with(&[poses]).unwrap().opt_ins.audit_steric_hard_poses);
    assert!(parse_dock_args(&base_args(&[&coop[..], &[poses]].concat())).is_err());
    assert!(with(&[poses, poses]).is_err());
    assert!(
        !parse_dock_args(&base_args(&coop))
            .unwrap()
            .opt_ins
            .audit_steric_lineage
    );
    let cuda = with(&["--backend", "cuda", poses]);
    if cfg!(all(target_os = "linux", target_pointer_width = "64")) {
        let cuda = cuda.unwrap();
        assert!(cuda.opt_ins.audit_steric_lineage && cuda.opt_ins.audit_steric_hard_poses);
    } else {
        assert!(cuda.is_err());
    }
    for extra in [
        &["--backend", "cuda", "--resident-mc"][..],
        &["--num-seeds", "2"],
        &["--parquet-dir", "p"],
    ] {
        assert!(with(extra).is_err(), "{extra:?}");
        assert!(with(&[&[poses][..], extra].concat()).is_err(), "{extra:?}");
    }
    let independent = [
        steric_cooperative::LINEAGE_FLAG,
        SEARCH_EVALUATION_BUDGET_FLAG,
        "4096",
    ];
    assert!(parse_dock_args(&base_args(&independent)).is_err());
    for extra in [
        &["--pocket", "x"][..],
        &["--receptor-ensemble", "x"],
        &["--scoring", "ad4"],
    ] {
        for flag in [
            steric_cooperative::LINEAGE_FLAG,
            poses,
            candidate_audit::WORK_FLAG,
        ] {
            let args = base_args(&[&[flag], extra].concat());
            let (code, message) = run(&args).unwrap_err();
            assert_eq!(code, 2);
            assert!(message.contains(flag), "{message}");
        }
    }
}

#[test]
fn counted_cuda_resident_mc_budget_is_explicit_and_fails_closed() {
    let cap = [
        "--backend",
        "cuda",
        "--resident-mc",
        SEARCH_EVALUATION_BUDGET_FLAG,
        "4097",
    ];
    let bounded = parse_dock_args(&base_args(&cap)).unwrap();
    assert_eq!(bounded.opt_ins.search_evaluation_budget, Some(4097));
    assert!(!bounded.opt_ins.steric_control);
    let control = |n: &str| {
        parse_dock_args(&base_args(
            &[&cap[..], &["--exhaustiveness", n, STERIC_CONTROL]].concat(),
        ))
    };
    assert!(control("16").unwrap().opt_ins.steric_control);
    assert!(control("17").is_err());
    assert!(parse_dock_args(&base_args(&[
        "--backend",
        "cuda",
        "--resident-mc",
        "--exhaustiveness",
        "16",
        STERIC_CONTROL
    ]))
    .is_err());
    let trace = candidate_audit::WORK_FLAG;
    let observed = parse_dock_args(&base_args(&[&cap[..], &[trace]].concat())).unwrap();
    assert!(!bounded.opt_ins.audit_resident_work && observed.opt_ins.audit_resident_work);
    assert!(!observed.opt_ins.audit_every_step && !observed.opt_ins.audit_resident_candidates);
    let coop = [
        "--backend",
        "cuda",
        "--policy-preset",
        STERIC_COOPERATIVE_V1,
        SEARCH_EVALUATION_BUDGET_FLAG,
        "4097",
    ];
    let test = |flag| parse_dock_args(&base_args(&[&coop[..], &[flag]].concat()));
    if cfg!(all(target_os = "linux", target_pointer_width = "64")) {
        assert!(test(STERIC_CONTROL).unwrap().opt_ins.steric_control);
        let re = test(STERIC_RE8_FLAG).unwrap();
        assert_eq!(re.search_execution(), crate::manifest::STERIC_RE8);
        assert_eq!(re.strategy_id(), crate::manifest::STERIC_RE8);
        for flag in [STERIC_CONTROL, steric_cooperative::LINEAGE_FLAG] {
            assert!(
                parse_dock_args(&base_args(&[&coop[..], &[STERIC_RE8_FLAG, flag]].concat()))
                    .is_err()
            );
        }
        assert!(parse_dock_args(&base_args(&[&cap[..], &[STERIC_RE8_FLAG]].concat())).is_err());
        assert!(test(trace).err().unwrap().1.contains(trace));
    } else {
        assert!(test(STERIC_CONTROL).is_err());
        assert!(test(trace).is_err());
    }
    for invalid in [
        &[trace][..],
        &["--backend", "cuda", "--resident-mc", trace],
        &[
            "--backend",
            "cpu",
            SEARCH_EVALUATION_BUDGET_FLAG,
            "4097",
            trace,
        ],
        &[
            "--backend",
            "cuda",
            "--policy-preset",
            STERIC_COOPERATIVE_V1,
            SEARCH_EVALUATION_BUDGET_FLAG,
            "4097",
            trace,
        ],
    ] {
        assert!(parse_dock_args(&base_args(invalid)).is_err());
    }
    assert!(bounded.resident_mc && !bounded.auto_optimizer);
    assert_eq!(bounded.optimizer, OptimizerVariant::Opt00Bfgs);
    let (code, message) = bounded
        .optimizer_for_ligand(MAX_BFGS_DIMENSION - 5)
        .unwrap_err();
    assert_eq!(code, 2);
    assert!(message.contains("omit --search-evaluation-budget and use --optimizer opt01"));
    let caps = |a, b| resident_group_budget(16, [a, b].into_iter());
    assert_eq!(caps(None, None).unwrap(), None);
    assert_eq!(caps(Some(17), Some(17)).unwrap(), Some(17));
    assert!(caps(Some(16), None).is_err());
    assert!(caps(Some(16), Some(17)).is_err());
    assert!(caps(Some(15), Some(15)).is_err());
    assert!(caps(Some(u32::MAX as usize), Some(u32::MAX as usize)).is_err());
    let at_limit = |budget: &str| {
        let mut args = cap;
        args[4] = budget;
        parse_dock_args(&base_args(
            &[&args[..], &["--exhaustiveness", "16"]].concat(),
        ))
    };
    let parsed = at_limit("16").unwrap();
    assert_eq!(parsed.opt_ins.search_evaluation_budget, Some(16));
    assert!(at_limit("15").is_err());
    for extra in [
        &["--policy-preset", "resident-wide@1"][..],
        &["--optimizer", "opt01"],
        &["--scoring", "vinardo"],
        &["--refine-direct", "rescore"],
        &["--rmsd-metric", "symmetry"],
        &["--init-sampler", "halton"],
        &["--num-seeds", "2"],
        &["--device-diversity"],
        &[candidate_audit::FLAG],
        &[candidate_audit::EVERY_STEP_FLAG],
        &[candidate_audit::FINAL_BANK_FLAG],
    ] {
        let args = [&cap[..], extra].concat();
        assert!(parse_dock_args(&base_args(&args)).is_err(), "{args:?}");
    }
    // Resident MC chosen by policy or CUDA Halton starts is not explicit.
    for implicit in [
        &["--backend", "cuda", "--policy-preset", "resident-wide@1"][..],
        &["--backend", "cuda", "--init-sampler", "halton"],
        &["--backend", "cuda"],
    ] {
        let args = [implicit, &[SEARCH_EVALUATION_BUDGET_FLAG, "4097"]].concat();
        assert!(parse_dock_args(&base_args(&args)).is_err(), "{args:?}");
    }
    for raw in ["4294967295", "4294967296"] {
        let mut reserved = cap;
        reserved[4] = raw;
        let (_, message) = parse_dock_args(&base_args(&reserved)).err().unwrap();
        assert!(message.contains("below u32::MAX"), "{raw}: {message}");
    }
    let mut malformed = cap;
    malformed[4] = "-1";
    assert!(parse_dock_args(&base_args(&malformed)).is_err());
}

#[test]
fn screen_admission_charges_spare_prepared_capacity_without_changing_scientific_budget() {
    let ligand = fixture("pdb_complexes/3ptb/ligand.fdmol");
    let receptor = fixture("pdb_complexes/3ptb/receptor.fdmol");
    let box_path = fixture("pdb_complexes/3ptb/box.json");
    let cfg = parse_dock_args(
        &[
            "--backend",
            "cpu",
            "--receptor",
            receptor.to_str().unwrap(),
            "--ligand",
            ligand.to_str().unwrap(),
            "--box-json",
            box_path.to_str().unwrap(),
            "--out-dir",
            "unused-screen-admission",
            "--num-modes",
            "3",
        ]
        .map(str::to_owned),
    )
    .unwrap();
    let mut prepared = PreparedDock::prepare(&cfg).unwrap();
    let original = crate::screen::task_spec(0, &prepared, "grid", false).unwrap();
    fn grow<T: PartialEq + std::fmt::Debug + Clone>(slab: &mut Vec<T>) -> u64 {
        let original = slab.clone();
        let before = slab.capacity();
        slab.reserve_exact(before + 37);
        assert_eq!(*slab, original);
        ((slab.capacity() - before) * std::mem::size_of::<T>()) as u64
    }
    let added = grow(&mut prepared.receptor_bytes)
        + grow(&mut prepared.ligand_bytes)
        + grow(&mut std::sync::Arc::make_mut(&mut prepared.receptor).atoms)
        + grow(&mut prepared.ligand.atoms)
        + grow(&mut prepared.system.receptor_sites)
        + grow(&mut prepared.system.ligand_sites)
        + grow(&mut prepared.system.intra_pairs)
        + grow(&mut prepared.heavy_indices);
    let expanded = crate::screen::task_spec(0, &prepared, "grid", false).unwrap();
    let mut expected_work = original.work;
    expected_work.host_bytes += added;
    assert!(added > 0);
    assert_eq!(expanded.work, expected_work);
    assert_eq!(expanded.budget, original.budget);
}

#[test]
fn receptor_reuse_revalidates_both_files_and_retains_no_molecule() {
    use std::sync::Arc;
    let scratch = Scratch::new("fd-receptor-reuse");
    let manifest = scratch.0.join("receptor.fdmol");
    let pdbqt = scratch.0.join("receptor.pdbqt");
    let source = fixture("pdb_complexes/3ptb/receptor.fdmol");
    let original = std::fs::read(&source).unwrap();
    std::fs::write(&manifest, &original).unwrap();
    std::fs::copy(source.with_extension("pdbqt"), &pdbqt).unwrap();
    let mut cache = fd_chem::molecule::PreparedFileReuse::default();
    let (a, _) = cache.load(&manifest).unwrap();
    let (b, _) = cache.load(&manifest).unwrap();
    assert!(Arc::ptr_eq(&a, &b));
    let other = scratch.0.join("other");
    std::fs::create_dir(&other).unwrap();
    let copy = other.join("receptor.fdmol");
    std::fs::write(&copy, &original).unwrap();
    assert!(cache.load(&copy).is_err());
    std::fs::write(other.join("receptor.pdbqt"), b"different").unwrap();
    assert!(cache.load(&copy).is_err());
    std::fs::copy(&pdbqt, other.join("receptor.pdbqt")).unwrap();
    let (same, bytes) = cache.load(&copy).unwrap();
    assert!(Arc::ptr_eq(&a, &same));
    assert_eq!(bytes, original);
    std::fs::write(
        &manifest,
        [b"# changed metadata\n".as_slice(), &original].concat(),
    )
    .unwrap();
    let (c, _) = cache.load(&manifest).unwrap();
    assert!(!Arc::ptr_eq(&a, &c));
    let weak = Arc::downgrade(&c);
    std::fs::write(&pdbqt, b"corrupt").unwrap();
    assert!(cache.load(&manifest).is_err());
    std::fs::remove_file(&pdbqt).unwrap();
    assert!(cache.load(&manifest).is_err());
    drop(c);
    assert!(weak.upgrade().is_none());
}

#[test]
fn empirical_selection_swaps_preserve_source_indices_and_allocations() {
    for selected in [&[][..], &[3], &[3, 0, 1], &[2, 3, 1, 0], &[0, 1, 2, 3]] {
        let mut rows: Vec<_> = (0..4).map(|i| vec![i; 64]).collect();
        let pointers: Vec<_> = rows.iter().map(Vec::as_ptr).collect();
        for (dst, src) in selection_swaps(rows.len(), selected)
            .unwrap()
            .into_iter()
            .enumerate()
        {
            rows.swap(dst, src);
        }
        for (row, &idx) in rows.iter().zip(selected) {
            assert_eq!(row.as_ptr(), pointers[idx]);
            assert_eq!(row[0], idx);
        }
    }
    assert!(selection_swaps(3, &[2, 0, 2]).is_err());
    assert!(selection_swaps(3, &[3]).is_err());
}

#[test]
fn empirical_reuse_is_weak_and_charged_per_live_task() {
    use std::sync::Arc;
    let cfg = cpu_3ptb_args(1, BudgetValue::Explicit(32));
    let mut reuse = EmpiricalReuse::default();
    let mut files = Default::default();
    let mut prepare = || PreparedDock::prepare_reusing(&cfg, Some(&mut files), None, None).unwrap();
    let mut first = prepare();
    let mut second = prepare();
    assert!(first.empirical_receptor.is_none());
    let before = first.prepared_host_payload_bytes().unwrap();
    first.share_empirical_receptor(&mut reuse).unwrap();
    second.share_empirical_receptor(&mut reuse).unwrap();
    let cache = first.empirical_receptor.as_ref().unwrap();
    assert!(Arc::ptr_eq(
        cache,
        second.empirical_receptor.as_ref().unwrap()
    ));
    assert!(cache.charge > 0);
    assert_eq!(
        first.prepared_host_payload_bytes().unwrap(),
        before + cache.charge
    );
    let mut distinct = PreparedDock::prepare(&cfg).unwrap();
    distinct.share_empirical_receptor(&mut reuse).unwrap();
    assert!(!Arc::ptr_eq(
        cache,
        distinct.empirical_receptor.as_ref().unwrap()
    ));
    drop(distinct);
    assert!(reuse.prior.upgrade().is_none());
}

#[test]
fn prepared_payload_charges_struct_preview_buffers_box_source_and_remarks() {
    let ligand = fixture("pdb_complexes/3ptb/ligand.fdmol");
    let receptor = fixture("pdb_complexes/3ptb/receptor.fdmol");
    let box_path = fixture("pdb_complexes/3ptb/box.json");
    let cfg = parse_dock_args(
        &[
            "--backend",
            "cpu",
            "--receptor",
            receptor.to_str().unwrap(),
            "--ligand",
            ligand.to_str().unwrap(),
            "--box-json",
            box_path.to_str().unwrap(),
            "--out-dir",
            "unused-payload",
        ]
        .map(str::to_owned),
    )
    .unwrap();
    let mut prepared = PreparedDock::prepare(&cfg).unwrap();
    prepared.box_source = String::new();
    std::sync::Arc::make_mut(&mut prepared.receptor).remarks = Vec::new();
    prepared.ligand.remarks = Vec::new();
    let bytes = |p: &PreparedDock| p.prepared_host_payload_bytes().unwrap();
    let empty = bytes(&prepared);

    prepared.parquet_sources = Some(ParquetSources::Preview([Vec::new(), Vec::new()]));
    assert_eq!(bytes(&prepared), empty);
    let (first, second) = (Vec::with_capacity(41), Vec::with_capacity(43));
    let preview = (first.capacity() + second.capacity()) as u64;
    prepared.parquet_sources = Some(ParquetSources::Preview([first, second]));
    assert_eq!(bytes(&prepared), empty + preview);

    // Distinct capacities expose a skipped or repeated digest or role.
    let (receptor, receptor_text) =
        crate::result_dataset::VerifiedInput::with_digest_capacities([67, 131, 257]);
    let (ligand, ligand_text) =
        crate::result_dataset::VerifiedInput::with_digest_capacities([521, 1031, 2053]);
    prepared.parquet_sources = Some(ParquetSources::Canonical([receptor, ligand]));
    assert_eq!(bytes(&prepared), empty + receptor_text + ligand_text);
    prepared.parquet_sources = None;

    prepared.box_source = String::with_capacity(47);
    assert_eq!(
        bytes(&prepared),
        empty + prepared.box_source.capacity() as u64
    );
    prepared.box_source = String::new();

    for receptor_side in [true, false] {
        let mut remarks = Vec::with_capacity(3);
        remarks.push(String::new());
        let slab = (remarks.capacity() * std::mem::size_of::<String>()) as u64;
        let molecule = if receptor_side {
            std::sync::Arc::make_mut(&mut prepared.receptor)
        } else {
            &mut prepared.ligand
        };
        molecule.remarks = remarks;
        assert_eq!(bytes(&prepared), empty + slab);
        let molecule = if receptor_side {
            std::sync::Arc::make_mut(&mut prepared.receptor)
        } else {
            &mut prepared.ligand
        };
        molecule.remarks[0].reserve_exact(53);
        let text = molecule.remarks[0].capacity() as u64;
        assert_eq!(bytes(&prepared), empty + slab + text);
        std::sync::Arc::make_mut(&mut prepared.receptor).remarks = Vec::new();
        prepared.ligand.remarks = Vec::new();
    }

    // With the directly owned vectors empty, only the inline struct (counted
    // once) and the joint index lists remain.
    prepared.receptor_bytes = Vec::new();
    prepared.ligand_bytes = Vec::new();
    for molecule in [
        std::sync::Arc::make_mut(&mut prepared.receptor),
        &mut prepared.ligand,
    ] {
        molecule.atoms = Vec::new();
        molecule.bonds = Vec::new();
        molecule.branches = Vec::new();
        molecule.root_atom_indices = Vec::new();
    }
    prepared.system.receptor_sites = Vec::new();
    prepared.system.ligand_sites = Vec::new();
    prepared.system.intra_pairs = Vec::new();
    prepared.heavy_indices = Vec::new();
    let joints: usize = prepared
        .system
        .kinematics
        .joints()
        .iter()
        .map(|joint| joint.moving_atoms.capacity() * std::mem::size_of::<usize>())
        .sum();
    assert_eq!(
        bytes(&prepared),
        (std::mem::size_of::<PreparedDock>()
            + std::mem::size_of::<(PreparedMolecule, usize, usize)>()
            + joints) as u64
    );
}

#[test]
fn screen_finish_omits_ensemble_poses_and_preserves_published_pose_artifacts() {
    let scratch = Scratch::new("ferrumdock-screen-finish");
    let output = scratch.0.join("out");
    let ligand = fixture("pdb_complexes/3ptb/ligand.fdmol");
    let receptor = fixture("pdb_complexes/3ptb/receptor.fdmol");
    let box_path = fixture("pdb_complexes/3ptb/box.json");
    let cfg = parse_dock_args(
        &[
            "--backend",
            "cpu",
            "--receptor",
            receptor.to_str().unwrap(),
            "--ligand",
            ligand.to_str().unwrap(),
            "--box-json",
            box_path.to_str().unwrap(),
            "--out-dir",
            output.to_str().unwrap(),
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "3",
            "--local-evals",
            "32",
            "--num-modes",
            "3",
            "--cpu-threads",
            "1",
            "--spacing",
            "1.0",
        ]
        .map(str::to_owned),
    )
    .unwrap();
    let prepared = PreparedDock::prepare(&cfg).unwrap();
    let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
    let search = || prepared.search(&grid, None, grid.charge).unwrap();
    let default = prepared
        .finish_nodes(
            grid.nodes(),
            search(),
            "miss",
            TotalClock::Phases,
            RefineDirectMode::None,
        )
        .unwrap();
    assert_eq!(default.ensemble_poses.len(), default.modes_written);
    assert!(default.modes_written > 0);
    assert_eq!(
        default.ensemble_poses[0].reported_score,
        default.best_reported_score
    );
    assert_eq!(
        default.ensemble_poses[0].heavy_coords.len(),
        prepared.heavy_indices.len()
    );
    let artifacts = || {
        ["poses.pdbqt", "poses.sdf", "scores.tsv"].map(|name| fs::read(output.join(name)).unwrap())
    };
    let expected = artifacts();

    let compact = prepared
        .finish_nodes_with_refinement_spend(
            grid.nodes(),
            search(),
            "miss",
            TotalClock::Phases,
            RefineDirectMode::None,
            None,
            EnsemblePoses::Omit,
            &mut RefinementSpend::default(),
        )
        .unwrap();
    assert!(compact.ensemble_poses.is_empty());
    assert_eq!(compact.modes_written, default.modes_written);
    assert_eq!(compact.best_reported_score, default.best_reported_score);
    assert_eq!(compact.total_evaluations, default.total_evaluations);
    assert_eq!(artifacts(), expected);
    fs::remove_dir_all(output).unwrap();
}

fn start_fixture(name: &str) -> PreparedDock {
    start_fixture_with_args(name, &["--backend", "cpu"])
}

fn start_fixture_with_args(name: &str, args: &[&str]) -> PreparedDock {
    let mut cfg = parse_dock_args(&base_args(args)).unwrap();
    let path = |file: &str| {
        fixture(&format!("pdb_complexes/{name}/{file}"))
            .display()
            .to_string()
    };
    cfg.receptor_path = path("receptor.fdmol");
    cfg.ligand_path = path("ligand.fdmol");
    cfg.box_spec = BoxSpec::JsonFile(path("box.json"));
    PreparedDock::prepare(&cfg).unwrap()
}

#[test]
fn polling_preserves_pending_storage_and_fifo_across_wraparound() {
    let mut q = std::collections::VecDeque::from([1, 2, 3, 4, 5]);
    q.pop_front();
    q.push_back(6);
    let ptr = q.as_slices().0.as_ptr();
    let capacity = q.capacity();
    assert!(poll_pending_slots(&mut q, |_| Some(Ok(false))).is_empty());
    assert_eq!(q.as_slices().0.as_ptr(), ptr);
    let mut visited = Vec::new();
    let ready = poll_pending_slots(&mut q, |id| {
        visited.push(id);
        match id {
            3 => Some(Ok(true)),
            4 => Some(Err(fd_cuda::CudaError::InvalidInput("query"))),
            5 => None,
            _ => Some(Ok(false)),
        }
    });
    assert_eq!(visited, [2, 3, 4, 5, 6]);
    assert_eq!(
        ready,
        [
            (3, None),
            (4, Some(fd_cuda::CudaError::InvalidInput("query")))
        ]
    );
    assert_eq!(q, [2, 6]);
    assert_eq!(q.capacity(), capacity);
}

#[test]
fn torsion_bank_keeps_random_rigid_starts_and_four_resident_attempts() {
    let prepare = |sampler| {
        start_fixture_with_args(
            "1stp",
            &[
                "--backend",
                "cuda",
                "--resident-mc",
                "--exhaustiveness",
                "6",
                "--init-sampler",
                sampler,
            ],
        )
    };
    let random = prepare("random");
    let bank = prepare("torsion-bank");
    let attempts =
        |cfg: &SearchConfig| build_resident_chunk_options(cfg).unwrap().max_init_attempts;
    let mut scratch = Vec::new();
    for seed in [42, 43, 99] {
        let plain = random.clone_for_seed(seed, format!("plain-{seed}"));
        let seeded = bank.clone_for_seed(seed, format!("bank-{seed}"));
        assert!(plain.search_cfg.initial_torsions.is_none());
        let angles = seeded.search_cfg.initial_torsions.as_ref().unwrap();
        for task in [&plain, &seeded] {
            assert!(task.search_cfg.initial_poses.is_none());
            assert_eq!(attempts(&task.search_cfg), 4);
        }
        let fresh = |task: &PreparedDock| {
            generate_resident_starts::<false>(&task.search_cfg, &task.system, Vec::new()).unwrap()
        };
        let mut expected = fresh(&plain);
        let actual = fresh(&seeded);
        assert_eq!(expected.len(), 6);
        assert_eq!(angles.len(), expected.len());
        assert!(expected
            .iter()
            .zip(&actual)
            .any(|(a, b)| a.torsions != b.torsions));
        // Only the bank angles may change, never the rigid draw (including signed zeros).
        for (pose, row) in expected.iter_mut().zip(angles) {
            pose.torsions = row.iter().map(|&v| v as f32).collect();
        }
        scratch =
            resident_chain_starts_reusing(&seeded.search_cfg, &seeded.system, scratch).unwrap();
        for starts in [&actual, &scratch] {
            assert_eq!(starts.len(), expected.len());
            assert!(starts
                .iter()
                .zip(&expected)
                .all(|(a, b)| same_pose_bits(a, b)));
        }
    }
    let mut explicit = bank.search_cfg.clone();
    explicit.max_init_retries_per_chain = 0;
    explicit.initial_torsions = None;
    explicit.initial_poses = Some(vec![
        Pose::identity(bank.system.kinematics.joints().len());
        explicit.num_chains
    ]);
    assert_eq!(attempts(&explicit), 1);
}

#[test]
fn reused_starts_replace_every_angle_and_preserve_signed_zero() {
    let mut scratch = Vec::new();
    for (name, width, seed) in [
        ("1hsg", 1024, 42),
        ("3ptb", 1024, 44),
        ("1stp", 3, 46),
        ("10gs", 17, 42),
    ] {
        let task = start_fixture(name);
        let mut cfg = task.search_cfg.clone();
        cfg.num_chains = width;
        cfg.seed = seed;
        let nt = task.system.kinematics.joints().len();
        for bank in [true, false] {
            cfg.initial_torsions = bank.then(|| vec![vec![-0.; nt]; width]);
            let fresh = resident_chain_starts(&cfg, &task.system).unwrap();
            let prev = (!bank).then(|| {
                scratch
                    .iter()
                    .map(|p: &LocalOptPoseF32| p.torsions.as_ptr())
                    .collect::<Vec<_>>()
            });
            scratch = resident_chain_starts_reusing(&cfg, &task.system, scratch).unwrap();
            if let Some(ptrs) = prev {
                assert!(scratch
                    .iter()
                    .zip(ptrs)
                    .all(|(p, ptr)| p.torsions.as_ptr() == ptr));
            }
            assert_eq!(fresh.len(), width);
            assert_eq!(scratch.len(), width);
            for (a, b) in scratch.iter().zip(&fresh) {
                assert!(same_pose_bits(a, b));
                if bank {
                    assert!(a
                        .torsions
                        .iter()
                        .all(|v| v.to_bits() == (-0.0f32).to_bits()));
                }
            }
        }
        cfg.initial_torsions = Some(vec![vec![f64::NAN; nt + 1]; width]);
        assert_eq!(
            resident_chain_starts(&cfg, &task.system).unwrap_err(),
            resident_chain_starts_reusing(&cfg, &task.system, scratch.clone()).unwrap_err()
        );
    }
}

#[test]
#[ignore = "release CPU MC start generation timing"]
fn benchmark_resident_starts() {
    for name in ["1hsg", "3ptb", "10gs", "1stp"] {
        let task = start_fixture(name);
        let mut cfg = task.search_cfg.clone();
        cfg.num_chains = 1024;
        let mut scratch = Vec::new();
        for (i, arm) in "ABABBABAABABBABAABABBA".chars().enumerate() {
            let mut ns = 0;
            for seed in 42..106 {
                cfg.seed = seed;
                let now = Instant::now();
                if arm == 'A' {
                    let starts = resident_chain_starts(&cfg, &task.system).unwrap();
                    std::hint::black_box(&starts);
                } else {
                    scratch = resident_chain_starts_reusing(&cfg, &task.system, scratch).unwrap();
                    std::hint::black_box(&scratch);
                }
                ns += now.elapsed().as_nanos();
            }
            if i >= 2 {
                eprintln!("STARTS {name} {arm} {ns}");
            }
        }
    }
}

#[test]
fn cuda_halton_automatically_uses_resident_starts_with_one_attempt() {
    let cfg = parse_dock_args(&base_args(&[
        "--backend",
        "cuda",
        "--init-sampler",
        "halton",
        "--exhaustiveness",
        "3",
    ]))
    .unwrap();
    let mut cfg = cfg;
    cfg.receptor_path = fixture("pdb_complexes/3ptb/receptor.fdmol")
        .display()
        .to_string();
    cfg.ligand_path = fixture("pdb_complexes/3ptb/ligand.fdmol")
        .display()
        .to_string();
    cfg.box_spec = BoxSpec::JsonFile(fixture("pdb_complexes/3ptb/box.json").display().to_string());
    let task = PreparedDock::prepare(&cfg).unwrap();
    assert!(task.cfg.resident_mc);
    let poses = resident_chain_starts(&task.search_cfg, &task.system).unwrap();
    let reference = task.search_cfg.initial_poses.as_ref().unwrap();
    assert_eq!(poses.len(), 3);
    for (actual, start) in poses.iter().zip(reference) {
        let v = start.translation - task.system.kinematics.pivot_ref();
        assert_eq!(actual.translation, [v.x as f32, v.y as f32, v.z as f32]);
        assert_eq!(
            actual.torsions,
            start.torsions.iter().map(|&t| t as f32).collect::<Vec<_>>()
        );
    }
    assert_eq!(
        build_resident_chunk_options(&task.search_cfg)
            .unwrap()
            .max_init_attempts,
        1
    );
    let mut invalid = task.search_cfg.clone();
    invalid.max_init_retries_per_chain = 1;
    assert!(resident_chain_starts(&invalid, &task.system).is_err());
}

#[test]
fn cuda_random_and_explicit_resident_keep_their_seeded_execution_paths() {
    let default = parse_dock_args(&base_args(&["--backend", "cuda"])).unwrap();
    assert!(!default.resident_mc);
    let random = parse_dock_args(&base_args(&[
        "--backend",
        "cuda",
        "--init-sampler",
        "random",
    ]))
    .unwrap();
    assert!(!random.resident_mc);
    let resident = parse_dock_args(&base_args(&["--backend", "cuda", "--resident-mc"])).unwrap();
    assert!(resident.resident_mc);
    // Explicit starts spend one initialization solve. Legacy random starts
    // may spend four, so only Halton fits this per-chain device budget.
    assert!(validate_resident_budget(1, u32::MAX as usize / 2, true).is_ok());
    assert!(validate_resident_budget(1, u32::MAX as usize / 2, false).is_err());
}

#[test]
fn resident_csa_accepts_only_the_explicit_native_configuration() {
    let flags = [
        "--backend",
        "cuda",
        "--search-strategy",
        "csa",
        "--init-sampler",
        "halton",
        "--resident-csa",
    ];
    let native = parse_dock_args(&base_args(&flags)).unwrap();
    assert_eq!(native.search_execution(), "resident-csa");
    assert_eq!(fallback_cuda_mapping_label(&native), "thread-per-pose");
    assert!(!native.resident_mc);
    let host = parse_dock_args(&base_args(&flags[..4])).unwrap();
    assert_eq!(host.search_execution(), "host-mc");

    for (extras, expected) in [
        (&["--optimizer", "opt01"][..], "--optimizer opt00"),
        (
            &["--cuda-mapping", "warp"][..],
            "--cuda-mapping auto or thread",
        ),
        (&["--rmsd-metric", "symmetry"][..], "--rmsd-metric direct"),
        (&["--device-diversity"][..], "omit --device-diversity"),
        (&["--scoring", "ad4"][..], "ad4"),
    ] {
        let mut options = flags.to_vec();
        options.extend(extras);
        let error = parse_dock_args(&base_args(&options)).err().unwrap();
        assert_eq!(error.0, 2, "{options:?}");
        assert!(error.1.contains(expected), "{}", error.1);
    }
    for (index, value, expected) in [
        (1, "cpu", "--backend cuda"),
        (3, "lga", "--search-strategy csa"),
        (5, "random", "--init-sampler halton"),
    ] {
        let mut options = flags;
        options[index] = value;
        let error = parse_dock_args(&base_args(&options)).err().unwrap();
        assert_eq!(error.0, 2, "{options:?}");
        assert!(error.1.contains(expected), "{}", error.1);
    }
    assert!(native.optimizer_for_ligand(MAX_BFGS_DIMENSION - 5).is_err());
}

#[test]
fn resident_csa_keeps_the_cpu_halton_cohort_and_seed_order() {
    let fixture_config = |backend: &str, resident| {
        let mut flags = vec![
            "--backend",
            backend,
            "--search-strategy",
            "csa",
            "--init-sampler",
            "halton",
            "--seed",
            "41",
            "--exhaustiveness",
            "3",
        ];
        if resident {
            flags.push("--resident-csa");
        }
        let mut cfg = parse_dock_args(&base_args(&flags)).unwrap();
        cfg.receptor_path = fixture("pdb_complexes/3ptb/receptor.fdmol")
            .display()
            .to_string();
        cfg.ligand_path = fixture("pdb_complexes/3ptb/ligand.fdmol")
            .display()
            .to_string();
        cfg.box_spec =
            BoxSpec::JsonFile(fixture("pdb_complexes/3ptb/box.json").display().to_string());
        PreparedDock::prepare(&cfg).unwrap()
    };
    let reference = fixture_config("cpu", false);
    let actual = fixture_config("cuda", true);
    let starts = actual.search_cfg.initial_poses.as_ref().unwrap();
    assert_eq!(starts.len(), 6);
    assert_eq!(Some(starts), reference.search_cfg.initial_poses.as_ref());
    assert_eq!(actual.search_cfg.max_init_retries_per_chain, 0);
    for seed in [42, 43] {
        let actual = actual.clone_for_seed(seed, "out".to_owned());
        let reference = reference.clone_for_seed(seed, "out".to_owned());
        assert_eq!(
            actual.search_cfg.initial_poses,
            reference.search_cfg.initial_poses
        );
        assert_ne!(actual.search_cfg.initial_poses.as_ref().unwrap(), starts);
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[test]
fn resident_csa_failure_keeps_exact_and_unresolved_work_distinct() {
    for (unresolved, expected) in [(0, "exact"), (12, "lower_bound")] {
        let failure = resident_csa_failure(
            1,
            "incomplete GPU request".to_owned(),
            fd_cuda::population::ResidentCsaWork {
                joint_evaluations: 7,
                unresolved,
                ..fd_cuda::population::ResidentCsaWork::default()
            },
            Instant::now(),
        );
        assert_eq!(failure.total_evaluations, 7);
        assert_eq!(failure.evaluations_complete, unresolved == 0);
        assert!(failure.message.contains(&format!("accounting={expected}")));
    }
}

#[test]
fn implicit_and_explicit_optimizers_respect_the_dense_bfgs_limit() {
    let max_torsions = MAX_BFGS_DIMENSION - 6;
    let implicit = parse_dock_args(&base_args(&[])).unwrap();
    assert_eq!(
        implicit.optimizer_for_ligand(max_torsions).unwrap(),
        OptimizerVariant::Opt00Bfgs
    );
    assert_eq!(
        implicit.optimizer_for_ligand(max_torsions + 1).unwrap(),
        OptimizerVariant::Opt01Lbfgs
    );
    let dense = parse_dock_args(&base_args(&["--optimizer", "opt00"])).unwrap();
    assert!(dense.optimizer_for_ligand(max_torsions + 1).is_err());
    let pinned = parse_dock_args(&base_args(&["--optimizer", "opt02"])).unwrap();
    assert_eq!(
        pinned.optimizer_for_ligand(max_torsions + 1).unwrap(),
        OptimizerVariant::Opt02CautiousLbfgs
    );
}

#[test]
fn cuda_rejects_local_evals_above_u32_as_usage_error() {
    let err = checked_effort_for_backend(BackendKind::Cuda, 1, 1, 4_294_967_296).unwrap_err();
    assert_eq!(err.0, 2);
    assert!(checked_effort_for_backend(BackendKind::Cuda, 1, 1, u32::MAX as usize).is_ok());
    let mut args = base_args(&["--backend", "cuda", "--local-evals", "4294967296"]);
    assert_eq!(parse_dock_args(&args).err().map(|e| e.0), Some(2));
    args.clear();
}

#[test]
fn cuda_accepts_every_optimizer_and_scoring_profile_flag() {
    for opt in ["opt00", "opt01", "opt02", "opt03"] {
        let cfg = parse_dock_args(&base_args(&["--backend", "cuda", "--optimizer", opt])).unwrap();
        assert_eq!(cfg.backend, BackendKind::Cuda);
        assert_eq!(cfg.scoring, ScoringKind::Vina);
    }
    let cfg = parse_dock_args(&base_args(&["--scoring", "vinardo"])).unwrap();
    assert_eq!(cfg.scoring, ScoringKind::Vinardo);
    let err = parse_dock_args(&base_args(&["--scoring", "gnina"]))
        .err()
        .unwrap();
    assert_eq!(err.0, 2);
    assert!(err.1.contains("vina, vinardo"));
}

#[test]
fn cpu_ordinal_and_conflicting_box_flags_are_rejected_explicitly() {
    let cpu_ord = parse_dock_args(&[
        "--receptor".to_owned(),
        "r.fdmol".to_owned(),
        "--ligand".to_owned(),
        "l.fdmol".to_owned(),
        "--out-dir".to_owned(),
        "out".to_owned(),
        "--center".to_owned(),
        "0,0,0".to_owned(),
        "--size".to_owned(),
        "20,20,20".to_owned(),
        "--device-ordinal".to_owned(),
        "0".to_owned(),
    ])
    .err()
    .unwrap();
    assert_eq!(cpu_ord.0, 2);

    let conflict = parse_dock_args(&[
        "--receptor".to_owned(),
        "r.fdmol".to_owned(),
        "--ligand".to_owned(),
        "l.fdmol".to_owned(),
        "--out-dir".to_owned(),
        "out".to_owned(),
        "--box-json".to_owned(),
        "b.json".to_owned(),
        "--center".to_owned(),
        "0,0,0".to_owned(),
    ])
    .err()
    .unwrap();
    assert_eq!(conflict.0, 2);
}

#[test]
fn refine_direct_flag_defaults_to_none_and_rejects_unknown_values() {
    let (_, default_mode, _) = parse_dock_args_with_refine(&base_args(&[])).unwrap();
    assert_eq!(default_mode, RefineDirectMode::None);
    for (raw, expected) in [
        ("none", RefineDirectMode::None),
        ("rescore", RefineDirectMode::Rescore),
        ("minimize", RefineDirectMode::Minimize),
    ] {
        let (_, mode, _) =
            parse_dock_args_with_refine(&base_args(&["--refine-direct", raw])).unwrap();
        assert_eq!(mode, expected);
    }
    let err = parse_dock_args_with_refine(&base_args(&["--refine-direct", "invalid"]))
        .err()
        .unwrap();
    assert_eq!(err.0, 2);
    assert!(err.1.contains("none, rescore, minimize"));
}

#[test]
fn direct_refinement_preserves_valid_pose_when_update_is_rejected() {
    let cfg = cpu_3ptb_args(1, BudgetValue::Explicit(32));
    let prepared = PreparedDock::prepare(&cfg).unwrap();
    let evaluator = CpuDirectEvaluator::new(&prepared.system, &prepared.heavy_indices);
    let crystal_world = Pose {
        translation: prepared.system.kinematics.pivot_ref(),
        orientation: UnitQuaternion::IDENTITY,
        torsions: vec![0.0],
    };
    let base_eval = evaluator.evaluate_pose(&crystal_world).unwrap();
    let base_heavy = extract_checked_heavy_coords(
        &base_eval.atom_coords,
        &prepared.heavy_indices,
        prepared.ligand.atoms.len(),
    )
    .unwrap();
    let base_violation = prepared.search_cfg.search_box.max_violation(&base_heavy);
    assert!(
        base_violation
            <= prepared
                .search_cfg
                .search_box
                .feasibility_tolerance_angstrom
    );

    // Passing an artificially low `base_search_objective` forces rejection
    // of any update that does not beat it, preserving None (pre-refinement pose).
    let rejected = prepared.try_minimize_candidate_direct(
        &evaluator,
        &crystal_world,
        -1_000_000.0,
        base_violation,
        true,
        16,
    );
    assert!(rejected.is_none());

    // Under the real baseline energy, direct LocalChart minimization succeeds
    // and stays feasible inside the box.
    let accepted = prepared
        .try_minimize_candidate_direct(
            &evaluator,
            &crystal_world,
            base_eval.energy.search_objective,
            base_violation,
            true,
            32,
        )
        .unwrap();
    assert!(accepted.feasible, "minimized pose must stay box-feasible");
    assert!(accepted.direct_energy.search_objective <= base_eval.energy.search_objective);
}

#[test]
fn resident_chain_accounting_separates_init_retries_from_proposal_failures() {
    let s_ok = fd_cuda::FdMcChainStateF32 {
        initialized: 1,
        proposals_attempted: 16,
        proposals_accepted_mc: 5,
        proposals_rejected_mc: 11,
        ..Default::default()
    };
    assert_eq!(decompose_resident_chain_accounting(&s_ok), (1, 0, 0));

    // 4 failed init attempts (all retries exhausted) -> initialized=2, proposals=0
    let s_fail_init = fd_cuda::FdMcChainStateF32 {
        initialized: 2,
        proposals_rejected_local: 4,
        ..Default::default()
    };
    assert_eq!(decompose_resident_chain_accounting(&s_fail_init), (4, 0, 4));

    // 1 failed init retry + success + 16 proposals with 2 failed proposals
    let s_mixed = fd_cuda::FdMcChainStateF32 {
        initialized: 1,
        proposals_attempted: 16,
        proposals_accepted_mc: 6,
        proposals_rejected_mc: 8,
        proposals_rejected_local: 3,
        ..Default::default()
    };
    assert_eq!(decompose_resident_chain_accounting(&s_mixed), (2, 2, 1));

    let spent = fd_cuda::FdMcChainStateF32 {
        budget_exhausted: 1,
        ..s_ok
    };
    let active = fd_cuda::FdMcChainStateF32 {
        remaining_evals: 3,
        ..s_mixed
    };
    let failed = fd_cuda::FdMcChainStateF32 {
        remaining_evals: 7,
        ..s_fail_init
    };
    let mixed = [&spent, &active, &failed];
    assert!(!resident_quota_spent(mixed.into_iter()));
    assert_eq!(
        resident_stop_reason(mixed.into_iter(), true, 2, true),
        SearchStopReason::Completed
    );
    let terminal = [&spent, &failed];
    assert!(resident_quota_spent(terminal.into_iter()));
    assert_eq!(
        resident_stop_reason(terminal.into_iter(), true, 1, true),
        SearchStopReason::EvaluationBudgetExhausted
    );
    assert_eq!(
        resident_stop_reason(terminal.into_iter(), true, 1, false),
        SearchStopReason::NoFeasiblePoses
    );
    assert_eq!(
        resident_stop_reason([&failed].into_iter(), true, 0, false),
        SearchStopReason::AllChainsFailedInitialization
    );
    assert_eq!(
        resident_stop_reason([&failed].into_iter(), false, 0, false),
        SearchStopReason::NoFeasiblePoses
    );
}

#[test]
fn resident_manifest_solve_split_matches_native_termination_counts() {
    let pose = fd_cuda::LocalOptPoseF32 {
        translation: [0.; 3],
        orientation: [1., 0., 0., 0.],
        torsions: vec![],
    };
    let chain = |state| fd_cuda::McChainSnapshot {
        state,
        cur_pose: pose.clone(),
        best_pose: pose.clone(),
    };
    let base = fd_cuda::FdMcChainStateF32::default();
    let chains = [
        // Truncated init after one failed retry; 2 failed and 3 truncated proposals.
        chain(fd_cuda::FdMcChainStateF32 {
            initialized: 1,
            proposals_attempted: 16,
            proposals_accepted_mc: 6,
            proposals_rejected_mc: 8,
            proposals_rejected_local: 3,
            proposals_truncated_local: 4,
            proposals_infeasible: 2,
            total_evaluations: 41,
            total_iterations: 19,
            ..base
        }),
        chain(fd_cuda::FdMcChainStateF32 {
            initialized: 2,
            proposals_rejected_local: 4,
            total_evaluations: 15,
            total_iterations: 9,
            ..base
        }),
        chain(fd_cuda::FdMcChainStateF32 {
            initialized: 2,
            ..base
        }),
    ];
    let native =
        fd_cuda::McLocalSolveCounts::from_chain_states(chains.iter().map(|c| &c.state), 4).unwrap();
    let acc = resident_accounting(&chains);
    // The manifest total alone would hide a failure charged to the wrong phase.
    assert_eq!(
        decompose_resident_chain_accounting(&chains[0].state),
        (2, 2, 1)
    );
    assert_eq!(
        decompose_resident_chain_accounting(&chains[1].state),
        (4, 0, 4)
    );
    assert_eq!(acc.init_attempts - acc.chains_initialized, 1 + 4);
    assert_eq!(acc.proposals_rejected_local_failure, 2);
    assert_eq!(acc.total_local_iterations, 19 + 9);
    assert_eq!(acc.total_joint_evaluations, 41 + 15);
    // The same derivation `finish_nodes` writes into the effort manifest.
    let total = acc.init_attempts + acc.proposals_attempted;
    let failed = acc.proposals_rejected_local_failure
        + acc.init_attempts.saturating_sub(acc.chains_initialized);
    let truncated = acc.proposals_truncated_local;
    let converged = total - truncated - failed;
    assert_eq!(
        [
            total,
            converged,
            truncated,
            failed,
            acc.proposals_infeasible
        ]
        .map(|n| n as u64),
        [
            native.solves(),
            native.converged,
            native.truncated,
            native.failed,
            native.infeasible
        ]
    );
    assert_eq!((total, converged, truncated, failed), (22, 11, 4, 7));
    assert_eq!(acc.chains_failed_initialization, 2);
}

#[test]
fn homogeneous_batch_key_distinguishes_pdbqt_content_with_identical_fdmol() {
    let ligand_fdmol = fixture("pdb_complexes/3ptb/ligand.fdmol");
    let ligand_pdbqt = fixture("pdb_complexes/3ptb/ligand.pdbqt");

    // Strip optional `input_sha256` so the `.fdmol` manifest bytes are identical
    // across both directories and only the referenced PDBQT file differs.
    let fdmol_stripped = fs::read_to_string(&ligand_fdmol)
        .unwrap()
        .lines()
        .filter(|line| !line.starts_with("input_sha256 "))
        .collect::<Vec<_>>()
        .join("\n");
    let pdbqt_text = fs::read_to_string(&ligand_pdbqt).unwrap();
    let alt_pdbqt = format!("REMARK modified\n{pdbqt_text}");

    let scratch = Scratch::new("ferrumdock-hb-key");
    let base_dir = &scratch.0;
    let d1 = base_dir.join("d1");
    let d2 = base_dir.join("d2");
    fs::create_dir_all(&d1).unwrap();
    fs::create_dir_all(&d2).unwrap();

    fs::write(d1.join("ligand.fdmol"), &fdmol_stripped).unwrap();
    fs::write(d2.join("ligand.fdmol"), &fdmol_stripped).unwrap();
    fs::write(d1.join("ligand.pdbqt"), &pdbqt_text).unwrap();
    fs::write(d2.join("ligand.pdbqt"), &alt_pdbqt).unwrap();

    let make_cfg = |lig: &Path| DockArgs {
        ligand_path: lig.to_str().unwrap().to_owned(),
        ..cpu_3ptb_args(1, BudgetValue::Explicit(8))
    };

    let p1 = PreparedDock::prepare(&make_cfg(&d1.join("ligand.fdmol"))).unwrap();
    let p2 = PreparedDock::prepare(&make_cfg(&d2.join("ligand.fdmol"))).unwrap();
    assert_eq!(p1.ligand_bytes, p2.ligand_bytes);
    assert_ne!(p1.homogeneous_batch_key(), p2.homogeneous_batch_key());
}

#[test]
fn max_tasks_for_device_budget_splits_and_rejects_oversized_single_task() {
    let per_pose = 1024_u64;
    let max_tasks = max_tasks_for_device_budget(10, 8, 25_000, |poses| {
        u64::try_from(poses)
            .ok()
            .and_then(|p| p.checked_mul(per_pose))
    })
    .unwrap();
    assert_eq!(max_tasks, 3);

    for count in [1usize, 5] {
        let err = max_tasks_for_device_budget(count, 8, 8 * per_pose - 1, |poses| {
            u64::try_from(poses)
                .ok()
                .and_then(|p| p.checked_mul(per_pose))
        })
        .unwrap_err();
        assert_eq!(err.0, 1);
        assert!(err.1.contains("launch budget"), "{}", err.1);
    }

    let unbounded = max_tasks_for_device_budget(1, 8, u64::MAX, |poses| {
        u64::try_from(poses)
            .ok()
            .and_then(|p| p.checked_mul(per_pose))
    })
    .unwrap();
    assert_eq!(unbounded, 1);
}

#[test]
fn per_task_batch_failures_preserves_unequal_counts_and_timing() {
    let outcomes =
        per_task_batch_failures(1, "boom".to_owned(), vec![4, 10], 12.5, 3.25, 1.5, 0.75);
    let evals: Vec<usize> = outcomes
        .iter()
        .map(|res| res.as_ref().err().unwrap().total_evaluations)
        .collect();
    assert_eq!(evals, vec![4, 10]);
    for res in &outcomes {
        let f = res.as_ref().err().unwrap();
        assert_eq!(f.search_ms, 12.5);
        assert_eq!(f.cuda_kernel_ms, 3.25);
        assert_eq!(f.cuda_htod_ms, 1.5);
        assert_eq!(f.cuda_dtoh_ms, 0.75);
    }

    let zero_outcomes =
        zero_eval_batch_failures_with_timing(2, 1, "init".to_owned(), 5.0, 0.0, 1.25, 0.0);
    for res in &zero_outcomes {
        let f = res.as_ref().err().unwrap();
        assert_eq!(f.total_evaluations, 0);
        assert!(f.evaluations_complete);
        assert_eq!(f.resident_proposals, Some(0));
        assert_eq!(f.search_ms, 5.0);
        assert_eq!(f.cuda_htod_ms, 1.25);
    }
}

#[test]
fn auto_budget_scales_monotonically_with_ligand_complexity() {
    // 3ptb (9 heavy, 1 tor) -> 1stp (16, 6) -> 10gs (33, 16) -> 1hsg (45, 14)
    let s_3ptb = resolve_auto_mc_steps(9, 1);
    let s_1stp = resolve_auto_mc_steps(16, 6);
    let s_1hsg = resolve_auto_mc_steps(45, 14);
    assert_eq!(s_3ptb, 45);
    assert_eq!(s_1stp, 112);
    assert_eq!(s_1hsg, 237);
    assert!(s_3ptb < s_1stp && s_1stp < s_1hsg);

    assert_eq!(resolve_auto_local_evals(1), 128);
    assert_eq!(resolve_auto_local_evals(6), 192);
    assert_eq!(resolve_auto_local_evals(14), 320);
    assert_eq!(resolve_auto_local_evals(30), 384);
    assert_eq!(resolve_auto_mc_steps(100, 100), 512);
}

#[test]
fn dock_parses_auto_and_explicit_budgets_and_cpu_threads() {
    let def = parse_dock_args(&base_args(&[])).unwrap();
    assert_eq!(def.mc_steps, BudgetValue::Auto);
    assert_eq!(def.local_evals, BudgetValue::Auto);
    assert!(def.cpu_budget.threads >= 1);
    assert_ne!(def.cpu_budget.source, CpuThreadSource::Explicit);

    let exp = parse_dock_args(&base_args(&[
        "--mc-steps",
        "16",
        "--local-evals",
        "auto",
        "--cpu-threads",
        "4",
    ]))
    .unwrap();
    assert_eq!(exp.mc_steps, BudgetValue::Explicit(16));
    assert_eq!(exp.local_evals, BudgetValue::Auto);
    assert_eq!(exp.cpu_budget.threads, 4);
    assert_eq!(exp.cpu_budget.source, CpuThreadSource::Explicit);

    let zero = parse_dock_args(&base_args(&["--cpu-threads", "0"]))
        .err()
        .unwrap();
    assert_eq!(zero.0, 2);
    let too_many = parse_dock_args(&base_args(&["--cpu-threads", "100000"]))
        .err()
        .unwrap();
    assert_eq!(too_many.0, 2);
    let bad_mc = parse_dock_args(&base_args(&["--mc-steps", "abc"]))
        .err()
        .unwrap();
    assert_eq!(bad_mc.0, 2);
}

#[test]
fn resident_mc_auto_budget_is_wide_and_torsion_adaptive() {
    assert_eq!(resolve_resident_mc_auto_steps(0), 30);
    assert_eq!(resolve_resident_mc_auto_steps(12), 30);
    assert_eq!(resolve_resident_mc_auto_steps(13), 60);
    assert_eq!(resolve_resident_mc_auto_local_evals(), 128);

    for flags in [
        &["--backend", "cuda", "--resident-mc"][..],
        &["--backend", "cuda", "--init-sampler", "halton"][..],
    ] {
        let cfg = parse_dock_args(&base_args(flags)).unwrap();
        assert!(cfg.resident_mc, "{flags:?}");
        assert_eq!(cfg.exhaustiveness, DEFAULT_RESIDENT_MC_EXHAUSTIVENESS);
        assert_eq!(cfg.exhaustiveness, 256);
        assert_eq!(cfg.mc_steps, BudgetValue::Auto);
        assert_eq!(cfg.local_evals, BudgetValue::Auto);
        assert_eq!(cfg.optimizer, OptimizerVariant::Opt00Bfgs);
        assert_eq!(cfg.resolve_mc_steps(9, 1), 30);
        assert_eq!(cfg.resolve_mc_steps(45, 12), 30);
        assert_eq!(cfg.resolve_mc_steps(45, 13), 60);
        assert_eq!(cfg.resolve_local_evals(1), 128);
        assert_eq!(cfg.resolve_local_evals(20), 128);
        assert_eq!(cfg.budget_policy(), "cuda-resident-wide-v1");
    }

    let explicit = parse_dock_args(&base_args(&[
        "--backend",
        "cuda",
        "--resident-mc",
        "--exhaustiveness",
        "16",
        "--mc-steps",
        "15",
        "--local-evals",
        "64",
    ]))
    .unwrap();
    assert_eq!(explicit.exhaustiveness, 16);
    assert_eq!(explicit.resolve_mc_steps(45, 14), 15);
    assert_eq!(explicit.resolve_local_evals(14), 64);
    assert_eq!(explicit.budget_policy(), "explicit");

    // Any omitted component keeps the resident-wide label.
    let chains_only = parse_dock_args(&base_args(&[
        "--backend",
        "cuda",
        "--resident-mc",
        "--mc-steps",
        "15",
        "--local-evals",
        "64",
    ]))
    .unwrap();
    assert_eq!(chains_only.exhaustiveness, 256);
    assert_eq!(chains_only.budget_policy(), "cuda-resident-wide-v1");
    let steps_auto = parse_dock_args(&base_args(&[
        "--backend",
        "cuda",
        "--resident-mc",
        "--exhaustiveness",
        "16",
        "--local-evals",
        "64",
    ]))
    .unwrap();
    assert_eq!(steps_auto.exhaustiveness, 16);
    assert_eq!(steps_auto.resolve_mc_steps(45, 14), 60);
    assert_eq!(steps_auto.resolve_local_evals(14), 64);
    assert_eq!(steps_auto.budget_policy(), "cuda-resident-wide-v1");
}

#[test]
fn non_resident_auto_budget_keeps_dof_scaled_policy() {
    let csa = [
        "--backend",
        "cuda",
        "--search-strategy",
        "csa",
        "--resident-csa",
        "--init-sampler",
        "halton",
    ];
    let lga = [
        "--backend",
        "cuda",
        "--search-strategy",
        "lga",
        "--resident-lga",
        "--init-sampler",
        "halton",
    ];
    for flags in [
        &["--backend", "cpu"][..],
        &["--backend", "cuda"][..],
        &csa[..],
        &lga[..],
    ] {
        let cfg = parse_dock_args(&base_args(flags)).unwrap();
        assert!(!cfg.resident_mc, "{flags:?}");
        assert_eq!(cfg.opt_ins.auto_budget, AutoBudgetPolicy::DofScaledV1);
        assert_eq!(cfg.exhaustiveness, DEFAULT_EXHAUSTIVENESS);
        assert_eq!(cfg.resolve_mc_steps(45, 14), resolve_auto_mc_steps(45, 14));
        assert_eq!(cfg.resolve_local_evals(14), resolve_auto_local_evals(14));
        assert_eq!(cfg.budget_policy(), "dof-scaled-v1");
    }
    let mixed = parse_dock_args(&base_args(&["--backend", "cuda", "--mc-steps", "15"])).unwrap();
    assert_eq!(mixed.budget_policy(), "mixed");
}

#[test]
fn dock_parses_and_validates_cuda_mapping_and_auto_selector() {
    let def_cpu = parse_dock_args(&base_args(&[])).unwrap();
    assert_eq!(def_cpu.cuda_mapping, CudaMappingKind::Auto);

    let warp =
        parse_dock_args(&base_args(&["--backend", "cuda", "--cuda-mapping", "warp"])).unwrap();
    assert_eq!(warp.cuda_mapping, CudaMappingKind::Warp);

    let block = parse_dock_args(&base_args(&[
        "--backend",
        "cuda",
        "--cuda-mapping",
        "block",
    ]))
    .unwrap();
    assert_eq!(block.cuda_mapping, CudaMappingKind::Block);
    for mapping in ["auto", "thread", "warp", "block"] {
        let err = parse_dock_args(&base_args(&["--cuda-mapping", mapping]))
            .err()
            .unwrap();
        assert_eq!(
            err,
            usage_err("--cuda-mapping applies only to --backend cuda")
        );
    }

    for bad in [
        vec![
            "--backend",
            "cuda",
            "--optimizer",
            "opt02",
            "--cuda-mapping",
            "warp",
        ],
        vec![
            "--backend",
            "cuda",
            "--resident-mc",
            "--cuda-mapping",
            "thread",
        ],
        vec![
            "--backend",
            "cuda",
            "--resident-mc",
            "--cuda-mapping",
            "block",
        ],
        vec![
            "--backend",
            "cuda",
            "--optimizer",
            "opt03",
            "--cuda-mapping",
            "block",
        ],
    ] {
        let err = parse_dock_args(&base_args(&bad)).err().unwrap();
        assert_eq!(err.0, 2, "{bad:?}");
    }

    // Explicit thread and opt02 auto both resolve to ThreadPerPose.
    assert_eq!(
        resolve_cuda_local_opt_mapping(
            CudaMappingKind::Thread,
            OptimizerVariant::Opt00Bfgs,
            40,
            14,
            80,
            8,
            DeviceLaunchProfile::default(),
        )
        .unwrap(),
        GridKernelMapping::ThreadPerPose
    );
    assert_eq!(
        resolve_cuda_local_opt_mapping(
            CudaMappingKind::Auto,
            OptimizerVariant::Opt02CautiousLbfgs,
            40,
            14,
            80,
            8,
            DeviceLaunchProfile::default(),
        )
        .unwrap(),
        GridKernelMapping::ThreadPerPose
    );
    assert_eq!(
        resolve_cuda_local_opt_mapping(
            CudaMappingKind::Warp,
            OptimizerVariant::Opt01Lbfgs,
            12,
            1,
            4,
            1024,
            DeviceLaunchProfile::default(),
        )
        .unwrap(),
        GridKernelMapping::WarpPerPose
    );
    // Auto chooses warp for low occupancy or flexible ligands and thread
    // for large batches of small ligands.
    assert_eq!(
        resolve_cuda_local_opt_mapping(
            CudaMappingKind::Auto,
            OptimizerVariant::Opt00Bfgs,
            12,
            1,
            4,
            8,
            DeviceLaunchProfile {
                sm_count: 128,
                ..DeviceLaunchProfile::default()
            },
        )
        .unwrap(),
        GridKernelMapping::WarpPerPose
    );
    assert_eq!(
        resolve_cuda_local_opt_mapping(
            CudaMappingKind::Auto,
            OptimizerVariant::Opt00Bfgs,
            14,
            2,
            6,
            65_536,
            DeviceLaunchProfile::default(),
        )
        .unwrap(),
        GridKernelMapping::ThreadPerPose
    );
    assert_eq!(
        resolve_cuda_local_opt_mapping(
            CudaMappingKind::Auto,
            OptimizerVariant::Opt01Lbfgs,
            45,
            14,
            100,
            512,
            DeviceLaunchProfile::default(),
        )
        .unwrap(),
        GridKernelMapping::WarpPerPose
    );

    // Fallback manifest labels use resolved kernel-mapping vocabulary whenever
    // deterministic from CLI flags alone.
    let mut cfg = warp;
    assert_eq!(fallback_cuda_mapping_label(&cfg), "warp-per-pose");
    cfg.cuda_mapping = CudaMappingKind::Thread;
    assert_eq!(fallback_cuda_mapping_label(&cfg), "thread-per-pose");
    cfg.cuda_mapping = CudaMappingKind::Auto;
    assert_eq!(fallback_cuda_mapping_label(&cfg), "auto");
    cfg.optimizer = OptimizerVariant::Opt02CautiousLbfgs;
    assert_eq!(fallback_cuda_mapping_label(&cfg), "thread-per-pose");
    cfg.optimizer = OptimizerVariant::Opt00Bfgs;
    cfg.resident_mc = true;
    assert_eq!(fallback_cuda_mapping_label(&cfg), "warp-per-chain");
}

#[test]
fn automatic_cuda_mapping_requires_a_feasible_supported_shape() {
    let device = DeviceLaunchProfile::default();
    // Synthetic torsion-heavy workload allows block scratch to fit while
    // the four independent warp scratch regions exceed the same limit.
    let spec =
        CoopWorkloadSpec::new(18, 58, 100, 512, CudaLocalOptimizerVariant::Opt00Bfgs).unwrap();
    let resolve = |requested, launch_profile| {
        resolve_cuda_local_opt_mapping(
            requested,
            OptimizerVariant::Opt00Bfgs,
            18,
            58,
            100,
            512,
            launch_profile,
        )
    };
    let baseline = select_execution_mapping(spec, device).unwrap();
    assert_eq!(baseline.selected, ExecutionMapping::BlockPerPose);
    assert!(baseline.candidates[1].estimated_active_warps_per_sm > 0);
    assert_eq!(
        resolve(CudaMappingKind::Auto, device).unwrap(),
        GridKernelMapping::WarpPerPose
    );

    let no_warp = DeviceLaunchProfile {
        shared_mem_per_block_bytes: baseline.selected_metrics.dynamic_shared_bytes,
        ..device
    };
    let plan = select_execution_mapping(spec, no_warp).unwrap();
    let [thread, warp, _] = plan.candidates;
    assert_eq!(plan.selected, ExecutionMapping::BlockPerPose);
    assert!(thread.estimated_active_warps_per_sm > 0);
    assert_eq!(warp.estimated_active_warps_per_sm, 0);
    assert_eq!(
        resolve(CudaMappingKind::Auto, no_warp).unwrap(),
        GridKernelMapping::ThreadPerPose
    );

    let block_only = DeviceLaunchProfile {
        registers_per_block: 24_576,
        ..no_warp
    };
    let plan = select_execution_mapping(spec, block_only).unwrap();
    assert_eq!(plan.selected, ExecutionMapping::BlockPerPose);
    assert_eq!(plan.candidates[0].estimated_active_warps_per_sm, 0);
    assert_eq!(plan.candidates[1].estimated_active_warps_per_sm, 0);
    assert!(matches!(
        resolve(CudaMappingKind::Auto, block_only),
        Err(CudaError::LaunchLimit(_))
    ));
    assert_eq!(
        resolve(CudaMappingKind::Block, block_only).unwrap(),
        GridKernelMapping::BlockPerPose
    );

    let no_fit = DeviceLaunchProfile {
        max_grid_x: 1,
        ..device
    };
    let Err(CudaError::LaunchLimit(no_fit_reason)) = select_execution_mapping(spec, no_fit) else {
        panic!("the mock must exclude every planner candidate");
    };
    assert!(matches!(
        resolve(CudaMappingKind::Auto, no_fit),
        Err(CudaError::LaunchLimit(reason)) if reason == no_fit_reason
    ));

    let warp_only = DeviceLaunchProfile {
        registers_per_block: 2048,
        ..device
    };
    let spec =
        CoopWorkloadSpec::new(14, 2, 6, 8, CudaLocalOptimizerVariant::Opt02CautiousLbfgs).unwrap();
    let plan = select_execution_mapping(spec, warp_only).unwrap();
    assert_eq!(plan.selected, ExecutionMapping::WarpPerPose);
    assert_eq!(plan.candidates[0].estimated_active_warps_per_sm, 0);
    assert!(matches!(
        resolve_cuda_local_opt_mapping(
            CudaMappingKind::Auto,
            OptimizerVariant::Opt02CautiousLbfgs,
            14,
            2,
            6,
            8,
            warp_only,
        ),
        Err(CudaError::LaunchLimit(_))
    ));
}

#[test]
fn automatic_cuda_mapping_propagates_invalid_workloads() {
    let resolve = |torsions| {
        resolve_cuda_local_opt_mapping(
            CudaMappingKind::Auto,
            OptimizerVariant::Opt00Bfgs,
            18,
            torsions,
            100,
            8,
            DeviceLaunchProfile::default(),
        )
    };
    assert!(matches!(
        resolve(u32::MAX as usize),
        Err(CudaError::InvalidInput("opt_dim overflow"))
    ));
    #[cfg(target_pointer_width = "64")]
    assert!(matches!(
        resolve(u32::MAX as usize + 1),
        Err(CudaError::InvalidInput(
            "local optimizer torsion count exceeds u32"
        ))
    ));
}

#[test]
fn search_strategy_and_rmsd_metric_cli_and_config_bounds() {
    let def = parse_dock_args(&base_args(&[])).unwrap();
    assert_eq!(def.search_strategy, SearchStrategyKind::Mc);
    assert_eq!(def.rmsd_metric, RmsdMetricKind::Direct);

    for (raw, kind, id_str) in [
        ("mc", SearchStrategyKind::Mc, "mc-chains@1"),
        ("lga", SearchStrategyKind::Lga, "lga@1"),
        ("csa", SearchStrategyKind::Csa, "csa@1"),
    ] {
        let parsed = parse_dock_args(&base_args(&["--search-strategy", raw])).unwrap();
        assert_eq!(parsed.search_strategy, kind);
        assert_eq!(parsed.search_strategy.strategy_id_str(), id_str);
    }

    for (raw, kind) in [
        ("direct", RmsdMetricKind::Direct),
        ("symmetry", RmsdMetricKind::Symmetry),
    ] {
        let parsed = parse_dock_args(&base_args(&["--rmsd-metric", raw])).unwrap();
        assert_eq!(parsed.rmsd_metric, kind);
    }

    let bad_strat = parse_dock_args(&base_args(&["--search-strategy", "pso"]))
        .err()
        .unwrap();
    assert_eq!(bad_strat.0, 2);
    let bad_rmsd = parse_dock_args(&base_args(&["--rmsd-metric", "kabsch"]))
        .err()
        .unwrap();
    assert_eq!(bad_rmsd.0, 2);

    for non_mc in ["lga", "csa"] {
        let err = parse_dock_args(&base_args(&[
            "--backend",
            "cuda",
            "--resident-mc",
            "--search-strategy",
            non_mc,
        ]))
        .err()
        .unwrap();
        assert_eq!(err.0, 2);
        assert!(err
            .1
            .contains("--resident-mc supports only --search-strategy mc"));
    }

    // Strategy configs must validate across small, odd, and standard budgets.
    for (exh, steps) in [(1, 1), (3, 7), (8, 45), (16, 237)] {
        for strat in [
            SearchStrategyKind::Mc,
            SearchStrategyKind::Lga,
            SearchStrategyKind::Csa,
        ] {
            let scfg = strategy_config_for(strat, exh, steps);
            scfg.validate().unwrap();
            let ws_poses = strategy_workspace_poses(strat, exh, steps);
            assert!(ws_poses >= 1);
            match scfg {
                StrategyConfig::McChains => assert_eq!(ws_poses, exh),
                StrategyConfig::Lga(l) => {
                    assert_eq!(l.population_size, (exh * 2).max(4));
                    assert_eq!(l.generations, steps.max(1));
                    assert_eq!(ws_poses, l.population_size);
                }
                StrategyConfig::Csa(c) => {
                    assert_eq!(c.bank_size, (exh * 2).max(4));
                    assert_eq!(c.seeds_per_round, (exh / 2).max(1).min(c.bank_size));
                    assert_eq!(c.rounds, (steps / 2).max(1));
                    assert_eq!(c.children_per_seed, 4);
                    assert!(ws_poses >= c.bank_size);
                    assert!(ws_poses >= c.seeds_per_round * c.children_per_seed);
                }
            }
        }
    }
}

#[test]
fn symmetry_rmsd_metric_enumerates_3ptb_automorphisms_and_post_minimize_reclusters() {
    let cfg = DockArgs {
        rmsd_metric: RmsdMetricKind::Symmetry,
        ..cpu_3ptb_args(4, BudgetValue::Explicit(64))
    };
    let prepared = PreparedDock::prepare(&cfg).unwrap();
    match &prepared.search_cfg.rmsd_metric {
        RmsdMetric::SymmetryAware(group) => {
            // Benzamidine (3ptb) has phenyl C2 symmetry and amidine NH2 equivalence (>1 automorphisms).
            assert!(group.permutations.len() > 1, "expected >1 automorphisms");
            assert!(group.exact);
        }
        RmsdMetric::DirectAtomOrder => panic!("expected SymmetryAware metric"),
    }

    // Two poses starting from the same basin (perturbed slightly) converge under
    // RefineDirectMode::Minimize into the same direct minimum (< 2.0 A) and collapse to 1 mode.
    let direct_eval = CpuDirectEvaluator::new(&prepared.system, &prepared.heavy_indices);
    let p0 = Pose {
        translation: prepared.system.kinematics.pivot_ref(),
        orientation: UnitQuaternion::IDENTITY,
        torsions: vec![0.0],
    };
    let p1 = Pose {
        translation: prepared.system.kinematics.pivot_ref() + Vec3::new(0.4, -0.3, 0.2),
        orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.1, -0.05, 0.08)).unwrap(),
        torsions: vec![0.25],
    };
    let mut cands = Vec::new();
    for (idx, p) in [p0, p1].iter().enumerate() {
        let ev = direct_eval.evaluate_pose(p).unwrap();
        let hc = extract_checked_heavy_coords(
            &ev.atom_coords,
            &prepared.heavy_indices,
            prepared.ligand.atoms.len(),
        )
        .unwrap();
        let viol = prepared.search_cfg.search_box.max_violation(&hc);
        cands.push(CandidatePose {
            candidate_id: (idx + 1) as u64,
            chain_id: idx,
            proposal_index: 0,
            pose: p.clone(),
            energy: ev.energy,
            heavy_coords: hc,
            atom_coords: ev.atom_coords,
            local_termination: LocalTermination::GradientConverged,
            local_truncated: false,
            local_evaluations: 1,
            local_iterations: 0,
            max_box_violation_angstrom: viol,
            feasible: true,
        });
    }
    let torsion_acc = TorsionAccounting {
        vina_effective_torsions: prepared.ligand.vina_effective_torsions,
        active_torsion_count: prepared.ligand.active_torsion_count,
        reported_torsdof: prepared.ligand.reported_torsdof,
    };
    let rotor_weight = profile_for(ScoringProfileId::Vina).rotor_weight();
    let outcome = prepared
        .refine_candidates_direct(
            &cands,
            RefineDirectMode::Minimize,
            torsion_acc,
            rotor_weight,
            &mut RefinementSpend::default(),
        )
        .unwrap();
    assert_eq!(
        outcome.pose_records.len(),
        1,
        "converged poses within rmsd_cutoff must collapse cleanly"
    );
    assert_eq!(outcome.pose_refinements.len(), 1);
}

#[test]
fn strict_canonical_rescore_excludes_rejected_poses_and_never_fabricates() {
    let cfg_for = |canonical: bool| DockArgs {
        opt_ins: SearchOptIns {
            canonical_results: canonical,
            ..SearchOptIns::default()
        },
        ..cpu_3ptb_args(4, BudgetValue::Explicit(64))
    };
    let strict = PreparedDock::prepare(&cfg_for(true)).unwrap();
    let legacy = PreparedDock::prepare(&cfg_for(false)).unwrap();
    let direct_eval = CpuDirectEvaluator::new(&strict.system, &strict.heavy_indices);
    let pivot = strict.system.kinematics.pivot_ref();
    let candidate = |id: u64, shift: f64| {
        let pose = Pose {
            translation: pivot + Vec3::new(shift, 0.0, 0.0),
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.0],
        };
        let ev = direct_eval.evaluate_pose(&pose).unwrap();
        let hc = extract_checked_heavy_coords(
            &ev.atom_coords,
            &strict.heavy_indices,
            strict.ligand.atoms.len(),
        )
        .unwrap();
        let viol = strict.search_cfg.search_box.max_violation(&hc);
        CandidatePose {
            candidate_id: id,
            chain_id: id as usize,
            proposal_index: 0,
            pose,
            energy: ev.energy,
            heavy_coords: hc,
            atom_coords: ev.atom_coords,
            local_termination: LocalTermination::GradientConverged,
            local_truncated: false,
            local_evaluations: 1,
            local_iterations: 0,
            max_box_violation_angstrom: viol,
            feasible: viol <= strict.search_cfg.search_box.feasibility_tolerance_angstrom,
        }
    };
    let (inside, outside) = (candidate(1, 0.0), candidate(2, 200.0));
    assert!(inside.feasible && !outside.feasible);
    let torsion_acc = TorsionAccounting {
        vina_effective_torsions: strict.ligand.vina_effective_torsions,
        active_torsion_count: strict.ligand.active_torsion_count,
        reported_torsdof: strict.ligand.reported_torsdof,
    };
    let rotor_weight = profile_for(ScoringProfileId::Vina).rotor_weight();
    let run = |prepared: &PreparedDock, cands: &[CandidatePose]| {
        let mut spend = RefinementSpend::default();
        let outcome = prepared
            .refine_candidates_direct(
                cands,
                RefineDirectMode::Rescore,
                torsion_acc,
                rotor_weight,
                &mut spend,
            )
            .unwrap();
        (outcome, spend.direct_evaluations)
    };

    // Mixed: the rejected pose is excluded; evaluations are still counted.
    let (mixed, evals) = run(&strict, &[outside.clone(), inside.clone()]);
    assert_eq!(mixed.pose_records.len(), 1);
    assert_eq!(mixed.pose_records[0].candidate_id, 1);
    assert!(mixed.pose_records[0].feasible);
    assert_eq!(mixed.pose_refinements.len(), 1);
    assert!(evals >= 2);
    // All rejected: empty outcome, no fallback pose.
    let (none, evals) = run(&strict, std::slice::from_ref(&outside));
    assert!(none.pose_records.is_empty() && none.pose_refinements.is_empty());
    assert!(evals >= 1);
    // Legacy replay keeps the rejected pose after the feasible one.
    let (kept, _) = run(&legacy, &[outside.clone(), inside]);
    let order: Vec<_> = kept.pose_records.iter().map(|p| p.candidate_id).collect();
    assert_eq!(order, [1, 2]);
    let (fallback, _) = run(&legacy, &[outside]);
    assert_eq!(fallback.pose_records.len(), 1);
    assert!(!fallback.pose_records[0].feasible);
}

#[test]
fn strict_canonical_no_valid_pose_keeps_search_effort_and_direct_work() {
    use arrow_array::{Array, StringArray, UInt64Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let scratch = Scratch::new("fd-cli-strict-nvp");
    let root = &scratch.0;
    let (out_dir, dataset) = (root.join("native"), root.join("dataset"));
    fs::create_dir_all(&out_dir).unwrap();
    let fixture_path = |name: &str| fixture(&format!("pdb_complexes/3ptb/{name}"));
    let cfg = parse_dock_args(&[
        "--receptor".into(),
        fixture_path("receptor.fdmol")
            .to_string_lossy()
            .into_owned(),
        "--ligand".into(),
        fixture_path("ligand.fdmol").to_string_lossy().into_owned(),
        "--out-dir".into(),
        out_dir.to_string_lossy().into_owned(),
        "--box-json".into(),
        fixture_path("box.json").to_string_lossy().into_owned(),
        "--parquet-dir".into(),
        dataset.to_string_lossy().into_owned(),
        "--result-schema".into(),
        "v1".into(),
        "--refine-direct".into(),
        "rescore".into(),
        "--exhaustiveness".into(),
        "1".into(),
        "--mc-steps".into(),
        "1".into(),
        "--local-evals".into(),
        "8".into(),
        "--cpu-threads".into(),
        "1".into(),
        "--overwrite".into(),
    ])
    .unwrap();
    let prepared = PreparedDock::prepare(&cfg).unwrap();
    let direct_eval = CpuDirectEvaluator::new(&prepared.system, &prepared.heavy_indices);
    // A search-feasible archive pose whose final direct state leaves the box.
    let pose = Pose {
        translation: prepared.system.kinematics.pivot_ref() + Vec3::new(200.0, 0.0, 0.0),
        orientation: UnitQuaternion::IDENTITY,
        torsions: vec![0.0],
    };
    let ev = direct_eval.evaluate_pose(&pose).unwrap();
    let heavy_coords = extract_checked_heavy_coords(
        &ev.atom_coords,
        &prepared.heavy_indices,
        prepared.ligand.atoms.len(),
    )
    .unwrap();
    let candidate = CandidatePose {
        candidate_id: 1,
        chain_id: 0,
        proposal_index: 0,
        pose,
        energy: ev.energy,
        heavy_coords,
        atom_coords: ev.atom_coords,
        local_termination: LocalTermination::GradientConverged,
        local_truncated: false,
        local_evaluations: 1,
        local_iterations: 0,
        max_box_violation_angstrom: 0.0,
        feasible: true,
    };
    let run = SearchRun {
        cooperative: None,
        search: McSearchResult {
            best_search_pose: Some(candidate.clone()),
            candidates: vec![candidate],
            candidate_supports: vec![1],
            stop_reason: SearchStopReason::Completed,
            accounting: SearchAccounting {
                chains_requested: 1,
                chains_initialized: 1,
                init_attempts: 1,
                proposals_attempted: 2,
                proposals_infeasible: 1,
                total_joint_evaluations: 9,
                ..SearchAccounting::default()
            },
        },
        failed_energy_only_evaluations: 0,
        search_ms: 1.0,
        cuda: None,
        charge: GridCharge::default(),
    };
    let mut spend = RefinementSpend::default();
    let err = prepared
        .finish_nodes_with_refinement_spend(
            [2, 2, 2],
            run,
            "not-applicable",
            TotalClock::Phases,
            RefineDirectMode::Rescore,
            None,
            EnsemblePoses::Omit,
            &mut spend,
        )
        .err()
        .expect("strict no-valid-pose must be an execution error");
    assert!(err.1.contains("no_valid_pose"), "{}", err.1);
    assert!(spend.direct_evaluations > 0);

    // Search had feasible work (1 init + 2 proposals - 1 infeasible = 2),
    // final validation selected none; direct evaluations are charged.
    let manifest = fs::read_to_string(out_dir.join("manifest.json")).unwrap();
    assert!(
        manifest.contains("\"status\": \"no_valid_pose\""),
        "{manifest}"
    );
    assert!(manifest.contains("\"feasible_candidates_observed\": 2"));
    assert!(manifest.contains("\"num_modes_written\": 0"));
    assert!(manifest.contains("\"poses\": ["), "{manifest}");
    assert!(!manifest.contains("\"rank\""));
    assert!(manifest.contains(&format!(
        "\"direct_refine_evaluations\": {}",
        spend.direct_evaluations
    )));
    assert!(!out_dir.join("poses.pdbqt").exists());

    let file = fs::File::open(dataset.join("chunks/000000/tasks.parquet")).unwrap();
    let batches: Vec<_> = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let column = |name: &str| batches[0].column_by_name(name).unwrap();
    let status = column("status")
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!((status.len(), status.value(0)), (1, "no_valid_pose"));
    let retained = column("retained_count")
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(retained.value(0), 0);
    let work = column("work_evaluations")
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(work.value(0), 9 + spend.direct_evaluations as u64);
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn gpu_grid_evaluator_evaluate_batch_matches_cpu_without_mutation() {
    let receptor = load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
    let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
    let box_path = fixture("pdb_complexes/3ptb/box.json");
    let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
    let session = CudaSession::new(0).unwrap();

    for (scoring, mapping) in [
        (ScoringKind::Vina, GridKernelMapping::ThreadPerPose),
        (ScoringKind::Vina, GridKernelMapping::WarpPerPose),
        (ScoringKind::Vinardo, GridKernelMapping::ThreadPerPose),
    ] {
        let profile = scoring.profile();
        let system = build_molecular_system_with_profile(
            &receptor,
            &ligand,
            search_box,
            VinaPairScorer::for_profile(profile),
            profile,
        )
        .unwrap();
        let cpu_grid = ReceptorGrid::build_with_profile_and_types(
            &system,
            &receptor.provenance.input_sha256,
            &receptor.provenance.typing_policy,
            0.5,
            profile,
            ALL_XS_TYPES_MASK,
            1,
        )
        .unwrap();
        let (header, _) = cuda_grid_header(&system, 0.5).unwrap();
        let cuda_profile = scoring.cuda();
        let sites: Vec<FdAtomSiteF32> = system
            .receptor_sites
            .iter()
            .map(|(pos, tmpl)| {
                cuda_profile
                    .xs_site(
                        u32::from(tmpl.xs_type_id),
                        [pos.x as f32, pos.y as f32, pos.z as f32],
                    )
                    .unwrap()
            })
            .collect();
        let (gpu_grid, _) = session
            .build_grid_on_device(header, &sites, cuda_profile.default_weights(), cuda_profile)
            .unwrap();
        let desc = build_cuda_ligand_desc(&ligand, &system, scoring.profile()).unwrap();
        let ws = session
            .create_local_opt_workspace(&gpu_grid, &desc, cuda_profile.default_weights(), 4)
            .unwrap();
        let heavy_indices: Vec<usize> = ligand
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.element != Element::H)
            .map(|(i, _)| i)
            .collect();
        let cpu_eval = CpuGridEvaluator::new(&system, &cpu_grid, &heavy_indices, 1);
        let gpu_eval = GpuGridEvaluator {
            device_diversity: false,
            system: &system,
            gpu_grid: &gpu_grid,
            workspace: RefCell::new(ws),
            population_workspace: RefCell::new(None),
            mapping,
            heavy_indices: &heavy_indices,
            device_ordinal: 0,
            charge: GridCharge::default(),
            timing_acc: RefCell::new(None),
            last_error: RefCell::new(None),
            fatal_cuda_error: RefCell::new(None),
            observed_evaluations: Cell::new(0),
            failed_energy_only_evaluations: Cell::new(0),
        };
        let poses = vec![
            Pose {
                translation: system.kinematics.pivot_ref() + Vec3::new(0.7, -0.4, 0.3),
                orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.3, -0.2, 0.1))
                    .unwrap(),
                torsions: vec![0.45],
            },
            Pose {
                translation: system.kinematics.pivot_ref() + Vec3::new(-1.1, 0.8, -0.6),
                orientation: UnitQuaternion::from_rotation_vector(Vec3::new(-0.5, 0.4, -0.2))
                    .unwrap(),
                torsions: vec![-1.15],
            },
        ];
        let cpu_outs = cpu_eval.evaluate_batch(&poses);
        let gpu_outs = gpu_eval.evaluate_batch(&poses);
        assert_eq!(cpu_outs.len(), gpu_outs.len());
        assert_eq!(gpu_eval.observed_evaluations.get(), poses.len());
        assert!(gpu_eval.fatal_cuda_error.borrow().is_none());
        for (c, g) in cpu_outs.into_iter().zip(gpu_outs) {
            let c = c.unwrap();
            let g = g.unwrap();
            assert!(
                (c.energy.search_objective - g.energy.search_objective).abs() < 1e-2,
                "scoring={scoring:?} mapping={mapping:?} cpu={} gpu={}",
                c.energy.search_objective,
                g.energy.search_objective
            );
            let max_coord_diff = c
                .atom_coords
                .iter()
                .zip(&g.atom_coords)
                .map(|(a, b)| (*a - *b).norm())
                .fold(0.0_f64, f64::max);
            assert!(
                max_coord_diff < 1e-5,
                "pose must not be mutated (max_coord_diff={max_coord_diff})"
            );
        }
        // Host-side invalid poses increment failed_energy_only_evaluations without launching CUDA.
        let invalid_only = vec![Pose {
            translation: poses[0].translation,
            orientation: poses[0].orientation,
            torsions: vec![0.0; poses[0].torsions.len() + 3],
        }];
        assert!(gpu_eval.evaluate_batch(&invalid_only)[0].is_err());
        assert_eq!(gpu_eval.failed_energy_only_evaluations.get(), 1);
        // Once fatal_cuda_error is latched, subsequent batches must fail explicitly.
        *gpu_eval.fatal_cuda_error.borrow_mut() = Some("injected fatal device error".to_owned());
        let aborted_evals = gpu_eval.evaluate_batch(&poses);
        assert!(aborted_evals.iter().all(Result::is_err));
        assert_eq!(
            gpu_eval.failed_energy_only_evaluations.get(),
            1 + poses.len()
        );
        assert!(gpu_eval
            .optimize_batch(&poses, &LocalOptConfig::default(), &[4, 4])
            .is_err());
    }
}

#[test]
fn counted_final_bank_keeps_current_at_early_suffix_exhaustion() {
    let s = ResidentChunkSchedule::new(9, 1024, 66);
    assert_eq!(s.steps_at(2), Some(32));
    assert_eq!(s.len(), 4);
    assert!(s.needs_current(2, false, true, true));
    assert!(!s.needs_current(2, false, false, true));
    assert!(!s.needs_current(2, false, true, false));
    assert!(s.needs_current(3, false, true, false));
    assert!(s.needs_current(2, true, false, false));
    assert!(s.needs_current(0, false, false, false));
}

#[test]
fn resident_chunk_schedule_is_o1_and_sums_to_proposals() {
    for (modes, chains, proposals) in [
        (9, 8, 0),
        (9, 8, 1),
        (9, 8, 2),
        (9, 8, 16),
        (9, 8, 237),
        (9, 4, 1000),
    ] {
        let sched = ResidentChunkSchedule::new(modes, chains, proposals);
        assert!(sched.len() >= 1);
        assert_eq!(sched.steps_at(sched.len()), None);
        let steps: Vec<usize> = (0..sched.len())
            .map(|r| sched.steps_at(r).unwrap())
            .collect();
        let sum: usize = steps.iter().sum();
        assert_eq!(sum, proposals);
        for &s in &steps {
            assert!(s <= RESIDENT_SUFFIX_CHUNK_MAX_STEPS);
        }
    }
}

#[test]
fn fine_observation_preserves_coarse_archive_steps() {
    let mut s = ResidentChunkSchedule::new(9, 128, 30);
    assert_eq!(
        (0..s.len())
            .filter_map(|i| s.archive_steps_at(i))
            .collect::<Vec<_>>(),
        vec![1, 1, 28]
    );
    s.observe_every_step = true;
    assert_eq!(s.len(), 31);
    assert_eq!(s.steps_at(0), Some(0));
    assert!((1..31).all(|i| s.steps_at(i) == Some(1)));
    assert_eq!(s.steps_at(31), None);
    assert_eq!(
        (0..31)
            .filter_map(|i| s.archive_steps_at(i).map(|width| (i, width)))
            .collect::<Vec<_>>(),
        vec![(1, 1), (2, 1), (30, 28)]
    );
}

#[test]
fn candidate_audit_requires_its_bounded_single_seed_resident_configuration() {
    let mut args = base_args(&[
        "--backend",
        "cuda",
        "--resident-mc",
        "--exhaustiveness",
        "128",
        "--mc-steps",
        "30",
        "--local-evals",
        "128",
    ]);
    assert!(
        !parse_dock_args(&args)
            .unwrap()
            .opt_ins
            .audit_resident_candidates
    );
    let mut bank_args = args.clone();
    bank_args.push(candidate_audit::FINAL_BANK_FLAG.to_owned());
    let bank = parse_dock_args(&bank_args).unwrap();
    assert!(bank.opt_ins.admit_final_current && !bank.opt_ins.audit_resident_candidates);
    assert!(!bank.auto_optimizer);
    bank_args.push(candidate_audit::FLAG.to_owned());
    assert_eq!(parse_dock_args(&bank_args).err().unwrap().0, 2);
    assert_eq!(
        parse_dock_args(&base_args(&[candidate_audit::FINAL_BANK_FLAG]))
            .err()
            .unwrap()
            .0,
        2
    );
    args.push(candidate_audit::EVERY_STEP_FLAG.to_owned());
    assert_eq!(parse_dock_args(&args).err().unwrap().0, 2);
    args.push(candidate_audit::FLAG.to_owned());
    let audited = parse_dock_args(&args).unwrap();
    assert!(audited.opt_ins.audit_resident_candidates && audited.opt_ins.audit_every_step);
    let max_torsions = MAX_BFGS_DIMENSION - 6;
    assert_eq!(
        audited.optimizer_for_ligand(max_torsions).unwrap(),
        OptimizerVariant::Opt00Bfgs
    );
    assert!(audited.optimizer_for_ligand(max_torsions + 1).is_err());
    for extra in [
        ["--num-seeds", "2"],
        ["--rmsd-metric", "symmetry"],
        ["--num-modes", "65"],
        ["--refine-direct", "rescore"],
        ["--scoring", "vinardo"],
        ["--precondition", "diagonal"],
        ["--restraints-json", "restrained.json"],
    ] {
        let mut invalid = args.clone();
        invalid.extend(extra.map(str::to_owned));
        assert_eq!(parse_dock_args(&invalid).err().unwrap().0, 2);
    }
    let mut diverse = args.clone();
    diverse.push("--device-diversity".to_owned());
    assert_eq!(parse_dock_args(&diverse).err().unwrap().0, 2);
    args.extend(["--precondition", "none"].map(str::to_owned));
    assert!(
        parse_dock_args(&args)
            .unwrap()
            .opt_ins
            .audit_resident_candidates
    );
    args.retain(|arg| arg != "--resident-mc");
    assert_eq!(parse_dock_args(&args).err().unwrap().0, 2);
}

#[test]
fn resident_geometry_preserves_strict_rmsd_boundary_before_clustering() {
    let mut prepared =
        PreparedDock::prepare(&cpu_3ptb_args(2, BudgetValue::Explicit(128))).unwrap();
    let atoms = vec![Vec3::new(0.001, 0., 0.), Vec3::new(1.501, 0., 0.)];
    let pivot = (atoms[0] + atoms[1]) * 0.5;
    prepared.system.kinematics = fd_core::MolecularKinematics::new(atoms, pivot, vec![]).unwrap();
    prepared.heavy_indices = vec![0, 1];
    let coords = |dx| {
        let raw = LocalOptPoseF32 {
            translation: [dx, 0., 0.],
            orientation: [1., 0., 0., 0.],
            torsions: vec![],
        };
        resident_pose_geometry(&prepared, &raw).unwrap().2
    };
    assert_eq!(
        fd_optim::rmsd::direct_rmsd(&coords(2.), &coords(4.)).unwrap(),
        2.0
    );
}

#[test]
fn extract_resident_chunk_candidates_dedups_best_and_bounds_pool() {
    let mut cfg = parse_dock_args(&[
        "--receptor".into(),
        fixture("pdb_complexes/3ptb/receptor.fdmol")
            .to_string_lossy()
            .into_owned(),
        "--ligand".into(),
        fixture("pdb_complexes/3ptb/ligand.fdmol")
            .to_string_lossy()
            .into_owned(),
        "--out-dir".into(),
        "/tmp/fd-unused-resident-extract".into(),
        "--box-json".into(),
        fixture("pdb_complexes/3ptb/box.json")
            .to_string_lossy()
            .into_owned(),
    ])
    .unwrap();
    cfg.exhaustiveness = 1;
    let mut prepared = PreparedDock::prepare(&cfg).unwrap();
    prepared.search_cfg.archive_capacity = 4;
    let pivot = prepared.system.kinematics.pivot_ref();
    let torsions = vec![0.0_f32; prepared.ligand.active_torsion_count];

    let make_chunk =
        |best_dx: f32, best_step: u32, best_energy: f32, cur_dx: f32, accepted: u32| {
            fd_cuda::McChunkResult {
                include_current: true,
                chains: vec![fd_cuda::McChainSnapshot {
                    state: fd_cuda::FdMcChainStateF32 {
                        initialized: 1,
                        has_best: 1,
                        best_feasible: 1,
                        best_step,
                        best_total_energy: best_energy,
                        best_inter_energy: best_energy,
                        cur_total_energy: -0.5,
                        cur_inter_energy: -0.5,
                        proposal_index: 5,
                        proposals_accepted_mc: accepted,
                        ..fd_cuda::FdMcChainStateF32::default()
                    },
                    cur_pose: LocalOptPoseF32 {
                        translation: [cur_dx, 0.0, 0.0],
                        orientation: [1.0, 0.0, 0.0, 0.0],
                        torsions: torsions.clone(),
                    },
                    best_pose: LocalOptPoseF32 {
                        translation: [best_dx, 0.0, 0.0],
                        orientation: [1.0, 0.0, 0.0, 0.0],
                        torsions: torsions.clone(),
                    },
                }],
                best_feasible_chain: Some(0),
                total_evaluations: 1,
                total_iterations: 1,
                htod_ms: 0.0,
                kernel_ms: 0.0,
                dtoh_ms: 0.0,
                total_ms: 0.0,
            }
        };

    let tasks = [ResidentTask::from(&prepared)];
    let mut pools = vec![Vec::new()];
    let mut bests = vec![None];
    let mut next_ids = vec![1u64];
    let mut prev_accepts = vec![vec![0u32]];
    let mut prev_best_keys = vec![vec![None]];

    // Even valid-looking placeholder coordinates must never bypass the
    // explicit best-only marker when the consumer requests a current pose.
    let mut marked = make_chunk(0.0, 1, -2.0, 0.0, 1);
    require_current_snapshot(&marked).unwrap();
    marked.include_current = false;
    assert!(require_current_snapshot(&marked)
        .unwrap_err()
        .contains("best-only"));

    // Identical geometry does not imply identical energy, step or feasibility.
    let mut same = make_chunk(0.0, 1, -2.0, 0.0, 1).chains.remove(0);
    let decode = |s: &fd_cuda::McChainSnapshot, source, id| {
        resident_snapshot_candidate(tasks[0], s, source, pivot, 1e-4, id, 0).unwrap()
    };
    let best = decode(&same, SnapshotPose::Best, 1);
    assert!(best.feasible);
    let raw = &same.best_pose;
    let mut invalid = raw.clone();
    invalid.translation[0] = f32::INFINITY;
    assert!(resident_pose_geometry(&prepared, &invalid).is_none());
    let mut invalid = raw.clone();
    invalid.torsions.push(0.0);
    assert!(resident_pose_geometry(&prepared, &invalid).is_none());
    let mut invalid = raw.clone();
    invalid.torsions[0] = f32::NAN;
    assert!(resident_pose_geometry(&prepared, &invalid).is_none());
    for violation in [0.0, 1.0] {
        same.state.cur_max_box_violation = violation;
        let current = decode(&same, SnapshotPose::Current(Some(&best)), 2);
        assert_eq!(current, decode(&same, SnapshotPose::Current(None), 2));
        assert_eq!(current.feasible, violation == 0.0);
        assert_eq!(current.proposal_index, 5);
        assert_eq!(current.energy.search_objective, -0.5);
    }
    same.cur_pose.translation[0] = -0.0;
    assert!(!same_pose_bits(&same.cur_pose, &same.best_pose));
    same.cur_pose.translation[0] = 0.25;
    assert_eq!(
        decode(&same, SnapshotPose::Current(Some(&best)), 2),
        decode(&same, SnapshotPose::Current(None), 2)
    );

    // Chunk 1 (1 step): pushes both best_pose and cur_pose (since accepted incremented).
    let c1 = make_chunk(0.0, 1, -2.0, 2.5, 1);
    extract_resident_chunk_candidates(
        &tasks,
        1,
        pivot,
        1e-4,
        1,
        &c1.chains,
        &mut pools,
        &mut bests,
        &mut next_ids,
        &mut prev_accepts,
        &mut prev_best_keys,
    )
    .unwrap();
    assert_eq!(pools[0].len(), 2);
    {
        use crate::json_min::{
            into_object, take, take_number, take_serial, take_string, Parser, Value,
        };
        let mut bytes = Vec::new();
        candidate_audit::write_ingress(&mut bytes, &pools[0]).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(text.lines().count(), 2);
        for (line, candidate) in text.lines().zip(&pools[0]) {
            let json = line.strip_prefix("FD_RESIDENT_MC_AUDIT\t").unwrap();
            let mut fields =
                into_object(Parser::new(json).parse_document().unwrap(), "ingress").unwrap();
            assert_eq!(take_string(&mut fields, "kind").unwrap(), "candidate");
            assert_eq!(
                u64::from(take_serial(&mut fields, "id").unwrap()),
                candidate.candidate_id
            );
            assert_eq!(
                take_serial(&mut fields, "chain_id").unwrap() as usize,
                candidate.chain_id
            );
            assert_eq!(
                take_serial(&mut fields, "proposal_index").unwrap() as usize,
                candidate.proposal_index
            );
            assert_eq!(
                take_number(&mut fields, "objective").unwrap(),
                candidate.sort_energy()
            );
            let Value::Array(coords) = take(&mut fields, "heavy_coords").unwrap() else {
                panic!("expected heavy coordinates");
            };
            assert_eq!(coords.len(), candidate.heavy_coords.len());
            for (xyz, point) in coords.iter().zip(&candidate.heavy_coords) {
                let Value::Array(values) = xyz else {
                    panic!("expected position");
                };
                let [Value::Number(x), Value::Number(y), Value::Number(z)] = values.as_slice()
                else {
                    panic!("expected three coordinates");
                };
                assert_eq!([*x, *y, *z], [point.x, point.y, point.z]);
            }
        }
    }

    // Final-only admission reads current positions without changing ordinary IDs or accounting.
    let mut merged = pools[0].clone();
    let ordinary = merged.clone();
    let mut finals = vec![c1.chains[0].clone(); 7];
    finals[0].state.cur_max_box_violation = 1e-4;
    finals[1].state.initialized = 2;
    finals[2].state.cur_max_box_violation = 1.;
    finals[3].cur_pose.translation[0] = 1000.;
    finals[4].cur_pose.translation[0] = -3.5;
    finals[5].state.cur_max_box_violation = f32::NAN;
    finals[6].state.cur_max_box_violation = 1e-4_f32.next_up();
    let first_id = next_ids[0];
    let added = admit_final_currents(tasks[0], &finals, pivot, 1e-4, first_id, &mut merged);
    assert_eq!(added, 2);
    assert_eq!(&merged[..ordinary.len()], &ordinary);
    assert_eq!(merged[2].candidate_id, first_id);
    assert_eq!(merged[3].candidate_id, first_id + 1);
    assert_eq!(merged[3].chain_id, 4);
    assert_eq!(merged[3].proposal_index, 5);
    let kept = cluster_top_k(&merged, &ClusteringConfig::default()).unwrap();
    let ids: Vec<_> = kept.iter().map(|c| c.candidate_id).collect();
    // The duplicate of the ordinary current loses its exact tie, the separated current survives.
    assert!(!ids.contains(&first_id) && ids.contains(&(first_id + 1)));

    // Chunk 2 (32 steps): unchanged best_key must NOT duplicate best_pose,
    // and multi-step chunk (> 1) must NOT push cur_pose even if accepted grew.
    let c2 = make_chunk(0.0, 1, -2.0, 4.0, 3);
    extract_resident_chunk_candidates(
        &tasks,
        1,
        pivot,
        1e-4,
        32,
        &c2.chains,
        &mut pools,
        &mut bests,
        &mut next_ids,
        &mut prev_accepts,
        &mut prev_best_keys,
    )
    .unwrap();
    assert_eq!(pools[0].len(), 2);

    // Feed many distinct well-separated best poses -> pool must stay bounded by archive_capacity (4).
    for step in 2..12u32 {
        let dx = (step as f32 - 5.0) * 1.5;
        let ci = make_chunk(dx, step, -2.0 - (step as f32) * 0.1, 0.0, 3);
        extract_resident_chunk_candidates(
            &tasks,
            1,
            pivot,
            1e-4,
            32,
            &ci.chains,
            &mut pools,
            &mut bests,
            &mut next_ids,
            &mut prev_accepts,
            &mut prev_best_keys,
        )
        .unwrap();
    }
    assert!(pools[0].len() <= prepared.search_cfg.archive_capacity);
}

#[test]
fn resident_extraction_keeps_first_winner_across_feasibility_and_clustering() {
    let prepared = PreparedDock::prepare(&cpu_3ptb_args(9, BudgetValue::Explicit(48))).unwrap();
    let pivot = prepared.system.kinematics.pivot_ref();
    let snapshot = |energy, feasible| extraction_snapshot(&prepared, energy, feasible);
    let mut chains = [
        snapshot(f32::NAN, true),
        snapshot(-1., true),
        snapshot(-2., false),
        snapshot(-3., true),
        snapshot(-3., true),
    ];
    chains[3].state.initialized = 1;
    chains[3].state.proposal_index = 7;
    chains[4].best_pose.translation[0] = 0.5;
    let count = chains.len();
    for (initial, current, violation, capacity, winner_id) in [
        (None, -3., 0., 8, 3),
        (None, -4., 0., 8, 4),
        (None, -4., 1., 1, 4),
        (Some(-4.), -4., 0., 1, 0),
        (Some(f64::NAN), -4., 0., 1, 0),
        (Some(f64::NEG_INFINITY), -4., 0., 1, 0),
        (Some(f64::INFINITY), -4., 0., 0, 4),
    ] {
        let mut config = prepared.search_cfg.clone();
        config.archive_capacity = capacity;
        let task = ResidentTask {
            prepared: &prepared,
            config: &config,
        };
        chains[3].state.cur_total_energy = current;
        chains[3].state.cur_max_box_violation = violation;
        let decode = |chain_id, source, id| {
            resident_snapshot_candidate(task, &chains[chain_id], source, pivot, 1e-4, id, chain_id)
                .unwrap()
        };
        let mut bests = [initial.map(|objective| {
            let mut best = decode(1, SnapshotPose::Best, 0);
            best.energy.search_objective = objective;
            best
        })];
        let mut pools = [Vec::new()];
        let mut ids = [1];
        let result = extract_resident_chunk_candidates(
            &[task],
            count,
            pivot,
            1e-4,
            0,
            &chains,
            &mut pools,
            &mut bests,
            &mut ids,
            &mut [vec![0; count]],
            &mut [vec![None; count]],
        );
        assert_eq!(ids, [6]);
        let winner = bests[0].as_ref().unwrap();
        assert_eq!(winner.candidate_id, winner_id);
        if winner_id == 0 {
            assert_eq!(
                winner.energy.search_objective.to_bits(),
                initial.unwrap().to_bits()
            );
        } else if winner_id == 3 {
            assert_eq!(*winner, decode(3, SnapshotPose::Best, 3));
        } else {
            assert_eq!(*winner, decode(3, SnapshotPose::Current(None), 4));
        }
        let pool_ids: Vec<_> = pools[0].iter().map(|c| c.candidate_id).collect();
        if capacity == 0 {
            assert!(result.unwrap_err().contains("max_modes must be positive"));
            assert_eq!(pool_ids, [1, 3, 4, 5]);
        } else {
            result.unwrap();
            if capacity == 1 {
                assert_eq!(pool_ids, [if violation == 0. { 4 } else { 3 }]);
            } else {
                assert_eq!(pool_ids, [1, 3, 4, 5]);
            }
        }
    }
}

#[test]
fn resident_extraction_isolates_tasks_and_decodes_current_after_infeasible_best() {
    let prepared = PreparedDock::prepare(&cpu_3ptb_args(9, BudgetValue::Explicit(48))).unwrap();
    let pivot = prepared.system.kinematics.pivot_ref();
    let task = ResidentTask::from(&prepared);
    let decode = |s: &fd_cuda::McChainSnapshot, source, id, chain_id| {
        resident_snapshot_candidate(task, s, source, pivot, 1e-4, id, chain_id).unwrap()
    };
    let prior = |dx: f32, energy: f32, id: u64, chain_id: usize| {
        let mut s = extraction_snapshot(&prepared, energy, true);
        s.best_pose.translation[0] = dx;
        decode(&s, SnapshotPose::Best, id, chain_id)
    };
    let snap = |best_e, feasible, step, best_dx, cur_dx, cur_e, accepted, prop| {
        let mut s = extraction_snapshot(&prepared, best_e, feasible);
        s.best_pose.translation[0] = best_dx;
        s.cur_pose.translation[0] = cur_dx;
        s.state.best_step = step;
        s.state.initialized = 1;
        s.state.proposal_index = prop;
        s.state.proposals_accepted_mc = accepted;
        s.state.cur_total_energy = cur_e;
        s.state.cur_inter_energy = cur_e;
        s
    };

    let p0 = prior(-1.5, -1.0, 1, 0);
    let mut p0_best = p0.clone();
    p0_best.energy.search_objective = -2.0;
    let (p1_a, p1_b) = (prior(-1.0, -4.0, 2, 0), prior(-0.5, -1.5, 3, 1));
    let (key0, key1) = ((3u32, (-5.0_f32).to_bits()), (4u32, (-3.0_f32).to_bits()));

    // Task 0 chain 0: improving infeasible best + accepted feasible current with same pose bits.
    // Task 0 chain 1: seen key and unchanged accept count; task 1 swaps key/accept outcomes.
    let chains = [
        snap(-5.0, false, key0.0, 0.75, 0.75, -5.0, 3, 6),
        snap(-3.0, true, key1.0, 1.25, 1.5, -6.0, 1, 5),
        snap(-5.0, false, key0.0, 0.75, 0.75, -9.0, 4, 6),
        snap(-3.0, true, key1.0, 1.25, 1.75, -4.0, 1, 9),
    ];
    assert!(same_pose_bits(&chains[0].cur_pose, &chains[0].best_pose));

    let mut pools = [vec![p0.clone()], vec![p1_a.clone(), p1_b.clone()]];
    let mut bests = [Some(p0_best), Some(p1_a.clone())];
    let mut next_ids = [10u64, 100u64];
    let mut prev_accepts = [vec![2u32, 1], vec![4u32, 0]];
    let mut prev_best_keys = [vec![None, Some(key1)], vec![Some(key0), None]];

    extract_resident_chunk_candidates(
        &[task, task],
        2,
        pivot,
        1e-4,
        1,
        &chains,
        &mut pools,
        &mut bests,
        &mut next_ids,
        &mut prev_accepts,
        &mut prev_best_keys,
    )
    .unwrap();

    let t0_best = decode(&chains[0], SnapshotPose::Best, 10, 0);
    let t0_cur = decode(&chains[0], SnapshotPose::Current(None), 11, 0);
    let t1_best = decode(&chains[3], SnapshotPose::Best, 100, 1);
    let t1_cur = decode(&chains[3], SnapshotPose::Current(None), 101, 1);
    assert!(!t0_best.feasible && t0_cur.feasible);
    assert_ne!(t0_cur.pose.translation, p0.pose.translation);
    assert_eq!(pools[0], [p0, t0_cur]);
    assert_eq!(pools[1], [p1_a.clone(), p1_b, t1_best, t1_cur]);
    assert_eq!(bests, [Some(t0_best), Some(p1_a)]);
    assert_eq!(next_ids, [12, 102]);
    assert_eq!(prev_accepts, [vec![3, 1], vec![4, 1]]);
    assert_eq!(
        prev_best_keys,
        [vec![Some(key0), Some(key1)], vec![Some(key0), Some(key1)]]
    );
}

#[test]
#[ignore = "CPU extraction microbenchmark, run with --release --ignored --nocapture"]
fn benchmark_resident_chunk_extraction() {
    use std::hint::black_box;

    const CHAINS: usize = 256;
    const PASSES: usize = 256;
    let mut prepared = PreparedDock::prepare(&cpu_3ptb_args(9, BudgetValue::Explicit(48))).unwrap();
    let pivot = prepared.system.kinematics.pivot_ref();
    for (name, capacity) in [
        ("descending", CHAINS),
        ("infeasible", CHAINS),
        ("ties", CHAINS),
        ("mixed+cluster", 128),
    ] {
        prepared.search_cfg.archive_capacity = capacity;
        let tasks = [ResidentTask::from(&prepared)];
        let chains: Vec<_> = (0..CHAINS)
            .map(|i| {
                let energy = match name {
                    "ties" => -1.0,
                    "mixed+cluster" => -((i * 73 % CHAINS) as f32),
                    _ => -(i as f32),
                };
                let mut snapshot = extraction_snapshot(&prepared, energy, name != "infeasible");
                if name == "mixed+cluster" {
                    snapshot.state.best_feasible = u32::from(i % 5 != 0);
                    snapshot.state.initialized = 1;
                    snapshot.state.cur_total_energy = energy + 1.0;
                }
                snapshot
            })
            .collect();
        let mut pools = [Vec::with_capacity(2 * CHAINS)];
        let mut bests = [None];
        let mut accepts = [vec![0; CHAINS]];
        let mut keys = [vec![None; CHAINS]];
        let mut samples = Vec::new();
        for sample in 0..10 {
            let start = Instant::now();
            for _ in 0..PASSES {
                pools[0].clear();
                bests[0] = None;
                keys[0].fill(None);
                extract_resident_chunk_candidates(
                    &tasks,
                    CHAINS,
                    pivot,
                    1e-4,
                    0,
                    black_box(&chains),
                    &mut pools,
                    &mut bests,
                    &mut [1],
                    &mut accepts,
                    &mut keys,
                )
                .unwrap();
                black_box((&pools, &bests));
            }
            if sample != 0 {
                samples.push(start.elapsed().as_nanos() / (CHAINS * PASSES) as u128);
            }
        }
        samples.sort_unstable();
        println!("{name} ns/chain {samples:?}");
    }
}

fn extraction_snapshot(
    prepared: &PreparedDock,
    energy: f32,
    feasible: bool,
) -> fd_cuda::McChainSnapshot {
    let pose = LocalOptPoseF32 {
        translation: [0.; 3],
        orientation: [1., 0., 0., 0.],
        torsions: vec![0.; prepared.ligand.active_torsion_count],
    };
    fd_cuda::McChainSnapshot {
        state: fd_cuda::FdMcChainStateF32 {
            has_best: 1,
            best_feasible: u32::from(feasible),
            best_total_energy: energy,
            best_inter_energy: energy,
            ..Default::default()
        },
        cur_pose: pose.clone(),
        best_pose: pose,
    }
}

#[test]
fn lga_effort_summary_separates_energy_only_evaluations_from_local_solves() {
    let scratch = Scratch::new("fd-cli-lga-effort");
    let out_dir = &scratch.0;

    let cfg = parse_dock_args(&[
        "--receptor".into(),
        fixture("pdb_complexes/3ptb/receptor.fdmol")
            .to_string_lossy()
            .into_owned(),
        "--ligand".into(),
        fixture("pdb_complexes/3ptb/ligand.fdmol")
            .to_string_lossy()
            .into_owned(),
        "--out-dir".into(),
        out_dir.to_string_lossy().into_owned(),
        "--box-json".into(),
        fixture("pdb_complexes/3ptb/box.json")
            .to_string_lossy()
            .into_owned(),
        "--search-strategy".into(),
        "lga".into(),
        "--exhaustiveness".into(),
        "2".into(),
        "--mc-steps".into(),
        "4".into(),
        "--local-evals".into(),
        "8".into(),
        "--seed".into(),
        "42".into(),
        "--overwrite".into(),
    ])
    .unwrap();

    let prepared = PreparedDock::prepare(&cfg).unwrap();
    let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
    let run = prepared.search(&grid, None, grid.charge).unwrap();
    let acc = run.search.accounting.clone();
    assert!(acc.total_energy_only_evaluations > 0);
    assert_eq!(run.failed_energy_only_evaluations, 0);
    let synth_candidates = run.search.candidates.clone();
    let synth_best = run.search.best_search_pose.clone();
    let _summary = prepared
        .finish_nodes(
            grid.nodes(),
            run,
            "not-applicable",
            TotalClock::Phases,
            RefineDirectMode::None,
        )
        .unwrap();

    let manifest = fs::read_to_string(out_dir.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"search_strategy\": \"lga@1\""));
    assert!(manifest.contains(&format!(
        "\"energy_only_evaluations\": {}",
        acc.total_energy_only_evaluations
    )));
    let expected_local_solves =
        (acc.init_attempts + acc.proposals_attempted) - acc.total_energy_only_evaluations;
    let expected_converged = expected_local_solves
        - acc.proposals_truncated_local
        - acc.proposals_rejected_local_failure;
    assert!(manifest.contains(&format!("\"total_local_solves\": {expected_local_solves}")));
    assert!(manifest.contains(&format!("\"converged_local_solves\": {expected_converged}")));
    assert!(manifest.contains(&format!(
        "\"truncated_local_solves\": {}",
        acc.proposals_truncated_local
    )));
    assert!(manifest.contains(&format!(
        "\"failed_local_solves\": {}",
        acc.proposals_rejected_local_failure
    )));
    assert!(manifest.contains("\"rmsd_metric_name\": \"direct-atom-order-rmsd\""));
    assert!(manifest.contains("\"rmsd_metric_exact\": true"));
    assert!(manifest.contains("\"rmsd_automorphism_count\": 1"));
    assert!(!manifest.contains("\"rmsd_symmetry_fallback\""));
    assert!(manifest.contains("\"mc_steps_per_chain\": 4,"));
    assert!(manifest.contains("\"mc_proposals_requested\": 8"));
    assert!(manifest.contains("\"exhaustiveness\": 2"));
    assert!(manifest.contains("\"requested_mc_steps\": 4"));
    assert!(manifest.contains("\"generations\": 4"));

    // Verify --exhaustiveness 1 --mc-steps 8 (16 offspring, 8 generations) stays
    // strictly distinct from --exhaustiveness 2 --mc-steps 4 (8 offspring, 4 generations)
    // in effort, configuration, and config_sha256.
    let mut cfg_1_8 = cfg.clone();
    cfg_1_8.exhaustiveness = 1;
    cfg_1_8.mc_steps = BudgetValue::Explicit(8);
    let out_1_8 = out_dir.join("lga_1_8");
    fs::create_dir_all(&out_1_8).unwrap();
    cfg_1_8.out_dir = out_1_8.to_string_lossy().into_owned();
    let prep_1_8 = PreparedDock::prepare(&cfg_1_8).unwrap();
    let run_1_8 = prep_1_8.search(&grid, None, grid.charge).unwrap();
    prep_1_8
        .finish_nodes(
            grid.nodes(),
            run_1_8,
            "not-applicable",
            TotalClock::Phases,
            RefineDirectMode::None,
        )
        .unwrap();
    let manifest_1_8 = fs::read_to_string(out_1_8.join("manifest.json")).unwrap();
    assert!(manifest_1_8.contains("\"mc_steps_per_chain\": 8,"));
    assert!(manifest_1_8.contains("\"mc_proposals_requested\": 16"));
    assert!(manifest_1_8.contains("\"exhaustiveness\": 1"));
    assert!(manifest_1_8.contains("\"requested_mc_steps\": 8"));
    assert!(manifest_1_8.contains("\"generations\": 8"));
    let sha_2_4 = manifest
        .lines()
        .find(|l| l.contains("\"config_sha256\""))
        .unwrap()
        .trim();
    let sha_1_8 = manifest_1_8
        .lines()
        .find(|l| l.contains("\"config_sha256\""))
        .unwrap()
        .trim();
    assert_ne!(sha_2_4, sha_1_8);

    // Verify that a failed energy-only evaluation (LGA evaluate_batch) does NOT
    // pollute failed_local_solves (4 truncated local solves + 1 failed energy-only =
    // total_local_solves 4, truncated 4, failed 0, converged 0).
    let synth_out_dir = out_dir.join("synth_failed_energy_only");
    fs::create_dir_all(&synth_out_dir).unwrap();
    let synth_prepared = prepared.clone_for_seed(43, synth_out_dir.to_string_lossy().into_owned());
    let synth_run = SearchRun {
        cooperative: None,
        search: McSearchResult {
            candidate_supports: vec![1; synth_candidates.len()],
            candidates: synth_candidates,
            best_search_pose: synth_best,
            stop_reason: SearchStopReason::Completed,
            accounting: SearchAccounting {
                chains_requested: 2,
                chains_initialized: 2,
                init_attempts: 2,
                proposals_attempted: 3,
                proposals_rejected_local_failure: 1,
                proposals_truncated_local: 4,
                total_joint_evaluations: 32,
                total_energy_only_evaluations: 1,
                ..SearchAccounting::default()
            },
        },
        failed_energy_only_evaluations: 1,
        search_ms: 1.0,
        cuda: None,
        charge: GridCharge::default(),
    };
    synth_prepared
        .finish_nodes(
            grid.nodes(),
            synth_run,
            "not-applicable",
            TotalClock::Phases,
            RefineDirectMode::None,
        )
        .unwrap();
    let synth_manifest = fs::read_to_string(synth_out_dir.join("manifest.json")).unwrap();
    assert!(synth_manifest.contains("\"energy_only_evaluations\": 1"));
    assert!(synth_manifest.contains("\"total_local_solves\": 4"));
    assert!(synth_manifest.contains("\"truncated_local_solves\": 4"));
    assert!(synth_manifest.contains("\"failed_local_solves\": 0"));
    assert!(synth_manifest.contains("\"converged_local_solves\": 0"));
    assert!(synth_manifest.contains("\"feasible_candidates_observed\": 4"));
}

#[test]
fn cuda_torsion_bank_parses_plumbs_initial_poses_and_converts_resident_starts() {
    let prep = |extra: &[&str]| -> PreparedDock {
        let mut cfg = parse_dock_args(&base_args(extra)).unwrap();
        cfg.receptor_path = fixture("pdb_complexes/3ptb/receptor.fdmol")
            .display()
            .to_string();
        cfg.ligand_path = fixture("pdb_complexes/3ptb/ligand.fdmol")
            .display()
            .to_string();
        cfg.box_spec =
            BoxSpec::JsonFile(fixture("pdb_complexes/3ptb/box.json").display().to_string());
        PreparedDock::prepare(&cfg).unwrap()
    };

    // CPU reference vs CUDA host-controlled MC, CUDA --resident-mc,
    // CUDA resident-wide@1, and CUDA steric-cooperative-v1 all consume the exact
    // same CPU-built torsion-bank initial poses before uploading to device.
    let cpu_mc = prep(&[
        "--backend",
        "cpu",
        "--scoring",
        "vina",
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "4",
        "--local-evals",
        "32",
        "--seed",
        "42",
        "--init-sampler",
        "torsion-bank",
    ]);
    let cuda_host = prep(&[
        "--backend",
        "cuda",
        "--scoring",
        "vina",
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "4",
        "--local-evals",
        "32",
        "--seed",
        "42",
        "--init-sampler",
        "torsion-bank",
    ]);
    let cuda_res = prep(&[
        "--backend",
        "cuda",
        "--scoring",
        "vina",
        "--resident-mc",
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "4",
        "--local-evals",
        "32",
        "--seed",
        "42",
        "--init-sampler",
        "torsion-bank",
    ]);
    let cuda_wide = prep(&[
        "--backend",
        "cuda",
        "--scoring",
        "vina",
        "--policy-preset",
        "resident-wide@1",
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "4",
        "--local-evals",
        "32",
        "--seed",
        "42",
        "--init-sampler",
        "torsion-bank",
    ]);
    let cuda_coop = prep(&[
        "--backend",
        "cuda",
        "--scoring",
        "vina",
        "--policy-preset",
        "steric-cooperative-v1",
        "--search-evaluation-budget",
        "1024",
        "--seed",
        "42",
        "--init-sampler",
        "torsion-bank",
    ]);
    let cpu_coop = prep(&[
        "--backend",
        "cpu",
        "--scoring",
        "vina",
        "--policy-preset",
        "steric-cooperative-v1",
        "--search-evaluation-budget",
        "1024",
        "--seed",
        "42",
        "--init-sampler",
        "torsion-bank",
    ]);

    let ref_torsions = cpu_mc.search_cfg.initial_torsions.as_ref().unwrap();
    assert_eq!(ref_torsions.len(), 4);
    assert!(cpu_mc.search_cfg.initial_poses.is_none());
    assert_eq!(cpu_mc.search_cfg.max_init_retries_per_chain, 4);

    for (label, task) in [
        ("cuda_host", &cuda_host),
        ("cuda_res", &cuda_res),
        ("cuda_wide", &cuda_wide),
    ] {
        assert!(
            task.search_cfg.initial_poses.is_none(),
            "{label}: retry-safe torsion-bank must not lock explicit initial_poses"
        );
        assert_eq!(
            task.search_cfg.initial_torsions.as_ref(),
            Some(ref_torsions),
            "{label}: CUDA initial_torsions diverged from CPU torsion-bank reference"
        );
        assert_eq!(task.search_cfg.max_init_retries_per_chain, 4);
        assert!(!task.homogeneous_batch_key().explicit_starts);
        let chunk_opts = build_resident_chunk_options(&task.search_cfg).unwrap();
        assert_eq!(
            chunk_opts.max_init_attempts,
            fd_cuda::McChunkOptions::default().max_init_attempts,
            "{label}: CUDA resident MC torsion-bank must retain full init retry attempts"
        );
        let gpu_starts = resident_chain_starts(&task.search_cfg, &task.system).unwrap();
        assert_eq!(gpu_starts.len(), 4);
        for (chain_idx, pose) in gpu_starts.iter().enumerate() {
            assert!(pose.translation.iter().all(|v| v.is_finite()));
            assert!(pose.orientation.iter().all(|v| v.is_finite()));
            assert!(pose.torsions.iter().all(|v| v.is_finite()));
            let expected: Vec<f32> = ref_torsions[chain_idx].iter().map(|&a| a as f32).collect();
            assert_eq!(
                pose.torsions, expected,
                "{label}: chain {chain_idx} GPU start torsions must match torsion bank"
            );
        }
    }
    assert!(!cuda_host.cfg.resident_mc);
    assert!(cuda_res.cfg.resident_mc);
    assert!(cuda_wide.cfg.resident_mc);

    // Cooperative CUDA & CPU share identical 16-walker retry-safe torsion-bank vectors.
    assert!(cuda_coop.search_cfg.initial_poses.is_none());
    assert!(cpu_coop.search_cfg.initial_poses.is_none());
    assert_eq!(
        cuda_coop.search_cfg.initial_torsions,
        cpu_coop.search_cfg.initial_torsions
    );
    assert_eq!(
        cuda_coop
            .search_cfg
            .initial_torsions
            .as_ref()
            .unwrap()
            .len(),
        STERIC_COOPERATIVE_WALKERS
    );
    assert_eq!(cuda_coop.search_cfg.max_init_retries_per_chain, 4);
    let coop_gpu_starts = resident_chain_starts(&cuda_coop.search_cfg, &cuda_coop.system).unwrap();
    assert_eq!(coop_gpu_starts.len(), STERIC_COOPERATIVE_WALKERS);

    // Multi-seed cloning refreshes torsion-bank vectors per seed deterministically.
    let s43 = cuda_res.clone_for_seed(43, "out-43".to_owned());
    assert_ne!(
        s43.search_cfg.initial_torsions.as_ref().unwrap(),
        ref_torsions
    );
    assert_eq!(
        s43.search_cfg.initial_torsions,
        cpu_mc
            .clone_for_seed(43, "out-43".to_owned())
            .search_cfg
            .initial_torsions
    );

    // CUDA LGA/CSA and --resident-csa/--resident-lga still fail closed with exit 2.
    for bad in [
        &[
            "--backend",
            "cuda",
            "--search-strategy",
            "lga",
            "--init-sampler",
            "torsion-bank",
        ][..],
        &[
            "--backend",
            "cuda",
            "--search-strategy",
            "csa",
            "--init-sampler",
            "torsion-bank",
        ][..],
        &[
            "--backend",
            "cuda",
            "--search-strategy",
            "csa",
            "--resident-csa",
            "--init-sampler",
            "torsion-bank",
        ][..],
        &[
            "--backend",
            "cuda",
            "--search-strategy",
            "lga",
            "--resident-lga",
            "--init-sampler",
            "torsion-bank",
        ][..],
    ] {
        let Err(err) = parse_dock_args(&base_args(bad)) else {
            panic!("expected error for {bad:?}");
        };
        assert_eq!(err.0, 2, "expected exit 2 for {bad:?}, got {err:?}");
    }
}

#[test]
fn r5_resident_dof_v2_budget_scaling_and_cli_parsing() {
    // R5 exact DOF-adaptive formula:
    //   mc_steps    = (24 + 4*rot).clamp(30, 160)
    //   local_evals = (96 + 8*rot).clamp(128, 256)
    let cases = [
        (0usize, 30usize, 128usize),
        (1, 30, 128),
        (2, 32, 128),
        (4, 40, 128),
        (5, 44, 136),
        (12, 72, 192),
        (13, 76, 200),
        (15, 84, 216),
        (20, 104, 256),
        (34, 160, 256),
        (40, 160, 256),
    ];
    for (rot, expected_steps, expected_evals) in cases {
        assert_eq!(
            resolve_resident_dof_v2_auto_steps(rot),
            expected_steps,
            "steps mismatch at rot={rot}"
        );
        assert_eq!(
            resolve_resident_dof_v2_auto_local_evals(rot),
            expected_evals,
            "evals mismatch at rot={rot}"
        );
    }

    // Existing resident-wide@1 remains completely untouched.
    assert_eq!(resolve_resident_mc_auto_steps(0), 30);
    assert_eq!(resolve_resident_mc_auto_steps(12), 30);
    assert_eq!(resolve_resident_mc_auto_steps(13), 60);
    assert_eq!(resolve_resident_mc_auto_local_evals(), 128);

    // CLI parsing: --policy-preset resident-dof-v2 and --search-policy alias.
    for flag in ["--policy-preset", "--search-policy"] {
        let cfg = parse_dock_args(&base_args(&[
            "--backend",
            "cuda",
            flag,
            "resident-dof-v2",
            "--pose-ranking",
            "empirical-core-v2",
            "--pose-ranking-pool",
            "50",
            "--pose-ranking-pre-rmsd",
            "1.25",
            "--pb-clash-polish",
            "--dump-empirical-pool",
        ]))
        .expect("resident-dof-v2 + R1-R4 empirical flags should parse");
        assert!(cfg.resident_mc);
        assert_eq!(cfg.exhaustiveness, DEFAULT_RESIDENT_MC_EXHAUSTIVENESS);
        assert_eq!(cfg.mc_steps, BudgetValue::Auto);
        assert_eq!(cfg.local_evals, BudgetValue::Auto);
        assert_eq!(
            cfg.opt_ins.auto_budget,
            AutoBudgetPolicy::CudaResidentDofV2 {
                auto_exhaustiveness: true,
            }
        );
        assert_eq!(cfg.opt_ins.pose_ranking, PoseRankingMode::EmpiricalCoreV2);
        assert_eq!(cfg.opt_ins.pose_ranking_pool, Some(50));
        assert_eq!(cfg.opt_ins.pose_ranking_pre_rmsd, Some(1.25));
        assert!(cfg.opt_ins.pb_clash_polish);
        assert!(cfg.opt_ins.dump_empirical_pool);
    }

    // Negative controls (exit 2).
    for bad in [
        &["--backend", "cpu", "--policy-preset", "resident-dof-v2"][..],
        &[
            "--backend",
            "cuda",
            "--policy-preset",
            "resident-wide@1",
            "--search-policy",
            "resident-dof-v2",
        ][..],
        &["--pose-ranking-pre-rmsd", "1.25"][..],
        &[
            "--pose-ranking",
            "empirical-core-v2",
            "--pose-ranking-pre-rmsd",
            "2.5",
        ][..],
        &["--pb-clash-polish"][..],
        &["--dump-empirical-pool"][..],
    ] {
        let Err(err) = parse_dock_args(&base_args(bad)) else {
            panic!("expected exit 2 for {bad:?}");
        };
        assert_eq!(err.0, 2, "expected exit 2 for {bad:?}, got {err:?}");
    }
}

/// Number following `"key": ` in compact manifest JSON text.
fn manifest_number(text: &str, key: &str) -> Option<f64> {
    let rest = text.split(&format!("\"{key}\": ")).nth(1)?;
    rest.split([',', '\n', '}']).next()?.trim().parse().ok()
}

fn empirical_accounting_args(out: &Path, extra: &[&str]) -> Vec<String> {
    let ligand = fixture("pdb_complexes/3ptb/ligand.fdmol");
    let receptor = fixture("pdb_complexes/3ptb/receptor.fdmol");
    let box_path = fixture("pdb_complexes/3ptb/box.json");
    let mut args = [
        "--backend",
        "cpu",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--box-json",
        box_path.to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "3",
        "--local-evals",
        "32",
        "--num-modes",
        "3",
        "--cpu-threads",
        "1",
        "--spacing",
        "1.0",
    ]
    .map(str::to_owned)
    .to_vec();
    args.extend(extra.iter().map(|s| (*s).to_owned()));
    args
}

#[test]
fn empirical_feasibility_precedes_score_and_stable_input_order() {
    let feasible = [false, true, true, true, false];
    assert_eq!(
        empirical_order(&[-12.0, -2.0, -3.0, -3.0, -13.0], |i| feasible[i]),
        [2, 3, 1, 4, 0]
    );
}

#[test]
fn multiseed_feasibility_precedes_the_window_and_reference_choice() {
    let pose = |seed_index, feasible, energy| PooledPose {
        seed_index,
        pose: EnsemblePose {
            feasible,
            search_objective: energy,
            rank: 1,
            reported_score: energy,
            interaction_energy: energy,
            intramolecular: 0.,
            divisor: 1.,
            heavy_coords: vec![Vec3::ZERO],
        },
    };
    for window in [None, Some(0.)] {
        let mut mixed = vec![pose(0, false, -12.), pose(1, true, -7.)];
        filter_pooled_poses(&mut mixed, window);
        assert_eq!(mixed.len(), 1);
        assert!(mixed[0].pose.feasible);
        assert_eq!(mixed[0].seed_index, 1);
    }
    let mut fallback = vec![pose(0, false, -12.), pose(1, false, -7.)];
    filter_pooled_poses(&mut fallback, None);
    assert_eq!(fallback.len(), 2);
    filter_pooled_poses(&mut fallback, Some(0.));
    assert_eq!(fallback.len(), 1);
    assert_eq!(fallback[0].seed_index, 0);
}

#[test]
fn empirical_recluster_never_fills_spare_modes_with_infeasible_poses() {
    let scores = [-5., -4., -9.];
    assert_eq!(empirical_recluster_order(&scores, |i| i != 2), [0, 1]);
    assert_eq!(empirical_recluster_order(&scores, |_| false), [2, 0, 1]);
    assert_eq!(empirical_order(&scores, |i| i != 2), [0, 1, 2]);
}

#[test]
fn empirical_order_handles_empty_single_and_all_tied_pools() {
    assert!(empirical_order(&[], |_| true).is_empty());
    assert_eq!(empirical_order(&[1.0], |_| false), [0]);
    assert_eq!(empirical_order(&[-1.0; 4], |_| true), [0, 1, 2, 3]);
}

#[test]
fn empirical_polish_retains_poses_after_direct_processing() {
    let scratch = Scratch::new("ferrumdock-empirical-polish-direct");
    for direct in [RefineDirectMode::Rescore, RefineDirectMode::Minimize] {
        let out = scratch.0.join(direct.as_str());
        let cfg = parse_dock_args(&empirical_accounting_args(
            &out,
            &["--pose-ranking", "empirical-core-v1", "--pb-clash-polish"],
        ))
        .unwrap();
        let prepared = PreparedDock::prepare(&cfg).unwrap();
        let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
        let summary = prepared
            .finish_nodes_with_refinement_spend(
                grid.nodes(),
                prepared.search(&grid, None, grid.charge).unwrap(),
                "miss",
                TotalClock::Phases,
                direct,
                None,
                EnsemblePoses::Omit,
                &mut RefinementSpend::default(),
            )
            .unwrap();
        assert!(summary.empirical_evaluations > 0);
        let manifest = fs::read_to_string(out.join("manifest.json")).unwrap();
        assert!(manifest.contains("feasible-recluster-net-rmsd-v3"));
        assert_eq!(
            cfg.opt_ins.pose_ranking.selection_policy(None, false),
            EMPIRICAL_SELECTION_POLICY
        );
    }
}

#[test]
fn empirical_stage_time_and_work_are_separate_from_search_and_direct_refine() {
    let scratch = Scratch::new("ferrumdock-empirical-accounting");

    // Default ranking: no empirical stage, nothing new in the manifest.
    let plain_out = scratch.0.join("plain");
    let cfg = parse_dock_args(&empirical_accounting_args(&plain_out, &[])).unwrap();
    let prepared = PreparedDock::prepare(&cfg).unwrap();
    let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
    let mut plain_spend = RefinementSpend::default();
    let plain = prepared
        .finish_nodes_with_refinement_spend(
            grid.nodes(),
            prepared.search(&grid, None, grid.charge).unwrap(),
            "miss",
            TotalClock::Phases,
            RefineDirectMode::Rescore,
            None,
            EnsemblePoses::Omit,
            &mut plain_spend,
        )
        .unwrap();
    assert_eq!(plain.empirical_evaluations, 0);
    assert_eq!(plain.empirical_ms, 0.0);
    assert_eq!(plain_spend.empirical_evaluations, 0);
    assert_eq!(plain_spend.empirical_ms, 0.0);
    let plain_manifest = fs::read_to_string(plain_out.join("manifest.json")).unwrap();
    assert!(!plain_manifest.contains("empirical"), "{plain_manifest}");
    assert!(plain.refine_direct_ms > 0.0);

    // Empirical rerank + refine after direct rescoring.
    let out = scratch.0.join("empirical");
    let cfg = parse_dock_args(&empirical_accounting_args(
        &out,
        &["--pose-ranking", "empirical-core-v2-refine"],
    ))
    .unwrap();
    let prepared = PreparedDock::prepare(&cfg).unwrap();
    let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
    let mut spend = RefinementSpend::default();
    let summary = prepared
        .finish_nodes_with_refinement_spend(
            grid.nodes(),
            prepared.search(&grid, None, grid.charge).unwrap(),
            "miss",
            TotalClock::Phases,
            RefineDirectMode::Rescore,
            None,
            EnsemblePoses::Omit,
            &mut spend,
        )
        .unwrap();
    assert!(summary.empirical_ms > 0.0);
    assert!(summary.empirical_evaluations > 0);
    assert_eq!(summary.empirical_evaluations, spend.empirical_evaluations);
    assert_eq!(summary.empirical_ms, spend.empirical_ms);
    // Search and direct-refinement counts are untouched by the empirical stage.
    assert_eq!(summary.direct_refine_evaluations, spend.direct_evaluations);
    assert_eq!(summary.refine_direct_ms, spend.ms);
    assert!(summary.refine_direct_ms > 0.0);

    let manifest = fs::read_to_string(out.join("manifest.json")).unwrap();
    let num = |key: &str| manifest_number(&manifest, key).unwrap_or_else(|| panic!("{key}"));
    assert_eq!(
        num("empirical_evaluations"),
        summary.empirical_evaluations as f64
    );
    assert_eq!(
        num("direct_refine_evaluations"),
        spend.direct_evaluations as f64
    );
    // Per-phase milliseconds are disjoint and add up to the phase total.
    let phases = prepared.prepare_ms()
        + num("grid_build_ms")
        + num("search_ms")
        + num("refine_direct_ms")
        + num("empirical_ms")
        + num("write_ms");
    assert!(
        (phases - num("total_ms")).abs() < 0.01,
        "phases {phases} vs manifest total {}",
        num("total_ms")
    );
    assert!(
        (phases - summary.total_ms).abs() < 0.01,
        "phases {phases} vs summary total {}",
        summary.total_ms
    );
    assert!(summary.total_ms >= summary.refine_direct_ms + summary.empirical_ms);
}

#[test]
fn empirical_only_run_reports_empirical_columns_and_no_direct_refine_columns() {
    let scratch = Scratch::new("ferrumdock-empirical-rerank-accounting");
    let out = scratch.0.join("out");
    let cfg = parse_dock_args(&empirical_accounting_args(
        &out,
        &["--pose-ranking", "empirical-core-v2"],
    ))
    .unwrap();
    let prepared = PreparedDock::prepare(&cfg).unwrap();
    let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
    let mut spend = RefinementSpend::default();
    let summary = prepared
        .finish_nodes_with_refinement_spend(
            grid.nodes(),
            prepared.search(&grid, None, grid.charge).unwrap(),
            "miss",
            TotalClock::Phases,
            RefineDirectMode::None,
            None,
            EnsemblePoses::Omit,
            &mut spend,
        )
        .unwrap();
    // No direct refinement: its columns stay zero while the empirical stage
    // still reports its own time and work.
    assert_eq!(summary.direct_refine_evaluations, 0);
    assert_eq!(summary.refine_direct_ms, 0.0);
    assert!(summary.empirical_evaluations > 0);
    assert!(summary.empirical_ms > 0.0);
    let manifest = fs::read_to_string(out.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"empirical_ms\":"), "{manifest}");
    assert!(!manifest.contains("refine_direct_ms"), "{manifest}");
    assert!(
        !manifest.contains("direct_refine_evaluations"),
        "{manifest}"
    );
    let num = |key: &str| manifest_number(&manifest, key).unwrap();
    let phases = prepared.prepare_ms()
        + num("grid_build_ms")
        + num("search_ms")
        + num("empirical_ms")
        + num("write_ms");
    assert!((phases - num("total_ms")).abs() < 0.01);
}

#[test]
fn build_grid_pose_records_owned_moves_coord_buffers_and_matches_borrowed() {
    let make_candidate = |id: u64,
                          chain_id: usize,
                          proposal_index: usize,
                          inter: f64,
                          intra: f64,
                          shift: f64,
                          violation: f64,
                          feasible: bool| {
        let heavy_coords = vec![
            Vec3::new(shift, 0.0, 0.0),
            Vec3::new(shift + 1.5, 0.5, -0.25),
        ];
        let atom_coords = vec![
            heavy_coords[0],
            heavy_coords[1],
            Vec3::new(shift - 0.5, -0.5, 0.5),
        ];
        CandidatePose {
            candidate_id: id,
            chain_id,
            proposal_index,
            pose: Pose::identity(0),
            energy: PoseEnergy {
                intermolecular: inter,
                intramolecular: intra,
                box_penalty: 0.0,
                constraint_penalty: 0.0,
                search_objective: inter + intra,
            },
            heavy_coords,
            atom_coords,
            local_termination: LocalTermination::GradientConverged,
            local_truncated: false,
            local_evaluations: 12,
            local_iterations: 4,
            max_box_violation_angstrom: violation,
            feasible,
        }
    };

    let owned_candidates = vec![
        make_candidate(10, 0, 2, -7.5, 0.4, 0.0, 0.0, true),
        make_candidate(11, 1, 5, -6.8, 0.9, 1.25, 0.05, true),
        make_candidate(12, 2, 7, -5.9, 1.3, 2.5, 0.25, false),
    ];
    let borrowed_candidates = owned_candidates.clone();
    let expected_ptrs: Vec<*const Vec3> = owned_candidates
        .iter()
        .map(|c| c.atom_coords.as_ptr())
        .collect();
    let expected_caps: Vec<usize> = owned_candidates
        .iter()
        .map(|c| c.atom_coords.capacity())
        .collect();

    let torsions = TorsionAccounting {
        vina_effective_torsions: 3.0,
        active_torsion_count: 3,
        reported_torsdof: Some(3),
    };
    let rotor_weight = profile_for(ScoringProfileId::Vina).rotor_weight();
    let metric = RmsdMetric::DirectAtomOrder;

    let borrowed =
        build_grid_pose_records(&borrowed_candidates, torsions, rotor_weight, &metric).unwrap();
    let owned =
        build_grid_pose_records_owned(owned_candidates, torsions, rotor_weight, &metric).unwrap();

    assert_eq!(owned.len(), borrowed.len());
    for (i, (lhs, rhs)) in owned.iter().zip(borrowed.iter()).enumerate() {
        assert_eq!(
            lhs.coords.as_ptr(),
            expected_ptrs[i],
            "candidate {i} atom_coords buffer was cloned instead of moved"
        );
        assert_eq!(lhs.coords.capacity(), expected_caps[i]);
        assert_eq!(lhs.rank, rhs.rank);
        assert_eq!(lhs.candidate_id, rhs.candidate_id);
        assert_eq!(lhs.chain_id, rhs.chain_id);
        assert_eq!(lhs.proposal_index, rhs.proposal_index);
        assert_eq!(lhs.coords, rhs.coords);
        assert_eq!(lhs.score, rhs.score);
        assert_eq!(lhs.rmsd_from_best.to_bits(), rhs.rmsd_from_best.to_bits());
        assert_eq!(
            lhs.max_box_violation.to_bits(),
            rhs.max_box_violation.to_bits()
        );
        assert_eq!(lhs.feasible, rhs.feasible);
    }

    // Empty inputs return empty records for both paths.
    assert!(
        build_grid_pose_records(&[], torsions, rotor_weight, &metric)
            .unwrap()
            .is_empty()
    );
    assert!(
        build_grid_pose_records_owned(Vec::new(), torsions, rotor_weight, &metric)
            .unwrap()
            .is_empty()
    );

    // RMSD validation error parity (mismatched heavy_coords length).
    let mut bad_candidates = borrowed_candidates.clone();
    bad_candidates[1].heavy_coords.pop();
    let borrowed_err =
        build_grid_pose_records(&bad_candidates, torsions, rotor_weight, &metric).unwrap_err();
    let owned_err =
        build_grid_pose_records_owned(bad_candidates, torsions, rotor_weight, &metric).unwrap_err();
    assert_eq!(owned_err, borrowed_err);

    // Non-finite energy validation error parity.
    let mut nan_candidates = borrowed_candidates;
    nan_candidates[0].energy.intermolecular = f64::NAN;
    let borrowed_nan_err =
        build_grid_pose_records(&nan_candidates, torsions, rotor_weight, &metric).unwrap_err();
    let owned_nan_err =
        build_grid_pose_records_owned(nan_candidates, torsions, rotor_weight, &metric).unwrap_err();
    assert_eq!(owned_nan_err, borrowed_nan_err);
}
