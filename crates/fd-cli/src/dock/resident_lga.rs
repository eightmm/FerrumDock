//! CLI bridge from the prepared docking task to resident CUDA LGA.

use super::{
    strategy_config_for, usage_err, CudaSession, DockArgs, GpuReceptorGrid, GridCharge,
    PreparedDock, SearchFailure, SearchRun, SearchStrategyKind, StrategyConfig,
    MULTISEED_DEVICE_BUDGET_BYTES,
};
use fd_optim::mc_search::SearchConfig;
use fd_scoring::MolecularSystem;

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
use super::exec_err;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use super::{
    build_cuda_ligand_desc, cluster_top_k, cuda_opt_options, cuda_opt_outcome, cuda_opt_start,
    CandidatePose, ClusteringConfig, CudaError, CudaExecutionSummary, LocalOptTermination,
    McSearchResult, SearchAccounting, SearchError, SearchStopReason,
};
use fd_chem::PreparedMolecule;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use fd_cuda::population::{
    estimate_resident_lga_device_bytes, run_resident_lga, ResidentLgaAccounting,
    ResidentLgaCandidate, ResidentLgaOptions, ResidentLgaStop, ResidentLgaWork,
};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use fd_optim::lga::LgaConfig;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use std::time::Instant;

pub(super) const EXECUTION: &str = "resident-lga";

pub(super) fn validate_budget(
    exhaustiveness: usize,
    steps: usize,
    local_evals: usize,
) -> Result<(), (u8, String)> {
    let StrategyConfig::Lga(lga) =
        strategy_config_for(SearchStrategyKind::Lga, exhaustiveness, steps)
    else {
        unreachable!("LGA strategy configuration")
    };
    if u32::try_from(lga.population_size).is_err()
        || lga.generations.checked_add(1).is_none()
        || u32::try_from(local_evals).is_err()
    {
        return Err(usage_err(
            "--resident-lga population or local evaluation cap exceeds device limits",
        ));
    }
    Ok(())
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn options(
    search: &SearchConfig,
    lga: &LgaConfig,
    local_evals: usize,
    max_device_bytes: u64,
) -> Result<ResidentLgaOptions, (u8, String)> {
    search
        .validate()
        .map_err(|error| usage_err(error.to_string()))?;
    lga.validate()
        .map_err(|error| usage_err(error.to_string()))?;
    let local_opt = cuda_opt_options(&search.local_opt, local_evals)
        .map_err(|error| usage_err(error.to_string()))?;
    let lo = search.search_box.min_corner();
    let hi = search.search_box.max_corner();
    Ok(ResidentLgaOptions {
        // Each unique dock seed owns its independent population and work ledger.
        task_id: search.seed,
        attempt_id: 0,
        seed: search.seed,
        ligand_identity_hash: search.ligand_identity_hash,
        local_opt,
        total_evaluations: search
            .max_total_evaluations
            .map_or(u64::MAX, |cap| cap as u64),
        max_device_bytes,
        chunk_rounds: 8,
        search_min: [lo.x, lo.y, lo.z],
        search_max: [hi.x, hi.y, hi.z],
        feasibility_tolerance: search.search_box.feasibility_tolerance_angstrom,
        population_size: lga.population_size,
        generations: lga.generations,
        tournament_size: lga.tournament_size,
        crossover_rate: lga.crossover_rate,
        mutation_rate: lga.mutation_rate,
        local_search_rate: lga.local_search_rate,
        elite_count: lga.elite_count,
        translation_sigma_angstrom: lga.translation_sigma_angstrom,
        rotation_sigma_rad: lga.rotation_sigma_rad,
        torsion_sigma_rad: lga.torsion_sigma_rad,
        archive_capacity: search.archive_capacity,
        rmsd_cutoff: search.archive_rmsd_cutoff,
        energy_window: search.energy_window,
    })
}

// Validate the complete native allocation layout before constructing a large
// explicit Halton cohort or starting either grid construction or search.
pub(super) fn validate_layout(
    cfg: &DockArgs,
    search: &SearchConfig,
    ligand: &PreparedMolecule,
    system: &MolecularSystem,
    heavy_count: usize,
    steps: usize,
    local_evals: usize,
) -> Result<(), (u8, String)> {
    validate_budget(cfg.exhaustiveness, steps, local_evals)?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        let StrategyConfig::Lga(lga) =
            strategy_config_for(cfg.search_strategy, cfg.exhaustiveness, steps)
        else {
            return Err(usage_err("--resident-lga requires --search-strategy lga"));
        };
        let options = options(search, &lga, local_evals, MULTISEED_DEVICE_BUDGET_BYTES)?;
        let ligand = build_cuda_ligand_desc(ligand, system, cfg.scoring.profile())?;
        let bytes = estimate_resident_lga_device_bytes(&ligand, &options, heavy_count)
            .map_err(|error| usage_err(format!("--resident-lga workspace: {error}")))?;
        if bytes > options.max_device_bytes {
            return Err(usage_err(
                "--resident-lga workspace exceeds the device byte limit",
            ));
        }
        Ok(())
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (
            search,
            ligand,
            system,
            heavy_count,
            MULTISEED_DEVICE_BUDGET_BYTES,
        );
        Err(exec_err(
            "--resident-lga requires the Linux 64-bit CUDA runtime",
        ))
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn search_failure(
    exit_code: u8,
    message: String,
    work: ResidentLgaWork,
    began: Instant,
) -> SearchFailure {
    let total = work
        .joint_evaluations
        .checked_add(work.energy_only_evaluations)
        .and_then(|n| n.checked_add(work.other_evaluations));
    let evaluations_complete = !work.indeterminate && work.unresolved == 0 && total.is_some();
    let total_evaluations = total.unwrap_or(u64::MAX) as usize;
    let qualifier = if evaluations_complete {
        "exact"
    } else {
        "lower_bound"
    };
    SearchFailure {
        exit_code,
        message: format!(
            "CUDA resident LGA search failed (evaluations={total_evaluations}, accounting={qualifier}, joint={}, value_only={}, other={}, unresolved_reservation={}): {message}",
            work.joint_evaluations, work.energy_only_evaluations, work.other_evaluations, work.unresolved
        ),
        total_evaluations,
        resident_proposals: None,
        evaluations_complete,
        search_ms: began.elapsed().as_secs_f64() * 1000.0,
        cuda_kernel_ms: 0.0,
        cuda_htod_ms: 0.0,
        cuda_dtoh_ms: 0.0,
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn candidate(
    native: ResidentLgaCandidate,
    search: &SearchConfig,
    system: &MolecularSystem,
    heavy_indices: &[usize],
) -> Result<CandidatePose, SearchError> {
    let summary = native.summary;
    let tolerance = search.search_box.feasibility_tolerance_angstrom;
    if native.candidate_id == 0
        || !native.box_violation.is_finite()
        || native.box_violation < 0.0
        || native.feasible != (native.box_violation <= tolerance)
        || !native.search_objective.is_finite()
        || native.search_objective != f64::from(summary.total_energy)
    {
        return Err(SearchError::EvaluatorMismatch(
            "invalid resident LGA candidate receipt",
        ));
    }
    let termination = if native.value_only {
        if summary.evaluations != 1 || summary.iterations != 0 {
            return Err(SearchError::EvaluatorMismatch(
                "invalid resident LGA value receipt",
            ));
        }
        LocalOptTermination::BestStateNotConverged
    } else {
        match summary.status {
            0 => LocalOptTermination::GradientConverged,
            1 => LocalOptTermination::MaximumIterations,
            2 => LocalOptTermination::MaximumEvaluations,
            5 => LocalOptTermination::BestStateNotConverged,
            _ => {
                return Err(SearchError::EvaluatorMismatch(
                    "ineligible resident LGA local pose",
                ))
            }
        }
    };
    // cuda_opt_outcome replays kinematics only. Keep the recorded objective,
    // pre-refinement geometry and device-attested feasibility for ranking.
    let outcome = cuda_opt_outcome(
        fd_cuda::LocalOptPoseResult {
            pose: native.pose,
            inter_energy: summary.inter_energy,
            intra_energy: summary.intra_energy,
            box_penalty: summary.box_penalty,
            total_energy: summary.total_energy,
            gradient_norm: summary.gradient_norm,
            max_box_violation: summary.max_box_violation,
            iterations: summary.iterations,
            evaluations: if native.value_only {
                0
            } else {
                summary.evaluations
            },
            line_search_steps: summary.line_search_steps,
            termination,
        },
        system,
    )?;
    if !outcome.energy.is_finite() {
        return Err(SearchError::EvaluatorMismatch(
            "non-finite resident LGA energy",
        ));
    }
    let heavy_coords = heavy_indices
        .iter()
        .map(|&i| outcome.atom_coords[i])
        .collect();
    Ok(CandidatePose {
        candidate_id: native.candidate_id,
        chain_id: native.chain_id as usize,
        proposal_index: native.proposal_index as usize,
        pose: outcome.pose,
        energy: outcome.energy,
        heavy_coords,
        atom_coords: outcome.atom_coords,
        local_termination: outcome.termination,
        local_truncated: outcome.termination.is_truncated(),
        local_evaluations: outcome.evaluations,
        local_iterations: outcome.iterations,
        max_box_violation_angstrom: native.box_violation,
        feasible: native.feasible,
    })
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn search_accounting(
    counts: ResidentLgaAccounting,
    work: ResidentLgaWork,
    options: &ResidentLgaOptions,
    cancelled: bool,
) -> Option<SearchAccounting> {
    let attempts = counts
        .init_attempts
        .checked_add(counts.proposals_attempted)?;
    let local_attempts = attempts.checked_sub(work.energy_only_evaluations)?;
    let verified = work
        .joint_evaluations
        .checked_add(work.energy_only_evaluations)?;
    let feasible = counts
        .chains_initialized
        .checked_add(counts.proposals_accepted)?;
    if work.indeterminate
        || work.unresolved != 0
        || work.other_evaluations != 0
        || verified.checked_add(work.remaining)? != options.total_evaluations
        || counts.init_attempts > options.population_size as u64
        || counts.chains_initialized > counts.init_attempts
        || counts.proposals_scored > counts.proposals_attempted
        || counts.proposals_accepted > counts.proposals_scored
        || counts.local_failures > local_attempts
        || feasible
            .checked_add(counts.infeasible)?
            .checked_add(counts.local_failures)?
            > attempts
    {
        return None;
    }
    Some(SearchAccounting {
        chains_requested: options.population_size,
        chains_initialized: counts.chains_initialized as usize,
        chains_failed_initialization: options.population_size - counts.chains_initialized as usize,
        init_attempts: counts.init_attempts as usize,
        proposals_attempted: counts.proposals_attempted as usize,
        proposals_accepted_mc: counts.proposals_accepted as usize,
        proposals_rejected_local_failure: counts.local_failures as usize,
        proposals_infeasible: counts.infeasible as usize,
        total_joint_evaluations: work.joint_evaluations as usize,
        total_energy_only_evaluations: work.energy_only_evaluations as usize,
        cancelled,
        ..SearchAccounting::default()
    })
}

impl PreparedDock {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub(super) fn search_resident_lga(
        &self,
        grid: &GpuReceptorGrid,
        session: &CudaSession,
        charge: GridCharge,
        max_device_bytes: u64,
    ) -> Result<SearchRun, SearchFailure> {
        let began = Instant::now();
        let cfg = &self.search_cfg;
        let StrategyConfig::Lga(lga) = strategy_config_for(
            self.cfg.search_strategy,
            self.cfg.exhaustiveness,
            self.resolved_mc_steps,
        ) else {
            return Err(usage_err("--resident-lga requires --search-strategy lga").into());
        };
        let options = options(cfg, &lga, self.resolved_local_evals, max_device_bytes)?;
        let starts = cfg
            .initial_poses
            .as_deref()
            .filter(|starts| starts.len() == lga.population_size && cfg.max_init_retries_per_chain == 0)
            .ok_or_else(|| usage_err("--resident-lga requires one explicit start per population slot and zero retries"))?;
        let starts = starts
            .iter()
            .map(|pose| cuda_opt_start(pose, &self.system))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| usage_err(error.to_string()))?;
        let ligand =
            build_cuda_ligand_desc(&self.ligand, &self.system, self.cfg.scoring.profile())?;
        let heavy = self
            .heavy_indices
            .iter()
            .copied()
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                usage_err("--resident-lga heavy-atom index exceeds the u32 device limit")
            })?;
        let device = run_resident_lga(
            grid,
            &ligand,
            self.cfg.scoring.cuda().default_weights(),
            &starts,
            &heavy,
            &options,
            None,
        )
        .map_err(|failure| {
            let before_work = failure.stage_status.is_none()
                && failure.work.unresolved == 0
                && !failure.work.indeterminate
                && failure.work.remaining == options.total_evaluations
                && failure.work.joint_evaluations == 0
                && failure.work.energy_only_evaluations == 0
                && failure.work.other_evaluations == 0;
            let user_error = before_work
                && matches!(
                    &failure.error,
                    CudaError::LaunchLimit(_) | CudaError::InvalidInput(_)
                );
            search_failure(
                if user_error { 2 } else { 1 },
                failure.to_string(),
                failure.work,
                began,
            )
        })?;
        let fail = |message: String| {
            let mut failure = search_failure(1, message, device.work, began);
            failure.cuda_kernel_ms = device.timing.kernel_ms;
            failure.cuda_htod_ms = device.timing.htod_ms;
            failure.cuda_dtoh_ms = device.timing.dtoh_ms;
            failure
        };
        let accounting = search_accounting(
            device.accounting,
            device.work,
            &options,
            device.stop == ResidentLgaStop::Cancelled,
        )
        .ok_or_else(|| fail("invalid resident LGA work receipt".to_owned()))?;
        let best_search_pose = device
            .best
            .map(|entry| candidate(entry, cfg, &self.system, &self.heavy_indices))
            .transpose()
            .map_err(|error| fail(error.to_string()))?;
        let archive = device
            .archive
            .into_iter()
            .map(|entry| {
                if !entry.feasible {
                    return Err(SearchError::EvaluatorMismatch(
                        "infeasible pose in resident LGA archive",
                    ));
                }
                candidate(entry, cfg, &self.system, &self.heavy_indices)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| fail(error.to_string()))?;
        let candidates = cluster_top_k(
            &archive,
            &ClusteringConfig {
                rmsd_cutoff: cfg.archive_rmsd_cutoff,
                max_modes: cfg.num_modes,
                energy_window: cfg.energy_window,
                metric: cfg.rmsd_metric.clone(),
            },
        )
        .map_err(|error| fail(error.to_string()))?;
        let stop_reason = match device.stop {
            ResidentLgaStop::Cancelled => SearchStopReason::Cancelled,
            ResidentLgaStop::EmptyFeasiblePopulation => {
                SearchStopReason::AllChainsFailedInitialization
            }
            ResidentLgaStop::EvaluationBudgetExhausted => {
                SearchStopReason::EvaluationBudgetExhausted
            }
            ResidentLgaStop::Completed => SearchStopReason::Completed,
        };
        let info = session.device_info();
        let cuda = CudaExecutionSummary {
            device_ordinal: self.cfg.device_ordinal,
            device_name: info.name.clone(),
            driver_version: info.driver_version,
            compute_capability: (info.compute_major, info.compute_minor),
            ptx_source: device.ptx_source.to_owned(),
            kernel_mapping: "thread-per-pose".to_owned(),
            batches_executed: device.batches_executed,
            grid_upload_ms: charge.htod_ms,
            grid_kernel_ms: charge.kernel_ms,
            grid_validate_dtoh_ms: charge.dtoh_ms,
            htod_ms: device.timing.htod_ms,
            kernel_ms: device.timing.kernel_ms,
            dtoh_ms: device.timing.dtoh_ms,
        };
        let candidate_supports = vec![1; candidates.len()];
        Ok(SearchRun {
            cooperative: None,
            search: McSearchResult {
                candidates,
                candidate_supports,
                best_search_pose,
                stop_reason,
                accounting,
            },
            failed_energy_only_evaluations: 0,
            search_ms: began.elapsed().as_secs_f64() * 1000.0,
            cuda: Some(cuda),
            charge,
        })
    }

    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    pub(super) fn search_resident_lga(
        &self,
        _grid: &GpuReceptorGrid,
        _session: &CudaSession,
        _charge: GridCharge,
        _max_device_bytes: u64,
    ) -> Result<SearchRun, SearchFailure> {
        Err(exec_err("--resident-lga requires the Linux 64-bit CUDA runtime").into())
    }
}

#[cfg(all(test, target_os = "linux", target_pointer_width = "64"))]
mod tests {
    use super::*;
    use crate::dock::{parse_dock_args_full, BackendKind};
    use std::path::Path;

    fn args(backend: &str, strategy: &str, sampler: &str) -> Vec<String> {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let path = |name| fixture.join(name).display().to_string();
        vec![
            "--receptor".into(),
            path("receptor.fdmol"),
            "--ligand".into(),
            path("ligand.fdmol"),
            "--box-json".into(),
            path("box.json"),
            "--out-dir".into(),
            "unused-lga-test-output".into(),
            "--backend".into(),
            backend.into(),
            "--search-strategy".into(),
            strategy.into(),
            "--init-sampler".into(),
            sampler.into(),
            "--seeds".into(),
            "9,4".into(),
            "--exhaustiveness".into(),
            "3".into(),
            "--mc-steps".into(),
            "4".into(),
            "--local-evals".into(),
            "24".into(),
        ]
    }

    #[test]
    fn accepted_explicit_path_preserves_default_opt00_and_cpu_halton_seed_order() {
        let mut native = args("cuda", "lga", "halton");
        native.push("--resident-lga".into());
        let (native, seeds, _, _) = parse_dock_args_full(&native).unwrap();
        let (reference, _, _, _) = parse_dock_args_full(&args("cpu", "lga", "halton")).unwrap();
        assert_eq!(seeds, [9, 4]);
        assert_eq!(native.backend, BackendKind::Cuda);
        assert_eq!(native.search_execution(), EXECUTION);
        assert_eq!(native.rng_policy(), "pcg64-device-splitmix-v1");
        assert_eq!(native.optimizer.as_str(), "opt00");
        assert!(!native.resident_mc);
        let StrategyConfig::Lga(policy) =
            strategy_config_for(native.search_strategy, native.exhaustiveness, 4)
        else {
            panic!("expected LGA policy");
        };
        assert_eq!(policy.local_search_rate, 0.25);
        let native = PreparedDock::prepare(&native).unwrap();
        let reference = PreparedDock::prepare(&reference).unwrap();
        let starts = native.search_cfg.initial_poses.as_ref().unwrap();
        assert_eq!(starts.len(), policy.population_size);
        assert_eq!(Some(starts), reference.search_cfg.initial_poses.as_ref());
        assert_eq!(native.search_cfg.max_init_retries_per_chain, 0);
        let second = native.clone_for_seed(seeds[1], "unused-lga-test-output".into());
        let second_ref = reference.clone_for_seed(seeds[1], "unused-lga-test-output".into());
        assert_eq!(
            second.search_cfg.initial_poses,
            second_ref.search_cfg.initial_poses
        );
        assert_ne!(Some(starts), second.search_cfg.initial_poses.as_ref());
    }

    #[test]
    fn rejects_incompatible_native_requests_before_inputs_or_cuda_discovery() {
        for (backend, strategy, sampler, extra, diagnostic) in [
            ("cpu", "lga", "halton", &[][..], "requires --backend cuda"),
            (
                "cuda",
                "csa",
                "halton",
                &[][..],
                "requires --search-strategy lga",
            ),
            ("cuda", "lga", "random", &[][..], "requires explicit starts"),
            (
                "cuda",
                "lga",
                "halton",
                &["--optimizer", "opt01"][..],
                "requires --optimizer opt00",
            ),
            (
                "cuda",
                "lga",
                "halton",
                &["--cuda-mapping", "warp"][..],
                "auto or thread",
            ),
            (
                "cuda",
                "lga",
                "halton",
                &["--rmsd-metric", "symmetry"][..],
                "requires --rmsd-metric direct",
            ),
            (
                "cuda",
                "lga",
                "halton",
                &["--device-diversity"][..],
                "owns its device archive",
            ),
            (
                "cuda",
                "lga",
                "halton",
                &["--resident-mc"][..],
                "another resident search",
            ),
            (
                "cuda",
                "lga",
                "halton",
                &["--resident-csa"][..],
                "another resident search",
            ),
            (
                "cuda",
                "lga",
                "halton",
                &["--pocket-set", "invalid"][..],
                "one prepared receptor",
            ),
        ] {
            let mut requested = args(backend, strategy, sampler);
            requested[1] = "missing-input-would-fail-if-opened".into();
            requested.push("--resident-lga".into());
            requested.extend(extra.iter().map(|&flag| flag.to_owned()));
            let error = super::super::run(&requested).unwrap_err();
            assert_eq!(error.0, 2, "{error:?}");
            assert!(error.1.contains(diagnostic), "{error:?}");
        }
    }

    #[test]
    fn failure_preserves_split_known_work_and_unknown_reservation() {
        let known = ResidentLgaWork {
            joint_evaluations: 7,
            energy_only_evaluations: 3,
            ..ResidentLgaWork::default()
        };
        let exact = search_failure(1, "test".into(), known, Instant::now());
        assert_eq!(exact.total_evaluations, 10);
        assert!(exact.evaluations_complete);
        let pending = ResidentLgaWork {
            unresolved: 12,
            indeterminate: true,
            ..known
        };
        let partial = search_failure(1, "test".into(), pending, Instant::now());
        assert_eq!(partial.total_evaluations, 10);
        assert!(!partial.evaluations_complete);
        assert!(partial.message.contains("unresolved_reservation=12"));
        assert!(partial.message.contains("joint=7, value_only=3"));
    }

    #[test]
    fn value_only_output_keeps_its_score_and_spends_no_local_evaluation() {
        let (cfg, _, _, _) = parse_dock_args_full(&args("cpu", "lga", "halton")).unwrap();
        let prep = PreparedDock::prepare(&cfg).unwrap();
        let pose = &prep.search_cfg.initial_poses.as_ref().unwrap()[0];
        let native = ResidentLgaCandidate {
            pose: cuda_opt_start(pose, &prep.system).unwrap(),
            summary: fd_cuda::FdLocalOptSummaryF32 {
                inter_energy: -3.0,
                intra_energy: 1.0,
                total_energy: -2.0,
                evaluations: 1,
                ..fd_cuda::FdLocalOptSummaryF32::default()
            },
            chain_id: 3,
            proposal_index: 4,
            candidate_id: 8,
            search_objective: -2.0,
            box_violation: 0.0,
            feasible: true,
            value_only: true,
        };
        let result =
            candidate(native, &prep.search_cfg, &prep.system, &prep.heavy_indices).unwrap();
        assert_eq!(
            (result.chain_id, result.proposal_index, result.candidate_id),
            (3, 4, 8)
        );
        assert_eq!(result.energy.search_objective, -2.0);
        assert_eq!(result.local_evaluations, 0);
        assert_eq!(result.local_iterations, 0);
        assert_eq!(
            result.local_termination,
            fd_optim::mc_search::LocalTermination::BestStateNotConverged
        );
    }
}
