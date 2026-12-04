//! Host MC with task-local state and a shared-grid ragged CUDA BFGS solve at
//! each initialization/proposal boundary. A changing set of active chains
//! changes the packed layout, never the RNG identity or scientific effort.
use super::*;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use fd_cuda::cross_ligand::{BucketSpec, LigandRequest, RaggedLocalOptWorkspace};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use fd_optim::mc_search::{run_mc_search_mixed_batch, McTaskLayout};

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl PreparedDock {
    pub(crate) fn search_ragged_mc(
        tasks: &[&Self],
        grid: &GpuReceptorGrid,
        session: &CudaSession,
        first_charge: GridCharge,
        budget_bytes: u64,
    ) -> (Vec<Result<SearchRun, SearchFailure>>, usize) {
        if tasks.is_empty() {
            return (vec![], 0);
        }
        if tasks[0].cfg.resident_mc {
            return ragged_resident(tasks, grid, session, first_charge, budget_bytes);
        }
        let clock = Instant::now();
        let descriptors = match tasks
            .iter()
            .map(|t| build_cuda_ligand_desc(&t.ligand, &t.system, t.cfg.scoring))
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(d) => d,
            Err((code, msg)) => return (zero_eval_batch_failures(tasks.len(), code, msg), 0),
        };
        let configs: Vec<_> = tasks.iter().map(|t| t.search_cfg.clone()).collect();
        let layouts: Vec<_> = tasks
            .iter()
            .map(|t| McTaskLayout {
                active_torsions: t.torsion_count(),
                heavy_atom_indices: &t.heavy_indices,
            })
            .collect();
        let spec = BucketSpec {
            max_atoms: usize::MAX,
            max_torsions: usize::MAX,
            max_intra_pairs: usize::MAX,
            max_total_poses: u32::MAX as usize,
            max_workspace_bytes: budget_bytes,
        };
        let profile = grid.profile();
        let mut workspace: Option<RaggedLocalOptWorkspace<'static>> = None;
        // A group consists of poses from one task with the same remaining
        // local-evaluation cap. Different groups can share a single launch.
        let mut previous_layout = Vec::new();
        let mut detail = None;
        let mut evaluations = vec![0usize; tasks.len()];
        let mut complete = vec![true; tasks.len()];
        let mut timing = vec![fd_cuda::cross_ligand::BatchTiming::default(); tasks.len()];
        let mut packed = 0;
        let search = run_mc_search_mixed_batch(&configs, &layouts, None, |owners, starts, caps| {
            let mut indices = BTreeMap::<(usize, usize), Vec<usize>>::new();
            for (i, (&(owner, _), &cap)) in owners.iter().zip(caps).enumerate() {
                indices.entry((owner, cap)).or_default().push(i);
            }
            let layout: Vec<_> = indices
                .iter()
                .map(|(&key, indices)| (key, indices.len()))
                .collect();
            let poses = indices
                .iter()
                .map(|(&(owner, _), indices)| {
                    indices
                        .iter()
                        .map(|&i| cuda_opt_start(&starts[i], &tasks[owner].system))
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut failed = |msg: String| {
                detail = Some(msg);
                SearchError::EvaluatorMismatch("ragged CUDA MC stage failed")
            };
            if let Some(ws) = workspace.as_mut().filter(|_| layout == previous_layout) {
                ws.replace_starts(&poses)
                    .map_err(|e| failed(e.to_string()))?;
            } else {
                // Release the previous scratch allocation before reserving a new layout.
                drop(workspace.take());
                let requests = indices
                    .keys()
                    .zip(poses)
                    .enumerate()
                    .map(|(i, (&(owner, cap), poses))| {
                        let config = &configs[owner].local_opt;
                        Ok(LigandRequest {
                            task_id: i as u64,
                            profile: tasks[owner].cfg.scoring.cuda(),
                            ligand: descriptors[owner].clone(),
                            poses,
                            options: cuda_opt_options(config, cap)?,
                            params: cuda_variant_params(config),
                            variant: cuda_variant(config.variant),
                        })
                    })
                    .collect::<Result<Vec<_>, SearchError>>()?;
                workspace = Some(
                    RaggedLocalOptWorkspace::from_owned_requests(
                        session,
                        grid,
                        profile.default_weights(),
                        requests,
                        &spec,
                    )
                    .map_err(|e| failed(e.to_string()))?,
                );
                previous_layout = layout;
            }
            let report = workspace.as_mut().expect("validated workspace").solve();
            let active: BTreeSet<_> = indices.keys().map(|&(owner, _)| owner).collect();
            if active.len() > 1 {
                packed += report.timing.launches;
            }
            let share = 1.0 / active.len() as f64;
            for owner in active {
                timing[owner].launches += report.timing.launches;
                timing[owner].htod_ms += report.timing.htod_ms * share;
                timing[owner].kernel_ms += report.timing.kernel_ms * share;
                timing[owner].dtoh_ms += report.timing.dtoh_ms * share;
            }

            // Preserve all known work even if a sibling request's readback fails.
            let mut outputs: Vec<_> = (0..starts.len()).map(|_| None).collect();
            let mut error = None;
            for (i, ((&(owner, _), positions), row)) in
                indices.iter().zip(report.outcomes).enumerate()
            {
                if row.task_id != i as u64 {
                    complete[owner] = false;
                    error.get_or_insert_with(|| "ragged result ownership mismatch".into());
                    continue;
                }
                evaluations[owner] += row.observed_evaluations as usize;
                complete[owner] &= row.evaluations_complete;
                match row.result {
                    Ok(solved) if solved.poses.len() == positions.len() => {
                        for (&position, output) in positions.iter().zip(solved.poses) {
                            match cuda_opt_outcome(output, &tasks[owner].system) {
                                Ok(outcome) => outputs[position] = Some(Ok(outcome)),
                                Err(e) => {
                                    error.get_or_insert_with(|| e.to_string());
                                }
                            }
                        }
                    }
                    Ok(_) => {
                        error.get_or_insert_with(|| {
                            "ragged result ownership or count mismatch".into()
                        });
                    }
                    Err(e) => {
                        error.get_or_insert(e);
                    }
                }
            }
            if let Some(e) = error {
                return Err(failed(e));
            }
            outputs
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| failed("missing ragged result".into()))
        });
        let share = 1.0 / tasks.len() as f64;
        let wall = clock.elapsed().as_secs_f64() * 1000.0 * share;
        let results = match search {
            Err(err) => {
                let (code, msg) = exec_err(format!(
                    "CUDA ragged MC search failed: {}",
                    detail.unwrap_or_else(|| err.error.to_string())
                ));
                evaluations
                    .into_iter()
                    .zip(complete)
                    .zip(&timing)
                    .map(|((total_evaluations, evaluations_complete), t)| {
                        Err(SearchFailure {
                            exit_code: code,
                            message: msg.clone(),
                            total_evaluations,
                            evaluations_complete,
                            resident_proposals: None,
                            search_ms: wall,
                            cuda_kernel_ms: t.kernel_ms,
                            cuda_htod_ms: t.htod_ms,
                            cuda_dtoh_ms: t.dtoh_ms,
                        })
                    })
                    .collect()
            }
            Ok(results) => {
                let info = session.device_info();
                results
                    .into_iter()
                    .enumerate()
                    .map(|(i, search)| {
                        let charge = if i == 0 {
                            first_charge
                        } else {
                            GridCharge::default()
                        };
                        Ok(SearchRun {
                            search,
                            failed_energy_only_evaluations: 0,
                            search_ms: wall,
                            cuda: Some(CudaExecutionSummary {
                                device_ordinal: info.ordinal,
                                device_name: info.name.clone(),
                                driver_version: info.driver_version,
                                compute_capability: (info.compute_major, info.compute_minor),
                                ptx_source: CUDA_PTX_SOURCE.to_owned(),
                                kernel_mapping: "ragged-thread-per-pose".into(),
                                batches_executed: timing[i].launches,
                                grid_upload_ms: charge.htod_ms,
                                grid_kernel_ms: charge.kernel_ms,
                                grid_validate_dtoh_ms: charge.dtoh_ms,
                                htod_ms: timing[i].htod_ms,
                                kernel_ms: timing[i].kernel_ms,
                                dtoh_ms: timing[i].dtoh_ms,
                            }),
                            charge,
                        })
                    })
                    .collect()
            }
        };
        (results, packed)
    }
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
impl PreparedDock {
    pub(crate) fn search_ragged_mc(
        tasks: &[&Self],
        _: &GpuReceptorGrid,
        _: &CudaSession,
        _: GridCharge,
        _: u64,
    ) -> (Vec<Result<SearchRun, SearchFailure>>, usize) {
        (
            zero_eval_batch_failures(
                tasks.len(),
                1,
                "ragged CUDA execution requires 64-bit Linux".into(),
            ),
            0,
        )
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn ragged_resident(
    tasks: &[&PreparedDock],
    grid: &GpuReceptorGrid,
    session: &CudaSession,
    first_charge: GridCharge,
    budget_bytes: u64,
) -> (Vec<Result<SearchRun, SearchFailure>>, usize) {
    use fd_cuda::cross_ligand::resident::{RaggedMcWorkspace, ResidentRequest};

    struct Archive {
        schedule: ResidentChunkSchedule,
        tolerance: f32,
        pool: Vec<CandidatePose>,
        best: Option<CandidatePose>,
        next_id: u64,
        accepts: Vec<u32>,
        best_keys: Vec<Option<(u32, u32)>>,
        chains: Vec<fd_cuda::McChainSnapshot>,
        error: Option<String>,
        unknown: bool,
        launches: usize,
        timing: (f64, f64, f64),
    }
    let clock = Instant::now();
    let mut archives = Vec::with_capacity(tasks.len());
    let requests = tasks
        .iter()
        .enumerate()
        .map(|(id, t)| {
            let cfg = &t.search_cfg;
            let n = cfg.num_chains;
            let options = build_resident_chunk_options(cfg)?;
            let ligand = build_cuda_ligand_desc(&t.ligand, &t.system, t.cfg.scoring)?;
            let starts = resident_chain_starts(cfg, &t.system)?;
            let total = cfg
                .max_total_evaluations
                .map(u32::try_from)
                .transpose()
                .map_err(exec_err)?;
            let chains = (0..n)
                .map(|i| ChainInitSpec {
                    seed: cfg.seed,
                    ligand_identity_hash: cfg.ligand_identity_hash,
                    logical_chain_id: i,
                    eval_budget: total.map(|budget| {
                        budget / n as u32 + u32::from((i as u32) < budget % n as u32)
                    }),
                })
                .collect();
            archives.push(Archive {
                schedule: ResidentChunkSchedule::new(cfg.num_modes, n, cfg.proposals_per_chain),
                tolerance: options.feasibility_tolerance,
                pool: vec![],
                best: None,
                next_id: 1,
                accepts: vec![0; n],
                best_keys: vec![None; n],
                chains: vec![],
                error: None,
                unknown: false,
                launches: 0,
                timing: (0., 0., 0.),
            });
            Ok(ResidentRequest {
                task_id: id as u64,
                profile: t.cfg.scoring.cuda(),
                ligand,
                starts,
                chains,
                options,
            })
        })
        .collect::<Result<Vec<_>, (u8, String)>>();
    let spec = BucketSpec {
        max_atoms: usize::MAX,
        max_torsions: usize::MAX,
        max_intra_pairs: usize::MAX,
        max_total_poses: u32::MAX as usize,
        max_workspace_bytes: budget_bytes,
    };
    let mut ws = match requests
        .and_then(|r| RaggedMcWorkspace::new(session, grid, r, &spec).map_err(exec_err))
    {
        Ok(w) => w,
        Err((c, m)) => return (zero_eval_batch_failures(tasks.len(), c, m), 0),
    };
    let rounds = archives.iter().map(|a| a.schedule.len()).max().unwrap_or(0);
    let mut packed = 0;
    for r in 0..rounds {
        let steps: Vec<_> = archives
            .iter()
            .map(|a| {
                a.schedule
                    .steps_at(r)
                    .filter(|_| a.error.is_none())
                    .map(|steps| u32::try_from(steps).expect("bounded resident chunks"))
            })
            .collect();
        let active = steps.iter().flatten().count();
        if active == 0 {
            break;
        }
        let readback = match ws.run_round(&steps) {
            Ok(out) => out,
            Err(err) => {
                for (step, a) in steps.iter().zip(&mut archives) {
                    if step.is_some() {
                        a.unknown = err.work_unknown;
                        a.error = Some(if err.work_unknown {
                            format!("ragged resident MC chunk failed: {err} (affected chunk work unknown)")
                        } else {
                            format!("ragged resident MC chunk rejected before launch: {err}")
                        });
                    }
                }
                break;
            }
        };
        if active > 1 {
            packed += 1;
        }
        let inv = 1. / active as f64;
        for (((a, task), step), chains) in archives
            .iter_mut()
            .zip(tasks)
            .zip(steps)
            .zip(readback.tasks)
        {
            let Some(step) = step else { continue };
            a.timing.0 += readback.htod_ms * inv;
            a.timing.1 += readback.kernel_ms * inv;
            a.timing.2 += readback.dtoh_ms * inv;
            a.launches += 1;
            a.chains = chains;
            let t = ResidentTask::from(*task);
            if let Err(e) = extract_resident_chunk_candidates(
                &[t],
                task.cfg.exhaustiveness,
                task.system.kinematics.pivot_ref(),
                a.tolerance,
                step as usize,
                &a.chains,
                std::slice::from_mut(&mut a.pool),
                std::slice::from_mut(&mut a.best),
                std::slice::from_mut(&mut a.next_id),
                std::slice::from_mut(&mut a.accepts),
                std::slice::from_mut(&mut a.best_keys),
            ) {
                a.error = Some(e.to_string());
            }
        }
    }
    let wall = clock.elapsed().as_secs_f64() * 1000. / tasks.len() as f64;
    let info = session.device_info();
    let results = tasks
        .iter()
        .zip(archives)
        .enumerate()
        .map(|(i, (task, a))| {
            let cfg = &task.search_cfg;
            let accounting = resident_accounting(&a.chains);
            let (htod_ms, kernel_ms, dtoh_ms) = a.timing;
            let fail = |message| SearchFailure {
                exit_code: 1,
                message,
                total_evaluations: accounting.total_joint_evaluations,
                resident_proposals: (!a.unknown).then_some(accounting.proposals_attempted),
                evaluations_complete: !a.unknown,
                search_ms: wall,
                cuda_kernel_ms: kernel_ms,
                cuda_htod_ms: htod_ms,
                cuda_dtoh_ms: dtoh_ms,
            };
            if let Some(error) = a.error {
                return Err(fail(error));
            }
            let candidates = cluster_top_k(
                &a.pool,
                &ClusteringConfig {
                    rmsd_cutoff: cfg.archive_rmsd_cutoff,
                    max_modes: cfg.num_modes,
                    energy_window: cfg.energy_window,
                    metric: cfg.rmsd_metric.clone(),
                },
            )
            .map_err(|e| fail(e.to_string()))?;
            let stop_reason = if candidates.is_empty() {
                SearchStopReason::NoFeasiblePoses
            } else if a.chains.iter().any(|s| s.state.budget_exhausted != 0) {
                SearchStopReason::EvaluationBudgetExhausted
            } else {
                SearchStopReason::Completed
            };
            let charge = if i == 0 {
                first_charge
            } else {
                GridCharge::default()
            };
            Ok(SearchRun {
                search: McSearchResult {
                    candidates,
                    best_search_pose: a.best,
                    stop_reason,
                    accounting,
                },
                failed_energy_only_evaluations: 0,
                search_ms: wall,
                cuda: Some(CudaExecutionSummary {
                    device_ordinal: info.ordinal,
                    device_name: info.name.clone(),
                    driver_version: info.driver_version,
                    compute_capability: (info.compute_major, info.compute_minor),
                    ptx_source: CUDA_PTX_SOURCE.into(),
                    kernel_mapping: "ragged-warp-per-chain".into(),
                    batches_executed: a.launches,
                    grid_upload_ms: charge.htod_ms,
                    grid_kernel_ms: charge.kernel_ms,
                    grid_validate_dtoh_ms: charge.dtoh_ms,
                    htod_ms,
                    kernel_ms,
                    dtoh_ms,
                }),
                charge,
            })
        })
        .collect();
    (results, packed)
}
