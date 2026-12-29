//! Host MC with task-local state and a shared-grid ragged CUDA BFGS solve at
//! each initialization/proposal boundary. A changing set of active chains
//! changes the packed layout, never the RNG identity or scientific effort.
use super::*;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use fd_cuda::cross_ligand::{BucketSpec, LigandRequest, RaggedLocalOptWorkspace};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use fd_optim::mc_search::{run_mc_search_mixed_batch, McTaskLayout};

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[derive(Default)]
struct RaggedTaskWork {
    evaluations: usize,
    unknown_evaluations: bool,
    error: Option<String>,
    timing: fd_cuda::cross_ligand::BatchTiming,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn active_pose_groups(
    work: &[RaggedTaskWork],
    owners: &[(usize, usize)],
    caps: &[usize],
) -> BTreeMap<(usize, usize), Vec<usize>> {
    let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for (position, (&(owner, _), &cap)) in owners.iter().zip(caps).enumerate() {
        if work[owner].error.is_none() {
            groups.entry((owner, cap)).or_default().push(position);
        }
    }
    groups
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl RaggedTaskWork {
    fn record_row(
        &mut self,
        row: fd_cuda::cross_ligand::LigandOutcome,
        positions: &[usize],
        mut write_pose: impl FnMut(usize, fd_cuda::LocalOptPoseResult) -> Result<(), SearchError>,
    ) {
        self.evaluations += row.observed_evaluations as usize;
        self.unknown_evaluations |= !row.evaluations_complete;
        let decoded = row.result.and_then(|solved| {
            if solved.poses.len() != positions.len() {
                return Err("ragged result pose count mismatch".into());
            }
            for (&position, pose) in positions.iter().zip(solved.poses) {
                write_pose(position, pose).map_err(|error| error.to_string())?;
            }
            Ok(())
        });
        if let Err(error) = decoded {
            self.error.get_or_insert(error);
        }
    }

    fn failure(&self, reason: &str, wall_ms: f64) -> SearchFailure {
        SearchFailure {
            exit_code: 1,
            message: format!("CUDA ragged MC search failed: {reason}"),
            total_evaluations: self.evaluations,
            evaluations_complete: !self.unknown_evaluations,
            resident_proposals: None,
            search_ms: wall_ms,
            cuda_kernel_ms: self.timing.kernel_ms,
            cuda_htod_ms: self.timing.htod_ms,
            cuda_dtoh_ms: self.timing.dtoh_ms,
        }
    }
}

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
            .map(|t| build_cuda_ligand_desc(&t.ligand, &t.system, t.cfg.scoring.profile()))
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
        let mut work: Vec<_> = tasks.iter().map(|_| RaggedTaskWork::default()).collect();
        let mut packed = 0;
        let search = run_mc_search_mixed_batch(&configs, &layouts, None, |owners, starts, caps| {
            let indices = active_pose_groups(&work, owners, caps);
            // Failed tasks can still have live MC chains, but no subsequent
            // stage may submit them or count synthetic failures as device work.
            let mut outputs =
                vec![Err(SearchError::EvaluatorMismatch("ragged task failed")); starts.len()];
            if indices.is_empty() {
                return Ok(outputs);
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
                let timing = &mut work[owner].timing;
                timing.launches += report.timing.launches;
                timing.htod_ms += report.timing.htod_ms * share;
                timing.kernel_ms += report.timing.kernel_ms * share;
                timing.dtoh_ms += report.timing.dtoh_ms * share;
            }

            // Preserve all known work even if a sibling request's readback fails.
            let mut wrong_owner = report.outcomes.len() != indices.len();
            for (i, ((&(owner, _), positions), row)) in
                indices.iter().zip(report.outcomes).enumerate()
            {
                if row.task_id != i as u64 {
                    wrong_owner = true;
                    continue;
                }
                work[owner].record_row(row, positions, |position, pose| {
                    outputs[position] = Ok(cuda_opt_outcome(pose, &tasks[owner].system)?);
                    Ok(())
                });
            }
            if wrong_owner {
                for &(owner, _) in indices.keys() {
                    work[owner].unknown_evaluations = true;
                }
                return Err(failed("ragged result ownership mismatch".to_owned()));
            }
            if work.iter().all(|task| task.error.is_some()) {
                return Err(failed("all ragged tasks failed".to_owned()));
            }
            Ok(outputs)
        });
        let share = 1.0 / tasks.len() as f64;
        let wall = clock.elapsed().as_secs_f64() * 1000.0 * share;
        let results = match search {
            Err(err) => {
                let reason = detail.unwrap_or_else(|| err.error.to_string());
                work.iter()
                    .map(|task| Err(task.failure(task.error.as_deref().unwrap_or(&reason), wall)))
                    .collect()
            }
            Ok(results) => {
                let info = session.device_info();
                results
                    .into_iter()
                    .enumerate()
                    .map(|(i, search)| {
                        let task = &work[i];
                        if let Some(error) = &task.error {
                            return Err(task.failure(error, wall));
                        }
                        let charge = if i == 0 {
                            first_charge
                        } else {
                            GridCharge::default()
                        };
                        Ok(SearchRun {
                            cooperative: None,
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
                                batches_executed: task.timing.launches,
                                grid_upload_ms: charge.htod_ms,
                                grid_kernel_ms: charge.kernel_ms,
                                grid_validate_dtoh_ms: charge.dtoh_ms,
                                htod_ms: task.timing.htod_ms,
                                kernel_ms: task.timing.kernel_ms,
                                dtoh_ms: task.timing.dtoh_ms,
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

    let ordered = tasks[0].cfg.opt_ins.ragged_ordered;
    if tasks
        .iter()
        .any(|t| t.cfg.opt_ins.ragged_ordered != ordered)
    {
        return (
            zero_eval_batch_failures(tasks.len(), 1, "mixed ragged gradient policies".into()),
            0,
        );
    }
    let workspace = if ordered {
        RaggedMcWorkspace::new_ordered
    } else {
        RaggedMcWorkspace::new
    };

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
            let ligand = build_cuda_ligand_desc(&t.ligand, &t.system, t.cfg.scoring.profile())?;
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
    let mut ws = match requests.and_then(|r| workspace(session, grid, r, &spec).map_err(exec_err)) {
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
            fd_cuda::McLocalSolveCounts::from_chain_states(
                a.chains.iter().map(|c| &c.state),
                resident_init_attempts(cfg.initial_poses.is_some()),
            )
            .map_err(|e| fail(e.to_string()))?;
            let (candidates, candidate_supports): (Vec<_>, Vec<_>) = task
                .measure_resident_candidates(|| {
                    fd_optim::rmsd::cluster_top_k_with_support(
                        &a.pool,
                        &cfg.final_clustering(),
                        fd_optim::rmsd::DEFAULT_RMSD_CUTOFF_ANGSTROM,
                    )
                })
                .map_err(|e| fail(e.to_string()))?
                .into_iter()
                .unzip();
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
                cooperative: None,
                search: McSearchResult {
                    candidates,
                    candidate_supports,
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
                    kernel_mapping: if ordered {
                        RAGGED_ORDERED_MAPPING
                    } else {
                        "ragged-warp-per-chain"
                    }
                    .into(),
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

#[cfg(all(test, target_os = "linux", target_pointer_width = "64"))]
mod tests {
    use super::*;
    use fd_cuda::cross_ligand::{LigandOutcome, LigandSolve};

    #[test]
    fn failed_readback_keeps_its_counter_and_only_excludes_its_owner() {
        let mut work = [RaggedTaskWork::default(), RaggedTaskWork::default()];
        let good = fd_cuda::LocalOptPoseResult {
            pose: LocalOptPoseF32 {
                translation: [0.0; 3],
                orientation: [1.0, 0.0, 0.0, 0.0],
                torsions: vec![],
            },
            inter_energy: 0.0,
            intra_energy: 0.0,
            box_penalty: 0.0,
            total_energy: 0.0,
            gradient_norm: 0.0,
            max_box_violation: 0.0,
            iterations: 1,
            evaluations: 2,
            line_search_steps: 0,
            termination: LocalOptTermination::GradientConverged,
        };
        let success = LigandOutcome {
            task_id: 1,
            num_atoms: 1,
            observed_evaluations: 2,
            evaluations_complete: true,
            result: Ok(LigandSolve {
                poses: vec![good],
                best_index: 0,
                total_evaluations: 2,
            }),
        };
        let mut bad_pose = RaggedTaskWork::default();
        bad_pose.record_row(success.clone(), &[0], |_, _| {
            Err(SearchError::EvaluatorMismatch("invalid pose"))
        });
        assert_eq!(bad_pose.error.as_deref(), Some("invalid pose"));
        assert_eq!(bad_pose.evaluations, 2);
        assert!(!bad_pose.unknown_evaluations);
        // One task may have several cap groups in the submitted stage. Even a
        // good row after its bad row still contributes observed work.
        work[0].record_row(
            LigandOutcome {
                task_id: 0,
                num_atoms: 1,
                observed_evaluations: 3,
                evaluations_complete: false,
                result: Err("invalid device counter".into()),
            },
            &[0],
            |_, _| panic!("failed result decoded"),
        );
        work[0].record_row(success.clone(), &[1], |_, _| Ok(()));
        let mut written = vec![];
        work[1].record_row(success, &[2], |position, pose| {
            written.push((position, pose.evaluations));
            Ok(())
        });
        let failure = work[0].failure(work[0].error.as_ref().unwrap(), 0.0);
        assert_eq!(failure.total_evaluations, 5);
        assert!(!failure.evaluations_complete);
        assert!(failure.message.contains("invalid device counter"));
        assert_eq!(written, vec![(2, 2)]);
        assert_eq!(work[1].evaluations, 2);
        assert!(!work[1].unknown_evaluations);
        assert_eq!(
            active_pose_groups(&work, &[(0, 0), (0, 1), (1, 0)], &[4, 3, 3]),
            BTreeMap::from([((1, 3), vec![2])])
        );
    }
}
