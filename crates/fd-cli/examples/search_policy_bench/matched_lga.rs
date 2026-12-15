use super::*;
use fd_cli::{cpu_runtime::CpuGridEvaluator, cuda_runtime::solve_cuda_batch};
use fd_cuda::population::{run_resident_lga, ResidentLgaCandidate, ResidentLgaOptions};
use fd_cuda::{GpuLocalOptWorkspace, GridKernelMapping};
use fd_optim::lga::run_lga_search_counted;
use fd_optim::mc_search::{CountedBatchSearchError, CountedMcSearchResult};

const CAP: usize = 32768;
const WARMUP_CAP: usize = 2048;
const RATE: f64 = 0.25;

#[derive(Clone, Copy)]
enum RunArm {
    Cpu,
    HostCuda,
    NativeCuda,
}

const ARMS: [RunArm; 3] = [RunArm::Cpu, RunArm::HostCuda, RunArm::NativeCuda];

impl RunArm {
    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu_lga",
            Self::HostCuda => "host_cuda_lga",
            Self::NativeCuda => "native_cuda_lga",
        }
    }

    fn value_backend(self) -> &'static str {
        match self {
            Self::Cpu => "cpu_fp64_prepared_grid_joint_arithmetic",
            Self::HostCuda => "cuda_fp32_opt00_one_evaluation_joint_arithmetic",
            Self::NativeCuda => "cuda_fp32_resident_value_only",
        }
    }
}

#[derive(Default)]
struct Timing {
    local_ms: f64,
    value_ms: f64,
    htod_ms: f64,
    kernel_ms: f64,
    dtoh_ms: f64,
    launches: usize,
}

impl Timing {
    fn dispatch(&mut self, elapsed: f64, value: bool) {
        self.launches += 1;
        if value {
            self.value_ms += elapsed;
        } else {
            self.local_ms += elapsed;
        }
    }

    fn gpu(&mut self, timing: &PairBatchTiming) {
        self.htod_ms += timing.htod_ms;
        self.kernel_ms += timing.kernel_ms;
        self.dtoh_ms += timing.dtoh_ms;
    }

    fn write(&self, row: &mut Json) {
        row.float("controller_local_stage_wall_ms", self.local_ms);
        row.float("controller_value_stage_wall_ms", self.value_ms);
        row.float("cuda_htod_ms", self.htod_ms);
        row.float("cuda_kernel_ms", self.kernel_ms);
        row.float("cuda_dtoh_ms", self.dtoh_ms);
        row.number("cuda_launch_batches", self.launches);
    }
}

struct TimedCpu<'a> {
    inner: CpuGridEvaluator<'a>,
    timing: RefCell<Timing>,
}

impl PoseSearchEvaluator for TimedCpu<'_> {
    fn active_torsions(&self) -> usize {
        self.inner.active_torsions()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.inner.heavy_atom_indices()
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        let start = Instant::now();
        let value = self.inner.evaluate_pose(pose);
        self.timing.borrow_mut().value_ms += elapsed_ms(start);
        value
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        caps: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        let start = Instant::now();
        let result = self.inner.optimize_batch_counted(starts, config, caps);
        self.timing.borrow_mut().local_ms += elapsed_ms(start);
        result
    }
}

struct HostCuda<'a> {
    fixture: &'a Fixture,
    grid: &'a GpuReceptorGrid,
    workspace: RefCell<GpuLocalOptWorkspace>,
    config: LocalOptConfig,
    timing: RefCell<Timing>,
    joint: Cell<usize>,
    value: Cell<usize>,
    unknown_value: Cell<usize>,
    fatal: RefCell<Option<String>>,
    cancel: AtomicBool,
}

impl HostCuda<'_> {
    fn stop(&self, message: String) {
        self.fatal.borrow_mut().get_or_insert(message);
        self.cancel.store(true, Ordering::Relaxed);
    }

    fn batch(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        cap: usize,
        value_only: bool,
    ) -> Result<fd_cuda::LocalOptBatchResult, String> {
        let start = Instant::now();
        let result = solve_cuda_batch(
            &mut self.workspace.borrow_mut(),
            self.grid,
            &self.fixture.system,
            GridKernelMapping::ThreadPerPose,
            starts,
            config,
            cap,
        )
        .and_then(|batch| {
            if batch.results.len() == starts.len() {
                Ok(batch)
            } else {
                Err(format!(
                    "CUDA returned {} outcomes for {} starts",
                    batch.results.len(),
                    starts.len()
                ))
            }
        });
        let mut timing = self.timing.borrow_mut();
        timing.dispatch(elapsed_ms(start), value_only);
        if let Ok(batch) = &result {
            timing.gpu(&batch.timing);
        }
        result
    }
}

impl PoseSearchEvaluator for HostCuda<'_> {
    fn active_torsions(&self) -> usize {
        self.fixture.ligand.active_torsion_count
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        &self.fixture.heavy
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.evaluate_pose_counted(pose).0
    }

    fn evaluate_pose_counted(&self, pose: &Pose) -> (Result<PoseEvaluation, EvalError>, bool) {
        let denied = || {
            Err(EvalError::InvalidInput(
                "CUDA value call did not return a score",
            ))
        };
        if self.cancel.load(Ordering::Relaxed)
            || cuda_opt_start(pose, &self.fixture.system).is_err()
        {
            return (denied(), false);
        }
        let mut config = self.config.clone();
        config.max_iterations = 1;
        config.max_evaluations = 1;
        let batch = self.batch(std::slice::from_ref(pose), &config, 1, true);
        let outcome = match batch {
            Ok(mut batch) => batch.results.remove(0),
            Err(error) => {
                self.unknown_value.set(1);
                self.stop(error);
                return (denied(), false);
            }
        };
        let count = outcome.evaluations as usize;
        self.value.set(self.value.get() + count);
        if count > 1 || (count == 0 && outcome.termination != LocalOptTermination::NumericalFailure)
        {
            self.stop(format!("CUDA value slot reported {count} evaluations"));
            return (denied(), count != 0);
        }
        if outcome.termination == LocalOptTermination::NumericalFailure {
            return (
                Err(EvalError::NonFinite("CUDA value evaluation failed")),
                count == 1,
            );
        }
        let result = cuda_opt_outcome(outcome, &self.fixture.system)
            .map(|result| PoseEvaluation {
                energy: result.energy,
                atom_coords: result.atom_coords,
                param_gradient: Vec::new(),
            })
            .map_err(|_| EvalError::InvalidInput("CUDA value geometry could not be reconstructed"));
        (result, true)
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        caps: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        if starts.len() != caps.len() || caps.contains(&0) {
            return Err(SearchError::InvalidConfig(
                "invalid CUDA local batch allowance",
            ));
        }
        let mut result = Vec::with_capacity(starts.len());
        while result.len() < caps.len() {
            let first = result.len();
            let cap = caps[first];
            let n = caps[first..]
                .iter()
                .take(STARTS)
                .take_while(|&&next| next == cap)
                .count();
            if self.cancel.load(Ordering::Relaxed) {
                result.extend((0..n).map(|_| {
                    CountedLocalOptResult::complete(
                        Err(EvalError::InvalidInput("previous CUDA dispatch failed").into()),
                        LocalOptWork::default(),
                    )
                }));
                continue;
            }
            match self.batch(&starts[first..first + n], config, cap, false) {
                Ok(batch) => {
                    for outcome in batch.results {
                        let count = outcome.evaluations as usize;
                        self.joint.set(self.joint.get() + count);
                        let value = if count > cap {
                            self.stop(format!(
                                "CUDA local slot reported {count} for allowance {cap}"
                            ));
                            Err(SearchError::EvaluatorMismatch(
                                "CUDA local allowance exceeded",
                            ))
                        } else if outcome.termination == LocalOptTermination::NumericalFailure {
                            Err(EvalError::NonFinite("CUDA optimizer numerical failure").into())
                        } else {
                            cuda_opt_outcome(outcome, &self.fixture.system)
                        };
                        result.push(CountedLocalOptResult::complete(
                            value,
                            LocalOptWork::joint(count),
                        ));
                    }
                }
                Err(error) => {
                    self.stop(error);
                    result.extend((0..n).map(|_| {
                        CountedLocalOptResult::indeterminate(
                            EvalError::InvalidInput("CUDA local work could not be read back")
                                .into(),
                            LocalOptWork::default(),
                        )
                    }));
                }
            }
        }
        Ok(result)
    }
}

fn record_controller(
    result: Result<CountedMcSearchResult, CountedBatchSearchError>,
    work: &mut ResidentCsaWork,
    row: &mut Json,
) -> Result<Vec<CandidatePose>, String> {
    let mut copy = |known: LocalOptWork| {
        work.joint_evaluations = known.joint_evaluations as u64;
        work.energy_only_evaluations = known.energy_only_evaluations as u64;
        work.other_evaluations = known.other_evaluations as u64;
    };
    match result {
        Ok(done) => {
            copy(done.work);
            let result = done.result;
            let acct = result.accounting;
            row.string("stop_reason", &format!("{:?}", result.stop_reason));
            row.number("initial_attempts", acct.init_attempts);
            row.number("initial_slots_initialized", acct.chains_initialized);
            row.number("proposals_attempted", acct.proposals_attempted);
            row.number("proposals_accepted", acct.proposals_accepted_mc);
            row.number("proposals_infeasible", acct.proposals_infeasible);
            row.number("total_local_iterations", acct.total_local_iterations);
            row.raw(
                "best_search",
                result
                    .best_search_pose
                    .as_ref()
                    .map_or_else(|| "null".into(), native_member_json),
            );
            Ok(result.candidates)
        }
        Err(failure) => {
            copy(failure.task_work.first().copied().unwrap_or_default());
            work.unresolved = failure
                .task_unresolved_evaluations
                .first()
                .copied()
                .unwrap_or_default() as u64;
            work.indeterminate = failure
                .task_indeterminate_evaluations
                .first()
                .copied()
                .unwrap_or(true);
            Err(failure.error.to_string())
        }
    }
}

fn lga_candidate(f: &Fixture, candidate: ResidentLgaCandidate) -> AnyResult<CandidatePose> {
    let mut summary = candidate.summary;
    if candidate.value_only {
        summary.status = 5;
        summary.evaluations = 0;
    }
    native_candidate(
        f,
        ResidentCsaCandidate {
            pose: candidate.pose,
            summary,
            chain_id: candidate.chain_id,
            proposal_index: candidate.proposal_index,
            candidate_id: candidate.candidate_id,
            box_violation: candidate.box_violation,
        },
        candidate.feasible,
    )
}

struct Pair<'a> {
    complex: &'a str,
    seed: u64,
    repeat: usize,
    cap: usize,
    digest: Option<&'a str>,
    packed_digest: Option<&'a str>,
    phase: &'static str,
    order: usize,
}

#[allow(clippy::too_many_arguments)]
fn arm_run(
    out: &mut dyn Write,
    arm: RunArm,
    pair: &Pair<'_>,
    fixture: &Result<Fixture, String>,
    cuda: &Result<NativeFixture, String>,
    poses: &[Pose],
    packed: &[LocalOptPoseF32],
    local_evals: usize,
) -> AnyResult<bool> {
    let mut row = Json::new();
    let pair_id = format!(
        "{}-{}-{}-{}",
        pair.complex, pair.seed, pair.repeat, pair.phase
    );
    row.string("record", "run");
    row.string("run_id", &format!("{pair_id}-{}", arm.name()));
    row.string("pair_id", &pair_id);
    row.string("phase", pair.phase);
    row.string("complex", pair.complex);
    row.string("arm", arm.name());
    row.string("strategy", arm.name());
    row.string("scoring_profile", "vina");
    row.string(
        "cuda_local_optimizer_mapping",
        if matches!(arm, RunArm::Cpu) {
            "not_applicable"
        } else {
            "thread-per-pose"
        },
    );
    row.string("value_backend", arm.value_backend());
    row.string("success_metric", RmsdMetric::DirectAtomOrder.metric_name());
    row.number("seed", pair.seed);
    row.number("repeat", pair.repeat);
    row.number("execution_order", pair.order);
    row.number("evaluation_cap", pair.cap);
    row.float("local_search_rate", RATE);
    row.number("initial_starts_submitted", poses.len());
    if let Some(digest) = pair.digest {
        row.string("cohort_sha256", digest);
    }
    if let Some(digest) = pair.packed_digest {
        row.string("packed_initial_cohort_sha256", digest);
    }
    let mut work = ResidentCsaWork {
        remaining: pair.cap as u64,
        ..Default::default()
    };
    let trial = Instant::now();
    let result = (|| -> AnyResult<Vec<CandidatePose>> {
        let f = fixture.as_ref().map_err(String::as_str)?;
        row.raw("input_sha256", f.input_hashes.clone());
        if poses.len() != STARTS {
            return Err("could not construct exact 16-pose cohort".into());
        }
        let mut cfg = config(f, poses, pair.seed, pair.cap, local_evals);
        cfg.rmsd_metric = RmsdMetric::DirectAtomOrder;
        cfg.num_modes = cfg.archive_capacity;
        let policy = LgaConfig {
            population_size: STARTS,
            generations: pair.cap,
            local_search_rate: RATE,
            ..Default::default()
        };
        match arm {
            RunArm::Cpu => {
                let FixtureGrid::Cpu(grid) = &f.grid else {
                    return Err("CPU benchmark needs a CPU fixture".into());
                };
                let evaluator = TimedCpu {
                    inner: CpuGridEvaluator::new(&f.system, grid, &f.heavy, 1),
                    timing: RefCell::default(),
                };
                let started = Instant::now();
                let result = run_lga_search_counted(&evaluator, &cfg, &policy, None);
                row.float("controller_search_ms", elapsed_ms(started));
                evaluator.timing.borrow().write(&mut row);
                let observed = evaluator.inner.evaluations() as u64;
                row.number("independent_observed_evaluations", observed);
                let result = record_controller(result, &mut work, &mut row);
                if observed != known_total(work) {
                    return Err("CPU observed count disagrees with controller receipt".into());
                }
                Ok(result?)
            }
            RunArm::HostCuda => {
                let cuda = cuda.as_ref().map_err(String::as_str)?;
                if packed.len() != STARTS {
                    return Err("could not pack exact CUDA cohort".into());
                }
                let setup = Instant::now();
                let workspace = GpuLocalOptWorkspace::new(
                    &cuda.grid,
                    &cuda.ligand,
                    cuda.grid.profile().default_weights(),
                    STARTS,
                )?;
                row.float("cuda_workspace_setup_ms", elapsed_ms(setup));
                let moving_atoms = cuda
                    .ligand
                    .joints
                    .iter()
                    .map(|j| j.moving_atoms.len())
                    .sum();
                if let Some(bytes) = GpuLocalOptWorkspace::estimate_workspace_device_bytes(
                    STARTS,
                    cuda.ligand.atoms.len(),
                    cuda.ligand.joints.len(),
                    moving_atoms,
                    cuda.ligand.intra_pairs.len(),
                ) {
                    row.number("host_cuda_solver_device_bytes", bytes);
                }
                let evaluator = HostCuda {
                    fixture: f,
                    grid: &cuda.grid,
                    workspace: RefCell::new(workspace),
                    config: cfg.local_opt.clone(),
                    timing: RefCell::default(),
                    joint: Cell::new(0),
                    value: Cell::new(0),
                    unknown_value: Cell::new(0),
                    fatal: RefCell::default(),
                    cancel: AtomicBool::new(false),
                };
                let started = Instant::now();
                let result =
                    run_lga_search_counted(&evaluator, &cfg, &policy, Some(&evaluator.cancel));
                row.float("controller_search_ms", elapsed_ms(started));
                evaluator.timing.borrow().write(&mut row);
                let result = record_controller(result, &mut work, &mut row);
                let joint = evaluator.joint.get() as u64;
                let value = evaluator.value.get() as u64;
                row.number("independent_joint_evaluations", joint);
                row.number("independent_energy_only_evaluations", value);
                if evaluator.unknown_value.get() != 0 {
                    work.unresolved += evaluator.unknown_value.get() as u64;
                    work.indeterminate = true;
                }
                if let Some(error) = evaluator.fatal.into_inner() {
                    // Completed CUDA slot summaries are independently counted even
                    // when a malformed receipt or failed stage closes the controller.
                    work.joint_evaluations = joint;
                    work.energy_only_evaluations = value;
                    return Err(error.into());
                }
                if joint != work.joint_evaluations || value != work.energy_only_evaluations {
                    return Err("CUDA observed work disagrees with controller receipt".into());
                }
                Ok(result?)
            }
            RunArm::NativeCuda => {
                let cuda = cuda.as_ref().map_err(String::as_str)?;
                if packed.len() != STARTS {
                    return Err("could not pack exact CUDA cohort".into());
                }
                let xyz = |p: Vec3| [p.x, p.y, p.z];
                let options = ResidentLgaOptions {
                    task_id: pair.seed,
                    attempt_id: pair.repeat as u64,
                    seed: pair.seed,
                    ligand_identity_hash: f.identity,
                    local_opt: cuda_opt_options(&cfg.local_opt, local_evals)?,
                    total_evaluations: pair.cap as u64,
                    max_device_bytes: u64::MAX,
                    chunk_rounds: NATIVE_CSA_CHUNK_ROUNDS,
                    search_min: xyz(f.bounds.min_corner()),
                    search_max: xyz(f.bounds.max_corner()),
                    feasibility_tolerance: BOX_TOLERANCE,
                    population_size: policy.population_size,
                    generations: policy.generations,
                    tournament_size: policy.tournament_size,
                    crossover_rate: policy.crossover_rate,
                    mutation_rate: policy.mutation_rate,
                    local_search_rate: policy.local_search_rate,
                    elite_count: policy.elite_count,
                    translation_sigma_angstrom: policy.translation_sigma_angstrom,
                    rotation_sigma_rad: policy.rotation_sigma_rad,
                    torsion_sigma_rad: policy.torsion_sigma_rad,
                    archive_capacity: cfg.archive_capacity,
                    rmsd_cutoff: cfg.archive_rmsd_cutoff,
                    energy_window: cfg.energy_window,
                };
                let started = Instant::now();
                let result = run_resident_lga(
                    &cuda.grid,
                    &cuda.ligand,
                    cuda.grid.profile().default_weights(),
                    packed,
                    &cuda.heavy,
                    &options,
                    None,
                );
                row.float("native_search_ms", elapsed_ms(started));
                let result = match result {
                    Ok(result) => result,
                    Err(failure) => {
                        work = failure.work;
                        if let Some(status) = failure.stage_status {
                            row.number("native_stage_status", status);
                        }
                        return Err(failure.into());
                    }
                };
                work = result.work;
                row.number("initial_attempts", result.accounting.init_attempts);
                row.number(
                    "initial_slots_initialized",
                    result.accounting.chains_initialized,
                );
                row.number("proposals_attempted", result.accounting.proposals_attempted);
                row.number("proposals_accepted", result.accounting.proposals_accepted);
                row.number("proposals_infeasible", result.accounting.infeasible);
                row.number("native_local_failures", result.accounting.local_failures);
                row.number("native_generations_completed", result.generations_completed);
                row.number("native_chunks", result.batches_executed);
                row.number("native_device_bytes", result.device_bytes);
                row.float("cuda_htod_ms", result.timing.htod_ms);
                row.float("cuda_kernel_ms", result.timing.kernel_ms);
                row.float("cuda_dtoh_ms", result.timing.dtoh_ms);
                row.string("stop_reason", &format!("{:?}", result.stop));
                let output = Instant::now();
                let archive = result
                    .archive
                    .into_iter()
                    .map(|candidate| lga_candidate(f, candidate))
                    .collect::<AnyResult<Vec<_>>>()?;
                let best = result
                    .best
                    .map(|candidate| lga_candidate(f, candidate))
                    .transpose()?;
                row.raw(
                    "best_search",
                    best.as_ref()
                        .map_or_else(|| "null".into(), native_member_json),
                );
                row.float("native_pose_reconstruction_ms", elapsed_ms(output));
                Ok(archive)
            }
        }
    })();
    let search_ms = elapsed_ms(trial);
    row.float("search_ms", search_ms);
    if !matches!(arm, RunArm::NativeCuda) {
        work.remaining = (pair.cap as u64)
            .saturating_sub(known_total(work))
            .saturating_sub(work.unresolved);
    }
    native_work_json(&mut row, work);
    row.number("measured_total_evaluations", known_total(work));
    let exact = !work.indeterminate
        && work.unresolved == 0
        && work.remaining == 0
        && work.other_evaluations == 0
        && known_total(work) == pair.cap as u64;
    let status = match result {
        Ok(candidates) => {
            let f = fixture.as_ref().map_err(String::as_str)?;
            let select_begin = Instant::now();
            let selected = cluster_top_k(
                &candidates,
                &ClusteringConfig {
                    rmsd_cutoff: CLUSTER_CUTOFF,
                    max_modes: MODES,
                    energy_window: None,
                    metric: RmsdMetric::DirectAtomOrder,
                },
            );
            let final_selection_ms = elapsed_ms(select_begin);
            row.float("final_selection_ms", final_selection_ms);
            row.float("search_plus_selection_ms", search_ms + final_selection_ms);
            let quality_begin = Instant::now();
            let quality = selected
                .map_err(|error| -> Box<dyn Error> { Box::new(error) })
                .and_then(|top| {
                    let value_only =
                        array(top.iter().map(|c| (c.local_evaluations == 0).to_string()));
                    row.raw("candidate_value_only", value_only);
                    quality(f, &top, &RmsdMetric::DirectAtomOrder)
                });
            match quality {
                Ok(top) => {
                    let selected_count = top.candidates.len();
                    row.raw("final_top9", top.summary);
                    row.raw("candidates", array(top.candidates));
                    row.float("quality_ms", elapsed_ms(quality_begin));
                    if !exact {
                        "budget_mismatch"
                    } else if selected_count == 0 {
                        "empty_archive"
                    } else {
                        "ok"
                    }
                }
                Err(error) => {
                    row.string("error", &error.to_string());
                    row.raw("final_top9", "null".into());
                    "quality_error"
                }
            }
        }
        Err(error) => {
            row.string("error", &error.to_string());
            row.raw("final_top9", "null".into());
            row.raw("final_selection_ms", "null".into());
            row.raw("search_plus_selection_ms", "null".into());
            "search_error"
        }
    };
    row.string("status", status);
    writeln!(out, "{}", row.finish())?;
    out.flush()?;
    Ok(status == "ok")
}

fn known_total(work: ResidentCsaWork) -> u64 {
    work.joint_evaluations
        .saturating_add(work.energy_only_evaluations)
        .saturating_add(work.other_evaluations)
}

pub(super) fn run(options: &Options) -> AnyResult<()> {
    let writer: Box<dyn Write> = match &options.output {
        Some(path) => Box::new(File::options().write(true).create_new(true).open(path)?),
        None => Box::new(std::io::stdout()),
    };
    let mut out = BufWriter::new(writer);
    let session_started = Instant::now();
    let session = CudaSession::new(options.cuda_device_ordinal.unwrap_or(0));
    let mut header = Json::new();
    header.string("record", "protocol");
    header.string("schema", "fd-search-policy-matched-lga-v1");
    header.string("source_revision", &options.source_revision);
    header.string(
        "harness_source_sha256",
        &harness_source_digest(HARNESS_SOURCES),
    );
    header.raw("arms", array(ARMS.map(|arm| quote(arm.name()))));
    header.raw(
        "complexes",
        array(options.complexes.iter().map(|name| quote(name))),
    );
    header.raw(
        "seeds",
        array(options.seeds.iter().map(ToString::to_string)),
    );
    header.number("evaluation_cap", CAP);
    header.number("local_evaluations", options.local_evals);
    header.number("local_max_iterations", options.local_evals);
    header.number("repeats", options.repeats);
    header.number("starts", STARTS);
    header.number("warmups_per_target_and_arm", 1);
    header.number("warmup_evaluation_cap", WARMUP_CAP);
    header.float("local_search_rate", RATE);
    header.float("grid_spacing_angstrom", GRID_SPACING);
    header.number("cpu_grid_threads", options.grid_threads);
    header.number("cpu_search_threads", 1);
    header.number("archive_capacity", 64);
    header.number("max_modes", MODES);
    header.float("archive_rmsd_cutoff_angstrom", CLUSTER_CUTOFF);
    header.raw("energy_window", "null".into());
    header.number("native_chunk_rounds", NATIVE_CSA_CHUNK_ROUNDS);
    header.string("success_metric", "direct receptor-frame heavy-atom RMSD, cutoff 2 angstroms; retained-graph RMSD also reported");
    header.string("timing_scope", "Per-arm search_ms includes controller/runner setup, native archive extraction, and returned-pose reconstruction. final_selection_ms measures the same output-only Top-9 clustering on every arm. search_plus_selection_ms combines those boundaries; fixture setup, input packing, warmup, and quality measurements are separate.");
    header.string("logical_work_scope", "Joint plus logical value work is capped at 32768 measured evaluations. CPU and host CUDA value calls use joint arithmetic internally. Host CUDA uses scalar one-evaluation OPT-00 with zero optimizer steps; native CUDA uses derivative-free value scoring.");
    header.string("fixture_scope", "Both GPU arms share one FP32 Vina grid; CPU uses one FP64 prepared Vina grid. Hosts use one controller thread. All arms use the same direct-order archive policy and the same ordered raw starts; GPU starts share one FP32 packing.");
    header.string("cuda_ptx_sha256", &fd_cuda::grid_ptx_sha256());
    header.float("cuda_session_creation_ms", elapsed_ms(session_started));
    match &session {
        Ok(session) => {
            let device = session.device_info();
            header.number("cuda_device_ordinal", device.ordinal);
            header.string("cuda_device_name", &device.name);
            header.number("cuda_driver_version", device.driver_version);
            header.raw(
                "cuda_compute_capability",
                array([device.compute_major, device.compute_minor].map(|part| part.to_string())),
            );
        }
        Err(error) => header.string("cuda_setup_error", &error.to_string()),
    }
    writeln!(out, "{}", header.finish())?;
    out.flush()?;

    let mut attempted = [0usize; 3];
    let mut ok = [0usize; 3];
    for complex in &options.complexes {
        let fixture = Fixture::load(options, complex, None).map_err(|error| error.to_string());
        let cuda_started = Instant::now();
        let cuda = (|| -> AnyResult<NativeFixture> {
            let f = fixture.as_ref().map_err(String::as_str)?;
            let session = session.as_ref().map_err(|error| error.to_string())?;
            let (grid, _, grid_timing) =
                build_cuda_grid(session, &f.system, GRID_SPACING, ScoringProfileId::Vina)
                    .map_err(|(_, error)| error)?;
            let ligand = build_cuda_ligand_desc(&f.ligand, &f.system, ScoringProfileId::Vina)
                .map_err(|(_, error)| error)?;
            let heavy = f
                .heavy
                .iter()
                .copied()
                .map(u32::try_from)
                .collect::<Result<_, _>>()?;
            Ok(NativeFixture {
                grid,
                ligand,
                heavy,
                grid_timing,
            })
        })()
        .map_err(|error| error.to_string());
        let mut record = Json::new();
        record.string("record", "fixture");
        record.string("complex", complex);
        match &fixture {
            Ok(f) => {
                record.raw("input_sha256", f.input_hashes.clone());
                record.float("cpu_grid_build_ms", f.grid_ms);
                record.float("load_graph_and_reference_ms", f.load_ms);
            }
            Err(error) => record.string("fixture_error", error),
        }
        record.float("cuda_fixture_setup_ms", elapsed_ms(cuda_started));
        match &cuda {
            Ok(cuda) => {
                record.float("cuda_grid_htod_ms", cuda.grid_timing.htod_ms);
                record.float("cuda_grid_kernel_ms", cuda.grid_timing.kernel_ms);
                record.float("cuda_grid_dtoh_ms", cuda.grid_timing.dtoh_ms);
            }
            Err(error) => record.string("cuda_setup_error", error),
        }
        writeln!(out, "{}", record.finish())?;
        out.flush()?;

        for (index, &seed) in options.seeds.iter().enumerate() {
            let start = Instant::now();
            let mut digest = None;
            let mut packed_digest = None;
            let mut packed = Vec::new();
            let mut poses = Vec::new();
            let mut cohort = Json::new();
            cohort.string("record", "cohort");
            cohort.string("complex", complex);
            cohort.number("seed", seed);
            if let Ok(f) = &fixture {
                match f.cohort(seed) {
                    Ok(raw) => {
                        let hash = f.cohort_digest(&raw);
                        cohort.string("cohort_sha256", &hash);
                        cohort.raw("raw_starts", array(raw.iter().map(pose_json)));
                        match raw
                            .iter()
                            .map(|p| cuda_opt_start(p, &f.system))
                            .collect::<Result<Vec<_>, _>>()
                        {
                            Ok(upload) => {
                                let hash = packed_cohort_digest(&hash, &upload);
                                cohort.string("packed_initial_cohort_sha256", &hash);
                                packed_digest = Some(hash);
                                packed = upload;
                            }
                            Err(error) => cohort.string("cuda_pack_error", &error.to_string()),
                        }
                        digest = Some(hash);
                        poses = raw;
                    }
                    Err(error) => cohort.string("cohort_error", &error.to_string()),
                }
            }
            cohort.float("cohort_and_pack_ms", elapsed_ms(start));
            writeln!(out, "{}", cohort.finish())?;
            if index == 0 {
                for (order, arm) in ARMS.into_iter().enumerate() {
                    arm_run(
                        &mut out,
                        arm,
                        &Pair {
                            complex,
                            seed,
                            repeat: 0,
                            cap: WARMUP_CAP,
                            digest: digest.as_deref(),
                            packed_digest: packed_digest.as_deref(),
                            phase: "warmup",
                            order,
                        },
                        &fixture,
                        &cuda,
                        &poses,
                        &packed,
                        options.local_evals,
                    )?;
                }
            }

            for repeat in 0..options.repeats {
                for order in 0..ARMS.len() {
                    let slot = (index + repeat + order) % ARMS.len();
                    attempted[slot] += 1;
                    let succeeded = arm_run(
                        &mut out,
                        ARMS[slot],
                        &Pair {
                            complex,
                            seed,
                            repeat,
                            cap: CAP,
                            digest: digest.as_deref(),
                            packed_digest: packed_digest.as_deref(),
                            phase: "measured",
                            order,
                        },
                        &fixture,
                        &cuda,
                        &poses,
                        &packed,
                        options.local_evals,
                    )?;
                    ok[slot] += usize::from(succeeded);
                }
            }
        }
    }
    let mut done = Json::new();
    done.string("record", "completion");
    done.boolean("completed", true);
    done.raw(
        "measured_denominators",
        array(ARMS.into_iter().enumerate().map(|(slot, arm)| {
            let mut row = Json::new();
            row.string("arm", arm.name());
            row.number("attempted", attempted[slot]);
            row.number("ok", ok[slot]);
            row.number("failed", attempted[slot] - ok[slot]);
            row.finish()
        })),
    );
    writeln!(out, "{}", done.finish())?;
    out.flush()?;
    Ok(())
}
