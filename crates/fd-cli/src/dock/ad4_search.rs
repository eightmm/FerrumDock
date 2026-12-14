//! Single-seed AD4 grid docking (CPU FP64 grid or CUDA analytic grid) with
//! host Metropolis MC and `opt00` local search. Final candidates are always
//! replayed on the CPU FP64 AD4 grid evaluator; the published score is that
//! replay, never the FP32 device value.
use super::*;
use fd_chem::ad4::PreparedAd4;
use fd_core::MolecularKinematics;
use fd_cuda::ad4::{self as cuda_ad4, GridOptRequest};
use fd_scoring::ad4::{Ad4AtomType, Ad4Profile};
use fd_scoring::ad4_pose::{Ad4GridPoseEvaluator, Ad4PoseEvaluation, Ad4Scratch};
use fd_scoring::Ad4ReceptorGrid;
use std::fmt::Write as _;

const VALUED: &[&str] = &[
    "--receptor",
    "--ligand",
    "--out-dir",
    "--backend",
    "--scoring",
    "--optimizer",
    "--center",
    "--size",
    "--box-json",
    "--device-ordinal",
    "--exhaustiveness",
    "--mc-steps",
    "--local-evals",
    "--num-modes",
    "--seed",
    "--search-strategy",
    "--spacing",
    "--cpu-threads",
    "--reference-ligand",
];
const SWITCHES: &[&str] = &["--overwrite"];

/// Reject anything outside the supported single-seed grid MC surface before
/// any input is read or any device is touched.
fn reject_unsupported(args: &[String]) -> Result<(), (u8, String)> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if VALUED.contains(&arg.as_str()) {
            iter.next();
        } else if !SWITCHES.contains(&arg.as_str()) && arg.starts_with("--") {
            return Err(usage_err(format!(
                "dock --scoring ad4 supports single-seed grid MC with opt00 only; '{arg}' is not supported"
            )));
        }
    }
    Ok(())
}

fn parse_options(args: &[String]) -> Result<crate::Options, (u8, String)> {
    reject_unsupported(args)?;
    let options = crate::Options::parse(args, VALUED, SWITCHES)
        .map_err(|e| usage_err(format!("dock --scoring ad4: {}", e.message)))?;
    let get = |key: &str| options.values.get(key).map(String::as_str);
    if get("--optimizer").unwrap_or("opt00") != "opt00" {
        return Err(usage_err("dock --scoring ad4 requires --optimizer opt00"));
    }
    if get("--search-strategy").unwrap_or("mc") != "mc" {
        return Err(usage_err(
            "dock --scoring ad4 requires --search-strategy mc (lga and csa are unsupported)",
        ));
    }
    let backend = get("--backend").unwrap_or("cpu");
    if !matches!(backend, "cpu" | "cuda") {
        return Err(usage_err(format!(
            "unsupported --backend '{backend}'; choose cpu, cuda"
        )));
    }
    if backend != "cuda" && options.values.contains_key("--device-ordinal") {
        return Err(usage_err("--device-ordinal applies only to --backend cuda"));
    }
    if backend == "cuda" && options.values.contains_key("--cpu-threads") {
        return Err(usage_err("--cpu-threads applies only to --backend cpu"));
    }
    Ok(options)
}

/// CPU FP64 grid evaluator. `pose.translation` is the world-frame root anchor;
/// the AD4 kinematics expect an offset from `pivot_ref()`.
struct CpuEvaluator<'a> {
    inner: &'a Ad4GridPoseEvaluator,
    heavy: &'a [usize],
    scratch: RefCell<Ad4Scratch>,
}

fn shifted(kinematics: &MolecularKinematics, pose: &Pose) -> Pose {
    Pose {
        translation: pose.translation - kinematics.pivot_ref(),
        orientation: pose.orientation,
        torsions: pose.torsions.clone(),
    }
}

fn energy(ev: &Ad4PoseEvaluation) -> PoseEnergy {
    PoseEnergy {
        intermolecular: ev.inter,
        intramolecular: ev.intra,
        box_penalty: ev.box_penalty,
        constraint_penalty: 0.0,
        search_objective: ev.search_objective(),
    }
}

impl PoseSearchEvaluator for CpuEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.inner.model().kinematics().joints().len()
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy
    }
    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        let mut coords = Vec::new();
        let mut gradient = Vec::new();
        let (energy, _) = self.evaluate_pose_into_counted(pose, &mut coords, &mut gradient);
        Ok(PoseEvaluation {
            energy: energy?,
            atom_coords: coords,
            param_gradient: gradient,
        })
    }
    fn evaluate_pose_into_counted(
        &self,
        pose: &Pose,
        atom_coords: &mut Vec<Vec3>,
        param_gradient: &mut Vec<f64>,
    ) -> (Result<PoseEnergy, EvalError>, bool) {
        let local = shifted(self.inner.model().kinematics(), pose);
        let mut scratch = self.scratch.borrow_mut();
        let result = self.inner.evaluate(&local, &mut scratch).map(|ev| {
            atom_coords.clear();
            atom_coords.extend_from_slice(scratch.coordinates());
            param_gradient.clear();
            param_gradient.extend_from_slice(scratch.objective_gradient());
            energy(&ev)
        });
        (result, true)
    }
}

/// CUDA analytic-grid evaluator. Local search runs on the device; MC proposals,
/// acceptance and archives remain on the host with the CPU RNG streams.
struct CudaEvaluator<'a> {
    session: &'a CudaSession,
    grid: &'a cuda_ad4::Grid,
    prepared: &'a PreparedAd4,
    kinematics: &'a MolecularKinematics,
    search_box: &'a SearchBox,
    heavy: &'a [usize],
    failure: RefCell<Option<CudaError>>,
    /// Starts the device reported as undefined (e.g. outside the lattice); the
    /// CPU grid reports the same condition as `OutOfDomain`.
    undefined_solves: Cell<u64>,
}

fn is_undefined_pose(error: &CudaError) -> bool {
    matches!(
        error,
        CudaError::InvalidInput(
            "undefined or nonfinite AD4 grid optimization"
                | "outside lattice, singular, or nonfinite AD4 grid pose"
        )
    )
}

fn termination(value: LocalOptTermination) -> LocalTermination {
    match value {
        LocalOptTermination::GradientConverged => LocalTermination::GradientConverged,
        LocalOptTermination::MaximumIterations => LocalTermination::MaximumIterations,
        LocalOptTermination::MaximumEvaluations => LocalTermination::MaximumEvaluations,
        LocalOptTermination::BestStateNotConverged => LocalTermination::BestStateNotConverged,
        LocalOptTermination::LineSearchFailed | LocalOptTermination::NumericalFailure => {
            LocalTermination::LineSearchFailed
        }
    }
}

impl CudaEvaluator<'_> {
    fn request<'r>(&'r self, pose: &'r Pose, options: LocalOptOptions) -> GridOptRequest<'r> {
        GridOptRequest {
            grid: self.grid,
            ligand: &self.prepared.ligand_sites,
            pairs: &self.prepared.intra_pairs,
            kinematics: self.kinematics,
            pose,
            search_box: self.search_box,
            torsion_count: self.prepared.torsion_count,
            options,
        }
    }

    /// Solve one start and replay its emitted pose energy-only on the device.
    fn solve(
        &self,
        start: &Pose,
        config: &LocalOptConfig,
        budget: usize,
    ) -> Result<CountedLocalOptResult, CudaError> {
        let options = cuda_opt_options(config, budget)
            .map_err(|_| CudaError::InvalidInput("invalid AD4 local optimizer options"))?;
        let local = shifted(self.kinematics, start);
        let undefined = |work| {
            self.undefined_solves.set(self.undefined_solves.get() + 1);
            Ok(CountedLocalOptResult::complete(
                Err(SearchError::Evaluation(EvalError::OutOfDomain(
                    "AD4 grid pose is undefined or outside the lattice",
                ))),
                work,
            ))
        };
        let solved =
            match cuda_ad4::minimize_grid_opt00(self.session, &self.request(&local, options)) {
                Ok(solved) => solved,
                // The device receipt carries no counts; the failed base
                // evaluation is the only work known to have been spent.
                Err(error) if is_undefined_pose(&error) => {
                    return undefined(LocalOptWork::joint(1));
                }
                Err(error) => return Err(error),
            };
        let spent = LocalOptWork::joint(solved.summary.evaluations as usize);
        let replay = match cuda_ad4::evaluate_grid_pose(
            self.session,
            &self.request(&solved.pose, options),
            false,
        ) {
            Ok(replay) => replay,
            Err(error) if is_undefined_pose(&error) => {
                return undefined(LocalOptWork {
                    energy_only_evaluations: 1,
                    ..spent
                });
            }
            Err(error) => return Err(error),
        };
        let work = LocalOptWork {
            joint_evaluations: solved.summary.evaluations as usize,
            energy_only_evaluations: 1,
            other_evaluations: 0,
        };
        let outcome = || {
            let mut atom_coords = vec![Vec3::ZERO; self.kinematics.reference_coords().len()];
            self.kinematics.apply_pose(&solved.pose, &mut atom_coords)?;
            let mut pose = solved.pose.clone();
            pose.translation = pose.translation + self.kinematics.pivot_ref();
            Ok(LocalOptOutcome {
                pose,
                atom_coords,
                termination: termination(solved.termination),
                energy: PoseEnergy {
                    intermolecular: replay.inter,
                    intramolecular: replay.intra,
                    box_penalty: replay.box_penalty,
                    constraint_penalty: 0.0,
                    search_objective: replay.inter + replay.intra + replay.box_penalty,
                },
                iterations: solved.summary.iterations as usize,
                evaluations: solved.summary.evaluations as usize,
                gradient_norm: f64::from(solved.summary.gradient_norm),
            })
        };
        Ok(CountedLocalOptResult::complete(outcome(), work))
    }
}

impl PoseSearchEvaluator for CudaEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.kinematics.joints().len()
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy
    }
    fn evaluate_pose(&self, _: &Pose) -> Result<PoseEvaluation, EvalError> {
        Err(EvalError::InvalidInput(
            "AD4 CUDA host MC requires its native local optimizer",
        ))
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        budgets: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        if starts.len() != budgets.len() {
            return Err(SearchError::InvalidConfig(
                "AD4 start and budget counts differ",
            ));
        }
        let mut receipts = Vec::with_capacity(starts.len());
        for (start, &budget) in starts.iter().zip(budgets) {
            let solve_budget =
                budget
                    .checked_sub(1)
                    .filter(|&n| n > 0)
                    .ok_or(SearchError::InvalidConfig(
                        "AD4 requires room for a solve and replay",
                    ))?;
            match self.solve(start, config, solve_budget) {
                Ok(receipt) => receipts.push(receipt),
                Err(error) => {
                    self.failure.replace(Some(error));
                    let error =
                        SearchError::EvaluatorMismatch("native CUDA AD4 local optimization failed");
                    receipts.push(CountedLocalOptResult::indeterminate(
                        error.clone(),
                        LocalOptWork::default(),
                    ));
                    receipts.resize_with(starts.len(), || {
                        CountedLocalOptResult::complete(Err(error.clone()), LocalOptWork::default())
                    });
                    return Ok(receipts);
                }
            }
        }
        Ok(receipts)
    }
}

struct Replayed {
    candidate_id: u64,
    chain_id: usize,
    proposal_index: usize,
    backend_objective: f64,
    eval: Ad4PoseEvaluation,
    coords: Vec<Vec3>,
    reference_rmsd: Option<f64>,
}

fn vector(v: Vec3) -> String {
    format!("[{},{},{}]", v.x, v.y, v.z)
}

pub(super) fn run(args: &[String]) -> Result<(), (u8, String)> {
    let total = Instant::now();
    let options = parse_options(args)?;
    let values = &options.values;
    let get = |key: &str| values.get(key).map(String::as_str);
    let cuda = get("--backend") == Some("cuda");
    let backend = if cuda {
        BackendKind::Cuda
    } else {
        BackendKind::Cpu
    };
    resolve_search_capability(
        fd_cli::capability::Operation::Dock,
        backend,
        fd_cli::capability::Profile::Ad4,
        RefineDirectMode::None,
    )?;
    if get("--scoring") != Some("ad4") {
        return Err(usage_err("ad4 docking requires --scoring ad4"));
    }
    let required = |key| get(key).ok_or_else(|| usage_err(format!("ad4 docking requires {key}")));
    let receptor_path = required("--receptor")?;
    let ligand_path = required("--ligand")?;
    let out_dir = Path::new(required("--out-dir")?);
    let bounds = match (get("--box-json"), get("--center"), get("--size")) {
        (Some(path), None, None) => load_box_json(path)?,
        (None, Some(c), Some(s)) => {
            SearchBox::new(parse_triple(c, "--center")?, parse_triple(s, "--size")?)
                .map_err(|e| usage_err(e.to_string()))?
        }
        _ => return Err(usage_err("specify --box-json or both --center and --size")),
    };
    let chains = parse_pos_usize(
        values.get("--exhaustiveness"),
        "--exhaustiveness",
        DEFAULT_EXHAUSTIVENESS,
    )?;
    let modes = parse_pos_usize(values.get("--num-modes"), "--num-modes", DEFAULT_NUM_MODES)?;
    let steps = BudgetValue::parse_cli(values.get("--mc-steps"), "--mc-steps", BudgetValue::Auto)?;
    let local = BudgetValue::parse_cli(
        values.get("--local-evals"),
        "--local-evals",
        BudgetValue::Auto,
    )?;
    let seed = get("--seed")
        .unwrap_or("0")
        .parse::<u64>()
        .map_err(|_| usage_err("invalid --seed"))?;
    let spacing = match get("--spacing") {
        Some(raw) => raw
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| usage_err("--spacing requires a positive finite number"))?,
        None => DEFAULT_SPACING,
    };
    let ordinal = get("--device-ordinal")
        .unwrap_or("0")
        .parse::<i32>()
        .ok()
        .filter(|n| *n >= 0)
        .ok_or_else(|| usage_err("invalid --device-ordinal"))?;
    let threads = match values.get("--cpu-threads") {
        Some(raw) => parse_bounded_threads(raw, "--cpu-threads")?,
        None => default_cpu_thread_budget().threads,
    };
    let overwrite = options.switches.contains("--overwrite");
    check_output_dir_writable(out_dir, &RUN_ARTIFACTS, overwrite)
        .map_err(|e| usage_err(e.to_string()))?;

    // Fail closed before reading inputs or allocating a grid.
    let session = if cuda {
        Some(CudaSession::new(ordinal).map_err(|e| {
            exec_err(format!(
                "CUDA backend initialization failed on device {ordinal}: {e} (CPU fallback is disabled)"
            ))
        })?)
    } else {
        None
    };

    let load = |p: &str| {
        fd_chem::load_prepared_molecule(Path::new(p)).map_err(|e| usage_err(e.to_string()))
    };
    let prepare_started = Instant::now();
    let receptor = load(receptor_path)?;
    let ligand = load(ligand_path)?;
    // Enforces the native Gasteiger charge domain and AD4 typing.
    let prepared = PreparedAd4::new(&receptor, &ligand).map_err(|e| usage_err(e.to_string()))?;
    let reference = match get("--reference-ligand") {
        Some(path) => {
            let reference = load(path)?;
            if reference.atoms.len() != ligand.atoms.len() {
                return Err(usage_err(
                    "--reference-ligand must have the same atom count and order as --ligand",
                ));
            }
            Some(
                reference
                    .atoms
                    .iter()
                    .map(|a| a.raw.position_angstrom)
                    .collect::<Vec<_>>(),
            )
        }
        None => None,
    };
    let kinematics = ligand
        .to_kinematics()
        .map_err(|e| usage_err(e.to_string()))?;
    let torsions = kinematics.joints().len();
    if opt00_dof_exceeds_limit(OptimizerVariant::Opt00Bfgs, torsions) {
        return Err(usage_err("ligand exceeds opt00 DOF limit"));
    }
    let heavy = heavy_atom_indices(&ligand);
    let local = local.resolve_local_evals(torsions);
    let steps = steps.resolve_mc_steps(heavy.len(), torsions);
    // The device path settles each solve and its replay against one reservation.
    let reservation = if cuda {
        let reservation = local
            .checked_add(1)
            .ok_or_else(|| usage_err("AD4 replay reservation overflows"))?;
        checked_effort_for_backend(BackendKind::Cuda, chains, steps, local)?;
        checked_effort(chains, steps, reservation)?;
        reservation
    } else {
        checked_effort(chains, steps, local)?;
        local
    };
    let hash = u64::from_str_radix(&ligand.provenance.input_sha256[..16], 16)
        .map_err(|e| usage_err(e.to_string()))?;
    let mut config = base_search_config(
        SearchBoxBounds::new(bounds.center, bounds.size).map_err(|e| usage_err(e.to_string()))?,
        seed,
        hash,
        chains,
        steps,
        modes,
    );
    configure_local_opt(&mut config, OptimizerVariant::Opt00Bfgs, local);
    config.local_opt.max_evaluations = reservation;
    let prepare_ms = prepare_started.elapsed().as_secs_f64() * 1000.0;

    let mut types: Vec<Ad4AtomType> = Vec::new();
    for site in &prepared.ligand_sites {
        if !types.contains(&site.atom_type) {
            types.push(site.atom_type);
        }
    }
    let profile = Ad4Profile::default();
    let cpu_grid = |label: &str| {
        Ad4ReceptorGrid::new_parallel(
            &prepared.receptor_sites,
            &bounds,
            spacing,
            &profile,
            &types,
            threads,
        )
        .map_err(|e| exec_err(format!("{label} AD4 grid build failed: {e}")))
    };
    let cpu_evaluator = |grid| {
        prepared
            .grid_evaluator(&ligand, grid, bounds)
            .map_err(|e| usage_err(e.to_string()))
    };

    let grid_started = Instant::now();
    let (search_evaluator, device_grid) = match &session {
        None => (Some(cpu_evaluator(cpu_grid("CPU")?)?), None),
        Some(session) => {
            let grid = cuda_ad4::build_analytic_grid(
                session,
                &prepared.receptor_sites,
                &types,
                &bounds,
                spacing,
                &profile,
            )
            .map_err(|e| exec_err(format!("CUDA AD4 grid build failed: {e}")))?;
            (None, Some(grid))
        }
    };
    let grid_ms = grid_started.elapsed().as_secs_f64() * 1000.0;

    let search_started = Instant::now();
    let mut cuda_failure = None;
    let mut undefined_solves = 0_u64;
    let search = match (&search_evaluator, &session, &device_grid) {
        (Some(inner), _, _) => {
            let evaluator = CpuEvaluator {
                inner,
                heavy: &heavy,
                scratch: RefCell::new(Ad4Scratch::new()),
            };
            run_mc_search_batch_counted(&evaluator, &[config], None).map_err(|e| {
                exec_err(format!(
                    "{}; known work {:?}; unresolved reservations {:?}",
                    e.error, e.task_work, e.task_unresolved_evaluations
                ))
            })
        }
        (None, Some(session), Some(grid)) => {
            let evaluator = CudaEvaluator {
                session,
                grid,
                prepared: &prepared,
                kinematics: &kinematics,
                search_box: &bounds,
                heavy: &heavy,
                failure: RefCell::new(None),
                undefined_solves: Cell::new(0),
            };
            let result = run_mc_search_batch_counted(&evaluator, &[config], None);
            cuda_failure = evaluator.failure.take();
            undefined_solves = evaluator.undefined_solves.get();
            result.map_err(|e| {
                exec_err(format!(
                    "{}; CUDA error {:?}; known work {:?}; unresolved reservations {:?}",
                    e.error, cuda_failure, e.task_work, e.task_unresolved_evaluations
                ))
            })
        }
        _ => Err(exec_err("AD4 search backend is not initialized")),
    }?;
    let _ = cuda_failure;
    let search_ms = search_started.elapsed().as_secs_f64() * 1000.0;
    let search = search
        .into_iter()
        .next()
        .ok_or_else(|| exec_err("missing AD4 MC result"))?;
    let accounting = search.result.accounting;

    // CPU FP64 replay is the published score and coordinate source.
    let replay_started = Instant::now();
    let replay_evaluator = match search_evaluator {
        Some(evaluator) => Some(evaluator),
        None if !search.result.candidates.is_empty() => Some(cpu_evaluator(cpu_grid("replay")?)?),
        None => None,
    };
    let mut replayed = Vec::with_capacity(search.result.candidates.len());
    if let Some(evaluator) = &replay_evaluator {
        let mut scratch = Ad4Scratch::new();
        for row in &search.result.candidates {
            let local_pose = shifted(&kinematics, &row.pose);
            let eval = evaluator
                .evaluate(&local_pose, &mut scratch)
                .map_err(|e| exec_err(format!("CPU FP64 replay failed: {e}")))?;
            let coords = scratch.coordinates().to_vec();
            let reference_rmsd = match &reference {
                Some(reference) => Some(
                    direct_rmsd(
                        &heavy.iter().map(|&i| coords[i]).collect::<Vec<_>>(),
                        &heavy.iter().map(|&i| reference[i]).collect::<Vec<_>>(),
                    )
                    .map_err(|e| exec_err(e.to_string()))?,
                ),
                None => None,
            };
            replayed.push(Replayed {
                candidate_id: row.candidate_id,
                chain_id: row.chain_id,
                proposal_index: row.proposal_index,
                backend_objective: row.energy.search_objective,
                eval,
                coords,
                reference_rmsd,
            });
        }
    }
    let replay_ms = replay_started.elapsed().as_secs_f64() * 1000.0;

    if overwrite {
        remove_stale_artifacts(out_dir, &RUN_ARTIFACTS)?;
    }
    let mut scores = String::from(
        "rank\tcandidate_id\tchain_id\tproposal_index\treported_score_kcal_mol\tintermolecular_kcal_mol\tintramolecular_kcal_mol\ttorsional_penalty_kcal_mol\tbox_penalty\tsearch_objective\tbackend_search_objective",
    );
    if reference.is_some() {
        scores.push_str("\treference_rmsd_angstrom");
    }
    scores.push('\n');
    let mut pdbqt = String::new();
    let mut sdf = String::new();
    for (i, row) in replayed.iter().enumerate() {
        let rank = i + 1;
        let ev = &row.eval;
        let reported = ev.inter_plus_torsion();
        write!(
            scores,
            "{rank}\t{}\t{}\t{}\t{reported:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}",
            row.candidate_id,
            row.chain_id,
            row.proposal_index,
            ev.inter,
            ev.intra,
            ev.torsional_penalty,
            ev.box_penalty,
            ev.search_objective(),
            row.backend_objective
        )
        .unwrap();
        if let Some(rmsd) = row.reference_rmsd {
            write!(scores, "\t{rmsd:.6}").unwrap();
        }
        scores.push('\n');
        let tags = crate::writer::DockPoseTags {
            rank,
            candidate_id: row.candidate_id,
            chain_id: row.chain_id,
            proposal_index: row.proposal_index,
            box_penalty: ev.box_penalty,
            search_objective: ev.search_objective(),
        };
        let (model, record) =
            crate::writer::profile_structures(&ligand, &row.coords, "ad4", reported, Some(tags))
                .map_err(exec_err)?;
        pdbqt.push_str(&model);
        sdf.push_str(&record);
    }
    let mut artifacts = Vec::new();
    // The manifest is written last so a partial run never looks complete.
    for (name, kind, data) in [
        ("scores.tsv", "tsv", scores),
        ("poses.pdbqt", "pdbqt", pdbqt),
        ("poses.sdf", "sdf", sdf),
    ] {
        let record =
            write_atomic_artifact(out_dir, name, kind, data.as_bytes()).map_err(exec_err)?;
        artifacts.push(format!(
            r#"{{"name": "{name}", "sha256": "{}", "bytes": {}}}"#,
            record.sha256, record.bytes
        ));
    }
    let cuda_execution = match (&session, &device_grid) {
        (Some(session), Some(grid)) => {
            let device = session.device_info();
            format!(
                r#"{{"execution": "host-mc-device-opt00", "device_ordinal": {ordinal}, "device_name": {}, "driver_version": {}, "compute_capability": [{}, {}], "ptx_source": {}, "ptx_sha256": {}, "grid_source": "native-analytic", "grid_value_count": {}}}"#,
                json_escape(&device.name),
                device.driver_version,
                device.compute_major,
                device.compute_minor,
                json_escape(CUDA_PTX_SOURCE),
                json_escape(&fd_cuda::grid_ptx_sha256()),
                grid.values().len(),
            )
        }
        _ => "null".to_owned(),
    };
    let nodes = replay_evaluator
        .as_ref()
        .map(|e| e.grid().nodes())
        .map_or("null".to_owned(), |n| {
            format!("[{},{},{}]", n[0], n[1], n[2])
        });
    let weights = profile.weights();
    let manifest = format!(
        r#"{{
  "schema_version": "fd-ad4-dock-v1", "status": "completed",
  "scoring": "ad4", "energy_unit": "kcal/mol", "score_direction": "lower_is_better",
  "reported_score": "intermolecular_plus_torsional_penalty", "rank_by": "backend_search_objective",
  "backend": "{backend}", "mode": "grid", "optimizer": "opt00", "search": "single-seed-host-mc",
  "search_precision": "{precision}", "replay_precision": "fp64", "replay": "cpu-ad4-grid",
  "weights": {{"vdw": {wv}, "hbond": {wh}, "electrostatic": {we}, "desolvation": {wd}, "torsion": {wt}}},
  "grid_spacing_angstrom": {spacing}, "cpu_grid_nodes": {nodes},
  "receptor_prepared_digest": {receptor_digest}, "ligand_prepared_digest": {ligand_digest},
  "box_center": {center}, "box_size": {size},
  "seed": {seed}, "chains": {chains}, "mc_steps": {steps}, "local_evals": {local}, "num_modes": {modes},
  "torsdof": {torsdof}, "candidate_count": {candidates},
  "reference_ligand": {reference_used},
  "initialized_chains": {initialized}, "initialization_attempts": {init_attempts},
  "proposals_attempted": {proposals}, "proposals_accepted": {accepted},
  "local_iterations": {iterations}, "joint_evaluations": {joint}, "energy_only_evaluations": {replay_evals},
  "undefined_device_solves": {undefined_solves}, "stop_reason": "{stop:?}",
  "timing_ms": {{"prepare": {prepare_ms}, "grid_build": {grid_ms}, "search": {search_ms}, "replay": {replay_ms}, "total": {total_ms}}},
  "cuda_execution": {cuda_execution},
  "artifacts": [{artifacts}]
}}
"#,
        backend = backend.as_str(),
        precision = if cuda { "fp32" } else { "fp64" },
        wv = weights.vdw,
        wh = weights.hbond,
        we = weights.elec,
        wd = weights.desolv,
        wt = weights.tors,
        receptor_digest = json_escape(prepared.receptor_identity()),
        ligand_digest = json_escape(prepared.ligand_identity()),
        center = vector(bounds.center),
        size = vector(bounds.size),
        torsdof = prepared.torsion_count,
        candidates = replayed.len(),
        reference_used = reference.is_some(),
        initialized = accounting.chains_initialized,
        init_attempts = accounting.init_attempts,
        proposals = accounting.proposals_attempted,
        accepted = accounting.proposals_accepted_mc,
        iterations = accounting.total_local_iterations,
        joint = search.work.joint_evaluations,
        replay_evals = search.work.energy_only_evaluations,
        stop = search.result.stop_reason,
        total_ms = total.elapsed().as_secs_f64() * 1000.0,
        artifacts = artifacts.join(", "),
    );
    write_atomic_artifact(out_dir, "manifest.json", "json", manifest.as_bytes())
        .map_err(exec_err)?;
    if replayed.is_empty() {
        return Err(exec_err(format!(
            "no feasible AD4 candidate: {:?}",
            search.result.stop_reason
        )));
    }
    println!(
        "{} AD4 grid dock completed: {} poses in {}",
        backend.as_str(),
        replayed.len(),
        out_dir.display()
    );
    Ok(())
}
