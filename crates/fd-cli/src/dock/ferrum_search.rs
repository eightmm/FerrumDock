//! Direct S0 docking on prepared inputs with native CUDA opt00.
use super::*;
use fd_chem::ferrum::PreparedFerrum;
use fd_core::MolecularKinematics;
use fd_cuda::ferrum::{minimize_s0_opt00_batch, S0Opt00BatchRequest, S0Opt00Result};
use fd_cuda::ferrum_mc::{
    ResidentS0McMoves, ResidentS0McOptions, ResidentS0McResult, ResidentS0McStop,
    ResidentS0McTiming,
};
use std::cell::RefCell;
use std::fmt::Write as _;

struct Evaluator<'a> {
    session: &'a CudaSession,
    physical: &'a PreparedFerrum,
    kinematics: &'a MolecularKinematics,
    bounds: SearchBox,
    failure: RefCell<Option<CudaError>>,
}

impl Evaluator<'_> {
    fn receipt(kinematics: &MolecularKinematics, solved: S0Opt00Result) -> CountedLocalOptResult {
        let work = LocalOptWork {
            joint_evaluations: solved.evaluations as usize,
            energy_only_evaluations: solved.replay_evaluations as usize,
            other_evaluations: 0,
        };
        let outcome = || {
            let value = solved
                .value
                .ok_or(EvalError::NonFinite("initial S0 evaluation"))?;
            let mut pose = solved.pose;
            let mut atom_coords = vec![Vec3::ZERO; kinematics.reference_coords().len()];
            kinematics.apply_pose(&pose, &mut atom_coords)?;
            pose.translation = pose.translation + kinematics.pivot_ref();
            let t = value.terms;
            let termination = match solved.termination {
                LocalOptTermination::GradientConverged => LocalTermination::GradientConverged,
                LocalOptTermination::MaximumIterations => LocalTermination::MaximumIterations,
                LocalOptTermination::MaximumEvaluations => LocalTermination::MaximumEvaluations,
                LocalOptTermination::BestStateNotConverged => {
                    LocalTermination::BestStateNotConverged
                }
                LocalOptTermination::LineSearchFailed | LocalOptTermination::NumericalFailure => {
                    LocalTermination::LineSearchFailed
                }
            };
            Ok(LocalOptOutcome {
                pose,
                atom_coords,
                termination,
                energy: PoseEnergy {
                    intermolecular: t.inter_lj_repulsive
                        + t.inter_lj_attractive
                        + t.inter_steric_barrier,
                    intramolecular: t.intra_lj_repulsive + t.intra_lj_attractive,
                    box_penalty: value.box_penalty,
                    constraint_penalty: 0.0,
                    search_objective: t.total() + value.box_penalty,
                },
                iterations: solved.iterations as usize,
                evaluations: solved.evaluations as usize,
                gradient_norm: solved.gradient_norm.into(),
            })
        };
        CountedLocalOptResult::complete(outcome(), work)
    }
}

impl PoseSearchEvaluator for Evaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.kinematics.joints().len()
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &self.physical.ligand_atom_indices
    }
    fn evaluate_pose(&self, _: &Pose) -> Result<PoseEvaluation, EvalError> {
        Err(EvalError::InvalidInput(
            "S0 host MC requires its native local optimizer",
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
                "S0 start and budget counts differ",
            ));
        }
        let mut receipts = Vec::with_capacity(starts.len());
        // Each native lane stages the receptor and a dense opt00 workspace.
        for equal in budgets
            .chunk_by(|a, b| a == b)
            .flat_map(|run| run.chunks(32))
        {
            let budget =
                equal[0]
                    .checked_sub(1)
                    .filter(|&n| n > 0)
                    .ok_or(SearchError::InvalidConfig(
                        "S0 requires room for a solve and replay",
                    ))?;
            let offset = receipts.len();
            let poses: Vec<_> = starts[offset..offset + equal.len()]
                .iter()
                .cloned()
                .map(|mut p| {
                    p.translation = p.translation - self.kinematics.pivot_ref();
                    p
                })
                .collect();
            let request = S0Opt00BatchRequest {
                receptor: &self.physical.receptor,
                ligand: &self.physical.ligand,
                pairs: &self.physical.intra_pairs,
                heavy_atoms: self.heavy_atom_indices(),
                kinematics: self.kinematics,
                poses: &poses,
                search_box: Some(self.bounds),
                options: cuda_opt_options(config, budget)?,
            };
            let results = minimize_s0_opt00_batch(self.session, &request);
            let results = match results {
                Ok(rows) if rows.len() == equal.len() => rows,
                failed => {
                    let reason = match failed {
                        Ok(_) => "S0 batch result count differs",
                        Err(error) => {
                            self.failure.replace(Some(error));
                            "native CUDA S0 local optimization failed"
                        }
                    };
                    let error = SearchError::EvaluatorMismatch(reason);
                    receipts.extend((0..equal.len()).map(|_| {
                        CountedLocalOptResult::indeterminate(error.clone(), LocalOptWork::default())
                    }));
                    receipts.resize_with(starts.len(), || {
                        CountedLocalOptResult::complete(Err(error.clone()), LocalOptWork::default())
                    });
                    return Ok(receipts);
                }
            };
            receipts.extend(
                results
                    .into_iter()
                    .map(|row| Self::receipt(self.kinematics, row)),
            );
        }
        Ok(receipts)
    }
}

fn s0_solve_reservation(chains: usize, steps: usize, local: usize) -> Result<usize, (u8, String)> {
    checked_effort_for_backend(BackendKind::Cuda, chains, steps, local)?;
    // MC settles the native solve and its emitted-pose replay against one reservation.
    let reservation = local
        .checked_add(1)
        .ok_or_else(|| usage_err("S0 replay reservation overflows"))?;
    checked_effort(chains, steps, reservation)?;
    Ok(reservation)
}

struct S0Candidate {
    candidate_id: u64,
    chain_id: usize,
    proposal_index: usize,
    physical: f64,
    box_penalty: f64,
    objective: f64,
    atom_coords: Vec<Vec3>,
}

struct S0SearchOutput {
    candidates: Vec<S0Candidate>,
    stop: SearchStopReason,
    initialized: u64,
    initialization_attempts: u64,
    proposals: u64,
    accepted: u64,
    iterations: u64,
    joint: u64,
    replay: u64,
    device_stages: Option<(ResidentS0McTiming, u64)>,
}

fn host_search(
    evaluator: &Evaluator<'_>,
    config: SearchConfig,
) -> Result<S0SearchOutput, (u8, String)> {
    let mut results = run_mc_search_batch_counted(evaluator, &[config], None).map_err(|e| {
        exec_err(format!(
            "{}; CUDA error {:?}; known work {:?}; unresolved reservations {:?}",
            e.error,
            evaluator.failure.borrow(),
            e.task_work,
            e.task_unresolved_evaluations
        ))
    })?;
    let result = results
        .pop()
        .ok_or_else(|| exec_err("missing S0 MC result"))?;
    let accounting = result.result.accounting;
    Ok(S0SearchOutput {
        candidates: result
            .result
            .candidates
            .into_iter()
            .map(|row| S0Candidate {
                candidate_id: row.candidate_id,
                chain_id: row.chain_id,
                proposal_index: row.proposal_index,
                physical: row.energy.intermolecular + row.energy.intramolecular,
                box_penalty: row.energy.box_penalty,
                objective: row.energy.search_objective,
                atom_coords: row.atom_coords,
            })
            .collect(),
        stop: result.result.stop_reason,
        initialized: accounting.chains_initialized as u64,
        initialization_attempts: accounting.init_attempts as u64,
        proposals: accounting.proposals_attempted as u64,
        accepted: accounting.proposals_accepted_mc as u64,
        iterations: accounting.total_local_iterations as u64,
        joint: result.work.joint_evaluations as u64,
        replay: result.work.energy_only_evaluations as u64,
        device_stages: None,
    })
}

fn resident_options(
    config: &SearchConfig,
    solve_cap: usize,
    max_device_bytes: u64,
) -> Result<ResidentS0McOptions, (u8, String)> {
    let p = config.mutation_probs;
    Ok(ResidentS0McOptions {
        seed: config.seed,
        ligand_identity_hash: config.ligand_identity_hash,
        chains: config.num_chains,
        steps: config.proposals_per_chain,
        local_opt: cuda_opt_options(&config.local_opt, solve_cap)
            .map_err(|e| usage_err(e.to_string()))?,
        modes: config.num_modes,
        moves: ResidentS0McMoves {
            probabilities: [p.translation, p.rotation, p.torsion],
            translation_step_angstrom: config.translation_step_angstrom,
            rotation_step_rad: config.rotation_step_rad,
            torsion_step_rad: config.torsion_step_rad,
        },
        temperature_energy: config.temperature_energy,
        feasibility_tolerance_angstrom: config.search_box.feasibility_tolerance_angstrom,
        max_device_bytes,
    })
}

fn resident_output(
    kinematics: &MolecularKinematics,
    result: ResidentS0McResult,
) -> Result<S0SearchOutput, (u8, String)> {
    let mut candidates = Vec::with_capacity(result.candidates.len());
    for row in result.candidates {
        let mut atom_coords = vec![Vec3::ZERO; kinematics.reference_coords().len()];
        kinematics
            .apply_pose(&row.pose, &mut atom_coords)
            .map_err(|e| exec_err(e.to_string()))?;
        let physical = row.terms.total();
        candidates.push(S0Candidate {
            candidate_id: row.candidate_id,
            chain_id: row.chain_id,
            proposal_index: row.proposal_index,
            physical,
            box_penalty: row.box_penalty,
            objective: physical + row.box_penalty,
            atom_coords,
        });
    }
    let w = result.work;
    let stop = match result.stop {
        ResidentS0McStop::Completed => SearchStopReason::Completed,
        ResidentS0McStop::NoFeasiblePoses => SearchStopReason::NoFeasiblePoses,
        ResidentS0McStop::AllChainsFailedInitialization => {
            SearchStopReason::AllChainsFailedInitialization
        }
    };
    Ok(S0SearchOutput {
        candidates,
        stop,
        initialized: w.chains_initialized,
        initialization_attempts: w.initialization_attempts,
        proposals: w.proposals_attempted,
        accepted: w.proposals_accepted,
        iterations: w.local_iterations,
        joint: w.joint_evaluations,
        replay: w.replay_evaluations,
        device_stages: Some((result.timing, result.device_bytes)),
    })
}

fn parse_options(args: &[String]) -> Result<crate::Options, (u8, String)> {
    let options = crate::Options::parse(
        args,
        &[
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
        ],
        &["--resident-mc"],
    )
    .map_err(|e| usage_err(format!("direct ferrum-s0 MC: {}", e.message)))?;
    let values = &options.values;
    let get = |key: &str| values.get(key).map(String::as_str);
    if get("--backend") != Some("cuda") {
        return Err(usage_err(
            "ferrum-s0 docking requires explicit --backend cuda",
        ));
    }
    if get("--optimizer").unwrap_or("opt00") != "opt00" {
        return Err(usage_err("ferrum-s0 docking requires opt00"));
    }
    if get("--search-strategy").unwrap_or("mc") != "mc" {
        return Err(usage_err("ferrum-s0 docking requires --search-strategy mc"));
    }
    Ok(options)
}

pub(super) fn run(args: &[String]) -> Result<(), (u8, String)> {
    let options = parse_options(args)?;
    let resident = options.switches.contains("--resident-mc");
    let values = &options.values;
    let get = |key: &str| values.get(key).map(String::as_str);
    let required =
        |key| get(key).ok_or_else(|| usage_err(format!("ferrum-s0 docking requires {key}")));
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
    let ordinal = get("--device-ordinal")
        .unwrap_or("0")
        .parse::<i32>()
        .ok()
        .filter(|n| *n >= 0)
        .ok_or_else(|| usage_err("invalid --device-ordinal"))?;
    check_output_dir_writable(out_dir, &RUN_ARTIFACTS, false).map_err(exec_err)?;
    let session = CudaSession::new(ordinal).map_err(|e| {
        exec_err(format!(
            "CUDA backend initialization failed on device {ordinal}: {e}"
        ))
    })?;
    let load = |p: &str| {
        fd_chem::load_prepared_molecule(Path::new(p)).map_err(|e| usage_err(e.to_string()))
    };
    let receptor = load(receptor_path)?;
    let ligand = load(ligand_path)?;
    let physical = PreparedFerrum::new(&receptor, &ligand).map_err(|e| usage_err(e.to_string()))?;
    let kinematics = ligand
        .to_kinematics()
        .map_err(|e| usage_err(e.to_string()))?;
    let torsions = kinematics.joints().len();
    if opt00_dof_exceeds_limit(OptimizerVariant::Opt00Bfgs, torsions) {
        return Err(usage_err("ligand exceeds opt00 DOF limit"));
    }
    let local = local.resolve_local_evals(torsions);
    let steps = steps.resolve_mc_steps(physical.ligand.len(), torsions);
    let reservation = s0_solve_reservation(chains, steps, local)?;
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
    let search_started = Instant::now();
    let result = if resident {
        use fd_cuda::ferrum_mc::{run_resident_s0_mc, ResidentS0McRequest};
        let free = session
            .context()
            .memory_info()
            .map_err(|e| exec_err(e.to_string()))?
            .free_bytes;
        let request = ResidentS0McRequest {
            receptor: &physical.receptor,
            ligand: &physical.ligand,
            heavy_atoms: &physical.ligand_atom_indices,
            pairs: &physical.intra_pairs,
            kinematics: &kinematics,
            search_box: bounds,
            options: resident_options(&config, local, free)?,
        };
        let device_result = run_resident_s0_mc(&session, &request)
            .map_err(|e| exec_err(format!("resident CUDA S0 MC failed: {e}")))?;
        resident_output(&kinematics, device_result)?
    } else {
        let evaluator = Evaluator {
            session: &session,
            physical: &physical,
            kinematics: &kinematics,
            bounds,
            failure: RefCell::new(None),
        };
        host_search(&evaluator, config)?
    };
    let wall_seconds = search_started.elapsed().as_secs_f64();
    let mut scores = String::from("rank\tcandidate_id\tchain_id\tproposal_index\tphysical_kcal_mol\tbox_penalty\tsearch_objective\n");
    let mut pdbqt = String::new();
    let mut sdf = String::new();
    for (i, row) in result.candidates.iter().enumerate() {
        let rank = i + 1;
        let physical = row.physical;
        writeln!(
            scores,
            "{rank}\t{}\t{}\t{}\t{physical:.12}\t{:.12}\t{:.12}",
            row.candidate_id, row.chain_id, row.proposal_index, row.box_penalty, row.objective
        )
        .unwrap();
        let tags = crate::writer::DockPoseTags {
            rank,
            candidate_id: row.candidate_id,
            chain_id: row.chain_id,
            proposal_index: row.proposal_index,
            box_penalty: row.box_penalty,
            search_objective: row.objective,
        };
        let (model, record) = crate::writer::profile_structures(
            &ligand,
            &row.atom_coords,
            "ferrum-s0",
            physical,
            Some(tags),
        )
        .map_err(exec_err)?;
        pdbqt.push_str(&model);
        sdf.push_str(&record);
    }
    let mut artifacts = Vec::new();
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
    let device = session.device_info();
    let (execution, device_stages) = match result.device_stages {
        Some((t, bytes)) => (
            "resident-mc",
            format!(
                r#", "device_workspace_bytes": {bytes}, "resident_stage_ms": {{"upload": {}, "search_kernel": {}, "bank_kernel": {}, "download": {}}}"#,
                t.upload_ms, t.search_kernel_ms, t.bank_kernel_ms, t.download_ms
            ),
        ),
        None => ("host-mc", String::new()),
    };
    let c = bounds.center;
    let s = bounds.size;
    let manifest = format!(
        r#"{{
  "schema_version": "fd-ferrum-s0-dock-v1",
  "scoring": "ferrum-s0", "profile_id": "{profile}", "energy_unit": "kcal/mol",
  "score_direction": "lower_is_better", "rank_by": "search_objective",
  "backend": "cuda", "execution": "{execution}", "mode": "direct", "optimizer": "opt00",
  "precision": "fp32", "pose_replay_geometry_precision": "fp64",
  "physical_terms": ["inter_lj_repulsive", "inter_lj_attractive", "inter_steric_barrier", "intra_lj_repulsive", "intra_lj_attractive"],
  "ptx_sha256": "{ptx}", "device_ordinal": {ordinal},
  "device_name": {name}, "driver_version": {driver},
  "receptor_prepared_digest": "{receptor_digest}", "ligand_prepared_digest": "{ligand_digest}",
  "box_center": [{cx},{cy},{cz}], "box_size": [{sx},{sy},{sz}],
  "seed": {seed}, "chains": {chains}, "mc_steps": {steps}, "local_evals": {local}, "num_modes": {modes},
  "initialized_chains": {initialized}, "initialization_attempts": {init_attempts}, "proposals_attempted": {proposals},
  "proposals_accepted": {accepted}, "local_iterations": {iterations},
  "joint_evaluations": {joint}, "replay_evaluations": {replay}, "search_seconds": {wall_seconds}{device_stages},
  "stop_reason": "{stop:?}", "artifacts": [{artifacts}]
}}
"#,
        profile = fd_scoring::ferrum::PROFILE_ID,
        ptx = fd_cuda::grid_ptx_sha256(),
        name = json_escape(&device.name),
        driver = device.driver_version,
        receptor_digest = fd_chem::ferrum::molecule_identity(&receptor),
        ligand_digest = fd_chem::ferrum::molecule_identity(&ligand),
        cx = c.x,
        cy = c.y,
        cz = c.z,
        sx = s.x,
        sy = s.y,
        sz = s.z,
        initialized = result.initialized,
        init_attempts = result.initialization_attempts,
        accepted = result.accepted,
        iterations = result.iterations,
        proposals = result.proposals,
        joint = result.joint,
        replay = result.replay,
        stop = result.stop,
        artifacts = artifacts.join(", "),
    );
    write_atomic_artifact(out_dir, "manifest.json", "json", manifest.as_bytes())
        .map_err(exec_err)?;
    if result.candidates.is_empty() {
        return Err(exec_err(format!(
            "no feasible S0 candidate: {:?}",
            result.stop
        )));
    }
    println!(
        "CUDA direct ferrum-s0 {execution} completed: {} poses in {}",
        result.candidates.len(),
        out_dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_scoring::ferrum_pose::FerrumScratch;

    #[test]
    fn resident_mc_requires_an_explicit_switch() {
        let mut args = ["--backend", "cuda", "--scoring", "ferrum-s0"]
            .map(str::to_owned)
            .to_vec();
        assert!(!parse_options(&args)
            .unwrap()
            .switches
            .contains("--resident-mc"));
        args.push("--resident-mc".to_owned());
        assert!(parse_options(&args)
            .unwrap()
            .switches
            .contains("--resident-mc"));
        args.push("--resident-mc".to_owned());
        assert!(parse_options(&args)
            .err()
            .unwrap()
            .1
            .contains("duplicate option"));
    }

    #[test]
    fn resident_options_preserve_host_budget_rng_and_moves() {
        let mut config = base_search_config(
            SearchBoxBounds::new(Vec3::ZERO, Vec3::new(24.0, 24.0, 24.0)).unwrap(),
            42,
            0xb8e7,
            128,
            30,
            9,
        );
        configure_local_opt(&mut config, OptimizerVariant::Opt00Bfgs, 128);
        config.local_opt.max_evaluations = s0_solve_reservation(128, 30, 128).unwrap();
        let opts = resident_options(&config, 128, 9000).unwrap();
        assert_eq!((opts.seed, opts.ligand_identity_hash), (42, 0xb8e7));
        assert_eq!((opts.chains, opts.steps, opts.modes), (128, 30, 9));
        assert_eq!(
            (
                opts.local_opt.max_evaluations,
                opts.local_opt.max_iterations
            ),
            (128, 128)
        );
        assert_eq!(
            opts.moves.probabilities,
            [
                config.mutation_probs.translation,
                config.mutation_probs.rotation,
                config.mutation_probs.torsion
            ]
        );
        assert_eq!(
            opts.feasibility_tolerance_angstrom,
            config.search_box.feasibility_tolerance_angstrom
        );
        assert_eq!(opts.max_device_bytes, 9000);
    }

    #[test]
    fn resident_publication_uses_selected_pose_and_separate_work_counts() {
        use fd_cuda::ferrum_mc::{ResidentS0McCandidate, ResidentS0McWork};
        let kin = fixture("ligand.fdmol").to_kinematics().unwrap();
        let mut pose = Pose::identity(kin.joints().len());
        pose.translation = Vec3::new(1.2, -0.3, 0.4);
        pose.torsions.fill(0.2);
        let mut reference_coords = vec![Vec3::ZERO; kin.reference_coords().len()];
        kin.apply_pose(&pose, &mut reference_coords).unwrap();
        let row = ResidentS0McCandidate {
            candidate_id: 11,
            chain_id: 3,
            proposal_index: 2,
            pose,
            terms: fd_scoring::ferrum::PhysicalTerms {
                inter_lj_repulsive: 1.0,
                inter_lj_attractive: -3.0,
                inter_steric_barrier: 0.5,
                intra_lj_repulsive: 0.25,
                intra_lj_attractive: -0.5,
            },
            box_penalty: 0.01,
            max_box_violation_angstrom: 0.05,
            feasible: true,
            termination: LocalOptTermination::MaximumIterations,
            local_iterations: 5,
            joint_evaluations: 7,
        };
        let output = resident_output(
            &kin,
            ResidentS0McResult {
                stop: ResidentS0McStop::Completed,
                candidates: vec![row],
                best: None,
                work: ResidentS0McWork {
                    chains_initialized: 4,
                    initialization_attempts: 5,
                    proposals_attempted: 20,
                    proposals_accepted: 7,
                    joint_evaluations: 109,
                    replay_evaluations: 25,
                    local_iterations: 47,
                    ..Default::default()
                },
                timing: ResidentS0McTiming::default(),
                device_bytes: 513,
            },
        )
        .unwrap();
        assert_eq!(output.stop, SearchStopReason::Completed);
        assert_eq!(
            (
                output.initialized,
                output.proposals,
                output.accepted,
                output.joint,
                output.replay
            ),
            (4, 20, 7, 109, 25)
        );
        assert_eq!(output.device_stages.unwrap().1, 513);
        let row = &output.candidates[0];
        assert_eq!(
            (row.candidate_id, row.chain_id, row.proposal_index),
            (11, 3, 2)
        );
        assert_eq!(
            (row.physical, row.box_penalty, row.objective),
            (-1.75, 0.01, -1.74)
        );
        assert_eq!(row.atom_coords, reference_coords);
    }

    #[test]
    fn aggregate_effort_reserves_s0_replay_for_every_solve() {
        let chains = u32::MAX as usize;
        let steps = (1usize << 31) - 5;
        assert!(checked_effort_for_backend(BackendKind::Cuda, chains, steps, 2).is_ok());
        assert!(s0_solve_reservation(chains, steps, 2).is_err());
        assert_eq!(s0_solve_reservation(chains, steps, 1).unwrap(), 2);
    }

    fn fixture(name: &str) -> PreparedMolecule {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes/1stp")
            .join(name);
        fd_chem::load_prepared_molecule(&path).unwrap()
    }

    #[test]
    fn ferrum_s0_dock_receipt_preserves_world_pose_energy_and_work() {
        let ligand = fixture("ligand.fdmol");
        let physical = PreparedFerrum::new(&fixture("receptor.fdmol"), &ligand).unwrap();
        let kinematics = ligand.to_kinematics().unwrap();
        assert!(!kinematics.joints().is_empty());
        let pose = Pose {
            translation: Vec3::new(0.15, -0.25, 0.1),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.14, 0.05, -0.13))
                .unwrap(),
            torsions: vec![0.24; kinematics.joints().len()],
        };
        let bounds = SearchBox::new(kinematics.pivot_ref(), Vec3::new(1., 1., 1.)).unwrap();
        let reference = physical
            .pose_evaluator_s0(&ligand)
            .unwrap()
            .with_search_box(bounds)
            .unwrap();
        let mut scratch = FerrumScratch::new();
        let cpu = reference.evaluate(&pose, &mut scratch).unwrap();
        assert!(cpu.box_penalty > 0.);
        let replay = S0Opt00Result {
            pose: pose.clone(),
            value: Some(fd_cuda::ferrum::S0PoseValue {
                terms: cpu.terms.physical,
                box_penalty: cpu.box_penalty,
            }),
            termination: LocalOptTermination::MaximumEvaluations,
            iterations: 2,
            evaluations: 4,
            line_search_steps: 3,
            replay_evaluations: 1,
            gradient_norm: 2.,
        };
        let receipt = Evaluator::receipt(&kinematics, replay);
        let out = receipt.result.unwrap();
        assert_eq!(out.atom_coords, scratch.coordinates());
        assert_eq!(
            out.pose.translation,
            pose.translation + kinematics.pivot_ref()
        );
        assert_eq!(out.pose.orientation, pose.orientation);
        assert_eq!(out.pose.torsions, pose.torsions);
        assert_eq!(out.energy.search_objective, cpu.search_objective());
        assert_eq!(out.energy.box_penalty, cpu.box_penalty);
        assert_eq!(receipt.work.joint_evaluations, 4);
        assert_eq!(receipt.work.energy_only_evaluations, 1);
    }

    #[test]
    #[ignore = "requires an authorized CUDA device with the resident S0 PTX"]
    fn live_resident_ferrum_s0_cli_publishes_selected_poses_and_ledger() {
        use crate::json_min::{into_object, take, take_number, take_string, Parser};
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/1stp");
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("fd-resident-s0-{}-{stamp}", std::process::id()));
        let mut args = [
            "--scoring",
            "ferrum-s0",
            "--backend",
            "cuda",
            "--resident-mc",
            "--seed",
            "42",
            "--exhaustiveness",
            "16",
            "--mc-steps",
            "5",
            "--local-evals",
            "128",
            "--num-modes",
            "9",
        ]
        .map(str::to_owned)
        .to_vec();
        for (key, path) in [
            ("--receptor", fixture.join("receptor.fdmol")),
            ("--ligand", fixture.join("ligand.fdmol")),
            ("--box-json", fixture.join("box.json")),
            ("--out-dir", dir.clone()),
        ] {
            args.extend([key.to_owned(), path.into_os_string().into_string().unwrap()]);
        }
        run(&args).unwrap();
        let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
        let mut fields =
            into_object(Parser::new(&manifest).parse_document().unwrap(), "manifest").unwrap();
        assert_eq!(
            take_string(&mut fields, "execution").unwrap(),
            "resident-mc"
        );
        let initialized = take_number(&mut fields, "initialized_chains").unwrap();
        let attempts = take_number(&mut fields, "initialization_attempts").unwrap();
        let proposals = take_number(&mut fields, "proposals_attempted").unwrap();
        let replays = take_number(&mut fields, "replay_evaluations").unwrap();
        let joint = take_number(&mut fields, "joint_evaluations").unwrap();
        assert!((1.0..=16.0).contains(&initialized));
        assert!((16.0..=80.0).contains(&attempts));
        assert_eq!(proposals, initialized * 5.0);
        assert!(replays >= initialized && replays <= attempts + proposals);
        assert!(joint >= replays && joint <= 128.0 * (attempts + proposals));
        let mut stages =
            into_object(take(&mut fields, "resident_stage_ms").unwrap(), "stages").unwrap();
        for key in ["upload", "search_kernel", "bank_kernel", "download"] {
            assert!(take_number(&mut stages, key).unwrap() >= 0.0);
        }
        let scores = fs::read_to_string(dir.join("scores.tsv")).unwrap();
        let modes = scores.lines().skip(1).count();
        assert!((1..=9).contains(&modes));
        assert_eq!(
            fs::read_to_string(dir.join("poses.sdf"))
                .unwrap()
                .matches("$$$$")
                .count(),
            modes
        );
        assert_eq!(
            fs::read_to_string(dir.join("poses.pdbqt"))
                .unwrap()
                .lines()
                .filter(|line| line.starts_with("MODEL "))
                .count(),
            modes
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires an authorized CUDA device"]
    fn live_ferrum_s0_dock_cohort_replays_against_cpu_fp64() {
        let ligand = fixture("ligand.fdmol");
        let physical = PreparedFerrum::new(&fixture("receptor.fdmol"), &ligand).unwrap();
        let kin = ligand.to_kinematics().unwrap();
        let bounds = SearchBox::new(kin.pivot_ref(), Vec3::new(24., 24., 24.)).unwrap();
        let session = CudaSession::new(0).unwrap();
        let evaluator = Evaluator {
            session: &session,
            kinematics: &kin,
            physical: &physical,
            bounds,
            failure: RefCell::new(None),
        };
        let reference = physical
            .pose_evaluator_s0(&ligand)
            .unwrap()
            .with_search_box(bounds)
            .unwrap();
        let starts: Vec<_> = [0.13, -0.2]
            .into_iter()
            .map(|offset| Pose {
                translation: kin.pivot_ref() + Vec3::new(offset, 0.2, -0.15),
                orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.05, offset, 0.02))
                    .unwrap(),
                torsions: vec![offset; kin.joints().len()],
            })
            .collect();
        let rows = evaluator
            .optimize_batch_counted(&starts, &LocalOptConfig::default(), &[9, 9])
            .unwrap();
        assert_eq!(rows.len(), 2);
        for row in rows {
            assert_eq!(row.work.energy_only_evaluations, 1);
            assert!((1..=8).contains(&row.work.joint_evaluations));
            let out = row.result.unwrap();
            let mut pose = out.pose;
            pose.translation = pose.translation - kin.pivot_ref();
            let mut scratch = FerrumScratch::new();
            let cpu = reference.evaluate(&pose, &mut scratch).unwrap();
            let expected = cpu.search_objective();
            assert!((out.energy.search_objective - expected).abs() <= 3e-3 + 2e-4 * expected.abs());
            for (a, b) in out.atom_coords.iter().zip(scratch.coordinates()) {
                assert!((*a - *b).norm() < 1e-10);
            }
        }
    }
}

#[cfg(all(test, target_os = "linux", target_pointer_width = "64"))]
mod matched_population;
