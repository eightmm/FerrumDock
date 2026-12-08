//! Direct S0 docking uses the host MC controller and CUDA opt00 on each cohort.
use super::*;
use fd_chem::ferrum::PreparedFerrum;
use fd_core::MolecularKinematics;
use fd_cuda::ferrum::{minimize_s0_opt00_batch, S0Opt00BatchRequest, S0Opt00Result};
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

pub(super) fn run(args: &[String]) -> Result<(), (u8, String)> {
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
        &[],
    )
    .map_err(|e| usage_err(format!("direct ferrum-s0 host MC: {}", e.message)))?;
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
        return Err(usage_err("ferrum-s0 docking requires host MC"));
    }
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
    let evaluator = Evaluator {
        session: &session,
        physical: &physical,
        kinematics: &kinematics,
        bounds,
        failure: RefCell::new(None),
    };
    let search_started = Instant::now();
    let mut results = run_mc_search_batch_counted(&evaluator, &[config], None).map_err(|e| {
        exec_err(format!(
            "{}; CUDA error {:?}; known work {:?}; unresolved reservations {:?}",
            e.error,
            evaluator.failure.borrow(),
            e.task_work,
            e.task_unresolved_evaluations
        ))
    })?;
    let wall_seconds = search_started.elapsed().as_secs_f64();
    let result = results
        .pop()
        .ok_or_else(|| exec_err("missing S0 MC result"))?;
    let mut scores = String::from("rank\tcandidate_id\tchain_id\tproposal_index\tphysical_kcal_mol\tbox_penalty\tsearch_objective\n");
    let mut pdbqt = String::new();
    let mut sdf = String::new();
    for (i, row) in result.result.candidates.iter().enumerate() {
        let rank = i + 1;
        let physical = row.energy.intermolecular + row.energy.intramolecular;
        writeln!(
            scores,
            "{rank}\t{}\t{}\t{}\t{physical:.12}\t{:.12}\t{:.12}",
            row.candidate_id,
            row.chain_id,
            row.proposal_index,
            row.energy.box_penalty,
            row.energy.search_objective
        )
        .unwrap();
        let tags = crate::writer::DockPoseTags {
            rank,
            candidate_id: row.candidate_id,
            chain_id: row.chain_id,
            proposal_index: row.proposal_index,
            box_penalty: row.energy.box_penalty,
            search_objective: row.energy.search_objective,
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
    let accounting = &result.result.accounting;
    let c = bounds.center;
    let s = bounds.size;
    let manifest = format!(
        r#"{{
  "schema_version": "fd-ferrum-s0-dock-v1",
  "scoring": "ferrum-s0", "profile_id": "{profile}", "energy_unit": "kcal/mol",
  "score_direction": "lower_is_better", "rank_by": "search_objective",
  "backend": "cuda", "execution": "host-mc", "mode": "direct", "optimizer": "opt00",
  "precision": "fp32", "ptx_sha256": "{ptx}", "device_ordinal": {ordinal},
  "device_name": {name}, "driver_version": {driver},
  "receptor_prepared_digest": "{receptor_digest}", "ligand_prepared_digest": "{ligand_digest}",
  "box_center": [{cx},{cy},{cz}], "box_size": [{sx},{sy},{sz}],
  "seed": {seed}, "chains": {chains}, "mc_steps": {steps}, "local_evals": {local}, "num_modes": {modes},
  "initialized_chains": {initialized}, "proposals_attempted": {proposals},
  "joint_evaluations": {joint}, "replay_evaluations": {replay}, "search_seconds": {wall_seconds},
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
        initialized = accounting.chains_initialized,
        proposals = accounting.proposals_attempted,
        joint = result.work.joint_evaluations,
        replay = result.work.energy_only_evaluations,
        stop = result.result.stop_reason,
        artifacts = artifacts.join(", "),
    );
    write_atomic_artifact(out_dir, "manifest.json", "json", manifest.as_bytes())
        .map_err(exec_err)?;
    if result.result.candidates.is_empty() {
        return Err(exec_err(format!(
            "no feasible S0 candidate: {:?}",
            result.result.stop_reason
        )));
    }
    println!(
        "CUDA direct ferrum-s0 host MC completed: {} poses in {}",
        result.result.candidates.len(),
        out_dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_scoring::ferrum_pose::FerrumScratch;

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
