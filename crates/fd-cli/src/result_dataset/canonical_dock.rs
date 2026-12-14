//! Single-seed `dock` adapter for canonical `fd-result-v1` (`--result-schema v1`).
//! Rows come from the prepared molecules and the finalized run record; no
//! legacy pose file is read back and no pose is invented for an empty run.
use super::canonical_codec::{Chunk, ConformerRow, MoleculeRow, PoseRow, TaskRow};
use super::*;
use fd_core::result_schema::{
    self as rs, AtomIdentity, AttemptRecord, AttemptStatus, BondIdentity, CoordinateStage,
    EvaluationMode as Mode, EvaluationRecord, GeometryAssociation, MoleculeIdentity, Operation,
    PoseRecord, PoseRole, Precision, RankScope, RankScopeKind, RequestIdentity, ScoreComponent,
    ScoreStage, ScorerIdentity, TaskRecord, TaskStatus, TiePolicy, TorsionIdentity,
};
use fd_core::ScoreDirection;

use crate::manifest::RunStatus;

const TASK: &str = "task-0";
const MAPPING_POLICY: &str = "atom-order";
const REFERENCE: &str = "best_pose_intramolecular";

fn molecule(mol: &PreparedMolecule, manifest: &[u8]) -> Result<MoleculeRow> {
    let p = &mol.provenance;
    let h_state = hydrogen_policy_label(p.hydrogen_policy);
    let atoms = mol
        .atoms
        .iter()
        .map(|a| AtomIdentity {
            element: a.element.symbol().to_owned(),
            atom_name: Some(a.raw.atom_name.clone()),
            serial: Some(u64::from(a.raw.serial)),
            formal_charge: a.formal_charge.map(i32::from),
            partial_charge: Some(a.raw.partial_charge),
            raw_type: a.raw.raw_ad_type.clone(),
            isotope: a.isotope.map(i32::from),
            h_state: h_state.to_owned(),
        })
        .collect();
    let bonds = (p.bond_source != fd_chem::BondSource::Unknown).then(|| {
        mol.bonds
            .iter()
            .map(|b| BondIdentity {
                atom_a: b.atom_a as u64,
                atom_b: b.atom_b as u64,
                order: order(b.order).to_owned(),
                stereo: None,
            })
            .collect()
    });
    let torsions = mol
        .branches
        .iter()
        .map(|b| TorsionIdentity {
            parent_atom: b.parent_atom_index as u64,
            child_atom: b.child_atom_index as u64,
            moving_atoms: b.subtree_atom_indices.iter().map(|&i| i as u64).collect(),
        })
        .collect();
    MoleculeRow::new(
        MoleculeIdentity {
            role: match p.role {
                MoleculeRole::Receptor => "receptor",
                MoleculeRole::Ligand => "ligand",
            }
            .into(),
            prepared_schema: p.schema_version.clone(),
            chemical_state_id: format!("fdmol-sha256:{}", sha256_hex(manifest)),
            net_charge: None,
            hydrogen_policy: h_state.into(),
            bond_source: bond_source_label(p.bond_source).into(),
            atoms,
            bonds,
            torsions: Some(torsions),
        },
        &p.input_sha256,
        MAPPING_POLICY,
    )
}

fn conformer(row: &MoleculeRow, mol: &PreparedMolecule, frame: &str) -> Result<ConformerRow> {
    let coordinates = mol
        .atoms
        .iter()
        .flat_map(|a| {
            let p = a.raw.position_angstrom;
            [p.x, p.y, p.z]
        })
        .collect();
    ConformerRow::new(
        &row.molecule_id,
        frame,
        coordinates,
        &mol.provenance.input_sha256,
    )
}

struct Scorer {
    profile: String,
    version: String,
    digest: String,
}

impl Scorer {
    fn components(&self, s: &fd_scoring::ReportedScore) -> Result<Vec<ScoreComponent>> {
        let measured = |id: &str, value: f64| {
            let unit = rs::expected_term_unit(&self.profile, id)
                .ok_or_else(|| format!("unregistered score term {id}"))?;
            Ok::<_, Box<dyn Error>>(ScoreComponent::measured(id, unit, value)?)
        };
        let mut out = vec![
            measured("inter", s.intermolecular)?,
            measured("intra", s.intramolecular)?,
            measured("intra_reference", s.intramolecular_reference)?,
            measured("box_penalty", s.box_penalty)?,
            measured("constraint_penalty", s.constraint_penalty)?,
            measured("rotational_weight", s.rotational_weight)?,
            measured("conformational_divisor", s.conformational_divisor)?,
            measured("vina_effective_torsions", s.vina_effective_torsions)?,
            measured("active_torsion_count", s.active_torsion_count as f64)?,
        ];
        if let Some(n) = s.reported_torsdof {
            out.push(measured("reported_torsdof", n as f64)?);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluation(
        &self,
        stage: ScoreStage,
        mode: Mode,
        precision: Precision,
        pose_id: &str,
        direction: ScoreDirection,
        scores: (Option<f64>, f64, f64),
        components: Vec<ScoreComponent>,
    ) -> EvaluationRecord {
        EvaluationRecord {
            stage,
            geometry_association: GeometryAssociation::SameStored,
            geometry_id: Some(pose_id.to_owned()),
            profile_id: self.profile.clone(),
            profile_version: self.version.clone(),
            parameter_digest: self.digest.clone(),
            evaluation_mode: mode,
            precision,
            direction,
            unit: "kcal/mol".into(),
            reference_convention: REFERENCE.into(),
            reference_id: None,
            rank_score: scores.0,
            reported_score: Some(scores.1),
            search_objective: Some(scores.2),
            components,
        }
    }
}

/// Resolved request inputs that define a task's request digest apart from its
/// seed. They are available before any run is finalized, so a seed that fails
/// without a run record still gets a request identity.
#[derive(Clone)]
pub(crate) struct RequestInputs {
    pub backend: String,
    pub scoring_profile: String,
    pub optimizer: String,
    pub search_strategy: String,
    pub search_execution: String,
    pub refine_direct: String,
    pub rmsd_metric: String,
    pub rmsd_cutoff_angstrom: f64,
    pub mc_temperature_kcal_mol: f64,
    pub resolved_mc_steps: usize,
    pub local_max_evaluations: usize,
    pub num_modes: usize,
    pub chains_requested: usize,
    pub spacing_angstrom: f64,
    pub search_box: fd_scoring::SearchBox,
    pub opt_ins: crate::manifest::SearchOptInSummary,
}

impl RequestInputs {
    fn from_run(run: &RunManifestInput) -> Self {
        Self {
            backend: run.backend.clone(),
            scoring_profile: run.scoring_profile.clone(),
            optimizer: run.optimizer.clone(),
            search_strategy: run.search_strategy.clone(),
            search_execution: run.search_execution.clone(),
            refine_direct: run.refine_direct.clone(),
            rmsd_metric: run.rmsd_metric.clone(),
            rmsd_cutoff_angstrom: run.rmsd_cutoff_angstrom,
            mc_temperature_kcal_mol: run.mc_temperature_kcal_mol,
            resolved_mc_steps: run.resolved_mc_steps,
            local_max_evaluations: run.local_max_evaluations,
            num_modes: run.effort.num_modes_requested,
            chains_requested: run.effort.chains_requested,
            spacing_angstrom: run.spacing_angstrom,
            search_box: run.search_box,
            opt_ins: run.opt_ins.clone(),
        }
    }
}

/// Rows and identities shared by every task of one canonical dock dataset.
struct Shared {
    receptor_row: MoleculeRow,
    ligand_row: MoleculeRow,
    receptor: ConformerRow,
    ligand: ConformerRow,
    receptor_verified: VerifiedInput,
    ligand_verified: VerifiedInput,
    receptor_prepared_digest: String,
    ligand_prepared_digest: String,
    frame: String,
    ligand_state: String,
    scorer: Scorer,
    grid_precision: Precision,
    rescored: bool,
    input_ligand_ref: String,
    input_receptor_ref: String,
}

impl Shared {
    fn new(
        run: &RequestInputs,
        profile_tag: &str,
        rec: CanonicalSource<'_>,
        lig: CanonicalSource<'_>,
    ) -> Result<Self> {
        let receptor_prepared_digest = format!("sha256:{}", rec.2.verify(rec.0, rec.1)?);
        let ligand_prepared_digest = format!("sha256:{}", lig.2.verify(lig.0, lig.1)?);
        let frame = format!("receptor-frame:{}", rec.0.provenance.input_sha256);
        let receptor_row = molecule(rec.0, rec.1)?;
        let ligand_row = molecule(lig.0, lig.1)?;
        let receptor = conformer(&receptor_row, rec.0, &frame)?;
        let ligand = conformer(&ligand_row, lig.0, &frame)?;
        let ligand_state = ligand_row.identity.chemical_state_id.clone();
        let cuda = run.backend == "cuda";
        let rescored = match run.refine_direct.as_str() {
            "none" => false,
            "rescore" => true,
            other => {
                return Err(
                    format!("canonical results do not support --refine-direct {other}").into(),
                )
            }
        };
        Ok(Self {
            receptor_row,
            ligand_row,
            receptor,
            ligand,
            receptor_verified: rec.2.clone(),
            ligand_verified: lig.2.clone(),
            receptor_prepared_digest,
            ligand_prepared_digest,
            frame,
            ligand_state,
            scorer: Scorer {
                profile: run.scoring_profile.clone(),
                version: profile_tag.to_owned(),
                digest: format!("sha256:{}", sha256_hex(profile_tag.as_bytes())),
            },
            grid_precision: if cuda {
                Precision::Fp32
            } else {
                Precision::Fp64
            },
            rescored,
            input_ligand_ref: lig.0.provenance.molecule_id.clone(),
            input_receptor_ref: rec.0.provenance.molecule_id.clone(),
        })
    }

    fn matches_run_inputs(&self, run: &RunManifestInput) -> bool {
        self.receptor_verified
            .matches_manifest_summary(self.receptor.atom_count as usize, &run.receptor)
            && self
                .ligand_verified
                .matches_manifest_summary(self.ligand.atom_count as usize, &run.ligand)
    }

    /// Request digest of one task: the shared policy plus that task's seed,
    /// bound to both actual starting conformer identities and verified prepared
    /// input digests so neither coordinates nor input-derived RNG can vary
    /// silently under a checksum-free manifest.
    fn request_digest(
        &self,
        operation: Operation,
        run: &RequestInputs,
        seed: u64,
    ) -> Result<String> {
        let mut policy = std::collections::BTreeMap::new();
        let mut put = |k: &str, v: String| policy.insert(k.to_owned(), v);
        put("backend", run.backend.clone());
        put("optimizer", run.optimizer.clone());
        put("search_strategy", run.search_strategy.clone());
        put("search_execution", run.search_execution.clone());
        put("refine_direct", run.refine_direct.clone());
        put("rmsd_metric", run.rmsd_metric.clone());
        put("rmsd_cutoff_angstrom", run.rmsd_cutoff_angstrom.to_string());
        put(
            "mc_temperature_kcal_mol",
            run.mc_temperature_kcal_mol.to_string(),
        );
        put("resolved_mc_steps", run.resolved_mc_steps.to_string());
        put(
            "local_max_evaluations",
            run.local_max_evaluations.to_string(),
        );
        put("num_modes", run.num_modes.to_string());
        put("chains_requested", run.chains_requested.to_string());
        put("spacing_angstrom", run.spacing_angstrom.to_string());
        let b = &run.search_box;
        put(
            "box",
            format!(
                "{},{},{};{},{},{}",
                b.center.x, b.center.y, b.center.z, b.size.x, b.size.y, b.size.z
            ),
        );
        put("init_sampler", run.opt_ins.init_sampler.clone());
        put("precondition", run.opt_ins.precondition.clone());
        put(
            "admit_final_current",
            run.opt_ins.admit_final_current.to_string(),
        );
        put("device_diversity", run.opt_ins.device_diversity.to_string());
        put(
            "restraints_sha256",
            run.opt_ins.restraints_sha256.clone().unwrap_or_default(),
        );
        put(
            "receptor_prepared_digest",
            self.receptor_prepared_digest.clone(),
        );
        put(
            "ligand_prepared_digest",
            self.ligand_prepared_digest.clone(),
        );
        Ok(rs::request_digest(&RequestIdentity {
            operation,
            scorer: ScorerIdentity {
                profile_id: self.scorer.profile.clone(),
                profile_version: self.scorer.version.clone(),
                parameter_digest: self.scorer.digest.clone(),
                evaluation_mode: Mode::Grid,
                requested_precision: self.grid_precision,
            },
            seed: Some(seed),
            input_ligand_id: self.ligand.conformer_id.clone(),
            input_receptor_ids: vec![self.receptor.conformer_id.clone()],
            policy,
        })?)
    }

    fn chunk(self, tasks: Vec<TaskRow>, poses: Vec<PoseRow>) -> Chunk {
        Chunk {
            molecules: vec![self.receptor_row, self.ligand_row],
            conformers: vec![self.receptor, self.ligand],
            tasks,
            poses,
        }
    }
}

/// Shared observed identity for the writer and sealed screen readback. CPU
/// screen readback supplies its supported host RNG policy and no CUDA facts.
pub(super) fn execution_identity(
    backend: &str,
    cuda: Option<&crate::manifest::CudaExecutionSummary>,
    rng_policy: &str,
) -> Result<String> {
    let is_cuda = backend == "cuda";
    Ok(rs::execution_identity(&rs::ObservedExecution {
        backend: backend.to_owned(),
        device_name: cuda.map(|c| c.device_name.clone()),
        driver_version: cuda.map(|c| c.driver_version.to_string()),
        kernel_digest: is_cuda.then(fd_cuda::grid_ptx_sha256),
        binary_version: env!("CARGO_PKG_VERSION").to_owned(),
        observed_precision: if is_cuda {
            Precision::Fp32
        } else {
            Precision::Fp64
        },
        rng_policy: rng_policy.to_owned(),
    })?)
}

/// Attempts that preceded the final one, from the journal. Each was
/// interrupted before a terminal commit, so it is recorded as failed; its
/// effort is known only when the journal saw both counters complete.
pub(super) fn prior_attempts(task_id: &str, prior: &[Option<u64>]) -> Vec<AttemptRecord> {
    prior
        .iter()
        .enumerate()
        .map(|(i, spent)| AttemptRecord {
            attempt_id: rs::attempt_id(task_id, i as u64),
            retry_ordinal: i as u64,
            status: AttemptStatus::Failed,
            spent_evaluations: *spent,
            execution_identity_id: None,
        })
        .collect()
}

/// Task effort: the checked sum of attempts, unknown if any is unknown.
pub(super) fn attempts_work(attempts: &[AttemptRecord]) -> Option<u64> {
    attempts.iter().try_fold(0u64, |sum, a| {
        a.spent_evaluations.and_then(|n| sum.checked_add(n))
    })
}

/// Terminal task and final poses of one finalized run record. `prior` holds
/// the effort of earlier interrupted attempts; the final attempt follows them.
#[allow(clippy::too_many_arguments)]
fn run_task(
    sh: &Shared,
    inputs: &RequestInputs,
    run: &RunManifestInput,
    run_id: &str,
    task_id: &str,
    ordinal: u64,
    operation: Operation,
    prior: &[Option<u64>],
) -> Result<(TaskRow, Vec<PoseRow>)> {
    if run.refine_profile.is_some()
        || (sh.rescored && run.pose_refinements.len() != run.poses.len())
    {
        return Err("canonical results need one grid record per rescored pose".into());
    }
    let scorer = &sh.scorer;
    let grid_precision = sh.grid_precision;
    let rescored = sh.rescored;
    // One request-identity path for every outcome: the common resolved inputs
    // plus the seed. A run record that disagrees with them is a publication
    // invariant violation, never a second identity.
    let request_digest = sh.request_digest(operation, inputs, run.seed)?;
    if !sh.matches_run_inputs(run)
        || sh.request_digest(operation, &RequestInputs::from_run(run), run.seed)? != request_digest
    {
        return Err(format!(
            "canonical request identity drift for seed {}: run record disagrees with the resolved request",
            run.seed
        )
        .into());
    }
    let execution = execution_identity(&run.backend, run.cuda_execution.as_ref(), &run.rng_policy)?;

    let attempt = rs::attempt_id(task_id, prior.len() as u64);
    let scope_id = format!("{task_id}/final");
    let mut poses = Vec::with_capacity(run.poses.len());
    let mut direction = None;
    for (index, p) in run.poses.iter().enumerate() {
        if p.rank != index + 1 || !p.feasible {
            return Err("canonical results need contiguous ranks and feasible final poses".into());
        }
        let candidate = p.candidate_id as u64;
        let pose_id = rs::pose_id(run_id, task_id, &attempt, candidate, CoordinateStage::Final)?;
        let s = &p.score;
        direction = Some(s.direction);
        let final_mode = match s.evaluation_mode {
            fd_scoring::EvaluationMode::Grid => Mode::Grid,
            fd_scoring::EvaluationMode::Direct => Mode::Direct,
        };
        let mut evaluations = Vec::new();
        if rescored {
            let g = &run.pose_refinements[index];
            evaluations.push(scorer.evaluation(
                ScoreStage::Search,
                Mode::Grid,
                grid_precision,
                &pose_id,
                s.direction,
                (None, g.grid_reported_score, g.search_score),
                vec![
                    ScoreComponent::measured("inter", "kcal/mol", g.grid_intermolecular)?,
                    ScoreComponent::measured("intra", "kcal/mol", g.grid_intramolecular)?,
                ],
            ));
        }
        let (stage, precision) = if rescored {
            (ScoreStage::DirectRescored, Precision::Fp64)
        } else {
            (ScoreStage::Final, grid_precision)
        };
        evaluations.push(scorer.evaluation(
            stage,
            final_mode,
            precision,
            &pose_id,
            s.direction,
            (
                Some(s.search_objective),
                s.reported_score,
                s.search_objective,
            ),
            scorer.components(s)?,
        ));
        let designated = evaluations.len() - 1;
        let group = rs::comparison_group_id(&evaluations[designated], &sh.ligand_state, &sh.frame)?;
        poses.push(PoseRow {
            record: PoseRecord {
                pose_id,
                task_id: task_id.into(),
                attempt_id: attempt.clone(),
                candidate_id: candidate,
                parent: None,
                role: PoseRole::Final,
                stage: CoordinateStage::Final,
                ligand_conformer_id: sh.ligand.conformer_id.clone(),
                receptor_conformer_id: sh.receptor.conformer_id.clone(),
                frame_id: sh.frame.clone(),
                atom_count: sh.ligand.atom_count,
                coordinates_xyz: p.coords.iter().flat_map(|c| [c.x, c.y, c.z]).collect(),
                rank: Some(p.rank as u64),
                rank_scope_id: Some(scope_id.clone()),
                source_rank: None,
                evaluations,
                designated_evaluation: Some(designated),
                valid: true,
                validity_status: "ok".into(),
            },
            comparison_group_id: Some(group),
        });
    }

    let status = match run.status {
        RunStatus::Completed => TaskStatus::Completed,
        RunStatus::NoValidPose => TaskStatus::NoValidPose,
    };
    let work = (run.effort.total_evaluations as u64)
        .checked_add(run.direct_refine_evaluations as u64)
        .ok_or("evaluation count overflow")?;
    let rank_scopes = match (poses.first(), direction) {
        (Some(first), Some(direction)) => {
            let designated = first.record.designated_evaluation.unwrap_or(0);
            vec![RankScope {
                scope_id,
                kind: RankScopeKind::TaskFinal,
                comparison_group_id: first.comparison_group_id.clone().unwrap_or_default(),
                final_stage: first.record.evaluations[designated].stage,
                direction,
                tie_policy: TiePolicy::StableOrdinal,
                primary: true,
            }]
        }
        _ => Vec::new(),
    };
    let mut attempts = prior_attempts(task_id, prior);
    attempts.push(AttemptRecord {
        attempt_id: attempt,
        retry_ordinal: prior.len() as u64,
        status: AttemptStatus::Succeeded,
        spent_evaluations: Some(work),
        execution_identity_id: Some(execution.clone()),
    });
    let mut task = TaskRow::new(TaskRecord {
        task_id: task_id.into(),
        run_id: run_id.into(),
        logical_ordinal: ordinal,
        operation,
        request_digest,
        execution_identity_id: Some(execution),
        status,
        error_code: None,
        requested_modes: run.effort.num_modes_requested as u64,
        retained_count: poses.len() as u64,
        work_evaluations: attempts_work(&attempts),
        attempts,
        rank_scopes,
    });
    task.input_ligand_ref = Some(sh.input_ligand_ref.clone());
    task.input_receptor_refs = vec![sh.input_receptor_ref.clone()];
    Ok((task, poses))
}

pub(super) fn write(
    path: &Path,
    run: &RunManifestInput,
    profile_tag: &str,
    rec: CanonicalSource<'_>,
    lig: CanonicalSource<'_>,
) -> Result<()> {
    let run_id = publication::random_id()?;
    let inputs = RequestInputs::from_run(run);
    let sh = Shared::new(&inputs, profile_tag, rec, lig)?;
    let (task, poses) = run_task(&sh, &inputs, run, &run_id, TASK, 0, Operation::Dock, &[])?;
    let chunk = sh.chunk(vec![task], poses);
    canonical::write(path, &run_id, &chunk)
}

/// Rows of one finalized screen task: the shared per-task path of a dock run
/// with the caller's task id and ordinal. Molecule and conformer rows repeat
/// across tasks; the screen collector deduplicates them by content identity.
#[allow(clippy::too_many_arguments)]
pub(super) fn task_chunk(
    run_id: &str,
    task_id: &str,
    ordinal: u64,
    prior: &[Option<u64>],
    run: &RunManifestInput,
    profile_tag: &str,
    rec: CanonicalSource<'_>,
    lig: CanonicalSource<'_>,
) -> Result<Chunk> {
    let inputs = RequestInputs::from_run(run);
    let sh = Shared::new(&inputs, profile_tag, rec, lig)?;
    let (task, poses) = run_task(
        &sh,
        &inputs,
        run,
        run_id,
        task_id,
        ordinal,
        Operation::Screen,
        prior,
    )?;
    Ok(sh.chunk(vec![task], poses))
}

/// A requested seed whose run produced no final run record.
pub(crate) struct FailedSeed {
    pub seed: u64,
    pub message: String,
    /// Total evaluations spent, `None` when the failed run cannot bound them.
    pub spent_evaluations: Option<u64>,
}

/// Terminal outcome of one requested seed, in the original seed order.
pub(crate) enum SeedTerminal {
    /// Finalized run record: completed, or no valid pose.
    Run(Box<RunManifestInput>),
    /// Execution failure without a run record. No observed execution identity
    /// is recorded because none was observed for this seed.
    Failed(FailedSeed),
}

const MAX_ERROR_MESSAGE_CHARS: usize = 512;

/// Publish one canonical dataset with one terminal task per requested seed.
/// Ranks are per task (`task-N-seed-S/final`); seeds are never pooled. Finalized
/// seeds use their own run record; failed seeds use the common resolved request
/// `inputs` plus their seed, so an all-failed dataset is still publishable.
pub(super) fn write_multiseed(
    path: &Path,
    inputs: &RequestInputs,
    profile_tag: &str,
    rec: CanonicalSource<'_>,
    lig: CanonicalSource<'_>,
    terminals: &[SeedTerminal],
) -> Result<()> {
    if terminals.is_empty() {
        return Err("canonical multi-seed results need at least one seed".into());
    }
    let run_id = publication::random_id()?;
    let sh = Shared::new(inputs, profile_tag, rec, lig)?;
    let mut tasks = Vec::with_capacity(terminals.len());
    let mut poses = Vec::new();
    for (ordinal, terminal) in terminals.iter().enumerate() {
        let ordinal = ordinal as u64;
        match terminal {
            SeedTerminal::Run(run) => {
                let task_id = format!("task-{ordinal}-seed-{}", run.seed);
                let (task, task_poses) = run_task(
                    &sh,
                    inputs,
                    run,
                    &run_id,
                    &task_id,
                    ordinal,
                    Operation::Dock,
                    &[],
                )?;
                tasks.push(task);
                poses.extend(task_poses);
            }
            SeedTerminal::Failed(failed) => {
                let task_id = format!("task-{ordinal}-seed-{}", failed.seed);
                let attempt = rs::attempt_id(&task_id, 0);
                let message: String = failed
                    .message
                    .chars()
                    .take(MAX_ERROR_MESSAGE_CHARS)
                    .collect();
                let mut task = TaskRow::new(TaskRecord {
                    task_id,
                    run_id: run_id.clone(),
                    logical_ordinal: ordinal,
                    operation: Operation::Dock,
                    request_digest: sh.request_digest(Operation::Dock, inputs, failed.seed)?,
                    execution_identity_id: None,
                    status: TaskStatus::ExecutionFailed,
                    error_code: Some("seed_execution_failed".into()),
                    requested_modes: inputs.num_modes as u64,
                    retained_count: 0,
                    work_evaluations: failed.spent_evaluations,
                    attempts: vec![AttemptRecord {
                        attempt_id: attempt,
                        retry_ordinal: 0,
                        status: AttemptStatus::Failed,
                        spent_evaluations: failed.spent_evaluations,
                        execution_identity_id: None,
                    }],
                    rank_scopes: Vec::new(),
                });
                task.error_message = (!message.is_empty()).then_some(message);
                task.input_ligand_ref = Some(sh.input_ligand_ref.clone());
                task.input_receptor_refs = vec![sh.input_receptor_ref.clone()];
                tasks.push(task);
            }
        }
    }
    let chunk = sh.chunk(tasks, poses);
    canonical::write(path, &run_id, &chunk)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Removes only the directory this invocation created, also on panic.
    struct OwnedScratch(std::path::PathBuf);

    impl OwnedScratch {
        fn new(tag: &str) -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            for _ in 0..64 {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                let root = std::env::temp_dir().join(format!(
                    "fd-canon-{tag}-{}-{nanos}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                ));
                let mut builder = fs::DirBuilder::new();
                #[cfg(unix)]
                std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
                match builder.create(&root) {
                    Ok(()) => return Self(root),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(e) => panic!("cannot create scratch directory: {e}"),
                }
            }
            panic!("no unused scratch directory name");
        }
    }

    impl Drop for OwnedScratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn inputs() -> RequestInputs {
        RequestInputs {
            backend: "cpu".into(),
            scoring_profile: "vina".into(),
            optimizer: "opt00".into(),
            search_strategy: "mc-chains@1".into(),
            search_execution: "host-mc".into(),
            refine_direct: "none".into(),
            rmsd_metric: "direct".into(),
            rmsd_cutoff_angstrom: 2.0,
            mc_temperature_kcal_mol: 1.2,
            resolved_mc_steps: 2,
            local_max_evaluations: 48,
            num_modes: 2,
            chains_requested: 2,
            spacing_angstrom: 1.0,
            search_box: fd_scoring::SearchBox::new(
                fd_core::Vec3::ZERO,
                fd_core::Vec3::new(10.0, 10.0, 10.0),
            )
            .unwrap(),
            opt_ins: crate::manifest::SearchOptInSummary::default(),
        }
    }

    fn failed(seed: u64, spent: Option<u64>) -> SeedTerminal {
        SeedTerminal::Failed(FailedSeed {
            seed,
            message: format!("shared evaluator failed for {seed}"),
            spent_evaluations: spent,
        })
    }

    pub(in crate::result_dataset) fn load_fixture_pair() -> (
        (PreparedSnapshot, VerifiedInput),
        (PreparedSnapshot, VerifiedInput),
    ) {
        let fixtures =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let load = |name: &str| {
            let snap = fd_chem::molecule::load_prepared_files(&fixtures.join(name)).unwrap();
            let verified = VerifiedInput::from_snapshot(&snap);
            (snap, verified)
        };
        (load("receptor.fdmol"), load("ligand.fdmol"))
    }

    fn publish(dir: &Path, terminals: &[SeedTerminal]) -> Chunk {
        let ((rec, rec_ver), (lig, lig_ver)) = load_fixture_pair();
        write_multiseed(
            dir,
            &inputs(),
            "vina",
            (&rec.molecule, &rec.manifest_bytes, &rec_ver),
            (&lig.molecule, &lig.manifest_bytes, &lig_ver),
            terminals,
        )
        .unwrap();
        super::canonical::read(reader::open(dir).unwrap()).unwrap()
    }

    #[test]
    fn all_failed_seeds_publish_one_terminal_task_each_without_poses() {
        let scratch = OwnedScratch::new("multi-fail");
        let root = &scratch.0;
        let terminals = [failed(9, Some(0)), failed(2, None), failed(5, Some(7))];
        let first = publish(&root.join("a"), &terminals);
        let second = publish(&root.join("b"), &terminals);

        assert!(first.poses.is_empty());
        let ids: Vec<_> = first
            .tasks
            .iter()
            .map(|t| t.record.task_id.as_str())
            .collect();
        assert_eq!(ids, ["task-0-seed-9", "task-1-seed-2", "task-2-seed-5"]);
        let ordinals: Vec<_> = first
            .tasks
            .iter()
            .map(|t| t.record.logical_ordinal)
            .collect();
        assert_eq!(ordinals, [0, 1, 2]);
        assert!(first
            .tasks
            .iter()
            .all(|t| t.record.status == TaskStatus::ExecutionFailed
                && t.record.retained_count == 0
                && t.record.execution_identity_id.is_none()
                && t.record.attempts.len() == 1
                && t.record.attempts[0].execution_identity_id.is_none()
                && t.record.rank_scopes.is_empty()));
        // Known zero stays zero; unknown effort stays unknown.
        let work: Vec<_> = first
            .tasks
            .iter()
            .map(|t| t.record.work_evaluations)
            .collect();
        assert_eq!(work, [Some(0), None, Some(7)]);
        let digests: Vec<_> = first
            .tasks
            .iter()
            .map(|t| &t.record.request_digest)
            .collect();
        assert_eq!(
            digests
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            3
        );
        // The request identity is deterministic across independent publications.
        let again: Vec<_> = second
            .tasks
            .iter()
            .map(|t| &t.record.request_digest)
            .collect();
        assert_eq!(digests, again);
        assert_eq!(first.molecules.len(), 2);
        assert_eq!(first.conformers.len(), 2);
    }

    pub(in crate::result_dataset) fn run_record(
        seed: u64,
        atoms: usize,
        poses: usize,
    ) -> RunManifestInput {
        use crate::manifest::{
            EffortSummary, MoleculeInputSummary, SearchOptInSummary, TimingSummaryMs,
        };
        use crate::writer::PoseOutputRecord;
        let ((rec, _), (lig, _)) = load_fixture_pair();
        assert_eq!(lig.molecule.atoms.len(), atoms);
        let rec_summary = MoleculeInputSummary::from_prepared(
            "receptor.fdmol",
            &rec.manifest_bytes,
            &rec.molecule,
            1,
        );
        let lig_summary = MoleculeInputSummary::from_prepared(
            "ligand.fdmol",
            &lig.manifest_bytes,
            &lig.molecule,
            1,
        );
        let pose = |rank: usize| PoseOutputRecord {
            rank,
            candidate_id: rank - 1,
            chain_id: 0,
            proposal_index: 0,
            coords: (0..atoms)
                .map(|i| fd_core::Vec3::new(i as f64, rank as f64, 0.0))
                .collect(),
            score: fd_scoring::ReportedScore {
                intermolecular: -5.0,
                intramolecular: 0.0,
                intramolecular_reference: 0.0,
                box_penalty: 0.0,
                constraint_penalty: 0.0,
                search_objective: -5.0 + rank as f64,
                vina_effective_torsions: 0.0,
                active_torsion_count: 0,
                reported_torsdof: Some(0),
                rotational_weight: 0.0,
                conformational_divisor: 1.0,
                reported_score: -5.0 + rank as f64,
                direction: ScoreDirection::LowerIsBetter,
                evaluation_mode: fd_scoring::EvaluationMode::Grid,
            },
            rmsd_from_best: 0.0,
            max_box_violation: 0.0,
            feasible: true,
        };
        let i = inputs();
        RunManifestInput {
            refine_profile: None,
            status: if poses == 0 {
                RunStatus::NoValidPose
            } else {
                RunStatus::Completed
            },
            exit_code: 0,
            backend: i.backend,
            cpu_budget: None,
            cuda_kernels: None,
            cuda_mapping: None,
            search_execution: i.search_execution,
            search_strategy: i.search_strategy,
            search_strategy_budget: None,
            rmsd_metric: i.rmsd_metric,
            rmsd_metric_name: "direct-atom-order-rmsd".to_owned(),
            rmsd_metric_exact: true,
            rmsd_automorphism_count: 1,
            rmsd_symmetry_fallback: None,
            rng_policy: "pcg64-host-v1".to_owned(),
            optimizer: i.optimizer,
            scoring_profile: i.scoring_profile,
            refine_direct: i.refine_direct,
            refine_selection: None,
            opt_ins: SearchOptInSummary::default(),
            grid_cache: "not-applicable".to_owned(),
            seed,
            spacing_angstrom: i.spacing_angstrom,
            grid_nodes: [4, 4, 4],
            search_box: i.search_box,
            box_source: "box.json".to_owned(),
            resolved_mc_steps: i.resolved_mc_steps,
            local_max_evaluations: i.local_max_evaluations,
            rmsd_cutoff_angstrom: i.rmsd_cutoff_angstrom,
            mc_temperature_kcal_mol: i.mc_temperature_kcal_mol,
            receptor: rec_summary,
            ligand: lig_summary,
            effort: EffortSummary {
                chains_requested: i.chains_requested,
                chains_completed: i.chains_requested,
                mc_proposals_requested: 4,
                mc_proposals_completed: 4,
                total_evaluations: 100 + seed as usize,
                energy_only_evaluations: 0,
                total_local_solves: 4,
                converged_local_solves: 4,
                truncated_local_solves: 0,
                failed_local_solves: 0,
                feasible_candidates_observed: poses,
                num_modes_requested: i.num_modes,
                num_modes_written: poses,
            },
            direct_refine_evaluations: 0,
            timing_ms: TimingSummaryMs {
                grid_build_ms: 0.0,
                search_ms: 0.0,
                write_ms: 0.0,
                total_ms: 0.0,
            },
            refine_direct_ms: 0.0,
            cuda_execution: None,
            poses: (1..=poses).map(pose).collect(),
            pose_geometry: None,
            pose_refinements: Vec::new(),
            artifacts: Vec::new(),
            diagnostics: None,
        }
    }

    fn ligand_atoms() -> usize {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes/3ptb/ligand.fdmol");
        fd_chem::load_prepared_molecule(&path).unwrap().atoms.len()
    }

    #[test]
    fn mixed_completed_empty_and_failed_seeds_keep_order_ranks_and_one_identity_path() {
        let atoms = ligand_atoms();
        let scratch = OwnedScratch::new("multi-mixed");
        let root = &scratch.0;
        let mixed = [
            SeedTerminal::Run(Box::new(run_record(7, atoms, 2))),
            failed(3, Some(0)),
            SeedTerminal::Run(Box::new(run_record(11, atoms, 0))),
            failed(5, None),
            SeedTerminal::Run(Box::new(run_record(13, atoms, 1))),
        ];
        let mixed_out = publish(&root.join("mixed"), &mixed);
        // The same seeds and configuration with every outcome failed.
        let all_failed: Vec<_> = [7, 3, 11, 5, 13].map(|s| failed(s, None)).into();
        let failed_out = publish(&root.join("failed"), &all_failed);

        let t = &mixed_out.tasks;
        let ids: Vec<_> = t.iter().map(|t| t.record.task_id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "task-0-seed-7",
                "task-1-seed-3",
                "task-2-seed-11",
                "task-3-seed-5",
                "task-4-seed-13"
            ]
        );
        let status: Vec<_> = t.iter().map(|t| t.record.status).collect();
        assert_eq!(
            status,
            [
                TaskStatus::Completed,
                TaskStatus::ExecutionFailed,
                TaskStatus::NoValidPose,
                TaskStatus::ExecutionFailed,
                TaskStatus::Completed
            ]
        );
        // Known effort is exact (including a known zero); unknown stays unknown.
        let work: Vec<_> = t.iter().map(|t| t.record.work_evaluations).collect();
        assert_eq!(work, [Some(107), Some(0), Some(111), None, Some(113)]);
        // Observed execution only where a run was observed.
        let observed: Vec<_> = t
            .iter()
            .map(|t| t.record.execution_identity_id.is_some())
            .collect();
        assert_eq!(observed, [true, false, true, false, true]);
        // Hard-refined coordinates only for successes, with per-task ranks.
        let per_task = |id: &str| -> Vec<_> {
            mixed_out
                .poses
                .iter()
                .filter(|p| p.record.task_id == id)
                .collect()
        };
        assert_eq!(per_task("task-0-seed-7").len(), 2);
        assert_eq!(per_task("task-4-seed-13").len(), 1);
        for id in ["task-1-seed-3", "task-2-seed-11", "task-3-seed-5"] {
            assert!(per_task(id).is_empty(), "{id}");
        }
        for (id, n) in [("task-0-seed-7", 2), ("task-4-seed-13", 1)] {
            let ranks: Vec<_> = per_task(id).iter().map(|p| p.record.rank).collect();
            assert_eq!(ranks, (1..=n).map(Some).collect::<Vec<_>>());
            assert!(per_task(id)
                .iter()
                .all(
                    |p| p.record.rank_scope_id.as_deref() == Some(&format!("{id}/final"))
                        && p.record.atom_count as usize == atoms
                        && p.record.coordinates_xyz.len() == 3 * atoms
                ));
        }
        // The request digest depends only on seed and configuration, never on
        // whether the seed finalized, failed or found no pose.
        let digests = |c: &Chunk| -> Vec<_> {
            c.tasks
                .iter()
                .map(|t| t.record.request_digest.clone())
                .collect()
        };
        assert_eq!(digests(&mixed_out), digests(&failed_out));
    }

    #[test]
    fn request_digest_binds_both_starting_conformers_and_verified_input_digests() {
        let ((rec, rec_ver), (lig, lig_ver)) = load_fixture_pair();
        let req = inputs();
        let base_sh = Shared::new(
            &req,
            "vina",
            (&rec.molecule, &rec.manifest_bytes, &rec_ver),
            (&lig.molecule, &lig.manifest_bytes, &lig_ver),
        )
        .unwrap();
        let base_digest = base_sh.request_digest(Operation::Screen, &req, 7).unwrap();

        // 1. Shifting starting ligand or receptor coordinates while keeping
        //    verified input digests unchanged changes `conformer_id` and `request_digest`.
        let mut shifted_lig = lig.molecule.clone();
        shifted_lig.atoms[0].raw.position_angstrom.x += 0.25;
        let lig_sh = Shared::new(
            &req,
            "vina",
            (&rec.molecule, &rec.manifest_bytes, &rec_ver),
            (&shifted_lig, &lig.manifest_bytes, &lig_ver),
        )
        .unwrap();
        assert_eq!(
            lig_sh.ligand_prepared_digest,
            base_sh.ligand_prepared_digest
        );
        assert_ne!(lig_sh.ligand.conformer_id, base_sh.ligand.conformer_id);
        assert_ne!(
            lig_sh.request_digest(Operation::Screen, &req, 7).unwrap(),
            base_digest
        );

        let mut shifted_rec = rec.molecule.clone();
        shifted_rec.atoms[0].raw.position_angstrom.y += 0.25;
        let rec_sh = Shared::new(
            &req,
            "vina",
            (&shifted_rec, &rec.manifest_bytes, &rec_ver),
            (&lig.molecule, &lig.manifest_bytes, &lig_ver),
        )
        .unwrap();
        assert_eq!(
            rec_sh.receptor_prepared_digest,
            base_sh.receptor_prepared_digest
        );
        assert_ne!(rec_sh.receptor.conformer_id, base_sh.receptor.conformer_id);
        assert_ne!(
            rec_sh.request_digest(Operation::Screen, &req, 7).unwrap(),
            base_digest
        );

        // 2. Trailing PDBQT padding under an identical checksum-free fdmol keeps
        //    identical conformer IDs while changing the verified input digest
        //    (and `input_sha256` RNG stream), so `request_digest` must also differ.
        let checksum_free_manifest: Vec<u8> = std::str::from_utf8(&lig.manifest_bytes)
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with("input_sha256 "))
            .flat_map(|l| [l, "\n"])
            .collect::<String>()
            .into_bytes();
        let unpadded_lig = PreparedSnapshot {
            molecule: lig.molecule.clone(),
            manifest_bytes: checksum_free_manifest.clone(),
            pdbqt_bytes: lig.pdbqt_bytes.clone(),
        };
        let unpadded_ver = VerifiedInput::from_snapshot(&unpadded_lig);

        let mut padded_pdbqt = lig.pdbqt_bytes.clone();
        padded_pdbqt.extend_from_slice(b"   \n");
        let mut padded_mol = lig.molecule.clone();
        padded_mol.provenance.input_sha256 = sha256_hex(&padded_pdbqt);
        let padded_snap = PreparedSnapshot {
            molecule: padded_mol,
            manifest_bytes: checksum_free_manifest,
            pdbqt_bytes: padded_pdbqt,
        };
        let padded_ver = VerifiedInput::from_snapshot(&padded_snap);

        let unpadded_sh = Shared::new(
            &req,
            "vina",
            (&rec.molecule, &rec.manifest_bytes, &rec_ver),
            (
                &unpadded_lig.molecule,
                &unpadded_lig.manifest_bytes,
                &unpadded_ver,
            ),
        )
        .unwrap();
        let padded_sh = Shared::new(
            &req,
            "vina",
            (&rec.molecule, &rec.manifest_bytes, &rec_ver),
            (
                &padded_snap.molecule,
                &padded_snap.manifest_bytes,
                &padded_ver,
            ),
        )
        .unwrap();
        assert_eq!(
            unpadded_sh.ligand.conformer_id,
            padded_sh.ligand.conformer_id
        );
        assert_ne!(
            unpadded_sh.ligand_prepared_digest,
            padded_sh.ligand_prepared_digest
        );
        assert_ne!(
            unpadded_sh
                .request_digest(Operation::Screen, &req, 7)
                .unwrap(),
            padded_sh
                .request_digest(Operation::Screen, &req, 7)
                .unwrap()
        );

        // 3. Mismatched `VerifiedInput` or drifted `RunManifestInput` fails closed.
        assert!(Shared::new(
            &req,
            "vina",
            (&rec.molecule, &rec.manifest_bytes, &rec_ver),
            (
                &unpadded_lig.molecule,
                &unpadded_lig.manifest_bytes,
                &padded_ver
            ),
        )
        .is_err());

        let mut drifted = run_record(7, lig.molecule.atoms.len(), 1);
        drifted.ligand.pdbqt_sha256 = "0".repeat(64);
        assert!(run_task(
            &base_sh,
            &req,
            &drifted,
            "run-0",
            "t-0",
            0,
            Operation::Dock,
            &[]
        )
        .is_err());
    }
}
