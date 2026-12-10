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

struct Scorer<'a> {
    profile: &'a str,
    version: &'a str,
    digest: String,
}

impl Scorer<'_> {
    fn components(&self, s: &fd_scoring::ReportedScore) -> Result<Vec<ScoreComponent>> {
        let measured = |id: &str, value: f64| {
            let unit = rs::expected_term_unit(self.profile, id)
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
            profile_id: self.profile.to_owned(),
            profile_version: self.version.to_owned(),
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

pub(super) fn write(
    path: &Path,
    run: &RunManifestInput,
    profile_tag: &str,
    rec: (&PreparedMolecule, &[u8]),
    lig: (&PreparedMolecule, &[u8]),
) -> Result<()> {
    let run_id = publication::random_id()?;
    let frame = format!("receptor-frame:{}", rec.0.provenance.input_sha256);
    let receptor_row = molecule(rec.0, rec.1)?;
    let ligand_row = molecule(lig.0, lig.1)?;
    let receptor = conformer(&receptor_row, rec.0, &frame)?;
    let ligand = conformer(&ligand_row, lig.0, &frame)?;
    let ligand_state = ligand_row.identity.chemical_state_id.clone();

    let cuda = run.backend == "cuda";
    let grid_precision = if cuda {
        Precision::Fp32
    } else {
        Precision::Fp64
    };
    let rescored = match run.refine_direct.as_str() {
        "none" => false,
        "rescore" => true,
        other => {
            return Err(format!("canonical results do not support --refine-direct {other}").into())
        }
    };
    if run.refine_profile.is_some() || (rescored && run.pose_refinements.len() != run.poses.len()) {
        return Err("canonical results need one grid record per rescored pose".into());
    }
    let profile = run.scoring_profile.as_str();
    let scorer = Scorer {
        profile,
        version: profile_tag,
        digest: format!("sha256:{}", sha256_hex(profile_tag.as_bytes())),
    };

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
    put("num_modes", run.effort.num_modes_requested.to_string());
    put("chains_requested", run.effort.chains_requested.to_string());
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
    let request_digest = rs::request_digest(&RequestIdentity {
        operation: Operation::Dock,
        scorer: ScorerIdentity {
            profile_id: profile.to_owned(),
            profile_version: scorer.version.to_owned(),
            parameter_digest: scorer.digest.clone(),
            evaluation_mode: Mode::Grid,
            requested_precision: grid_precision,
        },
        seed: Some(run.seed),
        input_ligand_id: ligand_row.molecule_id.clone(),
        input_receptor_ids: vec![receptor_row.molecule_id.clone()],
        policy,
    })?;
    let execution = rs::execution_identity(&rs::ObservedExecution {
        backend: run.backend.clone(),
        device_name: run.cuda_execution.as_ref().map(|c| c.device_name.clone()),
        driver_version: run
            .cuda_execution
            .as_ref()
            .map(|c| c.driver_version.to_string()),
        kernel_digest: cuda.then(fd_cuda::grid_ptx_sha256),
        binary_version: env!("CARGO_PKG_VERSION").to_owned(),
        observed_precision: grid_precision,
        rng_policy: run.rng_policy.clone(),
    })?;

    let attempt = rs::attempt_id(TASK, 0);
    let scope_id = format!("{TASK}/final");
    let mut poses = Vec::with_capacity(run.poses.len());
    let mut direction = None;
    for (index, p) in run.poses.iter().enumerate() {
        if p.rank != index + 1 || !p.feasible {
            return Err("canonical results need contiguous ranks and feasible final poses".into());
        }
        let candidate = p.candidate_id as u64;
        let pose_id = rs::pose_id(&run_id, TASK, &attempt, candidate, CoordinateStage::Final)?;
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
        let group = rs::comparison_group_id(&evaluations[designated], &ligand_state, &frame)?;
        poses.push(PoseRow {
            record: PoseRecord {
                pose_id,
                task_id: TASK.into(),
                attempt_id: attempt.clone(),
                candidate_id: candidate,
                parent: None,
                role: PoseRole::Final,
                stage: CoordinateStage::Final,
                ligand_conformer_id: ligand.conformer_id.clone(),
                receptor_conformer_id: receptor.conformer_id.clone(),
                frame_id: frame.clone(),
                atom_count: ligand.atom_count,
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
    let mut task = TaskRow::new(TaskRecord {
        task_id: TASK.into(),
        run_id: run_id.clone(),
        logical_ordinal: 0,
        operation: Operation::Dock,
        request_digest,
        execution_identity_id: Some(execution.clone()),
        status,
        error_code: None,
        requested_modes: run.effort.num_modes_requested as u64,
        retained_count: poses.len() as u64,
        work_evaluations: Some(work),
        attempts: vec![AttemptRecord {
            attempt_id: attempt,
            retry_ordinal: 0,
            status: AttemptStatus::Succeeded,
            spent_evaluations: Some(work),
            execution_identity_id: Some(execution),
        }],
        rank_scopes,
    });
    task.input_ligand_ref = Some(lig.0.provenance.molecule_id.clone());
    task.input_receptor_refs = vec![rec.0.provenance.molecule_id.clone()];

    let chunk = Chunk {
        molecules: vec![receptor_row, ligand_row],
        conformers: vec![receptor, ligand],
        tasks: vec![task],
        poses,
    };
    canonical::write(path, &run_id, &chunk)
}
