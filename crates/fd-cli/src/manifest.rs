//! Run-directory artifact writers (`manifest.json` and `scores.tsv`) with
//! strict finiteness checks, overwrite protection, and atomic staging.

use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::Path;

use fd_chem::{sha256_hex, PreparedMolecule};
use fd_core::Vec3;
use fd_scoring::{
    CpuThreadBudget, EvaluationMode, SearchBox, VinaPairScorer, VINA_ROTATIONAL_WEIGHT,
};

use crate::writer::{bond_source_label, hydrogen_policy_label, PoseOutputRecord};

mod build_receipt;

pub const RUN_MANIFEST_SCHEMA: &str = "fd-dock-run-v1";
pub(crate) const RESIDENT_MC_EXECUTION: &str = "resident-mc";
pub(crate) const STERIC_RE8: &str = "experimental-steric-cooperative-re8-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunStatus {
    Completed,
    NoValidPose,
}

impl RunStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::NoValidPose => "no_valid_pose",
        }
    }
}

#[derive(Clone, Debug)]
pub struct MoleculeInputSummary {
    pub fdmol_path: String,
    pub fdmol_sha256: String,
    pub pdbqt_sha256: String,
    pub molecule_id: String,
    pub typing_policy: String,
    pub hydrogen_policy: &'static str,
    pub bond_source: &'static str,
    pub atom_count: usize,
    pub xs_site_count: usize,
    pub active_torsion_count: usize,
    pub reported_torsdof: Option<usize>,
    pub vina_effective_torsions: f64,
}

impl MoleculeInputSummary {
    pub fn from_prepared(
        fdmol_path: &str,
        fdmol_bytes: &[u8],
        mol: &PreparedMolecule,
        xs_site_count: usize,
    ) -> Self {
        Self {
            fdmol_path: fdmol_path.to_owned(),
            fdmol_sha256: sha256_hex(fdmol_bytes),
            pdbqt_sha256: mol.provenance.input_sha256.clone(),
            molecule_id: mol.provenance.molecule_id.clone(),
            typing_policy: mol.provenance.typing_policy.clone(),
            hydrogen_policy: hydrogen_policy_label(mol.provenance.hydrogen_policy),
            bond_source: bond_source_label(mol.provenance.bond_source),
            atom_count: mol.atoms.len(),
            xs_site_count,
            active_torsion_count: mol.active_torsion_count,
            reported_torsdof: mol.reported_torsdof,
            vina_effective_torsions: mol.vina_effective_torsions,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EffortSummary {
    pub chains_requested: usize,
    pub chains_completed: usize,
    pub mc_proposals_requested: usize,
    pub mc_proposals_completed: usize,
    pub total_evaluations: usize,
    pub energy_only_evaluations: usize,
    pub total_local_solves: usize,
    pub converged_local_solves: usize,
    pub truncated_local_solves: usize,
    pub failed_local_solves: usize,
    pub feasible_candidates_observed: usize,
    pub num_modes_requested: usize,
    pub num_modes_written: usize,
}

#[derive(Clone, Debug)]
pub struct TimingSummaryMs {
    pub grid_build_ms: f64,
    pub search_ms: f64,
    pub write_ms: f64,
    pub total_ms: f64,
}

/// Work and wall time of the empirical stage, kept apart from search and
/// direct refinement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmpiricalStageSummary {
    pub evaluations: usize,
    pub ms: f64,
}

#[derive(Clone, Debug)]
pub struct ArtifactRecord {
    pub name: String,
    pub path: String,
    pub format: String,
    pub sha256: String,
    pub bytes: usize,
}

#[derive(Clone, Debug)]
pub struct CudaExecutionSummary {
    pub device_ordinal: i32,
    pub device_name: String,
    pub driver_version: i32,
    pub compute_capability: (i32, i32),
    pub ptx_source: String,
    pub kernel_mapping: String,
    pub batches_executed: usize,
    /// Host-to-device transfer of receptor sites and header for the grid build.
    pub grid_upload_ms: f64,
    /// Device grid-build kernel time (event-timed).
    pub grid_kernel_ms: f64,
    /// Read-back used to reject nonfinite device grid values.
    pub grid_validate_dtoh_ms: f64,
    pub htod_ms: f64,
    pub kernel_ms: f64,
    pub dtoh_ms: f64,
}

/// Aggregate `fd_optim::rmsd::validate_pose_geometry` result over the written
/// poses (all ligand atoms, bonded pairs from the prepared graph, reference
/// bond lengths from the input coordinates). Search-box feasibility is reported
/// per pose elsewhere because the box penalizes XS sites only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseGeometrySummary {
    pub poses_checked: usize,
    pub poses_valid: usize,
    pub all_finite: bool,
    pub min_pair_distance_angstrom: Option<f64>,
    pub max_bond_deviation_angstrom: Option<f64>,
    pub violation_count: usize,
    pub min_interatomic_distance_angstrom: f64,
    pub bond_length_tolerance_angstrom: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseRefinementRecord {
    pub direct_intermolecular: f64,
    pub direct_intramolecular: f64,
    pub direct_reported_score: f64,
    pub grid_intermolecular: f64,
    pub grid_intramolecular: f64,
    pub grid_reported_score: f64,
    /// Grid objective at the original search pose.
    pub search_score: f64,
    /// Direct objective at the same pose, before any local minimization.
    pub direct_pre_score: f64,
    /// Direct objective at the written pose.
    pub direct_post_score: f64,
    /// Direct post-refinement objective minus the direct starting objective.
    pub energy_delta: f64,
    /// Receptor-frame, atom-order heavy-atom RMSD from the starting pose.
    pub refinement_rmsd_delta_angstrom: f64,
}

impl PoseRefinementRecord {
    pub(crate) const COLUMNS: [&'static str; 11] = [
        "direct_intermolecular",
        "direct_intramolecular",
        "direct_reported_score",
        "grid_intermolecular",
        "grid_intramolecular",
        "grid_reported_score",
        "search_score",
        "direct_pre_score",
        "direct_post_score",
        "energy_delta",
        "refinement_rmsd_delta_angstrom",
    ];

    fn fields(&self) -> impl Iterator<Item = (&'static str, f64)> + '_ {
        Self::COLUMNS.into_iter().zip(self.values())
    }

    pub(crate) fn values(&self) -> [f64; 11] {
        [
            self.direct_intermolecular,
            self.direct_intramolecular,
            self.direct_reported_score,
            self.grid_intermolecular,
            self.grid_intramolecular,
            self.grid_reported_score,
            self.search_score,
            self.direct_pre_score,
            self.direct_post_score,
            self.energy_delta,
            self.refinement_rmsd_delta_angstrom,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchStrategyBudget {
    Lga {
        exhaustiveness: usize,
        mc_steps: usize,
        population_size: usize,
        generations: usize,
        elite_count: usize,
        offspring_per_generation: usize,
    },
    Csa {
        exhaustiveness: usize,
        mc_steps: usize,
        bank_size: usize,
        rounds: usize,
        seeds_per_round: usize,
        children_per_seed: usize,
        cutoff_decay_rounds: usize,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct RefinementSelection {
    pub top_k: usize,
    pub rmsd_cutoff_angstrom: f64,
}

/// Successful interval and checkpoint copies only. Grid builds, one-time
/// molecular uploads and hard solves have separate timing boundaries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StericTransfers {
    pub exchange_launches: usize,
    pub device_payload_bytes: u64,
    pub interval_launches: usize,
    pub interval_htod_bytes: u64,
    pub interval_dtoh_bytes: u64,
    pub observation_bytes: u64,
    pub checkpoint_bytes: usize,
    pub checkpoint_copies: u32,
    pub checkpoint_upload_ns: u64,
    pub hard_solve_batches: usize,
    pub device_evaluations: u64,
}

/// Measured cooperative work. Only the resolved recipe and cap enter run identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StericSummary {
    pub diagnostics: fd_optim::StericBankDiagnostics,
    pub accounting: fd_optim::mc_search::SearchAccounting,
    pub repulsion_grid_bytes: usize,
    pub transfers: Option<StericTransfers>,
}

/// Opt-in search features recorded in the manifest. All-default values emit
/// nothing and leave `config_sha256` unchanged.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchOptInSummary {
    pub pose_selection: fd_cli::cpu_runtime::PoseSelectionOptions,
    pub steric_control: bool,
    pub admit_final_current: bool,
    pub device_diversity: bool,
    pub restraint_count: usize,
    pub restraints_sha256: Option<String>,
    /// `random`, `halton`, or `torsion-bank`.
    pub init_sampler: String,
    /// Versioned empirical ranking and reporting policy, absent on the default path.
    pub empirical_policy: Option<String>,
    /// `none` or `diagonal`.
    pub precondition: String,
    /// Requested search cap for CPU MC or explicit CUDA resident MC.
    /// Any direct refinement work is accounted for separately.
    pub search_evaluation_budget: Option<usize>,
    pub cooperative: Option<Box<StericSummary>>,
}

impl Default for SearchOptInSummary {
    fn default() -> Self {
        Self {
            pose_selection: Default::default(),
            steric_control: false,
            admit_final_current: false,
            device_diversity: false,
            restraint_count: 0,
            restraints_sha256: None,
            init_sampler: "random".to_owned(),
            empirical_policy: None,
            precondition: "none".to_owned(),
            search_evaluation_budget: None,
            cooperative: None,
        }
    }
}

impl SearchOptInSummary {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// Direct minimization outcomes before clustering and mode selection.
#[derive(Clone, Copy, Debug, Default)]
pub struct RestraintFilterCounts {
    pub release_rejected: usize,
    pub outside_windows: usize,
    pub inside_windows: usize,
}

#[derive(Clone, Debug)]
pub struct RunManifestInput {
    pub status: RunStatus,
    pub exit_code: u8,
    pub backend: String,
    /// Operational provenance for CPU grid and search workers.
    pub cpu_budget: Option<CpuThreadBudget>,
    pub cuda_kernels: Option<String>,
    pub cuda_mapping: Option<String>,
    pub search_execution: String,
    pub search_strategy: String,
    pub search_strategy_budget: Option<SearchStrategyBudget>,
    pub rmsd_metric: String,
    pub rmsd_metric_name: String,
    pub rmsd_metric_exact: bool,
    pub rmsd_automorphism_count: usize,
    pub rmsd_symmetry_fallback: Option<String>,
    pub rng_policy: String,
    pub optimizer: String,
    /// `vina` or `vinardo`.
    pub scoring_profile: String,
    /// `none`, `rescore`, or `minimize`.
    pub refine_direct: String,
    pub refine_selection: Option<RefinementSelection>,
    pub opt_ins: SearchOptInSummary,
    /// `not-applicable` (single dock), `miss` (grid built for this task) or
    /// `hit` (immutable grid reused from the screening cache).
    pub grid_cache: String,
    pub seed: u64,
    pub spacing_angstrom: f64,
    pub grid_nodes: [usize; 3],
    pub search_box: SearchBox,
    pub box_source: String,
    /// Resolved search budget setting, before accounting for chains or population work.
    pub resolved_mc_steps: usize,
    pub local_max_evaluations: usize,
    pub rmsd_cutoff_angstrom: f64,
    pub mc_temperature_kcal_mol: f64,
    pub receptor: MoleculeInputSummary,
    pub ligand: MoleculeInputSummary,
    pub effort: EffortSummary,
    pub direct_refine_evaluations: usize,
    pub restraint_filter: Option<RestraintFilterCounts>,
    pub timing_ms: TimingSummaryMs,
    pub refine_direct_ms: f64,
    /// Empirical rerank/refine stage; `None` (and omitted from JSON) unless
    /// empirical pose ranking ran.
    pub empirical: Option<EmpiricalStageSummary>,
    pub cuda_execution: Option<CudaExecutionSummary>,
    pub poses: Vec<PoseOutputRecord>,
    /// Additive: omitted from the JSON when `None`.
    pub pose_geometry: Option<PoseGeometrySummary>,
    pub pose_refinements: Vec<PoseRefinementRecord>,
    pub artifacts: Vec<ArtifactRecord>,
    pub diagnostics: Option<String>,
}

#[derive(Debug)]
pub enum ManifestWriteError {
    NonFinite(&'static str),
    InvalidCooperativeReceipt,
    InvalidStericControl,
    InvalidRefinementCount { poses: usize, refinements: usize },
    OutputExists(String),
    LaunchInterface(&'static str),
    Io(io::Error),
}

impl std::fmt::Display for ManifestWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFinite(field) => write!(f, "cannot serialize non-finite {field} to JSON/TSV"),
            Self::InvalidCooperativeReceipt => write!(f, "inconsistent steric cooperative effort receipt"),
            Self::InvalidStericControl => write!(f, "inconsistent CUDA steric control or grid projection"),
            Self::InvalidRefinementCount { poses, refinements } => write!(
                f,
                "pose refinement count {refinements} does not match pose count {poses}"
            ),
            Self::OutputExists(path) => write!(
                f,
                "output file already exists: {path} (pass --overwrite to replace existing run artifacts)"
            ),
            Self::LaunchInterface(why) => {
                write!(f, "cannot identify the bundled PTX launch interface: {why}")
            }
            Self::Io(err) => write!(f, "I/O error writing run artifacts: {err}"),
        }
    }
}

impl std::error::Error for ManifestWriteError {}

impl From<io::Error> for ManifestWriteError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

fn check_finite(value: f64, label: &'static str) -> Result<f64, ManifestWriteError> {
    if !value.is_finite() {
        return Err(ManifestWriteError::NonFinite(label));
    }
    Ok(if value == 0.0 { 0.0 } else { value })
}

fn check_vec3(v: Vec3, label: &'static str) -> Result<[f64; 3], ManifestWriteError> {
    Ok([
        check_finite(v.x, label)?,
        check_finite(v.y, label)?,
        check_finite(v.z, label)?,
    ])
}

/// A non-final member with a static key and a preformatted JSON value.
/// String values must pass through `json_escape`. The streaming sink records
/// the first I/O failure, just as for the surrounding `writeln!` calls.
pub(crate) trait JsonFields: std::fmt::Write {
    fn json_field(&mut self, indent: usize, key: &'static str, value: impl std::fmt::Display) {
        let _ = writeln!(self, "{:indent$}\"{key}\": {value},", "");
    }
}
impl<W: std::fmt::Write + ?Sized> JsonFields for W {}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(crate) fn write_cpu_thread_budget(
    out: &mut (impl std::fmt::Write + ?Sized),
    indent: &str,
    budget: CpuThreadBudget,
) {
    let _ = writeln!(out, "{indent}\"cpu_threads\": {},", budget.threads);
    let _ = writeln!(
        out,
        "{indent}\"cpu_threads_source\": {},",
        json_escape(budget.source.as_str())
    );
}

fn eval_mode_str(mode: EvaluationMode) -> &'static str {
    match mode {
        EvaluationMode::Direct => "direct",
        EvaluationMode::Grid => "grid",
    }
}

/// Format per-pose score breakdown table (`scores.tsv`), appending explicit
/// direct and grid breakdowns when `--refine-direct` is enabled.
pub fn format_scores_tsv_with_refinement(
    poses: &[PoseOutputRecord],
    refinements: Option<&[PoseRefinementRecord]>,
    optimizer: &str,
) -> Result<String, ManifestWriteError> {
    if let Some(refs) = refinements {
        if refs.len() != poses.len() {
            return Err(ManifestWriteError::InvalidRefinementCount {
                poses: poses.len(),
                refinements: refs.len(),
            });
        }
    }
    let objective_field = "search_objective";
    let mut out = format!(
        "rank\tcandidate_id\tchain_id\tproposal_index\treported_score\tintermolecular\t\
         intramolecular\tintramolecular_reference\tbox_penalty\tconstraint_penalty\t\
         {objective_field}\trmsd_from_best\tmax_box_violation\tfeasible\tevaluation_mode\toptimizer",
    );
    if refinements.is_some() {
        for name in PoseRefinementRecord::COLUMNS {
            let _ = write!(out, "\t{name}");
        }
    }
    out.push('\n');
    for (idx, pose) in poses.iter().enumerate() {
        let s = &pose.score;
        let reported = check_finite(s.reported_score, "reported_score")?;
        let inter = check_finite(s.intermolecular, "intermolecular")?;
        let intra = check_finite(s.intramolecular, "intramolecular")?;
        let intra_ref = check_finite(s.intramolecular_reference, "intramolecular_reference")?;
        let box_pen = check_finite(s.box_penalty, "box_penalty")?;
        let constraint_pen = check_finite(s.constraint_penalty, "constraint_penalty")?;
        let objective = check_finite(s.search_objective, objective_field)?;
        let rmsd = check_finite(pose.rmsd_from_best, "rmsd_from_best")?;
        let max_viol = check_finite(pose.max_box_violation, "max_box_violation")?;
        let _ = write!(
            out,
            "{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}\t{}",
            pose.rank,
            pose.candidate_id,
            pose.chain_id,
            pose.proposal_index,
            reported,
            inter,
            intra,
            intra_ref,
            box_pen,
            constraint_pen,
            objective,
            rmsd,
            max_viol,
            pose.feasible,
            eval_mode_str(s.evaluation_mode),
            optimizer,
        );
        if let Some(refs) = refinements {
            for (name, value) in refs[idx].fields() {
                let value = check_finite(value, name)?;
                let _ = write!(out, "\t{value:.6}");
            }
        }
        out.push('\n');
    }
    Ok(out)
}

fn validate_cooperative_effort(
    summary: &StericSummary,
    effort: &EffortSummary,
    cap: usize,
) -> Result<(), ManifestWriteError> {
    use fd_cli::scientific_policy::STERIC_COOPERATIVE_WALKERS as WALKERS;
    use fd_optim::mc_search::steric_bank::BANK_CAPACITY;
    let invalid = || ManifestWriteError::InvalidCooperativeReceipt;
    let d = &summary.diagnostics;
    let work = &d.detail;
    let a = &summary.accounting;
    let successful = work
        .solves
        .checked_sub(work.failed_solves)
        .ok_or_else(invalid)?;
    let converged = successful
        .checked_sub(work.truncated_solves)
        .ok_or_else(invalid)?;
    // Every initialization that did not install a chain was a local failure.
    // A promotion can also fail after a valid solve, e.g. on geometry.
    let exploration_failures = a
        .init_attempts
        .checked_sub(a.chains_initialized)
        .and_then(|n| n.checked_add(a.proposals_rejected_local_failure))
        .ok_or_else(invalid)?;
    let promotion_failures = work
        .failed_solves
        .checked_sub(exploration_failures)
        .ok_or_else(invalid)?;
    let rejected_promotions = d
        .soft_promotions_attempted
        .checked_sub(d.soft_promotions_qualified)
        .ok_or_else(invalid)?;
    if a.chains_requested != WALKERS
        || a.chains_initialized
            .checked_add(a.chains_failed_initialization)
            != Some(WALKERS)
        || (a.chains_initialized == 0
            && (a.proposals_attempted != 0 || d.soft_promotions_attempted != 0))
        || promotion_failures > rejected_promotions
        || work.failed.joint_evaluations > a.total_joint_evaluations
        || (work.failed_solves == 0 && work.failed.joint_evaluations != 0)
        || [
            d.search_work,
            d.promotion_work,
            d.checkpoint_promotion_work,
            work.initialization,
            work.mutation,
            work.fresh_restart,
            work.failed,
        ]
        .iter()
        .any(|w| w.energy_only_evaluations != 0 || w.other_evaluations != 0)
        || d.bank_size_at_checkpoint > work.bank_insertions
        || work.bank_insertions > BANK_CAPACITY
        || d.bank_restarts_applied > d.bank_size_at_checkpoint
        || work
            .bank_insertions
            .checked_add(work.bank_replacements)
            .is_none_or(|n| n > work.hard_archive_entries)
        || d.soft_promotions_qualified
            .checked_add(work.fresh_restarts_installed)
            .is_none_or(|n| n > work.hard_archive_entries)
        || work.hard_archive_entries > successful
    {
        return Err(invalid());
    }
    if effort.chains_requested != a.chains_requested
        || effort.chains_completed != a.chains_initialized
        || effort.mc_proposals_requested != cap.div_ceil(WALKERS).saturating_mul(WALKERS)
        || effort.mc_proposals_completed != a.proposals_attempted
        || effort.mc_proposals_completed > effort.mc_proposals_requested
        || effort.total_evaluations != a.total_joint_evaluations
        || effort.energy_only_evaluations != a.total_energy_only_evaluations
        || effort.total_local_solves != work.solves
        || effort.converged_local_solves != converged
        || effort.truncated_local_solves != work.truncated_solves
        || effort.failed_local_solves != work.failed_solves
        || effort.feasible_candidates_observed != work.hard_archive_entries
        || effort.num_modes_written > effort.num_modes_requested
        || effort.num_modes_written > work.hard_archive_entries
    {
        return Err(invalid());
    }
    Ok(())
}

fn write_cooperative_summary(
    out: &mut String,
    summary: &StericSummary,
    effort: &EffortSummary,
    cap: Option<usize>,
) -> Result<(), ManifestWriteError> {
    use fd_optim::mc_search::steric_bank::{
        BANK_CAPACITY, BANK_CUTOFF_ANGSTROM, CHECKPOINT_FRACTION, FRESH_PREFIX, RECIPIENT_SLOTS,
    };
    use fd_optim::search_strategy::{reference_reserve_v2, REPLICA_LAMBDAS_V2};
    let invalid = || ManifestWriteError::InvalidCooperativeReceipt;
    let cap = cap.ok_or_else(invalid)?;
    validate_cooperative_effort(summary, effort, cap)?;
    let d = &summary.diagnostics;
    let a = &summary.accounting;
    let work = &d.detail;
    let reserve = reference_reserve_v2(cap);
    let exploration = d.search_work.joint_evaluations;
    let promotion = d.promotion_work.joint_evaluations;
    let checkpoint = d.checkpoint_promotion_work.joint_evaluations;
    let outcomes =
        |installed: usize, rejected, failed| installed.checked_add(rejected)?.checked_add(failed);
    if !d.cooperative
        || d.cell != fd_optim::StericBankCell::StericBank
        || !matches!(d.exchange_interval, 0 | 8)
        || d.progress_skips.is_some()
        || d.crossover.is_some()
        || d.detail.island_mode.is_some()
        || d.detail.island_second_rank.is_some()
        || d.detail.hard_suffix.is_some()
        || d.detail.feedback_sweeps.is_some()
        || (d.exchange_interval == 0 && d.exchange_attempts != 0)
        || (d.exchange_interval == 8 && summary.transfers.is_none())
        || d.exchange_attempts.checked_mul(2) != Some(d.cross_joint_evaluations)
        || d.exchange_accepts > d.exchange_attempts
        || d.cross_invalid_outcomes > 2 * (d.exchange_attempts - d.exchange_accepts)
        || d.fresh_restarts_applied
            .checked_add(d.bank_restarts_applied)
            .is_none_or(|n| n > RECIPIENT_SLOTS.len())
        || reserve != d.promotion_budget
        || d.checkpoint_evals > exploration
        || exploration > cap - reserve
        || checkpoint > reserve / 2
        || checkpoint > promotion
        || promotion > reserve
        || exploration + promotion != a.total_joint_evaluations
        || a.total_energy_only_evaluations != 0
        || outcomes(
            a.init_attempts,
            a.proposals_attempted,
            d.soft_promotions_attempted,
        ) != Some(work.solves)
        || work
            .initialization
            .joint_evaluations
            .checked_add(work.mutation.joint_evaluations)
            .and_then(|n| n.checked_add(work.fresh_restart.joint_evaluations))
            .and_then(|n| n.checked_add(d.cross_joint_evaluations))
            != Some(exploration)
        || d.checkpoint_soft_promotions_qualified > d.soft_promotions_qualified
        || work.checkpoint_promotions_attempted > d.soft_promotions_attempted
        || d.checkpoint_soft_promotions_qualified > work.checkpoint_promotions_attempted
        || d.soft_promotions_qualified - d.checkpoint_soft_promotions_qualified
            > d.soft_promotions_attempted - work.checkpoint_promotions_attempted
        || a.proposals_attempted < d.fresh_restarts_applied
        || a.proposals_accepted_mc < work.fresh_restarts_installed
        || a.proposals_rejected_mc < work.fresh_restarts_rejected
        || a.proposals_rejected_local_failure < work.fresh_restarts_failed_local
        || outcomes(
            work.fresh_restarts_installed,
            work.fresh_restarts_rejected,
            work.fresh_restarts_failed_local,
        ) != Some(d.fresh_restarts_applied)
        || outcomes(
            a.proposals_accepted_mc,
            a.proposals_rejected_mc,
            a.proposals_rejected_local_failure,
        ) != Some(a.proposals_attempted)
    {
        return Err(invalid());
    }
    let _ = writeln!(out, "  \"steric_cooperative\": {{");
    let _ = writeln!(
        out,
        "    \"policy\": \"{}\",",
        if d.exchange_interval == 8 {
            STERIC_RE8
        } else {
            fd_optim::STERIC_COOPERATIVE_V1
        }
    );
    if d.exchange_interval == 8 {
        out.json_field(4, "exchange_interval", d.exchange_interval);
        out.json_field(4, "cross_joint_evaluations", d.cross_joint_evaluations);
        out.json_field(4, "cross_invalid_outcomes", d.cross_invalid_outcomes);
        out.json_field(4, "exchange_accepts", d.exchange_accepts);
        out.json_field(4, "exchange_rng_domain", json_escape("SCREEx01"));
    }
    let _ = writeln!(
        out,
        "    \"slot_lambdas_repeating\": {REPLICA_LAMBDAS_V2:?},"
    );
    if let Some(t) = &summary.transfers {
        let intended = work
            .initialization
            .joint_evaluations
            .checked_add(work.mutation.joint_evaluations)
            .and_then(|n| n.checked_add(d.cross_joint_evaluations))
            .ok_or_else(invalid)?;
        if u64::try_from(intended).ok() != Some(t.device_evaluations)
            || (d.exchange_interval == 0 && t.exchange_launches != 0)
            || t.exchange_launches > t.interval_launches / 2
            || d.exchange_attempts > t.exchange_launches.saturating_mul(8)
            || t.interval_launches == 0
            || t.observation_bytes > t.interval_dtoh_bytes
            || t.device_payload_bytes == 0
            || (t.checkpoint_bytes == 0) != (t.checkpoint_copies == 0)
        {
            return Err(invalid());
        }
        let _ = writeln!(out, "    \"resident_epochs\": {{");
        out.json_field(6, "device_payload_bytes", t.device_payload_bytes);
        out.json_field(6, "interval_launches", t.interval_launches);
        if d.exchange_interval == 8 {
            out.json_field(6, "exchange_launches_included", t.exchange_launches);
        }
        out.json_field(6, "interval_htod_bytes", t.interval_htod_bytes);
        out.json_field(6, "interval_dtoh_bytes", t.interval_dtoh_bytes);
        out.json_field(6, "observation_bytes_included", t.observation_bytes);
        out.json_field(6, "checkpoint_htod_bytes", t.checkpoint_bytes);
        out.json_field(6, "checkpoint_copies", t.checkpoint_copies);
        out.json_field(6, "checkpoint_upload_ns", t.checkpoint_upload_ns);
        out.json_field(6, "hard_solve_batches", t.hard_solve_batches);
        let _ = writeln!(
            out,
            "      \"exploration_device_evaluations\": {}",
            t.device_evaluations
        );
        let _ = writeln!(out, "    }},");
    }
    let (fresh, bank) = RECIPIENT_SLOTS.split_at(FRESH_PREFIX);
    let _ = writeln!(
        out,
        "    \"fresh_slots\": {fresh:?}, \"bank_slots\": {bank:?},"
    );
    let _ = writeln!(out, "    \"bank_capacity\": {BANK_CAPACITY}, \"bank_cutoff_angstrom\": {BANK_CUTOFF_ANGSTROM:?},");
    let _ = writeln!(
        out,
        "    \"ranking_lambda\": {:?}, \"checkpoint_fraction\": {CHECKPOINT_FRACTION:?},",
        REPLICA_LAMBDAS_V2[0]
    );
    for (key, value) in [
        ("repulsion_grid_bytes", summary.repulsion_grid_bytes),
        ("evaluation_cap", cap),
        ("promotion_reserve", reserve),
        ("checkpoint_exploration_evaluations", d.checkpoint_evals),
        (
            "initialization_evaluations",
            work.initialization.joint_evaluations,
        ),
        ("mutation_evaluations", work.mutation.joint_evaluations),
        (
            "fresh_restart_evaluations",
            work.fresh_restart.joint_evaluations,
        ),
        ("checkpoint_promotion_evaluations", checkpoint),
        ("terminal_promotion_evaluations", promotion - checkpoint),
        ("unused_evaluations", cap - exploration - promotion),
        ("joint_evaluations", a.total_joint_evaluations),
        (
            "evaluations_in_failed_solves",
            work.failed.joint_evaluations,
        ),
        ("initialization_attempts", a.init_attempts),
        (
            "mutation_attempts",
            a.proposals_attempted - d.fresh_restarts_applied,
        ),
        (
            "mutations_accepted",
            a.proposals_accepted_mc - work.fresh_restarts_installed,
        ),
        (
            "mutations_rejected_mc",
            a.proposals_rejected_mc - work.fresh_restarts_rejected,
        ),
        (
            "mutations_failed_local",
            a.proposals_rejected_local_failure - work.fresh_restarts_failed_local,
        ),
        ("local_iterations", a.total_local_iterations),
        ("fresh_restarts_attempted", d.fresh_restarts_applied),
        ("fresh_restarts_installed", work.fresh_restarts_installed),
        ("fresh_restarts_rejected", work.fresh_restarts_rejected),
        (
            "fresh_restarts_failed_local",
            work.fresh_restarts_failed_local,
        ),
        ("bank_restarts_installed", d.bank_restarts_applied),
        ("bank_underfill", d.bank_underfill),
        ("checkpoint_bank_size", d.bank_size_at_checkpoint),
        ("bank_insertions", work.bank_insertions),
        ("bank_replacements", work.bank_replacements),
        (
            "checkpoint_promotions_attempted",
            work.checkpoint_promotions_attempted,
        ),
        (
            "checkpoint_promotions_qualified",
            d.checkpoint_soft_promotions_qualified,
        ),
        (
            "terminal_promotions_attempted",
            d.soft_promotions_attempted - work.checkpoint_promotions_attempted,
        ),
        (
            "terminal_promotions_qualified",
            d.soft_promotions_qualified - d.checkpoint_soft_promotions_qualified,
        ),
        (
            "promotions_rejected",
            d.soft_promotions_attempted - d.soft_promotions_qualified,
        ),
        ("exchanges", d.exchange_attempts),
    ] {
        let _ = writeln!(out, "    \"{key}\": {value},");
    }
    let _ = writeln!(
        out,
        "    \"hard_archive_entries\": {}",
        work.hard_archive_entries
    );
    out.push_str("  },\n");
    Ok(())
}

/// Format run manifest (`manifest.json`) with strict finiteness validation.
pub fn format_manifest_json(input: &RunManifestInput) -> Result<String, ManifestWriteError> {
    let has_refinement = input.refine_direct != "none";
    if has_refinement && input.pose_refinements.len() != input.poses.len() {
        return Err(ManifestWriteError::InvalidRefinementCount {
            poses: input.poses.len(),
            refinements: input.pose_refinements.len(),
        });
    }
    let center = check_vec3(input.search_box.center, "box.center")?;
    let size = check_vec3(input.search_box.size, "box.size")?;
    let stiffness = check_finite(input.search_box.penalty_stiffness, "box.penalty_stiffness")?;
    let spacing = check_finite(input.spacing_angstrom, "spacing_angstrom")?;
    let rmsd_cutoff = check_finite(input.rmsd_cutoff_angstrom, "rmsd_cutoff_angstrom")?;
    let mc_temp = check_finite(input.mc_temperature_kcal_mol, "mc_temperature_kcal_mol")?;
    let grid_ms = check_finite(input.timing_ms.grid_build_ms, "grid_build_ms")?;
    let search_ms = check_finite(input.timing_ms.search_ms, "search_ms")?;
    let write_ms = check_finite(input.timing_ms.write_ms, "write_ms")?;
    let total_ms = check_finite(input.timing_ms.total_ms, "total_ms")?;
    let refine_ms = check_finite(input.refine_direct_ms, "refine_direct_ms")?;
    let empirical_ms = input
        .empirical
        .map(|e| check_finite(e.ms, "empirical_ms"))
        .transpose()?;
    let lig_eff_torsions = check_finite(
        input.ligand.vina_effective_torsions,
        "ligand.vina_effective_torsions",
    )?;
    let rec_eff_torsions = check_finite(
        input.receptor.vina_effective_torsions,
        "receptor.vina_effective_torsions",
    )?;

    let mut config_canonical = format!(
        "receptor={}|ligand={}|box=({:.6},{:.6},{:.6})x({:.6},{:.6},{:.6})|spacing={:.6}|\
         seed={}|backend={}|kernels={}|search_exec={}|search_strategy={}|rmsd_metric={}|rmsd_name={}|rmsd_exact={}|rng={}|optimizer={}|scoring={}|chains={}|mc_steps={}|local_evals={}|modes={}|rmsd={:.6}",
        input.receptor.pdbqt_sha256,
        input.ligand.pdbqt_sha256,
        center[0],
        center[1],
        center[2],
        size[0],
        size[1],
        size[2],
        spacing,
        input.seed,
        input.backend,
        input.cuda_kernels.as_deref().unwrap_or("none"),
        input.search_execution,
        input.search_strategy,
        input.rmsd_metric,
        input.rmsd_metric_name,
        input.rmsd_metric_exact,
        input.rng_policy,
        input.optimizer,
        input.scoring_profile,
        input.effort.chains_requested,
        input.effort.mc_proposals_requested,
        input.local_max_evaluations,
        input.effort.num_modes_requested,
        rmsd_cutoff,
    );
    if let Some(budget) = input.search_strategy_budget {
        match budget {
            SearchStrategyBudget::Lga {
                exhaustiveness,
                mc_steps,
                population_size,
                generations,
                elite_count,
                offspring_per_generation,
            } => {
                let _ = write!(
                    config_canonical,
                    "|exh={exhaustiveness}|mc_steps={mc_steps}|lga_pop={population_size}|lga_gen={generations}|lga_elites={elite_count}|lga_offspring={offspring_per_generation}"
                );
            }
            SearchStrategyBudget::Csa {
                exhaustiveness,
                mc_steps,
                bank_size,
                rounds,
                seeds_per_round,
                children_per_seed,
                cutoff_decay_rounds,
            } => {
                let _ = write!(
                    config_canonical,
                    "|exh={exhaustiveness}|mc_steps={mc_steps}|csa_bank={bank_size}|csa_rounds={rounds}|csa_seeds={seeds_per_round}|csa_children={children_per_seed}|csa_decay={cutoff_decay_rounds}"
                );
            }
        }
    }
    if let Some(mapping) = &input.cuda_mapping {
        let _ = write!(config_canonical, "|cuda_mapping={mapping}");
    }
    if has_refinement {
        let _ = write!(config_canonical, "|refine_direct={}", input.refine_direct);
    }
    let refine_selection = if let Some(selection) = input.refine_selection {
        let top_k = selection.top_k;
        let cutoff = check_finite(
            selection.rmsd_cutoff_angstrom,
            "refine_rmsd_cutoff_angstrom",
        )?;
        let _ = write!(
            config_canonical,
            "|refine_top_k={top_k}|refine_rmsd_cutoff_angstrom={cutoff:.6}"
        );
        Some((top_k, cutoff))
    } else {
        None
    };
    if let Some(sha) = &input.opt_ins.restraints_sha256 {
        let _ = write!(
            config_canonical,
            "|restraint_count={}|restraints_sha256={sha}",
            input.opt_ins.restraint_count
        );
    }
    if input.restraint_filter.is_some() {
        config_canonical.push_str("|require_restraints=true");
    }
    if let Some(policy) = &input.opt_ins.empirical_policy {
        let _ = write!(config_canonical, "|empirical_policy={policy}");
    }
    if input.opt_ins.init_sampler != "random" {
        let _ = write!(
            config_canonical,
            "|init_sampler={}",
            input.opt_ins.init_sampler
        );
    }
    if input.opt_ins.precondition != "none" {
        let _ = write!(
            config_canonical,
            "|precondition={}",
            input.opt_ins.precondition
        );
    }
    let re8 = input.search_execution == STERIC_RE8;
    if re8
        != input
            .opt_ins
            .cooperative
            .as_ref()
            .is_some_and(|s| s.diagnostics.exchange_interval == 8)
        || (re8 && (input.backend != "cuda" || input.opt_ins.steric_control))
    {
        return Err(ManifestWriteError::InvalidCooperativeReceipt);
    }
    let cooperative = re8 || input.search_execution == fd_optim::STERIC_COOPERATIVE_V1;
    let projects_to_box = input.backend == "cuda" && (cooperative || input.opt_ins.steric_control);
    if projects_to_box && input.opt_ins.search_evaluation_budget.is_none() {
        return Err(ManifestWriteError::InvalidStericControl);
    }
    let control = if input.opt_ins.steric_control {
        if !projects_to_box || (!cooperative && input.search_execution != RESIDENT_MC_EXECUTION) {
            return Err(ManifestWriteError::InvalidStericControl);
        }
        let name = if cooperative {
            "serial-promotion"
        } else {
            "projected-mc"
        };
        let _ = write!(config_canonical, "|steric_control={name}");
        Some(name)
    } else {
        None
    };
    if projects_to_box {
        config_canonical.push_str("|grid_projection=search-box-v1");
    }
    if !input.opt_ins.pose_selection.is_default() {
        let _ = write!(
            config_canonical,
            "|pose_selection={}",
            input.opt_ins.pose_selection.metadata_json()
        );
    }
    if let Some(budget) = input.opt_ins.search_evaluation_budget {
        let _ = write!(config_canonical, "|search_eval_budget={budget}");
    }
    if input.opt_ins.admit_final_current {
        config_canonical.push_str("|resident_mc_admit_final_current=true");
    }
    if input.opt_ins.device_diversity {
        config_canonical.push_str("|population_diversity=cuda-direct-f64");
    }
    let config_sha256 = sha256_hex(config_canonical.as_bytes());
    let run_id = format!("fd-{}", &config_sha256[..16]);
    let build_profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };

    let mut out = String::new();
    let _ = writeln!(out, "{{");
    out.json_field(2, "schema_version", json_escape(RUN_MANIFEST_SCHEMA));
    out.json_field(2, "run_id", json_escape(&run_id));
    out.json_field(2, "status", json_escape(input.status.as_str()));
    out.json_field(2, "exit_code", input.exit_code);
    let _ = writeln!(out, "  \"code_build\": {{");
    out.json_field(4, "package_version", json_escape(env!("CARGO_PKG_VERSION")));
    out.json_field(4, "profile", json_escape(build_profile));
    out.json_field(4, "backend", json_escape(&input.backend));
    let eval_mode_label = if has_refinement {
        format!("grid+direct-{}", input.refine_direct)
    } else {
        "grid".to_owned()
    };
    let _ = writeln!(
        out,
        "    \"evaluation_mode\": {}",
        json_escape(&eval_mode_label)
    );
    let _ = writeln!(out, "  }},");
    build_receipt::BuildReceipt::current().write_json(&mut out);

    let _ = writeln!(out, "  \"inputs\": {{");
    write_mol_summary(
        &mut out,
        "receptor",
        &input.receptor,
        rec_eff_torsions,
        true,
    );
    write_mol_summary(&mut out, "ligand", &input.ligand, lig_eff_torsions, false);
    let _ = writeln!(out, "  }},");

    let _ = writeln!(out, "  \"box\": {{");
    out.json_field(4, "source", json_escape(&input.box_source));
    let _ = writeln!(
        out,
        "    \"center_angstrom\": [{:.6}, {:.6}, {:.6}],",
        center[0], center[1], center[2]
    );
    let _ = writeln!(
        out,
        "    \"size_angstrom\": [{:.6}, {:.6}, {:.6}],",
        size[0], size[1], size[2]
    );
    let _ = writeln!(out, "    \"penalty_stiffness\": {:.6}", stiffness);
    let _ = writeln!(out, "  }},");

    let _ = writeln!(out, "  \"objective\": {{");
    out.json_field(4, "scorer", json_escape(VinaPairScorer::METADATA.name));
    let _ = writeln!(out, "    \"unit\": \"kcal/mol\",");
    let _ = writeln!(out, "    \"direction\": \"lower-is-better\",");
    let _ = writeln!(
        out,
        "    \"cutoff_angstrom\": {:.6},",
        VinaPairScorer::CUTOFF_ANGSTROM
    );
    out.json_field(4, "scoring_profile", json_escape(&input.scoring_profile));
    out.json_field(4, "grid_cache", json_escape(&input.grid_cache));
    let _ = writeln!(out, "    \"reporting_mode\": \"Docking\",");
    let _ = writeln!(
        out,
        "    \"rotational_weight\": {:.6},",
        VINA_ROTATIONAL_WEIGHT
    );
    if let Some(name) = control {
        let _ = writeln!(out, "    \"steric_control\": \"{name}\",");
    }
    if projects_to_box {
        let _ = writeln!(out, "    \"grid_projection\": \"search-box-v1\",");
    }
    let _ = writeln!(out, "    \"grid_spacing_angstrom\": {:.6},", spacing);
    let _ = write!(
        out,
        "    \"grid_nodes\": [{}, {}, {}]",
        input.grid_nodes[0], input.grid_nodes[1], input.grid_nodes[2]
    );
    if has_refinement {
        let _ = writeln!(out, ",");
        let _ = writeln!(
            out,
            "    \"refine_direct\": {}",
            json_escape(&input.refine_direct)
        );
    } else {
        let _ = writeln!(out);
    }
    let _ = writeln!(out, "  }},");

    let _ = writeln!(out, "  \"configuration\": {{");
    out.json_field(4, "config_sha256", json_escape(&config_sha256));
    out.json_field(4, "seed", input.seed);
    out.json_field(4, "backend", json_escape(&input.backend));
    if let Some(budget) = input.cpu_budget {
        write_cpu_thread_budget(&mut out, "    ", budget);
    }
    if let Some(kernels) = &input.cuda_kernels {
        out.json_field(4, "cuda_kernels", json_escape(kernels));
    }
    if let Some(mapping) = &input.cuda_mapping {
        out.json_field(4, "cuda_mapping", json_escape(mapping));
    }
    out.json_field(4, "search_execution", json_escape(&input.search_execution));
    out.json_field(4, "search_strategy", json_escape(&input.search_strategy));
    out.json_field(4, "rmsd_metric", json_escape(&input.rmsd_metric));
    out.json_field(4, "rmsd_metric_name", json_escape(&input.rmsd_metric_name));
    out.json_field(4, "rmsd_metric_exact", input.rmsd_metric_exact);
    out.json_field(4, "rmsd_automorphism_count", input.rmsd_automorphism_count);
    if let Some(fallback) = &input.rmsd_symmetry_fallback {
        out.json_field(4, "rmsd_symmetry_fallback", json_escape(fallback));
    }
    out.json_field(4, "rng_policy", json_escape(&input.rng_policy));
    out.json_field(4, "optimizer", json_escape(&input.optimizer));
    let config_exhaustiveness = match input.search_strategy_budget {
        Some(
            SearchStrategyBudget::Lga { exhaustiveness, .. }
            | SearchStrategyBudget::Csa { exhaustiveness, .. },
        ) => exhaustiveness,
        None => input.effort.chains_requested,
    };
    out.json_field(4, "exhaustiveness", config_exhaustiveness);
    out.json_field(4, "mc_steps_per_chain", input.resolved_mc_steps);
    if let Some(budget) = input.search_strategy_budget {
        match budget {
            SearchStrategyBudget::Lga {
                mc_steps,
                population_size,
                generations,
                elite_count,
                offspring_per_generation,
                ..
            } => {
                let _ = writeln!(out, "    \"requested_mc_steps\": {mc_steps},");
                let _ = writeln!(out, "    \"search_strategy_params\": {{");
                let _ = writeln!(out, "      \"population_size\": {population_size},");
                let _ = writeln!(out, "      \"generations\": {generations},");
                let _ = writeln!(out, "      \"elite_count\": {elite_count},");
                let _ = writeln!(
                    out,
                    "      \"offspring_per_generation\": {offspring_per_generation}"
                );
                let _ = writeln!(out, "    }},");
            }
            SearchStrategyBudget::Csa {
                mc_steps,
                bank_size,
                rounds,
                seeds_per_round,
                children_per_seed,
                cutoff_decay_rounds,
                ..
            } => {
                let _ = writeln!(out, "    \"requested_mc_steps\": {mc_steps},");
                let _ = writeln!(out, "    \"search_strategy_params\": {{");
                let _ = writeln!(out, "      \"bank_size\": {bank_size},");
                let _ = writeln!(out, "      \"rounds\": {rounds},");
                let _ = writeln!(out, "      \"seeds_per_round\": {seeds_per_round},");
                let _ = writeln!(out, "      \"children_per_seed\": {children_per_seed},");
                let _ = writeln!(out, "      \"cutoff_decay_rounds\": {cutoff_decay_rounds}");
                let _ = writeln!(out, "    }},");
            }
        }
    }
    out.json_field(4, "local_max_evaluations", input.local_max_evaluations);
    out.json_field(4, "num_modes", input.effort.num_modes_requested);
    if input.opt_ins.pose_selection.is_default() {
        let _ = writeln!(out, "    \"rmsd_cutoff_angstrom\": {rmsd_cutoff:.6},");
    } else {
        let _ = writeln!(out, "    \"rmsd_cutoff_angstrom\": {rmsd_cutoff},");
    }
    let _ = write!(out, "    \"mc_temperature_kcal_mol\": {:.6}", mc_temp);
    if has_refinement {
        let _ = writeln!(out, ",");
        let _ = write!(
            out,
            "    \"refine_direct\": {}",
            json_escape(&input.refine_direct)
        );
    }
    if let Some((top_k, cutoff)) = refine_selection {
        let _ = writeln!(out, ",");
        let _ = writeln!(out, "    \"refine_top_k\": {top_k},");
        let _ = write!(out, "    \"refine_rmsd_cutoff_angstrom\": {cutoff:.6}");
    }
    if input.restraint_filter.is_some() {
        let _ = write!(out, ",\n    \"require_restraints\": true");
    }
    if !input.opt_ins.is_default() {
        if input.opt_ins.admit_final_current {
            let _ = write!(out, ",\n    \"resident_mc_admit_final_current\": true");
        }
        if input.opt_ins.device_diversity {
            let _ = write!(out, ",\n    \"population_diversity\": \"cuda-direct-f64\"");
        }
        if let Some(sha) = &input.opt_ins.restraints_sha256 {
            let _ = writeln!(out, ",");
            out.json_field(4, "restraint_count", input.opt_ins.restraint_count);
            let _ = write!(out, "    \"restraints_sha256\": {}", json_escape(sha));
        }
        if let Some(policy) = &input.opt_ins.empirical_policy {
            let _ = write!(out, ",\n    \"empirical_policy\": {}", json_escape(policy));
        }
        if input.opt_ins.init_sampler != "random" {
            let _ = writeln!(out, ",");
            let _ = write!(
                out,
                "    \"init_sampler\": {}",
                json_escape(&input.opt_ins.init_sampler)
            );
        }
        if input.opt_ins.precondition != "none" {
            let _ = writeln!(out, ",");
            let _ = write!(
                out,
                "    \"precondition\": {}",
                json_escape(&input.opt_ins.precondition)
            );
        }
        if !input.opt_ins.pose_selection.is_default() {
            let _ = writeln!(out, ",");
            let _ = write!(
                out,
                "    \"pose_selection\": {}",
                input.opt_ins.pose_selection.metadata_json()
            );
        }
        if let Some(budget) = input.opt_ins.search_evaluation_budget {
            let _ = writeln!(out, ",");
            let _ = write!(out, "    \"search_evaluation_budget\": {budget}");
        }
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "  }},");

    if let Some(summary) = &input.opt_ins.cooperative {
        write_cooperative_summary(
            &mut out,
            summary,
            &input.effort,
            input.opt_ins.search_evaluation_budget,
        )?;
    }
    let e = &input.effort;
    let _ = writeln!(out, "  \"effort\": {{");
    if !input.opt_ins.pose_selection.is_default() {
        let _ = writeln!(
            out,
            "    \"pose_selection\": {},",
            input.opt_ins.pose_selection.metadata_json()
        );
    }
    out.json_field(4, "chains_requested", e.chains_requested);
    out.json_field(4, "chains_completed", e.chains_completed);
    out.json_field(4, "mc_proposals_requested", e.mc_proposals_requested);
    out.json_field(4, "mc_proposals_completed", e.mc_proposals_completed);
    out.json_field(4, "total_evaluations", e.total_evaluations);
    out.json_field(4, "energy_only_evaluations", e.energy_only_evaluations);
    out.json_field(4, "total_local_solves", e.total_local_solves);
    if input.search_execution == "resident-lga" {
        let _ = writeln!(out, "    \"converged_local_solves\": null,");
        let _ = writeln!(out, "    \"truncated_local_solves\": null,");
    } else {
        out.json_field(4, "converged_local_solves", e.converged_local_solves);
        out.json_field(4, "truncated_local_solves", e.truncated_local_solves);
    }
    out.json_field(4, "failed_local_solves", e.failed_local_solves);
    out.json_field(
        4,
        "feasible_candidates_observed",
        e.feasible_candidates_observed,
    );
    out.json_field(4, "num_modes_requested", e.num_modes_requested);
    if let Some(counts) = input.restraint_filter {
        out.json_field(4, "restraint_release_rejected", counts.release_rejected);
        out.json_field(4, "restraint_outside_windows", counts.outside_windows);
        out.json_field(4, "restraint_inside_windows", counts.inside_windows);
    }
    let _ = write!(out, "    \"num_modes_written\": {}", e.num_modes_written);
    let mut effort_extra: Vec<String> = Vec::new();
    if has_refinement {
        effort_extra.push(format!(
            "    \"direct_refine_evaluations\": {}",
            input.direct_refine_evaluations
        ));
    }
    if let Some(empirical) = input.empirical {
        effort_extra.push(format!(
            "    \"empirical_evaluations\": {}",
            empirical.evaluations
        ));
    }
    if effort_extra.is_empty() {
        let _ = writeln!(out);
    } else {
        let _ = writeln!(out, ",");
        let _ = writeln!(out, "{}", effort_extra.join(",\n"));
    }
    let _ = writeln!(out, "  }},");

    let _ = writeln!(out, "  \"timing_ms\": {{");
    let _ = writeln!(out, "    \"grid_build_ms\": {:.3},", grid_ms);
    let _ = writeln!(out, "    \"search_ms\": {:.3},", search_ms);
    let _ = writeln!(out, "    \"write_ms\": {:.3},", write_ms);
    let _ = write!(out, "    \"total_ms\": {:.3}", total_ms);
    if has_refinement {
        let _ = write!(out, ",\n    \"refine_direct_ms\": {:.3}", refine_ms);
    }
    if let Some(empirical_ms) = empirical_ms {
        let _ = write!(out, ",\n    \"empirical_ms\": {:.3}", empirical_ms);
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "  }},");

    match &input.cuda_execution {
        Some(cuda) => {
            let upload_ms = check_finite(cuda.grid_upload_ms, "cuda.grid_upload_ms")?;
            let grid_kernel_ms = check_finite(cuda.grid_kernel_ms, "cuda.grid_kernel_ms")?;
            let grid_dtoh_ms =
                check_finite(cuda.grid_validate_dtoh_ms, "cuda.grid_validate_dtoh_ms")?;
            let htod_ms = check_finite(cuda.htod_ms, "cuda.htod_ms")?;
            let kernel_ms = check_finite(cuda.kernel_ms, "cuda.kernel_ms")?;
            let dtoh_ms = check_finite(cuda.dtoh_ms, "cuda.dtoh_ms")?;
            let _ = writeln!(out, "  \"cuda_execution\": {{");
            out.json_field(4, "device_ordinal", cuda.device_ordinal);
            out.json_field(4, "device_name", json_escape(&cuda.device_name));
            out.json_field(4, "driver_version", cuda.driver_version);
            out.json_field(4, "ptx_sha256", json_escape(&fd_cuda::grid_ptx_sha256()));
            let _ = writeln!(
                out,
                "    \"compute_capability\": [{}, {}],",
                cuda.compute_capability.0, cuda.compute_capability.1
            );
            out.json_field(4, "ptx_source", json_escape(&cuda.ptx_source));
            let interface = fd_cuda::bundled_ptx_launch_interface()
                .map_err(ManifestWriteError::LaunchInterface)?;
            let _ = writeln!(out, "    \"launch_interface\": {{");
            out.json_field(
                6,
                "schema",
                json_escape(fd_cuda::PTX_LAUNCH_INTERFACE_SCHEMA),
            );
            out.json_field(6, "bundled_target", json_escape(&interface.target));
            out.json_field(6, "ptx_isa_version", json_escape(&interface.ptx_version));
            out.json_field(6, "exported_entry_count", interface.entry_count);
            let _ = writeln!(
                out,
                "      \"entry_signature_sha256\": {}",
                json_escape(&interface.signature_sha256)
            );
            let _ = writeln!(out, "    }},");
            out.json_field(4, "kernel_mapping", json_escape(&cuda.kernel_mapping));
            out.json_field(4, "batches_executed", cuda.batches_executed);
            let _ = writeln!(out, "    \"grid_upload_ms\": {:.3},", upload_ms);
            let _ = writeln!(out, "    \"grid_kernel_ms\": {:.3},", grid_kernel_ms);
            let _ = writeln!(out, "    \"grid_validate_dtoh_ms\": {:.3},", grid_dtoh_ms);
            let _ = writeln!(out, "    \"htod_ms\": {:.3},", htod_ms);
            let _ = writeln!(out, "    \"kernel_ms\": {:.3},", kernel_ms);
            let _ = writeln!(out, "    \"dtoh_ms\": {:.3}", dtoh_ms);
            let _ = writeln!(out, "  }},");
        }
        None => {
            let _ = writeln!(out, "  \"cuda_execution\": null,");
        }
    }

    if let Some(g) = &input.pose_geometry {
        let opt = |v: Option<f64>, label: &'static str| -> Result<String, ManifestWriteError> {
            v.map_or(Ok("null".to_owned()), |x| {
                check_finite(x, label).map(|x| format!("{x:.6}"))
            })
        };
        let _ = writeln!(out, "  \"pose_geometry\": {{");
        let _ = writeln!(
            out,
            "    \"validator\": \"fd_optim::rmsd::validate_pose_geometry\","
        );
        out.json_field(4, "poses_checked", g.poses_checked);
        out.json_field(4, "poses_valid", g.poses_valid);
        out.json_field(4, "all_finite", g.all_finite);
        out.json_field(4, "violation_count", g.violation_count);
        let _ = writeln!(
            out,
            "    \"min_pair_distance_angstrom\": {},",
            opt(
                g.min_pair_distance_angstrom,
                "pose_geometry.min_pair_distance"
            )?
        );
        let _ = writeln!(
            out,
            "    \"max_bond_deviation_angstrom\": {},",
            opt(
                g.max_bond_deviation_angstrom,
                "pose_geometry.max_bond_deviation"
            )?
        );
        let _ = writeln!(
            out,
            "    \"min_interatomic_distance_angstrom\": {:.6},",
            check_finite(
                g.min_interatomic_distance_angstrom,
                "pose_geometry.min_interatomic"
            )?
        );
        let _ = writeln!(
            out,
            "    \"bond_length_tolerance_angstrom\": {:e}",
            check_finite(
                g.bond_length_tolerance_angstrom,
                "pose_geometry.bond_tolerance"
            )?
        );
        let _ = writeln!(out, "  }},");
    }
    let _ = writeln!(out, "  \"poses\": [");
    for (idx, pose) in input.poses.iter().enumerate() {
        let s = &pose.score;
        let reported = check_finite(s.reported_score, "pose.reported_score")?;
        let inter = check_finite(s.intermolecular, "pose.intermolecular")?;
        let intra = check_finite(s.intramolecular, "pose.intramolecular")?;
        let intra_ref = check_finite(s.intramolecular_reference, "pose.intramolecular_reference")?;
        let box_pen = check_finite(s.box_penalty, "pose.box_penalty")?;
        let constraint_pen = check_finite(s.constraint_penalty, "pose.constraint_penalty")?;
        let objective_field = "search_objective";
        let objective = check_finite(s.search_objective, objective_field)?;
        let rmsd = check_finite(pose.rmsd_from_best, "pose.rmsd_from_best")?;
        let max_viol = check_finite(pose.max_box_violation, "pose.max_box_violation")?;
        let trailing = if idx + 1 < input.poses.len() { "," } else { "" };
        let _ = writeln!(out, "    {{");
        out.json_field(6, "rank", pose.rank);
        out.json_field(6, "candidate_id", pose.candidate_id);
        out.json_field(6, "chain_id", pose.chain_id);
        out.json_field(6, "proposal_index", pose.proposal_index);
        let _ = writeln!(out, "      \"reported_score\": {:.6},", reported);
        let _ = writeln!(out, "      \"intermolecular\": {:.6},", inter);
        let _ = writeln!(out, "      \"intramolecular\": {:.6},", intra);
        let _ = writeln!(out, "      \"intramolecular_reference\": {:.6},", intra_ref);
        let _ = writeln!(out, "      \"box_penalty\": {:.6},", box_pen);
        let _ = writeln!(out, "      \"constraint_penalty\": {:.6},", constraint_pen);
        let _ = writeln!(out, "      \"{objective_field}\": {objective:.6},");
        let _ = writeln!(out, "      \"rmsd_from_best\": {:.6},", rmsd);
        let _ = writeln!(out, "      \"max_box_violation\": {:.6},", max_viol);
        if has_refinement {
            out.json_field(6, "feasible", pose.feasible);
            let _ = write!(
                out,
                "      \"evaluation_mode\": {}",
                json_escape(eval_mode_str(s.evaluation_mode))
            );
            let write_field = |(name, value)| -> Result<(), ManifestWriteError> {
                let value = check_finite(value, name)?;
                let _ = writeln!(out, ",");
                let _ = write!(out, "      \"{name}\": {value:.6}");
                Ok(())
            };
            input.pose_refinements[idx]
                .fields()
                .try_for_each(write_field)?;
            let _ = writeln!(out);
        } else {
            let _ = writeln!(out, "      \"feasible\": {}", pose.feasible);
        }
        let _ = writeln!(out, "    }}{trailing}");
    }
    let _ = writeln!(out, "  ],");

    let _ = writeln!(out, "  \"artifacts\": [");
    for (idx, art) in input.artifacts.iter().enumerate() {
        let trailing = if idx + 1 < input.artifacts.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(out, "    {{");
        out.json_field(6, "name", json_escape(&art.name));
        out.json_field(6, "path", json_escape(&art.path));
        out.json_field(6, "format", json_escape(&art.format));
        out.json_field(6, "sha256", json_escape(&art.sha256));
        let _ = writeln!(out, "      \"bytes\": {}", art.bytes);
        let _ = writeln!(out, "    }}{trailing}");
    }
    let _ = writeln!(out, "  ],");

    match &input.diagnostics {
        Some(msg) => {
            let _ = writeln!(out, "  \"diagnostics\": {}", json_escape(msg));
        }
        None => {
            let _ = writeln!(out, "  \"diagnostics\": null");
        }
    }
    let _ = writeln!(out, "}}");

    Ok(out)
}

fn write_mol_summary(
    out: &mut String,
    key: &str,
    m: &MoleculeInputSummary,
    eff_torsions: f64,
    trailing_comma: bool,
) {
    let comma = if trailing_comma { "," } else { "" };
    let _ = writeln!(out, "    \"{key}\": {{");
    out.json_field(6, "molecule_id", json_escape(&m.molecule_id));
    out.json_field(6, "fdmol_path", json_escape(&m.fdmol_path));
    out.json_field(6, "fdmol_sha256", json_escape(&m.fdmol_sha256));
    out.json_field(6, "pdbqt_sha256", json_escape(&m.pdbqt_sha256));
    out.json_field(6, "typing_policy", json_escape(&m.typing_policy));
    out.json_field(6, "hydrogen_policy", json_escape(m.hydrogen_policy));
    out.json_field(6, "bond_source", json_escape(m.bond_source));
    out.json_field(6, "atom_count", m.atom_count);
    out.json_field(6, "xs_site_count", m.xs_site_count);
    out.json_field(6, "active_torsion_count", m.active_torsion_count);
    match m.reported_torsdof {
        Some(t) => {
            let _ = writeln!(out, "      \"reported_torsdof\": {t},");
        }
        None => {
            let _ = writeln!(out, "      \"reported_torsdof\": null,");
        }
    }
    let _ = writeln!(
        out,
        "      \"vina_effective_torsions\": {:.3}",
        eff_torsions
    );
    let _ = writeln!(out, "    }}{comma}");
}

/// Ensure none of the run artifacts already exist unless `overwrite` is true.
pub fn check_output_dir_writable(
    out_dir: &Path,
    filenames: &[&str],
    overwrite: bool,
) -> Result<(), ManifestWriteError> {
    if !overwrite && out_dir.exists() {
        for name in filenames {
            let target = out_dir.join(name);
            if target.exists() {
                return Err(ManifestWriteError::OutputExists(
                    target.display().to_string(),
                ));
            }
        }
    }
    Ok(())
}

/// Write an artifact atomically via a temporary file in `out_dir` and rename.
pub fn write_atomic_artifact(
    out_dir: &Path,
    name: &str,
    format: &str,
    bytes: &[u8],
) -> Result<ArtifactRecord, ManifestWriteError> {
    fs::create_dir_all(out_dir)?;
    let tmp_name = format!(".tmp.{name}.{}", std::process::id());
    let tmp_path = out_dir.join(tmp_name);
    let final_path = out_dir.join(name);
    fs::write(&tmp_path, bytes)?;
    fs::rename(&tmp_path, &final_path)?;
    Ok(ArtifactRecord {
        name: name.to_owned(),
        path: name.to_owned(),
        format: format.to_owned(),
        sha256: sha256_hex(bytes),
        bytes: bytes.len(),
    })
}

/// `fmt::Write` sink over a buffered writer that remembers the first I/O error,
/// so formatters that ignore `fmt::Result` still cannot lose a failed write.
struct CheckedSink<W: io::Write> {
    writer: io::BufWriter<W>,
    error: Option<io::Error>,
}

impl<W: io::Write> std::fmt::Write for CheckedSink<W> {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        if self.error.is_some() {
            return Err(std::fmt::Error);
        }
        self.writer.write_all(text.as_bytes()).map_err(|error| {
            self.error = Some(error);
            std::fmt::Error
        })
    }
}

/// Stream `emit` into a never-before-existing temporary file in `out_dir`, then
/// rename it over `name`. Only a fully written and flushed file is renamed; the
/// temporary file this call created is removed on every error.
pub(crate) fn stream_atomic_artifact<W: io::Write>(
    out_dir: &Path,
    name: &str,
    wrap: impl FnOnce(fs::File) -> W,
    rename: impl FnOnce(&Path, &Path) -> io::Result<()>,
    emit: impl FnOnce(&mut dyn std::fmt::Write) -> std::fmt::Result,
) -> Result<(), ManifestWriteError> {
    fs::create_dir_all(out_dir)?;
    let (tmp_path, file) = (0..64)
        .find_map(|attempt| {
            let path = out_dir.join(format!(".tmp.{name}.{}.{attempt}", std::process::id()));
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(file) => Some(Ok((path, file))),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => None,
                Err(error) => Some(Err(error)),
            }
        })
        .unwrap_or_else(|| {
            Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "no unused temporary artifact name",
            ))
        })?;
    let written = (|| {
        let mut sink = CheckedSink {
            writer: io::BufWriter::new(wrap(file)),
            error: None,
        };
        let formatted = emit(&mut sink);
        if let Some(error) = sink.error.take() {
            return Err(error);
        }
        formatted.map_err(|_| io::Error::other("artifact formatter failed"))?;
        sink.writer.flush()
    })()
    .and_then(|()| rename(&tmp_path, &out_dir.join(name)));
    if let Err(error) = written {
        let _ = fs::remove_file(&tmp_path);
        return Err(error.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scratch::Scratch;
    use fd_core::ScoreDirection;
    use fd_scoring::ReportedScore;

    fn sample_pose() -> PoseOutputRecord {
        PoseOutputRecord {
            rank: 1,
            candidate_id: 0,
            chain_id: 0,
            proposal_index: 2,
            coords: vec![Vec3::ZERO],
            score: ReportedScore {
                intermolecular: -5.5,
                intramolecular: -0.1,
                intramolecular_reference: -0.1,
                box_penalty: 0.0,
                constraint_penalty: 0.0,
                search_objective: -5.6,
                vina_effective_torsions: 0.5,
                active_torsion_count: 1,
                reported_torsdof: Some(1),
                rotational_weight: 0.05846,
                conformational_divisor: 1.02923,
                reported_score: -5.5 / 1.02923,
                direction: ScoreDirection::LowerIsBetter,
                evaluation_mode: EvaluationMode::Grid,
            },
            rmsd_from_best: 0.0,
            max_box_violation: 0.0,
            feasible: true,
        }
    }

    #[test]
    fn tsv_and_manifest_reject_nonfinite_and_format_deterministically() {
        let pose = sample_pose();
        let tsv =
            format_scores_tsv_with_refinement(std::slice::from_ref(&pose), None, "opt00").unwrap();
        assert!(tsv.starts_with("rank\tcandidate_id\t"));
        assert!(tsv.contains("\tgrid\topt00\n"));

        let mut bad = pose.clone();
        bad.score.reported_score = f64::NAN;
        assert!(matches!(
            format_scores_tsv_with_refinement(&[bad], None, "opt00"),
            Err(ManifestWriteError::NonFinite(_))
        ));

        let ref_rec = PoseRefinementRecord {
            direct_intermolecular: -5.9,
            direct_intramolecular: -0.1,
            direct_reported_score: -5.9 / 1.02923,
            grid_intermolecular: -5.5,
            grid_intramolecular: -0.1,
            grid_reported_score: -5.5 / 1.02923,
            search_score: -5.6,
            direct_pre_score: -5.8,
            direct_post_score: -6.0,
            energy_delta: -0.2,
            refinement_rmsd_delta_angstrom: 0.3,
        };
        let mut direct_pose = pose;
        direct_pose.score.evaluation_mode = EvaluationMode::Direct;
        direct_pose.score.intermolecular = ref_rec.direct_intermolecular;
        direct_pose.score.reported_score = ref_rec.direct_reported_score;
        let refined_tsv =
            format_scores_tsv_with_refinement(&[direct_pose.clone()], Some(&[ref_rec]), "opt00")
                .unwrap();
        assert!(refined_tsv.contains("\tdirect_intermolecular\tdirect_intramolecular\tdirect_reported_score\tgrid_intermolecular\tgrid_intramolecular\tgrid_reported_score\t"));
        assert!(refined_tsv.contains("\tdirect\topt00\t-5.900000\t-0.100000\t"));

        let mut bad_ref = ref_rec;
        bad_ref.direct_reported_score = f64::INFINITY;
        assert!(matches!(
            format_scores_tsv_with_refinement(&[direct_pose], Some(&[bad_ref]), "opt00"),
            Err(ManifestWriteError::NonFinite(_))
        ));
    }

    #[test]
    fn cooperative_receipt_reconciles_each_phase_before_writing() {
        use fd_optim::mc_search::steric_bank::StericWork;
        use fd_optim::mc_search::{LocalOptWork, SearchAccounting};

        let mut summary = StericSummary {
            diagnostics: fd_optim::StericBankDiagnostics {
                cell: fd_optim::StericBankCell::StericBank,
                cooperative: true,
                checkpoint_promotion_work: LocalOptWork::joint(7),
                checkpoint_soft_promotions_qualified: 1,
                checkpoint_evals: 48,
                bank_size_at_checkpoint: 2,
                bank_restarts_applied: 2,
                bank_underfill: 0,
                fresh_restarts_applied: 2,
                soft_promotions_attempted: 2,
                soft_promotions_qualified: 2,
                exchange_interval: 0,
                progress_skips: None,
                crossover: None,
                cross_joint_evaluations: 0,
                cross_invalid_outcomes: 0,
                exchange_attempts: 0,
                exchange_accepts: 0,
                promotion_budget: 15,
                search_work: LocalOptWork::joint(85),
                promotion_work: LocalOptWork::joint(15),
                detail: StericWork {
                    initialization: LocalOptWork::joint(48),
                    mutation: LocalOptWork::joint(30),
                    fresh_restart: LocalOptWork::joint(7),
                    fresh_restarts_installed: 1,
                    fresh_restarts_rejected: 1,
                    checkpoint_promotions_attempted: 1,
                    solves: 26,
                    bank_insertions: 2,
                    hard_archive_entries: 4,
                    ..Default::default()
                },
            },
            accounting: SearchAccounting {
                chains_requested: 16,
                chains_initialized: 16,
                init_attempts: 16,
                total_joint_evaluations: 100,
                proposals_attempted: 8,
                proposals_accepted_mc: 5,
                proposals_rejected_mc: 3,
                ..Default::default()
            },
            repulsion_grid_bytes: 1024,
            transfers: None,
        };
        let mut text = String::new();
        let effort = EffortSummary {
            chains_requested: 16,
            chains_completed: 16,
            mc_proposals_requested: 112,
            mc_proposals_completed: 8,
            total_evaluations: 100,
            energy_only_evaluations: 0,
            total_local_solves: 26,
            converged_local_solves: 26,
            failed_local_solves: 0,
            truncated_local_solves: 0,
            feasible_candidates_observed: 4,
            num_modes_requested: 9,
            num_modes_written: 2,
        };
        write_cooperative_summary(&mut text, &summary, &effort, Some(100)).unwrap();
        for field in [
            "\"fresh_slots\": [0, 4]",
            "\"bank_slots\": [8, 12]",
            "\"mutations_rejected_mc\": 2",
            "\"fresh_restarts_rejected\": 1",
            "\"terminal_promotions_qualified\": 1",
        ] {
            assert!(text.contains(field), "{text}");
        }
        let reject = |s: &StericSummary| {
            let mut out = String::new();
            assert!(matches!(
                write_cooperative_summary(&mut out, s, &effort, Some(100)),
                Err(ManifestWriteError::InvalidCooperativeReceipt)
            ));
            assert!(out.is_empty());
        };
        let mut wrong = effort.clone();
        wrong.total_evaluations -= 1;
        let mut out = String::new();
        assert!(write_cooperative_summary(&mut out, &summary, &wrong, Some(100)).is_err());
        assert!(out.is_empty());
        for corrupt in [
            (|s: &mut StericSummary| s.accounting.chains_failed_initialization = 1)
                as fn(&mut StericSummary),
            |s| s.accounting.chains_requested = usize::MAX,
            |s| s.diagnostics.detail.failed.joint_evaluations = 1,
            |s| s.diagnostics.promotion_work.energy_only_evaluations = 1,
            |s| s.diagnostics.detail.fresh_restart.other_evaluations = 1,
            |s| s.diagnostics.detail.bank_insertions = 1,
            |s| {
                s.diagnostics.detail.island_mode =
                    Some(fd_optim::mc_search::steric_bank::IslandMode::Early)
            },
            |s| s.diagnostics.detail.island_second_rank = Some(2),
            |s| s.diagnostics.detail.hard_suffix = Some([1; 4]),
            |s| s.diagnostics.detail.feedback_sweeps = Some([0; 3]),
            |s| s.diagnostics.detail.hard_archive_entries = 2,
            |s| {
                s.diagnostics.detail.failed_solves = 1;
                s.diagnostics.detail.truncated_solves = 26;
            },
        ] {
            let mut inconsistent = summary.clone();
            corrupt(&mut inconsistent);
            reject(&inconsistent);
        }
        summary.diagnostics.detail.checkpoint_promotions_attempted = 2;
        reject(&summary);
        summary.diagnostics.detail.checkpoint_promotions_attempted = 1;
        summary.diagnostics.detail.fresh_restarts_installed = usize::MAX;
        reject(&summary);
        summary.diagnostics.detail.fresh_restarts_installed = 1;
        summary.diagnostics.detail.solves -= 1;
        reject(&summary);
        summary.diagnostics.detail.solves += 1;
        summary.accounting.init_attempts = usize::MAX;
        reject(&summary);
        summary.accounting.init_attempts = 16;
        summary.diagnostics.detail.failed_solves = 27;
        reject(&summary);
        summary.diagnostics.detail.failed_solves = 0;
        summary.diagnostics.detail.truncated_solves = 27;
        reject(&summary);
        summary.diagnostics.detail.truncated_solves = 0;
        summary.diagnostics.detail.mutation.joint_evaluations += 1;
        reject(&summary);
    }

    #[test]
    fn overwrite_protection_blocks_existing_manifest() {
        let scratch = Scratch::new("fd-manifest-test");
        let dir = &scratch.0;
        let path = dir.join("manifest.json");
        fs::write(&path, b"{}\n").unwrap();
        let err = check_output_dir_writable(dir, &["manifest.json", "scores.tsv"], false);
        assert!(matches!(err, Err(ManifestWriteError::OutputExists(_))));
        assert!(check_output_dir_writable(dir, &["manifest.json"], true).is_ok());
        fs::remove_file(path).unwrap();
        assert!(fs::read_dir(dir).unwrap().next().is_none());
    }

    /// Accepts at most `chunk` bytes per call and fails once `budget` bytes were
    /// accepted (`write`) or on `flush`.
    struct Faulty {
        file: fs::File,
        chunk: usize,
        budget: usize,
        fail_flush: bool,
    }

    impl io::Write for Faulty {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.budget == 0 {
                return Err(io::Error::other("injected write failure"));
            }
            let take = buf.len().min(self.chunk).min(self.budget);
            self.budget -= take;
            self.file.write(&buf[..take])
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.fail_flush {
                return Err(io::Error::other("injected flush failure"));
            }
            self.file.flush()
        }
    }

    fn stream_text(
        dir: &Path,
        budget: usize,
        fail_flush: bool,
        rename: impl FnOnce(&Path, &Path) -> io::Result<()>,
    ) -> Result<(), ManifestWriteError> {
        stream_atomic_artifact(
            dir,
            "a.tsv",
            |file| Faulty {
                file,
                chunk: 3,
                budget,
                fail_flush,
            },
            rename,
            |out| {
                for row in 0..4000 {
                    writeln!(out, "row\t{row}\t{:.3}", f64::from(row) / 7.0)?;
                }
                Ok(())
            },
        )
    }

    #[test]
    fn streamed_artifact_survives_short_writes_and_fails_closed() {
        let scratch = Scratch::new("fd-stream-artifact");
        let dir = &scratch.0;
        let target = dir.join("a.tsv");
        let stale = dir.join(format!(".tmp.a.tsv.{}.0", std::process::id()));
        fs::write(&stale, b"foreign").unwrap();
        stream_text(dir, usize::MAX, false, |from, to| fs::rename(from, to)).unwrap();
        let mut expected = String::new();
        for row in 0..4000 {
            let _ = writeln!(expected, "row\t{row}\t{:.3}", f64::from(row) / 7.0);
        }
        assert_eq!(fs::read(&target).unwrap(), expected.as_bytes());
        assert_eq!(fs::read(&stale).unwrap(), b"foreign");

        fs::write(&target, b"previous").unwrap();
        for (budget, fail_flush, fail_rename) in [
            (100, false, false),
            (usize::MAX, true, false),
            (usize::MAX, false, true),
        ] {
            let err = stream_text(dir, budget, fail_flush, |from, to| {
                if fail_rename {
                    Err(io::Error::other("injected rename failure"))
                } else {
                    fs::rename(from, to)
                }
            })
            .unwrap_err();
            assert!(err.to_string().contains("injected"), "{err}");
            assert_eq!(fs::read(&target).unwrap(), b"previous");
            let mut names: Vec<_> = fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .collect();
            names.sort();
            assert_eq!(names, [stale.file_name().unwrap(), "a.tsv".as_ref()]);
        }
    }

    #[test]
    fn host_and_resident_mc_rust_kernels_produce_distinct_config_hashes() {
        let mol = |id: &str| MoleculeInputSummary {
            fdmol_path: format!("{id}.fdmol"),
            fdmol_sha256: "a".repeat(64),
            pdbqt_sha256: "b".repeat(64),
            molecule_id: id.to_owned(),
            typing_policy: "xs-v1".to_owned(),
            hydrogen_policy: "explicit",
            bond_source: "fdmol",
            atom_count: 10,
            xs_site_count: 8,
            active_torsion_count: 1,
            reported_torsdof: Some(1),
            vina_effective_torsions: 0.5,
        };
        let mut base = RunManifestInput {
            status: RunStatus::Completed,
            exit_code: 0,
            backend: "cuda".to_owned(),
            cpu_budget: None,
            cuda_kernels: Some("rust".to_owned()),
            cuda_mapping: Some("thread-per-pose".to_owned()),
            search_execution: "host-mc".to_owned(),
            search_strategy: "mc-chains@1".to_owned(),
            search_strategy_budget: None,
            rmsd_metric: "direct".to_owned(),
            rmsd_metric_name: "direct-atom-order-rmsd".to_owned(),
            rmsd_metric_exact: true,
            rmsd_automorphism_count: 1,
            rmsd_symmetry_fallback: None,
            rng_policy: "pcg64-host-v1".to_owned(),
            optimizer: "opt00".to_owned(),
            scoring_profile: "vina".to_owned(),
            refine_direct: "none".to_owned(),
            refine_selection: None,
            opt_ins: SearchOptInSummary::default(),
            grid_cache: "not-applicable".to_owned(),
            seed: 42,
            spacing_angstrom: 0.375,
            grid_nodes: [16, 16, 16],
            search_box: SearchBox::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap(),
            box_source: "box.json".to_owned(),
            resolved_mc_steps: 4,
            local_max_evaluations: 64,
            rmsd_cutoff_angstrom: 2.0,
            mc_temperature_kcal_mol: 1.2,
            receptor: mol("rec"),
            ligand: mol("lig"),
            effort: EffortSummary {
                chains_requested: 4,
                chains_completed: 4,
                mc_proposals_requested: 16,
                mc_proposals_completed: 16,
                total_evaluations: 1000,
                energy_only_evaluations: 0,
                total_local_solves: 20,
                converged_local_solves: 18,
                truncated_local_solves: 2,
                failed_local_solves: 0,
                feasible_candidates_observed: 4,
                num_modes_requested: 9,
                num_modes_written: 1,
            },
            direct_refine_evaluations: 0,
            restraint_filter: None,
            timing_ms: TimingSummaryMs {
                grid_build_ms: 1.0,
                search_ms: 2.0,
                write_ms: 0.5,
                total_ms: 3.5,
            },
            refine_direct_ms: 0.0,
            empirical: None,
            cuda_execution: None,
            poses: vec![sample_pose()],
            pose_geometry: None,
            pose_refinements: Vec::new(),
            artifacts: Vec::new(),
            diagnostics: None,
        };
        let host_json = format_manifest_json(&base).unwrap();
        assert!(host_json.contains("\"cuda_kernels\": \"rust\""));
        assert!(host_json.contains("\"search_execution\": \"host-mc\""));
        assert!(host_json.contains("\"rng_policy\": \"pcg64-host-v1\""));
        assert!(host_json.contains("\"mc_steps_per_chain\": 4,"));
        assert!(host_json.contains("\"mc_proposals_requested\": 16,"));

        assert!(host_json.contains("\"cuda_execution\": null"));
        assert!(!host_json.contains("launch_interface"));
        let mut executed = base.clone();
        executed.cuda_execution = Some(CudaExecutionSummary {
            device_ordinal: 0,
            device_name: "unprobed".to_owned(),
            driver_version: 13000,
            compute_capability: (8, 9),
            ptx_source: "rust-bundled".to_owned(),
            kernel_mapping: "thread-per-pose".to_owned(),
            batches_executed: 1,
            grid_upload_ms: 0.0,
            grid_kernel_ms: 0.0,
            grid_validate_dtoh_ms: 0.0,
            htod_ms: 0.0,
            kernel_ms: 0.0,
            dtoh_ms: 0.0,
        });
        let executed_json = format_manifest_json(&executed).unwrap();
        let interface = fd_cuda::bundled_ptx_launch_interface().unwrap();
        assert!(executed_json.contains(&format!(
            "    \"ptx_source\": \"rust-bundled\",\n    \"launch_interface\": {{\n      \
             \"schema\": \"fd-ptx-entry-signature-v1\",\n      \
             \"bundled_target\": \"sm_75\",\n      \"ptx_isa_version\": \"7.0\",\n      \
             \"exported_entry_count\": {},\n      \"entry_signature_sha256\": \"{}\"\n    \
             }},\n    \"kernel_mapping\": ",
            interface.entry_count, interface.signature_sha256
        )));
        let config = |json: &str| {
            json.lines()
                .find(|l| l.contains("\"config_sha256\""))
                .unwrap()
                .to_owned()
        };
        assert_eq!(config(&host_json), config(&executed_json));

        assert!(!host_json.contains("search_evaluation_budget"));
        let mut budgeted = base.clone();
        budgeted.opt_ins.search_evaluation_budget = Some(500);
        let budget_json = format_manifest_json(&budgeted).unwrap();
        assert!(budget_json.contains("\"search_evaluation_budget\": 500"));
        let run_id = |json: &str| {
            json.lines()
                .find(|l| l.contains("\"run_id\""))
                .unwrap()
                .to_owned()
        };
        assert!(!host_json.contains("pose_selection"));
        let mut selected = base.clone();
        selected.opt_ins.pose_selection.energy_window_kcal_mol = Some(0.5000000001);
        let selected_json = format_manifest_json(&selected).unwrap();
        assert_eq!(selected_json.matches(r#""pose_selection":"#).count(), 2);
        assert!(selected_json.contains("0.5000000001"));
        selected.opt_ins.pose_selection.energy_window_kcal_mol = Some(0.5000000002);
        assert_ne!(
            run_id(&selected_json),
            run_id(&format_manifest_json(&selected).unwrap())
        );
        assert_ne!(run_id(&host_json), run_id(&budget_json));
        budgeted.opt_ins.search_evaluation_budget = Some(501);
        assert_ne!(
            run_id(&budget_json),
            run_id(&format_manifest_json(&budgeted).unwrap())
        );

        base.search_execution = "resident-mc".to_owned();
        base.rng_policy = "pcg32-device-splitmix-v1".to_owned();
        let res_json = format_manifest_json(&base).unwrap();
        assert!(res_json.contains("\"search_execution\": \"resident-mc\""));
        assert!(res_json.contains("\"rng_policy\": \"pcg32-device-splitmix-v1\""));

        let lga_json = {
            let mut lga = base.clone();
            lga.search_execution = "resident-lga".to_owned();
            lga.rng_policy = "pcg64-device-splitmix-v1".to_owned();
            lga.effort.energy_only_evaluations = 3;
            format_manifest_json(&lga).unwrap()
        };
        assert!(lga_json.contains(r#""converged_local_solves": null"#));
        assert!(lga_json.contains(r#""truncated_local_solves": null"#));
        assert!(lga_json.contains(r#""energy_only_evaluations": 3"#));
        assert!(res_json.contains(r#""converged_local_solves": 18"#));
        assert!(res_json.contains(r#""truncated_local_solves": 2"#));

        let extract = |txt: &str, field: &str| {
            txt.lines()
                .find(|l| l.contains(field))
                .unwrap()
                .trim()
                .to_owned()
        };
        let mut projected = base.clone();
        projected.opt_ins.steric_control = true;
        assert!(matches!(
            format_manifest_json(&projected),
            Err(ManifestWriteError::InvalidStericControl)
        ));
        projected.opt_ins.search_evaluation_budget = Some(4096);
        let control = format_manifest_json(&projected).unwrap();
        assert!(control.contains(r#""steric_control": "projected-mc""#));
        assert!(control.contains(r#""grid_projection": "search-box-v1""#));
        projected.opt_ins.steric_control = false;
        let unchanged = format_manifest_json(&projected).unwrap();
        assert!(!unchanged.contains("grid_projection"));
        assert_ne!(
            extract(&unchanged, "\"config_sha256\""),
            extract(&control, "\"config_sha256\"")
        );
        assert_ne!(
            extract(&host_json, "\"config_sha256\""),
            extract(&res_json, "\"config_sha256\"")
        );
        assert_ne!(
            extract(&host_json, "\"run_id\""),
            extract(&res_json, "\"run_id\"")
        );

        let without_kernels_json = {
            let mut without_kernels = base.clone();
            without_kernels.cuda_kernels = None;
            format_manifest_json(&without_kernels).unwrap()
        };
        assert_ne!(
            extract(&res_json, "\"config_sha256\""),
            extract(&without_kernels_json, "\"config_sha256\"")
        );

        let warp_json = {
            let mut warp = base.clone();
            warp.cuda_mapping = Some("warp-per-pose".to_owned());
            format_manifest_json(&warp).unwrap()
        };
        assert!(warp_json.contains("\"cuda_mapping\": \"warp-per-pose\""));
        assert_ne!(
            extract(&res_json, "\"config_sha256\""),
            extract(&warp_json, "\"config_sha256\"")
        );

        let mut lga_1_8 = base.clone();
        lga_1_8.search_strategy = "lga@1".to_owned();
        lga_1_8.effort.chains_requested = 4;
        lga_1_8.effort.mc_proposals_requested = 16;
        lga_1_8.search_strategy_budget = Some(SearchStrategyBudget::Lga {
            exhaustiveness: 1,
            mc_steps: 8,
            population_size: 4,
            generations: 8,
            elite_count: 2,
            offspring_per_generation: 2,
        });
        let mut lga_2_4 = lga_1_8.clone();
        lga_2_4.effort.mc_proposals_requested = 8;
        lga_2_4.search_strategy_budget = Some(SearchStrategyBudget::Lga {
            exhaustiveness: 2,
            mc_steps: 4,
            population_size: 4,
            generations: 4,
            elite_count: 2,
            offspring_per_generation: 2,
        });
        let lga_1_8_json = format_manifest_json(&lga_1_8).unwrap();
        let lga_2_4_json = format_manifest_json(&lga_2_4).unwrap();
        assert!(lga_1_8_json.contains("\"generations\": 8"));
        assert!(lga_2_4_json.contains("\"generations\": 4"));
        assert_ne!(
            extract(&lga_1_8_json, "\"config_sha256\""),
            extract(&lga_2_4_json, "\"config_sha256\"")
        );
    }
}
