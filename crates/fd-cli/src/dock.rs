//! `ferrumdock dock` subcommand: validated CPU and CUDA Monte Carlo + local
//! minimization docking wired directly to [`fd_optim::mc_search`] and
//! [`fd_optim::rmsd`], with atomic run-directory output.

mod ad4_search;
mod candidate_audit;
mod pockets;
mod population;
mod ragged_mc;
use ragged_mc::audit_resident_effort;
pub(crate) const RAGGED_ORDERED_MAPPING: &str = "ragged-ordered-pair-warp-per-chain";
mod resident_lga;
mod steric_cooperative;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod steric_resident;
mod symmetry;
pub(crate) use population::validate_device_diversity;
use symmetry::{build_rmsd_metric, RmsdMetricInfo};

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use fd_chem::ensemble::EnsembleMember;
use fd_chem::molecule::{PinnedFile, PinnedPreparedFiles};
use fd_chem::{build_molecular_system_with_profile, sha256_hex, PreparedMolecule};
#[cfg(test)]
use fd_chem::{load_prepared_molecule, Element};
use fd_core::{wrap_angle_pi, EvalError, Pose, UnitQuaternion, Vec3};
use fd_cuda::coop_dispatch::{
    select_execution_mapping, CoopWorkloadSpec, DeviceLaunchProfile, ExecutionMapping,
};
use fd_cuda::{
    ChainInitSpec, CudaError, CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession,
    FdGridHeaderF32, GpuLocalOptWorkspace, GpuMcWorkspace, GpuReceptorGrid, GridKernelMapping,
    LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32, LocalOptTermination,
    LocalOptVariantParams, McChunkOptions, PairBatchTiming, PendingMcChunk,
};
use fd_optim::csa::{run_csa_search_counted, CsaConfig};
use fd_optim::lga::{run_lga_search_counted, LgaConfig};
use fd_optim::mc_search::{
    derive_stream_rng, optimize_pose_local, run_mc_search, run_mc_search_batch_counted,
    run_mc_search_batch_with_evals, CandidatePose, CountedLocalOptResult, LocalOptConfig,
    LocalOptOutcome, LocalOptWork, LocalTermination, McSearchResult, OptimizerVariant, PoseEnergy,
    PoseEvaluation, PoseSearchEvaluator, RngPhase, SearchAccounting, SearchBoxBounds, SearchConfig,
    SearchError, SearchStopReason,
};
use fd_optim::rmsd::{
    cluster_top_k, cluster_top_k_in_place, compute_rmsd, direct_rmsd, validate_pose_geometry,
    ClusteringConfig, DiversePoseCandidate, GeometryCheckConfig, RmsdMetric,
    DEFAULT_RMSD_CUTOFF_ANGSTROM,
};
use fd_optim::search_strategy::{run_strategy, StrategyConfig};
use fd_optim::stratified_init::HaltonPoseSampler;
use fd_optim::MAX_BFGS_DIMENSION;
use fd_scoring::RestraintSet;
use fd_scoring::{
    default_cpu_thread_budget, profile_for, report_score, CpuThreadBudget, CpuThreadSource,
    EnergyBreakdown, EvaluationMode, MolecularSystem, ReceptorGrid, ReportedScore, ReportingMode,
    ScoringProfileId, SearchBox, TorsionAccounting, VinaPairScorer, ALL_XS_TYPES_MASK,
    MAX_CPU_THREADS, XS_TYPE_COUNT,
};

use crate::ensemble_dock::PairAttempts;
use crate::ensemble_output::{PairCandidate, SearchEvaluations, StartRecord};
use crate::manifest::SearchOptInSummary;
use crate::manifest::{
    check_output_dir_writable, format_manifest_json, format_scores_tsv_with_refinement,
    json_escape, write_atomic_artifact, write_cpu_thread_budget, CudaExecutionSummary,
    EffortSummary, EmpiricalStageSummary, MoleculeInputSummary, PoseGeometrySummary,
    PoseRefinementRecord, RefinementSelection, RestraintFilterCounts, RunManifestInput, RunStatus,
    SearchStrategyBudget, TimingSummaryMs,
};
use crate::restraints_json::{load_restraints_file, RestraintsFile};
use crate::writer::{format_poses_pdbqt, format_poses_sdf, OutputMetadata, PoseOutputRecord};
#[cfg(test)]
use fd_cli::cuda_runtime::cuda_grid_header;
pub(crate) use fd_cli::cuda_runtime::grid_node_counts;
use fd_cli::cuda_runtime::{
    build_cuda_grid_checked, build_cuda_ligand_desc, cuda_opt_options, cuda_opt_outcome,
    cuda_opt_start, cuda_variant, cuda_variant_params, GridBuildError,
};
use fd_cli::finalization::{
    select_ranked_poses, validate_geometry, ArchiveReclusterSpec, InfeasiblePool, RankedPose,
    ReclusterMetric,
};
use fd_cli::scientific_policy::{
    PolicyPreset, ResolvedScientificConfig, STERIC_COOPERATIVE_WALKERS,
};
#[cfg(test)]
use fd_cuda::{FdAtomSiteF32, FD_NO_XS_TYPE};
use fd_optim::STERIC_COOPERATIVE_V1;

use fd_cli::cpu_runtime::{
    base_search_config, configure_local_opt, heavy_atom_indices, opt00_dof_exceeds_limit,
    CpuDirectEvaluator, CpuGridEvaluator,
};

pub(crate) const ENSEMBLE_CUDA_BYTES: u64 = 512 * 1024 * 1024;
pub(crate) const DEFAULT_SPACING: f64 = 0.375;
pub(crate) const DEFAULT_SEED: u64 = 0;
pub(crate) const DEFAULT_EXHAUSTIVENESS: usize = 8;
pub(crate) const DEFAULT_NUM_MODES: usize = 9;

/// Positive explicit effort override or automatic DOF-scaled default (`auto`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BudgetValue {
    Auto,
    Explicit(usize),
}

impl BudgetValue {
    pub(crate) fn parse_cli(
        raw: Option<&String>,
        key: &str,
        default: Self,
    ) -> Result<Self, (u8, String)> {
        match raw {
            None => Ok(default),
            Some(text) if text == "auto" => Ok(Self::Auto),
            Some(text) => {
                let v = text.parse::<usize>().map_err(|_| {
                    usage_err(format!("{key} requires a positive integer or 'auto'"))
                })?;
                if v == 0 {
                    return Err(usage_err(format!("{key} must be greater than zero")));
                }
                Ok(Self::Explicit(v))
            }
        }
    }

    pub(crate) fn resolve_mc_steps(self, heavy_atoms: usize, active_torsions: usize) -> usize {
        match self {
            Self::Auto => resolve_auto_mc_steps(heavy_atoms, active_torsions),
            Self::Explicit(n) => n,
        }
    }

    pub(crate) fn resolve_local_evals(self, active_torsions: usize) -> usize {
        match self {
            Self::Auto => resolve_auto_local_evals(active_torsions),
            Self::Explicit(n) => n,
        }
    }
}

/// Deterministic Vina-style complexity scaling (`dof-scaled-v1`) for MC
/// proposals per chain based on ligand heavy atoms and rotatable bonds.
pub(crate) fn resolve_auto_mc_steps(heavy_atoms: usize, active_torsions: usize) -> usize {
    24usize
        .saturating_add(heavy_atoms)
        .saturating_add(active_torsions.saturating_mul(12))
        .clamp(32, 512)
}

/// Deterministic Vina-style complexity scaling (`dof-scaled-v1`) for local
/// optimization evaluations per launch based on active torsions.
pub(crate) fn resolve_auto_local_evals(active_torsions: usize) -> usize {
    96usize
        .saturating_add(active_torsions.saturating_mul(16))
        .clamp(128, 384)
}

pub(crate) fn budget_policy_label(mc: BudgetValue, local: BudgetValue) -> &'static str {
    match (mc, local) {
        (BudgetValue::Auto, BudgetValue::Auto) => "dof-scaled-v1",
        (BudgetValue::Explicit(_), BudgetValue::Explicit(_)) => "explicit",
        _ => "mixed",
    }
}

/// Chains for `dock --resident-mc` when `--exhaustiveness` is omitted.
pub(crate) const DEFAULT_RESIDENT_MC_EXHAUSTIVENESS: usize = 256;
const RESIDENT_WIDE_POLICY: &str = "cuda-resident-wide-v1";
const RESIDENT_DOF_V2_POLICY: &str = "cuda-resident-dof-v2";

/// `cuda-resident-wide-v1` MC proposals per chain: wide resident populations
/// need shallow chains, deepened only for highly flexible ligands.
pub(crate) fn resolve_resident_mc_auto_steps(active_torsions: usize) -> usize {
    if active_torsions <= 12 {
        30
    } else {
        60
    }
}

/// `cuda-resident-wide-v1` local optimization evaluations per launch.
pub(crate) fn resolve_resident_mc_auto_local_evals() -> usize {
    128
}

/// `cuda-resident-dof-v2` (R5) DOF-adaptive MC proposals per chain.
pub(crate) fn resolve_resident_dof_v2_auto_steps(active_torsions: usize) -> usize {
    24usize
        .saturating_add(active_torsions.saturating_mul(4))
        .clamp(30, 160)
}

/// `cuda-resident-dof-v2` (R5) DOF-adaptive local optimization evaluations per launch.
pub(crate) fn resolve_resident_dof_v2_auto_local_evals(active_torsions: usize) -> usize {
    96usize
        .saturating_add(active_torsions.saturating_mul(8))
        .clamp(128, 256)
}

/// Automatic effort policy for omitted budget flags. `dock --resident-mc` and
/// the explicit `screen` presets `resident-wide@1` / `resident-dof-v2` select
/// the resident policies. Screen without those presets, ensemble and pocket
/// configurations keep `dof-scaled-v1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum AutoBudgetPolicy {
    #[default]
    DofScaledV1,
    CudaResidentWideV1 {
        auto_exhaustiveness: bool,
    },
    CudaResidentDofV2 {
        auto_exhaustiveness: bool,
    },
    StericCooperativeV1 {
        auto_exhaustiveness: bool,
        evaluation_cap: usize,
    },
}
pub(crate) const MAX_DIRECT_REFINE_EVALS_PER_POSE: usize = 256;
// The opt-in shortlist uses a stricter cutoff than the 2 Å search archive.
pub(crate) const REFINE_RMSD_CUTOFF_ANGSTROM: f64 = 3.0;
use fd_cli::cpu_runtime::MC_TEMPERATURE_KCAL_MOL as DEFAULT_MC_TEMP_KCAL_MOL;

/// Global search strategy selected by `--search-strategy`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SearchStrategyKind {
    #[default]
    Mc,
    Lga,
    Csa,
}

impl SearchStrategyKind {
    pub(crate) fn parse(raw: &str) -> Result<Self, (u8, String)> {
        match raw {
            "mc" => Ok(Self::Mc),
            "lga" => Ok(Self::Lga),
            "csa" => Ok(Self::Csa),
            other => Err(usage_err(format!(
                "unsupported --search-strategy '{other}'; choose mc, lga, csa"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Mc => "mc",
            Self::Lga => "lga",
            Self::Csa => "csa",
        }
    }

    pub(crate) fn strategy_id_str(self) -> &'static str {
        match self {
            Self::Mc => "mc-chains@1",
            Self::Lga => "lga@1",
            Self::Csa => "csa@1",
        }
    }
}

/// Heavy-atom RMSD metric selected by `--rmsd-metric`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RmsdMetricKind {
    #[default]
    Direct,
    Symmetry,
}

impl RmsdMetricKind {
    pub(crate) fn parse(raw: &str) -> Result<Self, (u8, String)> {
        match raw {
            "direct" => Ok(Self::Direct),
            "symmetry" => Ok(Self::Symmetry),
            other => Err(usage_err(format!(
                "unsupported --rmsd-metric '{other}'; choose direct, symmetry"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Symmetry => "symmetry",
        }
    }
}

pub(crate) fn validate_search_strategy_options(
    search_strategy: SearchStrategyKind,
    resident_mc: bool,
) -> Result<(), (u8, String)> {
    if resident_mc && search_strategy != SearchStrategyKind::Mc {
        return Err(usage_err(
            "--resident-mc supports only --search-strategy mc",
        ));
    }
    Ok(())
}

pub(crate) fn strategy_config_for(
    strategy: SearchStrategyKind,
    exhaustiveness: usize,
    resolved_mc_steps: usize,
) -> StrategyConfig {
    match strategy {
        SearchStrategyKind::Mc => StrategyConfig::McChains,
        SearchStrategyKind::Lga => {
            let population_size = exhaustiveness.saturating_mul(2).max(4);
            let generations = resolved_mc_steps.max(1);
            StrategyConfig::Lga(LgaConfig {
                population_size,
                generations,
                ..LgaConfig::default()
            })
        }
        SearchStrategyKind::Csa => {
            let bank_size = exhaustiveness.saturating_mul(2).max(4);
            let seeds_per_round = (exhaustiveness / 2).max(1).min(bank_size);
            let rounds = (resolved_mc_steps / 2).max(1);
            let children_per_seed = 4;
            let cutoff_decay_rounds = (rounds.saturating_mul(3) / 4).max(1);
            StrategyConfig::Csa(CsaConfig {
                bank_size,
                rounds,
                seeds_per_round,
                children_per_seed,
                cutoff_decay_rounds,
                ..CsaConfig::default()
            })
        }
    }
}

pub(crate) fn strategy_workspace_poses(
    strategy: SearchStrategyKind,
    exhaustiveness: usize,
    resolved_mc_steps: usize,
) -> usize {
    match strategy_config_for(strategy, exhaustiveness, resolved_mc_steps) {
        StrategyConfig::McChains => exhaustiveness.max(1),
        StrategyConfig::Lga(cfg) => cfg.population_size,
        StrategyConfig::Csa(cfg) => cfg
            .bank_size
            .max(cfg.seeds_per_round.saturating_mul(cfg.children_per_seed)),
    }
}

pub(crate) fn strategy_budget_for(
    strategy: SearchStrategyKind,
    exhaustiveness: usize,
    resolved_mc_steps: usize,
) -> Option<SearchStrategyBudget> {
    match strategy_config_for(strategy, exhaustiveness, resolved_mc_steps) {
        StrategyConfig::McChains => None,
        StrategyConfig::Lga(cfg) => Some(SearchStrategyBudget::Lga {
            exhaustiveness,
            mc_steps: resolved_mc_steps,
            population_size: cfg.population_size,
            generations: cfg.generations,
            elite_count: cfg.elite_count,
            offspring_per_generation: cfg.population_size.saturating_sub(cfg.elite_count),
        }),
        StrategyConfig::Csa(cfg) => Some(SearchStrategyBudget::Csa {
            exhaustiveness,
            mc_steps: resolved_mc_steps,
            bank_size: cfg.bank_size,
            rounds: cfg.rounds,
            seeds_per_round: cfg.seeds_per_round,
            children_per_seed: cfg.children_per_seed,
            cutoff_decay_rounds: cfg.cutoff_decay_rounds,
        }),
    }
}

fn requested_proposals_for(
    strategy: SearchStrategyKind,
    exhaustiveness: usize,
    resolved_mc_steps: usize,
) -> usize {
    match strategy_config_for(strategy, exhaustiveness, resolved_mc_steps) {
        StrategyConfig::McChains => exhaustiveness.saturating_mul(resolved_mc_steps),
        StrategyConfig::Lga(cfg) => cfg
            .generations
            .saturating_mul(cfg.population_size.saturating_sub(cfg.elite_count)),
        StrategyConfig::Csa(cfg) => cfg
            .rounds
            .saturating_mul(cfg.seeds_per_round)
            .saturating_mul(cfg.children_per_seed),
    }
}

const RESIDENT_SUFFIX_CHUNK_MAX_STEPS: usize = 32;

/// O(1)-memory schedule dividing resident MC proposals into initial 1-step
/// diversity snapshots followed by bounded suffix chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResidentChunkSchedule {
    observe_every_step: bool,
    proposals_per_chain: usize,
    single_chunks: usize,
    suffix_steps: usize,
    suffix_chunks: usize,
}

impl ResidentChunkSchedule {
    fn new(num_modes: usize, num_chains: usize, proposals_per_chain: usize) -> Self {
        if proposals_per_chain == 0 {
            return Self {
                observe_every_step: false,
                proposals_per_chain: 0,
                single_chunks: 0,
                suffix_steps: 0,
                suffix_chunks: 0,
            };
        }
        let max_single_chunks = num_modes.saturating_sub(num_chains).clamp(2, 16);
        let single_chunks = proposals_per_chain.min(max_single_chunks);
        let suffix_steps = proposals_per_chain - single_chunks;
        let suffix_chunks = suffix_steps.div_ceil(RESIDENT_SUFFIX_CHUNK_MAX_STEPS);
        Self {
            observe_every_step: false,
            proposals_per_chain,
            single_chunks,
            suffix_steps,
            suffix_chunks,
        }
    }

    fn len(self) -> usize {
        if self.observe_every_step {
            self.proposals_per_chain + 1
        } else if self.proposals_per_chain == 0 {
            1
        } else {
            self.single_chunks + self.suffix_chunks
        }
    }

    fn needs_current(
        self,
        round: usize,
        audit_work: bool,
        final_bank: bool,
        counted: bool,
    ) -> bool {
        // A counted walk may exhaust its quota on any suffix chunk. We
        // cannot tell until after the snapshot has already been copied.
        self.observe_every_step
            || audit_work
            || self.steps_at(round).is_some_and(|n| n <= 1)
            || (final_bank && (counted || round + 1 == self.len()))
    }

    fn steps_at(self, round: usize) -> Option<usize> {
        if round >= self.len() {
            return None;
        }
        if self.observe_every_step {
            return Some(usize::from(round > 0));
        }
        if self.proposals_per_chain == 0 {
            return Some(0);
        }
        if round < self.single_chunks {
            Some(1)
        } else {
            let suffix_idx = round - self.single_chunks;
            let done = suffix_idx * RESIDENT_SUFFIX_CHUNK_MAX_STEPS;
            Some((self.suffix_steps - done).min(RESIDENT_SUFFIX_CHUNK_MAX_STEPS))
        }
    }
    /// Original archive admission boundaries, independent of diagnostic launch cadence.
    fn archive_steps_at(self, round: usize) -> Option<usize> {
        if !self.observe_every_step {
            return self.steps_at(round);
        }
        if round > self.proposals_per_chain || round == 0 {
            return None;
        }
        if round <= self.single_chunks {
            return Some(1);
        }
        let suffix = round - self.single_chunks;
        let width = (suffix - 1) % RESIDENT_SUFFIX_CHUNK_MAX_STEPS + 1;
        (width == RESIDENT_SUFFIX_CHUNK_MAX_STEPS || round == self.proposals_per_chain)
            .then_some(width)
    }
}

/// Default minimum internal diverse candidate pool size when empirical pose
/// ranking is active (`max(num_modes, DEFAULT_EMPIRICAL_RANKING_POOL_MIN)`).
pub(crate) const DEFAULT_EMPIRICAL_RANKING_POOL_MIN: usize = 20;
/// Default BFGS evaluation budget per candidate for post-search empirical local refinement.
pub(crate) const DEFAULT_EMPIRICAL_REFINE_EVALS: usize = 32;
pub(crate) const EMPIRICAL_REPORT_POLICY: &str = "final-rank1-intra-v1";
pub(crate) const EMPIRICAL_SELECTION_POLICY: &str = "feasible-first-polish-v2";

fn empirical_order(scores: &[f64], feasible: impl Fn(usize) -> bool) -> Vec<usize> {
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        feasible(b)
            .cmp(&feasible(a))
            .then_with(|| scores[a].total_cmp(&scores[b]))
            .then_with(|| a.cmp(&b))
    });
    order
}

fn empirical_recluster_order(scores: &[f64], feasible: impl Fn(usize) -> bool) -> Vec<usize> {
    let mut order = empirical_order(scores, &feasible);
    // Match the post-minimization archive policy. Preserve the original
    // empirical order and its ties, including the all-infeasible fallback.
    if order.first().is_some_and(|&i| feasible(i)) {
        order.retain(|&i| feasible(i));
    }
    order
}

/// Opt-in post-search pose reranking mode (`--pose-ranking`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PoseRankingMode {
    #[default]
    Default,
    EmpiricalCoreV1,
    EmpiricalCoreV1Ms3,
    EmpiricalCoreV2,
    EmpiricalRankV2Fitted,
    EmpiricalCoreV1Refine,
    EmpiricalCoreV2Refine,
    EmpiricalRankV2FittedRefine,
}

impl PoseRankingMode {
    pub(crate) fn parse(raw: &str) -> Result<Self, (u8, String)> {
        match raw {
            "default" => Ok(Self::Default),
            "empirical-core-v1" => Ok(Self::EmpiricalCoreV1),
            "empirical-core-v1-ms3" => Ok(Self::EmpiricalCoreV1Ms3),
            "empirical-core-v2" => Ok(Self::EmpiricalCoreV2),
            "empirical-rank-v2-fitted" => Ok(Self::EmpiricalRankV2Fitted),
            "empirical-core-v1-refine" => Ok(Self::EmpiricalCoreV1Refine),
            "empirical-core-v2-refine" => Ok(Self::EmpiricalCoreV2Refine),
            "empirical-rank-v2-fitted-refine" => Ok(Self::EmpiricalRankV2FittedRefine),
            other => Err(usage_err(format!(
                "unsupported --pose-ranking '{other}'; choose default, empirical-core-v1, empirical-core-v1-ms3, empirical-core-v2, empirical-rank-v2-fitted, empirical-core-v1-refine, empirical-core-v2-refine, empirical-rank-v2-fitted-refine"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::EmpiricalCoreV1 => "empirical-core-v1",
            Self::EmpiricalCoreV1Ms3 => "empirical-core-v1-ms3",
            Self::EmpiricalCoreV2 => "empirical-core-v2",
            Self::EmpiricalRankV2Fitted => "empirical-rank-v2-fitted",
            Self::EmpiricalCoreV1Refine => "empirical-core-v1-refine",
            Self::EmpiricalCoreV2Refine => "empirical-core-v2-refine",
            Self::EmpiricalRankV2FittedRefine => "empirical-rank-v2-fitted-refine",
        }
    }

    pub(crate) fn validate_ms3(
        self,
        pre_rmsd: Option<f64>,
        polish: bool,
    ) -> Result<(), (u8, String)> {
        if self == Self::EmpiricalCoreV1Ms3 && (pre_rmsd.is_some() || polish) {
            return Err(usage_err("empirical-core-v1-ms3 cannot be combined with --pose-ranking-pre-rmsd or --pb-clash-polish"));
        }
        Ok(())
    }

    pub(crate) fn is_empirical(self) -> bool {
        self != Self::Default
    }

    pub(crate) fn selection_policy(self, pre_rmsd: Option<f64>, polish: bool) -> &'static str {
        if self.refines_poses() || pre_rmsd.is_some() || polish {
            "feasible-recluster-net-rmsd-v3"
        } else {
            EMPIRICAL_SELECTION_POLICY
        }
    }

    pub(crate) fn refines_poses(self) -> bool {
        matches!(
            self,
            Self::EmpiricalCoreV1Refine
                | Self::EmpiricalCoreV2Refine
                | Self::EmpiricalRankV2FittedRefine
        )
    }

    pub(crate) fn empirical_profile(
        self,
    ) -> Result<Option<fd_scoring::empirical::EmpiricalScoringProfile>, EvalError> {
        use fd_scoring::empirical::EmpiricalScoringProfile;
        match self {
            Self::Default => Ok(None),
            Self::EmpiricalCoreV1 | Self::EmpiricalCoreV1Ms3 | Self::EmpiricalCoreV1Refine => {
                Ok(Some(EmpiricalScoringProfile::core_v1()))
            }
            Self::EmpiricalCoreV2 | Self::EmpiricalCoreV2Refine => {
                Ok(Some(EmpiricalScoringProfile::core_v2()))
            }
            Self::EmpiricalRankV2Fitted | Self::EmpiricalRankV2FittedRefine => {
                Ok(Some(EmpiricalScoringProfile::rank_v2_fitted()?))
            }
        }
    }
}

/// Post-search exact CPU direct-mode rescoring or local minimization (`--refine-direct`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefineDirectMode {
    None,
    Rescore,
    Minimize,
}

impl RefineDirectMode {
    pub(crate) fn parse(raw: &str) -> Result<Self, (u8, String)> {
        match raw {
            "none" => Ok(Self::None),
            "rescore" => Ok(Self::Rescore),
            "minimize" => Ok(Self::Minimize),
            other => Err(usage_err(format!(
                "unsupported --refine-direct '{other}'; choose none, rescore, minimize"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Rescore => "rescore",
            Self::Minimize => "minimize",
        }
    }
}

/// Start-pose generator for the CPU search (`--init-sampler`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum InitSamplerKind {
    /// Each strategy's own seeded random initialization (default).
    #[default]
    Random,
    /// Deterministic scrambled Halton cohort inside the search box (WS19).
    Halton,
    /// Deterministic low-strain, torsionally diverse ligand conformer bank
    /// (intramolecular + torsion strain only; zero receptor/crystal leakage).
    TorsionBank,
}

impl InitSamplerKind {
    pub(crate) fn parse(raw: &str) -> Result<Self, (u8, String)> {
        match raw {
            "random" => Ok(Self::Random),
            "halton" => Ok(Self::Halton),
            "torsion-bank" => Ok(Self::TorsionBank),
            other => Err(usage_err(format!(
                "unsupported --init-sampler '{other}'; choose random, halton, torsion-bank"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Halton => "halton",
            Self::TorsionBank => "torsion-bank",
        }
    }
}

/// Local-solve coordinate scaling (`--precondition`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PreconditionKind {
    #[default]
    None,
    /// Diagonal geometry metric with `opt00`/`opt01` (WS10).
    Diagonal,
}

impl PreconditionKind {
    pub(crate) fn parse(raw: &str) -> Result<Self, (u8, String)> {
        match raw {
            "none" => Ok(Self::None),
            "diagonal" => Ok(Self::Diagonal),
            other => Err(usage_err(format!(
                "unsupported --precondition '{other}'; choose none, diagonal"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Diagonal => "diagonal",
        }
    }
}

/// Opt-in search features. The default is every feature off, which leaves
/// manifests, `config_sha256` and results identical to a run without them.
#[derive(Clone, Default)]
pub(crate) struct SearchOptIns {
    pub(crate) pose_selection: fd_cli::cpu_runtime::PoseSelectionOptions,
    pub(crate) audit_resident_candidates: bool,
    pub(crate) audit_resident_work: bool,
    pub(crate) steric_control: bool,
    pub(crate) steric_re8: bool,
    pub(crate) audit_every_step: bool,
    pub(crate) audit_steric_lineage: bool,
    pub(crate) audit_steric_hard_poses: bool,
    pub(crate) admit_final_current: bool,
    pub(crate) parquet_dir: Option<PathBuf>,
    /// `--result-schema v1`: publish canonical `fd-result-v1` instead of the preview.
    pub(crate) canonical_results: bool,
    pub(crate) restraints: Option<std::sync::Arc<RestraintsFile>>,
    pub(crate) require_restraints: bool,
    pub(crate) device_diversity: bool,
    pub(crate) resident_csa: bool,
    pub(crate) resident_lga: bool,
    /// Trial used to charge resident workspace memory. Ragged MC has no pair stage.
    pub(crate) resident_workspace_trial: ResidentTrial,
    /// Ordered mixed-ligand MC folds pairs in-loop; no staging buffer.
    pub(crate) ragged_ordered: bool,
    pub(crate) init_sampler: InitSamplerKind,
    pub(crate) precondition: PreconditionKind,
    pub(crate) auto_budget: AutoBudgetPolicy,
    /// Search-only cap for CPU MC or explicitly selected CUDA resident MC.
    pub(crate) search_evaluation_budget: Option<usize>,
    /// Opt-in experimental post-search empirical pose reranking (`--pose-ranking`).
    pub(crate) pose_ranking: PoseRankingMode,
    /// Optional internal diverse candidate pool size before empirical reranking
    /// (`--pose-ranking-pool`). Effective pool is `max(pool, num_modes)`.
    pub(crate) pose_ranking_pool: Option<usize>,
    /// Optional fine pre-rerank archive RMSD cutoff in Å (`--pose-ranking-pre-rmsd`, R1).
    /// When set, search clusters at this finer cutoff before empirical reranking and
    /// canonical 2.0 Å re-clustering down to `num_modes`.
    pub(crate) pose_ranking_pre_rmsd: Option<f64>,
    /// Opt-in R2 conditional tethered direct-Vina + PoseBusters Pauli hard-wall polish
    /// triggered strictly when `rho_min < 0.77` (`--pb-clash-polish`).
    pub(crate) pb_clash_polish: bool,
    /// Opt-in frozen-pool diagnostics dump (`--dump-empirical-pool`): writes
    /// `empirical_pool.json` per task with all raw empirical features and coordinates.
    pub(crate) dump_empirical_pool: bool,
    /// Optional Top-K cap for post-search empirical local refinement
    /// (`--empirical-refine-top-k`). `None` refines all candidates in the pool.
    pub(crate) empirical_refine_top_k: Option<usize>,
    /// Optional BFGS evaluation cap per candidate for empirical local refinement
    /// (`--empirical-refine-evals`, default 32).
    pub(crate) empirical_refine_evals: Option<usize>,
    /// Retain raw ligand PDBQT bytes in memory for compact DOF pose storage.
    pub(crate) keep_ligand_pdbqt: bool,
}

impl SearchOptIns {
    pub(crate) fn effective_search_modes(&self, num_modes: usize) -> usize {
        if self.pose_ranking.is_empirical() {
            self.pose_ranking_pool
                .unwrap_or(DEFAULT_EMPIRICAL_RANKING_POOL_MIN)
                .max(num_modes)
        } else {
            num_modes
        }
    }

    pub(crate) fn summary(&self, num_modes: usize) -> SearchOptInSummary {
        SearchOptInSummary {
            pose_selection: self.pose_selection,
            steric_control: self.steric_control,
            admit_final_current: self.admit_final_current,
            device_diversity: self.device_diversity,
            restraint_count: self.restraints.as_ref().map_or(0, |r| r.count()),
            restraints_sha256: self.restraints.as_ref().map(|r| r.sha256.clone()),
            init_sampler: self.init_sampler.as_str().to_owned(),
            empirical_policy: self.pose_ranking.is_empirical().then(|| {
                format!(
                    "{};report={};pool={};pre_rmsd={};polish={};refine_k={};refine_evals={};selection={}",
                    self.pose_ranking.as_str(),
                    EMPIRICAL_REPORT_POLICY,
                    self.effective_search_modes(num_modes),
                    self.pose_ranking_pre_rmsd
                        .map_or_else(|| "default".to_owned(), |r| r.to_string()),
                    self.pb_clash_polish,
                    self.empirical_refine_top_k
                        .map_or_else(|| "all".to_owned(), |k| k.to_string()),
                    self.empirical_refine_evals
                        .unwrap_or(DEFAULT_EMPIRICAL_REFINE_EVALS),
                    self.pose_ranking.selection_policy(self.pose_ranking_pre_rmsd, self.pb_clash_polish),
                )
            }),
            precondition: self.precondition.as_str().to_owned(),
            search_evaluation_budget: self.search_evaluation_budget,
            cooperative: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BackendKind {
    Cpu,
    Cuda,
}

pub(crate) const CUDA_KERNELS: &str = "rust";
pub(crate) const CUDA_PTX_SOURCE: &str = "rust-bundled";

/// Requested CUDA kernel execution mapping for host-MC local optimization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CudaMappingKind {
    #[default]
    Auto,
    Thread,
    Warp,
    Block,
}

impl CudaMappingKind {
    pub(crate) fn parse(raw: &str) -> Result<Self, (u8, String)> {
        match raw {
            "auto" => Ok(Self::Auto),
            "thread" => Ok(Self::Thread),
            "warp" => Ok(Self::Warp),
            "block" => Ok(Self::Block),
            other => Err(usage_err(format!(
                "unsupported --cuda-mapping '{other}'; choose auto, thread, warp, block"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Thread => "thread",
            Self::Warp => "warp",
            Self::Block => "block",
        }
    }
}

pub(crate) fn grid_kernel_mapping_label(mapping: GridKernelMapping) -> &'static str {
    match mapping {
        GridKernelMapping::ThreadPerPose => "thread-per-pose",
        GridKernelMapping::WarpPerPose => "warp-per-pose",
        GridKernelMapping::BlockPerPose => "block-per-pose",
    }
}

/// Shared CLI validation for resident search and CUDA kernel mapping.
pub(crate) fn validate_cuda_execution_options(
    backend: BackendKind,
    resident_mc: bool,
    raw_mapping: Option<&str>,
    optimizer: OptimizerVariant,
) -> Result<CudaMappingKind, (u8, String)> {
    if resident_mc && backend != BackendKind::Cuda {
        return Err(usage_err("--resident-mc requires --backend cuda"));
    }
    if raw_mapping.is_some() && backend != BackendKind::Cuda {
        return Err(usage_err("--cuda-mapping applies only to --backend cuda"));
    }
    let cuda_mapping = CudaMappingKind::parse(raw_mapping.unwrap_or("auto"))?;
    if cuda_mapping == CudaMappingKind::Block {
        if resident_mc {
            return Err(usage_err(
                "--cuda-mapping block is unsupported with --resident-mc",
            ));
        }
        if !matches!(
            optimizer,
            OptimizerVariant::Opt00Bfgs | OptimizerVariant::Opt01Lbfgs
        ) {
            return Err(usage_err(
                "--cuda-mapping block requires --optimizer opt00 or opt01",
            ));
        }
    }
    if resident_mc && cuda_mapping == CudaMappingKind::Thread {
        return Err(usage_err(
            "--resident-mc always executes warp-per-chain kernels; --cuda-mapping thread is unsupported with --resident-mc",
        ));
    }
    if cuda_mapping == CudaMappingKind::Warp
        && !matches!(
            optimizer,
            OptimizerVariant::Opt00Bfgs | OptimizerVariant::Opt01Lbfgs
        )
    {
        return Err(usage_err(
            "--cuda-mapping warp supports only --optimizer opt00 or opt01",
        ));
    }
    if resident_mc
        && !matches!(
            optimizer,
            OptimizerVariant::Opt00Bfgs | OptimizerVariant::Opt01Lbfgs
        )
    {
        return Err(usage_err(
            "--resident-mc supports only --optimizer opt00 or opt01",
        ));
    }
    Ok(cuda_mapping)
}

/// Deterministically resolve the host-MC CUDA local-optimization mapping from
/// the requested policy, optimizer variant, ligand size, per-task
/// chain count (`exhaustiveness`), and the selected device's measured limits.
///
/// Crucially, `per_task_chains` is the single-task `exhaustiveness`, NOT the
/// packed homogeneous chunk size (`chunk.len() * exhaustiveness`). Because
/// `thread-per-pose` and `warp-per-pose` kernels differ slightly in FP32
/// reduction order, resolving solely from per-task inputs guarantees that a
/// task executed inside a packed `screen` or `dock --seeds` batch (whether in a
/// full chunk or a remainder chunk) selects the exact same kernel mapping and
/// produces bit-identical outcomes and `config_sha256` as running that task
/// solo in `dock`.
pub(crate) fn resolve_cuda_local_opt_mapping(
    requested: CudaMappingKind,
    optimizer: OptimizerVariant,
    atom_count: usize,
    active_torsions: usize,
    intra_pair_count: usize,
    per_task_chains: usize,
    launch_profile: DeviceLaunchProfile,
) -> Result<GridKernelMapping, CudaError> {
    Ok(match requested {
        CudaMappingKind::Thread => GridKernelMapping::ThreadPerPose,
        CudaMappingKind::Warp => GridKernelMapping::WarpPerPose,
        CudaMappingKind::Block => GridKernelMapping::BlockPerPose,
        CudaMappingKind::Auto => {
            let spec = CoopWorkloadSpec::new(
                u32::try_from(atom_count).map_err(|_| {
                    CudaError::InvalidInput("local optimizer atom count exceeds u32")
                })?,
                u32::try_from(active_torsions).map_err(|_| {
                    CudaError::InvalidInput("local optimizer torsion count exceeds u32")
                })?,
                u32::try_from(intra_pair_count).map_err(|_| {
                    CudaError::InvalidInput("local optimizer pair count exceeds u32")
                })?,
                u32::try_from(per_task_chains).map_err(|_| {
                    CudaError::InvalidInput("local optimizer pose count exceeds u32")
                })?,
                cuda_variant(optimizer),
            )?;
            let plan = select_execution_mapping(spec, launch_profile)?;
            let [thread, warp, _] = plan.candidates;
            // Only opt00 and opt01 support warp, and block remains opt-in.
            if plan.selected != ExecutionMapping::ThreadPerPose
                && matches!(
                    optimizer,
                    OptimizerVariant::Opt00Bfgs | OptimizerVariant::Opt01Lbfgs
                )
                && warp.estimated_active_warps_per_sm > 0
            {
                GridKernelMapping::WarpPerPose
            } else if thread.estimated_active_warps_per_sm > 0 {
                GridKernelMapping::ThreadPerPose
            } else {
                return Err(CudaError::LaunchLimit(
                    "no automatic local optimizer mapping fits the device launch profile",
                ));
            }
        }
    })
}

/// Canonical manifest fallback label when no CUDA batch executed (for example
/// a failure before device execution). Uses resolved kernel-mapping labels
/// whenever deterministic from CLI flags alone.
fn fallback_cuda_mapping_label(cfg: &DockArgs) -> &'static str {
    if cfg.resident_population() {
        return "thread-per-pose";
    }
    if cfg.resident_mc {
        return "warp-per-chain";
    }
    match cfg.cuda_mapping {
        CudaMappingKind::Thread => grid_kernel_mapping_label(GridKernelMapping::ThreadPerPose),
        CudaMappingKind::Warp => grid_kernel_mapping_label(GridKernelMapping::WarpPerPose),
        CudaMappingKind::Block => grid_kernel_mapping_label(GridKernelMapping::BlockPerPose),
        CudaMappingKind::Auto => {
            if !matches!(
                cfg.optimizer,
                OptimizerVariant::Opt00Bfgs | OptimizerVariant::Opt01Lbfgs
            ) {
                grid_kernel_mapping_label(GridKernelMapping::ThreadPerPose)
            } else {
                "auto"
            }
        }
    }
}

fn validate_resident_csa_budget(
    exhaustiveness: usize,
    steps: usize,
    local_evals: usize,
) -> Result<(), (u8, String)> {
    let poses = strategy_workspace_poses(SearchStrategyKind::Csa, exhaustiveness, steps);
    if u32::try_from(poses).is_err() || u32::try_from(local_evals).is_err() {
        return Err(usage_err(
            "--resident-csa bank, round width, or local evaluation cap exceeds the u32 device limit",
        ));
    }
    Ok(())
}

/// Pinned pair-potential profile selected by `--scoring`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScoringKind {
    Vina,
    Vinardo,
}

impl ScoringKind {
    pub(crate) fn parse(
        raw: &str,
        operation: fd_cli::capability::Operation,
        backend: BackendKind,
    ) -> Result<Self, (u8, String)> {
        use fd_cli::capability::Profile;
        let profile: Profile = raw.parse().map_err(|_| {
            usage_err(format!(
                "unsupported --scoring '{raw}'; choose vina, vinardo"
            ))
        })?;
        resolve_search_capability(operation, backend, profile, RefineDirectMode::None)?;
        match profile {
            Profile::Vina => Ok(Self::Vina),
            Profile::Vinardo => Ok(Self::Vinardo),
            _ => Err(usage_err(format!(
                "unsupported --scoring '{raw}'; choose vina, vinardo"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Vina => "vina",
            Self::Vinardo => "vinardo",
        }
    }

    pub(crate) fn profile(self) -> ScoringProfileId {
        match self {
            Self::Vina => ScoringProfileId::Vina,
            Self::Vinardo => ScoringProfileId::Vinardo,
        }
    }

    fn cuda(self) -> CudaScoringProfile {
        fd_cli::cuda_runtime::scoring_profile(self.profile())
    }
}

pub(crate) fn resolve_search_capability(
    operation: fd_cli::capability::Operation,
    backend: BackendKind,
    profile: fd_cli::capability::Profile,
    refinement: RefineDirectMode,
) -> Result<(), (u8, String)> {
    use fd_cli::capability::{self, Backend, ObjectiveMode, Operation, Request};
    let backend = match backend {
        BackendKind::Cpu => Backend::Cpu,
        BackendKind::Cuda => Backend::Cuda,
    };
    let request = Request {
        operation,
        mode: ObjectiveMode::Grid,
        backend,
        profile,
    };
    capability::resolve(request).map_err(|error| usage_err(error.to_string()))?;
    let operation = match refinement {
        RefineDirectMode::None => return Ok(()),
        RefineDirectMode::Rescore => Operation::Score,
        RefineDirectMode::Minimize => Operation::Minimize,
    };
    // `--refine-direct` is an explicit post-search CPU direct-sum stage
    // whose evaluations and timing are reported separately in the manifest.
    capability::resolve(Request {
        operation,
        mode: ObjectiveMode::Direct,
        backend: Backend::Cpu,
        profile,
    })
    .map_err(|error| usage_err(format!("--refine-direct: {error}")))?;
    Ok(())
}

impl BackendKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

#[derive(Clone)]
pub(crate) struct DockArgs {
    pub(crate) receptor_path: String,
    pub(crate) ligand_path: String,
    pub(crate) out_dir: String,
    pub(crate) box_spec: BoxSpec,
    pub(crate) backend: BackendKind,
    pub(crate) cuda_mapping: CudaMappingKind,
    pub(crate) resident_mc: bool,
    pub(crate) search_strategy: SearchStrategyKind,
    pub(crate) rmsd_metric: RmsdMetricKind,
    pub(crate) device_ordinal: i32,
    pub(crate) seed: u64,
    pub(crate) exhaustiveness: usize,
    pub(crate) num_modes: usize,
    pub(crate) mc_steps: BudgetValue,
    pub(crate) local_evals: BudgetValue,
    pub(crate) cpu_budget: CpuThreadBudget,
    pub(crate) optimizer: OptimizerVariant,
    /// An omitted optimizer may switch to L-BFGS above the dense BFGS dimension limit.
    pub(crate) auto_optimizer: bool,
    pub(crate) scoring: ScoringKind,
    pub(crate) spacing: f64,
    pub(crate) overwrite: bool,
    pub(crate) opt_ins: SearchOptIns,
}

impl DockArgs {
    fn cooperative(&self) -> bool {
        matches!(
            self.opt_ins.auto_budget,
            AutoBudgetPolicy::StericCooperativeV1 { .. }
        )
    }

    fn strategy_id(&self) -> &'static str {
        if self.opt_ins.steric_re8 {
            crate::manifest::STERIC_RE8
        } else if self.cooperative() {
            STERIC_COOPERATIVE_V1
        } else {
            self.search_strategy.strategy_id_str()
        }
    }

    fn resident_wide_auto(&self) -> bool {
        matches!(
            self.opt_ins.auto_budget,
            AutoBudgetPolicy::CudaResidentWideV1 { .. }
        )
    }

    fn resident_dof_v2_auto(&self) -> bool {
        matches!(
            self.opt_ins.auto_budget,
            AutoBudgetPolicy::CudaResidentDofV2 { .. }
        )
    }

    fn resolve_mc_steps(&self, heavy_atoms: usize, active_torsions: usize) -> usize {
        if let AutoBudgetPolicy::StericCooperativeV1 { evaluation_cap, .. } =
            self.opt_ins.auto_budget
        {
            // The controller checks a global 16 × steps ceiling. The actual
            // stop condition is the fixed evaluation quota of each slot.
            return evaluation_cap.div_ceil(STERIC_COOPERATIVE_WALKERS);
        }
        match self.mc_steps {
            BudgetValue::Auto if self.resident_wide_auto() => {
                resolve_resident_mc_auto_steps(active_torsions)
            }
            BudgetValue::Auto if self.resident_dof_v2_auto() => {
                resolve_resident_dof_v2_auto_steps(active_torsions)
            }
            budget => budget.resolve_mc_steps(heavy_atoms, active_torsions),
        }
    }

    fn resolve_local_evals(&self, active_torsions: usize) -> usize {
        match self.local_evals {
            BudgetValue::Auto if self.resident_wide_auto() => {
                resolve_resident_mc_auto_local_evals()
            }
            BudgetValue::Auto if self.resident_dof_v2_auto() => {
                resolve_resident_dof_v2_auto_local_evals(active_torsions)
            }
            budget => budget.resolve_local_evals(active_torsions),
        }
    }

    fn budget_policy(&self) -> &'static str {
        match self.opt_ins.auto_budget {
            AutoBudgetPolicy::StericCooperativeV1 { .. } => STERIC_COOPERATIVE_V1,
            AutoBudgetPolicy::CudaResidentWideV1 {
                auto_exhaustiveness,
            } if auto_exhaustiveness
                || self.mc_steps == BudgetValue::Auto
                || self.local_evals == BudgetValue::Auto =>
            {
                RESIDENT_WIDE_POLICY
            }
            AutoBudgetPolicy::CudaResidentDofV2 {
                auto_exhaustiveness,
            } if auto_exhaustiveness
                || self.mc_steps == BudgetValue::Auto
                || self.local_evals == BudgetValue::Auto =>
            {
                RESIDENT_DOF_V2_POLICY
            }
            _ => budget_policy_label(self.mc_steps, self.local_evals),
        }
    }

    /// Shared resolved science for this configuration. Auto budgets are
    /// `Preset`; every other field was resolved by the caller (`Explicit`).
    /// Capability constraints (backend, profile) stay with the operation.
    pub(crate) fn scientific_config(
        &self,
        search_box: SearchBox,
        mc_steps: usize,
        local_evals: usize,
        refine_direct: RefineDirectMode,
        refine_top_k: Option<usize>,
    ) -> Result<ResolvedScientificConfig, (u8, String)> {
        use fd_cli::scientific_policy::FieldOrigin::{Explicit, Preset};
        let budget_origin = |b: BudgetValue| match b {
            BudgetValue::Auto => Preset,
            BudgetValue::Explicit(_) => Explicit,
        };
        ResolvedScientificConfig::builder(search_box)
            .backend(match self.backend {
                BackendKind::Cpu => fd_cli::capability::Backend::Cpu,
                BackendKind::Cuda => fd_cli::capability::Backend::Cuda,
            })
            .profile(self.scoring.profile(), Explicit)
            .search_strategy(
                if self.cooperative() {
                    STERIC_COOPERATIVE_V1
                } else {
                    self.search_strategy.as_str()
                },
                if self.cooperative() { Preset } else { Explicit },
            )
            .exhaustiveness(
                self.exhaustiveness,
                if matches!(
                    self.opt_ins.auto_budget,
                    AutoBudgetPolicy::CudaResidentWideV1 {
                        auto_exhaustiveness: true
                    } | AutoBudgetPolicy::CudaResidentDofV2 {
                        auto_exhaustiveness: true
                    } | AutoBudgetPolicy::StericCooperativeV1 {
                        auto_exhaustiveness: true,
                        ..
                    }
                ) {
                    Preset
                } else {
                    Explicit
                },
            )
            .mc_steps(mc_steps, budget_origin(self.mc_steps))
            .local_evals(local_evals, budget_origin(self.local_evals))
            .optimizer(self.optimizer, Explicit)
            .seed(self.seed, Explicit)
            .rmsd_metric(self.rmsd_metric.as_str(), Explicit)
            .grid_spacing(self.spacing, Explicit)
            .refine_direct(refine_direct.as_str(), Explicit)
            .refine_top_k(refine_top_k, Explicit)
            .num_modes(self.num_modes, Explicit)
            .pose_selection(self.opt_ins.pose_selection)
            .build()
            .map_err(usage_err)
    }

    fn resident_population(&self) -> bool {
        self.opt_ins.resident_csa || self.opt_ins.resident_lga
    }

    fn search_execution(&self) -> &'static str {
        if self.cooperative() {
            self.strategy_id()
        } else if self.opt_ins.resident_lga {
            resident_lga::EXECUTION
        } else if self.opt_ins.resident_csa {
            "resident-csa"
        } else if self.resident_mc {
            crate::manifest::RESIDENT_MC_EXECUTION
        } else {
            "host-mc"
        }
    }

    fn rng_policy(&self) -> &'static str {
        if self.cooperative() && self.backend == BackendKind::Cuda {
            "pcg32-device-splitmix-v1+pcg64-host-steric-v1"
        } else if self.resident_population() {
            "pcg64-device-splitmix-v1"
        } else if self.resident_mc {
            "pcg32-device-splitmix-v1"
        } else {
            "pcg64-host-v1"
        }
    }

    pub(crate) fn optimizer_for_ligand(
        &self,
        active_torsions: usize,
    ) -> Result<OptimizerVariant, (u8, String)> {
        if self.cooperative() && self.optimizer != OptimizerVariant::Opt00Bfgs {
            return Err(usage_err(format!("{STERIC_COOPERATIVE_V1} requires opt00")));
        }
        if !opt00_dof_exceeds_limit(self.optimizer, active_torsions) {
            return Ok(self.optimizer);
        }
        if self.cooperative() {
            return Err(usage_err(format!(
                "{STERIC_COOPERATIVE_V1} requires opt00 and at most {MAX_BFGS_DIMENSION} ligand DOF, got {}",
                active_torsions.saturating_add(6)
            )));
        }
        if self.resident_population() {
            return Err(usage_err(format!(
                "--{} requires ligand DOF at most {MAX_BFGS_DIMENSION} for opt00",
                self.search_execution()
            )));
        }
        if self.resident_mc && self.opt_ins.search_evaluation_budget.is_some() {
            return Err(usage_err(format!(
                "counted CUDA --resident-mc requires opt00 and at most {MAX_BFGS_DIMENSION} ligand DOF, got {}. To run without a search cap, omit {SEARCH_EVALUATION_BUDGET_FLAG} and use --optimizer opt01",
                active_torsions.saturating_add(6)
            )));
        }
        if self.auto_optimizer {
            return Ok(OptimizerVariant::Opt01Lbfgs);
        }
        // Resident MC accepts no optimizer other than opt00 and opt01.
        let alternatives = if self.resident_mc {
            "opt01"
        } else {
            "opt01|opt02|opt03"
        };
        Err(usage_err(format!(
            "ligand DOF {} exceeds opt00 full-BFGS limit {MAX_BFGS_DIMENSION}; use --optimizer {alternatives}",
            active_torsions.saturating_add(6)
        )))
    }
}

#[derive(Clone)]
pub(crate) enum BoxSpec {
    JsonFile(String),
    Explicit { center: Vec3, size: Vec3 },
}

pub(crate) fn usage_err(msg: impl Into<String>) -> (u8, String) {
    (2, msg.into())
}

/// Effort limits derived from the search parameters with checked arithmetic:
/// `(mc_proposals, max_evaluations)`. Oversized values are a usage error.
pub(crate) fn checked_effort(
    exhaustiveness: usize,
    mc_steps: usize,
    local_evals: usize,
) -> Result<(u64, u64), (u8, String)> {
    let too_large = || {
        usage_err(format!(
            "search budget overflows: exhaustiveness={exhaustiveness}, mc_steps={mc_steps}, local_evals={local_evals}"
        ))
    };
    let to_u64 = |v: usize| u64::try_from(v).map_err(|_| too_large());
    let chains = to_u64(exhaustiveness)?;
    if u32::try_from(exhaustiveness).is_err() {
        return Err(usage_err(format!(
            "exhaustiveness {exhaustiveness} exceeds the {} chain limit",
            u32::MAX
        )));
    }
    let proposals = chains
        .checked_mul(to_u64(mc_steps)?)
        .ok_or_else(too_large)?;
    // Each chain may spend up to `1 + max_init_retries_per_chain` initialization
    // local optimizations before its `mc_steps` proposals; the search config
    // owns that retry bound.
    let init_attempts = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0))
        .map(|bounds| SearchConfig::new(bounds).max_init_retries_per_chain)
        .unwrap_or(4)
        .checked_add(1)
        .ok_or_else(too_large)?;
    let evaluations = chains
        .checked_mul(
            to_u64(mc_steps)?
                .checked_add(to_u64(init_attempts)?)
                .ok_or_else(too_large)?,
        )
        .and_then(|v| v.checked_mul(to_u64(local_evals).ok()?))
        .ok_or_else(too_large)?;
    Ok((proposals, evaluations))
}

/// [`checked_effort`] plus the CUDA kernel's `u32` per-pose evaluation limit,
/// so oversized budgets fail as usage errors before any grid is built.
pub(crate) fn checked_effort_for_backend(
    backend: BackendKind,
    exhaustiveness: usize,
    mc_steps: usize,
    local_evals: usize,
) -> Result<(u64, u64), (u8, String)> {
    if backend == BackendKind::Cuda && u32::try_from(local_evals).is_err() {
        return Err(usage_err(format!(
            "local_evals {local_evals} exceeds the CUDA backend limit of {}",
            u32::MAX
        )));
    }
    checked_effort(exhaustiveness, mc_steps, local_evals)
}

fn resident_init_attempts(explicit_starts: bool) -> u32 {
    if explicit_starts {
        1
    } else {
        McChunkOptions::default().max_init_attempts
    }
}

pub(crate) fn validate_resident_budget(
    mc_steps: usize,
    local_evals: usize,
    explicit_starts: bool,
) -> Result<(), (u8, String)> {
    if mc_steps
        .checked_add(resident_init_attempts(explicit_starts) as usize)
        .and_then(|n| n.checked_mul(local_evals))
        .is_none_or(|n| n > u32::MAX as usize)
    {
        return Err(usage_err(
            "--resident-mc per-chain evaluation budget exceeds the u32 device limit",
        ));
    }
    Ok(())
}

/// Phase time charged to a task whose search failed: preparation, the grid
/// build charged to it, and the failed search attempt.
pub(crate) fn failed_search_total_ms(prepare_ms: f64, build_ms: f64, search_ms: f64) -> f64 {
    prepare_ms + build_ms + search_ms
}

/// Removes completion manifests before any pose/score artifact so a partial
/// cleanup can never leave a stale "completed" manifest.
pub(crate) fn remove_stale_artifacts(dir: &Path, names: &[&str]) -> Result<(), (u8, String)> {
    for name in names {
        match fs::remove_file(dir.join(name)) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(exec_err(format!(
                    "cannot remove stale {}: {e}",
                    dir.join(name).display()
                )))
            }
        }
    }
    Ok(())
}

pub(crate) const RUN_ARTIFACTS: [&str; 4] =
    ["manifest.json", "poses.pdbqt", "poses.sdf", "scores.tsv"];
const MULTISEED_ARTIFACTS: [&str; 6] = [
    "multi_seed_manifest.json",
    "multi_seed_summary.tsv",
    "manifest.json",
    "poses.pdbqt",
    "poses.sdf",
    "scores.tsv",
];
const MULTISEED_SCHEMA: &str = "fd-dock-multiseed-v1";
const MULTISEED_DEVICE_BUDGET_BYTES: u64 = 512 * 1024 * 1024;

/// Build the prepared direct evaluator for `system` on first use and reuse it
/// afterwards, so its receptor cell list is not rebuilt per candidate.
fn cached_direct_evaluator<'s, 'a>(
    slot: &'s mut Option<fd_scoring::PreparedDirectEvaluator<'a>>,
    system: &'a MolecularSystem,
) -> Result<&'s fd_scoring::PreparedDirectEvaluator<'a>, (u8, String)> {
    if slot.is_none() {
        *slot = Some(fd_scoring::PreparedDirectEvaluator::new(system).map_err(exec_err)?);
    }
    Ok(slot.as_ref().expect("direct evaluator was just built"))
}

pub(crate) fn exec_err(msg: impl std::fmt::Display) -> (u8, String) {
    (1, msg.to_string())
}

/// Grid construction cost attributed to one run. A cache hit carries zeros so
/// shared grid time is never counted twice.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GridCharge {
    pub(crate) build_ms: f64,
    pub(crate) htod_ms: f64,
    pub(crate) kernel_ms: f64,
    pub(crate) dtoh_ms: f64,
}

/// CUDA batched fixed-chart local-optimizer evaluator (opt00..opt03) backed by
/// [`GpuReceptorGrid`] and [`GpuLocalOptWorkspace`]. Never falls back to CPU.
struct GpuGridEvaluator<'a> {
    device_diversity: bool,
    system: &'a MolecularSystem,
    gpu_grid: &'a GpuReceptorGrid,
    workspace: RefCell<GpuLocalOptWorkspace>,
    population_workspace: RefCell<Option<fd_cuda::population::GpuPopulationWorkspace>>,
    mapping: GridKernelMapping,
    heavy_indices: &'a [usize],
    device_ordinal: i32,
    charge: GridCharge,
    timing_acc: RefCell<Option<CudaExecutionSummary>>,
    last_error: RefCell<Option<String>>,
    fatal_cuda_error: RefCell<Option<String>>,
    observed_evaluations: Cell<usize>,
    failed_energy_only_evaluations: Cell<usize>,
}

impl GpuGridEvaluator<'_> {
    fn record_cuda_timing(&self, t: &PairBatchTiming) {
        let mut acc = self.timing_acc.borrow_mut();
        match acc.as_mut() {
            Some(summary) => {
                summary.batches_executed += 1;
                summary.htod_ms += t.htod_ms;
                summary.kernel_ms += t.kernel_ms;
                summary.dtoh_ms += t.dtoh_ms;
            }
            None => {
                *acc = Some(CudaExecutionSummary {
                    device_ordinal: self.device_ordinal,
                    device_name: t.device_name.clone(),
                    driver_version: t.driver_version,
                    compute_capability: t.compute_capability,
                    ptx_source: t.ptx_source.to_owned(),
                    kernel_mapping: grid_kernel_mapping_label(self.mapping).to_owned(),
                    batches_executed: 1,
                    grid_upload_ms: self.charge.htod_ms,
                    grid_kernel_ms: self.charge.kernel_ms,
                    grid_validate_dtoh_ms: self.charge.dtoh_ms,
                    htod_ms: t.htod_ms,
                    kernel_ms: t.kernel_ms,
                    dtoh_ms: t.dtoh_ms,
                });
            }
        }
    }
}

/// Explicit-start MC has one initialization solve, followed by one solve per
/// proposal. Count attempted proposals at the evaluator boundary so a search
/// error does not drop the proposals already handed to the optimizer.
struct EnsembleMcEvaluator<'a, E> {
    inner: &'a E,
    local_solves: Cell<usize>,
}

impl<E: PoseSearchEvaluator> PoseSearchEvaluator for EnsembleMcEvaluator<'_, E> {
    fn active_torsions(&self) -> usize {
        self.inner.active_torsions()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.inner.heavy_atom_indices()
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.inner.evaluate_pose(pose)
    }

    fn evaluate_batch(&self, poses: &[Pose]) -> Vec<Result<PoseEvaluation, EvalError>> {
        self.inner.evaluate_batch(poses)
    }

    fn optimize_batch(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        max_evaluations_per_pose: &[usize],
    ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError> {
        self.local_solves
            .set(self.local_solves.get() + starts.len());
        self.inner
            .optimize_batch(starts, config, max_evaluations_per_pose)
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        max_evaluations_per_pose: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        self.local_solves
            .set(self.local_solves.get() + starts.len());
        self.inner
            .optimize_batch_counted(starts, config, max_evaluations_per_pose)
    }
}

impl PoseSearchEvaluator for GpuGridEvaluator<'_> {
    fn population_diversity(&self) -> Option<&dyn fd_optim::mc_search::PopulationDiversity> {
        self.device_diversity.then_some(self)
    }

    fn active_torsions(&self) -> usize {
        self.system.kinematics.joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy_indices
    }

    fn evaluate_pose(&self, _pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        Err(EvalError::InvalidInput(
            "GpuGridEvaluator executes batched solves via evaluate_batch/optimize_batch",
        ))
    }

    fn evaluate_batch(&self, poses: &[Pose]) -> Vec<Result<PoseEvaluation, EvalError>> {
        if poses.is_empty() {
            return Vec::new();
        }
        if self.fatal_cuda_error.borrow().is_some() {
            self.failed_energy_only_evaluations.set(
                self.failed_energy_only_evaluations
                    .get()
                    .saturating_add(poses.len()),
            );
            return (0..poses.len())
                .map(|_| Err(EvalError::InvalidInput("CUDA execution previously failed")))
                .collect();
        }
        let pivot = self.system.kinematics.pivot_ref();
        let expected_torsions = self.active_torsions();
        let num_atoms = self.system.kinematics.reference_coords().len();
        let mut outcomes: Vec<Option<Result<PoseEvaluation, EvalError>>> =
            (0..poses.len()).map(|_| None).collect();
        let mut valid_indices = Vec::with_capacity(poses.len());
        let mut valid_starts = Vec::with_capacity(poses.len());

        for (idx, pose) in poses.iter().enumerate() {
            if let Err(err) = pose.validate() {
                outcomes[idx] = Some(Err(err));
                continue;
            }
            if pose.torsions.len() != expected_torsions {
                outcomes[idx] = Some(Err(EvalError::InvalidInput(
                    "pose torsion count disagrees with evaluator",
                )));
                continue;
            }
            let offset = pose.translation - pivot;
            let q = pose.orientation.canonicalize();
            let trans = [offset.x as f32, offset.y as f32, offset.z as f32];
            let quat = [q.w() as f32, q.x() as f32, q.y() as f32, q.z() as f32];
            let torsions: Vec<f32> = pose.torsions.iter().map(|&t| t as f32).collect();
            if !trans.iter().all(|v| v.is_finite())
                || !quat.iter().all(|v| v.is_finite())
                || !torsions.iter().all(|v| v.is_finite())
            {
                outcomes[idx] = Some(Err(EvalError::NonFinite(
                    "pose coordinates cannot be represented as finite f32",
                )));
                continue;
            }
            valid_indices.push(idx);
            valid_starts.push(LocalOptPoseF32 {
                translation: trans,
                orientation: quat,
                torsions,
            });
        }

        // Evaluate the exact start pose on device (0 optimizer steps: max_evaluations = 1).
        let eval_opts = LocalOptOptions {
            max_iterations: 1,
            max_evaluations: 1,
            ..LocalOptOptions::default()
        };
        let variant_params = LocalOptVariantParams::default();
        let max_batch_size = self.workspace.borrow().max_batch_size().max(1);

        for (idx_chunk, pose_chunk) in valid_indices
            .chunks(max_batch_size)
            .zip(valid_starts.chunks(max_batch_size))
        {
            let batch_res = match self
                .workspace
                .borrow_mut()
                .minimize_batch_with_variant_and_mapping(
                    self.gpu_grid,
                    CudaLocalOptimizerVariant::Opt00Bfgs,
                    self.mapping,
                    pose_chunk,
                    eval_opts,
                    variant_params,
                ) {
                Ok(res) => res,
                Err(err) => {
                    let msg = err.to_string();
                    *self.last_error.borrow_mut() = Some(msg.clone());
                    *self.fatal_cuda_error.borrow_mut() = Some(msg);
                    for &orig_idx in idx_chunk {
                        outcomes[orig_idx] = Some(Err(EvalError::InvalidInput(
                            "CUDA evaluate_batch execution failed",
                        )));
                    }
                    break;
                }
            };
            self.record_cuda_timing(&batch_res.timing);
            if batch_res.results.len() != idx_chunk.len() {
                let msg = "CUDA evaluate_batch returned mismatched result count".to_owned();
                *self.last_error.borrow_mut() = Some(msg.clone());
                *self.fatal_cuda_error.borrow_mut() = Some(msg);
                for &orig_idx in idx_chunk {
                    outcomes[orig_idx] = Some(Err(EvalError::InvalidInput(
                        "CUDA evaluate_batch returned mismatched result count",
                    )));
                }
                break;
            }
            for (&orig_idx, gpu_out) in idx_chunk.iter().zip(batch_res.results) {
                self.observed_evaluations
                    .set(self.observed_evaluations.get().saturating_add(1));
                let eval = (|| -> Result<PoseEvaluation, EvalError> {
                    if gpu_out.termination == LocalOptTermination::NumericalFailure {
                        return Err(EvalError::NonFinite(
                            "CUDA pose evaluation reported numerical failure",
                        ));
                    }
                    let offset = Vec3::new(
                        f64::from(gpu_out.pose.translation[0]),
                        f64::from(gpu_out.pose.translation[1]),
                        f64::from(gpu_out.pose.translation[2]),
                    );
                    let orientation = UnitQuaternion::new_normalized(
                        f64::from(gpu_out.pose.orientation[0]),
                        f64::from(gpu_out.pose.orientation[1]),
                        f64::from(gpu_out.pose.orientation[2]),
                        f64::from(gpu_out.pose.orientation[3]),
                    )?
                    .canonicalize();
                    let torsions = gpu_out
                        .pose
                        .torsions
                        .iter()
                        .map(|&t| wrap_angle_pi(f64::from(t)))
                        .collect::<Result<Vec<_>, _>>()?;
                    let kinematics_pose = Pose {
                        translation: offset,
                        orientation,
                        torsions,
                    };
                    let mut atom_coords = vec![Vec3::ZERO; num_atoms];
                    self.system
                        .kinematics
                        .apply_pose(&kinematics_pose, &mut atom_coords)?;
                    let energy = PoseEnergy {
                        intermolecular: f64::from(gpu_out.inter_energy),
                        intramolecular: f64::from(gpu_out.intra_energy),
                        box_penalty: f64::from(gpu_out.box_penalty),
                        constraint_penalty: 0.0,
                        search_objective: f64::from(gpu_out.total_energy),
                    };
                    if !energy.is_finite() || atom_coords.iter().any(|c| !c.is_finite()) {
                        return Err(EvalError::NonFinite(
                            "CUDA pose evaluation produced non-finite output",
                        ));
                    }
                    Ok(PoseEvaluation {
                        energy,
                        atom_coords,
                        // Population strategies (LGA) only consume energy and atom_coords from evaluate_batch.
                        param_gradient: vec![0.0; 6 + expected_torsions],
                    })
                })();
                outcomes[orig_idx] = Some(eval);
            }
        }

        outcomes
            .into_iter()
            .map(|entry| {
                let res = entry.unwrap_or(Err(EvalError::InvalidInput(
                    "CUDA evaluate_batch aborted after earlier device error",
                )));
                match &res {
                    Ok(ev) if ev.energy.is_finite() => {}
                    _ => {
                        self.failed_energy_only_evaluations
                            .set(self.failed_energy_only_evaluations.get().saturating_add(1));
                    }
                }
                res
            })
            .collect()
    }

    fn optimize_batch(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        max_evaluations_per_pose: &[usize],
    ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError> {
        self.optimize_batch_counted(starts, config, max_evaluations_per_pose)
            .map(|rows| rows.into_iter().map(|row| row.result).collect())
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        max_evaluations_per_pose: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        if self.fatal_cuda_error.borrow().is_some() {
            return Err(SearchError::Evaluation(EvalError::InvalidInput(
                "CUDA execution previously failed",
            )));
        }
        if starts.len() != max_evaluations_per_pose.len() {
            return Err(SearchError::InvalidConfig(
                "starts and max_evaluations_per_pose lengths must match",
            ));
        }
        if starts.is_empty() {
            return Ok(Vec::new());
        }
        let variant = cuda_variant(config.variant);
        let variant_params = cuda_variant_params(config);

        // Group batch indices by evaluation budget so unequal chain quotas stay exact.
        let mut by_budget: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, &budget) in max_evaluations_per_pose.iter().enumerate() {
            if budget == 0 {
                return Err(SearchError::InvalidConfig(
                    "max_evaluations budget must be positive",
                ));
            }
            by_budget.entry(budget).or_default().push(idx);
        }

        let max_batch_size = self.workspace.borrow().max_batch_size().max(1);
        let mut outcomes: Vec<Option<CountedLocalOptResult>> =
            (0..starts.len()).map(|_| None).collect();

        for (budget, indices) in by_budget {
            let gpu_opts = cuda_opt_options(config, budget)?;

            for sub_indices in indices.chunks(max_batch_size) {
                let mut gpu_starts = Vec::with_capacity(sub_indices.len());
                for &idx in sub_indices {
                    gpu_starts.push(cuda_opt_start(&starts[idx], self.system)?);
                }

                let batch_res = self
                    .workspace
                    .borrow_mut()
                    .minimize_batch_with_variant_and_mapping(
                        self.gpu_grid,
                        variant,
                        self.mapping,
                        &gpu_starts,
                        gpu_opts,
                        variant_params,
                    )
                    .map_err(|err| {
                        let msg = err.to_string();
                        *self.last_error.borrow_mut() = Some(msg.clone());
                        *self.fatal_cuda_error.borrow_mut() = Some(msg);
                        SearchError::Evaluation(EvalError::InvalidInput(
                            "CUDA minimize_batch execution failed",
                        ))
                    })?;

                self.record_cuda_timing(&batch_res.timing);

                if batch_res.results.len() != sub_indices.len() {
                    let msg = format!(
                        "CUDA minimize_batch returned mismatched result count: expected {}, got {}",
                        sub_indices.len(),
                        batch_res.results.len()
                    );
                    *self.last_error.borrow_mut() = Some(msg.clone());
                    *self.fatal_cuda_error.borrow_mut() = Some(msg);
                    return Err(SearchError::EvaluatorMismatch(
                        "CUDA minimize_batch returned mismatched result count",
                    ));
                }

                for (&orig_idx, gpu_out) in sub_indices.iter().zip(batch_res.results) {
                    self.observed_evaluations.set(
                        self.observed_evaluations
                            .get()
                            .saturating_add(gpu_out.evaluations as usize),
                    );
                    // Conversion may reject a pose after the device has already
                    // spent its quota. Keep the reported work for that lane.
                    let work = LocalOptWork::joint(gpu_out.evaluations as usize);
                    outcomes[orig_idx] = Some(CountedLocalOptResult::complete(
                        cuda_opt_outcome(gpu_out, self.system),
                        work,
                    ));
                }
            }
        }

        Ok(outcomes
            .into_iter()
            .map(|entry| entry.expect("all batch entries populated"))
            .collect())
    }
}

/// A failed search with the evaluations and timing already spent before failure.
#[derive(Debug)]
pub(crate) struct SearchFailure {
    pub(crate) exit_code: u8,
    pub(crate) message: String,
    pub(crate) total_evaluations: usize,
    /// Verified proposal count when available after a resident failure.
    resident_proposals: Option<usize>,
    pub(crate) evaluations_complete: bool,
    pub(crate) search_ms: f64,
    pub(crate) cuda_kernel_ms: f64,
    pub(crate) cuda_htod_ms: f64,
    pub(crate) cuda_dtoh_ms: f64,
}

impl From<(u8, String)> for SearchFailure {
    fn from((exit_code, message): (u8, String)) -> Self {
        Self {
            resident_proposals: Some(0),
            evaluations_complete: true,
            exit_code,
            message,
            total_evaluations: 0,
            search_ms: 0.0,
            cuda_kernel_ms: 0.0,
            cuda_htod_ms: 0.0,
            cuda_dtoh_ms: 0.0,
        }
    }
}

impl From<SearchFailure> for (u8, String) {
    fn from(f: SearchFailure) -> Self {
        (f.exit_code, f.message)
    }
}

/// Key identifying tasks with identical receptor, ligand, box, spacing, profile,
/// optimizer, kernel, execution mode, and per-task scientific budgets (differing
/// at most in `seed`), eligible for exact-parity single-launch GPU packing.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct HomogeneousBatchKey {
    final_selection_bits: (Option<u64>, Option<u64>),
    receptor_sha256: String,
    receptor_pdbqt_sha256: String,
    ligand_sha256: String,
    ligand_pdbqt_sha256: String,
    box_center_bits: [u64; 3],
    box_size_bits: [u64; 3],
    penalty_stiffness_bits: u64,
    spacing_bits: u64,
    scoring: &'static str,
    optimizer: &'static str,
    cuda_mapping: &'static str,
    search_execution: &'static str,
    explicit_starts: bool,
    device_diversity: bool,
    search_strategy: &'static str,
    rmsd_metric: &'static str,
    exhaustiveness: usize,
    mc_steps: usize,
    local_evals: usize,
    num_modes: usize,
}

fn zero_eval_batch_failures_with_timing(
    count: usize,
    exit_code: u8,
    message: String,
    search_ms_per_task: f64,
    cuda_kernel_ms_per_task: f64,
    cuda_htod_ms_per_task: f64,
    cuda_dtoh_ms_per_task: f64,
) -> Vec<Result<SearchRun, SearchFailure>> {
    (0..count)
        .map(|_| {
            Err(SearchFailure {
                resident_proposals: Some(0),
                evaluations_complete: true,
                exit_code,
                message: message.clone(),
                total_evaluations: 0,
                search_ms: search_ms_per_task,
                cuda_kernel_ms: cuda_kernel_ms_per_task,
                cuda_htod_ms: cuda_htod_ms_per_task,
                cuda_dtoh_ms: cuda_dtoh_ms_per_task,
            })
        })
        .collect()
}

fn zero_eval_batch_failures(
    count: usize,
    exit_code: u8,
    message: String,
) -> Vec<Result<SearchRun, SearchFailure>> {
    zero_eval_batch_failures_with_timing(count, exit_code, message, 0.0, 0.0, 0.0, 0.0)
}

fn per_task_batch_failures(
    exit_code: u8,
    message: String,
    task_evaluations: Vec<usize>,
    search_ms_per_task: f64,
    cuda_kernel_ms_per_task: f64,
    cuda_htod_ms_per_task: f64,
    cuda_dtoh_ms_per_task: f64,
) -> Vec<Result<SearchRun, SearchFailure>> {
    task_evaluations
        .into_iter()
        .map(|total_evaluations| {
            Err(SearchFailure {
                resident_proposals: None,
                evaluations_complete: true,
                exit_code,
                message: message.clone(),
                total_evaluations,
                search_ms: search_ms_per_task,
                cuda_kernel_ms: cuda_kernel_ms_per_task,
                cuda_htod_ms: cuda_htod_ms_per_task,
                cuda_dtoh_ms: cuda_dtoh_ms_per_task,
            })
        })
        .collect()
}

fn cpu_search_failure(
    exit_code: u8,
    message: String,
    work: LocalOptWork,
    evaluations_unresolved: bool,
    observed_evaluations: Option<usize>,
    search_ms: f64,
) -> SearchFailure {
    let total = work
        .joint_evaluations
        .checked_add(work.energy_only_evaluations)
        .and_then(|total| total.checked_add(work.other_evaluations));
    let observed_evaluations = observed_evaluations.unwrap_or_default();
    SearchFailure {
        resident_proposals: None,
        evaluations_complete: !evaluations_unresolved
            && total.is_some_and(|total| observed_evaluations <= total),
        exit_code,
        message,
        total_evaluations: total.unwrap_or(usize::MAX).max(observed_evaluations),
        search_ms,
        cuda_kernel_ms: 0.0,
        cuda_htod_ms: 0.0,
        cuda_dtoh_ms: 0.0,
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn resident_csa_failure(
    exit_code: u8,
    message: String,
    work: fd_cuda::population::ResidentCsaWork,
    started: Instant,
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
            "CUDA resident CSA search failed (evaluations={total_evaluations}, accounting={qualifier}, unresolved_reservation={}): {message}",
            work.unresolved
        ),
        total_evaluations,
        resident_proposals: None,
        evaluations_complete,
        search_ms: started.elapsed().as_secs_f64() * 1000.0,
        cuda_kernel_ms: 0.0,
        cuda_htod_ms: 0.0,
        cuda_dtoh_ms: 0.0,
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn resident_csa_candidate(
    candidate: fd_cuda::population::ResidentCsaCandidate,
    feasible: bool,
    system: &MolecularSystem,
    heavy_indices: &[usize],
) -> Result<CandidatePose, SearchError> {
    let summary = candidate.summary;
    let termination = match summary.status {
        0 => LocalOptTermination::GradientConverged,
        1 => LocalOptTermination::MaximumIterations,
        2 => LocalOptTermination::MaximumEvaluations,
        5 => LocalOptTermination::BestStateNotConverged,
        _ => {
            return Err(SearchError::EvaluatorMismatch(
                "resident CSA bank returned an ineligible pose",
            ));
        }
    };
    let outcome = cuda_opt_outcome(
        fd_cuda::LocalOptPoseResult {
            pose: candidate.pose,
            inter_energy: summary.inter_energy,
            intra_energy: summary.intra_energy,
            box_penalty: summary.box_penalty,
            total_energy: summary.total_energy,
            gradient_norm: summary.gradient_norm,
            max_box_violation: summary.max_box_violation,
            iterations: summary.iterations,
            evaluations: summary.evaluations,
            line_search_steps: summary.line_search_steps,
            termination,
        },
        system,
    )?;
    let heavy_coords = heavy_indices
        .iter()
        .map(|&i| outcome.atom_coords[i])
        .collect();
    Ok(CandidatePose {
        candidate_id: candidate.candidate_id,
        chain_id: candidate.chain_id as usize,
        proposal_index: candidate.proposal_index as usize,
        pose: outcome.pose,
        energy: outcome.energy,
        heavy_coords,
        atom_coords: outcome.atom_coords,
        local_termination: outcome.termination,
        local_truncated: outcome.termination.is_truncated(),
        local_evaluations: outcome.evaluations,
        local_iterations: outcome.iterations,
        max_box_violation_angstrom: candidate.box_violation,
        feasible,
    })
}

fn search_cpu_mc_batch<E: PoseSearchEvaluator>(
    evaluator: &E,
    configs: &[SearchConfig],
    first_charge: GridCharge,
) -> (Vec<Result<SearchRun, SearchFailure>>, usize) {
    let start = Instant::now();
    let results = run_mc_search_batch_counted(evaluator, configs, None);
    let search_ms = start.elapsed().as_secs_f64() * 1000.0 * (1.0 / configs.len() as f64);
    match results {
        Ok(results) => {
            let runs = results
                .into_iter()
                .enumerate()
                .map(|(i, counted)| {
                    Ok(SearchRun {
                        cooperative: None,
                        search: counted.result,
                        failed_energy_only_evaluations: 0,
                        search_ms,
                        cuda: None,
                        charge: if i == 0 {
                            first_charge
                        } else {
                            GridCharge::default()
                        },
                    })
                })
                .collect();
            (runs, 1)
        }
        Err(batch_err) => {
            let (exit_code, message) = exec_err(format!("MC search failed: {}", batch_err.error));
            let failures = batch_err
                .task_work
                .into_iter()
                .zip(batch_err.task_unresolved_evaluations)
                .zip(batch_err.task_indeterminate_evaluations)
                .map(|((work, unresolved), indeterminate)| {
                    Err(cpu_search_failure(
                        exit_code,
                        message.clone(),
                        work,
                        unresolved > 0 || indeterminate,
                        // CPU workers attach observations to the individual start's receipt.
                        None,
                        search_ms,
                    ))
                })
                .collect();
            (failures, 0)
        }
    }
}

/// Number of start poses the strategy's initialization consumes.
fn strategy_initial_pose_count(
    strategy: SearchStrategyKind,
    exhaustiveness: usize,
    resolved_mc_steps: usize,
) -> usize {
    match strategy_config_for(strategy, exhaustiveness, resolved_mc_steps) {
        StrategyConfig::McChains => exhaustiveness.max(1),
        StrategyConfig::Lga(cfg) => cfg.population_size,
        StrategyConfig::Csa(cfg) => cfg.bank_size,
    }
}

/// `--init-sampler halton|torsion-bank`: customize starting states inside the
/// search box. `halton` replaces each strategy's random initialization with
/// explicit seeded full poses and zero retries (no random fallback).
/// `torsion-bank` pre-selects a deterministic low-strain, torsionally diverse
/// conformer vector per chain while preserving normal box-translation and
/// orientation initialization retries on steric clash or infeasibility.
/// A no-op for `random`.
fn apply_init_sampler(
    search_cfg: &mut SearchConfig,
    cfg: &DockArgs,
    system: &MolecularSystem,
    ligand: &PreparedMolecule,
) -> Result<(), (u8, String)> {
    let torsions = ligand.active_torsion_count;
    match cfg.opt_ins.init_sampler {
        InitSamplerKind::Random => Ok(()),
        InitSamplerKind::Halton => {
            // Population and bank sizes depend only on exhaustiveness, not on the budget.
            let count = strategy_initial_pose_count(cfg.search_strategy, cfg.exhaustiveness, 1);
            let sampler =
                HaltonPoseSampler::scrambled(search_cfg.search_box, torsions, search_cfg.seed)
                    .map_err(|e| usage_err(format!("--init-sampler halton: {e}")))?;
            let poses = sampler
                .poses(1, count)
                .map_err(|e| usage_err(format!("--init-sampler halton: {e}")))?;
            search_cfg.initial_poses = Some(poses);
            search_cfg.initial_torsions = None;
            search_cfg.max_init_retries_per_chain = 0;
            Ok(())
        }
        InitSamplerKind::TorsionBank => {
            let count = strategy_initial_pose_count(cfg.search_strategy, cfg.exhaustiveness, 1);
            let bank = build_torsion_bank_vectors(
                system,
                ligand,
                search_cfg.seed,
                search_cfg.ligand_identity_hash,
                count,
            )?;
            search_cfg.initial_poses = None;
            search_cfg.initial_torsions = bank;
            Ok(())
        }
    }
}

/// Build `num_starts` deterministic per-chain torsion vectors drawn from a
/// low-strain, torsionally diverse conformer bank.
///
/// Strictly ligand-only (intramolecular Vina/Vinardo + empirical torsion strain;
/// zero receptor or crystal coordinate access). Rotates only declared active
/// rotatable bonds, preserving tetrahedral R/S chirality, E/Z double-bond
/// geometry, and ring conformations unchanged. Returns `None` only if no finite
/// intramolecular conformer could be evaluated (falling back to standard random
/// torsion draws).
fn build_torsion_bank_vectors(
    system: &MolecularSystem,
    ligand: &PreparedMolecule,
    seed: u64,
    ligand_identity_hash: u64,
    num_starts: usize,
) -> Result<Option<Vec<Vec<f64>>>, (u8, String)> {
    use fd_chem::descriptors::build_static_chem_topology;
    use fd_optim::adaptive_search::select_diverse_torsion_bank;
    use fd_scoring::empirical::terms::eval_torsion_strain;
    use fd_scoring::empirical::HydrogenGeometryMode;

    let n_tors = system.kinematics.joints().len();
    if n_tors == 0 {
        return Ok(Some(vec![Vec::new(); num_starts]));
    }
    let lig_topo = build_static_chem_topology(ligand, HydrogenGeometryMode::Explicit)
        .map_err(|e| exec_err(format!("--init-sampler torsion-bank descriptors: {e}")))?;
    let sample_count = num_starts.saturating_mul(4).max(64);
    let mut bank_rng = derive_stream_rng(
        seed,
        ligand_identity_hash ^ 0x4D43_4F4E,
        0,
        RngPhase::Initialization,
        0,
        0,
    );
    let mut coords = vec![Vec3::ZERO; lig_topo.atoms.len()];
    let mut scored: Vec<(f64, Vec<f64>)> = Vec::with_capacity(sample_count);

    for _ in 0..sample_count {
        let torsions: Vec<f64> = (0..n_tors)
            .map(|_| bank_rng.uniform_range(-std::f64::consts::PI, std::f64::consts::PI))
            .collect();
        let probe = Pose {
            translation: Vec3::ZERO,
            orientation: UnitQuaternion::IDENTITY,
            torsions,
        };
        if system.kinematics.apply_pose(&probe, &mut coords).is_err() {
            continue;
        }
        let mut intra = 0.0;
        let mut ok = true;
        for &(a, b) in &system.intra_pairs {
            let (left, right) = (&system.ligand_sites[a], &system.ligand_sites[b]);
            match system.scorer.evaluate(
                &left.site_at(coords[left.atom_index]),
                &right.site_at(coords[right.atom_index]),
            ) {
                Ok(pair) if pair.energy.is_finite() => intra += pair.energy,
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let strain = eval_torsion_strain(&lig_topo, &coords, None)
            .map(|(e, _)| e)
            .unwrap_or(f64::INFINITY);
        let score = intra + 0.25 * strain;
        if score.is_finite() {
            scored.push((score, probe.torsions));
        }
    }
    let bank = select_diverse_torsion_bank(&scored, num_starts, 0.6);
    if bank.is_empty() {
        return Ok(None);
    }
    if bank.len() == num_starts {
        return Ok(Some(bank));
    }
    Ok(Some(
        (0..num_starts)
            .map(|chain| bank[chain % bank.len()].clone())
            .collect(),
    ))
}

fn resident_chain_starts(
    config: &SearchConfig,
    system: &MolecularSystem,
) -> Result<Vec<LocalOptPoseF32>, (u8, String)> {
    generate_resident_starts::<false>(config, system, Vec::new())
}

fn resident_chain_starts_reusing(
    config: &SearchConfig,
    system: &MolecularSystem,
    poses: Vec<LocalOptPoseF32>,
) -> Result<Vec<LocalOptPoseF32>, (u8, String)> {
    if poses.len() != config.num_chains {
        return resident_chain_starts(config, system);
    }
    generate_resident_starts::<true>(config, system, poses)
}

// Specialize the cold path so it does not branch on reuse inside the chain loop.
fn generate_resident_starts<const REUSE: bool>(
    config: &SearchConfig,
    system: &MolecularSystem,
    mut poses: Vec<LocalOptPoseF32>,
) -> Result<Vec<LocalOptPoseF32>, (u8, String)> {
    if let Some(starts) = &config.initial_poses {
        if starts.len() != config.num_chains || config.max_init_retries_per_chain != 0 {
            return Err(usage_err(
                "explicit resident starts require one pose per chain and zero retries",
            ));
        }
        return starts
            .iter()
            .map(|pose| cuda_opt_start(pose, system).map_err(exec_err))
            .collect();
    }
    let pivot = system.kinematics.pivot_ref();
    let torsions = system.kinematics.joints().len();
    if let Some(bank) = &config.initial_torsions {
        if bank.len() != config.num_chains
            || bank
                .iter()
                .any(|t| t.len() != torsions || t.iter().any(|v| !v.is_finite()))
        {
            return Err(usage_err(
                "initial torsion bank must provide one finite torsion vector per chain",
            ));
        }
    }
    let min = config.search_box.min_corner();
    let max = config.search_box.max_corner();
    if !REUSE {
        poses = Vec::with_capacity(config.num_chains);
    }
    for chain in 0..config.num_chains {
        let mut rng = derive_stream_rng(
            config.seed,
            config.ligand_identity_hash,
            chain,
            RngPhase::Initialization,
            0,
            0,
        );
        let pos = Vec3::new(
            rng.uniform_range(min.x, max.x),
            rng.uniform_range(min.y, max.y),
            rng.uniform_range(min.z, max.z),
        ) - pivot;
        let q = rng.uniform_rotation().map_err(exec_err)?.canonicalize();
        let angles = (0..torsions)
            .map(|_| rng.uniform_range(-std::f64::consts::PI, std::f64::consts::PI) as f32);
        let chain_torsions = if REUSE {
            let mut values = std::mem::take(&mut poses[chain].torsions);
            values.clear();
            values.reserve_exact(torsions);
            match &config.initial_torsions {
                Some(bank) => values.extend(bank[chain].iter().map(|&angle| angle as f32)),
                None => values.extend(angles),
            }
            values
        } else {
            match &config.initial_torsions {
                Some(bank) => bank[chain].iter().map(|&angle| angle as f32).collect(),
                None => angles.collect(),
            }
        };
        let pose = LocalOptPoseF32 {
            translation: [pos.x as f32, pos.y as f32, pos.z as f32],
            orientation: [q.w() as f32, q.x() as f32, q.y() as f32, q.z() as f32],
            torsions: chain_torsions,
        };
        if REUSE {
            poses[chain] = pose;
        } else {
            poses.push(pose);
        }
    }
    Ok(poses)
}

/// Explicit block mapping reserves its incident-pair index with the workspace,
/// so that an allocation failure is reported as a workspace failure.
fn create_dock_local_opt_workspace(
    session: &CudaSession,
    grid: &GpuReceptorGrid,
    ligand: &LocalOptLigandDesc,
    weights: fd_cuda::FdVinaWeightsF32,
    poses: usize,
    cuda_mapping: CudaMappingKind,
) -> Result<GpuLocalOptWorkspace, CudaError> {
    let mut workspace = session.create_local_opt_workspace(grid, ligand, weights, poses)?;
    if cuda_mapping == CudaMappingKind::Block {
        workspace.reserve_block_index()?;
    }
    Ok(workspace)
}

/// Device bytes of the workspace [`create_dock_local_opt_workspace`] builds.
fn local_opt_device_estimator(
    cuda_mapping: CudaMappingKind,
) -> fn(usize, usize, usize, usize, usize) -> Option<u64> {
    if cuda_mapping == CudaMappingKind::Block {
        GpuLocalOptWorkspace::estimate_block_workspace_device_bytes
    } else {
        GpuLocalOptWorkspace::estimate_workspace_device_bytes
    }
}

fn max_tasks_for_device_budget(
    task_count: usize,
    chains_per_task: usize,
    device_budget_bytes: u64,
    estimate_bytes: impl Fn(usize) -> Option<u64>,
) -> Result<usize, (u8, String)> {
    let chains = chains_per_task.max(1);
    let max_by_u32 = u32::MAX as usize / chains;
    if max_by_u32 == 0 {
        return Err(exec_err(format!(
            "chains per task ({chains}) exceeds CUDA u32 indexing limit"
        )));
    }
    let upper = task_count.min(max_by_u32).max(1);
    if device_budget_bytes == u64::MAX {
        return Ok(upper);
    }
    let single_task_bytes = estimate_bytes(chains).ok_or_else(|| {
        exec_err(format!(
            "CUDA workspace size overflow for 1 task ({chains} chains)"
        ))
    })?;
    if single_task_bytes > device_budget_bytes {
        return Err(exec_err(format!(
            "CUDA workspace for 1 task ({chains} chains, {single_task_bytes} bytes) exceeds {device_budget_bytes}-byte launch budget"
        )));
    }
    if upper <= 1 {
        return Ok(upper);
    }
    let mut cap = 1usize;
    let mut step = 1usize;
    while step <= upper {
        let total_chains = step.saturating_mul(chains);
        if estimate_bytes(total_chains).is_some_and(|b| b <= device_budget_bytes) {
            cap = step;
            if step == upper {
                break;
            }
            step = step.saturating_mul(2).min(upper);
        } else {
            break;
        }
    }
    if cap < upper {
        let mut lo = cap;
        let mut hi = step.min(upper);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let total_chains = mid.saturating_mul(chains);
            if estimate_bytes(total_chains).is_some_and(|b| b <= device_budget_bytes) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        cap = lo;
    }
    Ok(cap)
}

enum ParquetSources {
    Preview([Vec<u8>; 2]),
    Canonical([crate::result_dataset::VerifiedInput; 2]),
}

/// Convert original selected indices into swaps for every aligned column.
/// Record coordinates and pose torsion vectors stay in their original allocations.
fn selection_swaps(n: usize, selected: &[usize]) -> Result<Vec<usize>, (u8, String)> {
    let mut at: Vec<_> = (0..n).collect();
    let mut position = at.clone();
    let mut swaps = Vec::with_capacity(selected.len());
    for (dst, &old) in selected.iter().enumerate() {
        let src = position
            .get(old)
            .copied()
            .filter(|&p| p >= dst)
            .ok_or_else(|| exec_err("invalid or duplicate empirical selection"))?;
        swaps.push(src);
        position.swap(old, at[dst]);
        at.swap(dst, src);
    }
    Ok(swaps)
}

struct EmpiricalReceptor {
    chemistry: fd_scoring::empirical::ReceptorChemCache,
    charge: u64,
}

/// Only active screen tasks retain this data. The input loader authenticates
/// both files before it reuses the exact same immutable molecule allocation.
#[derive(Default)]
pub(crate) struct EmpiricalReuse {
    source: std::sync::Weak<PreparedMolecule>,
    prior: std::sync::Weak<EmpiricalReceptor>,
}

fn empirical_receptor(
    receptor: &PreparedMolecule,
) -> Result<fd_scoring::empirical::ReceptorChemCache, (u8, String)> {
    fd_chem::descriptors::build_receptor_chem_cache(
        receptor,
        fd_scoring::empirical::HydrogenGeometryMode::Explicit,
        8.0,
    )
    .map_err(|e| exec_err(format!("empirical receptor cache: {e}")))
}

/// Everything one docking task needs before a receptor grid exists.
pub(crate) struct PreparedDock {
    pub(crate) cfg: DockArgs,
    receptor: std::sync::Arc<PreparedMolecule>,
    empirical_receptor: Option<std::sync::Arc<EmpiricalReceptor>>,
    ligand: PreparedMolecule,
    receptor_bytes: Vec<u8>,
    ligand_bytes: Vec<u8>,
    ligand_pdbqt_bytes: Option<Vec<u8>>,
    parquet_sources: Option<ParquetSources>,
    /// Canonical multi-seed capture: the finalized run record is kept in memory
    /// instead of publishing a per-seed dataset.
    manifest_capture: Option<std::sync::Mutex<Option<RunManifestInput>>>,
    pub(crate) db_capture: Option<Box<DbCapture>>,
    search_box: SearchBox,
    box_source: String,
    system: MolecularSystem,
    heavy_indices: Vec<usize>,
    resolved_mc_steps: usize,
    resolved_local_evals: usize,
    search_cfg: SearchConfig,
    /// Opt-in restraints resolved to prepared atom order (WS18); CPU search only.
    restraint_set: Option<RestraintSet>,
    rmsd_info: RmsdMetricInfo,
    /// Internal packing preserves the solo configuration hash. Execution
    /// telemetry still records the actual ragged kernel.
    pub(crate) automatic_ragged_packing: bool,
    resident_candidate_ns: Option<AtomicU64>,
    /// Wall time spent in `prepare` (file reads, parsing, system construction).
    prepare_ms: f64,
}

/// How `finish` computes the reported `total_ms`.
#[derive(Clone, Copy)]
pub(crate) enum TotalClock {
    /// Wall time since the instant (single-command `dock`).
    Wall(Instant),
    /// Sum of this task's own phases: prepare + grid build + search + write.
    /// Used by batch `screen`, where tasks interleave and wall time would
    /// include other tasks' work.
    Phases,
}

/// Immutable receptor grid on the selected backend.
enum GridData {
    Cpu(ReceptorGrid),
    Gpu(GpuReceptorGrid),
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    Cooperative(Box<fd_cuda::GpuStericGrid>),
}

enum PreparedBoxSource {
    Json,
    Flags,
    Ensemble,
}

impl PreparedBoxSource {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Json => "box-json",
            Self::Flags => "cli-flags",
            Self::Ensemble => "ensemble-manifest",
        }
    }
}

/// A built receptor grid plus the cost of building it.
pub(crate) struct DockGrid {
    data: GridData,
    nodes: [usize; 3],
    pub(crate) charge: GridCharge,
}

impl DockGrid {
    pub(crate) fn nodes(&self) -> [usize; 3] {
        self.nodes
    }

    pub(crate) fn cpu_grid(&self) -> Option<&ReceptorGrid> {
        match &self.data {
            GridData::Cpu(grid) => Some(grid),
            GridData::Gpu(_) => None,
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            GridData::Cooperative(_) => None,
        }
    }

    pub(crate) fn gpu_grid(&self) -> Option<&GpuReceptorGrid> {
        match &self.data {
            GridData::Gpu(grid) => Some(grid),
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            // The ordinary screen path expects a lattice grid. A paired grid
            // is box-projected and must stay attached to its correction.
            GridData::Cooperative(_) => None,
            GridData::Cpu(_) => None,
        }
    }
}

/// Results of one MC + local-optimization search.
pub(crate) struct SearchRun {
    search: McSearchResult,
    cooperative: Option<Box<crate::manifest::StericSummary>>,
    failed_energy_only_evaluations: usize,
    search_ms: f64,
    cuda: Option<CudaExecutionSummary>,
    /// Grid cost attributed to this task (zero on a shared-grid cache hit).
    charge: GridCharge,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PoseStoreMode {
    #[default]
    Text,
    Dof,
}

impl PoseStoreMode {
    pub(crate) fn parse(raw: &str) -> Result<Self, (u8, String)> {
        match raw {
            "text" => Ok(Self::Text),
            "dof" => Ok(Self::Dof),
            other => Err(usage_err(format!(
                "unsupported --pose-store '{other}'; choose text, dof"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Dof => "dof",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DofMoleculeRecord {
    pub(crate) ligand_key: String,
    pub(crate) molecule_id: String,
    pub(crate) fdmol_text: String,
    pub(crate) pdbqt_text: String,
    pub(crate) atom_count: u32,
    pub(crate) active_torsion_count: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct DofPoseRecord {
    pub(crate) rank: u32,
    pub(crate) reported_score: f64,
    pub(crate) vina_inter: f64,
    pub(crate) vina_intra: f64,
    pub(crate) empirical_score: Option<f64>,
    pub(crate) rmsd_from_best: f64,
    pub(crate) tx: f32,
    pub(crate) ty: f32,
    pub(crate) tz: f32,
    pub(crate) qx: f32,
    pub(crate) qy: f32,
    pub(crate) qz: f32,
    pub(crate) qw: f32,
    pub(crate) torsions: Vec<f32>,
}

#[derive(Clone, Debug)]
pub(crate) struct DofTaskPayload {
    pub(crate) molecule: DofMoleculeRecord,
    pub(crate) poses: Vec<DofPoseRecord>,
    pub(crate) seed: u64,
    pub(crate) backend: &'static str,
    pub(crate) optimizer: &'static str,
}

pub(crate) struct DbCapture {
    pub(crate) limit: usize,
    pub(crate) energy_window: Option<f64>,
    pub(crate) pose_store: PoseStoreMode,
    pub(crate) files: std::sync::Mutex<std::collections::BTreeMap<String, String>>,
    pub(crate) dof: std::sync::Mutex<Option<DofTaskPayload>>,
}

impl DbCapture {
    fn is_dof(&self) -> bool {
        self.pose_store == PoseStoreMode::Dof
    }

    fn store(&self, name: &str, text: String) -> Result<(), (u8, String)> {
        if self.is_dof() {
            return Ok(());
        }
        let mut files = self
            .files
            .lock()
            .map_err(|_| exec_err("result capture poisoned"))?;
        if files.insert(name.into(), text).is_some() {
            return Err(exec_err("duplicate result artifact"));
        }
        Ok(())
    }

    fn store_dof(&self, payload: DofTaskPayload) -> Result<(), (u8, String)> {
        let mut slot = self
            .dof
            .lock()
            .map_err(|_| exec_err("result capture poisoned"))?;
        if slot.replace(payload).is_some() {
            return Err(exec_err("duplicate DOF task payload"));
        }
        Ok(())
    }
}

/// Empirical stage work recorded by one finish call.
#[derive(Clone, Copy, Debug, PartialEq)]
struct EmpiricalStageAccounting {
    evaluations: usize,
    ms: f64,
}

/// Direct and empirical work spent by a finish call, kept even when a later
/// formatting or publication step fails so callers can still account for it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RefinementSpend {
    pub(crate) direct_evaluations: usize,
    pub(crate) ms: f64,
    /// Empirical rerank/refine/polish stage evaluations. Never part of the
    /// search or direct-refinement counts.
    pub(crate) empirical_evaluations: usize,
    /// Wall time of the empirical stage. It starts after direct refinement
    /// returns, so it never overlaps `ms`.
    pub(crate) empirical_ms: f64,
    pub(crate) profile: Option<FinishStageTimings>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FinishStageTimings {
    pub(crate) grid_pose_records: Option<Duration>,
    pub(crate) artifact_format: Option<Duration>,
    pub(crate) artifact_publish_hash: Option<Duration>,
    pub(crate) run_manifest: Option<Duration>,
}

impl FinishStageTimings {
    fn measure<T>(
        profile: &mut Option<Self>,
        stage: fn(&mut Self) -> &mut Option<Duration>,
        work: impl FnOnce() -> T,
    ) -> T {
        let started = profile.as_ref().map(|_| Instant::now());
        let result = work();
        if let (Some(profile), Some(started)) = (profile, started) {
            *stage(profile) = Some(started.elapsed());
        }
        result
    }
}

pub(crate) enum EnsemblePoses {
    Collect,
    Omit,
}

/// Outcome of a completed run that wrote its artifacts.
pub(crate) struct DockSummary {
    pub(crate) modes_written: usize,
    pub(crate) best_reported_score: f64,
    pub(crate) best_grid_reported_score: Option<f64>,
    pub(crate) refine_direct: RefineDirectMode,
    pub(crate) refine_direct_ms: f64,
    pub(crate) direct_refine_evaluations: usize,
    /// Empirical rerank/refine/polish scorer calls; zero without empirical ranking.
    pub(crate) empirical_evaluations: usize,
    /// Empirical stage wall time, disjoint from search and direct refinement.
    pub(crate) empirical_ms: f64,
    pub(crate) total_evaluations: usize,
    pub(crate) total_ms: f64,
    /// Written poses in rank order, kept for pooled multi-seed summaries.
    pub(crate) ensemble_poses: Vec<EnsemblePose>,
    cuda: Option<CudaExecutionSummary>,
}

/// One written pose of a completed run: its reported score and heavy-atom
/// receptor-frame coordinates (for pooled diversity clustering across seeds).
#[derive(Clone, Debug)]
pub(crate) struct EnsemblePose {
    feasible: bool,
    search_objective: f64,
    pub(crate) rank: usize,
    /// The run's own reported score, relative to that run's best-pose
    /// intramolecular energy (so it is not comparable across seeds).
    pub(crate) reported_score: f64,
    /// Seed-independent ranking key: intermolecular + intramolecular energy.
    pub(crate) interaction_energy: f64,
    pub(crate) intramolecular: f64,
    /// Conformational divisor shared by every pose of the ligand.
    pub(crate) divisor: f64,
    pub(crate) heavy_coords: Vec<Vec3>,
}

/// A pooled-ensemble candidate, ordered by interaction energy, then seed, then rank.
#[derive(Clone, Debug)]
struct PooledPose {
    seed_index: usize,
    pose: EnsemblePose,
}

fn filter_pooled_poses(pooled: &mut Vec<PooledPose>, window: Option<f64>) {
    // A seed's all-infeasible fallback must not set the interaction-energy
    // reference or window for other seeds with valid poses.
    if pooled.iter().any(|p| p.pose.feasible) {
        pooled.retain(|p| p.pose.feasible);
    }
    if let Some(window) = window {
        if let Some(best) = pooled
            .iter()
            .map(|p| p.pose.search_objective)
            .min_by(f64::total_cmp)
        {
            pooled.retain(|p| p.pose.search_objective <= best + window);
        }
    }
}

impl DiversePoseCandidate for PooledPose {
    fn sort_energy(&self) -> f64 {
        self.pose.interaction_energy
    }
    fn heavy_coords(&self) -> &[Vec3] {
        &self.pose.heavy_coords
    }
    fn tie_break_key(&self) -> (usize, usize, u64) {
        (self.seed_index, self.pose.rank, 0)
    }
}

impl DockSummary {
    /// CUDA execution timings of this run, taken from the in-memory summary so
    /// callers need not re-read `manifest.json`.
    pub(crate) fn cuda_summary(&self) -> Option<&CudaExecutionSummary> {
        self.cuda.as_ref()
    }
}

impl SearchRun {
    pub(crate) fn total_evaluations(&self) -> usize {
        self.search
            .accounting
            .total_joint_evaluations
            .saturating_add(self.search.accounting.total_energy_only_evaluations)
    }

    pub(crate) fn search_ms(&self) -> f64 {
        self.search_ms
    }

    pub(crate) fn charge_build_ms(&self) -> f64 {
        self.charge.build_ms
    }

    pub(crate) fn cuda_kernel_ms(&self) -> f64 {
        self.cuda.as_ref().map_or(0.0, |c| c.kernel_ms)
    }
}

/// Scientific task configuration can differ between starts sharing the same
/// prepared system. The device scheduler borrows both, without cloning molecules.
#[derive(Clone, Copy)]
pub(crate) struct ResidentTask<'a> {
    prepared: &'a PreparedDock,
    config: &'a SearchConfig,
}

impl<'a> From<&'a PreparedDock> for ResidentTask<'a> {
    fn from(prepared: &'a PreparedDock) -> Self {
        Self {
            prepared,
            config: &prepared.search_cfg,
        }
    }
}

/// One compatible homogeneous resident-MC ligand group paired with its GPU receptor grid.
pub(crate) struct ResidentGroupInput<'a> {
    pub(crate) tasks: Vec<ResidentTask<'a>>,
    pub(crate) gpu_grid: &'a GpuReceptorGrid,
    pub(crate) first_charge: GridCharge,
    pub(crate) group_budget_bytes: u64,
}

pub(crate) const DEFAULT_RESIDENT_STREAMS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResidentWorkspaceStorage {
    Ordinary,
    Ordered,
    StagedOpt00,
}

#[derive(Default, Clone, Copy, Debug)]
pub(crate) enum ResidentTrial {
    #[default]
    Standard,
    Ordered,
    StagedOpt00,
    Opt01 {
        history: u32,
        policy: fd_cuda::Opt01Trial,
    },
}

impl ResidentTrial {
    pub(crate) fn is_ordered(self) -> bool {
        matches!(self, Self::Ordered | Self::StagedOpt00)
    }

    pub(crate) fn is_staged_opt00(self) -> bool {
        matches!(self, Self::StagedOpt00)
    }

    pub(crate) fn storage(self) -> ResidentWorkspaceStorage {
        match self {
            Self::Standard | Self::Opt01 { .. } => ResidentWorkspaceStorage::Ordinary,
            Self::Ordered => ResidentWorkspaceStorage::Ordered,
            Self::StagedOpt00 => ResidentWorkspaceStorage::StagedOpt00,
        }
    }

    /// Only the explicit ordered modes allocate and bind pair staging.
    fn needs_pair_stage(self) -> bool {
        self.is_ordered()
    }

    fn supports_capacity_bucket(self) -> bool {
        self.is_ordered()
    }

    /// Device bytes of the resident MC workspace [`Self::new_workspace`] or
    /// [`Self::new_workspace_with_capacity`] builds.
    pub(crate) fn estimate_workspace_device_bytes(
        self,
        chains: usize,
        atoms: usize,
        torsions: usize,
        total_moving: usize,
        pairs: usize,
    ) -> Option<u64> {
        let estimate = match self.storage() {
            ResidentWorkspaceStorage::Ordinary => GpuMcWorkspace::estimate_workspace_device_bytes,
            ResidentWorkspaceStorage::Ordered => {
                GpuMcWorkspace::estimate_ordered_workspace_device_bytes
            }
            ResidentWorkspaceStorage::StagedOpt00 => GpuMcWorkspace::estimate_staged_opt00_bytes,
        };
        estimate(chains, atoms, torsions, total_moving, pairs)
    }

    fn new_workspace_with_capacity(
        self,
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: fd_cuda::FdVinaWeightsF32,
        chains: usize,
        capacity: Option<[usize; 4]>,
    ) -> Result<GpuMcWorkspace, fd_cuda::CudaError> {
        match (self.storage(), capacity) {
            (ResidentWorkspaceStorage::Ordinary, None) => {
                GpuMcWorkspace::new_rust(grid, ligand, weights, chains)
            }
            (ResidentWorkspaceStorage::Ordered, None) => {
                GpuMcWorkspace::new_rust_ordered(grid, ligand, weights, chains)
            }
            (ResidentWorkspaceStorage::Ordered, Some(cap)) => {
                GpuMcWorkspace::new_rust_ordered_with_capacity(grid, ligand, weights, chains, cap)
            }
            (ResidentWorkspaceStorage::StagedOpt00, cap) => {
                GpuMcWorkspace::new_staged_opt00(grid, ligand, weights, chains, cap)
            }
            (ResidentWorkspaceStorage::Ordinary, Some(_)) => Err(fd_cuda::CudaError::InvalidInput(
                "ordinary resident MC workspace does not accept a capacity bucket",
            )),
        }
    }

    fn new_workspace(
        self,
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: fd_cuda::FdVinaWeightsF32,
        chains: usize,
    ) -> Result<GpuMcWorkspace, fd_cuda::CudaError> {
        self.new_workspace_with_capacity(grid, ligand, weights, chains, None)
    }

    pub(crate) fn mapping(self) -> String {
        match self {
            Self::Standard => "warp-per-chain".into(),
            Self::Ordered => "ordered-pair-warp4-per-chain".into(),
            Self::StagedOpt00 => "ordered-pair-staged-opt00-warp4-per-chain".into(),
            Self::Opt01 { history, policy } => {
                let normalization = if policy.normalize_first {
                    "-normalized"
                } else {
                    ""
                };
                let chart = if policy.rechart { "-rechart" } else { "" };
                format!("opt01-m{history}{normalization}{chart}-warp4")
            }
        }
    }
}

pub(crate) struct IdleWorkspace<W = GpuMcWorkspace> {
    pub(crate) bytes: u64,
    pub(crate) storage: ResidentWorkspaceStorage,
    pub(crate) workspace: W,
}

fn resident_bucket_capacity(actual: [usize; 4]) -> [usize; 4] {
    let atoms = actual[0].next_multiple_of(32).max(32);
    let torsions = match actual[1] {
        0..=8 => 8,
        9..=16 => 16,
        17..=24 => 24,
        n => n.next_multiple_of(16),
    };
    let moving = actual[2].next_multiple_of(128).max(128);
    let pairs = match actual[3] {
        0..=256 => 256,
        257..=512 => 512,
        513..=1024 => 1024,
        n => n.next_multiple_of(512),
    };
    [atoms, torsions, moving, pairs]
}

#[allow(clippy::too_many_arguments)]
fn plan_fresh_bucket(
    trial: ResidentTrial,
    reuse_enabled: bool,
    num_chains: usize,
    actual_cap: [usize; 4],
    exact_bytes: u64,
    group_budget_bytes: u64,
    total_ws_budget_bytes: u64,
    active_bytes: u64,
) -> (Option<[usize; 4]>, u64) {
    if reuse_enabled && trial.supports_capacity_bucket() {
        let bucket = resident_bucket_capacity(actual_cap);
        let bucket_bytes = trial.estimate_workspace_device_bytes(
            num_chains, bucket[0], bucket[1], bucket[2], bucket[3],
        );
        if let Some(bb) = bucket_bytes.filter(|&bb| {
            bb <= group_budget_bytes.min(total_ws_budget_bytes)
                && active_bytes.saturating_add(bb) <= total_ws_budget_bytes
        }) {
            return (Some(bucket), bb);
        }
    }
    (None, exact_bytes)
}

/// Host-side observations of the resident MC pool only. Byte values use
/// the original scheduler charge, not the allocator or CUDA context size.
#[derive(Default, Clone, Copy)]
pub(crate) struct WorkspaceProfile {
    pub(crate) fresh_attempts: usize,
    pub(crate) fresh_failures: usize,
    pub(crate) rebind_attempts: usize,
    pub(crate) rebind_failures: usize,
    pub(crate) idle_discards: usize,
    pub(crate) peak_idle_bytes: u64,
    pub(crate) peak_retired_count: usize,
    pub(crate) peak_retired_bytes: u64,
    pub(crate) retired_flushes: usize,
}

impl WorkspaceProfile {
    pub(crate) fn merge(&mut self, other: Self) {
        self.fresh_attempts += other.fresh_attempts;
        self.fresh_failures += other.fresh_failures;
        self.rebind_attempts += other.rebind_attempts;
        self.rebind_failures += other.rebind_failures;
        self.idle_discards += other.idle_discards;
        self.peak_idle_bytes = self.peak_idle_bytes.max(other.peak_idle_bytes);
        self.peak_retired_count = self.peak_retired_count.max(other.peak_retired_count);
        self.peak_retired_bytes = self.peak_retired_bytes.max(other.peak_retired_bytes);
        self.retired_flushes += other.retired_flushes;
    }
}

/// One owner thread, at most one settled wave. Each slot retains its
/// original allocation charge even after rebinding to a smaller ligand.
#[derive(Default)]
pub(crate) struct ResidentPool {
    pub(crate) profile: bool,
    pub(crate) stages: std::collections::BTreeMap<&'static str, Duration>,
    pub(crate) last_return: Option<Instant>,
    pub(crate) drained_at: Option<Instant>,
    pub(crate) enabled: bool,
    pub(crate) dynamic: bool,
    pub(crate) stream_limit: Option<usize>,
    pub(crate) peak_pending: usize,
    pub(crate) workspace_oom_splits: usize,
    pub(crate) workspace_oom_exact_retries: usize,
    pub(crate) peak_workspace_bytes: u64,
    pub(crate) trial: ResidentTrial,
    pub(crate) idle: Vec<IdleWorkspace>,
    pub(crate) workspace_profile: WorkspaceProfile,
    pub(crate) hits: usize,
    pub(crate) refills: usize,
    pub(crate) bypasses: usize,
}

/// Smallest cached allocation that holds `required` bytes within the group
/// budget and the wave slack, matches the trial's storage mode and staging,
/// and fits the ligand.
fn select_idle_workspace<W>(
    idle: &[IdleWorkspace<W>],
    trial: ResidentTrial,
    required: u64,
    group_budget_bytes: u64,
    slack: u64,
    has_pair_stage: impl Fn(&W) -> bool,
    fits_ligand: impl Fn(&W) -> bool,
) -> Option<usize> {
    idle.iter()
        .enumerate()
        .filter(|(_, entry)| {
            entry.bytes >= required
                && entry.bytes <= group_budget_bytes
                && entry.bytes - required <= slack
                && entry.storage == trial.storage()
                && has_pair_stage(&entry.workspace) == trial.needs_pair_stage()
                && fits_ligand(&entry.workspace)
        })
        .min_by_key(|(_, entry)| entry.bytes)
        .map(|(i, _)| i)
}

/// Only a device allocation failure during grid or workspace construction
/// before dispatch is retryable here. Never classify launch or sync errors.
pub(crate) fn device_allocation_oom(error: &fd_cuda::CudaError) -> bool {
    matches!(
        error,
        fd_cuda::CudaError::DriverCallFailed {
            fn_name: "cuMemAlloc_v2",
            code: 2
        }
    )
}

fn defer_workspace_oom(error: &fd_cuda::CudaError, active: usize) -> bool {
    active > 0 && device_allocation_oom(error)
}

impl ResidentPool {
    fn allocate_wave_fresh<W>(
        &mut self,
        reserved: &mut [Option<IdleWorkspace<W>>],
        mut allocate: impl FnMut() -> Result<W, fd_cuda::CudaError>,
    ) -> Result<W, fd_cuda::CudaError> {
        let mut attempt = |pool: &mut Self| {
            let start = pool.mark();
            let fresh = allocate();
            if pool.profile {
                pool.workspace_profile.fresh_attempts += 1;
                pool.workspace_profile.fresh_failures += usize::from(fresh.is_err());
                pool.record("resident_fresh", start);
            }
            fresh
        };
        let first = attempt(self);
        if !first.as_ref().is_err_and(device_allocation_oom) {
            return first;
        }
        // These idle workspaces left the pool during wave planning. Release
        // only reservations for the untouched suffix, before any starts for
        // this subchunk. Retry the same size once if we released a reservation.
        let start = self.mark();
        let dropped = reserved.iter_mut().filter_map(Option::take).count();
        if dropped == 0 {
            return first;
        }
        if self.profile {
            self.workspace_profile.idle_discards += dropped;
            self.record("resident_drop_oom", start);
        }
        self.workspace_oom_exact_retries += 1;
        attempt(self)
    }

    pub(crate) fn clear_idle(&mut self, reason: &'static str) {
        if self.idle.is_empty() {
            return;
        }
        let start = self.mark();
        if self.profile {
            self.workspace_profile.idle_discards += self.idle.len();
        }
        self.idle.clear();
        self.record(reason, start);
    }

    fn mark(&self) -> Option<Instant> {
        self.profile.then(Instant::now)
    }
    fn record(&mut self, name: &'static str, start: Option<Instant>) {
        if let Some(start) = start {
            *self.stages.entry(name).or_default() += start.elapsed();
        }
    }
    // A host-side lower bound: from successful settlement of the last
    // handle until the next enqueue starts. Other work may use this GPU.
    fn before_submission(&mut self, start: Option<Instant>) {
        if let (Some(last), Some(now)) = (self.drained_at.take(), start) {
            *self.stages.entry("resident_no_pending").or_default() += now.duration_since(last);
        }
    }

    pub(crate) fn stream_width(&self) -> usize {
        self.stream_limit.unwrap_or(DEFAULT_RESIDENT_STREAMS)
    }

    pub(crate) fn staging_limit(&self) -> usize {
        // Stage at most one extra window, within the original byte budget.
        self.stream_width() * if self.dynamic { 2 } else { 1 }
    }
}

/// Exact receptor and box-file identities preparation must consume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InputPins {
    pub(crate) receptor: PinnedPreparedFiles,
    /// Required when the box comes from a file.
    pub(crate) box_file: Option<PinnedFile>,
}

#[derive(Debug)]
pub(crate) enum PreparationFailure {
    /// The inputs were read but cannot be prepared.
    Rejected((u8, String)),
    /// A pinned input could not be obtained; the run must not continue.
    Fatal((u8, String)),
}

impl PreparationFailure {
    fn into_error(self) -> (u8, String) {
        match self {
            Self::Rejected(error) | Self::Fatal(error) => error,
        }
    }
}

impl From<(u8, String)> for PreparationFailure {
    fn from(error: (u8, String)) -> Self {
        Self::Rejected(error)
    }
}

fn pin_failure(message: impl std::fmt::Display) -> PreparationFailure {
    PreparationFailure::Fatal(exec_err(format!("pinned input: {message}")))
}

impl PreparedDock {
    pub(crate) fn share_empirical_receptor(
        &mut self,
        reuse: &mut EmpiricalReuse,
    ) -> Result<(), (u8, String)> {
        use std::sync::Arc;
        // This work moved out of finish(). Include it in the preparation
        // clock so prepare + empirical remains comparable across revisions.
        let start = Instant::now();
        let source = Arc::downgrade(&self.receptor);
        if source.ptr_eq(&reuse.source) {
            if let Some(cache) = reuse.prior.upgrade() {
                self.empirical_receptor = Some(cache);
                self.prepare_ms += start.elapsed().as_secs_f64() * 1000.0;
                return Ok(());
            }
        }
        let chemistry = empirical_receptor(&self.receptor)?;
        let charge = chemistry
            .payload_bytes()
            .and_then(|b| b.checked_add(size_of::<[usize; 2]>() as u64))
            .and_then(|b| b.checked_add(size_of::<u64>() as u64))
            .ok_or_else(|| exec_err("empirical receptor charge overflow"))?;
        let cache = Arc::new(EmpiricalReceptor { chemistry, charge });
        *reuse = EmpiricalReuse {
            source,
            prior: Arc::downgrade(&cache),
        };
        self.empirical_receptor = Some(cache);
        self.prepare_ms += start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    pub(crate) fn enable_stage_profile(&mut self) {
        self.resident_candidate_ns = Some(AtomicU64::new(0));
    }

    pub(crate) fn resident_candidate_time(&self) -> Option<Duration> {
        self.resident_candidate_ns
            .as_ref()
            .map(|time| time.load(Ordering::Relaxed))
            .filter(|&ns| ns > 0)
            .map(Duration::from_nanos)
    }

    fn record_resident_candidates(&self, started: Option<Instant>) {
        if let (Some(total), Some(started)) = (&self.resident_candidate_ns, started) {
            let nanos = started.elapsed().as_nanos().clamp(1, u64::MAX as u128) as u64;
            total.fetch_add(nanos, Ordering::Relaxed);
        }
    }

    fn measure_resident_candidates<T>(&self, work: impl FnOnce() -> T) -> T {
        let started = self.resident_candidate_ns.as_ref().map(|_| Instant::now());
        let result = work();
        self.record_resident_candidates(started);
        result
    }

    pub(crate) fn prepare_ms(&self) -> f64 {
        self.prepare_ms
    }

    /// Read and validate inputs, the search box and the molecular system.
    pub(crate) fn prepare(cfg: &DockArgs) -> Result<Self, (u8, String)> {
        Self::prepare_reusing(cfg, None, None, None).map_err(PreparationFailure::into_error)
    }

    pub(crate) fn prepare_reusing(
        cfg: &DockArgs,
        reuse: Option<&mut fd_chem::molecule::PreparedFileReuse>,
        packed: Option<(PreparedMolecule, Vec<u8>, Option<Vec<u8>>)>,
        pins: Option<&InputPins>,
    ) -> Result<Self, PreparationFailure> {
        let prepare_start = Instant::now();
        let input_error = |path: &str, e: fd_chem::PrepareError| match &e {
            fd_chem::PrepareError::Io {
                path: failing,
                error,
            } if failing == path && error.kind() != std::io::ErrorKind::InvalidData => {
                exec_err(format!("cannot read {path}: {error}"))
            }
            _ => usage_err(format!("{path}: {e}")),
        };
        let inputs = |path: &str| {
            fd_chem::molecule::load_prepared_files(Path::new(path))
                .map_err(|e| input_error(path, e))
        };
        let (
            (receptor, receptor_bytes),
            (ligand, ligand_bytes, ligand_pdbqt_bytes),
            parquet_sources,
        ) = match &cfg.opt_ins.parquet_dir {
            Some(_) if pins.is_some() => {
                return Err(pin_failure("Parquet capture cannot read pinned files"));
            }
            Some(_) => {
                let receptor = inputs(&cfg.receptor_path)?;
                let ligand = inputs(&cfg.ligand_path)?;
                crate::result_dataset::check_size(&receptor, &ligand, cfg.num_modes)?;
                let sources = if cfg.opt_ins.canonical_results {
                    ParquetSources::Canonical([
                        crate::result_dataset::VerifiedInput::from_snapshot(&receptor),
                        crate::result_dataset::VerifiedInput::from_snapshot(&ligand),
                    ])
                } else {
                    ParquetSources::Preview([receptor.pdbqt_bytes, ligand.pdbqt_bytes])
                };
                (
                    (receptor.molecule.into(), receptor.manifest_bytes),
                    (ligand.molecule, ligand.manifest_bytes, None),
                    Some(sources),
                )
            }
            None => {
                let path = Path::new(&cfg.receptor_path);
                let receptor = if let Some(pins) = pins {
                    let mut uncached = Default::default();
                    reuse
                        .unwrap_or(&mut uncached)
                        .load_pinned(path, &pins.receptor)
                        .map_err(|e| match e {
                            // Both files were readable when pinned, so any
                            // failure to read those bytes again is a change.
                            fd_chem::PrepareError::Io { .. }
                            | fd_chem::PrepareError::PinMismatch { .. } => pin_failure(e),
                            _ => input_error(&cfg.receptor_path, e).into(),
                        })?
                } else if let Some(cache) = reuse {
                    cache
                        .load(path)
                        .map_err(|e| input_error(&cfg.receptor_path, e))?
                } else {
                    let r = inputs(&cfg.receptor_path)?;
                    (r.molecule.into(), r.manifest_bytes)
                };
                let ligand = match packed {
                    Some(triple) => triple,
                    None => {
                        let ligand = inputs(&cfg.ligand_path)?;
                        let pdbqt = cfg.opt_ins.keep_ligand_pdbqt.then_some(ligand.pdbqt_bytes);
                        (ligand.molecule, ligand.manifest_bytes, pdbqt)
                    }
                };
                (receptor, ligand, None)
            }
        };

        let (search_box, box_source) = match &cfg.box_spec {
            BoxSpec::JsonFile(path) => {
                let search_box = match pins {
                    None => load_box_json(path)?,
                    Some(pins) => {
                        let pin = pins
                            .box_file
                            .ok_or_else(|| pin_failure(format!("{path}: box file has no pin")))?;
                        load_box_json_pinned(path, &pin)?
                    }
                };
                (search_box, PreparedBoxSource::Json)
            }
            BoxSpec::Explicit { center, size } => (
                SearchBox::new(*center, *size)
                    .map_err(|e| usage_err(format!("invalid box: {e}")))?,
                PreparedBoxSource::Flags,
            ),
        };
        let mut prepared = Self::prepare_loaded(
            cfg,
            (receptor, receptor_bytes),
            (ligand, ligand_bytes),
            search_box,
            box_source,
            prepare_start,
        )?;
        prepared.ligand_pdbqt_bytes = ligand_pdbqt_bytes;
        prepared.parquet_sources = parquet_sources;
        Ok(prepared)
    }

    pub(crate) fn prepare_ensemble_pair(
        cfg: &DockArgs,
        receptor: &EnsembleMember,
        ligand: &EnsembleMember,
        search_box: SearchBox,
    ) -> Result<Self, (u8, String)> {
        let prepare_start = Instant::now();
        Self::prepare_loaded(
            cfg,
            (receptor.molecule.clone(), receptor.manifest_bytes.clone()),
            (ligand.molecule.clone(), ligand.manifest_bytes.clone()),
            search_box,
            PreparedBoxSource::Ensemble,
            prepare_start,
        )
    }

    fn prepare_loaded(
        cfg: &DockArgs,
        (receptor, receptor_bytes): (impl Into<std::sync::Arc<PreparedMolecule>>, Vec<u8>),
        (ligand, ligand_bytes): (PreparedMolecule, Vec<u8>),
        search_box: SearchBox,
        box_source: PreparedBoxSource,
        prepare_start: Instant,
    ) -> Result<Self, (u8, String)> {
        let receptor = receptor.into();
        let mut cfg = cfg.clone();
        cfg.optimizer = cfg.optimizer_for_ligand(ligand.active_torsion_count)?;
        let profile = cfg.scoring.profile();
        let system = build_molecular_system_with_profile(
            &receptor,
            &ligand,
            search_box,
            VinaPairScorer::for_profile(profile),
            profile,
        )
        .map_err(|e| usage_err(format!("cannot construct molecular system: {e}")))?;
        let restraint_set = match &cfg.opt_ins.restraints {
            Some(file) => Some(
                file.resolve(&receptor, &ligand, &system)
                    .map_err(|e| usage_err(format!("--restraints-json: {e}")))?,
            ),
            None => None,
        };
        let heavy_indices = heavy_atom_indices(&ligand);
        if heavy_indices.is_empty() {
            return Err(usage_err("ligand contains no heavy atoms"));
        }

        let box_bounds = SearchBoxBounds::new(search_box.center, search_box.size)
            .map_err(|e| usage_err(format!("invalid search box: {e}")))?;
        let ligand_hash =
            u64::from_str_radix(&ligand.provenance.input_sha256[..16], 16).unwrap_or(0);

        let resolved_mc_steps =
            cfg.resolve_mc_steps(heavy_indices.len(), ligand.active_torsion_count);
        let resolved_local_evals = cfg.resolve_local_evals(ligand.active_torsion_count);
        cfg.scientific_config(
            search_box,
            resolved_mc_steps,
            resolved_local_evals,
            RefineDirectMode::None,
            None,
        )?;
        // The ensemble planner has already checked effort for explicit
        // initialization, which has no legacy random-start retries.
        if !matches!(box_source, PreparedBoxSource::Ensemble) {
            checked_effort_for_backend(
                cfg.backend,
                cfg.exhaustiveness,
                resolved_mc_steps,
                resolved_local_evals,
            )?;
        }
        if cfg.resident_mc {
            let explicit_starts = matches!(box_source, PreparedBoxSource::Ensemble)
                || cfg.opt_ins.init_sampler == InitSamplerKind::Halton;
            validate_resident_budget(resolved_mc_steps, resolved_local_evals, explicit_starts)?;
        }
        if cfg.opt_ins.resident_csa {
            validate_resident_csa_budget(
                cfg.exhaustiveness,
                resolved_mc_steps,
                resolved_local_evals,
            )?;
            let rows = strategy_workspace_poses(
                cfg.search_strategy,
                cfg.exhaustiveness,
                resolved_mc_steps,
            );
            let moving = system
                .kinematics
                .joints()
                .iter()
                .try_fold(0usize, |total, joint| {
                    total.checked_add(joint.moving_atoms.len())
                })
                .ok_or_else(|| usage_err("--resident-csa ligand moving-atom span overflows"))?;
            if GpuLocalOptWorkspace::estimate_workspace_device_bytes(
                rows,
                ligand.atoms.len(),
                ligand.active_torsion_count,
                moving,
                system.intra_pairs.len(),
            )
            .is_none_or(|bytes| bytes > MULTISEED_DEVICE_BUDGET_BYTES)
            {
                return Err(usage_err(
                    "--resident-csa workspace exceeds the device byte limit",
                ));
            }
        }

        let rmsd_info = build_rmsd_metric(&ligand, &heavy_indices, cfg.rmsd_metric)?;
        let search_num_modes = cfg.opt_ins.effective_search_modes(cfg.num_modes);
        let mut search_cfg = base_search_config(
            box_bounds,
            cfg.seed,
            ligand_hash,
            cfg.exhaustiveness,
            resolved_mc_steps,
            search_num_modes,
        );
        search_cfg.rmsd_metric = rmsd_info.metric.clone();
        cfg.opt_ins.pose_selection.apply(&mut search_cfg);
        search_cfg.max_total_evaluations = cfg.opt_ins.search_evaluation_budget;
        if let Some(pre_rmsd) = cfg.opt_ins.pose_ranking_pre_rmsd {
            search_cfg.archive_rmsd_cutoff = pre_rmsd;
            search_cfg.archive_capacity = search_cfg.archive_capacity.max(search_num_modes * 4);
        }
        configure_local_opt(&mut search_cfg, cfg.optimizer, resolved_local_evals);
        if cfg.opt_ins.resident_lga {
            resident_lga::validate_layout(
                &cfg,
                &search_cfg,
                &ligand,
                &system,
                heavy_indices.len(),
                resolved_mc_steps,
                resolved_local_evals,
            )?;
        }
        apply_init_sampler(&mut search_cfg, &cfg, &system, &ligand)?;

        Ok(Self {
            cfg,
            receptor,
            empirical_receptor: None,
            ligand,
            receptor_bytes,
            ligand_bytes,
            ligand_pdbqt_bytes: None,
            parquet_sources: None,
            manifest_capture: None,
            db_capture: None,
            search_box,
            box_source: box_source.as_str().to_owned(),
            system,
            heavy_indices,
            resolved_mc_steps,
            resolved_local_evals,
            search_cfg,
            restraint_set,
            rmsd_info,
            automatic_ragged_packing: false,
            resident_candidate_ns: None,
            prepare_ms: prepare_start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn emit_text(
        &self,
        out: &Path,
        name: &str,
        format: &str,
        text: String,
    ) -> Result<crate::manifest::ArtifactRecord, (u8, String)> {
        let Some(db) = &self.db_capture else {
            return write_atomic_artifact(out, name, format, text.as_bytes()).map_err(exec_err);
        };
        let record = crate::manifest::ArtifactRecord {
            name: name.into(),
            path: name.into(),
            format: format.into(),
            sha256: fd_chem::sha256_hex(text.as_bytes()),
            bytes: text.len(),
        };
        db.store(name, text)?;
        Ok(record)
    }

    fn publish_manifest(&self, out: &Path, run: &RunManifestInput) -> Result<(), (u8, String)> {
        if let Some(db) = &self.db_capture {
            if db.is_dof() {
                return Ok(());
            }
            let text = format_manifest_json(run).map_err(exec_err)?;
            // The manifest lists the other artifacts, not its own digest.
            return db.store("manifest.json", text);
        }
        let text = format_manifest_json(run).map_err(exec_err)?;
        let manifest = write_atomic_artifact(out, "manifest.json", "json", text.as_bytes())
            .map_err(exec_err)?;
        if let Some(capture) = &self.manifest_capture {
            *capture.lock().unwrap_or_else(|e| e.into_inner()) = Some(run.clone());
            return Ok(());
        }
        if let (Some(path), Some(sources)) = (&self.cfg.opt_ins.parquet_dir, &self.parquet_sources)
        {
            let published = match (self.cfg.opt_ins.canonical_results, sources) {
                (true, ParquetSources::Canonical([rec, lig])) => {
                    crate::result_dataset::write_canonical_dock(
                        path,
                        run,
                        profile_for(self.cfg.scoring.profile()).tag(),
                        (&self.receptor, &self.receptor_bytes, rec),
                        (&self.ligand, &self.ligand_bytes, lig),
                    )
                }
                (false, ParquetSources::Preview([rec, lig])) => {
                    crate::result_dataset::write_dataset(
                        path,
                        run,
                        &text,
                        (&self.receptor, &self.receptor_bytes, rec),
                        (&self.ligand, &self.ligand_bytes, lig),
                    )
                }
                _ => {
                    return Err(exec_err(
                        "Parquet source state does not match --result-schema",
                    ))
                }
            };
            published.map_err(|error| {
                exec_err(format!(
                    "native dock manifest published at {}. Could not complete Parquet dataset publication at {} ({error})",
                    out.join(manifest.path).display(),
                    path.display()
                ))
            })?;
        }
        Ok(())
    }

    /// Request inputs of this task before any run is finalized.
    fn canonical_request_inputs(
        &self,
        refine_direct: RefineDirectMode,
    ) -> crate::result_dataset::RequestInputs {
        let cfg = &self.cfg;
        crate::result_dataset::RequestInputs {
            backend: cfg.backend.as_str().to_owned(),
            scoring_profile: cfg.scoring.as_str().to_owned(),
            optimizer: cfg.optimizer.as_str().to_owned(),
            search_strategy: cfg.strategy_id().to_owned(),
            search_execution: cfg.search_execution().to_owned(),
            refine_direct: refine_direct.as_str().to_owned(),
            rmsd_metric: cfg.rmsd_metric.as_str().to_owned(),
            rmsd_cutoff_angstrom: self
                .search_cfg
                .final_rmsd_cutoff
                .unwrap_or(DEFAULT_RMSD_CUTOFF_ANGSTROM),
            mc_temperature_kcal_mol: DEFAULT_MC_TEMP_KCAL_MOL,
            resolved_mc_steps: self.resolved_mc_steps,
            local_max_evaluations: self.resolved_local_evals,
            num_modes: cfg.num_modes,
            chains_requested: strategy_initial_pose_count(
                cfg.search_strategy,
                cfg.exhaustiveness,
                self.resolved_mc_steps,
            ),
            spacing_angstrom: cfg.spacing,
            search_box: self.search_box,
            opt_ins: cfg.opt_ins.summary(cfg.num_modes),
        }
    }

    fn parquet_dataset_path(&self) -> &Path {
        self.cfg
            .opt_ins
            .parquet_dir
            .as_deref()
            .expect("canonical results require --parquet-dir")
    }

    pub(crate) fn resolved_mc_steps(&self) -> usize {
        self.resolved_mc_steps
    }

    pub(crate) fn clone_for_seed(&self, seed: u64, out_dir: String) -> Self {
        let mut cfg = self.cfg.clone();
        cfg.seed = seed;
        cfg.out_dir = out_dir;
        let mut search_cfg = self.search_cfg.clone();
        search_cfg.seed = seed;
        // Seed-derived init samplers (Halton, torsion-bank) follow the per-seed RNG.
        apply_init_sampler(&mut search_cfg, &cfg, &self.system, &self.ligand)
            .expect("the init sampler cohort was valid for the base seed");
        Self {
            cfg,
            receptor: self.receptor.clone(),
            empirical_receptor: self.empirical_receptor.clone(),
            ligand: self.ligand.clone(),
            receptor_bytes: self.receptor_bytes.clone(),
            ligand_bytes: self.ligand_bytes.clone(),
            ligand_pdbqt_bytes: self.ligand_pdbqt_bytes.clone(),
            parquet_sources: None,
            manifest_capture: None,
            db_capture: None,
            search_box: self.search_box,
            box_source: self.box_source.clone(),
            system: self.system.clone(),
            heavy_indices: self.heavy_indices.clone(),
            resolved_mc_steps: self.resolved_mc_steps,
            resolved_local_evals: self.resolved_local_evals,
            search_cfg,
            restraint_set: self.restraint_set.clone(),
            rmsd_info: self.rmsd_info.clone(),
            automatic_ragged_packing: false,
            resident_candidate_ns: None,
            prepare_ms: 0.0,
        }
    }

    pub(crate) fn resolved_local_evals(&self) -> usize {
        self.resolved_local_evals
    }

    pub(crate) fn optimizer(&self) -> OptimizerVariant {
        self.cfg.optimizer
    }

    pub(crate) fn ligand_atom_count(&self) -> usize {
        self.ligand.atoms.len()
    }

    /// Selected retained host bytes of this prepared task: the inline struct
    /// and, by capacity, directly owned vector storage, raw preview buffers or
    /// canonical digest text, `box_source` and molecule remarks with their text.
    ///
    /// Not charged: per-atom and provenance strings, map nodes, kinematics
    /// storage other than joint atom lists, and allocations owned by the
    /// configuration, search configuration, restraints, RMSD metric or manifest
    /// capture. This is a selected payload, not a bound on process RSS.
    pub(crate) fn prepared_host_payload_bytes(&self) -> Option<u64> {
        fn slab<T>(values: &Vec<T>) -> Option<u64> {
            u64::try_from(values.capacity())
                .ok()?
                .checked_mul(std::mem::size_of::<T>() as u64)
        }
        fn text(value: &String) -> Option<u64> {
            u64::try_from(value.capacity()).ok()
        }

        let sources = match &self.parquet_sources {
            Some(ParquetSources::Preview([receptor, ligand])) => [slab(receptor), slab(ligand)],
            Some(ParquetSources::Canonical([receptor, ligand])) => [
                receptor.digest_capacity_bytes(),
                ligand.digest_capacity_bytes(),
            ],
            None => [Some(0), Some(0)],
        };
        let slabs = [
            u64::try_from(std::mem::size_of::<Self>()).ok(),
            // Charge the shared molecule and two Arc counters to every live task.
            Some(std::mem::size_of::<(PreparedMolecule, usize, usize)>() as u64),
            Some(
                self.empirical_receptor
                    .as_ref()
                    .map_or(0, |cache| cache.charge),
            ),
            text(&self.box_source),
            slab(&self.receptor.remarks),
            slab(&self.ligand.remarks),
            slab(&self.receptor_bytes),
            slab(&self.ligand_bytes),
            slab(&self.receptor.atoms),
            slab(&self.ligand.atoms),
            slab(&self.receptor.bonds),
            slab(&self.ligand.bonds),
            slab(&self.receptor.branches),
            slab(&self.ligand.branches),
            slab(&self.receptor.root_atom_indices),
            slab(&self.ligand.root_atom_indices),
            slab(&self.system.receptor_sites),
            slab(&self.system.ligand_sites),
            slab(&self.system.intra_pairs),
            slab(&self.heavy_indices),
        ];
        slabs
            .into_iter()
            .chain(sources)
            .chain(
                self.receptor
                    .remarks
                    .iter()
                    .chain(&self.ligand.remarks)
                    .map(text),
            )
            .chain(
                self.receptor
                    .branches
                    .iter()
                    .chain(&self.ligand.branches)
                    .map(|branch| slab(&branch.subtree_atom_indices)),
            )
            .chain(
                self.system
                    .kinematics
                    .joints()
                    .iter()
                    .map(|joint| slab(&joint.moving_atoms)),
            )
            .try_fold(0_u64, |total, bytes| total.checked_add(bytes?))
    }

    /// Device bytes the CUDA local-optimizer workspace allocates for this
    /// ligand and `exhaustiveness` chains. `None` on arithmetic overflow.
    pub(crate) fn cuda_workspace_device_bytes(&self) -> Option<u64> {
        let moving: usize = self
            .system
            .kinematics
            .joints()
            .iter()
            .try_fold(0usize, |acc, j| acc.checked_add(j.moving_atoms.len()))?;
        let workspace_poses = strategy_workspace_poses(
            self.cfg.search_strategy,
            self.cfg.exhaustiveness,
            self.resolved_mc_steps,
        );
        let solve = if self.cfg.resident_mc {
            self.cfg
                .opt_ins
                .resident_workspace_trial
                .estimate_workspace_device_bytes(
                    workspace_poses,
                    self.ligand.atoms.len(),
                    self.ligand.active_torsion_count,
                    moving,
                    self.system.intra_pairs.len(),
                )?
        } else {
            local_opt_device_estimator(self.cfg.cuda_mapping)(
                workspace_poses,
                self.ligand.atoms.len(),
                self.ligand.active_torsion_count,
                moving,
                self.system.intra_pairs.len(),
            )?
        };
        if !self.cfg.opt_ins.device_diversity {
            return Some(solve);
        }
        let (poses, capacity) = self.population_shape()?;
        solve.checked_add(fd_cuda::population::workspace_bytes(
            poses,
            self.heavy_indices.len(),
            capacity,
        )?)
    }

    pub(crate) fn population_host_bytes(&self) -> Option<u64> {
        if !self.cfg.opt_ins.device_diversity {
            return Some(0);
        }
        let (poses, _) = self.population_shape()?;
        fd_cuda::population::host_workspace_bytes(poses, self.heavy_indices.len())
    }

    fn population_shape(&self) -> Option<(usize, usize)> {
        Some(
            match strategy_config_for(
                self.cfg.search_strategy,
                self.cfg.exhaustiveness,
                self.resolved_mc_steps,
            ) {
                StrategyConfig::Lga(_) => {
                    let cap = self.search_cfg.archive_capacity;
                    (cap.checked_add(1)?, cap)
                }
                StrategyConfig::Csa(cfg) => (
                    cfg.bank_size
                        .checked_add(cfg.seeds_per_round.checked_mul(cfg.children_per_seed)?)?,
                    cfg.bank_size,
                ),
                StrategyConfig::McChains => return None,
            },
        )
    }

    /// Automatic packing must not let a single ligand's invalid descriptor or
    /// local options turn into a prelaunch failure for a different ligand.
    pub(crate) fn supports_ragged_host_mc(&self, launch_profile: DeviceLaunchProfile) -> bool {
        self.optimizer() == OptimizerVariant::Opt00Bfgs
            && matches!(
                self.host_mc_mapping(launch_profile),
                Ok(GridKernelMapping::ThreadPerPose)
            )
            // A distinct remaining quota per chain could duplicate descriptors.
            // Screen's ordinary MC has one shared local cap per ligand.
            && self.search_cfg.max_total_evaluations.is_none()
            && self.search_cfg.validate().is_ok()
            && cuda_opt_options(&self.search_cfg.local_opt, self.resolved_local_evals).is_ok()
            && build_cuda_ligand_desc(&self.ligand, &self.system, self.cfg.scoring.profile()).is_ok()
    }

    fn host_mc_mapping(
        &self,
        launch_profile: DeviceLaunchProfile,
    ) -> Result<GridKernelMapping, CudaError> {
        resolve_cuda_local_opt_mapping(
            self.cfg.cuda_mapping,
            self.cfg.optimizer,
            self.ligand_atom_count(),
            self.torsion_count(),
            self.system.intra_pairs.len(),
            self.cfg.exhaustiveness,
            launch_profile,
        )
    }

    pub(crate) fn torsion_count(&self) -> usize {
        self.ligand.active_torsion_count
    }

    /// Node counts of the receptor grid this task would use.
    pub(crate) fn grid_nodes(&self) -> Result<[usize; 3], (u8, String)> {
        grid_node_counts(&self.search_box, self.cfg.spacing)
    }

    /// Bytes the grid occupies on the selected backend (f64 on CPU, f32 on CUDA).
    pub(crate) fn grid_bytes(&self) -> Result<u64, (u8, String)> {
        let nodes = self.grid_nodes()?;
        let width = match self.cfg.backend {
            BackendKind::Cpu => 8_u64,
            BackendKind::Cuda => 4_u64,
        };
        Ok((nodes[0] * nodes[1] * nodes[2] * XS_TYPE_COUNT) as u64 * width)
    }

    /// Canonical identity of the immutable grid: receptor hash and typed-site
    /// fingerprint, typing policy, scoring profile and weights, box bounds,
    /// spacing, and the backend precision.
    pub(crate) fn grid_identity(&self) -> Result<String, (u8, String)> {
        let key = ReceptorGrid::cache_key(
            &self.system,
            &self.receptor.provenance.input_sha256,
            &self.receptor.provenance.typing_policy,
            self.cfg.spacing,
        )
        .map_err(exec_err)?;
        let bits = |v: f64| (v + 0.0).to_bits();
        let w = key.weights;
        let mut identity = format!(
            "receptor={}|sites={:016x}|typing={}|profile={}|scorer={}|weights={:016x},{:016x},{:016x},{:016x},{:016x}|\
             cutoff={:016x}|center={:016x},{:016x},{:016x}|size={:016x},{:016x},{:016x}|stiffness={:016x}|spacing={:016x}|backend={}",
            key.receptor_sha256,
            key.receptor_site_fingerprint,
            key.typing_policy,
            self.cfg.scoring.as_str(),
            key.scorer_name,
            bits(w.gauss1),
            bits(w.gauss2),
            bits(w.repulsion),
            bits(w.hydrophobic),
            bits(w.hydrogen_bond),
            bits(key.cutoff_angstrom),
            bits(key.box_center.x),
            bits(key.box_center.y),
            bits(key.box_center.z),
            bits(key.box_size.x),
            bits(key.box_size.y),
            bits(key.box_size.z),
            bits(key.box_penalty_stiffness),
            bits(key.spacing_angstrom),
            match self.cfg.backend {
                BackendKind::Cpu => "cpu-f64",
                BackendKind::Cuda => "cuda-f32",
            },
        );
        if self.cfg.backend == BackendKind::Cuda {
            identity.push_str(&format!(
                "|kernels={CUDA_KERNELS}|ptx_sha256={}",
                fd_cuda::grid_ptx_sha256()
            ));
        }
        Ok(identity)
    }

    /// The CPU grid evaluator with this task's opt-in restraints and
    /// preconditioning attached. Refinement builds its own direct evaluator and
    /// never sees restraints.
    fn cpu_grid_evaluator<'a>(
        &'a self,
        grid: &'a ReceptorGrid,
    ) -> Result<CpuGridEvaluator<'a>, (u8, String)> {
        let mut evaluator = CpuGridEvaluator::new(
            &self.system,
            grid,
            &self.heavy_indices,
            self.cfg.cpu_budget.threads,
        );
        if let Some(set) = &self.restraint_set {
            evaluator = evaluator
                .with_restraints(set)
                .map_err(|e| usage_err(format!("--restraints-json: {e}")))?;
        }
        if self.cfg.opt_ins.precondition == PreconditionKind::Diagonal {
            evaluator = evaluator.with_diagonal_precondition();
        }
        Ok(evaluator)
    }

    pub(crate) fn ensemble_rmsd_metric(
        ligand: &PreparedMolecule,
    ) -> Result<RmsdMetric, (u8, String)> {
        let heavy_indices = heavy_atom_indices(ligand);
        if heavy_indices.is_empty() {
            return Err(usage_err(
                "ensemble reference ligand contains no heavy atoms",
            ));
        }
        let info = build_rmsd_metric(ligand, &heavy_indices, RmsdMetricKind::Symmetry)?;
        if !info.exact || info.symmetry_fallback.is_some() {
            return Err(usage_err(format!(
                "ensemble reference ligand requires exact symmetry RMSD ({}; {})",
                info.metric_name,
                info.symmetry_fallback
                    .unwrap_or("inexact automorphism group")
            )));
        }
        Ok(info.metric)
    }

    /// A pair reuses its own evaluator and workspace while the enclosing
    /// receptor group owns the grid.
    pub(crate) fn search_ensemble_pair(
        &self,
        grid: &DockGrid,
        session: Option<&CudaSession>,
        attempts: &mut PairAttempts<'_>,
    ) -> Result<(), (u8, String)> {
        match (&grid.data, session) {
            (GridData::Cpu(grid), None) => self.search_ensemble_cpu(grid, attempts),
            (GridData::Gpu(gpu_grid), Some(session)) => {
                // The checked full grid has at most ReceptorGrid::MAX_VALUES entries.
                let device_grid_bytes = (grid.nodes.iter().product::<usize>()
                    * XS_TYPE_COUNT
                    * std::mem::size_of::<f32>()
                    + std::mem::size_of::<FdGridHeaderF32>())
                    as u64;
                let Some(workspace_budget) = ENSEMBLE_CUDA_BYTES.checked_sub(device_grid_bytes)
                else {
                    return attempts.fail_before_search(
                        2,
                        "ensemble CUDA grid exceeds the device memory limit",
                    );
                };
                if self.cfg.resident_mc {
                    return self.search_ensemble_resident(gpu_grid, workspace_budget, attempts);
                }
                let evaluator =
                    match self.ensemble_gpu_evaluator(gpu_grid, session, workspace_budget) {
                        Ok(evaluator) => evaluator,
                        Err((code, error)) => return attempts.fail_before_search(code, &error),
                    };
                self.run_ensemble_starts(
                    &evaluator,
                    || {
                        (
                            evaluator.observed_evaluations.replace(0),
                            evaluator.fatal_cuda_error.borrow().clone(),
                        )
                    },
                    attempts,
                )
            }
            _ => {
                attempts.fail_before_search(1, "grid backend does not match the requested backend")
            }
        }
    }

    /// Pack explicit starts of one ligand into the ordinary resident MC
    /// search. Each chain borrows the same molecular system and receptor grid.
    fn search_ensemble_resident(
        &self,
        grid: &GpuReceptorGrid,
        device_budget_bytes: u64,
        attempts: &mut PairAttempts<'_>,
    ) -> Result<(), (u8, String)> {
        if self
            .cuda_workspace_device_bytes()
            .is_none_or(|bytes| bytes > device_budget_bytes)
        {
            return attempts.fail_before_search(
                2,
                "ensemble resident workspace exceeds the device memory limit",
            );
        }
        let mut configs = Vec::with_capacity(attempts.records.len());
        for (offset, record) in attempts.records.iter_mut().enumerate() {
            let ordinal = attempts.first_ordinal + offset;
            let mut config = self.search_cfg.clone();
            match crate::ensemble_dock::configure_start(
                &record.id,
                &mut config,
                self.torsion_count(),
            ) {
                Ok(()) => {
                    attempts.ledger.dispatch(ordinal, record)?;
                    configs.push((offset, config));
                }
                Err(error) => {
                    record.error = Some(format!("explicit conformer start failed: {error}"));
                    attempts.ledger.terminal(ordinal, record, 0)?;
                }
            }
        }
        if configs.is_empty() {
            return Ok(());
        }
        let group = ResidentGroupInput {
            tasks: configs
                .iter()
                .map(|(_, config)| ResidentTask {
                    prepared: self,
                    config,
                })
                .collect(),
            gpu_grid: grid,
            first_charge: GridCharge::default(),
            group_budget_bytes: device_budget_bytes,
        };
        let (mut groups, _) =
            Self::search_concurrent_resident_groups_cuda(&[group], device_budget_bytes);
        let results = groups.pop().expect("one resident start group");
        let mut budget_violation = false;
        for ((offset, config), result) in configs.iter().zip(results) {
            let ordinal = attempts.first_ordinal + offset;
            let record = &mut attempts.records[*offset];
            let search = match result {
                Ok(run) => {
                    record.search_evaluations =
                        SearchEvaluations::Known(run.search.accounting.total_joint_evaluations);
                    record.proposals = Some(run.search.accounting.proposals_attempted);
                    Ok(run.search)
                }
                Err(error) => {
                    record.unsupported = error.exit_code == 2;
                    record.proposals = error.resident_proposals;
                    record.search_evaluations = if error.resident_proposals.is_some() {
                        SearchEvaluations::Known(error.total_evaluations)
                    } else {
                        SearchEvaluations::AtLeast(error.total_evaluations)
                    };
                    Err(error.message)
                }
            };
            let candidate = if record.search_evaluations.observed()
                > config
                    .max_total_evaluations
                    .expect("bounded explicit start")
                || record
                    .proposals
                    .is_some_and(|n| n > config.proposals_per_chain)
            {
                budget_violation = true;
                Err("observed resident MC work exceeds the start reservation".to_owned())
            } else {
                search.and_then(|search| {
                    self.ensemble_candidate(&search, ordinal, record)
                        .map_err(|(_, error)| error)
                })
            };
            let count = usize::from(candidate.is_ok());
            match candidate {
                Ok(candidate) => attempts.candidates.push(candidate),
                Err(error) => record.error = Some(error),
            }
            attempts.ledger.terminal(ordinal, record, count)?;
        }
        if budget_violation {
            return Err(exec_err(
                "observed resident MC work exceeds the start reservation",
            ));
        }
        Ok(())
    }

    pub(crate) fn search_ensemble_cpu(
        &self,
        grid: &ReceptorGrid,
        attempts: &mut PairAttempts<'_>,
    ) -> Result<(), (u8, String)> {
        let evaluator = match self.cpu_grid_evaluator(grid) {
            Ok(evaluator) => evaluator,
            Err((code, error)) => return attempts.fail_before_search(code, &error),
        };
        self.run_ensemble_starts(
            &evaluator,
            || {
                (
                    evaluator.observed_evaluations.swap(0, Ordering::Relaxed),
                    None,
                )
            },
            attempts,
        )
    }

    fn ensemble_gpu_evaluator<'a>(
        &'a self,
        grid: &'a GpuReceptorGrid,
        session: &CudaSession,
        workspace_budget: u64,
    ) -> Result<GpuGridEvaluator<'a>, (u8, String)> {
        let ligand_desc =
            build_cuda_ligand_desc(&self.ligand, &self.system, self.cfg.scoring.profile())?;
        if self
            .cuda_workspace_device_bytes()
            .is_none_or(|bytes| bytes > workspace_budget)
        {
            return Err(usage_err(
                "ensemble CUDA grid and local optimizer workspace exceed the device memory limit",
            ));
        }
        let mapping = resolve_cuda_local_opt_mapping(
            self.cfg.cuda_mapping,
            self.cfg.optimizer,
            ligand_desc.atoms.len(),
            ligand_desc.joints.len(),
            ligand_desc.intra_pairs.len(),
            self.cfg.exhaustiveness,
            session.launch_profile(),
        )
        .map_err(|e| exec_err(format!("CUDA local optimizer mapping failed: {e}")))?;
        let workspace = create_dock_local_opt_workspace(
            session,
            grid,
            &ligand_desc,
            self.cfg.scoring.cuda().default_weights(),
            self.cfg.exhaustiveness,
            self.cfg.cuda_mapping,
        )
        .map_err(|e| exec_err(format!("CUDA local optimizer workspace failed: {e}")))?;
        Ok(self.gpu_evaluator(grid, workspace, mapping, GridCharge::default()))
    }

    fn gpu_evaluator<'a>(
        &'a self,
        gpu_grid: &'a GpuReceptorGrid,
        workspace: GpuLocalOptWorkspace,
        mapping: GridKernelMapping,
        charge: GridCharge,
    ) -> GpuGridEvaluator<'a> {
        GpuGridEvaluator {
            device_diversity: self.cfg.opt_ins.device_diversity,
            system: &self.system,
            gpu_grid,
            workspace: RefCell::new(workspace),
            population_workspace: RefCell::new(None),
            mapping,
            heavy_indices: &self.heavy_indices,
            device_ordinal: self.cfg.device_ordinal,
            charge,
            timing_acc: RefCell::new(None),
            last_error: RefCell::new(None),
            fatal_cuda_error: RefCell::new(None),
            observed_evaluations: Cell::new(0),
            failed_energy_only_evaluations: Cell::new(0),
        }
    }

    pub(super) fn run_ensemble_starts<E: PoseSearchEvaluator>(
        &self,
        evaluator: &E,
        observed_work: impl Fn() -> (usize, Option<String>),
        attempts: &mut PairAttempts<'_>,
    ) -> Result<(), (u8, String)> {
        let evaluator = EnsembleMcEvaluator {
            inner: evaluator,
            local_solves: Cell::new(0),
        };
        let mut device_failed = false;
        for (offset, record) in attempts.records.iter_mut().enumerate() {
            let ordinal = attempts.first_ordinal + offset;
            let mut config = self.search_cfg.clone();
            let mut candidate_count = 0;
            if device_failed {
                record.error = Some("CUDA workspace previously failed in this pair".to_owned());
            } else if let Err(error) = crate::ensemble_dock::configure_start(
                &record.id,
                &mut config,
                evaluator.active_torsions(),
            ) {
                record.error = Some(format!("explicit conformer start failed: {error}"));
            } else {
                attempts.ledger.dispatch(ordinal, record)?;
                evaluator.local_solves.set(0);
                let result = run_mc_search(&evaluator, &config);
                record.proposals = Some(evaluator.local_solves.get().saturating_sub(1));
                let (observed, device_failure) = observed_work();
                if record.stage != crate::ensemble_policy::Stage::Equal
                    && (observed
                        > config
                            .max_total_evaluations
                            .expect("bounded explicit start")
                        || record
                            .proposals
                            .is_some_and(|n| n > config.proposals_per_chain))
                {
                    record.search_evaluations = if device_failure.is_some() {
                        SearchEvaluations::AtLeast(observed)
                    } else {
                        SearchEvaluations::Known(observed)
                    };
                    let message = "observed MC work exceeds the adaptive start reservation";
                    record.error = Some(message.to_owned());
                    attempts.ledger.terminal(ordinal, record, 0)?;
                    return Err(exec_err(message));
                }
                if let Some(error) = device_failure {
                    device_failed = true;
                    record.search_evaluations = SearchEvaluations::AtLeast(observed);
                    record.error = Some(format!(
                        "CUDA MC search failed after {observed} observed search evaluations (remaining work unknown): {error}"
                    ));
                } else {
                    record.search_evaluations = SearchEvaluations::Known(observed);
                    let candidate = result
                        .map_err(|e| format!("MC search failed: {e}"))
                        .and_then(|search| {
                            self.ensemble_candidate(&search, ordinal, record)
                                .map_err(|(_, error)| error)
                        });
                    match candidate {
                        Ok(candidate) => {
                            attempts.candidates.push(candidate);
                            candidate_count = 1;
                        }
                        Err(error) => record.error = Some(error),
                    }
                }
            }
            attempts.ledger.terminal(ordinal, record, candidate_count)?;
        }
        Ok(())
    }

    fn ensemble_candidate(
        &self,
        search: &McSearchResult,
        start_ordinal: usize,
        record: &mut StartRecord,
    ) -> Result<PairCandidate, (u8, String)> {
        let candidate = search.candidates.first().ok_or_else(|| {
            exec_err(format!(
                "no_valid_pose: {:?} with zero feasible candidates",
                search.stop_reason
            ))
        })?;
        let direct_evaluator = CpuDirectEvaluator::new(&self.system, &self.heavy_indices);
        let direct = direct_evaluator.evaluate_pose(&candidate.pose);
        record.direct_evaluations = direct_evaluator.observed_evaluations.get();
        let direct = direct
            .map_err(|e| {
                exec_err(format!(
                    "direct evaluation failed for candidate {}: {e}",
                    candidate.candidate_id
                ))
            })?
            .energy
            .breakdown(EvaluationMode::Direct);
        let torsion_acc = TorsionAccounting {
            vina_effective_torsions: self.ligand.vina_effective_torsions,
            active_torsion_count: self.ligand.active_torsion_count,
            reported_torsdof: self.ligand.reported_torsdof,
        };
        let original = build_grid_pose_records(
            std::slice::from_ref(candidate),
            torsion_acc,
            profile_for(self.cfg.scoring.profile()).rotor_weight(),
            &self.search_cfg.rmsd_metric,
        )?
        .pop()
        .expect("one candidate produces one grid pose record");
        let result = PairCandidate {
            start_ordinal,
            receptor_index: record.receptor_index,
            ligand_index: record.ligand_index,
            original,
            direct,
        };
        if record.stage != crate::ensemble_policy::Stage::Equal {
            result.validate_for_barrier(
                &self.ligand,
                &self.heavy_indices,
                self.search_cfg.search_box,
            )?;
        }
        Ok(result)
    }

    pub(crate) fn search_homogeneous_batch_cpu(
        tasks: &[&PreparedDock],
        cpu_grid: &ReceptorGrid,
        first_charge: GridCharge,
    ) -> (Vec<Result<SearchRun, SearchFailure>>, usize) {
        if tasks.is_empty() {
            return (Vec::new(), 0);
        }
        let lead = tasks[0];
        let evaluator = match lead.cpu_grid_evaluator(cpu_grid) {
            Ok(evaluator) => evaluator,
            Err((exit_code, message)) => {
                return (
                    per_task_batch_failures(
                        exit_code,
                        message,
                        vec![0; tasks.len()],
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ),
                    0,
                );
            }
        };
        if lead.cfg.search_strategy == SearchStrategyKind::Mc {
            let cfgs: Vec<SearchConfig> = tasks.iter().map(|t| t.search_cfg.clone()).collect();
            return search_cpu_mc_batch(&evaluator, &cfgs, first_charge);
        }

        let mut runs = Vec::with_capacity(tasks.len());
        for (i, task) in tasks.iter().enumerate() {
            let eval_before = evaluator.observed_evaluations.load(Ordering::Relaxed);
            let task_start = Instant::now();
            let strategy_cfg = strategy_config_for(
                task.cfg.search_strategy,
                task.cfg.exhaustiveness,
                task.resolved_mc_steps,
            );
            let charge = if i == 0 {
                first_charge
            } else {
                GridCharge::default()
            };
            let result = match strategy_cfg {
                StrategyConfig::Csa(cfg) => {
                    run_csa_search_counted(&evaluator, &task.search_cfg, &cfg, None)
                }
                StrategyConfig::Lga(cfg) => {
                    run_lga_search_counted(&evaluator, &task.search_cfg, &cfg, None)
                }
                StrategyConfig::McChains => unreachable!("homogeneous MC handled above"),
            };
            match result {
                Ok(counted) => runs.push(Ok(SearchRun {
                    cooperative: None,
                    search: counted.result,
                    // The counted controllers already exclude energy-only failures
                    // from the local-failure count.
                    failed_energy_only_evaluations: 0,
                    search_ms: task_start.elapsed().as_secs_f64() * 1000.0,
                    cuda: None,
                    charge,
                })),
                Err(failure) => {
                    // The evaluator is exclusive to this task until all its workers
                    // join, so its counter can include work from an interrupted solve.
                    let observed = evaluator
                        .observed_evaluations
                        .load(Ordering::Relaxed)
                        .saturating_sub(eval_before);
                    let (exit_code, message) = exec_err(format!(
                        "{} search failed: {}",
                        task.cfg.search_strategy.as_str().to_uppercase(),
                        failure.error,
                    ));
                    runs.push(Err(cpu_search_failure(
                        exit_code,
                        message,
                        failure.task_work[0],
                        failure.task_unresolved_evaluations[0] > 0
                            || failure.task_indeterminate_evaluations[0],
                        Some(observed),
                        task_start.elapsed().as_secs_f64() * 1000.0,
                    )));
                }
            }
        }
        (runs, 0)
    }

    /// Run the MC search with local optimization against `grid` under the
    /// default single/multi-seed launch budget (`MULTISEED_DEVICE_BUDGET_BYTES`).
    #[cfg(test)]
    pub(crate) fn search(
        &self,
        grid: &DockGrid,
        session: Option<&CudaSession>,
        charge: GridCharge,
    ) -> Result<SearchRun, SearchFailure> {
        self.search_with_device_budget(grid, session, charge, MULTISEED_DEVICE_BUDGET_BYTES)
    }

    /// Run the MC search with local optimization against `grid` bounded by
    /// an explicit `device_budget_bytes` workspace limit for CUDA execution.
    pub(crate) fn search_with_device_budget(
        &self,
        grid: &DockGrid,
        session: Option<&CudaSession>,
        charge: GridCharge,
        device_budget_bytes: u64,
    ) -> Result<SearchRun, SearchFailure> {
        if self.cfg.cooperative() {
            return match (&grid.data, session) {
                (GridData::Cpu(cpu_grid), None) => self.search_cooperative(cpu_grid, charge),
                #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
                (GridData::Cooperative(pair), Some(active)) => {
                    self.search_resident_cooperative(pair, active, charge, device_budget_bytes)
                }
                _ => Err(exec_err(format!(
                    "{STERIC_COOPERATIVE_V1} grid and backend do not match"
                ))
                .into()),
            };
        }
        if self.cfg.resident_population()
            && !matches!((&grid.data, session), (GridData::Gpu(_), Some(_)))
        {
            return Err(exec_err(format!(
                "--{} requires a CUDA grid and session",
                self.cfg.search_execution()
            ))
            .into());
        }
        match (&grid.data, session) {
            (GridData::Cpu(cpu_grid), None) => {
                let (mut runs, _) = Self::search_homogeneous_batch_cpu(&[self], cpu_grid, charge);
                runs.pop().expect("single task produces one outcome")
            }
            (GridData::Gpu(gpu_grid), Some(session)) => {
                let (mut runs, _) = Self::search_homogeneous_batch_cuda(
                    &[self],
                    gpu_grid,
                    session,
                    charge,
                    device_budget_bytes,
                );
                runs.pop().expect("single task produces one outcome")
            }
            _ => Err(exec_err("grid backend does not match the requested backend").into()),
        }
    }

    #[cfg(test)]
    pub(crate) fn search_config(&self) -> &SearchConfig {
        &self.search_cfg
    }

    pub(crate) fn homogeneous_batch_key(&self) -> HomogeneousBatchKey {
        let bits = |v: f64| {
            if v == 0.0 {
                0.0_f64.to_bits()
            } else {
                v.to_bits()
            }
        };
        HomogeneousBatchKey {
            final_selection_bits: (
                self.search_cfg.final_rmsd_cutoff.map(bits),
                self.search_cfg.final_energy_window.map(bits),
            ),
            receptor_sha256: sha256_hex(&self.receptor_bytes),
            receptor_pdbqt_sha256: self.receptor.provenance.input_sha256.clone(),
            ligand_sha256: sha256_hex(&self.ligand_bytes),
            ligand_pdbqt_sha256: self.ligand.provenance.input_sha256.clone(),
            box_center_bits: [
                bits(self.search_box.center.x),
                bits(self.search_box.center.y),
                bits(self.search_box.center.z),
            ],
            box_size_bits: [
                bits(self.search_box.size.x),
                bits(self.search_box.size.y),
                bits(self.search_box.size.z),
            ],
            penalty_stiffness_bits: bits(self.search_box.penalty_stiffness),
            spacing_bits: bits(self.cfg.spacing),
            scoring: self.cfg.scoring.as_str(),
            optimizer: self.cfg.optimizer.as_str(),
            cuda_mapping: self.cfg.cuda_mapping.as_str(),
            search_execution: self.cfg.search_execution(),
            explicit_starts: self.search_cfg.initial_poses.is_some(),
            device_diversity: self.cfg.opt_ins.device_diversity,
            search_strategy: self.cfg.strategy_id(),
            rmsd_metric: self.cfg.rmsd_metric.as_str(),
            exhaustiveness: self.cfg.exhaustiveness,
            mc_steps: self.resolved_mc_steps,
            local_evals: self.resolved_local_evals,
            num_modes: self.search_cfg.num_modes,
        }
    }

    pub(crate) fn search_homogeneous_batch_cuda(
        tasks: &[&PreparedDock],
        gpu_grid: &GpuReceptorGrid,
        session: &CudaSession,
        first_charge: GridCharge,
        device_budget_bytes: u64,
    ) -> (Vec<Result<SearchRun, SearchFailure>>, usize) {
        if tasks.is_empty() {
            return (Vec::new(), 0);
        }
        if let Some(native) = tasks.iter().find(|task| task.cfg.resident_population()) {
            let execution = native.cfg.search_execution();
            if tasks
                .iter()
                .any(|task| task.cfg.search_execution() != execution)
            {
                return (
                    zero_eval_batch_failures(
                        tasks.len(),
                        1,
                        "mixed resident population execution modes in CUDA batch".to_owned(),
                    ),
                    0,
                );
            }
            let runs = tasks
                .iter()
                .enumerate()
                .map(|(i, task)| {
                    let charge = if i == 0 {
                        first_charge
                    } else {
                        GridCharge::default()
                    };
                    if task.cfg.opt_ins.resident_lga {
                        task.search_resident_lga(gpu_grid, session, charge, device_budget_bytes)
                    } else {
                        task.search_resident_csa(gpu_grid, session, charge, device_budget_bytes)
                    }
                })
                .collect();
            return (runs, 0);
        }
        if tasks[0].cfg.resident_mc {
            let group = ResidentGroupInput {
                tasks: tasks.iter().copied().map(ResidentTask::from).collect(),
                gpu_grid,
                first_charge,
                group_budget_bytes: device_budget_bytes,
            };
            let (mut groups_out, launches) =
                Self::search_concurrent_resident_groups_cuda(&[group], device_budget_bytes);
            (groups_out.pop().unwrap_or_default(), launches)
        } else {
            Self::search_homogeneous_batch_cuda_host(
                tasks,
                gpu_grid,
                session,
                first_charge,
                device_budget_bytes,
            )
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn search_resident_csa(
        &self,
        grid: &GpuReceptorGrid,
        session: &CudaSession,
        charge: GridCharge,
        max_device_bytes: u64,
    ) -> Result<SearchRun, SearchFailure> {
        use fd_cuda::population::{
            run_resident_csa, ResidentCsaOptions, ResidentCsaParentSelection, ResidentCsaStop,
        };

        let started = Instant::now();
        let cfg = &self.search_cfg;
        let StrategyConfig::Csa(csa) = strategy_config_for(
            self.cfg.search_strategy,
            self.cfg.exhaustiveness,
            self.resolved_mc_steps,
        ) else {
            return Err(usage_err("--resident-csa requires --search-strategy csa").into());
        };
        cfg.validate()
            .map_err(|error| usage_err(error.to_string()))?;
        let starts = cfg
            .initial_poses
            .as_deref()
            .filter(|starts| starts.len() == csa.bank_size && cfg.max_init_retries_per_chain == 0)
            .ok_or_else(|| {
                usage_err(
                    "--resident-csa requires one explicit start per bank slot and zero retries",
                )
            })?;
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
                usage_err("--resident-csa heavy-atom index exceeds the u32 device limit")
            })?;
        let local_opt = cuda_opt_options(&cfg.local_opt, self.resolved_local_evals)
            .map_err(|error| usage_err(error.to_string()))?;
        let lo = cfg.search_box.min_corner();
        let hi = cfg.search_box.max_corner();
        let options = ResidentCsaOptions {
            // A dock run has one task per unique seed. Its ledger is isolated.
            task_id: cfg.seed,
            attempt_id: 0,
            seed: cfg.seed,
            ligand_identity_hash: cfg.ligand_identity_hash,
            local_opt,
            total_evaluations: cfg.max_total_evaluations.map_or(u64::MAX, |cap| cap as u64),
            max_device_bytes,
            chunk_rounds: 8,
            search_min: [lo.x, lo.y, lo.z],
            search_max: [hi.x, hi.y, hi.z],
            feasibility_tolerance: cfg.search_box.feasibility_tolerance_angstrom,
            rounds: csa.rounds,
            initial_cutoff: csa.initial_cutoff_angstrom,
            cutoff_for_round: &|round| csa.cutoff_for_round(round),
            seeds_per_round: csa.seeds_per_round,
            children_per_seed: csa.children_per_seed,
            parent_selection: match csa.parent_selection {
                fd_optim::csa::ParentSelection::LowestEnergyUnused => {
                    ResidentCsaParentSelection::LowestEnergyUnused
                }
                fd_optim::csa::ParentSelection::RandomUnused => {
                    ResidentCsaParentSelection::RandomUnused
                }
            },
            mutation_weight: csa.operator_weights.mutation,
            crossover_weight: csa.operator_weights.crossover,
            translation_probability: cfg.mutation_probs.translation,
            rotation_probability: cfg.mutation_probs.rotation,
            torsion_probability: cfg.mutation_probs.torsion,
            translation_step_angstrom: cfg.translation_step_angstrom,
            rotation_step_rad: cfg.rotation_step_rad,
            torsion_step_rad: cfg.torsion_step_rad,
        };
        let device = run_resident_csa(
            grid,
            &ligand,
            self.cfg.scoring.cuda().default_weights(),
            &starts,
            &heavy,
            &options,
            None,
        )
        .map_err(|failure| {
            let exit_code = if matches!(&failure.error, CudaError::LaunchLimit(_))
                || (matches!(&failure.error, CudaError::InvalidInput(_))
                    && failure.stage_status.is_none()
                    && failure.work.remaining == options.total_evaluations
                    && !failure.work.indeterminate)
            {
                2
            } else {
                1
            };
            resident_csa_failure(exit_code, failure.to_string(), failure.work, started)
        })?;
        let completed_failure = |message: String| {
            let mut failure = resident_csa_failure(1, message, device.work, started);
            failure.resident_proposals = Some(device.accounting.proposals_attempted as usize);
            failure.cuda_kernel_ms = device.timing.kernel_ms;
            failure.cuda_htod_ms = device.timing.htod_ms;
            failure.cuda_dtoh_ms = device.timing.dtoh_ms;
            failure
        };
        if device.work.indeterminate
            || device.work.unresolved != 0
            || device.work.other_evaluations != 0
            || device.work.energy_only_evaluations != 0
        {
            return Err(completed_failure("invalid OPT-00 work receipt".to_owned()));
        }
        let best_search_pose = device
            .best
            .map(|candidate| {
                resident_csa_candidate(
                    candidate,
                    device.best_feasible,
                    &self.system,
                    &self.heavy_indices,
                )
            })
            .transpose()
            .map_err(|error| completed_failure(error.to_string()))?;
        let bank = device
            .bank
            .into_iter()
            .map(|candidate| {
                resident_csa_candidate(candidate, true, &self.system, &self.heavy_indices)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| completed_failure(error.to_string()))?;
        let candidates = cluster_top_k(&bank, &cfg.final_clustering())
            .map_err(|error| completed_failure(error.to_string()))?;
        let stop_reason = match device.stop {
            ResidentCsaStop::Cancelled => SearchStopReason::Cancelled,
            ResidentCsaStop::EmptyFeasibleBank => SearchStopReason::AllChainsFailedInitialization,
            ResidentCsaStop::EvaluationBudgetExhausted => {
                SearchStopReason::EvaluationBudgetExhausted
            }
            ResidentCsaStop::Completed => SearchStopReason::Completed,
        };
        let counts = device.accounting;
        let initialized = counts.chains_initialized as usize;
        let accounting = SearchAccounting {
            chains_requested: csa.bank_size,
            chains_initialized: initialized,
            chains_failed_initialization: csa.bank_size.saturating_sub(initialized),
            init_attempts: counts.init_attempts as usize,
            proposals_attempted: counts.proposals_attempted as usize,
            proposals_accepted_mc: counts.accepted as usize,
            proposals_rejected_mc: counts.rejected as usize,
            proposals_rejected_local_failure: counts.local_failures as usize,
            proposals_truncated_local: counts.truncated as usize,
            proposals_infeasible: counts.infeasible as usize,
            total_joint_evaluations: device.work.joint_evaluations as usize,
            cancelled: stop_reason == SearchStopReason::Cancelled,
            ..SearchAccounting::default()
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
            search_ms: started.elapsed().as_secs_f64() * 1000.0,
            cuda: Some(cuda),
            charge,
        })
    }

    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    fn search_resident_csa(
        &self,
        _grid: &GpuReceptorGrid,
        _session: &CudaSession,
        _charge: GridCharge,
        _max_device_bytes: u64,
    ) -> Result<SearchRun, SearchFailure> {
        Err(exec_err("--resident-csa requires the Linux 64-bit CUDA runtime").into())
    }

    fn search_homogeneous_batch_cuda_host(
        tasks: &[&PreparedDock],
        gpu_grid: &GpuReceptorGrid,
        session: &CudaSession,
        first_charge: GridCharge,
        device_budget_bytes: u64,
    ) -> (Vec<Result<SearchRun, SearchFailure>>, usize) {
        let lead = tasks[0];
        let ligand_desc =
            match build_cuda_ligand_desc(&lead.ligand, &lead.system, lead.cfg.scoring.profile()) {
                Ok(desc) => desc,
                Err((exit_code, msg)) => {
                    return (zero_eval_batch_failures(tasks.len(), exit_code, msg), 0)
                }
            };
        let total_moving: usize = ligand_desc
            .joints
            .iter()
            .map(|j| j.moving_atoms.len())
            .sum();
        let weights = lead.cfg.scoring.cuda().default_weights();
        let num_chains = lead.cfg.exhaustiveness;
        if lead.cfg.search_strategy != SearchStrategyKind::Mc {
            let poses_per_task = strategy_workspace_poses(
                lead.cfg.search_strategy,
                num_chains,
                lead.resolved_mc_steps,
            );
            if let Err((exit_code, msg)) =
                max_tasks_for_device_budget(1, poses_per_task, device_budget_bytes, |_| {
                    lead.cuda_workspace_device_bytes()
                })
            {
                return (zero_eval_batch_failures(tasks.len(), exit_code, msg), 0);
            }
            let launch_profile = session.launch_profile();
            let mapping = match resolve_cuda_local_opt_mapping(
                lead.cfg.cuda_mapping,
                lead.cfg.optimizer,
                ligand_desc.atoms.len(),
                ligand_desc.joints.len(),
                ligand_desc.intra_pairs.len(),
                poses_per_task,
                launch_profile,
            ) {
                Ok(mapping) => mapping,
                Err(e) => {
                    let (exit_code, msg) =
                        exec_err(format!("CUDA local optimizer mapping failed: {e}"));
                    return (zero_eval_batch_failures(tasks.len(), exit_code, msg), 0);
                }
            };
            let ws_start = Instant::now();
            let workspace = match create_dock_local_opt_workspace(
                session,
                gpu_grid,
                &ligand_desc,
                weights,
                poses_per_task,
                lead.cfg.cuda_mapping,
            ) {
                Ok(ws) => ws,
                Err(e) => {
                    let wall_ms = ws_start.elapsed().as_secs_f64() * 1000.0;
                    let inv = 1.0 / (tasks.len() as f64);
                    let (exit_code, msg) =
                        exec_err(format!("CUDA local optimizer workspace failed: {e}"));
                    return (
                        zero_eval_batch_failures_with_timing(
                            tasks.len(),
                            exit_code,
                            msg,
                            wall_ms * inv,
                            0.0,
                            0.0,
                            0.0,
                        ),
                        0,
                    );
                }
            };
            let evaluator = lead.gpu_evaluator(gpu_grid, workspace, mapping, GridCharge::default());
            let mut all_runs = Vec::with_capacity(tasks.len());
            for (idx, task) in tasks.iter().enumerate() {
                let task_start = Instant::now();
                *evaluator.timing_acc.borrow_mut() = None;
                *evaluator.last_error.borrow_mut() = None;
                *evaluator.fatal_cuda_error.borrow_mut() = None;
                evaluator.observed_evaluations.set(0);
                evaluator.failed_energy_only_evaluations.set(0);
                let task_charge = if idx == 0 {
                    first_charge
                } else {
                    GridCharge::default()
                };
                let strategy_cfg = strategy_config_for(
                    task.cfg.search_strategy,
                    task.cfg.exhaustiveness,
                    task.resolved_mc_steps,
                );
                match run_strategy(&evaluator, &task.search_cfg, &strategy_cfg, None) {
                    Ok(search) => {
                        let wall_ms = task_start.elapsed().as_secs_f64() * 1000.0;
                        if let Some(fatal) = evaluator.fatal_cuda_error.borrow().clone() {
                            let (kernel_ms, htod_ms, dtoh_ms) = evaluator
                                .timing_acc
                                .borrow()
                                .as_ref()
                                .map_or((0.0, 0.0, 0.0), |c| (c.kernel_ms, c.htod_ms, c.dtoh_ms));
                            let observed = evaluator.observed_evaluations.get();
                            let label = task.cfg.search_strategy.as_str().to_uppercase();
                            let (exit_code, message) = exec_err(format!(
                                "CUDA {label} search failed (observed_evaluations={observed}): {fatal}"
                            ));
                            all_runs.push(Err(SearchFailure {
                                resident_proposals: None,
                                evaluations_complete: false,
                                exit_code,
                                message,
                                total_evaluations: observed,
                                search_ms: wall_ms,
                                cuda_kernel_ms: kernel_ms,
                                cuda_htod_ms: htod_ms,
                                cuda_dtoh_ms: dtoh_ms,
                            }));
                            continue;
                        }
                        let cuda = evaluator.timing_acc.borrow_mut().take().map(|mut c| {
                            c.grid_upload_ms = task_charge.htod_ms;
                            c.grid_kernel_ms = task_charge.kernel_ms;
                            c.grid_validate_dtoh_ms = task_charge.dtoh_ms;
                            c
                        });
                        all_runs.push(Ok(SearchRun {
                            cooperative: None,
                            search,
                            failed_energy_only_evaluations: evaluator
                                .failed_energy_only_evaluations
                                .get(),
                            search_ms: wall_ms,
                            cuda,
                            charge: task_charge,
                        }));
                    }
                    Err(err) => {
                        let wall_ms = task_start.elapsed().as_secs_f64() * 1000.0;
                        let (kernel_ms, htod_ms, dtoh_ms) = evaluator
                            .timing_acc
                            .borrow()
                            .as_ref()
                            .map_or((0.0, 0.0, 0.0), |c| (c.kernel_ms, c.htod_ms, c.dtoh_ms));
                        let label = task.cfg.search_strategy.as_str().to_uppercase();
                        let detail = evaluator
                            .last_error
                            .borrow()
                            .clone()
                            .or_else(|| evaluator.fatal_cuda_error.borrow().clone());
                        let (exit_code, message) = if let Some(detail) = detail {
                            exec_err(format!("CUDA {label} search failed: {err}: {detail}"))
                        } else {
                            exec_err(format!("CUDA {label} search failed: {err}"))
                        };
                        all_runs.push(Err(SearchFailure {
                            resident_proposals: None,
                            evaluations_complete: evaluator.fatal_cuda_error.borrow().is_none(),
                            exit_code,
                            message,
                            total_evaluations: evaluator.observed_evaluations.get(),
                            search_ms: wall_ms,
                            cuda_kernel_ms: kernel_ms,
                            cuda_htod_ms: htod_ms,
                            cuda_dtoh_ms: dtoh_ms,
                        }));
                    }
                }
            }
            return (all_runs, 0);
        }
        let max_tasks = match max_tasks_for_device_budget(
            tasks.len(),
            num_chains,
            device_budget_bytes,
            |poses| {
                local_opt_device_estimator(lead.cfg.cuda_mapping)(
                    poses,
                    ligand_desc.atoms.len(),
                    ligand_desc.joints.len(),
                    total_moving,
                    ligand_desc.intra_pairs.len(),
                )
            },
        ) {
            Ok(cap) => cap,
            Err((exit_code, msg)) => {
                return (zero_eval_batch_failures(tasks.len(), exit_code, msg), 0);
            }
        };

        // Resolve kernel mapping once from per-task inputs (`num_chains`, NOT
        // `chunk.len() * num_chains`) so every task in a homogeneous batch
        // (full chunks and remainder chunks alike) executes the exact same
        // kernel mapping as a solo `dock` run.
        let launch_profile = session.launch_profile();
        let mapping = match lead.host_mc_mapping(launch_profile) {
            Ok(mapping) => mapping,
            Err(e) => {
                let (exit_code, msg) =
                    exec_err(format!("CUDA local optimizer mapping failed: {e}"));
                return (zero_eval_batch_failures(tasks.len(), exit_code, msg), 0);
            }
        };

        let mut all_runs = Vec::with_capacity(tasks.len());
        let mut packed_launches = 0usize;
        for (chunk_idx, chunk) in tasks.chunks(max_tasks).enumerate() {
            let chunk_start = Instant::now();
            let total_poses = chunk.len() * num_chains;
            let workspace = match create_dock_local_opt_workspace(
                session,
                gpu_grid,
                &ligand_desc,
                weights,
                total_poses,
                lead.cfg.cuda_mapping,
            ) {
                Ok(ws) => ws,
                Err(e) => {
                    let wall_ms = chunk_start.elapsed().as_secs_f64() * 1000.0;
                    let inv = 1.0 / (chunk.len() as f64);
                    let (exit_code, msg) =
                        exec_err(format!("CUDA local optimizer workspace failed: {e}"));
                    all_runs.extend(zero_eval_batch_failures_with_timing(
                        chunk.len(),
                        exit_code,
                        msg,
                        wall_ms * inv,
                        0.0,
                        0.0,
                        0.0,
                    ));
                    continue;
                }
            };
            let chunk_charge = if chunk_idx == 0 {
                first_charge
            } else {
                GridCharge::default()
            };
            let evaluator = lead.gpu_evaluator(gpu_grid, workspace, mapping, chunk_charge);
            let cfgs: Vec<SearchConfig> = chunk.iter().map(|t| t.search_cfg.clone()).collect();
            let results = match run_mc_search_batch_with_evals(&evaluator, &cfgs, None) {
                Ok(results) => results,
                Err(batch_err) => {
                    let wall_ms = chunk_start.elapsed().as_secs_f64() * 1000.0;
                    let inv = 1.0 / (chunk.len() as f64);
                    let (kernel_ms, htod_ms, dtoh_ms) = evaluator
                        .timing_acc
                        .borrow()
                        .as_ref()
                        .map_or((0.0, 0.0, 0.0), |c| (c.kernel_ms, c.htod_ms, c.dtoh_ms));
                    let (exit_code, message) =
                        if let Some(detail) = evaluator.last_error.borrow().as_deref() {
                            exec_err(format!(
                                "CUDA MC search failed: {}: {detail}",
                                batch_err.error
                            ))
                        } else {
                            exec_err(format!("CUDA MC search failed: {}", batch_err.error))
                        };
                    let mut failures = per_task_batch_failures(
                        exit_code,
                        message,
                        batch_err.task_evaluations,
                        wall_ms * inv,
                        kernel_ms * inv,
                        htod_ms * inv,
                        dtoh_ms * inv,
                    );
                    if evaluator.fatal_cuda_error.borrow().is_some() {
                        for failure in failures
                            .iter_mut()
                            .filter_map(|result| result.as_mut().err())
                        {
                            failure.evaluations_complete = false;
                        }
                    }
                    all_runs.extend(failures);
                    continue;
                }
            };
            let wall_ms = chunk_start.elapsed().as_secs_f64() * 1000.0;
            let inv = 1.0 / (chunk.len() as f64);
            let shared_cuda = evaluator.timing_acc.borrow_mut().take();
            packed_launches += 1;
            for (local_idx, search) in results.into_iter().enumerate() {
                let task_charge = if chunk_idx == 0 && local_idx == 0 {
                    first_charge
                } else {
                    GridCharge::default()
                };
                let cuda = shared_cuda.as_ref().map(|c| CudaExecutionSummary {
                    device_ordinal: c.device_ordinal,
                    device_name: c.device_name.clone(),
                    driver_version: c.driver_version,
                    compute_capability: c.compute_capability,
                    ptx_source: c.ptx_source.clone(),
                    kernel_mapping: c.kernel_mapping.clone(),
                    batches_executed: c.batches_executed,
                    grid_upload_ms: task_charge.htod_ms,
                    grid_kernel_ms: task_charge.kernel_ms,
                    grid_validate_dtoh_ms: task_charge.dtoh_ms,
                    htod_ms: c.htod_ms * inv,
                    kernel_ms: c.kernel_ms * inv,
                    dtoh_ms: c.dtoh_ms * inv,
                });
                all_runs.push(Ok(SearchRun {
                    cooperative: None,
                    search,
                    failed_energy_only_evaluations: 0,
                    search_ms: wall_ms * inv,
                    cuda,
                    charge: task_charge,
                }));
            }
        }
        (all_runs, packed_launches)
    }

    fn search_concurrent_resident_groups_cuda(
        groups: &[ResidentGroupInput<'_>],
        total_ws_budget_bytes: u64,
    ) -> (Vec<Vec<Result<SearchRun, SearchFailure>>>, usize) {
        Self::search_pooled_resident_groups(
            groups,
            total_ws_budget_bytes,
            &mut ResidentPool::default(),
        )
    }

    pub(crate) fn search_pooled_resident_groups(
        groups: &[ResidentGroupInput<'_>],
        total_ws_budget_bytes: u64,
        pool: &mut ResidentPool,
    ) -> (Vec<Vec<Result<SearchRun, SearchFailure>>>, usize) {
        if groups.is_empty() {
            return (Vec::new(), 0);
        }
        if pool.trial.is_staged_opt00() {
            let (exit_code, msg) = exec_err(
                "staged OPT00 workspace is supported only in continuous resident screening",
            );
            let out = groups
                .iter()
                .map(|g| {
                    g.tasks
                        .iter()
                        .map(|_| Err((exit_code, msg.clone()).into()))
                        .collect()
                })
                .collect();
            return (out, 0);
        }
        let mut results: Vec<Vec<Option<Result<SearchRun, SearchFailure>>>> = groups
            .iter()
            .map(|g| (0..g.tasks.len()).map(|_| None).collect())
            .collect();

        let plan_start = pool.mark();
        let Some(first_group) = groups.iter().find(|g| !g.tasks.is_empty()) else {
            return (groups.iter().map(|_| Vec::new()).collect(), 0);
        };
        let info = match first_group
            .gpu_grid
            .device_info()
            .ok_or_else(|| exec_err(fd_cuda::CudaError::DriverLibraryUnavailable))
            .and_then(|info| {
                Some(info)
                    .filter(|d| {
                        groups.iter().filter(|g| !g.tasks.is_empty()).all(|g| {
                            g.gpu_grid
                                .device_info()
                                .is_some_and(|grid| grid.ordinal == d.ordinal)
                                && g.tasks
                                    .iter()
                                    .all(|t| t.prepared.cfg.device_ordinal == d.ordinal)
                        })
                    })
                    .ok_or_else(|| exec_err("CUDA grid device does not match the task device"))
            }) {
            Ok(info) => info,
            Err((exit_code, msg)) => {
                let out = groups
                    .iter()
                    .map(|g| zero_eval_batch_failures(g.tasks.len(), exit_code, msg.clone()))
                    .collect();
                return (out, 0);
            }
        };

        struct ResidentSubchunk<'a> {
            g_idx: usize,
            task_offset: usize,
            tasks: &'a [ResidentTask<'a>],
            is_first_subchunk: bool,
            gpu_grid: &'a GpuReceptorGrid,
            first_charge: GridCharge,
            desc: LocalOptLigandDesc,
            weights: fd_cuda::FdVinaWeightsF32,
            options: McChunkOptions,
            chunk_schedule: ResidentChunkSchedule,
            budget: Option<u32>,
            num_chains: usize,
            pivot: Vec3,
            est_ws_bytes: u64,
        }

        let mut subchunks: Vec<ResidentSubchunk<'_>> = Vec::new();
        for (g_idx, group) in groups.iter().enumerate() {
            if group.tasks.is_empty() {
                continue;
            }
            let lead = group.tasks[0].prepared;
            let config = group.tasks[0].config;
            let num_chains = config.num_chains;
            let weights = lead.cfg.scoring.cuda().default_weights();
            let plan = || {
                let desc =
                    build_cuda_ligand_desc(&lead.ligand, &lead.system, lead.cfg.scoring.profile())?;
                let total_moving: usize = desc.joints.iter().map(|j| j.moving_atoms.len()).sum();
                let cap_budget = group.group_budget_bytes.min(total_ws_budget_bytes);
                let max_tasks = max_tasks_for_device_budget(
                    group.tasks.len(),
                    num_chains,
                    cap_budget,
                    |chains| {
                        pool.trial.estimate_workspace_device_bytes(
                            chains,
                            desc.atoms.len(),
                            desc.joints.len(),
                            total_moving,
                            desc.intra_pairs.len(),
                        )
                    },
                )?;
                let budget = resident_group_budget(
                    num_chains,
                    group.tasks.iter().map(|t| t.config.max_total_evaluations),
                )?;
                let options = build_resident_chunk_options(config)?;
                Ok::<_, (u8, String)>((desc, total_moving, max_tasks, budget, options))
            };
            let (desc, total_moving, max_tasks, budget, options) = match plan() {
                Ok(plan) => plan,
                Err(error) => {
                    results[g_idx].fill_with(|| Some(Err(error.clone().into())));
                    continue;
                }
            };

            let mut chunk_schedule = ResidentChunkSchedule::new(
                config.num_modes,
                num_chains,
                config.proposals_per_chain,
            );
            chunk_schedule.observe_every_step = lead.cfg.opt_ins.audit_every_step;
            let pivot = lead.system.kinematics.pivot_ref();

            let mut task_offset = 0usize;
            for (batch_idx, chunk) in group.tasks.chunks(max_tasks).enumerate() {
                let total_chains = chunk.len() * num_chains;
                let est_ws_bytes = pool
                    .trial
                    .estimate_workspace_device_bytes(
                        total_chains,
                        desc.atoms.len(),
                        desc.joints.len(),
                        total_moving,
                        desc.intra_pairs.len(),
                    )
                    .unwrap_or(u64::MAX);
                subchunks.push(ResidentSubchunk {
                    g_idx,
                    task_offset,
                    tasks: chunk,
                    is_first_subchunk: batch_idx == 0,
                    gpu_grid: group.gpu_grid,
                    first_charge: if batch_idx == 0 {
                        group.first_charge
                    } else {
                        GridCharge::default()
                    },
                    desc: desc.clone(),
                    weights,
                    options,
                    chunk_schedule,
                    budget,
                    num_chains,
                    pivot,
                    est_ws_bytes,
                });
                task_offset += chunk.len();
            }
        }

        // Partition subchunks into concurrent stream waves within the device workspace budget.
        let mut waves: Vec<Vec<ResidentSubchunk<'_>>> = Vec::new();
        let mut cur_wave: Vec<ResidentSubchunk<'_>> = Vec::new();
        let mut cur_bytes = 0u64;
        for sc in subchunks {
            let fits_budget = cur_bytes.saturating_add(sc.est_ws_bytes) <= total_ws_budget_bytes;
            if !cur_wave.is_empty() && (cur_wave.len() >= pool.staging_limit() || !fits_budget) {
                waves.push(std::mem::take(&mut cur_wave));
                cur_bytes = 0;
            }
            cur_bytes = cur_bytes.saturating_add(sc.est_ws_bytes);
            cur_wave.push(sc);
        }
        if !cur_wave.is_empty() {
            waves.push(cur_wave);
        }

        struct FinalizedTask {
            candidates: Vec<CandidatePose>,
            candidate_supports: Vec<usize>,
            accounting: SearchAccounting,
            stop_reason: SearchStopReason,
        }

        // Failures carry no timing; the wave drain charges it.
        type SlotFinalizeOutcome = Result<FinalizedTask, SearchFailure>;

        fn finalize_slot_tasks(slot: &mut ActiveSlot<'_>) -> Vec<SlotFinalizeOutcome> {
            let c_tasks = slot.sc.tasks.len();
            let num_chains = slot.sc.num_chains;
            let final_result = slot
                .last_result
                .as_ref()
                .expect("at least one resident MC chunk executed");
            // This terminal step consumes every archive, even on audit error.
            // A second call must not silently report a set of empty pools.
            assert_eq!(slot.pools.len(), c_tasks);
            let mut out = Vec::with_capacity(c_tasks);
            for (t_idx, mut archive) in std::mem::take(&mut slot.pools).into_iter().enumerate() {
                let task = slot.sc.tasks[t_idx];
                let tcfg = task.config;
                let slice = final_result
                    .chains
                    .get(t_idx * num_chains..(t_idx + 1) * num_chains)
                    .unwrap_or_default();
                let audit = audit_resident_effort(Some(slice), tcfg, None, false);
                let result = task.prepared.measure_resident_candidates(|| {
                    if let Err(rejected) = &audit {
                        return Err(rejected.message.clone());
                    }
                    let first_id = slot.next_ids[t_idx];
                    let additional = task.prepared.cfg.opt_ins.admit_final_current.then(|| {
                        admit_final_currents(
                            task,
                            slice,
                            slot.sc.pivot,
                            slot.sc.options.feasibility_tolerance,
                            first_id,
                            &mut archive,
                        )
                    });
                    let (kept, supports) = fd_optim::rmsd::into_cluster_top_k_with_support(
                        archive,
                        &tcfg.final_clustering(),
                        fd_optim::rmsd::DEFAULT_RMSD_CUTOFF_ANGSTROM,
                    )
                    .map_err(|e| SearchError::from(e).to_string())?;
                    if task.prepared.cfg.opt_ins.audit_resident_candidates {
                        candidate_audit::finish(tcfg, &kept)?;
                    }
                    if let Some(added) = additional {
                        candidate_audit::final_bank(first_id, added, &kept)?;
                    }
                    Ok::<_, String>((kept, supports))
                });
                let accounting = match audit {
                    Ok(accounting) => accounting,
                    Err(failure) => {
                        out.push(Err(failure));
                        continue;
                    }
                };
                match result {
                    Ok((candidates, candidate_supports)) => {
                        let stop_reason = resident_stop_reason(
                            slice.iter().map(|c| &c.state),
                            slot.sc.budget.is_some(),
                            accounting.chains_initialized,
                            !candidates.is_empty(),
                        );
                        out.push(Ok(FinalizedTask {
                            candidates,
                            candidate_supports,
                            accounting,
                            stop_reason,
                        }));
                    }
                    Err(e) => out.push(Err(SearchFailure {
                        resident_proposals: Some(accounting.proposals_attempted),
                        total_evaluations: accounting.total_joint_evaluations,
                        ..exec_err(e).into()
                    })),
                }
            }
            out
        }

        struct ActiveSlot<'a> {
            sc: ResidentSubchunk<'a>,
            ws: GpuMcWorkspace,
            pools: Vec<Vec<CandidatePose>>,
            bests: Vec<Option<CandidatePose>>,
            next_ids: Vec<u64>,
            prev_accepts: Vec<Vec<u32>>,
            prev_best_keys: Vec<Vec<Option<(u32, u32)>>>,
            total_htod_ms: f64,
            total_kernel_ms: f64,
            total_dtoh_ms: f64,
            chunks_executed: usize,
            last_result: Option<fd_cuda::McChunkResult>,
            finalized: Option<Vec<SlotFinalizeOutcome>>,
            exec_err: Option<(u8, String)>,
            unknown_chunk: bool,
        }

        let mut packed_waves = 0usize;
        let mut waves = std::collections::VecDeque::from(waves);
        pool.record("resident_plan", plan_start);
        while let Some(wave) = waves.pop_front() {
            let wave_start = Instant::now();
            let mut active: Vec<ActiveSlot<'_>> = Vec::with_capacity(wave.len());

            // Plan all replacements before allocating. Reserve new minima
            // first, then spend only the slack on larger cached allocations.
            let mut slack = wave.iter().fold(total_ws_budget_bytes, |b, sc| {
                b.saturating_sub(sc.est_ws_bytes)
            });
            let reuse: Vec<_> = wave
                .iter()
                .map(|sc| {
                    let idx = select_idle_workspace(
                        &pool.idle,
                        pool.trial,
                        sc.est_ws_bytes,
                        groups[sc.g_idx].group_budget_bytes,
                        slack,
                        GpuMcWorkspace::has_ordered_pair_stage,
                        |ws| {
                            ws.fits_ligand(
                                sc.gpu_grid,
                                &sc.desc,
                                sc.weights,
                                sc.tasks.len() * sc.num_chains,
                            )
                        },
                    )?;
                    let entry = pool.idle.swap_remove(idx);
                    slack -= entry.bytes - sc.est_ws_bytes;
                    Some(entry)
                })
                .collect();
            pool.clear_idle("resident_drop_unmatched");
            let mut remaining = wave.into_iter();
            let mut reserved = reuse.into_iter();
            let mut split = false;
            while let Some(mut sc) = remaining.next() {
                let cached = reserved.next().expect("one reservation per subchunk");
                let c_tasks = sc.tasks.len();
                let total_chains = c_tasks * sc.num_chains;
                let slot_t0 = Instant::now();
                let workspace = if let Some(entry) = cached {
                    sc.est_ws_bytes = entry.bytes;
                    let result = entry
                        .workspace
                        .rebind_ligand(sc.gpu_grid, &sc.desc, sc.weights, total_chains)
                        .inspect(|_| pool.hits += 1);
                    if pool.profile {
                        pool.workspace_profile.rebind_attempts += 1;
                        pool.workspace_profile.rebind_failures += usize::from(result.is_err());
                        pool.record("resident_rebind", Some(slot_t0));
                    }
                    result
                } else {
                    let trial = pool.trial;
                    let fresh = pool.allocate_wave_fresh(reserved.as_mut_slice(), || {
                        trial.new_workspace(sc.gpu_grid, &sc.desc, sc.weights, total_chains)
                    });
                    if fresh
                        .as_ref()
                        .is_err_and(|e| defer_workspace_oom(e, active.len()))
                    {
                        // Settle the initialized prefix exactly once; only the
                        // untouched suffix retries, without cached allocations.
                        // Strictly shorter waves terminate even under pressure.
                        let tail = std::iter::once(sc).chain(remaining).collect();
                        waves.push_front(tail);
                        pool.workspace_oom_splits += 1;
                        split = true;
                        break;
                    }
                    fresh
                };
                pool.record("resident_workspace", pool.profile.then_some(slot_t0));
                let initialize = || {
                    let starts = pool.mark();
                    let mut ws = workspace
                        .map_err(|e| exec_err(format!("CUDA resident MC workspace failed: {e}")))?;
                    let mut poses = Vec::with_capacity(total_chains);
                    let mut specs = Vec::with_capacity(total_chains);
                    for task in sc.tasks {
                        let tcfg = task.config;
                        poses.extend(resident_chain_starts(tcfg, &task.prepared.system)?);
                        for chain_id in 0..sc.num_chains {
                            let eval_budget = sc.budget.map(|total| {
                                let base = total / (sc.num_chains as u32);
                                let rem = total % (sc.num_chains as u32);
                                base + u32::from((chain_id as u32) < rem)
                            });
                            specs.push(ChainInitSpec {
                                seed: tcfg.seed,
                                ligand_identity_hash: tcfg.ligand_identity_hash,
                                logical_chain_id: chain_id,
                                eval_budget,
                            });
                        }
                    }
                    pool.record("resident_starts", starts);
                    let init = pool.mark();
                    let ms = ws.init_chains_with_specs(&poses, &specs).map_err(|e| {
                        exec_err(format!("CUDA resident MC initialization failed: {e}"))
                    })?;
                    pool.record("resident_init", init);
                    Ok::<_, (u8, String)>((ws, ms))
                };
                let (ws, init_ms) = match initialize() {
                    Ok(slot) => slot,
                    Err(error) => {
                        let search_ms = slot_t0.elapsed().as_secs_f64() * 1000.0 / c_tasks as f64;
                        results[sc.g_idx][sc.task_offset..sc.task_offset + c_tasks].fill_with(
                            || {
                                Some(Err(SearchFailure {
                                    search_ms,
                                    ..error.clone().into()
                                }))
                            },
                        );
                        continue;
                    }
                };

                let num_chains = sc.num_chains;
                active.push(ActiveSlot {
                    sc,
                    ws,
                    pools: vec![Vec::new(); c_tasks],
                    bests: vec![None; c_tasks],
                    next_ids: vec![1; c_tasks],
                    prev_accepts: vec![vec![0u32; num_chains]; c_tasks],
                    prev_best_keys: vec![vec![None; num_chains]; c_tasks],
                    total_htod_ms: init_ms,
                    total_kernel_ms: 0.0,
                    total_dtoh_ms: 0.0,
                    chunks_executed: 0,
                    last_result: None,
                    finalized: None,
                    exec_err: None,
                    unknown_chunk: false,
                });
            }

            pool.record("resident_setup", pool.profile.then_some(wave_start));
            if active.is_empty() {
                continue;
            }

            // Each stream owns at most one outstanding chunk. Default FIFO
            // preserves round/slot order. Dynamic mode refills vacant launch
            // slots from the already charged and initialized staging window.
            let width = pool.stream_width();
            pool.peak_workspace_bytes = pool
                .peak_workspace_bytes
                .max(active.iter().map(|slot| slot.sc.est_ws_bytes).sum());
            let mut pending: std::collections::VecDeque<(usize, usize, PendingMcChunk<'_>)> =
                std::collections::VecDeque::with_capacity(active.len());
            fn launch<'a>(
                s_idx: usize,
                round: usize,
                slot: &mut ActiveSlot<'a>,
                trial: ResidentTrial,
            ) -> Option<(usize, usize, PendingMcChunk<'a>)> {
                let chunk_steps = slot.sc.chunk_schedule.steps_at(round)?;
                // A counted walk can spend every quota before the step ceiling.
                // The last successful snapshot already contains all candidates.
                if slot.exec_err.is_some()
                    || (slot.sc.budget.is_some()
                        && slot.last_result.as_ref().is_some_and(|result| {
                            resident_quota_spent(result.chains.iter().map(|s| &s.state))
                        }))
                {
                    return None;
                }
                let mut chunk_opts = slot.sc.options;
                chunk_opts.chunk_steps = match u32::try_from(chunk_steps) {
                    Ok(v) => v,
                    Err(e) => {
                        slot.exec_err = Some(exec_err(e));
                        return None;
                    }
                };
                let launched = match trial {
                    ResidentTrial::Ordered => slot
                        .ws
                        .launch_staged_ordered_chunk(slot.sc.gpu_grid, chunk_opts),
                    ResidentTrial::StagedOpt00 => Err(fd_cuda::CudaError::InvalidInput(
                        "staged OPT00 workspace is supported only in continuous resident screening",
                    )),
                    ResidentTrial::Standard => slot.ws.launch_chunk(slot.sc.gpu_grid, chunk_opts),
                    ResidentTrial::Opt01 { history, policy } => {
                        chunk_opts.local_opt_params.lbfgs_history = history;
                        slot.ws
                            .launch_opt01_trial(slot.sc.gpu_grid, chunk_opts, policy)
                    }
                };
                match launched {
                    Ok(handle) => Some((s_idx, round, handle)),
                    Err(e) => {
                        slot.unknown_chunk = true;
                        slot.exec_err =
                            Some(exec_err(format!("CUDA resident MC launch failed: {e}")));
                        None
                    }
                }
            }
            let mut staged = 0;
            let mut drain_start = None;
            let mut ready_to_finalize: std::collections::VecDeque<usize> =
                std::collections::VecDeque::new();
            loop {
                let submit_start = pool.mark();
                while pending.len() < width && staged < active.len() {
                    if let Some(start) = launch(staged, 0, &mut active[staged], pool.trial) {
                        pool.before_submission(submit_start);
                        pending.push_back(start);
                        pool.peak_pending = pool.peak_pending.max(pending.len());
                        pool.refills += usize::from(staged >= width);
                    }
                    staged += 1;
                }
                pool.record("resident_submit", submit_start);
                if pending.is_empty() {
                    break;
                }
                // Overlap CPU candidate clustering of already-completed slots
                // while GPU work is guaranteed in flight on other streams.
                if let Some(done_idx) = ready_to_finalize.pop_front() {
                    let overlap_fin = pool.mark();
                    let slot = &mut active[done_idx];
                    if slot.exec_err.is_none() && slot.finalized.is_none() {
                        slot.finalized = Some(finalize_slot_tasks(slot));
                    }
                    pool.record("resident_finalize", overlap_fin);
                }
                let wait_start = pool.mark();
                // One bounded scan. If nothing is ready, block on the oldest
                // snapshot instead of spinning. Never skip a query failure.
                let mut query_error = None;
                let mut index = 0;
                if pool.dynamic && pending.len() > 1 {
                    index = pending
                        .iter()
                        .position(|(_, _, h)| match h.snapshot_ready() {
                            Ok(ready) => ready,
                            Err(e) => {
                                query_error = Some(e);
                                true
                            }
                        })
                        .unwrap_or(0);
                    pool.bypasses += usize::from(index != 0);
                }
                let (s_idx, round, handle) = pending.remove(index).expect("selected pending slot");
                let slot = &mut active[s_idx];
                let mut timing = pool.profile.then(fd_cuda::McFinishProfile::default);
                let finished = if let Some(e) = query_error {
                    drop(handle);
                    let _ = slot.ws.abort_in_flight();
                    Err(e)
                } else {
                    // Step-by-step audits compare adjacent snapshots. Otherwise
                    // the prior receipt is only needed if collection fails.
                    let mut fresh = None;
                    let previous = if slot.sc.chunk_schedule.observe_every_step {
                        &mut fresh
                    } else {
                        &mut slot.last_result
                    };
                    slot.ws
                        .finish_chunk_reusing(handle, previous, timing.as_mut())
                };
                pool.record("resident_wait_snapshot", wait_start);
                // Nested in resident_wait_snapshot; never add these to wall time.
                if let (Ok(_), Some(t)) = (&finished, timing) {
                    *pool.stages.entry("resident_stream_sync").or_default() += t.stream_sync;
                    *pool.stages.entry("resident_snapshot_decode").or_default() +=
                        t.snapshot_decode;
                }
                if pending.is_empty() && finished.is_ok() {
                    pool.drained_at = pool.mark();
                }
                let mut next = None;
                match finished {
                    Ok(result) => {
                        slot.chunks_executed += 1;
                        slot.total_htod_ms += result.htod_ms;
                        slot.total_kernel_ms += result.kernel_ms;
                        slot.total_dtoh_ms += result.dtoh_ms;
                        let quota_spent = slot.sc.budget.is_some()
                            && resident_quota_spent(result.chains.iter().map(|s| &s.state));
                        // Launch the next chunk before CPU pose reconstruction
                        // and archive clustering so this stream stays busy.
                        if !quota_spent {
                            let start = pool.mark();
                            next = launch(s_idx, round + 1, slot, pool.trial);
                            pool.record("resident_submit", start);
                            if next.is_some() {
                                pool.before_submission(start);
                            }
                        }
                        let schedule = slot.sc.chunk_schedule;
                        let extract_res = (|| {
                            if schedule.observe_every_step {
                                candidate_audit::observe(
                                    slot.sc.tasks[0],
                                    round,
                                    &result.chains,
                                    slot.last_result.as_ref().map(|last| last.chains.as_slice()),
                                    slot.sc.options.feasibility_tolerance,
                                )?;
                            }
                            let Some(chunk_steps) = schedule.archive_steps_at(round) else {
                                return Ok(());
                            };
                            if let [task] = slot.sc.tasks {
                                if task.prepared.cfg.opt_ins.audit_resident_work {
                                    candidate_audit::write_work(
                                        std::io::stderr().lock(),
                                        task.config.seed,
                                        round,
                                        chunk_steps,
                                        &result.chains,
                                    )
                                    .map_err(|e| format!("resident MC work trace failed: {e}"))?;
                                }
                            }
                            extract_resident_chunk_candidates(
                                slot.sc.tasks,
                                slot.sc.num_chains,
                                slot.sc.pivot,
                                slot.sc.options.feasibility_tolerance,
                                chunk_steps,
                                &result.chains,
                                &mut slot.pools,
                                &mut slot.bests,
                                &mut slot.next_ids,
                                &mut slot.prev_accepts,
                                &mut slot.prev_best_keys,
                            )
                        })();
                        slot.last_result = Some(result);
                        if let Err(e) = extract_res {
                            if let Some((_, _, handle)) = next.take() {
                                // Draining an unobserved launch does not recover its effort.
                                slot.unknown_chunk = true;
                                drop(handle);
                                let _ = slot.ws.abort_in_flight();
                            }
                            slot.exec_err = Some(exec_err(e));
                        }
                    }
                    Err(e) => {
                        slot.unknown_chunk = true;
                        slot.exec_err =
                            Some(exec_err(format!("CUDA resident MC execution failed: {e}")));
                    }
                }
                if next.is_none() && slot.exec_err.is_none() {
                    ready_to_finalize.push_back(s_idx);
                }
                // First permanently vacated slot to last observed completion.
                // This overlaps host waits and is NOT a GPU idle measurement.
                if next.is_none() && staged == active.len() && drain_start.is_none() {
                    drain_start = pool.mark();
                }
                pending.extend(next);
            }
            pool.record("resident_tail", drain_start);
            let finalize_start = pool.mark();

            let total_wave_tasks: usize = active.iter().map(|s| s.sc.tasks.len()).sum();
            let wave_wall_ms = wave_start.elapsed().as_secs_f64() * 1000.0;
            let wave_per_task_ms = wave_wall_ms / (total_wave_tasks.max(1) as f64);
            let mut any_succeeded = false;

            for mut slot in active {
                let c_tasks = slot.sc.tasks.len();
                let inv = 1.0 / (c_tasks as f64);
                let num_chains = slot.sc.num_chains;
                let g_idx = slot.sc.g_idx;
                let offset = slot.sc.task_offset;

                if let Some((exit_code, message)) = slot.exec_err {
                    for t_idx in 0..c_tasks {
                        let readback = slot.last_result.as_ref().map(|prev| {
                            prev.chains
                                .get(t_idx * num_chains..(t_idx + 1) * num_chains)
                                .unwrap_or_default()
                        });
                        let Err(failure) = audit_resident_effort(
                            readback,
                            slot.sc.tasks[t_idx].config,
                            Some(message.clone()),
                            slot.unknown_chunk,
                        ) else {
                            unreachable!("an execution error always fails the audit")
                        };
                        results[g_idx][offset + t_idx] = Some(Err(SearchFailure {
                            exit_code,
                            search_ms: wave_per_task_ms,
                            cuda_kernel_ms: slot.total_kernel_ms * inv,
                            cuda_htod_ms: slot.total_htod_ms * inv,
                            cuda_dtoh_ms: slot.total_dtoh_ms * inv,
                            ..failure
                        }));
                    }
                    continue;
                }

                any_succeeded = true;
                let finalized_tasks = slot
                    .finalized
                    .take()
                    .unwrap_or_else(|| finalize_slot_tasks(&mut slot));
                if pool.enabled && !split {
                    pool.idle.push(IdleWorkspace {
                        bytes: slot.sc.est_ws_bytes,
                        storage: pool.trial.storage(),
                        workspace: slot.ws,
                    });
                }
                let num_chunks = slot.chunks_executed;
                for (t_idx, finalized) in finalized_tasks.into_iter().enumerate() {
                    let FinalizedTask {
                        candidates,
                        candidate_supports,
                        accounting,
                        stop_reason,
                    } = match finalized {
                        Ok(item) => item,
                        Err(failure) => {
                            results[g_idx][offset + t_idx] = Some(Err(SearchFailure {
                                search_ms: wave_per_task_ms,
                                cuda_kernel_ms: slot.total_kernel_ms * inv,
                                cuda_htod_ms: slot.total_htod_ms * inv,
                                cuda_dtoh_ms: slot.total_dtoh_ms * inv,
                                ..failure
                            }));
                            continue;
                        }
                    };
                    let task = slot.sc.tasks[t_idx];
                    let task_charge = if slot.sc.is_first_subchunk && t_idx == 0 {
                        slot.sc.first_charge
                    } else {
                        GridCharge::default()
                    };
                    let cuda = CudaExecutionSummary {
                        device_ordinal: task.prepared.cfg.device_ordinal,
                        device_name: info.name.clone(),
                        driver_version: info.driver_version,
                        compute_capability: (info.compute_major, info.compute_minor),
                        ptx_source: CUDA_PTX_SOURCE.to_owned(),
                        kernel_mapping: pool.trial.mapping(),
                        batches_executed: num_chunks,
                        grid_upload_ms: task_charge.htod_ms,
                        grid_kernel_ms: task_charge.kernel_ms,
                        grid_validate_dtoh_ms: task_charge.dtoh_ms,
                        htod_ms: slot.total_htod_ms * inv,
                        kernel_ms: slot.total_kernel_ms * inv,
                        dtoh_ms: slot.total_dtoh_ms * inv,
                    };
                    results[g_idx][offset + t_idx] = Some(Ok(SearchRun {
                        cooperative: None,
                        search: McSearchResult {
                            candidates,
                            candidate_supports,
                            best_search_pose: slot.bests[t_idx].take(),
                            stop_reason,
                            accounting,
                        },
                        failed_energy_only_evaluations: 0,
                        search_ms: wave_per_task_ms,
                        cuda: Some(cuda),
                        charge: task_charge,
                    }));
                }
            }

            if pool.profile {
                let retained = pool.idle.iter().map(|entry| entry.bytes).sum();
                pool.workspace_profile.peak_idle_bytes =
                    pool.workspace_profile.peak_idle_bytes.max(retained);
            }
            pool.record("resident_finalize", finalize_start);
            if any_succeeded {
                packed_waves += 1;
            }
        }

        let finalized = results
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|item| {
                        item.expect("every task in ResidentGroupInput must produce an outcome")
                    })
                    .collect()
            })
            .collect();
        (finalized, packed_waves)
    }
}

pub(crate) struct ContinuousTaskResult {
    pub(crate) task_index: usize,
    pub(crate) outcome: Result<SearchRun, SearchFailure>,
}

pub(crate) enum ContinuousAdmit {
    Launched,
    DeferredOom,
    Failed(SearchFailure),
}

struct ContinuousSlot {
    ws: GpuMcWorkspace,
    storage: ResidentWorkspaceStorage,
    options: McChunkOptions,
    chunk_schedule: ResidentChunkSchedule,
    budget: Option<u32>,
    num_chains: usize,
    pivot: Vec3,
    est_ws_bytes: u64,
    first_charge: GridCharge,
    device_name: String,
    driver_version: i32,
    compute_capability: (i32, i32),
    pool: Vec<CandidatePose>,
    best: Option<CandidatePose>,
    next_id: u64,
    prev_accepts: Vec<u32>,
    prev_best_keys: Vec<Option<(u32, u32)>>,
    total_htod_ms: f64,
    total_kernel_ms: f64,
    total_dtoh_ms: f64,
    chunks_executed: usize,
    last_result: Option<fd_cuda::McChunkResult>,
    exec_err: Option<(u8, String)>,
    unknown_chunk: bool,
    admit_final_current: bool,
    audit_resident_work: bool,
    pending: Option<(usize, PendingMcChunk<'static>)>,
    started_at: Instant,
}

/// Owner-thread continuous resident MC executor. Keeps compatible GPU slots
/// busy across task boundaries without waiting for whole waves to drain.
pub(crate) struct ContinuousResident {
    // Opportunistic owner-local scratch, discarded on admission failure.
    // Never a DMA source. Retain at most
    // 1024 pose headers and 32 f32 angles each, independent of slot count.
    starts_scratch: Vec<LocalOptPoseF32>,
    slots: std::collections::BTreeMap<usize, ContinuousSlot>,
    pending_order: std::collections::VecDeque<usize>,
    // Defer destroying finished workspaces when `--reuse-workspaces` is off so
    // `cuMemFree_v2` / `cuMemFreeHost` does not stall active GPU streams on
    // every completed task. Bounded strictly by `max_slots` and byte budget.
    pending_drop: Vec<(u64, GpuMcWorkspace)>,
    max_slots: usize,
    drain_start: Option<Instant>,
}

// Query the original FIFO exactly once. Settlement can requeue a slot, so
// collect completions first and retain the unfinished slots in place.
fn poll_pending_slots(
    pending: &mut std::collections::VecDeque<usize>,
    mut query: impl FnMut(usize) -> Option<Result<bool, fd_cuda::CudaError>>,
) -> Vec<(usize, Option<fd_cuda::CudaError>)> {
    let mut ready = Vec::new();
    pending.retain(|&id| {
        match query(id) {
            Some(Ok(true)) => ready.push((id, None)),
            Some(Err(e)) => ready.push((id, Some(e))),
            Some(Ok(false)) => return true,
            None => {}
        }
        false
    });
    ready
}

fn flush_retired<W>(pending: &mut Vec<(u64, W)>, pool: &mut ResidentPool) {
    if pending.is_empty() {
        return;
    }
    if pool.profile {
        let p = &mut pool.workspace_profile;
        p.retired_flushes += 1;
        p.peak_retired_count = p.peak_retired_count.max(pending.len());
        let bytes = pending
            .iter()
            .fold(0u64, |sum, (b, _)| sum.saturating_add(*b));
        p.peak_retired_bytes = p.peak_retired_bytes.max(bytes);
    }
    let start = pool.mark();
    pending.clear();
    pool.record("resident_ws_drop", start);
}

// Inspect the final pool, not the pre-insertion byte subtotal used to choose
// evictions. A returned workspace can put the retired queue over budget.
fn retired_over_budget<W>(
    active: u64,
    idle: &[IdleWorkspace<W>],
    pending: &[(u64, W)],
    budget: u64,
) -> bool {
    if pending.is_empty() {
        return false;
    }
    let retired = pending
        .iter()
        .fold(0u64, |n, (bytes, _)| n.saturating_add(*bytes));
    retired > budget / 4
        || idle.iter().fold(active.saturating_add(retired), |n, e| {
            n.saturating_add(e.bytes)
        }) > budget
}

fn retire_workspace<W>(
    pending: &mut Vec<(u64, W)>,
    pool: &mut ResidentPool,
    max_slots: usize,
    bytes: u64,
    workspace: W,
) {
    pending.push((bytes, workspace));
    if pending.len() >= max_slots {
        flush_retired(pending, pool);
    }
}

impl ContinuousResident {
    pub(crate) fn new(max_slots: usize) -> Self {
        Self {
            starts_scratch: Vec::new(),
            slots: std::collections::BTreeMap::new(),
            pending_order: std::collections::VecDeque::new(),
            pending_drop: Vec::new(),
            max_slots: max_slots.max(1),
            drain_start: None,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub(crate) fn active_len(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn has_pending(&self) -> bool {
        !self.pending_order.is_empty()
    }

    pub(crate) fn active_ws_bytes(&self) -> u64 {
        self.slots
            .values()
            .fold(0u64, |acc, s| acc.saturating_add(s.est_ws_bytes))
    }

    pub(crate) fn flush_pending_drop(&mut self, pool: &mut ResidentPool) {
        flush_retired(&mut self.pending_drop, pool);
    }

    fn retire(&mut self, pool: &mut ResidentPool, bytes: u64, workspace: GpuMcWorkspace) {
        retire_workspace(
            &mut self.pending_drop,
            pool,
            self.max_slots,
            bytes,
            workspace,
        );
    }

    fn allocate_fresh<W>(
        &mut self,
        pool: &mut ResidentPool,
        bucket: Option<[usize; 4]>,
        exact_bytes: u64,
        requested_bytes: u64,
        mut allocate: impl FnMut(Option<[usize; 4]>) -> Result<W, fd_cuda::CudaError>,
    ) -> Result<(W, u64), fd_cuda::CudaError> {
        let mut attempt = |pool: &mut ResidentPool, cap| {
            let start = pool.mark();
            let fresh = allocate(cap);
            if pool.profile {
                pool.workspace_profile.fresh_attempts += 1;
                pool.workspace_profile.fresh_failures += usize::from(fresh.is_err());
                pool.record("resident_fresh", start);
            }
            fresh
        };
        let first = attempt(pool, bucket);
        // Only retry the constructor, before any chain starts or RNG draws.
        // Never touch active buffers or retry an unchanged allocation in place.
        let can_reclaim = !pool.idle.is_empty()
            || !self.pending_drop.is_empty()
            || (bucket.is_some() && requested_bytes > exact_bytes);
        if can_reclaim && first.as_ref().is_err_and(device_allocation_oom) {
            self.flush_pending_drop(pool);
            pool.clear_idle("resident_drop_oom");
            pool.workspace_oom_exact_retries += 1;
            return attempt(pool, None).map(|ws| (ws, exact_bytes));
        }
        first.map(|ws| (ws, requested_bytes))
    }

    fn trim_idle_for(
        &mut self,
        pool: &mut ResidentPool,
        need_bytes: u64,
        total_ws_budget_bytes: u64,
    ) {
        let drop_bytes: u64 = self.pending_drop.iter().map(|(b, _)| *b).sum();
        let mut idle_bytes: u64 = pool.idle.iter().map(|entry| entry.bytes).sum();
        let active = self.active_ws_bytes();
        // Free already-retired workspaces before evicting reusable idle ones,
        // and only when total memory exceeds budget or retired exceeds 1/4 budget.
        if !self.pending_drop.is_empty()
            && (active
                .saturating_add(idle_bytes)
                .saturating_add(drop_bytes)
                .saturating_add(need_bytes)
                > total_ws_budget_bytes
                || drop_bytes > total_ws_budget_bytes / 4)
        {
            self.flush_pending_drop(pool);
        }
        while !pool.idle.is_empty()
            && active.saturating_add(idle_bytes).saturating_add(need_bytes) > total_ws_budget_bytes
        {
            if let Some((pos, _)) = pool
                .idle
                .iter()
                .enumerate()
                .max_by_key(|(_, entry)| entry.bytes)
            {
                let evicted = pool.idle.swap_remove(pos);
                self.retire(pool, evicted.bytes, evicted.workspace);
                idle_bytes = idle_bytes.saturating_sub(evicted.bytes);
                if pool.profile {
                    pool.workspace_profile.idle_discards += 1;
                }
            } else {
                break;
            }
        }
        let drop_bytes: u64 = self.pending_drop.iter().map(|(b, _)| *b).sum();
        if !self.pending_drop.is_empty()
            && (self.slots.is_empty()
                || active
                    .saturating_add(idle_bytes)
                    .saturating_add(drop_bytes)
                    .saturating_add(need_bytes)
                    > total_ws_budget_bytes
                || drop_bytes > total_ws_budget_bytes / 4)
        {
            self.flush_pending_drop(pool);
        }
    }

    fn return_idle(
        &mut self,
        pool: &mut ResidentPool,
        bytes: u64,
        storage: ResidentWorkspaceStorage,
        ws: GpuMcWorkspace,
        total_ws_budget_bytes: u64,
    ) {
        if !pool.enabled {
            self.retire(pool, bytes, ws);
            if self.slots.is_empty()
                || retired_over_budget(
                    self.active_ws_bytes(),
                    &pool.idle,
                    &self.pending_drop,
                    total_ws_budget_bytes,
                )
            {
                self.flush_pending_drop(pool);
            }
            return;
        }
        let active = self.active_ws_bytes();
        let mut idle_bytes: u64 = pool.idle.iter().map(|entry| entry.bytes).sum();
        while !pool.idle.is_empty()
            && active.saturating_add(idle_bytes).saturating_add(bytes) > total_ws_budget_bytes
        {
            if let Some((pos, _)) = pool
                .idle
                .iter()
                .enumerate()
                .max_by_key(|(_, entry)| entry.bytes)
            {
                let evicted = pool.idle.swap_remove(pos);
                // Amortize frees without retaining an unbounded number of streams.
                self.retire(pool, evicted.bytes, evicted.workspace);
                idle_bytes = idle_bytes.saturating_sub(evicted.bytes);
                if pool.profile {
                    pool.workspace_profile.idle_discards += 1;
                }
            } else {
                break;
            }
        }
        // Under slot-count pressure (budget still roomy), keep the largest,
        // most universally reusable bucket workspaces and retire the smallest.
        if !pool.idle.is_empty() && self.slots.len() + pool.idle.len() >= self.max_slots {
            if let Some((pos, smallest)) = pool
                .idle
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.bytes)
                .map(|(pos, entry)| (pos, entry.bytes))
            {
                if bytes >= smallest {
                    let evicted = pool.idle.swap_remove(pos);
                    self.retire(pool, evicted.bytes, evicted.workspace);
                    idle_bytes = idle_bytes.saturating_sub(evicted.bytes);
                    if pool.profile {
                        pool.workspace_profile.idle_discards += 1;
                    }
                }
            }
        }
        if self.slots.len() + pool.idle.len() < self.max_slots
            && active.saturating_add(idle_bytes).saturating_add(bytes) <= total_ws_budget_bytes
        {
            pool.idle.push(IdleWorkspace {
                bytes,
                storage,
                workspace: ws,
            });
            if pool.profile {
                let retained = pool.idle.iter().map(|entry| entry.bytes).sum();
                pool.workspace_profile.peak_idle_bytes =
                    pool.workspace_profile.peak_idle_bytes.max(retained);
            }
        } else {
            self.retire(pool, bytes, ws);
            if pool.profile {
                pool.workspace_profile.idle_discards += 1;
            }
        }
        if self.slots.is_empty()
            || retired_over_budget(
                active,
                &pool.idle,
                &self.pending_drop,
                total_ws_budget_bytes,
            )
        {
            self.flush_pending_drop(pool);
        }
    }

    fn launch_round(
        slot: &mut ContinuousSlot,
        round: usize,
        gpu_grid: &GpuReceptorGrid,
        trial: ResidentTrial,
    ) -> Option<(usize, PendingMcChunk<'static>)> {
        let chunk_steps = slot.chunk_schedule.steps_at(round)?;
        if slot.exec_err.is_some()
            || (slot.budget.is_some()
                && slot.last_result.as_ref().is_some_and(|result| {
                    resident_quota_spent(result.chains.iter().map(|s| &s.state))
                }))
        {
            return None;
        }
        let mut chunk_opts = slot.options;
        chunk_opts.chunk_steps = match u32::try_from(chunk_steps) {
            Ok(v) => v,
            Err(e) => {
                slot.exec_err = Some(exec_err(e));
                return None;
            }
        };
        let launched = match trial {
            ResidentTrial::Ordered | ResidentTrial::StagedOpt00 => {
                let include_current = slot.chunk_schedule.needs_current(
                    round,
                    slot.audit_resident_work,
                    slot.admit_final_current,
                    slot.budget.is_some(),
                );
                slot.ws.launch_leased_staged_ordered_chunk_mode(
                    gpu_grid,
                    chunk_opts,
                    include_current,
                )
            }
            ResidentTrial::Standard => slot.ws.launch_leased_chunk(gpu_grid, chunk_opts),
            ResidentTrial::Opt01 { history, policy } => {
                chunk_opts.local_opt_params.lbfgs_history = history;
                slot.ws
                    .launch_leased_opt01_trial(gpu_grid, chunk_opts, policy)
            }
        };
        match launched {
            Ok(handle) => Some((round, handle)),
            Err(e) => {
                slot.unknown_chunk = true;
                slot.exec_err = Some(exec_err(format!("CUDA resident MC launch failed: {e}")));
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_task(
        &mut self,
        task_index: usize,
        prepared: &PreparedDock,
        gpu_grid: &GpuReceptorGrid,
        first_charge: GridCharge,
        group_budget_bytes: u64,
        total_ws_budget_bytes: u64,
        pool: &mut ResidentPool,
    ) -> ContinuousAdmit {
        let slot_t0 = Instant::now();
        self.drain_start = None;
        if prepared.cfg.opt_ins.resident_workspace_trial.storage() != pool.trial.storage() {
            return ContinuousAdmit::Failed(
                exec_err("resident workspace storage differs from admission estimate").into(),
            );
        }
        if pool.trial.is_staged_opt00() && prepared.cfg.scoring != ScoringKind::Vina {
            return ContinuousAdmit::Failed(
                exec_err("staged OPT00 workspace requires Vina scoring").into(),
            );
        }
        let info = match gpu_grid.device_info() {
            Some(info) if info.ordinal == prepared.cfg.device_ordinal => info,
            Some(_) => {
                return ContinuousAdmit::Failed(
                    exec_err("CUDA grid device does not match the task device").into(),
                );
            }
            None => {
                return ContinuousAdmit::Failed(
                    exec_err(fd_cuda::CudaError::DriverLibraryUnavailable).into(),
                );
            }
        };

        let config = &prepared.search_cfg;
        let num_chains = config.num_chains;
        let weights = prepared.cfg.scoring.cuda().default_weights();
        let plan_start = pool.mark();
        let plan = (|| {
            let desc = build_cuda_ligand_desc(
                &prepared.ligand,
                &prepared.system,
                prepared.cfg.scoring.profile(),
            )?;
            let total_moving: usize = desc.joints.iter().map(|j| j.moving_atoms.len()).sum();
            let cap_budget = group_budget_bytes.min(total_ws_budget_bytes);
            let _ = max_tasks_for_device_budget(1, num_chains, cap_budget, |chains| {
                pool.trial.estimate_workspace_device_bytes(
                    chains,
                    desc.atoms.len(),
                    desc.joints.len(),
                    total_moving,
                    desc.intra_pairs.len(),
                )
            })?;
            let est_ws_bytes = pool
                .trial
                .estimate_workspace_device_bytes(
                    num_chains,
                    desc.atoms.len(),
                    desc.joints.len(),
                    total_moving,
                    desc.intra_pairs.len(),
                )
                .ok_or_else(|| exec_err("CUDA resident MC workspace byte estimate overflow"))?;
            let budget =
                resident_group_budget(num_chains, std::iter::once(config.max_total_evaluations))?;
            let options = build_resident_chunk_options(config)?;
            Ok::<_, (u8, String)>((desc, est_ws_bytes, budget, options))
        })();
        pool.record("resident_plan", plan_start);
        let (desc, mut est_ws_bytes, budget, options) = match plan {
            Ok(p) => p,
            Err((exit_code, message)) => {
                return ContinuousAdmit::Failed(SearchFailure {
                    search_ms: slot_t0.elapsed().as_secs_f64() * 1000.0,
                    ..(exit_code, message).into()
                });
            }
        };

        let actual_cap = [
            desc.atoms.len(),
            desc.joints.len(),
            desc.joints.iter().map(|j| j.moving_atoms.len()).sum(),
            desc.intra_pairs.len(),
        ];
        let active_bytes = self.active_ws_bytes();
        let slack = total_ws_budget_bytes
            .saturating_sub(active_bytes)
            .saturating_sub(est_ws_bytes);
        let setup_start = pool.mark();
        let ws_start = Instant::now();
        let cached = select_idle_workspace(
            &pool.idle,
            pool.trial,
            est_ws_bytes,
            group_budget_bytes,
            slack,
            GpuMcWorkspace::has_ordered_pair_stage,
            |ws| ws.fits_ligand_any_grid(gpu_grid, &desc, weights, num_chains),
        )
        .map(|idx| pool.idle.swap_remove(idx));

        let workspace = if let Some(entry) = cached {
            est_ws_bytes = entry.bytes;
            let result = entry
                .workspace
                .rebind_ligand_and_grid(gpu_grid, &desc, weights, num_chains)
                .inspect(|_| pool.hits += 1);
            if pool.profile {
                pool.workspace_profile.rebind_attempts += 1;
                pool.workspace_profile.rebind_failures += usize::from(result.is_err());
                pool.record("resident_rebind", Some(ws_start));
            }
            result
        } else {
            let exact_bytes = est_ws_bytes;
            let (alloc_cap, requested_bytes) = plan_fresh_bucket(
                pool.trial,
                pool.enabled,
                num_chains,
                actual_cap,
                exact_bytes,
                group_budget_bytes,
                total_ws_budget_bytes,
                active_bytes,
            );
            est_ws_bytes = requested_bytes;
            self.trim_idle_for(pool, est_ws_bytes, total_ws_budget_bytes);
            let trial = pool.trial;
            let fresh = self
                .allocate_fresh(pool, alloc_cap, exact_bytes, est_ws_bytes, |cap| {
                    trial.new_workspace_with_capacity(gpu_grid, &desc, weights, num_chains, cap)
                })
                .map(|(ws, bytes)| {
                    est_ws_bytes = bytes;
                    ws
                });
            if fresh
                .as_ref()
                .is_err_and(|e| defer_workspace_oom(e, self.slots.len()))
            {
                pool.workspace_oom_splits += 1;
                pool.record("resident_workspace", pool.profile.then_some(ws_start));
                pool.record("resident_setup", setup_start);
                return ContinuousAdmit::DeferredOom;
            }
            fresh
        };
        pool.record("resident_workspace", pool.profile.then_some(ws_start));

        let init_res = (|| {
            let starts = pool.mark();
            let mut ws = workspace
                .map_err(|e| exec_err(format!("CUDA resident MC workspace failed: {e}")))?;
            let reuse_starts = pool.enabled
                && config.initial_poses.is_none()
                && num_chains <= 1024
                && desc.joints.len() <= 32;
            let poses = if reuse_starts {
                resident_chain_starts_reusing(
                    config,
                    &prepared.system,
                    std::mem::take(&mut self.starts_scratch),
                )?
            } else {
                resident_chain_starts(config, &prepared.system)?
            };
            let mut specs = Vec::with_capacity(num_chains);
            for chain_id in 0..num_chains {
                let eval_budget = budget.map(|total| {
                    let base = total / (num_chains as u32);
                    let rem = total % (num_chains as u32);
                    base + u32::from((chain_id as u32) < rem)
                });
                specs.push(ChainInitSpec {
                    seed: config.seed,
                    ligand_identity_hash: config.ligand_identity_hash,
                    logical_chain_id: chain_id,
                    eval_budget,
                });
            }
            pool.record("resident_starts", starts);
            let init = pool.mark();
            let ms = ws
                .init_chains_with_specs_async(&poses, &specs)
                .map_err(|e| exec_err(format!("CUDA resident MC initialization failed: {e}")))?;
            pool.record("resident_init", init);
            if reuse_starts
                && poses.capacity() <= 1024
                && poses.iter().all(|p| p.torsions.capacity() <= 32)
            {
                self.starts_scratch = poses;
            }
            Ok::<_, (u8, String)>((ws, ms))
        })();
        pool.record("resident_setup", setup_start);

        let (ws, init_ms) = match init_res {
            Ok(pair) => pair,
            Err((exit_code, message)) => {
                return ContinuousAdmit::Failed(SearchFailure {
                    search_ms: slot_t0.elapsed().as_secs_f64() * 1000.0,
                    ..(exit_code, message).into()
                });
            }
        };

        let mut chunk_schedule =
            ResidentChunkSchedule::new(config.num_modes, num_chains, config.proposals_per_chain);
        chunk_schedule.observe_every_step = prepared.cfg.opt_ins.audit_every_step;
        let pivot = prepared.system.kinematics.pivot_ref();

        let mut slot = ContinuousSlot {
            ws,
            storage: pool.trial.storage(),
            options,
            chunk_schedule,
            budget,
            num_chains,
            pivot,
            est_ws_bytes,
            first_charge,
            device_name: info.name.clone(),
            driver_version: info.driver_version,
            compute_capability: (info.compute_major, info.compute_minor),
            pool: Vec::new(),
            best: None,
            next_id: 1,
            prev_accepts: vec![0u32; num_chains],
            prev_best_keys: vec![None; num_chains],
            total_htod_ms: init_ms,
            total_kernel_ms: 0.0,
            total_dtoh_ms: 0.0,
            chunks_executed: 0,
            last_result: None,
            exec_err: None,
            unknown_chunk: false,
            admit_final_current: prepared.cfg.opt_ins.admit_final_current,
            audit_resident_work: prepared.cfg.opt_ins.audit_resident_work,
            pending: None,
            started_at: slot_t0,
        };

        let submit_start = pool.mark();
        let launched = Self::launch_round(&mut slot, 0, gpu_grid, pool.trial);
        pool.record("resident_submit", submit_start);
        match launched {
            Some(pending) => {
                pool.before_submission(submit_start);
                slot.pending = Some(pending);
                self.pending_order.push_back(task_index);
                pool.peak_pending = pool.peak_pending.max(self.pending_order.len());
                self.slots.insert(task_index, slot);
                pool.peak_workspace_bytes = pool.peak_workspace_bytes.max(self.active_ws_bytes());
                ContinuousAdmit::Launched
            }
            None => {
                let (exit_code, message) = slot
                    .exec_err
                    .unwrap_or_else(|| exec_err("CUDA resident MC failed to launch round 0"));
                ContinuousAdmit::Failed(SearchFailure {
                    resident_proposals: (!slot.unknown_chunk).then_some(0),
                    evaluations_complete: !slot.unknown_chunk,
                    search_ms: slot_t0.elapsed().as_secs_f64() * 1000.0,
                    cuda_htod_ms: slot.total_htod_ms,
                    ..(exit_code, message).into()
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_finished_chunk(
        &mut self,
        task_index: usize,
        query_error: Option<fd_cuda::CudaError>,
        prepared: &PreparedDock,
        gpu_grid: &GpuReceptorGrid,
        total_ws_budget_bytes: u64,
        no_more_refill: bool,
        pool: &mut ResidentPool,
    ) -> Option<ContinuousTaskResult> {
        let slot = self.slots.get_mut(&task_index)?;
        let (round, handle) = slot.pending.take()?;
        let wait_start = pool.mark();
        let mut timing = pool.profile.then(fd_cuda::McFinishProfile::default);
        let finished = if let Some(e) = query_error {
            drop(handle);
            let _ = slot.ws.abort_in_flight();
            Err(e)
        } else {
            let mut fresh = None;
            let previous = if slot.chunk_schedule.observe_every_step {
                &mut fresh
            } else {
                &mut slot.last_result
            };
            slot.ws
                .finish_chunk_reusing(handle, previous, timing.as_mut())
        };
        pool.record("resident_wait_snapshot", wait_start);
        if let (Ok(_), Some(t)) = (&finished, timing) {
            *pool.stages.entry("resident_stream_sync").or_default() += t.stream_sync;
            *pool.stages.entry("resident_snapshot_decode").or_default() += t.snapshot_decode;
        }
        if self.pending_order.is_empty() && finished.is_ok() {
            pool.drained_at = pool.mark();
        }
        let mut next = None;
        match finished {
            Ok(result) => {
                slot.chunks_executed += 1;
                slot.total_htod_ms += result.htod_ms;
                slot.total_kernel_ms += result.kernel_ms;
                slot.total_dtoh_ms += result.dtoh_ms;
                let quota_spent = slot.budget.is_some()
                    && resident_quota_spent(result.chains.iter().map(|s| &s.state));
                if !quota_spent {
                    let start = pool.mark();
                    next = Self::launch_round(slot, round + 1, gpu_grid, pool.trial);
                    pool.record("resident_submit", start);
                    if next.is_some() {
                        pool.before_submission(start);
                    }
                }
                let task = ResidentTask {
                    prepared,
                    config: &prepared.search_cfg,
                };
                let schedule = slot.chunk_schedule;
                let extract_res = (|| {
                    if schedule.observe_every_step {
                        require_current_snapshot(&result)?;
                        candidate_audit::observe(
                            task,
                            round,
                            &result.chains,
                            slot.last_result.as_ref().map(|last| last.chains.as_slice()),
                            slot.options.feasibility_tolerance,
                        )?;
                    }
                    let Some(chunk_steps) = schedule.archive_steps_at(round) else {
                        return Ok(());
                    };
                    // Check the decoded payload at the point of use, independently
                    // of the earlier launch-time transfer optimization.
                    if chunk_steps <= 1 || prepared.cfg.opt_ins.audit_resident_work {
                        require_current_snapshot(&result)?;
                    }
                    if prepared.cfg.opt_ins.audit_resident_work {
                        candidate_audit::write_work(
                            std::io::stderr().lock(),
                            prepared.search_cfg.seed,
                            round,
                            chunk_steps,
                            &result.chains,
                        )
                        .map_err(|e| format!("resident MC work trace failed: {e}"))?;
                    }
                    extract_resident_chunk_candidates(
                        &[task],
                        slot.num_chains,
                        slot.pivot,
                        slot.options.feasibility_tolerance,
                        chunk_steps,
                        &result.chains,
                        std::slice::from_mut(&mut slot.pool),
                        std::slice::from_mut(&mut slot.best),
                        std::slice::from_mut(&mut slot.next_id),
                        std::slice::from_mut(&mut slot.prev_accepts),
                        std::slice::from_mut(&mut slot.prev_best_keys),
                    )
                })();
                slot.last_result = Some(result);
                if let Err(e) = extract_res {
                    if let Some((_, handle)) = next.take() {
                        slot.unknown_chunk = true;
                        drop(handle);
                        let _ = slot.ws.abort_in_flight();
                    }
                    slot.exec_err = Some(exec_err(e));
                }
            }
            Err(e) => {
                slot.unknown_chunk = true;
                slot.exec_err = Some(exec_err(format!("CUDA resident MC execution failed: {e}")));
            }
        }
        if let Some(pending) = next {
            slot.pending = Some(pending);
            self.pending_order.push_back(task_index);
            pool.peak_pending = pool.peak_pending.max(self.pending_order.len());
            return None;
        }
        if no_more_refill && self.drain_start.is_none() {
            self.drain_start = pool.mark();
        }
        let mut slot = self.slots.remove(&task_index)?;
        if self.slots.is_empty() {
            pool.record("resident_tail", self.drain_start.take());
        }
        let search_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
        let outcome = if let Some((exit_code, message)) = slot.exec_err {
            let t0 = pool.mark();
            drop(slot.ws);
            pool.record("resident_ws_drop", t0);
            let finalize_start = pool.mark();
            let readback = slot.last_result.as_ref().map(|r| r.chains.as_slice());
            let Err(failure) = audit_resident_effort(
                readback,
                &prepared.search_cfg,
                Some(message),
                slot.unknown_chunk,
            ) else {
                unreachable!("an execution error always fails the audit")
            };
            pool.record("resident_finalize", finalize_start);
            Err(SearchFailure {
                exit_code,
                search_ms,
                cuda_kernel_ms: slot.total_kernel_ms,
                cuda_htod_ms: slot.total_htod_ms,
                cuda_dtoh_ms: slot.total_dtoh_ms,
                ..failure
            })
        } else {
            self.return_idle(
                pool,
                slot.est_ws_bytes,
                slot.storage,
                slot.ws,
                total_ws_budget_bytes,
            );
            let finalize_start = pool.mark();
            let final_result = slot
                .last_result
                .expect("at least one resident MC chunk executed");
            let slice = final_result.chains.as_slice();
            let task = ResidentTask {
                prepared,
                config: &prepared.search_cfg,
            };
            let tcfg = task.config;
            let audit = audit_resident_effort(Some(slice), tcfg, None, false);
            let clustered = prepared.measure_resident_candidates(|| {
                if let Err(rejected) = &audit {
                    return Err(rejected.message.clone());
                }
                if prepared.cfg.opt_ins.admit_final_current {
                    require_current_snapshot(&final_result)?;
                }
                let first_id = slot.next_id;
                let additional = prepared.cfg.opt_ins.admit_final_current.then(|| {
                    admit_final_currents(
                        task,
                        slice,
                        slot.pivot,
                        slot.options.feasibility_tolerance,
                        first_id,
                        &mut slot.pool,
                    )
                });
                let (kept, supports) = fd_optim::rmsd::into_cluster_top_k_with_support(
                    std::mem::take(&mut slot.pool),
                    &tcfg.final_clustering(),
                    fd_optim::rmsd::DEFAULT_RMSD_CUTOFF_ANGSTROM,
                )
                .map_err(|e| SearchError::from(e).to_string())?;
                if prepared.cfg.opt_ins.audit_resident_candidates {
                    candidate_audit::finish(tcfg, &kept)?;
                }
                if let Some(added) = additional {
                    candidate_audit::final_bank(first_id, added, &kept)?;
                }
                Ok::<_, String>((kept, supports))
            });
            let res = match audit.map(|accounting| (accounting, clustered)) {
                Err(failure) => Err(SearchFailure {
                    search_ms,
                    cuda_kernel_ms: slot.total_kernel_ms,
                    cuda_htod_ms: slot.total_htod_ms,
                    cuda_dtoh_ms: slot.total_dtoh_ms,
                    ..failure
                }),
                Ok((accounting, Ok((candidates, candidate_supports)))) => {
                    let stop_reason = resident_stop_reason(
                        slice.iter().map(|c| &c.state),
                        slot.budget.is_some(),
                        accounting.chains_initialized,
                        !candidates.is_empty(),
                    );
                    Ok(SearchRun {
                        cooperative: None,
                        search: McSearchResult {
                            candidates,
                            candidate_supports,
                            best_search_pose: slot.best.take(),
                            stop_reason,
                            accounting,
                        },
                        failed_energy_only_evaluations: 0,
                        search_ms,
                        cuda: Some(CudaExecutionSummary {
                            device_ordinal: prepared.cfg.device_ordinal,
                            device_name: slot.device_name,
                            driver_version: slot.driver_version,
                            compute_capability: slot.compute_capability,
                            ptx_source: CUDA_PTX_SOURCE.to_owned(),
                            kernel_mapping: pool.trial.mapping(),
                            batches_executed: slot.chunks_executed,
                            grid_upload_ms: slot.first_charge.htod_ms,
                            grid_kernel_ms: slot.first_charge.kernel_ms,
                            grid_validate_dtoh_ms: slot.first_charge.dtoh_ms,
                            htod_ms: slot.total_htod_ms,
                            kernel_ms: slot.total_kernel_ms,
                            dtoh_ms: slot.total_dtoh_ms,
                        }),
                        charge: slot.first_charge,
                    })
                }
                Ok((accounting, Err(e))) => Err(SearchFailure {
                    resident_proposals: Some(accounting.proposals_attempted),
                    total_evaluations: accounting.total_joint_evaluations,
                    search_ms,
                    cuda_kernel_ms: slot.total_kernel_ms,
                    cuda_htod_ms: slot.total_htod_ms,
                    cuda_dtoh_ms: slot.total_dtoh_ms,
                    ..exec_err(e).into()
                }),
            };
            pool.record("resident_finalize", finalize_start);
            res
        };
        Some(ContinuousTaskResult {
            task_index,
            outcome,
        })
    }

    pub(crate) fn poll_ready<'a>(
        &mut self,
        prepared_of: impl Fn(usize) -> &'a PreparedDock,
        grid_of: impl Fn(usize) -> &'a GpuReceptorGrid,
        total_ws_budget_bytes: u64,
        no_more_refill: bool,
        pool: &mut ResidentPool,
    ) -> Vec<ContinuousTaskResult> {
        let ready = poll_pending_slots(&mut self.pending_order, |id| {
            self.slots
                .get(&id)
                .and_then(|s| s.pending.as_ref())
                .map(|(_, h)| h.snapshot_ready())
        });
        let mut completed = Vec::new();
        for (task_index, query_error) in ready {
            if let Some(done) = self.settle_finished_chunk(
                task_index,
                query_error,
                prepared_of(task_index),
                grid_of(task_index),
                total_ws_budget_bytes,
                no_more_refill,
                pool,
            ) {
                completed.push(done);
            }
        }
        completed
    }

    pub(crate) fn wait_one<'a>(
        &mut self,
        prepared_of: impl Fn(usize) -> &'a PreparedDock,
        grid_of: impl Fn(usize) -> &'a GpuReceptorGrid,
        total_ws_budget_bytes: u64,
        no_more_refill: bool,
        pool: &mut ResidentPool,
    ) -> Option<ContinuousTaskResult> {
        if self.pending_order.is_empty() {
            return None;
        }
        let mut query_error = None;
        let mut index = 0usize;
        if pool.dynamic && self.pending_order.len() > 1 {
            index = self
                .pending_order
                .iter()
                .position(|task_idx| {
                    let Some((_, handle)) =
                        self.slots.get(task_idx).and_then(|s| s.pending.as_ref())
                    else {
                        return false;
                    };
                    match handle.snapshot_ready() {
                        Ok(ready) => ready,
                        Err(e) => {
                            query_error = Some(e);
                            true
                        }
                    }
                })
                .unwrap_or(0);
            pool.bypasses += usize::from(index != 0);
        }
        let task_index = self.pending_order.remove(index)?;
        self.settle_finished_chunk(
            task_index,
            query_error,
            prepared_of(task_index),
            grid_of(task_index),
            total_ws_budget_bytes,
            no_more_refill,
            pool,
        )
    }

    pub(crate) fn drain_all(&mut self) {
        self.pending_order.clear();
        self.slots.clear();
        self.pending_drop.clear();
    }
}

impl PreparedDock {
    /// CPU-only output path; a writer never receives CUDA handles.
    ///
    /// Performs optional R2 conditional tethered PB clash polish, optional R4
    /// `empirical_pool.json` export, wide-pool empirical reranking (and optional
    /// post-search empirical BFGS refinement when `mode.refines_poses()`),
    /// canonical 2.0 A diversity re-clustering, truncation to `self.cfg.num_modes`,
    /// rank renumbering, and `rmsd_from_best` recomputation.
    #[allow(clippy::too_many_arguments)]
    fn rerank_and_refine_empirical(
        &self,
        mode: PoseRankingMode,
        out_dir: &Path,
        candidate_supports: &[usize],
        candidate_poses: &mut Vec<Pose>,
        pose_records: &mut Vec<PoseOutputRecord>,
        pose_refinements: &mut Vec<PoseRefinementRecord>,
        torsion_acc: TorsionAccounting,
        rotor_weight: f64,
        empirical_evaluations: &mut usize,
    ) -> Result<Vec<f64>, (u8, String)> {
        use fd_chem::descriptors::build_static_chem_topology;
        use fd_scoring::empirical::terms::eval_pb_wall;
        use fd_scoring::empirical::{
            EmpiricalEvalScratch, EmpiricalPoseEvalScratch, EmpiricalScoringProfile,
            HydrogenGeometryMode, PreparedEmpiricalEvaluator, PreparedEmpiricalPoseEvaluator,
            PreparedPbClashPolishEvaluator,
        };
        use fd_scoring::{GridEvalScratch, PreparedDirectEvaluator};
        use std::fmt::Write as _;

        const PB_POLISH_TRIGGER_RHO: f64 = 0.77;
        const PB_POLISH_WALL_GAMMA: f64 = 0.78;
        const PB_POLISH_ACCEPT_RHO: f64 = 0.76;
        const PB_POLISH_TETHER_K: f64 = 2.0;
        const PB_POLISH_MAX_EVALS: usize = 28;
        const PB_POLISH_MAX_RMSD_SHIFT: f64 = 0.6;

        let Some(profile) = mode.empirical_profile().map_err(exec_err)? else {
            return Ok(Vec::new());
        };
        // Count calls in the caller's spend so errors retain work already spent.
        let h_mode = HydrogenGeometryMode::Explicit;
        let owned;
        let rec_cache = if let Some(cached) = &self.empirical_receptor {
            &cached.chemistry
        } else {
            owned = empirical_receptor(&self.receptor)?;
            &owned
        };
        let lig_topo = build_static_chem_topology(&self.ligand, h_mode)
            .map_err(|e| exec_err(format!("empirical ligand descriptors: {e}")))?;

        let n_pool = pose_records.len();
        let has_refs = pose_refinements.len() == n_pool;
        let has_poses = candidate_poses.len() == n_pool;
        if (!pose_refinements.is_empty() && !has_refs)
            || (!candidate_poses.is_empty() && !has_poses)
        {
            return Err(exec_err("empirical candidate provenance length mismatch"));
        }
        let dump = self.cfg.opt_ins.dump_empirical_pool;
        let original = dump.then(|| {
            pose_records
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    let search = if has_refs {
                        pose_refinements[i].search_score
                    } else {
                        r.score.search_objective
                    };
                    (r.rank, r.score.reported_score, search)
                })
                .collect::<Vec<_>>()
        });
        let mut components = dump.then(|| Vec::with_capacity(n_pool));
        let mut pool_json = None;
        let mut ms3_head = [None; 3];
        let component_fields =
            |raw: &fd_scoring::empirical::EmpiricalTermBreakdown| -> Result<String, (u8, String)> {
                let mut terms = String::new();
                let features = fd_scoring::empirical::EMPIRICAL_FEATURE_NAMES
                    .into_iter()
                    .zip(raw.feature_vector())
                    .chain([
                        ("pb_wall", raw.pb_wall),
                        ("metal_coord", raw.metal_coord),
                        ("hbond_geom_resid", raw.hbond_geom_resid),
                        ("torsion_strain_hinge", raw.torsion_strain_hinge),
                    ]);
                for (i, (name, value)) in features.enumerate() {
                    if !raw.valid || !value.is_finite() {
                        return Err(exec_err("invalid empirical pool features"));
                    }
                    if i != 0 {
                        terms.push(',');
                    }
                    let _ = write!(terms, "\"{name}\":{value:?}");
                }
                Ok(terms)
            };
        if self.cfg.opt_ins.pb_clash_polish && !has_poses {
            return Err(exec_err("PB clash polish requires every candidate pose"));
        }
        let bonds: Vec<(usize, usize)> = self
            .ligand
            .bonds
            .iter()
            .map(|b| (b.atom_a, b.atom_b))
            .collect();
        let geometry_config = GeometryCheckConfig::default();
        let tol = self.search_cfg.search_box.feasibility_tolerance_angstrom;

        // Per-candidate R2 polish diagnostics & cached direct Vina breakdowns.
        let mut pre_polish_rho: Vec<Option<f64>> = vec![None; n_pool];
        let mut polished_flags: Vec<bool> = vec![false; n_pool];
        let mut polish_rmsd_shifts: Vec<f64> = vec![0.0; n_pool];
        let mut polish_delta_vinas: Vec<f64> = vec![0.0; n_pool];
        let mut updated_breakdowns: Vec<Option<EnergyBreakdown>> = vec![None; n_pool];
        // Direct empirical evaluators are built lazily, once per scoring
        // system: the receptor cell list is independent of the candidate
        // coordinates, so every pool member reuses it.
        let mut vina_direct: Option<PreparedDirectEvaluator<'_>> = None;
        let mut direct_scratch = GridEvalScratch::new();

        // R2: Conditional tethered direct-Vina + PoseBusters Pauli hard-wall polish.
        // Strictly inert (0 evals, 0.0 A drift) whenever pre_rho >= 0.77 or flag is off.
        if self.cfg.opt_ins.pb_clash_polish {
            let mut pb_scratch = EmpiricalEvalScratch::new(&lig_topo);
            let mut polish_pose_scratch = EmpiricalPoseEvalScratch::new(&lig_topo);
            let mut opt_cfg = self.search_cfg.local_opt.clone();
            opt_cfg.variant = if opt00_dof_exceeds_limit(
                OptimizerVariant::Opt00Bfgs,
                self.system.kinematics.joints().len(),
            ) {
                OptimizerVariant::Opt01Lbfgs
            } else {
                OptimizerVariant::Opt00Bfgs
            };
            opt_cfg.max_evaluations = PB_POLISH_MAX_EVALS;
            opt_cfg.max_iterations = PB_POLISH_MAX_EVALS;

            for idx in 0..n_pool {
                pb_scratch
                    .lig_frame
                    .update_from_coords(&lig_topo, &pose_records[idx].coords, h_mode)
                    .map_err(exec_err)?;
                let (_wall76, rho0) = eval_pb_wall(
                    rec_cache,
                    &lig_topo,
                    &pb_scratch.lig_frame,
                    PB_POLISH_ACCEPT_RHO,
                    false,
                    &mut pb_scratch.terms,
                    None,
                );
                if rho0.is_finite() {
                    pre_polish_rho[idx] = Some(rho0);
                }
                if !rho0.is_finite() || rho0 >= PB_POLISH_TRIGGER_RHO {
                    continue;
                }

                // Evaluate pre-polish direct Vina energy and baseline feasibility/geometry.
                *empirical_evaluations += 1;
                let pre_direct = cached_direct_evaluator(&mut vina_direct, &self.system)?
                    .evaluate_cartesian_with_scratch(&pose_records[idx].coords, &mut direct_scratch)
                    .map_err(exec_err)?
                    .breakdown;
                let pre_vina_sum = pre_direct.intermolecular + pre_direct.intramolecular;
                let base_heavy = extract_checked_heavy_coords(
                    &pose_records[idx].coords,
                    &self.heavy_indices,
                    self.ligand.atoms.len(),
                )?;
                let base_violation = self.search_cfg.search_box.max_violation(&base_heavy);
                let base_feasible = base_violation.is_finite() && base_violation <= tol;
                let base_geom_ok = validate_geometry(
                    &pose_records[idx].coords,
                    None,
                    &bonds,
                    None,
                    &geometry_config,
                )
                .map_err(|e| exec_err(e.to_string()))?
                .feasible();

                let mut polish_eval = PreparedPbClashPolishEvaluator::new(
                    &self.system,
                    rec_cache,
                    &lig_topo,
                    h_mode,
                    pose_records[idx].coords.clone(),
                    self.heavy_indices.clone(),
                    PB_POLISH_WALL_GAMMA,
                    PB_POLISH_TETHER_K,
                )
                .map_err(exec_err)?;
                if let Some(restraints) = self.restraint_set.as_ref() {
                    polish_eval = polish_eval.with_restraints(restraints).map_err(exec_err)?;
                }
                let adapter = PbClashPolishAdapter {
                    eval: &polish_eval,
                    heavy_indices: &self.heavy_indices,
                    scratch: RefCell::new(EmpiricalPoseEvalScratch::new(&lig_topo)),
                    evaluations: Cell::new(0),
                };
                let polish_result = optimize_pose_local(
                    &adapter,
                    &candidate_poses[idx],
                    &opt_cfg,
                    PB_POLISH_MAX_EVALS,
                );
                *empirical_evaluations += adapter.evaluations.get();
                if let Ok(outcome) = polish_result {
                    if outcome.termination.is_eligible()
                        && outcome.energy.is_finite()
                        && outcome.pose.validate().is_ok()
                        && outcome.pose.torsions.len() == self.system.kinematics.joints().len()
                    {
                        let shifted_out = fd_cli::cpu_runtime::shift_pose_to_kinematics(
                            &self.system,
                            &outcome.pose,
                        );
                        *empirical_evaluations += 1;
                        if let Ok(checked) = polish_eval
                            .evaluate_pose_with_scratch(&shifted_out, &mut polish_pose_scratch)
                        {
                            if checked.total_objective.is_finite() {
                                if let Ok(heavy) = extract_checked_heavy_coords(
                                    &checked.atom_coords,
                                    &self.heavy_indices,
                                    self.ligand.atoms.len(),
                                ) {
                                    let violation =
                                        self.search_cfg.search_box.max_violation(&heavy);
                                    let feasible = violation.is_finite() && violation <= tol;
                                    let box_ok = violation.is_finite()
                                        && ((base_feasible && feasible)
                                            || (!base_feasible && violation <= base_violation));
                                    let geom_ok = !base_geom_ok
                                        || validate_geometry(
                                            &checked.atom_coords,
                                            None,
                                            &bonds,
                                            None,
                                            &geometry_config,
                                        )
                                        .is_ok_and(|g| g.feasible());
                                    let rmsd_shift =
                                        direct_rmsd(&base_heavy, &heavy).unwrap_or(f64::INFINITY);
                                    let rho_improved = !checked.rho_min.is_finite()
                                        || checked.rho_min >= PB_POLISH_ACCEPT_RHO
                                        || checked.rho_min > rho0 + 1e-3;
                                    if box_ok
                                        && geom_ok
                                        && rmsd_shift.is_finite()
                                        && rmsd_shift <= PB_POLISH_MAX_RMSD_SHIFT
                                        && rho_improved
                                    {
                                        let post_vina_sum = checked.direct_breakdown.intermolecular
                                            + checked.direct_breakdown.intramolecular;
                                        pose_records[idx].coords = checked.atom_coords;
                                        pose_records[idx].max_box_violation = violation;
                                        pose_records[idx].feasible = feasible;
                                        updated_breakdowns[idx] = Some(checked.direct_breakdown);
                                        candidate_poses[idx] = outcome.pose;
                                        polished_flags[idx] = true;
                                        polish_rmsd_shifts[idx] = rmsd_shift;
                                        polish_delta_vinas[idx] = post_vina_sum - pre_vina_sum;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Build Vinardo direct system once whenever needed by `dump_empirical_pool`
        // or by a blended profile (`core_v2`: 0.75 * Vina + 0.25 * Vinardo).
        let need_vinardo = profile.uses_vinardo_blend() || self.cfg.opt_ins.dump_empirical_pool;
        let vinardo_base_sys: Option<MolecularSystem> = if need_vinardo {
            Some(
                build_molecular_system_with_profile(
                    &self.receptor,
                    &self.ligand,
                    self.search_box,
                    VinaPairScorer::for_profile(ScoringProfileId::Vinardo),
                    ScoringProfileId::Vinardo,
                )
                .map_err(exec_err)?,
            )
        } else {
            None
        };
        let mut cached_vinardo_breakdowns: Vec<Option<EnergyBreakdown>> = vec![None; n_pool];
        let mut vinardo_direct: Option<PreparedDirectEvaluator<'_>> = None;

        // R4: Optional pre-reclustering frozen-pool export (`empirical_pool.json`)
        // for offline Panel v2 ablation & per-term verification.
        if self.cfg.opt_ins.dump_empirical_pool {
            let core_v1_eval = PreparedEmpiricalEvaluator::new(
                rec_cache,
                &lig_topo,
                EmpiricalScoringProfile::core_v1(),
                h_mode,
            )
            .map_err(exec_err)?;
            let mut raw_scratch = EmpiricalEvalScratch::new(&lig_topo);
            let vinardo_sys = vinardo_base_sys
                .as_ref()
                .expect("vinardo_base_sys built when dump_empirical_pool is true");

            let mut json = String::with_capacity(n_pool * 512 + 256);
            json.push_str("{\n");
            let _ = writeln!(json, "  \"schema_version\": \"fd-empirical-pool-v1\",");
            let _ = writeln!(json, "  \"pose_ranking\": {},", json_escape(mode.as_str()));
            match self.cfg.opt_ins.pose_ranking_pre_rmsd {
                Some(r) => {
                    let _ = writeln!(json, "  \"pre_rmsd_cutoff\": {r:.6},");
                }
                None => {
                    let _ = writeln!(
                        json,
                        "  \"pre_rmsd_cutoff\": {:.6},",
                        DEFAULT_RMSD_CUTOFF_ANGSTROM
                    );
                }
            }
            let _ = writeln!(
                json,
                "  \"pb_clash_polish\": {},",
                self.cfg.opt_ins.pb_clash_polish
            );
            let serials: Vec<_> = self
                .heavy_indices
                .iter()
                .map(|&i| self.ligand.atoms[i].raw.serial)
                .collect();
            let _ = writeln!(json, "  \"heavy_serials\": {serials:?},");
            json.push_str(concat!(
                "  \"input_rmsd_stage\": \"before-pb-polish-and-rerank\",\n",
                "  \"heavy_coords_stage\": \"after-optional-pb-polish-before-empirical-refinement\",\n",
                "  \"candidates\": [\n"
            ));

            for (idx, rec) in pose_records.iter().enumerate() {
                let vina_bd = if let Some(bd) = updated_breakdowns[idx] {
                    bd
                } else {
                    *empirical_evaluations += 1;
                    cached_direct_evaluator(&mut vina_direct, &self.system)?
                        .evaluate_cartesian_with_scratch(&rec.coords, &mut direct_scratch)
                        .map_err(exec_err)?
                        .breakdown
                };
                *empirical_evaluations += 1;
                let vinardo_bd = cached_direct_evaluator(&mut vinardo_direct, vinardo_sys)?
                    .evaluate_cartesian_with_scratch(&rec.coords, &mut direct_scratch)
                    .map_err(exec_err)?
                    .breakdown;
                cached_vinardo_breakdowns[idx] = Some(vinardo_bd);
                *empirical_evaluations += 1;
                let raw = core_v1_eval
                    .evaluate_all_raw_terms(
                        &rec.coords,
                        Some(vina_bd),
                        Some(vinardo_bd),
                        &mut raw_scratch,
                    )
                    .map_err(exec_err)?;
                // Preserve full precision for offline coefficient sweeps without
                // changing the legacy rounded columns or fitted 16-term schema.
                let terms = component_fields(&raw)?;
                let heavy = extract_checked_heavy_coords(
                    &rec.coords,
                    &self.heavy_indices,
                    self.ligand.atoms.len(),
                )?;
                let support = candidate_supports.get(idx).copied().unwrap_or(1).max(1);
                let vina_sum = raw.vina_inter + raw.vina_intra;
                let vinardo_sum = raw.vinardo_inter + raw.vinardo_intra;
                let pi_stack = raw.pi_parallel + raw.pi_tshaped;
                let fmt_opt = |v: f64| -> String {
                    if v.is_finite() {
                        format!("{v:.8}")
                    } else {
                        "null".to_owned()
                    }
                };
                let rho_min_str = fmt_opt(raw.rho_min);
                let pre_rho_str = match pre_polish_rho[idx] {
                    Some(v) if v.is_finite() => format!("{v:.8}"),
                    _ => "null".to_owned(),
                };
                let comma = if idx + 1 < n_pool { "," } else { "" };
                let _ = write!(
                    json,
                    "    {{\"pool_index\": {idx}, \"input_rank\": {}, \"input_rmsd_from_best\": {:.6}, \"chain_id\": {}, \"proposal_index\": {}, \"candidate_id\": {}, \"feasible\": {}, \"grid_energy\": {:.8}, \"vina_inter\": {:.8}, \"vina_intra\": {:.8}, \"vinardo_inter\": {:.8}, \"vinardo_intra\": {:.8}, \"vina_sum\": {:.8}, \"vinardo_sum\": {:.8}, \"core_v1_score\": {:.8}, \"ionic_attract\": {:.8}, \"ionic_repulse\": {:.8}, \"hydrophobic_sat\": {:.8}, \"halo_bond\": {:.8}, \"pi_stack\": {:.8}, \"pi_parallel\": {:.8}, \"pi_tshaped\": {:.8}, \"cation_pi\": {:.8}, \"metal_coord\": {:.8}, \"metal_count\": {}, \"hbond_geom_resid\": {:.8}, \"torsion_strain\": {:.8}, \"torsion_strain_hinge\": {:.8}, \"pb_wall_76\": {:.8}, \"rho_min\": {rho_min_str}, \"pre_polish_rho_min\": {pre_rho_str}, \"polished\": {}, \"polish_rmsd_shift\": {:.6}, \"polish_delta_vina\": {:.8}, \"n_unique_chains\": {support}, \"raw_terms\": {{{terms}}}, \"heavy_coords\": [",
                    // Pre-rerank rank/RMSD (against the pre-rerank rank 1); the
                    // written scores.tsv is re-referenced to the final rank 1.
                    rec.rank,
                    rec.rmsd_from_best,
                    rec.chain_id,
                    rec.proposal_index,
                    rec.candidate_id,
                    rec.feasible,
                    rec.score.search_objective,
                    raw.vina_inter,
                    raw.vina_intra,
                    raw.vinardo_inter,
                    raw.vinardo_intra,
                    vina_sum,
                    vinardo_sum,
                    raw.empirical_total,
                    raw.ionic_attract,
                    raw.ionic_repulse,
                    raw.hydrophobic_sat,
                    raw.halogen_bond,
                    pi_stack,
                    raw.pi_parallel,
                    raw.pi_tshaped,
                    raw.cation_pi,
                    raw.metal_coord,
                    raw.metal_count,
                    raw.hbond_geom_resid,
                    raw.torsion_strain,
                    raw.torsion_strain_hinge,
                    raw.pb_wall,
                    polished_flags[idx],
                    polish_rmsd_shifts[idx],
                    polish_delta_vinas[idx],
                );
                for (h_i, pt) in heavy.iter().enumerate() {
                    if h_i > 0 {
                        json.push_str(", ");
                    }
                    let _ = write!(json, "[{:?}, {:?}, {:?}]", pt.x, pt.y, pt.z);
                }
                let _ = writeln!(json, "]}}{comma}");
            }
            json.push_str("  ],\n");
            let _ = writeln!(json, "  \"ranking\": {{\"schema\":\"fd-empirical-ranking-v1\",\"scoring_profile\":{},\"parameter_hash\":{},\"actual_backend\":\"cpu\",\"search_backend\":{},\"poses\":[", json_escape(&profile.profile_id),json_escape(&profile.parameter_hash()),json_escape(self.cfg.backend.as_str()));
            pool_json = Some(json);
        }

        let (kept_indices, emp_scores) = if !mode.refines_poses() {
            // Pure wide-pool reranking: evaluate exact direct Vina + empirical
            // energy on every retained pose, stably sort, optionally re-cluster
            // at canonical 2.0 A when fine pre-clustering or clash polish was
            // active, and truncate to `num_modes`.
            let emp_eval = PreparedEmpiricalEvaluator::new(rec_cache, &lig_topo, profile, h_mode)
                .map_err(exec_err)?;
            let mut scratch = EmpiricalEvalScratch::new(&lig_topo);
            let vinardo_sys_eval = if emp_eval.profile.uses_vinardo_blend() {
                vinardo_base_sys.as_ref()
            } else {
                None
            };
            let mut emp_scores: Vec<f64> = Vec::with_capacity(n_pool);
            for (idx, rec) in pose_records.iter().enumerate() {
                let direct_bd = if let Some(bd) = updated_breakdowns[idx] {
                    bd
                } else {
                    *empirical_evaluations += 1;
                    cached_direct_evaluator(&mut vina_direct, &self.system)?
                        .evaluate_cartesian_with_scratch(&rec.coords, &mut direct_scratch)
                        .map_err(exec_err)?
                        .breakdown
                };
                let vinardo_bd = if emp_eval.profile.uses_vinardo_blend() {
                    if let Some(bd) = cached_vinardo_breakdowns[idx] {
                        Some(bd)
                    } else {
                        *empirical_evaluations += 1;
                        let vs = vinardo_sys_eval.expect("vinardo_sys_eval present");
                        Some(
                            cached_direct_evaluator(&mut vinardo_direct, vs)?
                                .evaluate_cartesian_with_scratch(&rec.coords, &mut direct_scratch)
                                .map_err(exec_err)?
                                .breakdown,
                        )
                    }
                } else {
                    None
                };
                *empirical_evaluations += 1;
                let emp = emp_eval
                    .evaluate_energy_with_bases(
                        &rec.coords,
                        Some(direct_bd),
                        vinardo_bd,
                        &mut scratch,
                    )
                    .map_err(exec_err)?;
                if !emp.valid || !emp.empirical_total.is_finite() {
                    return Err(exec_err("empirical pose ranking produced non-finite score"));
                }
                if let Some(rows) = &mut components {
                    rows.push(component_fields(&emp)?);
                }
                emp_scores.push(emp.empirical_total);
            }

            let need_canonical_recluster = self.cfg.opt_ins.pose_ranking_pre_rmsd.is_some()
                || self.cfg.opt_ins.pb_clash_polish;
            let feasible = |i: usize| pose_records[i].feasible;
            let mut order = if need_canonical_recluster {
                empirical_recluster_order(&emp_scores, feasible)
            } else {
                empirical_order(&emp_scores, feasible)
            };
            if mode == PoseRankingMode::EmpiricalCoreV1Ms3 {
                // Preserve G1 membership, ties and the base score stored in DOF.
                let mut head = Vec::with_capacity(3);
                for &i in order.iter().take(3) {
                    if !pose_records[i].feasible {
                        break;
                    }
                    *empirical_evaluations += 1;
                    let key = emp_eval
                        .core_v1_ms3_key(emp_scores[i], &pose_records[i].coords, &mut scratch)
                        .map_err(exec_err)?;
                    head.push((i, key));
                }
                head.sort_by(|a, b| a.1.total_cmp(&b.1));
                for (slot, (dest, (i, key))) in order.iter_mut().zip(head).enumerate() {
                    *dest = i;
                    ms3_head[slot] = Some((i, key));
                }
            }
            let kept_indices: Vec<usize> = if need_canonical_recluster {
                let mut heavy_list: Vec<Vec<Vec3>> = Vec::with_capacity(n_pool);
                for rec in pose_records.iter() {
                    heavy_list.push(extract_checked_heavy_coords(
                        &rec.coords,
                        &self.heavy_indices,
                        self.ligand.atoms.len(),
                    )?);
                }
                let mut selected: Vec<usize> = Vec::with_capacity(self.cfg.num_modes);
                for idx in order {
                    let mut distinct = true;
                    for &prev in &selected {
                        let rmsd = compute_rmsd(
                            &heavy_list[idx],
                            &heavy_list[prev],
                            &self.search_cfg.rmsd_metric,
                        )
                        .map_err(exec_err)?
                        .rmsd_angstrom;
                        if rmsd < DEFAULT_RMSD_CUTOFF_ANGSTROM {
                            distinct = false;
                            break;
                        }
                    }
                    if distinct {
                        selected.push(idx);
                        if selected.len() >= self.cfg.num_modes {
                            break;
                        }
                    }
                }
                selected
            } else {
                order.truncate(self.cfg.num_modes);
                order
            };

            (kept_indices, emp_scores)
        } else {
            // Post-search empirical local BFGS refinement on Top-K candidates
            // from the wide pool, followed by canonical 2.0 A diversity
            // re-clustering and ranking.
            if !has_poses {
                return Err(exec_err(
                    "candidate pose list length mismatch during empirical refinement",
                ));
            }
            let mut emp_pose_eval = PreparedEmpiricalPoseEvaluator::new(
                &self.system,
                rec_cache,
                &lig_topo,
                profile,
                h_mode,
            )
            .map_err(exec_err)?;
            if emp_pose_eval.empirical().profile.uses_vinardo_blend() {
                let vin_sys = vinardo_base_sys
                    .as_ref()
                    .expect("vinardo_base_sys present for vinardo-blended profile");
                emp_pose_eval = emp_pose_eval
                    .with_vinardo_system(vin_sys)
                    .map_err(exec_err)?;
            }
            if let Some(restraints) = self.restraint_set.as_ref() {
                emp_pose_eval = emp_pose_eval
                    .with_restraints(restraints)
                    .map_err(exec_err)?;
            }

            let adapter = EmpiricalPoseSearchAdapter {
                eval: &emp_pose_eval,
                heavy_indices: &self.heavy_indices,
                scratch: RefCell::new(EmpiricalPoseEvalScratch::new(&lig_topo)),
                evaluations: Cell::new(0),
            };
            let refine_limit = self
                .cfg
                .opt_ins
                .empirical_refine_top_k
                .unwrap_or(n_pool)
                .min(n_pool);
            let refine_evals = self
                .cfg
                .opt_ins
                .empirical_refine_evals
                .unwrap_or(DEFAULT_EMPIRICAL_REFINE_EVALS)
                .min(MAX_DIRECT_REFINE_EVALS_PER_POSE);
            let mut opt_cfg = self.search_cfg.local_opt.clone();
            opt_cfg.variant = if opt00_dof_exceeds_limit(
                OptimizerVariant::Opt00Bfgs,
                self.system.kinematics.joints().len(),
            ) {
                OptimizerVariant::Opt01Lbfgs
            } else {
                OptimizerVariant::Opt00Bfgs
            };
            opt_cfg.max_evaluations = refine_evals;
            opt_cfg.max_iterations = refine_evals;

            let mut eval_scratch = EmpiricalPoseEvalScratch::new(&lig_topo);

            let mut emp_scores: Vec<f64> = Vec::with_capacity(n_pool);
            let mut heavy_list: Vec<Vec<Vec3>> = Vec::with_capacity(n_pool);
            let mut accepted_poses: Vec<Pose> = Vec::with_capacity(n_pool);

            for (idx, start_pose) in candidate_poses.iter().enumerate() {
                let shifted_start =
                    fd_cli::cpu_runtime::shift_pose_to_kinematics(&self.system, start_pose);
                *empirical_evaluations += 1;
                let base_eval = emp_pose_eval
                    .evaluate_pose_with_scratch(&shifted_start, &mut eval_scratch)
                    .map_err(exec_err)?;
                if !base_eval.empirical_breakdown.valid || !base_eval.total_objective.is_finite() {
                    return Err(exec_err(
                        "empirical pose evaluation produced non-finite score",
                    ));
                }
                let base_heavy = extract_checked_heavy_coords(
                    &base_eval.atom_coords,
                    &self.heavy_indices,
                    self.ligand.atoms.len(),
                )?;
                let base_violation = self.search_cfg.search_box.max_violation(&base_heavy);
                let base_feasible = base_violation <= tol;
                let base_geom_ok =
                    validate_geometry(&base_eval.atom_coords, None, &bonds, None, &geometry_config)
                        .map_err(|e| exec_err(e.to_string()))?
                        .feasible();

                let mut accepted_terms = base_eval.empirical_breakdown;
                let mut accepted_heavy = base_heavy;
                let mut accepted_pose = start_pose.clone();

                if idx < refine_limit {
                    let local_result =
                        optimize_pose_local(&adapter, start_pose, &opt_cfg, refine_evals);
                    *empirical_evaluations += adapter.evaluations.take();
                    if let Ok(outcome) = local_result {
                        if outcome.termination.is_eligible()
                            && outcome.energy.is_finite()
                            && outcome.pose.validate().is_ok()
                            && outcome.pose.torsions.len() == self.system.kinematics.joints().len()
                        {
                            let shifted_out = fd_cli::cpu_runtime::shift_pose_to_kinematics(
                                &self.system,
                                &outcome.pose,
                            );
                            *empirical_evaluations += 1;
                            if let Ok(checked) = emp_pose_eval
                                .evaluate_pose_with_scratch(&shifted_out, &mut eval_scratch)
                            {
                                if checked.empirical_breakdown.valid
                                    && checked.total_objective.is_finite()
                                    && checked.total_objective <= base_eval.total_objective
                                {
                                    if let Ok(heavy) = extract_checked_heavy_coords(
                                        &checked.atom_coords,
                                        &self.heavy_indices,
                                        self.ligand.atoms.len(),
                                    ) {
                                        let violation =
                                            self.search_cfg.search_box.max_violation(&heavy);
                                        let feasible = violation.is_finite() && violation <= tol;
                                        let box_ok = violation.is_finite()
                                            && ((base_feasible && feasible)
                                                || (!base_feasible && violation <= base_violation));
                                        let geom_ok = !base_geom_ok
                                            || validate_geometry(
                                                &checked.atom_coords,
                                                None,
                                                &bonds,
                                                None,
                                                &geometry_config,
                                            )
                                            .is_ok_and(|g| g.feasible());
                                        if box_ok && geom_ok {
                                            pose_records[idx].coords = checked.atom_coords;
                                            pose_records[idx].max_box_violation = violation;
                                            pose_records[idx].feasible = feasible;
                                            updated_breakdowns[idx] =
                                                Some(checked.direct_breakdown);
                                            accepted_terms = checked.empirical_breakdown;
                                            accepted_heavy = heavy;
                                            accepted_pose = outcome.pose;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(rows) = &mut components {
                    rows.push(component_fields(&accepted_terms)?);
                }
                emp_scores.push(accepted_terms.empirical_total);
                heavy_list.push(accepted_heavy);
                accepted_poses.push(accepted_pose);
            }

            // Re-cluster on post-refinement heavy coordinates at canonical 2.0 A
            // so candidates that converged to the same empirical minimum do not
            // duplicate output modes even when `--pose-ranking-pre-rmsd` was finer.
            let ranked_poses: Vec<RankedPose<'_>> = pose_records
                .iter()
                .enumerate()
                .map(|(i, rec)| RankedPose {
                    score: emp_scores[i],
                    feasible: rec.feasible,
                    coords: &heavy_list[i],
                    tie: (rec.chain_id, rec.proposal_index, rec.candidate_id as u64),
                })
                .collect();
            let recluster = ArchiveReclusterSpec {
                metric: match &self.search_cfg.rmsd_metric {
                    RmsdMetric::DirectAtomOrder => ReclusterMetric::DirectRmsd,
                    RmsdMetric::SymmetryAware(group) => {
                        ReclusterMetric::SymmetryRmsd(group.clone())
                    }
                },
                rmsd_cutoff_angstrom: DEFAULT_RMSD_CUTOFF_ANGSTROM,
                max_modes: self.cfg.num_modes,
                energy_window: self.search_cfg.energy_window,
            };
            let selection = select_ranked_poses(
                &ranked_poses,
                self.cfg.num_modes,
                Some(&recluster),
                InfeasiblePool::FeasibleFirst,
            )
            .map_err(exec_err)?;

            *candidate_poses = accepted_poses;
            (selection.indices, emp_scores)
        };

        // Even an untouched pose needs a new Vina reference when empirical
        // ranking changes rank 1. Preserve its original grid/direct components.
        let breakdown = |i: usize, records: &[PoseOutputRecord]| {
            let s = records[i].score;
            updated_breakdowns[i].unwrap_or(EnergyBreakdown {
                intermolecular: s.intermolecular,
                intramolecular: s.intramolecular,
                box_penalty: s.box_penalty,
                constraint_penalty: s.constraint_penalty,
                search_objective: s.search_objective,
                evaluation_mode: s.evaluation_mode,
            })
        };
        let best_intra = kept_indices
            .first()
            .map_or(0.0, |&i| breakdown(i, pose_records).intramolecular);
        let swaps = selection_swaps(n_pool, &kept_indices)?;
        for &i in &kept_indices {
            let energy = breakdown(i, pose_records);
            let rec = &mut pose_records[i];
            rec.score = report_score(
                &energy,
                ReportingMode::Docking {
                    best_pose_intra_energy: best_intra,
                },
                torsion_acc,
                rotor_weight,
            )
            .map_err(exec_err)?;
            if has_refs {
                let r = &mut pose_refinements[i];
                r.direct_reported_score = rec.score.reported_score;
                if updated_breakdowns[i].is_some() {
                    r.direct_intermolecular = rec.score.intermolecular;
                    r.direct_intramolecular = rec.score.intramolecular;
                    r.direct_post_score = rec.score.search_objective;
                    r.energy_delta = rec.score.search_objective - r.direct_pre_score;
                }
            }
        }
        for (dst, src) in swaps.into_iter().enumerate() {
            pose_records.swap(dst, src);
            if has_refs {
                pose_refinements.swap(dst, src);
            }
            if has_poses {
                candidate_poses.swap(dst, src);
            }
        }
        pose_records.truncate(kept_indices.len());
        pose_refinements.truncate(kept_indices.len());
        candidate_poses.truncate(kept_indices.len());
        let final_empirical_scores = kept_indices.iter().map(|&i| emp_scores[i]).collect();

        // Update 1-based ranks and recompute RMSD from the final rank-1 pose.
        if !pose_records.is_empty() {
            let best_heavy = extract_checked_heavy_coords(
                &pose_records[0].coords,
                &self.heavy_indices,
                self.ligand.atoms.len(),
            )?;
            for (idx, rec) in pose_records.iter_mut().enumerate() {
                rec.rank = idx + 1;
                rec.rmsd_from_best = if idx == 0 {
                    0.0
                } else {
                    let cur_heavy = extract_checked_heavy_coords(
                        &rec.coords,
                        &self.heavy_indices,
                        self.ligand.atoms.len(),
                    )?;
                    compute_rmsd(&best_heavy, &cur_heavy, &self.search_cfg.rmsd_metric)
                        .map_err(exec_err)?
                        .rmsd_angstrom
                };
            }
        }
        if let (Some(mut json), Some(original), Some(components)) =
            (pool_json, original, components)
        {
            for (rank, (&i, rec)) in kept_indices.iter().zip(pose_records.iter()).enumerate() {
                let (before, reported, search) = original[i];
                let ms3 = if mode != PoseRankingMode::EmpiricalCoreV1Ms3 {
                    String::new()
                } else if let Some((_, key)) = ms3_head.iter().flatten().find(|(idx, _)| *idx == i)
                {
                    format!("\"ms3_key\":{key:?},")
                } else {
                    "\"ms3_key\":null,\"ms3_key_reason\":\"outside-feasible-head\",".into()
                };
                let comma = if rank == 0 { "" } else { "," };
                let _ = writeln!(
                    json,
                    concat!(
                        "{}{{\"original_rank\":{},\"original_reported_score\":{:?},",
                        "\"final_rank\":{},\"final_reported_score\":{:?},\"pose_id\":{},",
                        "\"chain_id\":{},\"proposal_index\":{},\"search_score\":{:?},",
                        "\"refined_score\":{:?},\"empirical_total\":{:?},{}",
                        "\"empirical_components\":{{{}}},\"rmsd_from_best\":{:?}}}"
                    ),
                    comma,
                    before,
                    reported,
                    rec.rank,
                    rec.score.reported_score,
                    rec.candidate_id,
                    rec.chain_id,
                    rec.proposal_index,
                    search,
                    rec.score.search_objective,
                    emp_scores[i],
                    ms3,
                    components[i],
                    rec.rmsd_from_best
                );
            }
            json.push_str("  ]}\n}\n");
            self.emit_text(out_dir, "empirical_pool.json", "json", json)?;
        }
        Ok(final_empirical_scores)
    }

    /// CPU-only output path; a writer never receives CUDA handles.
    #[cfg(test)]
    pub(crate) fn finish_nodes(
        &self,
        grid_nodes: [usize; 3],
        run: SearchRun,
        grid_cache: &str,
        clock: TotalClock,
        refine_direct: RefineDirectMode,
    ) -> Result<DockSummary, (u8, String)> {
        self.finish_nodes_with_refinement(grid_nodes, run, grid_cache, clock, refine_direct, None)
    }

    /// Write `poses.*`, `scores.tsv` and `manifest.json` atomically. A search
    /// without a feasible pose writes `scores.tsv` and a `no_valid_pose`
    /// manifest and returns an execution error.
    pub(crate) fn finish_nodes_with_refinement(
        &self,
        grid_nodes: [usize; 3],
        run: SearchRun,
        grid_cache: &str,
        clock: TotalClock,
        refine_direct: RefineDirectMode,
        refine_selection: Option<RefinementSelection>,
    ) -> Result<DockSummary, (u8, String)> {
        self.finish_nodes_with_refinement_spend(
            grid_nodes,
            run,
            grid_cache,
            clock,
            refine_direct,
            refine_selection,
            EnsemblePoses::Collect,
            &mut RefinementSpend::default(),
        )
    }

    /// [`Self::finish_nodes_with_refinement`] that also reports the direct
    /// refinement work performed in `spend`, on success and on every later
    /// failure (formatting, artifact or manifest writing). A refinement that
    /// itself fails part-way still reports the evaluations it made.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_nodes_with_refinement_spend(
        &self,
        grid_nodes: [usize; 3],
        run: SearchRun,
        grid_cache: &str,
        clock: TotalClock,
        refine_direct: RefineDirectMode,
        refine_selection: Option<RefinementSelection>,
        ensemble_poses: EnsemblePoses,
        spend: &mut RefinementSpend,
    ) -> Result<DockSummary, (u8, String)> {
        let cfg = &self.cfg;
        let out_dir = Path::new(&cfg.out_dir);
        let SearchRun {
            mut search,
            cooperative,
            failed_energy_only_evaluations,
            search_ms,
            cuda: cuda_exec,
            charge,
        } = run;
        let grid_build_ms = charge.build_ms;
        let prepare_ms = self.prepare_ms;
        // Empirical stage accounting, filled after direct refinement returns.
        // Empty (and absent from the manifest) unless empirical ranking ran.
        let empirical_stage: Cell<Option<EmpiricalStageAccounting>> = Cell::new(None);
        let total_ms = |write_ms: f64, refine_direct_ms: f64| match clock {
            TotalClock::Wall(start) => start.elapsed().as_secs_f64() * 1000.0,
            TotalClock::Phases => {
                prepare_ms
                    + grid_build_ms
                    + search_ms
                    + refine_direct_ms
                    + empirical_stage.get().map_or(0.0, |e| e.ms)
                    + write_ms
            }
        };
        let receptor_summary = MoleculeInputSummary::from_prepared(
            &cfg.receptor_path,
            &self.receptor_bytes,
            &self.receptor,
            self.system.receptor_sites.len(),
        );
        let ligand_summary = MoleculeInputSummary::from_prepared(
            &cfg.ligand_path,
            &self.ligand_bytes,
            &self.ligand,
            self.system.ligand_sites.len(),
        );

        let acc = &search.accounting;
        let acc_total_evals = acc
            .total_joint_evaluations
            .saturating_add(acc.total_energy_only_evaluations);
        let total_attempts = acc.init_attempts + acc.proposals_attempted;
        let total_local_solves = total_attempts.saturating_sub(acc.total_energy_only_evaluations);
        // MC derives failed initialization solves from `init_attempts - chains_initialized`.
        // LGA and CSA include initialization failures in `proposals_rejected_local_failure`.
        // The legacy CUDA LGA path also includes failed energy-only calls and
        // subtracts them here. Counted CPU LGA excludes them at the source.
        let failed_local_solves = match cfg.search_strategy {
            SearchStrategyKind::Mc => {
                acc.proposals_rejected_local_failure
                    + acc.init_attempts.saturating_sub(acc.chains_initialized)
            }
            SearchStrategyKind::Lga | SearchStrategyKind::Csa => acc
                .proposals_rejected_local_failure
                .saturating_sub(failed_energy_only_evaluations),
        };
        // Promotions consume local solves but never enter the MC proposal
        // counters. Fresh restarts are proposals in the reference controller.
        let (total_local_solves, failed_local_solves, truncated_local_solves) =
            if let Some(summary) = &cooperative {
                let d = &summary.diagnostics.detail;
                (d.solves, d.failed_solves, d.truncated_solves)
            } else {
                (
                    total_local_solves,
                    failed_local_solves,
                    acc.proposals_truncated_local,
                )
            };
        let converged_local_solves = if cfg.opt_ins.resident_lga {
            // The native receipt does not classify every nonfailed solver
            // termination. Its manifest renders the two unavailable counts as null.
            0
        } else {
            total_local_solves
                .saturating_sub(truncated_local_solves.saturating_add(failed_local_solves))
        };

        // Search-stage feasible work; independent of the final selected count.
        let search_feasible_observed = if let Some(summary) = &cooperative {
            summary.diagnostics.detail.hard_archive_entries
        } else if cfg.opt_ins.resident_lga {
            acc.chains_initialized + acc.proposals_accepted_mc
        } else {
            match cfg.search_strategy {
                SearchStrategyKind::Mc => {
                    total_attempts.saturating_sub(failed_local_solves + acc.proposals_infeasible)
                }
                SearchStrategyKind::Lga | SearchStrategyKind::Csa => total_attempts.saturating_sub(
                    acc.proposals_rejected_local_failure + acc.proposals_infeasible,
                ),
            }
        };
        let manifest_input =
            |status: RunStatus,
             exit_code: u8,
             effort: EffortSummary,
             direct_refine_evaluations: usize,
             filter_counts: RestraintFilterCounts,
             refine_direct_ms: f64,
             write_ms: f64,
             poses: Vec<PoseOutputRecord>,
             pose_refinements: Vec<PoseRefinementRecord>,
             artifacts: Vec<crate::manifest::ArtifactRecord>,
             diagnostics: Option<String>| RunManifestInput {
                status,
                exit_code,
                backend: cfg.backend.as_str().to_owned(),
                cpu_budget: (cfg.backend == BackendKind::Cpu).then_some(cfg.cpu_budget),
                cuda_kernels: (cfg.backend == BackendKind::Cuda).then(|| CUDA_KERNELS.to_owned()),
                cuda_mapping: cuda_exec
                    .as_ref()
                    .map(|c| {
                        if self.automatic_ragged_packing {
                            debug_assert_eq!(c.kernel_mapping, "ragged-thread-per-pose");
                            grid_kernel_mapping_label(GridKernelMapping::ThreadPerPose).to_owned()
                        } else {
                            c.kernel_mapping.clone()
                        }
                    })
                    .or_else(|| {
                        (cfg.backend == BackendKind::Cuda)
                            .then(|| fallback_cuda_mapping_label(cfg).to_owned())
                    }),
                search_execution: cfg.search_execution().to_owned(),
                search_strategy: cfg.strategy_id().to_owned(),
                search_strategy_budget: strategy_budget_for(
                    cfg.search_strategy,
                    cfg.exhaustiveness,
                    self.resolved_mc_steps,
                ),
                rmsd_metric: cfg.rmsd_metric.as_str().to_owned(),
                rmsd_metric_name: self.rmsd_info.metric_name.to_owned(),
                rmsd_metric_exact: self.rmsd_info.exact,
                rmsd_automorphism_count: self.rmsd_info.automorphism_count,
                rmsd_symmetry_fallback: self.rmsd_info.symmetry_fallback.map(str::to_owned),
                rng_policy: cfg.rng_policy().to_owned(),
                optimizer: cfg.optimizer.as_str().to_owned(),
                scoring_profile: cfg.scoring.as_str().to_owned(),
                refine_direct: refine_direct.as_str().to_owned(),
                refine_selection,
                opt_ins: SearchOptInSummary {
                    cooperative: cooperative.clone(),
                    ..cfg.opt_ins.summary(cfg.num_modes)
                },
                grid_cache: grid_cache.to_owned(),
                seed: cfg.seed,
                spacing_angstrom: cfg.spacing,
                grid_nodes,
                search_box: self.search_box,
                box_source: self.box_source.clone(),
                resolved_mc_steps: self.resolved_mc_steps,
                local_max_evaluations: self.resolved_local_evals,
                rmsd_cutoff_angstrom: self
                    .search_cfg
                    .final_rmsd_cutoff
                    .unwrap_or(DEFAULT_RMSD_CUTOFF_ANGSTROM),
                mc_temperature_kcal_mol: DEFAULT_MC_TEMP_KCAL_MOL,
                receptor: receptor_summary.clone(),
                ligand: ligand_summary.clone(),
                effort,
                direct_refine_evaluations,
                restraint_filter: cfg.opt_ins.require_restraints.then_some(filter_counts),
                timing_ms: TimingSummaryMs {
                    grid_build_ms,
                    search_ms,
                    write_ms,
                    total_ms: total_ms(write_ms, refine_direct_ms),
                },
                refine_direct_ms,
                empirical: empirical_stage.get().map(|e| EmpiricalStageSummary {
                    evaluations: e.evaluations,
                    ms: e.ms,
                }),
                cuda_execution: cuda_exec.clone(),
                pose_geometry: pose_geometry_summary(&self.ligand, &poses),
                poses,
                pose_refinements,
                artifacts,
                diagnostics,
            };

        // Publishes the zero-pose `no_valid_pose` manifest. `scores.tsv` is
        // empty; no pose artifact or canonical pose is fabricated.
        let publish_no_valid_pose = |spend: &mut RefinementSpend,
                                     diagnostics: String,
                                     feasible_candidates_observed: usize,
                                     direct_refine_evaluations: usize,
                                     filter_counts: RestraintFilterCounts,
                                     refine_direct_ms: f64|
         -> Result<(), (u8, String)> {
            let write_start = Instant::now();
            let empty_poses: Vec<PoseOutputRecord> = Vec::new();
            let empty_refs: &[PoseRefinementRecord] = &[];
            let tsv = FinishStageTimings::measure(
                &mut spend.profile,
                |p| &mut p.artifact_format,
                || {
                    format_scores_tsv_with_refinement(
                        &empty_poses,
                        (refine_direct != RefineDirectMode::None).then_some(empty_refs),
                        cfg.optimizer.as_str(),
                    )
                },
            )
            .map_err(exec_err)?;
            let scores_art = FinishStageTimings::measure(
                &mut spend.profile,
                |p| &mut p.artifact_publish_hash,
                || self.emit_text(out_dir, "scores.tsv", "tsv", tsv),
            )?;
            let write_ms = write_start.elapsed().as_secs_f64() * 1000.0;
            let effort = EffortSummary {
                chains_requested: acc.chains_requested,
                chains_completed: acc.chains_initialized,
                mc_proposals_requested: requested_proposals_for(
                    cfg.search_strategy,
                    cfg.exhaustiveness,
                    self.resolved_mc_steps,
                ),
                mc_proposals_completed: acc.proposals_attempted,
                total_evaluations: acc_total_evals,
                energy_only_evaluations: acc.total_energy_only_evaluations,
                total_local_solves,
                converged_local_solves,
                truncated_local_solves,
                failed_local_solves,
                feasible_candidates_observed,
                num_modes_requested: cfg.num_modes,
                num_modes_written: 0,
            };
            FinishStageTimings::measure(
                &mut spend.profile,
                |p| &mut p.run_manifest,
                || {
                    self.publish_manifest(
                        out_dir,
                        &manifest_input(
                            RunStatus::NoValidPose,
                            1,
                            effort,
                            direct_refine_evaluations,
                            filter_counts,
                            refine_direct_ms,
                            write_ms,
                            empty_poses,
                            Vec::new(),
                            vec![scores_art],
                            Some(diagnostics),
                        ),
                    )
                },
            )?;
            Ok(())
        };

        if search.candidates.is_empty()
            || matches!(
                search.stop_reason,
                SearchStopReason::NoFeasiblePoses | SearchStopReason::AllChainsFailedInitialization
            )
        {
            publish_no_valid_pose(
                spend,
                format!(
                    "no feasible pose found inside the declared search box ({:?})",
                    search.stop_reason
                ),
                0,
                0,
                RestraintFilterCounts::default(),
                0.0,
            )?;
            return Err(exec_err(
                "no_valid_pose: search completed with zero feasible candidates inside the search box",
            ));
        }

        let torsion_acc = TorsionAccounting {
            vina_effective_torsions: self.ligand.vina_effective_torsions,
            active_torsion_count: self.ligand.active_torsion_count,
            reported_torsdof: self.ligand.reported_torsdof,
        };
        let rotor_weight = profile_for(cfg.scoring.profile()).rotor_weight();

        let mut filter_counts = RestraintFilterCounts::default();
        let need_candidate_poses = cfg.opt_ins.pose_ranking.refines_poses()
            || cfg.opt_ins.pb_clash_polish
            || self.db_capture.as_ref().is_some_and(|db| db.is_dof());
        let (
            mut pose_records,
            mut pose_refinements,
            mut candidate_poses,
            direct_refine_evaluations,
            refine_direct_ms,
            best_grid_reported_score,
        ) = match refine_direct {
            RefineDirectMode::None => {
                let pose_records = FinishStageTimings::measure(
                    &mut spend.profile,
                    |p| &mut p.grid_pose_records,
                    || {
                        let metric = &self.search_cfg.rmsd_metric;
                        // Refinement, empirical ranking and DOF output can still
                        // need the original candidates after record construction.
                        if need_candidate_poses || cfg.opt_ins.pose_ranking.is_empirical() {
                            build_grid_pose_records(
                                &search.candidates,
                                torsion_acc,
                                rotor_weight,
                                metric,
                            )
                        } else {
                            build_grid_pose_records_owned(
                                std::mem::take(&mut search.candidates),
                                torsion_acc,
                                rotor_weight,
                                metric,
                            )
                        }
                    },
                )?;
                let candidate_poses = if need_candidate_poses {
                    search.candidates.iter().map(|c| c.pose.clone()).collect()
                } else {
                    Vec::new()
                };
                (pose_records, Vec::new(), candidate_poses, 0, 0.0, None)
            }
            RefineDirectMode::Rescore | RefineDirectMode::Minimize => {
                let refine_start = Instant::now();
                let refined = (|| {
                    let selected;
                    let candidates = if let Some(selection) = refine_selection {
                        selected = cluster_top_k(
                            &search.candidates,
                            &ClusteringConfig {
                                max_modes: selection.top_k,
                                rmsd_cutoff: selection.rmsd_cutoff_angstrom,
                                metric: self.search_cfg.rmsd_metric.clone(),
                                ..ClusteringConfig::default()
                            },
                        )
                        .map_err(exec_err)?;
                        selected.as_slice()
                    } else {
                        &search.candidates
                    };
                    self.refine_candidates_direct(
                        candidates,
                        refine_direct,
                        torsion_acc,
                        rotor_weight,
                        spend,
                    )
                })();
                let refine_direct_ms = refine_start.elapsed().as_secs_f64() * 1000.0;
                spend.ms = refine_direct_ms;
                let outcome = refined?;
                filter_counts = outcome.filter_counts;
                if outcome.pose_records.is_empty() {
                    let reason = if cfg.opt_ins.require_restraints {
                        "no feasible pose satisfied all distance restraints after direct minimization"
                    } else {
                        "no refined pose passed strict canonical feasibility and geometry validation"
                    };
                    publish_no_valid_pose(
                        spend,
                        if cfg.opt_ins.require_restraints {
                            reason.to_owned()
                        } else {
                            "no pose passed final direct-evaluation feasibility and geometry validation".to_owned()
                        },
                        search_feasible_observed,
                        outcome.direct_evaluations,
                        filter_counts,
                        refine_direct_ms,
                    )?;
                    return Err(exec_err(format!("no_valid_pose: {reason}")));
                }
                (
                    outcome.pose_records,
                    outcome.pose_refinements,
                    outcome.poses,
                    outcome.direct_evaluations,
                    refine_direct_ms,
                    Some(outcome.best_grid_reported_score),
                )
            }
        };

        let out_meta = OutputMetadata {
            molecule_id: self.ligand.provenance.molecule_id.clone(),
            hydrogen_policy: self.ligand.provenance.hydrogen_policy,
            bond_source: self.ligand.provenance.bond_source,
            typing_policy: self.ligand.provenance.typing_policy.clone(),
            backend: cfg.backend.as_str().to_owned(),
            optimizer: cfg.optimizer.as_str().to_owned(),
            seed: cfg.seed,
        };

        // Opt-in experimental empirical pose reranking / local refinement (zero work when Default).
        let mut empirical_scores: Vec<Option<f64>> =
            if cfg.opt_ins.pose_ranking.is_empirical() && !pose_records.is_empty() {
                let empirical_start = Instant::now();
                let reranked = self.rerank_and_refine_empirical(
                    cfg.opt_ins.pose_ranking,
                    out_dir,
                    &search.candidate_supports,
                    &mut candidate_poses,
                    &mut pose_records,
                    &mut pose_refinements,
                    torsion_acc,
                    rotor_weight,
                    &mut spend.empirical_evaluations,
                );
                // Direct refinement has already finished, so this interval is
                // disjoint from `refine_direct_ms`, search and artifact writing.
                spend.empirical_ms = empirical_start.elapsed().as_secs_f64() * 1000.0;
                let reranked = reranked?;
                // Reranking may reorder or discard candidates. Summing the
                // individual stage displacements measures path length, not
                // receptor-frame RMSD from the original search candidate.
                if !pose_refinements.is_empty()
                    && (cfg.opt_ins.pb_clash_polish || cfg.opt_ins.pose_ranking.refines_poses())
                {
                    if pose_records.len() != pose_refinements.len() {
                        return Err(exec_err("refinement record count mismatch"));
                    }
                    for (record, refinement) in pose_records.iter().zip(&mut pose_refinements) {
                        let start = search
                            .candidates
                            .iter()
                            .find(|c| {
                                c.candidate_id == record.candidate_id as u64
                                    && c.chain_id == record.chain_id
                                    && c.proposal_index == record.proposal_index
                            })
                            .ok_or_else(|| exec_err("missing refinement start candidate"))?;
                        let end = extract_checked_heavy_coords(
                            &record.coords,
                            &self.heavy_indices,
                            self.ligand.atoms.len(),
                        )?;
                        refinement.refinement_rmsd_delta_angstrom =
                            direct_rmsd(&start.heavy_coords, &end).map_err(exec_err)?;
                    }
                }
                let empirical_ms = empirical_start.elapsed().as_secs_f64() * 1000.0;
                spend.empirical_ms = empirical_ms;
                empirical_stage.set(Some(EmpiricalStageAccounting {
                    evaluations: spend.empirical_evaluations,
                    ms: empirical_ms,
                }));
                reranked.into_iter().map(Some).collect()
            } else {
                vec![None; pose_records.len()]
            };

        // Storage policy is downstream of search, ranking and all refinement.
        if let Some(db) = &self.db_capture {
            if let Some(window) = db.energy_window {
                if let Some(best) = pose_records.first().map(|r| r.score.reported_score) {
                    let keep: Vec<bool> = pose_records
                        .iter()
                        .enumerate()
                        .map(|(i, r)| i == 0 || (r.score.reported_score - best) <= window)
                        .collect();
                    let mut idx = 0usize;
                    pose_records.retain(|_| {
                        let k = keep[idx];
                        idx += 1;
                        k
                    });
                    if !pose_refinements.is_empty() {
                        let mut idx = 0usize;
                        pose_refinements.retain(|_| {
                            let k = keep[idx];
                            idx += 1;
                            k
                        });
                    }
                    if !candidate_poses.is_empty() {
                        let mut idx = 0usize;
                        candidate_poses.retain(|_| {
                            let k = keep[idx];
                            idx += 1;
                            k
                        });
                    }
                    let mut idx = 0usize;
                    empirical_scores.retain(|_| {
                        let k = keep[idx];
                        idx += 1;
                        k
                    });
                    for (i, rec) in pose_records.iter_mut().enumerate() {
                        rec.rank = i + 1;
                    }
                }
            }
            pose_records.truncate(db.limit);
            pose_refinements.truncate(db.limit);
            candidate_poses.truncate(db.limit);
            empirical_scores.truncate(db.limit);

            if db.is_dof() {
                if candidate_poses.len() != pose_records.len() {
                    return Err(exec_err(
                        "DOF pose store candidate pose count mismatch after ranking",
                    ));
                }
                let write_start = Instant::now();
                let fdmol_text = String::from_utf8(self.ligand_bytes.clone())
                    .map_err(|e| exec_err(format!("ligand fdmol is not UTF-8: {e}")))?;
                let pdbqt_bytes = self.ligand_pdbqt_bytes.as_deref().ok_or_else(|| {
                    exec_err("DOF pose store missing retained ligand PDBQT bytes")
                })?;
                let pdbqt_text = String::from_utf8(pdbqt_bytes.to_vec())
                    .map_err(|e| exec_err(format!("ligand PDBQT is not UTF-8: {e}")))?;
                let ligand_key = format!(
                    "{}:{}",
                    fd_chem::sha256_hex(&self.ligand_bytes),
                    self.ligand.provenance.input_sha256
                );
                let molecule = DofMoleculeRecord {
                    ligand_key,
                    molecule_id: self.ligand.provenance.molecule_id.clone(),
                    fdmol_text,
                    pdbqt_text,
                    atom_count: u32::try_from(self.ligand.atoms.len())
                        .map_err(|_| exec_err("ligand atom count exceeds u32"))?,
                    active_torsion_count: u32::try_from(self.ligand.active_torsion_count)
                        .map_err(|_| exec_err("ligand torsion count exceeds u32"))?,
                };
                let mut poses = Vec::with_capacity(pose_records.len());
                for ((rec, pose), emp) in pose_records
                    .iter()
                    .zip(candidate_poses.iter())
                    .zip(empirical_scores.iter())
                {
                    let q = pose.orientation.canonicalize();
                    poses.push(DofPoseRecord {
                        rank: u32::try_from(rec.rank)
                            .map_err(|_| exec_err("pose rank exceeds u32"))?,
                        reported_score: rec.score.reported_score,
                        vina_inter: rec.score.intermolecular,
                        vina_intra: rec.score.intramolecular,
                        empirical_score: *emp,
                        rmsd_from_best: rec.rmsd_from_best,
                        tx: pose.translation.x as f32,
                        ty: pose.translation.y as f32,
                        tz: pose.translation.z as f32,
                        qx: q.x() as f32,
                        qy: q.y() as f32,
                        qz: q.z() as f32,
                        qw: q.w() as f32,
                        torsions: pose.torsions.iter().map(|&v| v as f32).collect(),
                    });
                }
                let modes_written = poses.len();
                let best_reported_score = pose_records[0].score.reported_score;
                db.store_dof(DofTaskPayload {
                    molecule,
                    poses,
                    seed: cfg.seed,
                    backend: cfg.backend.as_str(),
                    optimizer: cfg.optimizer.as_str(),
                })?;
                let write_ms = write_start.elapsed().as_secs_f64() * 1000.0;
                return Ok(DockSummary {
                    modes_written,
                    best_reported_score,
                    best_grid_reported_score,
                    refine_direct,
                    refine_direct_ms,
                    direct_refine_evaluations,
                    empirical_evaluations: empirical_stage.get().map_or(0, |e| e.evaluations),
                    empirical_ms: empirical_stage.get().map_or(0.0, |e| e.ms),
                    total_evaluations: acc_total_evals,
                    total_ms: total_ms(write_ms, refine_direct_ms),
                    ensemble_poses: Vec::new(),
                    cuda: cuda_exec,
                });
            }
        }
        let write_start = Instant::now();
        let (pdbqt_text, sdf_text, tsv_text) = FinishStageTimings::measure(
            &mut spend.profile,
            |p| &mut p.artifact_format,
            || {
                let (pdbqt_text, sdf_text) = (
                    format_poses_pdbqt(&self.ligand, &pose_records, &out_meta).map_err(exec_err)?,
                    format_poses_sdf(&self.ligand, &pose_records, &out_meta).map_err(exec_err)?,
                );
                let tsv_text = format_scores_tsv_with_refinement(
                    &pose_records,
                    (refine_direct != RefineDirectMode::None)
                        .then_some(pose_refinements.as_slice()),
                    cfg.optimizer.as_str(),
                )
                .map_err(exec_err)?;

                Ok::<_, (u8, String)>((pdbqt_text, sdf_text, tsv_text))
            },
        )?;

        let (art_pdbqt, art_sdf, art_tsv) = FinishStageTimings::measure(
            &mut spend.profile,
            |p| &mut p.artifact_publish_hash,
            || {
                let art_pdbqt = self.emit_text(out_dir, "poses.pdbqt", "pdbqt", pdbqt_text)?;
                let art_sdf = self.emit_text(out_dir, "poses.sdf", "sdf", sdf_text)?;
                let art_tsv = self.emit_text(out_dir, "scores.tsv", "tsv", tsv_text)?;
                Ok::<_, (u8, String)>((art_pdbqt, art_sdf, art_tsv))
            },
        )?;
        let write_ms = write_start.elapsed().as_secs_f64() * 1000.0;

        let effort = EffortSummary {
            chains_requested: acc.chains_requested,
            chains_completed: acc.chains_initialized,
            mc_proposals_requested: requested_proposals_for(
                cfg.search_strategy,
                cfg.exhaustiveness,
                self.resolved_mc_steps,
            ),
            mc_proposals_completed: acc.proposals_attempted,
            total_evaluations: acc_total_evals,
            energy_only_evaluations: acc.total_energy_only_evaluations,
            total_local_solves,
            converged_local_solves,
            truncated_local_solves,
            failed_local_solves,
            feasible_candidates_observed: search_feasible_observed,
            num_modes_requested: cfg.num_modes,
            num_modes_written: pose_records.len(),
        };
        let manifest = FinishStageTimings::measure(
            &mut spend.profile,
            |p| &mut p.run_manifest,
            || {
                let manifest = manifest_input(
                    RunStatus::Completed,
                    0,
                    effort,
                    direct_refine_evaluations,
                    filter_counts,
                    refine_direct_ms,
                    write_ms,
                    pose_records,
                    pose_refinements,
                    vec![art_pdbqt, art_sdf, art_tsv],
                    (cfg.opt_ins.search_evaluation_budget.is_some()
                        && search.stop_reason == SearchStopReason::EvaluationBudgetExhausted)
                        .then(|| "search evaluation budget exhausted".to_owned()),
                );
                self.publish_manifest(out_dir, &manifest)?;
                Ok::<_, (u8, String)>(manifest)
            },
        )?;

        Ok(DockSummary {
            modes_written: manifest.poses.len(),
            best_reported_score: manifest.poses[0].score.reported_score,
            best_grid_reported_score,
            refine_direct,
            refine_direct_ms,
            direct_refine_evaluations,
            empirical_evaluations: empirical_stage.get().map_or(0, |e| e.evaluations),
            empirical_ms: empirical_stage.get().map_or(0.0, |e| e.ms),
            total_evaluations: acc_total_evals,
            total_ms: total_ms(write_ms, refine_direct_ms),
            ensemble_poses: match ensemble_poses {
                EnsemblePoses::Omit => Vec::new(),
                EnsemblePoses::Collect => manifest
                    .poses
                    .iter()
                    .enumerate()
                    .map(|(i, record)| EnsemblePose {
                        feasible: record.feasible,
                        search_objective: manifest
                            .pose_refinements
                            .get(i)
                            .map_or(record.score.search_objective, |r| r.search_score),
                        rank: record.rank,
                        reported_score: record.score.reported_score,
                        interaction_energy: record.score.intermolecular
                            + record.score.intramolecular,
                        intramolecular: record.score.intramolecular,
                        divisor: record.score.conformational_divisor,
                        heavy_coords: self
                            .heavy_indices
                            .iter()
                            .map(|&index| record.coords[index])
                            .collect(),
                    })
                    .collect(),
            },
            cuda: cuda_exec,
        })
    }

    fn refine_candidates_direct(
        &self,
        candidates: &[CandidatePose],
        mode: RefineDirectMode,
        torsion_acc: TorsionAccounting,
        rotor_weight: f64,
        spend: &mut RefinementSpend,
    ) -> Result<DirectRefineOutcome, (u8, String)> {
        let direct_evaluator = CpuDirectEvaluator::new(&self.system, &self.heavy_indices);
        let result = self.refine_candidates_direct_with(
            &direct_evaluator,
            &direct_evaluator.observed_evaluations,
            candidates,
            mode,
            torsion_acc,
            rotor_weight,
        );
        spend.direct_evaluations = direct_evaluator.observed_evaluations.get();
        result
    }

    fn refine_candidates_direct_with(
        &self,
        direct_evaluator: &impl PoseSearchEvaluator,
        calls: &Cell<usize>,
        candidates: &[CandidatePose],
        mode: RefineDirectMode,
        torsion_acc: TorsionAccounting,
        rotor_weight: f64,
    ) -> Result<DirectRefineOutcome, (u8, String)> {
        let best_grid_intra = candidates[0].energy.intramolecular;
        let best_grid_score = report_score(
            &candidates[0].energy.breakdown(EvaluationMode::Grid),
            ReportingMode::Docking {
                best_pose_intra_energy: best_grid_intra,
            },
            torsion_acc,
            rotor_weight,
        )
        .map_err(exec_err)?;

        let direct_eval_cap = self
            .resolved_local_evals
            .min(MAX_DIRECT_REFINE_EVALS_PER_POSE);
        let mut refined = Vec::with_capacity(candidates.len());
        let mut filter_counts = RestraintFilterCounts::default();
        let required = if self.cfg.opt_ins.require_restraints {
            Some(
                self.restraint_set
                    .as_ref()
                    .filter(|set| !set.is_empty())
                    .ok_or_else(|| usage_err("--require-restraints needs resolved windows"))?,
            )
        } else {
            None
        };
        // Strict canonical results rank only poses whose final coordinates
        // also pass the shared geometry validator (finite, no steric clash).
        let strict = self.cfg.opt_ins.canonical_results;
        let bonds: Vec<(usize, usize)> = if strict {
            self.ligand
                .bonds
                .iter()
                .map(|b| (b.atom_a, b.atom_b))
                .collect()
        } else {
            Vec::new()
        };
        let geometry_config = fd_optim::rmsd::GeometryCheckConfig::default();

        for cand in candidates {
            let grid_score = report_score(
                &cand.energy.breakdown(EvaluationMode::Grid),
                ReportingMode::Docking {
                    best_pose_intra_energy: best_grid_intra,
                },
                torsion_acc,
                rotor_weight,
            )
            .map_err(exec_err)?;

            let base_eval = direct_evaluator.evaluate_pose(&cand.pose).map_err(|e| {
                exec_err(format!(
                    "direct evaluation failed for candidate {}: {e}",
                    cand.candidate_id
                ))
            })?;
            let base_heavy = extract_checked_heavy_coords(
                &base_eval.atom_coords,
                &self.heavy_indices,
                self.ligand.atoms.len(),
            )?;
            let base_violation = self.search_cfg.search_box.max_violation(&base_heavy);
            let base_feasible =
                base_violation <= self.search_cfg.search_box.feasibility_tolerance_angstrom;

            let direct_pre_score = base_eval.energy.search_objective;
            let minimized = if mode == RefineDirectMode::Minimize {
                self.try_minimize_candidate_direct(
                    direct_evaluator,
                    &cand.pose,
                    direct_pre_score,
                    base_violation,
                    base_feasible,
                    direct_eval_cap,
                )
            } else {
                None
            };
            // A guided start is not a released pose. Never use the usual fallback
            // or let a rejected pose take a cluster slot or set the energy reference.
            if let Some(set) = required {
                let Some(state) = &minimized else {
                    filter_counts.release_rejected += 1;
                    continue;
                };
                if !set
                    .all_satisfied(&self.system, &state.atom_coords)
                    .map_err(exec_err)?
                {
                    filter_counts.outside_windows += 1;
                    continue;
                }
                filter_counts.inside_windows += 1;
                if !state.feasible {
                    continue;
                }
            }
            let (final_state, refinement_rmsd_delta_angstrom) = match minimized {
                Some(state) => {
                    let rmsd = direct_rmsd(&base_heavy, &state.heavy_coords).map_err(exec_err)?;
                    (state, rmsd)
                }
                None => (
                    RefinedPoseState {
                        pose: cand.pose.clone(),
                        atom_coords: base_eval.atom_coords,
                        heavy_coords: base_heavy,
                        max_box_violation: base_violation,
                        feasible: base_feasible,
                        direct_energy: base_eval.energy,
                    },
                    0.0,
                ),
            };

            let direct_breakdown = final_state.direct_energy.breakdown(EvaluationMode::Direct);
            let rank_energy = direct_breakdown.search_objective;
            let rank_eligible = if strict {
                final_state.feasible
                    && validate_geometry(
                        &final_state.atom_coords,
                        None,
                        &bonds,
                        None,
                        &geometry_config,
                    )
                    .map_err(|e| exec_err(e.to_string()))?
                    .feasible()
            } else {
                final_state.feasible
            };
            refined.push(RefinedCandidate {
                candidate_id: cand.candidate_id as usize,
                chain_id: cand.chain_id,
                proposal_index: cand.proposal_index,
                pose: final_state.pose,
                atom_coords: final_state.atom_coords,
                heavy_coords: final_state.heavy_coords,
                max_box_violation: final_state.max_box_violation,
                feasible: final_state.feasible,
                rank_eligible,
                grid_score,
                direct_pre_score,
                refinement_rmsd_delta_angstrom,
                direct_breakdown,
                rank_energy,
            });
        }

        // Feasibility precedes the selected direct scorer’s ranking key. Both
        // modes share the finalization selection; rescore only reorders
        // (infeasible poses stay, after feasible ones), minimize additionally
        // reclusters on post-minimization heavy coordinates.
        let target_modes = self.search_cfg.num_modes;
        if !refined.is_empty() {
            let poses: Vec<RankedPose<'_>> = refined
                .iter()
                .map(|r| RankedPose {
                    score: r.rank_energy,
                    feasible: r.rank_eligible,
                    coords: &r.heavy_coords,
                    tie: (r.chain_id, r.proposal_index, r.candidate_id as u64),
                })
                .collect();
            let selection = if mode == RefineDirectMode::Minimize {
                let recluster = ArchiveReclusterSpec {
                    metric: match &self.search_cfg.rmsd_metric {
                        RmsdMetric::DirectAtomOrder => ReclusterMetric::DirectRmsd,
                        RmsdMetric::SymmetryAware(group) => {
                            ReclusterMetric::SymmetryRmsd(group.clone())
                        }
                    },
                    rmsd_cutoff_angstrom: self.search_cfg.final_clustering().rmsd_cutoff,
                    max_modes: target_modes,
                    energy_window: self.search_cfg.energy_window,
                };
                select_ranked_poses(
                    &poses,
                    target_modes,
                    Some(&recluster),
                    if strict {
                        InfeasiblePool::StrictFeasible
                    } else {
                        InfeasiblePool::FeasibleOnly
                    },
                )
            } else {
                let pool = if strict {
                    InfeasiblePool::StrictFeasible
                } else {
                    InfeasiblePool::FeasibleFirst
                };
                select_ranked_poses(&poses, poses.len(), None, pool)
            }
            .map_err(exec_err)?;
            refined = selection
                .indices
                .iter()
                .map(|&i| refined[i].clone())
                .collect();
        }

        if refined.is_empty() {
            return Ok(DirectRefineOutcome {
                filter_counts,
                pose_records: Vec::new(),
                pose_refinements: Vec::new(),
                poses: Vec::new(),
                direct_evaluations: calls.get(),
                best_grid_reported_score: best_grid_score.reported_score,
            });
        }

        let best_direct_intra = refined[0].direct_breakdown.intramolecular;
        let mut pose_records = Vec::with_capacity(refined.len());
        let mut pose_refinements = Vec::with_capacity(refined.len());
        for (idx, item) in refined.iter().enumerate() {
            let direct_score = report_score(
                &item.direct_breakdown,
                ReportingMode::Docking {
                    best_pose_intra_energy: best_direct_intra,
                },
                torsion_acc,
                rotor_weight,
            )
            .map_err(exec_err)?;
            let rmsd_from_best = if idx == 0 {
                0.0
            } else {
                compute_rmsd(
                    &refined[0].heavy_coords,
                    &item.heavy_coords,
                    &self.search_cfg.rmsd_metric,
                )
                .map_err(exec_err)?
                .rmsd_angstrom
            };
            pose_records.push(PoseOutputRecord {
                rank: idx + 1,
                candidate_id: item.candidate_id,
                chain_id: item.chain_id,
                proposal_index: item.proposal_index,
                coords: item.atom_coords.clone(),
                score: direct_score,
                rmsd_from_best,
                max_box_violation: item.max_box_violation,
                feasible: item.feasible,
            });
            pose_refinements.push(PoseRefinementRecord {
                direct_intermolecular: direct_score.intermolecular,
                direct_intramolecular: direct_score.intramolecular,
                direct_reported_score: direct_score.reported_score,
                grid_intermolecular: item.grid_score.intermolecular,
                grid_intramolecular: item.grid_score.intramolecular,
                grid_reported_score: item.grid_score.reported_score,
                search_score: item.grid_score.search_objective,
                direct_pre_score: item.direct_pre_score,
                direct_post_score: direct_score.search_objective,
                energy_delta: direct_score.search_objective - item.direct_pre_score,
                refinement_rmsd_delta_angstrom: item.refinement_rmsd_delta_angstrom,
            });
        }

        let poses = if self.cfg.opt_ins.pose_ranking.refines_poses()
            || self.cfg.opt_ins.pb_clash_polish
            || self.db_capture.as_ref().is_some_and(|db| db.is_dof())
        {
            refined.into_iter().map(|item| item.pose).collect()
        } else {
            Vec::new()
        };

        Ok(DirectRefineOutcome {
            filter_counts,
            pose_records,
            pose_refinements,
            poses,
            direct_evaluations: calls.get(),
            best_grid_reported_score: best_grid_score.reported_score,
        })
    }

    fn try_minimize_candidate_direct(
        &self,
        direct_evaluator: &impl PoseSearchEvaluator,
        start_pose: &Pose,
        base_search_objective: f64,
        base_violation: f64,
        base_feasible: bool,
        direct_eval_cap: usize,
    ) -> Option<RefinedPoseState> {
        let mut opt_cfg = self.search_cfg.local_opt.clone();
        opt_cfg.max_evaluations = direct_eval_cap;
        opt_cfg.max_iterations = opt_cfg.max_iterations.min(direct_eval_cap);
        let outcome =
            optimize_pose_local(direct_evaluator, start_pose, &opt_cfg, direct_eval_cap).ok()?;
        if !outcome.termination.is_eligible() || !outcome.energy.is_finite() {
            return None;
        }
        if outcome.pose.validate().is_err()
            || outcome.pose.torsions.len() != self.system.kinematics.joints().len()
        {
            return None;
        }
        // Re-evaluate the wrapped pose in exact direct mode so coordinates and
        // energy match the serialized conformation and reject singularities.
        let checked_eval = direct_evaluator.evaluate_pose(&outcome.pose).ok()?;
        if !checked_eval.energy.is_finite() {
            return None;
        }
        let heavy = extract_checked_heavy_coords(
            &checked_eval.atom_coords,
            &self.heavy_indices,
            self.ligand.atoms.len(),
        )
        .ok()?;
        let violation = self.search_cfg.search_box.max_violation(&heavy);
        if !violation.is_finite() {
            return None;
        }
        let tol = self.search_cfg.search_box.feasibility_tolerance_angstrom;
        let feasible = violation <= tol;
        if (base_feasible && !feasible) || (!base_feasible && violation > base_violation) {
            return None;
        }
        if checked_eval.energy.search_objective > base_search_objective {
            return None;
        }
        Some(RefinedPoseState {
            pose: outcome.pose,
            atom_coords: checked_eval.atom_coords,
            heavy_coords: heavy,
            max_box_violation: violation,
            feasible,
            direct_energy: checked_eval.energy,
        })
    }
}

struct EmpiricalPoseSearchAdapter<'a> {
    eval: &'a fd_scoring::empirical::PreparedEmpiricalPoseEvaluator<'a>,
    heavy_indices: &'a [usize],
    scratch: RefCell<fd_scoring::empirical::EmpiricalPoseEvalScratch>,
    /// Scorer calls made through the optimizer, for stage accounting.
    evaluations: Cell<usize>,
}

impl<'a> PoseSearchEvaluator for EmpiricalPoseSearchAdapter<'a> {
    fn active_torsions(&self) -> usize {
        self.eval.system().kinematics.joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy_indices
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.evaluations
            .set(self.evaluations.get().saturating_add(1));
        let shifted = fd_cli::cpu_runtime::shift_pose_to_kinematics(self.eval.system(), pose);
        let mut scratch = self.scratch.borrow_mut();
        let out = self
            .eval
            .evaluate_pose_with_scratch(&shifted, &mut scratch)?;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: out.direct_breakdown.intermolecular,
                intramolecular: out.direct_breakdown.intramolecular,
                box_penalty: out.direct_breakdown.box_penalty,
                constraint_penalty: out.direct_breakdown.constraint_penalty,
                search_objective: out.total_objective,
            },
            atom_coords: out.atom_coords,
            param_gradient: out.param_gradient,
        })
    }
}

struct PbClashPolishAdapter<'a> {
    eval: &'a fd_scoring::empirical::PreparedPbClashPolishEvaluator<'a>,
    heavy_indices: &'a [usize],
    scratch: RefCell<fd_scoring::empirical::EmpiricalPoseEvalScratch>,
    /// Scorer calls made through the optimizer, for stage accounting.
    evaluations: Cell<usize>,
}

impl<'a> PoseSearchEvaluator for PbClashPolishAdapter<'a> {
    fn active_torsions(&self) -> usize {
        self.eval.system().kinematics.joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy_indices
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.evaluations
            .set(self.evaluations.get().saturating_add(1));
        let shifted = fd_cli::cpu_runtime::shift_pose_to_kinematics(self.eval.system(), pose);
        let mut scratch = self.scratch.borrow_mut();
        let out = self
            .eval
            .evaluate_pose_with_scratch(&shifted, &mut scratch)?;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: out.direct_breakdown.intermolecular,
                intramolecular: out.direct_breakdown.intramolecular,
                box_penalty: out.direct_breakdown.box_penalty,
                constraint_penalty: out.direct_breakdown.constraint_penalty,
                search_objective: out.total_objective,
            },
            atom_coords: out.atom_coords,
            param_gradient: out.param_gradient,
        })
    }
}

struct RefinedPoseState {
    pose: Pose,
    atom_coords: Vec<Vec3>,
    heavy_coords: Vec<Vec3>,
    max_box_violation: f64,
    feasible: bool,
    direct_energy: PoseEnergy,
}

#[derive(Clone)]
struct RefinedCandidate {
    candidate_id: usize,
    chain_id: usize,
    proposal_index: usize,
    pose: Pose,
    atom_coords: Vec<Vec3>,
    heavy_coords: Vec<Vec3>,
    max_box_violation: f64,
    feasible: bool,
    grid_score: ReportedScore,
    direct_pre_score: f64,
    refinement_rmsd_delta_angstrom: f64,
    direct_breakdown: EnergyBreakdown,
    rank_energy: f64,
    /// Selection eligibility: `feasible`, plus geometry validity when strict.
    rank_eligible: bool,
}

struct DirectRefineOutcome {
    filter_counts: RestraintFilterCounts,
    pose_records: Vec<PoseOutputRecord>,
    pose_refinements: Vec<PoseRefinementRecord>,
    poses: Vec<Pose>,
    direct_evaluations: usize,
    best_grid_reported_score: f64,
}

fn extract_checked_heavy_coords(
    atom_coords: &[Vec3],
    heavy_indices: &[usize],
    expected_atom_count: usize,
) -> Result<Vec<Vec3>, (u8, String)> {
    if atom_coords.len() != expected_atom_count {
        return Err(exec_err(format!(
            "pose coordinate count {} does not match ligand atom count {expected_atom_count}",
            atom_coords.len()
        )));
    }
    if !atom_coords.iter().all(|c| c.is_finite()) {
        return Err(exec_err("pose contains non-finite atom coordinates"));
    }
    let mut heavy = Vec::with_capacity(heavy_indices.len());
    for &idx in heavy_indices {
        let pos = atom_coords
            .get(idx)
            .copied()
            .ok_or_else(|| exec_err("heavy-atom index out of range"))?;
        heavy.push(pos);
    }
    Ok(heavy)
}

/// WS17: run `validate_pose_geometry` over every written pose. `None` without poses.
fn pose_geometry_summary(
    ligand: &PreparedMolecule,
    poses: &[PoseOutputRecord],
) -> Option<PoseGeometrySummary> {
    if poses.is_empty() {
        return None;
    }
    let reference: Vec<Vec3> = ligand
        .atoms
        .iter()
        .map(|a| a.raw.position_angstrom)
        .collect();
    let bonds: Vec<(usize, usize)> = ligand.bonds.iter().map(|b| (b.atom_a, b.atom_b)).collect();
    let config = GeometryCheckConfig::default();
    let mut summary = PoseGeometrySummary {
        poses_checked: poses.len(),
        poses_valid: 0,
        all_finite: true,
        min_pair_distance_angstrom: None,
        max_bond_deviation_angstrom: None,
        violation_count: 0,
        min_interatomic_distance_angstrom: config.min_interatomic_distance.unwrap_or(0.0),
        bond_length_tolerance_angstrom: config.bond_length_tolerance,
    };
    let fold = |acc: Option<f64>, v: Option<f64>, pick: fn(f64, f64) -> f64| match (acc, v) {
        (Some(a), Some(b)) => Some(pick(a, b)),
        (a, b) => a.or(b),
    };
    for pose in poses {
        match validate_pose_geometry(None, &pose.coords, Some(&reference), &bonds, None, &config) {
            Ok(report) => {
                summary.poses_valid += usize::from(report.valid);
                summary.all_finite &= report.all_finite;
                summary.violation_count += report.violations.len();
                summary.min_pair_distance_angstrom = fold(
                    summary.min_pair_distance_angstrom,
                    report.min_heavy_distance_angstrom,
                    f64::min,
                );
                summary.max_bond_deviation_angstrom = fold(
                    summary.max_bond_deviation_angstrom,
                    report.max_bond_deviation_angstrom,
                    f64::max,
                );
            }
            Err(_) => {
                summary.all_finite = false;
                summary.violation_count += 1;
            }
        }
    }
    Some(summary)
}

fn build_grid_pose_records_with<I>(
    mut candidates: I,
    torsion_acc: TorsionAccounting,
    rotor_weight: f64,
    rmsd_metric: &RmsdMetric,
    mut take_coords: impl FnMut(&mut I::Item) -> Vec<Vec3>,
) -> Result<Vec<PoseOutputRecord>, (u8, String)>
where
    I: ExactSizeIterator,
    I::Item: std::borrow::Borrow<CandidatePose>,
{
    let mut pose_records = Vec::with_capacity(candidates.len());
    let Some(mut best) = candidates.next() else {
        return Ok(pose_records);
    };
    let best_coords = take_coords(&mut best);
    let best_ref: &CandidatePose = std::borrow::Borrow::borrow(&best);
    let best_intra = best_ref.energy.intramolecular;
    let mut push_record =
        |idx: usize, cand: &CandidatePose, coords: Vec<Vec3>| -> Result<(), (u8, String)> {
            let breakdown = cand.energy.breakdown(EvaluationMode::Grid);
            let reported = report_score(
                &breakdown,
                ReportingMode::Docking {
                    best_pose_intra_energy: best_intra,
                },
                torsion_acc,
                rotor_weight,
            )
            .map_err(exec_err)?;
            let rmsd_from_best = if idx == 0 {
                0.0
            } else {
                compute_rmsd(&best_ref.heavy_coords, &cand.heavy_coords, rmsd_metric)
                    .map_err(exec_err)?
                    .rmsd_angstrom
            };
            pose_records.push(PoseOutputRecord {
                rank: idx + 1,
                candidate_id: cand.candidate_id as usize,
                chain_id: cand.chain_id,
                proposal_index: cand.proposal_index,
                coords,
                score: reported,
                rmsd_from_best,
                max_box_violation: cand.max_box_violation_angstrom,
                feasible: cand.feasible,
            });
            Ok(())
        };
    push_record(0, best_ref, best_coords)?;
    for (offset, mut cand) in candidates.enumerate() {
        let coords = take_coords(&mut cand);
        push_record(offset + 1, std::borrow::Borrow::borrow(&cand), coords)?;
    }
    Ok(pose_records)
}

fn build_grid_pose_records(
    candidates: &[CandidatePose],
    torsion_acc: TorsionAccounting,
    rotor_weight: f64,
    rmsd_metric: &RmsdMetric,
) -> Result<Vec<PoseOutputRecord>, (u8, String)> {
    build_grid_pose_records_with(
        candidates.iter(),
        torsion_acc,
        rotor_weight,
        rmsd_metric,
        |cand| cand.atom_coords.clone(),
    )
}

fn build_grid_pose_records_owned(
    candidates: Vec<CandidatePose>,
    torsion_acc: TorsionAccounting,
    rotor_weight: f64,
    rmsd_metric: &RmsdMetric,
) -> Result<Vec<PoseOutputRecord>, (u8, String)> {
    build_grid_pose_records_with(
        candidates.into_iter(),
        torsion_acc,
        rotor_weight,
        rmsd_metric,
        |cand| std::mem::take(&mut cand.atom_coords),
    )
}

impl DockGrid {
    /// Build the full 19-type receptor grid (for heterogeneous `screen` caching)
    /// or direct device construction with `CudaSession::build_grid_on_device`.
    pub(crate) fn build(
        prepared: &PreparedDock,
        session: Option<&CudaSession>,
    ) -> Result<Self, (u8, String)> {
        Self::build_for_screen(prepared, session).map_err(GridBuildError::into_cli)
    }

    pub(crate) fn build_for_screen(
        prepared: &PreparedDock,
        session: Option<&CudaSession>,
    ) -> Result<Self, GridBuildError> {
        Self::build_internal(prepared, session, false, MULTISEED_DEVICE_BUDGET_BYTES)
    }

    /// Build only the active ligand XS probe types on CPU (or all 19 types on CUDA).
    pub(crate) fn build_for_dock(
        prepared: &PreparedDock,
        session: Option<&CudaSession>,
    ) -> Result<Self, (u8, String)> {
        Self::build_internal(prepared, session, true, MULTISEED_DEVICE_BUDGET_BYTES)
            .map_err(GridBuildError::into_cli)
    }

    fn build_internal(
        prepared: &PreparedDock,
        session: Option<&CudaSession>,
        ligand_types_only_on_cpu: bool,
        _device_budget_bytes: u64,
    ) -> Result<Self, GridBuildError> {
        let cfg = &prepared.cfg;
        let start = Instant::now();
        match session {
            None => {
                let grid = if ligand_types_only_on_cpu {
                    ReceptorGrid::build_for_ligand_types(
                        &prepared.system,
                        &prepared.receptor.provenance.input_sha256,
                        &prepared.receptor.provenance.typing_policy,
                        cfg.spacing,
                        cfg.scoring.profile(),
                        cfg.cpu_budget.threads,
                    )
                } else {
                    ReceptorGrid::build_with_profile_and_types(
                        &prepared.system,
                        &prepared.receptor.provenance.input_sha256,
                        &prepared.receptor.provenance.typing_policy,
                        cfg.spacing,
                        cfg.scoring.profile(),
                        ALL_XS_TYPES_MASK,
                        cfg.cpu_budget.threads,
                    )
                }
                .map_err(|e| exec_err(format!("grid build failed: {e}")))?;
                let nodes = grid.node_counts();
                Ok(Self {
                    data: GridData::Cpu(grid),
                    nodes,
                    charge: GridCharge {
                        build_ms: start.elapsed().as_secs_f64() * 1000.0,
                        ..GridCharge::default()
                    },
                })
            }
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Some(session) if cfg.cooperative() => {
                prepared.cooperative_bytes(_device_budget_bytes)?;
                let (pair, nodes, [hard, soft]) = fd_cli::cuda_runtime::build_cuda_steric_grid(
                    session,
                    &prepared.system,
                    cfg.spacing,
                )?;
                Ok(Self {
                    data: GridData::Cooperative(Box::new(pair)),
                    nodes,
                    charge: GridCharge {
                        build_ms: start.elapsed().as_secs_f64() * 1000.,
                        htod_ms: hard.htod_ms + soft.htod_ms,
                        kernel_ms: hard.kernel_ms + soft.kernel_ms,
                        dtoh_ms: hard.dtoh_ms + soft.dtoh_ms,
                    },
                })
            }
            Some(session) => {
                let (gpu_grid, nodes, timing) = if cfg.opt_ins.steric_control {
                    if cfg.search_execution() != crate::manifest::RESIDENT_MC_EXECUTION
                        || cfg.scoring != ScoringKind::Vina
                        || cfg.opt_ins.search_evaluation_budget.is_none()
                    {
                        return Err(usage_err(format!(
                            "{STERIC_CONTROL} requires counted Vina resident MC"
                        ))
                        .into());
                    }
                    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
                    return Err(usage_err("projected CUDA control requires 64-bit Linux").into());
                    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
                    fd_cli::cuda_runtime::build_box_clamped_vina_grid(
                        session,
                        &prepared.system,
                        cfg.spacing,
                    )?
                } else {
                    build_cuda_grid_checked(
                        session,
                        &prepared.system,
                        cfg.spacing,
                        cfg.scoring.profile(),
                    )?
                };
                Ok(Self {
                    data: GridData::Gpu(gpu_grid),
                    nodes,
                    charge: GridCharge {
                        build_ms: start.elapsed().as_secs_f64() * 1000.0,
                        htod_ms: timing.htod_ms,
                        kernel_ms: timing.kernel_ms,
                        dtoh_ms: timing.dtoh_ms,
                    },
                })
            }
        }
    }
}

/// Entry point for `ferrumdock dock`.
pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let ad4 = args
        .windows(2)
        .any(|w| w[0] == "--scoring" && w[1] == "ad4");
    let pockets = pockets::requested(args);
    let ensemble = crate::ensemble_dock::requested(args);
    if (ad4 || ensemble)
        && args
            .iter()
            .any(|s| matches!(s.as_str(), "--energy-window" | "--rmsd-cutoff"))
    {
        return Err(usage_err("--energy-window and --rmsd-cutoff are unsupported for AD4 and conformer/receptor ensemble docking"));
    }
    if ad4 || pockets || ensemble {
        if args
            .windows(2)
            .any(|w| w[0] == "--policy-preset" && w[1] == STERIC_COOPERATIVE_V1)
        {
            return Err(usage_err(format!(
                "{STERIC_COOPERATIVE_V1} requires one prepared Vina pair and one pocket"
            )));
        }
        if let Some(flag) = args.iter().find(|arg| {
            matches!(
                arg.as_str(),
                steric_cooperative::LINEAGE_FLAG
                    | steric_cooperative::HARD_POSES_FLAG
                    | candidate_audit::WORK_FLAG
                    | STERIC_CONTROL
                    | STERIC_RE8_FLAG
            )
        }) {
            return Err(usage_err(format!(
                "{flag} requires one prepared Vina pair and one pocket"
            )));
        }
        if args.iter().any(|arg| arg == SEARCH_EVALUATION_BUDGET_FLAG) {
            return Err(usage_err(format!(
                "{SEARCH_EVALUATION_BUDGET_FLAG} supports only single-pair Vina or Vinardo dock"
            )));
        }
    }
    if ad4 {
        return ad4_search::run(args);
    }
    if let Some(mode) = args.iter().find(|arg| {
        matches!(
            arg.as_str(),
            "--resident-csa"
                | "--resident-lga"
                | "--require-restraints"
                | candidate_audit::FLAG
                | candidate_audit::FINAL_BANK_FLAG
        )
    }) {
        if pockets || ensemble {
            return Err(usage_err(format!(
                "{mode} requires one prepared receptor and ligand"
            )));
        }
    }
    if pockets {
        return pockets::run(args);
    }
    if ensemble {
        return crate::ensemble_dock::run(args);
    }
    let total_start = Instant::now();
    let (cfg, seeds, refine_direct, refine_selection) = parse_dock_args_full(args)?;
    if seeds.len() >= 2 {
        return run_multiseed_dock(total_start, cfg, seeds, refine_direct, refine_selection);
    }

    let out_dir = Path::new(&cfg.out_dir);
    check_output_dir_writable(out_dir, &RUN_ARTIFACTS, cfg.overwrite)
        .map_err(|e| usage_err(e.to_string()))?;

    // For CUDA, verify device/driver availability before reading large inputs or
    // building receptor grids, and never fall back to CPU on failure.
    let session = match cfg.backend {
        BackendKind::Cpu => None,
        BackendKind::Cuda => Some(CudaSession::new(cfg.device_ordinal).map_err(|err| {
            exec_err(format!(
                "CUDA backend initialization failed on device {}: {err} (CPU fallback is disabled)",
                cfg.device_ordinal
            ))
        })?),
    };

    if cfg.overwrite {
        remove_stale_artifacts(out_dir, &RUN_ARTIFACTS)?;
    }

    let prepared = PreparedDock::prepare(&cfg)?;
    if cfg.opt_ins.audit_resident_candidates {
        candidate_audit::header(&prepared).map_err(exec_err)?;
    }
    let device_budget = MULTISEED_DEVICE_BUDGET_BYTES;
    let grid = DockGrid::build_internal(&prepared, session.as_ref(), true, device_budget)
        .map_err(GridBuildError::into_cli)?;
    let run =
        prepared.search_with_device_budget(&grid, session.as_ref(), grid.charge, device_budget)?;
    let grid_build_ms = run.charge.build_ms;
    let grid_cache = "not-applicable";
    let summary = prepared.finish_nodes_with_refinement(
        grid.nodes(),
        run,
        grid_cache,
        TotalClock::Wall(total_start),
        refine_direct,
        refine_selection,
    )?;

    let stage_note = match summary.refine_direct {
        RefineDirectMode::None => "experimental grid baseline",
        RefineDirectMode::Rescore => "experimental grid search + CPU direct rescore",
        RefineDirectMode::Minimize => "experimental grid search + CPU direct LocalChart minimize",
    };
    println!(
        "FerrumDock {} docking completed ({stage_note}; analytic {} pair terms, not full Vina/GNINA parity)",
        cfg.backend.as_str().to_uppercase(),
        cfg.scoring.as_str()
    );
    println!("out_dir = {}", cfg.out_dir);
    println!("backend = {}", cfg.backend.as_str());
    println!("search_strategy = {}", cfg.strategy_id());
    println!("rmsd_metric = {}", cfg.rmsd_metric.as_str());
    println!("rmsd_metric_name = {}", prepared.rmsd_info.metric_name);
    println!("rmsd_metric_exact = {}", prepared.rmsd_info.exact);
    println!(
        "rmsd_automorphism_count = {}",
        prepared.rmsd_info.automorphism_count
    );
    if let Some(fallback) = prepared.rmsd_info.symmetry_fallback {
        println!("rmsd_symmetry_fallback = {fallback}");
    }
    println!("optimizer = {}", prepared.optimizer().as_str());
    println!("scoring = {}", cfg.scoring.as_str());
    if summary.refine_direct != RefineDirectMode::None {
        println!("refine_direct = {}", summary.refine_direct.as_str());
    }
    println!("seed = {}", cfg.seed);
    println!("budget_policy = {}", cfg.budget_policy());
    println!("mc_steps = {}", prepared.resolved_mc_steps());
    println!("local_evals = {}", prepared.resolved_local_evals());
    if let Some(budget) = cfg.opt_ins.search_evaluation_budget {
        println!("search_evaluation_budget = {budget}");
    }
    if cfg.backend == BackendKind::Cpu {
        println!("cpu_threads = {}", cfg.cpu_budget.threads);
    }
    println!("grid_build_ms = {grid_build_ms:.3}");
    if let Some(cuda) = &summary.cuda {
        println!(
            "cuda_device = {} ({}, CC {}.{}, driver {}, ptx={}, mapping={})",
            cuda.device_ordinal,
            cuda.device_name,
            cuda.compute_capability.0,
            cuda.compute_capability.1,
            cuda.driver_version,
            cuda.ptx_source,
            cuda.kernel_mapping
        );
        println!("cuda_mapping = {}", cuda.kernel_mapping);
        println!("gpu_grid_kernel_ms = {:.3}", cuda.grid_kernel_ms);
        println!("gpu_kernel_ms = {:.3}", cuda.kernel_ms);
    }
    println!("modes_written = {}", summary.modes_written);
    println!(
        "best_reported_score_kcal_mol = {:.6}",
        summary.best_reported_score
    );
    if let Some(best_grid) = summary.best_grid_reported_score {
        println!("best_grid_reported_score_kcal_mol = {:.6}", best_grid);
        println!(
            "direct_refine_evaluations = {}",
            summary.direct_refine_evaluations
        );
        println!("refine_direct_ms = {:.3}", summary.refine_direct_ms);
    }
    if summary.empirical_evaluations > 0 || summary.empirical_ms > 0.0 {
        println!("empirical_evaluations = {}", summary.empirical_evaluations);
        println!("empirical_ms = {:.3}", summary.empirical_ms);
    }
    println!("total_evaluations = {}", summary.total_evaluations);
    println!("total_ms = {:.3}", summary.total_ms);
    Ok(())
}

fn run_multiseed_dock(
    total_start: Instant,
    cfg: DockArgs,
    seeds: Vec<u64>,
    refine_direct: RefineDirectMode,
    refine_selection: Option<RefinementSelection>,
) -> Result<(), (u8, String)> {
    let out_dir = Path::new(&cfg.out_dir);
    let canonical = cfg.opt_ins.canonical_results;
    if canonical {
        if cfg.backend != BackendKind::Cpu {
            return Err(usage_err(
                "--result-schema v1 multi-seed supports only --backend cpu",
            ));
        }
        crate::result_dataset::check_canonical_multiseed(seeds.len(), cfg.num_modes, None)
            .map_err(usage_err)?;
    }
    check_output_dir_writable(out_dir, &MULTISEED_ARTIFACTS, cfg.overwrite)
        .map_err(|e| usage_err(e.to_string()))?;
    for &seed in &seeds {
        let seed_dir = out_dir.join("seeds").join(format!("seed_{seed}"));
        check_output_dir_writable(&seed_dir, &RUN_ARTIFACTS, cfg.overwrite)
            .map_err(|e| usage_err(e.to_string()))?;
    }

    let session = match cfg.backend {
        BackendKind::Cpu => None,
        BackendKind::Cuda => Some(CudaSession::new(cfg.device_ordinal).map_err(|err| {
            exec_err(format!(
                "CUDA backend initialization failed on device {}: {err} (CPU fallback is disabled)",
                cfg.device_ordinal
            ))
        })?),
    };

    let remove_previous_outputs = || -> Result<(), (u8, String)> {
        remove_stale_artifacts(out_dir, &MULTISEED_ARTIFACTS)?;
        for &seed in &seeds {
            let seed_dir = out_dir.join("seeds").join(format!("seed_{seed}"));
            remove_stale_artifacts(&seed_dir, &RUN_ARTIFACTS)?;
        }
        Ok(())
    };
    // Canonical runs keep previous outputs until the atom bound has passed.
    if cfg.overwrite && !canonical {
        remove_previous_outputs()?;
    }

    let mut prepared_seeds = Vec::with_capacity(seeds.len());
    let mut first_cfg = cfg.clone();
    first_cfg.seed = seeds[0];
    first_cfg.out_dir = out_dir
        .join("seeds")
        .join(format!("seed_{}", seeds[0]))
        .to_string_lossy()
        .into_owned();
    let base_prepared = PreparedDock::prepare(&first_cfg)?;
    if canonical {
        crate::result_dataset::check_canonical_multiseed(
            seeds.len(),
            cfg.num_modes,
            Some(base_prepared.ligand_atom_count()),
        )
        .map_err(usage_err)?;
        if cfg.overwrite {
            remove_previous_outputs()?;
        }
    }
    prepared_seeds.push(base_prepared);
    for &seed in &seeds[1..] {
        let seed_out_dir = out_dir
            .join("seeds")
            .join(format!("seed_{seed}"))
            .to_string_lossy()
            .into_owned();
        prepared_seeds.push(prepared_seeds[0].clone_for_seed(seed, seed_out_dir));
    }
    if canonical {
        for prepared in &mut prepared_seeds {
            prepared.manifest_capture = Some(std::sync::Mutex::new(None));
        }
    }

    // After request and chemistry admission, a failed shared CPU grid build is
    // a zero-work failure of every declared seed in canonical mode; legacy
    // multi-seed keeps its immediate error.
    let (grid, grid_failure) = match DockGrid::build_for_dock(&prepared_seeds[0], session.as_ref())
    {
        Ok(grid) => (Some(grid), None),
        Err(error) if canonical => (None, Some(error)),
        Err(error) => return Err(error),
    };
    let grid_build_ms = grid.as_ref().map_or(0.0, |g| g.charge.build_ms);
    let prep_refs: Vec<&PreparedDock> = prepared_seeds.iter().collect();
    let (run_outcomes, packed_launches) = match (&grid, grid_failure) {
        (Some(grid), _) => match (&grid.data, session.as_ref()) {
            (GridData::Cpu(cpu_grid), None) => {
                PreparedDock::search_homogeneous_batch_cpu(&prep_refs, cpu_grid, grid.charge)
            }
            (GridData::Gpu(gpu_grid), Some(cuda_session)) => {
                PreparedDock::search_homogeneous_batch_cuda(
                    &prep_refs,
                    gpu_grid,
                    cuda_session,
                    grid.charge,
                    MULTISEED_DEVICE_BUDGET_BYTES,
                )
            }
            _ => {
                return Err(exec_err(
                    "grid backend does not match the requested backend",
                ))
            }
        },
        (None, Some((exit_code, message))) => (
            per_task_batch_failures(
                exit_code,
                message,
                vec![0; prep_refs.len()],
                0.0,
                0.0,
                0.0,
                0.0,
            ),
            0,
        ),
        (None, None) => unreachable!("grid absent only after a recorded build failure"),
    };

    enum SeedRunOutcome {
        Completed(DockSummary),
        Failed {
            message: String,
            total_evaluations: usize,
            direct_evaluations: usize,
            evaluations_complete: bool,
            total_ms: f64,
            cuda_kernel_ms: f64,
        },
    }

    let mut outcomes = Vec::with_capacity(seeds.len());
    for (idx, (prepared, search_outcome)) in prepared_seeds.iter().zip(run_outcomes).enumerate() {
        let grid_cache = if idx == 0 {
            "not-applicable"
        } else {
            "shared-multiseed-grid"
        };
        let outcome = match search_outcome {
            Ok(search_run) => {
                let fallback_evals = search_run.total_evaluations();
                let fallback_ms =
                    prepared.prepare_ms() + search_run.charge_build_ms() + search_run.search_ms();
                let fallback_kernel_ms = search_run.cuda_kernel_ms();
                let mut spend = RefinementSpend::default();
                match prepared.finish_nodes_with_refinement_spend(
                    grid.as_ref()
                        .expect("a completed search implies a built grid")
                        .nodes(),
                    search_run,
                    grid_cache,
                    TotalClock::Phases,
                    refine_direct,
                    refine_selection,
                    EnsemblePoses::Collect,
                    &mut spend,
                ) {
                    Ok(summary) => SeedRunOutcome::Completed(summary),
                    Err((_, message)) => SeedRunOutcome::Failed {
                        message,
                        total_evaluations: fallback_evals,
                        direct_evaluations: spend.direct_evaluations,
                        evaluations_complete: true,
                        // Refinement and empirical work spent before the failure
                        // stays in the seed's phase total.
                        total_ms: fallback_ms + spend.ms + spend.empirical_ms,
                        cuda_kernel_ms: fallback_kernel_ms,
                    },
                }
            }
            Err(failure) => {
                let charge_ms = if idx == 0 { grid_build_ms } else { 0.0 };
                SeedRunOutcome::Failed {
                    message: failure.message,
                    total_evaluations: failure.total_evaluations,
                    direct_evaluations: 0,
                    evaluations_complete: failure.evaluations_complete,
                    total_ms: prepared.prepare_ms() + charge_ms + failure.search_ms,
                    cuda_kernel_ms: failure.cuda_kernel_ms,
                }
            }
        };
        outcomes.push(outcome);
    }

    let total_wall_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    let total_evals: usize = outcomes
        .iter()
        .map(|o| match o {
            SeedRunOutcome::Completed(s) => s.total_evaluations,
            SeedRunOutcome::Failed {
                total_evaluations, ..
            } => *total_evaluations,
        })
        .sum();
    let gpu_kernel_ms: f64 = outcomes
        .iter()
        .map(|o| match o {
            SeedRunOutcome::Completed(s) => s.cuda.as_ref().map_or(0.0, |c| c.kernel_ms),
            SeedRunOutcome::Failed { cuda_kernel_ms, .. } => *cuda_kernel_ms,
        })
        .sum();

    let completed_scores: Vec<(usize, f64)> = outcomes
        .iter()
        .enumerate()
        .filter_map(|(i, o)| match o {
            SeedRunOutcome::Completed(s) => Some((i, s.best_reported_score)),
            SeedRunOutcome::Failed { .. } => None,
        })
        .collect();
    let completed_count = completed_scores.len();
    let failed_count = outcomes.len() - completed_count;
    let status_str = if failed_count == 0 {
        "completed"
    } else if completed_count > 0 {
        "partial_failure"
    } else {
        "failed"
    };
    let best_pair = completed_scores
        .iter()
        .copied()
        .min_by(|(ia, sa), (ib, sb)| sa.total_cmp(sb).then_with(|| seeds[*ia].cmp(&seeds[*ib])));
    let best_seed = best_pair.map(|(i, _)| seeds[i]);
    let best_score = best_pair.map(|(_, s)| s);
    let mean_score = (!completed_scores.is_empty())
        .then(|| completed_scores.iter().map(|(_, s)| *s).sum::<f64>() / (completed_count as f64));

    let mut tsv = String::from(
        "seed\tstatus\tbest_reported_score\tmodes_written\ttotal_evaluations\ttotal_ms\tout_dir\n",
    );
    for (&seed, outcome) in seeds.iter().zip(&outcomes) {
        match outcome {
            SeedRunOutcome::Completed(summary) => tsv.push_str(&format!(
                "{seed}\tcompleted\t{:.6}\t{}\t{}\t{:.3}\tseeds/seed_{seed}\n",
                summary.best_reported_score,
                summary.modes_written,
                summary.total_evaluations,
                summary.total_ms,
            )),
            SeedRunOutcome::Failed {
                total_evaluations,
                total_ms,
                ..
            } => tsv.push_str(&format!(
                "{seed}\tfailed\t-\t0\t{total_evaluations}\t{total_ms:.3}\tseeds/seed_{seed}\n",
            )),
        }
    }
    write_atomic_artifact(out_dir, "multi_seed_summary.tsv", "tsv", tsv.as_bytes())
        .map_err(exec_err)?;

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!(
        "  \"schema_version\": {},\n",
        json_escape(MULTISEED_SCHEMA)
    ));
    json.push_str(&format!("  \"status\": {},\n", json_escape(status_str)));
    json.push_str(&format!(
        "  \"backend\": {},\n",
        json_escape(cfg.backend.as_str())
    ));
    if cfg.backend == BackendKind::Cpu {
        write_cpu_thread_budget(&mut json, "  ", cfg.cpu_budget);
    }
    let cuda_kernels_str = if cfg.backend == BackendKind::Cuda {
        CUDA_KERNELS
    } else {
        "none"
    };
    json.push_str(&format!(
        "  \"cuda_kernels\": {},\n",
        json_escape(cuda_kernels_str)
    ));
    if cfg.backend == BackendKind::Cuda {
        json.push_str(&format!(
            "  \"ptx_source\": {},\n",
            json_escape(CUDA_PTX_SOURCE)
        ));
    }
    let cuda_mapping_str = if cfg.backend == BackendKind::Cuda {
        if cfg.resident_population() {
            "thread-per-pose"
        } else if cfg.resident_mc {
            "warp-per-chain"
        } else {
            cfg.cuda_mapping.as_str()
        }
    } else {
        "none"
    };
    json.push_str(&format!(
        "  \"cuda_mapping\": {},\n",
        json_escape(cuda_mapping_str)
    ));
    json.push_str(&format!(
        "  \"search_execution\": {},\n",
        json_escape(cfg.search_execution())
    ));
    json.push_str(&format!(
        "  \"search_strategy\": {},\n",
        json_escape(cfg.search_strategy.strategy_id_str())
    ));
    if cfg.opt_ins.resident_lga {
        json.push_str(&format!(
            "  \"rng_policy\": {},\n",
            json_escape(cfg.rng_policy())
        ));
    }
    let rmsd_info = &prepared_seeds[0].rmsd_info;
    json.push_str(&format!(
        "  \"rmsd_metric\": {},\n",
        json_escape(cfg.rmsd_metric.as_str())
    ));
    json.push_str(&format!(
        "  \"rmsd_metric_name\": {},\n",
        json_escape(rmsd_info.metric_name)
    ));
    json.push_str(&format!("  \"rmsd_metric_exact\": {},\n", rmsd_info.exact));
    json.push_str(&format!(
        "  \"rmsd_automorphism_count\": {},\n",
        rmsd_info.automorphism_count
    ));
    if let Some(fallback) = rmsd_info.symmetry_fallback {
        json.push_str(&format!(
            "  \"rmsd_symmetry_fallback\": {},\n",
            json_escape(fallback)
        ));
    }
    json.push_str(&format!(
        "  \"optimizer\": {},\n",
        json_escape(prepared_seeds[0].optimizer().as_str())
    ));
    json.push_str(&format!(
        "  \"scoring_profile\": {},\n",
        json_escape(cfg.scoring.as_str())
    ));
    json.push_str(&format!(
        "  \"budget_policy\": {},\n",
        json_escape(cfg.budget_policy())
    ));
    json.push_str(&format!("  \"exhaustiveness\": {},\n", cfg.exhaustiveness));
    json.push_str(&format!(
        "  \"mc_steps\": {},\n",
        prepared_seeds[0].resolved_mc_steps()
    ));
    json.push_str(&format!(
        "  \"local_evals\": {},\n",
        prepared_seeds[0].resolved_local_evals()
    ));
    json.push_str(&format!("  \"packed_launches\": {packed_launches},\n"));
    json.push_str(&format!("  \"seeds_total\": {},\n", seeds.len()));
    json.push_str(&format!("  \"seeds_completed\": {completed_count},\n"));
    json.push_str(&format!("  \"seeds_failed\": {failed_count},\n"));
    match best_seed {
        Some(seed) => json.push_str(&format!("  \"best_seed\": {seed},\n")),
        None => json.push_str("  \"best_seed\": null,\n"),
    }
    match best_score {
        Some(score) => json.push_str(&format!("  \"best_reported_score\": {score:.6},\n")),
        None => json.push_str("  \"best_reported_score\": null,\n"),
    }
    match mean_score {
        Some(mean) => json.push_str(&format!("  \"mean_best_score\": {mean:.6},\n")),
        None => json.push_str("  \"mean_best_score\": null,\n"),
    }
    json.push_str(&format!("  \"grid_build_ms\": {:.3},\n", grid_build_ms));
    json.push_str(&format!("  \"gpu_kernel_ms\": {gpu_kernel_ms:.3},\n"));
    json.push_str(&format!("  \"total_evaluations\": {total_evals},\n"));
    if cfg.resident_population() {
        let complete = outcomes.iter().all(|outcome| {
            !matches!(
                outcome,
                SeedRunOutcome::Failed {
                    evaluations_complete: false,
                    ..
                }
            )
        });
        json.push_str(&format!("  \"evaluations_complete\": {complete},\n"));
    }
    json.push_str(&format!("  \"total_ms\": {total_wall_ms:.3},\n"));
    // WS13: pooled top-K across completed seeds, greedily diverse under the
    // run's RMSD metric. Ranked on the seed-independent interaction energy
    // (inter + intra); `pooled_reported_score` re-references it to the pooled
    // best pose's intramolecular energy, because each seed's own
    // `reported_score` is relative to that seed's best pose. Per-seed manifests
    // and `runs` are unchanged.
    let mut pooled: Vec<PooledPose> = outcomes
        .iter()
        .enumerate()
        .filter_map(|(i, o)| match o {
            SeedRunOutcome::Completed(summary) => Some((i, summary)),
            SeedRunOutcome::Failed { .. } => None,
        })
        .flat_map(|(seed_index, summary)| {
            summary.ensemble_poses.iter().map(move |pose| PooledPose {
                seed_index,
                pose: pose.clone(),
            })
        })
        .collect();
    let selection = cfg.opt_ins.pose_selection;
    filter_pooled_poses(&mut pooled, selection.energy_window_kcal_mol);
    let cutoff = selection
        .rmsd_cutoff_angstrom
        .unwrap_or(DEFAULT_RMSD_CUTOFF_ANGSTROM);
    let ensemble = cluster_top_k(
        &pooled,
        &ClusteringConfig {
            max_modes: cfg.num_modes,
            rmsd_cutoff: cutoff,
            metric: prepared_seeds[0].search_cfg.rmsd_metric.clone(),
            ..ClusteringConfig::default()
        },
    )
    .map_err(exec_err)?;
    if !selection.is_default() {
        json.push_str(&format!(
            "  \"pose_selection\": {},\n",
            selection.metadata_json()
        ));
    }
    let cutoff_text = if selection.is_default() {
        format!("{cutoff:.6}")
    } else {
        cutoff.to_string()
    };
    json.push_str(&format!(
        "  \"ensemble_rmsd_cutoff_angstrom\": {cutoff_text},\n  \"ensemble_poses\": [\n"
    ));
    for (i, entry) in ensemble.iter().enumerate() {
        let rmsd_from_best = if i == 0 {
            0.0
        } else {
            compute_rmsd(
                &ensemble[0].pose.heavy_coords,
                &entry.pose.heavy_coords,
                &prepared_seeds[0].search_cfg.rmsd_metric,
            )
            .map_err(exec_err)?
            .rmsd_angstrom
        };
        let seed = seeds[entry.seed_index];
        let comma = if i + 1 < ensemble.len() { "," } else { "" };
        let pooled_score =
            (entry.pose.interaction_energy - ensemble[0].pose.intramolecular) / entry.pose.divisor;
        json.push_str(&format!(
            "    {{\"ensemble_rank\": {}, \"seed\": {seed}, \"seed_rank\": {}, \"pooled_reported_score\": {:.6}, \"seed_reported_score\": {:.6}, \"rmsd_from_ensemble_best\": {:.6}, \"out_dir\": {}}}{comma}\n",
            i + 1,
            entry.pose.rank,
            pooled_score,
            entry.pose.reported_score,
            rmsd_from_best,
            json_escape(&format!("seeds/seed_{seed}")),
        ));
    }
    json.push_str("  ],\n");
    json.push_str("  \"runs\": [\n");
    for (i, (&seed, outcome)) in seeds.iter().zip(&outcomes).enumerate() {
        let seed_rel = format!("seeds/seed_{seed}");
        let comma = if i + 1 < seeds.len() { "," } else { "" };
        match outcome {
            SeedRunOutcome::Completed(summary) => {
                let completeness = if cfg.opt_ins.resident_lga {
                    ", \"evaluations_complete\": true"
                } else {
                    ""
                };
                // Additive, and only when the empirical stage ran, so default
                // rows are unchanged.
                let empirical = if summary.empirical_evaluations > 0 || summary.empirical_ms > 0.0 {
                    format!(
                        ", \"empirical_evaluations\": {}, \"empirical_ms\": {:.3}",
                        summary.empirical_evaluations, summary.empirical_ms
                    )
                } else {
                    String::new()
                };
                json.push_str(&format!(
                    "    {{\"seed\": {seed}, \"status\": \"completed\", \"best_reported_score\": {:.6}, \"modes_written\": {}, \"total_evaluations\": {}{completeness}, \"total_ms\": {:.3}{empirical}, \"out_dir\": {}}}{comma}\n",
                    summary.best_reported_score,
                    summary.modes_written,
                    summary.total_evaluations,
                    summary.total_ms,
                    json_escape(&seed_rel),
                ));
            }
            SeedRunOutcome::Failed {
                message,
                total_evaluations,
                evaluations_complete,
                total_ms,
                ..
            } => {
                let completeness = if cfg.resident_population() {
                    format!(", \"evaluations_complete\": {evaluations_complete}")
                } else {
                    String::new()
                };
                json.push_str(&format!(
                    "    {{\"seed\": {seed}, \"status\": \"failed\", \"best_reported_score\": null, \"modes_written\": 0, \"total_evaluations\": {total_evaluations}{completeness}, \"total_ms\": {total_ms:.3}, \"out_dir\": {}, \"error\": {}}}{comma}\n",
                    json_escape(&seed_rel),
                    json_escape(message),
                ));
            }
        }
    }
    json.push_str("  ]\n}\n");
    let legacy_manifest =
        write_atomic_artifact(out_dir, "multi_seed_manifest.json", "json", json.as_bytes())
            .map_err(exec_err)?;
    if canonical {
        // Terminal rows come from the in-memory run records, in seed order. A
        // seed whose finish stopped after a final record keeps that record
        // (no_valid_pose); otherwise it is an execution failure whose effort
        // is known only when the failed run reports it complete. A completed
        // seed without a captured record is a publication invariant violation,
        // not a scientific failure.
        let mut terminals = Vec::with_capacity(seeds.len());
        for ((prepared, outcome), &seed) in prepared_seeds.iter().zip(&outcomes).zip(&seeds) {
            let captured = prepared
                .manifest_capture
                .as_ref()
                .and_then(|c| c.lock().unwrap_or_else(|e| e.into_inner()).take());
            terminals.push(match (captured, outcome) {
                (Some(run), _) => crate::result_dataset::SeedTerminal::Run(Box::new(run)),
                (
                    None,
                    SeedRunOutcome::Failed {
                        message,
                        total_evaluations,
                        direct_evaluations,
                        evaluations_complete,
                        ..
                    },
                ) => crate::result_dataset::SeedTerminal::Failed(
                    crate::result_dataset::FailedSeed {
                        seed,
                        message: message.clone(),
                        spent_evaluations: evaluations_complete
                            .then(|| {
                                (*total_evaluations as u64)
                                    .checked_add(*direct_evaluations as u64)
                            })
                            .flatten(),
                    },
                ),
                (None, SeedRunOutcome::Completed(_)) => {
                    return Err(exec_err(format!(
                        "canonical publication invariant violated: completed seed {seed} has no captured run record (native multi-seed manifest published at {})",
                        out_dir.join(&legacy_manifest.path).display()
                    )));
                }
            });
        }
        let request_inputs = prepared_seeds[0].canonical_request_inputs(refine_direct);
        let dataset = prepared_seeds[0].parquet_dataset_path();
        let Some(ParquetSources::Canonical([rec_verified, lig_verified])) =
            &prepared_seeds[0].parquet_sources
        else {
            return Err(exec_err(
                "Parquet source state does not match --result-schema",
            ));
        };
        let rec_lig = (
            (
                prepared_seeds[0].receptor.as_ref(),
                &prepared_seeds[0].receptor_bytes[..],
                rec_verified,
            ),
            (
                &prepared_seeds[0].ligand,
                &prepared_seeds[0].ligand_bytes[..],
                lig_verified,
            ),
        );
        crate::result_dataset::write_canonical_multiseed(
            dataset,
            &request_inputs,
            profile_for(cfg.scoring.profile()).tag(),
            rec_lig.0,
            rec_lig.1,
            &terminals,
        )
        .map_err(|error| {
            exec_err(format!(
                "native multi-seed manifest published at {}. Could not complete Parquet dataset publication at {} ({error})",
                out_dir.join(legacy_manifest.path).display(),
                dataset.display()
            ))
        })?;
    }

    println!(
        "FerrumDock {} multi-seed docking {} (analytic {} pair terms, not full Vina/GNINA parity)",
        cfg.backend.as_str().to_uppercase(),
        status_str,
        cfg.scoring.as_str()
    );
    println!("out_dir = {}", cfg.out_dir);
    println!("backend = {}", cfg.backend.as_str());
    println!(
        "search_strategy = {}",
        cfg.search_strategy.strategy_id_str()
    );
    println!("rmsd_metric = {}", cfg.rmsd_metric.as_str());
    println!("rmsd_metric_name = {}", rmsd_info.metric_name);
    println!("rmsd_metric_exact = {}", rmsd_info.exact);
    println!("rmsd_automorphism_count = {}", rmsd_info.automorphism_count);
    if let Some(fallback) = rmsd_info.symmetry_fallback {
        println!("rmsd_symmetry_fallback = {fallback}");
    }
    println!("optimizer = {}", prepared_seeds[0].optimizer().as_str());
    println!("scoring = {}", cfg.scoring.as_str());
    println!("budget_policy = {}", cfg.budget_policy());
    println!("mc_steps = {}", prepared_seeds[0].resolved_mc_steps());
    println!("local_evals = {}", prepared_seeds[0].resolved_local_evals());
    if cfg.backend == BackendKind::Cpu {
        println!("cpu_threads = {}", cfg.cpu_budget.threads);
    }
    println!("seeds_total = {}", seeds.len());
    println!("seeds_completed = {completed_count}");
    println!("seeds_failed = {failed_count}");
    println!("packed_launches = {packed_launches}");
    if let Some(seed) = best_seed {
        println!("best_seed = {seed}");
    }
    if let Some(score) = best_score {
        println!("best_reported_score_kcal_mol = {score:.6}");
    }
    if let Some(mean) = mean_score {
        println!("mean_best_score_kcal_mol = {mean:.6}");
    }
    println!("grid_build_ms = {grid_build_ms:.3}");
    if cfg.backend == BackendKind::Cuda {
        println!("gpu_kernel_ms = {gpu_kernel_ms:.3}");
    }
    println!("total_evaluations = {total_evals}");
    println!("total_ms = {total_wall_ms:.3}");
    if failed_count > 0 {
        return Err(exec_err(format!(
            "{failed_count}/{} seeds failed in multi-seed dock",
            seeds.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
fn parse_dock_args(args: &[String]) -> Result<DockArgs, (u8, String)> {
    parse_dock_args_with_refine(args).map(|(cfg, _, _)| cfg)
}

#[cfg(test)]
fn parse_dock_args_with_refine(
    args: &[String],
) -> Result<(DockArgs, RefineDirectMode, Option<RefinementSelection>), (u8, String)> {
    let (cfg, _, refine_direct, refine_selection) = parse_dock_args_full(args)?;
    Ok((cfg, refine_direct, refine_selection))
}

fn canonical_seed_cap_message() -> String {
    format!(
        "--result-schema v1 supports at most {} seeds",
        crate::result_dataset::canonical_max_seeds()
    )
}

fn parse_seed_list(raw: &str, cap: Option<usize>) -> Result<Vec<u64>, (u8, String)> {
    if raw.is_empty() {
        return Err(usage_err(
            "--seeds requires at least one comma-separated unsigned integer",
        ));
    }
    let mut seeds = Vec::new();
    let mut seen = BTreeSet::new();
    for part in raw.split(',') {
        if cap.is_some_and(|cap| seeds.len() >= cap) {
            return Err(usage_err(canonical_seed_cap_message()));
        }
        let trimmed = part.trim();
        let val = trimmed
            .parse::<u64>()
            .map_err(|_| usage_err("--seeds requires comma-separated unsigned integers"))?;
        if !seen.insert(val) {
            return Err(usage_err(format!("duplicate seed {val} in --seeds")));
        }
        seeds.push(val);
    }
    Ok(seeds)
}

/// Parse and cross-validate the opt-in search flags. Every rejection is a
/// usage error raised before any input is read or any GPU work starts.
fn parse_search_opt_ins(
    values: &BTreeMap<String, String>,
    backend: BackendKind,
    optimizer: OptimizerVariant,
    init_sampler: InitSamplerKind,
) -> Result<SearchOptIns, (u8, String)> {
    let precondition = PreconditionKind::parse(
        values
            .get("--precondition")
            .map(String::as_str)
            .unwrap_or("none"),
    )?;
    let pose_selection =
        fd_cli::cpu_runtime::PoseSelectionOptions::parse(values).map_err(usage_err)?;
    let restraints_path = values.get("--restraints-json");
    let cuda_reject = |flag: &str| {
        usage_err(format!(
            "{flag} is implemented only for --backend cpu; the CUDA search ignores it"
        ))
    };
    if backend == BackendKind::Cuda {
        if restraints_path.is_some() {
            return Err(cuda_reject("--restraints-json"));
        }
        if precondition != PreconditionKind::None {
            return Err(cuda_reject("--precondition diagonal"));
        }
    }
    if precondition == PreconditionKind::Diagonal
        && !matches!(
            optimizer,
            OptimizerVariant::Opt00Bfgs | OptimizerVariant::Opt01Lbfgs
        )
    {
        return Err(usage_err(
            "--precondition diagonal supports only --optimizer opt00 or opt01",
        ));
    }
    let restraints = match restraints_path {
        Some(path) => Some(std::sync::Arc::new(
            load_restraints_file(path).map_err(usage_err)?,
        )),
        None => None,
    };
    Ok(SearchOptIns {
        pose_selection,
        audit_resident_candidates: false,
        audit_resident_work: false,
        steric_control: false,
        steric_re8: false,
        audit_every_step: false,
        audit_steric_lineage: false,
        audit_steric_hard_poses: false,
        admit_final_current: false,
        parquet_dir: None,
        canonical_results: false,
        device_diversity: false,
        resident_csa: false,
        resident_lga: false,
        resident_workspace_trial: ResidentTrial::Standard,
        ragged_ordered: false,
        restraints,
        require_restraints: false,
        init_sampler,
        precondition,
        auto_budget: AutoBudgetPolicy::DofScaledV1,
        search_evaluation_budget: None,
        pose_ranking: PoseRankingMode::Default,
        pose_ranking_pool: None,
        pose_ranking_pre_rmsd: None,
        pb_clash_polish: false,
        dump_empirical_pool: false,
        empirical_refine_top_k: None,
        empirical_refine_evals: None,
        keep_ligand_pdbqt: false,
    })
}

type ParsedDockArgs = (
    DockArgs,
    Vec<u64>,
    RefineDirectMode,
    Option<RefinementSelection>,
);

pub(crate) const SEARCH_EVALUATION_BUDGET_FLAG: &str = "--search-evaluation-budget";
// Private ablation controls. A separate manifest identity is mandatory.
const STERIC_CONTROL: &str = "--benchmark-steric-control";
const STERIC_RE8_FLAG: &str = "--benchmark-steric-re8";

pub(crate) const REMOVED_DOCK_OPTIONS: &[(&str, &str)] =
    &[("--cpu", "--cpu-threads"), ("--out", "--out-dir")];

fn parse_dock_args_full(args: &[String]) -> Result<ParsedDockArgs, (u8, String)> {
    let valued = [
        "--receptor",
        "--ligand",
        "--box-json",
        "--center",
        "--size",
        "--out-dir",
        "--parquet-dir",
        "--result-schema",
        "--seed",
        "--seeds",
        "--num-seeds",
        "--exhaustiveness",
        "--num-modes",
        "--rmsd-cutoff",
        "--energy-window",
        "--mc-steps",
        "--local-evals",
        "--cpu-threads",
        "--search-strategy",
        "--rmsd-metric",
        "--optimizer",
        "--scoring",
        "--refine-direct",
        "--refine-top-k",
        "--pose-ranking",
        "--pose-ranking-pool",
        "--pose-ranking-pre-rmsd",
        "--empirical-refine-top-k",
        "--empirical-refine-evals",
        "--restraints-json",
        "--init-sampler",
        "--precondition",
        "--backend",
        "--cuda-mapping",
        "--device-ordinal",
        "--spacing",
        "--policy-preset",
        "--search-policy",
        SEARCH_EVALUATION_BUDGET_FLAG,
    ];
    let switches = [
        candidate_audit::FLAG,
        candidate_audit::WORK_FLAG,
        STERIC_CONTROL,
        STERIC_RE8_FLAG,
        candidate_audit::EVERY_STEP_FLAG,
        candidate_audit::FINAL_BANK_FLAG,
        steric_cooperative::LINEAGE_FLAG,
        steric_cooperative::HARD_POSES_FLAG,
        "--overwrite",
        "--require-restraints",
        "--resident-mc",
        "--resident-csa",
        "--resident-lga",
        "--device-diversity",
        "--pb-clash-polish",
        "--dump-empirical-pool",
    ];
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    let mut flag_set: BTreeSet<String> = BTreeSet::new();

    let mut iter = args.iter();
    while let Some(key) = iter.next() {
        if values.contains_key(key) || flag_set.contains(key) {
            return Err(usage_err(format!("duplicate option '{key}'")));
        }
        if valued.contains(&key.as_str()) {
            let val = iter
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| usage_err(format!("missing value for '{key}'")))?;
            values.insert(key.clone(), val.clone());
        } else if switches.contains(&key.as_str()) {
            flag_set.insert(key.clone());
        } else {
            return Err(usage_err(crate::unknown_option(key, REMOVED_DOCK_OPTIONS)));
        }
    }

    let backend = match values.get("--backend").map(String::as_str).unwrap_or("cpu") {
        "cpu" => BackendKind::Cpu,
        "cuda" => BackendKind::Cuda,
        other => {
            return Err(usage_err(format!(
                "unsupported --backend '{other}'; choose cpu, cuda"
            )));
        }
    };

    let device_ordinal = match values.get("--device-ordinal") {
        Some(raw) => {
            if backend != BackendKind::Cuda {
                return Err(usage_err("--device-ordinal applies only to --backend cuda"));
            }
            let ord = raw
                .parse::<i32>()
                .map_err(|_| usage_err("--device-ordinal requires a non-negative integer"))?;
            if ord < 0 {
                return Err(usage_err("--device-ordinal must be non-negative"));
            }
            ord
        }
        None => 0,
    };

    let opt_str = values
        .get("--optimizer")
        .map(String::as_str)
        .unwrap_or("opt00");
    let optimizer = match opt_str {
        "opt00" => OptimizerVariant::Opt00Bfgs,
        "opt01" => OptimizerVariant::Opt01Lbfgs,
        "opt02" => OptimizerVariant::Opt02CautiousLbfgs,
        "opt03" => OptimizerVariant::Opt03Adadelta,
        _ => {
            return Err(usage_err(format!(
                "unsupported --optimizer '{opt_str}'; choose opt00, opt01, opt02, opt03"
            )));
        }
    };
    let search_strategy = SearchStrategyKind::parse(
        values
            .get("--search-strategy")
            .map(String::as_str)
            .unwrap_or("mc"),
    )?;
    let init_sampler = InitSamplerKind::parse(
        values
            .get("--init-sampler")
            .map(String::as_str)
            .unwrap_or("random"),
    )?;
    if init_sampler == InitSamplerKind::TorsionBank && search_strategy != SearchStrategyKind::Mc {
        return Err(usage_err(
            "--init-sampler torsion-bank requires --search-strategy mc",
        ));
    }
    // CUDA MC consumes explicit Halton starts on the resident path. Random
    // starts retain the host PCG64 stream unless resident MC is explicitly requested.
    let resident_csa = flag_set.contains("--resident-csa");
    let resident_lga = flag_set.contains("--resident-lga");
    if resident_lga && (resident_csa || flag_set.contains("--resident-mc")) {
        return Err(usage_err(
            "--resident-lga cannot be combined with another resident search",
        ));
    }
    let cuda_halton = backend == BackendKind::Cuda
        && init_sampler == InitSamplerKind::Halton
        && !resident_csa
        && !resident_lga;
    if cuda_halton
        && (search_strategy != SearchStrategyKind::Mc
            || !matches!(
                optimizer,
                OptimizerVariant::Opt00Bfgs | OptimizerVariant::Opt01Lbfgs
            ))
    {
        return Err(usage_err(
            "--init-sampler halton on CUDA requires MC search and optimizer opt00 or opt01",
        ));
    }
    if values.contains_key("--policy-preset") && values.contains_key("--search-policy") {
        return Err(usage_err(
            "--policy-preset and --search-policy are aliases; pass one",
        ));
    }
    let policy_preset = match values
        .get("--policy-preset")
        .or_else(|| values.get("--search-policy"))
    {
        Some(raw) => Some(PolicyPreset::parse(raw).map_err(usage_err)?),
        None => None,
    };
    let mut resident_mc = flag_set.contains("--resident-mc") || cuda_halton;
    if let Some(preset) = policy_preset {
        let scoring = ScoringKind::parse(
            values
                .get("--scoring")
                .map(String::as_str)
                .unwrap_or("vina"),
            fd_cli::capability::Operation::Dock,
            backend,
        )?;
        preset
            .check_compatible(
                match backend {
                    BackendKind::Cpu => fd_cli::capability::Backend::Cpu,
                    BackendKind::Cuda => fd_cli::capability::Backend::Cuda,
                },
                search_strategy.as_str(),
                scoring.profile(),
            )
            .map_err(usage_err)?;
        match preset {
            PolicyPreset::ResidentWideV1 | PolicyPreset::ResidentDofV2 => {
                if resident_csa || resident_lga {
                    return Err(usage_err(format!(
                        "{} cannot be combined with --resident-csa or --resident-lga",
                        preset.id()
                    )));
                }
                resident_mc = true;
            }
            PolicyPreset::StericCooperativeV1 => {
                if optimizer != OptimizerVariant::Opt00Bfgs
                    || resident_mc
                    || resident_csa
                    || resident_lga
                    || (backend != BackendKind::Cuda && values.contains_key("--device-ordinal"))
                    || values.contains_key("--cuda-mapping")
                    || values.contains_key("--mc-steps")
                    || values.contains_key("--seeds")
                    || values.contains_key("--num-seeds")
                    || values.contains_key("--parquet-dir")
                    || values.contains_key("--restraints-json")
                    || !values.contains_key(SEARCH_EVALUATION_BUDGET_FLAG)
                {
                    return Err(usage_err(format!(
                        "{} requires {SEARCH_EVALUATION_BUDGET_FLAG}, opt00 and a single --seed or its default. Omit --mc-steps, manual resident or mapping options, --seeds, --num-seeds, --parquet-dir and --restraints-json",
                        preset.id()
                    )));
                }
            }
            PolicyPreset::LegacyV1 => {
                if resident_mc {
                    return Err(usage_err(format!(
                        "{} conflicts with resident MC (--resident-mc or CUDA halton starts)",
                        preset.id()
                    )));
                }
            }
        }
    }
    let cuda_mapping = validate_cuda_execution_options(
        backend,
        resident_mc,
        values.get("--cuda-mapping").map(String::as_str),
        optimizer,
    )?;
    validate_search_strategy_options(search_strategy, resident_mc)?;
    let rmsd_metric = RmsdMetricKind::parse(
        values
            .get("--rmsd-metric")
            .map(String::as_str)
            .unwrap_or("direct"),
    )?;
    for (enabled, strategy, name, storage) in [
        (resident_csa, SearchStrategyKind::Csa, "csa", "bank"),
        (resident_lga, SearchStrategyKind::Lga, "lga", "archive"),
    ] {
        if !enabled {
            continue;
        }
        let requires = |option: &str| usage_err(format!("--resident-{name} requires {option}"));
        if backend != BackendKind::Cuda {
            return Err(requires("--backend cuda"));
        }
        if search_strategy != strategy {
            return Err(requires(&format!("--search-strategy {name}")));
        }
        if optimizer != OptimizerVariant::Opt00Bfgs {
            return Err(requires("--optimizer opt00"));
        }
        if !matches!(
            cuda_mapping,
            CudaMappingKind::Auto | CudaMappingKind::Thread
        ) {
            return Err(requires("--cuda-mapping auto or thread"));
        }
        if rmsd_metric != RmsdMetricKind::Direct {
            return Err(requires("--rmsd-metric direct"));
        }
        if init_sampler != InitSamplerKind::Halton {
            return Err(requires("explicit starts from --init-sampler halton"));
        }
        if flag_set.contains("--device-diversity") {
            return Err(usage_err(format!(
                "--resident-{name} already owns its device {storage}; omit --device-diversity"
            )));
        }
    }
    let scoring = ScoringKind::parse(
        values
            .get("--scoring")
            .map(String::as_str)
            .unwrap_or("vina"),
        fd_cli::capability::Operation::Dock,
        backend,
    )?;
    let refine_direct = RefineDirectMode::parse(
        values
            .get("--refine-direct")
            .map(String::as_str)
            .unwrap_or("none"),
    )?;
    resolve_search_capability(
        fd_cli::capability::Operation::Dock,
        backend,
        scoring.profile().into(),
        refine_direct,
    )?;
    let refine_selection = if let Some(raw) = values.get("--refine-top-k") {
        let top_k = parse_pos_usize(Some(raw), "--refine-top-k", 1)?;
        if refine_direct == RefineDirectMode::None {
            return Err(usage_err(
                "--refine-top-k requires --refine-direct rescore or minimize",
            ));
        }
        Some(RefinementSelection {
            top_k,
            rmsd_cutoff_angstrom: REFINE_RMSD_CUTOFF_ANGSTROM,
        })
    } else {
        None
    };

    let cooperative = policy_preset == Some(PolicyPreset::StericCooperativeV1);
    if cooperative
        && (refine_direct != RefineDirectMode::None || rmsd_metric != RmsdMetricKind::Direct)
    {
        return Err(usage_err(format!(
            "{STERIC_COOPERATIVE_V1} requires --refine-direct none and --rmsd-metric direct"
        )));
    }
    let mut opt_ins = parse_search_opt_ins(&values, backend, optimizer, init_sampler)?;
    opt_ins.require_restraints = flag_set.contains("--require-restraints");
    if opt_ins.require_restraints {
        if opt_ins.restraints.as_ref().is_none_or(|r| r.count() == 0) {
            return Err(usage_err(
                "--require-restraints needs a nonempty --restraints-json file",
            ));
        }
        if refine_direct != RefineDirectMode::Minimize
            || values.contains_key("--parquet-dir")
            || values.contains_key("--seeds")
            || values.contains_key("--num-seeds")
        {
            return Err(usage_err("--require-restraints needs --refine-direct minimize and a single --seed or its default; omit --seeds, --num-seeds and --parquet-dir"));
        }
    }
    opt_ins.resident_csa = resident_csa;
    opt_ins.resident_lga = resident_lga;
    let pose_ranking = PoseRankingMode::parse(
        values
            .get("--pose-ranking")
            .map(String::as_str)
            .unwrap_or("default"),
    )?;
    if pose_ranking.is_empirical() && scoring != ScoringKind::Vina {
        return Err(usage_err(
            "--pose-ranking empirical profiles require --scoring vina",
        ));
    }
    if pose_ranking.refines_poses() && opt_ins.require_restraints {
        return Err(usage_err(
            "--require-restraints cannot be combined with empirical pose refinement",
        ));
    }
    let pose_ranking_pool = if let Some(raw) = values.get("--pose-ranking-pool") {
        let pool = parse_pos_usize(Some(raw), "--pose-ranking-pool", 1)?;
        if !pose_ranking.is_empirical() {
            return Err(usage_err(
                "--pose-ranking-pool requires an empirical --pose-ranking profile",
            ));
        }
        Some(pool)
    } else {
        None
    };
    let pose_ranking_pre_rmsd = if let Some(raw) = values.get("--pose-ranking-pre-rmsd") {
        let v: f64 = raw.parse().map_err(|_| {
            usage_err("--pose-ranking-pre-rmsd requires a finite number in (0, 2.0]")
        })?;
        if !v.is_finite() || v <= 0.0 || v > 2.0 {
            return Err(usage_err(
                "--pose-ranking-pre-rmsd requires a finite number in (0, 2.0]",
            ));
        }
        if !pose_ranking.is_empirical() {
            return Err(usage_err(
                "--pose-ranking-pre-rmsd requires an empirical --pose-ranking profile",
            ));
        }
        Some(v)
    } else {
        None
    };
    let pb_clash_polish = flag_set.contains("--pb-clash-polish");
    pose_ranking.validate_ms3(pose_ranking_pre_rmsd, pb_clash_polish)?;
    if pb_clash_polish && !pose_ranking.is_empirical() {
        return Err(usage_err(
            "--pb-clash-polish requires an empirical --pose-ranking profile",
        ));
    }
    let dump_empirical_pool = flag_set.contains("--dump-empirical-pool");
    if dump_empirical_pool && !pose_ranking.is_empirical() {
        return Err(usage_err(
            "--dump-empirical-pool requires an empirical --pose-ranking profile",
        ));
    }
    let empirical_refine_top_k = if let Some(raw) = values.get("--empirical-refine-top-k") {
        let top_k = parse_pos_usize(Some(raw), "--empirical-refine-top-k", 1)?;
        if !pose_ranking.refines_poses() {
            return Err(usage_err(
                "--empirical-refine-top-k requires a refining --pose-ranking profile (empirical-core-v1-refine, empirical-core-v2-refine, or empirical-rank-v2-fitted-refine)",
            ));
        }
        Some(top_k)
    } else {
        None
    };
    let empirical_refine_evals = if let Some(raw) = values.get("--empirical-refine-evals") {
        let evals = parse_pos_usize(Some(raw), "--empirical-refine-evals", 1)?;
        if !pose_ranking.refines_poses() {
            return Err(usage_err(
                "--empirical-refine-evals requires a refining --pose-ranking profile (empirical-core-v1-refine, empirical-core-v2-refine, or empirical-rank-v2-fitted-refine)",
            ));
        }
        if evals > MAX_DIRECT_REFINE_EVALS_PER_POSE {
            return Err(usage_err(format!(
                "--empirical-refine-evals must be at most {MAX_DIRECT_REFINE_EVALS_PER_POSE}"
            )));
        }
        Some(evals)
    } else {
        None
    };
    if !opt_ins.pose_selection.is_default()
        && (pose_ranking.is_empirical() || flag_set.contains("--device-diversity"))
    {
        return Err(usage_err("--rmsd-cutoff and --energy-window cannot be combined with empirical ranking or --device-diversity"));
    }
    opt_ins.pose_ranking = pose_ranking;
    opt_ins.pose_ranking_pool = pose_ranking_pool;
    opt_ins.pose_ranking_pre_rmsd = pose_ranking_pre_rmsd;
    opt_ins.pb_clash_polish = pb_clash_polish;
    opt_ins.dump_empirical_pool = dump_empirical_pool;
    opt_ins.empirical_refine_top_k = empirical_refine_top_k;
    opt_ins.empirical_refine_evals = empirical_refine_evals;
    opt_ins.device_diversity = validate_device_diversity(
        flag_set.contains("--device-diversity"),
        backend,
        search_strategy,
        rmsd_metric,
    )?;

    let receptor_path = values
        .get("--receptor")
        .cloned()
        .ok_or_else(|| usage_err("dock requires --receptor PATH"))?;
    let ligand_path = values
        .get("--ligand")
        .cloned()
        .ok_or_else(|| usage_err("dock requires --ligand PATH"))?;
    let out_dir = values
        .get("--out-dir")
        .cloned()
        .ok_or_else(|| usage_err("dock requires --out-dir PATH"))?;

    let has_box_json = values.contains_key("--box-json");
    let has_center = values.contains_key("--center");
    let has_size = values.contains_key("--size");
    let box_spec = match (has_box_json, has_center, has_size) {
        (true, false, false) => BoxSpec::JsonFile(values["--box-json"].clone()),
        (false, true, true) => BoxSpec::Explicit {
            center: parse_triple(&values["--center"], "--center")?,
            size: parse_triple(&values["--size"], "--size")?,
        },
        (true, _, _) => {
            return Err(usage_err(
                "--box-json cannot be combined with --center or --size",
            ));
        }
        _ => {
            return Err(usage_err(
                "dock requires either --box-json PATH or both --center X,Y,Z and --size X,Y,Z",
            ));
        }
    };

    if values.contains_key("--seeds") && values.contains_key("--seed") {
        return Err(usage_err("--seeds cannot be combined with --seed"));
    }
    if values.contains_key("--seeds") && values.contains_key("--num-seeds") {
        return Err(usage_err("--seeds cannot be combined with --num-seeds"));
    }
    let base_seed = match values.get("--seed") {
        Some(raw) => raw
            .parse::<u64>()
            .map_err(|_| usage_err("--seed requires an unsigned integer"))?,
        None => DEFAULT_SEED,
    };
    // Canonical results cap the seed count; check it before any expansion.
    let canonical_v1 = values.get("--result-schema").map(String::as_str) == Some("v1");
    let seed_cap = canonical_v1.then_some(crate::result_dataset::canonical_max_seeds());
    let seeds = if let Some(raw) = values.get("--seeds") {
        parse_seed_list(raw, seed_cap)?
    } else if let Some(raw) = values.get("--num-seeds") {
        let count = parse_pos_usize(Some(raw), "--num-seeds", 1)?;
        if seed_cap.is_some_and(|cap| count > cap) {
            return Err(usage_err(canonical_seed_cap_message()));
        }
        let mut out = Vec::with_capacity(count);
        for offset in 0..count {
            let s = base_seed
                .checked_add(offset as u64)
                .ok_or_else(|| usage_err("--num-seeds seed sequence overflows u64"))?;
            out.push(s);
        }
        out
    } else {
        vec![base_seed]
    };
    opt_ins.parquet_dir = values.get("--parquet-dir").map(PathBuf::from);
    if opt_ins.parquet_dir.is_some() && !opt_ins.pose_selection.is_default() {
        return Err(usage_err(
            "--rmsd-cutoff and --energy-window are unsupported with --parquet-dir",
        ));
    }
    if let Some(path) = &opt_ins.parquet_dir {
        let canonical_multiseed = seeds.len() > 1 && backend == BackendKind::Cpu && canonical_v1;
        if canonical_multiseed
            && (search_strategy != SearchStrategyKind::Mc
                || refine_selection.is_some()
                || opt_ins.restraints.is_some()
                || opt_ins.precondition != PreconditionKind::None)
        {
            return Err(usage_err(
                "--result-schema v1 multi-seed supports only independent MC search (--search-strategy mc) with the Vina/Vinardo profile, without --refine-top-k, --restraints-json or --precondition",
            ));
        }
        if seeds.len() != 1 && !canonical_multiseed {
            return Err(usage_err(
                if seeds.len() > 1
                    && backend == BackendKind::Cuda
                    && values.get("--result-schema").map(String::as_str) == Some("v1")
                {
                    "--result-schema v1 multi-seed supports only --backend cpu"
                } else {
                    "--parquet-dir currently requires a single seed"
                },
            ));
        }
        crate::result_dataset::check_destination(path, Path::new(&out_dir)).map_err(usage_err)?;
    }
    opt_ins.canonical_results = match values.get("--result-schema").map(String::as_str) {
        None => false,
        Some(schema @ ("preview" | "v1")) => {
            if opt_ins.parquet_dir.is_none() {
                return Err(usage_err("--result-schema requires --parquet-dir"));
            }
            if schema == "v1" && refine_direct == RefineDirectMode::Minimize {
                return Err(usage_err(
                    "--result-schema v1 supports --refine-direct none or rescore with the Vina/Vinardo profile; minimize refinement is not implemented",
                ));
            }
            if schema == "v1" && pose_ranking.is_empirical() {
                return Err(usage_err(
                    "--result-schema v1 cannot be combined with empirical --pose-ranking",
                ));
            }
            schema == "v1"
        }
        Some(other) => {
            return Err(usage_err(format!(
                "unsupported --result-schema '{other}'; choose preview or v1"
            )));
        }
    };
    let seed = seeds[0];
    // Resident MC is CUDA-only (validated above) and never combined with
    // resident CSA/LGA, so this policy cannot reach CPU or host-MC runs.
    if resident_mc {
        opt_ins.auto_budget = if policy_preset == Some(PolicyPreset::ResidentDofV2) {
            AutoBudgetPolicy::CudaResidentDofV2 {
                auto_exhaustiveness: !values.contains_key("--exhaustiveness"),
            }
        } else {
            AutoBudgetPolicy::CudaResidentWideV1 {
                auto_exhaustiveness: !values.contains_key("--exhaustiveness"),
            }
        };
    }
    let exhaustiveness = parse_pos_usize(
        values.get("--exhaustiveness"),
        "--exhaustiveness",
        if resident_mc {
            DEFAULT_RESIDENT_MC_EXHAUSTIVENESS
        } else if cooperative {
            STERIC_COOPERATIVE_WALKERS
        } else {
            DEFAULT_EXHAUSTIVENESS
        },
    )?;
    let num_modes = parse_pos_usize(values.get("--num-modes"), "--num-modes", DEFAULT_NUM_MODES)?;
    if cooperative && exhaustiveness != STERIC_COOPERATIVE_WALKERS {
        return Err(usage_err(format!(
            "{STERIC_COOPERATIVE_V1} requires --exhaustiveness {STERIC_COOPERATIVE_WALKERS}"
        )));
    }
    opt_ins.audit_resident_candidates = flag_set.contains(candidate_audit::FLAG);
    opt_ins.audit_every_step = flag_set.contains(candidate_audit::EVERY_STEP_FLAG);
    opt_ins.admit_final_current = flag_set.contains(candidate_audit::FINAL_BANK_FLAG);
    opt_ins.audit_steric_lineage = flag_set.contains(steric_cooperative::LINEAGE_FLAG);
    opt_ins.audit_steric_hard_poses = flag_set.contains(steric_cooperative::HARD_POSES_FLAG);
    if opt_ins.audit_steric_hard_poses && !opt_ins.audit_steric_lineage {
        return Err(usage_err(format!(
            "{} requires {}",
            steric_cooperative::HARD_POSES_FLAG,
            steric_cooperative::LINEAGE_FLAG
        )));
    }
    if opt_ins.audit_steric_lineage
        && !(cooperative && seeds.len() == 1 && opt_ins.parquet_dir.is_none())
    {
        return Err(usage_err(format!(
            "{} requires one {STERIC_COOPERATIVE_V1} seed without Parquet output",
            steric_cooperative::LINEAGE_FLAG
        )));
    }
    opt_ins.search_evaluation_budget = parse_search_evaluation_budget(
        values.get(SEARCH_EVALUATION_BUDGET_FLAG),
        exhaustiveness,
        &SearchEvaluationBudgetContext {
            backend,
            search_strategy,
            seeds: seeds.len(),
            resident: resident_mc || resident_csa || resident_lga,
            explicit_resident_mc: flag_set.contains("--resident-mc"),
            cooperative,
            policy_preset: policy_preset.is_some() && !cooperative,
            canonical_output: opt_ins.parquet_dir.is_some(),
            restraints: opt_ins.restraints.is_some(),
            init_sampler,
            precondition: opt_ins.precondition,
            device_diversity: opt_ins.device_diversity,
            candidate_tracing: opt_ins.audit_resident_candidates
                || opt_ins.audit_every_step
                || opt_ins.admit_final_current,
        },
    )?;
    let counted_resident = resident_mc && opt_ins.search_evaluation_budget.is_some();
    opt_ins.steric_control = flag_set.contains(STERIC_CONTROL);
    opt_ins.steric_re8 = flag_set.contains(STERIC_RE8_FLAG);
    if opt_ins.steric_re8
        && (!cooperative
            || backend != BackendKind::Cuda
            || seeds.len() != 1
            || opt_ins.steric_control
            || opt_ins.audit_steric_lineage
            || opt_ins.parquet_dir.is_some())
    {
        return Err(usage_err(format!("{STERIC_RE8_FLAG} requires single-seed CUDA {STERIC_COOPERATIVE_V1} without control, lineage or Parquet")));
    }
    if opt_ins.steric_control
        && !(backend == BackendKind::Cuda
            && opt_ins.search_evaluation_budget.is_some()
            && exhaustiveness == STERIC_COOPERATIVE_WALKERS
            && (cooperative || counted_resident))
    {
        return Err(usage_err(format!(
            "{STERIC_CONTROL} requires one counted 16-chain CUDA resident or cooperative run"
        )));
    }
    opt_ins.audit_resident_work = flag_set.contains(candidate_audit::WORK_FLAG);
    if opt_ins.audit_resident_work
        && !(counted_resident && backend == BackendKind::Cuda && flag_set.contains("--resident-mc"))
    {
        return Err(usage_err(format!(
            "{} requires one counted CUDA --resident-mc run with {SEARCH_EVALUATION_BUDGET_FLAG}",
            candidate_audit::WORK_FLAG
        )));
    }
    if counted_resident
        && (scoring != ScoringKind::Vina
            || optimizer != OptimizerVariant::Opt00Bfgs
            || rmsd_metric != RmsdMetricKind::Direct
            || refine_direct != RefineDirectMode::None)
    {
        return Err(usage_err(
            "counted CUDA --resident-mc requires Vina, opt00, direct RMSD and --refine-direct none",
        ));
    }
    if cooperative {
        let cap = opt_ins.search_evaluation_budget.ok_or_else(|| {
            usage_err(format!(
                "{STERIC_COOPERATIVE_V1} requires {SEARCH_EVALUATION_BUDGET_FLAG}"
            ))
        })?;
        if cap - fd_optim::search_strategy::reference_reserve_v2(cap)
            < 2 * STERIC_COOPERATIVE_WALKERS
        {
            return Err(usage_err(format!(
                "{STERIC_COOPERATIVE_V1} requires at least two exploration evaluations per walker after the promotion reserve"
            )));
        }
        opt_ins.auto_budget = AutoBudgetPolicy::StericCooperativeV1 {
            auto_exhaustiveness: !values.contains_key("--exhaustiveness"),
            evaluation_cap: cap,
        };
    }
    let mc_steps =
        BudgetValue::parse_cli(values.get("--mc-steps"), "--mc-steps", BudgetValue::Auto)?;
    let local_evals = BudgetValue::parse_cli(
        values.get("--local-evals"),
        "--local-evals",
        BudgetValue::Auto,
    )?;
    if opt_ins.admit_final_current
        && (opt_ins.audit_resident_candidates || opt_ins.audit_every_step)
    {
        return Err(usage_err("--audit-resident-mc-admit-final-current cannot be combined with resident candidate tracing"));
    }
    if opt_ins.audit_every_step && !opt_ins.audit_resident_candidates {
        return Err(usage_err(
            "--audit-resident-mc-every-step requires --audit-resident-mc-candidates",
        ));
    }
    if (opt_ins.audit_resident_candidates || opt_ins.admit_final_current)
        && !(backend == BackendKind::Cuda
            && flag_set.contains("--resident-mc")
            && search_strategy == SearchStrategyKind::Mc
            && rmsd_metric == RmsdMetricKind::Direct
            && scoring == ScoringKind::Vina
            && refine_direct == RefineDirectMode::None
            && optimizer == OptimizerVariant::Opt00Bfgs
            && init_sampler == InitSamplerKind::Random
            && opt_ins.precondition == PreconditionKind::None
            && opt_ins.restraints.is_none()
            && !opt_ins.device_diversity
            && !opt_ins.pose_ranking.is_empirical()
            && seeds.len() == 1
            && exhaustiveness == 128
            && mc_steps == BudgetValue::Explicit(30)
            && local_evals == BudgetValue::Explicit(128)
            && num_modes == 9)
    {
        return Err(usage_err("resident MC candidate diagnostics require single-seed CUDA --resident-mc, direct RMSD, Vina opt00, random starts, no refinement, preconditioning, restraints or device diversity, 128 chains, 30 steps, 128 local evaluations and 9 modes"));
    }
    let cpu_budget = parse_cpu_thread_budget(values.get("--cpu-threads"))?;

    let spacing = match values.get("--spacing") {
        Some(raw) => raw
            .parse::<f64>()
            .map_err(|_| usage_err("--spacing requires a finite positive number"))?,
        None => DEFAULT_SPACING,
    };
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(usage_err("--spacing must be finite and positive"));
    }

    // Auto budgets are checked at their smallest dof-scaled value or the
    // largest resident-wide value; the per-ligand value is rechecked later.
    let check_steps = match mc_steps {
        BudgetValue::Explicit(n) => n,
        BudgetValue::Auto if cooperative => opt_ins
            .search_evaluation_budget
            .unwrap()
            .div_ceil(STERIC_COOPERATIVE_WALKERS),
        BudgetValue::Auto if resident_mc => {
            if policy_preset == Some(PolicyPreset::ResidentDofV2) {
                resolve_resident_dof_v2_auto_steps(usize::MAX)
            } else {
                resolve_resident_mc_auto_steps(usize::MAX)
            }
        }
        BudgetValue::Auto => 32,
    };
    let check_evals = match local_evals {
        BudgetValue::Explicit(n) => n,
        BudgetValue::Auto if resident_mc => {
            if policy_preset == Some(PolicyPreset::ResidentDofV2) {
                resolve_resident_dof_v2_auto_local_evals(usize::MAX)
            } else {
                resolve_resident_mc_auto_local_evals()
            }
        }
        BudgetValue::Auto => 128,
    };
    checked_effort_for_backend(backend, exhaustiveness, check_steps, check_evals)?;
    if resident_mc {
        validate_resident_budget(
            check_steps,
            check_evals,
            init_sampler == InitSamplerKind::Halton,
        )?;
    }
    if resident_csa {
        validate_resident_csa_budget(exhaustiveness, check_steps, check_evals)?;
    }
    if resident_lga {
        resident_lga::validate_budget(exhaustiveness, check_steps, check_evals)?;
    }
    Ok((
        DockArgs {
            receptor_path,
            ligand_path,
            out_dir,
            box_spec,
            backend,
            cuda_mapping,
            resident_mc,
            search_strategy,
            rmsd_metric,
            device_ordinal,
            seed,
            exhaustiveness,
            num_modes,
            mc_steps,
            local_evals,
            cpu_budget,
            optimizer,
            auto_optimizer: !values.contains_key("--optimizer")
                && !cooperative
                && !counted_resident
                && !opt_ins.audit_resident_candidates
                && !opt_ins.admit_final_current,
            scoring,
            spacing,
            overwrite: flag_set.contains("--overwrite"),
            opt_ins,
        },
        seeds,
        refine_direct,
        refine_selection,
    ))
}

struct SearchEvaluationBudgetContext {
    backend: BackendKind,
    search_strategy: SearchStrategyKind,
    seeds: usize,
    resident: bool,
    explicit_resident_mc: bool,
    cooperative: bool,
    policy_preset: bool,
    canonical_output: bool,
    restraints: bool,
    init_sampler: InitSamplerKind,
    precondition: PreconditionKind,
    device_diversity: bool,
    candidate_tracing: bool,
}

/// The counted MC cap covers exploration and any cooperative promotion.
/// It excludes direct refinement. CUDA requires explicit independent
/// resident execution or the cooperative preset and reserves `u32::MAX`
/// for unbounded chains.
fn parse_search_evaluation_budget(
    raw: Option<&String>,
    exhaustiveness: usize,
    ctx: &SearchEvaluationBudgetContext,
) -> Result<Option<usize>, (u8, String)> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let flag = SEARCH_EVALUATION_BUDGET_FLAG;
    let budget = parse_pos_usize(Some(raw), flag, 0)?;
    let reason = if ctx.backend == BackendKind::Cuda
        && !ctx.explicit_resident_mc
        && !ctx.cooperative
    {
        Some("requires --backend cpu or explicit --backend cuda --resident-mc or steric-cooperative-v1")
    } else if ctx.backend == BackendKind::Cuda && budget >= u32::MAX as usize {
        Some("must be below u32::MAX on CUDA")
    } else if ctx.search_strategy != SearchStrategyKind::Mc {
        Some("requires --search-strategy mc")
    } else if ctx.seeds != 1 {
        Some("requires a single seed")
    } else if ctx.candidate_tracing {
        Some("cannot be combined with resident candidate tracing")
    } else if (ctx.backend == BackendKind::Cpu && ctx.resident) || ctx.device_diversity {
        Some("cannot be combined with resident or CUDA population options")
    } else if ctx.policy_preset {
        Some("cannot be combined with --policy-preset")
    } else if ctx.canonical_output {
        Some("cannot be combined with --parquet-dir")
    } else if ctx.restraints
        || ctx.init_sampler == InitSamplerKind::Halton
        || (ctx.init_sampler == InitSamplerKind::TorsionBank
            && ctx.search_strategy != SearchStrategyKind::Mc)
        || ctx.precondition != PreconditionKind::None
    {
        Some("cannot be combined with --restraints-json, --init-sampler halton or --precondition")
    } else {
        None
    };
    if let Some(reason) = reason {
        return Err(usage_err(format!("{flag} {reason}")));
    }
    if budget < exhaustiveness {
        return Err(usage_err(format!(
            "{flag} {budget} is below --exhaustiveness {exhaustiveness}; each chain needs at least one evaluation"
        )));
    }
    Ok(Some(budget))
}

pub(crate) fn parse_pos_usize(
    raw: Option<&String>,
    key: &str,
    default: usize,
) -> Result<usize, (u8, String)> {
    match raw {
        Some(text) => {
            let v = text
                .parse::<usize>()
                .map_err(|_| usage_err(format!("{key} requires a positive integer")))?;
            if v == 0 {
                return Err(usage_err(format!("{key} must be greater than zero")));
            }
            Ok(v)
        }
        None => Ok(default),
    }
}

pub(crate) fn parse_cpu_thread_budget(
    cpu_threads: Option<&String>,
) -> Result<CpuThreadBudget, (u8, String)> {
    match cpu_threads {
        Some(raw) => Ok(CpuThreadBudget {
            threads: parse_bounded_threads(raw, "--cpu-threads")?,
            source: CpuThreadSource::Explicit,
        }),
        None => Ok(default_cpu_thread_budget()),
    }
}

pub(crate) fn parse_bounded_threads(raw: &str, key: &str) -> Result<usize, (u8, String)> {
    let v = raw
        .parse::<usize>()
        .map_err(|_| usage_err(format!("{key} requires a positive integer")))?;
    if v == 0 {
        return Err(usage_err(format!("{key} must be greater than zero")));
    }
    if v > MAX_CPU_THREADS {
        return Err(usage_err(format!(
            "{key} must be at most {MAX_CPU_THREADS}"
        )));
    }
    Ok(v)
}

pub(crate) fn parse_triple(raw: &str, key: &str) -> Result<Vec3, (u8, String)> {
    let nums: Result<Vec<f64>, _> = raw.split(',').map(str::parse::<f64>).collect();
    match nums.as_deref() {
        Ok(&[x, y, z]) if Vec3::new(x, y, z).is_finite() => Ok(Vec3::new(x, y, z)),
        _ => Err(usage_err(format!(
            "{key} requires three finite numbers as X,Y,Z"
        ))),
    }
}

pub(crate) fn load_box_json(path: &str) -> Result<SearchBox, (u8, String)> {
    let text =
        fs::read_to_string(path).map_err(|e| exec_err(format!("cannot read {path}: {e}")))?;
    parse_box_json(path, &text)
}

/// Read at most `len + 1` bytes of a regular box file and check the pinned
/// identity before parsing.
fn load_box_json_pinned(path: &str, pin: &PinnedFile) -> Result<SearchBox, PreparationFailure> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Opening a FIFO must not block before its type can be rejected.
        options.custom_flags(rustix::fs::OFlags::NONBLOCK.bits() as i32);
    }
    let fail = |message: &dyn std::fmt::Display| pin_failure(format!("{path}: {message}"));
    let file = options.open(path).map_err(|e| fail(&e))?;
    if !file.metadata().map_err(|e| fail(&e))?.is_file() {
        return Err(fail(&"not a regular file"));
    }
    let mut bytes = Vec::new();
    file.take(pin.len.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| fail(&e))?;
    if bytes.len() as u64 != pin.len || fd_optim::cache::sha256(&bytes).as_bytes() != &pin.sha256 {
        return Err(fail(&"differs from the pinned input identity"));
    }
    let text =
        String::from_utf8(bytes).map_err(|e| exec_err(format!("cannot read {path}: {e}")))?;
    Ok(parse_box_json(path, &text)?)
}

fn parse_box_json(path: &str, text: &str) -> Result<SearchBox, (u8, String)> {
    let center = extract_json_vec3(text, "center")
        .ok_or_else(|| usage_err(format!("{path}: missing or invalid 'center' [x,y,z] array")))?;
    let size = extract_json_vec3(text, "size").ok_or_else(|| {
        usage_err(format!(
            "{path}: missing or invalid 'size' [sx,sy,sz] array"
        ))
    })?;
    SearchBox::new(center, size).map_err(|e| usage_err(format!("{path}: invalid search box: {e}")))
}

fn extract_json_vec3(text: &str, key: &str) -> Option<Vec3> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let after_key = &text[pos + needle.len()..];
    let colon = after_key.find(':')?;
    let after_colon = after_key[colon + 1..].trim_start();
    let rest = after_colon.strip_prefix('[')?;
    let end = rest.find(']')?;
    let parts: Vec<f64> = rest[..end]
        .split(',')
        .map(|s| s.trim().parse::<f64>().ok())
        .collect::<Option<Vec<_>>>()?;
    let [x, y, z] = parts[..] else {
        return None;
    };
    let v = Vec3::new(x, y, z);
    v.is_finite().then_some(v)
}

fn resident_group_budget(
    chains: usize,
    mut budgets: impl Iterator<Item = Option<usize>>,
) -> Result<Option<u32>, (u8, String)> {
    let budget = budgets.next().flatten();
    if budgets.any(|other| other != budget) {
        return Err(exec_err("resident MC group mixes evaluation budgets"));
    }
    let Some(cap) = budget else {
        return Ok(None);
    };
    if cap < chains {
        return Err(exec_err(
            "resident MC needs at least one evaluation per chain",
        ));
    }
    // The device reserves u32::MAX for unbounded search.
    if cap >= u32::MAX as usize {
        return Err(exec_err(
            "resident MC evaluation budget must be below u32::MAX",
        ));
    }
    Ok(Some(cap as u32))
}

// After initialization, state 2 is terminal. Its unused quota cannot be
// transferred to another chain or consumed by a later chunk.
fn resident_quota_spent<'a>(
    mut states: impl Iterator<Item = &'a fd_cuda::FdMcChainStateF32>,
) -> bool {
    states.all(|s| s.initialized == 2 || s.remaining_evals == 0)
}

fn resident_stop_reason<'a>(
    mut states: impl Iterator<Item = &'a fd_cuda::FdMcChainStateF32>,
    counted: bool,
    initialized: usize,
    has_candidates: bool,
) -> SearchStopReason {
    if counted && initialized == 0 {
        return SearchStopReason::AllChainsFailedInitialization;
    }
    if !has_candidates {
        return SearchStopReason::NoFeasiblePoses;
    }
    let exhausted = if counted {
        resident_quota_spent(states)
    } else {
        states.any(|s| s.budget_exhausted != 0)
    };
    if exhausted {
        SearchStopReason::EvaluationBudgetExhausted
    } else {
        SearchStopReason::Completed
    }
}

/// Decompose cumulative device chain counters into exact `(init_attempts,
/// proposal_local_failures, init_local_failures)`.
///
/// In `fd_vina_mc_chunk_f32`, each proposal attempt increments exactly one of
/// `proposals_accepted_mc`, `proposals_rejected_mc`, or `proposals_rejected_local`,
/// whereas failed initialization attempts (up to 4) increment only `proposals_rejected_local`.
fn resident_accounting(slice: &[fd_cuda::McChainSnapshot]) -> SearchAccounting {
    let mut accounting = SearchAccounting {
        chains_requested: slice.len(),
        ..SearchAccounting::default()
    };
    for snapshot in slice {
        let st = &snapshot.state;
        let (init_attempts, prop_failures, _) = decompose_resident_chain_accounting(st);
        accounting.chains_initialized += usize::from(st.initialized == 1);
        accounting.init_attempts += init_attempts;
        accounting.proposals_attempted += st.proposals_attempted as usize;
        accounting.proposals_accepted_mc += st.proposals_accepted_mc as usize;
        accounting.proposals_rejected_mc += st.proposals_rejected_mc as usize;
        accounting.proposals_rejected_local_failure += prop_failures;
        accounting.proposals_truncated_local += st.proposals_truncated_local as usize;
        accounting.proposals_infeasible += st.proposals_infeasible as usize;
        accounting.total_joint_evaluations += st.total_evaluations as usize;
        accounting.total_local_iterations += st.total_iterations as usize;
    }
    accounting.chains_failed_initialization =
        accounting.chains_requested - accounting.chains_initialized;
    accounting
}

fn decompose_resident_chain_accounting(st: &fd_cuda::FdMcChainStateF32) -> (usize, usize, usize) {
    let proposal_accepted_or_rejected = st
        .proposals_accepted_mc
        .saturating_add(st.proposals_rejected_mc);
    let proposal_local_failures = st
        .proposals_attempted
        .saturating_sub(proposal_accepted_or_rejected);
    let init_local_failures = st
        .proposals_rejected_local
        .saturating_sub(proposal_local_failures);
    let init_attempts = usize::from(st.initialized == 1) + init_local_failures as usize;
    (
        init_attempts,
        proposal_local_failures as usize,
        init_local_failures as usize,
    )
}

fn build_resident_chunk_options(config: &SearchConfig) -> Result<McChunkOptions, (u8, String)> {
    let lc = &config.local_opt;
    let initial_step = (lc.initial_step as f32).max(1e-6);
    Ok(McChunkOptions {
        optimizer: cuda_variant(lc.variant),
        local_opt: LocalOptOptions {
            max_iterations: u32::try_from(lc.max_iterations).map_err(exec_err)?,
            max_evaluations: u32::try_from(lc.max_evaluations).map_err(exec_err)?,
            max_line_search_steps: u32::try_from(lc.max_line_search_steps).map_err(exec_err)?,
            gradient_tolerance: (lc.gradient_tolerance as f32).max(1e-7),
            initial_step,
            min_step: (lc.min_step as f32).max(1e-10).min(initial_step),
            armijo_c1: lc.armijo_c1 as f32,
            backtrack_factor: lc.backtrack_factor as f32,
            max_chart_rotation_rad: (lc.rotation_chart_radius as f32).min(3.13),
        },
        local_opt_params: LocalOptVariantParams {
            lbfgs_history: (lc.lbfgs_history as u32).min(fd_cuda::FD_LBFGS_MAX_HISTORY),
            cautious_eps: lc.cautious_eps as f32,
            curvature_c2: lc.curvature_c2 as f32,
            adadelta_rho: lc.adadelta_rho as f32,
            adadelta_eps: lc.adadelta_eps as f32,
            adadelta_max_step_norm: lc.adadelta_max_step_norm as f32,
            ..LocalOptVariantParams::default()
        },
        chunk_steps: 0,
        max_init_attempts: resident_init_attempts(config.initial_poses.is_some()),
        temperature_energy: config.temperature_energy as f32,
        translation_step_angstrom: config.translation_step_angstrom as f32,
        rotation_step_rad: config.rotation_step_rad as f32,
        torsion_step_rad: config.torsion_step_rad as f32,
        prob_translation: config.mutation_probs.translation as f32,
        prob_rotation: config.mutation_probs.rotation as f32,
        prob_torsion: config.mutation_probs.torsion as f32,
        feasibility_tolerance: config.search_box.feasibility_tolerance_angstrom as f32,
    })
}

fn resident_pose_geometry(
    lead: &PreparedDock,
    raw: &LocalOptPoseF32,
) -> Option<(Pose, Vec<Vec3>, Vec<Vec3>)> {
    let [x, y, z] = raw.translation.map(f64::from);
    let [w, qx, qy, qz] = raw.orientation.map(f64::from);
    let pose = Pose {
        translation: Vec3::new(x, y, z),
        orientation: UnitQuaternion::new_normalized(w, qx, qy, qz).ok()?,
        torsions: {
            // A fallible collect loses the exact size hint and can grow the
            // buffer repeatedly for flexible ligands. Reject wrong sizes first.
            if raw.torsions.len() != lead.system.kinematics.joints().len() {
                return None;
            }
            let mut angles = Vec::with_capacity(raw.torsions.len());
            for &v in &raw.torsions {
                angles.push(wrap_angle_pi(f64::from(v)).ok()?);
            }
            angles
        },
    };
    let mut coords = vec![Vec3::ZERO; lead.system.kinematics.reference_coords().len()];
    // Both tree and reference apply_pose validate the pose and every output
    // atom (including H). Do not scan the entire output a second time.
    // Exact coordinates are needed before feasibility and strict RMSD tests.
    // Recovering the displacement from the stored absolute pivot loses bits.
    lead.system.kinematics.apply_pose(&pose, &mut coords).ok()?;
    let heavy = lead.heavy_indices.iter().map(|&i| coords[i]).collect();
    Some((pose, coords, heavy))
}

#[derive(Clone, Copy)]
enum SnapshotPose<'a> {
    Best,
    // Only a feasible best from this very snapshot may supply geometry.
    Current(Option<&'a CandidatePose>),
}

fn same_pose_bits(a: &LocalOptPoseF32, b: &LocalOptPoseF32) -> bool {
    a.translation.map(f32::to_bits) == b.translation.map(f32::to_bits)
        && a.orientation.map(f32::to_bits) == b.orientation.map(f32::to_bits)
        && a.torsions.len() == b.torsions.len()
        && a.torsions
            .iter()
            .zip(&b.torsions)
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn resident_snapshot_candidate(
    task: ResidentTask<'_>,
    snapshot: &fd_cuda::McChainSnapshot,
    source: SnapshotPose<'_>,
    pivot: Vec3,
    tolerance: f32,
    candidate_id: u64,
    chain_id: usize,
) -> Option<CandidatePose> {
    let st = &snapshot.state;
    let (raw, inter, intra, box_penalty, total, index, device_feasible) = match source {
        SnapshotPose::Best => (
            &snapshot.best_pose,
            st.best_inter_energy,
            st.best_intra_energy,
            st.best_box_penalty,
            st.best_total_energy,
            st.best_step,
            st.best_feasible != 0,
        ),
        // The current snapshot carries the last attempted proposal index, including rejections.
        SnapshotPose::Current(_) => (
            &snapshot.cur_pose,
            st.cur_inter_energy,
            st.cur_intra_energy,
            st.cur_box_penalty,
            st.cur_total_energy,
            st.proposal_index,
            st.cur_max_box_violation <= tolerance,
        ),
    };
    let energy = PoseEnergy {
        intermolecular: f64::from(inter),
        intramolecular: f64::from(intra),
        box_penalty: f64::from(box_penalty),
        constraint_penalty: 0.,
        search_objective: f64::from(total),
    };
    if !energy.is_finite() {
        return None;
    }
    // A new best often is also the accepted current. Keep both admissions,
    // IDs, proposal indices and independent feasibility/energy records, but
    // don't reconstruct identical FP64 coordinates or add the pivot twice.
    if let SnapshotPose::Current(Some(best)) = source {
        if same_pose_bits(raw, &snapshot.best_pose) {
            return Some(CandidatePose {
                candidate_id,
                proposal_index: index as usize,
                energy,
                feasible: device_feasible && best.feasible,
                ..best.clone()
            });
        }
    }
    let (pose, atom_coords, heavy_coords) = resident_pose_geometry(task.prepared, raw)?;
    let bounds = &task.config.search_box;
    let violation = bounds.max_violation(&heavy_coords);
    Some(CandidatePose {
        candidate_id,
        chain_id,
        proposal_index: index as usize,
        pose: Pose {
            translation: pose.translation + pivot,
            ..pose
        },
        energy,
        heavy_coords,
        atom_coords,
        local_termination: LocalTermination::BestStateNotConverged,
        local_truncated: false,
        local_evaluations: st.total_evaluations as usize,
        local_iterations: st.total_iterations as usize,
        max_box_violation_angstrom: violation,
        feasible: device_feasible && violation <= bounds.feasibility_tolerance_angstrom,
    })
}

fn require_current_snapshot(result: &fd_cuda::McChunkResult) -> Result<(), String> {
    if result.include_current {
        Ok(())
    } else {
        Err("resident MC consumer requires a current pose, received a best-only snapshot".into())
    }
}

fn admit_final_currents(
    task: ResidentTask<'_>,
    chains: &[fd_cuda::McChainSnapshot],
    pivot: Vec3,
    tolerance: f32,
    first_id: u64,
    pool: &mut Vec<CandidatePose>,
) -> usize {
    let original_len = pool.len();
    for (chain_id, snapshot) in chains.iter().enumerate() {
        // Final-only admission assigns IDs only to feasible poses. Reject a
        // failed device check before allocating and rebuilding FP64 geometry;
        // survivors still need the independent host check below.
        let device_feasible = snapshot.state.cur_max_box_violation <= tolerance;
        if snapshot.state.initialized != 1 || !device_feasible {
            continue;
        }
        let id = first_id + (pool.len() - original_len) as u64;
        if let Some(c) = resident_snapshot_candidate(
            task,
            snapshot,
            SnapshotPose::Current(None),
            pivot,
            tolerance,
            id,
            chain_id,
        )
        .filter(|c| c.feasible)
        {
            pool.push(c);
        }
    }
    pool.len() - original_len
}

#[allow(clippy::too_many_arguments)]
fn extract_resident_chunk_candidates(
    tasks: &[ResidentTask<'_>],
    num_chains: usize,
    pivot: Vec3,
    feasibility_tolerance: f32,
    chunk_steps: usize,
    chains: &[fd_cuda::McChainSnapshot],
    pools: &mut [Vec<CandidatePose>],
    bests: &mut [Option<CandidatePose>],
    next_ids: &mut [u64],
    prev_accepts: &mut [Vec<u32>],
    prev_best_keys: &mut [Vec<Option<(u32, u32)>>],
) -> Result<(), String> {
    let lead = tasks[0].prepared;
    for (t_idx, task) in tasks.iter().enumerate() {
        let started = task
            .prepared
            .resident_candidate_ns
            .as_ref()
            .map(|_| Instant::now());
        let tcfg = task.config;
        let previous_len = pools[t_idx].len();
        // The pool only grows during extraction, so indices survive reallocations.
        let mut best_in_pool = None;
        let mut best_objective = bests[t_idx].as_ref().map(|b| b.energy.search_objective);
        let slice = &chains[t_idx * num_chains..(t_idx + 1) * num_chains];
        for (chain_id, snapshot) in slice.iter().enumerate() {
            let st = &snapshot.state;
            let before_best = pools[t_idx].len();
            let mut push_pose = |current: bool| {
                let source = if current {
                    SnapshotPose::Current(pools[t_idx].get(before_best))
                } else {
                    SnapshotPose::Best
                };
                let Some(candidate) = resident_snapshot_candidate(
                    ResidentTask {
                        prepared: lead,
                        config: tcfg,
                    },
                    snapshot,
                    source,
                    pivot,
                    feasibility_tolerance,
                    next_ids[t_idx],
                    chain_id,
                ) else {
                    return;
                };
                next_ids[t_idx] += 1;
                let objective = candidate.energy.search_objective;
                if best_objective.is_none_or(|best| objective < best) {
                    best_objective = Some(objective);
                    if !candidate.feasible {
                        best_in_pool = None;
                        bests[t_idx] = Some(candidate);
                        return;
                    }
                    best_in_pool = Some(pools[t_idx].len());
                }
                if candidate.feasible {
                    pools[t_idx].push(candidate);
                }
            };

            if st.has_best != 0 {
                let best_key = (st.best_step, st.best_total_energy.to_bits());
                if prev_best_keys[t_idx][chain_id] != Some(best_key) {
                    prev_best_keys[t_idx][chain_id] = Some(best_key);
                    push_pose(false);
                }
            }
            let exact_cur_accept = chunk_steps == 1
                && st.initialized == 1
                && st.proposals_accepted_mc > prev_accepts[t_idx][chain_id];
            let exact_cur_init = chunk_steps == 0 && st.initialized == 1;
            if exact_cur_accept || exact_cur_init {
                push_pose(true);
            }
            prev_accepts[t_idx][chain_id] = st.proposals_accepted_mc;
        }
        // Publish before audit or clustering can fail or replace the pool.
        if let Some(index) = best_in_pool {
            bests[t_idx] = Some(pools[t_idx][index].clone());
        }
        if task.prepared.cfg.opt_ins.audit_resident_candidates {
            candidate_audit::ingress(&pools[t_idx][previous_len..])?;
        }
        if pools[t_idx].len() > tcfg.archive_capacity {
            let selected = cluster_top_k_in_place(
                &mut pools[t_idx],
                &ClusteringConfig {
                    rmsd_cutoff: tcfg.archive_rmsd_cutoff,
                    max_modes: tcfg.archive_capacity,
                    energy_window: tcfg.energy_window,
                    metric: tcfg.rmsd_metric.clone(),
                },
            );
            task.prepared.record_resident_candidates(started);
            selected.map_err(|e| SearchError::from(e).to_string())?;
        } else {
            task.prepared.record_resident_candidates(started);
        }
        if task.prepared.cfg.opt_ins.audit_resident_candidates {
            candidate_audit::chunk(chunk_steps, &pools[t_idx])?;
        }
    }
    Ok(())
}

#[cfg(test)]
fn fixture(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(rel)
}

#[cfg(test)]
mod tests;
