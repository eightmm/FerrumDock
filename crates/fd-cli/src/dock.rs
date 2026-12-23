//! `ferrumdock dock` subcommand: validated CPU and CUDA Monte Carlo + local
//! minimization docking wired directly to [`fd_optim::mc_search`] and
//! [`fd_optim::rmsd`], with atomic run-directory output.

mod ad4_search;
mod candidate_audit;
mod pockets;
mod population;
mod ragged_mc;
mod resident_lga;
mod steric_cooperative;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod steric_resident;
pub(crate) use population::validate_device_diversity;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use fd_chem::ensemble::EnsembleMember;
#[cfg(test)]
use fd_chem::load_prepared_molecule;
use fd_chem::{
    build_molecular_system_with_profile, sha256_hex, BondOrder, Element, PreparedMolecule,
};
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
    cluster_top_k, compute_rmsd, direct_rmsd, validate_pose_geometry, AutomorphismGroup,
    ChiralCenterConstraint, ClusteringConfig, DiversePoseCandidate, DoubleBondConstraint,
    DoubleBondParity, GeometryCheckConfig, GraphNodeLabel, RmsdError, RmsdMetric,
    StereoConstraints, StereoParity, DEFAULT_RMSD_CUTOFF_ANGSTROM,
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
    EffortSummary, MoleculeInputSummary, PoseGeometrySummary, PoseRefinementRecord,
    RefinementSelection, RunManifestInput, RunStatus, SearchStrategyBudget, TimingSummaryMs,
};
use crate::restraints_json::{load_restraints_file, RestraintsFile};
use crate::writer::{format_poses_pdbqt, format_poses_sdf, OutputMetadata, PoseOutputRecord};
#[cfg(test)]
use fd_cli::cuda_runtime::cuda_grid_header;
pub(crate) use fd_cli::cuda_runtime::grid_node_counts;
use fd_cli::cuda_runtime::{
    build_cuda_grid, build_cuda_ligand_desc, cuda_opt_options, cuda_opt_outcome, cuda_opt_start,
    cuda_variant, cuda_variant_params,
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

/// Automatic effort policy for omitted budget flags. `dock --resident-mc` and
/// the explicit `screen` preset `resident-wide@1` select the resident policy.
/// Screen without that preset, ensemble and pocket configurations keep
/// `dof-scaled-v1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum AutoBudgetPolicy {
    #[default]
    DofScaledV1,
    CudaResidentWideV1 {
        auto_exhaustiveness: bool,
    },
    StericCooperativeV1 {
        auto_exhaustiveness: bool,
        evaluation_cap: usize,
    },
}
const MAX_DIRECT_REFINE_EVALS_PER_POSE: usize = 256;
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

const MAX_RMSD_AUTOMORPHISMS: usize = 1024;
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

fn element_atomic_number(element: Element) -> u64 {
    match element {
        Element::H => 1,
        Element::C => 6,
        Element::N => 7,
        Element::O => 8,
        Element::P => 15,
        Element::S => 16,
        Element::F => 9,
        Element::I => 53,
        Element::Mg => 12,
        Element::Mn => 25,
        Element::Zn => 30,
        Element::Ca => 20,
        Element::Fe => 26,
        Element::Cl => 17,
        Element::Br => 35,
        Element::Si => 14,
        Element::At => 85,
    }
}

#[derive(Clone)]
struct RmsdMetricInfo {
    metric: RmsdMetric,
    metric_name: &'static str,
    exact: bool,
    automorphism_count: usize,
    symmetry_fallback: Option<&'static str>,
}

const TETRA_STEREO_MIN_VOLUME_A3: f64 = 0.2;

fn heavy_signed_tetra_volume(
    coords: &[Vec3],
    center: usize,
    neighbors: &[usize],
    implicit_h: bool,
) -> f64 {
    if implicit_h {
        if neighbors.len() != 3 {
            return 0.0;
        }
        let c = coords[center];
        let v0 = coords[neighbors[0]] - c;
        let v1 = coords[neighbors[1]] - c;
        let v2 = coords[neighbors[2]] - c;
        v0.dot(v1.cross(v2))
    } else {
        if neighbors.len() != 4 {
            return 0.0;
        }
        let p0 = coords[neighbors[0]];
        let v1 = coords[neighbors[1]] - p0;
        let v2 = coords[neighbors[2]] - p0;
        let v3 = coords[neighbors[3]] - p0;
        v1.dot(v2.cross(v3))
    }
}

/// Deterministic 1-WL color refinement on the heavy-atom graph so achiral
/// centers with constitutionally equivalent substituents (e.g. tert-butyl,
/// isopropyl, `-C(CH3)2=`) are not falsely constrained as stereogenic.
fn wl_heavy_colors(
    heavy_labels: &[GraphNodeLabel],
    heavy_bonds: &[(usize, usize, u8)],
) -> Vec<usize> {
    let n = heavy_labels.len();
    let mut adj: Vec<Vec<(u8, usize)>> = vec![Vec::new(); n];
    for &(a, b, tag) in heavy_bonds {
        adj[a].push((tag, b));
        adj[b].push((tag, a));
    }
    let mut colors = vec![0usize; n];
    {
        let mut init_map: BTreeMap<GraphNodeLabel, usize> = BTreeMap::new();
        for (i, &lbl) in heavy_labels.iter().enumerate() {
            let next_id = init_map.len();
            colors[i] = *init_map.entry(lbl).or_insert(next_id);
        }
    }
    for _ in 0..n {
        let mut sigs: Vec<(usize, Vec<(u8, usize)>)> = Vec::with_capacity(n);
        for i in 0..n {
            let mut neigh: Vec<(u8, usize)> =
                adj[i].iter().map(|&(tag, nb)| (tag, colors[nb])).collect();
            neigh.sort_unstable();
            sigs.push((colors[i], neigh));
        }
        let mut map: BTreeMap<(usize, Vec<(u8, usize)>), usize> = BTreeMap::new();
        let mut next_colors = vec![0usize; n];
        for (i, sig) in sigs.into_iter().enumerate() {
            let next_id = map.len();
            next_colors[i] = *map.entry(sig).or_insert(next_id);
        }
        if next_colors == colors {
            break;
        }
        colors = next_colors;
    }
    colors
}

fn component_ids_without(skip: usize, heavy_adj: &[Vec<(usize, BondOrder, bool)>]) -> Vec<usize> {
    let n = heavy_adj.len();
    let mut comp = vec![usize::MAX; n];
    let mut queue = std::collections::VecDeque::new();
    let mut next_comp = 0usize;
    for start in 0..n {
        if start == skip || comp[start] != usize::MAX {
            continue;
        }
        comp[start] = next_comp;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            for &(nb, _, _) in &heavy_adj[u] {
                if nb != skip && comp[nb] == usize::MAX {
                    comp[nb] = next_comp;
                    queue.push_back(nb);
                }
            }
        }
        next_comp += 1;
    }
    comp
}

const MAX_BRANCH_ISO_VISITS: usize = 16_384;

fn local_induced_perm_sign(mapped: &[usize], target: &[usize]) -> Option<i8> {
    let k = mapped.len();
    if k != target.len() || k > 4 {
        return None;
    }
    let mut pos = [0usize; 4];
    let mut used = [false; 4];
    for (i, &val) in mapped.iter().enumerate() {
        let j = target.iter().position(|&t| t == val)?;
        if used[j] {
            return None;
        }
        used[j] = true;
        pos[i] = j;
    }
    let mut inversions = 0usize;
    for i in 0..k {
        for j in (i + 1)..k {
            if pos[i] > pos[j] {
                inversions += 1;
            }
        }
    }
    Some(if inversions.is_multiple_of(2) { 1 } else { -1 })
}

fn local_chiral_ready(
    perm: &[usize],
    src: &ChiralCenterConstraint,
    chiral_by_center: &[Option<&ChiralCenterConstraint>],
) -> bool {
    let dst_atom = perm[src.center_atom];
    if dst_atom == usize::MAX {
        return true;
    }
    let Some(dst) = chiral_by_center[dst_atom] else {
        return false;
    };
    if src.implicit_hydrogen != dst.implicit_hydrogen || src.neighbors.len() != dst.neighbors.len()
    {
        return false;
    }
    let mut mapped = [0usize; 4];
    let k = src.neighbors.len();
    for (i, &nb) in src.neighbors.iter().enumerate() {
        let m = perm[nb];
        if m == usize::MAX {
            return true;
        }
        mapped[i] = m;
    }
    let Some(sign) = local_induced_perm_sign(&mapped[..k], &dst.neighbors) else {
        return false;
    };
    match (src.parity, dst.parity) {
        (StereoParity::Unspecified, StereoParity::Unspecified) => true,
        (StereoParity::Unspecified, _) | (_, StereoParity::Unspecified) => false,
        (a, b) if a == b => sign == 1,
        _ => sign == -1,
    }
}

fn local_double_bond_ready(
    perm: &[usize],
    src: &DoubleBondConstraint,
    db_by_pair: &BTreeMap<(usize, usize), &DoubleBondConstraint>,
) -> bool {
    let a_prime = perm[src.atom_a];
    let b_prime = perm[src.atom_b];
    if a_prime == usize::MAX || b_prime == usize::MAX {
        return true;
    }
    let key = (a_prime.min(b_prime), a_prime.max(b_prime));
    let Some(&dst) = db_by_pair.get(&key) else {
        return false;
    };
    if !src.stereo.is_directional() {
        return dst.stereo == src.stereo;
    }
    let (target_ref_a, target_ref_b) = if a_prime == dst.atom_a && b_prime == dst.atom_b {
        (dst.ref_a, dst.ref_b)
    } else {
        (dst.ref_b, dst.ref_a)
    };
    match (src.ref_a, src.ref_b, target_ref_a, target_ref_b) {
        (Some(sra), Some(srb), Some(dra), Some(drb)) => {
            let mra = perm[sra];
            let mrb = perm[srb];
            if mra == usize::MAX || mrb == usize::MAX {
                return true;
            }
            let flipped = (mra != dra) ^ (mrb != drb);
            let expected = if flipped {
                src.stereo.flipped()
            } else {
                src.stereo
            };
            dst.stereo == expected
        }
        (None, None, None, None) => dst.stereo == src.stereo,
        _ => false,
    }
}

struct TetraCandidate {
    constraint: ChiralCenterConstraint,
    comp: Vec<usize>,
    repeated_ring_comps: Vec<usize>,
    terminal_chalcogen: Vec<Option<(Element, Option<u16>)>>,
    can_res_chalcogen: bool,
}

struct DoubleBondCandidate {
    constraint: DoubleBondConstraint,
    na: Vec<usize>,
    nb: Vec<usize>,
    comp_a: Vec<usize>,
    comp_b: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BranchStereoEquiv {
    Equivalent,
    Distinct,
    Bounded,
}

/// Check whether two disjoint branches rooted at `a` and `b` off `hi`
/// (`comp[a] != comp[b]` and `heavy_colors[a] == heavy_colors[b]`) admit at least
/// one stereo-preserving rooted isomorphism mapping `hi -> hi` and `a -> b`.
#[allow(clippy::too_many_arguments)]
fn are_acyclic_branches_stereo_equiv(
    hi: usize,
    a: usize,
    b: usize,
    comp: &[usize],
    heavy_colors: &[usize],
    bond_tag_adj: &[BTreeMap<usize, u8>],
    tetra_candidates: &[TetraCandidate],
    keep_tetra: &[bool],
    db_candidates: &[DoubleBondCandidate],
    keep_db: &[bool],
    visit_limit: usize,
) -> BranchStereoEquiv {
    if heavy_colors[a] != heavy_colors[b] || bond_tag_adj[hi].get(&a) != bond_tag_adj[hi].get(&b) {
        return BranchStereoEquiv::Distinct;
    }
    let n = heavy_colors.len();
    let comp_a = comp[a];
    let comp_b = comp[b];
    if comp_a == comp_b {
        return BranchStereoEquiv::Distinct;
    }
    let mut va = Vec::new();
    let mut vb = Vec::new();
    let mut in_va = vec![false; n];
    let mut in_vb = vec![false; n];
    for (v, &c) in comp.iter().enumerate() {
        if c == comp_a {
            in_va[v] = true;
            va.push(v);
        } else if c == comp_b {
            in_vb[v] = true;
            vb.push(v);
        }
    }
    if va.len() != vb.len() {
        return BranchStereoEquiv::Distinct;
    }

    let mut chiral_by_center: Vec<Option<&ChiralCenterConstraint>> = vec![None; n];
    let mut chiral_involved: Vec<Vec<&ChiralCenterConstraint>> = vec![Vec::new(); n];
    let mut chiral_a_count = 0usize;
    let mut chiral_b_count = 0usize;
    for (cand, &kept) in tetra_candidates.iter().zip(keep_tetra.iter()) {
        if !kept {
            continue;
        }
        let c = &cand.constraint;
        if in_va[c.center_atom] {
            chiral_a_count += 1;
            chiral_by_center[c.center_atom] = Some(c);
            chiral_involved[c.center_atom].push(c);
            for &nb in &c.neighbors {
                chiral_involved[nb].push(c);
            }
        } else if in_vb[c.center_atom] {
            chiral_b_count += 1;
            chiral_by_center[c.center_atom] = Some(c);
        }
    }

    let mut db_by_pair: BTreeMap<(usize, usize), &DoubleBondConstraint> = BTreeMap::new();
    let mut db_inc_count = vec![0usize; n];
    let mut db_involved: Vec<Vec<&DoubleBondConstraint>> = vec![Vec::new(); n];
    let mut db_a_count = 0usize;
    let mut db_b_count = 0usize;
    for (cand, &kept) in db_candidates.iter().zip(keep_db.iter()) {
        if !kept {
            continue;
        }
        let db = &cand.constraint;
        let in_a_both = in_va[db.atom_a] && in_va[db.atom_b];
        let in_b_both = in_vb[db.atom_a] && in_vb[db.atom_b];
        if in_a_both {
            db_a_count += 1;
            db_inc_count[db.atom_a] += 1;
            db_inc_count[db.atom_b] += 1;
            db_involved[db.atom_a].push(db);
            db_involved[db.atom_b].push(db);
            if let Some(ra) = db.ref_a {
                db_involved[ra].push(db);
            }
            if let Some(rb) = db.ref_b {
                db_involved[rb].push(db);
            }
        } else if in_b_both {
            db_b_count += 1;
            db_inc_count[db.atom_a] += 1;
            db_inc_count[db.atom_b] += 1;
            let key = (db.atom_a.min(db.atom_b), db.atom_a.max(db.atom_b));
            db_by_pair.insert(key, db);
        }
    }

    if chiral_a_count != chiral_b_count || db_a_count != db_b_count {
        return BranchStereoEquiv::Distinct;
    }
    if chiral_a_count == 0 && db_a_count == 0 {
        return BranchStereoEquiv::Equivalent;
    }

    let chiral_sig = |u: usize| {
        chiral_by_center[u].map(|c| {
            (
                c.implicit_hydrogen,
                c.neighbors.len(),
                c.parity != StereoParity::Unspecified,
            )
        })
    };
    if chiral_sig(a) != chiral_sig(b) || db_inc_count[a] != db_inc_count[b] {
        return BranchStereoEquiv::Distinct;
    }

    let vb_rem: Vec<usize> = vb.into_iter().filter(|&v| v != b).collect();
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &va {
        if u == a {
            continue;
        }
        let sig_u = (heavy_colors[u], chiral_sig(u), db_inc_count[u]);
        for &v in &vb_rem {
            if sig_u == (heavy_colors[v], chiral_sig(v), db_inc_count[v]) {
                buckets[u].push(v);
            }
        }
        if buckets[u].is_empty() {
            return BranchStereoEquiv::Distinct;
        }
    }

    // Connected DFS preorder from `a`: every vertex `u` after `a` has an already-mapped
    // neighbor, so `adj_ok` immediately prunes candidate pools and each subtree closes its
    // stereo constraints before sibling subtrees are branched.
    let mut visited_ord = vec![false; n];
    visited_ord[hi] = true;
    visited_ord[a] = true;
    let mut order = Vec::with_capacity(va.len().saturating_sub(1));
    fn push_dfs_order(
        u: usize,
        in_va: &[bool],
        bond_tag_adj: &[BTreeMap<usize, u8>],
        buckets: &[Vec<usize>],
        visited_ord: &mut [bool],
        order: &mut Vec<usize>,
    ) {
        let mut children: Vec<usize> = bond_tag_adj[u]
            .keys()
            .copied()
            .filter(|&nb| in_va[nb] && !visited_ord[nb])
            .collect();
        children.sort_by_key(|&nb| (buckets[nb].len(), usize::MAX - bond_tag_adj[nb].len(), nb));
        for nb in children {
            if visited_ord[nb] {
                continue;
            }
            visited_ord[nb] = true;
            order.push(nb);
            push_dfs_order(nb, in_va, bond_tag_adj, buckets, visited_ord, order);
        }
    }
    push_dfs_order(
        a,
        &in_va,
        bond_tag_adj,
        &buckets,
        &mut visited_ord,
        &mut order,
    );

    let mut perm = vec![usize::MAX; n];
    let mut used = vec![false; n];
    perm[hi] = hi;
    used[hi] = true;
    perm[a] = b;
    used[b] = true;

    let seed_ok = chiral_involved[a]
        .iter()
        .all(|c| local_chiral_ready(&perm, c, &chiral_by_center))
        && db_involved[a]
            .iter()
            .all(|db| local_double_bond_ready(&perm, db, &db_by_pair));
    if !seed_ok {
        return BranchStereoEquiv::Distinct;
    }

    struct IsoCtx<'a> {
        order: &'a [usize],
        bond_tag_adj: &'a [BTreeMap<usize, u8>],
        buckets: &'a [Vec<usize>],
        chiral_by_center: &'a [Option<&'a ChiralCenterConstraint>],
        chiral_involved: &'a [Vec<&'a ChiralCenterConstraint>],
        db_by_pair: &'a BTreeMap<(usize, usize), &'a DoubleBondConstraint>,
        db_involved: &'a [Vec<&'a DoubleBondConstraint>],
        perm: &'a mut [usize],
        used: &'a mut [bool],
        visit_limit: usize,
        visits: usize,
        found: bool,
        aborted: bool,
    }

    fn dfs_iso(depth: usize, ctx: &mut IsoCtx<'_>) {
        if ctx.found || ctx.aborted {
            return;
        }
        ctx.visits += 1;
        if ctx.visits > ctx.visit_limit {
            ctx.aborted = true;
            return;
        }
        if depth == ctx.order.len() {
            ctx.found = true;
            return;
        }
        let u = ctx.order[depth];
        for &v in &ctx.buckets[u] {
            if ctx.used[v] {
                continue;
            }
            let adj_ok = ctx.bond_tag_adj[u].iter().all(|(&u_nb, &tag)| {
                let v_nb = ctx.perm[u_nb];
                v_nb == usize::MAX || ctx.bond_tag_adj[v].get(&v_nb) == Some(&tag)
            });
            if !adj_ok {
                continue;
            }
            ctx.perm[u] = v;
            ctx.used[v] = true;

            let stereo_ok = ctx.chiral_involved[u]
                .iter()
                .all(|c| local_chiral_ready(ctx.perm, c, ctx.chiral_by_center))
                && ctx.db_involved[u]
                    .iter()
                    .all(|db| local_double_bond_ready(ctx.perm, db, ctx.db_by_pair));
            if stereo_ok {
                dfs_iso(depth + 1, ctx);
            }

            ctx.used[v] = false;
            ctx.perm[u] = usize::MAX;
            if ctx.found || ctx.aborted {
                return;
            }
        }
    }

    let mut ctx = IsoCtx {
        order: &order,
        bond_tag_adj,
        buckets: &buckets,
        chiral_by_center: &chiral_by_center,
        chiral_involved: &chiral_involved,
        db_by_pair: &db_by_pair,
        db_involved: &db_involved,
        perm: &mut perm,
        used: &mut used,
        visit_limit,
        visits: 0,
        found: false,
        aborted: false,
    };
    dfs_iso(0, &mut ctx);
    if ctx.found {
        BranchStereoEquiv::Equivalent
    } else if ctx.aborted {
        BranchStereoEquiv::Bounded
    } else {
        BranchStereoEquiv::Distinct
    }
}

/// Derive tetrahedral and E/Z stereochemical constraints from the declared
/// covalent graph and 3D reference coordinates so constitutional automorphisms
/// cannot invert true chiral centers, pseudoasymmetric centers, or ring
/// para-stereocenters (e.g. 1,4-dimethylcyclohexane) while leaving achiral
/// symmetric branches (tert-butyl, isopropyl, gem-dimethyl, benzhydryl)
/// unconstrained. Returns `(constraints, branch_search_bounded)`.
#[cfg(test)]
fn derive_stereo_constraints(
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    heavy_labels: &[GraphNodeLabel],
    heavy_bonds: &[(usize, usize, u8)],
    heavy_arom: &[bool],
    attached_h: &[u16],
    heavy_adj: &[Vec<(usize, BondOrder, bool)>],
) -> (StereoConstraints, bool) {
    derive_stereo_constraints_with_limit(
        ligand,
        heavy_indices,
        heavy_labels,
        heavy_bonds,
        heavy_arom,
        attached_h,
        heavy_adj,
        MAX_BRANCH_ISO_VISITS,
    )
}

#[allow(clippy::too_many_arguments)]
fn derive_stereo_constraints_with_limit(
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    heavy_labels: &[GraphNodeLabel],
    heavy_bonds: &[(usize, usize, u8)],
    heavy_arom: &[bool],
    attached_h: &[u16],
    heavy_adj: &[Vec<(usize, BondOrder, bool)>],
    visit_limit: usize,
) -> (StereoConstraints, bool) {
    let n = heavy_indices.len();
    let heavy_colors = wl_heavy_colors(heavy_labels, heavy_bonds);
    let mut bond_tag_adj: Vec<BTreeMap<usize, u8>> = vec![BTreeMap::new(); n];
    for &(a, b, tag) in heavy_bonds {
        bond_tag_adj[a].insert(b, tag);
        bond_tag_adj[b].insert(a, tag);
    }
    let heavy_coords: Vec<Vec3> = heavy_indices
        .iter()
        .map(|&idx| ligand.atoms[idx].raw.position_angstrom)
        .collect();

    let mut tetra_candidates: Vec<TetraCandidate> = Vec::new();
    for (hi, adj) in heavy_adj.iter().enumerate() {
        if heavy_arom[hi] {
            continue;
        }
        if adj
            .iter()
            .any(|&(_, order, arom)| arom || order == BondOrder::Triple)
        {
            continue;
        }
        let atom = &ligand.atoms[heavy_indices[hi]];
        let elem = atom.element;
        let double_bond_count = adj
            .iter()
            .filter(|&&(_, order, arom)| !arom && order == BondOrder::Double)
            .count();
        // Skip doubly bonded centers except tetrahedral hypervalent P and S:
        // - P with total coordination 4 and <=2 double bonds (e.g. P=O phosphine oxides, P(=O)H)
        // - S with total coordination 3 or 4 and <=2 double bonds (e.g. sulfoxides, sulfoximines)
        let total_ligands = adj.len() + usize::from(attached_h[hi]);
        let allow_double_bonds = match elem {
            Element::P => {
                (total_ligands == 3 && double_bond_count == 0)
                    || (total_ligands == 4 && double_bond_count <= 2)
            }
            Element::S => matches!(total_ligands, 3 | 4) && double_bond_count <= 2,
            _ => double_bond_count == 0,
        };
        if !allow_double_bonds {
            continue;
        }
        let mut neighbors: Vec<usize> = adj.iter().map(|&(nb, _, _)| nb).collect();
        neighbors.sort_unstable();
        let non_inverting_three_coord =
            matches!(elem, Element::C | Element::Si | Element::P | Element::S)
                || (elem == Element::N
                    && (attached_h[hi] == 1 || atom.formal_charge.is_some_and(|q| q > 0)));
        let (vol, implicit_hydrogen) = match (neighbors.len(), attached_h[hi]) {
            // 4-coordinate tetrahedral C/N+/P/S/Si (excludes unknown/metal coordination).
            (4, 0)
                if matches!(
                    elem,
                    Element::C | Element::N | Element::P | Element::S | Element::Si
                ) =>
            {
                (
                    heavy_signed_tetra_volume(&heavy_coords, hi, &neighbors, false),
                    false,
                )
            }
            // Handles explicit-H / united-atom tetrahedral centers plus non-inverting
            // protonated ammonium ([NH+]), phosphines (P), sulfonium (S+), and S=O sulfoxides,
            // while excluding neutral inverting tertiary amines (attached_h == 0, q <= 0).
            (3, 0 | 1) if non_inverting_three_coord => (
                heavy_signed_tetra_volume(&heavy_coords, hi, &neighbors, true),
                true,
            ),
            _ => continue,
        };
        if vol.abs() <= TETRA_STEREO_MIN_VOLUME_A3 {
            continue;
        }
        let comp = component_ids_without(hi, heavy_adj);
        let can_res_chalcogen = matches!(elem, Element::P | Element::S) && double_bond_count >= 1;
        let terminal_chalcogen: Vec<Option<(Element, Option<u16>)>> = neighbors
            .iter()
            .map(|&nb| {
                let nb_atom = &ligand.atoms[heavy_indices[nb]];
                (heavy_adj[nb].len() == 1
                    && attached_h[nb] == 0
                    && matches!(nb_atom.element, Element::O | Element::S))
                .then_some((nb_atom.element, nb_atom.isotope))
            })
            .collect();
        let mut repeated_ring_comps = Vec::new();
        for (i, &a) in neighbors.iter().enumerate() {
            for (j, &b) in neighbors.iter().enumerate().skip(i + 1) {
                let res_chalcogen_equiv = can_res_chalcogen
                    && terminal_chalcogen[i].is_some()
                    && terminal_chalcogen[i] == terminal_chalcogen[j];
                if comp[a] == comp[b]
                    && (heavy_colors[a] == heavy_colors[b] || res_chalcogen_equiv)
                    && !repeated_ring_comps.contains(&comp[a])
                {
                    repeated_ring_comps.push(comp[a]);
                }
            }
        }
        tetra_candidates.push(TetraCandidate {
            constraint: ChiralCenterConstraint {
                center_atom: hi,
                neighbors,
                parity: if vol > 0.0 {
                    StereoParity::Cw
                } else {
                    StereoParity::Ccw
                },
                implicit_hydrogen,
            },
            comp,
            repeated_ring_comps,
            terminal_chalcogen,
            can_res_chalcogen,
        });
    }

    let mut db_candidates: Vec<DoubleBondCandidate> = Vec::new();
    let mut seen_db = BTreeSet::new();
    for (ha, adj_a) in heavy_adj.iter().enumerate() {
        for &(hb, order, arom) in adj_a {
            if arom || order != BondOrder::Double || ha >= hb {
                continue;
            }
            if !seen_db.insert((ha, hb)) {
                continue;
            }
            let na: Vec<usize> = adj_a
                .iter()
                .map(|&(nb, _, _)| nb)
                .filter(|&nb| nb != hb)
                .collect();
            let nb: Vec<usize> = heavy_adj[hb]
                .iter()
                .map(|&(nc, _, _)| nc)
                .filter(|&nc| nc != ha)
                .collect();
            let valid_end = |end: usize, nx: &[usize]| -> bool {
                (nx.len() == 1 && attached_h[end] <= 1) || (nx.len() == 2 && attached_h[end] == 0)
            };
            if !valid_end(ha, &na) || !valid_end(hb, &nb) {
                continue;
            }
            let ra = na[0];
            let rb = nb[0];
            if ra == rb {
                continue;
            }
            let u = heavy_coords[hb] - heavy_coords[ha];
            let u_norm_sq = u.norm_sq();
            if u_norm_sq <= 1e-6 {
                continue;
            }
            let va = heavy_coords[ra] - heavy_coords[ha];
            let vb = heavy_coords[rb] - heavy_coords[hb];
            let va_perp = va - u * (va.dot(u) / u_norm_sq);
            let vb_perp = vb - u * (vb.dot(u) / u_norm_sq);
            if va_perp.norm() > 0.1 && vb_perp.norm() > 0.1 {
                let dot = va_perp.dot(vb_perp);
                if dot.abs() > 1e-3 {
                    db_candidates.push(DoubleBondCandidate {
                        constraint: DoubleBondConstraint {
                            atom_a: ha,
                            atom_b: hb,
                            ref_a: Some(ra),
                            ref_b: Some(rb),
                            stereo: if dot > 0.0 {
                                DoubleBondParity::Z
                            } else {
                                DoubleBondParity::E
                            },
                        },
                        na,
                        nb,
                        comp_a: component_ids_without(ha, heavy_adj),
                        comp_b: component_ids_without(hb, heavy_adj),
                    });
                }
            }
        }
    }

    // Jointly prune non-stereogenic tetrahedral candidates and geometric double bonds
    // until a fixed point: two constitutionally equal acyclic branches only collapse
    // a tetrahedral center or E/Z bond when they also admit a stereo-preserving
    // isomorphism under surviving constraints, preserving pseudoasymmetric centers
    // (r/s, E/Z) while dropping true achiral/ring-solitary centers.
    let mut keep_tetra = vec![true; tetra_candidates.len()];
    let mut keep_db = vec![true; db_candidates.len()];
    let mut branch_search_bounded;
    loop {
        let mut changed = false;
        branch_search_bounded = false;
        for i in 0..tetra_candidates.len() {
            if !keep_tetra[i] {
                continue;
            }
            let cand = &tetra_candidates[i];
            let hi = cand.constraint.center_atom;
            let k = cand.constraint.neighbors.len();
            let mut has_acyclic_duplicate = false;
            let mut equiv = [[false; 4]; 4];
            for r in 0..k {
                equiv[r][r] = true;
                for c in (r + 1)..k {
                    let a = cand.constraint.neighbors[r];
                    let b = cand.constraint.neighbors[c];
                    let res_equiv = cand.can_res_chalcogen
                        && cand.terminal_chalcogen[r].is_some()
                        && cand.terminal_chalcogen[r] == cand.terminal_chalcogen[c];
                    let is_eq = if cand.comp[a] == cand.comp[b] {
                        res_equiv || heavy_colors[a] == heavy_colors[b]
                    } else if res_equiv {
                        true
                    } else if heavy_colors[a] == heavy_colors[b] {
                        match are_acyclic_branches_stereo_equiv(
                            hi,
                            a,
                            b,
                            &cand.comp,
                            &heavy_colors,
                            &bond_tag_adj,
                            &tetra_candidates,
                            &keep_tetra,
                            &db_candidates,
                            &keep_db,
                            visit_limit,
                        ) {
                            BranchStereoEquiv::Equivalent => true,
                            BranchStereoEquiv::Distinct => false,
                            BranchStereoEquiv::Bounded => {
                                branch_search_bounded = true;
                                false
                            }
                        }
                    } else {
                        false
                    };
                    if is_eq {
                        equiv[r][c] = true;
                        equiv[c][r] = true;
                        if cand.comp[a] != cand.comp[b] {
                            has_acyclic_duplicate = true;
                            break;
                        }
                    }
                }
                if has_acyclic_duplicate {
                    break;
                }
            }
            let has_triple_equal =
                (0..k).any(|r| equiv[r][..k].iter().filter(|&&e| e).count() >= 3);
            let ring_valid = cand.repeated_ring_comps.iter().all(|&rc| {
                (0..tetra_candidates.len()).any(|j| {
                    j != i
                        && keep_tetra[j]
                        && cand.comp[tetra_candidates[j].constraint.center_atom] == rc
                })
            });
            if has_acyclic_duplicate || has_triple_equal || !ring_valid {
                keep_tetra[i] = false;
                changed = true;
            }
        }

        for d in 0..db_candidates.len() {
            if !keep_db[d] {
                continue;
            }
            let cand = &db_candidates[d];
            let mut end_has_equiv = |end: usize, nx: &[usize], comp_end: &[usize]| -> bool {
                if nx.len() != 2 {
                    return false;
                }
                let (x, y) = (nx[0], nx[1]);
                if heavy_colors[x] != heavy_colors[y] {
                    return false;
                }
                if comp_end[x] == comp_end[y] {
                    true
                } else {
                    match are_acyclic_branches_stereo_equiv(
                        end,
                        x,
                        y,
                        comp_end,
                        &heavy_colors,
                        &bond_tag_adj,
                        &tetra_candidates,
                        &keep_tetra,
                        &db_candidates,
                        &keep_db,
                        visit_limit,
                    ) {
                        BranchStereoEquiv::Equivalent => true,
                        BranchStereoEquiv::Distinct => false,
                        BranchStereoEquiv::Bounded => {
                            branch_search_bounded = true;
                            false
                        }
                    }
                }
            };
            if end_has_equiv(cand.constraint.atom_a, &cand.na, &cand.comp_a)
                || end_has_equiv(cand.constraint.atom_b, &cand.nb, &cand.comp_b)
            {
                keep_db[d] = false;
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    let tetrahedral_centers: Vec<ChiralCenterConstraint> = tetra_candidates
        .into_iter()
        .zip(keep_tetra)
        .filter(|(_, k)| *k)
        .map(|(c, _)| c.constraint)
        .collect();
    let double_bonds: Vec<DoubleBondConstraint> = db_candidates
        .into_iter()
        .zip(keep_db)
        .filter(|(_, k)| *k)
        .map(|(c, _)| c.constraint)
        .collect();

    (
        StereoConstraints {
            tetrahedral_centers,
            double_bonds,
            ..StereoConstraints::default()
        },
        branch_search_bounded,
    )
}

const MAX_ENUM_VISITS: usize = 250_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnumFallback {
    Exact,
    AutomorphismCap,
    VisitCap,
    RawFallback,
}

/// Enumerate stereo-constrained graph automorphisms using global WL colors,
/// connected DFS vertex ordering per component, and a hard partial-assignment
/// visit budget so reordered paths (e.g. C30 alkanes) never stall and bounded
/// searches surface explicit approximate provenance.
fn enumerate_stereo_automorphisms(
    labels: &[GraphNodeLabel],
    bonds: &[(usize, usize, u8)],
    stereo: &StereoConstraints,
    max_automorphisms: usize,
    visit_limit: usize,
) -> Result<(AutomorphismGroup, EnumFallback), RmsdError> {
    let n = labels.len();
    if n == 0 {
        return Err(RmsdError::EmptyCoordinates);
    }
    let mut adj: Vec<BTreeMap<usize, u8>> = vec![BTreeMap::new(); n];
    for &(a, b, tag) in bonds {
        if a >= n || b >= n || a == b {
            return Err(RmsdError::InvalidInput("invalid bond endpoint in graph"));
        }
        if adj[a].insert(b, tag).is_some() {
            return Err(RmsdError::InvalidInput("duplicate bond in graph"));
        }
        adj[b].insert(a, tag);
    }
    stereo.validate(n)?;
    if max_automorphisms == 0 || visit_limit == 0 {
        return Ok((AutomorphismGroup::identity(n)?, EnumFallback::RawFallback));
    }

    let wl_colors = wl_heavy_colors(labels, bonds);

    let mut atom_eq_class: Vec<Option<u32>> = vec![None; n];
    for eq in &stereo.equivalence_classes {
        for &atom in &eq.atom_indices {
            atom_eq_class[atom] = Some(eq.class_id);
        }
    }

    let mut chiral_by_center: Vec<Option<&ChiralCenterConstraint>> = vec![None; n];
    let mut chiral_involved: Vec<Vec<&ChiralCenterConstraint>> = vec![Vec::new(); n];
    for center in &stereo.tetrahedral_centers {
        chiral_by_center[center.center_atom] = Some(center);
        chiral_involved[center.center_atom].push(center);
        for &nb in &center.neighbors {
            chiral_involved[nb].push(center);
        }
    }

    let mut double_bonds_by_pair: BTreeMap<(usize, usize), &DoubleBondConstraint> = BTreeMap::new();
    let mut double_bonds_incident: Vec<Vec<&DoubleBondConstraint>> = vec![Vec::new(); n];
    let mut double_bonds_involved: Vec<Vec<&DoubleBondConstraint>> = vec![Vec::new(); n];
    for db in &stereo.double_bonds {
        let pair = (db.atom_a.min(db.atom_b), db.atom_a.max(db.atom_b));
        double_bonds_by_pair.insert(pair, db);
        double_bonds_incident[db.atom_a].push(db);
        double_bonds_incident[db.atom_b].push(db);
        double_bonds_involved[db.atom_a].push(db);
        double_bonds_involved[db.atom_b].push(db);
        if let Some(ra) = db.ref_a {
            double_bonds_involved[ra].push(db);
        }
        if let Some(rb) = db.ref_b {
            double_bonds_involved[rb].push(db);
        }
    }

    #[derive(Clone, PartialEq, Eq)]
    struct EnumAtomSig {
        wl_color: usize,
        eq_class: Option<u32>,
        chiral_sig: Option<(bool, usize, bool)>,
        db_sig: Vec<(u8, bool)>,
    }

    let signatures: Vec<EnumAtomSig> = (0..n)
        .map(|i| {
            let chiral_sig = chiral_by_center[i].map(|c| {
                (
                    c.implicit_hydrogen,
                    c.neighbors.len(),
                    c.parity != StereoParity::Unspecified,
                )
            });
            let mut db_sig: Vec<(u8, bool)> = double_bonds_incident[i]
                .iter()
                .map(|db| {
                    let family = match db.stereo {
                        DoubleBondParity::E | DoubleBondParity::Z => 1,
                        DoubleBondParity::Cis | DoubleBondParity::Trans => 2,
                        DoubleBondParity::None => 3,
                        DoubleBondParity::Unspecified => 4,
                    };
                    (family, db.ref_a.is_some() && db.ref_b.is_some())
                })
                .collect();
            db_sig.sort();
            EnumAtomSig {
                wl_color: wl_colors[i],
                eq_class: atom_eq_class[i],
                chiral_sig,
                db_sig,
            }
        })
        .collect();

    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in 0..n {
            if signatures[i] == signatures[j] {
                buckets[i].push(j);
            }
        }
        if let Some(pos) = buckets[i].iter().position(|&x| x == i) {
            buckets[i].swap(0, pos);
        }
    }

    let mut anchors: Vec<usize> = (0..n).collect();
    anchors.sort_by_key(|&i| {
        let is_stereo = chiral_by_center[i].is_some()
            || !chiral_involved[i].is_empty()
            || !double_bonds_involved[i].is_empty();
        (buckets[i].len(), !is_stereo, usize::MAX - adj[i].len(), i)
    });

    let mut visited_ord = vec![false; n];
    let mut order = Vec::with_capacity(n);
    fn push_enum_dfs_order(
        u: usize,
        adj: &[BTreeMap<usize, u8>],
        buckets: &[Vec<usize>],
        visited_ord: &mut [bool],
        order: &mut Vec<usize>,
    ) {
        let mut children: Vec<usize> = adj[u]
            .keys()
            .copied()
            .filter(|&nb| !visited_ord[nb])
            .collect();
        children.sort_by_key(|&nb| (buckets[nb].len(), usize::MAX - adj[nb].len(), nb));
        for nb in children {
            if visited_ord[nb] {
                continue;
            }
            visited_ord[nb] = true;
            order.push(nb);
            push_enum_dfs_order(nb, adj, buckets, visited_ord, order);
        }
    }
    for &anchor in &anchors {
        if !visited_ord[anchor] {
            visited_ord[anchor] = true;
            order.push(anchor);
            push_enum_dfs_order(anchor, &adj, &buckets, &mut visited_ord, &mut order);
        }
    }

    let mut perm = vec![usize::MAX; n];
    let mut used = vec![false; n];
    let mut permutations = Vec::new();
    let mut automorphism_capped = false;
    let mut visit_bounded = false;

    struct EnumCtx<'a> {
        order: &'a [usize],
        adj: &'a [BTreeMap<usize, u8>],
        buckets: &'a [Vec<usize>],
        chiral_by_center: &'a [Option<&'a ChiralCenterConstraint>],
        chiral_involved: &'a [Vec<&'a ChiralCenterConstraint>],
        double_bonds_by_pair: &'a BTreeMap<(usize, usize), &'a DoubleBondConstraint>,
        double_bonds_involved: &'a [Vec<&'a DoubleBondConstraint>],
        max_automorphisms: usize,
        visit_limit: usize,
        visits: usize,
        perm: &'a mut [usize],
        used: &'a mut [bool],
        permutations: &'a mut Vec<Vec<usize>>,
        automorphism_capped: &'a mut bool,
        visit_bounded: &'a mut bool,
    }

    fn dfs_enum(depth: usize, ctx: &mut EnumCtx<'_>) {
        if *ctx.automorphism_capped || *ctx.visit_bounded {
            return;
        }
        ctx.visits += 1;
        if ctx.visits > ctx.visit_limit {
            *ctx.visit_bounded = true;
            return;
        }
        if depth == ctx.order.len() {
            if ctx.permutations.len() >= ctx.max_automorphisms {
                *ctx.automorphism_capped = true;
                return;
            }
            ctx.permutations.push(ctx.perm.to_vec());
            return;
        }
        let u = ctx.order[depth];
        for &v in &ctx.buckets[u] {
            if ctx.used[v] {
                continue;
            }
            let adj_ok = ctx.adj[u].iter().all(|(&u_nb, &tag)| {
                let v_nb = ctx.perm[u_nb];
                v_nb == usize::MAX || ctx.adj[v].get(&v_nb) == Some(&tag)
            });
            if !adj_ok {
                continue;
            }
            ctx.perm[u] = v;
            ctx.used[v] = true;

            let chiral_ok = ctx.chiral_involved[u]
                .iter()
                .all(|center| local_chiral_ready(ctx.perm, center, ctx.chiral_by_center));
            let db_ok = chiral_ok
                && ctx.double_bonds_involved[u]
                    .iter()
                    .all(|db| local_double_bond_ready(ctx.perm, db, ctx.double_bonds_by_pair));
            if db_ok {
                dfs_enum(depth + 1, ctx);
            }

            ctx.used[v] = false;
            ctx.perm[u] = usize::MAX;
            if *ctx.automorphism_capped || *ctx.visit_bounded {
                return;
            }
        }
    }

    let mut ctx = EnumCtx {
        order: &order,
        adj: &adj,
        buckets: &buckets,
        chiral_by_center: &chiral_by_center,
        chiral_involved: &chiral_involved,
        double_bonds_by_pair: &double_bonds_by_pair,
        double_bonds_involved: &double_bonds_involved,
        max_automorphisms,
        visit_limit,
        visits: 0,
        perm: &mut perm,
        used: &mut used,
        permutations: &mut permutations,
        automorphism_capped: &mut automorphism_capped,
        visit_bounded: &mut visit_bounded,
    };
    dfs_enum(0, &mut ctx);

    if permutations.is_empty() {
        Ok((AutomorphismGroup::identity(n)?, EnumFallback::RawFallback))
    } else if automorphism_capped {
        Ok((
            AutomorphismGroup {
                atom_count: n,
                permutations,
                exact: false,
            },
            EnumFallback::AutomorphismCap,
        ))
    } else if visit_bounded {
        Ok((
            AutomorphismGroup {
                atom_count: n,
                permutations,
                exact: false,
            },
            EnumFallback::VisitCap,
        ))
    } else {
        Ok((
            AutomorphismGroup {
                atom_count: n,
                permutations,
                exact: true,
            },
            EnumFallback::Exact,
        ))
    }
}

fn build_rmsd_metric(
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    kind: RmsdMetricKind,
) -> Result<RmsdMetricInfo, (u8, String)> {
    build_rmsd_metric_with_limits(
        ligand,
        heavy_indices,
        kind,
        MAX_BRANCH_ISO_VISITS,
        MAX_ENUM_VISITS,
    )
}

#[cfg(test)]
fn build_rmsd_metric_with_visit_limit(
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    kind: RmsdMetricKind,
    branch_visit_limit: usize,
) -> Result<RmsdMetricInfo, (u8, String)> {
    build_rmsd_metric_with_limits(
        ligand,
        heavy_indices,
        kind,
        branch_visit_limit,
        MAX_ENUM_VISITS,
    )
}

fn build_rmsd_metric_with_limits(
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    kind: RmsdMetricKind,
    branch_visit_limit: usize,
    enum_visit_limit: usize,
) -> Result<RmsdMetricInfo, (u8, String)> {
    match kind {
        RmsdMetricKind::Direct => {
            let metric = RmsdMetric::DirectAtomOrder;
            Ok(RmsdMetricInfo {
                metric_name: metric.metric_name(),
                exact: metric.is_exact(),
                automorphism_count: 1,
                symmetry_fallback: None,
                metric,
            })
        }
        RmsdMetricKind::Symmetry => {
            let mut full_to_heavy = vec![None; ligand.atoms.len()];
            for (hi, &full_idx) in heavy_indices.iter().enumerate() {
                full_to_heavy[full_idx] = Some(hi);
            }
            let mut attached_h_orig: Vec<Vec<usize>> = vec![Vec::new(); heavy_indices.len()];
            for b in &ligand.bonds {
                match (full_to_heavy[b.atom_a], full_to_heavy[b.atom_b]) {
                    (Some(ha), None) => attached_h_orig[ha].push(b.atom_b),
                    (None, Some(hb)) => attached_h_orig[hb].push(b.atom_a),
                    _ => {}
                }
            }
            // If any heavy atom carries >=2 pairwise-distinct attached hydrogens
            // (e.g. CH(D) or CH(D)(T)), or is a secondary phosphorus stereocenter with
            // 1 attached H (e.g. R-PH-R'), retain those distinguishing H/D vertices
            // during stereo enumeration and project onto heavy_indices. Groups with
            // repeated identical H's (CH3, CH2D, CHD2) stay collapsed via h_sig_id.
            let mut graph_indices = heavy_indices.to_vec();
            let mut orig_to_graph = full_to_heavy;
            for (hi, h_list) in attached_h_orig.iter().enumerate() {
                let retain_single_p_h =
                    ligand.atoms[heavy_indices[hi]].element == Element::P && h_list.len() == 1;
                let retain_all_distinct = if h_list.len() >= 2 {
                    let mut all_distinct = true;
                    'pair: for (i, &ha_idx) in h_list.iter().enumerate() {
                        let ta = (
                            ligand.atoms[ha_idx].isotope,
                            ligand.atoms[ha_idx].formal_charge,
                        );
                        for &hb_idx in &h_list[i + 1..] {
                            let tb = (
                                ligand.atoms[hb_idx].isotope,
                                ligand.atoms[hb_idx].formal_charge,
                            );
                            if ta == tb {
                                all_distinct = false;
                                break 'pair;
                            }
                        }
                    }
                    all_distinct
                } else {
                    false
                };
                if retain_single_p_h || retain_all_distinct {
                    for &h in h_list {
                        if orig_to_graph[h].is_none() {
                            let gi = graph_indices.len();
                            graph_indices.push(h);
                            orig_to_graph[h] = Some(gi);
                        }
                    }
                }
            }

            type AttachedHTagSig = Vec<(Option<u16>, Option<i8>)>;
            let graph_len = graph_indices.len();
            let mut graph_arom = vec![false; graph_len];
            let mut attached_h = vec![0u16; graph_len];
            let mut attached_h_tags: Vec<AttachedHTagSig> = vec![Vec::new(); graph_len];
            let mut graph_adj: Vec<Vec<(usize, BondOrder, bool)>> = vec![Vec::new(); graph_len];
            let mut graph_bonds = Vec::new();
            for b in &ligand.bonds {
                match (orig_to_graph[b.atom_a], orig_to_graph[b.atom_b]) {
                    (Some(ga), Some(gb)) => {
                        graph_arom[ga] |= b.aromatic;
                        graph_arom[gb] |= b.aromatic;
                        graph_adj[ga].push((gb, b.order, b.aromatic));
                        graph_adj[gb].push((ga, b.order, b.aromatic));
                        let order_tag = match b.order {
                            BondOrder::Single => 1u8,
                            BondOrder::Double => 2u8,
                            BondOrder::Triple => 3u8,
                            BondOrder::Aromatic => 4u8,
                        };
                        let tag = (order_tag << 1) | u8::from(b.aromatic);
                        graph_bonds.push((ga, gb, tag));
                    }
                    (Some(ga), None) => {
                        attached_h[ga] = attached_h[ga].saturating_add(1);
                        let h = &ligand.atoms[b.atom_b];
                        attached_h_tags[ga].push((h.isotope, h.formal_charge));
                    }
                    (None, Some(gb)) => {
                        attached_h[gb] = attached_h[gb].saturating_add(1);
                        let h = &ligand.atoms[b.atom_a];
                        attached_h_tags[gb].push((h.isotope, h.formal_charge));
                    }
                    (None, None) => {}
                }
            }
            let mut h_tag_ids: BTreeMap<AttachedHTagSig, u64> = BTreeMap::new();
            let graph_labels: Vec<GraphNodeLabel> = graph_indices
                .iter()
                .enumerate()
                .map(|(gi, &full_idx)| {
                    let atom = &ligand.atoms[full_idx];
                    // Encode element number alongside attached hydrogen multiset
                    // (count + H isotope/charge signatures) so CH3 vs CD3 vs CH2 stay distinct.
                    let mut tags = std::mem::take(&mut attached_h_tags[gi]);
                    tags.sort_unstable();
                    let next_id = h_tag_ids.len() as u64;
                    let h_sig_id = *h_tag_ids.entry(tags).or_insert(next_id);
                    let element_key = (element_atomic_number(atom.element) << 32) | h_sig_id;
                    GraphNodeLabel {
                        element_key,
                        formal_charge: atom.formal_charge,
                        isotope: atom.isotope,
                        aromatic: graph_arom[gi],
                        xs_type_id: atom.xs_type.map(|xs| xs as u8),
                    }
                })
                .collect();
            let (stereo, branch_search_bounded) = derive_stereo_constraints_with_limit(
                ligand,
                &graph_indices,
                &graph_labels,
                &graph_bonds,
                &graph_arom,
                &attached_h,
                &graph_adj,
                branch_visit_limit,
            );
            let (mut group, enum_fallback) = enumerate_stereo_automorphisms(
                &graph_labels,
                &graph_bonds,
                &stereo,
                MAX_RMSD_AUTOMORPHISMS,
                enum_visit_limit,
            )
            .map_err(|e| {
                exec_err(format!(
                    "symmetry RMSD automorphism computation failed: {e}"
                ))
            })?;
            if graph_indices.len() > heavy_indices.len() {
                let n_heavy = heavy_indices.len();
                let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
                let mut projected = Vec::with_capacity(group.permutations.len());
                for perm in &group.permutations {
                    if perm.len() >= n_heavy && perm[..n_heavy].iter().all(|&dst| dst < n_heavy) {
                        let hp = perm[..n_heavy].to_vec();
                        if seen.insert(hp.clone()) {
                            projected.push(hp);
                        }
                    }
                }
                group = AutomorphismGroup {
                    atom_count: n_heavy,
                    permutations: projected,
                    exact: group.exact,
                };
            }
            let (mut group, symmetry_fallback) = match enum_fallback {
                EnumFallback::RawFallback => (
                    AutomorphismGroup::identity(heavy_indices.len())
                        .map_err(|e| exec_err(format!("symmetry RMSD fallback failed: {e}")))?,
                    Some("raw-direct-fallback"),
                ),
                EnumFallback::AutomorphismCap => {
                    if group.permutations.is_empty() {
                        (
                            AutomorphismGroup::identity(heavy_indices.len()).map_err(|e| {
                                exec_err(format!("symmetry RMSD fallback failed: {e}"))
                            })?,
                            Some("raw-direct-fallback"),
                        )
                    } else {
                        (group, Some("bounded-automorphism-cap-1024"))
                    }
                }
                EnumFallback::VisitCap => {
                    if group.permutations.is_empty() {
                        (
                            AutomorphismGroup::identity(heavy_indices.len()).map_err(|e| {
                                exec_err(format!("symmetry RMSD fallback failed: {e}"))
                            })?,
                            Some("raw-direct-fallback"),
                        )
                    } else {
                        (group, Some("bounded-automorphism-visit-cap"))
                    }
                }
                EnumFallback::Exact => {
                    if group.permutations.is_empty() {
                        (
                            AutomorphismGroup::identity(heavy_indices.len()).map_err(|e| {
                                exec_err(format!("symmetry RMSD fallback failed: {e}"))
                            })?,
                            Some("raw-direct-fallback"),
                        )
                    } else if branch_search_bounded {
                        (group, Some("bounded-branch-stereo-equivalence"))
                    } else {
                        (group, None)
                    }
                }
            };
            if branch_search_bounded && symmetry_fallback != Some("raw-direct-fallback") {
                group.exact = false;
            }
            let automorphism_count = group.permutations.len();
            let metric = RmsdMetric::SymmetryAware(group);
            let (metric_name, exact) = if symmetry_fallback == Some("raw-direct-fallback") {
                ("direct-atom-order-raw-fallback", false)
            } else {
                (metric.metric_name(), metric.is_exact())
            };
            Ok(RmsdMetricInfo {
                metric_name,
                exact,
                automorphism_count,
                symmetry_fallback,
                metric,
            })
        }
    }
}

/// Opt-in post-search pose reranking mode (`--pose-ranking`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PoseRankingMode {
    #[default]
    Default,
    EmpiricalCoreV1,
    EmpiricalRankV2Fitted,
}

impl PoseRankingMode {
    pub(crate) fn parse(raw: &str) -> Result<Self, (u8, String)> {
        match raw {
            "default" => Ok(Self::Default),
            "empirical-core-v1" => Ok(Self::EmpiricalCoreV1),
            "empirical-rank-v2-fitted" => Ok(Self::EmpiricalRankV2Fitted),
            other => Err(usage_err(format!(
                "unsupported --pose-ranking '{other}'; choose default, empirical-core-v1, empirical-rank-v2-fitted"
            ))),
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
}

impl InitSamplerKind {
    pub(crate) fn parse(raw: &str) -> Result<Self, (u8, String)> {
        match raw {
            "random" => Ok(Self::Random),
            "halton" => Ok(Self::Halton),
            other => Err(usage_err(format!(
                "unsupported --init-sampler '{other}'; choose random, halton"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Halton => "halton",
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
    pub(crate) audit_resident_candidates: bool,
    pub(crate) audit_resident_work: bool,
    pub(crate) steric_control: bool,
    pub(crate) audit_every_step: bool,
    pub(crate) audit_steric_lineage: bool,
    pub(crate) audit_steric_hard_poses: bool,
    pub(crate) admit_final_current: bool,
    pub(crate) parquet_dir: Option<PathBuf>,
    /// `--result-schema v1`: publish canonical `fd-result-v1` instead of the preview.
    pub(crate) canonical_results: bool,
    pub(crate) restraints: Option<std::sync::Arc<RestraintsFile>>,
    pub(crate) device_diversity: bool,
    pub(crate) resident_csa: bool,
    pub(crate) resident_lga: bool,
    /// Opt-in experimental post-search empirical pose reranking (`--pose-ranking`).
    pub(crate) pose_ranking: PoseRankingMode,
    pub(crate) init_sampler: InitSamplerKind,
    pub(crate) precondition: PreconditionKind,
    pub(crate) auto_budget: AutoBudgetPolicy,
    /// Search-only cap for CPU MC or explicitly selected CUDA resident MC.
    pub(crate) search_evaluation_budget: Option<usize>,
}

impl SearchOptIns {
    pub(crate) fn summary(&self) -> SearchOptInSummary {
        SearchOptInSummary {
            steric_control: self.steric_control,
            admit_final_current: self.admit_final_current,
            device_diversity: self.device_diversity,
            restraint_count: self.restraints.as_ref().map_or(0, |r| r.count()),
            restraints_sha256: self.restraints.as_ref().map(|r| r.sha256.clone()),
            init_sampler: self.init_sampler.as_str().to_owned(),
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
        if self.cooperative() {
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
            budget => budget.resolve_mc_steps(heavy_atoms, active_torsions),
        }
    }

    fn resolve_local_evals(&self, active_torsions: usize) -> usize {
        match self.local_evals {
            BudgetValue::Auto if self.resident_wide_auto() => {
                resolve_resident_mc_auto_local_evals()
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
            .build()
            .map_err(usage_err)
    }

    fn resident_population(&self) -> bool {
        self.opt_ins.resident_csa || self.opt_ins.resident_lga
    }

    fn search_execution(&self) -> &'static str {
        if self.cooperative() {
            STERIC_COOPERATIVE_V1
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

/// `--init-sampler halton`: replace each strategy's random initialization with
/// a deterministic scrambled Halton cohort inside the search box (WS19). Explicit
/// starts require zero initialization retries, so a start that fails its first
/// local solve fails its chain instead of being redrawn. A no-op for `random`.
fn apply_init_sampler(
    search_cfg: &mut SearchConfig,
    cfg: &DockArgs,
    torsions: usize,
) -> Result<(), (u8, String)> {
    if cfg.opt_ins.init_sampler != InitSamplerKind::Halton {
        return Ok(());
    }
    // Population and bank sizes depend only on exhaustiveness, not on the budget.
    let count = strategy_initial_pose_count(cfg.search_strategy, cfg.exhaustiveness, 1);
    let sampler = HaltonPoseSampler::scrambled(search_cfg.search_box, torsions, search_cfg.seed)
        .map_err(|e| usage_err(format!("--init-sampler halton: {e}")))?;
    let poses = sampler
        .poses(1, count)
        .map_err(|e| usage_err(format!("--init-sampler halton: {e}")))?;
    search_cfg.initial_poses = Some(poses);
    search_cfg.max_init_retries_per_chain = 0;
    Ok(())
}

fn resident_chain_starts(
    config: &SearchConfig,
    system: &MolecularSystem,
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
    let min = config.search_box.min_corner();
    let max = config.search_box.max_corner();
    let mut poses = Vec::with_capacity(config.num_chains);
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
        poses.push(LocalOptPoseF32 {
            translation: [pos.x as f32, pos.y as f32, pos.z as f32],
            orientation: [q.w() as f32, q.x() as f32, q.y() as f32, q.z() as f32],
            torsions: (0..torsions)
                .map(|_| rng.uniform_range(-std::f64::consts::PI, std::f64::consts::PI) as f32)
                .collect(),
        });
    }
    Ok(poses)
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

/// Everything one docking task needs before a receptor grid exists.
pub(crate) struct PreparedDock {
    pub(crate) cfg: DockArgs,
    receptor: PreparedMolecule,
    ligand: PreparedMolecule,
    receptor_bytes: Vec<u8>,
    ligand_bytes: Vec<u8>,
    parquet_sources: Option<ParquetSources>,
    /// Canonical multi-seed capture: the finalized run record is kept in memory
    /// instead of publishing a per-seed dataset.
    manifest_capture: Option<std::sync::Mutex<Option<RunManifestInput>>>,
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

/// Direct-refinement work spent by a finish call, kept even when a later
/// formatting or publication step fails so callers can still account for it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RefinementSpend {
    pub(crate) direct_evaluations: usize,
    pub(crate) ms: f64,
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

pub(crate) const MAX_CONCURRENT_RESIDENT_STREAMS: usize = 16;

impl PreparedDock {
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
        let prepare_start = Instant::now();
        let inputs = |path: &str| {
            fd_chem::molecule::load_prepared_files(Path::new(path)).map_err(|e| match &e {
                fd_chem::PrepareError::Io {
                    path: failing,
                    error,
                } if failing == path && error.kind() != std::io::ErrorKind::InvalidData => {
                    exec_err(format!("cannot read {path}: {error}"))
                }
                _ => usage_err(format!("{path}: {e}")),
            })
        };
        let receptor = inputs(&cfg.receptor_path)?;
        let ligand = inputs(&cfg.ligand_path)?;
        let parquet_sources = match &cfg.opt_ins.parquet_dir {
            Some(_) => {
                crate::result_dataset::check_size(&receptor, &ligand, cfg.num_modes)?;
                Some(if cfg.opt_ins.canonical_results {
                    ParquetSources::Canonical([
                        crate::result_dataset::VerifiedInput::from_snapshot(&receptor),
                        crate::result_dataset::VerifiedInput::from_snapshot(&ligand),
                    ])
                } else {
                    ParquetSources::Preview([receptor.pdbqt_bytes, ligand.pdbqt_bytes])
                })
            }
            None => None,
        };

        let (search_box, box_source) = match &cfg.box_spec {
            BoxSpec::JsonFile(path) => (load_box_json(path)?, PreparedBoxSource::Json),
            BoxSpec::Explicit { center, size } => (
                SearchBox::new(*center, *size)
                    .map_err(|e| usage_err(format!("invalid box: {e}")))?,
                PreparedBoxSource::Flags,
            ),
        };
        let mut prepared = Self::prepare_loaded(
            cfg,
            (receptor.molecule, receptor.manifest_bytes),
            (ligand.molecule, ligand.manifest_bytes),
            search_box,
            box_source,
            prepare_start,
        )?;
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
        (receptor, receptor_bytes): (PreparedMolecule, Vec<u8>),
        (ligand, ligand_bytes): (PreparedMolecule, Vec<u8>),
        search_box: SearchBox,
        box_source: PreparedBoxSource,
        prepare_start: Instant,
    ) -> Result<Self, (u8, String)> {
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
        let mut search_cfg = base_search_config(
            box_bounds,
            cfg.seed,
            ligand_hash,
            cfg.exhaustiveness,
            resolved_mc_steps,
            cfg.num_modes,
        );
        search_cfg.rmsd_metric = rmsd_info.metric.clone();
        search_cfg.max_total_evaluations = cfg.opt_ins.search_evaluation_budget;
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
        apply_init_sampler(&mut search_cfg, &cfg, ligand.active_torsion_count)?;

        Ok(Self {
            cfg,
            receptor,
            ligand,
            receptor_bytes,
            ligand_bytes,
            parquet_sources: None,
            manifest_capture: None,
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

    fn publish_manifest(&self, out: &Path, run: &RunManifestInput) -> Result<(), (u8, String)> {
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
            rmsd_cutoff_angstrom: DEFAULT_RMSD_CUTOFF_ANGSTROM,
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
            opt_ins: cfg.opt_ins.summary(),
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
        // The Halton cohort is scrambled by the seed, so it follows it.
        apply_init_sampler(&mut search_cfg, &cfg, self.ligand.active_torsion_count)
            .expect("the Halton cohort was valid for the base seed");
        Self {
            cfg,
            receptor: self.receptor.clone(),
            ligand: self.ligand.clone(),
            receptor_bytes: self.receptor_bytes.clone(),
            ligand_bytes: self.ligand_bytes.clone(),
            parquet_sources: None,
            manifest_capture: None,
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
        let estimate = if self.cfg.resident_mc {
            fd_cuda::GpuMcWorkspace::estimate_workspace_device_bytes
        } else {
            fd_cuda::GpuLocalOptWorkspace::estimate_workspace_device_bytes
        };
        let workspace_poses = strategy_workspace_poses(
            self.cfg.search_strategy,
            self.cfg.exhaustiveness,
            self.resolved_mc_steps,
        );
        let solve = estimate(
            workspace_poses,
            self.ligand.atoms.len(),
            self.ligand.active_torsion_count,
            moving,
            self.system.intra_pairs.len(),
        )?;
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
        let workspace = session
            .create_local_opt_workspace(
                grid,
                &ligand_desc,
                self.cfg.scoring.cuda().default_weights(),
                self.cfg.exhaustiveness,
            )
            .map_err(|e| exec_err(format!("CUDA local optimizer workspace failed: {e}")))?;
        Ok(GpuGridEvaluator {
            device_diversity: self.cfg.opt_ins.device_diversity,
            system: &self.system,
            gpu_grid: grid,
            workspace: RefCell::new(workspace),
            population_workspace: RefCell::new(None),
            mapping,
            heavy_indices: &self.heavy_indices,
            device_ordinal: self.cfg.device_ordinal,
            charge: GridCharge::default(),
            timing_acc: RefCell::new(None),
            last_error: RefCell::new(None),
            fatal_cuda_error: RefCell::new(None),
            observed_evaluations: Cell::new(0),
            failed_energy_only_evaluations: Cell::new(0),
        })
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
        let direct = direct_energy_breakdown(
            &direct
                .map_err(|e| {
                    exec_err(format!(
                        "direct evaluation failed for candidate {}: {e}",
                        candidate.candidate_id
                    ))
                })?
                .energy,
        );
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

    pub(crate) fn homogeneous_batch_key(&self) -> HomogeneousBatchKey {
        let bits = |v: f64| {
            if v == 0.0 {
                0.0_f64.to_bits()
            } else {
                v.to_bits()
            }
        };
        HomogeneousBatchKey {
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
            num_modes: self.cfg.num_modes,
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
        let candidates = cluster_top_k(
            &bank,
            &ClusteringConfig {
                rmsd_cutoff: cfg.archive_rmsd_cutoff,
                max_modes: cfg.num_modes,
                energy_window: cfg.energy_window,
                metric: cfg.rmsd_metric.clone(),
            },
        )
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
        Ok(SearchRun {
            cooperative: None,
            search: McSearchResult {
                candidates,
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
            let workspace = match session.create_local_opt_workspace(
                gpu_grid,
                &ligand_desc,
                weights,
                poses_per_task,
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
            let evaluator = GpuGridEvaluator {
                device_diversity: lead.cfg.opt_ins.device_diversity,
                system: &lead.system,
                gpu_grid,
                workspace: RefCell::new(workspace),
                population_workspace: RefCell::new(None),
                mapping,
                heavy_indices: &lead.heavy_indices,
                device_ordinal: lead.cfg.device_ordinal,
                charge: GridCharge::default(),
                timing_acc: RefCell::new(None),
                last_error: RefCell::new(None),
                fatal_cuda_error: RefCell::new(None),
                observed_evaluations: Cell::new(0),
                failed_energy_only_evaluations: Cell::new(0),
            };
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
                GpuLocalOptWorkspace::estimate_workspace_device_bytes(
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
            let workspace = match session.create_local_opt_workspace(
                gpu_grid,
                &ligand_desc,
                weights,
                total_poses,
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
            let evaluator = GpuGridEvaluator {
                device_diversity: lead.cfg.opt_ins.device_diversity,
                system: &lead.system,
                gpu_grid,
                workspace: RefCell::new(workspace),
                population_workspace: RefCell::new(None),
                mapping,
                heavy_indices: &lead.heavy_indices,
                device_ordinal: lead.cfg.device_ordinal,
                charge: chunk_charge,
                timing_acc: RefCell::new(None),
                last_error: RefCell::new(None),
                fatal_cuda_error: RefCell::new(None),
                observed_evaluations: Cell::new(0),
                failed_energy_only_evaluations: Cell::new(0),
            };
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

    pub(crate) fn search_concurrent_resident_groups_cuda(
        groups: &[ResidentGroupInput<'_>],
        total_ws_budget_bytes: u64,
    ) -> (Vec<Vec<Result<SearchRun, SearchFailure>>>, usize) {
        if groups.is_empty() {
            return (Vec::new(), 0);
        }
        let mut results: Vec<Vec<Option<Result<SearchRun, SearchFailure>>>> = groups
            .iter()
            .map(|g| (0..g.tasks.len()).map(|_| None).collect())
            .collect();

        let first_ordinal = groups
            .iter()
            .find_map(|g| g.tasks.first().map(|t| t.prepared.cfg.device_ordinal))
            .unwrap_or(0);
        let info = match fd_cuda::probe_cuda_devices()
            .map_err(exec_err)
            .and_then(|devs| {
                devs.into_iter()
                    .find(|d| d.ordinal == first_ordinal)
                    .ok_or_else(|| exec_err("CUDA device disappeared"))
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
            let desc = match build_cuda_ligand_desc(
                &lead.ligand,
                &lead.system,
                lead.cfg.scoring.profile(),
            ) {
                Ok(desc) => desc,
                Err((exit_code, msg)) => {
                    for (t_idx, fail) in zero_eval_batch_failures(group.tasks.len(), exit_code, msg)
                        .into_iter()
                        .enumerate()
                    {
                        results[g_idx][t_idx] = Some(fail);
                    }
                    continue;
                }
            };
            let total_moving: usize = desc.joints.iter().map(|j| j.moving_atoms.len()).sum();
            let weights = lead.cfg.scoring.cuda().default_weights();
            let num_chains = config.num_chains;
            let cap_budget = group.group_budget_bytes;
            let max_tasks = match max_tasks_for_device_budget(
                group.tasks.len(),
                num_chains,
                cap_budget,
                |chains| {
                    GpuMcWorkspace::estimate_workspace_device_bytes(
                        chains,
                        desc.atoms.len(),
                        desc.joints.len(),
                        total_moving,
                        desc.intra_pairs.len(),
                    )
                },
            ) {
                Ok(cap) => cap,
                Err((exit_code, msg)) => {
                    for (t_idx, fail) in zero_eval_batch_failures(group.tasks.len(), exit_code, msg)
                        .into_iter()
                        .enumerate()
                    {
                        results[g_idx][t_idx] = Some(fail);
                    }
                    continue;
                }
            };
            let budget = match resident_group_budget(
                num_chains,
                group.tasks.iter().map(|t| t.config.max_total_evaluations),
            ) {
                Ok(b) => b,
                Err((exit_code, msg)) => {
                    for (t_idx, fail) in zero_eval_batch_failures(group.tasks.len(), exit_code, msg)
                        .into_iter()
                        .enumerate()
                    {
                        results[g_idx][t_idx] = Some(fail);
                    }
                    continue;
                }
            };

            let options = match build_resident_chunk_options(config) {
                Ok(opts) => opts,
                Err((exit_code, msg)) => {
                    for (t_idx, fail) in zero_eval_batch_failures(group.tasks.len(), exit_code, msg)
                        .into_iter()
                        .enumerate()
                    {
                        results[g_idx][t_idx] = Some(fail);
                    }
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
                let est_ws_bytes = GpuMcWorkspace::estimate_workspace_device_bytes(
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
            if !cur_wave.is_empty()
                && (cur_wave.len() >= MAX_CONCURRENT_RESIDENT_STREAMS || !fits_budget)
            {
                waves.push(std::mem::take(&mut cur_wave));
                cur_bytes = 0;
            }
            cur_bytes = cur_bytes.saturating_add(sc.est_ws_bytes);
            cur_wave.push(sc);
        }
        if !cur_wave.is_empty() {
            waves.push(cur_wave);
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
            exec_err: Option<(u8, String)>,
            unknown_chunk: bool,
        }

        let mut packed_waves = 0usize;
        for wave in waves {
            let wave_start = Instant::now();
            let mut active: Vec<ActiveSlot<'_>> = Vec::with_capacity(wave.len());

            for sc in wave {
                let c_tasks = sc.tasks.len();
                let total_chains = c_tasks * sc.num_chains;
                let slot_t0 = Instant::now();
                let mut ws =
                    match GpuMcWorkspace::new_rust(sc.gpu_grid, &sc.desc, sc.weights, total_chains)
                    {
                        Ok(ws) => ws,
                        Err(e) => {
                            let wall_ms = slot_t0.elapsed().as_secs_f64() * 1000.0;
                            let inv = 1.0 / (c_tasks as f64);
                            let (exit_code, msg) =
                                exec_err(format!("CUDA resident MC workspace failed: {e}"));
                            for (t_idx, fail) in zero_eval_batch_failures_with_timing(
                                c_tasks,
                                exit_code,
                                msg,
                                wall_ms * inv,
                                0.0,
                                0.0,
                                0.0,
                            )
                            .into_iter()
                            .enumerate()
                            {
                                results[sc.g_idx][sc.task_offset + t_idx] = Some(fail);
                            }
                            continue;
                        }
                    };

                let mut poses = Vec::with_capacity(total_chains);
                let mut specs = Vec::with_capacity(total_chains);
                let mut prep_err: Option<(u8, String)> = None;
                for task in sc.tasks {
                    let tcfg = task.config;
                    match resident_chain_starts(tcfg, &task.prepared.system) {
                        Ok(starts) => poses.extend(starts),
                        Err(e) => {
                            prep_err = Some(e);
                            break;
                        }
                    }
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
                if let Some((exit_code, msg)) = prep_err {
                    let wall_ms = slot_t0.elapsed().as_secs_f64() * 1000.0;
                    let inv = 1.0 / (c_tasks as f64);
                    for (t_idx, fail) in zero_eval_batch_failures_with_timing(
                        c_tasks,
                        exit_code,
                        msg,
                        wall_ms * inv,
                        0.0,
                        0.0,
                        0.0,
                    )
                    .into_iter()
                    .enumerate()
                    {
                        results[sc.g_idx][sc.task_offset + t_idx] = Some(fail);
                    }
                    continue;
                }

                let init_ms = match ws.init_chains_with_specs(&poses, &specs) {
                    Ok(ms) => ms,
                    Err(e) => {
                        let wall_ms = slot_t0.elapsed().as_secs_f64() * 1000.0;
                        let inv = 1.0 / (c_tasks as f64);
                        let (exit_code, msg) =
                            exec_err(format!("CUDA resident MC initialization failed: {e}"));
                        for (t_idx, fail) in zero_eval_batch_failures_with_timing(
                            c_tasks,
                            exit_code,
                            msg,
                            wall_ms * inv,
                            0.0,
                            0.0,
                            0.0,
                        )
                        .into_iter()
                        .enumerate()
                        {
                            results[sc.g_idx][sc.task_offset + t_idx] = Some(fail);
                        }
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
                    exec_err: None,
                    unknown_chunk: false,
                });
            }

            if active.is_empty() {
                continue;
            }

            let max_rounds = active
                .iter()
                .map(|s| s.sc.chunk_schedule.len())
                .max()
                .unwrap_or(0);
            for round in 0..max_rounds {
                let mut launched: Vec<(usize, PendingMcChunk<'_>)> =
                    Vec::with_capacity(active.len());
                for (s_idx, slot) in active.iter_mut().enumerate() {
                    let Some(chunk_steps) = slot.sc.chunk_schedule.steps_at(round) else {
                        continue;
                    };
                    // A counted walk can spend every quota before the step ceiling.
                    // The last successful snapshot already contains all candidates.
                    if slot.exec_err.is_some()
                        || (slot.sc.budget.is_some()
                            && slot.last_result.as_ref().is_some_and(|result| {
                                resident_quota_spent(result.chains.iter().map(|s| &s.state))
                            }))
                    {
                        continue;
                    }
                    let mut chunk_opts = slot.sc.options;
                    chunk_opts.chunk_steps = match u32::try_from(chunk_steps) {
                        Ok(v) => v,
                        Err(e) => {
                            slot.exec_err = Some(exec_err(e));
                            continue;
                        }
                    };
                    match slot.ws.launch_chunk(slot.sc.gpu_grid, chunk_opts) {
                        Ok(pending) => launched.push((s_idx, pending)),
                        Err(e) => {
                            slot.unknown_chunk = true;
                            slot.exec_err =
                                Some(exec_err(format!("CUDA resident MC launch failed: {e}")));
                        }
                    }
                }
                if launched.is_empty() {
                    break;
                }
                for (s_idx, pending) in launched {
                    let slot = &mut active[s_idx];
                    match slot.ws.finish_chunk(pending) {
                        Ok(result) => {
                            slot.chunks_executed += 1;
                            slot.total_htod_ms += result.htod_ms;
                            slot.total_kernel_ms += result.kernel_ms;
                            slot.total_dtoh_ms += result.dtoh_ms;
                            let schedule = slot.sc.chunk_schedule;
                            let extract_res = (|| {
                                if schedule.observe_every_step {
                                    candidate_audit::observe(
                                        slot.sc.tasks[0],
                                        round,
                                        &result.chains,
                                        slot.last_result
                                            .as_ref()
                                            .map(|last| last.chains.as_slice()),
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
                                        .map_err(|e| {
                                            format!("resident MC work trace failed: {e}")
                                        })?;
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
                                slot.exec_err = Some(exec_err(e));
                            }
                        }
                        Err(e) => {
                            slot.unknown_chunk = true;
                            slot.exec_err =
                                Some(exec_err(format!("CUDA resident MC execution failed: {e}")));
                        }
                    }
                }
            }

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
                    if let Some(prev) = slot.last_result.as_ref() {
                        for t_idx in 0..c_tasks {
                            let slice = &prev.chains[t_idx * num_chains..(t_idx + 1) * num_chains];
                            let evals: usize = slice
                                .iter()
                                .map(|c| c.state.total_evaluations as usize)
                                .sum();
                            results[g_idx][offset + t_idx] = Some(Err(SearchFailure {
                                resident_proposals: (!slot.unknown_chunk).then(|| {
                                    slice
                                        .iter()
                                        .map(|c| c.state.proposals_attempted as usize)
                                        .sum()
                                }),
                                evaluations_complete: !slot.unknown_chunk,
                                exit_code,
                                message: message.clone(),
                                total_evaluations: evals,
                                search_ms: wave_per_task_ms,
                                cuda_kernel_ms: slot.total_kernel_ms * inv,
                                cuda_htod_ms: slot.total_htod_ms * inv,
                                cuda_dtoh_ms: slot.total_dtoh_ms * inv,
                            }));
                        }
                    } else {
                        for (t_idx, fail) in zero_eval_batch_failures_with_timing(
                            c_tasks,
                            exit_code,
                            message,
                            wave_per_task_ms,
                            slot.total_kernel_ms * inv,
                            slot.total_htod_ms * inv,
                            slot.total_dtoh_ms * inv,
                        )
                        .into_iter()
                        .enumerate()
                        {
                            results[g_idx][offset + t_idx] = Some(fail.map_err(|mut failure| {
                                failure.evaluations_complete = !slot.unknown_chunk;
                                failure.resident_proposals = (!slot.unknown_chunk).then_some(0);
                                failure
                            }));
                        }
                    }
                    continue;
                }

                any_succeeded = true;
                let final_result = slot
                    .last_result
                    .expect("at least one resident MC chunk executed");
                let num_chunks = slot.chunks_executed;
                for t_idx in 0..c_tasks {
                    let task = slot.sc.tasks[t_idx];
                    let tcfg = task.config;
                    let slice = &final_result.chains[t_idx * num_chains..(t_idx + 1) * num_chains];
                    let accounting = resident_accounting(slice);
                    let candidates = match task.prepared.measure_resident_candidates(|| {
                        let first_id = slot.next_ids[t_idx];
                        let additional = task.prepared.cfg.opt_ins.admit_final_current.then(|| {
                            admit_final_currents(
                                task,
                                slice,
                                slot.sc.pivot,
                                slot.sc.options.feasibility_tolerance,
                                first_id,
                                &mut slot.pools[t_idx],
                            )
                        });
                        let kept = cluster_top_k(
                            &slot.pools[t_idx],
                            &ClusteringConfig {
                                rmsd_cutoff: tcfg.archive_rmsd_cutoff,
                                max_modes: tcfg.num_modes,
                                energy_window: tcfg.energy_window,
                                metric: tcfg.rmsd_metric.clone(),
                            },
                        )
                        .map_err(|e| SearchError::from(e).to_string())?;
                        if task.prepared.cfg.opt_ins.audit_resident_candidates {
                            candidate_audit::finish(tcfg, &kept)?;
                        }
                        if let Some(added) = additional {
                            candidate_audit::final_bank(first_id, added, &kept)?;
                        }
                        Ok::<_, String>(kept)
                    }) {
                        Ok(candidates) => candidates,
                        Err(e) => {
                            let (exit_code, message) = exec_err(e);
                            results[g_idx][offset + t_idx] = Some(Err(SearchFailure {
                                resident_proposals: Some(accounting.proposals_attempted),
                                evaluations_complete: true,
                                exit_code,
                                message,
                                total_evaluations: accounting.total_joint_evaluations,
                                search_ms: wave_per_task_ms,
                                cuda_kernel_ms: slot.total_kernel_ms * inv,
                                cuda_htod_ms: slot.total_htod_ms * inv,
                                cuda_dtoh_ms: slot.total_dtoh_ms * inv,
                            }));
                            continue;
                        }
                    };
                    let stop_reason = resident_stop_reason(
                        slice.iter().map(|c| &c.state),
                        slot.sc.budget.is_some(),
                        accounting.chains_initialized,
                        !candidates.is_empty(),
                    );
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
                        kernel_mapping: "warp-per-chain".to_owned(),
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

    /// CPU-only output path; a writer never receives CUDA handles.
    fn rerank_pose_records_empirical(
        &self,
        mode: PoseRankingMode,
        pose_records: &mut [PoseOutputRecord],
        pose_refinements: &mut [PoseRefinementRecord],
    ) -> Result<(), (u8, String)> {
        use fd_chem::descriptors::{build_receptor_chem_cache, build_static_chem_topology};
        use fd_core::MolecularKinematics;
        use fd_scoring::empirical::{
            EmpiricalEvalScratch, EmpiricalScoringProfile, HydrogenGeometryMode,
            PreparedEmpiricalEvaluator,
        };
        use fd_scoring::PreparedDirectEvaluator;

        let profile = match mode {
            PoseRankingMode::Default => return Ok(()),
            PoseRankingMode::EmpiricalCoreV1 => EmpiricalScoringProfile::core_v1(),
            PoseRankingMode::EmpiricalRankV2Fitted => {
                EmpiricalScoringProfile::rank_v2_fitted().map_err(exec_err)?
            }
        };
        let h_mode = HydrogenGeometryMode::Explicit;
        let rec_cache = build_receptor_chem_cache(&self.receptor, h_mode, 8.0)
            .map_err(|e| exec_err(format!("empirical receptor cache: {e}")))?;
        let lig_topo = build_static_chem_topology(&self.ligand, h_mode)
            .map_err(|e| exec_err(format!("empirical ligand descriptors: {e}")))?;
        let emp_eval = PreparedEmpiricalEvaluator::new(&rec_cache, &lig_topo, profile, h_mode)
            .map_err(exec_err)?;
        let mut scratch = EmpiricalEvalScratch::new(&lig_topo);

        let mut base_sys = self.system.clone();
        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(pose_records.len());
        for (idx, rec) in pose_records.iter().enumerate() {
            base_sys.kinematics = MolecularKinematics::new(rec.coords.clone(), Vec3::ZERO, vec![])
                .map_err(exec_err)?;
            let direct = PreparedDirectEvaluator::new(&base_sys)
                .map_err(exec_err)?
                .evaluate_pose(&Pose::identity(0))
                .map_err(exec_err)?;
            let emp = emp_eval
                .evaluate_energy(&rec.coords, Some(direct.breakdown), &mut scratch)
                .map_err(exec_err)?;
            if !emp.valid || !emp.empirical_total.is_finite() {
                return Err(exec_err("empirical pose ranking produced non-finite score"));
            }
            scored.push((idx, emp.empirical_total));
        }

        // Stable sort by ascending empirical total; exact ties preserve original order.
        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let new_records: Vec<PoseOutputRecord> = scored
            .iter()
            .enumerate()
            .map(|(new_rank, &(old_idx, _))| {
                let mut rec = pose_records[old_idx].clone();
                rec.rank = new_rank + 1;
                rec
            })
            .collect();
        pose_records.clone_from_slice(&new_records);

        if pose_refinements.len() == pose_records.len() {
            let new_refs: Vec<PoseRefinementRecord> = scored
                .iter()
                .map(|&(old_idx, _)| pose_refinements[old_idx])
                .collect();
            pose_refinements.clone_from_slice(&new_refs);
        }
        Ok(())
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
            search,
            cooperative,
            failed_energy_only_evaluations,
            search_ms,
            cuda: cuda_exec,
            charge,
        } = run;
        let grid_build_ms = charge.build_ms;
        let prepare_ms = self.prepare_ms;
        let total_ms = |write_ms: f64, refine_direct_ms: f64| match clock {
            TotalClock::Wall(start) => start.elapsed().as_secs_f64() * 1000.0,
            TotalClock::Phases => {
                prepare_ms + grid_build_ms + search_ms + refine_direct_ms + write_ms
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
                    ..cfg.opt_ins.summary()
                },
                grid_cache: grid_cache.to_owned(),
                seed: cfg.seed,
                spacing_angstrom: cfg.spacing,
                grid_nodes,
                search_box: self.search_box,
                box_source: self.box_source.clone(),
                resolved_mc_steps: self.resolved_mc_steps,
                local_max_evaluations: self.resolved_local_evals,
                rmsd_cutoff_angstrom: DEFAULT_RMSD_CUTOFF_ANGSTROM,
                mc_temperature_kcal_mol: DEFAULT_MC_TEMP_KCAL_MOL,
                receptor: receptor_summary.clone(),
                ligand: ligand_summary.clone(),
                effort,
                direct_refine_evaluations,
                timing_ms: TimingSummaryMs {
                    grid_build_ms,
                    search_ms,
                    write_ms,
                    total_ms: total_ms(write_ms, refine_direct_ms),
                },
                refine_direct_ms,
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
                || write_atomic_artifact(out_dir, "scores.tsv", "tsv", tsv.as_bytes()),
            )
            .map_err(exec_err)?;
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

        let (
            mut pose_records,
            mut pose_refinements,
            direct_refine_evaluations,
            refine_direct_ms,
            best_grid_reported_score,
        ) = match refine_direct {
            RefineDirectMode::None => {
                let pose_records = FinishStageTimings::measure(
                    &mut spend.profile,
                    |p| &mut p.grid_pose_records,
                    || {
                        build_grid_pose_records(
                            &search.candidates,
                            torsion_acc,
                            rotor_weight,
                            &self.search_cfg.rmsd_metric,
                        )
                    },
                )?;
                (pose_records, Vec::new(), 0, 0.0, None)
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
                if outcome.pose_records.is_empty() {
                    publish_no_valid_pose(
                        spend,
                        "no pose passed final direct-evaluation feasibility and geometry validation"
                            .to_owned(),
                        search_feasible_observed,
                        outcome.direct_evaluations,
                        refine_direct_ms,
                    )?;
                    return Err(exec_err(
                        "no_valid_pose: no refined pose passed strict canonical feasibility and geometry validation",
                    ));
                }
                (
                    outcome.pose_records,
                    outcome.pose_refinements,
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

        // Opt-in experimental empirical pose reranking (zero work when Default).
        if cfg.opt_ins.pose_ranking != PoseRankingMode::Default && !pose_records.is_empty() {
            self.rerank_pose_records_empirical(
                cfg.opt_ins.pose_ranking,
                &mut pose_records,
                &mut pose_refinements,
            )?;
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
                let art_pdbqt =
                    write_atomic_artifact(out_dir, "poses.pdbqt", "pdbqt", pdbqt_text.as_bytes())
                        .map_err(exec_err)?;
                let art_sdf =
                    write_atomic_artifact(out_dir, "poses.sdf", "sdf", sdf_text.as_bytes())
                        .map_err(exec_err)?;
                let art_tsv =
                    write_atomic_artifact(out_dir, "scores.tsv", "tsv", tsv_text.as_bytes())
                        .map_err(exec_err)?;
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
            total_evaluations: acc_total_evals,
            total_ms: total_ms(write_ms, refine_direct_ms),
            ensemble_poses: match ensemble_poses {
                EnsemblePoses::Omit => Vec::new(),
                EnsemblePoses::Collect => manifest
                    .poses
                    .iter()
                    .map(|record| EnsemblePose {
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
            &grid_energy_breakdown(&candidates[0].energy),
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
                &grid_energy_breakdown(&cand.energy),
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
            let (final_state, refinement_rmsd_delta_angstrom) = match minimized {
                Some(state) => {
                    let rmsd = direct_rmsd(&base_heavy, &state.heavy_coords).map_err(exec_err)?;
                    (state, rmsd)
                }
                None => (
                    RefinedPoseState {
                        atom_coords: base_eval.atom_coords,
                        heavy_coords: base_heavy,
                        max_box_violation: base_violation,
                        feasible: base_feasible,
                        direct_energy: base_eval.energy,
                    },
                    0.0,
                ),
            };

            let direct_breakdown = direct_energy_breakdown(&final_state.direct_energy);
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
                    rmsd_cutoff_angstrom: self.search_cfg.archive_rmsd_cutoff,
                    max_modes: self.cfg.num_modes,
                    energy_window: self.search_cfg.energy_window,
                };
                select_ranked_poses(
                    &poses,
                    self.cfg.num_modes,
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
            // Only reachable when strict: no eligible pose is fabricated.
            return Ok(DirectRefineOutcome {
                pose_records: Vec::new(),
                pose_refinements: Vec::new(),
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

        Ok(DirectRefineOutcome {
            pose_records,
            pose_refinements,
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
            atom_coords: checked_eval.atom_coords,
            heavy_coords: heavy,
            max_box_violation: violation,
            feasible,
            direct_energy: checked_eval.energy,
        })
    }
}

struct RefinedPoseState {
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
    pose_records: Vec<PoseOutputRecord>,
    pose_refinements: Vec<PoseRefinementRecord>,
    direct_evaluations: usize,
    best_grid_reported_score: f64,
}

fn breakdown_from_pose_energy(
    energy: &PoseEnergy,
    evaluation_mode: EvaluationMode,
) -> EnergyBreakdown {
    EnergyBreakdown {
        intermolecular: energy.intermolecular,
        intramolecular: energy.intramolecular,
        box_penalty: energy.box_penalty,
        constraint_penalty: energy.constraint_penalty,
        search_objective: energy.search_objective,
        evaluation_mode,
    }
}

fn grid_energy_breakdown(energy: &PoseEnergy) -> EnergyBreakdown {
    breakdown_from_pose_energy(energy, EvaluationMode::Grid)
}

fn direct_energy_breakdown(energy: &PoseEnergy) -> EnergyBreakdown {
    breakdown_from_pose_energy(energy, EvaluationMode::Direct)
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

fn build_grid_pose_records(
    candidates: &[CandidatePose],
    torsion_acc: TorsionAccounting,
    rotor_weight: f64,
    rmsd_metric: &RmsdMetric,
) -> Result<Vec<PoseOutputRecord>, (u8, String)> {
    let best_intra = candidates[0].energy.intramolecular;
    let mut pose_records = Vec::with_capacity(candidates.len());
    for (idx, cand) in candidates.iter().enumerate() {
        let breakdown = grid_energy_breakdown(&cand.energy);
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
            compute_rmsd(&candidates[0].heavy_coords, &cand.heavy_coords, rmsd_metric)
                .map_err(exec_err)?
                .rmsd_angstrom
        };
        pose_records.push(PoseOutputRecord {
            rank: idx + 1,
            candidate_id: cand.candidate_id as usize,
            chain_id: cand.chain_id,
            proposal_index: cand.proposal_index,
            coords: cand.atom_coords.clone(),
            score: reported,
            rmsd_from_best,
            max_box_violation: cand.max_box_violation_angstrom,
            feasible: cand.feasible,
        });
    }
    Ok(pose_records)
}

impl DockGrid {
    /// Build the full 19-type receptor grid (for heterogeneous `screen` caching)
    /// or direct device construction with `CudaSession::build_grid_on_device`.
    pub(crate) fn build(
        prepared: &PreparedDock,
        session: Option<&CudaSession>,
    ) -> Result<Self, (u8, String)> {
        Self::build_internal(prepared, session, false, MULTISEED_DEVICE_BUDGET_BYTES)
    }

    /// Build only the active ligand XS probe types on CPU (or all 19 types on CUDA).
    pub(crate) fn build_for_dock(
        prepared: &PreparedDock,
        session: Option<&CudaSession>,
    ) -> Result<Self, (u8, String)> {
        Self::build_internal(prepared, session, true, MULTISEED_DEVICE_BUDGET_BYTES)
    }

    fn build_internal(
        prepared: &PreparedDock,
        session: Option<&CudaSession>,
        ligand_types_only_on_cpu: bool,
        _device_budget_bytes: u64,
    ) -> Result<Self, (u8, String)> {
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
                        )));
                    }
                    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
                    return Err(usage_err("projected CUDA control requires 64-bit Linux"));
                    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
                    fd_cli::cuda_runtime::build_box_clamped_vina_grid(
                        session,
                        &prepared.system,
                        cfg.spacing,
                    )?
                } else {
                    build_cuda_grid(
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
    let grid = DockGrid::build_internal(&prepared, session.as_ref(), true, device_budget)?;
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
                        total_ms: fallback_ms,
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
    let pooled: Vec<PooledPose> = outcomes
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
    let ensemble = cluster_top_k(
        &pooled,
        &ClusteringConfig {
            max_modes: cfg.num_modes,
            rmsd_cutoff: DEFAULT_RMSD_CUTOFF_ANGSTROM,
            metric: prepared_seeds[0].search_cfg.rmsd_metric.clone(),
            ..ClusteringConfig::default()
        },
    )
    .map_err(exec_err)?;
    json.push_str(&format!(
        "  \"ensemble_rmsd_cutoff_angstrom\": {DEFAULT_RMSD_CUTOFF_ANGSTROM:.6},\n  \"ensemble_poses\": [\n"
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
                json.push_str(&format!(
                    "    {{\"seed\": {seed}, \"status\": \"completed\", \"best_reported_score\": {:.6}, \"modes_written\": {}, \"total_evaluations\": {}{completeness}, \"total_ms\": {:.3}, \"out_dir\": {}}}{comma}\n",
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
                &prepared_seeds[0].receptor,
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
        audit_resident_candidates: false,
        audit_resident_work: false,
        steric_control: false,
        audit_every_step: false,
        audit_steric_lineage: false,
        audit_steric_hard_poses: false,
        admit_final_current: false,
        parquet_dir: None,
        canonical_results: false,
        device_diversity: false,
        resident_csa: false,
        resident_lga: false,
        pose_ranking: PoseRankingMode::Default,
        restraints,
        init_sampler,
        precondition,
        auto_budget: AutoBudgetPolicy::DofScaledV1,
        search_evaluation_budget: None,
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
        "--restraints-json",
        "--init-sampler",
        "--precondition",
        "--backend",
        "--cuda-mapping",
        "--device-ordinal",
        "--spacing",
        "--policy-preset",
        SEARCH_EVALUATION_BUDGET_FLAG,
    ];
    let switches = [
        candidate_audit::FLAG,
        candidate_audit::WORK_FLAG,
        STERIC_CONTROL,
        candidate_audit::EVERY_STEP_FLAG,
        candidate_audit::FINAL_BANK_FLAG,
        steric_cooperative::LINEAGE_FLAG,
        steric_cooperative::HARD_POSES_FLAG,
        "--overwrite",
        "--resident-mc",
        "--resident-csa",
        "--resident-lga",
        "--device-diversity",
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
    let policy_preset = match values.get("--policy-preset") {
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
            PolicyPreset::ResidentWideV1 => {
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
    if resident_csa {
        if backend != BackendKind::Cuda {
            return Err(usage_err("--resident-csa requires --backend cuda"));
        }
        if search_strategy != SearchStrategyKind::Csa {
            return Err(usage_err("--resident-csa requires --search-strategy csa"));
        }
        if optimizer != OptimizerVariant::Opt00Bfgs {
            return Err(usage_err("--resident-csa requires --optimizer opt00"));
        }
        if !matches!(
            cuda_mapping,
            CudaMappingKind::Auto | CudaMappingKind::Thread
        ) {
            return Err(usage_err(
                "--resident-csa requires --cuda-mapping auto or thread",
            ));
        }
        if rmsd_metric != RmsdMetricKind::Direct {
            return Err(usage_err("--resident-csa requires --rmsd-metric direct"));
        }
        if init_sampler != InitSamplerKind::Halton {
            return Err(usage_err(
                "--resident-csa requires explicit starts from --init-sampler halton",
            ));
        }
        if flag_set.contains("--device-diversity") {
            return Err(usage_err(
                "--resident-csa already owns its device bank; omit --device-diversity",
            ));
        }
    }
    if resident_lga {
        if backend != BackendKind::Cuda {
            return Err(usage_err("--resident-lga requires --backend cuda"));
        }
        if search_strategy != SearchStrategyKind::Lga {
            return Err(usage_err("--resident-lga requires --search-strategy lga"));
        }
        if optimizer != OptimizerVariant::Opt00Bfgs {
            return Err(usage_err("--resident-lga requires --optimizer opt00"));
        }
        if !matches!(
            cuda_mapping,
            CudaMappingKind::Auto | CudaMappingKind::Thread
        ) {
            return Err(usage_err(
                "--resident-lga requires --cuda-mapping auto or thread",
            ));
        }
        if rmsd_metric != RmsdMetricKind::Direct {
            return Err(usage_err("--resident-lga requires --rmsd-metric direct"));
        }
        if init_sampler != InitSamplerKind::Halton {
            return Err(usage_err(
                "--resident-lga requires explicit starts from --init-sampler halton",
            ));
        }
        if flag_set.contains("--device-diversity") {
            return Err(usage_err(
                "--resident-lga already owns its device archive; omit --device-diversity",
            ));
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
    opt_ins.resident_csa = resident_csa;
    opt_ins.resident_lga = resident_lga;
    let pose_ranking = PoseRankingMode::parse(
        values
            .get("--pose-ranking")
            .map(String::as_str)
            .unwrap_or("default"),
    )?;
    if pose_ranking != PoseRankingMode::Default && scoring != ScoringKind::Vina {
        return Err(usage_err(
            "--pose-ranking empirical profiles require --scoring vina",
        ));
    }
    opt_ins.pose_ranking = pose_ranking;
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
        opt_ins.auto_budget = AutoBudgetPolicy::CudaResidentWideV1 {
            auto_exhaustiveness: !values.contains_key("--exhaustiveness"),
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
        BudgetValue::Auto if resident_mc => resolve_resident_mc_auto_steps(usize::MAX),
        BudgetValue::Auto => 32,
    };
    let check_evals = match local_evals {
        BudgetValue::Explicit(n) => n,
        BudgetValue::Auto if resident_mc => resolve_resident_mc_auto_local_evals(),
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
        || ctx.init_sampler != InitSamplerKind::Random
        || ctx.precondition != PreconditionKind::None
    {
        Some("cannot be combined with --restraints-json, --init-sampler or --precondition")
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
    let center = extract_json_vec3(&text, "center")
        .ok_or_else(|| usage_err(format!("{path}: missing or invalid 'center' [x,y,z] array")))?;
    let size = extract_json_vec3(&text, "size").ok_or_else(|| {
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
        orientation: UnitQuaternion::new_normalized(w, qx, qy, qz)
            .ok()?
            .canonicalize(),
        torsions: raw
            .torsions
            .iter()
            .map(|&v| wrap_angle_pi(f64::from(v)))
            .collect::<Result<_, _>>()
            .ok()?,
    };
    let mut coords = vec![Vec3::ZERO; lead.system.kinematics.reference_coords().len()];
    lead.system.kinematics.apply_pose(&pose, &mut coords).ok()?;
    if !pose.translation.is_finite() || coords.iter().any(|p| !p.is_finite()) {
        return None;
    }
    let heavy = lead.heavy_indices.iter().map(|&i| coords[i]).collect();
    Some((pose, coords, heavy))
}

#[derive(Clone, Copy)]
enum SnapshotPose {
    Best,
    Current,
}

fn resident_snapshot_candidate(
    task: ResidentTask<'_>,
    snapshot: &fd_cuda::McChainSnapshot,
    source: SnapshotPose,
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
        SnapshotPose::Current => (
            &snapshot.cur_pose,
            st.cur_inter_energy,
            st.cur_intra_energy,
            st.cur_box_penalty,
            st.cur_total_energy,
            st.proposal_index,
            st.cur_max_box_violation <= tolerance,
        ),
    };
    let (pose, atom_coords, heavy_coords) = resident_pose_geometry(task.prepared, raw)?;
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
        if snapshot.state.initialized != 1 {
            continue;
        }
        let id = first_id + (pool.len() - original_len) as u64;
        if let Some(c) = resident_snapshot_candidate(
            task,
            snapshot,
            SnapshotPose::Current,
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
        let slice = &chains[t_idx * num_chains..(t_idx + 1) * num_chains];
        for (chain_id, snapshot) in slice.iter().enumerate() {
            let st = &snapshot.state;
            let mut push_pose = |source| {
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
                if bests[t_idx]
                    .as_ref()
                    .is_none_or(|b| candidate.energy.search_objective < b.energy.search_objective)
                {
                    bests[t_idx] = Some(candidate.clone());
                }
                if candidate.feasible {
                    pools[t_idx].push(candidate);
                }
            };

            if st.has_best != 0 {
                let best_key = (st.best_step, st.best_total_energy.to_bits());
                if prev_best_keys[t_idx][chain_id] != Some(best_key) {
                    prev_best_keys[t_idx][chain_id] = Some(best_key);
                    push_pose(SnapshotPose::Best);
                }
            }
            let exact_cur_accept = chunk_steps == 1
                && st.initialized == 1
                && st.proposals_accepted_mc > prev_accepts[t_idx][chain_id];
            let exact_cur_init = chunk_steps == 0 && st.initialized == 1;
            if exact_cur_accept || exact_cur_init {
                push_pose(SnapshotPose::Current);
            }
            prev_accepts[t_idx][chain_id] = st.proposals_accepted_mc;
        }
        if task.prepared.cfg.opt_ins.audit_resident_candidates {
            candidate_audit::ingress(&pools[t_idx][previous_len..])?;
        }
        if pools[t_idx].len() > tcfg.archive_capacity {
            let selected = cluster_top_k(
                &pools[t_idx],
                &ClusteringConfig {
                    rmsd_cutoff: tcfg.archive_rmsd_cutoff,
                    max_modes: tcfg.archive_capacity,
                    energy_window: tcfg.energy_window,
                    metric: tcfg.rmsd_metric.clone(),
                },
            );
            task.prepared.record_resident_candidates(started);
            pools[t_idx] = selected.map_err(|e| SearchError::from(e).to_string())?;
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
mod tests {
    use super::*;
    use crate::scratch::Scratch;

    #[test]
    fn dock_and_research_api_resolve_identical_scientific_config() {
        use fd_cli::research_api::{
            Backend as ApiBackend, BoxSpec as ApiBox, DockRequest, MoleculeSource,
        };
        use fd_cli::scientific_policy::FieldOrigin;
        let (center, size) = (Vec3::new(1.0, -2.0, 3.5), Vec3::new(12.0, 14.0, 16.0));
        let cfg = DockArgs {
            receptor_path: "r".into(),
            ligand_path: "l".into(),
            out_dir: "o".into(),
            box_spec: BoxSpec::Explicit { center, size },
            backend: BackendKind::Cpu,
            cuda_mapping: CudaMappingKind::Auto,
            resident_mc: false,
            search_strategy: SearchStrategyKind::Mc,
            rmsd_metric: RmsdMetricKind::Direct,
            device_ordinal: 0,
            seed: 7,
            exhaustiveness: 3,
            num_modes: 4,
            mc_steps: BudgetValue::Explicit(5),
            local_evals: BudgetValue::Explicit(64),
            cpu_budget: CpuThreadBudget {
                threads: 1,
                source: CpuThreadSource::Explicit,
            },
            optimizer: OptimizerVariant::Opt00Bfgs,
            auto_optimizer: false,
            scoring: ScoringKind::Vina,
            spacing: 0.5,
            overwrite: false,
            opt_ins: SearchOptIns::default(),
        };
        let search_box = SearchBox::new(center, size).unwrap();
        let from_dock = cfg
            .scientific_config(search_box, 5, 64, RefineDirectMode::None, None)
            .unwrap();
        let mut req = DockRequest::new(
            MoleculeSource::Manifest("r".into()),
            MoleculeSource::Manifest("l".into()),
            ApiBox { center, size },
        );
        req.backend = ApiBackend::Cpu;
        req.seed = 7;
        req.exhaustiveness = 3;
        req.num_modes = 4;
        req.mc_steps = 5;
        req.local_evals = 64;
        req.grid_spacing_angstrom = 0.5;
        let from_api = req.scientific_config().unwrap();
        assert_eq!(from_dock, from_api);
        assert_eq!(from_dock.digest(), from_api.digest());

        // Auto budgets are Preset, never Explicit; resolved values still digest equally.
        let mut auto = cfg.clone();
        auto.mc_steps = BudgetValue::Auto;
        let from_auto = auto
            .scientific_config(search_box, 5, 64, RefineDirectMode::None, None)
            .unwrap();
        assert_eq!(from_auto.origin("mc_steps"), Some(FieldOrigin::Preset));
        assert_eq!(from_auto.origin("local_evals"), Some(FieldOrigin::Explicit));
        assert_eq!(from_auto.digest(), from_dock.digest());

        // Fail closed: top-k without refinement, oversized CUDA local_evals.
        assert!(cfg
            .scientific_config(search_box, 5, 64, RefineDirectMode::None, Some(2))
            .is_err());
        let mut cuda = cfg;
        cuda.backend = BackendKind::Cuda;
        assert!(cuda
            .scientific_config(
                search_box,
                5,
                u32::MAX as usize + 1,
                RefineDirectMode::None,
                None
            )
            .is_err());
    }

    use fd_chem::build_molecular_system;
    use fd_cli::cpu_runtime::{shift_pose_to_kinematics, to_pose_evaluation};
    use fd_core::UnitQuaternion;
    use std::path::PathBuf;

    fn fixture(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(rel)
    }

    fn cpu_3ptb_args(num_modes: usize, local_evals: BudgetValue) -> DockArgs {
        let path = |name: &str| {
            let path = fixture(&format!("pdb_complexes/3ptb/{name}"));
            path.to_str().unwrap().to_owned()
        };
        DockArgs {
            receptor_path: path("receptor.fdmol"),
            ligand_path: path("ligand.fdmol"),
            out_dir: "unused".to_owned(),
            box_spec: BoxSpec::JsonFile(path("box.json")),
            backend: BackendKind::Cpu,
            cuda_mapping: CudaMappingKind::Auto,
            resident_mc: false,
            search_strategy: SearchStrategyKind::Mc,
            rmsd_metric: RmsdMetricKind::Direct,
            device_ordinal: 0,
            seed: 42,
            exhaustiveness: 1,
            num_modes,
            mc_steps: BudgetValue::Explicit(1),
            local_evals,
            cpu_budget: CpuThreadBudget {
                threads: 1,
                source: CpuThreadSource::Explicit,
            },
            optimizer: OptimizerVariant::Opt00Bfgs,
            auto_optimizer: false,
            scoring: ScoringKind::Vina,
            spacing: 0.5,
            overwrite: false,
            opt_ins: SearchOptIns::default(),
        }
    }

    #[test]
    fn cooperative_output_replays_on_the_unmodified_hard_grid() {
        let mut cfg = cpu_3ptb_args(9, BudgetValue::Explicit(48));
        cfg.exhaustiveness = STERIC_COOPERATIVE_WALKERS;
        cfg.mc_steps = BudgetValue::Auto;
        cfg.opt_ins.search_evaluation_budget = Some(4096);
        cfg.opt_ins.auto_budget = AutoBudgetPolicy::StericCooperativeV1 {
            auto_exhaustiveness: true,
            evaluation_cap: 4096,
        };
        let limit = MAX_BFGS_DIMENSION - 6;
        cfg.optimizer = OptimizerVariant::Opt01Lbfgs;
        assert!(cfg.optimizer_for_ligand(0).is_err());
        cfg.optimizer = OptimizerVariant::Opt00Bfgs;
        assert_eq!(
            cfg.optimizer_for_ligand(limit).unwrap(),
            OptimizerVariant::Opt00Bfgs
        );
        let (code, message) = cfg.optimizer_for_ligand(limit + 1).unwrap_err();
        assert_eq!(code, 2);
        assert!(message.contains(STERIC_COOPERATIVE_V1) && message.contains("opt00"));
        assert!(!message.contains("--optimizer"));
        let prepared = PreparedDock::prepare(&cfg).unwrap();
        let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
        let run = prepared.search(&grid, None, grid.charge).unwrap();
        let diag = &run.cooperative.as_ref().unwrap().diagnostics;
        assert!(diag.soft_promotions_qualified > 0);
        let GridData::Cpu(cpu) = &grid.data else {
            panic!("expected a CPU grid")
        };
        let repulsion = fd_scoring::RepulsionGrid::build(&prepared.system, cpu, 1).unwrap();
        let incompatible = prepared
            .cpu_grid_evaluator(cpu)
            .unwrap()
            .with_steric(&repulsion, 0.8)
            .unwrap()
            .with_diagonal_precondition();
        assert!(!run.search.candidates.is_empty());
        let first = &run.search.candidates[0].pose;
        assert!(matches!(
            incompatible.optimize_batch_counted(
                std::slice::from_ref(first),
                &prepared.search_cfg.local_opt,
                &[1]
            ),
            Err(SearchError::InvalidConfig(_))
        ));
        assert_eq!(incompatible.evaluations(), 0);
        let hard = prepared.cpu_grid_evaluator(cpu).unwrap();
        for candidate in &run.search.candidates {
            let replay = hard.evaluate_pose(&candidate.pose).unwrap();
            assert_eq!(replay.atom_coords, candidate.atom_coords);
            assert_eq!(replay.energy, candidate.energy);
            assert!(candidate.feasible);
        }
    }

    #[test]
    fn cpu_mc_batch_reports_indeterminate_evaluations_only_for_the_affected_task() {
        use fd_optim::mc_search::{optimize_pose_local_counted, LocalOptWork};

        #[derive(Default)]
        struct InterruptedBatch {
            joint_calls: Cell<usize>,
        }

        impl PoseSearchEvaluator for InterruptedBatch {
            fn active_torsions(&self) -> usize {
                0
            }

            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }

            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                self.joint_calls.set(self.joint_calls.get() + 1);
                Ok(PoseEvaluation {
                    energy: PoseEnergy::default(),
                    atom_coords: vec![pose.translation],
                    param_gradient: vec![0.0; 6],
                })
            }

            fn optimize_batch_counted(
                &self,
                starts: &[Pose],
                config: &LocalOptConfig,
                budgets: &[usize],
            ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
                assert_eq!(starts.len(), 4);
                assert_eq!(budgets, [4, 4, 4, 4]);
                let completed = optimize_pose_local_counted(self, &starts[0], config, budgets[0]);
                assert!(completed.result.is_ok());

                self.evaluate_pose(&starts[1]).unwrap();
                for _ in 0..budgets[2] {
                    self.evaluate_pose(&starts[2]).unwrap();
                }
                let error = SearchError::InvalidConfig("CPU search worker thread panicked");
                Ok(vec![
                    completed,
                    CountedLocalOptResult::indeterminate(
                        error.clone(),
                        LocalOptWork {
                            energy_only_evaluations: 1,
                            joint_evaluations: 1,
                            other_evaluations: 1,
                        },
                    ),
                    CountedLocalOptResult::indeterminate(
                        error.clone(),
                        LocalOptWork::joint(budgets[2]),
                    ),
                    CountedLocalOptResult::complete(Err(error), LocalOptWork::default()),
                ])
            }
        }

        let mut config = SearchConfig::new(
            SearchBoxBounds::new(Vec3::ZERO, Vec3::new(40.0, 40.0, 40.0)).unwrap(),
        );
        config.num_chains = 1;
        config.max_init_retries_per_chain = 0;
        config.initial_poses = Some(vec![Pose::identity(0)]);
        config.local_opt.max_evaluations = 4;
        let mut configs = vec![config; 4];

        let evaluator = InterruptedBatch::default();
        let (runs, launches) = search_cpu_mc_batch(&evaluator, &configs, GridCharge::default());
        assert_eq!(launches, 0);
        assert_eq!(runs.len(), configs.len());
        for (run, (expected_total, expected_complete)) in
            runs.into_iter()
                .zip([(1, true), (3, false), (4, false), (0, true)])
        {
            let failure = run.err().expect("the interrupted batch fails");
            assert!(
                failure
                    .message
                    .contains("CPU search worker thread panicked"),
                "{}",
                failure.message
            );
            assert_eq!(failure.total_evaluations, expected_total);
            assert_eq!(failure.evaluations_complete, expected_complete);
        }
        assert_eq!(evaluator.joint_calls.get(), 6);

        configs[1].local_opt.max_evaluations = 3;
        let (runs, launches) = search_cpu_mc_batch(&evaluator, &configs, GridCharge::default());
        assert_eq!(launches, 0);
        assert_eq!(runs.len(), configs.len());
        assert_eq!(evaluator.joint_calls.get(), 6);
        for run in runs {
            let failure = run.err().expect("the mismatched batch fails validation");
            assert!(failure.message.contains("matching local_opt configuration"));
            assert_eq!(failure.total_evaluations, 0);
            assert!(failure.evaluations_complete);
        }
    }

    #[test]
    fn cpu_search_failure_keeps_observed_work_and_marks_overflow_incomplete() {
        for (unresolved, observed, total, complete) in [
            (true, 4, 4, false),
            (false, 4, 4, false),
            (false, 3, 3, true),
        ] {
            let failure = cpu_search_failure(
                1,
                String::new(),
                LocalOptWork::joint(3),
                unresolved,
                Some(observed),
                0.0,
            );
            assert_eq!(failure.total_evaluations, total);
            assert_eq!(failure.evaluations_complete, complete);
        }

        let overflow = cpu_search_failure(
            1,
            String::new(),
            LocalOptWork {
                joint_evaluations: usize::MAX,
                energy_only_evaluations: 1,
                other_evaluations: 0,
            },
            false,
            None,
            0.0,
        );
        assert_eq!(overflow.total_evaluations, usize::MAX);
        assert!(!overflow.evaluations_complete);
    }

    #[test]
    fn ensemble_mc_evaluator_keeps_failed_solve_work_and_remaining_budget() {
        use fd_optim::mc_search::{optimize_pose_batch_local_counted, run_mc_search_batch_counted};

        #[derive(Default)]
        struct ObservedEvaluator {
            calls: Cell<usize>,
            dispatches: RefCell<Vec<(usize, usize)>>,
        }

        impl PoseSearchEvaluator for ObservedEvaluator {
            fn active_torsions(&self) -> usize {
                0
            }

            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }

            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                let call = self.calls.get();
                self.calls.set(call + 1);
                match call {
                    2 => return Err(EvalError::OutOfDomain("reject line-search trial")),
                    3 => return Err(EvalError::SingularGeometry("abort local solve")),
                    _ => {}
                }
                let x = pose.translation;
                Ok(PoseEvaluation {
                    energy: PoseEnergy {
                        search_objective: x.norm_sq(),
                        ..PoseEnergy::default()
                    },
                    atom_coords: vec![x],
                    param_gradient: vec![2.0 * x.x, 2.0 * x.y, 2.0 * x.z, 0.0, 0.0, 0.0],
                })
            }

            fn optimize_batch_counted(
                &self,
                starts: &[Pose],
                config: &LocalOptConfig,
                budgets: &[usize],
            ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
                assert_eq!(starts.len(), 1);
                self.dispatches
                    .borrow_mut()
                    .push((self.calls.get(), budgets[0]));
                optimize_pose_batch_local_counted(self, starts, config, budgets)
            }
        }

        let inner = ObservedEvaluator::default();
        let evaluator = EnsembleMcEvaluator {
            inner: &inner,
            local_solves: Cell::new(0),
        };
        let mut config = SearchConfig::new(
            SearchBoxBounds::new(Vec3::ZERO, Vec3::new(40.0, 40.0, 40.0)).unwrap(),
        );
        config.num_chains = 1;
        config.max_init_retries_per_chain = 0;
        config.initial_poses = Some(vec![Pose::identity(0)]);
        config.max_total_evaluations = Some(5);
        config.local_opt.max_evaluations = 5;
        config.proposals_per_chain = 4;
        config.mutation_probs.translation = 1.0;
        config.mutation_probs.rotation = 0.0;
        config.mutation_probs.torsion = 0.0;

        let mut results = run_mc_search_batch_counted(&evaluator, &[config], None).unwrap();
        let result = results.pop().unwrap();
        assert_eq!(*inner.dispatches.borrow(), [(0, 5), (1, 4), (4, 1)]);
        assert_eq!(inner.calls.get(), 5);
        assert_eq!(result.work.joint_evaluations, inner.calls.get());
        assert_eq!(
            result.result.accounting.total_joint_evaluations,
            inner.calls.get()
        );
        assert_eq!(result.result.accounting.proposals_rejected_local_failure, 1);
        assert_eq!(result.result.accounting.proposals_attempted, 2);
        assert_eq!(evaluator.local_solves.get(), 3);
        assert_eq!(
            result.result.stop_reason,
            SearchStopReason::EvaluationBudgetExhausted
        );
    }

    #[test]
    fn prepared_cpu_evaluators_match_the_checked_paths_bit_for_bit() {
        let receptor =
            load_prepared_molecule(&fixture("pdb_complexes/1stp/receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/1stp/ligand.fdmol")).unwrap();
        let box_path = fixture("pdb_complexes/1stp/box.json");
        let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
        let system =
            build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
                .unwrap();
        let grid = ReceptorGrid::build(
            &system,
            &receptor.provenance.input_sha256,
            &receptor.provenance.typing_policy,
            0.5,
        )
        .unwrap();
        let heavy: Vec<usize> = (0..ligand.atoms.len()).collect();
        let grid_eval = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
        let direct_eval = CpuDirectEvaluator::new(&system, &heavy);
        assert!(grid_eval.prepared.is_some() && direct_eval.prepared.is_some());
        let pivot = system.kinematics.pivot_ref();
        for k in 0..12 {
            let t = k as f64;
            let pose = Pose {
                translation: pivot + Vec3::new(0.3 * t.sin(), 0.4 * t.cos(), 0.2 * t - 1.0),
                orientation: UnitQuaternion::from_rotation_vector(Vec3::new(
                    0.2 * t,
                    -0.1 * t,
                    0.3,
                ))
                .unwrap(),
                torsions: (0..ligand.active_torsion_count)
                    .map(|i| 0.4 * t - 0.3 * i as f64)
                    .collect(),
            };
            let shifted = shift_pose_to_kinematics(&system, &pose);
            let checked_grid = to_pose_evaluation(system.evaluate_grid(&grid, &shifted).unwrap());
            let checked_direct = to_pose_evaluation(system.evaluate_direct(&shifted).unwrap());
            for (prepared, checked) in [
                (grid_eval.evaluate_pose(&pose).unwrap(), checked_grid),
                (direct_eval.evaluate_pose(&pose).unwrap(), checked_direct),
            ] {
                assert_eq!(prepared.energy, checked.energy);
                assert_eq!(prepared.atom_coords, checked.atom_coords);
                assert_eq!(
                    prepared
                        .param_gradient
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    checked
                        .param_gradient
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
        // An invalid system is not prepared; evaluation reports the checked error.
        let mut broken = system.clone();
        broken.intra_pairs.push((1, 1));
        let fallback = CpuDirectEvaluator::new(&broken, &heavy);
        assert!(fallback.prepared.is_none());
        let pose = Pose::identity(ligand.active_torsion_count);
        assert!(fallback.evaluate_pose(&pose).is_err());
    }

    #[test]
    fn diagonal_preconditioned_local_solve_matches_the_contract_and_restraints_stay_opt_in() {
        use fd_cli::cpu_runtime::optimize_pose_local_diagonal;
        let receptor =
            load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let box_path = fixture("pdb_complexes/3ptb/box.json");
        let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
        let system =
            build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
                .unwrap();
        let grid = ReceptorGrid::build(
            &system,
            &receptor.provenance.input_sha256,
            &receptor.provenance.typing_policy,
            0.5,
        )
        .unwrap();
        let heavy = heavy_atom_indices(&ligand);
        let start = Pose {
            translation: system.kinematics.pivot_ref() + Vec3::new(0.6, -0.4, 0.5),
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.4],
        };
        for variant in [OptimizerVariant::Opt00Bfgs, OptimizerVariant::Opt01Lbfgs] {
            let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
            let before = evaluator.evaluate_pose(&start).unwrap();
            let config = LocalOptConfig {
                variant,
                ..LocalOptConfig::default()
            };
            let spent_before = evaluator.evaluations();
            let outcome =
                optimize_pose_local_diagonal(&evaluator, &system, &start, &config, 200).unwrap();
            assert!(outcome.pose.validate().is_ok());
            assert!(outcome.energy.search_objective < before.energy.search_objective);
            assert!(outcome.gradient_norm.is_finite());
            // Every objective call and the final re-evaluation are counted.
            assert_eq!(
                evaluator.evaluations() - spent_before,
                outcome.evaluations,
                "{variant:?}"
            );
            assert!(outcome.evaluations <= 200);
        }
        // The budget is exact, down to a single evaluation.
        for budget in [1usize, 2, 3] {
            let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
            let outcome = optimize_pose_local_diagonal(
                &evaluator,
                &system,
                &start,
                &LocalOptConfig::default(),
                budget,
            )
            .unwrap();
            assert!(outcome.evaluations <= budget, "budget {budget}");
            assert_eq!(evaluator.evaluations(), outcome.evaluations);
        }
        // A fresh evaluator rejects optimizers the metric does not support.
        let config = LocalOptConfig {
            variant: OptimizerVariant::Opt02CautiousLbfgs,
            ..LocalOptConfig::default()
        };
        let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
        assert!(optimize_pose_local_diagonal(&evaluator, &system, &start, &config, 50).is_err());

        // Restraints are opt-in: none reproduces the plain evaluator exactly,
        // an empty set adds exactly zero and an active one only adds penalty.
        let plain = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
        let empty = RestraintSet::default();
        let with_empty = CpuGridEvaluator::new(&system, &grid, &heavy, 1)
            .with_restraints(&empty)
            .unwrap();
        let a = plain.evaluate_pose(&start).unwrap();
        let b = with_empty.evaluate_pose(&start).unwrap();
        assert_eq!(a, b);
        let set = RestraintSet::new(vec![fd_scoring::DistanceRestraint {
            ligand_atom: 0,
            target: fd_scoring::RestraintTarget::Point(Vec3::new(40.0, 40.0, 40.0)),
            lower_angstrom: 0.0,
            upper_angstrom: 1.0,
            force_constant: 2.0,
        }]);
        let held = CpuGridEvaluator::new(&system, &grid, &heavy, 1)
            .with_restraints(&set)
            .unwrap();
        let c = held.evaluate_pose(&start).unwrap();
        assert!(c.energy.constraint_penalty > 0.0);
        assert_eq!(c.energy.intermolecular, a.energy.intermolecular);
        assert_eq!(
            c.energy.search_objective,
            a.energy.search_objective + c.energy.constraint_penalty
        );
        let bad = RestraintSet::new(vec![fd_scoring::DistanceRestraint {
            ligand_atom: 10_000,
            ..set.restraints()[0]
        }]);
        assert!(CpuGridEvaluator::new(&system, &grid, &heavy, 1)
            .with_restraints(&bad)
            .is_err());
    }

    /// 1-D energy along the x translation of the chart: `f(x) = x + a x^2 / 2`.
    struct QuadraticAlongX {
        origin: Vec3,
        curvature: f64,
        dof: usize,
        calls: Cell<usize>,
    }

    impl PoseSearchEvaluator for QuadraticAlongX {
        fn active_torsions(&self) -> usize {
            self.dof - 6
        }
        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }
        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            self.calls.set(self.calls.get() + 1);
            let x = pose.translation.x - self.origin.x;
            let energy = x + 0.5 * self.curvature * x * x;
            let mut param_gradient = vec![0.0; self.dof];
            param_gradient[0] = 1.0 + self.curvature * x;
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: energy,
                    intramolecular: 0.0,
                    box_penalty: 0.0,
                    constraint_penalty: 0.0,
                    search_objective: energy,
                },
                atom_coords: vec![pose.translation],
                param_gradient,
            })
        }
    }

    /// Energy `-angle`: the optimizer always wants to rotate further.
    struct SpinReward {
        max_angle: Cell<f64>,
    }

    impl PoseSearchEvaluator for SpinReward {
        fn active_torsions(&self) -> usize {
            1
        }
        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }
        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let angle = 2.0 * pose.orientation.w().abs().clamp(0.0, 1.0).acos();
            self.max_angle.set(self.max_angle.get().max(angle));
            let mut param_gradient = vec![0.0; 7];
            param_gradient[3] = -1.0;
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: -angle,
                    intramolecular: 0.0,
                    box_penalty: 0.0,
                    constraint_penalty: 0.0,
                    search_objective: -angle,
                },
                atom_coords: vec![pose.translation],
                param_gradient,
            })
        }
    }

    #[test]
    fn diagonal_solve_keeps_the_accepted_point_across_armijo_rejections_and_the_rotation_radius() {
        use fd_cli::cpu_runtime::optimize_pose_local_diagonal;
        let receptor =
            load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let box_path = fixture("pdb_complexes/3ptb/box.json");
        let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
        let system =
            build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
                .unwrap();
        let start = Pose {
            translation: system.kinematics.pivot_ref(),
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.0],
        };
        let evaluator = QuadraticAlongX {
            origin: start.translation,
            // With the metric scale 1/sqrt(1.001), the first trial lowers the
            // raw energy yet fails the Armijo bound, so the accepted point is
            // the start (z = 0), which a lowest-energy-only cache would drop.
            curvature: 2.0018999,
            dof: 7,
            calls: Cell::new(0),
        };
        let config = LocalOptConfig::default();
        let outcome =
            optimize_pose_local_diagonal(&evaluator, &system, &start, &config, 2).unwrap();
        assert!(outcome.evaluations <= 2);
        assert_eq!(evaluator.calls.get(), outcome.evaluations);
        assert_eq!(outcome.pose.translation, start.translation);
        assert_eq!(outcome.energy.search_objective, 0.0);

        // The chart radius is enforced exactly like `FixedChartObjective`.
        let tight = LocalOptConfig {
            rotation_chart_radius: 0.1,
            ..LocalOptConfig::default()
        };
        let spinning = SpinReward {
            max_angle: Cell::new(0.0),
        };
        let _ = optimize_pose_local_diagonal(&spinning, &system, &start, &tight, 50);
        let seen = spinning.max_angle.get();
        assert!(seen > 0.0 && seen < 0.1 + 1e-9, "evaluated rotation {seen}");
        let wide = LocalOptConfig::default();
        let spinning = SpinReward {
            max_angle: Cell::new(0.0),
        };
        let _ = optimize_pose_local_diagonal(&spinning, &system, &start, &wide, 50);
        assert!(
            spinning.max_angle.get() > 0.1,
            "the default radius is wider"
        );
    }

    #[test]
    fn cpu_grid_evaluator_aligns_world_anchor_and_lowers_energy() {
        let receptor =
            load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let box_path = fixture("pdb_complexes/3ptb/box.json");
        let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
        let system =
            build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
                .unwrap();
        let grid = ReceptorGrid::build(
            &system,
            &receptor.provenance.input_sha256,
            &receptor.provenance.typing_policy,
            0.5,
        )
        .unwrap();
        let heavy_indices: Vec<usize> = ligand
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.element != Element::H)
            .map(|(i, _)| i)
            .collect();
        let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy_indices, 1);
        let crystal_world = Pose {
            translation: system.kinematics.pivot_ref(),
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.0],
        };
        let eval0 = evaluator.evaluate_pose(&crystal_world).unwrap();
        for (actual, atom) in eval0.atom_coords.iter().zip(&ligand.atoms) {
            assert!((*actual - atom.raw.position_angstrom).norm() < 1e-12);
        }
        let outcome =
            optimize_pose_local(&evaluator, &crystal_world, &LocalOptConfig::default(), 64)
                .unwrap();
        assert!(outcome.energy.search_objective <= eval0.energy.search_objective);
        // Every executed evaluation is observed, so a later failure in a search
        // still reports the work already spent instead of zero.
        let observed = evaluator.observed_evaluations.load(Ordering::Relaxed);
        assert!(observed > 1, "optimizer evaluations must be counted");
        assert_eq!(observed, 1 + outcome.evaluations);
        let failure = SearchFailure {
            resident_proposals: None,
            evaluations_complete: true,
            exit_code: 1,
            message: "later batch failed".into(),
            total_evaluations: observed,
            search_ms: 0.0,
            cuda_kernel_ms: 0.0,
            cuda_htod_ms: 0.0,
            cuda_dtoh_ms: 0.0,
        };
        assert_eq!(failure.total_evaluations, observed);
        let (code, msg): (u8, String) = failure.into();
        assert_eq!((code, msg.as_str()), (1, "later batch failed"));
    }

    #[test]
    fn cuda_grid_and_ligand_desc_match_cpu_system_contract() {
        let receptor =
            load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let box_path = fixture("pdb_complexes/3ptb/box.json");
        let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
        let system =
            build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
                .unwrap();
        let (header, nodes) = cuda_grid_header(&system, 0.5).unwrap();
        assert_eq!(header.nx as usize, nodes[0]);
        let cpu = ReceptorGrid::build(&system, "hash", "policy", 0.5).unwrap();
        assert_eq!(cpu.node_counts(), nodes);
        assert_eq!(header.num_types as usize, XS_TYPE_COUNT);
        let desc = build_cuda_ligand_desc(&ligand, &system, ScoringKind::Vina.profile()).unwrap();
        assert_eq!(desc.atoms.len(), ligand.atoms.len());
        let non_xs = desc
            .atoms
            .iter()
            .filter(|a| a.type_id == FD_NO_XS_TYPE)
            .count();
        assert_eq!(non_xs, 3);
        assert_eq!(desc.joints.len(), 1);
    }

    fn base_args(extra: &[&str]) -> Vec<String> {
        let mut args: Vec<String> = [
            "--receptor",
            "r.fdmol",
            "--ligand",
            "l.fdmol",
            "--out-dir",
            "out",
            "--center",
            "0,0,0",
            "--size",
            "20,20,20",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        args.extend(extra.iter().map(|s| (*s).to_owned()));
        args
    }

    #[test]
    fn policy_preset_resident_wide_matches_resident_mc_flag() {
        let preset = parse_dock_args(&base_args(&[
            "--backend",
            "cuda",
            "--policy-preset",
            "resident-wide@1",
        ]))
        .unwrap();
        let flag = parse_dock_args(&base_args(&["--backend", "cuda", "--resident-mc"])).unwrap();
        assert!(preset.resident_mc);
        assert_eq!(preset.exhaustiveness, flag.exhaustiveness);
        assert_eq!(preset.opt_ins.auto_budget, flag.opt_ins.auto_budget);
        assert!(parse_dock_args(&base_args(&["--policy-preset", "legacy@1"])).is_ok());
    }

    #[test]
    fn cooperative_lineage_flag_is_confined_to_one_cooperative_seed() {
        let coop = [
            "--policy-preset",
            STERIC_COOPERATIVE_V1,
            SEARCH_EVALUATION_BUDGET_FLAG,
            "4096",
        ];
        let with = |extra: &[&str]| {
            let args = [&coop[..], &[steric_cooperative::LINEAGE_FLAG], extra].concat();
            parse_dock_args(&base_args(&args))
        };
        let origins = with(&[]).unwrap().opt_ins;
        assert!(origins.audit_steric_lineage && !origins.audit_steric_hard_poses);
        let poses = steric_cooperative::HARD_POSES_FLAG;
        assert!(with(&[poses]).unwrap().opt_ins.audit_steric_hard_poses);
        assert!(parse_dock_args(&base_args(&[&coop[..], &[poses]].concat())).is_err());
        assert!(with(&[poses, poses]).is_err());
        assert!(
            !parse_dock_args(&base_args(&coop))
                .unwrap()
                .opt_ins
                .audit_steric_lineage
        );
        let cuda = with(&["--backend", "cuda", poses]);
        if cfg!(all(target_os = "linux", target_pointer_width = "64")) {
            let cuda = cuda.unwrap();
            assert!(cuda.opt_ins.audit_steric_lineage && cuda.opt_ins.audit_steric_hard_poses);
        } else {
            assert!(cuda.is_err());
        }
        for extra in [
            &["--backend", "cuda", "--resident-mc"][..],
            &["--num-seeds", "2"],
            &["--parquet-dir", "p"],
        ] {
            assert!(with(extra).is_err(), "{extra:?}");
            assert!(with(&[&[poses][..], extra].concat()).is_err(), "{extra:?}");
        }
        let independent = [
            steric_cooperative::LINEAGE_FLAG,
            SEARCH_EVALUATION_BUDGET_FLAG,
            "4096",
        ];
        assert!(parse_dock_args(&base_args(&independent)).is_err());
        for extra in [
            &["--pocket", "x"][..],
            &["--receptor-ensemble", "x"],
            &["--scoring", "ad4"],
        ] {
            for flag in [
                steric_cooperative::LINEAGE_FLAG,
                poses,
                candidate_audit::WORK_FLAG,
            ] {
                let args = base_args(&[&[flag], extra].concat());
                let (code, message) = run(&args).unwrap_err();
                assert_eq!(code, 2);
                assert!(message.contains(flag), "{message}");
            }
        }
    }

    #[test]
    fn counted_cuda_resident_mc_budget_is_explicit_and_fails_closed() {
        let cap = [
            "--backend",
            "cuda",
            "--resident-mc",
            SEARCH_EVALUATION_BUDGET_FLAG,
            "4097",
        ];
        let bounded = parse_dock_args(&base_args(&cap)).unwrap();
        assert_eq!(bounded.opt_ins.search_evaluation_budget, Some(4097));
        assert!(!bounded.opt_ins.steric_control);
        let control = |n: &str| {
            parse_dock_args(&base_args(
                &[&cap[..], &["--exhaustiveness", n, STERIC_CONTROL]].concat(),
            ))
        };
        assert!(control("16").unwrap().opt_ins.steric_control);
        assert!(control("17").is_err());
        assert!(parse_dock_args(&base_args(&[
            "--backend",
            "cuda",
            "--resident-mc",
            "--exhaustiveness",
            "16",
            STERIC_CONTROL
        ]))
        .is_err());
        let trace = candidate_audit::WORK_FLAG;
        let observed = parse_dock_args(&base_args(&[&cap[..], &[trace]].concat())).unwrap();
        assert!(!bounded.opt_ins.audit_resident_work && observed.opt_ins.audit_resident_work);
        assert!(!observed.opt_ins.audit_every_step && !observed.opt_ins.audit_resident_candidates);
        let coop = [
            "--backend",
            "cuda",
            "--policy-preset",
            STERIC_COOPERATIVE_V1,
            SEARCH_EVALUATION_BUDGET_FLAG,
            "4097",
        ];
        let test = |flag| parse_dock_args(&base_args(&[&coop[..], &[flag]].concat()));
        if cfg!(all(target_os = "linux", target_pointer_width = "64")) {
            assert!(test(STERIC_CONTROL).unwrap().opt_ins.steric_control);
            assert!(test(trace).err().unwrap().1.contains(trace));
        } else {
            assert!(test(STERIC_CONTROL).is_err());
            assert!(test(trace).is_err());
        }
        for invalid in [
            &[trace][..],
            &["--backend", "cuda", "--resident-mc", trace],
            &[
                "--backend",
                "cpu",
                SEARCH_EVALUATION_BUDGET_FLAG,
                "4097",
                trace,
            ],
            &[
                "--backend",
                "cuda",
                "--policy-preset",
                STERIC_COOPERATIVE_V1,
                SEARCH_EVALUATION_BUDGET_FLAG,
                "4097",
                trace,
            ],
        ] {
            assert!(parse_dock_args(&base_args(invalid)).is_err());
        }
        assert!(bounded.resident_mc && !bounded.auto_optimizer);
        assert_eq!(bounded.optimizer, OptimizerVariant::Opt00Bfgs);
        let (code, message) = bounded
            .optimizer_for_ligand(MAX_BFGS_DIMENSION - 5)
            .unwrap_err();
        assert_eq!(code, 2);
        assert!(message.contains("omit --search-evaluation-budget and use --optimizer opt01"));
        let caps = |a, b| resident_group_budget(16, [a, b].into_iter());
        assert_eq!(caps(None, None).unwrap(), None);
        assert_eq!(caps(Some(17), Some(17)).unwrap(), Some(17));
        assert!(caps(Some(16), None).is_err());
        assert!(caps(Some(16), Some(17)).is_err());
        assert!(caps(Some(15), Some(15)).is_err());
        assert!(caps(Some(u32::MAX as usize), Some(u32::MAX as usize)).is_err());
        let at_limit = |budget: &str| {
            let mut args = cap;
            args[4] = budget;
            parse_dock_args(&base_args(
                &[&args[..], &["--exhaustiveness", "16"]].concat(),
            ))
        };
        let parsed = at_limit("16").unwrap();
        assert_eq!(parsed.opt_ins.search_evaluation_budget, Some(16));
        assert!(at_limit("15").is_err());
        for extra in [
            &["--policy-preset", "resident-wide@1"][..],
            &["--optimizer", "opt01"],
            &["--scoring", "vinardo"],
            &["--refine-direct", "rescore"],
            &["--rmsd-metric", "symmetry"],
            &["--init-sampler", "halton"],
            &["--num-seeds", "2"],
            &["--device-diversity"],
            &[candidate_audit::FLAG],
            &[candidate_audit::EVERY_STEP_FLAG],
            &[candidate_audit::FINAL_BANK_FLAG],
        ] {
            let args = [&cap[..], extra].concat();
            assert!(parse_dock_args(&base_args(&args)).is_err(), "{args:?}");
        }
        // Resident MC chosen by policy or CUDA Halton starts is not explicit.
        for implicit in [
            &["--backend", "cuda", "--policy-preset", "resident-wide@1"][..],
            &["--backend", "cuda", "--init-sampler", "halton"],
            &["--backend", "cuda"],
        ] {
            let args = [implicit, &[SEARCH_EVALUATION_BUDGET_FLAG, "4097"]].concat();
            assert!(parse_dock_args(&base_args(&args)).is_err(), "{args:?}");
        }
        for raw in ["4294967295", "4294967296"] {
            let mut reserved = cap;
            reserved[4] = raw;
            let (_, message) = parse_dock_args(&base_args(&reserved)).err().unwrap();
            assert!(message.contains("below u32::MAX"), "{raw}: {message}");
        }
        let mut malformed = cap;
        malformed[4] = "-1";
        assert!(parse_dock_args(&base_args(&malformed)).is_err());
    }

    #[test]
    fn screen_admission_charges_spare_prepared_capacity_without_changing_scientific_budget() {
        let ligand = fixture("pdb_complexes/3ptb/ligand.fdmol");
        let receptor = fixture("pdb_complexes/3ptb/receptor.fdmol");
        let box_path = fixture("pdb_complexes/3ptb/box.json");
        let cfg = parse_dock_args(
            &[
                "--backend",
                "cpu",
                "--receptor",
                receptor.to_str().unwrap(),
                "--ligand",
                ligand.to_str().unwrap(),
                "--box-json",
                box_path.to_str().unwrap(),
                "--out-dir",
                "unused-screen-admission",
                "--num-modes",
                "3",
            ]
            .map(str::to_owned),
        )
        .unwrap();
        let mut prepared = PreparedDock::prepare(&cfg).unwrap();
        let original = crate::screen::task_spec(0, &prepared, "grid", false).unwrap();
        fn grow<T: PartialEq + std::fmt::Debug + Clone>(slab: &mut Vec<T>) -> u64 {
            let original = slab.clone();
            let before = slab.capacity();
            slab.reserve_exact(before + 37);
            assert_eq!(*slab, original);
            ((slab.capacity() - before) * std::mem::size_of::<T>()) as u64
        }
        let added = grow(&mut prepared.receptor_bytes)
            + grow(&mut prepared.ligand_bytes)
            + grow(&mut prepared.receptor.atoms)
            + grow(&mut prepared.ligand.atoms)
            + grow(&mut prepared.system.receptor_sites)
            + grow(&mut prepared.system.ligand_sites)
            + grow(&mut prepared.system.intra_pairs)
            + grow(&mut prepared.heavy_indices);
        let expanded = crate::screen::task_spec(0, &prepared, "grid", false).unwrap();
        let mut expected_work = original.work;
        expected_work.host_bytes += added;
        assert!(added > 0);
        assert_eq!(expanded.work, expected_work);
        assert_eq!(expanded.budget, original.budget);
    }

    #[test]
    fn prepared_payload_charges_struct_preview_buffers_box_source_and_remarks() {
        let ligand = fixture("pdb_complexes/3ptb/ligand.fdmol");
        let receptor = fixture("pdb_complexes/3ptb/receptor.fdmol");
        let box_path = fixture("pdb_complexes/3ptb/box.json");
        let cfg = parse_dock_args(
            &[
                "--backend",
                "cpu",
                "--receptor",
                receptor.to_str().unwrap(),
                "--ligand",
                ligand.to_str().unwrap(),
                "--box-json",
                box_path.to_str().unwrap(),
                "--out-dir",
                "unused-payload",
            ]
            .map(str::to_owned),
        )
        .unwrap();
        let mut prepared = PreparedDock::prepare(&cfg).unwrap();
        prepared.box_source = String::new();
        prepared.receptor.remarks = Vec::new();
        prepared.ligand.remarks = Vec::new();
        let bytes = |p: &PreparedDock| p.prepared_host_payload_bytes().unwrap();
        let empty = bytes(&prepared);

        prepared.parquet_sources = Some(ParquetSources::Preview([Vec::new(), Vec::new()]));
        assert_eq!(bytes(&prepared), empty);
        let (first, second) = (Vec::with_capacity(41), Vec::with_capacity(43));
        let preview = (first.capacity() + second.capacity()) as u64;
        prepared.parquet_sources = Some(ParquetSources::Preview([first, second]));
        assert_eq!(bytes(&prepared), empty + preview);

        // Distinct capacities expose a skipped or repeated digest or role.
        let (receptor, receptor_text) =
            crate::result_dataset::VerifiedInput::with_digest_capacities([67, 131, 257]);
        let (ligand, ligand_text) =
            crate::result_dataset::VerifiedInput::with_digest_capacities([521, 1031, 2053]);
        prepared.parquet_sources = Some(ParquetSources::Canonical([receptor, ligand]));
        assert_eq!(bytes(&prepared), empty + receptor_text + ligand_text);
        prepared.parquet_sources = None;

        prepared.box_source = String::with_capacity(47);
        assert_eq!(
            bytes(&prepared),
            empty + prepared.box_source.capacity() as u64
        );
        prepared.box_source = String::new();

        for receptor_side in [true, false] {
            let mut remarks = Vec::with_capacity(3);
            remarks.push(String::new());
            let slab = (remarks.capacity() * std::mem::size_of::<String>()) as u64;
            let molecule = if receptor_side {
                &mut prepared.receptor
            } else {
                &mut prepared.ligand
            };
            molecule.remarks = remarks;
            assert_eq!(bytes(&prepared), empty + slab);
            let molecule = if receptor_side {
                &mut prepared.receptor
            } else {
                &mut prepared.ligand
            };
            molecule.remarks[0].reserve_exact(53);
            let text = molecule.remarks[0].capacity() as u64;
            assert_eq!(bytes(&prepared), empty + slab + text);
            prepared.receptor.remarks = Vec::new();
            prepared.ligand.remarks = Vec::new();
        }

        // With the directly owned vectors empty, only the inline struct (counted
        // once) and the joint index lists remain.
        prepared.receptor_bytes = Vec::new();
        prepared.ligand_bytes = Vec::new();
        for molecule in [&mut prepared.receptor, &mut prepared.ligand] {
            molecule.atoms = Vec::new();
            molecule.bonds = Vec::new();
            molecule.branches = Vec::new();
            molecule.root_atom_indices = Vec::new();
        }
        prepared.system.receptor_sites = Vec::new();
        prepared.system.ligand_sites = Vec::new();
        prepared.system.intra_pairs = Vec::new();
        prepared.heavy_indices = Vec::new();
        let joints: usize = prepared
            .system
            .kinematics
            .joints()
            .iter()
            .map(|joint| joint.moving_atoms.capacity() * std::mem::size_of::<usize>())
            .sum();
        assert_eq!(
            bytes(&prepared),
            (std::mem::size_of::<PreparedDock>() + joints) as u64
        );
    }

    #[test]
    fn screen_finish_omits_ensemble_poses_and_preserves_published_pose_artifacts() {
        let scratch = Scratch::new("ferrumdock-screen-finish");
        let output = scratch.0.join("out");
        let ligand = fixture("pdb_complexes/3ptb/ligand.fdmol");
        let receptor = fixture("pdb_complexes/3ptb/receptor.fdmol");
        let box_path = fixture("pdb_complexes/3ptb/box.json");
        let cfg = parse_dock_args(
            &[
                "--backend",
                "cpu",
                "--receptor",
                receptor.to_str().unwrap(),
                "--ligand",
                ligand.to_str().unwrap(),
                "--box-json",
                box_path.to_str().unwrap(),
                "--out-dir",
                output.to_str().unwrap(),
                "--exhaustiveness",
                "2",
                "--mc-steps",
                "3",
                "--local-evals",
                "32",
                "--num-modes",
                "3",
                "--cpu-threads",
                "1",
                "--spacing",
                "1.0",
            ]
            .map(str::to_owned),
        )
        .unwrap();
        let prepared = PreparedDock::prepare(&cfg).unwrap();
        let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
        let search = || prepared.search(&grid, None, grid.charge).unwrap();
        let default = prepared
            .finish_nodes(
                grid.nodes(),
                search(),
                "miss",
                TotalClock::Phases,
                RefineDirectMode::None,
            )
            .unwrap();
        assert_eq!(default.ensemble_poses.len(), default.modes_written);
        assert!(default.modes_written > 0);
        assert_eq!(
            default.ensemble_poses[0].reported_score,
            default.best_reported_score
        );
        assert_eq!(
            default.ensemble_poses[0].heavy_coords.len(),
            prepared.heavy_indices.len()
        );
        let artifacts = || {
            ["poses.pdbqt", "poses.sdf", "scores.tsv"]
                .map(|name| fs::read(output.join(name)).unwrap())
        };
        let expected = artifacts();

        let compact = prepared
            .finish_nodes_with_refinement_spend(
                grid.nodes(),
                search(),
                "miss",
                TotalClock::Phases,
                RefineDirectMode::None,
                None,
                EnsemblePoses::Omit,
                &mut RefinementSpend::default(),
            )
            .unwrap();
        assert!(compact.ensemble_poses.is_empty());
        assert_eq!(compact.modes_written, default.modes_written);
        assert_eq!(compact.best_reported_score, default.best_reported_score);
        assert_eq!(compact.total_evaluations, default.total_evaluations);
        assert_eq!(artifacts(), expected);
        fs::remove_dir_all(output).unwrap();
    }

    #[test]
    fn cuda_halton_automatically_uses_resident_starts_with_one_attempt() {
        let cfg = parse_dock_args(&base_args(&[
            "--backend",
            "cuda",
            "--init-sampler",
            "halton",
            "--exhaustiveness",
            "3",
        ]))
        .unwrap();
        let mut cfg = cfg;
        cfg.receptor_path = fixture("pdb_complexes/3ptb/receptor.fdmol")
            .display()
            .to_string();
        cfg.ligand_path = fixture("pdb_complexes/3ptb/ligand.fdmol")
            .display()
            .to_string();
        cfg.box_spec =
            BoxSpec::JsonFile(fixture("pdb_complexes/3ptb/box.json").display().to_string());
        let task = PreparedDock::prepare(&cfg).unwrap();
        assert!(task.cfg.resident_mc);
        let poses = resident_chain_starts(&task.search_cfg, &task.system).unwrap();
        let reference = task.search_cfg.initial_poses.as_ref().unwrap();
        assert_eq!(poses.len(), 3);
        for (actual, start) in poses.iter().zip(reference) {
            let v = start.translation - task.system.kinematics.pivot_ref();
            assert_eq!(actual.translation, [v.x as f32, v.y as f32, v.z as f32]);
            assert_eq!(
                actual.torsions,
                start.torsions.iter().map(|&t| t as f32).collect::<Vec<_>>()
            );
        }
        assert_eq!(
            build_resident_chunk_options(&task.search_cfg)
                .unwrap()
                .max_init_attempts,
            1
        );
        let mut invalid = task.search_cfg.clone();
        invalid.max_init_retries_per_chain = 1;
        assert!(resident_chain_starts(&invalid, &task.system).is_err());
    }

    #[test]
    fn cuda_random_and_explicit_resident_keep_their_seeded_execution_paths() {
        let default = parse_dock_args(&base_args(&["--backend", "cuda"])).unwrap();
        assert!(!default.resident_mc);
        let random = parse_dock_args(&base_args(&[
            "--backend",
            "cuda",
            "--init-sampler",
            "random",
        ]))
        .unwrap();
        assert!(!random.resident_mc);
        let resident =
            parse_dock_args(&base_args(&["--backend", "cuda", "--resident-mc"])).unwrap();
        assert!(resident.resident_mc);
        // Explicit starts spend one initialization solve. Legacy random starts
        // may spend four, so only Halton fits this per-chain device budget.
        assert!(validate_resident_budget(1, u32::MAX as usize / 2, true).is_ok());
        assert!(validate_resident_budget(1, u32::MAX as usize / 2, false).is_err());
    }

    #[test]
    fn resident_csa_accepts_only_the_explicit_native_configuration() {
        let flags = [
            "--backend",
            "cuda",
            "--search-strategy",
            "csa",
            "--init-sampler",
            "halton",
            "--resident-csa",
        ];
        let native = parse_dock_args(&base_args(&flags)).unwrap();
        assert_eq!(native.search_execution(), "resident-csa");
        assert_eq!(fallback_cuda_mapping_label(&native), "thread-per-pose");
        assert!(!native.resident_mc);
        let host = parse_dock_args(&base_args(&flags[..4])).unwrap();
        assert_eq!(host.search_execution(), "host-mc");

        for (extras, expected) in [
            (&["--optimizer", "opt01"][..], "--optimizer opt00"),
            (
                &["--cuda-mapping", "warp"][..],
                "--cuda-mapping auto or thread",
            ),
            (&["--rmsd-metric", "symmetry"][..], "--rmsd-metric direct"),
            (&["--device-diversity"][..], "omit --device-diversity"),
            (&["--scoring", "ad4"][..], "ad4"),
        ] {
            let mut options = flags.to_vec();
            options.extend(extras);
            let error = parse_dock_args(&base_args(&options)).err().unwrap();
            assert_eq!(error.0, 2, "{options:?}");
            assert!(error.1.contains(expected), "{}", error.1);
        }
        for (index, value, expected) in [
            (1, "cpu", "--backend cuda"),
            (3, "lga", "--search-strategy csa"),
            (5, "random", "--init-sampler halton"),
        ] {
            let mut options = flags;
            options[index] = value;
            let error = parse_dock_args(&base_args(&options)).err().unwrap();
            assert_eq!(error.0, 2, "{options:?}");
            assert!(error.1.contains(expected), "{}", error.1);
        }
        assert!(native.optimizer_for_ligand(MAX_BFGS_DIMENSION - 5).is_err());
    }

    #[test]
    fn resident_csa_keeps_the_cpu_halton_cohort_and_seed_order() {
        let fixture_config = |backend: &str, resident| {
            let mut flags = vec![
                "--backend",
                backend,
                "--search-strategy",
                "csa",
                "--init-sampler",
                "halton",
                "--seed",
                "41",
                "--exhaustiveness",
                "3",
            ];
            if resident {
                flags.push("--resident-csa");
            }
            let mut cfg = parse_dock_args(&base_args(&flags)).unwrap();
            cfg.receptor_path = fixture("pdb_complexes/3ptb/receptor.fdmol")
                .display()
                .to_string();
            cfg.ligand_path = fixture("pdb_complexes/3ptb/ligand.fdmol")
                .display()
                .to_string();
            cfg.box_spec =
                BoxSpec::JsonFile(fixture("pdb_complexes/3ptb/box.json").display().to_string());
            PreparedDock::prepare(&cfg).unwrap()
        };
        let reference = fixture_config("cpu", false);
        let actual = fixture_config("cuda", true);
        let starts = actual.search_cfg.initial_poses.as_ref().unwrap();
        assert_eq!(starts.len(), 6);
        assert_eq!(Some(starts), reference.search_cfg.initial_poses.as_ref());
        assert_eq!(actual.search_cfg.max_init_retries_per_chain, 0);
        for seed in [42, 43] {
            let actual = actual.clone_for_seed(seed, "out".to_owned());
            let reference = reference.clone_for_seed(seed, "out".to_owned());
            assert_eq!(
                actual.search_cfg.initial_poses,
                reference.search_cfg.initial_poses
            );
            assert_ne!(actual.search_cfg.initial_poses.as_ref().unwrap(), starts);
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn resident_csa_failure_keeps_exact_and_unresolved_work_distinct() {
        for (unresolved, expected) in [(0, "exact"), (12, "lower_bound")] {
            let failure = resident_csa_failure(
                1,
                "incomplete GPU request".to_owned(),
                fd_cuda::population::ResidentCsaWork {
                    joint_evaluations: 7,
                    unresolved,
                    ..fd_cuda::population::ResidentCsaWork::default()
                },
                Instant::now(),
            );
            assert_eq!(failure.total_evaluations, 7);
            assert_eq!(failure.evaluations_complete, unresolved == 0);
            assert!(failure.message.contains(&format!("accounting={expected}")));
        }
    }

    #[test]
    fn implicit_and_explicit_optimizers_respect_the_dense_bfgs_limit() {
        let max_torsions = MAX_BFGS_DIMENSION - 6;
        let implicit = parse_dock_args(&base_args(&[])).unwrap();
        assert_eq!(
            implicit.optimizer_for_ligand(max_torsions).unwrap(),
            OptimizerVariant::Opt00Bfgs
        );
        assert_eq!(
            implicit.optimizer_for_ligand(max_torsions + 1).unwrap(),
            OptimizerVariant::Opt01Lbfgs
        );
        let dense = parse_dock_args(&base_args(&["--optimizer", "opt00"])).unwrap();
        assert!(dense.optimizer_for_ligand(max_torsions + 1).is_err());
        let pinned = parse_dock_args(&base_args(&["--optimizer", "opt02"])).unwrap();
        assert_eq!(
            pinned.optimizer_for_ligand(max_torsions + 1).unwrap(),
            OptimizerVariant::Opt02CautiousLbfgs
        );
    }

    #[test]
    fn cuda_rejects_local_evals_above_u32_as_usage_error() {
        let err = checked_effort_for_backend(BackendKind::Cuda, 1, 1, 4_294_967_296).unwrap_err();
        assert_eq!(err.0, 2);
        assert!(checked_effort_for_backend(BackendKind::Cuda, 1, 1, u32::MAX as usize).is_ok());
        let mut args = base_args(&["--backend", "cuda", "--local-evals", "4294967296"]);
        assert_eq!(parse_dock_args(&args).err().map(|e| e.0), Some(2));
        args.clear();
    }

    #[test]
    fn cuda_accepts_every_optimizer_and_scoring_profile_flag() {
        for opt in ["opt00", "opt01", "opt02", "opt03"] {
            let cfg =
                parse_dock_args(&base_args(&["--backend", "cuda", "--optimizer", opt])).unwrap();
            assert_eq!(cfg.backend, BackendKind::Cuda);
            assert_eq!(cfg.scoring, ScoringKind::Vina);
        }
        let cfg = parse_dock_args(&base_args(&["--scoring", "vinardo"])).unwrap();
        assert_eq!(cfg.scoring, ScoringKind::Vinardo);
        let err = parse_dock_args(&base_args(&["--scoring", "gnina"]))
            .err()
            .unwrap();
        assert_eq!(err.0, 2);
        assert!(err.1.contains("vina, vinardo"));
    }

    #[test]
    fn cpu_ordinal_and_conflicting_box_flags_are_rejected_explicitly() {
        let cpu_ord = parse_dock_args(&[
            "--receptor".to_owned(),
            "r.fdmol".to_owned(),
            "--ligand".to_owned(),
            "l.fdmol".to_owned(),
            "--out-dir".to_owned(),
            "out".to_owned(),
            "--center".to_owned(),
            "0,0,0".to_owned(),
            "--size".to_owned(),
            "20,20,20".to_owned(),
            "--device-ordinal".to_owned(),
            "0".to_owned(),
        ])
        .err()
        .unwrap();
        assert_eq!(cpu_ord.0, 2);

        let conflict = parse_dock_args(&[
            "--receptor".to_owned(),
            "r.fdmol".to_owned(),
            "--ligand".to_owned(),
            "l.fdmol".to_owned(),
            "--out-dir".to_owned(),
            "out".to_owned(),
            "--box-json".to_owned(),
            "b.json".to_owned(),
            "--center".to_owned(),
            "0,0,0".to_owned(),
        ])
        .err()
        .unwrap();
        assert_eq!(conflict.0, 2);
    }

    #[test]
    fn refine_direct_flag_defaults_to_none_and_rejects_unknown_values() {
        let (_, default_mode, _) = parse_dock_args_with_refine(&base_args(&[])).unwrap();
        assert_eq!(default_mode, RefineDirectMode::None);
        for (raw, expected) in [
            ("none", RefineDirectMode::None),
            ("rescore", RefineDirectMode::Rescore),
            ("minimize", RefineDirectMode::Minimize),
        ] {
            let (_, mode, _) =
                parse_dock_args_with_refine(&base_args(&["--refine-direct", raw])).unwrap();
            assert_eq!(mode, expected);
        }
        let err = parse_dock_args_with_refine(&base_args(&["--refine-direct", "invalid"]))
            .err()
            .unwrap();
        assert_eq!(err.0, 2);
        assert!(err.1.contains("none, rescore, minimize"));
    }

    #[test]
    fn direct_refinement_preserves_valid_pose_when_update_is_rejected() {
        let cfg = cpu_3ptb_args(1, BudgetValue::Explicit(32));
        let prepared = PreparedDock::prepare(&cfg).unwrap();
        let evaluator = CpuDirectEvaluator::new(&prepared.system, &prepared.heavy_indices);
        let crystal_world = Pose {
            translation: prepared.system.kinematics.pivot_ref(),
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.0],
        };
        let base_eval = evaluator.evaluate_pose(&crystal_world).unwrap();
        let base_heavy = extract_checked_heavy_coords(
            &base_eval.atom_coords,
            &prepared.heavy_indices,
            prepared.ligand.atoms.len(),
        )
        .unwrap();
        let base_violation = prepared.search_cfg.search_box.max_violation(&base_heavy);
        assert!(
            base_violation
                <= prepared
                    .search_cfg
                    .search_box
                    .feasibility_tolerance_angstrom
        );

        // Passing an artificially low `base_search_objective` forces rejection
        // of any update that does not beat it, preserving None (pre-refinement pose).
        let rejected = prepared.try_minimize_candidate_direct(
            &evaluator,
            &crystal_world,
            -1_000_000.0,
            base_violation,
            true,
            16,
        );
        assert!(rejected.is_none());

        // Under the real baseline energy, direct LocalChart minimization succeeds
        // and stays feasible inside the box.
        let accepted = prepared
            .try_minimize_candidate_direct(
                &evaluator,
                &crystal_world,
                base_eval.energy.search_objective,
                base_violation,
                true,
                32,
            )
            .unwrap();
        assert!(accepted.feasible, "minimized pose must stay box-feasible");
        assert!(accepted.direct_energy.search_objective <= base_eval.energy.search_objective);
    }

    #[test]
    fn resident_chain_accounting_separates_init_retries_from_proposal_failures() {
        let s_ok = fd_cuda::FdMcChainStateF32 {
            initialized: 1,
            proposals_attempted: 16,
            proposals_accepted_mc: 5,
            proposals_rejected_mc: 11,
            ..Default::default()
        };
        assert_eq!(decompose_resident_chain_accounting(&s_ok), (1, 0, 0));

        // 4 failed init attempts (all retries exhausted) -> initialized=2, proposals=0
        let s_fail_init = fd_cuda::FdMcChainStateF32 {
            initialized: 2,
            proposals_rejected_local: 4,
            ..Default::default()
        };
        assert_eq!(decompose_resident_chain_accounting(&s_fail_init), (4, 0, 4));

        // 1 failed init retry + success + 16 proposals with 2 failed proposals
        let s_mixed = fd_cuda::FdMcChainStateF32 {
            initialized: 1,
            proposals_attempted: 16,
            proposals_accepted_mc: 6,
            proposals_rejected_mc: 8,
            proposals_rejected_local: 3,
            ..Default::default()
        };
        assert_eq!(decompose_resident_chain_accounting(&s_mixed), (2, 2, 1));

        let spent = fd_cuda::FdMcChainStateF32 {
            budget_exhausted: 1,
            ..s_ok
        };
        let active = fd_cuda::FdMcChainStateF32 {
            remaining_evals: 3,
            ..s_mixed
        };
        let failed = fd_cuda::FdMcChainStateF32 {
            remaining_evals: 7,
            ..s_fail_init
        };
        let mixed = [&spent, &active, &failed];
        assert!(!resident_quota_spent(mixed.into_iter()));
        assert_eq!(
            resident_stop_reason(mixed.into_iter(), true, 2, true),
            SearchStopReason::Completed
        );
        let terminal = [&spent, &failed];
        assert!(resident_quota_spent(terminal.into_iter()));
        assert_eq!(
            resident_stop_reason(terminal.into_iter(), true, 1, true),
            SearchStopReason::EvaluationBudgetExhausted
        );
        assert_eq!(
            resident_stop_reason(terminal.into_iter(), true, 1, false),
            SearchStopReason::NoFeasiblePoses
        );
        assert_eq!(
            resident_stop_reason([&failed].into_iter(), true, 0, false),
            SearchStopReason::AllChainsFailedInitialization
        );
        assert_eq!(
            resident_stop_reason([&failed].into_iter(), false, 0, false),
            SearchStopReason::NoFeasiblePoses
        );
    }

    #[test]
    fn homogeneous_batch_key_distinguishes_pdbqt_content_with_identical_fdmol() {
        let ligand_fdmol = fixture("pdb_complexes/3ptb/ligand.fdmol");
        let ligand_pdbqt = fixture("pdb_complexes/3ptb/ligand.pdbqt");

        // Strip optional `input_sha256` so the `.fdmol` manifest bytes are identical
        // across both directories and only the referenced PDBQT file differs.
        let fdmol_stripped = fs::read_to_string(&ligand_fdmol)
            .unwrap()
            .lines()
            .filter(|line| !line.starts_with("input_sha256 "))
            .collect::<Vec<_>>()
            .join("\n");
        let pdbqt_text = fs::read_to_string(&ligand_pdbqt).unwrap();
        let alt_pdbqt = format!("REMARK modified\n{pdbqt_text}");

        let scratch = Scratch::new("ferrumdock-hb-key");
        let base_dir = &scratch.0;
        let d1 = base_dir.join("d1");
        let d2 = base_dir.join("d2");
        fs::create_dir_all(&d1).unwrap();
        fs::create_dir_all(&d2).unwrap();

        fs::write(d1.join("ligand.fdmol"), &fdmol_stripped).unwrap();
        fs::write(d2.join("ligand.fdmol"), &fdmol_stripped).unwrap();
        fs::write(d1.join("ligand.pdbqt"), &pdbqt_text).unwrap();
        fs::write(d2.join("ligand.pdbqt"), &alt_pdbqt).unwrap();

        let make_cfg = |lig: &Path| DockArgs {
            ligand_path: lig.to_str().unwrap().to_owned(),
            ..cpu_3ptb_args(1, BudgetValue::Explicit(8))
        };

        let p1 = PreparedDock::prepare(&make_cfg(&d1.join("ligand.fdmol"))).unwrap();
        let p2 = PreparedDock::prepare(&make_cfg(&d2.join("ligand.fdmol"))).unwrap();
        assert_eq!(p1.ligand_bytes, p2.ligand_bytes);
        assert_ne!(p1.homogeneous_batch_key(), p2.homogeneous_batch_key());
    }

    #[test]
    fn max_tasks_for_device_budget_splits_and_rejects_oversized_single_task() {
        let per_pose = 1024_u64;
        let max_tasks = max_tasks_for_device_budget(10, 8, 25_000, |poses| {
            u64::try_from(poses)
                .ok()
                .and_then(|p| p.checked_mul(per_pose))
        })
        .unwrap();
        assert_eq!(max_tasks, 3);

        for count in [1usize, 5] {
            let err = max_tasks_for_device_budget(count, 8, 8 * per_pose - 1, |poses| {
                u64::try_from(poses)
                    .ok()
                    .and_then(|p| p.checked_mul(per_pose))
            })
            .unwrap_err();
            assert_eq!(err.0, 1);
            assert!(err.1.contains("launch budget"), "{}", err.1);
        }

        let unbounded = max_tasks_for_device_budget(1, 8, u64::MAX, |poses| {
            u64::try_from(poses)
                .ok()
                .and_then(|p| p.checked_mul(per_pose))
        })
        .unwrap();
        assert_eq!(unbounded, 1);
    }

    #[test]
    fn per_task_batch_failures_preserves_unequal_counts_and_timing() {
        let outcomes =
            per_task_batch_failures(1, "boom".to_owned(), vec![4, 10], 12.5, 3.25, 1.5, 0.75);
        let evals: Vec<usize> = outcomes
            .iter()
            .map(|res| res.as_ref().err().unwrap().total_evaluations)
            .collect();
        assert_eq!(evals, vec![4, 10]);
        for res in &outcomes {
            let f = res.as_ref().err().unwrap();
            assert_eq!(f.search_ms, 12.5);
            assert_eq!(f.cuda_kernel_ms, 3.25);
            assert_eq!(f.cuda_htod_ms, 1.5);
            assert_eq!(f.cuda_dtoh_ms, 0.75);
        }

        let zero_outcomes =
            zero_eval_batch_failures_with_timing(2, 1, "init".to_owned(), 5.0, 0.0, 1.25, 0.0);
        for res in &zero_outcomes {
            let f = res.as_ref().err().unwrap();
            assert_eq!(f.total_evaluations, 0);
            assert!(f.evaluations_complete);
            assert_eq!(f.resident_proposals, Some(0));
            assert_eq!(f.search_ms, 5.0);
            assert_eq!(f.cuda_htod_ms, 1.25);
        }
    }

    #[test]
    fn auto_budget_scales_monotonically_with_ligand_complexity() {
        // 3ptb (9 heavy, 1 tor) -> 1stp (16, 6) -> 10gs (33, 16) -> 1hsg (45, 14)
        let s_3ptb = resolve_auto_mc_steps(9, 1);
        let s_1stp = resolve_auto_mc_steps(16, 6);
        let s_1hsg = resolve_auto_mc_steps(45, 14);
        assert_eq!(s_3ptb, 45);
        assert_eq!(s_1stp, 112);
        assert_eq!(s_1hsg, 237);
        assert!(s_3ptb < s_1stp && s_1stp < s_1hsg);

        assert_eq!(resolve_auto_local_evals(1), 128);
        assert_eq!(resolve_auto_local_evals(6), 192);
        assert_eq!(resolve_auto_local_evals(14), 320);
        assert_eq!(resolve_auto_local_evals(30), 384);
        assert_eq!(resolve_auto_mc_steps(100, 100), 512);
    }

    #[test]
    fn dock_parses_auto_and_explicit_budgets_and_cpu_threads() {
        let def = parse_dock_args(&base_args(&[])).unwrap();
        assert_eq!(def.mc_steps, BudgetValue::Auto);
        assert_eq!(def.local_evals, BudgetValue::Auto);
        assert!(def.cpu_budget.threads >= 1);
        assert_ne!(def.cpu_budget.source, CpuThreadSource::Explicit);

        let exp = parse_dock_args(&base_args(&[
            "--mc-steps",
            "16",
            "--local-evals",
            "auto",
            "--cpu-threads",
            "4",
        ]))
        .unwrap();
        assert_eq!(exp.mc_steps, BudgetValue::Explicit(16));
        assert_eq!(exp.local_evals, BudgetValue::Auto);
        assert_eq!(exp.cpu_budget.threads, 4);
        assert_eq!(exp.cpu_budget.source, CpuThreadSource::Explicit);

        let zero = parse_dock_args(&base_args(&["--cpu-threads", "0"]))
            .err()
            .unwrap();
        assert_eq!(zero.0, 2);
        let too_many = parse_dock_args(&base_args(&["--cpu-threads", "100000"]))
            .err()
            .unwrap();
        assert_eq!(too_many.0, 2);
        let bad_mc = parse_dock_args(&base_args(&["--mc-steps", "abc"]))
            .err()
            .unwrap();
        assert_eq!(bad_mc.0, 2);
    }

    #[test]
    fn resident_mc_auto_budget_is_wide_and_torsion_adaptive() {
        assert_eq!(resolve_resident_mc_auto_steps(0), 30);
        assert_eq!(resolve_resident_mc_auto_steps(12), 30);
        assert_eq!(resolve_resident_mc_auto_steps(13), 60);
        assert_eq!(resolve_resident_mc_auto_local_evals(), 128);

        for flags in [
            &["--backend", "cuda", "--resident-mc"][..],
            &["--backend", "cuda", "--init-sampler", "halton"][..],
        ] {
            let cfg = parse_dock_args(&base_args(flags)).unwrap();
            assert!(cfg.resident_mc, "{flags:?}");
            assert_eq!(cfg.exhaustiveness, DEFAULT_RESIDENT_MC_EXHAUSTIVENESS);
            assert_eq!(cfg.exhaustiveness, 256);
            assert_eq!(cfg.mc_steps, BudgetValue::Auto);
            assert_eq!(cfg.local_evals, BudgetValue::Auto);
            assert_eq!(cfg.optimizer, OptimizerVariant::Opt00Bfgs);
            assert_eq!(cfg.resolve_mc_steps(9, 1), 30);
            assert_eq!(cfg.resolve_mc_steps(45, 12), 30);
            assert_eq!(cfg.resolve_mc_steps(45, 13), 60);
            assert_eq!(cfg.resolve_local_evals(1), 128);
            assert_eq!(cfg.resolve_local_evals(20), 128);
            assert_eq!(cfg.budget_policy(), "cuda-resident-wide-v1");
        }

        let explicit = parse_dock_args(&base_args(&[
            "--backend",
            "cuda",
            "--resident-mc",
            "--exhaustiveness",
            "16",
            "--mc-steps",
            "15",
            "--local-evals",
            "64",
        ]))
        .unwrap();
        assert_eq!(explicit.exhaustiveness, 16);
        assert_eq!(explicit.resolve_mc_steps(45, 14), 15);
        assert_eq!(explicit.resolve_local_evals(14), 64);
        assert_eq!(explicit.budget_policy(), "explicit");

        // Any omitted component keeps the resident-wide label.
        let chains_only = parse_dock_args(&base_args(&[
            "--backend",
            "cuda",
            "--resident-mc",
            "--mc-steps",
            "15",
            "--local-evals",
            "64",
        ]))
        .unwrap();
        assert_eq!(chains_only.exhaustiveness, 256);
        assert_eq!(chains_only.budget_policy(), "cuda-resident-wide-v1");
        let steps_auto = parse_dock_args(&base_args(&[
            "--backend",
            "cuda",
            "--resident-mc",
            "--exhaustiveness",
            "16",
            "--local-evals",
            "64",
        ]))
        .unwrap();
        assert_eq!(steps_auto.exhaustiveness, 16);
        assert_eq!(steps_auto.resolve_mc_steps(45, 14), 60);
        assert_eq!(steps_auto.resolve_local_evals(14), 64);
        assert_eq!(steps_auto.budget_policy(), "cuda-resident-wide-v1");
    }

    #[test]
    fn non_resident_auto_budget_keeps_dof_scaled_policy() {
        let csa = [
            "--backend",
            "cuda",
            "--search-strategy",
            "csa",
            "--resident-csa",
            "--init-sampler",
            "halton",
        ];
        let lga = [
            "--backend",
            "cuda",
            "--search-strategy",
            "lga",
            "--resident-lga",
            "--init-sampler",
            "halton",
        ];
        for flags in [
            &["--backend", "cpu"][..],
            &["--backend", "cuda"][..],
            &csa[..],
            &lga[..],
        ] {
            let cfg = parse_dock_args(&base_args(flags)).unwrap();
            assert!(!cfg.resident_mc, "{flags:?}");
            assert_eq!(cfg.opt_ins.auto_budget, AutoBudgetPolicy::DofScaledV1);
            assert_eq!(cfg.exhaustiveness, DEFAULT_EXHAUSTIVENESS);
            assert_eq!(cfg.resolve_mc_steps(45, 14), resolve_auto_mc_steps(45, 14));
            assert_eq!(cfg.resolve_local_evals(14), resolve_auto_local_evals(14));
            assert_eq!(cfg.budget_policy(), "dof-scaled-v1");
        }
        let mixed =
            parse_dock_args(&base_args(&["--backend", "cuda", "--mc-steps", "15"])).unwrap();
        assert_eq!(mixed.budget_policy(), "mixed");
    }

    #[test]
    fn dock_parses_and_validates_cuda_mapping_and_auto_selector() {
        let def_cpu = parse_dock_args(&base_args(&[])).unwrap();
        assert_eq!(def_cpu.cuda_mapping, CudaMappingKind::Auto);

        let warp =
            parse_dock_args(&base_args(&["--backend", "cuda", "--cuda-mapping", "warp"])).unwrap();
        assert_eq!(warp.cuda_mapping, CudaMappingKind::Warp);

        let block = parse_dock_args(&base_args(&[
            "--backend",
            "cuda",
            "--cuda-mapping",
            "block",
        ]))
        .unwrap();
        assert_eq!(block.cuda_mapping, CudaMappingKind::Block);
        for mapping in ["auto", "thread", "warp", "block"] {
            let err = parse_dock_args(&base_args(&["--cuda-mapping", mapping]))
                .err()
                .unwrap();
            assert_eq!(
                err,
                usage_err("--cuda-mapping applies only to --backend cuda")
            );
        }

        for bad in [
            vec![
                "--backend",
                "cuda",
                "--optimizer",
                "opt02",
                "--cuda-mapping",
                "warp",
            ],
            vec![
                "--backend",
                "cuda",
                "--resident-mc",
                "--cuda-mapping",
                "thread",
            ],
            vec![
                "--backend",
                "cuda",
                "--resident-mc",
                "--cuda-mapping",
                "block",
            ],
            vec![
                "--backend",
                "cuda",
                "--optimizer",
                "opt03",
                "--cuda-mapping",
                "block",
            ],
        ] {
            let err = parse_dock_args(&base_args(&bad)).err().unwrap();
            assert_eq!(err.0, 2, "{bad:?}");
        }

        // Explicit thread and opt02 auto both resolve to ThreadPerPose.
        assert_eq!(
            resolve_cuda_local_opt_mapping(
                CudaMappingKind::Thread,
                OptimizerVariant::Opt00Bfgs,
                40,
                14,
                80,
                8,
                DeviceLaunchProfile::default(),
            )
            .unwrap(),
            GridKernelMapping::ThreadPerPose
        );
        assert_eq!(
            resolve_cuda_local_opt_mapping(
                CudaMappingKind::Auto,
                OptimizerVariant::Opt02CautiousLbfgs,
                40,
                14,
                80,
                8,
                DeviceLaunchProfile::default(),
            )
            .unwrap(),
            GridKernelMapping::ThreadPerPose
        );
        assert_eq!(
            resolve_cuda_local_opt_mapping(
                CudaMappingKind::Warp,
                OptimizerVariant::Opt01Lbfgs,
                12,
                1,
                4,
                1024,
                DeviceLaunchProfile::default(),
            )
            .unwrap(),
            GridKernelMapping::WarpPerPose
        );
        // Auto chooses warp for low occupancy or flexible ligands and thread
        // for large batches of small ligands.
        assert_eq!(
            resolve_cuda_local_opt_mapping(
                CudaMappingKind::Auto,
                OptimizerVariant::Opt00Bfgs,
                12,
                1,
                4,
                8,
                DeviceLaunchProfile {
                    sm_count: 128,
                    ..DeviceLaunchProfile::default()
                },
            )
            .unwrap(),
            GridKernelMapping::WarpPerPose
        );
        assert_eq!(
            resolve_cuda_local_opt_mapping(
                CudaMappingKind::Auto,
                OptimizerVariant::Opt00Bfgs,
                14,
                2,
                6,
                65_536,
                DeviceLaunchProfile::default(),
            )
            .unwrap(),
            GridKernelMapping::ThreadPerPose
        );
        assert_eq!(
            resolve_cuda_local_opt_mapping(
                CudaMappingKind::Auto,
                OptimizerVariant::Opt01Lbfgs,
                45,
                14,
                100,
                512,
                DeviceLaunchProfile::default(),
            )
            .unwrap(),
            GridKernelMapping::WarpPerPose
        );

        // Fallback manifest labels use resolved kernel-mapping vocabulary whenever
        // deterministic from CLI flags alone.
        let mut cfg = warp;
        assert_eq!(fallback_cuda_mapping_label(&cfg), "warp-per-pose");
        cfg.cuda_mapping = CudaMappingKind::Thread;
        assert_eq!(fallback_cuda_mapping_label(&cfg), "thread-per-pose");
        cfg.cuda_mapping = CudaMappingKind::Auto;
        assert_eq!(fallback_cuda_mapping_label(&cfg), "auto");
        cfg.optimizer = OptimizerVariant::Opt02CautiousLbfgs;
        assert_eq!(fallback_cuda_mapping_label(&cfg), "thread-per-pose");
        cfg.optimizer = OptimizerVariant::Opt00Bfgs;
        cfg.resident_mc = true;
        assert_eq!(fallback_cuda_mapping_label(&cfg), "warp-per-chain");
    }

    #[test]
    fn automatic_cuda_mapping_requires_a_feasible_supported_shape() {
        let device = DeviceLaunchProfile::default();
        // Synthetic torsion-heavy workload allows block scratch to fit while
        // the four independent warp scratch regions exceed the same limit.
        let spec =
            CoopWorkloadSpec::new(18, 58, 100, 512, CudaLocalOptimizerVariant::Opt00Bfgs).unwrap();
        let resolve = |requested, launch_profile| {
            resolve_cuda_local_opt_mapping(
                requested,
                OptimizerVariant::Opt00Bfgs,
                18,
                58,
                100,
                512,
                launch_profile,
            )
        };
        let baseline = select_execution_mapping(spec, device).unwrap();
        assert_eq!(baseline.selected, ExecutionMapping::BlockPerPose);
        assert!(baseline.candidates[1].estimated_active_warps_per_sm > 0);
        assert_eq!(
            resolve(CudaMappingKind::Auto, device).unwrap(),
            GridKernelMapping::WarpPerPose
        );

        let no_warp = DeviceLaunchProfile {
            shared_mem_per_block_bytes: baseline.selected_metrics.dynamic_shared_bytes,
            ..device
        };
        let plan = select_execution_mapping(spec, no_warp).unwrap();
        let [thread, warp, _] = plan.candidates;
        assert_eq!(plan.selected, ExecutionMapping::BlockPerPose);
        assert!(thread.estimated_active_warps_per_sm > 0);
        assert_eq!(warp.estimated_active_warps_per_sm, 0);
        assert_eq!(
            resolve(CudaMappingKind::Auto, no_warp).unwrap(),
            GridKernelMapping::ThreadPerPose
        );

        let block_only = DeviceLaunchProfile {
            registers_per_block: 24_576,
            ..no_warp
        };
        let plan = select_execution_mapping(spec, block_only).unwrap();
        assert_eq!(plan.selected, ExecutionMapping::BlockPerPose);
        assert_eq!(plan.candidates[0].estimated_active_warps_per_sm, 0);
        assert_eq!(plan.candidates[1].estimated_active_warps_per_sm, 0);
        assert!(matches!(
            resolve(CudaMappingKind::Auto, block_only),
            Err(CudaError::LaunchLimit(_))
        ));
        assert_eq!(
            resolve(CudaMappingKind::Block, block_only).unwrap(),
            GridKernelMapping::BlockPerPose
        );

        let no_fit = DeviceLaunchProfile {
            max_grid_x: 1,
            ..device
        };
        let Err(CudaError::LaunchLimit(no_fit_reason)) = select_execution_mapping(spec, no_fit)
        else {
            panic!("the mock must exclude every planner candidate");
        };
        assert!(matches!(
            resolve(CudaMappingKind::Auto, no_fit),
            Err(CudaError::LaunchLimit(reason)) if reason == no_fit_reason
        ));

        let warp_only = DeviceLaunchProfile {
            registers_per_block: 2048,
            ..device
        };
        let spec =
            CoopWorkloadSpec::new(14, 2, 6, 8, CudaLocalOptimizerVariant::Opt02CautiousLbfgs)
                .unwrap();
        let plan = select_execution_mapping(spec, warp_only).unwrap();
        assert_eq!(plan.selected, ExecutionMapping::WarpPerPose);
        assert_eq!(plan.candidates[0].estimated_active_warps_per_sm, 0);
        assert!(matches!(
            resolve_cuda_local_opt_mapping(
                CudaMappingKind::Auto,
                OptimizerVariant::Opt02CautiousLbfgs,
                14,
                2,
                6,
                8,
                warp_only,
            ),
            Err(CudaError::LaunchLimit(_))
        ));
    }

    #[test]
    fn automatic_cuda_mapping_propagates_invalid_workloads() {
        let resolve = |torsions| {
            resolve_cuda_local_opt_mapping(
                CudaMappingKind::Auto,
                OptimizerVariant::Opt00Bfgs,
                18,
                torsions,
                100,
                8,
                DeviceLaunchProfile::default(),
            )
        };
        assert!(matches!(
            resolve(u32::MAX as usize),
            Err(CudaError::InvalidInput("opt_dim overflow"))
        ));
        #[cfg(target_pointer_width = "64")]
        assert!(matches!(
            resolve(u32::MAX as usize + 1),
            Err(CudaError::InvalidInput(
                "local optimizer torsion count exceeds u32"
            ))
        ));
    }

    #[test]
    fn search_strategy_and_rmsd_metric_cli_and_config_bounds() {
        let def = parse_dock_args(&base_args(&[])).unwrap();
        assert_eq!(def.search_strategy, SearchStrategyKind::Mc);
        assert_eq!(def.rmsd_metric, RmsdMetricKind::Direct);

        for (raw, kind, id_str) in [
            ("mc", SearchStrategyKind::Mc, "mc-chains@1"),
            ("lga", SearchStrategyKind::Lga, "lga@1"),
            ("csa", SearchStrategyKind::Csa, "csa@1"),
        ] {
            let parsed = parse_dock_args(&base_args(&["--search-strategy", raw])).unwrap();
            assert_eq!(parsed.search_strategy, kind);
            assert_eq!(parsed.search_strategy.strategy_id_str(), id_str);
        }

        for (raw, kind) in [
            ("direct", RmsdMetricKind::Direct),
            ("symmetry", RmsdMetricKind::Symmetry),
        ] {
            let parsed = parse_dock_args(&base_args(&["--rmsd-metric", raw])).unwrap();
            assert_eq!(parsed.rmsd_metric, kind);
        }

        let bad_strat = parse_dock_args(&base_args(&["--search-strategy", "pso"]))
            .err()
            .unwrap();
        assert_eq!(bad_strat.0, 2);
        let bad_rmsd = parse_dock_args(&base_args(&["--rmsd-metric", "kabsch"]))
            .err()
            .unwrap();
        assert_eq!(bad_rmsd.0, 2);

        for non_mc in ["lga", "csa"] {
            let err = parse_dock_args(&base_args(&[
                "--backend",
                "cuda",
                "--resident-mc",
                "--search-strategy",
                non_mc,
            ]))
            .err()
            .unwrap();
            assert_eq!(err.0, 2);
            assert!(err
                .1
                .contains("--resident-mc supports only --search-strategy mc"));
        }

        // Strategy configs must validate across small, odd, and standard budgets.
        for (exh, steps) in [(1, 1), (3, 7), (8, 45), (16, 237)] {
            for strat in [
                SearchStrategyKind::Mc,
                SearchStrategyKind::Lga,
                SearchStrategyKind::Csa,
            ] {
                let scfg = strategy_config_for(strat, exh, steps);
                scfg.validate().unwrap();
                let ws_poses = strategy_workspace_poses(strat, exh, steps);
                assert!(ws_poses >= 1);
                match scfg {
                    StrategyConfig::McChains => assert_eq!(ws_poses, exh),
                    StrategyConfig::Lga(l) => {
                        assert_eq!(l.population_size, (exh * 2).max(4));
                        assert_eq!(l.generations, steps.max(1));
                        assert_eq!(ws_poses, l.population_size);
                    }
                    StrategyConfig::Csa(c) => {
                        assert_eq!(c.bank_size, (exh * 2).max(4));
                        assert_eq!(c.seeds_per_round, (exh / 2).max(1).min(c.bank_size));
                        assert_eq!(c.rounds, (steps / 2).max(1));
                        assert_eq!(c.children_per_seed, 4);
                        assert!(ws_poses >= c.bank_size);
                        assert!(ws_poses >= c.seeds_per_round * c.children_per_seed);
                    }
                }
            }
        }
    }

    #[test]
    fn symmetry_rmsd_metric_enumerates_3ptb_automorphisms_and_post_minimize_reclusters() {
        let cfg = DockArgs {
            rmsd_metric: RmsdMetricKind::Symmetry,
            ..cpu_3ptb_args(4, BudgetValue::Explicit(64))
        };
        let prepared = PreparedDock::prepare(&cfg).unwrap();
        match &prepared.search_cfg.rmsd_metric {
            RmsdMetric::SymmetryAware(group) => {
                // Benzamidine (3ptb) has phenyl C2 symmetry and amidine NH2 equivalence (>1 automorphisms).
                assert!(group.permutations.len() > 1, "expected >1 automorphisms");
                assert!(group.exact);
            }
            RmsdMetric::DirectAtomOrder => panic!("expected SymmetryAware metric"),
        }

        // Two poses starting from the same basin (perturbed slightly) converge under
        // RefineDirectMode::Minimize into the same direct minimum (< 2.0 A) and collapse to 1 mode.
        let direct_eval = CpuDirectEvaluator::new(&prepared.system, &prepared.heavy_indices);
        let p0 = Pose {
            translation: prepared.system.kinematics.pivot_ref(),
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.0],
        };
        let p1 = Pose {
            translation: prepared.system.kinematics.pivot_ref() + Vec3::new(0.4, -0.3, 0.2),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.1, -0.05, 0.08)).unwrap(),
            torsions: vec![0.25],
        };
        let mut cands = Vec::new();
        for (idx, p) in [p0, p1].iter().enumerate() {
            let ev = direct_eval.evaluate_pose(p).unwrap();
            let hc = extract_checked_heavy_coords(
                &ev.atom_coords,
                &prepared.heavy_indices,
                prepared.ligand.atoms.len(),
            )
            .unwrap();
            let viol = prepared.search_cfg.search_box.max_violation(&hc);
            cands.push(CandidatePose {
                candidate_id: (idx + 1) as u64,
                chain_id: idx,
                proposal_index: 0,
                pose: p.clone(),
                energy: ev.energy,
                heavy_coords: hc,
                atom_coords: ev.atom_coords,
                local_termination: LocalTermination::GradientConverged,
                local_truncated: false,
                local_evaluations: 1,
                local_iterations: 0,
                max_box_violation_angstrom: viol,
                feasible: true,
            });
        }
        let torsion_acc = TorsionAccounting {
            vina_effective_torsions: prepared.ligand.vina_effective_torsions,
            active_torsion_count: prepared.ligand.active_torsion_count,
            reported_torsdof: prepared.ligand.reported_torsdof,
        };
        let rotor_weight = profile_for(ScoringProfileId::Vina).rotor_weight();
        let outcome = prepared
            .refine_candidates_direct(
                &cands,
                RefineDirectMode::Minimize,
                torsion_acc,
                rotor_weight,
                &mut RefinementSpend::default(),
            )
            .unwrap();
        assert_eq!(
            outcome.pose_records.len(),
            1,
            "converged poses within rmsd_cutoff must collapse cleanly"
        );
        assert_eq!(outcome.pose_refinements.len(), 1);
    }

    #[test]
    fn strict_canonical_rescore_excludes_rejected_poses_and_never_fabricates() {
        let cfg_for = |canonical: bool| DockArgs {
            opt_ins: SearchOptIns {
                canonical_results: canonical,
                ..SearchOptIns::default()
            },
            ..cpu_3ptb_args(4, BudgetValue::Explicit(64))
        };
        let strict = PreparedDock::prepare(&cfg_for(true)).unwrap();
        let legacy = PreparedDock::prepare(&cfg_for(false)).unwrap();
        let direct_eval = CpuDirectEvaluator::new(&strict.system, &strict.heavy_indices);
        let pivot = strict.system.kinematics.pivot_ref();
        let candidate = |id: u64, shift: f64| {
            let pose = Pose {
                translation: pivot + Vec3::new(shift, 0.0, 0.0),
                orientation: UnitQuaternion::IDENTITY,
                torsions: vec![0.0],
            };
            let ev = direct_eval.evaluate_pose(&pose).unwrap();
            let hc = extract_checked_heavy_coords(
                &ev.atom_coords,
                &strict.heavy_indices,
                strict.ligand.atoms.len(),
            )
            .unwrap();
            let viol = strict.search_cfg.search_box.max_violation(&hc);
            CandidatePose {
                candidate_id: id,
                chain_id: id as usize,
                proposal_index: 0,
                pose,
                energy: ev.energy,
                heavy_coords: hc,
                atom_coords: ev.atom_coords,
                local_termination: LocalTermination::GradientConverged,
                local_truncated: false,
                local_evaluations: 1,
                local_iterations: 0,
                max_box_violation_angstrom: viol,
                feasible: viol <= strict.search_cfg.search_box.feasibility_tolerance_angstrom,
            }
        };
        let (inside, outside) = (candidate(1, 0.0), candidate(2, 200.0));
        assert!(inside.feasible && !outside.feasible);
        let torsion_acc = TorsionAccounting {
            vina_effective_torsions: strict.ligand.vina_effective_torsions,
            active_torsion_count: strict.ligand.active_torsion_count,
            reported_torsdof: strict.ligand.reported_torsdof,
        };
        let rotor_weight = profile_for(ScoringProfileId::Vina).rotor_weight();
        let run = |prepared: &PreparedDock, cands: &[CandidatePose]| {
            let mut spend = RefinementSpend::default();
            let outcome = prepared
                .refine_candidates_direct(
                    cands,
                    RefineDirectMode::Rescore,
                    torsion_acc,
                    rotor_weight,
                    &mut spend,
                )
                .unwrap();
            (outcome, spend.direct_evaluations)
        };

        // Mixed: the rejected pose is excluded; evaluations are still counted.
        let (mixed, evals) = run(&strict, &[outside.clone(), inside.clone()]);
        assert_eq!(mixed.pose_records.len(), 1);
        assert_eq!(mixed.pose_records[0].candidate_id, 1);
        assert!(mixed.pose_records[0].feasible);
        assert_eq!(mixed.pose_refinements.len(), 1);
        assert!(evals >= 2);
        // All rejected: empty outcome, no fallback pose.
        let (none, evals) = run(&strict, std::slice::from_ref(&outside));
        assert!(none.pose_records.is_empty() && none.pose_refinements.is_empty());
        assert!(evals >= 1);
        // Legacy replay keeps the rejected pose after the feasible one.
        let (kept, _) = run(&legacy, &[outside.clone(), inside]);
        let order: Vec<_> = kept.pose_records.iter().map(|p| p.candidate_id).collect();
        assert_eq!(order, [1, 2]);
        let (fallback, _) = run(&legacy, &[outside]);
        assert_eq!(fallback.pose_records.len(), 1);
        assert!(!fallback.pose_records[0].feasible);
    }

    #[test]
    fn strict_canonical_no_valid_pose_keeps_search_effort_and_direct_work() {
        use arrow_array::{Array, StringArray, UInt64Array};
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let scratch = Scratch::new("fd-cli-strict-nvp");
        let root = &scratch.0;
        let (out_dir, dataset) = (root.join("native"), root.join("dataset"));
        fs::create_dir_all(&out_dir).unwrap();
        let fixture_path = |name: &str| fixture(&format!("pdb_complexes/3ptb/{name}"));
        let cfg = parse_dock_args(&[
            "--receptor".into(),
            fixture_path("receptor.fdmol")
                .to_string_lossy()
                .into_owned(),
            "--ligand".into(),
            fixture_path("ligand.fdmol").to_string_lossy().into_owned(),
            "--out-dir".into(),
            out_dir.to_string_lossy().into_owned(),
            "--box-json".into(),
            fixture_path("box.json").to_string_lossy().into_owned(),
            "--parquet-dir".into(),
            dataset.to_string_lossy().into_owned(),
            "--result-schema".into(),
            "v1".into(),
            "--refine-direct".into(),
            "rescore".into(),
            "--exhaustiveness".into(),
            "1".into(),
            "--mc-steps".into(),
            "1".into(),
            "--local-evals".into(),
            "8".into(),
            "--cpu-threads".into(),
            "1".into(),
            "--overwrite".into(),
        ])
        .unwrap();
        let prepared = PreparedDock::prepare(&cfg).unwrap();
        let direct_eval = CpuDirectEvaluator::new(&prepared.system, &prepared.heavy_indices);
        // A search-feasible archive pose whose final direct state leaves the box.
        let pose = Pose {
            translation: prepared.system.kinematics.pivot_ref() + Vec3::new(200.0, 0.0, 0.0),
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.0],
        };
        let ev = direct_eval.evaluate_pose(&pose).unwrap();
        let heavy_coords = extract_checked_heavy_coords(
            &ev.atom_coords,
            &prepared.heavy_indices,
            prepared.ligand.atoms.len(),
        )
        .unwrap();
        let candidate = CandidatePose {
            candidate_id: 1,
            chain_id: 0,
            proposal_index: 0,
            pose,
            energy: ev.energy,
            heavy_coords,
            atom_coords: ev.atom_coords,
            local_termination: LocalTermination::GradientConverged,
            local_truncated: false,
            local_evaluations: 1,
            local_iterations: 0,
            max_box_violation_angstrom: 0.0,
            feasible: true,
        };
        let run = SearchRun {
            cooperative: None,
            search: McSearchResult {
                best_search_pose: Some(candidate.clone()),
                candidates: vec![candidate],
                stop_reason: SearchStopReason::Completed,
                accounting: SearchAccounting {
                    chains_requested: 1,
                    chains_initialized: 1,
                    init_attempts: 1,
                    proposals_attempted: 2,
                    proposals_infeasible: 1,
                    total_joint_evaluations: 9,
                    ..SearchAccounting::default()
                },
            },
            failed_energy_only_evaluations: 0,
            search_ms: 1.0,
            cuda: None,
            charge: GridCharge::default(),
        };
        let mut spend = RefinementSpend::default();
        let err = prepared
            .finish_nodes_with_refinement_spend(
                [2, 2, 2],
                run,
                "not-applicable",
                TotalClock::Phases,
                RefineDirectMode::Rescore,
                None,
                EnsemblePoses::Omit,
                &mut spend,
            )
            .err()
            .expect("strict no-valid-pose must be an execution error");
        assert!(err.1.contains("no_valid_pose"), "{}", err.1);
        assert!(spend.direct_evaluations > 0);

        // Search had feasible work (1 init + 2 proposals - 1 infeasible = 2),
        // final validation selected none; direct evaluations are charged.
        let manifest = fs::read_to_string(out_dir.join("manifest.json")).unwrap();
        assert!(
            manifest.contains("\"status\": \"no_valid_pose\""),
            "{manifest}"
        );
        assert!(manifest.contains("\"feasible_candidates_observed\": 2"));
        assert!(manifest.contains("\"num_modes_written\": 0"));
        assert!(manifest.contains("\"poses\": ["), "{manifest}");
        assert!(!manifest.contains("\"rank\""));
        assert!(manifest.contains(&format!(
            "\"direct_refine_evaluations\": {}",
            spend.direct_evaluations
        )));
        assert!(!out_dir.join("poses.pdbqt").exists());

        let file = fs::File::open(dataset.join("chunks/000000/tasks.parquet")).unwrap();
        let batches: Vec<_> = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap()
            .map(Result::unwrap)
            .collect();
        let column = |name: &str| batches[0].column_by_name(name).unwrap();
        let status = column("status")
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!((status.len(), status.value(0)), (1, "no_valid_pose"));
        let retained = column("retained_count")
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(retained.value(0), 0);
        let work = column("work_evaluations")
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(work.value(0), 9 + spend.direct_evaluations as u64);
    }

    #[test]
    #[ignore = "requires live NVIDIA GPU ordinal 0"]
    fn gpu_grid_evaluator_evaluate_batch_matches_cpu_without_mutation() {
        let receptor =
            load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let box_path = fixture("pdb_complexes/3ptb/box.json");
        let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
        let session = CudaSession::new(0).unwrap();

        for (scoring, mapping) in [
            (ScoringKind::Vina, GridKernelMapping::ThreadPerPose),
            (ScoringKind::Vina, GridKernelMapping::WarpPerPose),
            (ScoringKind::Vinardo, GridKernelMapping::ThreadPerPose),
        ] {
            let profile = scoring.profile();
            let system = build_molecular_system_with_profile(
                &receptor,
                &ligand,
                search_box,
                VinaPairScorer::for_profile(profile),
                profile,
            )
            .unwrap();
            let cpu_grid = ReceptorGrid::build_with_profile_and_types(
                &system,
                &receptor.provenance.input_sha256,
                &receptor.provenance.typing_policy,
                0.5,
                profile,
                ALL_XS_TYPES_MASK,
                1,
            )
            .unwrap();
            let (header, _) = cuda_grid_header(&system, 0.5).unwrap();
            let cuda_profile = scoring.cuda();
            let sites: Vec<FdAtomSiteF32> = system
                .receptor_sites
                .iter()
                .map(|(pos, tmpl)| {
                    cuda_profile
                        .xs_site(
                            u32::from(tmpl.xs_type_id),
                            [pos.x as f32, pos.y as f32, pos.z as f32],
                        )
                        .unwrap()
                })
                .collect();
            let (gpu_grid, _) = session
                .build_grid_on_device(header, &sites, cuda_profile.default_weights(), cuda_profile)
                .unwrap();
            let desc = build_cuda_ligand_desc(&ligand, &system, scoring.profile()).unwrap();
            let ws = session
                .create_local_opt_workspace(&gpu_grid, &desc, cuda_profile.default_weights(), 4)
                .unwrap();
            let heavy_indices: Vec<usize> = ligand
                .atoms
                .iter()
                .enumerate()
                .filter(|(_, a)| a.element != Element::H)
                .map(|(i, _)| i)
                .collect();
            let cpu_eval = CpuGridEvaluator::new(&system, &cpu_grid, &heavy_indices, 1);
            let gpu_eval = GpuGridEvaluator {
                device_diversity: false,
                system: &system,
                gpu_grid: &gpu_grid,
                workspace: RefCell::new(ws),
                population_workspace: RefCell::new(None),
                mapping,
                heavy_indices: &heavy_indices,
                device_ordinal: 0,
                charge: GridCharge::default(),
                timing_acc: RefCell::new(None),
                last_error: RefCell::new(None),
                fatal_cuda_error: RefCell::new(None),
                observed_evaluations: Cell::new(0),
                failed_energy_only_evaluations: Cell::new(0),
            };
            let poses = vec![
                Pose {
                    translation: system.kinematics.pivot_ref() + Vec3::new(0.7, -0.4, 0.3),
                    orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.3, -0.2, 0.1))
                        .unwrap(),
                    torsions: vec![0.45],
                },
                Pose {
                    translation: system.kinematics.pivot_ref() + Vec3::new(-1.1, 0.8, -0.6),
                    orientation: UnitQuaternion::from_rotation_vector(Vec3::new(-0.5, 0.4, -0.2))
                        .unwrap(),
                    torsions: vec![-1.15],
                },
            ];
            let cpu_outs = cpu_eval.evaluate_batch(&poses);
            let gpu_outs = gpu_eval.evaluate_batch(&poses);
            assert_eq!(cpu_outs.len(), gpu_outs.len());
            assert_eq!(gpu_eval.observed_evaluations.get(), poses.len());
            assert!(gpu_eval.fatal_cuda_error.borrow().is_none());
            for (c, g) in cpu_outs.into_iter().zip(gpu_outs) {
                let c = c.unwrap();
                let g = g.unwrap();
                assert!(
                    (c.energy.search_objective - g.energy.search_objective).abs() < 1e-2,
                    "scoring={scoring:?} mapping={mapping:?} cpu={} gpu={}",
                    c.energy.search_objective,
                    g.energy.search_objective
                );
                let max_coord_diff = c
                    .atom_coords
                    .iter()
                    .zip(&g.atom_coords)
                    .map(|(a, b)| (*a - *b).norm())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_coord_diff < 1e-5,
                    "pose must not be mutated (max_coord_diff={max_coord_diff})"
                );
            }
            // Host-side invalid poses increment failed_energy_only_evaluations without launching CUDA.
            let invalid_only = vec![Pose {
                translation: poses[0].translation,
                orientation: poses[0].orientation,
                torsions: vec![0.0; poses[0].torsions.len() + 3],
            }];
            assert!(gpu_eval.evaluate_batch(&invalid_only)[0].is_err());
            assert_eq!(gpu_eval.failed_energy_only_evaluations.get(), 1);
            // Once fatal_cuda_error is latched, subsequent batches must fail explicitly.
            *gpu_eval.fatal_cuda_error.borrow_mut() =
                Some("injected fatal device error".to_owned());
            let aborted_evals = gpu_eval.evaluate_batch(&poses);
            assert!(aborted_evals.iter().all(Result::is_err));
            assert_eq!(
                gpu_eval.failed_energy_only_evaluations.get(),
                1 + poses.len()
            );
            assert!(gpu_eval
                .optimize_batch(&poses, &LocalOptConfig::default(), &[4, 4])
                .is_err());
        }
    }

    fn make_synthetic_molecule_from_template(
        template: &PreparedMolecule,
        atom_specs: &[(Element, Vec3)],
        bonds: &[(usize, usize, fd_chem::BondOrder)],
    ) -> PreparedMolecule {
        let base_atom = template.atoms[0].clone();
        let atoms = atom_specs
            .iter()
            .enumerate()
            .map(|(idx, &(element, pos))| {
                let mut atom = base_atom.clone();
                atom.raw.serial = (idx + 1) as u32;
                atom.raw.position_angstrom = pos;
                atom.element = element;
                atom.formal_charge = None;
                atom.isotope = None;
                atom.xs_type = Some(fd_chem::XsAtomType::CH);
                atom.rigid_fragment = 0;
                atom
            })
            .collect();
        let mol_bonds = bonds
            .iter()
            .map(|&(a, b, order)| fd_chem::Bond {
                atom_a: a,
                atom_b: b,
                order,
                aromatic: false,
                rotatable: false,
            })
            .collect();
        let mut mol = template.clone();
        mol.atoms = atoms;
        mol.bonds = mol_bonds;
        mol.active_torsion_count = 0;
        mol.reported_torsdof = Some(0);
        mol.vina_effective_torsions = 0.0;
        mol
    }

    #[test]
    fn symmetry_rmsd_preserves_chiral_and_ez_stereo_and_discloses_cap() {
        for (rel, expected_auts) in [("3ptb", 2), ("1stp", 1), ("10gs", 4), ("1hsg", 12)] {
            let ligand =
                load_prepared_molecule(&fixture(&format!("pdb_complexes/{rel}/ligand.fdmol")))
                    .unwrap();
            let heavy_indices: Vec<usize> = ligand
                .atoms
                .iter()
                .enumerate()
                .filter(|(_, a)| a.element != Element::H)
                .map(|(i, _)| i)
                .collect();
            let info =
                build_rmsd_metric(&ligand, &heavy_indices, RmsdMetricKind::Symmetry).unwrap();
            assert_eq!(info.metric_name, "automorphism-exact-rmsd", "{rel}");
            assert!(info.exact, "{rel}");
            assert_eq!(info.automorphism_count, expected_auts, "{rel}");
            assert!(info.symmetry_fallback.is_none(), "{rel}");
        }

        let template = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();

        // Synthetic chiral + E-double-bond sanity:
        // (1) Two constitutionally identical chiral centers in (R,S) meso configuration:
        //     F-CH(Cl)-CH(Cl)-F where center 0 has parity +1 and center 3 has parity -1.
        //     Swapping halves maps R->S, so stereo constraints must reject the improper swap
        //     and leave only the identity automorphism (count == 1).
        let meso_atoms = [
            (Element::C, Vec3::new(-0.75, 0.0, 0.0)),  // 0: C1
            (Element::F, Vec3::new(-1.3, 1.0, 0.8)),   // 1: F1
            (Element::Cl, Vec3::new(-1.3, -1.0, 0.8)), // 2: Cl1
            (Element::C, Vec3::new(0.75, 0.0, 0.0)),   // 3: C2
            (Element::F, Vec3::new(1.3, 1.0, 0.8)), // 4: F2 (mirror across x=0 -> opposite parity)
            (Element::Cl, Vec3::new(1.3, -1.0, 0.8)), // 5: Cl2
        ];
        let meso_bonds = [
            (0, 1, fd_chem::BondOrder::Single),
            (0, 2, fd_chem::BondOrder::Single),
            (0, 3, fd_chem::BondOrder::Single),
            (3, 4, fd_chem::BondOrder::Single),
            (3, 5, fd_chem::BondOrder::Single),
        ];
        let meso_mol = make_synthetic_molecule_from_template(&template, &meso_atoms, &meso_bonds);
        let meso_heavy: Vec<usize> = (0..meso_atoms.len()).collect();
        let meso_info =
            build_rmsd_metric(&meso_mol, &meso_heavy, RmsdMetricKind::Symmetry).unwrap();
        assert_eq!(meso_info.automorphism_count, 1);
        assert!(meso_info.exact);

        // (2) E-double-bond derivative (Cl-C=C-Cl) derives a double-bond constraint.
        let ez_atoms = [
            (Element::C, Vec3::new(-0.67, 0.0, 0.0)),
            (Element::C, Vec3::new(0.67, 0.0, 0.0)),
            (Element::Cl, Vec3::new(-1.2, 1.1, 0.0)),
            (Element::Cl, Vec3::new(1.2, -1.1, 0.0)),
        ];
        let ez_bonds = [
            (0, 1, fd_chem::BondOrder::Double),
            (0, 2, fd_chem::BondOrder::Single),
            (1, 3, fd_chem::BondOrder::Single),
        ];
        let ez_mol = make_synthetic_molecule_from_template(&template, &ez_atoms, &ez_bonds);
        let ez_labels = vec![
            GraphNodeLabel {
                element_key: 6 << 16,
                formal_charge: None,
                isotope: None,
                aromatic: false,
                xs_type_id: None,
            },
            GraphNodeLabel {
                element_key: 6 << 16,
                formal_charge: None,
                isotope: None,
                aromatic: false,
                xs_type_id: None,
            },
            GraphNodeLabel {
                element_key: 17 << 16,
                formal_charge: None,
                isotope: None,
                aromatic: false,
                xs_type_id: None,
            },
            GraphNodeLabel {
                element_key: 17 << 16,
                formal_charge: None,
                isotope: None,
                aromatic: false,
                xs_type_id: None,
            },
        ];
        let ez_graph_bonds = vec![(0, 1, 2 << 1), (0, 2, 1 << 1), (1, 3, 1 << 1)];
        let ez_adj = vec![
            vec![
                (1, fd_chem::BondOrder::Double, false),
                (2, fd_chem::BondOrder::Single, false),
            ],
            vec![
                (0, fd_chem::BondOrder::Double, false),
                (3, fd_chem::BondOrder::Single, false),
            ],
            vec![(0, fd_chem::BondOrder::Single, false)],
            vec![(1, fd_chem::BondOrder::Single, false)],
        ];
        let (ez_stereo, ez_bounded) = derive_stereo_constraints(
            &ez_mol,
            &[0, 1, 2, 3],
            &ez_labels,
            &ez_graph_bonds,
            &[false; 4],
            &[0; 4],
            &ez_adj,
        );
        assert!(!ez_bounded);
        assert_eq!(ez_stereo.double_bonds.len(), 1);
        assert_eq!(ez_stereo.double_bonds[0].stereo, DoubleBondParity::E);

        // (3) Achiral tert-butyl and gem-dimethyl groups leave all symmetric permutations intact
        //     (1hsg above matches RDKit's 12 automorphisms; gem-dichloroalkene keeps 2).
        let gem_atoms = [
            (Element::C, Vec3::new(-0.67, 0.0, 0.0)),
            (Element::C, Vec3::new(0.67, 0.0, 0.0)),
            (Element::Cl, Vec3::new(-1.2, 1.1, 0.0)),
            (Element::Cl, Vec3::new(-1.2, -1.1, 0.0)),
            (Element::F, Vec3::new(1.2, 1.1, 0.0)),
        ];
        let gem_bonds = [
            (0, 1, fd_chem::BondOrder::Double),
            (0, 2, fd_chem::BondOrder::Single),
            (0, 3, fd_chem::BondOrder::Single),
            (1, 4, fd_chem::BondOrder::Single),
        ];
        let gem_mol = make_synthetic_molecule_from_template(&template, &gem_atoms, &gem_bonds);
        let gem_info =
            build_rmsd_metric(&gem_mol, &[0, 1, 2, 3, 4], RmsdMetricKind::Symmetry).unwrap();
        assert_eq!(gem_info.automorphism_count, 2);

        // (3b) Ring para-stereocenters (1,4- & 1,3-dimethylcyclohexane) vs solitary ring
        //      substitution (methylcyclohexane) match RDKit UseChirality counts exactly.
        let ring_atoms_base = [
            (Element::C, Vec3::new(1.4, 0.0, 0.25)),    // 0
            (Element::C, Vec3::new(0.7, 1.21, -0.25)),  // 1
            (Element::C, Vec3::new(-0.7, 1.21, 0.25)),  // 2
            (Element::C, Vec3::new(-1.4, 0.0, -0.25)),  // 3
            (Element::C, Vec3::new(-0.7, -1.21, 0.25)), // 4
            (Element::C, Vec3::new(0.7, -1.21, -0.25)), // 5
        ];
        let ring_bonds_base = [
            (0, 1, fd_chem::BondOrder::Single),
            (1, 2, fd_chem::BondOrder::Single),
            (2, 3, fd_chem::BondOrder::Single),
            (3, 4, fd_chem::BondOrder::Single),
            (4, 5, fd_chem::BondOrder::Single),
            (5, 0, fd_chem::BondOrder::Single),
        ];
        // Methylcyclohexane: 2 (solitary ring center C0 pruned -> mirror flip allowed)
        let mut mch_atoms = ring_atoms_base.to_vec();
        mch_atoms.push((Element::C, Vec3::new(1.4, 0.0, 1.75)));
        let mut mch_bonds = ring_bonds_base.to_vec();
        mch_bonds.push((0, 6, fd_chem::BondOrder::Single));
        let mch_mol = make_synthetic_molecule_from_template(&template, &mch_atoms, &mch_bonds);
        assert_eq!(
            build_rmsd_metric(
                &mch_mol,
                &(0..7).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        // Trans- and cis-1,4-dimethylcyclohexane: 2 each (para-stereocenters C0 & C3 reject mirror planes)
        for z3 in [-1.75_f64, 1.25_f64] {
            let mut dmch_atoms = mch_atoms.clone();
            dmch_atoms.push((Element::C, Vec3::new(-1.4, 0.0, z3)));
            let mut dmch_bonds = mch_bonds.clone();
            dmch_bonds.push((3, 7, fd_chem::BondOrder::Single));
            let dmch_mol =
                make_synthetic_molecule_from_template(&template, &dmch_atoms, &dmch_bonds);
            let dmch_info = build_rmsd_metric(
                &dmch_mol,
                &(0..8).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry,
            )
            .unwrap();
            assert_eq!(dmch_info.automorphism_count, 2, "1,4-dmch z3={z3}");
            assert!(dmch_info.exact);
        }
        // Cis-(meso)-1,3-dimethylcyclohexane -> 1; trans-1,3-dimethylcyclohexane -> 2
        for (z2, expected) in [(1.75_f64, 1usize), (-1.25_f64, 2usize)] {
            let mut dm13_atoms = mch_atoms.clone();
            dm13_atoms.push((Element::C, Vec3::new(-0.7, 1.21, z2)));
            let mut dm13_bonds = mch_bonds.clone();
            dm13_bonds.push((2, 7, fd_chem::BondOrder::Single));
            let dm13_mol =
                make_synthetic_molecule_from_template(&template, &dm13_atoms, &dm13_bonds);
            let dm13_info = build_rmsd_metric(
                &dm13_mol,
                &(0..8).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry,
            )
            .unwrap();
            assert_eq!(dm13_info.automorphism_count, expected, "1,3-dmch z2={z2}");
        }
        // (3c) Pyramidal trivalent amines invert freely: 1,4-dimethylpiperidine -> 2, 1,4-dimethylpiperazine -> 4
        let mut pip_atoms = mch_atoms.clone();
        pip_atoms.push((Element::C, Vec3::new(-1.4, 0.0, -1.75)));
        pip_atoms[0].0 = Element::N;
        let mut pip_bonds = mch_bonds.clone();
        pip_bonds.push((3, 7, fd_chem::BondOrder::Single));
        let pip_mol = make_synthetic_molecule_from_template(&template, &pip_atoms, &pip_bonds);
        assert_eq!(
            build_rmsd_metric(
                &pip_mol,
                &(0..8).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        let mut pipz_atoms = pip_atoms;
        pipz_atoms[3].0 = Element::N;
        let pipz_mol = make_synthetic_molecule_from_template(&template, &pipz_atoms, &pip_bonds);
        assert_eq!(
            build_rmsd_metric(
                &pipz_mol,
                &(0..8).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            4
        );
        // (3d) Bridged motifs: adamantane -> 24, bicyclo[2.2.2]octane -> 12, norbornane -> 2
        let bh = [
            Vec3::new(1.4, 1.4, 1.4),
            Vec3::new(1.4, -1.4, -1.4),
            Vec3::new(-1.4, 1.4, -1.4),
            Vec3::new(-1.4, -1.4, 1.4),
        ];
        let mut adam_atoms: Vec<(Element, Vec3)> = bh.iter().map(|&p| (Element::C, p)).collect();
        let mut adam_bonds = Vec::new();
        for i in 0..4 {
            for j in (i + 1)..4 {
                let m = adam_atoms.len();
                adam_atoms.push((
                    Element::C,
                    (bh[i] + bh[j]).try_normalize(1e-6).unwrap() * 1.6,
                ));
                adam_bonds.push((i, m, fd_chem::BondOrder::Single));
                adam_bonds.push((j, m, fd_chem::BondOrder::Single));
            }
        }
        let adam_mol = make_synthetic_molecule_from_template(&template, &adam_atoms, &adam_bonds);
        assert_eq!(
            build_rmsd_metric(
                &adam_mol,
                &(0..10).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            24
        );
        let mut b222_atoms = vec![
            (Element::C, Vec3::new(0.0, 0.0, 1.3)),
            (Element::C, Vec3::new(0.0, 0.0, -1.3)),
        ];
        let mut b222_bonds = Vec::new();
        for k in 0..3 {
            let ang = (k as f64) * 2.0 * std::f64::consts::PI / 3.0;
            let x = 1.2 * ang.cos();
            let y = 1.2 * ang.sin();
            let a = b222_atoms.len();
            b222_atoms.push((Element::C, Vec3::new(x, y, 0.5)));
            b222_atoms.push((Element::C, Vec3::new(x, y, -0.5)));
            b222_bonds.push((0, a, fd_chem::BondOrder::Single));
            b222_bonds.push((a, a + 1, fd_chem::BondOrder::Single));
            b222_bonds.push((a + 1, 1, fd_chem::BondOrder::Single));
        }
        let b222_mol = make_synthetic_molecule_from_template(&template, &b222_atoms, &b222_bonds);
        assert_eq!(
            build_rmsd_metric(
                &b222_mol,
                &(0..8).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            12
        );
        let norb_atoms = [
            (Element::C, Vec3::new(0.0, 1.1, 0.0)),
            (Element::C, Vec3::new(0.0, -1.1, 0.0)),
            (Element::C, Vec3::new(0.0, 0.0, 1.2)),
            (Element::C, Vec3::new(1.1, 0.7, -0.3)),
            (Element::C, Vec3::new(1.1, -0.7, -0.3)),
            (Element::C, Vec3::new(-1.1, 0.7, -0.3)),
            (Element::C, Vec3::new(-1.1, -0.7, -0.3)),
        ];
        let norb_bonds = [
            (0, 2, fd_chem::BondOrder::Single),
            (1, 2, fd_chem::BondOrder::Single),
            (0, 3, fd_chem::BondOrder::Single),
            (3, 4, fd_chem::BondOrder::Single),
            (4, 1, fd_chem::BondOrder::Single),
            (0, 5, fd_chem::BondOrder::Single),
            (5, 6, fd_chem::BondOrder::Single),
            (6, 1, fd_chem::BondOrder::Single),
        ];
        let norb_mol = make_synthetic_molecule_from_template(&template, &norb_atoms, &norb_bonds);
        assert_eq!(
            build_rmsd_metric(
                &norb_mol,
                &(0..7).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        // (3e) Protonated tertiary ammonium ([NH+], attached_h == 1) and trivalent P/S
        //      remain stereogenic, whereas neutral tertiary amines (attached_h == 0, q <= 0) invert.
        let bis_n_fixed = [
            (Element::C, Vec3::new(-3.0, 0.8, 0.5)),   // 0: Et1_b
            (Element::C, Vec3::new(-2.0, 0.5, 0.3)),   // 1: Et1_a
            (Element::N, Vec3::new(-0.75, 0.0, 0.0)),  // 2: N1
            (Element::C, Vec3::new(-1.2, -1.2, 0.9)),  // 3: Me1
            (Element::C, Vec3::new(0.0, 0.8, -0.5)),   // 4: CH2_link
            (Element::N, Vec3::new(0.75, 0.0, 0.0)),   // 5: N2
            (Element::C, Vec3::new(1.2, -1.2, 0.9)),   // 6: Me2 (mirror -> opposite parity)
            (Element::C, Vec3::new(2.0, 0.5, 0.3)),    // 7: Et2_a
            (Element::C, Vec3::new(3.0, 0.8, 0.5)),    // 8: Et2_b
            (Element::H, Vec3::new(-0.75, 0.0, -1.0)), // 9: H on N1
            (Element::H, Vec3::new(0.75, 0.0, -1.0)),  // 10: H on N2
        ];
        let bis_n_bonds = [
            (0, 1, fd_chem::BondOrder::Single),
            (1, 2, fd_chem::BondOrder::Single),
            (2, 3, fd_chem::BondOrder::Single),
            (2, 4, fd_chem::BondOrder::Single),
            (4, 5, fd_chem::BondOrder::Single),
            (5, 6, fd_chem::BondOrder::Single),
            (5, 7, fd_chem::BondOrder::Single),
            (7, 8, fd_chem::BondOrder::Single),
        ];
        let neutral_bis_n =
            make_synthetic_molecule_from_template(&template, &bis_n_fixed[..9], &bis_n_bonds);
        assert_eq!(
            build_rmsd_metric(
                &neutral_bis_n,
                &(0..9).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        let mut nh_bonds = bis_n_bonds.to_vec();
        nh_bonds.push((2, 9, fd_chem::BondOrder::Single));
        nh_bonds.push((5, 10, fd_chem::BondOrder::Single));
        // Explicit attached H alone (formal_charge == None) keeps protonated N stereogenic (-> 1).
        let nh_only_bis_n =
            make_synthetic_molecule_from_template(&template, &bis_n_fixed, &nh_bonds);
        assert_eq!(
            build_rmsd_metric(
                &nh_only_bis_n,
                &(0..9).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            1
        );
        // United-atom positive charge alone (attached_h == 0, formal_charge == Some(1)) also keeps it (-> 1).
        let mut q_only_bis_n = neutral_bis_n;
        q_only_bis_n.atoms[2].formal_charge = Some(1);
        q_only_bis_n.atoms[5].formal_charge = Some(1);
        assert_eq!(
            build_rmsd_metric(
                &q_only_bis_n,
                &(0..9).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            1
        );
        // Meso diphosphine F-P(Cl)-P(Cl)-F preserves non-inverting P chirality (-> 1).
        let mut p_atoms = meso_atoms;
        p_atoms[0].0 = Element::P;
        p_atoms[3].0 = Element::P;
        let p_mol = make_synthetic_molecule_from_template(&template, &p_atoms, &meso_bonds);
        assert_eq!(
            build_rmsd_metric(&p_mol, &meso_heavy, RmsdMetricKind::Symmetry)
                .unwrap()
                .automorphism_count,
            1
        );
        // Secondary trivalent phosphine C[P@H]CC[P@@H]C (explicit single P-H retained): meso -> 1, C2 -> 2.
        let mut sec_triv_p_meso_atoms = [
            (Element::C, Vec3::new(-2.8, 0.8, 0.6)),  // 0: Me1
            (Element::P, Vec3::new(-1.5, 0.0, 0.0)),  // 1: P1
            (Element::C, Vec3::new(-0.6, 0.4, -0.5)), // 2: CH2_a
            (Element::C, Vec3::new(0.6, 0.4, -0.5)),  // 3: CH2_b
            (Element::P, Vec3::new(1.5, 0.0, 0.0)),   // 4: P2
            (Element::C, Vec3::new(2.8, 0.8, 0.6)),   // 5: Me2 (mirror -> opposite parity)
            (Element::H, Vec3::new(-1.5, -1.0, 0.8)), // 6: P1-H
            (Element::H, Vec3::new(1.5, -1.0, 0.8)),  // 7: P2-H
        ];
        let sec_triv_p_bonds = [
            (0, 1, fd_chem::BondOrder::Single),
            (1, 2, fd_chem::BondOrder::Single),
            (2, 3, fd_chem::BondOrder::Single),
            (3, 4, fd_chem::BondOrder::Single),
            (4, 5, fd_chem::BondOrder::Single),
            (1, 6, fd_chem::BondOrder::Single),
            (4, 7, fd_chem::BondOrder::Single),
        ];
        let sec_triv_p_meso = make_synthetic_molecule_from_template(
            &template,
            &sec_triv_p_meso_atoms,
            &sec_triv_p_bonds,
        );
        assert_eq!(
            build_rmsd_metric(
                &sec_triv_p_meso,
                &(0..6).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            1
        );
        for idx in [3usize, 5, 7] {
            sec_triv_p_meso_atoms[idx].1.z = -sec_triv_p_meso_atoms[idx].1.z;
        }
        let sec_triv_p_c2 = make_synthetic_molecule_from_template(
            &template,
            &sec_triv_p_meso_atoms,
            &sec_triv_p_bonds,
        );
        assert_eq!(
            build_rmsd_metric(
                &sec_triv_p_c2,
                &(0..6).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        // (3f) Pyramidal S=O sulfoxides and tetrahedral P=O phosphine oxides vs S(=O)2 sulfones
        //      (sulfones and Kekule phosphodiesters P(=O)(O-) are excluded as achiral via duplicate
        //      or resonance-equivalent terminal oxygens):
        //      meso bis-sulfoxide C[S@](=O)CC[S@@](C)=O -> 1; C2 bis-sulfoxide -> 2; bis-sulfone -> 8.
        let s_base_atoms = [
            (Element::C, Vec3::new(-2.8, 0.8, 0.6)),  // 0: Me1
            (Element::S, Vec3::new(-1.5, 0.0, 0.0)),  // 1: S1
            (Element::O, Vec3::new(-1.5, -1.2, 0.9)), // 2: =O1
            (Element::C, Vec3::new(-0.6, 0.4, -0.5)), // 3: CH2_a
            (Element::C, Vec3::new(0.6, 0.4, -0.5)),  // 4: CH2_b
            (Element::S, Vec3::new(1.5, 0.0, 0.0)),   // 5: S2
            (Element::O, Vec3::new(1.5, -1.2, 0.9)),  // 6: =O2 (mirror -> opposite parity)
            (Element::C, Vec3::new(2.8, 0.8, 0.6)),   // 7: Me2
        ];
        let s_bonds = [
            (0, 1, fd_chem::BondOrder::Single),
            (1, 2, fd_chem::BondOrder::Double),
            (1, 3, fd_chem::BondOrder::Single),
            (3, 4, fd_chem::BondOrder::Single),
            (4, 5, fd_chem::BondOrder::Single),
            (5, 6, fd_chem::BondOrder::Double),
            (5, 7, fd_chem::BondOrder::Single),
        ];
        let meso_sulfoxide =
            make_synthetic_molecule_from_template(&template, &s_base_atoms, &s_bonds);
        assert_eq!(
            build_rmsd_metric(
                &meso_sulfoxide,
                &(0..8).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            1
        );
        let mut c2_s_atoms = s_base_atoms;
        // Rotate right half 180 deg around the Y-axis: (x, y, z) -> (-x, y, -z) (C2 chiral).
        c2_s_atoms[4] = (Element::C, Vec3::new(0.6, 0.4, 0.5));
        c2_s_atoms[6] = (Element::O, Vec3::new(1.5, -1.2, -0.9));
        c2_s_atoms[7] = (Element::C, Vec3::new(2.8, 0.8, -0.6));
        let c2_sulfoxide = make_synthetic_molecule_from_template(&template, &c2_s_atoms, &s_bonds);
        assert_eq!(
            build_rmsd_metric(
                &c2_sulfoxide,
                &(0..8).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        let mut sulfone_atoms = s_base_atoms.to_vec();
        sulfone_atoms.push((Element::O, Vec3::new(-1.5, 0.5, 1.2))); // 8: =O1b
        sulfone_atoms.push((Element::O, Vec3::new(1.5, 0.5, 1.2))); // 9: =O2b
        let mut sulfone_bonds = s_bonds.to_vec();
        sulfone_bonds.push((1, 8, fd_chem::BondOrder::Double));
        sulfone_bonds.push((5, 9, fd_chem::BondOrder::Double));
        let bis_sulfone =
            make_synthetic_molecule_from_template(&template, &sulfone_atoms, &sulfone_bonds);
        assert_eq!(
            build_rmsd_metric(
                &bis_sulfone,
                &(0..10).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            8
        );
        // Tetrahedral bis-phosphine oxide CC[P@](C)(=O)CC[P@](C)(=O)CC: meso -> 1, C2 -> 2.
        let p_ox_meso_atoms = [
            (Element::C, Vec3::new(-3.8, 1.1, 0.8)),  // 0: Et1_b
            (Element::C, Vec3::new(-2.8, 0.8, 0.6)),  // 1: Et1_a
            (Element::P, Vec3::new(-1.5, 0.0, 0.0)),  // 2: P1
            (Element::C, Vec3::new(-1.6, 0.9, -1.2)), // 3: Me1
            (Element::O, Vec3::new(-1.5, -1.2, 0.9)), // 4: =O1
            (Element::C, Vec3::new(-0.6, 0.4, -0.5)), // 5: CH2_a
            (Element::C, Vec3::new(0.6, 0.4, -0.5)),  // 6: CH2_b
            (Element::P, Vec3::new(1.5, 0.0, 0.0)),   // 7: P2
            (Element::O, Vec3::new(1.5, -1.2, 0.9)),  // 8: =O2 (mirror -> opposite parity)
            (Element::C, Vec3::new(1.6, 0.9, -1.2)),  // 9: Me2
            (Element::C, Vec3::new(2.8, 0.8, 0.6)),   // 10: Et2_a
            (Element::C, Vec3::new(3.8, 1.1, 0.8)),   // 11: Et2_b
        ];
        let p_ox_bonds = [
            (0, 1, fd_chem::BondOrder::Single),
            (1, 2, fd_chem::BondOrder::Single),
            (2, 3, fd_chem::BondOrder::Single),
            (2, 4, fd_chem::BondOrder::Double),
            (2, 5, fd_chem::BondOrder::Single),
            (5, 6, fd_chem::BondOrder::Single),
            (6, 7, fd_chem::BondOrder::Single),
            (7, 8, fd_chem::BondOrder::Double),
            (7, 9, fd_chem::BondOrder::Single),
            (7, 10, fd_chem::BondOrder::Single),
            (10, 11, fd_chem::BondOrder::Single),
        ];
        let p_ox_meso =
            make_synthetic_molecule_from_template(&template, &p_ox_meso_atoms, &p_ox_bonds);
        assert_eq!(
            build_rmsd_metric(
                &p_ox_meso,
                &(0..12).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            1
        );
        let mut p_ox_c2_atoms = p_ox_meso_atoms;
        // Rotate right half 180 deg around Y-axis: (x, y, z) -> (-x, y, -z).
        for idx in [6usize, 8, 9, 10, 11] {
            p_ox_c2_atoms[idx].1.z = -p_ox_c2_atoms[idx].1.z;
        }
        let p_ox_c2 = make_synthetic_molecule_from_template(&template, &p_ox_c2_atoms, &p_ox_bonds);
        assert_eq!(
            build_rmsd_metric(
                &p_ox_c2,
                &(0..12).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        // Secondary phosphine oxide C[P@H](=O)CC[P@@H](C)=O (explicit compressed P-H): meso -> 1, C2 -> 2.
        let mut sec_p_meso_atoms = s_base_atoms.to_vec();
        sec_p_meso_atoms[1].0 = Element::P;
        sec_p_meso_atoms[5].0 = Element::P;
        sec_p_meso_atoms.push((Element::H, Vec3::new(-1.5, 0.9, -1.2))); // 8: P1-H
        sec_p_meso_atoms.push((Element::H, Vec3::new(1.5, 0.9, -1.2))); // 9: P2-H
        let mut sec_p_bonds = s_bonds.to_vec();
        sec_p_bonds.push((1, 8, fd_chem::BondOrder::Single));
        sec_p_bonds.push((5, 9, fd_chem::BondOrder::Single));
        let sec_p_meso =
            make_synthetic_molecule_from_template(&template, &sec_p_meso_atoms, &sec_p_bonds);
        assert_eq!(
            build_rmsd_metric(
                &sec_p_meso,
                &(0..8).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            1
        );
        let mut sec_p_c2_atoms = sec_p_meso_atoms;
        for idx in [4usize, 6, 7, 9] {
            sec_p_c2_atoms[idx].1.z = -sec_p_c2_atoms[idx].1.z;
        }
        let sec_p_c2 =
            make_synthetic_molecule_from_template(&template, &sec_p_c2_atoms, &sec_p_bonds);
        assert_eq!(
            build_rmsd_metric(
                &sec_p_c2,
                &(0..8).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        // Sulfoximine C[S@](=O)(=NC)CC[S@@](C)(=O)=NC (4-coord S with 2 double bonds): meso -> 1, C2 -> 2.
        let mut sx_meso_atoms = p_ox_meso_atoms;
        sx_meso_atoms[2].0 = Element::S;
        sx_meso_atoms[7].0 = Element::S;
        sx_meso_atoms[1].0 = Element::N;
        sx_meso_atoms[10].0 = Element::N;
        // Double-bond N=S on each side (index 1->2 and 10->7), single-bond Me-N (0->1, 11->10):
        let mut sx_bonds = p_ox_bonds;
        sx_bonds[1] = (1, 2, fd_chem::BondOrder::Double);
        sx_bonds[9] = (7, 10, fd_chem::BondOrder::Double);
        let sx_meso = make_synthetic_molecule_from_template(&template, &sx_meso_atoms, &sx_bonds);
        assert_eq!(
            build_rmsd_metric(
                &sx_meso,
                &(0..12).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            1
        );
        let mut sx_c2_atoms = sx_meso_atoms;
        for idx in [6usize, 8, 9, 10, 11] {
            sx_c2_atoms[idx].1.z = -sx_c2_atoms[idx].1.z;
        }
        let sx_c2 = make_synthetic_molecule_from_template(&template, &sx_c2_atoms, &sx_bonds);
        assert_eq!(
            build_rmsd_metric(
                &sx_c2,
                &(0..12).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        // Kekule bis-phosphinate P(=O)(O-): resonance-equivalent terminal =O and -O-
        // leave P unconstrained so C2 half-swap remains permitted even with mixed 3D parity.
        let mut pdiester_atoms = p_ox_meso_atoms;
        pdiester_atoms[3].0 = Element::O;
        pdiester_atoms[9].0 = Element::O;
        for idx in [6usize, 10, 11] {
            pdiester_atoms[idx].1.z = -pdiester_atoms[idx].1.z;
        }
        let mut pdiester =
            make_synthetic_molecule_from_template(&template, &pdiester_atoms, &p_ox_bonds);
        pdiester.atoms[3].formal_charge = Some(-1);
        pdiester.atoms[9].formal_charge = Some(-1);
        assert_eq!(
            build_rmsd_metric(
                &pdiester,
                &(0..12).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        // Isotopically labelled P(=[18O])(O-) preserves true P stereochemistry -> meso (1).
        pdiester.atoms[4].isotope = Some(18);
        pdiester.atoms[8].isotope = Some(18);
        assert_eq!(
            build_rmsd_metric(
                &pdiester,
                &(0..12).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            1
        );
        // (3g) Explicit hydrogen isotopes (CD3-CH3): deuterium tags prevent C0 <-> C1 swap (-> 1).
        let ethane_atoms = [
            (Element::C, Vec3::new(-0.77, 0.0, 0.0)),
            (Element::C, Vec3::new(0.77, 0.0, 0.0)),
            (Element::H, Vec3::new(-1.1, 0.9, 0.0)),
            (Element::H, Vec3::new(-1.1, -0.5, 0.8)),
            (Element::H, Vec3::new(-1.1, -0.5, -0.8)),
            (Element::H, Vec3::new(1.1, 0.9, 0.0)),
            (Element::H, Vec3::new(1.1, -0.5, 0.8)),
            (Element::H, Vec3::new(1.1, -0.5, -0.8)),
        ];
        let ethane_bonds = [
            (0, 1, fd_chem::BondOrder::Single),
            (0, 2, fd_chem::BondOrder::Single),
            (0, 3, fd_chem::BondOrder::Single),
            (0, 4, fd_chem::BondOrder::Single),
            (1, 5, fd_chem::BondOrder::Single),
            (1, 6, fd_chem::BondOrder::Single),
            (1, 7, fd_chem::BondOrder::Single),
        ];
        let ch3_ch3 =
            make_synthetic_molecule_from_template(&template, &ethane_atoms, &ethane_bonds);
        assert_eq!(
            build_rmsd_metric(&ch3_ch3, &[0, 1], RmsdMetricKind::Symmetry)
                .unwrap()
                .automorphism_count,
            2
        );
        let mut cd3_ch3 = ch3_ch3;
        cd3_ch3.atoms[2].isotope = Some(2);
        cd3_ch3.atoms[3].isotope = Some(2);
        cd3_ch3.atoms[4].isotope = Some(2);
        assert_eq!(
            build_rmsd_metric(&cd3_ch3, &[0, 1], RmsdMetricKind::Symmetry)
                .unwrap()
                .automorphism_count,
            1
        );
        // Isotope-induced chirality (C[C@H]([2H])[C@H]([2H])C): meso (2R,3S) -> 1, chiral (2R,3R) -> 2.
        let mut dbut_meso_atoms = [
            (Element::C, Vec3::new(-2.0, 0.5, 0.3)),  // 0: Me1
            (Element::C, Vec3::new(-0.75, 0.0, 0.0)), // 1: C2
            (Element::C, Vec3::new(0.75, 0.0, 0.0)),  // 2: C3
            (Element::C, Vec3::new(2.0, 0.5, 0.3)),   // 3: Me2
            (Element::H, Vec3::new(-0.9, -1.0, 0.6)), // 4: H on C2
            (Element::H, Vec3::new(-0.9, 0.6, -1.0)), // 5: D on C2
            (Element::H, Vec3::new(0.9, -1.0, 0.6)),  // 6: H on C3 (mirror -> opposite parity)
            (Element::H, Vec3::new(0.9, 0.6, -1.0)),  // 7: D on C3
        ];
        let dbut_bonds = [
            (0, 1, fd_chem::BondOrder::Single),
            (1, 2, fd_chem::BondOrder::Single),
            (2, 3, fd_chem::BondOrder::Single),
            (1, 4, fd_chem::BondOrder::Single),
            (1, 5, fd_chem::BondOrder::Single),
            (2, 6, fd_chem::BondOrder::Single),
            (2, 7, fd_chem::BondOrder::Single),
        ];
        let mut dbut_meso =
            make_synthetic_molecule_from_template(&template, &dbut_meso_atoms, &dbut_bonds);
        dbut_meso.atoms[5].isotope = Some(2);
        dbut_meso.atoms[7].isotope = Some(2);
        assert_eq!(
            build_rmsd_metric(&dbut_meso, &[0, 1, 2, 3], RmsdMetricKind::Symmetry)
                .unwrap()
                .automorphism_count,
            1
        );
        // Rotate right half 180 deg around Y-axis: (x, y, z) -> (-x, y, -z) -> (2R,3R) gives 2.
        for idx in [3usize, 6, 7] {
            dbut_meso_atoms[idx].1.z = -dbut_meso_atoms[idx].1.z;
        }
        let mut dbut_c2 =
            make_synthetic_molecule_from_template(&template, &dbut_meso_atoms, &dbut_bonds);
        dbut_c2.atoms[5].isotope = Some(2);
        dbut_c2.atoms[7].isotope = Some(2);
        assert_eq!(
            build_rmsd_metric(&dbut_c2, &[0, 1, 2, 3], RmsdMetricKind::Symmetry)
                .unwrap()
                .automorphism_count,
            2
        );
        // Repeated-H mixed groups on a valence-valid C2-symmetric C20 scaffold bearing
        // 10 terminal -CH2D groups (every carbon tetravalent) must stay collapsed
        // (exact == true, count == 2) without triggering 2^10 = 1024 H-permutation blowup.
        let mut ch2d_atoms = Vec::new();
        let mut ch2d_bonds = Vec::new();
        let mut side_c0 = [0usize; 2];
        let mut d_indices = Vec::new();
        for (side, c0_slot) in side_c0.iter_mut().enumerate() {
            let sign = if side == 0 { -1.0 } else { 1.0 };
            let mut prev_c: Option<usize> = None;
            for step in 0..5usize {
                let x = sign * ((step + 1) as f64) * 1.4;
                let y = if step % 2 == 0 { 0.0 } else { 0.5 };
                let z = sign * 0.2;
                let c_idx = ch2d_atoms.len();
                ch2d_atoms.push((Element::C, Vec3::new(x, y, z)));
                if step == 0 {
                    *c0_slot = c_idx;
                }
                if let Some(p) = prev_c {
                    ch2d_bonds.push((p, c_idx, fd_chem::BondOrder::Single));
                }
                prev_c = Some(c_idx);

                // Attach one terminal -CH2D group (1 C + 2 H + 1 D = valence 4).
                let m_idx = ch2d_atoms.len();
                ch2d_atoms.push((Element::C, Vec3::new(x, y + 1.2, z + sign * 0.7)));
                ch2d_bonds.push((c_idx, m_idx, fd_chem::BondOrder::Single));
                for h_k in 0..3usize {
                    let h_idx = ch2d_atoms.len();
                    ch2d_atoms.push((
                        Element::H,
                        Vec3::new(x + (h_k as f64) * 0.3, y + 1.8, z + sign * 0.7),
                    ));
                    ch2d_bonds.push((m_idx, h_idx, fd_chem::BondOrder::Single));
                    if h_k == 0 {
                        d_indices.push(h_idx);
                    }
                }
                // Fill remaining backbone carbon valence to 4 (1 H for step < 4, 2 H for step == 4).
                let backbone_h = if step < 4 { 1 } else { 2 };
                for bh in 0..backbone_h {
                    let h_idx = ch2d_atoms.len();
                    ch2d_atoms.push((
                        Element::H,
                        Vec3::new(x, y - 0.8 - (bh as f64) * 0.3, z - sign * 0.5),
                    ));
                    ch2d_bonds.push((c_idx, h_idx, fd_chem::BondOrder::Single));
                }
            }
        }
        // Connect the two C0 centers (forming a symmetric decane backbone with 10 -CH2D branches).
        ch2d_bonds.push((side_c0[0], side_c0[1], fd_chem::BondOrder::Single));
        let mut ch2d_mol =
            make_synthetic_molecule_from_template(&template, &ch2d_atoms, &ch2d_bonds);
        for d_idx in d_indices {
            ch2d_mol.atoms[d_idx].isotope = Some(2);
        }
        let ch2d_heavy: Vec<usize> = ch2d_atoms
            .iter()
            .enumerate()
            .filter(|(_, (e, _))| *e != Element::H)
            .map(|(i, _)| i)
            .collect();
        let ch2d_info =
            build_rmsd_metric(&ch2d_mol, &ch2d_heavy, RmsdMetricKind::Symmetry).unwrap();
        assert!(ch2d_info.exact);
        assert_eq!(ch2d_info.automorphism_count, 2);
        assert!(ch2d_info.symmetry_fallback.is_none());
        // (3h) Spiro[3.3]heptane: plain symmetric spiro center is pruned (8 automorphisms).
        let spiro_atoms = [
            (Element::C, Vec3::new(0.0, 0.0, 0.0)),   // 0: spiro center
            (Element::C, Vec3::new(-1.1, 0.9, 0.2)),  // 1: ring A
            (Element::C, Vec3::new(-2.1, 0.0, -0.2)), // 2: ring A
            (Element::C, Vec3::new(-1.1, -0.9, 0.2)), // 3: ring A
            (Element::C, Vec3::new(1.1, 0.2, 0.9)),   // 4: ring B
            (Element::C, Vec3::new(2.1, -0.2, 0.0)),  // 5: ring B
            (Element::C, Vec3::new(1.1, 0.2, -0.9)),  // 6: ring B
        ];
        let spiro_bonds = [
            (0, 1, fd_chem::BondOrder::Single),
            (1, 2, fd_chem::BondOrder::Single),
            (2, 3, fd_chem::BondOrder::Single),
            (3, 0, fd_chem::BondOrder::Single),
            (0, 4, fd_chem::BondOrder::Single),
            (4, 5, fd_chem::BondOrder::Single),
            (5, 6, fd_chem::BondOrder::Single),
            (6, 0, fd_chem::BondOrder::Single),
        ];
        let spiro_mol =
            make_synthetic_molecule_from_template(&template, &spiro_atoms, &spiro_bonds);
        assert_eq!(
            build_rmsd_metric(
                &spiro_mol,
                &(0..7).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            8
        );
        // (3i) Pseudoasymmetric (r/s) centers with enantiomorphic (R)/(S) branches:
        //      F[C@]([C@H](Cl)Br)([C@@H](Cl)Br)[C@](F)([C@H](Cl)Br)[C@@H](Cl)Br (r,s -> 1)
        //      vs C2-symmetric (s,s -> 2) vs achiral (R,R) center (2).
        let mut pseudo_atoms = vec![
            (Element::C, Vec3::new(-1.0, 0.0, 0.0)),   // 0: C1
            (Element::F, Vec3::new(-1.4, -1.2, 0.4)),  // 1: F1
            (Element::C, Vec3::new(-1.5, 0.9, 1.0)),   // 2: Ca1 (R)
            (Element::Cl, Vec3::new(-1.0, 1.9, 1.2)),  // 3: Cl_a1
            (Element::Br, Vec3::new(-2.6, 0.9, 1.5)),  // 4: Br_a1
            (Element::C, Vec3::new(-1.5, 0.9, -1.0)),  // 5: Cb1 (S)
            (Element::Cl, Vec3::new(-1.0, 1.9, -1.2)), // 6: Cl_b1
            (Element::Br, Vec3::new(-2.6, 0.9, -1.5)), // 7: Br_b1
            (Element::C, Vec3::new(1.0, 0.0, 0.0)),    // 8: C2
            (Element::F, Vec3::new(1.4, 1.2, -0.4)),   // 9: F2 (flipped y -> opposite parity)
            (Element::C, Vec3::new(1.5, 0.9, -1.0)),   // 10: Ca2 (R)
            (Element::Cl, Vec3::new(1.0, 1.9, -1.2)),  // 11: Cl_a2
            (Element::Br, Vec3::new(2.6, 0.9, -1.5)),  // 12: Br_a2
            (Element::C, Vec3::new(1.5, 0.9, 1.0)),    // 13: Cb2 (S)
            (Element::Cl, Vec3::new(1.0, 1.9, 1.2)),   // 14: Cl_b2
            (Element::Br, Vec3::new(2.6, 0.9, 1.5)),   // 15: Br_b2
        ];
        let pseudo_bonds = [
            (0, 8, fd_chem::BondOrder::Single),
            (0, 1, fd_chem::BondOrder::Single),
            (0, 2, fd_chem::BondOrder::Single),
            (2, 3, fd_chem::BondOrder::Single),
            (2, 4, fd_chem::BondOrder::Single),
            (0, 5, fd_chem::BondOrder::Single),
            (5, 6, fd_chem::BondOrder::Single),
            (5, 7, fd_chem::BondOrder::Single),
            (8, 9, fd_chem::BondOrder::Single),
            (8, 10, fd_chem::BondOrder::Single),
            (10, 11, fd_chem::BondOrder::Single),
            (10, 12, fd_chem::BondOrder::Single),
            (8, 13, fd_chem::BondOrder::Single),
            (13, 14, fd_chem::BondOrder::Single),
            (13, 15, fd_chem::BondOrder::Single),
        ];
        let pseudo_rs =
            make_synthetic_molecule_from_template(&template, &pseudo_atoms, &pseudo_bonds);
        assert_eq!(
            build_rmsd_metric(
                &pseudo_rs,
                &(0..16).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            1
        );
        pseudo_atoms[9].1.y = -pseudo_atoms[9].1.y;
        let pseudo_c2 =
            make_synthetic_molecule_from_template(&template, &pseudo_atoms, &pseudo_bonds);
        assert_eq!(
            build_rmsd_metric(
                &pseudo_c2,
                &(0..16).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        // Achiral single center with two identical (R)-CH(Cl)Br branches permits swapping (-> 2).
        let achiral_rr_atoms = [
            (Element::C, Vec3::new(-1.0, 0.0, 0.0)),
            (Element::F, Vec3::new(-1.4, -1.2, 0.4)),
            (Element::C, Vec3::new(-1.5, 0.9, 1.0)),
            (Element::Cl, Vec3::new(-1.0, 1.9, 1.2)),
            (Element::Br, Vec3::new(-2.6, 0.9, 1.5)),
            (Element::C, Vec3::new(-1.5, 0.9, -1.0)),
            (Element::Br, Vec3::new(-1.0, 1.9, -1.2)),
            (Element::Cl, Vec3::new(-2.6, 0.9, -1.5)),
            (Element::C, Vec3::new(1.0, 0.0, 0.0)),
        ];
        let achiral_rr_bonds = [
            (0, 8, fd_chem::BondOrder::Single),
            (0, 1, fd_chem::BondOrder::Single),
            (0, 2, fd_chem::BondOrder::Single),
            (2, 3, fd_chem::BondOrder::Single),
            (2, 4, fd_chem::BondOrder::Single),
            (0, 5, fd_chem::BondOrder::Single),
            (5, 6, fd_chem::BondOrder::Single),
            (5, 7, fd_chem::BondOrder::Single),
        ];
        let achiral_rr =
            make_synthetic_molecule_from_template(&template, &achiral_rr_atoms, &achiral_rr_bonds);
        assert_eq!(
            build_rmsd_metric(
                &achiral_rr,
                &(0..9).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        // Geometric E/Z double bond with (R)/(S) branches stays constrained (-> 1), whereas
        // (R)/(R) branches make the double bond non-stereogenic (-> 2).
        let mut ez_rs_atoms = [
            (Element::C, Vec3::new(-0.7, 0.0, 0.0)),   // 0: C_left
            (Element::C, Vec3::new(0.7, 0.0, 0.0)),    // 1: C_right
            (Element::F, Vec3::new(1.5, 1.0, 0.0)),    // 2: F
            (Element::Cl, Vec3::new(1.5, -1.0, 0.0)),  // 3: Cl_right
            (Element::C, Vec3::new(-1.5, 1.0, 0.0)),   // 4: Ca (R)
            (Element::Cl, Vec3::new(-1.0, 1.9, 1.2)),  // 5: Cl_a
            (Element::Br, Vec3::new(-2.6, 1.0, 1.5)),  // 6: Br_a
            (Element::C, Vec3::new(-1.5, -1.0, 0.0)),  // 7: Cb (S)
            (Element::Cl, Vec3::new(-1.0, -1.9, 1.2)), // 8: Cl_b
            (Element::Br, Vec3::new(-2.6, -1.0, 1.5)), // 9: Br_b
        ];
        let ez_bonds = [
            (0, 1, fd_chem::BondOrder::Double),
            (1, 2, fd_chem::BondOrder::Single),
            (1, 3, fd_chem::BondOrder::Single),
            (0, 4, fd_chem::BondOrder::Single),
            (4, 5, fd_chem::BondOrder::Single),
            (4, 6, fd_chem::BondOrder::Single),
            (0, 7, fd_chem::BondOrder::Single),
            (7, 8, fd_chem::BondOrder::Single),
            (7, 9, fd_chem::BondOrder::Single),
        ];
        let ez_rs = make_synthetic_molecule_from_template(&template, &ez_rs_atoms, &ez_bonds);
        assert_eq!(
            build_rmsd_metric(
                &ez_rs,
                &(0..10).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            1
        );
        ez_rs_atoms[8].1.z = -ez_rs_atoms[8].1.z;
        ez_rs_atoms[9].1.z = -ez_rs_atoms[9].1.z;
        let ez_rr = make_synthetic_molecule_from_template(&template, &ez_rs_atoms, &ez_bonds);
        assert_eq!(
            build_rmsd_metric(
                &ez_rr,
                &(0..10).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );
        // Tetrahedral center carrying (E)-propenyl vs (Z)-propenyl branches stays stereogenic (-> 1),
        // whereas (E)/(E) drops the center (-> 2).
        let mut ez_pseudo_atoms = [
            (Element::C, Vec3::ZERO),                // 0: C0
            (Element::F, Vec3::new(0.0, -1.2, 0.6)), // 1: F
            (Element::C, Vec3::new(-1.2, 0.6, 0.3)), // 2: C1a
            (Element::C, Vec3::new(-2.4, 0.6, 0.3)), // 3: C2a
            (Element::C, Vec3::new(-2.8, 1.7, 0.3)), // 4: C3a (E)
            (Element::C, Vec3::new(1.2, 0.6, 0.3)),  // 5: C1b
            (Element::C, Vec3::new(2.4, 0.6, 0.3)),  // 6: C2b
            (Element::C, Vec3::new(2.8, -1.7, 0.3)), // 7: C3b (Z)
        ];
        let ez_pseudo_bonds = [
            (0, 1, fd_chem::BondOrder::Single),
            (0, 2, fd_chem::BondOrder::Single),
            (2, 3, fd_chem::BondOrder::Double),
            (3, 4, fd_chem::BondOrder::Single),
            (0, 5, fd_chem::BondOrder::Single),
            (5, 6, fd_chem::BondOrder::Double),
            (6, 7, fd_chem::BondOrder::Single),
        ];
        let ez_pseudo =
            make_synthetic_molecule_from_template(&template, &ez_pseudo_atoms, &ez_pseudo_bonds);
        assert_eq!(
            build_rmsd_metric(
                &ez_pseudo,
                &(0..8).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            1
        );
        ez_pseudo_atoms[7].1.y = 1.7;
        let ez_same =
            make_synthetic_molecule_from_template(&template, &ez_pseudo_atoms, &ez_pseudo_bonds);
        assert_eq!(
            build_rmsd_metric(
                &ez_same,
                &(0..8).collect::<Vec<_>>(),
                RmsdMetricKind::Symmetry
            )
            .unwrap()
            .automorphism_count,
            2
        );

        // (4) C(CF3)4 has 0 stereogenic centers (all 4 CF3 substituents are equivalent under
        //     1-WL refinement), giving 4! * (3!)^4 = 31,104 automorphisms (> 1024 cap), so
        //     metadata must explicitly mark exact=false and disclose the cap.
        let mut cap_atoms = vec![(Element::C, Vec3::ZERO)];
        let mut cap_bonds = Vec::new();
        let dirs = [
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(-1.0, -1.0, 1.0),
        ];
        for d in dirs {
            let c_idx = cap_atoms.len();
            cap_atoms.push((Element::C, d));
            cap_bonds.push((0, c_idx, fd_chem::BondOrder::Single));
            for k in 0..3 {
                let offset = match k {
                    0 => Vec3::new(0.8, 0.0, 0.0),
                    1 => Vec3::new(0.0, 0.8, 0.0),
                    _ => Vec3::new(0.0, 0.0, 0.8),
                };
                let f_idx = cap_atoms.len();
                cap_atoms.push((Element::F, d + offset));
                cap_bonds.push((c_idx, f_idx, fd_chem::BondOrder::Single));
            }
        }
        let cap_mol = make_synthetic_molecule_from_template(&template, &cap_atoms, &cap_bonds);
        let cap_heavy: Vec<usize> = (0..cap_atoms.len()).collect();
        let cap_info = build_rmsd_metric(&cap_mol, &cap_heavy, RmsdMetricKind::Symmetry).unwrap();
        assert_eq!(cap_info.metric_name, "automorphism-capped-rmsd");
        assert!(!cap_info.exact);
        assert_eq!(cap_info.automorphism_count, MAX_RMSD_AUTOMORPHISMS);
        assert_eq!(
            cap_info.symmetry_fallback,
            Some("bounded-automorphism-cap-1024")
        );

        // (5) Symmetric neutral-amine dendritic branches with mixed (R)/(S) CH(Cl)Br leaves:
        //     connected DFS ordering solves exact equivalence cleanly, while an exhausted
        //     branch-search budget must honestly downgrade `exact` and record fallback provenance.
        let mut dend_atoms = vec![
            (Element::C, Vec3::ZERO),                // 0: central carbon
            (Element::F, Vec3::new(0.0, -1.2, 0.5)), // 1: F
            (Element::C, Vec3::new(0.0, 1.2, 0.5)),  // 2: Me
        ];
        let mut dend_bonds = vec![
            (0, 1, fd_chem::BondOrder::Single),
            (0, 2, fd_chem::BondOrder::Single),
        ];
        for side in 0..2usize {
            let sx = if side == 0 { -1.0 } else { 1.0 };
            let root_n = dend_atoms.len();
            dend_atoms.push((Element::N, Vec3::new(sx * 1.4, 0.0, 0.0)));
            dend_bonds.push((0, root_n, fd_chem::BondOrder::Single));
            for sub in 0..2usize {
                let sy = if sub == 0 { -1.2 } else { 1.2 };
                let mid_n = dend_atoms.len();
                dend_atoms.push((Element::N, Vec3::new(sx * 2.6, sy, 0.0)));
                dend_bonds.push((root_n, mid_n, fd_chem::BondOrder::Single));
                for leaf in 0..2usize {
                    let sz = if leaf == 0 { -1.0 } else { 1.0 };
                    // Make one leaf (S) and the remaining three (R) on each side so the two
                    // top branches match under a unique pairing of subtrees while internal
                    // sibling forks have nontrivial asymmetry.
                    let parity_sign = if sub == 1 && leaf == 1 { -1.0 } else { 1.0 };
                    let c_idx = dend_atoms.len();
                    let cl_idx = c_idx + 1;
                    let br_idx = c_idx + 2;
                    let base = Vec3::new(sx * 3.8, sy * 1.4, sx * sz);
                    dend_atoms.push((Element::C, base));
                    dend_atoms.push((Element::Cl, base + Vec3::new(sx * 0.6, 0.9, sx * 0.2)));
                    dend_atoms.push((
                        Element::Br,
                        base + Vec3::new(-sx * 0.5, 0.2, sx * parity_sign * 1.1),
                    ));
                    dend_bonds.push((mid_n, c_idx, fd_chem::BondOrder::Single));
                    dend_bonds.push((c_idx, cl_idx, fd_chem::BondOrder::Single));
                    dend_bonds.push((c_idx, br_idx, fd_chem::BondOrder::Single));
                }
            }
        }
        let dend_mol = make_synthetic_molecule_from_template(&template, &dend_atoms, &dend_bonds);
        let dend_heavy: Vec<usize> = (0..dend_atoms.len()).collect();
        let dend_exact = build_rmsd_metric(&dend_mol, &dend_heavy, RmsdMetricKind::Symmetry)
            .expect("dendritic amine symmetry RMSD");
        assert!(dend_exact.exact);
        assert!(dend_exact.symmetry_fallback.is_none());
        assert_eq!(dend_exact.automorphism_count, 8);

        let dend_bounded =
            build_rmsd_metric_with_visit_limit(&dend_mol, &dend_heavy, RmsdMetricKind::Symmetry, 4)
                .expect("bounded branch-search fallback");
        assert!(!dend_bounded.exact);
        assert_eq!(dend_bounded.metric_name, "automorphism-capped-rmsd");
        assert_eq!(
            dend_bounded.symmetry_fallback,
            Some("bounded-branch-stereo-equivalence")
        );
        assert_eq!(dend_bounded.automorphism_count, 4);

        // (6) Reordered linear 30-carbon alkane [0, 29, 1, 28, 2, 4, ..., 26, 3, 5, ..., 27]:
        //     WL colors + connected DFS enumeration resolves exact 2-fold symmetry without
        //     factorial backtracking; an exhausted enumeration visit budget also marks exact=false.
        let mut perm_order = vec![0usize, 29, 1, 28];
        for i in (2..=26).step_by(2) {
            perm_order.push(i);
        }
        for i in (3..=27).step_by(2) {
            perm_order.push(i);
        }
        let mut c30_pos = vec![0usize; 30];
        for (new_idx, &path_pos) in perm_order.iter().enumerate() {
            c30_pos[path_pos] = new_idx;
        }
        let mut c30_atoms = vec![(Element::C, Vec3::ZERO); 30];
        for (path_pos, &atom_idx) in c30_pos.iter().enumerate() {
            c30_atoms[atom_idx] = (Element::C, Vec3::new((path_pos as f64) * 1.4, 0.0, 0.0));
        }
        let c30_bonds: Vec<(usize, usize, fd_chem::BondOrder)> = (0..29)
            .map(|p| (c30_pos[p], c30_pos[p + 1], fd_chem::BondOrder::Single))
            .collect();
        let c30_mol = make_synthetic_molecule_from_template(&template, &c30_atoms, &c30_bonds);
        let c30_heavy: Vec<usize> = (0..30).collect();
        let c30_info = build_rmsd_metric(&c30_mol, &c30_heavy, RmsdMetricKind::Symmetry)
            .expect("reordered C30 symmetry RMSD");
        assert!(c30_info.exact);
        assert!(c30_info.symmetry_fallback.is_none());
        assert_eq!(c30_info.automorphism_count, 2);

        let enum_bounded = build_rmsd_metric_with_limits(
            &cap_mol,
            &cap_heavy,
            RmsdMetricKind::Symmetry,
            MAX_BRANCH_ISO_VISITS,
            64,
        )
        .expect("bounded enumeration visit cap");
        assert!(!enum_bounded.exact);
        assert_eq!(enum_bounded.metric_name, "automorphism-capped-rmsd");
        assert_eq!(
            enum_bounded.symmetry_fallback,
            Some("bounded-automorphism-visit-cap")
        );
        assert!(enum_bounded.automorphism_count >= 1);
        assert!(enum_bounded.automorphism_count < MAX_RMSD_AUTOMORPHISMS);
    }

    #[test]
    fn resident_chunk_schedule_is_o1_and_sums_to_proposals() {
        for (modes, chains, proposals) in [
            (9, 8, 0),
            (9, 8, 1),
            (9, 8, 2),
            (9, 8, 16),
            (9, 8, 237),
            (9, 4, 1000),
        ] {
            let sched = ResidentChunkSchedule::new(modes, chains, proposals);
            assert!(sched.len() >= 1);
            assert_eq!(sched.steps_at(sched.len()), None);
            let steps: Vec<usize> = (0..sched.len())
                .map(|r| sched.steps_at(r).unwrap())
                .collect();
            let sum: usize = steps.iter().sum();
            assert_eq!(sum, proposals);
            for &s in &steps {
                assert!(s <= RESIDENT_SUFFIX_CHUNK_MAX_STEPS);
            }
        }
    }

    #[test]
    fn fine_observation_preserves_coarse_archive_steps() {
        let mut s = ResidentChunkSchedule::new(9, 128, 30);
        assert_eq!(
            (0..s.len())
                .filter_map(|i| s.archive_steps_at(i))
                .collect::<Vec<_>>(),
            vec![1, 1, 28]
        );
        s.observe_every_step = true;
        assert_eq!(s.len(), 31);
        assert_eq!(s.steps_at(0), Some(0));
        assert!((1..31).all(|i| s.steps_at(i) == Some(1)));
        assert_eq!(s.steps_at(31), None);
        assert_eq!(
            (0..31)
                .filter_map(|i| s.archive_steps_at(i).map(|width| (i, width)))
                .collect::<Vec<_>>(),
            vec![(1, 1), (2, 1), (30, 28)]
        );
    }

    #[test]
    fn candidate_audit_requires_its_bounded_single_seed_resident_configuration() {
        let mut args = base_args(&[
            "--backend",
            "cuda",
            "--resident-mc",
            "--exhaustiveness",
            "128",
            "--mc-steps",
            "30",
            "--local-evals",
            "128",
        ]);
        assert!(
            !parse_dock_args(&args)
                .unwrap()
                .opt_ins
                .audit_resident_candidates
        );
        let mut bank_args = args.clone();
        bank_args.push(candidate_audit::FINAL_BANK_FLAG.to_owned());
        let bank = parse_dock_args(&bank_args).unwrap();
        assert!(bank.opt_ins.admit_final_current && !bank.opt_ins.audit_resident_candidates);
        assert!(!bank.auto_optimizer);
        bank_args.push(candidate_audit::FLAG.to_owned());
        assert_eq!(parse_dock_args(&bank_args).err().unwrap().0, 2);
        assert_eq!(
            parse_dock_args(&base_args(&[candidate_audit::FINAL_BANK_FLAG]))
                .err()
                .unwrap()
                .0,
            2
        );
        args.push(candidate_audit::EVERY_STEP_FLAG.to_owned());
        assert_eq!(parse_dock_args(&args).err().unwrap().0, 2);
        args.push(candidate_audit::FLAG.to_owned());
        let audited = parse_dock_args(&args).unwrap();
        assert!(audited.opt_ins.audit_resident_candidates && audited.opt_ins.audit_every_step);
        let max_torsions = MAX_BFGS_DIMENSION - 6;
        assert_eq!(
            audited.optimizer_for_ligand(max_torsions).unwrap(),
            OptimizerVariant::Opt00Bfgs
        );
        assert!(audited.optimizer_for_ligand(max_torsions + 1).is_err());
        for extra in [
            ["--num-seeds", "2"],
            ["--rmsd-metric", "symmetry"],
            ["--num-modes", "65"],
            ["--refine-direct", "rescore"],
            ["--scoring", "vinardo"],
            ["--precondition", "diagonal"],
            ["--restraints-json", "restrained.json"],
        ] {
            let mut invalid = args.clone();
            invalid.extend(extra.map(str::to_owned));
            assert_eq!(parse_dock_args(&invalid).err().unwrap().0, 2);
        }
        let mut diverse = args.clone();
        diverse.push("--device-diversity".to_owned());
        assert_eq!(parse_dock_args(&diverse).err().unwrap().0, 2);
        args.extend(["--precondition", "none"].map(str::to_owned));
        assert!(
            parse_dock_args(&args)
                .unwrap()
                .opt_ins
                .audit_resident_candidates
        );
        args.retain(|arg| arg != "--resident-mc");
        assert_eq!(parse_dock_args(&args).err().unwrap().0, 2);
    }

    #[test]
    fn extract_resident_chunk_candidates_dedups_best_and_bounds_pool() {
        let mut cfg = parse_dock_args(&[
            "--receptor".into(),
            fixture("pdb_complexes/3ptb/receptor.fdmol")
                .to_string_lossy()
                .into_owned(),
            "--ligand".into(),
            fixture("pdb_complexes/3ptb/ligand.fdmol")
                .to_string_lossy()
                .into_owned(),
            "--out-dir".into(),
            "/tmp/fd-unused-resident-extract".into(),
            "--box-json".into(),
            fixture("pdb_complexes/3ptb/box.json")
                .to_string_lossy()
                .into_owned(),
        ])
        .unwrap();
        cfg.exhaustiveness = 1;
        let mut prepared = PreparedDock::prepare(&cfg).unwrap();
        prepared.search_cfg.archive_capacity = 4;
        let pivot = prepared.system.kinematics.pivot_ref();
        let torsions = vec![0.0_f32; prepared.ligand.active_torsion_count];

        let make_chunk =
            |best_dx: f32, best_step: u32, best_energy: f32, cur_dx: f32, accepted: u32| {
                fd_cuda::McChunkResult {
                    chains: vec![fd_cuda::McChainSnapshot {
                        state: fd_cuda::FdMcChainStateF32 {
                            initialized: 1,
                            has_best: 1,
                            best_feasible: 1,
                            best_step,
                            best_total_energy: best_energy,
                            best_inter_energy: best_energy,
                            cur_total_energy: -0.5,
                            cur_inter_energy: -0.5,
                            proposal_index: 5,
                            proposals_accepted_mc: accepted,
                            ..fd_cuda::FdMcChainStateF32::default()
                        },
                        cur_pose: LocalOptPoseF32 {
                            translation: [cur_dx, 0.0, 0.0],
                            orientation: [1.0, 0.0, 0.0, 0.0],
                            torsions: torsions.clone(),
                        },
                        best_pose: LocalOptPoseF32 {
                            translation: [best_dx, 0.0, 0.0],
                            orientation: [1.0, 0.0, 0.0, 0.0],
                            torsions: torsions.clone(),
                        },
                    }],
                    best_feasible_chain: Some(0),
                    total_evaluations: 1,
                    total_iterations: 1,
                    htod_ms: 0.0,
                    kernel_ms: 0.0,
                    dtoh_ms: 0.0,
                    total_ms: 0.0,
                }
            };

        let tasks = [ResidentTask::from(&prepared)];
        let mut pools = vec![Vec::new()];
        let mut bests = vec![None];
        let mut next_ids = vec![1u64];
        let mut prev_accepts = vec![vec![0u32]];
        let mut prev_best_keys = vec![vec![None]];

        // Chunk 1 (1 step): pushes both best_pose and cur_pose (since accepted incremented).
        let c1 = make_chunk(0.0, 1, -2.0, 2.5, 1);
        extract_resident_chunk_candidates(
            &tasks,
            1,
            pivot,
            1e-4,
            1,
            &c1.chains,
            &mut pools,
            &mut bests,
            &mut next_ids,
            &mut prev_accepts,
            &mut prev_best_keys,
        )
        .unwrap();
        assert_eq!(pools[0].len(), 2);
        {
            use crate::json_min::{
                into_object, take, take_number, take_serial, take_string, Parser, Value,
            };
            let mut bytes = Vec::new();
            candidate_audit::write_ingress(&mut bytes, &pools[0]).unwrap();
            let text = String::from_utf8(bytes).unwrap();
            assert_eq!(text.lines().count(), 2);
            for (line, candidate) in text.lines().zip(&pools[0]) {
                let json = line.strip_prefix("FD_RESIDENT_MC_AUDIT\t").unwrap();
                let mut fields =
                    into_object(Parser::new(json).parse_document().unwrap(), "ingress").unwrap();
                assert_eq!(take_string(&mut fields, "kind").unwrap(), "candidate");
                assert_eq!(
                    u64::from(take_serial(&mut fields, "id").unwrap()),
                    candidate.candidate_id
                );
                assert_eq!(
                    take_serial(&mut fields, "chain_id").unwrap() as usize,
                    candidate.chain_id
                );
                assert_eq!(
                    take_serial(&mut fields, "proposal_index").unwrap() as usize,
                    candidate.proposal_index
                );
                assert_eq!(
                    take_number(&mut fields, "objective").unwrap(),
                    candidate.sort_energy()
                );
                let Value::Array(coords) = take(&mut fields, "heavy_coords").unwrap() else {
                    panic!("expected heavy coordinates");
                };
                assert_eq!(coords.len(), candidate.heavy_coords.len());
                for (xyz, point) in coords.iter().zip(&candidate.heavy_coords) {
                    let Value::Array(values) = xyz else {
                        panic!("expected position");
                    };
                    let [Value::Number(x), Value::Number(y), Value::Number(z)] = values.as_slice()
                    else {
                        panic!("expected three coordinates");
                    };
                    assert_eq!([*x, *y, *z], [point.x, point.y, point.z]);
                }
            }
        }

        // Final-only admission reads current positions without changing ordinary IDs or accounting.
        let mut merged = pools[0].clone();
        let ordinary = merged.clone();
        let mut finals = vec![c1.chains[0].clone(); 5];
        finals[1].state.initialized = 2;
        finals[2].state.cur_max_box_violation = 1.;
        finals[3].cur_pose.translation[0] = 1000.;
        finals[4].cur_pose.translation[0] = -3.5;
        let first_id = next_ids[0];
        let added = admit_final_currents(tasks[0], &finals, pivot, 1e-4, first_id, &mut merged);
        assert_eq!(added, 2);
        assert_eq!(&merged[..ordinary.len()], &ordinary);
        assert_eq!(merged[2].candidate_id, first_id);
        assert_eq!(merged[3].candidate_id, first_id + 1);
        assert_eq!(merged[3].chain_id, 4);
        assert_eq!(merged[3].proposal_index, 5);
        let kept = cluster_top_k(&merged, &ClusteringConfig::default()).unwrap();
        let ids: Vec<_> = kept.iter().map(|c| c.candidate_id).collect();
        // The duplicate of the ordinary current loses its exact tie, the separated current survives.
        assert!(!ids.contains(&first_id) && ids.contains(&(first_id + 1)));

        // Chunk 2 (32 steps): unchanged best_key must NOT duplicate best_pose,
        // and multi-step chunk (> 1) must NOT push cur_pose even if accepted grew.
        let c2 = make_chunk(0.0, 1, -2.0, 4.0, 3);
        extract_resident_chunk_candidates(
            &tasks,
            1,
            pivot,
            1e-4,
            32,
            &c2.chains,
            &mut pools,
            &mut bests,
            &mut next_ids,
            &mut prev_accepts,
            &mut prev_best_keys,
        )
        .unwrap();
        assert_eq!(pools[0].len(), 2);

        // Feed many distinct well-separated best poses -> pool must stay bounded by archive_capacity (4).
        for step in 2..12u32 {
            let dx = (step as f32 - 5.0) * 1.5;
            let ci = make_chunk(dx, step, -2.0 - (step as f32) * 0.1, 0.0, 3);
            extract_resident_chunk_candidates(
                &tasks,
                1,
                pivot,
                1e-4,
                32,
                &ci.chains,
                &mut pools,
                &mut bests,
                &mut next_ids,
                &mut prev_accepts,
                &mut prev_best_keys,
            )
            .unwrap();
        }
        assert!(pools[0].len() <= prepared.search_cfg.archive_capacity);
    }

    #[test]
    fn lga_effort_summary_separates_energy_only_evaluations_from_local_solves() {
        let scratch = Scratch::new("fd-cli-lga-effort");
        let out_dir = &scratch.0;

        let cfg = parse_dock_args(&[
            "--receptor".into(),
            fixture("pdb_complexes/3ptb/receptor.fdmol")
                .to_string_lossy()
                .into_owned(),
            "--ligand".into(),
            fixture("pdb_complexes/3ptb/ligand.fdmol")
                .to_string_lossy()
                .into_owned(),
            "--out-dir".into(),
            out_dir.to_string_lossy().into_owned(),
            "--box-json".into(),
            fixture("pdb_complexes/3ptb/box.json")
                .to_string_lossy()
                .into_owned(),
            "--search-strategy".into(),
            "lga".into(),
            "--exhaustiveness".into(),
            "2".into(),
            "--mc-steps".into(),
            "4".into(),
            "--local-evals".into(),
            "8".into(),
            "--seed".into(),
            "42".into(),
            "--overwrite".into(),
        ])
        .unwrap();

        let prepared = PreparedDock::prepare(&cfg).unwrap();
        let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
        let run = prepared.search(&grid, None, grid.charge).unwrap();
        let acc = run.search.accounting.clone();
        assert!(acc.total_energy_only_evaluations > 0);
        assert_eq!(run.failed_energy_only_evaluations, 0);
        let synth_candidates = run.search.candidates.clone();
        let synth_best = run.search.best_search_pose.clone();
        let _summary = prepared
            .finish_nodes(
                grid.nodes(),
                run,
                "not-applicable",
                TotalClock::Phases,
                RefineDirectMode::None,
            )
            .unwrap();

        let manifest = fs::read_to_string(out_dir.join("manifest.json")).unwrap();
        assert!(manifest.contains("\"search_strategy\": \"lga@1\""));
        assert!(manifest.contains(&format!(
            "\"energy_only_evaluations\": {}",
            acc.total_energy_only_evaluations
        )));
        let expected_local_solves =
            (acc.init_attempts + acc.proposals_attempted) - acc.total_energy_only_evaluations;
        let expected_converged = expected_local_solves
            - acc.proposals_truncated_local
            - acc.proposals_rejected_local_failure;
        assert!(manifest.contains(&format!("\"total_local_solves\": {expected_local_solves}")));
        assert!(manifest.contains(&format!("\"converged_local_solves\": {expected_converged}")));
        assert!(manifest.contains(&format!(
            "\"truncated_local_solves\": {}",
            acc.proposals_truncated_local
        )));
        assert!(manifest.contains(&format!(
            "\"failed_local_solves\": {}",
            acc.proposals_rejected_local_failure
        )));
        assert!(manifest.contains("\"rmsd_metric_name\": \"direct-atom-order-rmsd\""));
        assert!(manifest.contains("\"rmsd_metric_exact\": true"));
        assert!(manifest.contains("\"rmsd_automorphism_count\": 1"));
        assert!(!manifest.contains("\"rmsd_symmetry_fallback\""));
        assert!(manifest.contains("\"mc_steps_per_chain\": 4,"));
        assert!(manifest.contains("\"mc_proposals_requested\": 8"));
        assert!(manifest.contains("\"exhaustiveness\": 2"));
        assert!(manifest.contains("\"requested_mc_steps\": 4"));
        assert!(manifest.contains("\"generations\": 4"));

        // Verify --exhaustiveness 1 --mc-steps 8 (16 offspring, 8 generations) stays
        // strictly distinct from --exhaustiveness 2 --mc-steps 4 (8 offspring, 4 generations)
        // in effort, configuration, and config_sha256.
        let mut cfg_1_8 = cfg.clone();
        cfg_1_8.exhaustiveness = 1;
        cfg_1_8.mc_steps = BudgetValue::Explicit(8);
        let out_1_8 = out_dir.join("lga_1_8");
        fs::create_dir_all(&out_1_8).unwrap();
        cfg_1_8.out_dir = out_1_8.to_string_lossy().into_owned();
        let prep_1_8 = PreparedDock::prepare(&cfg_1_8).unwrap();
        let run_1_8 = prep_1_8.search(&grid, None, grid.charge).unwrap();
        prep_1_8
            .finish_nodes(
                grid.nodes(),
                run_1_8,
                "not-applicable",
                TotalClock::Phases,
                RefineDirectMode::None,
            )
            .unwrap();
        let manifest_1_8 = fs::read_to_string(out_1_8.join("manifest.json")).unwrap();
        assert!(manifest_1_8.contains("\"mc_steps_per_chain\": 8,"));
        assert!(manifest_1_8.contains("\"mc_proposals_requested\": 16"));
        assert!(manifest_1_8.contains("\"exhaustiveness\": 1"));
        assert!(manifest_1_8.contains("\"requested_mc_steps\": 8"));
        assert!(manifest_1_8.contains("\"generations\": 8"));
        let sha_2_4 = manifest
            .lines()
            .find(|l| l.contains("\"config_sha256\""))
            .unwrap()
            .trim();
        let sha_1_8 = manifest_1_8
            .lines()
            .find(|l| l.contains("\"config_sha256\""))
            .unwrap()
            .trim();
        assert_ne!(sha_2_4, sha_1_8);

        // Verify that a failed energy-only evaluation (LGA evaluate_batch) does NOT
        // pollute failed_local_solves (4 truncated local solves + 1 failed energy-only =
        // total_local_solves 4, truncated 4, failed 0, converged 0).
        let synth_out_dir = out_dir.join("synth_failed_energy_only");
        fs::create_dir_all(&synth_out_dir).unwrap();
        let synth_prepared =
            prepared.clone_for_seed(43, synth_out_dir.to_string_lossy().into_owned());
        let synth_run = SearchRun {
            cooperative: None,
            search: McSearchResult {
                candidates: synth_candidates,
                best_search_pose: synth_best,
                stop_reason: SearchStopReason::Completed,
                accounting: SearchAccounting {
                    chains_requested: 2,
                    chains_initialized: 2,
                    init_attempts: 2,
                    proposals_attempted: 3,
                    proposals_rejected_local_failure: 1,
                    proposals_truncated_local: 4,
                    total_joint_evaluations: 32,
                    total_energy_only_evaluations: 1,
                    ..SearchAccounting::default()
                },
            },
            failed_energy_only_evaluations: 1,
            search_ms: 1.0,
            cuda: None,
            charge: GridCharge::default(),
        };
        synth_prepared
            .finish_nodes(
                grid.nodes(),
                synth_run,
                "not-applicable",
                TotalClock::Phases,
                RefineDirectMode::None,
            )
            .unwrap();
        let synth_manifest = fs::read_to_string(synth_out_dir.join("manifest.json")).unwrap();
        assert!(synth_manifest.contains("\"energy_only_evaluations\": 1"));
        assert!(synth_manifest.contains("\"total_local_solves\": 4"));
        assert!(synth_manifest.contains("\"truncated_local_solves\": 4"));
        assert!(synth_manifest.contains("\"failed_local_solves\": 0"));
        assert!(synth_manifest.contains("\"converged_local_solves\": 0"));
        assert!(synth_manifest.contains("\"feasible_candidates_observed\": 4"));
    }
}
