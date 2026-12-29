//! Steric search × hard-reference bank 4-cell factorial controller (T08, #126).
//!
//! Compares four no-swap cells under matched slot quotas, a common two-thirds
//! exploration checkpoint, identical fresh-restart streams, and a 15% terminal
//! hard-reference reserve:
//! - `HardFresh` (`H0`): all slots evaluate `λ = 1.0`; four hard slots restart fresh.
//! - `HardBank` (`H1`): all slots evaluate `λ = 1.0`; two slots restart fresh, two from the hard bank.
//! - `StericFresh` (`S0`): slots evaluate `λ in [1.0, 0.8, 0.6, 0.4]` with 0 swaps; four hard slots restart fresh.
//! - `StericBank` (`S1`): steric slots with 0 swaps; two hard slots restart fresh, two from the hard bank.
//!
//! The separate `steric-cooperative-v1` policy reuses S1 but spends up to half
//! the hard-reference reserve at the checkpoint, feeding promoted soft poses
//! into the common hard bank before restarting hard walkers. Historical T08
//! cells keep their terminal-only promotion schedule.

mod exchange;
mod lineage;
pub mod resident;

use super::replica::{reference_reserve_v2, SLOTS, WIDTH};
use super::{
    derive_domain_rng, derive_stream_rng, extract_heavy_coords, mutate_pose, sample_initial_pose,
    sample_initial_pose_with_torsions, select_move, update_best_pose, CandidatePose,
    CountedBatchSearchError, CountedLocalOptResult, CountedMcSearchResult, LocalOptWork,
    McSearchResult, PoseEnergy, PoseSearchEvaluator, RngPhase, SearchAccounting, SearchConfig,
    SearchError, SearchStopReason,
};
use crate::csa::{BankDecision, CsaBank};
use crate::rmsd::{
    cluster_top_k_with_support, rmsd_is_below, DiversePoseCandidate, DEFAULT_RMSD_CUTOFF_ANGSTROM,
};
use fd_core::Pose;
use lineage::LineageTracker;
pub use lineage::{HardLineage, LineageEvent, LineageSource};
use std::sync::atomic::{AtomicBool, Ordering};

/// Fixed search-bank parameters shared with cooperative run receipts.
pub const BANK_CAPACITY: usize = 16;
pub const BANK_CUTOFF_ANGSTROM: f64 = 2.0;
const SOFT_EPOCH_INTERVAL: usize = 8;
/// Restart recipients in RNG order. Bank cells try donors after the fresh prefix.
pub const RECIPIENT_SLOTS: [usize; 4] = [0, 4, 8, 12];
pub const FRESH_PREFIX: usize = 2;
pub const CHECKPOINT_FRACTION: [usize; 2] = [2, 3];
const CHECKPOINT_FRESH_DOMAIN: u64 = u64::from_be_bytes(*b"CHKFRSH1");

/// Fixed integer epoch partition: the 15% promotion reserve, then an exact
/// quotient/remainder split of the rest over `SLOTS`, each slot split into a
/// floor-two-thirds prefix and its suffix. Conserves `total` exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpochBudget {
    promotion: usize,
    base: usize,
    rem: usize,
}

impl EpochBudget {
    pub const fn new(total: usize) -> Self {
        let promotion = reference_reserve_v2(total);
        let exploration = total - promotion;
        Self {
            promotion,
            base: exploration / SLOTS,
            rem: exploration % SLOTS,
        }
    }

    pub const fn promotion(self) -> usize {
        self.promotion
    }

    /// `(prefix, suffix)` quota of `slot`, or `None` unless `slot < SLOTS`.
    pub const fn slot_quota(self, slot: usize) -> Option<(usize, usize)> {
        if slot >= SLOTS {
            return None;
        }
        let t = self.base + (slot < self.rem) as usize;
        let [num, den] = CHECKPOINT_FRACTION;
        let prefix = t / den * num + t % den * num / den;
        Some((prefix, t - prefix))
    }
}

/// Fixed, opt-in CPU reference policy; no replica swaps or adaptive lambdas.
pub const STERIC_COOPERATIVE_V1: &str = "steric-cooperative-v1";

/// Experimental cell in the 2×2 steric-search × hard-bank factorial (#126).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StericBankCell {
    HardFresh,
    HardBank,
    StericFresh,
    StericBank,
}

impl StericBankCell {
    pub const fn is_steric(self) -> bool {
        matches!(self, Self::StericFresh | Self::StericBank)
    }

    pub const fn uses_bank(self) -> bool {
        matches!(self, Self::HardBank | Self::StericBank)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::HardFresh => "factorial-h0-hard-fresh",
            Self::HardBank => "factorial-h1-hard-bank",
            Self::StericFresh => "factorial-s0-steric-fresh",
            Self::StericBank => "factorial-s1-steric-bank",
        }
    }
}

/// Exact counters and checkpoint diagnostics from `run_steric_bank_factorial`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StericBankDiagnostics {
    pub cell: StericBankCell,
    /// True only for the separate cooperative policy, never the four T08 cells.
    pub cooperative: bool,
    pub checkpoint_promotion_work: LocalOptWork,
    pub checkpoint_soft_promotions_qualified: usize,
    pub checkpoint_evals: usize,
    pub bank_size_at_checkpoint: usize,
    pub bank_restarts_applied: usize,
    pub bank_underfill: usize,
    pub fresh_restarts_applied: usize,
    pub soft_promotions_attempted: usize,
    pub soft_promotions_qualified: usize,
    /// Zero for v1 and all factorial controls.
    pub exchange_interval: usize,
    /// Skipped exchange edges for stalled RE/8 or skipped donor slots for CH16.
    /// Skips cost no evaluations.
    pub progress_skips: Option<usize>,
    /// Subset of fresh-slot restarts in the experimental crossover policy only.
    pub crossover: Option<CrossoverWork>,
    pub cross_joint_evaluations: usize,
    pub cross_invalid_outcomes: usize,
    pub exchange_attempts: usize,
    pub exchange_accepts: usize,
    pub promotion_budget: usize,
    pub search_work: LocalOptWork,
    pub promotion_work: LocalOptWork,
    pub detail: StericWork,
}

/// Non-overlapping exploration charges and outcomes across all local solves.
/// Failed solves include hard promotions. Their evaluations already count
/// toward the joint total across exploration and promotion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StericWork {
    pub initialization: LocalOptWork,
    pub mutation: LocalOptWork,
    pub fresh_restart: LocalOptWork,
    pub failed: LocalOptWork,
    pub solves: usize,
    pub failed_solves: usize,
    pub truncated_solves: usize,
    pub fresh_restarts_installed: usize,
    /// Distinguish research policies even when no donation is installed.
    pub island_mode: Option<IslandMode>,
    /// One-based bank energy rank installed into island slot 12, if any.
    pub island_second_rank: Option<usize>,
    /// CH39 suffix after optional redistribution, ordered by hard slot.
    pub hard_suffix: Option<[usize; 4]>,
    /// CH53: completed exchange sweeps following gaps of 4, 8 or 16 rounds.
    pub feedback_sweeps: Option<[usize; 3]>,
    /// Infeasible or invalid fresh poses counted in the legacy MC rejection total.
    pub fresh_restarts_rejected: usize,
    pub fresh_restarts_failed_local: usize,
    pub checkpoint_promotions_attempted: usize,
    pub bank_insertions: usize,
    pub bank_replacements: usize,
    pub hard_archive_entries: usize,
}

/// CandidatePose deliberately excludes solver-only fields. Keep the
/// gradient norm for the at most sixteen possible checkpoint donors.
/// A single CSA offer appends or replaces one member without reordering.
struct HardBank {
    csa: CsaBank,
    gradients: [(u64, f64); BANK_CAPACITY],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrossoverWork {
    /// None selects all torsions. Some(0) means no proper subtree is possible.
    pub fragment_mask: Option<u64>,
    /// When enabled, hard restart slots showing recent progress are preserved.
    pub restart_skips: Option<usize>,
    pub attempted: usize,
    pub installed: usize,
    pub evaluations: usize,
}

impl StericWork {
    /// Every returned local solve has one class, even if its solver status
    /// indicated a usable truncated result but its coordinates were invalid.
    fn finish(
        &mut self,
        receipt: CountedLocalOptResult,
        denied: bool,
        acct: &mut SearchAccounting,
        next_id: &mut u64,
        convert: impl FnOnce(super::LocalOptOutcome, u64) -> Option<CandidatePose>,
    ) -> Option<CandidatePose> {
        self.solves += 1;
        acct.cancelled |= denied;
        if !denied {
            if let Ok(outcome) = receipt.result {
                acct.total_local_iterations += outcome.iterations;
                let cid = *next_id;
                *next_id += 1;
                if let Some(cand) = convert(outcome, cid) {
                    self.truncated_solves += usize::from(cand.local_truncated);
                    return Some(cand);
                }
            }
        }
        self.failed_solves += 1;
        charge_work(&mut self.failed, receipt.work);
        None
    }

    fn offer(
        &mut self,
        bank: &mut HardBank,
        candidate: &CandidatePose,
        gradient_norm: Option<f64>,
    ) -> Result<(), SearchError> {
        match bank.csa.offer_borrowed(candidate, BANK_CUTOFF_ANGSTROM)? {
            BankDecision::Inserted => self.bank_insertions += 1,
            BankDecision::ReplacedNearest { .. } | BankDecision::ReplacedWorst => {
                self.bank_replacements += 1;
            }
            BankDecision::Rejected => return Ok(()),
        }
        let Some(gradient_norm) = gradient_norm else {
            return Ok(());
        };
        let id = candidate.candidate_id;
        let i = bank
            .csa
            .members()
            .iter()
            .position(|member| member.candidate_id == id)
            .ok_or(SearchError::EvaluatorMismatch(
                "missing accepted hard candidate",
            ))?;
        bank.gradients[i] = (id, gradient_norm);
        Ok(())
    }
}

#[derive(Clone)]
struct SlotWalker {
    initialized: bool,
    pose: Pose,
    energy: PoseEnergy,
    remaining_prefix: usize,
    remaining_suffix: usize,
    proposals_run: usize,
    progress: Progress,
}

#[derive(Clone, Copy)]
struct Progress {
    best: f64,
    stale: usize,
}

impl Progress {
    fn new(best: f64) -> Self {
        Self { best, stale: 0 }
    }

    fn accepted(&mut self, energy: f64) {
        if energy < self.best - 1e-6 {
            *self = Self::new(energy);
        }
    }

    fn stalled(self) -> bool {
        self.stale >= 4
    }
}

struct QueuedSoftPose {
    epoch: usize,
    proposal_index: usize,
    id: u64,
    pose: Pose,
    energy: f64,
    heavy_coords: Vec<fd_core::Vec3>,
}

impl QueuedSoftPose {
    fn cmp_energy(&self, other: &Self) -> std::cmp::Ordering {
        self.energy
            .total_cmp(&other.energy)
            .then_with(|| self.id.cmp(&other.id))
    }
}

fn bank_energy_order(a: &CandidatePose, b: &CandidatePose) -> std::cmp::Ordering {
    (a.energy.search_objective + 0.0)
        .total_cmp(&(b.energy.search_objective + 0.0))
        .then_with(|| a.tie_break_key().cmp(&b.tie_break_key()))
}

fn stage_soft_candidate(
    pending: &mut Vec<QueuedSoftPose>,
    config: &SearchConfig,
    cand: QueuedSoftPose,
) -> Result<(), SearchError> {
    let start = pending
        .iter()
        .rposition(|c| c.epoch != cand.epoch)
        .map_or(0, |i| i + 1);
    pending.push(cand);
    pending[start..].sort_by(QueuedSoftPose::cmp_energy);
    // The two slots hold the epoch minimum and the first distinct runner-up.
    // A new minimum can suppress both of the previous representatives.
    for i in start + 1..pending.len() {
        if !rmsd_is_below(
            &pending[i].heavy_coords,
            &pending[start].heavy_coords,
            &config.rmsd_metric,
            config.archive_rmsd_cutoff,
        )? {
            pending.swap(start + 1, i);
            pending.truncate(start + 2);
            return Ok(());
        }
    }
    pending.truncate(start + 1);
    Ok(())
}

fn charge_work(dst: &mut LocalOptWork, add: LocalOptWork) {
    dst.joint_evaluations = dst.joint_evaluations.saturating_add(add.joint_evaluations);
    dst.energy_only_evaluations = dst
        .energy_only_evaluations
        .saturating_add(add.energy_only_evaluations);
    dst.other_evaluations = dst.other_evaluations.saturating_add(add.other_evaluations);
}

fn outcome_to_candidate(
    outcome: super::LocalOptOutcome,
    slot: usize,
    proposal_index: usize,
    candidate_id: u64,
    heavy_indices: &[usize],
    search: &SearchConfig,
) -> Option<CandidatePose> {
    if !outcome.termination.is_eligible() || !outcome.energy.is_finite() {
        return None;
    }
    let heavy = extract_heavy_coords(&outcome.atom_coords, heavy_indices).ok()?;
    let violation = search.search_box.max_violation(&heavy);
    let feasible = violation <= search.search_box.feasibility_tolerance_angstrom;
    Some(CandidatePose {
        candidate_id,
        chain_id: slot,
        proposal_index,
        pose: outcome.pose,
        energy: outcome.energy,
        heavy_coords: heavy,
        atom_coords: outcome.atom_coords,
        local_termination: outcome.termination,
        local_truncated: outcome.termination.is_truncated(),
        local_evaluations: outcome.evaluations,
        local_iterations: outcome.iterations,
        max_box_violation_angstrom: violation,
        feasible,
    })
}

#[derive(Default)]
struct OutstandingSolve {
    unresolved: usize,
    indeterminate: bool,
}

fn optimize_slot(
    evaluator: &dyn PoseSearchEvaluator,
    pose: &Pose,
    config: &super::LocalOptConfig,
    budget: usize,
    work_acc: &mut LocalOptWork,
    outstanding: &mut OutstandingSolve,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<(CountedLocalOptResult, usize, bool), SearchError> {
    let (mut outcomes, spent) = optimize_reserved(
        evaluator,
        std::slice::from_ref(pose),
        config,
        budget,
        work_acc,
        outstanding,
    )?;
    let receipt = outcomes.pop().expect("one receipt");
    let cancelled = receipt.evaluation_denied() || is_cancelled();
    Ok((receipt, spent, cancelled))
}

/// Resolve every issued solve before inspecting any candidate. In particular,
/// a failed lane must not hide known work from later lanes of the same launch.
fn optimize_reserved(
    evaluator: &dyn PoseSearchEvaluator,
    starts: &[Pose],
    config: &super::LocalOptConfig,
    budget: usize,
    work_acc: &mut LocalOptWork,
    outstanding: &mut OutstandingSolve,
) -> Result<(Vec<CountedLocalOptResult>, usize), SearchError> {
    if starts.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let bounds = [budget; SLOTS];
    let limits = bounds
        .get(..starts.len())
        .ok_or(SearchError::InvalidConfig(
            "hard solve batch exceeds walker count",
        ))?;
    outstanding.unresolved = budget
        .checked_mul(starts.len())
        .ok_or(SearchError::InvalidConfig("solve reservation overflow"))?;
    let outcomes = evaluator.optimize_batch_counted(starts, config, limits)?;
    if outcomes.len() != starts.len() {
        return Err(SearchError::EvaluatorMismatch(
            "factorial local solve returned wrong receipt count",
        ));
    }
    *outstanding = OutstandingSolve::default();
    let mut spent = 0;
    let mut error = None;
    for receipt in &outcomes {
        charge_work(work_acc, receipt.work);
        let actual = receipt.work.checked_total();
        if let Some(n) = actual.filter(|&n| n <= budget) {
            // Each validated charge is bounded by its checked reservation.
            spent += n;
        } else {
            error.get_or_insert(SearchError::EvaluatorMismatch(
                "factorial local solve exceeded reservation",
            ));
        }
        if receipt.is_indeterminate() {
            outstanding.indeterminate = true;
            outstanding.unresolved += budget.saturating_sub(actual.unwrap_or(usize::MAX));
            error.get_or_insert_with(|| {
                receipt
                    .result
                    .as_ref()
                    .err()
                    .cloned()
                    .unwrap_or(SearchError::EvaluatorMismatch("indeterminate local solve"))
            });
        }
    }
    match error {
        Some(err) => Err(err),
        None => Ok((outcomes, spent)),
    }
}

/// Run one cell of the no-swap 2×2 steric-search × hard-bank factorial (#126).
pub fn run_steric_bank_factorial(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    cell: StericBankCell,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_steric_bank_factorial_with_observer(
        evaluators,
        promotion,
        search,
        cell,
        geometry_valid,
        &|_| {},
        cancel,
    )
}

/// Observe every geometry-qualified hard archive admission before native clustering.
pub fn run_steric_bank_factorial_with_observer(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    cell: StericBankCell,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose),
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_steric_bank_policy(
        evaluators,
        promotion,
        search,
        BankPolicy::Factorial(cell),
        geometry_valid,
        observe_hard,
        &mut LineageTracker::off(),
        cancel,
        None,
    )
}

/// Run the selected two-epoch cooperative steric search with the existing
/// 16-slot CPU controller. Evaluator order is [1.0, 0.8, 0.6, 0.4]; promotion
/// must use the same hard objective and geometry as evaluator zero.
/// The total evaluation cap is shared by exploration and all promotions.
/// This reference API does not imply CUDA-resident support.
pub fn run_steric_cooperative(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_steric_bank_policy(
        evaluators,
        promotion,
        search,
        BankPolicy::Cooperative,
        geometry_valid,
        &|_| {},
        &mut LineageTracker::off(),
        cancel,
        None,
    )
}

/// Like [`run_steric_cooperative`], observing the ancestry of every eligible hard
/// candidate before clustering and before the Metropolis decision. Observe
/// with a passive callback. A parent may be a queued soft pose or an accepted
/// state that was ineligible for output. Bind IDs to this task and run.
/// Emission does not guarantee final selection or successful run completion.
pub fn run_steric_cooperative_with_lineage(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose, &HardLineage),
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_steric_bank_policy(
        evaluators,
        promotion,
        search,
        BankPolicy::Cooperative,
        geometry_valid,
        &|_| {},
        &mut LineageTracker::new(search, observe_hard),
        cancel,
        None,
    )
}

/// CPU research arm only. Cross evaluations change walker state, never the
/// hard archive directly. No lineage trace: walkers can change source slots.
pub fn run_steric_cooperative_re(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    interval: std::num::NonZeroUsize,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose),
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_steric_bank_policy(
        evaluators,
        promotion,
        search,
        BankPolicy::Fixed(interval),
        geometry_valid,
        observe_hard,
        &mut LineageTracker::off(),
        cancel,
        None,
    )
}

// A factorial cell cannot accidentally enable cooperative promotion or exchange.
enum BankPolicy<'a> {
    Factorial(StericBankCell),
    Islands(IslandMode),
    Cooperative,
    Fixed(std::num::NonZeroUsize),
    Stalled8,
    Feedback8,
    Crossover8(CrossoverMode<'a>),
}

/// CPU controls with four hard and twelve soft walkers, no replica swaps.
/// Early variants may spend half the hard promotion reserve before donation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IslandMode {
    /// All walkers continue through the checkpoint.
    Ch14,
    /// Install the two best hard bank poses in slots 8 and 12, respectively.
    Ch15,
    /// Same donor assignments as CH15, restricted to stalled recipients.
    /// A stall means four attempts without improving the best accepted
    /// objective by more than 1e-6.
    Ch16,
    /// Choose the second donor by distance to the best among four hard elites.
    Novelty,
    /// Admit checkpoint-promoted soft walkers to the hard donor bank.
    Early,
    /// Combine early promotion and distance-based second donor selection.
    EarlyNovelty,
    /// CH39: no restart, move half of one stale slot's suffix to each improving peer.
    Adaptive,
}

/// Match the worst stalled hard slots to the best recently improving hard
/// slots once each. The prefix is unchanged, and no failed initialization,
/// soft slot, or previously spent call can fund a transfer. Four proposals
/// are required so a short prefix cannot be mistaken for improvement.
fn rebalance_suffix(mut quotas: [usize; 4], progress: [Option<Progress>; 4]) -> [usize; 4] {
    let mut ranked = [0, 1, 2, 3];
    let best = |i: usize| progress[i].map_or(f64::INFINITY, |p| p.best);
    ranked.sort_unstable_by(|&a, &b| best(a).total_cmp(&best(b)).then(a.cmp(&b)));
    let stalled = ranked
        .iter()
        .rev()
        .copied()
        .filter(|&i| progress[i].is_some_and(Progress::stalled));
    let improving = ranked
        .iter()
        .copied()
        .filter(|&i| progress[i].is_some_and(|p| !p.stalled()));
    for (from, to) in stalled.zip(improving) {
        let give = quotas[from] / 2;
        // Sum is bounded by the already validated exploration cap.
        quotas[from] -= give;
        quotas[to] += give;
    }
    quotas
}

// The list is energy ordered. Equal distances retain the cheaper donor. No
// reference ligand, terminal information, or lower-ranked member is consulted.
fn novel_donor(
    sorted: &[(usize, &CandidatePose)],
    metric: &crate::rmsd::RmsdMetric,
) -> Result<usize, SearchError> {
    let mut rank = 1;
    let mut distance = -1.;
    for (i, (_, candidate)) in sorted.iter().take(4).enumerate().skip(1) {
        let d =
            crate::rmsd::compute_rmsd(&sorted[0].1.heavy_coords, &candidate.heavy_coords, metric)?
                .rmsd_angstrom;
        if d > distance {
            distance = d;
            rank = i;
        }
    }
    Ok(rank)
}

/// Run a matched island control with the evaluator order and hard geometry
/// contract of [`run_steric_cooperative`]. Only initialized recipients with
/// suffix quota can receive a donor. Missing donors leave walkers in place.
/// Bind the mode to the run receipt: all three use the StericBank cell.
pub fn run_steric_islands(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    mode: IslandMode,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose),
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_steric_bank_policy(
        evaluators,
        promotion,
        search,
        BankPolicy::Islands(mode),
        geometry_valid,
        observe_hard,
        &mut LineageTracker::off(),
        cancel,
        None,
    )
}

/// Single-factor controls relative to the whole-vector crossover arm.
#[derive(Clone, Copy)]
pub enum CrossoverMode<'a> {
    Whole,
    Fragment(&'a fd_core::MolecularKinematics),
    /// CH40: balance the cut by prepared moving heavy atoms, not joint count.
    HeavyFragment(&'a fd_core::MolecularKinematics),
    /// CH50+54: replace only a distal subtree of a bank parent with random
    /// fresh torsions per slot, retaining the parent rigid frame and other
    /// torsions.
    PartialRestart(&'a fd_core::MolecularKinematics),
    StalledRestarts,
}

// Parent indices precede their descendants, but sibling branches may interleave.
// Select the most balanced proper subtree, breaking ties by prepared joint order.
fn fragment_mask(parents: &[u32]) -> Option<u64> {
    ranked_fragment(parents, |_, mask| {
        parents.len().abs_diff(2 * mask.count_ones() as usize)
    })
}

fn ranked_fragment(parents: &[u32], cost: impl Fn(usize, u64) -> usize) -> Option<u64> {
    let n = parents.len();
    if n > 64 {
        return None;
    }
    let mut masks = [0u64; 64];
    for (i, &p) in parents.iter().enumerate().rev() {
        masks[i] |= 1u64 << i;
        let p = p as usize;
        if p < i {
            masks[p] |= masks[i];
        } else if p != n {
            return None;
        }
    }
    Some(
        masks[..n]
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, m)| (m.count_ones() as usize) < n)
            .min_by_key(|&(i, m)| cost(i, m))
            .map(|(_, m)| m)
            .unwrap_or(0),
    )
}

fn reciprocal_children(a: &Pose, b: &Pose, mask: Option<u64>) -> Option<[Pose; 2]> {
    if let Some(mask) = mask {
        let (mut x, mut y) = (a.clone(), b.clone());
        for (i, (u, v)) in x.torsions.iter_mut().zip(&mut y.torsions).enumerate() {
            if mask & (1u64 << i) != 0 {
                std::mem::swap(u, v);
            }
        }
        (x.torsions != a.torsions).then_some([x, y])
    } else {
        (a.torsions != b.torsions)
            .then(|| [crate::csa::crossover(a, b), crate::csa::crossover(b, a)])
    }
}

fn partial_restart_child(parent: &Pose, fresh: &Pose, mask: u64) -> Option<Pose> {
    if mask == 0 {
        return None;
    }
    let mut child = parent.clone();
    for (i, (dst, &src)) in child.torsions.iter_mut().zip(&fresh.torsions).enumerate() {
        if mask & (1u64 << i) != 0 {
            *dst = src;
        }
    }
    (child.torsions != parent.torsions).then_some(child)
}

/// RE/8 with reciprocal CSA children instead of the two fresh checkpoint starts.
/// Children always pay for a hard local solve out of the receiving slot's quota.
pub fn run_steric_cooperative_crossover_re8(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose),
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_crossover_ablation(
        evaluators,
        promotion,
        search,
        CrossoverMode::Whole,
        geometry_valid,
        observe_hard,
        cancel,
    )
}

/// Run a controlled variation of the RE/8 CSA checkpoint.
pub fn run_crossover_ablation(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    mode: CrossoverMode<'_>,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose),
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_steric_bank_policy(
        evaluators,
        promotion,
        search,
        BankPolicy::Crossover8(mode),
        geometry_valid,
        observe_hard,
        &mut LineageTracker::off(),
        cancel,
        None,
    )
}

/// RE/8 ablation: only attempt an eligible edge after four proposals without
/// a new best accepted objective at its harder endpoint. Not an equilibrium sampler.
pub fn run_steric_cooperative_stalled_re8(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose),
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_steric_bank_policy(
        evaluators,
        promotion,
        search,
        BankPolicy::Stalled8,
        geometry_valid,
        observe_hard,
        &mut LineageTracker::off(),
        cancel,
        None,
    )
}

/// CPU-only feedback controller. Adjust the proposal gap, never lambdas,
/// temperature, quotas, stream identities or the acceptance formula.
pub fn run_feedback_re8(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose),
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_steric_bank_policy(
        evaluators,
        promotion,
        search,
        BankPolicy::Feedback8,
        geometry_valid,
        observe_hard,
        &mut LineageTracker::off(),
        cancel,
        None,
    )
}

fn feedback_gap(attempts: usize, accepts: usize) -> usize {
    // A sweep has at most eight disjoint pairs. Avoid extrapolating from tails.
    if attempts < 4 {
        8
    } else if 4 * accepts <= attempts {
        16
    } else if 4 * accepts >= 3 * attempts {
        4
    } else {
        8
    }
}

#[allow(clippy::too_many_arguments)]
fn run_steric_bank_policy(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    policy: BankPolicy<'_>,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose),
    lineage: &mut LineageTracker<'_>,
    cancel: Option<&AtomicBool>,
    explorer: Option<&mut dyn resident::ResidentExplorer>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    debug_assert!(
        (!lineage.active() && explorer.is_none())
            || matches!(policy, BankPolicy::Cooperative)
            || (!lineage.active()
                && matches!(
                    policy,
                    BankPolicy::Fixed(_) | BankPolicy::Crossover8(CrossoverMode::Whole)
                ))
    );
    let (cell, cooperative, exchange_interval, progress_skips) = match policy {
        BankPolicy::Factorial(cell) => (cell, false, 0, None),
        BankPolicy::Islands(mode) => (
            StericBankCell::StericBank,
            matches!(mode, IslandMode::Early | IslandMode::EarlyNovelty),
            0,
            (mode == IslandMode::Ch16).then_some(0),
        ),
        BankPolicy::Cooperative => (StericBankCell::StericBank, true, 0, None),
        BankPolicy::Fixed(n) => (StericBankCell::StericBank, true, n.get(), None),
        BankPolicy::Feedback8 => (StericBankCell::StericBank, true, 8, None),
        BankPolicy::Stalled8 => (StericBankCell::StericBank, true, 8, Some(0)),
        BankPolicy::Crossover8(_) => (StericBankCell::StericBank, true, 8, None),
    };
    let fail_early = |err: SearchError| CountedBatchSearchError {
        error: err,
        task_work: vec![LocalOptWork::default()],
        task_unresolved_evaluations: vec![0],
        task_indeterminate_evaluations: vec![false],
    };
    if let Err(err) = search.validate() {
        return Err(fail_early(err));
    }
    if exchange_interval != 0 && search.temperature_energy <= 0.0 {
        return Err(fail_early(SearchError::InvalidConfig(
            "steric exchange requires positive temperature",
        )));
    }
    if search.num_chains != SLOTS {
        return Err(fail_early(SearchError::InvalidConfig(
            "steric bank factorial requires 16 slots (4 ladders × 4 slots)",
        )));
    }
    let Some(total_cap) = search.max_total_evaluations else {
        return Err(fail_early(SearchError::InvalidConfig(
            "steric bank factorial requires a fixed max_total_evaluations cap",
        )));
    };
    let reference = evaluators[0];
    let torsions = reference.active_torsions();
    let heavy = reference.heavy_atom_indices();
    if heavy.is_empty() {
        return Err(fail_early(SearchError::EvaluatorMismatch(
            "evaluator must expose at least one heavy atom",
        )));
    }
    if evaluators
        .into_iter()
        .chain([promotion])
        .any(|e| e.active_torsions() != torsions || e.heavy_atom_indices() != heavy)
    {
        return Err(fail_early(SearchError::InvalidConfig(
            "factorial evaluators must share the same ligand layout",
        )));
    }
    if let Err(err) = search.validate_initial_poses(SLOTS, torsions) {
        return Err(fail_early(err));
    }

    let epoch = EpochBudget::new(total_cap);
    let promotion_budget = epoch.promotion();

    let mut diag = StericBankDiagnostics {
        cell,
        cooperative,
        checkpoint_promotion_work: LocalOptWork::default(),
        checkpoint_soft_promotions_qualified: 0,
        checkpoint_evals: 0,
        bank_size_at_checkpoint: 0,
        bank_restarts_applied: 0,
        bank_underfill: 0,
        fresh_restarts_applied: 0,
        soft_promotions_attempted: 0,
        soft_promotions_qualified: 0,
        exchange_interval,
        progress_skips,
        crossover: if let BankPolicy::Crossover8(mode) = policy {
            let mut work = CrossoverWork::default();
            match mode {
                CrossoverMode::Whole => (),
                CrossoverMode::StalledRestarts => work.restart_skips = Some(0),
                CrossoverMode::Fragment(kin)
                | CrossoverMode::HeavyFragment(kin)
                | CrossoverMode::PartialRestart(kin) => {
                    work.fragment_mask = kin
                        .fragment_tree_indices()
                        .filter(|(p, _)| p.len() == torsions)
                        .and_then(|(p, _)| {
                            if matches!(
                                mode,
                                CrossoverMode::Fragment(_) | CrossoverMode::PartialRestart(_)
                            ) {
                                return fragment_mask(p);
                            }
                            if heavy
                                .iter()
                                .any(|&atom| atom >= kin.reference_coords().len())
                            {
                                return None;
                            }
                            ranked_fragment(p, |i, _| {
                                let joint = &kin.joints()[i];
                                let moved = heavy
                                    .iter()
                                    .filter(|&&a| joint.moving_atoms.contains(&a))
                                    .count();
                                heavy.len().abs_diff(2 * moved)
                            })
                        });
                    if work.fragment_mask.is_none() {
                        return Err(fail_early(SearchError::EvaluatorMismatch(
                            "CSA fragment needs matching prepared torsion tree",
                        )));
                    }
                }
            }
            Some(work)
        } else {
            None
        },
        cross_joint_evaluations: 0,
        cross_invalid_outcomes: 0,
        exchange_attempts: 0,
        exchange_accepts: 0,
        promotion_budget,
        search_work: LocalOptWork::default(),
        promotion_work: LocalOptWork::default(),
        detail: StericWork {
            feedback_sweeps: matches!(policy, BankPolicy::Feedback8).then_some([0; 3]),
            island_mode: match policy {
                BankPolicy::Islands(mode) => Some(mode),
                _ => None,
            },
            ..Default::default()
        },
    };

    let mut acct = SearchAccounting {
        chains_requested: SLOTS,
        ..SearchAccounting::default()
    };

    let partial_restart = matches!(
        policy,
        BankPolicy::Crossover8(CrossoverMode::PartialRestart(_))
    );
    let mut outstanding = OutstandingSolve::default();
    let res = run_factorial_inner(
        evaluators,
        promotion,
        search,
        diag.detail.island_mode,
        partial_restart,
        torsions,
        heavy,
        epoch,
        geometry_valid,
        observe_hard,
        lineage,
        &mut outstanding,
        cancel,
        &mut diag,
        &mut acct,
        explorer,
    );

    let total_work = LocalOptWork {
        joint_evaluations: diag
            .search_work
            .joint_evaluations
            .saturating_add(diag.promotion_work.joint_evaluations),
        energy_only_evaluations: diag
            .search_work
            .energy_only_evaluations
            .saturating_add(diag.promotion_work.energy_only_evaluations),
        other_evaluations: diag
            .search_work
            .other_evaluations
            .saturating_add(diag.promotion_work.other_evaluations),
    };

    match res {
        Ok(mut result) => {
            result.accounting.total_joint_evaluations = total_work.joint_evaluations;
            result.accounting.total_energy_only_evaluations = total_work.energy_only_evaluations;
            Ok((
                CountedMcSearchResult {
                    result,
                    work: total_work,
                },
                diag,
            ))
        }
        Err(error) => Err(CountedBatchSearchError {
            error,
            task_work: vec![total_work],
            task_unresolved_evaluations: vec![outstanding.unresolved],
            task_indeterminate_evaluations: vec![
                outstanding.indeterminate || outstanding.unresolved != 0,
            ],
        }),
    }
}

struct CandidatePools {
    hard_bank: HardBank,
    hard_archive: Vec<CandidatePose>,
    soft_pending: [Vec<QueuedSoftPose>; SLOTS],
    hard_refine_pending: [Vec<QueuedSoftPose>; SLOTS],
    best: Option<CandidatePose>,
}

impl CandidatePools {
    /// Observe a minimized proposal even if Metropolis rejects it. Keep its
    /// pose available to the walker, moving coordinate buffers into the archive.
    #[allow(clippy::too_many_arguments)]
    fn observe(
        &mut self,
        cand: CandidatePose,
        gradient_norm: Option<f64>,
        epoch: usize,
        prefix: bool,
        search: &SearchConfig,
        geometry_valid: &dyn Fn(&CandidatePose) -> bool,
        observe_hard: &dyn Fn(&CandidatePose),
        lineage: &LineageTracker<'_>,
        acct: &mut SearchAccounting,
        diag: &mut StericBankDiagnostics,
    ) -> Result<Pose, SearchError> {
        if !cand.feasible {
            acct.proposals_infeasible += 1;
            return Ok(cand.pose);
        }
        let slot = cand.chain_id;
        let donor = slot.is_multiple_of(WIDTH);
        let pending = if diag.cell.is_steric() && !donor {
            &mut self.soft_pending
        } else {
            if !geometry_valid(&cand) {
                return Ok(cand.pose);
            }
            if donor {
                update_best_pose(&mut self.best, &cand);
                observe_hard(&cand);
                let (event, group) = if cand.proposal_index == 0 {
                    (LineageEvent::Initialization, None)
                } else if prefix {
                    (LineageEvent::PrefixMc, Some(epoch))
                } else {
                    (LineageEvent::SuffixMc, Some(epoch))
                };
                lineage.emit(&cand, event, group, None);
                if prefix || diag.cooperative {
                    diag.detail
                        .offer(&mut self.hard_bank, &cand, gradient_norm)?;
                }
                self.hard_archive.push(CandidatePose {
                    pose: cand.pose.clone(),
                    ..cand
                });
                return Ok(cand.pose);
            }
            &mut self.hard_refine_pending
        };
        stage_soft_candidate(
            &mut pending[slot],
            search,
            QueuedSoftPose {
                epoch,
                proposal_index: cand.proposal_index,
                id: cand.candidate_id,
                pose: cand.pose.clone(),
                energy: cand.energy.search_objective,
                heavy_coords: cand.heavy_coords,
            },
        )?;
        Ok(cand.pose)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_factorial_inner(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    islands: Option<IslandMode>,
    partial_restart: bool,
    torsions: usize,
    heavy: &[usize],
    epoch: EpochBudget,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose),
    lineage: &mut LineageTracker<'_>,
    outstanding: &mut OutstandingSolve,
    cancel: Option<&AtomicBool>,
    diag: &mut StericBankDiagnostics,
    acct: &mut SearchAccounting,
    mut explorer: Option<&mut dyn resident::ResidentExplorer>,
) -> Result<McSearchResult, SearchError> {
    let cell = diag.cell;
    let is_cancelled = || cancel.is_some_and(|f| f.load(Ordering::Relaxed));
    let slot_eval = |slot: usize| -> &dyn PoseSearchEvaluator {
        if cell.is_steric() {
            evaluators[slot % WIDTH]
        } else {
            evaluators[0]
        }
    };

    let mut slots: Vec<SlotWalker> = (0..SLOTS)
        .map(|slot| {
            let (prefix, suffix) = epoch.slot_quota(slot).expect("slot < SLOTS");
            SlotWalker {
                initialized: false,
                pose: Pose::identity(torsions),
                energy: PoseEnergy::default(),
                remaining_prefix: prefix,
                remaining_suffix: suffix,
                proposals_run: 0,
                progress: Progress::new(f64::INFINITY),
            }
        })
        .collect();

    let mut pools = CandidatePools {
        hard_bank: HardBank {
            csa: CsaBank::new(BANK_CAPACITY, search.rmsd_metric.clone())?,
            gradients: [(0, 0.); BANK_CAPACITY],
        },
        hard_archive: Vec::new(),
        soft_pending: std::array::from_fn(|_| Vec::new()),
        hard_refine_pending: std::array::from_fn(|_| Vec::new()),
        best: None,
    };
    let mut next_id = 1;
    let resident = explorer.is_some();
    let mut device_round = 0;
    // Only independent resident solves can be grouped. A cancellation
    // token retains one-at-a-time promotion so it can stop between solves.
    let promotion_width = explorer.as_ref().map(|device| {
        if cancel.is_some() || !device.batch_promotions() {
            1
        } else {
            SLOTS
        }
    });

    if let Some(device) = explorer.as_deref_mut() {
        resident::run_epoch(
            device,
            None,
            search,
            torsions,
            heavy,
            geometry_valid,
            observe_hard,
            lineage,
            &is_cancelled,
            &mut slots,
            &mut pools,
            acct,
            diag,
            outstanding,
            &mut next_id,
            &mut device_round,
        )?;
    } else {
        // Stage 1: initialization (charges remaining_prefix).
        for retry in 0..=search.max_init_retries_per_chain {
            if acct.cancelled || is_cancelled() {
                acct.cancelled = true;
                break;
            }
            let mut any_needed = false;
            for (slot, sw) in slots.iter_mut().enumerate() {
                if sw.initialized || sw.remaining_prefix == 0 {
                    continue;
                }
                if is_cancelled() {
                    acct.cancelled = true;
                    break;
                }
                any_needed = true;
                acct.init_attempts += 1;
                let mut rng = derive_stream_rng(
                    search.seed,
                    search.ligand_identity_hash,
                    slot,
                    RngPhase::Initialization,
                    0,
                    retry,
                );
                let start = match &search.initial_poses {
                    Some(poses) => poses[slot].clone(),
                    None => sample_initial_pose_with_torsions(
                        &mut rng,
                        &search.search_box,
                        torsions,
                        search
                            .initial_torsions
                            .as_ref()
                            .map(|bank| bank[slot].as_slice()),
                    )?,
                };
                let budget = search.local_opt.max_evaluations.min(sw.remaining_prefix);
                let (receipt, spent, denied) = optimize_slot(
                    slot_eval(slot),
                    &start,
                    &search.local_opt,
                    budget,
                    &mut diag.search_work,
                    outstanding,
                    &is_cancelled,
                )?;
                charge_work(&mut diag.detail.initialization, receipt.work);
                sw.remaining_prefix -= spent;
                let Some(cand) =
                    diag.detail
                        .finish(receipt, denied, acct, &mut next_id, |outcome, cid| {
                            outcome_to_candidate(outcome, slot, 0, cid, heavy, search)
                        })
                else {
                    if denied {
                        break;
                    }
                    continue;
                };
                acct.proposals_truncated_local += usize::from(cand.local_truncated);
                lineage.install(slot, &cand, LineageSource::Independent);
                sw.initialized = true;
                sw.energy = cand.energy;
                sw.pose = pools.observe(
                    cand,
                    None,
                    0,
                    true,
                    search,
                    geometry_valid,
                    observe_hard,
                    lineage,
                    acct,
                    diag,
                )?;
            }
            if !any_needed || slots.iter().all(|s| s.initialized) {
                break;
            }
        }
    }

    acct.cancelled |= is_cancelled();
    acct.chains_initialized = slots.iter().filter(|s| s.initialized).count();
    acct.chains_failed_initialization = SLOTS - acct.chains_initialized;
    if acct.chains_initialized == 0 {
        return Ok(McSearchResult {
            candidates: Vec::new(),
            candidate_supports: Vec::new(),
            best_search_pose: pools.best,
            stop_reason: if acct.cancelled {
                SearchStopReason::Cancelled
            } else {
                SearchStopReason::AllChainsFailedInitialization
            },
            accounting: acct.clone(),
        });
    }

    // Keep parity across the checkpoint even when the prefix ends on an odd round.
    let mut exchange_round = 0;
    // Helper closure-style loop for prefix / suffix MC exploration.
    let mut run_mc_phase = |prefix_phase: bool,
                            slots: &mut [SlotWalker],
                            pools: &mut CandidatePools,
                            acct: &mut SearchAccounting,
                            diag: &mut StericBankDiagnostics,
                            outstanding: &mut OutstandingSolve,
                            lineage: &mut LineageTracker<'_>,
                            next_id: &mut u64|
     -> Result<(), SearchError> {
        let gated = diag.progress_skips.is_some()
            || (prefix_phase && islands == Some(IslandMode::Adaptive))
            || diag.crossover.is_some_and(|w| w.restart_skips.is_some());
        if gated {
            for sw in slots.iter_mut() {
                sw.progress = Progress::new(sw.energy.search_objective);
            }
        }
        let mut proposal_step = 0usize;
        let mut gap = diag.exchange_interval;
        let mut last_exchange = 0;
        loop {
            if acct.cancelled || is_cancelled() {
                acct.cancelled = true;
                break;
            }
            let max_proposals = search.num_chains.saturating_mul(search.proposals_per_chain);
            if acct.proposals_attempted >= max_proposals {
                break;
            }
            let mut ran_any = false;
            proposal_step += 1;
            for (slot, sw) in slots.iter_mut().enumerate() {
                let rem = if prefix_phase {
                    sw.remaining_prefix
                } else {
                    sw.remaining_suffix
                };
                if !sw.initialized || rem == 0 {
                    continue;
                }
                if acct.proposals_attempted >= max_proposals {
                    break;
                }
                if is_cancelled() {
                    acct.cancelled = true;
                    break;
                }
                ran_any = true;
                sw.proposals_run += 1;
                if gated {
                    sw.progress.stale += 1;
                }
                let proposal_idx = sw.proposals_run;
                let mut sel_rng = derive_stream_rng(
                    search.seed,
                    search.ligand_identity_hash,
                    slot,
                    RngPhase::MoveSelection,
                    proposal_idx,
                    0,
                );
                let kind = select_move(&mut sel_rng, search.mutation_probs, torsions);
                let mut val_rng = derive_stream_rng(
                    search.seed,
                    search.ligand_identity_hash,
                    slot,
                    RngPhase::MoveValue,
                    proposal_idx,
                    0,
                );
                let trial = mutate_pose(&sw.pose, kind, &mut val_rng, search)?;
                let budget = search.local_opt.max_evaluations.min(rem);
                acct.proposals_attempted += 1;
                let (receipt, spent, denied) = optimize_slot(
                    slot_eval(slot),
                    &trial,
                    &search.local_opt,
                    budget,
                    &mut diag.search_work,
                    outstanding,
                    &is_cancelled,
                )?;
                charge_work(&mut diag.detail.mutation, receipt.work);
                if prefix_phase {
                    sw.remaining_prefix -= spent;
                } else {
                    sw.remaining_suffix -= spent;
                }
                let Some(cand) =
                    diag.detail
                        .finish(receipt, denied, acct, next_id, |outcome, cid| {
                            outcome_to_candidate(outcome, slot, proposal_idx, cid, heavy, search)
                        })
                else {
                    acct.proposals_rejected_local_failure += 1;
                    if denied {
                        break;
                    }
                    continue;
                };
                acct.proposals_truncated_local += usize::from(cand.local_truncated);
                let epoch = if diag.cooperative {
                    proposal_idx.saturating_sub(1) / SOFT_EPOCH_INTERVAL
                } else {
                    proposal_step.saturating_sub(1) / SOFT_EPOCH_INTERVAL
                };
                let energy = cand.energy;
                let id = cand.candidate_id;
                let pose = pools.observe(
                    cand,
                    None,
                    epoch,
                    prefix_phase,
                    search,
                    geometry_valid,
                    observe_hard,
                    lineage,
                    acct,
                    diag,
                )?;
                let delta = energy.search_objective - sw.energy.search_objective;
                let accepted = if delta <= 0.0 {
                    true
                } else if search.temperature_energy == 0.0 {
                    false
                } else {
                    let mut acc_rng = derive_stream_rng(
                        search.seed,
                        search.ligand_identity_hash,
                        slot,
                        RngPhase::Acceptance,
                        proposal_idx,
                        0,
                    );
                    acc_rng.next_f64_open01().ln() < (-delta / search.temperature_energy)
                };
                if accepted {
                    lineage.accept(slot, id);
                    sw.pose = pose;
                    sw.energy = energy;
                    if gated {
                        sw.progress.accepted(energy.search_objective);
                    }
                    acct.proposals_accepted_mc += 1;
                } else {
                    acct.proposals_rejected_mc += 1;
                }
            }
            if !ran_any || acct.cancelled {
                break;
            }
            if gap != 0
                && proposal_step - last_exchange == gap
                && acct.proposals_attempted < max_proposals
            {
                let before = (diag.exchange_attempts, diag.exchange_accepts);
                if !exchange_sweep(
                    slots,
                    evaluators,
                    search,
                    prefix_phase,
                    exchange_round,
                    diag,
                    &is_cancelled,
                ) {
                    acct.cancelled = true;
                    break;
                }
                exchange_round += 1;
                last_exchange = proposal_step;
                if let Some(counts) = &mut diag.detail.feedback_sweeps {
                    counts[match gap {
                        4 => 0,
                        8 => 1,
                        16 => 2,
                        _ => unreachable!(),
                    }] += 1;
                    gap = feedback_gap(
                        diag.exchange_attempts - before.0,
                        diag.exchange_accepts - before.1,
                    );
                }
            }
        }
        Ok(())
    };

    // Stage 2a: Prefix to 2/3 checkpoint.
    if !resident {
        run_mc_phase(
            true,
            &mut slots,
            &mut pools,
            acct,
            diag,
            outstanding,
            lineage,
            &mut next_id,
        )?;
    }

    diag.checkpoint_evals = diag.search_work.joint_evaluations;
    if diag.cooperative && !acct.cancelled && !is_cancelled() {
        // Use part of the already reserved hard budget, not extra work.
        // Unspent checkpoint reserve rolls into terminal promotion.
        let checkpoint_budget = diag.promotion_budget / 2;
        promote_pending(
            &mut pools.soft_pending,
            promotion_width,
            promotion,
            search,
            cell,
            checkpoint_budget,
            heavy,
            geometry_valid,
            observe_hard,
            lineage,
            outstanding,
            &is_cancelled,
            diag,
            acct,
            &mut next_id,
            &mut pools.best,
            &mut pools.hard_archive,
            PromotionPass::Checkpoint(&mut pools.hard_bank),
        )?;
        // The promotion pass sorts by energy across epochs. Restore contiguous
        // chronological epoch groups before stage_soft_candidate appends again.
        for queue in &mut pools.soft_pending {
            queue.sort_by(|a, b| a.epoch.cmp(&b.epoch).then_with(|| a.cmp_energy(b)));
        }
        diag.checkpoint_promotion_work = diag.promotion_work;
        diag.detail.checkpoint_promotions_attempted = diag.soft_promotions_attempted;
        diag.checkpoint_soft_promotions_qualified = diag.soft_promotions_qualified;
    }
    diag.bank_size_at_checkpoint = pools.hard_bank.csa.len();

    let mut restarts = Vec::new();
    // Stage 2b: Checkpoint intervention on RECIPIENT_SLOTS ([0, 4, 8, 12]).
    if islands == Some(IslandMode::Adaptive) && !acct.cancelled && !is_cancelled() {
        let quotas = RECIPIENT_SLOTS.map(|i| slots[i].remaining_suffix);
        let progress = RECIPIENT_SLOTS.map(|i| {
            let s = &slots[i];
            (s.initialized
                && s.proposals_run >= 4
                && s.remaining_suffix > 0
                && s.progress.best.is_finite())
            .then_some(s.progress)
        });
        let after = rebalance_suffix(quotas, progress);
        for (i, q) in RECIPIENT_SLOTS.into_iter().zip(after) {
            slots[i].remaining_suffix = q;
        }
        diag.detail.hard_suffix = Some(after);
    } else if !matches!(islands, Some(IslandMode::Ch14 | IslandMode::Adaptive))
        && !acct.cancelled
        && !is_cancelled()
    {
        let mut sorted_bank: Vec<_> = pools.hard_bank.csa.members().iter().enumerate().collect();
        sorted_bank.sort_by(|(_, a), (_, b)| bank_energy_order(a, b));
        let mut second_rank = 1;
        if sorted_bank.len() > 2
            && matches!(
                islands,
                Some(IslandMode::Novelty | IslandMode::EarlyNovelty)
            )
        {
            second_rank = novel_donor(&sorted_bank, &search.rmsd_metric)?;
        }

        let mut fresh_poses = Vec::with_capacity(RECIPIENT_SLOTS.len());
        if islands.is_none() {
            for (i, &slot) in RECIPIENT_SLOTS.iter().enumerate() {
                let mut rng = derive_domain_rng(
                    search.seed,
                    search.ligand_identity_hash,
                    slot,
                    CHECKPOINT_FRESH_DOMAIN,
                    0,
                    i,
                );
                fresh_poses.push(sample_initial_pose(&mut rng, &search.search_box, torsions)?);
            }
        }

        // Freeze bank parents before any checkpoint solve. Rigid ligands,
        // identical torsions and underfilled banks keep preassigned fresh starts.
        let mut child_slots = [false; FRESH_PREFIX];
        if partial_restart {
            let mask = diag.crossover.and_then(|w| w.fragment_mask).unwrap_or(0);
            for idx in 0..FRESH_PREFIX {
                let Some(parent) = sorted_bank.get(idx).or_else(|| sorted_bank.first()) else {
                    break;
                };
                if let Some(child) = partial_restart_child(&parent.1.pose, &fresh_poses[idx], mask)
                {
                    fresh_poses[idx] = child;
                    child_slots[idx] = true;
                }
            }
        } else if let Some([x, y]) = diag.crossover.and_then(|work| {
            reciprocal_children(
                &sorted_bank.first()?.1.pose,
                &sorted_bank.get(1)?.1.pose,
                work.fragment_mask,
            )
        }) {
            fresh_poses[0] = x;
            fresh_poses[1] = y;
            child_slots = [true; FRESH_PREFIX];
        }
        let mut bank_cursor = 0usize;
        let first = if islands.is_some() { FRESH_PREFIX } else { 0 };
        for (idx, &slot) in RECIPIENT_SLOTS.iter().enumerate().skip(first) {
            if is_cancelled() {
                acct.cancelled = true;
                break;
            }
            if !slots[slot].initialized
                || ((diag.cooperative || islands.is_some()) && slots[slot].remaining_suffix == 0)
            {
                continue;
            }
            let restart_skips = if islands.is_some() {
                diag.progress_skips.as_mut()
            } else {
                diag.crossover
                    .as_mut()
                    .and_then(|w| w.restart_skips.as_mut())
            };
            if let Some(skips) = restart_skips {
                if !slots[slot].progress.stalled() {
                    *skips += 1;
                    continue;
                }
            }
            // In H1/S1, slots index 0 and 1 (slots 0, 4) restart fresh; indices 2 and 3 (slots 8, 12) use bank.
            let try_bank = cell.uses_bank() && idx >= FRESH_PREFIX;
            if try_bank {
                // Keep each recipient's donor rank fixed across CH15 and CH16.
                let rank = if islands.is_some() {
                    if idx == FRESH_PREFIX {
                        0
                    } else {
                        second_rank
                    }
                } else {
                    bank_cursor
                };
                if let Some(&(index, donor)) = sorted_bank.get(rank) {
                    if islands.is_some() && slot == 12 {
                        diag.detail.island_second_rank = Some(rank + 1);
                    }
                    bank_cursor += 1;
                    slots[slot].pose = donor.pose.clone();
                    slots[slot].energy = donor.energy;
                    lineage.bank_restart(slot, donor);
                    if resident {
                        let (id, gradient_norm) = pools.hard_bank.gradients[index];
                        if donor.candidate_id != id {
                            return Err(SearchError::EvaluatorMismatch(
                                "hard donor identity mismatch",
                            ));
                        }
                        restarts.push(resident::HardRestart {
                            slot,
                            proposal_index: slots[slot].proposals_run,
                            replacement: Some(resident::HardMinimum::new(donor, gradient_norm)),
                        });
                    }
                    diag.bank_restarts_applied += 1;
                    continue;
                }
                diag.bank_underfill += 1;
                if islands.is_some() {
                    continue;
                }
            }

            let fresh_source = if try_bank {
                LineageSource::FreshFallback
            } else {
                LineageSource::Fresh
            };
            let sw = &mut slots[slot];
            let rem = sw.remaining_suffix;
            if rem == 0 {
                continue;
            }
            let budget = search.local_opt.max_evaluations.min(rem);
            acct.proposals_attempted += 1;
            sw.proposals_run += 1;
            let proposal_idx = sw.proposals_run;
            let (receipt, spent, denied) = optimize_slot(
                evaluators[0],
                &fresh_poses[idx],
                &search.local_opt,
                budget,
                &mut diag.search_work,
                outstanding,
                &is_cancelled,
            )?;
            charge_work(&mut diag.detail.fresh_restart, receipt.work);
            sw.remaining_suffix -= spent;
            diag.fresh_restarts_applied += 1;
            let child = !try_bank && child_slots.get(idx).copied().unwrap_or(false);
            if child {
                let work = diag.crossover.as_mut().expect("crossover policy");
                work.attempted += 1;
                work.evaluations += spent;
            }
            let restart = if resident {
                restarts.push(resident::HardRestart {
                    slot,
                    proposal_index: proposal_idx,
                    replacement: None,
                });
                restarts.last_mut()
            } else {
                None
            };
            let gradient = if resident {
                resident::checked_gradient(&receipt, search, torsions, heavy)?
            } else {
                None
            };
            let Some(cand) =
                diag.detail
                    .finish(receipt, denied, acct, &mut next_id, |outcome, cid| {
                        outcome_to_candidate(outcome, slot, proposal_idx, cid, heavy, search)
                    })
            else {
                diag.detail.fresh_restarts_failed_local += 1;
                acct.proposals_rejected_local_failure += 1;
                if denied {
                    break;
                }
                continue;
            };
            acct.proposals_truncated_local += usize::from(cand.local_truncated);
            if cand.feasible && geometry_valid(&cand) {
                lineage.install(slot, &cand, fresh_source);
                observe_hard(&cand);
                lineage.emit(&cand, LineageEvent::FreshRestart, None, None);
                if let Some(restart) = restart {
                    restart.replacement = Some(resident::HardMinimum::new(
                        &cand,
                        gradient.expect("successful solve"),
                    ));
                }
                update_best_pose(&mut pools.best, &cand);
                pools.hard_archive.push(CandidatePose {
                    pose: cand.pose.clone(),
                    ..cand
                });
                sw.pose = cand.pose;
                sw.energy = cand.energy;
                diag.detail.fresh_restarts_installed += 1;
                if child {
                    diag.crossover.as_mut().expect("crossover policy").installed += 1;
                }
                acct.proposals_accepted_mc += 1;
            } else {
                if !cand.feasible {
                    acct.proposals_infeasible += 1;
                }
                diag.detail.fresh_restarts_rejected += 1;
                acct.proposals_rejected_mc += 1;
            }
        }
    }

    // Stage 2c: Suffix after checkpoint.
    if !acct.cancelled && !is_cancelled() {
        if let Some(device) = explorer {
            resident::run_epoch(
                device,
                Some(&restarts),
                search,
                torsions,
                heavy,
                geometry_valid,
                observe_hard,
                lineage,
                &is_cancelled,
                &mut slots,
                &mut pools,
                acct,
                diag,
                outstanding,
                &mut next_id,
                &mut device_round,
            )?;
        } else {
            run_mc_phase(
                false,
                &mut slots,
                &mut pools,
                acct,
                diag,
                outstanding,
                lineage,
                &mut next_id,
            )?;
        }
    }

    // Stage 3: Terminal 15% hard promotion / refinement reserve.
    let queues = if cell.is_steric() {
        &mut pools.soft_pending
    } else {
        &mut pools.hard_refine_pending
    };
    let spent_promotion = diag
        .promotion_work
        .checked_total()
        .ok_or(SearchError::EvaluatorMismatch("promotion work overflow"))?;
    let terminal_budget = diag.promotion_budget.checked_sub(spent_promotion).ok_or(
        SearchError::EvaluatorMismatch("promotion work exceeded reserve"),
    )?;
    promote_pending(
        queues,
        promotion_width,
        promotion,
        search,
        cell,
        terminal_budget,
        heavy,
        geometry_valid,
        observe_hard,
        lineage,
        outstanding,
        &is_cancelled,
        diag,
        acct,
        &mut next_id,
        &mut pools.best,
        &mut pools.hard_archive,
        PromotionPass::Terminal,
    )?;

    let final_cfg = search.final_clustering();
    diag.detail.hard_archive_entries = pools.hard_archive.len();
    let (candidates, candidate_supports): (Vec<_>, Vec<_>) = cluster_top_k_with_support(
        &pools.hard_archive,
        &final_cfg,
        DEFAULT_RMSD_CUTOFF_ANGSTROM,
    )?
    .into_iter()
    .unzip();
    acct.cancelled |= is_cancelled();
    let budget_exhausted = !acct.cancelled
        && (diag.search_work.joint_evaluations + diag.promotion_work.joint_evaluations)
            >= search.max_total_evaluations.unwrap_or(usize::MAX);
    let stop_reason = if acct.cancelled {
        SearchStopReason::Cancelled
    } else if candidates.is_empty() {
        SearchStopReason::NoFeasiblePoses
    } else if budget_exhausted {
        SearchStopReason::EvaluationBudgetExhausted
    } else {
        SearchStopReason::Completed
    };

    Ok(McSearchResult {
        candidates,
        candidate_supports,
        best_search_pose: pools.best,
        stop_reason,
        accounting: acct.clone(),
    })
}

enum PromotionPass<'a> {
    Checkpoint(&'a mut HardBank),
    Terminal,
}

/// Promote soft candidates under the hard objective. Queue ordering is local to
/// each slot (never compare different lambdas); round-robin slots avoid giving
/// all reserve to one potential. Optional bank admission happens only after the
/// same geometry and feasibility gate as hard output.
#[allow(clippy::too_many_arguments)]
fn promote_pending(
    queues: &mut [Vec<QueuedSoftPose>; SLOTS],
    resident_width: Option<usize>,
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    cell: StericBankCell,
    budget: usize,
    heavy: &[usize],
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose),
    lineage: &mut LineageTracker<'_>,
    outstanding: &mut OutstandingSolve,
    is_cancelled: &dyn Fn() -> bool,
    diag: &mut StericBankDiagnostics,
    acct: &mut SearchAccounting,
    next_id: &mut u64,
    best: &mut Option<CandidatePose>,
    hard_archive: &mut Vec<CandidatePose>,
    pass: PromotionPass<'_>,
) -> Result<(), SearchError> {
    let (event, mut bank) = match pass {
        PromotionPass::Checkpoint(bank) => (LineageEvent::CheckpointPromotion, Some(bank)),
        PromotionPass::Terminal => (LineageEvent::TerminalPromotion, None),
    };
    for q in queues.iter_mut() {
        q.sort_by(|a, b| b.cmp_energy(a));
    }
    let width = resident_width.unwrap_or(1);
    let mut rem_promo = budget;
    let mut starts = Vec::with_capacity(width);
    let mut sources = Vec::with_capacity(width);
    let mut next_slot = 0;
    while rem_promo > 0 && !acct.cancelled && !is_cancelled() {
        // Every member of this round-robin prefix would get the same cap
        // even if all prior solves spent their entire reservation. Only the
        // next batch may use returned credit or a smaller final allowance.
        let budget = rem_promo.min(search.local_opt.max_evaluations);
        starts.clear();
        sources.clear();
        for _ in 0..width.min(rem_promo / budget) {
            let Some(slot) = (next_slot..next_slot + SLOTS)
                .map(|i| i % SLOTS)
                .find(|&i| !queues[i].is_empty())
            else {
                break;
            };
            next_slot = (slot + 1) % SLOTS;
            let src = queues[slot].pop().expect("nonempty promotion queue");
            sources.push((slot, src.proposal_index, src.epoch, src.id));
            starts.push(src.pose);
        }
        if starts.is_empty() {
            break;
        }
        if is_cancelled() {
            acct.cancelled = true;
            break;
        }
        if cell.is_steric() {
            diag.soft_promotions_attempted += starts.len();
        }
        let (receipts, spent) = optimize_reserved(
            promotion,
            &starts,
            &search.local_opt,
            budget,
            &mut diag.promotion_work,
            outstanding,
        )?;
        rem_promo -= spent;
        for (&(slot, proposal, epoch, parent), receipt) in sources.iter().zip(receipts) {
            let denied = acct.cancelled || receipt.evaluation_denied() || is_cancelled();
            let gradient = if resident_width.is_some() {
                resident::checked_gradient(&receipt, search, promotion.active_torsions(), heavy)?
            } else {
                None
            };
            let Some(cand) = diag
                .detail
                .finish(receipt, denied, acct, next_id, |outcome, cid| {
                    outcome_to_candidate(outcome, slot, proposal, cid, heavy, search)
                })
            else {
                continue;
            };
            if cand.feasible && geometry_valid(&cand) {
                if cell.is_steric() {
                    diag.soft_promotions_qualified += 1;
                }
                update_best_pose(best, &cand);
                observe_hard(&cand);
                lineage.emit(&cand, event, Some(epoch), Some(parent));
                if let Some(bank) = bank.as_deref_mut() {
                    diag.detail.offer(bank, &cand, gradient)?;
                }
                hard_archive.push(cand);
            }
        }
    }

    Ok(())
}

/// Alternate disjoint adjacent edges. Keep quotas, streams and proposal
/// counters at their original slots; swap only after both destinations validate.
fn exchange_sweep(
    slots: &mut [SlotWalker],
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    search: &SearchConfig,
    prefix: bool,
    round: usize,
    diag: &mut StericBankDiagnostics,
    cancelled: &dyn Fn() -> bool,
) -> bool {
    use super::replica::{cross_energy, steric_log_alpha};
    for (ladder, group) in slots.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        for edge in exchange::edges(round) {
            let (left, right) = group.split_at_mut(edge + 1);
            let (a, b) = (&mut left[edge], &mut right[0]);
            let (ra, rb) = if prefix {
                (&mut a.remaining_prefix, &mut b.remaining_prefix)
            } else {
                (&mut a.remaining_suffix, &mut b.remaining_suffix)
            };
            if !exchange::eligible(a.initialized, *ra) || !exchange::eligible(b.initialized, *rb) {
                continue;
            }
            if cancelled() {
                return false;
            }
            if let Some(skips) = &mut diag.progress_skips {
                if !a.progress.stalled() {
                    *skips += 1;
                    continue;
                }
            }
            let mut cross = |level: usize, pose: &Pose, quota: &mut usize| {
                let outcome = cross_energy(evaluators[level], search, pose)?;
                *quota -= 1;
                diag.search_work.joint_evaluations += 1;
                diag.cross_joint_evaluations += 1;
                diag.cross_invalid_outcomes += usize::from(outcome.is_err());
                Some(outcome)
            };
            let Some(x) = cross(edge, &b.pose, ra) else {
                return false;
            };
            diag.exchange_attempts += 1;
            if cancelled() {
                return false;
            }
            let Some(y) = cross(edge + 1, &a.pose, rb) else {
                return false;
            };
            if cancelled() {
                return false;
            }
            let (Ok((ea, _)), Ok((eb, _))) = (x, y) else {
                continue;
            };
            let t = search.temperature_energy;
            let Some(alpha) = steric_log_alpha(
                t,
                t,
                a.energy.search_objective,
                b.energy.search_objective,
                ea.search_objective,
                eb.search_objective,
            ) else {
                continue;
            };
            let mut rng = derive_domain_rng(
                search.seed,
                search.ligand_identity_hash,
                ladder,
                u64::from_be_bytes(*b"SCREEx01"),
                round,
                edge,
            );
            if rng.next_f64_open01().ln() < alpha {
                std::mem::swap(&mut a.pose, &mut b.pose);
                a.energy = ea;
                b.energy = eb;
                if diag.progress_skips.is_some()
                    || diag.crossover.is_some_and(|w| w.restart_skips.is_some())
                {
                    a.progress = Progress::new(ea.search_objective);
                    b.progress = Progress::new(eb.search_objective);
                }
                diag.exchange_accepts += 1;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::replica::REPLICA_LAMBDAS_V2;
    use super::*;
    use crate::mc_search::{PoseEvaluation, SearchBoxBounds};
    use fd_core::{EvalError, Vec3};

    struct LambdaWellsEval {
        lambda: f64,
        emit_invalid_soft_bait: bool,
    }

    impl PoseSearchEvaluator for LambdaWellsEval {
        fn active_torsions(&self) -> usize {
            0
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let p = pose.translation;
            // When soft (lambda < 1.0) and bait enabled, give negative x a super-low score (-500)
            // while true hard optimum is near x = +2.0.
            let e = if self.emit_invalid_soft_bait && self.lambda < 0.99 && p.x < -1.0 {
                -500.0 + 0.1 * ((p.x + 2.5).powi(2) + p.y * p.y + p.z * p.z)
            } else {
                -10.0
                    + 0.5 * ((p.x - 2.0).powi(2) + p.y * p.y + p.z * p.z)
                    + self.lambda * (p.x * 0.5).cos()
            };
            let gx = if self.emit_invalid_soft_bait && self.lambda < 0.99 && p.x < -1.0 {
                0.2 * (p.x + 2.5)
            } else {
                (p.x - 2.0) - self.lambda * 0.5 * (p.x * 0.5).sin()
            };
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: e,
                    search_objective: e,
                    ..PoseEnergy::default()
                },
                atom_coords: vec![p],
                param_gradient: vec![gx, p.y, p.z, 0.0, 0.0, 0.0],
            })
        }
    }

    fn base_search(seed: u64, budget: usize) -> SearchConfig {
        let mut s = SearchConfig::new(
            SearchBoxBounds::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(12.0, 12.0, 12.0)).unwrap(),
        );
        s.seed = seed;
        s.num_chains = SLOTS;
        s.proposals_per_chain = budget;
        s.max_init_retries_per_chain = 0;
        s.max_total_evaluations = Some(budget);
        s.local_opt.max_evaluations = 8;
        s.local_opt.max_iterations = 8;
        s
    }

    #[test]
    fn feedback_resets_short_sweeps_and_charges_both_crosses() {
        assert_eq!(
            [
                feedback_gap(3, 3),
                feedback_gap(8, 2),
                feedback_gap(8, 3),
                feedback_gap(4, 3)
            ],
            [8, 16, 8, 4]
        );
        let evals = lambda_wells(false);
        let handles = std::array::from_fn(|i| &evals[i] as &dyn PoseSearchEvaluator);
        let cfg = base_search(42, 32768);
        let run = || run_feedback_re8(handles, &evals[0], &cfg, &|_| true, &|_| {}, None).unwrap();
        let (first, diag) = run();
        assert_eq!(first, run().0);
        assert!(diag.detail.feedback_sweeps.unwrap()[1] > 0);
        assert!(diag.exchange_attempts > 0);
        assert_eq!(diag.cross_joint_evaluations, 2 * diag.exchange_attempts);
        assert!(
            diag.search_work.joint_evaluations + diag.promotion_work.joint_evaluations <= 32768
        );
    }

    #[test]
    fn exchange_is_atomic_across_cancellation_and_invalid_destinations() {
        let evals = lambda_wells(false);
        let handles = std::array::from_fn(|i| &evals[i] as &dyn PoseSearchEvaluator);
        let s = base_search(42, 2048);
        let (_, mut diag) =
            run_steric_cooperative(handles, &evals[0], &s, &|_| true, None).unwrap();
        let mut slots: [SlotWalker; WIDTH] = std::array::from_fn(|i| {
            let mut pose = Pose::identity(0);
            pose.translation.x = i as f64;
            SlotWalker {
                initialized: true,
                energy: evals[i].evaluate_pose(&pose).unwrap().energy,
                pose,
                remaining_prefix: if i < 2 { 5 } else { 1 },
                remaining_suffix: 3,
                proposals_run: i,
                progress: Progress::new(0.),
            }
        });
        diag.progress_skips = Some(0);
        slots[0].progress.stale = 3;
        slots[1].progress.stale = 9;
        assert!(exchange_sweep(
            &mut slots,
            handles,
            &s,
            true,
            0,
            &mut diag,
            &|| false
        ));
        assert_eq!(diag.progress_skips, Some(1));
        assert_eq!(diag.cross_joint_evaluations, 0);
        assert_eq!(slots[0].remaining_prefix, 5);
        slots[0].progress.stale = 4;
        let calls = std::cell::Cell::new(0);
        let stop = || {
            calls.set(calls.get() + 1);
            calls.get() == 2
        };
        assert!(!exchange_sweep(
            &mut slots, handles, &s, true, 0, &mut diag, &stop
        ));
        assert_eq!(diag.cross_joint_evaluations, 1);
        assert_eq!(
            (slots[0].remaining_prefix, slots[1].remaining_prefix),
            (4, 5)
        );
        assert_eq!(slots[0].pose.translation.x, 0.);
        slots[1].pose.translation.x = 50.;
        assert!(exchange_sweep(
            &mut slots,
            handles,
            &s,
            true,
            0,
            &mut diag,
            &|| false
        ));
        assert_eq!(diag.cross_invalid_outcomes, 1);
        assert_eq!(diag.exchange_accepts, 0);
        assert_eq!(diag.cross_joint_evaluations, 3);
        assert_eq!(slots[1].pose.translation.x, 50.);
        slots[1].pose.translation.x = 1.;
        // Favor the exchange unconditionally; verify destination energies, not swapped stale values.
        slots[0].energy.search_objective = 100.;
        assert!(exchange_sweep(
            &mut slots,
            handles,
            &s,
            true,
            0,
            &mut diag,
            &|| false
        ));
        assert_eq!(diag.exchange_accepts, 1);
        for i in 0..2 {
            assert_eq!(slots[i].progress.stale, 0);
            assert_eq!(slots[i].progress.best, slots[i].energy.search_objective);
            assert_eq!(slots[i].pose.translation.x, (1 - i) as f64);
            assert_eq!(
                slots[i].energy,
                evals[i].evaluate_pose(&slots[i].pose).unwrap().energy
            );
            assert_eq!(slots[i].proposals_run, i);
            assert_eq!(slots[i].remaining_suffix, 3);
        }
    }

    #[test]
    fn accepted_uphill_or_roundoff_does_not_reset_stagnation() {
        let mut p = Progress {
            best: -3.,
            stale: 4,
        };
        for energy in [-2., -3., -3.0000005] {
            p.accepted(energy);
            assert_eq!(p.stale, 4);
            assert_eq!(p.best, -3.);
        }
        p.accepted(-3.01);
        assert_eq!(p.stale, 0);
        assert_eq!(p.best, -3.01);
    }

    #[test]
    fn fragment_exchange_respects_interleaved_descendants_and_frame() {
        assert_eq!(fragment_mask(&[1]), Some(0));
        assert_eq!(fragment_mask(&[0]), None);
        assert_eq!(fragment_mask(&[65; 65]), None);
        // The heavy-balanced cut can be a different proper subtree. Include
        // all descendants even when sibling branches interleave.
        let parents = [5, 5, 0, 1, 2];
        assert_eq!(
            ranked_fragment(&parents, |i, _| [4, 2, 0, 2, 6][i]),
            Some(0b10100)
        );
        assert_eq!(ranked_fragment(&[3, 0, 1], |_, _| 0), Some(0b110));
        let mask = fragment_mask(&[5, 5, 0, 1, 2]);
        assert_eq!(mask, Some(0b10101));
        let mut a = Pose::identity(5);
        let mut b = Pose::identity(5);
        a.translation.x = 2.;
        b.torsions.fill(1.);
        let [x, y] = reciprocal_children(&a, &b, mask).unwrap();
        assert_eq!(x.translation, a.translation);
        assert_eq!(y.translation, b.translation);
        assert_eq!(x.torsions, [1., 0., 1., 0., 1.]);
        assert_eq!(y.torsions, [0., 1., 0., 1., 0.]);
        assert!(reciprocal_children(&a, &y, mask).is_none());
    }

    #[test]
    fn csa_children_pay_for_hard_solves_and_replay_at_fixed_cap() {
        struct Flexible;
        impl PoseSearchEvaluator for Flexible {
            fn active_torsions(&self) -> usize {
                1
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }
            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                let x = pose.translation.x;
                let t = pose.torsions[0];
                let e = x.cos() + t.cos();
                Ok(PoseEvaluation {
                    energy: PoseEnergy {
                        intermolecular: e,
                        search_objective: e,
                        ..Default::default()
                    },
                    atom_coords: vec![pose.translation],
                    param_gradient: vec![-x.sin(), 0., 0., 0., 0., 0., -t.sin()],
                })
            }
        }
        let s = base_search(42, 8192);
        let run = || {
            run_steric_cooperative_crossover_re8(
                [&Flexible; WIDTH],
                &Flexible,
                &s,
                &|_| true,
                &|_| {},
                None,
            )
            .unwrap()
        };
        let (a, d) = run();
        let work = d.crossover.unwrap();
        assert_eq!(work.attempted, 2);
        assert_eq!(work.installed, 2);
        assert_eq!(work.evaluations, d.detail.fresh_restart.joint_evaluations);
        assert!(work.evaluations >= 2 && a.work.checked_total().unwrap() <= 8192);
        assert_eq!(d.cross_joint_evaluations, 2 * d.exchange_attempts);
        for c in &a.result.candidates {
            assert_eq!(c.energy, Flexible.evaluate_pose(&c.pose).unwrap().energy);
        }
        let (b, again) = run();
        assert_eq!(a.result.candidates, b.result.candidates);
        assert_eq!(d, again);
    }

    #[test]
    fn adaptive_suffix_conserves_odd_quotas_and_never_harvests_ineligible_slots() {
        let stale = |best| Some(Progress { best, stale: 4 });
        let recent = |best| Some(Progress { best, stale: 3 });
        let q = [9, 11, 11, 10];
        assert_eq!(
            rebalance_suffix(q, [None, stale(0.), recent(-2.), recent(-1.)]),
            [9, 6, 16, 10]
        );
        assert_eq!(
            rebalance_suffix(q, [stale(1.), stale(4.), recent(-2.), recent(-2.)]),
            [5, 6, 16, 14]
        );
        assert_eq!(rebalance_suffix(q, [stale(1.); 4]), q);
        assert_eq!(rebalance_suffix(q, [recent(1.); 4]), q);
        assert_eq!(rebalance_suffix(q, [None; 4]), q);
    }

    #[test]
    fn island_controls_share_quotas_and_only_replace_assigned_hard_walkers() {
        let evals = lambda_wells(true);
        let handles = std::array::from_fn(|i| &evals[i] as &dyn PoseSearchEvaluator);
        // Eight exploration calls per slot, including initialization and
        // exactly four prefix moves. Rotation leaves the wells unchanged.
        let mut search = base_search(42, 150);
        search.local_opt.max_evaluations = 1;
        search.archive_rmsd_cutoff = 0.0;
        search.mutation_probs.translation = 0.0;
        search.initial_poses = Some(
            (0..SLOTS)
                .map(|slot| {
                    let mut pose = Pose::identity(0);
                    pose.translation = Vec3::new(-5.0 + 3.0 * (slot / WIDTH) as f64, 1.0, 1.0);
                    pose
                })
                .collect(),
        );
        let run = |search: &SearchConfig, mode, donors| {
            let cap = search.max_total_evaluations.unwrap();
            let epoch = EpochBudget::new(cap);
            let seen = std::cell::RefCell::new(Vec::new());
            let (result, d) = run_steric_islands(
                handles,
                &evals[0],
                search,
                mode,
                &|c| {
                    !c.chain_id.is_multiple_of(WIDTH)
                        || c.chain_id < donors * WIDTH
                        || c.proposal_index >= epoch.slot_quota(c.chain_id).unwrap().0
                },
                &|c| seen.borrow_mut().push(c.clone()),
                None,
            )
            .unwrap();
            assert_eq!(result.work, LocalOptWork::joint(cap));
            assert_eq!(
                d.search_work,
                LocalOptWork::joint(cap - reference_reserve_v2(cap))
            );
            assert_eq!(d.promotion_budget, reference_reserve_v2(cap));
            assert_eq!(d.promotion_work, LocalOptWork::joint(d.promotion_budget));
            assert_eq!(d.detail.checkpoint_promotions_attempted, 0);
            assert_eq!(d.fresh_restarts_applied, 0);
            assert_eq!(d.detail.fresh_restart, LocalOptWork::default());
            assert_eq!(d.exchange_attempts, 0);
            assert_eq!(d.cross_joint_evaluations, 0);
            assert_eq!(d.bank_size_at_checkpoint, donors);
            let seen = seen.into_inner();
            assert!(seen
                .iter()
                .all(|c| evals[0].evaluate_pose(&c.pose).unwrap().energy == c.energy));
            let suffix = RECIPIENT_SLOTS.map(|slot| {
                let (prefix, _) = epoch.slot_quota(slot).unwrap();
                seen.iter()
                    .find(|c| c.chain_id == slot && c.proposal_index == prefix)
                    .unwrap()
                    .pose
                    .translation
                    .x
            });
            (result.result, d, suffix)
        };
        let (baseline, d, suffix) = run(&search, IslandMode::Ch14, 2);
        assert_eq!(d.checkpoint_evals, 80);
        assert_eq!(d.bank_restarts_applied, 0);
        assert_eq!(suffix, [-5., -2., 1., 4.]);
        assert_eq!(baseline, run(&search, IslandMode::Ch14, 2).0);
        for mode in [IslandMode::Ch15, IslandMode::Ch16] {
            let (result, d, suffix) = run(&search, mode, 2);
            assert_eq!(d.bank_restarts_applied, 2);
            assert_eq!(d.bank_underfill, 0);
            assert_eq!(suffix, [-5., -2., -2., -5.]);
            assert_eq!(result, run(&search, mode, 2).0);
            let (_, d, suffix) = run(&search, mode, 1);
            assert_eq!(d.bank_restarts_applied, 1);
            assert_eq!(d.bank_underfill, 1);
            assert_eq!(suffix, [-5., -2., -5., 4.]);
        }
        let (_, d, normal) = run(&search, IslandMode::Ch15, 4);
        let (novel_result, novel_diag, novel) = run(&search, IslandMode::Novelty, 4);
        assert_eq!(d.search_work, novel_diag.search_work);
        assert_eq!(normal[2], novel[2]);
        assert_ne!(normal[3], novel[3]);
        assert_eq!(novel[3], -5.);
        assert_eq!(novel_result, run(&search, IslandMode::Novelty, 4).0);
        // Slot 12 now has only three prefix moves. Slot 8 still has four.
        search.max_total_evaluations = Some(145);
        let (_, d, suffix) = run(&search, IslandMode::Ch16, 2);
        assert_eq!(d.progress_skips, Some(1));
        assert_eq!(d.bank_restarts_applied, 1);
        assert_eq!(suffix, [-5., -2., -2., 4.]);
    }

    #[test]
    fn early_island_donations_use_only_promoted_hard_work() {
        let evals = lambda_wells(true);
        let handles = std::array::from_fn(|i| &evals[i] as &dyn PoseSearchEvaluator);
        let search = base_search(42, 8192);
        for mode in [IslandMode::Early, IslandMode::EarlyNovelty] {
            let (r, d) =
                run_steric_islands(handles, &evals[0], &search, mode, &|_| true, &|_| {}, None)
                    .unwrap();
            assert_eq!(d.detail.island_mode, Some(mode));
            assert!(d.cooperative && d.detail.checkpoint_promotions_attempted > 0);
            assert!(d.checkpoint_promotion_work.joint_evaluations <= d.promotion_budget / 2);
            assert!(d.promotion_work.joint_evaluations <= d.promotion_budget);
            assert_eq!(d.fresh_restarts_applied + d.exchange_attempts, 0);
            assert!(r.work.checked_total().unwrap() <= 8192);
            for c in &r.result.candidates {
                assert_eq!(c.energy, evals[0].evaluate_pose(&c.pose).unwrap().energy);
            }
        }
    }

    #[test]
    fn island_stall_gate_preserves_recent_walkers() {
        let evals = lambda_wells(false);
        let handles = std::array::from_fn(|i| &evals[i] as &dyn PoseSearchEvaluator);
        let search = base_search(42, 128);
        let run = |mode| {
            run_steric_islands(handles, &evals[0], &search, mode, &|_| true, &|_| {}, None).unwrap()
        };
        let (baseline, _) = run(IslandMode::Ch14);
        let (gated, d) = run(IslandMode::Ch16);
        assert_eq!(d.progress_skips, Some(2));
        assert_eq!(d.bank_restarts_applied + d.bank_underfill, 0);
        assert_eq!(gated.result, baseline.result);
        assert_eq!(gated.work, baseline.work);
    }

    #[test]
    fn recent_progress_preserves_all_four_slots_without_debiting_restarts() {
        let evals = lambda_wells(false);
        let handles = std::array::from_fn(|i| &evals[i] as &dyn PoseSearchEvaluator);
        let s = base_search(42, 128);
        let (result, diag) = run_crossover_ablation(
            handles,
            &evals[0],
            &s,
            CrossoverMode::StalledRestarts,
            &|_| true,
            &|_| {},
            None,
        )
        .unwrap();
        assert_eq!(diag.crossover.unwrap().restart_skips, Some(4));
        assert_eq!(diag.bank_restarts_applied + diag.fresh_restarts_applied, 0);
        assert_eq!(diag.detail.fresh_restart, LocalOptWork::default());
        assert!(result.work.checked_total().unwrap() <= 128);
    }

    #[test]
    fn cooperative_exchange_replays_charges_cross_work_and_only_reports_hard_energies() {
        let evals = lambda_wells(true);
        let handles = std::array::from_fn(|i| &evals[i] as &dyn PoseSearchEvaluator);
        let mut search = base_search(42, 8192);
        let run = |s: &SearchConfig| {
            run_steric_cooperative_re(
                handles,
                &evals[0],
                s,
                8.try_into().unwrap(),
                &|_| true,
                &|_| {},
                None,
            )
        };
        let (res, d) = run(&search).unwrap();
        assert!(d.exchange_accepts > 0 && d.exchange_accepts <= d.exchange_attempts);
        assert_eq!(d.cross_joint_evaluations, 2 * d.exchange_attempts);
        assert_eq!(
            d.search_work.joint_evaluations,
            d.detail.initialization.joint_evaluations
                + d.detail.mutation.joint_evaluations
                + d.detail.fresh_restart.joint_evaluations
                + d.cross_joint_evaluations
        );
        assert_eq!(d.search_work.joint_evaluations, 8192 - d.promotion_budget);
        assert!(d.promotion_work.joint_evaluations <= d.promotion_budget);
        assert_eq!(
            res.work.checked_total(),
            Some(8192 - d.promotion_budget + d.promotion_work.joint_evaluations)
        );
        assert!(!res.result.candidates.is_empty());
        for c in &res.result.candidates {
            assert_eq!(c.energy, evals[0].evaluate_pose(&c.pose).unwrap().energy);
        }
        let (rigid, mut fallback) = run_steric_cooperative_crossover_re8(
            handles,
            &evals[0],
            &search,
            &|_| true,
            &|_| {},
            None,
        )
        .unwrap();
        assert_eq!(fallback.crossover.take(), Some(CrossoverWork::default()));
        assert_eq!(fallback, d);
        assert_eq!(rigid.result.candidates, res.result.candidates);
        let (again, diag) = run(&search).unwrap();
        assert_eq!(d, diag);
        assert_eq!(res.result.candidates, again.result.candidates);
        search.temperature_energy = 0.;
        assert!(run(&search).is_err());
    }

    #[test]
    fn soft_queue_keeps_the_first_distinct_runner_up_within_each_epoch() {
        let mut search = base_search(42, 512);
        search.archive_rmsd_cutoff = 2.0;
        let mut queue = Vec::new();
        let candidate = |epoch, id, energy, x| QueuedSoftPose {
            epoch,
            proposal_index: 0,
            id,
            pose: Pose::identity(0),
            energy,
            heavy_coords: vec![Vec3::new(x, 0.0, 0.0)],
        };
        let ids = |q: &[QueuedSoftPose]| q.iter().map(|p| p.id).collect::<Vec<_>>();
        for item in [
            candidate(0, 11, -1.0, 0.0),
            candidate(1, 7, 1.0, 0.0),
            candidate(1, 6, 1.0, 2.0),
        ] {
            stage_soft_candidate(&mut queue, &search, item).unwrap();
        }
        assert_eq!(ids(&queue), [11, 6, 7]);
        stage_soft_candidate(&mut queue, &search, candidate(1, 3, 1.0, 2.0)).unwrap();
        assert_eq!(ids(&queue), [11, 3, 7]);
        stage_soft_candidate(&mut queue, &search, candidate(1, 4, 0.0, 1.0)).unwrap();
        assert_eq!(ids(&queue), [11, 4]);
    }

    #[test]
    fn denied_proposals_and_invalid_truncated_solves_have_one_outcome() {
        use super::super::{LocalOptConfig, LocalTermination};
        struct Interrupt {
            reference: LambdaWellsEval,
            calls: std::cell::Cell<usize>,
            invalidate: bool,
        }
        impl PoseSearchEvaluator for Interrupt {
            fn active_torsions(&self) -> usize {
                0
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }
            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                self.reference.evaluate_pose(pose)
            }
            fn optimize_batch_counted(
                &self,
                starts: &[Pose],
                cfg: &LocalOptConfig,
                budgets: &[usize],
            ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
                let mut receipts = self
                    .reference
                    .optimize_batch_counted(starts, cfg, budgets)?;
                assert_eq!(budgets, [1]);
                let call = self.calls.get();
                self.calls.set(call + 1);
                if self.invalidate {
                    let result = receipts[0].result.as_mut().unwrap();
                    result.termination = LocalTermination::MaximumEvaluations;
                    if call.is_multiple_of(2) {
                        result.atom_coords.clear();
                    } else {
                        result.energy.search_objective = f64::NAN;
                    }
                } else if call == SLOTS {
                    receipts[0].evaluation_denied = true;
                }
                Ok(receipts)
            }
        }
        // With 37 evaluations the first 16 calls exhaust every prefix.
        // With 56 the next exploration call is still a mutation.
        for (cap, invalidate, fresh) in [(37, false, 1), (56, false, 0), (37, true, 0)] {
            let mut search = base_search(42, cap);
            search.local_opt.max_evaluations = 1;
            let walker = Interrupt {
                reference: LambdaWellsEval {
                    lambda: 1.0,
                    emit_invalid_soft_bait: false,
                },
                calls: std::cell::Cell::new(0),
                invalidate,
            };
            let (counted, d) = run_steric_cooperative(
                [&walker; WIDTH],
                &walker.reference,
                &search,
                &|_| true,
                None,
            )
            .unwrap();
            let a = &counted.result.accounting;
            let w = d.detail;
            let failed = if invalidate { SLOTS } else { 1 };
            assert_eq!(w.failed_solves, failed);
            assert_eq!(w.failed, LocalOptWork::joint(failed));
            assert_eq!(d.fresh_restarts_applied, fresh);
            assert_eq!(w.fresh_restarts_failed_local, fresh);
            assert_eq!(a.proposals_attempted, usize::from(!invalidate));
            assert_eq!(a.proposals_rejected_local_failure, a.proposals_attempted);
            assert_eq!(a.proposals_accepted_mc + a.proposals_rejected_mc, 0);
            assert_eq!(a.cancelled, !invalidate);
            assert_eq!(walker.calls.get(), SLOTS + a.proposals_attempted);
            assert_eq!(w.solves, counted.work.joint_evaluations);
            if invalidate {
                assert_eq!(w.truncated_solves, 0);
                assert_eq!(a.chains_initialized, 0);
            }
        }
    }

    #[test]
    fn epoch_budget_conserves_and_places_remainder_without_overflow() {
        for total in [0, 1, 2, 3, 15, 16, 17, 37, 100, 1024, 32768, usize::MAX] {
            let b = EpochBudget::new(total);
            assert_eq!(b.promotion(), reference_reserve_v2(total));
            let explore = total - b.promotion();
            let (base, rem) = (explore / SLOTS, explore % SLOTS);
            let mut sum = b.promotion() as u128;
            for slot in 0..SLOTS {
                let t = base + usize::from(slot < rem);
                // Legacy formula; `t` is already divided by SLOTS, so `t * 2` fits usize.
                let expected = t * 2 / 3;
                let (prefix, suffix) = b.slot_quota(slot).unwrap();
                assert_eq!(prefix, expected, "total {total} slot {slot}");
                assert_eq!(suffix, t - expected, "total {total} slot {slot}");
                sum += (prefix + suffix) as u128;
            }
            assert_eq!(sum, total as u128, "conservation at {total}");
            for slot in [SLOTS, SLOTS + 1, usize::MAX] {
                assert_eq!(b.slot_quota(slot), None, "total {total} slot {slot}");
            }
        }
        // 37: reserve 5, 32 explore = 2 per slot, no remainder.
        let b = EpochBudget::new(37);
        assert_eq!(b.promotion(), 5);
        assert_eq!(b.slot_quota(0), Some((1, 1)));
        // 20: reserve 3, 17 explore = 1 per slot + remainder 1 on slot 0 only.
        let b = EpochBudget::new(20);
        assert_eq!(b.promotion(), 3);
        assert_eq!(b.slot_quota(0), Some((1, 1)));
        assert_eq!(b.slot_quota(1), Some((0, 1)));
        assert_eq!(b.slot_quota(15), Some((0, 1)));
        // Zero and tiny caps: nothing is invented.
        let z = EpochBudget::new(0);
        assert_eq!(z.promotion(), 0);
        assert!((0..SLOTS).all(|s| z.slot_quota(s) == Some((0, 0))));
        // Prefix is the larger share only once a slot holds 2+ evaluations.
        let m = EpochBudget::new(usize::MAX);
        assert!(m.slot_quota(0).unwrap().0 >= m.slot_quota(SLOTS - 1).unwrap().0);
    }

    #[test]
    fn all_hard_explorers_emit_only_after_reserved_refinement() {
        let reference = LambdaWellsEval {
            lambda: 1.0,
            emit_invalid_soft_bait: false,
        };
        let search = base_search(42, 1024);
        for cell in [StericBankCell::HardFresh, StericBankCell::HardBank] {
            let promotions = std::cell::Cell::new(0);
            struct Promotion<'a>(&'a LambdaWellsEval, &'a std::cell::Cell<usize>);
            impl PoseSearchEvaluator for Promotion<'_> {
                fn active_torsions(&self) -> usize {
                    0
                }
                fn heavy_atom_indices(&self) -> &[usize] {
                    &[0]
                }
                fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                    self.1.set(self.1.get() + 1);
                    self.0.evaluate_pose(pose)
                }
            }
            let promoted = std::cell::Cell::new(0);
            let (_, diag) = run_steric_bank_factorial_with_observer(
                [&reference; WIDTH],
                &Promotion(&reference, &promotions),
                &search,
                cell,
                &|_| true,
                &|cand| {
                    if cand.chain_id % WIDTH != 0 {
                        assert!(promotions.get() > 0);
                        promoted.set(promoted.get() + 1);
                    }
                },
                None,
            )
            .unwrap();
            assert!(promoted.get() > 0);
            assert!(diag.promotion_work.joint_evaluations > 0);
        }
    }

    #[test]
    fn cancelled_all_hard_exploration_cannot_return_unpromoted_minima() {
        let reference = LambdaWellsEval {
            lambda: 1.0,
            emit_invalid_soft_bait: false,
        };
        for cell in [StericBankCell::HardFresh, StericBankCell::HardBank] {
            let cancel = AtomicBool::new(false);
            let geometry = |cand: &CandidatePose| {
                if cand.proposal_index > 0 && !cand.chain_id.is_multiple_of(WIDTH) {
                    cancel.store(true, Ordering::Relaxed);
                }
                !cand.chain_id.is_multiple_of(WIDTH)
            };
            let (result, diag) = run_steric_bank_factorial(
                [&reference; WIDTH],
                &reference,
                &base_search(77, 1024),
                cell,
                &geometry,
                Some(&cancel),
            )
            .unwrap();
            assert_eq!(result.result.stop_reason, SearchStopReason::Cancelled);
            assert!(result.result.best_search_pose.is_none());
            assert!(result.result.candidates.is_empty());
            assert_eq!(diag.promotion_work, LocalOptWork::default());
            assert!(result.work.joint_evaluations > 0);
        }
    }

    #[derive(Clone, Copy)]
    enum ReceiptFault {
        Dispatch,
        Missing,
        Indeterminate(usize),
        OverBudget,
        Denied,
    }

    impl PoseSearchEvaluator for ReceiptFault {
        fn active_torsions(&self) -> usize {
            0
        }
        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }
        fn evaluate_pose(&self, _: &Pose) -> Result<PoseEvaluation, EvalError> {
            unreachable!("scripted counted dispatch")
        }
        fn optimize_batch_counted(
            &self,
            _: &[Pose],
            _: &super::super::LocalOptConfig,
            budgets: &[usize],
        ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
            assert_eq!(budgets, [8]);
            let error = SearchError::EvaluatorMismatch("interrupted factorial solve");
            match self {
                Self::Dispatch => Err(error),
                Self::Missing => Ok(vec![]),
                Self::Indeterminate(spent) => Ok(vec![CountedLocalOptResult::indeterminate(
                    error,
                    LocalOptWork::joint(*spent),
                )]),
                Self::OverBudget => Ok(vec![CountedLocalOptResult::complete(
                    Err(error),
                    LocalOptWork::joint(9),
                )]),
                Self::Denied => {
                    let mut receipt =
                        CountedLocalOptResult::complete(Err(error), LocalOptWork::joint(2));
                    receipt.evaluation_denied = true;
                    Ok(vec![receipt])
                }
            }
        }
    }

    #[test]
    fn failed_dispatch_keeps_unresolved_work_and_exact_denial_charges_only_spent_work() {
        let search = base_search(42, 1024);
        let run = |fault: &ReceiptFault| {
            run_steric_bank_factorial(
                [fault; WIDTH],
                fault,
                &search,
                StericBankCell::HardFresh,
                &|_| true,
                None,
            )
        };
        for (fault, spent) in [
            (ReceiptFault::Dispatch, 0),
            (ReceiptFault::Missing, 0),
            (ReceiptFault::Indeterminate(3), 3),
            (ReceiptFault::Indeterminate(8), 8),
        ] {
            let failure = run(&fault).unwrap_err();
            assert_eq!(failure.task_work, [LocalOptWork::joint(spent)]);
            assert_eq!(failure.task_unresolved_evaluations, [8 - spent]);
            assert_eq!(failure.task_indeterminate_evaluations, [true]);
        }
        for (fault, indeterminate) in [
            (ReceiptFault::OverBudget, false),
            (ReceiptFault::Indeterminate(9), true),
        ] {
            let failure = run(&fault).unwrap_err();
            assert_eq!(failure.task_work, [LocalOptWork::joint(9)]);
            assert_eq!(failure.task_unresolved_evaluations, [0]);
            assert_eq!(failure.task_indeterminate_evaluations, [indeterminate]);
        }
        let (cancelled, _) = run(&ReceiptFault::Denied).unwrap();
        assert_eq!(cancelled.work, LocalOptWork::joint(2));
        assert_eq!(cancelled.result.stop_reason, SearchStopReason::Cancelled);
    }

    #[test]
    fn all_hard_h0_and_h1_replay_deterministically_with_identical_prefix() {
        let evals = [0, 1, 2, 3].map(|i| LambdaWellsEval {
            lambda: REPLICA_LAMBDAS_V2[i],
            emit_invalid_soft_bait: false,
        });
        let promo = LambdaWellsEval {
            lambda: 1.0,
            emit_invalid_soft_bait: false,
        };
        let handles: [&dyn PoseSearchEvaluator; 4] = [&evals[0], &evals[1], &evals[2], &evals[3]];
        let search = base_search(42, 4096);

        let (h0, d_h0) = run_steric_bank_factorial(
            handles,
            &promo,
            &search,
            StericBankCell::HardFresh,
            &|_| true,
            None,
        )
        .unwrap();
        let (h1_a, d_h1_a) = run_steric_bank_factorial(
            handles,
            &promo,
            &search,
            StericBankCell::HardBank,
            &|_| true,
            None,
        )
        .unwrap();
        let (h1_b, d_h1_b) = run_steric_bank_factorial(
            handles,
            &promo,
            &search,
            StericBankCell::HardBank,
            &|_| true,
            None,
        )
        .unwrap();

        assert_eq!(d_h0.checkpoint_evals, d_h1_a.checkpoint_evals);
        assert_eq!(d_h0.bank_size_at_checkpoint, d_h1_a.bank_size_at_checkpoint);
        assert_eq!(h1_a.result, h1_b.result);
        assert_eq!(d_h1_a, d_h1_b);
        assert!(h0.work.joint_evaluations <= 4096);
    }

    #[test]
    fn low_scoring_soft_candidate_with_failed_hard_geometry_never_reaches_bank_or_output() {
        let evals = [0, 1, 2, 3].map(|i| LambdaWellsEval {
            lambda: REPLICA_LAMBDAS_V2[i],
            emit_invalid_soft_bait: true,
        });
        let promo = LambdaWellsEval {
            lambda: 1.0,
            emit_invalid_soft_bait: true,
        };
        let handles: [&dyn PoseSearchEvaluator; 4] = [&evals[0], &evals[1], &evals[2], &evals[3]];
        let search = base_search(77, 4096);
        // Reject any pose with x < -0.5 as invalid hard geometry.
        let geom_ok = |c: &CandidatePose| c.heavy_coords[0].x >= -0.5;

        let (res, diag) = run_steric_bank_factorial(
            handles,
            &promo,
            &search,
            StericBankCell::StericBank,
            &geom_ok,
            None,
        )
        .unwrap();
        assert!(res
            .result
            .candidates
            .iter()
            .all(|c| c.heavy_coords[0].x >= -0.5 && c.energy.search_objective > -50.0));
        if let Some(best) = &res.result.best_search_pose {
            assert!(best.heavy_coords[0].x >= -0.5);
        }
        assert_eq!(diag.exchange_attempts, 0);
        assert_eq!(diag.exchange_accepts, 0);
    }

    #[test]
    fn empty_bank_falls_back_to_preassigned_fresh_starts_and_records_underfill() {
        let evals = [0, 1, 2, 3].map(|i| LambdaWellsEval {
            lambda: REPLICA_LAMBDAS_V2[i],
            emit_invalid_soft_bait: false,
        });
        let promo = LambdaWellsEval {
            lambda: 1.0,
            emit_invalid_soft_bait: false,
        };
        let handles: [&dyn PoseSearchEvaluator; 4] = [&evals[0], &evals[1], &evals[2], &evals[3]];
        let search = base_search(88, 2048);
        // Reject all hard geometry during initialization+prefix? No: allow slot 1 (soft) only,
        // or reject x < 100 for hard slots so hard bank is empty, while keeping slots initialized!
        // Note: if geometry_valid returns false, slots still initialize walker_pose/energy!
        let (res, diag) = run_steric_bank_factorial(
            handles,
            &promo,
            &search,
            StericBankCell::StericBank,
            &|_| false,
            None,
        )
        .unwrap();
        assert_eq!(diag.bank_size_at_checkpoint, 0);
        assert_eq!(diag.bank_restarts_applied, 0);
        assert_eq!(diag.bank_underfill, 2);
        assert_eq!(diag.fresh_restarts_applied, 4);
        assert!(res.result.candidates.is_empty());
    }

    #[test]
    fn cooperative_promotes_before_restart_and_charges_same_reserve() {
        let evals = REPLICA_LAMBDAS_V2.map(|lambda| LambdaWellsEval {
            lambda,
            emit_invalid_soft_bait: true,
        });
        let handles: [&dyn PoseSearchEvaluator; WIDTH] =
            [&evals[0], &evals[1], &evals[2], &evals[3]];
        let search = base_search(42, 4096);
        // Only promoted soft-slot candidates may qualify. The original
        // hard-only prefix cannot seed the bank under this test predicate.
        let geometry = |c: &CandidatePose| !c.chain_id.is_multiple_of(WIDTH);
        let (legacy, old) = run_steric_bank_factorial(
            handles,
            &evals[0],
            &search,
            StericBankCell::StericBank,
            &geometry,
            None,
        )
        .unwrap();
        assert!(!old.cooperative);
        assert_eq!(old.checkpoint_promotion_work, LocalOptWork::default());
        assert_eq!(old.bank_size_at_checkpoint, 0);
        assert_eq!(old.bank_restarts_applied, 0);

        let run = || run_steric_cooperative(handles, &evals[0], &search, &geometry, None);
        let (result, diag) = run().unwrap();
        let (replayed, replay_diag) = run().unwrap();
        assert!(diag.cooperative);
        assert!(diag.checkpoint_promotion_work.joint_evaluations > 0);
        assert!(diag.checkpoint_soft_promotions_qualified > 0);
        assert!(diag.bank_size_at_checkpoint > 0);
        assert!(diag.bank_restarts_applied > 0);
        let d = &diag.detail;
        assert!(d.bank_insertions > 0);
        assert!(d.checkpoint_promotions_attempted >= diag.checkpoint_soft_promotions_qualified);
        assert_eq!(d.hard_archive_entries, diag.soft_promotions_qualified);
        assert_eq!(d.fresh_restarts_installed, 0);
        assert_eq!(d.fresh_restarts_rejected, diag.fresh_restarts_applied);
        assert_eq!(d.fresh_restarts_failed_local, 0);
        let mut sum = d.initialization;
        charge_work(&mut sum, d.mutation);
        charge_work(&mut sum, d.fresh_restart);
        assert_eq!(sum, diag.search_work);
        let counts = &result.result.accounting;
        assert_eq!(
            d.solves,
            counts.init_attempts + counts.proposals_attempted + diag.soft_promotions_attempted
        );
        assert_eq!(diag.exchange_attempts, 0);
        assert_eq!(diag.exchange_accepts, 0);
        assert_eq!(diag.promotion_budget, old.promotion_budget);
        assert!(
            diag.checkpoint_promotion_work.checked_total().unwrap() <= diag.promotion_budget / 2
        );
        assert!(diag.promotion_work.checked_total().unwrap() <= diag.promotion_budget);
        assert_eq!(
            result.work.checked_total().unwrap(),
            diag.search_work.checked_total().unwrap()
                + diag.promotion_work.checked_total().unwrap()
        );
        assert!(result.work.checked_total().unwrap() <= 4096);
        assert!(legacy.work.checked_total().unwrap() <= 4096);
        assert_eq!(result.result, replayed.result);
        assert_eq!(result.work, replayed.work);
        assert_eq!(diag, replay_diag);
        assert!(!result.result.candidates.is_empty());
        for candidate in &result.result.candidates {
            let hard = evals[0].evaluate_pose(&candidate.pose).unwrap();
            assert!(
                (hard.energy.search_objective - candidate.energy.search_objective).abs() < 1e-10
            );
        }
    }

    #[test]
    fn cooperative_rejects_failed_hard_geometry_and_never_restarts_from_soft_energy() {
        let evals = REPLICA_LAMBDAS_V2.map(|lambda| LambdaWellsEval {
            lambda,
            emit_invalid_soft_bait: true,
        });
        let handles: [&dyn PoseSearchEvaluator; WIDTH] =
            [&evals[0], &evals[1], &evals[2], &evals[3]];
        let (result, diag) =
            run_steric_cooperative(handles, &evals[0], &base_search(77, 4096), &|_| false, None)
                .unwrap();
        assert!(diag.checkpoint_promotion_work.joint_evaluations > 0);
        assert_eq!(diag.checkpoint_soft_promotions_qualified, 0);
        assert_eq!(diag.soft_promotions_qualified, 0);
        assert_eq!(diag.bank_size_at_checkpoint, 0);
        assert_eq!(diag.bank_restarts_applied, 0);
        assert!(result.result.candidates.is_empty());
        assert!(result.result.best_search_pose.is_none());
    }

    #[test]
    fn exact_budget_accounting_zero_exchanges_and_exhausted_promotion_budget() {
        let evals = [0, 1, 2, 3].map(|i| LambdaWellsEval {
            lambda: REPLICA_LAMBDAS_V2[i],
            emit_invalid_soft_bait: false,
        });
        let promo = LambdaWellsEval {
            lambda: 1.0,
            emit_invalid_soft_bait: false,
        };
        let handles: [&dyn PoseSearchEvaluator; 4] = [&evals[0], &evals[1], &evals[2], &evals[3]];
        let search = base_search(99, 1024);

        let (res, diag) = run_steric_bank_factorial(
            handles,
            &promo,
            &search,
            StericBankCell::StericFresh,
            &|_| true,
            None,
        )
        .unwrap();
        assert_eq!(diag.exchange_attempts, 0);
        assert_eq!(diag.exchange_accepts, 0);
        assert_eq!(diag.promotion_budget, reference_reserve_v2(1024));
        assert!(diag.promotion_work.joint_evaluations <= diag.promotion_budget);
        assert_eq!(
            res.work.joint_evaluations,
            diag.search_work.joint_evaluations + diag.promotion_work.joint_evaluations
        );
        assert!(res.work.joint_evaluations <= 1024);
    }

    type Trace = Vec<(u64, f64, HardLineage)>;

    fn traced(
        evals: &[LambdaWellsEval; WIDTH],
        search: &SearchConfig,
        geometry: &dyn Fn(&CandidatePose) -> bool,
    ) -> (CountedMcSearchResult, StericBankDiagnostics, Trace) {
        let handles: [&dyn PoseSearchEvaluator; WIDTH] =
            [&evals[0], &evals[1], &evals[2], &evals[3]];
        let seen = std::cell::RefCell::new(Trace::new());
        let (res, diag) = run_steric_cooperative_with_lineage(
            handles,
            &evals[0],
            search,
            geometry,
            &|c, l| {
                let hard = evals[0].evaluate_pose(&c.pose).unwrap();
                assert!((hard.energy.search_objective - c.energy.search_objective).abs() < 1e-10);
                assert_eq!(
                    (l.seed, l.ligand_identity_hash),
                    (search.seed, search.ligand_identity_hash)
                );
                assert_ne!(l.root_id, 0);
                assert_eq!(l.proposal_index, c.proposal_index);
                assert_eq!(l.slot, c.chain_id);
                assert_eq!(
                    l.source_epoch.is_none(),
                    matches!(
                        l.event,
                        LineageEvent::Initialization | LineageEvent::FreshRestart
                    )
                );
                seen.borrow_mut()
                    .push((c.candidate_id, c.energy.search_objective, *l))
            },
            None,
        )
        .unwrap();
        let plain = run_steric_cooperative(handles, &evals[0], search, geometry, None).unwrap();
        assert_eq!(res.result, plain.0.result);
        assert_eq!(res.work, plain.0.work);
        assert_eq!(diag, plain.1);
        (res, diag, seen.into_inner())
    }

    fn lambda_wells(bait: bool) -> [LambdaWellsEval; WIDTH] {
        REPLICA_LAMBDAS_V2.map(|lambda| LambdaWellsEval {
            lambda,
            emit_invalid_soft_bait: bait,
        })
    }

    #[test]
    fn lineage_observer_is_inert_and_traces_promoted_donors() {
        let evals = lambda_wells(true);
        let search = base_search(42, 4096);
        let soft_only = |c: &CandidatePose| !c.chain_id.is_multiple_of(WIDTH);
        let (_, _, probe) = traced(&evals, &search, &soft_only);
        // Hard slots become eligible only after every checkpoint promotion,
        // so the bank holds promoted donors alone.
        let cutoff = probe
            .iter()
            .filter(|t| t.2.event == LineageEvent::CheckpointPromotion)
            .map(|t| t.0)
            .max()
            .unwrap();
        let geometry = move |c: &CandidatePose| soft_only(c) || c.candidate_id > cutoff;
        let (res, diag, trace) = traced(&evals, &search, &geometry);
        let (_, replay_diag, replay) = traced(&evals, &search, &geometry);
        assert_eq!(diag, replay_diag);
        assert_eq!(trace, replay);
        assert_eq!(trace.len(), diag.detail.hard_archive_entries);
        assert!(!res.result.candidates.is_empty());
        let by_id: std::collections::HashMap<u64, &(u64, f64, HardLineage)> =
            trace.iter().map(|t| (t.0, t)).collect();
        assert_eq!(by_id.len(), trace.len(), "emitted IDs are never reused");

        let mut donor_descendants = 0;
        for (id, _, l) in &trace {
            assert_eq!(l.seed, 42);
            assert_eq!(l.current_level, 0);
            assert_eq!(REPLICA_LAMBDAS_V2[l.current_level], 1.0);
            assert_eq!(l.source_level, l.original_slot % WIDTH);
            match l.event {
                LineageEvent::CheckpointPromotion | LineageEvent::TerminalPromotion => {
                    // Parent is the soft queue entry, not an emitted candidate.
                    assert!(l
                        .parent_id
                        .is_some_and(|p| p < *id && !by_id.contains_key(&p)));
                    assert!(l.source_epoch.is_some() && l.slot % WIDTH != 0);
                    assert_eq!((l.original_slot, l.restart_generation), (l.slot, 0));
                    assert_eq!(l.promotion_generation, 1);
                    assert!(REPLICA_LAMBDAS_V2[l.source_level] < 1.0);
                }
                LineageEvent::SuffixMc if l.source == LineageSource::Bank => {
                    let parent = l.parent_id.expect("a mutation requires a parent");
                    let (_, _, d) = by_id
                        .get(&parent)
                        .copied()
                        .expect("this fixture emits every post-restart parent");
                    if d.event == LineageEvent::CheckpointPromotion {
                        donor_descendants += 1;
                        assert_eq!(l.root_id, d.root_id);
                        assert_eq!((l.original_slot, l.source_level), (d.slot, d.slot % WIDTH));
                        assert_ne!(l.original_slot % WIDTH, 0);
                        assert_eq!((l.restart_generation, l.promotion_generation), (1, 1));
                    }
                }
                _ => {}
            }
        }
        assert!(diag.bank_restarts_applied > 0);
        assert!(donor_descendants > 0, "promoted donors reach descendants");
        assert!(trace
            .iter()
            .any(|t| t.2.event == LineageEvent::FreshRestart && t.2.parent_id.is_none()));
    }

    #[test]
    fn lineage_parent_follows_acceptance_and_fresh_roots_replace_donor_roots() {
        let evals = lambda_wells(false);
        let mut search = base_search(7, 4096);
        search.temperature_energy = 0.0;
        let (_, diag, trace) = traced(&evals, &search, &|_| true);
        let mut phases: Vec<_> = trace.iter().map(|t| t.2.event).collect();
        phases.dedup();
        assert_eq!(
            phases,
            [
                LineageEvent::Initialization,
                LineageEvent::PrefixMc,
                LineageEvent::CheckpointPromotion,
                LineageEvent::FreshRestart,
                LineageEvent::SuffixMc,
                LineageEvent::TerminalPromotion,
            ]
        );
        assert!(trace.windows(2).all(|pair| pair[0].0 < pair[1].0));
        let by_id: std::collections::HashMap<u64, &(u64, f64, HardLineage)> =
            trace.iter().map(|t| (t.0, t)).collect();
        assert_eq!(by_id.len(), trace.len());
        // Oracle: with T = 0 a mutation is accepted exactly when it does not
        // raise the objective, so the parent is the last accepted state.
        let mut cur: [Option<(u64, f64)>; SLOTS] = [None; SLOTS];
        let (mut rejected_eligible, mut fresh, mut fallback_count) = (0, 0, 0);
        for (id, e, l) in &trace {
            match l.event {
                LineageEvent::Initialization | LineageEvent::FreshRestart => {
                    assert_eq!(
                        (l.source_level, l.current_level, l.promotion_generation),
                        (0, 0, 0)
                    );
                    assert_eq!(
                        l.restart_generation,
                        usize::from(l.event == LineageEvent::FreshRestart)
                    );
                    assert_eq!(
                        (l.parent_id, l.root_id, l.original_slot),
                        (None, *id, l.slot)
                    );
                    cur[l.slot] = Some((*id, *e));
                    fresh += usize::from(l.event == LineageEvent::FreshRestart);
                    if l.event == LineageEvent::FreshRestart {
                        if RECIPIENT_SLOTS[..FRESH_PREFIX].contains(&l.slot) {
                            assert_eq!(l.source, LineageSource::Fresh);
                        } else {
                            assert!(RECIPIENT_SLOTS[FRESH_PREFIX..].contains(&l.slot));
                            assert_eq!(l.source, LineageSource::FreshFallback);
                            fallback_count += 1;
                        }
                    }
                }
                LineageEvent::PrefixMc | LineageEvent::SuffixMc => {
                    if l.event == LineageEvent::PrefixMc {
                        assert_eq!(
                            (l.source, l.restart_generation),
                            (LineageSource::Independent, 0)
                        );
                    }
                    let p = l.parent_id.expect("a mutation requires a parent");
                    if Some(p) != cur[l.slot].map(|c| c.0) {
                        // First mutation after a bank donation: parent is the donor.
                        assert_eq!(l.source, LineageSource::Bank);
                        let d = by_id.get(&p).expect("this fixture emits each donor");
                        assert_eq!(
                            (l.root_id, l.original_slot),
                            (d.2.root_id, d.2.original_slot)
                        );
                        cur[l.slot] = Some((p, d.1));
                    }
                    let (_, current) = cur[l.slot].expect("this fixture emits each starting state");
                    if *e <= current {
                        cur[l.slot] = Some((*id, *e));
                    } else {
                        rejected_eligible += 1;
                    }
                }
                _ => {}
            }
        }
        assert!(
            rejected_eligible > 0,
            "eligible but Metropolis-rejected case"
        );
        assert_eq!(fresh, diag.detail.fresh_restarts_installed);
        assert_eq!(fallback_count, diag.bank_underfill);
        assert_eq!(fresh, FRESH_PREFIX + fallback_count);
        // The one-member bank underfills one donor slot, whose fresh start
        // is a root and whose descendants keep the fallback source.
        assert_eq!(diag.bank_underfill, 1);
        let fallback = trace
            .iter()
            .find(|t| t.2.source == LineageSource::FreshFallback);
        let (fid, _, f) = fallback.unwrap();
        assert_eq!(
            (f.event, f.parent_id, f.root_id),
            (LineageEvent::FreshRestart, None, *fid)
        );
        assert!(trace.iter().any(|t| t.2.event == LineageEvent::SuffixMc
            && t.2.source == LineageSource::FreshFallback
            && t.2.root_id == *fid));
    }

    fn linear_tree_kinematics(torsions: usize) -> fd_core::MolecularKinematics {
        let coords = (0..=torsions + 1)
            .map(|i| Vec3::new(i as f64, (i % 2) as f64 * 0.5, 0.0))
            .collect();
        let joints = (0..torsions)
            .map(|j| fd_core::TorsionJoint {
                parent_atom: j,
                child_atom: j + 1,
                moving_atoms: (j + 1..=torsions + 1).collect(),
            })
            .collect();
        fd_core::MolecularKinematics::new(coords, Vec3::ZERO, joints).unwrap()
    }

    #[test]
    fn partial_restart_child_replaces_only_distal_subtree_and_keeps_rigid_frame() {
        let mut parent = Pose::identity(5);
        parent.translation = Vec3::new(1.5, -2.0, 3.25);
        parent.orientation =
            fd_core::UnitQuaternion::from_rotation_vector(Vec3::new(0.0, 0.0, 0.7)).unwrap();
        parent.torsions = vec![0.1, 0.2, 0.3, 0.4, 0.5];

        let mut fresh = Pose::identity(5);
        fresh.translation = Vec3::new(-4.0, 5.0, -6.0);
        fresh.orientation =
            fd_core::UnitQuaternion::from_rotation_vector(Vec3::new(1.2, 0.0, 0.0)).unwrap();
        fresh.torsions = vec![-1.1, -1.2, -1.3, -1.4, -1.5];

        // Interleaved sibling branches: distal subtree mask 0b10101 (joints 0, 2, 4).
        let mask = fragment_mask(&[5, 5, 0, 1, 2]).unwrap();
        assert_eq!(mask, 0b10101);
        let child = partial_restart_child(&parent, &fresh, mask).unwrap();
        assert_eq!(child.translation, parent.translation);
        assert_eq!(child.orientation, parent.orientation);
        assert_eq!(child.torsions, [-1.1, 0.2, -1.3, 0.4, -1.5]);

        // No proper subtree (mask == 0) or identical masked torsions returns None.
        assert!(partial_restart_child(&parent, &fresh, 0).is_none());
        let mut same = fresh.clone();
        same.torsions[0] = parent.torsions[0];
        same.torsions[2] = parent.torsions[2];
        same.torsions[4] = parent.torsions[4];
        assert!(partial_restart_child(&parent, &same, mask).is_none());
    }

    #[test]
    fn partial_restart_validates_strict_tree_and_falls_back_without_proper_subtree() {
        struct FixedTorsions(usize);
        impl PoseSearchEvaluator for FixedTorsions {
            fn active_torsions(&self) -> usize {
                self.0
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }
            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                let x = pose.translation.x;
                let t_sum: f64 = pose.torsions.iter().map(|t| t.cos()).sum();
                let e = x.cos() + t_sum;
                let mut grad = vec![-x.sin(), 0.0, 0.0, 0.0, 0.0, 0.0];
                grad.extend(pose.torsions.iter().map(|t| -t.sin()));
                Ok(PoseEvaluation {
                    energy: PoseEnergy {
                        intermolecular: e,
                        search_objective: e,
                        ..Default::default()
                    },
                    atom_coords: vec![pose.translation],
                    param_gradient: grad,
                })
            }
        }

        let search = base_search(42, 512);
        // Mismatched torsion count fails early with zero work.
        let eval3 = FixedTorsions(3);
        let kin2 = linear_tree_kinematics(2);
        let err = run_crossover_ablation(
            [&eval3; WIDTH],
            &eval3,
            &search,
            CrossoverMode::PartialRestart(&kin2),
            &|_| true,
            &|_| {},
            None,
        )
        .unwrap_err();
        assert!(matches!(err.error, SearchError::EvaluatorMismatch(_)));
        assert_eq!(err.task_work, [LocalOptWork::default()]);

        // Over-cap (>64 torsions, fragment_tree_indices() == None) fails early with zero work.
        let eval65 = FixedTorsions(65);
        let coords = (0..130).map(|i| Vec3::new(i as f64, 0.0, 0.0)).collect();
        let joints = (0..65)
            .map(|j| fd_core::TorsionJoint {
                parent_atom: 2 * j,
                child_atom: 2 * j + 1,
                moving_atoms: vec![2 * j + 1],
            })
            .collect();
        let wide = fd_core::MolecularKinematics::new(coords, Vec3::ZERO, joints).unwrap();
        assert!(wide.fragment_tree_indices().is_none());
        let err = run_crossover_ablation(
            [&eval65; WIDTH],
            &eval65,
            &search,
            CrossoverMode::PartialRestart(&wide),
            &|_| true,
            &|_| {},
            None,
        )
        .unwrap_err();
        assert!(matches!(err.error, SearchError::EvaluatorMismatch(_)));
        assert_eq!(err.task_work, [LocalOptWork::default()]);

        // 1-torsion ligand has no proper subtree (mask == Some(0)) and falls back to fresh starts.
        let eval1 = FixedTorsions(1);
        let kin1 = linear_tree_kinematics(1);
        let (partial, diag) = run_crossover_ablation(
            [&eval1; WIDTH],
            &eval1,
            &search,
            CrossoverMode::PartialRestart(&kin1),
            &|_| true,
            &|_| {},
            None,
        )
        .unwrap();
        let (baseline, mut base_diag) = run_steric_cooperative_re(
            [&eval1; WIDTH],
            &eval1,
            &search,
            8.try_into().unwrap(),
            &|_| true,
            &|_| {},
            None,
        )
        .unwrap();
        assert_eq!(
            diag.crossover,
            Some(CrossoverWork {
                fragment_mask: Some(0),
                ..Default::default()
            })
        );
        base_diag.crossover = diag.crossover;
        assert_eq!(diag, base_diag);
        assert_eq!(partial.result.candidates, baseline.result.candidates);
    }

    #[test]
    fn partial_restart_preserves_parent_frame_charges_solves_and_has_no_energy_inheritance() {
        struct ThreeTorsionEval;
        impl PoseSearchEvaluator for ThreeTorsionEval {
            fn active_torsions(&self) -> usize {
                3
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }
            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                // Energy depends on translation x and every torsion so any distal
                // change produces a distinct hard energy.
                let x = pose.translation.x;
                let t = &pose.torsions;
                let e = (x - 1.0).powi(2) + 2.0 * t[0].sin() + 3.0 * t[1].cos() + 4.0 * t[2].sin();
                Ok(PoseEvaluation {
                    energy: PoseEnergy {
                        intermolecular: e,
                        search_objective: e,
                        ..Default::default()
                    },
                    atom_coords: vec![pose.translation],
                    param_gradient: vec![
                        2.0 * (x - 1.0),
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        2.0 * t[0].cos(),
                        -3.0 * t[1].sin(),
                        4.0 * t[2].cos(),
                    ],
                })
            }
        }

        // Linear 3-torsion chain: parents = [3, 0, 1] -> fragment_mask = 0b110
        // (distal subtree joints 1 and 2; root joint 0 and rigid frame retained).
        let kin = linear_tree_kinematics(3);
        let expected_mask = 0b110u64;
        let eval = ThreeTorsionEval;
        let mut search = base_search(42, 150);
        // Single evaluation per local solve so checkpoint starts are directly
        // observable as the returned candidate poses (zero gradient steps).
        search.local_opt.max_evaluations = 1;
        search.local_opt.max_iterations = 1;
        search.mutation_probs.translation = 0.0;
        search.mutation_probs.torsion = 0.0;
        search.initial_poses = Some(
            (0..SLOTS)
                .map(|slot| {
                    let mut p = Pose::identity(3);
                    // Distinct rigid frames and root torsions per hard slot so
                    // bank parents are unambiguous and > 2 Å apart.
                    p.translation = Vec3::new(-4.0 + 2.5 * (slot / WIDTH) as f64, 0.5, -0.5);
                    p.orientation = fd_core::UnitQuaternion::from_rotation_vector(Vec3::new(
                        0.0,
                        0.0,
                        0.2 * (slot / WIDTH) as f64,
                    ))
                    .unwrap();
                    p.torsions = vec![0.15 * (slot / WIDTH + 1) as f64, 0.5, -0.5];
                    p
                })
                .collect(),
        );

        let expected_fresh: [Pose; FRESH_PREFIX] = std::array::from_fn(|i| {
            let mut rng = derive_domain_rng(
                search.seed,
                search.ligand_identity_hash,
                RECIPIENT_SLOTS[i],
                CHECKPOINT_FRESH_DOMAIN,
                0,
                i,
            );
            sample_initial_pose(&mut rng, &search.search_box, 3).unwrap()
        });

        let observed = std::cell::RefCell::new(Vec::<CandidatePose>::new());
        let (res, diag) = run_crossover_ablation(
            [&eval; WIDTH],
            &eval,
            &search,
            CrossoverMode::PartialRestart(&kin),
            &|_| true,
            &|c| observed.borrow_mut().push(c.clone()),
            None,
        )
        .unwrap();
        let work = diag.crossover.unwrap();
        assert_eq!(work.fragment_mask, Some(expected_mask));
        assert_eq!(work.restart_skips, None);
        assert_eq!(work.attempted, 2);
        assert_eq!(work.installed, 2);
        assert_eq!(
            work.evaluations,
            diag.detail.fresh_restart.joint_evaluations
        );
        assert_eq!(work.evaluations, 2);
        assert!(res.work.checked_total().unwrap() <= 150);

        let epoch = EpochBudget::new(150);
        let seen = observed.into_inner();
        // Identify the two best bank parents from the prefix (slots 0, 4, 8, 12).
        let mut hard_parents: Vec<&CandidatePose> = seen
            .iter()
            .filter(|c| c.chain_id.is_multiple_of(WIDTH) && c.proposal_index == 0)
            .collect();
        hard_parents.sort_by(|a, b| bank_energy_order(a, b));
        assert!(hard_parents.len() >= 2);

        for (idx, &slot) in RECIPIENT_SLOTS[..FRESH_PREFIX].iter().enumerate() {
            let (prefix, _) = epoch.slot_quota(slot).unwrap();
            // Prefix ran 1 init + (prefix - 1) mutations, so checkpoint solve has proposal_index == prefix.
            let child = seen
                .iter()
                .find(|c| c.chain_id == slot && c.proposal_index == prefix)
                .expect("checkpoint partial-restart child observed");
            let parent = hard_parents[idx];
            // Rigid frame and non-mask torsion 0 match bank parent identically.
            assert_eq!(child.pose.translation, parent.pose.translation);
            assert_eq!(child.pose.orientation, parent.pose.orientation);
            assert_eq!(child.pose.torsions[0], parent.pose.torsions[0]);
            // Distal subtree torsions (1, 2) match this slot's fresh checkpoint stream.
            assert_eq!(child.pose.torsions[1], expected_fresh[idx].torsions[1]);
            assert_eq!(child.pose.torsions[2], expected_fresh[idx].torsions[2]);
            // No energy inheritance: child energy equals exact hard evaluation of child pose.
            let exact = eval.evaluate_pose(&child.pose).unwrap().energy;
            assert_eq!(child.energy, exact);
            assert_ne!(
                child.energy.search_objective,
                parent.energy.search_objective
            );
        }

        // Deterministic replay.
        let (replay, replay_diag) = run_crossover_ablation(
            [&eval; WIDTH],
            &eval,
            &search,
            CrossoverMode::PartialRestart(&kin),
            &|_| true,
            &|_| {},
            None,
        )
        .unwrap();
        assert_eq!(res.result, replay.result);
        assert_eq!(res.work, replay.work);
        assert_eq!(diag, replay_diag);

        // Single-parent bank: both slots 0 and 4 restart from rank-1 bank parent with
        // distinct per-slot random fresh distal torsions.
        let one_parent_seen = std::cell::RefCell::new(Vec::<CandidatePose>::new());
        let (_, one_diag) = run_crossover_ablation(
            [&eval; WIDTH],
            &eval,
            &search,
            CrossoverMode::PartialRestart(&kin),
            &|c| {
                // Only allow slot 0 during prefix (so bank has exactly 1 member),
                // then allow checkpoint children on slots 0 and 4.
                let (prefix, _) = epoch.slot_quota(c.chain_id).unwrap();
                c.chain_id == 0 || (c.chain_id == 4 && c.proposal_index >= prefix)
            },
            &|c| one_parent_seen.borrow_mut().push(c.clone()),
            None,
        )
        .unwrap();
        assert_eq!(one_diag.bank_size_at_checkpoint, 1);
        assert_eq!(one_diag.bank_restarts_applied, 1);
        assert_eq!(one_diag.bank_underfill, 1);
        let one_work = one_diag.crossover.unwrap();
        assert_eq!(one_work.attempted, 2);
        assert_eq!(one_work.installed, 2);
        // Slot 12 underfilled into a regular fresh fallback (not a child), so fresh_restart == 3 while child evaluations == 2.
        assert_eq!(one_work.evaluations, 2);
        assert_eq!(one_diag.detail.fresh_restart.joint_evaluations, 3);
        let one_seen = one_parent_seen.into_inner();
        let sole_parent = one_seen
            .iter()
            .find(|c| c.chain_id == 0 && c.proposal_index == 0)
            .unwrap();
        let child0 = one_seen
            .iter()
            .find(|c| c.chain_id == 0 && c.proposal_index == epoch.slot_quota(0).unwrap().0)
            .unwrap();
        let child4 = one_seen
            .iter()
            .find(|c| c.chain_id == 4 && c.proposal_index == epoch.slot_quota(4).unwrap().0)
            .unwrap();
        for (idx, child) in [child0, child4].into_iter().enumerate() {
            assert_eq!(child.pose.translation, sole_parent.pose.translation);
            assert_eq!(child.pose.orientation, sole_parent.pose.orientation);
            assert_eq!(child.pose.torsions[0], sole_parent.pose.torsions[0]);
            assert_eq!(child.pose.torsions[1], expected_fresh[idx].torsions[1]);
            assert_eq!(child.pose.torsions[2], expected_fresh[idx].torsions[2]);
        }
        assert_ne!(child0.pose.torsions[1..], child4.pose.torsions[1..]);

        // Rejected child local solve: charged to crossover.attempted & evaluations,
        // NOT installed, and walker does not inherit parent energy/pose.
        let (_, rej_diag) = run_crossover_ablation(
            [&eval; WIDTH],
            &eval,
            &search,
            CrossoverMode::PartialRestart(&kin),
            &|c| {
                let (prefix, _) = epoch.slot_quota(c.chain_id).unwrap();
                !(RECIPIENT_SLOTS[..FRESH_PREFIX].contains(&c.chain_id)
                    && c.proposal_index == prefix)
            },
            &|_| {},
            None,
        )
        .unwrap();
        let rej_work = rej_diag.crossover.unwrap();
        assert_eq!(rej_work.attempted, 2);
        assert_eq!(rej_work.installed, 0);
        assert_eq!(rej_work.evaluations, 2);
        assert_eq!(rej_diag.detail.fresh_restarts_rejected, 2);
        assert_eq!(rej_diag.detail.fresh_restarts_installed, 0);
    }
}
