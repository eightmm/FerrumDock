//! Conformational space annealing (CSA) search with a diversity bank
//! (P1 #21).
//!
//! A bank of locally minimized poses is refined in rounds. Each round selects
//! parent seeds from bank members not yet used in the current sweep, derives
//! children by mutation or by crossover with another bank member, minimizes
//! them in one evaluator batch, and offers them to the bank under a distance
//! cutoff `D_cut` that shrinks from `initial_cutoff_angstrom` to
//! `final_cutoff_angstrom`.
//!
//! Bank rule (Lee et al. style, nearest member only): a child within `D_cut`
//! of its nearest member replaces that member only if lower in energy;
//! otherwise it replaces the worst member only if lower in energy (or fills a
//! free slot). Pairwise separation `>= D_cut` is therefore NOT an invariant,
//! because only the nearest member is compared; the final reported modes go
//! through `cluster_top_k` like the MC strategy.
//!
//! Defaults are untuned starting points, not calibrated against docking
//! benchmarks. Random streams use a CSA-specific domain mixed into the ligand
//! identity, so they never coincide with `mc-chains` streams.

use crate::mc_search::{
    derive_stream_rng, CandidatePose, CountedBatchSearchError, CountedLocalOptResult,
    CountedMcSearchResult, LocalOptWork, McSearchResult, Pcg64, PoseSearchEvaluator, RngPhase,
    SearchAccounting, SearchBoxBounds, SearchConfig, SearchError, SearchStopReason,
};
use crate::rmsd::{
    cluster_top_k, compute_rmsd, direct_rmsd, ordinary_rmsd_coords, ClusteringConfig,
    DiversePoseCandidate, RmsdMetric, ValidatedAutomorphismGroup,
};
use fd_core::{wrap_angle_pi, EvalError, Pose, UnitQuaternion, Vec3};
use std::borrow::Cow;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

/// Mixed into `ligand_identity_hash` so CSA streams are disjoint from MC.
const CSA_STREAM_DOMAIN: u64 = 0xC5A0_0000_0000_0001;

/// How the next seed is chosen among bank members unused in this sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParentSelection {
    /// Lowest `search_objective` first; ties by `(chain_id, proposal_index,
    /// candidate_id)`.
    LowestEnergyUnused,
    /// Uniformly random among unused members (deterministic stream).
    RandomUnused,
}

/// Relative weights of child-generation operators. Must be finite,
/// non-negative and sum to a positive value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OperatorWeights {
    pub mutation: f64,
    /// Root frame from the seed, torsions from a second bank member. Ignored
    /// (mutation is used) when the ligand has no torsions or the bank holds a
    /// single member.
    pub crossover: f64,
}

impl Default for OperatorWeights {
    fn default() -> Self {
        Self {
            mutation: 0.7,
            crossover: 0.3,
        }
    }
}

impl OperatorWeights {
    pub fn validate(&self) -> Result<(), SearchError> {
        let ok = |w: f64| w.is_finite() && w >= 0.0;
        if !ok(self.mutation) || !ok(self.crossover) {
            return Err(SearchError::InvalidConfig(
                "CSA operator weights must be finite and non-negative",
            ));
        }
        if self.mutation + self.crossover <= 0.0 {
            return Err(SearchError::InvalidConfig(
                "CSA operator weights must have a positive sum",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CsaConfig {
    /// Bank capacity and number of initial random seeds.
    pub bank_size: usize,
    pub rounds: usize,
    /// Parent seeds consumed per round.
    pub seeds_per_round: usize,
    pub children_per_seed: usize,
    /// Rounds over which `D_cut` decays geometrically; afterwards it stays at
    /// `final_cutoff_angstrom`.
    pub cutoff_decay_rounds: usize,
    pub initial_cutoff_angstrom: f64,
    pub final_cutoff_angstrom: f64,
    pub parent_selection: ParentSelection,
    pub operator_weights: OperatorWeights,
}

impl Default for CsaConfig {
    fn default() -> Self {
        Self {
            bank_size: 16,
            rounds: 16,
            seeds_per_round: 4,
            children_per_seed: 4,
            cutoff_decay_rounds: 12,
            initial_cutoff_angstrom: 4.0,
            final_cutoff_angstrom: 1.0,
            parent_selection: ParentSelection::LowestEnergyUnused,
            operator_weights: OperatorWeights::default(),
        }
    }
}

impl CsaConfig {
    pub fn validate(&self) -> Result<(), SearchError> {
        if self.bank_size == 0 || self.seeds_per_round == 0 || self.children_per_seed == 0 {
            return Err(SearchError::InvalidConfig(
                "CSA bank_size, seeds_per_round and children_per_seed must be positive",
            ));
        }
        if self.rounds == 0 || self.cutoff_decay_rounds == 0 {
            return Err(SearchError::InvalidConfig(
                "CSA rounds and cutoff_decay_rounds must be positive",
            ));
        }
        let (a, b) = (self.initial_cutoff_angstrom, self.final_cutoff_angstrom);
        if !a.is_finite() || !b.is_finite() || b <= 0.0 || a < b {
            return Err(SearchError::InvalidConfig(
                "CSA cutoffs must be finite with 0 < final <= initial",
            ));
        }
        self.operator_weights.validate()
    }

    /// `D_cut` for a 1-based `round`: geometric from initial (round 1) to
    /// final (round `cutoff_decay_rounds`), then constant. Monotone
    /// non-increasing and never below `final_cutoff_angstrom`.
    pub fn cutoff_for_round(&self, round: usize) -> f64 {
        let steps = self.cutoff_decay_rounds.saturating_sub(1).max(1) as f64;
        let t = (round.saturating_sub(1) as f64 / steps).min(1.0);
        let d = self.initial_cutoff_angstrom
            * (self.final_cutoff_angstrom / self.initial_cutoff_angstrom).powf(t);
        d.max(self.final_cutoff_angstrom)
    }
}

/// Outcome of offering one candidate to the bank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BankDecision {
    Inserted,
    ReplacedNearest { rmsd_angstrom: f64 },
    ReplacedWorst,
    Rejected,
}

impl BankDecision {
    pub const fn accepted(self) -> bool {
        !matches!(self, Self::Rejected)
    }
}

/// Bounded diversity bank of candidates.
#[derive(Clone, Debug)]
pub struct CsaBank {
    members: Vec<CandidatePose>,
    used: Vec<bool>,
    capacity: usize,
    distance: BankDistance,
    // A false value conservatively disables energy-only rejection for the
    // lifetime of the bank. Invalid/overflowing RMSD pairs must still error.
    ordinary_members: bool,
}

#[derive(Clone, Debug)]
enum BankDistance {
    Direct,
    Symmetric(ValidatedAutomorphismGroup),
    // Preserve offer()'s original validation order, including the first
    // insertion (which does not compare a pair).
    Invalid(RmsdMetric),
}

impl BankDistance {
    fn below(&self, a: &[Vec3], b: &[Vec3], cutoff: f64) -> Result<Option<f64>, SearchError> {
        let r = match self {
            Self::Direct => direct_rmsd(a, b)?,
            Self::Symmetric(group) => return Ok(group.rmsd_below(a, b, cutoff)?),
            Self::Invalid(metric) => compute_rmsd(a, b, metric)?.rmsd_angstrom,
        };
        Ok((r < cutoff).then_some(r))
    }

    fn accepts_length(&self, n: usize) -> bool {
        match self {
            Self::Direct => n > 0,
            Self::Symmetric(group) => group.atom_count() == n,
            Self::Invalid(_) => false,
        }
    }
}

pub(crate) fn energy_order(a: &CandidatePose, b: &CandidatePose) -> std::cmp::Ordering {
    (a.energy.search_objective + 0.0)
        .total_cmp(&(b.energy.search_objective + 0.0))
        .then_with(|| a.tie_break_key().cmp(&b.tie_break_key()))
}

impl CsaBank {
    pub fn new(capacity: usize, metric: RmsdMetric) -> Result<Self, SearchError> {
        if capacity == 0 {
            return Err(SearchError::InvalidConfig(
                "CSA bank capacity must be positive",
            ));
        }
        Ok(Self {
            members: Vec::new(),
            used: Vec::new(),
            capacity,
            distance: match metric {
                RmsdMetric::DirectAtomOrder => BankDistance::Direct,
                RmsdMetric::SymmetryAware(ref group) => match group.to_validated() {
                    Ok(g) => BankDistance::Symmetric(g),
                    Err(_) => BankDistance::Invalid(metric),
                },
            },
            ordinary_members: true,
        })
    }

    pub fn members(&self) -> &[CandidatePose] {
        &self.members
    }
    pub fn len(&self) -> usize {
        self.members.len()
    }
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Offer a candidate under cutoff `d_cut`. A non-finite energy or `d_cut`
    /// is an error, never a silent rejection.
    pub fn offer(
        &mut self,
        candidate: CandidatePose,
        d_cut: f64,
    ) -> Result<BankDecision, SearchError> {
        self.offer_candidate(Cow::Owned(candidate), d_cut)
    }

    pub(crate) fn offer_borrowed(
        &mut self,
        candidate: &CandidatePose,
        d_cut: f64,
    ) -> Result<BankDecision, SearchError> {
        self.offer_candidate(Cow::Borrowed(candidate), d_cut)
    }

    fn offer_candidate(
        &mut self,
        candidate: Cow<'_, CandidatePose>,
        d_cut: f64,
    ) -> Result<BankDecision, SearchError> {
        if !d_cut.is_finite() || d_cut <= 0.0 {
            return Err(SearchError::InvalidConfig(
                "CSA d_cut must be finite and positive",
            ));
        }
        if !candidate.energy.is_finite() {
            return Err(SearchError::Evaluation(EvalError::NonFinite(
                "CSA candidate energy",
            )));
        }
        let coords = &candidate.heavy_coords;
        // This bound guarantees finite differences, squared norms and their
        // sum even for usize::MAX atoms. For unusual inputs, run the original
        // checked RMSD path so malformed or overflowing data keep their errors.
        let ordinary = self.ordinary_members
            && self.distance.accepts_length(coords.len())
            && self
                .members
                .first()
                .is_none_or(|m| m.heavy_coords.len() == coords.len())
            && ordinary_rmsd_coords(coords);
        let worst = (self.members.len() == self.capacity).then(|| {
            (0..self.members.len())
                .max_by(|&i, &j| energy_order(&self.members[i], &self.members[j]))
                .expect("positive capacity")
        });
        if ordinary && worst.is_some_and(|i| !energy_order(&candidate, &self.members[i]).is_lt()) {
            // The offer cannot beat the global worst, hence cannot replace
            // its nearest member either.
            return Ok(BankDecision::Rejected);
        }

        let mut threshold = d_cut;
        let mut nearest = None;
        for (slot, member) in self.members.iter().enumerate() {
            if let Some(rmsd) = self
                .distance
                .below(&member.heavy_coords, coords, threshold)?
            {
                // Strict comparison keeps the lowest slot when distances tie.
                threshold = rmsd;
                nearest = Some(slot);
            }
        }
        let (replace, decision) = match nearest {
            Some(slot) => (
                Some(slot),
                BankDecision::ReplacedNearest {
                    rmsd_angstrom: threshold,
                },
            ),
            None => (worst, BankDecision::ReplacedWorst),
        };
        if let Some(slot) = replace {
            if !energy_order(&candidate, &self.members[slot]).is_lt() {
                return Ok(BankDecision::Rejected);
            }
            self.members[slot] = candidate.into_owned();
            self.used[slot] = false;
            self.ordinary_members &= ordinary;
            Ok(decision)
        } else {
            self.members.push(candidate.into_owned());
            self.used.push(false);
            self.ordinary_members &= ordinary;
            Ok(BankDecision::Inserted)
        }
    }

    fn offer_batch<E: PoseSearchEvaluator + ?Sized>(
        &mut self,
        evaluator: &E,
        offers: Vec<CandidatePose>,
        cutoff: f64,
    ) -> Result<usize, SearchError> {
        if offers.is_empty() {
            return Ok(0);
        }
        let selector = evaluator
            .population_diversity()
            .filter(|_| matches!(self.distance, BankDistance::Direct));
        let Some(selector) = selector else {
            let mut accepted = 0;
            for candidate in offers {
                accepted += usize::from(self.offer(candidate, cutoff)?.accepted());
            }
            return Ok(accepted);
        };
        let poses: Vec<_> = self.members.iter().chain(&offers).collect();
        let decisions = selector.select(
            crate::mc_search::PopulationMode::CsaBank,
            &poses,
            self.len(),
            self.capacity.min(poses.len()),
            cutoff,
        )?;
        if decisions.len() != offers.len() {
            return Err(SearchError::EvaluatorMismatch("CSA decision count"));
        }
        let mut accepted = 0;
        for (candidate, update) in offers.into_iter().zip(decisions) {
            if let Some(slot) = update {
                // Membership comes from a device selector; the host has not
                // certified its coordinates for the energy-only shortcut.
                self.ordinary_members = false;
                if slot == self.members.len() && slot < self.capacity {
                    self.members.push(candidate);
                    self.used.push(false);
                } else if slot < self.members.len() {
                    self.members[slot] = candidate;
                    self.used[slot] = false;
                } else {
                    return Err(SearchError::EvaluatorMismatch("invalid CSA bank slot"));
                }
                accepted += 1;
            }
        }
        Ok(accepted)
    }

    /// Pick up to `count` unused members as seeds and mark them used. When no
    /// unused member remains other than those already picked in this call, a
    /// new sweep begins: all flags are cleared except already-chosen members so
    /// one call never duplicates a parent. Returns bank indices in selection order.
    pub fn select_parents(
        &mut self,
        count: usize,
        rng: &mut Pcg64,
        mode: ParentSelection,
    ) -> Vec<usize> {
        let mut chosen = Vec::new();
        for _ in 0..count.min(self.members.len()) {
            let mut unused: Vec<usize> = (0..self.members.len())
                .filter(|&i| !self.used[i] && !chosen.contains(&i))
                .collect();
            if unused.is_empty() {
                self.used.iter_mut().for_each(|u| *u = false);
                for &idx in &chosen {
                    self.used[idx] = true;
                }
                unused = (0..self.members.len())
                    .filter(|i| !chosen.contains(i))
                    .collect();
                if unused.is_empty() {
                    break;
                }
            }
            let pick = match mode {
                ParentSelection::LowestEnergyUnused => *unused
                    .iter()
                    .min_by(|&&i, &&j| energy_order(&self.members[i], &self.members[j]))
                    .expect("unused is non-empty"),
                ParentSelection::RandomUnused => unused[(rng.next_u64() as usize) % unused.len()],
            };
            self.used[pick] = true;
            chosen.push(pick);
        }
        chosen
    }
}

fn sample_initial_pose(
    rng: &mut Pcg64,
    b: &SearchBoxBounds,
    torsions: usize,
) -> Result<Pose, EvalError> {
    let (lo, hi) = (b.min_corner(), b.max_corner());
    let translation = Vec3::new(
        rng.uniform_range(lo.x, hi.x),
        rng.uniform_range(lo.y, hi.y),
        rng.uniform_range(lo.z, hi.z),
    );
    let orientation = rng.uniform_rotation()?;
    let torsions = (0..torsions).map(|_| rng.uniform_range(-PI, PI)).collect();
    Ok(Pose {
        translation,
        orientation,
        torsions,
    })
}

fn mutate(
    pose: &Pose,
    rng_sel: &mut Pcg64,
    rng_val: &mut Pcg64,
    cfg: &SearchConfig,
) -> Result<Pose, EvalError> {
    let p = cfg.mutation_probs;
    let p_tor = if pose.torsions.is_empty() {
        0.0
    } else {
        p.torsion
    };
    let u = rng_sel.next_f64_unit() * (p.translation + p.rotation + p_tor);
    let mut t = pose.clone();
    if u < p.translation {
        t.translation = t.translation + rng_val.uniform_ball(cfg.translation_step_angstrom);
    } else if u < p.translation + p.rotation {
        let axis = rng_val.uniform_unit_sphere();
        let angle = rng_val.uniform_range(-cfg.rotation_step_rad, cfg.rotation_step_rad);
        t.orientation = UnitQuaternion::from_rotation_vector(axis * angle)?
            .mul(t.orientation)
            .canonicalize();
    } else {
        let idx = (rng_val.next_u64() as usize) % t.torsions.len();
        let delta = rng_val.uniform_range(-cfg.torsion_step_rad, cfg.torsion_step_rad);
        t.torsions[idx] = wrap_angle_pi(t.torsions[idx] + delta)?;
    }
    Ok(t)
}

fn heavy_coords(atom_coords: &[Vec3], heavy: &[usize]) -> Option<Vec<Vec3>> {
    heavy
        .iter()
        .map(|&i| atom_coords.get(i).copied().filter(|c| c.is_finite()))
        .collect()
}

pub(crate) struct PopulationWork {
    remaining: usize,
    unresolved: usize,
    indeterminate: bool,
    known: LocalOptWork,
}

impl PopulationWork {
    pub(crate) fn new(config: &SearchConfig) -> Self {
        Self {
            remaining: config.max_total_evaluations.unwrap_or(usize::MAX),
            unresolved: 0,
            indeterminate: false,
            known: LocalOptWork::default(),
        }
    }

    pub(crate) fn remaining(&self) -> usize {
        self.remaining
    }

    pub(crate) fn reserve(&mut self, evaluations: usize) -> Result<(), SearchError> {
        self.remaining =
            self.remaining
                .checked_sub(evaluations)
                .ok_or(SearchError::EvaluatorMismatch(
                    "population batch exceeds the evaluation budget",
                ))?;
        self.unresolved += evaluations;
        Ok(())
    }

    pub(crate) fn mark_indeterminate(&mut self) {
        self.indeterminate = true;
    }

    fn charge(&mut self, work: LocalOptWork) {
        self.known.joint_evaluations = self
            .known
            .joint_evaluations
            .saturating_add(work.joint_evaluations);
        self.known.energy_only_evaluations = self
            .known
            .energy_only_evaluations
            .saturating_add(work.energy_only_evaluations);
        self.known.other_evaluations = self
            .known
            .other_evaluations
            .saturating_add(work.other_evaluations);
    }

    pub(crate) fn settle(
        &mut self,
        budget: usize,
        work: LocalOptWork,
        indeterminate: bool,
    ) -> Result<(), SearchError> {
        self.charge(work);
        self.indeterminate |= indeterminate;
        let spent = work
            .joint_evaluations
            .checked_add(work.energy_only_evaluations)
            .and_then(|total| total.checked_add(work.other_evaluations));
        match spent {
            Some(spent) if spent <= budget && indeterminate => {
                self.unresolved -= spent;
            }
            Some(spent) if spent <= budget => {
                self.unresolved -= budget;
                self.remaining += budget - spent;
            }
            _ => {
                self.unresolved -= budget;
                return Err(SearchError::EvaluatorMismatch(
                    "local solve exceeded its evaluation reservation",
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn optimize_batch(
        &mut self,
        budgets: &[usize],
        optimize: impl FnOnce() -> Result<Vec<CountedLocalOptResult>, SearchError>,
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        self.reserve(budgets.iter().sum())?;
        let receipts = optimize()?;
        let mut error = None;
        // A failed batch can still contain completed work. Settle the reported
        // starts in order; missing receipts leave their reservations unresolved.
        for (&budget, receipt) in budgets.iter().zip(&receipts) {
            if let Err(mismatch) = self.settle(budget, receipt.work, receipt.is_indeterminate()) {
                error.get_or_insert(mismatch);
            } else if receipt.is_indeterminate() {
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
        if receipts.len() != budgets.len() {
            self.mark_indeterminate();
            error.get_or_insert(SearchError::EvaluatorMismatch(
                "optimize_batch returned mismatched result count",
            ));
        }
        match error {
            Some(error) => Err(error),
            None => Ok(receipts),
        }
    }

    pub(crate) fn finish(
        self,
        result: Result<McSearchResult, SearchError>,
    ) -> Result<CountedMcSearchResult, CountedBatchSearchError> {
        match result {
            Ok(mut result) => {
                result.accounting.total_joint_evaluations = self.known.joint_evaluations;
                result.accounting.total_energy_only_evaluations =
                    self.known.energy_only_evaluations;
                Ok(CountedMcSearchResult {
                    result,
                    work: self.known,
                })
            }
            Err(error) => Err(CountedBatchSearchError {
                error,
                task_work: vec![self.known],
                task_unresolved_evaluations: vec![self.unresolved],
                task_indeterminate_evaluations: vec![self.indeterminate || self.unresolved != 0],
            }),
        }
    }
}

/// Run CSA with the evaluator's batched local minimization.
///
/// `search.max_total_evaluations` is one shared pool: each local run gets
/// `min(local_opt.max_evaluations, remaining)` and the search stops when the
/// pool is empty. `search.num_chains`, `proposals_per_chain` and the MC
/// Metropolis fields are not used. `proposals_accepted_mc` /
/// `proposals_rejected_mc` count bank acceptance and rejection.
pub fn run_csa_search<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    csa: &CsaConfig,
    cancel: Option<&AtomicBool>,
) -> Result<McSearchResult, SearchError> {
    run_csa_search_counted(evaluator, search, csa, cancel)
        .map(|counted| counted.result)
        .map_err(|failure| failure.error)
}

/// Run CSA while retaining reported work on success or failure. Exact counts
/// require receipts from [`PoseSearchEvaluator::optimize_batch_counted`].
/// A fatal error returns a ledger for one task. A cancellation signal takes
/// effect before dispatch or when a local receipt reports a guard denial.
pub fn run_csa_search_counted<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    csa: &CsaConfig,
    cancel: Option<&AtomicBool>,
) -> Result<CountedMcSearchResult, CountedBatchSearchError> {
    let mut work = PopulationWork::new(search);
    let result = run_csa(evaluator, search, csa, cancel, &mut work);
    work.finish(result)
}

fn track_best(best: &mut Option<CandidatePose>, candidate: &CandidatePose) {
    if best
        .as_ref()
        .is_none_or(|b| energy_order(candidate, b).is_lt())
    {
        *best = Some(candidate.clone());
    }
}

#[allow(clippy::too_many_arguments)]
fn run_batch_aligned<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    heavy: &[usize],
    starts: &[Pose],
    slots: &[usize],
    proposal_index: usize,
    is_cancelled: &dyn Fn() -> bool,
    work: &mut PopulationWork,
    acct: &mut SearchAccounting,
    next_id: &mut u64,
) -> Result<(Vec<Option<CandidatePose>>, usize), SearchError> {
    let mut plan = work.remaining();
    let mut budgets = Vec::with_capacity(starts.len());
    for _ in starts {
        let b = search.local_opt.max_evaluations.min(plan);
        plan -= b;
        budgets.push(b);
    }
    let run = budgets.iter().take_while(|&&b| b > 0).count();
    let (starts, budgets, slots) = (&starts[..run], &budgets[..run], &slots[..run]);
    if run == 0 {
        return Ok((Vec::new(), 0));
    }
    let outcomes = work.optimize_batch(budgets, || {
        evaluator.optimize_batch_counted(starts, &search.local_opt, budgets)
    })?;
    acct.cancelled |= is_cancelled()
        && outcomes
            .iter()
            .any(CountedLocalOptResult::evaluation_denied);
    let mut out = Vec::with_capacity(run);
    for (slot, receipt) in slots.iter().zip(outcomes) {
        match receipt.result {
            Ok(o) => {
                acct.total_local_iterations += o.iterations;
                let Some(hc) = heavy_coords(&o.atom_coords, heavy) else {
                    acct.proposals_rejected_local_failure += 1;
                    out.push(None);
                    continue;
                };
                if !o.termination.is_eligible() || !o.energy.is_finite() {
                    acct.proposals_rejected_local_failure += 1;
                    out.push(None);
                    continue;
                }
                if o.termination.is_truncated() {
                    acct.proposals_truncated_local += 1;
                }
                let violation = search.search_box.max_violation(&hc);
                let feasible = violation <= search.search_box.feasibility_tolerance_angstrom;
                let cand = CandidatePose {
                    candidate_id: *next_id,
                    chain_id: *slot,
                    proposal_index,
                    pose: o.pose,
                    energy: o.energy,
                    heavy_coords: hc,
                    atom_coords: o.atom_coords,
                    local_termination: o.termination,
                    local_truncated: o.termination.is_truncated(),
                    local_evaluations: o.evaluations,
                    local_iterations: o.iterations,
                    max_box_violation_angstrom: violation,
                    feasible,
                };
                *next_id += 1;
                out.push(Some(cand));
            }
            Err(_) => {
                acct.proposals_rejected_local_failure += 1;
                out.push(None);
            }
        }
    }
    Ok((out, run))
}

#[allow(clippy::too_many_arguments)]
fn initialize_bank<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    csa: &CsaConfig,
    torsions: usize,
    heavy: &[usize],
    id_hash: u64,
    is_cancelled: &dyn Fn() -> bool,
    work: &mut PopulationWork,
    acct: &mut SearchAccounting,
    bank: &mut CsaBank,
    best: &mut Option<CandidatePose>,
    next_id: &mut u64,
) -> Result<(), SearchError> {
    let d_init = csa.initial_cutoff_angstrom;
    for retry in 0..=search.max_init_retries_per_chain {
        if acct.cancelled || is_cancelled() {
            acct.cancelled = true;
            break;
        }
        let needed = csa.bank_size.saturating_sub(bank.len());
        if needed == 0 || work.remaining() == 0 {
            break;
        }
        let mut starts = Vec::new();
        let mut slots = Vec::new();
        for slot in 0..needed {
            let mut rng = derive_stream_rng(
                search.seed,
                id_hash,
                slot,
                RngPhase::Initialization,
                retry,
                bank.len(),
            );
            starts.push(match &search.initial_poses {
                Some(poses) => poses[slot].clone(),
                None => sample_initial_pose(&mut rng, &search.search_box, torsions)?,
            });
            slots.push(slot);
        }
        let (aligned, ran) = run_batch_aligned(
            evaluator,
            search,
            heavy,
            &starts,
            &slots,
            0,
            is_cancelled,
            work,
            acct,
            next_id,
        )?;
        acct.init_attempts += ran;
        let offers = aligned
            .into_iter()
            .flatten()
            .filter(|c| {
                track_best(best, c);
                if !c.feasible {
                    acct.proposals_infeasible += 1;
                }
                c.feasible
            })
            .collect();
        bank.offer_batch(evaluator, offers, d_init)?;
        if bank.len() >= csa.bank_size {
            break;
        }
    }
    acct.chains_initialized = bank.len();
    acct.chains_failed_initialization = csa.bank_size.saturating_sub(bank.len());
    Ok(())
}

fn finalize_csa_result(
    search: &SearchConfig,
    bank: &CsaBank,
    best: Option<CandidatePose>,
    acct: SearchAccounting,
    budget_exhausted: bool,
) -> Result<McSearchResult, SearchError> {
    if bank.is_empty() {
        return Ok(McSearchResult {
            candidates: Vec::new(),
            best_search_pose: best,
            stop_reason: if acct.cancelled {
                SearchStopReason::Cancelled
            } else {
                SearchStopReason::AllChainsFailedInitialization
            },
            accounting: acct,
        });
    }
    let final_cfg = ClusteringConfig {
        rmsd_cutoff: search.archive_rmsd_cutoff,
        max_modes: search.num_modes,
        energy_window: search.energy_window,
        metric: search.rmsd_metric.clone(),
    };
    let candidates = cluster_top_k(bank.members(), &final_cfg)?;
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
        best_search_pose: best,
        stop_reason,
        accounting: acct,
    })
}

fn run_csa<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    csa: &CsaConfig,
    cancel: Option<&AtomicBool>,
    work: &mut PopulationWork,
) -> Result<McSearchResult, SearchError> {
    search.validate()?;
    csa.validate()?;
    let torsions = evaluator.active_torsions();
    search.validate_initial_poses(csa.bank_size, torsions)?;
    let heavy = evaluator.heavy_atom_indices();
    if heavy.is_empty() {
        return Err(SearchError::EvaluatorMismatch(
            "evaluator must expose at least one heavy atom",
        ));
    }
    let id_hash = search.ligand_identity_hash ^ CSA_STREAM_DOMAIN;
    let is_cancelled = || cancel.is_some_and(|f| f.load(Ordering::Relaxed));
    let mut acct = SearchAccounting {
        chains_requested: csa.bank_size,
        ..SearchAccounting::default()
    };
    let mut bank = CsaBank::new(csa.bank_size, search.rmsd_metric.clone())?;
    let mut best: Option<CandidatePose> = None;
    let mut next_id: u64 = 1;
    let mut budget_exhausted = false;

    initialize_bank(
        evaluator,
        search,
        csa,
        torsions,
        heavy,
        id_hash,
        &is_cancelled,
        work,
        &mut acct,
        &mut bank,
        &mut best,
        &mut next_id,
    )?;

    if bank.is_empty() {
        return finalize_csa_result(search, &bank, best, acct, false);
    }

    // Stage 2: rounds.
    let w = csa.operator_weights;
    let crossover_possible = torsions > 0;
    for round in 1..=csa.rounds {
        if acct.cancelled || is_cancelled() {
            acct.cancelled = true;
            break;
        }
        if work.remaining() == 0 {
            budget_exhausted = true;
            break;
        }
        let d_cut = csa.cutoff_for_round(round);
        let mut sel_rng =
            derive_stream_rng(search.seed, id_hash, 0, RngPhase::MoveSelection, round, 0);
        let parents = bank.select_parents(csa.seeds_per_round, &mut sel_rng, csa.parent_selection);
        let bank_len = bank.len();
        let mut starts = Vec::new();
        let mut slots = Vec::new();
        for &p in &parents {
            for j in 0..csa.children_per_seed {
                let mut op_rng = derive_stream_rng(
                    search.seed,
                    id_hash,
                    p,
                    RngPhase::MoveSelection,
                    round,
                    j + 1,
                );
                let mut val_rng =
                    derive_stream_rng(search.seed, id_hash, p, RngPhase::MoveValue, round, j + 1);
                let use_crossover = crossover_possible
                    && bank_len > 1
                    && op_rng.next_f64_unit() * (w.mutation + w.crossover) >= w.mutation;
                let seed_pose = &bank.members()[p].pose;
                let child = if use_crossover {
                    // Partner: any other member, uniformly.
                    let off = 1 + (val_rng.next_u64() as usize) % (bank_len - 1);
                    let partner = &bank.members()[(p + off) % bank_len].pose;
                    Pose {
                        translation: seed_pose.translation,
                        orientation: seed_pose.orientation,
                        torsions: partner.torsions.clone(),
                    }
                } else {
                    mutate(seed_pose, &mut op_rng, &mut val_rng, search)?
                };
                starts.push(child);
                slots.push(p);
            }
        }
        let (aligned, ran) = run_batch_aligned(
            evaluator,
            search,
            heavy,
            &starts,
            &slots,
            round,
            &is_cancelled,
            work,
            &mut acct,
            &mut next_id,
        )?;
        acct.proposals_attempted += ran;
        let offers: Vec<_> = aligned
            .into_iter()
            .flatten()
            .filter(|c| {
                track_best(&mut best, c);
                if !c.feasible {
                    acct.proposals_infeasible += 1;
                }
                c.feasible
            })
            .collect();
        let offered = offers.len();
        let accepted = bank.offer_batch(evaluator, offers, d_cut)?;
        acct.proposals_accepted_mc += accepted;
        acct.proposals_rejected_mc += offered - accepted;
    }
    if search.max_total_evaluations.is_some() && work.remaining() == 0 {
        budget_exhausted = true;
    }

    finalize_csa_result(search, &bank, best, acct, budget_exhausted)
}

/// Child-generation mode for comparing independent CSA children against short
/// Metropolis-coupled trajectories started from the same frozen CSA parent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsaChildTrajectoryMode {
    IndependentChildren,
    ShortMcTrajectory,
}

/// Configuration for the CSA short-MC vs independent-children controller.
#[derive(Clone, Debug, PartialEq)]
pub struct CsaChildTrajectoryConfig {
    pub csa: CsaConfig,
    pub mode: CsaChildTrajectoryMode,
    pub temperature_kcal_mol: f64,
}

impl Default for CsaChildTrajectoryConfig {
    fn default() -> Self {
        Self {
            csa: CsaConfig {
                children_per_seed: 4,
                operator_weights: OperatorWeights {
                    mutation: 1.0,
                    crossover: 0.0,
                },
                ..CsaConfig::default()
            },
            mode: CsaChildTrajectoryMode::ShortMcTrajectory,
            temperature_kcal_mol: 1.2,
        }
    }
}

impl CsaChildTrajectoryConfig {
    pub fn validate(&self) -> Result<(), SearchError> {
        self.csa.validate()?;
        if !self.temperature_kcal_mol.is_finite() || self.temperature_kcal_mol <= 0.0 {
            return Err(SearchError::InvalidConfig(
                "CSA short-MC temperature_kcal_mol must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Accounting and trajectory diagnostics from `run_csa_child_trajectory_counted`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CsaChildTrajectoryDiagnostics {
    pub blocks_completed: usize,
    pub proposals_missed_due_to_cap: usize,
    pub trajectory_uphill_accepted: usize,
    pub trajectory_rejected: usize,
    pub bank_accepted: usize,
    pub bank_rejected: usize,
}

/// Run counted CSA child-trajectory comparison (T07: independent mutations vs
/// short MC walk per frozen parent) while freezing bank membership during each
/// parent block and offering all eligible feasible local minima at block end.
pub fn run_csa_child_trajectory_counted<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    cfg: &CsaChildTrajectoryConfig,
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, CsaChildTrajectoryDiagnostics), CountedBatchSearchError> {
    let mut work = PopulationWork::new(search);
    let mut diag = CsaChildTrajectoryDiagnostics::default();
    let result = run_csa_child_trajectory(evaluator, search, cfg, cancel, &mut work, &mut diag);
    work.finish(result).map(|counted| (counted, diag))
}

fn run_csa_child_trajectory<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    cfg: &CsaChildTrajectoryConfig,
    cancel: Option<&AtomicBool>,
    work: &mut PopulationWork,
    diag: &mut CsaChildTrajectoryDiagnostics,
) -> Result<McSearchResult, SearchError> {
    search.validate()?;
    cfg.validate()?;
    let torsions = evaluator.active_torsions();
    search.validate_initial_poses(cfg.csa.bank_size, torsions)?;
    let heavy = evaluator.heavy_atom_indices();
    if heavy.is_empty() {
        return Err(SearchError::EvaluatorMismatch(
            "evaluator must expose at least one heavy atom",
        ));
    }
    let id_hash = search.ligand_identity_hash ^ CSA_STREAM_DOMAIN;
    let is_cancelled = || cancel.is_some_and(|f| f.load(Ordering::Relaxed));
    let mut acct = SearchAccounting {
        chains_requested: cfg.csa.bank_size,
        ..SearchAccounting::default()
    };
    let mut bank = CsaBank::new(cfg.csa.bank_size, search.rmsd_metric.clone())?;
    let mut best: Option<CandidatePose> = None;
    let mut next_id: u64 = 1;
    let mut budget_exhausted = false;

    initialize_bank(
        evaluator,
        search,
        &cfg.csa,
        torsions,
        heavy,
        id_hash,
        &is_cancelled,
        work,
        &mut acct,
        &mut bank,
        &mut best,
        &mut next_id,
    )?;

    if bank.is_empty() {
        return finalize_csa_result(search, &bank, best, acct, false);
    }

    for round in 1..=cfg.csa.rounds {
        if acct.cancelled || is_cancelled() {
            acct.cancelled = true;
            break;
        }
        if work.remaining() == 0 {
            budget_exhausted = true;
            break;
        }
        let d_cut = cfg.csa.cutoff_for_round(round);
        let mut sel_rng =
            derive_stream_rng(search.seed, id_hash, 0, RngPhase::MoveSelection, round, 0);
        let parents = bank.select_parents(
            cfg.csa.seeds_per_round,
            &mut sel_rng,
            cfg.csa.parent_selection,
        );

        let origin_poses: Vec<Pose> = parents
            .iter()
            .map(|&p| bank.members()[p].pose.clone())
            .collect();
        let mut current_poses = origin_poses.clone();
        let mut current_energies: Vec<f64> = parents
            .iter()
            .map(|&p| bank.members()[p].energy.search_objective)
            .collect();
        let lineage_ids: Vec<usize> = parents
            .iter()
            .map(|&p| bank.members()[p].candidate_id as usize)
            .collect();
        let mut pending_per_parent: Vec<Vec<CandidatePose>> = vec![Vec::new(); parents.len()];
        let mut completed_full_block = true;

        for step in 0..cfg.csa.children_per_seed {
            if acct.cancelled || is_cancelled() {
                acct.cancelled = true;
                completed_full_block = false;
                break;
            }
            if work.remaining() == 0 {
                budget_exhausted = true;
                completed_full_block = false;
                diag.proposals_missed_due_to_cap +=
                    (cfg.csa.children_per_seed - step) * parents.len();
                break;
            }
            let mut starts = Vec::with_capacity(parents.len());
            for idx in 0..parents.len() {
                let mut op_rng = derive_stream_rng(
                    search.seed,
                    id_hash,
                    lineage_ids[idx],
                    RngPhase::MoveSelection,
                    round,
                    step + 1,
                );
                let mut val_rng = derive_stream_rng(
                    search.seed,
                    id_hash,
                    lineage_ids[idx],
                    RngPhase::MoveValue,
                    round,
                    step + 1,
                );
                let source_pose = match cfg.mode {
                    CsaChildTrajectoryMode::IndependentChildren => &origin_poses[idx],
                    CsaChildTrajectoryMode::ShortMcTrajectory => &current_poses[idx],
                };
                starts.push(mutate(source_pose, &mut op_rng, &mut val_rng, search)?);
            }
            let (aligned, ran) = run_batch_aligned(
                evaluator,
                search,
                heavy,
                &starts,
                &parents,
                round * cfg.csa.children_per_seed + step,
                &is_cancelled,
                work,
                &mut acct,
                &mut next_id,
            )?;
            acct.proposals_attempted += ran;
            if ran < parents.len() {
                budget_exhausted = true;
                completed_full_block = false;
                diag.proposals_missed_due_to_cap +=
                    (parents.len() - ran) + (cfg.csa.children_per_seed - 1 - step) * parents.len();
            }

            for (idx, maybe_cand) in aligned.into_iter().enumerate() {
                let Some(cand) = maybe_cand else {
                    continue;
                };
                track_best(&mut best, &cand);
                if !cand.feasible {
                    acct.proposals_infeasible += 1;
                    continue;
                }
                pending_per_parent[idx].push(cand.clone());
                if matches!(cfg.mode, CsaChildTrajectoryMode::ShortMcTrajectory) {
                    let mut acc_rng = derive_stream_rng(
                        search.seed,
                        id_hash,
                        lineage_ids[idx],
                        RngPhase::Acceptance,
                        round,
                        step + 1,
                    );
                    let delta = cand.energy.search_objective - current_energies[idx];
                    let accepted = delta <= 0.0
                        || acc_rng.next_f64_unit() < (-delta / cfg.temperature_kcal_mol).exp();
                    if accepted {
                        if delta > 0.0 {
                            diag.trajectory_uphill_accepted += 1;
                        }
                        current_poses[idx] = cand.pose;
                        current_energies[idx] = cand.energy.search_objective;
                    } else {
                        diag.trajectory_rejected += 1;
                    }
                }
            }

            if !completed_full_block || acct.cancelled {
                break;
            }
        }

        let offers: Vec<CandidatePose> = pending_per_parent.into_iter().flatten().collect();
        let offered = offers.len();
        let accepted = bank.offer_batch(evaluator, offers, d_cut)?;
        acct.proposals_accepted_mc += accepted;
        acct.proposals_rejected_mc += offered - accepted;
        diag.bank_accepted += accepted;
        diag.bank_rejected += offered - accepted;
        if completed_full_block && !acct.cancelled {
            diag.blocks_completed += 1;
        }
    }

    if search.max_total_evaluations.is_some() && work.remaining() == 0 {
        budget_exhausted = true;
    }

    finalize_csa_result(search, &bank, best, acct, budget_exhausted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mc_search::{PoseEnergy, PoseEvaluation};
    use fd_core::EvalError;
    use std::sync::Mutex;

    fn rigid_pose(translation: Vec3) -> Pose {
        let mut pose = Pose::identity(0);
        pose.translation = translation;
        pose
    }

    struct ConvexTrapEval {
        calls: Mutex<usize>,
        reject_outside_box: bool,
    }

    impl ConvexTrapEval {
        fn new(reject_outside_box: bool) -> Self {
            Self {
                calls: Mutex::new(0),
                reject_outside_box,
            }
        }
    }

    impl PoseSearchEvaluator for ConvexTrapEval {
        fn active_torsions(&self) -> usize {
            0
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            *self.calls.lock().unwrap() += 1;
            let p = pose.translation;
            if self.reject_outside_box && p.x > 10.0 {
                return Ok(PoseEvaluation {
                    energy: PoseEnergy {
                        intermolecular: -999.0,
                        search_objective: -999.0,
                        ..PoseEnergy::default()
                    },
                    atom_coords: vec![p],
                    param_gradient: vec![0.0; 6],
                });
            }
            // Smooth basin + shifted well so moves change energy smoothly.
            let dx = p.x - 1.5;
            let dy = p.y + 0.5;
            let dz = p.z - 0.25;
            let e = -5.0 + 0.25 * (dx * dx + dy * dy + dz * dz) + 0.4 * (p.x * 1.7).cos();
            let gx = 0.5 * dx - 0.68 * (p.x * 1.7).sin();
            let gy = 0.5 * dy;
            let gz = 0.5 * dz;
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: e,
                    search_objective: e,
                    ..PoseEnergy::default()
                },
                atom_coords: vec![p],
                param_gradient: vec![gx, gy, gz, 0.0, 0.0, 0.0],
            })
        }
    }

    /// Evaluator whose minimum equals its start position modulo small fixed shift
    /// so we can precisely script uphill / downhill outcomes per proposal.
    struct FixedPointEval;

    impl PoseSearchEvaluator for FixedPointEval {
        fn active_torsions(&self) -> usize {
            0
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let p = pose.translation;
            // Energy depends monotonically on |x|: uphill as x moves away from 0,
            // small gradient so line search settles quickly within a couple calls.
            let e = -10.0 + 0.35 * p.x.abs() + 0.05 * (p.y * p.y + p.z * p.z);
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: e,
                    search_objective: e,
                    ..PoseEnergy::default()
                },
                atom_coords: vec![p],
                param_gradient: vec![0.0, 0.1 * p.y, 0.1 * p.z, 0.0, 0.0, 0.0],
            })
        }
    }

    fn base_search(seed: u64, budget: Option<usize>) -> SearchConfig {
        let mut s = SearchConfig::new(
            SearchBoxBounds::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(10.0, 10.0, 10.0)).unwrap(),
        );
        s.seed = seed;
        s.max_total_evaluations = budget;
        s.max_init_retries_per_chain = 0;
        s.local_opt.max_evaluations = 8;
        s.local_opt.max_iterations = 8;
        s.translation_step_angstrom = 1.5;
        s.num_modes = 8;
        s
    }

    #[test]
    fn csa_child_trajectory_one_step_matches_independent_bit_for_bit() {
        let eval = ConvexTrapEval::new(false);
        let mut search = base_search(77, Some(256));
        search.initial_poses = Some(
            (0..6)
                .map(|i| rigid_pose(Vec3::new(-3.0 + i as f64, 0.5, -0.5)))
                .collect(),
        );
        let csa = CsaConfig {
            bank_size: 6,
            rounds: 4,
            seeds_per_round: 3,
            children_per_seed: 1,
            operator_weights: OperatorWeights {
                mutation: 1.0,
                crossover: 0.0,
            },
            ..CsaConfig::default()
        };
        let (indep, d_indep) = run_csa_child_trajectory_counted(
            &eval,
            &search,
            &CsaChildTrajectoryConfig {
                csa: csa.clone(),
                mode: CsaChildTrajectoryMode::IndependentChildren,
                temperature_kcal_mol: 1.2,
            },
            None,
        )
        .unwrap();
        let (short, d_short) = run_csa_child_trajectory_counted(
            &eval,
            &search,
            &CsaChildTrajectoryConfig {
                csa,
                mode: CsaChildTrajectoryMode::ShortMcTrajectory,
                temperature_kcal_mol: 1.2,
            },
            None,
        )
        .unwrap();
        assert_eq!(indep.result.candidates, short.result.candidates);
        assert_eq!(indep.result.accounting, short.result.accounting);
        assert_eq!(indep.work, short.work);
        assert_eq!(d_indep.blocks_completed, d_short.blocks_completed);
        assert_eq!(d_indep.bank_accepted, d_short.bank_accepted);
        assert_eq!(d_indep.bank_rejected, d_short.bank_rejected);
    }

    #[test]
    fn csa_short_mc_handles_uphill_acceptance_rejection_and_offers_rejected_minima() {
        let eval = FixedPointEval;
        let mut search = base_search(101, Some(512));
        search.initial_poses = Some(vec![rigid_pose(Vec3::new(0.0, 0.0, 0.0))]);
        let mut cfg = CsaChildTrajectoryConfig::default();
        cfg.csa.bank_size = 1;
        cfg.csa.rounds = 12;
        cfg.csa.seeds_per_round = 1;
        cfg.csa.children_per_seed = 4;
        cfg.mode = CsaChildTrajectoryMode::ShortMcTrajectory;
        // High enough temperature to produce occasional uphill accepts and low-T enough for rejects,
        // or moderate T=0.5 kcal/mol with step=1.5A -> ~0.525 kcal/mol energy swings.
        cfg.temperature_kcal_mol = 0.5;
        let (short, diag) = run_csa_child_trajectory_counted(&eval, &search, &cfg, None).unwrap();
        assert_eq!(diag.blocks_completed, 12);
        assert!(
            diag.trajectory_uphill_accepted > 0 && diag.trajectory_rejected > 0,
            "expected both uphill acceptance and rejection: {diag:?}"
        );
        // Every feasible child in each 4-step block (12 * 4 = 48) must be offered to CSA bank.
        assert_eq!(diag.bank_accepted + diag.bank_rejected, 48);
        assert_eq!(
            short.result.accounting.proposals_accepted_mc
                + short.result.accounting.proposals_rejected_mc,
            48
        );
    }

    #[test]
    fn csa_child_trajectory_cap_truncation_settles_prefix_and_counts_missed() {
        let eval = FixedPointEval;
        // 2 initial poses use 2 evaluations; budget=7 allows at most 5 more
        // evaluations (stopping cleanly mid-block before 4 steps complete).
        let mut search = base_search(202, Some(7));
        search.local_opt.max_evaluations = 2;
        search.initial_poses = Some(vec![
            rigid_pose(Vec3::new(0.1, 0.0, 0.0)),
            rigid_pose(Vec3::new(-0.1, 0.0, 0.0)),
        ]);
        let mut cfg = CsaChildTrajectoryConfig::default();
        cfg.csa.bank_size = 2;
        cfg.csa.rounds = 3;
        cfg.csa.seeds_per_round = 2;
        cfg.csa.children_per_seed = 4;
        let (res, diag) = run_csa_child_trajectory_counted(&eval, &search, &cfg, None).unwrap();
        assert_eq!(
            res.result.stop_reason,
            SearchStopReason::EvaluationBudgetExhausted
        );
        assert!(res.work.joint_evaluations <= 7);
        assert!(
            diag.proposals_missed_due_to_cap > 0,
            "expected missed proposals due to cap: {diag:?}"
        );
        assert_eq!(
            diag.bank_accepted + diag.bank_rejected + res.result.accounting.proposals_infeasible,
            res.result.accounting.proposals_attempted
                - res.result.accounting.proposals_rejected_local_failure
        );
    }

    #[test]
    fn csa_child_trajectory_underfilled_bank_at_four_steps() {
        let eval = ConvexTrapEval::new(true);
        let mut search = base_search(303, Some(256));
        search.search_box =
            SearchBoxBounds::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(10.0, 10.0, 10.0)).unwrap();
        // 2 valid starts separated by > d_init inside the box, and 2 invalid starts outside box
        // (max_init_retries = 0 -> underfilled bank of size 2 < 4).
        search.local_opt.max_evaluations = 2;
        search.initial_poses = Some(vec![
            rigid_pose(Vec3::new(-4.0, 0.0, 0.0)),
            rigid_pose(Vec3::new(4.0, 0.0, 0.0)),
            rigid_pose(Vec3::new(20.0, 0.0, 0.0)),
            rigid_pose(Vec3::new(25.0, 0.0, 0.0)),
        ]);
        let mut cfg = CsaChildTrajectoryConfig::default();
        cfg.csa.bank_size = 4;
        cfg.csa.rounds = 2;
        cfg.csa.seeds_per_round = 4;
        cfg.csa.children_per_seed = 4;
        cfg.csa.initial_cutoff_angstrom = 1.0;
        cfg.csa.final_cutoff_angstrom = 0.5;
        let (res, diag) = run_csa_child_trajectory_counted(&eval, &search, &cfg, None).unwrap();
        assert_eq!(res.result.accounting.chains_initialized, 2);
        assert_eq!(res.result.accounting.chains_failed_initialization, 2);
        assert_eq!(diag.blocks_completed, 2);
        assert!(
            (16..=24).contains(&res.result.accounting.proposals_attempted),
            "unexpected proposals_attempted={}",
            res.result.accounting.proposals_attempted
        );
    }
}
