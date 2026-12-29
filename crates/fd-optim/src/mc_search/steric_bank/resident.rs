//! Host checkpoints for the fixed 16-walker v1 search. The explorer owns
//! mutation, local solves and acceptance until an interval boundary. Queue
//! reduction, hard promotions, restarts and ranking use the CPU controller.
use super::*;

const STEPS: usize = 64;
const BAD: SearchError = SearchError::EvaluatorMismatch("invalid steric exploration receipts");

/// One counted minimization, including failed attempts and rejected minima.
/// The lambda index is the offset in [1, .8, .6, .4]. Proposal indices are
/// one-based and continue across the checkpoint, including fresh restarts.
#[derive(Clone, Debug)]
pub struct ResidentSolve {
    pub slot: usize,
    pub lambda_index: usize,
    pub initialization: Option<usize>,
    pub proposal_index: usize,
    pub accepted: bool,
    pub receipt: CountedLocalOptResult,
}

/// A hard walker can consume a fresh proposal without replacing its current
/// pose. Bank donors consume no proposal. Neither operation resets the best.
#[derive(Clone, Debug)]
pub struct HardRestart {
    pub slot: usize,
    pub proposal_index: usize,
    pub replacement: Option<HardMinimum>,
}

/// The solver output needed to replace a hard current state without
/// re-evaluating the donor or copying its atom coordinates.
#[derive(Clone, Debug)]
pub struct HardMinimum {
    pub candidate_id: u64,
    pub pose: Pose,
    pub energy: PoseEnergy,
    pub gradient_norm: f64,
    pub max_box_violation_angstrom: f64,
}

impl HardMinimum {
    pub(super) fn new(c: &CandidatePose, gradient_norm: f64) -> Self {
        Self {
            candidate_id: c.candidate_id,
            pose: c.pose.clone(),
            energy: c.energy,
            gradient_norm,
            max_box_violation_angstrom: c.max_box_violation_angstrom,
        }
    }
}

pub trait ResidentExplorer {
    /// A scalar reference can opt out of grouped hard solves without a
    /// cancellation token. Promotion ordering and quotas stay unchanged.
    fn batch_promotions(&self) -> bool {
        true
    }

    /// No evaluation is permitted here. None starts a new prefix. Some starts
    /// the suffix without touching soft walker state, RNGs or historical bests.
    /// Quotas are per-slot remaining work for this epoch, never a shared pool.
    /// Reject unsupported scientific settings rather than substituting defaults.
    fn begin_epoch(
        &mut self,
        search: &SearchConfig,
        quotas: [usize; SLOTS],
        restarts: Option<&[HardRestart]>,
    ) -> Result<(), SearchError>;

    /// Return local solves, starting with initial solves in retry/slot
    /// order, then attempted mutations in round/slot order, stopping exactly
    /// at each slot's quota. A device error makes this interval indeterminate.
    fn advance(&mut self, steps: usize) -> Result<Vec<ResidentSolve>, SearchError>;

    /// Reject unsupported RE requests before any interval is charged.
    fn supports_exchange(&self) -> bool {
        false
    }

    /// Exchange disjoint neighbours inside each 4-slot ladder after a settled
    /// interval: `round` even uses edges (0,1),(2,3), odd uses (1,2). `draws`
    /// are open-unit values indexed by left slot; other entries are unused
    /// fillers. Walkers swap on the device, while quotas, streams and proposal
    /// counters stay with their slots. Each endpoint of an eligible pair
    /// (initialized, quota > 1) is charged one cross evaluation, even when the
    /// destination is invalid. `invalid_destinations` counts endpoints.
    fn exchange(
        &mut self,
        _round: usize,
        _draws: [f64; SLOTS],
    ) -> Result<ResidentExchange, SearchError> {
        Err(SearchError::InvalidConfig(
            "resident explorer does not support replica exchange",
        ))
    }
}

/// Receipt for one exchange sweep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentExchange {
    pub attempted_pairs: usize,
    pub accepted_pairs: usize,
    pub invalid_destinations: usize,
}

/// Opt-in observer for hard candidates produced by resident search.
pub type HardObserver<'a> = &'a dyn Fn(&CandidatePose, &HardLineage);

/// Experimental resident exploration. The hard evaluator serves both fresh
/// solves and hard-reference promotion. No soft evaluator runs on the host.
/// Without a cancellation token the hard evaluator can receive up to 16
/// independent promotion starts per call, in scalar dispatch order. A token
/// retains one-at-a-time dispatch for interruption between solves.
pub fn run_steric_cooperative_resident(
    explorer: &mut dyn ResidentExplorer,
    hard: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe: Option<HardObserver<'_>>,
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_steric_bank_policy(
        [hard; WIDTH],
        hard,
        search,
        BankPolicy::Cooperative,
        geometry_valid,
        &|_| {},
        &mut observe.map_or_else(LineageTracker::off, |f| LineageTracker::new(search, f)),
        cancel,
        Some(explorer),
    )
}

/// Opt-in resident replica exchange every `interval` proposal rounds. Without a
/// token, promotions are grouped as in [`run_steric_cooperative_resident`]. The
/// hard-lineage observer is not supported because walkers change source slots.
/// The v1 path is unchanged. The host does not mirror device walker states
/// after an accepted exchange; final candidates come only from hard promotion.
pub fn run_steric_cooperative_resident_re(
    explorer: &mut dyn ResidentExplorer,
    hard: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe: Option<HardObserver<'_>>,
    cancel: Option<&AtomicBool>,
    interval: std::num::NonZeroUsize,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    resident_exchange_policy(
        explorer,
        hard,
        search,
        geometry_valid,
        observe,
        cancel,
        BankPolicy::Fixed(interval),
    )
}

/// Research only: RE8 with reciprocal hard-bank children in the two fresh slots.
/// The host constructs each proposal; the hard evaluator pays for its suffix
/// solve. No energy or gradient crosses between parent and child. No lineage.
pub fn run_resident_crossover_re8(
    explorer: &mut dyn ResidentExplorer,
    hard: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    resident_exchange_policy(
        explorer,
        hard,
        search,
        geometry_valid,
        None,
        cancel,
        BankPolicy::Crossover8(CrossoverMode::Whole),
    )
}

fn resident_exchange_policy(
    explorer: &mut dyn ResidentExplorer,
    hard: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe: Option<HardObserver<'_>>,
    cancel: Option<&AtomicBool>,
    policy: BankPolicy<'_>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    if observe.is_some() || !explorer.supports_exchange() {
        return Err(CountedBatchSearchError {
            error: SearchError::InvalidConfig(
                "resident RE requires an exchange-capable explorer without a hard observer",
            ),
            task_work: vec![LocalOptWork::default()],
            task_unresolved_evaluations: vec![0],
            task_indeterminate_evaluations: vec![false],
        });
    }
    run_steric_bank_policy(
        [hard; WIDTH],
        hard,
        search,
        policy,
        geometry_valid,
        &|_| {},
        &mut LineageTracker::off(),
        cancel,
        Some(explorer),
    )
}

/// A successful solve must bind its work to the same validated molecular
/// layout even when it will only serve as a donor, not a final candidate.
pub(super) fn checked_gradient(
    receipt: &CountedLocalOptResult,
    search: &SearchConfig,
    torsions: usize,
    heavy: &[usize],
) -> Result<Option<f64>, SearchError> {
    let Ok(result) = &receipt.result else {
        return Ok(None);
    };
    if result.evaluations == 0
        || receipt.work != LocalOptWork::joint(result.evaluations)
        || result.iterations > search.local_opt.max_iterations
        || !result.energy.is_finite()
        || !result.gradient_norm.is_finite()
        || result.gradient_norm < 0.0
        || result.pose.torsions.len() != torsions
        || result.pose.validate().is_err()
        || result.atom_coords.iter().any(|x| !x.is_finite())
        || heavy.iter().any(|&index| index >= result.atom_coords.len())
    {
        return Err(BAD);
    }
    Ok(Some(result.gradient_norm))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_epoch(
    explorer: &mut dyn ResidentExplorer,
    restarts: Option<&[HardRestart]>,
    search: &SearchConfig,
    torsions: usize,
    heavy: &[usize],
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    observe_hard: &dyn Fn(&CandidatePose),
    lineage: &mut LineageTracker<'_>,
    cancelled: &dyn Fn() -> bool,
    slots: &mut [SlotWalker],
    pools: &mut CandidatePools,
    acct: &mut SearchAccounting,
    diag: &mut StericBankDiagnostics,
    outstanding: &mut OutstandingSolve,
    next_id: &mut u64,
    exchange_round: &mut usize,
) -> Result<(), SearchError> {
    let prefix = restarts.is_none();
    let cap = search.max_total_evaluations.ok_or(BAD)?;
    if cap >= u32::MAX as usize
        || search.max_init_retries_per_chain > 4
        || search.proposals_per_chain.saturating_mul(SLOTS) < cap - diag.promotion_budget
    {
        return Err(SearchError::InvalidConfig("resident steric search requires a finite u32 budget, at most four retries and sufficient proposal capacity"));
    }
    let available = |s: &SlotWalker| {
        if prefix {
            s.remaining_prefix
        } else if s.initialized {
            s.remaining_suffix
        } else {
            0
        }
    };
    let quotas = std::array::from_fn(|i| available(&slots[i]));
    if cancelled() || quotas.iter().all(|&q| q == 0) {
        acct.cancelled |= cancelled();
        return Ok(());
    }
    explorer.begin_epoch(search, quotas, restarts)?;
    let mut attempts = if prefix {
        search.max_init_retries_per_chain + 1
    } else {
        0
    };
    let interval = diag.exchange_interval;
    let mut proposal_step = 0usize;
    loop {
        if cancelled() {
            acct.cancelled = true;
            break;
        }
        let remaining = |s: &SlotWalker| {
            if s.initialized || attempts > 0 {
                available(s)
            } else {
                0
            }
        };
        let steps = slots.iter().map(remaining).max().unwrap_or(0).min(STEPS);
        let steps = if interval == 0 {
            steps
        } else {
            steps.min(interval - proposal_step % interval)
        };
        if steps == 0 {
            break;
        }
        let per_slot = search
            .local_opt
            .max_evaluations
            .saturating_mul(steps + attempts);
        let reserved: usize = slots.iter().map(|s| remaining(s).min(per_slot)).sum();
        outstanding.unresolved = reserved;
        outstanding.indeterminate = true;
        let rows = explorer.advance(steps)?;
        if rows.len() > (steps + attempts) * SLOTS {
            return Err(BAD);
        }

        // Charge the entire finished interval before any fallible admission.
        // Even a late bad slot must not erase work from other walkers.
        let mut joint = 0usize;
        let mut incomplete = false;
        for row in &rows {
            let work = row.receipt.work;
            if work != LocalOptWork::joint(work.joint_evaluations) {
                return Err(BAD);
            }
            incomplete |= row.receipt.is_indeterminate()
                || row.receipt.evaluation_denied()
                || work.joint_evaluations == 0;
            joint = joint.checked_add(work.joint_evaluations).ok_or(BAD)?;
        }
        if joint > reserved {
            return Err(BAD);
        }
        charge_work(&mut diag.search_work, LocalOptWork::joint(joint));
        outstanding.unresolved = reserved - joint;
        if incomplete {
            return Err(BAD);
        }
        let mut rows = rows.into_iter();
        let mut ran = 0usize;
        for round in 0..attempts + steps {
            let init = round < attempts;
            let mut ran_round = false;
            for (slot, sw) in slots.iter_mut().enumerate() {
                if sw.initialized == init || available(sw) == 0 {
                    continue;
                }
                ran_round |= !init;
                let row = rows.next().ok_or(BAD)?;
                let spent = row.receipt.work.joint_evaluations;
                let proposal = if init { 0 } else { sw.proposals_run + 1 };
                if row.slot != slot
                    || row.lambda_index != slot % WIDTH
                    || row.initialization != init.then_some(round)
                    || row.proposal_index != proposal
                    || spent > available(sw).min(search.local_opt.max_evaluations)
                {
                    return Err(BAD);
                }
                if prefix {
                    sw.remaining_prefix -= spent;
                } else {
                    sw.remaining_suffix -= spent;
                }
                if init {
                    acct.init_attempts += 1;
                    charge_work(&mut diag.detail.initialization, row.receipt.work);
                } else {
                    sw.proposals_run = proposal;
                    acct.proposals_attempted += 1;
                    charge_work(&mut diag.detail.mutation, row.receipt.work);
                }
                let gradient = checked_gradient(&row.receipt, search, torsions, heavy)?;
                let Some(cand) =
                    diag.detail
                        .finish(row.receipt, false, acct, next_id, |outcome, cid| {
                            outcome_to_candidate(outcome, slot, proposal, cid, heavy, search)
                        })
                else {
                    if row.accepted {
                        return Err(BAD);
                    }
                    acct.proposals_rejected_local_failure += usize::from(!init);
                    continue;
                };
                if init && !row.accepted {
                    return Err(BAD);
                }
                acct.proposals_truncated_local += usize::from(cand.local_truncated);
                if init {
                    lineage.install(slot, &cand, LineageSource::Independent);
                }
                let id = cand.candidate_id;
                let energy = cand.energy;
                let pose = pools.observe(
                    cand,
                    gradient,
                    proposal.saturating_sub(1) / SOFT_EPOCH_INTERVAL,
                    prefix,
                    search,
                    geometry_valid,
                    observe_hard,
                    lineage,
                    acct,
                    diag,
                )?;
                if row.accepted {
                    if !init {
                        lineage.accept(slot, id);
                    }
                    sw.initialized = true;
                    sw.pose = pose;
                    sw.energy = energy;
                    acct.proposals_accepted_mc += usize::from(!init);
                } else {
                    acct.proposals_rejected_mc += 1;
                }
            }
            ran += usize::from(ran_round);
        }
        if rows.next().is_some() {
            return Err(BAD);
        }
        *outstanding = OutstandingSolve::default();
        attempts = 0;
        proposal_step += ran;
        if interval != 0 && ran != 0 && proposal_step.is_multiple_of(interval) {
            if cancelled() {
                acct.cancelled = true;
                break;
            }
            exchange_sweep_resident(
                explorer,
                search,
                prefix,
                *exchange_round,
                slots,
                diag,
                outstanding,
            )?;
            *exchange_round += 1;
        }
    }
    Ok(())
}

/// Reserve both cross evaluations of each eligible edge, then charge them only
/// after the device receipt agrees with the host eligibility mirror. A failed
/// or inconsistent call leaves the reservation unresolved and indeterminate.
fn exchange_sweep_resident(
    explorer: &mut dyn ResidentExplorer,
    search: &SearchConfig,
    prefix: bool,
    round: usize,
    slots: &mut [SlotWalker],
    diag: &mut StericBankDiagnostics,
    outstanding: &mut OutstandingSolve,
) -> Result<(), SearchError> {
    let phase = |s: &SlotWalker| {
        if prefix {
            s.remaining_prefix
        } else {
            s.remaining_suffix
        }
    };
    let mut draws = [0.5; SLOTS];
    let mut pairs = [0; SLOTS / 2];
    let mut attempted = 0;
    for ladder in 0..SLOTS / WIDTH {
        for edge in exchange::edges(round) {
            let left = ladder * WIDTH + edge;
            draws[left] = derive_domain_rng(
                search.seed,
                search.ligand_identity_hash,
                ladder,
                u64::from_be_bytes(*b"SCREEx01"),
                round,
                edge,
            )
            .next_f64_open01();
            let (a, b) = (&slots[left], &slots[left + 1]);
            if exchange::eligible(a.initialized, phase(a))
                && exchange::eligible(b.initialized, phase(b))
            {
                pairs[attempted] = left;
                attempted += 1;
            }
        }
    }
    if attempted == 0 {
        return Ok(());
    }
    let reserved = attempted * 2;
    outstanding.unresolved = reserved;
    outstanding.indeterminate = true;
    let got = explorer.exchange(round, draws)?;
    if got.attempted_pairs != attempted
        || got.accepted_pairs > attempted
        || got.invalid_destinations > reserved - got.accepted_pairs * 2
    {
        return Err(BAD);
    }
    charge_work(&mut diag.search_work, LocalOptWork::joint(reserved));
    diag.cross_joint_evaluations += reserved;
    diag.cross_invalid_outcomes += got.invalid_destinations;
    diag.exchange_attempts += attempted;
    diag.exchange_accepts += got.accepted_pairs;
    for &left in &pairs[..attempted] {
        for s in &mut slots[left..=left + 1] {
            if prefix {
                s.remaining_prefix -= 1;
            } else {
                s.remaining_suffix -= 1;
            }
        }
    }
    *outstanding = OutstandingSolve::default();
    Ok(())
}

#[cfg(test)]
mod tests;
