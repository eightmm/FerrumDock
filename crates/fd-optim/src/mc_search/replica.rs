//! Counted host reference for temperature and steric replica exchange.

mod steric;
pub(super) use steric::{cross_energy, steric_log_alpha};
pub use steric::{
    reference_reserve_v2, run_replica_bh_v2, StericReplicaDiagnostics, REPLICA_LAMBDAS_V2,
};

use super::{
    derive_domain_rng, derive_stream_rng, run_mc_search_mixed_batch_counted,
    CountedBatchSearchError, CountedMcSearchResult, LocalOptOutcome, McTaskLayout,
    PoseSearchEvaluator, RngPhase, SearchConfig, SearchError, TaskSearchState,
};
use std::sync::atomic::{AtomicBool, Ordering};

pub const REPLICA_TEMPERATURES_V1: [f64; 4] = [0.6, 1.2, 2.4, 4.8];
pub const REPLICA_LADDERS_V1: usize = 4;
pub const REPLICA_EXCHANGE_INTERVAL_V1: usize = 8;
pub(super) const WIDTH: usize = REPLICA_TEMPERATURES_V1.len();
pub(super) const SLOTS: usize = WIDTH * REPLICA_LADDERS_V1;
const EXCHANGE_DOMAIN: u64 = u64::from_be_bytes(*b"REBHEx01");

/// Edge counts are indexed by ladder, then by its colder slot. Each scheduled pair
/// contributes to one attempt or one skip. The no-swap arm schedules no pairs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplicaDiagnostics {
    pub edge_attempts: [[usize; WIDTH - 1]; REPLICA_LADDERS_V1],
    pub edge_accepts: [[usize; WIDTH - 1]; REPLICA_LADDERS_V1],
    /// Cold → hot → cold passages per original walker ID.
    pub walker_round_trips: [usize; SLOTS],
    pub skipped_cancelled: usize,
    pub skipped_partial_round: usize,
    pub skipped_failed: usize,
    pub skipped_exhausted: usize,
    pub skipped_invalid: usize,
    /// Present only for the steric Hamiltonian experiment.
    pub steric: Option<Box<StericReplicaDiagnostics>>,
}

/// Work known at failure and diagnostics from exchange epochs already settled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaSearchFailure {
    pub failure: CountedBatchSearchError,
    pub diagnostics: Box<ReplicaDiagnostics>,
}

impl std::fmt::Display for ReplicaSearchFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.failure.error.fmt(f)
    }
}

impl std::error::Error for ReplicaSearchFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.failure.error)
    }
}

/// Run one task under the fixed four-ladder policy. Slot temperatures replace
/// the scalar MC temperature. Exchange uses cached search objectives and costs
/// zero evaluations. The same per-slot reservations and counted batch contract
/// as MC apply, including unresolved reservations on incomplete dispatch.
pub fn run_replica_bh_v1<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    exchange_enabled: bool,
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, ReplicaDiagnostics), ReplicaSearchFailure> {
    if search.num_chains != SLOTS {
        return Err(ReplicaSearchFailure {
            failure: CountedBatchSearchError::before_dispatch(
                SearchError::InvalidConfig("replica-bh@1 requires four ladders of four slots"),
                1,
            ),
            diagnostics: Box::default(),
        });
    }
    let mut controller = ReplicaController::new(exchange_enabled);
    let layout = McTaskLayout {
        active_torsions: evaluator.active_torsions(),
        heavy_atom_indices: evaluator.heavy_atom_indices(),
    };
    match run_mc_search_mixed_batch_counted(
        std::slice::from_ref(search),
        &[layout],
        cancel,
        Some(&mut controller),
        None,
        |_, starts, budgets| evaluator.optimize_batch_counted(starts, &search.local_opt, budgets),
    ) {
        Ok(mut results) => Ok((results.pop().expect("one task"), controller.diagnostics)),
        Err(mut failure) => {
            failure.task_indeterminate_evaluations[0] |=
                failure.task_unresolved_evaluations[0] != 0;
            Err(ReplicaSearchFailure {
                failure,
                diagnostics: Box::new(controller.diagnostics),
            })
        }
    }
}

pub(super) fn valid_pose(outcome: &LocalOptOutcome, torsions: usize) -> bool {
    outcome.pose.torsions.len() == torsions
        && outcome.pose.validate().is_ok()
        && outcome.atom_coords.iter().all(|v| v.is_finite())
}

// The maximum 53-bit midpoint rounds to exactly 1.0 in binary64.
// Preserve the legacy draw for every other integer.
fn open_uniform(bits: u64) -> f64 {
    let midpoint = (((bits >> 11) as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64));
    midpoint.min(f64::from_bits(1.0_f64.to_bits() - 1))
}

fn exchange_log_alpha(ti: f64, tj: f64, ei: f64, ej: f64) -> Option<f64> {
    if !(ti.is_finite()
        && ti > 0.0
        && tj.is_finite()
        && tj > 0.0
        && ei.is_finite()
        && ej.is_finite())
    {
        return None;
    }
    if ti == tj {
        return Some(0.0);
    }
    let exponent = (ti.recip() - tj.recip()) * (ei - ej);
    exponent.is_finite().then(|| exponent.min(0.0))
}

fn accept(log_alpha: f64, uniform: f64) -> bool {
    log_alpha.is_finite() && uniform > 0.0 && uniform < 1.0 && uniform.ln() < log_alpha.min(0.0)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RoundStatus {
    Missing,
    Failed,
    Completed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Passage {
    SeekingCold,
    FromCold,
    ReachedHot,
}

pub(super) struct ReplicaController<'a> {
    temperatures: [f64; WIDTH],
    enabled: bool,
    round: [RoundStatus; SLOTS],
    passage: [Passage; SLOTS],
    diagnostics: ReplicaDiagnostics,
    steric: Option<steric::StericController<'a>>,
}

impl ReplicaController<'_> {
    fn new(enabled: bool) -> Self {
        Self {
            temperatures: REPLICA_TEMPERATURES_V1,
            enabled,
            round: [RoundStatus::Missing; SLOTS],
            passage: std::array::from_fn(|id| {
                if id % WIDTH == 0 {
                    Passage::FromCold
                } else {
                    Passage::SeekingCold
                }
            }),
            diagnostics: ReplicaDiagnostics::default(),
            steric: None,
        }
    }

    pub(super) fn begin_round(&mut self) {
        self.round.fill(RoundStatus::Missing);
    }

    pub(super) fn attempted(&mut self, slot: usize) {
        self.round[slot] = RoundStatus::Failed;
    }

    pub(super) fn accept_proposal(
        &mut self,
        cfg: &SearchConfig,
        slot: usize,
        round: usize,
        delta: f64,
    ) -> bool {
        let exponent = -delta / self.temperatures[slot % WIDTH];
        if !exponent.is_finite() {
            return false;
        }
        self.round[slot] = RoundStatus::Completed;
        if exponent >= 0.0 {
            return true;
        }
        let mut rng = derive_stream_rng(
            cfg.seed,
            cfg.ligand_identity_hash,
            slot,
            RngPhase::Acceptance,
            round,
            0,
        );
        accept(exponent, open_uniform(rng.next_u64()))
    }

    fn visit(&mut self, walker: usize, destination: usize) {
        if destination == 0 {
            if self.passage[walker] == Passage::ReachedHot {
                self.diagnostics.walker_round_trips[walker] += 1;
            }
            self.passage[walker] = Passage::FromCold;
        } else if destination == WIDTH - 1 && self.passage[walker] == Passage::FromCold {
            self.passage[walker] = Passage::ReachedHot;
        }
    }

    #[cfg(test)]
    pub(super) fn exchange(&mut self, task: &mut TaskSearchState<'_>, round: usize) {
        self.exchange_with_cancel(task, round, None)
    }

    pub(super) fn exchange_with_cancel(
        &mut self,
        task: &mut TaskSearchState<'_>,
        round: usize,
        cancel: Option<&AtomicBool>,
    ) {
        if !self.enabled || !round.is_multiple_of(REPLICA_EXCHANGE_INTERVAL_V1) {
            return;
        }
        let epoch = round / REPLICA_EXCHANGE_INTERVAL_V1 - 1;
        for (ladder, chains) in task
            .chains
            .as_chunks_mut::<WIDTH>()
            .0
            .iter_mut()
            .enumerate()
        {
            let offset = ladder * WIDTH;
            let statuses = &self.round[offset..offset + WIDTH];
            // Permanently uninitialized slots do not prevent the rest of the
            // ladder completing a round. An initialized slot missing a proposal
            // makes this a partial round even if an unrelated edge is ready.
            let partial = chains
                .iter()
                .zip(statuses)
                .any(|(c, s)| c.initialized && *s == RoundStatus::Missing);
            for edge in ((epoch % 2)..(WIDTH - 1)).step_by(2) {
                let (left, right) = chains.split_at_mut(edge + 1);
                let a = &mut left[edge];
                let b = &mut right[0];
                // Skip precedence: task interruption, incomplete ladder, failed
                // slot/local solve, spent quota, invalid cached state/arithmetic.
                if self.steric.is_some() {
                    task.cancelled |= cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));
                }
                if task.cancelled {
                    self.diagnostics.skipped_cancelled += 1;
                } else if partial {
                    self.diagnostics.skipped_partial_round += 1;
                } else if !a.initialized
                    || !b.initialized
                    || self.round[offset + edge] == RoundStatus::Failed
                    || self.round[offset + edge + 1] == RoundStatus::Failed
                {
                    self.diagnostics.skipped_failed += 1;
                } else if a.remaining_quota == 0 || b.remaining_quota == 0 {
                    self.diagnostics.skipped_exhausted += 1;
                } else if !a.walker.feasible || !b.walker.feasible {
                    self.diagnostics.skipped_invalid += 1;
                } else if self.steric.is_some() {
                    let steric = self.steric.as_mut().expect("checked above");
                    let exchange = steric.try_exchange(
                        task.config,
                        a,
                        b,
                        ladder,
                        edge,
                        epoch,
                        cancel,
                        &mut task.work,
                        &mut task.next_candidate_id,
                    );
                    match exchange {
                        steric::ExchangeOutcome::Accepted => {
                            self.diagnostics.edge_attempts[ladder][edge] += 1;
                            self.diagnostics.edge_accepts[ladder][edge] += 1;
                            self.visit(a.walker.id, edge);
                            self.visit(b.walker.id, edge + 1);
                        }
                        steric::ExchangeOutcome::Rejected => {
                            self.diagnostics.edge_attempts[ladder][edge] += 1
                        }
                        steric::ExchangeOutcome::Invalid => self.diagnostics.skipped_invalid += 1,
                        steric::ExchangeOutcome::Cancelled => {
                            task.cancelled = true;
                            self.diagnostics.skipped_cancelled += 1;
                        }
                    }
                } else if let Some(alpha) = exchange_log_alpha(
                    self.temperatures[edge],
                    self.temperatures[edge + 1],
                    a.walker.energy.search_objective,
                    b.walker.energy.search_objective,
                ) {
                    self.diagnostics.edge_attempts[ladder][edge] += 1;
                    let mut rng = derive_domain_rng(
                        task.config.seed,
                        task.config.ligand_identity_hash,
                        ladder,
                        EXCHANGE_DOMAIN,
                        epoch,
                        edge,
                    );
                    if accept(alpha, open_uniform(rng.next_u64())) {
                        std::mem::swap(&mut a.walker, &mut b.walker);
                        self.diagnostics.edge_accepts[ladder][edge] += 1;
                        self.visit(a.walker.id, edge);
                        self.visit(b.walker.id, edge + 1);
                    }
                } else {
                    self.diagnostics.skipped_invalid += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
