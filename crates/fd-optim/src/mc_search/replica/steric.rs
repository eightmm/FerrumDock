use super::super::{
    extract_heavy_coords, update_best_pose, CandidatePose, ChainState, LocalOptWork, PoseEnergy,
};
use super::*;
use crate::rmsd::rmsd_is_below;
use fd_core::Pose;

pub const REPLICA_LAMBDAS_V2: [f64; WIDTH] = [1.0, 0.8, 0.6, 0.4];
const TEMPERATURE: f64 = 1.2;
const EXCHANGE_DOMAIN_V2: u64 = u64::from_be_bytes(*b"REBHEx02");

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StericReplicaDiagnostics {
    pub cross_joint_evaluations: usize,
    /// Actual calls returning an evaluation error or an invalid destination.
    pub cross_invalid_outcomes: usize,
    pub promotion_budget: usize,
    pub promotion_work: LocalOptWork,
    pub promotion_unresolved: usize,
    pub soft_queued: usize,
    pub soft_infeasible: usize,
    pub promotion_attempts: [usize; SLOTS],
    pub promotion_accepts: [usize; SLOTS],
    pub promotion_slot_work: [usize; SLOTS],
}

/// RE-BH R2 uses four evaluators for the same ligand, receptor, chart and box.
/// Evaluator index matches REPLICA_LAMBDAS_V2. Evaluator zero also owns hard
/// promotion. Evaluators must provide exact serial CPU work receipts.
/// Geometry validation must check the run's retained atom graph.
pub fn run_replica_bh_v2(
    evaluators: [&dyn PoseSearchEvaluator; WIDTH],
    promotion: &dyn PoseSearchEvaluator,
    search: &SearchConfig,
    exchange_enabled: bool,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, ReplicaDiagnostics), ReplicaSearchFailure> {
    let invalid = |message| ReplicaSearchFailure {
        failure: CountedBatchSearchError::before_dispatch(SearchError::InvalidConfig(message), 1),
        diagnostics: Box::default(),
    };
    if search.num_chains != SLOTS {
        return Err(invalid("replica-bh@2 requires four ladders of four slots"));
    }
    let total = search.max_total_evaluations.ok_or_else(|| {
        invalid("replica-bh@2 requires a fixed cap for the reference promotion reserve")
    })?;
    let reference = evaluators[0];
    let layout = McTaskLayout {
        active_torsions: reference.active_torsions(),
        heavy_atom_indices: reference.heavy_atom_indices(),
    };
    if evaluators.into_iter().chain([promotion]).any(|evaluator| {
        evaluator.active_torsions() != layout.active_torsions
            || evaluator.heavy_atom_indices() != layout.heavy_atom_indices
    }) {
        return Err(invalid(
            "steric evaluators must share the same ligand layout",
        ));
    }
    let budget = reference_reserve_v2(total);
    let mut search = search.clone();
    search.max_total_evaluations = Some(total - budget);
    let mut controller = ReplicaController::new(exchange_enabled);
    controller.temperatures = [TEMPERATURE; WIDTH];
    controller.steric = Some(StericController {
        evaluators,
        promotion,
        geometry_valid,
        pending: std::array::from_fn(|_| Vec::new()),
        diagnostics: StericReplicaDiagnostics {
            promotion_budget: budget,
            ..Default::default()
        },
    });
    let results = run_mc_search_mixed_batch_counted(
        std::slice::from_ref(&search),
        &[layout],
        cancel,
        Some(&mut controller),
        None,
        |owners, starts, budgets| {
            let mut results = Vec::with_capacity(owners.len());
            for ((&(_, slot), start), budget) in owners.iter().zip(starts).zip(budgets) {
                let mut outcome = evaluators[slot % WIDTH].optimize_batch_counted(
                    std::slice::from_ref(start),
                    &search.local_opt,
                    std::slice::from_ref(budget),
                );
                // Continue settling independent starts if a backend violates
                // the receipt contract or cannot determine its work.
                let outcome = match &mut outcome {
                    Ok(outcomes) if outcomes.len() == 1 => outcomes.pop().expect("one result"),
                    Ok(_) => super::super::CountedLocalOptResult::indeterminate(
                        SearchError::EvaluatorMismatch(
                            "steric local solve returned wrong receipt count",
                        ),
                        LocalOptWork::default(),
                    ),
                    Err(err) => super::super::CountedLocalOptResult::indeterminate(
                        err.clone(),
                        LocalOptWork::default(),
                    ),
                };
                results.push(outcome);
            }
            Ok(results)
        },
    );
    let steric = controller
        .steric
        .take()
        .expect("steric controller")
        .diagnostics;
    let promotion_unresolved = steric.promotion_unresolved;
    controller.diagnostics.steric = Some(Box::new(steric));
    match results {
        Ok(mut results) => Ok((results.pop().expect("one task"), controller.diagnostics)),
        Err(mut failure) => {
            failure.task_unresolved_evaluations[0] += promotion_unresolved;
            failure.task_indeterminate_evaluations[0] |=
                failure.task_unresolved_evaluations[0] != 0;
            Err(ReplicaSearchFailure {
                failure,
                diagnostics: Box::new(controller.diagnostics),
            })
        }
    }
}

/// Truncated 15% reference reserve, without overflowing when the cap is large.
pub const fn reference_reserve_v2(total: usize) -> usize {
    total / 100 * 15 + (total % 100) * 15 / 100
}

/// The four-energy exponent. Equal-H callers can use the algebraically
/// equivalent cached temperature equation, including its equal-T fast path.
pub(in super::super) fn steric_log_alpha(
    ti: f64,
    tj: f64,
    ei: f64,
    ej: f64,
    eixj: f64,
    ejxi: f64,
) -> Option<f64> {
    if ![ti, tj, ei, ej, eixj, ejxi].iter().all(|x| x.is_finite()) || ti <= 0.0 || tj <= 0.0 {
        return None;
    }
    if eixj == ej && ejxi == ei {
        return exchange_log_alpha(ti, tj, ei, ej);
    }
    let delta = (eixj - ei) / ti + (ejxi - ej) / tj;
    delta.is_finite().then(|| (-delta).min(0.0))
}

/// None means the evaluator declined before starting. Every started call,
/// including a nonfinite or infeasible result, costs one joint evaluation.
pub(in super::super) fn cross_energy(
    evaluator: &dyn PoseSearchEvaluator,
    config: &SearchConfig,
    pose: &Pose,
) -> Option<Result<(PoseEnergy, Vec<fd_core::Vec3>), ()>> {
    let (evaluation, started) = evaluator.evaluate_pose_counted(pose);
    if !started {
        return None;
    }
    Some(
        evaluation
            .ok()
            .and_then(|e| {
                let heavy =
                    extract_heavy_coords(&e.atom_coords, evaluator.heavy_atom_indices()).ok()?;
                (e.energy.is_finite()
                    && e.atom_coords.iter().all(|c| c.is_finite())
                    && e.param_gradient.len() == pose.dof()
                    && e.param_gradient.iter().all(|v| v.is_finite())
                    && config.search_box.max_violation(&heavy)
                        <= config.search_box.feasibility_tolerance_angstrom)
                    .then_some((e.energy, heavy))
            })
            .ok_or(()),
    )
}

pub(super) enum ExchangeOutcome {
    Accepted,
    Rejected,
    Invalid,
    Cancelled,
}

#[derive(Clone)]
struct SoftCandidate {
    epoch: usize,
    proposal_index: usize,
    id: u64,
    pose: Pose,
    energy: f64,
    heavy_coords: Vec<fd_core::Vec3>,
}

impl SoftCandidate {
    fn compare(&self, other: &Self) -> std::cmp::Ordering {
        self.energy
            .total_cmp(&other.energy)
            .then(self.id.cmp(&other.id))
    }
}

pub(super) struct StericController<'a> {
    evaluators: [&'a dyn PoseSearchEvaluator; WIDTH],
    promotion: &'a dyn PoseSearchEvaluator,
    geometry_valid: &'a dyn Fn(&CandidatePose) -> bool,
    pending: [Vec<SoftCandidate>; SLOTS],
    diagnostics: StericReplicaDiagnostics,
}

impl ReplicaController<'_> {
    pub(in super::super) fn retain(
        &mut self,
        config: &SearchConfig,
        candidate: &CandidatePose,
    ) -> Result<bool, SearchError> {
        let Some(steric) = &mut self.steric else {
            return Ok(true);
        };
        let slot = candidate.chain_id;
        if slot.is_multiple_of(WIDTH) {
            return Ok(candidate.feasible && (steric.geometry_valid)(candidate));
        }
        if candidate.feasible {
            let epoch = candidate.proposal_index.saturating_sub(1) / REPLICA_EXCHANGE_INTERVAL_V1;
            steric.queue(
                config,
                slot,
                SoftCandidate {
                    epoch,
                    proposal_index: candidate.proposal_index,
                    id: candidate.candidate_id,
                    pose: candidate.pose.clone(),
                    energy: candidate.energy.search_objective,
                    heavy_coords: candidate.heavy_coords.clone(),
                },
            )?;
        } else {
            steric.diagnostics.soft_infeasible += 1;
        }
        Ok(false)
    }

    pub(in super::super) fn promote(
        &mut self,
        task: &mut TaskSearchState<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), SearchError> {
        if let Some(steric) = &mut self.steric {
            steric.promote(task, cancel)?;
        }
        Ok(())
    }
}

impl StericController<'_> {
    fn queue(
        &mut self,
        config: &SearchConfig,
        slot: usize,
        candidate: SoftCandidate,
    ) -> Result<(), SearchError> {
        let (start, staged) = self.stage_candidate(config, slot, candidate)?;
        self.commit_candidates(slot, start, staged);
        Ok(())
    }

    fn stage_candidate(
        &self,
        config: &SearchConfig,
        slot: usize,
        candidate: SoftCandidate,
    ) -> Result<(usize, Vec<SoftCandidate>), SearchError> {
        let pending = &self.pending[slot];
        let start = pending
            .iter()
            .rposition(|c| c.epoch != candidate.epoch)
            .map_or(0, |i| i + 1);
        let mut staged = pending[start..].to_vec();
        // Rank before removing duplicates so the best-ranked member of a
        // receptor-frame pose cluster is available in this slot and epoch.
        staged.push(candidate);
        staged.sort_by(SoftCandidate::compare);
        let mut retained = Vec::<SoftCandidate>::with_capacity(2);
        for candidate in staged {
            let mut duplicate = false;
            for incumbent in &retained {
                if rmsd_is_below(
                    &candidate.heavy_coords,
                    &incumbent.heavy_coords,
                    &config.rmsd_metric,
                    config.archive_rmsd_cutoff,
                )? {
                    duplicate = true;
                    break;
                }
            }
            if !duplicate {
                retained.push(candidate);
                if retained.len() == 2 {
                    break;
                }
            }
        }
        Ok((start, retained))
    }

    fn commit_candidates(&mut self, slot: usize, start: usize, staged: Vec<SoftCandidate>) {
        let pending = &mut self.pending[slot];
        self.diagnostics.soft_queued -= pending.len() - start;
        self.diagnostics.soft_queued += staged.len();
        pending.truncate(start);
        pending.extend(staged);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_exchange(
        &mut self,
        config: &SearchConfig,
        a: &mut ChainState,
        b: &mut ChainState,
        ladder: usize,
        edge: usize,
        epoch: usize,
        cancel: Option<&AtomicBool>,
        work: &mut LocalOptWork,
        next_candidate_id: &mut u64,
    ) -> ExchangeOutcome {
        let cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));
        // The caller checked that both slot quotas are nonzero. Reserve one
        // joint call from each destination before either evaluation begins.
        a.remaining_quota -= 1;
        b.remaining_quota -= 1;
        let left = self.cross(config, edge, &b.walker.pose, cancelled());
        let right = if left.0.is_ok() {
            self.cross(config, edge + 1, &a.walker.pose, cancelled())
        } else {
            (Err(ExchangeOutcome::Invalid), false)
        };
        a.remaining_quota += usize::from(!left.1);
        b.remaining_quota += usize::from(!right.1);
        let spent = usize::from(left.1) + usize::from(right.1);
        work.joint_evaluations += spent;
        self.diagnostics.cross_joint_evaluations += spent;
        if cancelled()
            || matches!(left.0, Err(ExchangeOutcome::Cancelled))
            || matches!(right.0, Err(ExchangeOutcome::Cancelled))
        {
            return ExchangeOutcome::Cancelled;
        }
        let (Ok((ei, heavy)), Ok((ej, _))) = (left.0, right.0) else {
            return ExchangeOutcome::Invalid;
        };
        let Some(alpha) = steric_log_alpha(
            TEMPERATURE,
            TEMPERATURE,
            a.walker.energy.search_objective,
            b.walker.energy.search_objective,
            ei.search_objective,
            ej.search_objective,
        ) else {
            return ExchangeOutcome::Invalid;
        };
        let mut rng = derive_domain_rng(
            config.seed,
            config.ligand_identity_hash,
            ladder,
            EXCHANGE_DOMAIN_V2,
            epoch,
            edge,
        );
        if !accept(alpha, open_uniform(rng.next_u64())) {
            return ExchangeOutcome::Rejected;
        }
        let promotion_slot = ladder * WIDTH + 1;
        let staged = if edge == 0 {
            let candidate = SoftCandidate {
                epoch,
                proposal_index: (epoch + 1) * REPLICA_EXCHANGE_INTERVAL_V1,
                id: *next_candidate_id,
                pose: b.walker.pose.clone(),
                energy: b.walker.energy.search_objective,
                heavy_coords: heavy,
            };
            match self.stage_candidate(config, promotion_slot, candidate) {
                Ok(staged) => Some(staged),
                Err(_) => return ExchangeOutcome::Invalid,
            }
        } else {
            None
        };
        if cancelled() {
            return ExchangeOutcome::Cancelled;
        }
        if let Some((start, staged)) = staged {
            self.commit_candidates(promotion_slot, start, staged);
            *next_candidate_id += 1;
        }
        std::mem::swap(&mut a.walker, &mut b.walker);
        a.walker.energy = ei;
        b.walker.energy = ej;
        ExchangeOutcome::Accepted
    }

    fn cross(
        &mut self,
        config: &SearchConfig,
        destination: usize,
        pose: &Pose,
        cancelled: bool,
    ) -> (
        Result<(PoseEnergy, Vec<fd_core::Vec3>), ExchangeOutcome>,
        bool,
    ) {
        if cancelled {
            return (Err(ExchangeOutcome::Cancelled), false);
        }
        match cross_energy(self.evaluators[destination], config, pose) {
            None => (Err(ExchangeOutcome::Cancelled), false),
            Some(Ok(value)) => (Ok(value), true),
            Some(Err(())) => {
                self.diagnostics.cross_invalid_outcomes += 1;
                (Err(ExchangeOutcome::Invalid), true)
            }
        }
    }

    fn promote(
        &mut self,
        task: &mut TaskSearchState<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), SearchError> {
        for candidates in &mut self.pending {
            candidates.sort_by(|a, b| b.compare(a));
        }
        let reference = self.promotion;
        let mut remaining = self.diagnostics.promotion_budget;
        while remaining > 0 {
            let mut any = false;
            for (slot, candidates) in self.pending.iter_mut().enumerate() {
                task.cancelled |= cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));
                if remaining == 0 || task.cancelled {
                    return Ok(());
                }
                let Some(source) = candidates.pop() else {
                    continue;
                };
                any = true;
                let budget = remaining.min(task.config.local_opt.max_evaluations);
                self.diagnostics.promotion_attempts[slot] += 1;
                self.diagnostics.promotion_unresolved = budget;
                let mut outcomes = reference.optimize_batch_counted(
                    &[source.pose],
                    &task.config.local_opt,
                    &[budget],
                )?;
                if outcomes.len() != 1 {
                    return Err(SearchError::EvaluatorMismatch(
                        "hard promotion returned wrong receipt count",
                    ));
                }
                let outcome = outcomes.pop().expect("one hard result");
                let work = outcome.work;
                self.diagnostics.promotion_work.joint_evaluations = self
                    .diagnostics
                    .promotion_work
                    .joint_evaluations
                    .saturating_add(work.joint_evaluations);
                self.diagnostics.promotion_work.energy_only_evaluations +=
                    work.energy_only_evaluations;
                self.diagnostics.promotion_work.other_evaluations = self
                    .diagnostics
                    .promotion_work
                    .other_evaluations
                    .saturating_add(work.other_evaluations);
                task.work.joint_evaluations = task
                    .work
                    .joint_evaluations
                    .saturating_add(work.joint_evaluations);
                task.work.energy_only_evaluations = task
                    .work
                    .energy_only_evaluations
                    .saturating_add(work.energy_only_evaluations);
                task.work.other_evaluations = task
                    .work
                    .other_evaluations
                    .saturating_add(work.other_evaluations);
                let Some(spent) = work.checked_total().filter(|spent| *spent <= budget) else {
                    self.diagnostics.promotion_unresolved = 0;
                    return Err(SearchError::EvaluatorMismatch(
                        "hard promotion exceeded its evaluation reservation",
                    ));
                };
                self.diagnostics.promotion_slot_work[slot] += spent;
                remaining -= spent;
                self.diagnostics.promotion_unresolved = if outcome.is_indeterminate() {
                    budget - spent
                } else {
                    0
                };
                task.indeterminate_evaluations |= outcome.is_indeterminate();
                if outcome.is_indeterminate() {
                    return Err(outcome
                        .result
                        .err()
                        .unwrap_or(SearchError::EvaluatorMismatch(
                            "indeterminate hard promotion",
                        )));
                }
                task.cancelled |= outcome.evaluation_denied()
                    || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));
                let Ok(outcome) = outcome.result else {
                    continue;
                };
                task.accounting.total_local_iterations += outcome.iterations;
                if task.cancelled
                    || work.joint_evaluations == 0
                    || !outcome.termination.is_eligible()
                    || !outcome.energy.is_finite()
                    || !valid_pose(&outcome, reference.active_torsions())
                {
                    continue;
                }
                let heavy =
                    extract_heavy_coords(&outcome.atom_coords, reference.heavy_atom_indices())?;
                let violation = task.config.search_box.max_violation(&heavy);
                let candidate = CandidatePose {
                    candidate_id: source.id,
                    chain_id: slot,
                    proposal_index: source.proposal_index,
                    pose: outcome.pose,
                    energy: outcome.energy,
                    heavy_coords: heavy,
                    atom_coords: outcome.atom_coords,
                    local_termination: outcome.termination,
                    local_truncated: outcome.termination.is_truncated(),
                    local_evaluations: outcome.evaluations,
                    local_iterations: outcome.iterations,
                    max_box_violation_angstrom: violation,
                    feasible: violation <= task.config.search_box.feasibility_tolerance_angstrom,
                };
                if candidate.feasible && (self.geometry_valid)(&candidate) {
                    self.diagnostics.promotion_accepts[slot] += 1;
                    update_best_pose(&mut task.best_search_pose, &candidate);
                    task.archive_pool.push(candidate);
                }
            }
            if !any {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
