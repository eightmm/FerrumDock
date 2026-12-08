//! Single-checkpoint hard-objective MC experiments. The output archive stays
//! independent of either sampling bank, including for Metropolis-rejected poses.
use super::{
    derive_domain_rng, run_mc_search_mixed_batch_counted, sample_initial_pose, CandidatePose,
    CountedBatchSearchError, CountedMcSearchResult, LocalOptWork, McTaskLayout, Pose,
    PoseSearchEvaluator, SearchConfig, SearchError, TaskSearchState,
};
use crate::csa::{energy_order, CsaBank};
use std::sync::atomic::AtomicBool;

const SLOTS: usize = 16;
const FIRST_RESTART: usize = 12;
const FIRST_FRESH: usize = 14;
const BANK_SIZE: usize = 16;
const BANK_CUTOFF: f64 = 2.0;
const FRESH_DOMAIN: u64 = u64::from_be_bytes(*b"MCRest01");

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CheckpointPolicy {
    Continue,
    Fresh,
    Energy,
    Csa,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckpointDiagnostics {
    pub checkpoint_before_proposal: Option<usize>,
    pub work_at_checkpoint: Option<LocalOptWork>,
    /// Feasible, geometry-qualified hard solves before the checkpoint.
    pub eligible_candidates: usize,
    pub bank_size: usize,
    /// In installation order (the predeclared eligible slots in ascending order).
    pub parent_ids: Vec<u64>,
    pub fresh_attempts: usize,
    pub fresh_installed: usize,
    pub bank_installed: usize,
    /// Selected slots without a live walker, remaining quota or eligible parent.
    pub skipped_slots: usize,
}

/// Run the host-only 16-slot ablation. Test the supplied work/time predicate
/// after whole batches, before dispatching the next proposal. The caller supplies
/// a crystal-independent geometry predicate for potential restart sources.
/// Parent energies are already evaluated with this same hard evaluator. A fresh
/// draw replaces one ordinary proposal and spends that slot's remaining budget.
/// A failed/infeasible/invalid fresh draw leaves its original walker intact.
pub fn run_checkpoint_mc<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    config: &SearchConfig,
    policy: CheckpointPolicy,
    checkpoint_due: &dyn Fn(LocalOptWork) -> bool,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    cancel: Option<&AtomicBool>,
) -> (
    Result<CountedMcSearchResult, CountedBatchSearchError>,
    CheckpointDiagnostics,
) {
    if config.num_chains != SLOTS {
        return (
            Err(CountedBatchSearchError::before_dispatch(
                SearchError::InvalidConfig("checkpoint MC requires exactly 16 slots"),
                1,
            )),
            CheckpointDiagnostics::default(),
        );
    }
    let mut controller = RestartController {
        rule: match policy {
            CheckpointPolicy::Continue => RestartRule::Continue,
            CheckpointPolicy::Fresh => RestartRule::Fresh,
            CheckpointPolicy::Energy => RestartRule::Energy(Vec::with_capacity(BANK_SIZE)),
            CheckpointPolicy::Csa => RestartRule::Csa(
                CsaBank::new(BANK_SIZE, config.rmsd_metric.clone()).expect("positive capacity"),
            ),
        },
        checkpoint_due,
        geometry_valid,
        fresh_slots: [false; SLOTS],
        diagnostics: CheckpointDiagnostics::default(),
    };
    let layout = McTaskLayout {
        active_torsions: evaluator.active_torsions(),
        heavy_atom_indices: evaluator.heavy_atom_indices(),
    };
    let run = run_mc_search_mixed_batch_counted(
        std::slice::from_ref(config),
        &[layout],
        cancel,
        None,
        Some(&mut controller),
        |_, starts, budgets| evaluator.optimize_batch_counted(starts, &config.local_opt, budgets),
    )
    .map(|mut rows| rows.pop().expect("one checkpoint task"))
    .map_err(|mut failed| {
        failed.task_indeterminate_evaluations[0] |= failed.task_unresolved_evaluations[0] != 0;
        failed
    });
    (run, controller.diagnostics)
}

enum RestartRule {
    Continue,
    Fresh,
    Energy(Vec<CandidatePose>),
    Csa(CsaBank),
}

pub(super) struct RestartController<'a> {
    rule: RestartRule,
    checkpoint_due: &'a dyn Fn(LocalOptWork) -> bool,
    geometry_valid: &'a dyn Fn(&CandidatePose) -> bool,
    fresh_slots: [bool; SLOTS],
    diagnostics: CheckpointDiagnostics,
}

impl RestartController<'_> {
    pub(super) fn observe(&mut self, candidate: &CandidatePose) -> Result<(), SearchError> {
        if self.diagnostics.checkpoint_before_proposal.is_some() || !self.qualified(candidate) {
            return Ok(());
        }
        self.diagnostics.eligible_candidates += 1;
        match &mut self.rule {
            RestartRule::Energy(elite) => {
                let rank = elite.partition_point(|c| energy_order(c, candidate).is_le());
                if rank < BANK_SIZE {
                    if elite.len() == BANK_SIZE {
                        elite.pop();
                    }
                    elite.insert(rank, candidate.clone());
                }
            }
            RestartRule::Csa(bank) => {
                bank.offer_borrowed(candidate, BANK_CUTOFF)?;
            }
            RestartRule::Fresh | RestartRule::Continue => {}
        }
        Ok(())
    }

    pub(super) fn maybe_restart(&mut self, task: &mut TaskSearchState<'_>, next_round: usize) {
        if self.diagnostics.checkpoint_before_proposal.is_some()
            || !task
                .chains
                .iter()
                .any(|c| c.initialized && c.remaining_quota > 0)
            || !(self.checkpoint_due)(task.work)
        {
            return;
        }
        self.diagnostics.checkpoint_before_proposal = Some(next_round);
        self.diagnostics.work_at_checkpoint = Some(task.work);
        if matches!(self.rule, RestartRule::Continue) {
            return;
        }
        let mut parents: Vec<_> = match &self.rule {
            RestartRule::Csa(bank) => bank.members().iter().collect(),
            RestartRule::Energy(elite) => elite.iter().collect(),
            _ => Vec::new(),
        };
        self.diagnostics.bank_size = parents.len();
        parents.sort_by(|a, b| energy_order(a, b));
        let mut parents = parents.into_iter();
        for (slot, chain) in task.chains.iter_mut().enumerate().skip(FIRST_RESTART) {
            if !chain.initialized || chain.remaining_quota == 0 {
                self.diagnostics.skipped_slots += 1;
            } else if matches!(self.rule, RestartRule::Fresh) || slot >= FIRST_FRESH {
                self.fresh_slots[slot] = true;
            } else if let Some(parent) = parents.next() {
                chain.walker.pose = parent.pose.clone();
                chain.walker.energy = parent.energy;
                chain.walker.feasible = true;
                self.diagnostics.parent_ids.push(parent.candidate_id);
                self.diagnostics.bank_installed += 1;
            } else {
                self.diagnostics.skipped_slots += 1;
            }
        }
    }

    pub(super) fn fresh_start(
        &mut self,
        cfg: &SearchConfig,
        slot: usize,
        round: usize,
        torsions: usize,
    ) -> Result<Option<Pose>, SearchError> {
        if !self.is_fresh(slot, round) {
            return Ok(None);
        }
        let mut rng = derive_domain_rng(
            cfg.seed,
            cfg.ligand_identity_hash,
            slot,
            FRESH_DOMAIN,
            round,
            0,
        );
        self.diagnostics.fresh_attempts += 1;
        Ok(Some(sample_initial_pose(
            &mut rng,
            &cfg.search_box,
            torsions,
        )?))
    }

    pub(super) fn is_fresh(&self, slot: usize, round: usize) -> bool {
        self.fresh_slots[slot] && self.diagnostics.checkpoint_before_proposal == Some(round)
    }

    fn qualified(&self, candidate: &CandidatePose) -> bool {
        candidate.feasible && (self.geometry_valid)(candidate)
    }

    pub(super) fn accept_fresh(&mut self, candidate: &CandidatePose) -> bool {
        let accepted = self.qualified(candidate);
        self.diagnostics.fresh_installed += usize::from(accepted);
        accepted
    }
}

#[cfg(test)]
mod tests;
