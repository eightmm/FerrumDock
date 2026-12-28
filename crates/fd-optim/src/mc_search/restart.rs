//! Checkpoint hard-objective MC experiments. The output archive stays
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
const ANNEAL_INITIAL_CUTOFF: f64 = 3.0;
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

#[derive(Clone, Debug, PartialEq)]
pub struct MultiEpochConfig {
    pub policy: CheckpointPolicy,
    /// Number of work epochs (`1..=8`), with up to `num_epochs - 1` checkpoints.
    pub num_epochs: usize,
    pub bank_capacity: usize,
    pub bank_rmsd_cutoff_angstrom: f64,
    pub bank_restart_slots: usize,
    pub fresh_restart_slots: usize,
}

impl Default for MultiEpochConfig {
    fn default() -> Self {
        Self {
            policy: CheckpointPolicy::Csa,
            num_epochs: 3,
            bank_capacity: BANK_SIZE,
            bank_rmsd_cutoff_angstrom: BANK_CUTOFF,
            bank_restart_slots: 2,
            fresh_restart_slots: 2,
        }
    }
}

impl MultiEpochConfig {
    pub fn validate(&self) -> Result<(), SearchError> {
        if !(1..=8).contains(&self.num_epochs) {
            return Err(SearchError::InvalidConfig(
                "multi-epoch MC requires num_epochs in 1..=8",
            ));
        }
        if self.bank_capacity == 0 {
            return Err(SearchError::InvalidConfig(
                "multi-epoch MC requires positive bank_capacity",
            ));
        }
        if !self.bank_rmsd_cutoff_angstrom.is_finite() || self.bank_rmsd_cutoff_angstrom <= 0.0 {
            return Err(SearchError::InvalidConfig(
                "multi-epoch MC requires finite positive bank_rmsd_cutoff_angstrom",
            ));
        }
        if self
            .bank_restart_slots
            .saturating_add(self.fresh_restart_slots)
            > SLOTS
        {
            return Err(SearchError::InvalidConfig(
                "multi-epoch MC bank_restart_slots + fresh_restart_slots exceeds 16 slots",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EpochEvent {
    pub epoch_index: usize,
    pub before_proposal: usize,
    pub work_at_checkpoint: LocalOptWork,
    pub eligible_candidates_so_far: usize,
    pub bank_size: usize,
    pub parent_ids: Vec<u64>,
    pub bank_installed: usize,
    pub fresh_attempts: usize,
    pub fresh_installed: usize,
    pub skipped_slots: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MultiEpochDiagnostics {
    pub config_num_epochs: usize,
    pub triggered_epochs: Vec<EpochEvent>,
    pub total_eligible_candidates: usize,
    pub total_bank_installed: usize,
    pub total_fresh_attempts: usize,
    pub total_fresh_installed: usize,
    pub total_skipped_slots: usize,
    pub final_bank_size: usize,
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
        bank_capacity: BANK_SIZE,
        bank_cutoff: BANK_CUTOFF,
        geometry_valid,
        fresh_slots: [false; SLOTS],
        schedule: Schedule::Single {
            checkpoint_due,
            diagnostics: CheckpointDiagnostics::default(),
        },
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
    let diagnostics = match controller.schedule {
        Schedule::Single { diagnostics, .. } => diagnostics,
        Schedule::MultiEpoch { .. } => unreachable!(),
    };
    (run, diagnostics)
}

/// Run cooperative 16-slot MC with bank and fresh restarts at whole-batch boundaries.
/// More than one epoch requires a positive `SearchConfig::max_total_evaluations`.
/// The restart thresholds are fractions of that cap (`1/E .. (E-1)/E`) in counted
/// joint evaluations. If a batch crosses multiple thresholds, only the latest is used.
/// Counted work stays exact and output clustering is independent of the sampling bank.
pub fn run_multi_epoch_mc<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    config: &SearchConfig,
    multi_cfg: &MultiEpochConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    cancel: Option<&AtomicBool>,
) -> (
    Result<CountedMcSearchResult, CountedBatchSearchError>,
    MultiEpochDiagnostics,
) {
    run_multi_epoch_mc_impl(evaluator, config, multi_cfg, geometry_valid, cancel, false)
}

/// Planned CSA cutoff at a one-based checkpoint. The final epoch has no restart.
pub fn annealed_bank_cutoff(epochs: usize, checkpoint: usize) -> Option<f64> {
    if !(2..=8).contains(&epochs) || !(1..epochs).contains(&checkpoint) {
        return None;
    }
    let fraction = if epochs == 2 {
        1.0
    } else {
        (checkpoint - 1) as f64 / (epochs - 2) as f64
    };
    Some(ANNEAL_INITIAL_CUTOFF - fraction * (ANNEAL_INITIAL_CUTOFF - BANK_CUTOFF))
}

/// Run multi-epoch MC with a linearly decreasing CSA bank cutoff in angstroms.
/// The first scheduled checkpoint uses 3.0 and the last uses 2.0. A single
/// checkpoint uses 2.0. With no checkpoints or a non-CSA policy this is
/// equivalent to [`run_multi_epoch_mc`]. The schedule overrides the configured
/// bank cutoff for CSA checkpoints. Each bank sees all eligible offers through
/// its checkpoint, including candidates rejected at a wider cutoff.
pub fn run_multi_epoch_mc_with_diversity_annealing<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    config: &SearchConfig,
    multi_cfg: &MultiEpochConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    cancel: Option<&AtomicBool>,
) -> (
    Result<CountedMcSearchResult, CountedBatchSearchError>,
    MultiEpochDiagnostics,
) {
    run_multi_epoch_mc_impl(evaluator, config, multi_cfg, geometry_valid, cancel, true)
}

fn run_multi_epoch_mc_impl<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    config: &SearchConfig,
    multi_cfg: &MultiEpochConfig,
    geometry_valid: &dyn Fn(&CandidatePose) -> bool,
    cancel: Option<&AtomicBool>,
    anneal_diversity: bool,
) -> (
    Result<CountedMcSearchResult, CountedBatchSearchError>,
    MultiEpochDiagnostics,
) {
    let base_diag = MultiEpochDiagnostics {
        config_num_epochs: multi_cfg.num_epochs,
        ..Default::default()
    };
    if let Err(err) = multi_cfg.validate() {
        return (
            Err(CountedBatchSearchError::before_dispatch(err, 1)),
            base_diag,
        );
    }
    if config.num_chains != SLOTS {
        return (
            Err(CountedBatchSearchError::before_dispatch(
                SearchError::InvalidConfig("multi-epoch MC requires exactly 16 slots"),
                1,
            )),
            base_diag,
        );
    }
    let boundaries = if multi_cfg.num_epochs == 1 {
        Vec::new()
    } else {
        let Some(cap) = config.max_total_evaluations.filter(|&cap| cap > 0) else {
            return (
                Err(CountedBatchSearchError::before_dispatch(
                    SearchError::InvalidConfig(
                        "multi-epoch MC requires a positive joint-evaluation cap",
                    ),
                    1,
                )),
                base_diag,
            );
        };
        (1..multi_cfg.num_epochs)
            .map(|k| (cap as u128 * k as u128 / multi_cfg.num_epochs as u128) as usize)
            .collect()
    };
    let new_bank = || {
        CsaBank::new(multi_cfg.bank_capacity, config.rmsd_metric.clone())
            .expect("positive capacity")
    };
    let mut bank_cutoff = multi_cfg.bank_rmsd_cutoff_angstrom;
    let mut future_banks = Vec::new();
    let checkpoints = boundaries.len();
    if anneal_diversity && multi_cfg.policy == CheckpointPolicy::Csa && checkpoints > 0 {
        let scheduled = |checkpoint| {
            annealed_bank_cutoff(multi_cfg.num_epochs, checkpoint).expect("valid checkpoint")
        };
        bank_cutoff = scheduled(1);
        // Keep bounded banks in parallel so a tighter cutoff can recover
        // earlier offers without retaining the full candidate history.
        for index in (1..checkpoints).rev() {
            future_banks.push((scheduled(index + 1), new_bank()));
        }
    }
    let mut controller = RestartController {
        rule: match multi_cfg.policy {
            CheckpointPolicy::Continue => RestartRule::Continue,
            CheckpointPolicy::Fresh => RestartRule::Fresh,
            CheckpointPolicy::Energy => {
                RestartRule::Energy(Vec::with_capacity(multi_cfg.bank_capacity))
            }
            CheckpointPolicy::Csa => RestartRule::Csa(new_bank()),
        },
        bank_capacity: multi_cfg.bank_capacity,
        bank_cutoff,
        geometry_valid,
        fresh_slots: [false; SLOTS],
        schedule: Schedule::MultiEpoch {
            config: multi_cfg.clone(),
            boundaries,
            future_banks,
            next_boundary_idx: 0,
            active_fresh_round: None,
            last_epoch_parent_ids: Vec::new(),
            diagnostics: base_diag,
        },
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
    .map(|mut rows| rows.pop().expect("one multi-epoch task"))
    .map_err(|mut failed| {
        failed.task_indeterminate_evaluations[0] |= failed.task_unresolved_evaluations[0] != 0;
        failed
    });
    let final_bank_size = controller.rule.len();
    let mut diagnostics = match controller.schedule {
        Schedule::MultiEpoch { diagnostics, .. } => diagnostics,
        Schedule::Single { .. } => unreachable!(),
    };
    diagnostics.final_bank_size = final_bank_size;
    (run, diagnostics)
}

enum RestartRule {
    Continue,
    Fresh,
    Energy(Vec<CandidatePose>),
    Csa(CsaBank),
}

impl RestartRule {
    fn len(&self) -> usize {
        match self {
            RestartRule::Energy(elite) => elite.len(),
            RestartRule::Csa(bank) => bank.members().len(),
            RestartRule::Continue | RestartRule::Fresh => 0,
        }
    }
}

enum Schedule<'a> {
    Single {
        checkpoint_due: &'a dyn Fn(LocalOptWork) -> bool,
        diagnostics: CheckpointDiagnostics,
    },
    MultiEpoch {
        config: MultiEpochConfig,
        boundaries: Vec<usize>,
        future_banks: Vec<(f64, CsaBank)>,
        next_boundary_idx: usize,
        active_fresh_round: Option<usize>,
        last_epoch_parent_ids: Vec<u64>,
        diagnostics: MultiEpochDiagnostics,
    },
}

pub(super) struct RestartController<'a> {
    rule: RestartRule,
    bank_capacity: usize,
    bank_cutoff: f64,
    geometry_valid: &'a dyn Fn(&CandidatePose) -> bool,
    fresh_slots: [bool; SLOTS],
    schedule: Schedule<'a>,
}

impl RestartController<'_> {
    pub(super) fn observe(&mut self, candidate: &CandidatePose) -> Result<(), SearchError> {
        let should_observe = match &self.schedule {
            Schedule::Single { diagnostics, .. } => {
                diagnostics.checkpoint_before_proposal.is_none()
            }
            Schedule::MultiEpoch { .. } => true,
        };
        if !should_observe || !self.qualified(candidate) {
            return Ok(());
        }
        match &mut self.schedule {
            Schedule::Single { diagnostics, .. } => diagnostics.eligible_candidates += 1,
            Schedule::MultiEpoch { diagnostics, .. } => diagnostics.total_eligible_candidates += 1,
        }
        match &mut self.rule {
            RestartRule::Energy(elite) => {
                let rank = elite.partition_point(|c| energy_order(c, candidate).is_le());
                if rank < self.bank_capacity {
                    if elite.len() == self.bank_capacity {
                        elite.pop();
                    }
                    elite.insert(rank, candidate.clone());
                }
            }
            RestartRule::Csa(bank) => {
                bank.offer_borrowed(candidate, self.bank_cutoff)?;
                if let Schedule::MultiEpoch { future_banks, .. } = &mut self.schedule {
                    for (cutoff, bank) in future_banks {
                        bank.offer_borrowed(candidate, *cutoff)?;
                    }
                }
            }
            RestartRule::Fresh | RestartRule::Continue => {}
        }
        Ok(())
    }

    pub(super) fn maybe_restart(&mut self, task: &mut TaskSearchState<'_>, next_round: usize) {
        if !task
            .chains
            .iter()
            .any(|c| c.initialized && c.remaining_quota > 0)
        {
            return;
        }
        match &mut self.schedule {
            Schedule::Single {
                checkpoint_due,
                diagnostics,
            } => {
                if diagnostics.checkpoint_before_proposal.is_some() || !(checkpoint_due)(task.work)
                {
                    return;
                }
                diagnostics.checkpoint_before_proposal = Some(next_round);
                diagnostics.work_at_checkpoint = Some(task.work);
                if matches!(self.rule, RestartRule::Continue) {
                    return;
                }
                let mut parents: Vec<_> = match &self.rule {
                    RestartRule::Csa(bank) => bank.members().iter().collect(),
                    RestartRule::Energy(elite) => elite.iter().collect(),
                    _ => Vec::new(),
                };
                diagnostics.bank_size = parents.len();
                parents.sort_by(|a, b| energy_order(a, b));
                let mut parents = parents.into_iter();
                for (slot, chain) in task.chains.iter_mut().enumerate().skip(FIRST_RESTART) {
                    if !chain.initialized || chain.remaining_quota == 0 {
                        diagnostics.skipped_slots += 1;
                    } else if matches!(self.rule, RestartRule::Fresh) || slot >= FIRST_FRESH {
                        self.fresh_slots[slot] = true;
                    } else if let Some(parent) = parents.next() {
                        chain.walker.pose = parent.pose.clone();
                        chain.walker.energy = parent.energy;
                        chain.walker.feasible = true;
                        diagnostics.parent_ids.push(parent.candidate_id);
                        diagnostics.bank_installed += 1;
                    } else {
                        diagnostics.skipped_slots += 1;
                    }
                }
            }
            Schedule::MultiEpoch {
                config,
                boundaries,
                future_banks,
                next_boundary_idx,
                active_fresh_round,
                last_epoch_parent_ids,
                diagnostics,
            } => {
                self.fresh_slots = [false; SLOTS];
                *active_fresh_round = None;
                if *next_boundary_idx >= boundaries.len()
                    || task.work.joint_evaluations < boundaries[*next_boundary_idx]
                {
                    return;
                }
                while *next_boundary_idx + 1 < boundaries.len()
                    && task.work.joint_evaluations >= boundaries[*next_boundary_idx + 1]
                {
                    *next_boundary_idx += 1;
                }
                let epoch_index = *next_boundary_idx + 1;
                // Advance through skipped checkpoints as well as the one
                // triggering this restart. The next bank is last in the stack.
                while future_banks.len() > boundaries.len() - epoch_index {
                    let (cutoff, bank) = future_banks.pop().expect("remaining bank");
                    self.bank_cutoff = cutoff;
                    self.rule = RestartRule::Csa(bank);
                }
                *next_boundary_idx += 1;

                let mut event = EpochEvent {
                    epoch_index,
                    before_proposal: next_round,
                    work_at_checkpoint: task.work,
                    eligible_candidates_so_far: diagnostics.total_eligible_candidates,
                    ..Default::default()
                };
                if !matches!(self.rule, RestartRule::Continue) {
                    let mut all_parents: Vec<_> = match &self.rule {
                        RestartRule::Csa(bank) => bank.members().iter().collect(),
                        RestartRule::Energy(elite) => elite.iter().collect(),
                        _ => Vec::new(),
                    };
                    event.bank_size = all_parents.len();
                    all_parents.sort_by(|a, b| energy_order(a, b));
                    let (novel, prior): (Vec<_>, Vec<_>) = all_parents
                        .into_iter()
                        .partition(|c| !last_epoch_parent_ids.contains(&c.candidate_id));
                    let mut ordered_parents = novel.into_iter().chain(prior);
                    let total_restart = config.bank_restart_slots + config.fresh_restart_slots;
                    let first_bank = SLOTS - total_restart;
                    let first_fresh = SLOTS - config.fresh_restart_slots;
                    for (slot, chain) in task.chains.iter_mut().enumerate().skip(first_bank) {
                        if !chain.initialized || chain.remaining_quota == 0 {
                            event.skipped_slots += 1;
                        } else if matches!(self.rule, RestartRule::Fresh) || slot >= first_fresh {
                            self.fresh_slots[slot] = true;
                            *active_fresh_round = Some(next_round);
                        } else if let Some(parent) = ordered_parents.next() {
                            chain.walker.pose = parent.pose.clone();
                            chain.walker.energy = parent.energy;
                            chain.walker.feasible = true;
                            event.parent_ids.push(parent.candidate_id);
                            event.bank_installed += 1;
                        } else {
                            event.skipped_slots += 1;
                        }
                    }
                    *last_epoch_parent_ids = event.parent_ids.clone();
                }
                diagnostics.total_bank_installed += event.bank_installed;
                diagnostics.total_skipped_slots += event.skipped_slots;
                diagnostics.triggered_epochs.push(event);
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
        match &mut self.schedule {
            Schedule::Single { diagnostics, .. } => diagnostics.fresh_attempts += 1,
            Schedule::MultiEpoch { diagnostics, .. } => {
                diagnostics.total_fresh_attempts += 1;
                if let Some(event) = diagnostics.triggered_epochs.last_mut() {
                    event.fresh_attempts += 1;
                }
            }
        }
        Ok(Some(sample_initial_pose(
            &mut rng,
            &cfg.search_box,
            torsions,
        )?))
    }

    pub(super) fn is_fresh(&self, slot: usize, round: usize) -> bool {
        if !self.fresh_slots[slot] {
            return false;
        }
        match &self.schedule {
            Schedule::Single { diagnostics, .. } => {
                diagnostics.checkpoint_before_proposal == Some(round)
            }
            Schedule::MultiEpoch {
                active_fresh_round, ..
            } => *active_fresh_round == Some(round),
        }
    }

    fn qualified(&self, candidate: &CandidatePose) -> bool {
        candidate.feasible && (self.geometry_valid)(candidate)
    }

    pub(super) fn accept_fresh(&mut self, candidate: &CandidatePose) -> bool {
        let accepted = self.qualified(candidate);
        match &mut self.schedule {
            Schedule::Single { diagnostics, .. } => {
                diagnostics.fresh_installed += usize::from(accepted);
            }
            Schedule::MultiEpoch { diagnostics, .. } => {
                if accepted {
                    diagnostics.total_fresh_installed += 1;
                    if let Some(event) = diagnostics.triggered_epochs.last_mut() {
                        event.fresh_installed += 1;
                    }
                }
            }
        }
        accepted
    }
}

#[cfg(test)]
mod tests;
