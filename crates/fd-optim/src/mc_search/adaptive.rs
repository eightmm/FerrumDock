//! Adaptive MC budget allocation controller (T09).
//!
//! Dynamically redistributes global evaluation budget away from stagnant,
//! high-energy chains after a DOF-scaled warmup window while granting short
//! priority boost steps to chains discovering novel conformational basins.

use super::{
    derive_stream_rng, extract_heavy_coords, mutate_pose, sample_initial_pose, select_move,
    update_best_pose, CandidatePose, CountedBatchSearchError, CountedLocalOptResult,
    CountedMcSearchResult, McSearchResult, PoseEnergy, PoseSearchEvaluator, RngPhase,
    SearchAccounting, SearchConfig, SearchError, SearchStopReason,
};
use crate::csa::PopulationWork;
use crate::rmsd::{cluster_top_k, compute_rmsd, ClusteringConfig, RmsdMetric};
use fd_core::{Pose, Vec3};
use std::sync::atomic::{AtomicBool, Ordering};

const MAX_TRACKED_BASINS: usize = 256;

/// Configuration for adaptive MC budget allocation across chains (T09).
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveMcConfig {
    pub warmup_steps_per_chain: usize,
    pub base_stagnation_patience: usize,
    pub dof_patience_per_torsion: f64,
    pub improvement_eps_kcal_mol: f64,
    pub energy_window_demote_kcal_mol: f64,
    pub novel_basin_rmsd_cutoff: f64,
    pub novel_basin_boost_steps: usize,
    pub min_active_chains: usize,
}

impl Default for AdaptiveMcConfig {
    fn default() -> Self {
        Self {
            warmup_steps_per_chain: 4,
            base_stagnation_patience: 6,
            dof_patience_per_torsion: 0.5,
            improvement_eps_kcal_mol: 0.05,
            energy_window_demote_kcal_mol: 3.0,
            novel_basin_rmsd_cutoff: 2.0,
            novel_basin_boost_steps: 2,
            min_active_chains: 4,
        }
    }
}

impl AdaptiveMcConfig {
    pub fn validate(&self) -> Result<(), SearchError> {
        if !self.dof_patience_per_torsion.is_finite() || self.dof_patience_per_torsion < 0.0 {
            return Err(SearchError::InvalidConfig(
                "adaptive dof_patience_per_torsion must be finite and non-negative",
            ));
        }
        if !self.improvement_eps_kcal_mol.is_finite() || self.improvement_eps_kcal_mol < 0.0 {
            return Err(SearchError::InvalidConfig(
                "adaptive improvement_eps_kcal_mol must be finite and non-negative",
            ));
        }
        if !self.energy_window_demote_kcal_mol.is_finite()
            || self.energy_window_demote_kcal_mol < 0.0
        {
            return Err(SearchError::InvalidConfig(
                "adaptive energy_window_demote_kcal_mol must be finite and non-negative",
            ));
        }
        if !self.novel_basin_rmsd_cutoff.is_finite() || self.novel_basin_rmsd_cutoff <= 0.0 {
            return Err(SearchError::InvalidConfig(
                "adaptive novel_basin_rmsd_cutoff must be finite and positive",
            ));
        }
        if self.min_active_chains == 0 {
            return Err(SearchError::InvalidConfig(
                "adaptive min_active_chains must be positive",
            ));
        }
        Ok(())
    }

    pub fn effective_patience(&self, active_torsions: usize) -> usize {
        let scaled = (self.dof_patience_per_torsion * active_torsions as f64).round() as usize;
        self.base_stagnation_patience.saturating_add(scaled).max(1)
    }

    pub fn effective_warmup(&self, active_torsions: usize) -> usize {
        self.warmup_steps_per_chain
            .saturating_add(active_torsions / 4)
    }
}

/// Telemetry from `run_mc_search_adaptive_counted`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdaptiveMcDiagnostics {
    pub effective_warmup_steps: usize,
    pub effective_patience: usize,
    pub rounds_completed: usize,
    pub chains_demoted: usize,
    pub novel_basins_discovered: usize,
    pub boost_proposals_run: usize,
    pub proposals_per_chain: Vec<usize>,
}

struct AdaptiveChainState {
    initialized: bool,
    active: bool,
    walker_pose: Pose,
    walker_energy: PoseEnergy,
    best_energy: f64,
    stagnant_steps: usize,
    boost_steps: usize,
    proposals_run: usize,
}

fn is_novel_basin(
    known_basins: &[Vec<Vec3>],
    coords: &[Vec3],
    cutoff: f64,
    metric: &RmsdMetric,
) -> Result<bool, SearchError> {
    for prev in known_basins {
        let rmsd = compute_rmsd(prev, coords, metric)?.rmsd_angstrom;
        if rmsd <= cutoff {
            return Ok(false);
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_chain_step<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    adaptive: &AdaptiveMcConfig,
    torsions: usize,
    heavy: &[usize],
    chain_indices: &[usize],
    chains: &mut [AdaptiveChainState],
    known_basins: &mut Vec<Vec<Vec3>>,
    archive: &mut Vec<CandidatePose>,
    best: &mut Option<CandidatePose>,
    acct: &mut SearchAccounting,
    work: &mut PopulationWork,
    next_id: &mut u64,
    novel_basins_discovered: &mut usize,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<usize, SearchError> {
    let mut plan = work.remaining();
    let mut run_chains = Vec::with_capacity(chain_indices.len());
    let mut starts = Vec::with_capacity(chain_indices.len());
    let mut budgets = Vec::with_capacity(chain_indices.len());

    for &chain_id in chain_indices {
        let b = search.local_opt.max_evaluations.min(plan);
        if b == 0 {
            break;
        }
        plan -= b;
        let next_proposal = chains[chain_id].proposals_run + 1;
        let mut sel_rng = derive_stream_rng(
            search.seed,
            search.ligand_identity_hash,
            chain_id,
            RngPhase::MoveSelection,
            next_proposal,
            0,
        );
        let kind = select_move(&mut sel_rng, search.mutation_probs, torsions);
        let mut val_rng = derive_stream_rng(
            search.seed,
            search.ligand_identity_hash,
            chain_id,
            RngPhase::MoveValue,
            next_proposal,
            0,
        );
        let trial = mutate_pose(&chains[chain_id].walker_pose, kind, &mut val_rng, search)?;
        run_chains.push((chain_id, next_proposal));
        starts.push(trial);
        budgets.push(b);
    }

    if run_chains.is_empty() {
        return Ok(0);
    }

    let ran = run_chains.len();
    acct.proposals_attempted += ran;
    let outcomes = work.optimize_batch(&budgets, || {
        evaluator.optimize_batch_counted(&starts, &search.local_opt, &budgets)
    })?;
    acct.cancelled |= is_cancelled()
        && outcomes
            .iter()
            .any(CountedLocalOptResult::evaluation_denied);

    for ((chain_id, proposal_idx), receipt) in run_chains.into_iter().zip(outcomes) {
        let chain = &mut chains[chain_id];
        chain.proposals_run += 1;
        let Ok(outcome) = receipt.result else {
            acct.proposals_rejected_local_failure += 1;
            continue;
        };
        acct.total_local_iterations += outcome.iterations;
        let Ok(hc) = extract_heavy_coords(&outcome.atom_coords, heavy) else {
            acct.proposals_rejected_local_failure += 1;
            continue;
        };
        if !outcome.termination.is_eligible() || !outcome.energy.is_finite() {
            acct.proposals_rejected_local_failure += 1;
            continue;
        }
        if outcome.termination.is_truncated() {
            acct.proposals_truncated_local += 1;
        }
        let violation = search.search_box.max_violation(&hc);
        let feasible = violation <= search.search_box.feasibility_tolerance_angstrom;
        let candidate = CandidatePose {
            candidate_id: *next_id,
            chain_id,
            proposal_index: proposal_idx,
            pose: outcome.pose.clone(),
            energy: outcome.energy,
            heavy_coords: hc,
            atom_coords: outcome.atom_coords,
            local_termination: outcome.termination,
            local_truncated: outcome.termination.is_truncated(),
            local_evaluations: outcome.evaluations,
            local_iterations: outcome.iterations,
            max_box_violation_angstrom: violation,
            feasible,
        };
        *next_id += 1;
        update_best_pose(best, &candidate);
        if feasible {
            archive.push(candidate.clone());
        } else {
            acct.proposals_infeasible += 1;
        }

        let delta_e = outcome.energy.search_objective - chain.walker_energy.search_objective;
        let accepted = if delta_e <= 0.0 {
            true
        } else if search.temperature_energy == 0.0 {
            false
        } else {
            let mut acc_rng = derive_stream_rng(
                search.seed,
                search.ligand_identity_hash,
                chain_id,
                RngPhase::Acceptance,
                proposal_idx,
                0,
            );
            acc_rng.next_f64_open01().ln() < (-delta_e / search.temperature_energy)
        };
        if accepted {
            chain.walker_pose = outcome.pose;
            chain.walker_energy = outcome.energy;
            acct.proposals_accepted_mc += 1;
        } else {
            acct.proposals_rejected_mc += 1;
        }

        let improved =
            outcome.energy.search_objective + adaptive.improvement_eps_kcal_mol < chain.best_energy;
        if improved {
            chain.best_energy = outcome.energy.search_objective;
            chain.stagnant_steps = 0;
        } else {
            chain.stagnant_steps += 1;
        }

        if feasible
            && is_novel_basin(
                known_basins,
                &candidate.heavy_coords,
                adaptive.novel_basin_rmsd_cutoff,
                &search.rmsd_metric,
            )?
        {
            if known_basins.len() < MAX_TRACKED_BASINS {
                known_basins.push(candidate.heavy_coords);
            }
            *novel_basins_discovered += 1;
            chain.stagnant_steps = 0;
            chain.boost_steps = (chain.boost_steps + adaptive.novel_basin_boost_steps)
                .min(2 * adaptive.novel_basin_boost_steps);
        }
    }

    if archive.len() > search.archive_capacity.saturating_mul(4) {
        let prune_cfg = ClusteringConfig {
            rmsd_cutoff: search.archive_rmsd_cutoff,
            max_modes: search.archive_capacity,
            energy_window: search.energy_window,
            metric: search.rmsd_metric.clone(),
        };
        *archive = cluster_top_k(archive, &prune_cfg)?;
    }

    Ok(ran)
}

/// Run single-task Metropolis MC with adaptive budget allocation across chains.
pub fn run_mc_search_adaptive_counted<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    adaptive: &AdaptiveMcConfig,
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, AdaptiveMcDiagnostics), CountedBatchSearchError> {
    let mut work = PopulationWork::new(search);
    let mut diag = AdaptiveMcDiagnostics::default();
    let result = run_mc_search_adaptive(evaluator, search, adaptive, cancel, &mut work, &mut diag);
    work.finish(result).map(|counted| (counted, diag))
}

fn run_mc_search_adaptive<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    adaptive: &AdaptiveMcConfig,
    cancel: Option<&AtomicBool>,
    work: &mut PopulationWork,
    diag: &mut AdaptiveMcDiagnostics,
) -> Result<McSearchResult, SearchError> {
    search.validate()?;
    adaptive.validate()?;
    let torsions = evaluator.active_torsions();
    search.validate_initial_poses(search.num_chains, torsions)?;
    let heavy = evaluator.heavy_atom_indices();
    if heavy.is_empty() {
        return Err(SearchError::EvaluatorMismatch(
            "evaluator must expose at least one heavy atom",
        ));
    }

    diag.effective_warmup_steps = adaptive.effective_warmup(torsions);
    diag.effective_patience = adaptive.effective_patience(torsions);

    let is_cancelled = || cancel.is_some_and(|f| f.load(Ordering::Relaxed));
    let mut acct = SearchAccounting {
        chains_requested: search.num_chains,
        ..SearchAccounting::default()
    };
    let mut chains: Vec<AdaptiveChainState> = (0..search.num_chains)
        .map(|_| AdaptiveChainState {
            initialized: false,
            active: false,
            walker_pose: Pose::identity(torsions),
            walker_energy: PoseEnergy::default(),
            best_energy: f64::INFINITY,
            stagnant_steps: 0,
            boost_steps: 0,
            proposals_run: 0,
        })
        .collect();
    let mut archive = Vec::new();
    let mut known_basins: Vec<Vec<Vec3>> = Vec::new();
    let mut best: Option<CandidatePose> = None;
    let mut next_id: u64 = 1;

    // Stage 1: initialization retries.
    for retry in 0..=search.max_init_retries_per_chain {
        if acct.cancelled || is_cancelled() {
            acct.cancelled = true;
            break;
        }
        let mut plan = work.remaining();
        let mut init_chains = Vec::new();
        let mut starts = Vec::new();
        let mut budgets = Vec::new();
        for (chain_id, chain) in chains.iter().enumerate() {
            if !chain.initialized {
                let b = search.local_opt.max_evaluations.min(plan);
                if b == 0 {
                    break;
                }
                plan -= b;
                let mut rng = derive_stream_rng(
                    search.seed,
                    search.ligand_identity_hash,
                    chain_id,
                    RngPhase::Initialization,
                    0,
                    retry,
                );
                let start = match &search.initial_poses {
                    Some(poses) => poses[chain_id].clone(),
                    None => sample_initial_pose(&mut rng, &search.search_box, torsions)?,
                };
                init_chains.push(chain_id);
                starts.push(start);
                budgets.push(b);
            }
        }
        if init_chains.is_empty() {
            break;
        }
        acct.init_attempts += init_chains.len();
        let outcomes = work.optimize_batch(&budgets, || {
            evaluator.optimize_batch_counted(&starts, &search.local_opt, &budgets)
        })?;
        acct.cancelled |= is_cancelled()
            && outcomes
                .iter()
                .any(CountedLocalOptResult::evaluation_denied);
        for (chain_id, receipt) in init_chains.into_iter().zip(outcomes) {
            let Ok(outcome) = receipt.result else {
                continue;
            };
            acct.total_local_iterations += outcome.iterations;
            let Ok(hc) = extract_heavy_coords(&outcome.atom_coords, heavy) else {
                continue;
            };
            if !outcome.termination.is_eligible() || !outcome.energy.is_finite() {
                continue;
            }
            if outcome.termination.is_truncated() {
                acct.proposals_truncated_local += 1;
            }
            let violation = search.search_box.max_violation(&hc);
            let feasible = violation <= search.search_box.feasibility_tolerance_angstrom;
            let candidate = CandidatePose {
                candidate_id: next_id,
                chain_id,
                proposal_index: 0,
                pose: outcome.pose.clone(),
                energy: outcome.energy,
                heavy_coords: hc,
                atom_coords: outcome.atom_coords,
                local_termination: outcome.termination,
                local_truncated: outcome.termination.is_truncated(),
                local_evaluations: outcome.evaluations,
                local_iterations: outcome.iterations,
                max_box_violation_angstrom: violation,
                feasible,
            };
            next_id += 1;
            update_best_pose(&mut best, &candidate);
            if feasible {
                if is_novel_basin(
                    &known_basins,
                    &candidate.heavy_coords,
                    adaptive.novel_basin_rmsd_cutoff,
                    &search.rmsd_metric,
                )? && known_basins.len() < MAX_TRACKED_BASINS
                {
                    known_basins.push(candidate.heavy_coords.clone());
                }
                archive.push(candidate);
            } else {
                acct.proposals_infeasible += 1;
            }
            let c = &mut chains[chain_id];
            c.initialized = true;
            c.active = true;
            c.walker_pose = outcome.pose;
            c.walker_energy = outcome.energy;
            c.best_energy = outcome.energy.search_objective;
        }
        if chains.iter().all(|c| c.initialized) {
            break;
        }
    }

    acct.chains_initialized = chains.iter().filter(|c| c.initialized).count();
    acct.chains_failed_initialization = search.num_chains - acct.chains_initialized;
    if acct.chains_initialized == 0 {
        diag.proposals_per_chain = vec![0; search.num_chains];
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

    // Stage 2: adaptive MC rounds.
    let max_total_proposals = search.num_chains.saturating_mul(search.proposals_per_chain);
    let mut total_proposals = 0usize;
    let mut budget_exhausted = false;

    for round in 1.. {
        if acct.cancelled || is_cancelled() {
            acct.cancelled = true;
            break;
        }
        if work.remaining() == 0 {
            if search.max_total_evaluations.is_some() {
                budget_exhausted = true;
            }
            break;
        }
        if total_proposals >= max_total_proposals {
            break;
        }

        if round > diag.effective_warmup_steps {
            let global_best = chains
                .iter()
                .filter(|c| c.initialized)
                .map(|c| c.best_energy)
                .fold(f64::INFINITY, f64::min);
            let mut active_count = chains.iter().filter(|c| c.initialized && c.active).count();
            let keep_floor = adaptive.min_active_chains.min(acct.chains_initialized);
            if active_count > keep_floor {
                let mut candidates_to_demote: Vec<(usize, f64)> = chains
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| {
                        c.initialized
                            && c.active
                            && c.stagnant_steps >= diag.effective_patience
                            && c.best_energy > global_best + adaptive.energy_window_demote_kcal_mol
                    })
                    .map(|(idx, c)| (idx, c.best_energy))
                    .collect();
                candidates_to_demote
                    .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
                for (idx, _) in candidates_to_demote {
                    if active_count <= keep_floor {
                        break;
                    }
                    chains[idx].active = false;
                    active_count -= 1;
                    diag.chains_demoted += 1;
                }
            }
        }

        let remaining_prop_budget = max_total_proposals - total_proposals;
        let active_indices: Vec<usize> = chains
            .iter()
            .enumerate()
            .filter(|(_, c)| c.initialized && c.active)
            .map(|(i, _)| i)
            .take(remaining_prop_budget)
            .collect();
        if active_indices.is_empty() {
            break;
        }

        let ran = dispatch_chain_step(
            evaluator,
            search,
            adaptive,
            torsions,
            heavy,
            &active_indices,
            &mut chains,
            &mut known_basins,
            &mut archive,
            &mut best,
            &mut acct,
            work,
            &mut next_id,
            &mut diag.novel_basins_discovered,
            &is_cancelled,
        )?;
        total_proposals += ran;
        if ran < active_indices.len() {
            if search.max_total_evaluations.is_some() && work.remaining() == 0 {
                budget_exhausted = true;
            }
            break;
        }

        if !acct.cancelled
            && !is_cancelled()
            && work.remaining() > 0
            && total_proposals < max_total_proposals
        {
            let boost_cap = max_total_proposals - total_proposals;
            let boost_indices: Vec<usize> = chains
                .iter()
                .enumerate()
                .filter(|(_, c)| c.initialized && c.active && c.boost_steps > 0)
                .map(|(i, _)| i)
                .take(boost_cap)
                .collect();
            if !boost_indices.is_empty() {
                let ran_boost = dispatch_chain_step(
                    evaluator,
                    search,
                    adaptive,
                    torsions,
                    heavy,
                    &boost_indices,
                    &mut chains,
                    &mut known_basins,
                    &mut archive,
                    &mut best,
                    &mut acct,
                    work,
                    &mut next_id,
                    &mut diag.novel_basins_discovered,
                    &is_cancelled,
                )?;
                for &idx in boost_indices.iter().take(ran_boost) {
                    chains[idx].boost_steps = chains[idx].boost_steps.saturating_sub(1);
                }
                diag.boost_proposals_run += ran_boost;
                total_proposals += ran_boost;
            }
        }

        diag.rounds_completed += 1;
    }

    if search.max_total_evaluations.is_some() && work.remaining() == 0 {
        budget_exhausted = true;
    }
    diag.proposals_per_chain = chains.iter().map(|c| c.proposals_run).collect();

    let final_cfg = ClusteringConfig {
        rmsd_cutoff: search.archive_rmsd_cutoff,
        max_modes: search.num_modes,
        energy_window: search.energy_window,
        metric: search.rmsd_metric.clone(),
    };
    let candidates = cluster_top_k(&archive, &final_cfg)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mc_search::{PoseEvaluation, SearchBoxBounds};
    use fd_core::EvalError;

    struct MultiWellAdaptiveEval {
        torsions: usize,
    }

    impl PoseSearchEvaluator for MultiWellAdaptiveEval {
        fn active_torsions(&self) -> usize {
            self.torsions
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let p = pose.translation;
            // Two distinct basins: shallow false minimum near x = -4, deep global well near x = +4.
            let e_left = -2.0 + 0.5 * ((p.x + 4.0).powi(2) + p.y * p.y + p.z * p.z);
            let e_right = -12.0 + 0.5 * ((p.x - 4.0).powi(2) + p.y * p.y + p.z * p.z);
            let (e, gx) = if p.x < 0.0 {
                (e_left, p.x + 4.0)
            } else {
                (e_right, p.x - 4.0)
            };
            let grad_tor = vec![0.0; self.torsions];
            let mut param_gradient = vec![gx, p.y, p.z, 0.0, 0.0, 0.0];
            param_gradient.extend(grad_tor);
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: e,
                    search_objective: e,
                    ..PoseEnergy::default()
                },
                atom_coords: vec![p],
                param_gradient,
            })
        }
    }

    /// Deterministic rugged landscape with sparse deep pockets every 4 A in x.
    struct BasinDiscoveryEval;

    impl PoseSearchEvaluator for BasinDiscoveryEval {
        fn active_torsions(&self) -> usize {
            0
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let p = pose.translation;
            let e = -5.0 + 0.05 * (p.x * p.x + p.y * p.y + p.z * p.z) - 0.8 * (p.x * 0.9).cos();
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: e,
                    search_objective: e,
                    ..PoseEnergy::default()
                },
                atom_coords: vec![p],
                param_gradient: vec![0.0; 6],
            })
        }
    }

    fn rigid_pose(translation: Vec3) -> Pose {
        let mut p = Pose::identity(0);
        p.translation = translation;
        p
    }

    #[test]
    fn novelty_respects_configured_graph_symmetry() {
        use crate::rmsd::{AutomorphismGroup, GraphNodeLabel};

        let carbon = GraphNodeLabel {
            element_key: 6,
            formal_charge: None,
            isotope: None,
            aromatic: false,
            xs_type_id: Some(0),
        };
        let group = AutomorphismGroup::compute(&[carbon; 2], &[(0, 1, 1)], 64).unwrap();
        let a = Vec3::new(-1.5, 0.0, 0.0);
        let b = Vec3::new(1.5, 0.0, 0.0);
        let known = [vec![a, b]];
        assert!(is_novel_basin(&known, &[b, a], 2.0, &RmsdMetric::DirectAtomOrder).unwrap());
        assert!(!is_novel_basin(&known, &[b, a], 2.0, &RmsdMetric::SymmetryAware(group)).unwrap());
    }

    #[test]
    fn adaptive_config_validation_rejects_invalid_values() {
        let ok = AdaptiveMcConfig::default();
        assert!(ok.validate().is_ok());

        for bad in [
            AdaptiveMcConfig {
                dof_patience_per_torsion: -0.1,
                ..ok.clone()
            },
            AdaptiveMcConfig {
                improvement_eps_kcal_mol: f64::NAN,
                ..ok.clone()
            },
            AdaptiveMcConfig {
                energy_window_demote_kcal_mol: -1.0,
                ..ok.clone()
            },
            AdaptiveMcConfig {
                novel_basin_rmsd_cutoff: 0.0,
                ..ok.clone()
            },
            AdaptiveMcConfig {
                min_active_chains: 0,
                ..ok
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn adaptive_mc_respects_exact_cap_and_is_deterministic() {
        let eval = MultiWellAdaptiveEval { torsions: 0 };
        let mut search = SearchConfig::new(
            SearchBoxBounds::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(14.0, 14.0, 14.0)).unwrap(),
        );
        search.seed = 42;
        search.num_chains = 8;
        search.proposals_per_chain = 20;
        search.max_total_evaluations = Some(256);
        search.local_opt.max_evaluations = 8;
        search.local_opt.max_iterations = 8;

        let cfg = AdaptiveMcConfig::default();
        let (r1, d1) = run_mc_search_adaptive_counted(&eval, &search, &cfg, None).unwrap();
        let (r2, d2) = run_mc_search_adaptive_counted(&eval, &search, &cfg, None).unwrap();
        assert_eq!(r1.result, r2.result);
        assert_eq!(d1, d2);
        assert!(r1.work.joint_evaluations <= 256);
        assert_eq!(
            r1.result.accounting.total_joint_evaluations,
            r1.work.joint_evaluations
        );
    }

    #[test]
    fn stagnation_demotes_high_energy_chains_and_reallocates_budget() {
        let eval = MultiWellAdaptiveEval { torsions: 0 };
        let mut search = SearchConfig::new(
            SearchBoxBounds::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(14.0, 14.0, 14.0)).unwrap(),
        );
        search.seed = 9;
        search.num_chains = 8;
        search.proposals_per_chain = 24;
        search.max_init_retries_per_chain = 0;
        search.max_total_evaluations = Some(400);
        search.local_opt.max_evaluations = 4;
        search.local_opt.max_iterations = 4;
        search.translation_step_angstrom = 0.2;
        // 4 chains trapped in shallow x=-4 well (-2.0 kcal/mol), 4 chains in deep x=+4 well (-12.0 kcal/mol).
        search.initial_poses = Some(vec![
            rigid_pose(Vec3::new(-4.0, 0.0, 0.0)),
            rigid_pose(Vec3::new(-4.0, 0.1, 0.0)),
            rigid_pose(Vec3::new(-4.0, -0.1, 0.0)),
            rigid_pose(Vec3::new(-4.0, 0.0, 0.1)),
            rigid_pose(Vec3::new(4.0, 0.0, 0.0)),
            rigid_pose(Vec3::new(4.0, 0.1, 0.0)),
            rigid_pose(Vec3::new(4.0, -0.1, 0.0)),
            rigid_pose(Vec3::new(4.0, 0.0, 0.1)),
        ]);
        let cfg = AdaptiveMcConfig {
            warmup_steps_per_chain: 2,
            base_stagnation_patience: 2,
            min_active_chains: 4,
            ..AdaptiveMcConfig::default()
        };
        let (_res, diag) = run_mc_search_adaptive_counted(&eval, &search, &cfg, None).unwrap();
        assert!(diag.chains_demoted > 0, "expected demoted chains: {diag:?}");
        let min_demoted_props = diag.proposals_per_chain[0..4]
            .iter()
            .copied()
            .min()
            .unwrap();
        let max_kept_props = diag.proposals_per_chain[4..8]
            .iter()
            .copied()
            .max()
            .unwrap();
        assert!(
            max_kept_props > min_demoted_props,
            "expected budget reallocation to surviving chains: {diag:?}"
        );
    }

    #[test]
    fn novel_basin_discovery_grants_boost_steps_and_resets_stagnation() {
        let eval = BasinDiscoveryEval;
        let mut search = SearchConfig::new(
            SearchBoxBounds::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(20.0, 20.0, 20.0)).unwrap(),
        );
        search.seed = 15;
        search.num_chains = 4;
        search.proposals_per_chain = 16;
        search.max_init_retries_per_chain = 0;
        search.max_total_evaluations = Some(512);
        search.local_opt.max_evaluations = 2;
        search.local_opt.max_iterations = 2;
        search.translation_step_angstrom = 3.5;
        search.initial_poses = Some(vec![
            rigid_pose(Vec3::new(0.0, 0.0, 0.0)),
            rigid_pose(Vec3::new(0.1, 0.0, 0.0)),
            rigid_pose(Vec3::new(0.2, 0.0, 0.0)),
            rigid_pose(Vec3::new(0.3, 0.0, 0.0)),
        ]);
        let cfg = AdaptiveMcConfig {
            novel_basin_rmsd_cutoff: 1.5,
            novel_basin_boost_steps: 2,
            min_active_chains: 4,
            ..AdaptiveMcConfig::default()
        };
        let (_res, diag) = run_mc_search_adaptive_counted(&eval, &search, &cfg, None).unwrap();
        assert!(diag.novel_basins_discovered > 0, "{diag:?}");
        assert!(diag.boost_proposals_run > 0, "{diag:?}");
    }

    #[test]
    fn dof_scaling_increases_warmup_and_patience_for_flexible_ligands() {
        let rigid_eval = MultiWellAdaptiveEval { torsions: 0 };
        let flex_eval = MultiWellAdaptiveEval { torsions: 12 };
        let mut search = SearchConfig::new(
            SearchBoxBounds::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(10.0, 10.0, 10.0)).unwrap(),
        );
        search.seed = 1;
        search.num_chains = 4;
        search.proposals_per_chain = 4;
        search.max_total_evaluations = Some(128);
        search.local_opt.max_evaluations = 4;
        search.local_opt.max_iterations = 4;
        let cfg = AdaptiveMcConfig::default();

        let (_r_rigid, d_rigid) =
            run_mc_search_adaptive_counted(&rigid_eval, &search, &cfg, None).unwrap();
        let (_r_flex, d_flex) =
            run_mc_search_adaptive_counted(&flex_eval, &search, &cfg, None).unwrap();

        assert_eq!(d_rigid.effective_warmup_steps, 4);
        assert_eq!(d_rigid.effective_patience, 6);
        assert_eq!(d_flex.effective_warmup_steps, 7);
        assert_eq!(d_flex.effective_patience, 12);
    }
}
