//! Opt-in P5 adaptive search controller reusing `mc_search` primitives.
//!
//! Supports independent experiments on:
//! - P5-01: fast/full two-stage selective local minimization
//! - P5-02: single-evaluation pre-minimization clash filtering with optional
//!   out-of-budget false-rejection auditing
//! - P5-04: independent Metropolis acceptance objectives (`VinaOnly`,
//!   `EmpiricalOnly`, `Mixed`)
//! - P5-05: stage-by-stage candidate retention telemetry
//!
//! Does not modify or replace existing `run_mc_search`, `csa`, or `lga`.

use crate::mc_search::{
    derive_stream_rng, optimize_pose_local_counted, CandidatePose, LocalOptConfig, Pcg64,
    PoseEnergy, PoseSearchEvaluator, RngPhase, SearchBoxBounds, SearchError,
};
use crate::rmsd::{cluster_top_k, ClusteringConfig};
use fd_core::{wrap_angle_pi, Pose, UnitQuaternion, Vec3};

/// Acceptance objective policy for Metropolis MC transitions (P5-04).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AcceptanceMode {
    /// Standard Vina/search objective acceptance.
    VinaOnly,
    /// Pure empirical score acceptance with calibrated temperature.
    EmpiricalOnly { temperature: f64 },
    /// Linear blend `(1 - alpha) * vina + alpha * empirical`.
    Mixed { alpha: f64, temperature: f64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveSearchConfig {
    pub seed: u64,
    pub num_chains: usize,
    pub max_evaluations: usize,
    pub num_modes: usize,
    pub mc_temperature: f64,
    pub translation_step: f64,
    pub rotation_step: f64,
    pub torsion_step: f64,
    /// P5-02: if `Some(thr)`, reject proposals whose initial single-eval
    /// `search_objective > thr` (or is non-finite) before BFGS minimization.
    pub clash_filter_threshold: Option<f64>,
    /// P5-02 diagnostic: run out-of-budget full minimization on every Nth
    /// rejected clash candidate (`0` disables auditing).
    pub audit_clash_sample_every: usize,
    /// P5-01: optional fast first-pass BFGS budget.
    pub fast_local_evals: Option<usize>,
    /// P5-01: full refinement BFGS budget.
    pub full_local_evals: usize,
    /// P5-01: promote fast-minimized pose to full refinement when
    /// `fast_energy <= chain_best_energy + promotion_margin`.
    pub promotion_margin: f64,
    pub acceptance_mode: AcceptanceMode,
    pub local_opt: LocalOptConfig,
    pub rmsd_cutoff: f64,
}

impl Default for AdaptiveSearchConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            num_chains: 16,
            max_evaluations: 32_768,
            num_modes: 20,
            mc_temperature: 1.2,
            translation_step: 2.0,
            rotation_step: 1.0,
            torsion_step: 1.0,
            clash_filter_threshold: None,
            audit_clash_sample_every: 0,
            fast_local_evals: None,
            full_local_evals: 64,
            promotion_margin: 3.0,
            acceptance_mode: AcceptanceMode::VinaOnly,
            local_opt: LocalOptConfig::default(),
            rmsd_cutoff: 2.0,
        }
    }
}

/// Exact work accounting and stage-by-stage candidate retention telemetry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AdaptiveSearchTelemetry {
    pub total_evaluations: usize,
    pub screen_evaluations: usize,
    pub fast_evaluations: usize,
    pub full_evaluations: usize,
    pub empirical_evaluations: usize,
    pub proposals_total: usize,
    pub clash_rejected: usize,
    pub saved_local_evals_estimate: usize,
    pub clash_audit_checked: usize,
    pub clash_audit_recovered_better_than_best: usize,
    pub fast_minimized: usize,
    pub full_refined: usize,
    pub accepted: usize,
    pub candidates_admitted: usize,
    pub candidates_clustered: usize,
}

#[derive(Clone, Debug)]
pub struct AdaptiveSearchResult {
    pub candidates: Vec<CandidatePose>,
    pub best_energy: Option<PoseEnergy>,
    pub telemetry: AdaptiveSearchTelemetry,
}

fn random_initial_pose(rng: &mut Pcg64, search_box: &SearchBoxBounds, n_tors: usize) -> Pose {
    let half = search_box.size * 0.5;
    let translation = Vec3::new(
        rng.uniform_range(search_box.center.x - half.x, search_box.center.x + half.x),
        rng.uniform_range(search_box.center.y - half.y, search_box.center.y + half.y),
        rng.uniform_range(search_box.center.z - half.z, search_box.center.z + half.z),
    );
    let orientation = rng.uniform_rotation().unwrap_or(UnitQuaternion::IDENTITY);
    let torsions = (0..n_tors)
        .map(|_| rng.uniform_range(-std::f64::consts::PI, std::f64::consts::PI))
        .collect();
    Pose {
        translation,
        orientation,
        torsions,
    }
}

fn mutate_pose(rng: &mut Pcg64, pose: &Pose, cfg: &AdaptiveSearchConfig) -> Pose {
    let mut next = pose.clone();
    let choice = rng.next_u64() % 3;
    match choice {
        0 => {
            let dir = rng.uniform_unit_sphere();
            let amp = rng.uniform_range(0.0, cfg.translation_step);
            next.translation = next.translation + dir * amp;
        }
        1 => {
            let axis = rng.uniform_unit_sphere();
            let ang = rng.uniform_range(-cfg.rotation_step, cfg.rotation_step);
            if let Ok(dq) = UnitQuaternion::from_rotation_vector(axis * ang) {
                next.orientation = dq.mul(next.orientation);
            }
        }
        _ => {
            if !next.torsions.is_empty() {
                let idx = (rng.next_u64() as usize) % next.torsions.len();
                let delta = rng.uniform_range(-cfg.torsion_step, cfg.torsion_step);
                if let Ok(w) = wrap_angle_pi(next.torsions[idx] + delta) {
                    next.torsions[idx] = w;
                }
            } else {
                let dir = rng.uniform_unit_sphere();
                next.translation =
                    next.translation + dir * rng.uniform_range(0.0, cfg.translation_step);
            }
        }
    }
    next
}

fn acceptance_score(mode: AcceptanceMode, vina_obj: f64, emp_score: Option<f64>) -> (f64, f64) {
    match mode {
        AcceptanceMode::VinaOnly => (vina_obj, 1.2),
        AcceptanceMode::EmpiricalOnly { temperature } => {
            (emp_score.unwrap_or(vina_obj), temperature)
        }
        AcceptanceMode::Mixed { alpha, temperature } => {
            let e = emp_score.unwrap_or(vina_obj);
            ((1.0 - alpha) * vina_obj + alpha * e, temperature)
        }
    }
}

/// Run the opt-in adaptive search controller under a strict hard evaluation cap.
pub fn run_adaptive_search<E, F>(
    evaluator: &E,
    search_box: &SearchBoxBounds,
    cfg: &AdaptiveSearchConfig,
    mut empirical_fn: Option<F>,
) -> Result<AdaptiveSearchResult, SearchError>
where
    E: PoseSearchEvaluator + ?Sized,
    F: FnMut(&[Vec3], PoseEnergy) -> f64,
{
    if cfg.num_chains == 0 || cfg.max_evaluations == 0 || cfg.full_local_evals == 0 {
        return Err(SearchError::InvalidConfig(
            "num_chains, max_evaluations, and full_local_evals must be positive",
        ));
    }
    let n_tors = evaluator.active_torsions();
    let heavy_idxs = evaluator.heavy_atom_indices();
    let mut telemetry = AdaptiveSearchTelemetry::default();
    let mut pool: Vec<CandidatePose> = Vec::new();
    let mut global_best_obj = f64::INFINITY;
    let mut global_best_energy: Option<PoseEnergy> = None;
    let mut next_cid = 1u64;

    let mut chain_rngs: Vec<Pcg64> = (0..cfg.num_chains)
        .map(|c| derive_stream_rng(cfg.seed, 0, c, RngPhase::Initialization, 0, 0))
        .collect();
    let mut chain_poses: Vec<Option<Pose>> = vec![None; cfg.num_chains];
    let mut chain_best_vina: Vec<f64> = vec![f64::INFINITY; cfg.num_chains];
    let mut chain_cur_accept: Vec<f64> = vec![f64::INFINITY; cfg.num_chains];

    let mut proposal_round = 0usize;
    while telemetry.total_evaluations < cfg.max_evaluations {
        let mut made_progress = false;
        for chain in 0..cfg.num_chains {
            if telemetry.total_evaluations >= cfg.max_evaluations {
                break;
            }
            let remaining = cfg.max_evaluations - telemetry.total_evaluations;
            let rng = &mut chain_rngs[chain];
            let start = match &chain_poses[chain] {
                None => random_initial_pose(rng, search_box, n_tors),
                Some(cur) => mutate_pose(rng, cur, cfg),
            };
            telemetry.proposals_total += 1;
            made_progress = true;

            // P5-02: Optional single-eval pre-minimization clash screen
            if let Some(thr) = cfg.clash_filter_threshold {
                if remaining == 0 {
                    break;
                }
                telemetry.screen_evaluations += 1;
                telemetry.total_evaluations += 1;
                let screen_res = evaluator.evaluate_pose(&start);
                let is_clash = match screen_res {
                    Ok(ev) => {
                        !ev.energy.search_objective.is_finite() || ev.energy.search_objective > thr
                    }
                    Err(_) => true,
                };
                if is_clash {
                    telemetry.clash_rejected += 1;
                    telemetry.saved_local_evals_estimate +=
                        cfg.fast_local_evals.unwrap_or(cfg.full_local_evals);
                    // Out-of-budget false-rejection diagnostic sample
                    if cfg.audit_clash_sample_every > 0
                        && telemetry
                            .clash_rejected
                            .is_multiple_of(cfg.audit_clash_sample_every)
                    {
                        telemetry.clash_audit_checked += 1;
                        let audit = optimize_pose_local_counted(
                            evaluator,
                            &start,
                            &cfg.local_opt,
                            cfg.full_local_evals,
                        );
                        if let Ok(out) = audit.result {
                            if out.energy.search_objective < global_best_obj {
                                telemetry.clash_audit_recovered_better_than_best += 1;
                            }
                        }
                    }
                    continue;
                }
            }

            let rem_after_screen = cfg
                .max_evaluations
                .saturating_sub(telemetry.total_evaluations);
            if rem_after_screen == 0 {
                break;
            }

            // P5-01: Optional fast -> selective full refinement
            let outcome = if let Some(fast_budget) = cfg.fast_local_evals {
                let b_fast = fast_budget.min(rem_after_screen);
                let fast_res =
                    optimize_pose_local_counted(evaluator, &start, &cfg.local_opt, b_fast);
                let fast_evals = fast_res.work.joint_evaluations;
                telemetry.fast_evaluations += fast_evals;
                telemetry.total_evaluations += fast_evals;
                telemetry.fast_minimized += 1;
                let Ok(fast_out) = fast_res.result else {
                    continue;
                };
                let promote = fast_out.energy.search_objective
                    <= chain_best_vina[chain] + cfg.promotion_margin
                    || fast_out.energy.search_objective <= global_best_obj + cfg.promotion_margin;
                let rem_full = cfg
                    .max_evaluations
                    .saturating_sub(telemetry.total_evaluations);
                if promote && rem_full > 0 {
                    let b_full = cfg.full_local_evals.min(rem_full);
                    let full_res = optimize_pose_local_counted(
                        evaluator,
                        &fast_out.pose,
                        &cfg.local_opt,
                        b_full,
                    );
                    let full_evals = full_res.work.joint_evaluations;
                    telemetry.full_evaluations += full_evals;
                    telemetry.total_evaluations += full_evals;
                    telemetry.full_refined += 1;
                    match full_res.result {
                        Ok(full_out) => full_out,
                        Err(_) => fast_out,
                    }
                } else {
                    fast_out
                }
            } else {
                let b_full = cfg.full_local_evals.min(rem_after_screen);
                let full_res =
                    optimize_pose_local_counted(evaluator, &start, &cfg.local_opt, b_full);
                let full_evals = full_res.work.joint_evaluations;
                telemetry.full_evaluations += full_evals;
                telemetry.total_evaluations += full_evals;
                telemetry.full_refined += 1;
                let Ok(full_out) = full_res.result else {
                    continue;
                };
                full_out
            };

            if !outcome.energy.search_objective.is_finite() {
                continue;
            }

            // P5-04: Optional independent empirical acceptance evaluation
            let emp_score = match (&cfg.acceptance_mode, empirical_fn.as_mut()) {
                (AcceptanceMode::VinaOnly, _) => None,
                (_, Some(f)) => {
                    telemetry.empirical_evaluations += 1;
                    let val = f(&outcome.atom_coords, outcome.energy);
                    if val.is_finite() {
                        Some(val)
                    } else {
                        None
                    }
                }
                (_, None) => None,
            };

            let (acc_val, temp) = acceptance_score(
                cfg.acceptance_mode,
                outcome.energy.search_objective,
                emp_score,
            );
            let effective_temp = if matches!(cfg.acceptance_mode, AcceptanceMode::VinaOnly) {
                cfg.mc_temperature
            } else {
                temp
            };
            let cur_val = chain_cur_accept[chain];
            let accept = chain_poses[chain].is_none()
                || acc_val <= cur_val
                || (effective_temp > 0.0
                    && rng.next_f64_open01() < ((cur_val - acc_val) / effective_temp).exp());

            if accept {
                chain_poses[chain] = Some(outcome.pose.clone());
                chain_cur_accept[chain] = acc_val;
                telemetry.accepted += 1;
            }
            if outcome.energy.search_objective < chain_best_vina[chain] {
                chain_best_vina[chain] = outcome.energy.search_objective;
            }
            if outcome.energy.search_objective < global_best_obj {
                global_best_obj = outcome.energy.search_objective;
                global_best_energy = Some(outcome.energy);
            }

            let rank_energy = match (cfg.acceptance_mode, emp_score) {
                (AcceptanceMode::VinaOnly, _) | (_, None) => outcome.energy,
                (_, Some(e)) => PoseEnergy {
                    search_objective: e,
                    ..outcome.energy
                },
            };
            let heavy_coords: Vec<Vec3> = heavy_idxs
                .iter()
                .filter_map(|&i| outcome.atom_coords.get(i).copied())
                .collect();
            pool.push(CandidatePose {
                candidate_id: next_cid,
                chain_id: chain,
                proposal_index: proposal_round,
                pose: outcome.pose,
                energy: rank_energy,
                heavy_coords,
                atom_coords: outcome.atom_coords,
                local_termination: outcome.termination,
                local_truncated: false,
                local_iterations: outcome.iterations,
                local_evaluations: outcome.evaluations,
                max_box_violation_angstrom: 0.0,
                feasible: true,
            });
            next_cid += 1;
            telemetry.candidates_admitted += 1;
        }
        proposal_round += 1;
        if !made_progress {
            break;
        }
    }

    // Keep bounded candidate pool before greedy diversity clustering
    pool.sort_by(|a, b| {
        a.energy
            .search_objective
            .total_cmp(&b.energy.search_objective)
            .then_with(|| a.candidate_id.cmp(&b.candidate_id))
    });
    pool.truncate(512);

    let clustered = cluster_top_k(
        &pool,
        &ClusteringConfig {
            max_modes: cfg.num_modes,
            rmsd_cutoff: cfg.rmsd_cutoff,
            ..ClusteringConfig::default()
        },
    )
    .map_err(|_| SearchError::InvalidConfig("clustering error"))?;
    telemetry.candidates_clustered = clustered.len();

    Ok(AdaptiveSearchResult {
        candidates: clustered,
        best_energy: global_best_energy,
        telemetry,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mc_search::PoseEvaluation;

    struct QuadraticEval {
        box_bounds: SearchBoxBounds,
        heavy: [usize; 1],
    }

    impl PoseSearchEvaluator for QuadraticEval {
        fn active_torsions(&self) -> usize {
            0
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &self.heavy
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, fd_core::EvalError> {
            let d = pose.translation - self.box_bounds.center;
            let e = d.norm_sq() - 5.0;
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: e,
                    intramolecular: 0.0,
                    box_penalty: 0.0,
                    constraint_penalty: 0.0,
                    search_objective: e,
                },
                atom_coords: vec![pose.translation],
                param_gradient: vec![2.0 * d.x, 2.0 * d.y, 2.0 * d.z, 0.0, 0.0, 0.0],
            })
        }
    }

    #[test]
    fn adaptive_search_respects_budget_and_is_deterministic() {
        let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap();
        let eval = QuadraticEval {
            box_bounds: bounds,
            heavy: [0],
        };
        let cfg = AdaptiveSearchConfig {
            seed: 7,
            num_chains: 4,
            max_evaluations: 200,
            num_modes: 5,
            clash_filter_threshold: Some(15.0),
            audit_clash_sample_every: 2,
            fast_local_evals: Some(8),
            full_local_evals: 24,
            promotion_margin: 5.0,
            acceptance_mode: AcceptanceMode::Mixed {
                alpha: 0.5,
                temperature: 1.2,
            },
            ..AdaptiveSearchConfig::default()
        };
        let r1 = run_adaptive_search(
            &eval,
            &bounds,
            &cfg,
            Some(|_c: &[Vec3], e: PoseEnergy| e.search_objective),
        )
        .unwrap();
        let r2 = run_adaptive_search(
            &eval,
            &bounds,
            &cfg,
            Some(|_c: &[Vec3], e: PoseEnergy| e.search_objective),
        )
        .unwrap();
        assert!(r1.telemetry.total_evaluations <= cfg.max_evaluations);
        assert_eq!(r1.telemetry, r2.telemetry);
        assert_eq!(r1.candidates.len(), r2.candidates.len());
        assert!(r1.telemetry.fast_minimized > 0);
        assert!(r1.best_energy.unwrap().search_objective < -4.9);
    }
}
