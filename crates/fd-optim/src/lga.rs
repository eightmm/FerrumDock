//! LGA-inspired population global search (`lga` v1, experimental).
//!
//! A population of poses evolves for a fixed number of generations. Each
//! generation keeps the `elite_count` best individuals, breeds the remainder
//! by deterministic tournament selection, crossover (translation convex
//! blend, shortest-arc quaternion NLERP, shortest-arc torsion blend wrapped to
//! `(-pi, pi]`) and Gaussian mutation in the box / SO(3) / torsion chart, and
//! locally minimizes each new individual with probability `local_search_rate`.
//! Individuals not selected for local search are scored by one energy-only
//! evaluation. Every evaluation is charged to the shared
//! `search.max_total_evaluations` pool and to [`SearchAccounting`].
//!
//! This is Lamarckian in the sense that locally minimized poses replace their
//! genotype; it is not a reproduction of AutoDock's LGA and its defaults are
//! untuned. `search.num_chains`, `proposals_per_chain` and the MC Metropolis
//! fields are unused. `proposals_accepted_mc` / `proposals_rejected_mc` count
//! feasible / infeasible offspring. The counted API also records unsuccessful
//! value-only offspring as rejections. Infeasible and failed offspring keep
//! an eligible parent in that population slot. The counted API charges failed
//! local solves the work reported by the evaluator. The legacy API charges
//! their planned local budget.
//! Random streams mix an LGA-specific domain into the ligand identity, so they
//! never coincide with `mc-chains` or `csa` streams.

use crate::csa::PopulationWork;
use crate::mc_search::{
    derive_stream_rng, CandidatePose, CountedBatchSearchError, CountedLocalOptResult,
    CountedMcSearchResult, LocalOptWork, LocalTermination, McSearchResult, Pcg64, PopulationMode,
    PoseEnergy, PoseSearchEvaluator, RngPhase, SearchAccounting, SearchBoxBounds, SearchConfig,
    SearchError, SearchStopReason,
};
use crate::rmsd::{
    cluster_top_k, ordered_for_clustering, ClusteringConfig, DiversePoseCandidate, RmsdMetric,
};
use fd_core::{wrap_angle_pi, EvalError, Pose, UnitQuaternion, Vec3};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

/// Mixed into `ligand_identity_hash` so LGA streams are disjoint from MC/CSA.
const LGA_STREAM_DOMAIN: u64 = 0x16A0_0000_0000_0001;

#[derive(Clone, Debug, PartialEq)]
pub struct LgaConfig {
    pub population_size: usize,
    pub generations: usize,
    pub tournament_size: usize,
    pub crossover_rate: f64,
    /// Per-gene (translation, rotation, each torsion) mutation probability.
    pub mutation_rate: f64,
    /// Probability that a new individual is locally minimized.
    pub local_search_rate: f64,
    pub elite_count: usize,
    pub translation_sigma_angstrom: f64,
    pub rotation_sigma_rad: f64,
    pub torsion_sigma_rad: f64,
}

impl Default for LgaConfig {
    fn default() -> Self {
        Self {
            population_size: 16,
            generations: 16,
            tournament_size: 3,
            crossover_rate: 0.8,
            mutation_rate: 0.3,
            local_search_rate: 0.25,
            elite_count: 2,
            translation_sigma_angstrom: 1.0,
            rotation_sigma_rad: 0.5,
            torsion_sigma_rad: 0.8,
        }
    }
}

impl LgaConfig {
    pub fn validate(&self) -> Result<(), SearchError> {
        if self.population_size == 0 {
            return Err(SearchError::InvalidConfig(
                "LGA population_size must be positive",
            ));
        }
        if self.generations == 0 {
            return Err(SearchError::InvalidConfig(
                "LGA generations must be positive",
            ));
        }
        if self.tournament_size == 0 || self.tournament_size > self.population_size {
            return Err(SearchError::InvalidConfig(
                "LGA tournament_size must be in 1..=population_size",
            ));
        }
        if self.elite_count >= self.population_size {
            return Err(SearchError::InvalidConfig(
                "LGA elite_count must be less than population_size",
            ));
        }
        let rate = |r: f64| r.is_finite() && (0.0..=1.0).contains(&r);
        if !rate(self.crossover_rate) || !rate(self.mutation_rate) || !rate(self.local_search_rate)
        {
            return Err(SearchError::InvalidConfig(
                "LGA rates must be finite and within [0, 1]",
            ));
        }
        let scale = |s: f64| s.is_finite() && s >= 0.0;
        if !scale(self.translation_sigma_angstrom)
            || !scale(self.rotation_sigma_rad)
            || !scale(self.torsion_sigma_rad)
        {
            return Err(SearchError::InvalidConfig(
                "LGA mutation scales must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Lower objective first, then stable tie-break ids (`best_search_pose` contract).
fn objective_order(a: &CandidatePose, b: &CandidatePose) -> std::cmp::Ordering {
    (a.energy.search_objective + 0.0)
        .total_cmp(&(b.energy.search_objective + 0.0))
        .then_with(|| a.tie_break_key().cmp(&b.tie_break_key()))
}

/// Feasible before infeasible, then lower objective, then stable ids.
fn fitness_order(a: &CandidatePose, b: &CandidatePose) -> std::cmp::Ordering {
    b.feasible
        .cmp(&a.feasible)
        .then_with(|| objective_order(a, b))
}

fn cluster_archive<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    archive: &[CandidatePose],
    cfg: &ClusteringConfig,
) -> Result<Vec<CandidatePose>, SearchError> {
    let selector = evaluator
        .population_diversity()
        .filter(|_| matches!(cfg.metric, RmsdMetric::DirectAtomOrder));
    let Some(selector) = selector else {
        return Ok(cluster_top_k(archive, cfg)?);
    };
    let ordered = ordered_for_clustering(archive, cfg)?;
    if ordered.is_empty() {
        return Ok(Vec::new());
    }
    let updates = selector.select(
        PopulationMode::OrderedArchive,
        &ordered,
        0,
        cfg.max_modes.min(ordered.len()),
        cfg.rmsd_cutoff,
    )?;
    if updates.len() != ordered.len() {
        return Err(SearchError::EvaluatorMismatch("archive decision count"));
    }
    let mut kept = Vec::new();
    for (candidate, slot) in ordered.into_iter().zip(updates) {
        if let Some(slot) = slot {
            if slot != kept.len() || slot >= cfg.max_modes {
                return Err(SearchError::EvaluatorMismatch(
                    "invalid archive selection slot",
                ));
            }
            kept.push(candidate.clone());
        }
    }
    Ok(kept)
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

fn gaussian(rng: &mut Pcg64) -> f64 {
    let (u1, u2) = (rng.next_f64_open01(), rng.next_f64_unit());
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

fn nlerp(a: UnitQuaternion, b: UnitQuaternion, t: f64) -> Result<UnitQuaternion, EvalError> {
    let (qa, mut qb) = (a.as_array(), b.as_array());
    let dot: f64 = qa.iter().zip(&qb).map(|(x, y)| x * y).sum();
    if dot < 0.0 {
        qb.iter_mut().for_each(|v| *v = -*v);
    }
    let m: Vec<f64> = qa
        .iter()
        .zip(&qb)
        .map(|(x, y)| (1.0 - t) * x + t * y)
        .collect();
    UnitQuaternion::new_normalized(m[0], m[1], m[2], m[3]).map(UnitQuaternion::canonicalize)
}

fn crossover(a: &Pose, b: &Pose, rng: &mut Pcg64) -> Result<Pose, EvalError> {
    let t = rng.next_f64_unit();
    let translation = a.translation * (1.0 - t) + b.translation * t;
    let orientation = nlerp(a.orientation, b.orientation, t)?;
    let torsions = a
        .torsions
        .iter()
        .zip(&b.torsions)
        .map(|(&x, &y)| {
            let s = rng.next_f64_unit();
            wrap_angle_pi(x + s * wrap_angle_pi(y - x)?)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Pose {
        translation,
        orientation,
        torsions,
    })
}

fn mutate(pose: &Pose, rng: &mut Pcg64, cfg: &LgaConfig) -> Result<Pose, EvalError> {
    let mut p = pose.clone();
    if rng.next_f64_unit() < cfg.mutation_rate {
        let d = Vec3::new(gaussian(rng), gaussian(rng), gaussian(rng));
        p.translation = p.translation + d * cfg.translation_sigma_angstrom;
    }
    if rng.next_f64_unit() < cfg.mutation_rate {
        let d = Vec3::new(gaussian(rng), gaussian(rng), gaussian(rng));
        p.orientation = UnitQuaternion::from_rotation_vector(d * cfg.rotation_sigma_rad)?
            .mul(p.orientation)
            .canonicalize();
    }
    for t in &mut p.torsions {
        if rng.next_f64_unit() < cfg.mutation_rate {
            *t = wrap_angle_pi(*t + gaussian(rng) * cfg.torsion_sigma_rad)?;
        }
    }
    Ok(p)
}

fn heavy_coords(atom_coords: &[Vec3], heavy: &[usize]) -> Option<Vec<Vec3>> {
    heavy
        .iter()
        .map(|&i| atom_coords.get(i).copied().filter(|c| c.is_finite()))
        .collect()
}

fn tournament<'a>(
    pop: &'a [CandidatePose],
    size: usize,
    rng: &mut Pcg64,
) -> Option<&'a CandidatePose> {
    let mut best: Option<&CandidatePose> = None;
    for _ in 0..size {
        let c = &pop[(rng.next_u64() as usize) % pop.len()];
        if best.is_none_or(|b| fitness_order(c, b).is_lt()) {
            best = Some(c);
        }
    }
    best
}

#[derive(Clone)]
struct Raw {
    pose: Pose,
    energy: PoseEnergy,
    atom_coords: Vec<Vec3>,
    term: LocalTermination,
    evals: usize,
    iters: usize,
}

struct Runner<'a, E: PoseSearchEvaluator + ?Sized> {
    evaluator: &'a E,
    search: &'a SearchConfig,
    heavy: &'a [usize],
    work: &'a mut PopulationWork,
    legacy_batch: bool,
    cancel: Option<&'a AtomicBool>,
    acct: SearchAccounting,
    next_id: u64,
}

impl<E: PoseSearchEvaluator + ?Sized> Runner<'_, E> {
    fn is_cancelled(&self) -> bool {
        self.cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// Score `starts` (locally minimized where `local[i]`, else one
    /// energy-only evaluation). Budgets are planned sequentially from the
    /// shared pool; trailing starts that would get none are not run. Returns
    /// one slot-aligned `Option<CandidatePose>` per executed start (`None` on
    /// local failure or missing heavy coords) and the number of starts run.
    fn score(
        &mut self,
        starts: &[Pose],
        local: &[bool],
        slots: &[usize],
        proposal_index: usize,
    ) -> Result<(Vec<Option<CandidatePose>>, usize), SearchError> {
        let mut plan = self.work.remaining();
        let mut budgets = Vec::with_capacity(starts.len());
        for &l in local {
            let b = if l {
                self.search.local_opt.max_evaluations.min(plan)
            } else {
                1.min(plan)
            };
            plan -= b;
            budgets.push(b);
        }
        let run = budgets.iter().take_while(|&&b| b > 0).count();
        if run == 0 {
            return Ok((Vec::new(), 0));
        }
        let loc_idx: Vec<usize> = (0..run).filter(|&i| local[i]).collect();
        let en_idx: Vec<usize> = (0..run).filter(|&i| !local[i]).collect();
        let mut raw: Vec<Option<Raw>> = vec![None; run];
        if !loc_idx.is_empty() {
            let s: Vec<Pose> = loc_idx.iter().map(|&i| starts[i].clone()).collect();
            let b: Vec<usize> = loc_idx.iter().map(|&i| budgets[i]).collect();
            let outs = self.work.optimize_batch(&b, || {
                if !self.legacy_batch {
                    return self
                        .evaluator
                        .optimize_batch_counted(&s, &self.search.local_opt, &b);
                }
                // Legacy per-start errors have no verified count. Keep the
                // historical full reservation charge to enforce the search cap.
                let outcomes = self
                    .evaluator
                    .optimize_batch(&s, &self.search.local_opt, &b)?;
                Ok(outcomes
                    .into_iter()
                    .enumerate()
                    .map(|(i, result)| {
                        let evaluations = result.as_ref().map_or_else(
                            |_| b.get(i).copied().unwrap_or(0),
                            |outcome| outcome.evaluations,
                        );
                        CountedLocalOptResult::complete(result, LocalOptWork::joint(evaluations))
                    })
                    .collect())
            })?;
            self.acct.cancelled |=
                self.is_cancelled() && outs.iter().any(CountedLocalOptResult::evaluation_denied);
            for (&i, receipt) in loc_idx.iter().zip(outs) {
                if let Ok(o) = receipt.result {
                    self.acct.total_local_iterations += o.iterations;
                    if o.termination.is_eligible() && o.energy.is_finite() {
                        raw[i] = Some(Raw {
                            pose: o.pose,
                            energy: o.energy,
                            atom_coords: o.atom_coords,
                            term: o.termination,
                            evals: o.evaluations,
                            iters: o.iterations,
                        });
                    }
                }
            }
        }
        if !en_idx.is_empty() {
            let s: Vec<Pose> = en_idx.iter().map(|&i| starts[i].clone()).collect();
            self.work.reserve(s.len())?;
            let outs: Vec<_> = if self.legacy_batch {
                self.evaluator
                    .evaluate_batch(&s)
                    .into_iter()
                    .map(|result| (result, true))
                    .collect()
            } else {
                s.iter()
                    .map(|pose| self.evaluator.evaluate_pose_counted(pose))
                    .collect()
            };
            let returned = outs.len();
            let cancelled = self.is_cancelled();
            for (&i, (res, started)) in en_idx.iter().zip(outs) {
                self.work.settle(
                    1,
                    LocalOptWork {
                        energy_only_evaluations: usize::from(started),
                        ..LocalOptWork::default()
                    },
                    false,
                )?;
                if !started {
                    self.acct.cancelled |= cancelled;
                    continue;
                }
                if let Ok(e) = res {
                    if e.energy.is_finite() {
                        raw[i] = Some(Raw {
                            pose: starts[i].clone(),
                            energy: e.energy,
                            atom_coords: e.atom_coords,
                            term: LocalTermination::BestStateNotConverged,
                            evals: 0,
                            iters: 0,
                        });
                    }
                }
            }
            if returned != s.len() {
                self.work.mark_indeterminate();
                return Err(SearchError::EvaluatorMismatch(
                    "evaluate_batch returned mismatched result count",
                ));
            }
        }
        let mut out = Vec::with_capacity(run);
        for (i, r) in raw.into_iter().enumerate() {
            let Some(Raw {
                pose,
                energy,
                atom_coords,
                term,
                evals,
                iters,
            }) = r
            else {
                if self.legacy_batch || local[i] {
                    self.acct.proposals_rejected_local_failure += 1;
                }
                out.push(None);
                continue;
            };
            let Some(hc) = heavy_coords(&atom_coords, self.heavy) else {
                if self.legacy_batch || local[i] {
                    self.acct.proposals_rejected_local_failure += 1;
                }
                out.push(None);
                continue;
            };
            if term.is_truncated() {
                self.acct.proposals_truncated_local += 1;
            }
            let violation = self.search.search_box.max_violation(&hc);
            out.push(Some(CandidatePose {
                candidate_id: self.next_id,
                chain_id: slots[i],
                proposal_index,
                pose,
                energy,
                heavy_coords: hc,
                atom_coords,
                local_termination: term,
                local_truncated: term.is_truncated(),
                local_evaluations: evals,
                local_iterations: iters,
                max_box_violation_angstrom: violation,
                feasible: violation <= self.search.search_box.feasibility_tolerance_angstrom,
            }));
            self.next_id += 1;
        }
        Ok((out, run))
    }
}

/// Run LGA with legacy batch dispatch and conservative local failure charges.
/// Use [`run_lga_search_counted`] with an evaluator that supplies work receipts.
pub fn run_lga_search<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    config: &LgaConfig,
    cancel: Option<&AtomicBool>,
) -> Result<McSearchResult, SearchError> {
    run_lga_search_with(evaluator, search, config, cancel, true)
        .map(|counted| counted.result)
        .map_err(|failure| failure.error)
}

/// Run LGA with counted local batches and scalar guarded value evaluations.
/// Exact local counts require receipts from
/// [`PoseSearchEvaluator::optimize_batch_counted`]. A fatal error returns a
/// ledger for one task. A cancellation signal takes effect before dispatch
/// or when a local or value evaluation reports a guard denial.
pub fn run_lga_search_counted<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    config: &LgaConfig,
    cancel: Option<&AtomicBool>,
) -> Result<CountedMcSearchResult, CountedBatchSearchError> {
    run_lga_search_with(evaluator, search, config, cancel, false)
}

fn run_lga_search_with<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    config: &LgaConfig,
    cancel: Option<&AtomicBool>,
    legacy_batch: bool,
) -> Result<CountedMcSearchResult, CountedBatchSearchError> {
    let mut work = PopulationWork::new(search);
    let result = run_lga(evaluator, search, config, cancel, &mut work, legacy_batch);
    work.finish(result)
}

fn run_lga<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    config: &LgaConfig,
    cancel: Option<&AtomicBool>,
    work: &mut PopulationWork,
    legacy_batch: bool,
) -> Result<McSearchResult, SearchError> {
    search.validate()?;
    config.validate()?;
    let torsions = evaluator.active_torsions();
    search.validate_initial_poses(config.population_size, torsions)?;
    let heavy = evaluator.heavy_atom_indices();
    if heavy.is_empty() {
        return Err(SearchError::EvaluatorMismatch(
            "evaluator must expose at least one heavy atom",
        ));
    }
    let id_hash = search.ligand_identity_hash ^ LGA_STREAM_DOMAIN;
    let mut run = Runner {
        evaluator,
        search,
        heavy,
        work,
        legacy_batch,
        cancel,
        acct: SearchAccounting {
            chains_requested: config.population_size,
            ..SearchAccounting::default()
        },
        next_id: 1,
    };
    let mut pop: Vec<CandidatePose> = Vec::new();
    let mut archive: Vec<CandidatePose> = Vec::new();
    let mut best: Option<CandidatePose> = None;
    let mut budget_exhausted = false;

    let record_one = |candidate: &CandidatePose,
                      archive: &mut Vec<CandidatePose>,
                      best: &mut Option<CandidatePose>|
     -> Result<(), SearchError> {
        if best
            .as_ref()
            .is_none_or(|b| objective_order(candidate, b).is_lt())
        {
            *best = Some(candidate.clone());
        }
        if candidate.feasible {
            archive.push(candidate.clone());
            if archive.len() > search.archive_capacity {
                let prune_cfg = ClusteringConfig {
                    rmsd_cutoff: search.archive_rmsd_cutoff,
                    max_modes: search.archive_capacity,
                    energy_window: search.energy_window,
                    metric: search.rmsd_metric.clone(),
                };
                *archive = cluster_archive(evaluator, archive, &prune_cfg)?;
            }
        }
        Ok(())
    };

    // Initial population, retried up to the configured retries.
    'init: for retry in 0..=search.max_init_retries_per_chain {
        if run.acct.cancelled || run.is_cancelled() {
            run.acct.cancelled = true;
            break;
        }
        let needed = config.population_size.saturating_sub(pop.len());
        if needed == 0 || run.work.remaining() == 0 {
            break;
        }
        let mut starts = Vec::with_capacity(needed);
        let mut local = Vec::with_capacity(needed);
        let slots: Vec<usize> = (0..needed).collect();
        for &slot in &slots {
            let mut rng = derive_stream_rng(
                search.seed,
                id_hash,
                slot,
                RngPhase::Initialization,
                retry,
                pop.len(),
            );
            starts.push(match &search.initial_poses {
                Some(poses) => poses[slot].clone(),
                None => sample_initial_pose(&mut rng, &search.search_box, torsions)?,
            });
            local.push(rng.next_f64_unit() < config.local_search_rate);
        }
        let (cands, ran) = run.score(&starts, &local, &slots, 0)?;
        run.acct.init_attempts += ran;
        for c in cands.into_iter().flatten() {
            record_one(&c, &mut archive, &mut best)?;
            if !c.feasible {
                run.acct.proposals_infeasible += 1;
                continue;
            }
            pop.push(c);
            if pop.len() >= config.population_size {
                break 'init;
            }
        }
    }
    run.acct.chains_initialized = pop.len();
    run.acct.chains_failed_initialization = config.population_size.saturating_sub(pop.len());

    if pop.is_empty() {
        return Ok(McSearchResult {
            candidates: Vec::new(),
            best_search_pose: best,
            stop_reason: if run.acct.cancelled {
                SearchStopReason::Cancelled
            } else {
                SearchStopReason::AllChainsFailedInitialization
            },
            accounting: run.acct,
        });
    }

    for generation in 1..=config.generations {
        if run.acct.cancelled || run.is_cancelled() {
            run.acct.cancelled = true;
            break;
        }
        if run.work.remaining() == 0 {
            budget_exhausted = true;
            break;
        }
        pop.sort_by(fitness_order);
        let elites = config.elite_count.min(pop.len());
        let n_children = config.population_size.saturating_sub(elites);
        let mut starts = Vec::with_capacity(n_children);
        let mut local = Vec::with_capacity(n_children);
        let slots: Vec<usize> = (elites..elites + n_children).collect();
        for &slot in &slots {
            let mut sel = derive_stream_rng(
                search.seed,
                id_hash,
                slot,
                RngPhase::MoveSelection,
                generation,
                0,
            );
            let mut val = derive_stream_rng(
                search.seed,
                id_hash,
                slot,
                RngPhase::MoveValue,
                generation,
                0,
            );
            let mut acc = derive_stream_rng(
                search.seed,
                id_hash,
                slot,
                RngPhase::Acceptance,
                generation,
                0,
            );
            let p1 = tournament(&pop, config.tournament_size, &mut sel)
                .expect("population is non-empty and tournament_size >= 1");
            let p2 = tournament(&pop, config.tournament_size, &mut sel)
                .expect("population is non-empty and tournament_size >= 1");
            let child = if sel.next_f64_unit() < config.crossover_rate {
                crossover(&p1.pose, &p2.pose, &mut val)?
            } else {
                p1.pose.clone()
            };
            starts.push(mutate(&child, &mut val, config)?);
            local.push(acc.next_f64_unit() < config.local_search_rate);
        }
        let (cands, ran) = run.score(&starts, &local, &slots, generation)?;
        run.acct.proposals_attempted += ran;
        let mut next: Vec<CandidatePose> = pop[..elites].to_vec();
        for (k, &slot) in slots.iter().enumerate() {
            let retained_parent = || {
                let mut parent = if slot < pop.len() {
                    pop[slot].clone()
                } else {
                    pop[k % pop.len()].clone()
                };
                parent.chain_id = slot;
                parent
            };
            match cands.get(k) {
                Some(Some(c)) => {
                    record_one(c, &mut archive, &mut best)?;
                    if c.feasible {
                        run.acct.proposals_accepted_mc += 1;
                        next.push(c.clone());
                    } else {
                        run.acct.proposals_infeasible += 1;
                        run.acct.proposals_rejected_mc += 1;
                        next.push(retained_parent());
                    }
                }
                Some(None) => {
                    if !run.legacy_batch && !local[k] {
                        run.acct.proposals_rejected_mc += 1;
                    }
                    next.push(retained_parent());
                }
                None => {
                    // Untouched slot from partial generation due to budget exhaustion.
                    if slot < pop.len() {
                        next.push(retained_parent());
                    }
                }
            }
        }
        if next.is_empty() {
            next = pop.clone();
        }
        pop = next;
    }
    if search.max_total_evaluations.is_some() && run.work.remaining() == 0 {
        budget_exhausted = true;
    }

    let final_cfg = ClusteringConfig {
        rmsd_cutoff: search.archive_rmsd_cutoff,
        max_modes: search.num_modes,
        energy_window: search.energy_window,
        metric: search.rmsd_metric.clone(),
    };
    let candidates = cluster_archive(evaluator, &archive, &final_cfg)?;
    let stop_reason = if run.acct.cancelled {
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
        accounting: run.acct,
    })
}
