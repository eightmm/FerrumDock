//! Controlled matched-budget search ablation driver (P5 / P5b).
//!
//! Runs one prepared complex with one declared arm under a strict hard
//! evaluation cap (`--max-evals`), reusing `ReceptorGrid`,
//! `PreparedGridEvaluator`, `PreparedDirectEvaluator`,
//! `PreparedEmpiricalEvaluator` (`core_v1`), `PreparedEmpiricalPoseEvaluator`,
//! and `fd_optim::adaptive_search::run_adaptive_search`.
//!
//! Arms:
//!   - S00_vina_mc:                  baseline MC, Vina accept, 9-mode Vina rank
//!   - S01_vina_mc_emp_rank:         baseline MC, Vina accept, 9-mode emp rank (legacy P5)
//!   - S01w_vina_mc_wide_emp_rank:   baseline MC, Vina accept, 20-mode wide pool -> emp core_v1 rank -> top 9
//!   - S01r_vina_mc_wide_emp_refine: baseline MC, Vina accept, 20-mode wide pool -> short empirical BFGS (32 evals) -> recluster -> top 9
//!   - S02_emp_accept / S02w_emp_accept_wide:     MC emp-core-v1 accept (T=1.5), wide pool -> direct core_v1 rank -> top 9
//!   - S03_mixed_accept / S03w_mixed_accept_wide: MC 50/50 mixed accept (T=1.35), wide pool -> direct core_v1 rank -> top 9
//!   - S05_multiconf_torsion_init:   low-strain diverse torsion conformer init (64->16) + Vina MC + 20-mode wide emp core_v1 rank -> top 9
//!   - S05r_multiconf_wide_emp_refine: low-strain diverse torsion conformer init + Vina MC + 20-mode wide emp BFGS refine (32 evals) -> top 9
//!   - S04_clash_fast_full_emp / S04b_fast_full_only: legacy P5 arms

use fd_chem::descriptors::{build_receptor_chem_cache, build_static_chem_topology};
use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule, PreparedMolecule};
use fd_cli::cpu_runtime::{
    heavy_atom_indices, opt00_dof_exceeds_limit, shift_pose_to_kinematics, CpuGridEvaluator,
};
use fd_cli::finalization::validate_geometry;
use fd_core::{Pose, UnitQuaternion, Vec3};
use fd_optim::adaptive_search::{
    run_adaptive_search, AcceptanceMode, AdaptiveSearchConfig, RankedCandidate, RetentionMode,
};
use fd_optim::mc_search::{
    derive_stream_rng, optimize_pose_local, CandidatePose, LocalOptConfig, OptimizerVariant,
    PoseEnergy, PoseEvaluation, PoseSearchEvaluator, RngPhase, SearchBoxBounds,
};
use fd_optim::rmsd::{cluster_top_k, direct_rmsd, ClusteringConfig, GeometryCheckConfig};
use fd_scoring::empirical::{
    EmpiricalEvalScratch, EmpiricalPoseEvalScratch, EmpiricalScoringProfile, HydrogenGeometryMode,
    PreparedEmpiricalEvaluator, PreparedEmpiricalPoseEvaluator,
};
use fd_scoring::{
    EnergyBreakdown, EvaluationMode, GridEvalScratch, MolecularSystem, PreparedDirectEvaluator,
    PreparedGridEvaluator, ReceptorGrid, ScoringProfileId, SearchBox, VinaPairScorer,
};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Validate and build the production single-threaded [`CpuGridEvaluator`] so P5
/// shares the exact world-to-kinematics `pivot_ref` conversion and grid scratch
/// path used by `dock`/`screen`.
fn build_p5_grid_evaluator<'a>(
    system: &'a MolecularSystem,
    grid: &'a ReceptorGrid,
    heavy: &'a [usize],
) -> Result<CpuGridEvaluator<'a>> {
    PreparedGridEvaluator::new(system, grid)?;
    Ok(CpuGridEvaluator::new(system, grid, heavy, 1))
}

struct EmpPoseAdapter<'a> {
    eval: &'a PreparedEmpiricalPoseEvaluator<'a>,
    heavy: &'a [usize],
    scratch: RefCell<EmpiricalPoseEvalScratch>,
    calls: Cell<usize>,
}

impl<'a> PoseSearchEvaluator for EmpPoseAdapter<'a> {
    fn active_torsions(&self) -> usize {
        self.eval.system().kinematics.joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy
    }

    fn evaluate_pose(
        &self,
        pose: &Pose,
    ) -> std::result::Result<PoseEvaluation, fd_core::EvalError> {
        self.calls.set(self.calls.get() + 1);
        let shifted = shift_pose_to_kinematics(self.eval.system(), pose);
        let mut sc = self.scratch.borrow_mut();
        let out = self.eval.evaluate_pose_with_scratch(&shifted, &mut sc)?;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: out.direct_breakdown.intermolecular,
                intramolecular: out.direct_breakdown.intramolecular,
                box_penalty: out.direct_breakdown.box_penalty,
                constraint_penalty: out.direct_breakdown.constraint_penalty,
                search_objective: out.total_objective,
            },
            atom_coords: out.atom_coords,
            param_gradient: out.param_gradient,
        })
    }
}

/// Generate a deterministic bank of `num_chains` low-strain, torsionally diverse
/// starting torsion vectors using ONLY ligand intramolecular Vina energy +
/// empirical torsion strain (zero receptor or crystal coordinate access).
fn build_low_strain_torsion_bank(
    system: &MolecularSystem,
    lig_topo: &fd_scoring::empirical::StaticChemTopology,
    seed: u64,
    num_chains: usize,
    sample_count: usize,
) -> Result<Vec<Vec<f64>>> {
    let n_tors = system.kinematics.joints().len();
    if n_tors == 0 {
        return Ok(vec![Vec::new(); num_chains]);
    }
    let mut rng = derive_stream_rng(seed, 0x4D43_4F4E, 0, RngPhase::Initialization, 0, 0);
    let mut coords = vec![Vec3::ZERO; lig_topo.atoms.len()];
    let mut candidates: Vec<(f64, Vec<f64>)> = Vec::with_capacity(sample_count);

    for _ in 0..sample_count {
        let torsions: Vec<f64> = (0..n_tors)
            .map(|_| rng.uniform_range(-std::f64::consts::PI, std::f64::consts::PI))
            .collect();
        let pose = Pose {
            translation: Vec3::ZERO,
            orientation: UnitQuaternion::IDENTITY,
            torsions: torsions.clone(),
        };
        if system.kinematics.apply_pose(&pose, &mut coords).is_err() {
            continue;
        }
        let mut intra = 0.0;
        let mut ok = true;
        for &(a, b) in &system.intra_pairs {
            let (left, right) = (&system.ligand_sites[a], &system.ligand_sites[b]);
            match system.scorer.evaluate(
                &left.site_at(coords[left.atom_index]),
                &right.site_at(coords[right.atom_index]),
            ) {
                Ok(pair) if pair.energy.is_finite() => intra += pair.energy,
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let strain = fd_scoring::empirical::terms::eval_torsion_strain(lig_topo, &coords, None)
            .map(|(e, _)| e)
            .unwrap_or(f64::INFINITY);
        let score = intra + 0.25 * strain;
        if score.is_finite() {
            candidates.push((score, torsions));
        }
    }
    Ok(fd_optim::adaptive_search::select_diverse_torsion_bank(
        &candidates,
        num_chains,
        0.6,
    ))
}

/// Load crystal heavy-atom reference coordinates keyed by serial from
/// `crystal_ligand_heavy.json` if present (required when `ligand.fdmol` is not
/// at crystal coordinates, e.g. PB2), otherwise fall back to `ligand.fdmol`.
fn load_reference_heavy_coords(
    dir: &Path,
    ligand: &PreparedMolecule,
    heavy_idxs: &[usize],
) -> Result<Vec<Vec3>> {
    let crys_path = dir.join("crystal_ligand_heavy.json");
    if crys_path.exists() {
        let text = fs::read_to_string(&crys_path)?;
        let mut by_serial: BTreeMap<u32, Vec3> = BTreeMap::new();
        // Minimal zero-dependency parser for [{ "serial": N, ..., "coords": [x, y, z] }, ...]
        let mut cursor = 0usize;
        while let Some(s_off) = text[cursor..].find("\"serial\"") {
            let s_pos = cursor + s_off;
            let colon = text[s_pos..].find(':').ok_or("malformed serial")? + s_pos + 1;
            let end_s = text[colon..]
                .find(|c: char| !c.is_ascii_digit() && !c.is_whitespace())
                .ok_or("malformed serial end")?
                + colon;
            let serial: u32 = text[colon..end_s].trim().parse()?;
            let c_off = text[end_s..]
                .find("\"coords\"")
                .ok_or("missing coords in crystal_ligand_heavy.json")?
                + end_s;
            let lb = text[c_off..].find('[').ok_or("missing [")? + c_off + 1;
            let rb = text[lb..].find(']').ok_or("missing ]")? + lb;
            let vals: Vec<f64> = text[lb..rb]
                .split(',')
                .map(|v| v.trim().parse::<f64>())
                .collect::<std::result::Result<_, _>>()?;
            if vals.len() != 3 {
                return Err("expected 3 coords in crystal_ligand_heavy.json".into());
            }
            by_serial.insert(serial, Vec3::new(vals[0], vals[1], vals[2]));
            cursor = rb + 1;
        }
        let mut out = Vec::with_capacity(heavy_idxs.len());
        for &idx in heavy_idxs {
            let serial = ligand.atoms[idx].raw.serial;
            let pos = *by_serial
                .get(&serial)
                .ok_or_else(|| format!("serial {serial} missing in crystal_ligand_heavy.json"))?;
            out.push(pos);
        }
        Ok(out)
    } else {
        Ok(heavy_idxs
            .iter()
            .map(|&i| ligand.atoms[i].raw.position_angstrom)
            .collect())
    }
}

fn rmsd_heavy_coords(pose_coords: &[Vec3], ref_heavy: &[Vec3], heavy_idxs: &[usize]) -> f64 {
    let sum: f64 = heavy_idxs
        .iter()
        .zip(ref_heavy)
        .map(|(&i, &r)| (pose_coords[i] - r).norm_sq())
        .sum();
    (sum / heavy_idxs.len() as f64).sqrt()
}

fn search_allowance(cap: usize, modes: usize, refine: Option<usize>) -> Result<usize> {
    // Rerank: direct + empirical. Refine: baseline + optimizer + independent
    // endpoint verification. Unspent verification calls are not MC credit.
    refine
        .unwrap_or(0)
        .checked_add(2)
        .and_then(|calls| calls.checked_mul(modes))
        .and_then(|reserve| cap.checked_sub(reserve))
        .filter(|&search| search > 0)
        .ok_or_else(|| "insufficient budget for search and final scoring".into())
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let strict =
        matches!(args.len(), 11 | 13) && args.last().is_some_and(|s| s == "--cap-search-and-final");
    if strict {
        args.pop();
    }
    if args.len() < 10 || args.len() > 12 {
        return Err(
            "usage: p5_search_bench <target_dir> <cx> <cy> <cz> <sx> <sy> <sz> <arm> <seed> <max_evals> [--ligand <path>] [--cap-search-and-final]"
                .into(),
        );
    }
    let dir = Path::new(&args[0]);
    let bv: Vec<f64> = args[1..7]
        .iter()
        .map(|s| s.parse())
        .collect::<std::result::Result<_, _>>()?;
    let arm = args[7].as_str();
    let seed: u64 = args[8].parse()?;
    let max_evals: usize = args[9].parse()?;
    let ligand_path = if args.len() == 12 && args[10] == "--ligand" {
        Path::new(&args[11]).to_path_buf()
    } else if args.len() == 10 {
        dir.join("ligand.fdmol")
    } else {
        return Err("invalid optional arguments; expected --ligand <path>".into());
    };

    let t_total = Instant::now();
    let receptor = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
    let ligand = load_prepared_molecule(&ligand_path)?;
    let search_box = SearchBox::new(
        Vec3::new(bv[0], bv[1], bv[2]),
        Vec3::new(bv[3], bv[4], bv[5]),
    )?;
    let system = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        search_box,
        VinaPairScorer::for_profile(ScoringProfileId::Vina),
        ScoringProfileId::Vina,
    )?;
    let grid = ReceptorGrid::build_for_ligand_types(
        &system,
        &receptor.provenance.molecule_id,
        &receptor.provenance.typing_policy,
        0.375,
        ScoringProfileId::Vina,
        1,
    )?;
    let heavy_idxs = heavy_atom_indices(&ligand);
    let bounds = SearchBoxBounds::new(search_box.center, search_box.size)?;
    let eval = build_p5_grid_evaluator(&system, &grid, &heavy_idxs)?;

    let h_mode = HydrogenGeometryMode::Explicit;
    let rec_cache = build_receptor_chem_cache(&receptor, h_mode, 8.0)?;
    let lig_topo = build_static_chem_topology(&ligand, h_mode)?;
    let emp_eval = PreparedEmpiricalEvaluator::new(
        &rec_cache,
        &lig_topo,
        EmpiricalScoringProfile::core_v1(),
        h_mode,
    )?;
    let emp_scratch = RefCell::new(EmpiricalEvalScratch::new(&lig_topo));

    let num_output_modes = 9usize;
    let mut cfg = AdaptiveSearchConfig {
        seed,
        num_chains: 16,
        max_evaluations: max_evals,
        num_modes: num_output_modes,
        full_local_evals: 64,
        rmsd_cutoff: 2.0,
        pool_modes: None,
        initial_torsions: None,
        ..AdaptiveSearchConfig::default()
    };

    let mut multiconf_init_ms = 0.0_f64;
    let mut do_post_rerank = false;
    let mut do_post_refine_evals: Option<usize> = None;

    let use_emp_cb = match arm {
        "S00_vina_mc" => {
            cfg.acceptance_mode = AcceptanceMode::VinaOnly;
            false
        }
        "S01_vina_mc_emp_rank" => {
            cfg.acceptance_mode = AcceptanceMode::VinaOnly;
            do_post_rerank = true;
            false
        }
        "S01w_vina_mc_wide_emp_rank" => {
            cfg.acceptance_mode = AcceptanceMode::VinaOnly;
            cfg.pool_modes = Some(20);
            do_post_rerank = true;
            false
        }
        "S01r_vina_mc_wide_emp_refine" => {
            cfg.acceptance_mode = AcceptanceMode::VinaOnly;
            cfg.pool_modes = Some(20);
            do_post_refine_evals = Some(32);
            false
        }
        "L0" | "L50" | "L100" => {
            cfg.acceptance_mode = AcceptanceMode::LateMixed {
                after_evals: max_evals - max_evals.div_ceil(4),
                alpha: match arm {
                    "L0" => 0.0,
                    "L50" => 0.5,
                    _ => 1.0,
                },
            };
            cfg.pool_modes = Some(20);
            do_post_rerank = true;
            true
        }
        // The six historical P5 arms retain their original order. The new
        // controls change one role while paying for one score per proposal.
        "R0_score_control" | "R1_accept_only" | "R2_retain_only" => {
            cfg.acceptance_mode = AcceptanceMode::Mixed {
                alpha: if arm == "R1_accept_only" { 1.0 } else { 0.0 },
                temperature: cfg.mc_temperature,
            };
            if arm == "R2_retain_only" {
                cfg.retention_mode = RetentionMode::Empirical;
            }
            true
        }
        "S02_emp_accept" => {
            cfg.acceptance_mode = AcceptanceMode::EmpiricalOnly { temperature: 1.5 };
            true
        }
        "S02w_emp_accept_wide" => {
            cfg.acceptance_mode = AcceptanceMode::EmpiricalOnly { temperature: 1.5 };
            cfg.pool_modes = Some(20);
            do_post_rerank = true;
            true
        }
        "S03_mixed_accept" => {
            cfg.acceptance_mode = AcceptanceMode::Mixed {
                alpha: 0.5,
                temperature: 1.35,
            };
            true
        }
        "S03w_mixed_accept_wide" => {
            cfg.acceptance_mode = AcceptanceMode::Mixed {
                alpha: 0.5,
                temperature: 1.35,
            };
            cfg.pool_modes = Some(20);
            do_post_rerank = true;
            true
        }
        "S05_multiconf_torsion_init" => {
            cfg.acceptance_mode = AcceptanceMode::VinaOnly;
            cfg.pool_modes = Some(20);
            do_post_rerank = true;
            let t_mc = Instant::now();
            cfg.initial_torsions = Some(build_low_strain_torsion_bank(
                &system,
                &lig_topo,
                seed,
                cfg.num_chains,
                64,
            )?);
            multiconf_init_ms = t_mc.elapsed().as_secs_f64() * 1000.0;
            false
        }
        "S05r_multiconf_wide_emp_refine" => {
            cfg.acceptance_mode = AcceptanceMode::VinaOnly;
            cfg.pool_modes = Some(20);
            do_post_refine_evals = Some(32);
            let t_mc = Instant::now();
            cfg.initial_torsions = Some(build_low_strain_torsion_bank(
                &system,
                &lig_topo,
                seed,
                cfg.num_chains,
                64,
            )?);
            multiconf_init_ms = t_mc.elapsed().as_secs_f64() * 1000.0;
            false
        }
        "S04_clash_fast_full_emp" => {
            cfg.clash_filter_threshold = Some(50.0);
            cfg.audit_clash_sample_every = 10;
            // A fixed partition keeps audit results out of MC decisions.
            cfg.audit_reserve = max_evals / 32;
            cfg.fast_local_evals = Some(16);
            cfg.full_local_evals = 64;
            cfg.promotion_margin = 4.0;
            cfg.acceptance_mode = AcceptanceMode::VinaOnly;
            do_post_rerank = true;
            false
        }
        "S04b_fast_full_only" => {
            cfg.clash_filter_threshold = None;
            cfg.fast_local_evals = Some(16);
            cfg.full_local_evals = 64;
            cfg.promotion_margin = 4.0;
            cfg.acceptance_mode = AcceptanceMode::VinaOnly;
            false
        }
        _ => return Err(format!("unknown arm '{arm}'").into()),
    };

    if matches!(
        arm,
        "S02_emp_accept" | "S02w_emp_accept_wide" | "S03_mixed_accept" | "S03w_mixed_accept_wide"
    ) {
        cfg.retention_mode = RetentionMode::Empirical;
    }
    // In the six fixed-budget P5 arms a final rerank calls both the direct
    // evaluator and empirical scorer once per candidate. Reserve before MC;
    // the separate wide/refinement experiments retain their own budgets.
    let capped_post = strict || matches!(arm, "S01_vina_mc_emp_rank" | "S04_clash_fast_full_emp");
    if capped_post && (do_post_rerank || do_post_refine_evals.is_some()) {
        let pool = cfg.pool_modes.unwrap_or(0).max(cfg.num_modes);
        cfg.max_evaluations = search_allowance(max_evals, pool, do_post_refine_evals)?;
        if let AcceptanceMode::LateMixed { after_evals, .. } = &mut cfg.acceptance_mode {
            *after_evals = cfg.max_evaluations - cfg.max_evaluations.div_ceil(4);
        }
    }
    let emp_cb = |coords: &[Vec3], e: PoseEnergy| -> f64 {
        let base = EnergyBreakdown {
            intermolecular: e.intermolecular,
            intramolecular: e.intramolecular,
            box_penalty: e.box_penalty,
            constraint_penalty: e.constraint_penalty,
            search_objective: e.search_objective,
            evaluation_mode: EvaluationMode::Grid,
        };
        let mut sc = emp_scratch.borrow_mut();
        emp_eval
            .evaluate_energy(coords, Some(base), &mut sc)
            .map(|b| match cfg.acceptance_mode {
                _ if !b.valid => f64::INFINITY,
                AcceptanceMode::LateMixed { .. } => {
                    b.empirical_total + e.box_penalty + e.constraint_penalty
                }
                _ => b.empirical_total,
            })
            .unwrap_or(f64::INFINITY)
    };

    let t_search = Instant::now();
    let res = run_adaptive_search(&eval, &bounds, &cfg, use_emp_cb.then_some(emp_cb))?;
    let search_ms = t_search.elapsed().as_secs_f64() * 1000.0;

    let post_evals = if do_post_rerank {
        res.candidates.len()
    } else {
        0
    };
    let mut ranked: Vec<CandidatePose> = res.candidates;
    let mut refine_ms = 0.0_f64;
    let mut emp_refine_evals = 0usize;
    let mut emp_refine_accepted = 0usize;
    let mut baseline_evals = 0usize;
    let mut verification_evals = 0usize;

    if let Some(ref_evals) = do_post_refine_evals {
        if !ranked.is_empty() {
            let t_ref = Instant::now();
            let emp_pose_eval = PreparedEmpiricalPoseEvaluator::new(
                &system,
                &rec_cache,
                &lig_topo,
                EmpiricalScoringProfile::core_v1(),
                h_mode,
            )?;
            let adapter = EmpPoseAdapter {
                eval: &emp_pose_eval,
                heavy: &heavy_idxs,
                scratch: RefCell::new(EmpiricalPoseEvalScratch::new(&lig_topo)),
                calls: Cell::new(0),
            };
            let mut opt_cfg = LocalOptConfig {
                variant: if opt00_dof_exceeds_limit(
                    OptimizerVariant::Opt00Bfgs,
                    system.kinematics.joints().len(),
                ) {
                    OptimizerVariant::Opt01Lbfgs
                } else {
                    OptimizerVariant::Opt00Bfgs
                },
                max_evaluations: ref_evals,
                max_iterations: ref_evals,
                ..LocalOptConfig::default()
            };
            opt_cfg.max_evaluations = ref_evals;
            let bonds: Vec<(usize, usize)> =
                ligand.bonds.iter().map(|b| (b.atom_a, b.atom_b)).collect();
            let geom_cfg = GeometryCheckConfig::default();
            let mut eval_sc = EmpiricalPoseEvalScratch::new(&lig_topo);
            let tol = bounds.feasibility_tolerance_angstrom;

            let mut updated = Vec::with_capacity(ranked.len());
            for mut cand in ranked {
                let shifted_start = shift_pose_to_kinematics(&system, &cand.pose);
                baseline_evals += 1;
                let base =
                    emp_pose_eval.evaluate_pose_with_scratch(&shifted_start, &mut eval_sc)?;
                let base_heavy: Vec<Vec3> =
                    heavy_idxs.iter().map(|&i| base.atom_coords[i]).collect();
                let base_viol = bounds.max_violation(&base_heavy);
                let base_feas = base_viol <= tol;
                let base_geom_ok =
                    validate_geometry(&base.atom_coords, None, &bonds, None, &geom_cfg)
                        .map(|r| r.feasible())
                        .unwrap_or(false);

                let mut chosen_score = base.empirical_breakdown.empirical_total;
                let mut chosen_coords = base.atom_coords;
                let mut chosen_heavy = base_heavy;
                let mut chosen_pose = cand.pose.clone();

                if let Ok(outcome) = optimize_pose_local(&adapter, &cand.pose, &opt_cfg, ref_evals)
                {
                    if outcome.termination.is_eligible()
                        && outcome.energy.is_finite()
                        && outcome.pose.validate().is_ok()
                        && outcome.pose.torsions.len() == system.kinematics.joints().len()
                    {
                        let shifted_out = shift_pose_to_kinematics(&system, &outcome.pose);
                        verification_evals += 1;
                        if let Ok(checked) =
                            emp_pose_eval.evaluate_pose_with_scratch(&shifted_out, &mut eval_sc)
                        {
                            if checked.empirical_breakdown.valid
                                && checked.total_objective.is_finite()
                                && checked.total_objective <= base.total_objective
                            {
                                let hcoords: Vec<Vec3> =
                                    heavy_idxs.iter().map(|&i| checked.atom_coords[i]).collect();
                                let viol = bounds.max_violation(&hcoords);
                                let feas = viol.is_finite() && viol <= tol;
                                let box_ok = viol.is_finite()
                                    && ((base_feas && feas) || (!base_feas && viol <= base_viol));
                                let geom_ok = !base_geom_ok
                                    || validate_geometry(
                                        &checked.atom_coords,
                                        None,
                                        &bonds,
                                        None,
                                        &geom_cfg,
                                    )
                                    .is_ok_and(|r| r.feasible());
                                if box_ok && geom_ok {
                                    let _ = direct_rmsd(&chosen_heavy, &hcoords);
                                    chosen_score = checked.empirical_breakdown.empirical_total;
                                    chosen_coords = checked.atom_coords;
                                    chosen_heavy = hcoords;
                                    chosen_pose = outcome.pose;
                                    emp_refine_accepted += 1;
                                }
                            }
                        }
                    }
                }
                cand.pose = chosen_pose;
                cand.atom_coords = chosen_coords;
                cand.heavy_coords = chosen_heavy;
                updated.push(RankedCandidate {
                    candidate: cand,
                    score: chosen_score,
                });
            }
            emp_refine_evals = adapter.calls.get();
            ranked = cluster_top_k(
                &updated,
                &ClusteringConfig {
                    max_modes: num_output_modes,
                    rmsd_cutoff: cfg.rmsd_cutoff,
                    ..ClusteringConfig::default()
                },
            )?
            .into_iter()
            .map(|r| r.candidate)
            .collect();
            refine_ms = t_ref.elapsed().as_secs_f64() * 1000.0;
        }
    } else if do_post_rerank && !ranked.is_empty() {
        let t_ref = Instant::now();
        let direct_eval = PreparedDirectEvaluator::new(&system)?;
        let mut direct_sc = GridEvalScratch::new();
        let mut scored = Vec::with_capacity(ranked.len());
        let mut sc = emp_scratch.borrow_mut();
        for c in ranked {
            let d = direct_eval.evaluate_cartesian_with_scratch(&c.atom_coords, &mut direct_sc)?;
            let eb = emp_eval.evaluate_energy(&c.atom_coords, Some(d.breakdown), &mut sc)?;
            if !eb.valid || !eb.empirical_total.is_finite() {
                return Err("invalid final empirical score".into());
            }
            scored.push((c, eb.empirical_total));
        }
        scored.sort_by(|a, b| a.1.total_cmp(&b.1));
        scored.truncate(num_output_modes);
        ranked = scored.into_iter().map(|(candidate, _)| candidate).collect();
        refine_ms = t_ref.elapsed().as_secs_f64() * 1000.0;
    } else {
        ranked.truncate(num_output_modes);
    }

    // Late-acceptance arms publish unlabeled coordinates for a separate
    // chiral symmetry evaluation. Never substitute starting geometry as truth.
    let final_evals = 2 * post_evals + baseline_evals + emp_refine_evals + verification_evals;
    let total = res
        .telemetry
        .total_evaluations
        .checked_add(final_evals)
        .ok_or("P5 evaluation overflow")?;
    if capped_post && total > max_evals {
        return Err("P5 total work exceeded cap".into());
    }
    let t = &res.telemetry;
    if t.total_evaluations + t.unused_search_evaluations + t.unused_audit_evaluations
        != cfg.max_evaluations
    {
        return Err("P5 unbalanced search partitions".into());
    }
    let stop = format!(
        "\"search_termination\":\"{}\",\"truncated_solves\":{},\"failed_solves\":{},\"unused_search_evals\":{},\"unused_audit_evals\":{},",
        t.search_termination(), t.truncated_solves, t.failed_solves,
        t.unused_search_evaluations, t.unused_audit_evaluations
    );
    if matches!(cfg.acceptance_mode, AcceptanceMode::LateMixed { .. }) {
        let poses: Vec<Vec<_>> = ranked
            .iter()
            .map(|c| c.heavy_coords.iter().map(|v| [v.x, v.y, v.z]).collect())
            .collect();
        let t = res.telemetry;
        println!("{{\"arm\":\"{arm}\",\"seed\":{seed},{stop}\"search_evals\":{},\"acceptance_evals\":{},\"accepted\":{},\"proposals\":{},\"post_evals\":{},\"final_evals\":{final_evals},\"total_evals\":{total},\"search_and_final_capped\":{capped_post},\"search_ms\":{search_ms},\"refine_ms\":{refine_ms},\"poses\":{poses:?}}}", t.total_evaluations,t.empirical_evaluations,t.accepted,t.proposals_total,post_evals);
        return Ok(());
    }

    // Label pass ONLY after final ordering is sealed
    let ref_heavy = load_reference_heavy_coords(dir, &ligand, &heavy_idxs)?;
    let mut first_hit = 0usize;
    let mut top1_rmsd = None;
    let mut best_rmsd: Option<f64> = None;
    for (rk, c) in ranked.iter().enumerate() {
        let r = rmsd_heavy_coords(&c.atom_coords, &ref_heavy, &heavy_idxs);
        if !r.is_finite() {
            return Err("non-finite reference RMSD".into());
        }
        top1_rmsd.get_or_insert(r);
        best_rmsd = Some(best_rmsd.map_or(r, |best| best.min(r)));
        if first_hit == 0 && r <= 2.0 {
            first_hit = rk + 1;
        }
    }
    let [top1_rmsd, best_rmsd] = [top1_rmsd, best_rmsd]
        .map(|value| value.map_or_else(|| "null".to_string(), |r| format!("{r:.4}")));
    let reason = if ranked.is_empty() {
        "\"empty candidate archive\""
    } else {
        "null"
    };
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let t = res.telemetry;
    let refinement_fields = if do_post_refine_evals.is_some() || cfg.pool_modes.is_some() {
        format!("\"baseline_evals\":{baseline_evals},\"verification_evals\":{verification_evals},\"search_and_final_capped\":{capped_post},")
    } else {
        String::new()
    };
    let first = t
        .first_feasible_proposal
        .map_or_else(|| "null".to_string(), |v| v.to_string());
    let pivot_mean = t.initial_pivot_distance_sum / t.initial_pivots as f64;
    println!(
        "{{\"arm\":\"{arm}\",\"seed\":{seed},\"max_evals\":{max_evals},{stop}\"first_feasible_proposal\":{first},\"initial_pivot_mean_distance\":{pivot_mean},\"initial_pivot_max_distance\":{},\"max_local_box_violation\":{},\"infeasible\":{},\"fast_promotions\":{},\"audit_reserve\":{},\"audit_evals\":{},\"final_evals\":{final_evals},\"search_evals\":{}, \"first_hit\":{first_hit},\"top1_rmsd\":{top1_rmsd},\"best_rmsd\":{best_rmsd},\"reason\":{reason},\"post_evals\":{post_evals},\"modes\":{},\"total_evals\":{},\"screen_evals\":{},\"fast_evals\":{},\"full_evals\":{},\"emp_evals\":{},\"emp_refine_evals\":{emp_refine_evals},\"emp_refine_accepted\":{emp_refine_accepted},{refinement_fields}\"proposals\":{},\"clash_rejected\":{},\"clash_audit_checked\":{},\"clash_audit_better\":{},\"fast_min\":{},\"full_ref\":{},\"accepted\":{},\"admitted\":{},\"multiconf_init_ms\":{multiconf_init_ms:.2},\"search_ms\":{search_ms:.2},\"refine_ms\":{refine_ms:.2},\"total_ms\":{total_ms:.2}}}",
        t.initial_pivot_distance_max,
        t.maximum_local_box_violation,
        t.candidates_infeasible,
        t.fast_promotions,
        cfg.audit_reserve,
        t.clash_audit_evaluations,
        t.total_evaluations,
        ranked.len(),
        total,
        t.screen_evaluations,
        t.fast_evaluations,
        t.full_evaluations,
        t.empirical_evaluations,
        t.proposals_total,
        t.clash_rejected,
        t.clash_audit_checked,
        t.clash_audit_recovered_better_than_best,
        t.fast_minimized,
        t.full_refined,
        t.accepted,
        t.candidates_admitted,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn reserve_all_final_calls_before_mc() {
        assert_eq!(super::search_allowance(32768, 9, None).unwrap(), 32750);
        assert_eq!(super::search_allowance(4096, 20, Some(32)).unwrap(), 3416);
        assert!(super::search_allowance(680, 20, Some(32)).is_err());
        assert!(super::search_allowance(usize::MAX, usize::MAX, None).is_err());
        assert!(super::search_allowance(usize::MAX, 1, Some(usize::MAX)).is_err());
    }

    use super::*;
    use fd_cli::cpu_runtime::{shift_pose_from_kinematics, to_pose_evaluation, CpuDirectEvaluator};
    use std::path::PathBuf;

    const COMPLEXES: [&str; 4] = ["10gs", "1hsg", "1stp", "3ptb"];

    fn fixture_dir(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes")
            .join(name)
    }

    fn load_box_json(path: &Path) -> SearchBox {
        let text = fs::read_to_string(path).unwrap();
        let nums = |key: &str| -> [f64; 3] {
            let start = text.find(key).unwrap();
            let bracket = text[start..].find('[').unwrap() + start + 1;
            let end = text[bracket..].find(']').unwrap() + bracket;
            let vals: Vec<f64> = text[bracket..end]
                .split(',')
                .map(|s| s.trim().parse::<f64>().unwrap())
                .collect();
            [vals[0], vals[1], vals[2]]
        };
        let c = nums("\"center\"");
        let s = nums("\"size\"");
        SearchBox::new(Vec3::new(c[0], c[1], c[2]), Vec3::new(s[0], s[1], s[2])).unwrap()
    }

    struct ComplexFixture {
        receptor: PreparedMolecule,
        ligand: PreparedMolecule,
        search_box: SearchBox,
        bounds: SearchBoxBounds,
        system: MolecularSystem,
        grid: ReceptorGrid,
        heavy: Vec<usize>,
    }

    fn load_complex(name: &str) -> ComplexFixture {
        let dir = fixture_dir(name);
        let receptor = load_prepared_molecule(&dir.join("receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&dir.join("ligand.fdmol")).unwrap();
        let search_box = load_box_json(&dir.join("box.json"));
        let system = build_molecular_system_with_profile(
            &receptor,
            &ligand,
            search_box,
            VinaPairScorer::for_profile(ScoringProfileId::Vina),
            ScoringProfileId::Vina,
        )
        .unwrap();
        let grid = ReceptorGrid::build_for_ligand_types(
            &system,
            &receptor.provenance.molecule_id,
            &receptor.provenance.typing_policy,
            0.375,
            ScoringProfileId::Vina,
            1,
        )
        .unwrap();
        let heavy = heavy_atom_indices(&ligand);
        let bounds = SearchBoxBounds::new(search_box.center, search_box.size).unwrap();
        ComplexFixture {
            receptor,
            ligand,
            search_box,
            bounds,
            system,
            grid,
            heavy,
        }
    }

    fn test_poses(fx: &ComplexFixture) -> Vec<(&'static str, Pose)> {
        let pivot = fx.system.kinematics.pivot_ref();
        let n_tors = fx.system.kinematics.joints().len();
        let zeros = vec![0.0; n_tors];
        let mixed_torsions: Vec<f64> = (0..n_tors)
            .map(|i| {
                let raw = match i % 4 {
                    0 => 0.45,
                    1 => -1.15,
                    2 => std::f64::consts::PI - 0.12,
                    _ => -std::f64::consts::PI + 0.18,
                };
                fd_core::wrap_angle_pi(raw).unwrap()
            })
            .collect();
        let boundary_torsions: Vec<f64> = (0..n_tors)
            .map(|i| fd_core::wrap_angle_pi(0.25 * (i as f64 + 1.0)).unwrap())
            .collect();
        vec![
            (
                "crystal_identity",
                Pose {
                    translation: pivot,
                    orientation: UnitQuaternion::IDENTITY,
                    torsions: zeros.clone(),
                },
            ),
            ("world_origin_identity", Pose::identity(n_tors)),
            (
                "nonzero_translation",
                Pose {
                    translation: fx.search_box.center + Vec3::new(1.25, -0.85, 0.60),
                    orientation: UnitQuaternion::IDENTITY,
                    torsions: zeros.clone(),
                },
            ),
            (
                "nonzero_rotation",
                Pose {
                    translation: pivot,
                    orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.60, -0.45, 0.35))
                        .unwrap(),
                    torsions: zeros,
                },
            ),
            (
                "nonzero_translation_rotation_torsion",
                Pose {
                    translation: fx.search_box.center + Vec3::new(-0.70, 0.90, -0.50),
                    orientation: UnitQuaternion::from_rotation_vector(Vec3::new(
                        -0.40, 0.75, -0.55,
                    ))
                    .unwrap(),
                    torsions: mixed_torsions,
                },
            ),
            (
                "box_face_boundary",
                Pose {
                    translation: fx.search_box.max_corner(),
                    orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.25, 0.30, -0.20))
                        .unwrap(),
                    torsions: boundary_torsions.clone(),
                },
            ),
            (
                "outside_box_boundary",
                Pose {
                    translation: fx.search_box.max_corner() + Vec3::new(1.50, -0.50, 0.75),
                    orientation: UnitQuaternion::from_rotation_vector(Vec3::new(-0.35, 0.20, 0.50))
                        .unwrap(),
                    torsions: boundary_torsions,
                },
            ),
        ]
    }

    fn max_coord_diff(a: &[Vec3], b: &[Vec3]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (*x - *y).norm())
            .fold(0.0_f64, f64::max)
    }

    fn rmsd_all(a: &[Vec3], b: &[Vec3]) -> f64 {
        assert_eq!(a.len(), b.len());
        let sum: f64 = a.iter().zip(b).map(|(x, y)| (*x - *y).norm_sq()).sum();
        (sum / a.len() as f64).sqrt()
    }

    fn max_grad_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    fn assert_pose_eval_bit_exact(label: &str, actual: &PoseEvaluation, expected: &PoseEvaluation) {
        assert_eq!(
            actual.energy.intermolecular.to_bits(),
            expected.energy.intermolecular.to_bits(),
            "{label}: intermolecular mismatch ({} vs {})",
            actual.energy.intermolecular,
            expected.energy.intermolecular
        );
        assert_eq!(
            actual.energy.intramolecular.to_bits(),
            expected.energy.intramolecular.to_bits(),
            "{label}: intramolecular mismatch ({} vs {})",
            actual.energy.intramolecular,
            expected.energy.intramolecular
        );
        assert_eq!(
            actual.energy.box_penalty.to_bits(),
            expected.energy.box_penalty.to_bits(),
            "{label}: box_penalty mismatch ({} vs {})",
            actual.energy.box_penalty,
            expected.energy.box_penalty
        );
        assert_eq!(
            actual.energy.constraint_penalty.to_bits(),
            expected.energy.constraint_penalty.to_bits(),
            "{label}: constraint_penalty mismatch"
        );
        assert_eq!(
            actual.energy.search_objective.to_bits(),
            expected.energy.search_objective.to_bits(),
            "{label}: search_objective mismatch ({} vs {})",
            actual.energy.search_objective,
            expected.energy.search_objective
        );
        assert_eq!(actual.atom_coords.len(), expected.atom_coords.len());
        for (i, (a, e)) in actual
            .atom_coords
            .iter()
            .zip(&expected.atom_coords)
            .enumerate()
        {
            assert_eq!(
                (a.x.to_bits(), a.y.to_bits(), a.z.to_bits()),
                (e.x.to_bits(), e.y.to_bits(), e.z.to_bits()),
                "{label}: atom {i} coord mismatch ({a:?} vs {e:?})"
            );
        }
        assert_eq!(actual.param_gradient.len(), expected.param_gradient.len());
        for (i, (a, e)) in actual
            .param_gradient
            .iter()
            .zip(&expected.param_gradient)
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{label}: grad dof {i} mismatch ({a} vs {e})"
            );
        }
    }

    #[test]
    fn p5_grid_eval_matches_production_cpu_grid_evaluator_on_real_complexes() {
        for name in COMPLEXES {
            let fx = load_complex(name);
            let p5_eval = build_p5_grid_evaluator(&fx.system, &fx.grid, &fx.heavy).unwrap();
            let prod_eval = CpuGridEvaluator::new(&fx.system, &fx.grid, &fx.heavy, 1);
            assert!(p5_eval.prepared.is_some() && prod_eval.prepared.is_some());

            for (case, pose) in test_poses(&fx) {
                let tag = format!("{name}/{case}");
                let p5_res = p5_eval.evaluate_pose(&pose).unwrap();
                let prod_res = prod_eval.evaluate_pose(&pose).unwrap();
                let shifted = shift_pose_to_kinematics(&fx.system, &pose);
                let checked_res =
                    to_pose_evaluation(fx.system.evaluate_grid(&fx.grid, &shifted).unwrap());
                assert_pose_eval_bit_exact(&tag, &p5_res, &prod_res);
                assert_pose_eval_bit_exact(&format!("{tag}/checked"), &p5_res, &checked_res);

                let restored = shift_pose_from_kinematics(&fx.system, &shifted);
                assert!(
                    (restored.translation - pose.translation).norm() < 1e-13,
                    "{tag}: world-kinematics round-trip drift"
                );

                let p5_heavy: Vec<Vec3> = fx.heavy.iter().map(|&i| p5_res.atom_coords[i]).collect();
                let prod_heavy: Vec<Vec3> =
                    fx.heavy.iter().map(|&i| prod_res.atom_coords[i]).collect();
                assert_eq!(
                    fx.bounds.max_violation(&p5_heavy).to_bits(),
                    fx.bounds.max_violation(&prod_heavy).to_bits(),
                    "{tag}: box violation mismatch"
                );

                if case == "crystal_identity" {
                    let ref_err = max_coord_diff(
                        &p5_res.atom_coords,
                        fx.system.kinematics.reference_coords(),
                    );
                    assert!(
                        ref_err == 0.0,
                        "{tag}: crystal identity failed to restore reference coords: max_err={ref_err}"
                    );
                    assert_eq!(
                        p5_res.energy.box_penalty, 0.0,
                        "{tag}: nonzero crystal box penalty"
                    );
                    assert_eq!(fx.bounds.max_violation(&p5_heavy), 0.0);
                }
                if case == "outside_box_boundary" {
                    assert!(
                        p5_res.energy.box_penalty > 0.0,
                        "{tag}: expected positive box penalty outside box"
                    );
                    assert!(fx.bounds.max_violation(&p5_heavy) > 0.0);
                }
            }
        }
    }

    #[test]
    fn p5_empirical_adapter_and_refine_match_production_on_real_complexes() {
        let h_mode = HydrogenGeometryMode::Explicit;
        for name in COMPLEXES {
            let fx = load_complex(name);
            let rec_cache = build_receptor_chem_cache(&fx.receptor, h_mode, 8.0).unwrap();
            let lig_topo = build_static_chem_topology(&fx.ligand, h_mode).unwrap();
            let emp_pose_eval = PreparedEmpiricalPoseEvaluator::new(
                &fx.system,
                &rec_cache,
                &lig_topo,
                EmpiricalScoringProfile::core_v1(),
                h_mode,
            )
            .unwrap();
            let adapter = EmpPoseAdapter {
                eval: &emp_pose_eval,
                heavy: &fx.heavy,
                scratch: RefCell::new(EmpiricalPoseEvalScratch::new(&lig_topo)),
                calls: Cell::new(0),
            };
            let mut prod_sc = EmpiricalPoseEvalScratch::new(&lig_topo);

            for (case, pose) in test_poses(&fx) {
                let tag = format!("{name}/emp/{case}");
                let actual = adapter.evaluate_pose(&pose).unwrap();
                let shifted = shift_pose_to_kinematics(&fx.system, &pose);
                let prod = emp_pose_eval
                    .evaluate_pose_with_scratch(&shifted, &mut prod_sc)
                    .unwrap();
                let expected = PoseEvaluation {
                    energy: PoseEnergy {
                        intermolecular: prod.direct_breakdown.intermolecular,
                        intramolecular: prod.direct_breakdown.intramolecular,
                        box_penalty: prod.direct_breakdown.box_penalty,
                        constraint_penalty: prod.direct_breakdown.constraint_penalty,
                        search_objective: prod.total_objective,
                    },
                    atom_coords: prod.atom_coords,
                    param_gradient: prod.param_gradient,
                };
                assert_pose_eval_bit_exact(&tag, &actual, &expected);

                // Verify direct-mode Cartesian rerank matches production CpuDirectEvaluator.
                let direct_prod = CpuDirectEvaluator::new(&fx.system, &fx.heavy)
                    .evaluate_pose(&pose)
                    .unwrap();
                let mut direct_sc = GridEvalScratch::new();
                let direct_cart = PreparedDirectEvaluator::new(&fx.system)
                    .unwrap()
                    .evaluate_cartesian_with_scratch(&actual.atom_coords, &mut direct_sc)
                    .unwrap();
                assert_eq!(
                    direct_cart.breakdown.intermolecular.to_bits(),
                    direct_prod.energy.intermolecular.to_bits(),
                    "{tag}: direct Cartesian inter mismatch"
                );
                assert_eq!(
                    direct_cart.breakdown.intramolecular.to_bits(),
                    direct_prod.energy.intramolecular.to_bits(),
                    "{tag}: direct Cartesian intra mismatch"
                );
                assert_eq!(
                    direct_cart.breakdown.box_penalty.to_bits(),
                    direct_prod.energy.box_penalty.to_bits(),
                    "{tag}: direct Cartesian box_penalty mismatch"
                );
            }

            // World-frame finite-difference gradient verification through EmpPoseAdapter
            // (detects any missing or double pivot_ref conversion in lever arms or coords).
            let fd_pose = Pose {
                translation: fx.system.kinematics.pivot_ref() + Vec3::new(0.25, -0.20, 0.15),
                orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.15, -0.10, 0.08))
                    .unwrap(),
                torsions: (0..fx.system.kinematics.joints().len())
                    .map(|i| 0.05 * ((i % 3) as f64 - 1.0))
                    .collect(),
            };
            let base_eval = adapter.evaluate_pose(&fd_pose).unwrap();
            let h = 1e-6;
            for d in 0..fd_pose.dof() {
                let mut dp = vec![0.0; fd_pose.dof()];
                dp[d] = h;
                let mut dm = vec![0.0; fd_pose.dof()];
                dm[d] = -h;
                let ep = adapter
                    .evaluate_pose(&fd_pose.retract(&dp).unwrap())
                    .unwrap()
                    .energy
                    .search_objective;
                let em = adapter
                    .evaluate_pose(&fd_pose.retract(&dm).unwrap())
                    .unwrap()
                    .energy
                    .search_objective;
                let fd = (ep - em) / (2.0 * h);
                let an = base_eval.param_gradient[d];
                let abs = (an - fd).abs();
                let rel = abs / an.abs().max(fd.abs()).max(1.0);
                assert!(
                    abs <= 1e-5 || rel <= 1e-5,
                    "{name}/emp_fd dof {d}: analytic={an:.12e} fd={fd:.12e} abs={abs:.3e} rel={rel:.3e}"
                );
            }

            // Local optimization round-trip from a nontrivial perturbed pose:
            // outcome.pose (world frame) re-evaluated via shift_pose_to_kinematics
            // must match outcome.atom_coords and outcome.energy.
            let opt_cfg = LocalOptConfig {
                variant: if opt00_dof_exceeds_limit(
                    OptimizerVariant::Opt00Bfgs,
                    fx.system.kinematics.joints().len(),
                ) {
                    OptimizerVariant::Opt01Lbfgs
                } else {
                    OptimizerVariant::Opt00Bfgs
                },
                max_evaluations: 8,
                max_iterations: 8,
                ..LocalOptConfig::default()
            };
            let outcome = optimize_pose_local(&adapter, &fd_pose, &opt_cfg, 8).unwrap();
            let shifted_out = shift_pose_to_kinematics(&fx.system, &outcome.pose);
            let checked = emp_pose_eval
                .evaluate_pose_with_scratch(&shifted_out, &mut prod_sc)
                .unwrap();
            let coord_err = max_coord_diff(&outcome.atom_coords, &checked.atom_coords);
            let obj_err = (outcome.energy.search_objective - checked.total_objective).abs();
            assert!(
                coord_err < 1e-12 && obj_err < 1e-10,
                "{name}: refine round-trip drift coord_err={coord_err:.3e} obj_err={obj_err:.3e}"
            );
        }
    }

    #[test]
    fn quantify_10gs_pivot_ref_conversion_drift_before_and_after() {
        let fx = load_complex("10gs");
        let pivot = fx.system.kinematics.pivot_ref();
        let prod_eval = CpuGridEvaluator::new(&fx.system, &fx.grid, &fx.heavy, 1);
        let p5_eval = build_p5_grid_evaluator(&fx.system, &fx.grid, &fx.heavy).unwrap();
        let raw_grid = PreparedGridEvaluator::new(&fx.system, &fx.grid).unwrap();
        let mut sc = GridEvalScratch::new();

        eprintln!(
            "10gs pivot_ref=({:.6}, {:.6}, {:.6}) norm={:.6} A",
            pivot.x,
            pivot.y,
            pivot.z,
            pivot.norm()
        );
        for (case, pose) in test_poses(&fx) {
            let prod = prod_eval.evaluate_pose(&pose).unwrap();
            let current = p5_eval.evaluate_pose(&pose).unwrap();

            // Pre-fix missing conversion (05a5e377/51457143 bug): pass world pose directly.
            let missing_view = raw_grid.evaluate_pose_with_scratch(&pose, &mut sc).unwrap();
            let missing_coords = missing_view.atom_coords.to_vec();
            let missing_grad = missing_view.param_gradient.to_vec();
            let missing_bd = missing_view.breakdown;

            // Double conversion bug: subtract pivot_ref twice.
            let double_pose =
                shift_pose_to_kinematics(&fx.system, &shift_pose_to_kinematics(&fx.system, &pose));
            let double_view = raw_grid
                .evaluate_pose_with_scratch(&double_pose, &mut sc)
                .unwrap();
            let double_coords = double_view.atom_coords.to_vec();
            let double_grad = double_view.param_gradient.to_vec();
            let double_bd = double_view.breakdown;

            eprintln!(
                "10gs/{case}: \
                 missing[rmsd={:.6}A max_coord={:.6}A d_box={:.3} d_obj={:.3} max_dgrad={:.3}] \
                 double[rmsd={:.6}A max_coord={:.6}A d_box={:.3} d_obj={:.3} max_dgrad={:.3}] \
                 current[rmsd={:.3e}A d_box={:.3e} d_obj={:.3e} max_dgrad={:.3e}]",
                rmsd_all(&missing_coords, &prod.atom_coords),
                max_coord_diff(&missing_coords, &prod.atom_coords),
                missing_bd.box_penalty - prod.energy.box_penalty,
                missing_bd.search_objective - prod.energy.search_objective,
                max_grad_diff(&missing_grad, &prod.param_gradient),
                rmsd_all(&double_coords, &prod.atom_coords),
                max_coord_diff(&double_coords, &prod.atom_coords),
                double_bd.box_penalty - prod.energy.box_penalty,
                double_bd.search_objective - prod.energy.search_objective,
                max_grad_diff(&double_grad, &prod.param_gradient),
                rmsd_all(&current.atom_coords, &prod.atom_coords),
                (current.energy.box_penalty - prod.energy.box_penalty).abs(),
                (current.energy.search_objective - prod.energy.search_objective).abs(),
                max_grad_diff(&current.param_gradient, &prod.param_gradient),
            );

            assert!((rmsd_all(&missing_coords, &prod.atom_coords) - pivot.norm()).abs() < 1e-9);
            assert!((rmsd_all(&double_coords, &prod.atom_coords) - pivot.norm()).abs() < 1e-9);
            assert_eq!(rmsd_all(&current.atom_coords, &prod.atom_coords), 0.0);
            assert_eq!(
                max_grad_diff(&current.param_gradient, &prod.param_gradient),
                0.0
            );
        }
    }
}
