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
use fd_cli::cpu_runtime::shift_pose_to_kinematics;
use fd_cli::finalization::validate_geometry;
use fd_core::{MolecularKinematics, Pose, UnitQuaternion, Vec3};
use fd_optim::adaptive_search::{run_adaptive_search, AcceptanceMode, AdaptiveSearchConfig};
use fd_optim::mc_search::{
    derive_stream_rng, optimize_pose_local, CandidatePose, LocalOptConfig, OptimizerVariant,
    PoseEnergy, PoseEvaluation, PoseSearchEvaluator, RngPhase, SearchBoxBounds,
};
use fd_optim::rmsd::{cluster_top_k, direct_rmsd, ClusteringConfig, GeometryCheckConfig};
use fd_optim::MAX_BFGS_DIMENSION;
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

struct GridEval<'a> {
    system: &'a MolecularSystem,
    eval: PreparedGridEvaluator<'a>,
    scratch: RefCell<GridEvalScratch>,
    heavy: Vec<usize>,
    n_tors: usize,
}

impl<'a> PoseSearchEvaluator for GridEval<'a> {
    fn active_torsions(&self) -> usize {
        self.n_tors
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        &self.heavy
    }

    fn evaluate_pose(
        &self,
        pose: &Pose,
    ) -> std::result::Result<PoseEvaluation, fd_core::EvalError> {
        let shifted = shift_pose_to_kinematics(self.system, pose);
        let mut sc = self.scratch.borrow_mut();
        let res = self.eval.evaluate_pose_with_scratch(&shifted, &mut sc)?;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: res.breakdown.intermolecular,
                intramolecular: res.breakdown.intramolecular,
                box_penalty: res.breakdown.box_penalty,
                constraint_penalty: res.breakdown.constraint_penalty,
                search_objective: res.breakdown.search_objective,
            },
            atom_coords: res.atom_coords.to_vec(),
            param_gradient: res.param_gradient.to_vec(),
        })
    }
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

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 10 || args.len() > 12 {
        return Err(
            "usage: p5_search_bench <target_dir> <cx> <cy> <cz> <sx> <sy> <sz> <arm> <seed> <max_evals> [--ligand <path>]"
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
    let heavy_idxs: Vec<usize> = ligand
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element != fd_chem::Element::H)
        .map(|(i, _)| i)
        .collect();
    let bounds = SearchBoxBounds::new(search_box.center, search_box.size)?;
    let eval = GridEval {
        system: &system,
        eval: PreparedGridEvaluator::new(&system, &grid)?,
        scratch: RefCell::new(GridEvalScratch::new()),
        heavy: heavy_idxs.clone(),
        n_tors: ligand.active_torsion_count,
    };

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
                AcceptanceMode::LateMixed { .. } if !b.valid => f64::INFINITY,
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

    let post_evals = res.candidates.len();
    let mut ranked: Vec<CandidatePose> = res.candidates;
    let mut refine_ms = 0.0_f64;
    let mut emp_refine_evals = 0usize;
    let mut emp_refine_accepted = 0usize;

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
                variant: if system.kinematics.joints().len() + 6 > MAX_BFGS_DIMENSION {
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

            let mut updated: Vec<CandidatePose> = Vec::with_capacity(ranked.len());
            for mut cand in ranked {
                let shifted_start = shift_pose_to_kinematics(&system, &cand.pose);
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
                cand.energy.search_objective = chosen_score;
                updated.push(cand);
            }
            emp_refine_evals = adapter.calls.get();
            ranked = cluster_top_k(
                &updated,
                &ClusteringConfig {
                    max_modes: num_output_modes,
                    rmsd_cutoff: cfg.rmsd_cutoff,
                    ..ClusteringConfig::default()
                },
            )?;
            refine_ms = t_ref.elapsed().as_secs_f64() * 1000.0;
        }
    } else if do_post_rerank && !ranked.is_empty() {
        let t_ref = Instant::now();
        let mut base_sys = system.clone();
        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(ranked.len());
        let mut sc = emp_scratch.borrow_mut();
        for (idx, c) in ranked.iter().enumerate() {
            base_sys.kinematics =
                MolecularKinematics::new(c.atom_coords.clone(), Vec3::ZERO, vec![])?;
            let d = PreparedDirectEvaluator::new(&base_sys)?.evaluate_pose(&Pose::identity(0))?;
            let eb = emp_eval.evaluate_energy(&c.atom_coords, Some(d.breakdown), &mut sc)?;
            scored.push((idx, eb.empirical_total));
        }
        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(num_output_modes);
        ranked = scored.into_iter().map(|(i, _)| ranked[i].clone()).collect();
        refine_ms = t_ref.elapsed().as_secs_f64() * 1000.0;
    } else {
        ranked.truncate(num_output_modes);
    }

    // Late-acceptance arms publish unlabeled coordinates for a separate
    // chiral symmetry evaluation. Never substitute starting geometry as truth.
    if matches!(cfg.acceptance_mode, AcceptanceMode::LateMixed { .. }) {
        let poses: Vec<Vec<_>> = ranked
            .iter()
            .map(|c| c.heavy_coords.iter().map(|v| [v.x, v.y, v.z]).collect())
            .collect();
        let t = res.telemetry;
        println!("{{\"arm\":\"{arm}\",\"seed\":{seed},\"search_evals\":{},\"acceptance_evals\":{},\"accepted\":{},\"proposals\":{},\"post_evals\":{},\"search_ms\":{search_ms},\"refine_ms\":{refine_ms},\"poses\":{poses:?}}}", t.total_evaluations,t.empirical_evaluations,t.accepted,t.proposals_total,post_evals);
        return Ok(());
    }

    // Label pass ONLY after final ordering is sealed
    let ref_heavy = load_reference_heavy_coords(dir, &ligand, &heavy_idxs)?;
    let mut first_hit = 0usize;
    let mut top1_rmsd = f64::NAN;
    let mut best_rmsd = f64::INFINITY;
    for (rk, c) in ranked.iter().enumerate() {
        let r = rmsd_heavy_coords(&c.atom_coords, &ref_heavy, &heavy_idxs);
        if rk == 0 {
            top1_rmsd = r;
        }
        if r < best_rmsd {
            best_rmsd = r;
        }
        if first_hit == 0 && r <= 2.0 {
            first_hit = rk + 1;
        }
    }
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let t = res.telemetry;
    println!(
        "{{\"arm\":\"{arm}\",\"seed\":{seed},\"max_evals\":{max_evals},\"first_hit\":{first_hit},\"top1_rmsd\":{top1_rmsd:.4},\"best_rmsd\":{best_rmsd:.4},\"modes\":{},\"total_evals\":{},\"screen_evals\":{},\"fast_evals\":{},\"full_evals\":{},\"emp_evals\":{},\"emp_refine_evals\":{emp_refine_evals},\"emp_refine_accepted\":{emp_refine_accepted},\"proposals\":{},\"clash_rejected\":{},\"clash_audit_checked\":{},\"clash_audit_better\":{},\"fast_min\":{},\"full_ref\":{},\"accepted\":{},\"admitted\":{},\"multiconf_init_ms\":{multiconf_init_ms:.2},\"search_ms\":{search_ms:.2},\"refine_ms\":{refine_ms:.2},\"total_ms\":{total_ms:.2}}}",
        ranked.len(),
        t.total_evaluations,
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
