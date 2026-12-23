//! Benchmark-only P5 controlled search ablation driver.
//!
//! Runs one prepared complex with one declared arm under a strict hard
//! evaluation cap (`--max-evals`), reusing `ReceptorGrid`, `PreparedGridEvaluator`,
//! `PreparedDirectEvaluator`, `PreparedEmpiricalEvaluator` (`core_v1`), and
//! `fd_optim::adaptive_search::run_adaptive_search`.
//!
//! Arms:
//!   - S00_vina_mc:             baseline MC, Vina accept, Vina rank
//!   - S01_vina_mc_emp_rank:    baseline MC, Vina accept, empirical-core-v1 final rank
//!   - S02_emp_accept:          MC, empirical-core-v1 accept & rank (T=1.5)
//!   - S03_mixed_accept:        MC, 50/50 Vina + empirical-core-v1 accept & rank (T=1.35)
//!   - S04_clash_fast_full_emp: clash filter + fast(16)->selective full(64) + empirical-core-v1 rank

use fd_chem::descriptors::{build_receptor_chem_cache, build_static_chem_topology};
use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule};
use fd_core::{MolecularKinematics, Pose, Vec3};
use fd_optim::adaptive_search::{run_adaptive_search, AcceptanceMode, AdaptiveSearchConfig};
use fd_optim::mc_search::{PoseEnergy, PoseEvaluation, PoseSearchEvaluator, SearchBoxBounds};
use fd_scoring::empirical::{
    EmpiricalEvalScratch, EmpiricalScoringProfile, HydrogenGeometryMode, PreparedEmpiricalEvaluator,
};
use fd_scoring::{
    EnergyBreakdown, EvaluationMode, GridEvalScratch, PreparedDirectEvaluator,
    PreparedGridEvaluator, ReceptorGrid, ScoringProfileId, SearchBox, VinaPairScorer,
};
use std::cell::RefCell;
use std::path::Path;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct GridEval<'a> {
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
        let mut sc = self.scratch.borrow_mut();
        let res = self.eval.evaluate_pose_with_scratch(pose, &mut sc)?;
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

fn rmsd_heavy(a: &[Vec3], b: &[Vec3], heavy_idxs: &[usize]) -> f64 {
    let sum: f64 = heavy_idxs.iter().map(|&i| (a[i] - b[i]).norm_sq()).sum();
    (sum / heavy_idxs.len() as f64).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 10 {
        return Err(
            "usage: p5_search_bench <target_dir> <cx> <cy> <cz> <sx> <sy> <sz> <arm> <seed> <max_evals>"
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

    let t_total = Instant::now();
    let receptor = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
    let ligand = load_prepared_molecule(&dir.join("ligand.fdmol"))?;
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

    let mut cfg = AdaptiveSearchConfig {
        seed,
        num_chains: 16,
        max_evaluations: max_evals,
        num_modes: 9,
        full_local_evals: 64,
        rmsd_cutoff: 2.0,
        ..AdaptiveSearchConfig::default()
    };
    let use_emp_cb = match arm {
        "S00_vina_mc" | "S01_vina_mc_emp_rank" => {
            cfg.acceptance_mode = AcceptanceMode::VinaOnly;
            false
        }
        "S02_emp_accept" => {
            cfg.acceptance_mode = AcceptanceMode::EmpiricalOnly { temperature: 1.5 };
            true
        }
        "S03_mixed_accept" => {
            cfg.acceptance_mode = AcceptanceMode::Mixed {
                alpha: 0.5,
                temperature: 1.35,
            };
            true
        }
        "S04_clash_fast_full_emp" => {
            cfg.clash_filter_threshold = Some(50.0);
            cfg.audit_clash_sample_every = 10;
            cfg.fast_local_evals = Some(16);
            cfg.full_local_evals = 64;
            cfg.promotion_margin = 4.0;
            cfg.acceptance_mode = AcceptanceMode::VinaOnly;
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
            .map(|b| b.empirical_total)
            .unwrap_or(f64::INFINITY)
    };

    let t_search = Instant::now();
    let res = run_adaptive_search(&eval, &bounds, &cfg, use_emp_cb.then_some(emp_cb))?;
    let search_ms = t_search.elapsed().as_secs_f64() * 1000.0;

    // For S01 and S04, rerank retained clustered candidates with direct empirical-core-v1
    let mut ranked = res.candidates;
    if matches!(arm, "S01_vina_mc_emp_rank" | "S04_clash_fast_full_emp") && !ranked.is_empty() {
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
        ranked = scored.into_iter().map(|(i, _)| ranked[i].clone()).collect();
    }

    // Label pass ONLY after final ordering is sealed
    let ref_coords: Vec<Vec3> = ligand
        .atoms
        .iter()
        .map(|a| a.raw.position_angstrom)
        .collect();
    let mut first_hit = 0usize;
    let mut top1_rmsd = f64::NAN;
    for (rk, c) in ranked.iter().enumerate() {
        let r = rmsd_heavy(&c.atom_coords, &ref_coords, &heavy_idxs);
        if rk == 0 {
            top1_rmsd = r;
        }
        if first_hit == 0 && r <= 2.0 {
            first_hit = rk + 1;
        }
    }
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let t = res.telemetry;
    println!(
        "{{\"arm\":\"{arm}\",\"seed\":{seed},\"max_evals\":{max_evals},\"first_hit\":{first_hit},\"top1_rmsd\":{top1_rmsd:.4},\"modes\":{},\"total_evals\":{},\"screen_evals\":{},\"fast_evals\":{},\"full_evals\":{},\"emp_evals\":{},\"proposals\":{},\"clash_rejected\":{},\"clash_audit_checked\":{},\"clash_audit_better\":{},\"fast_min\":{},\"full_ref\":{},\"accepted\":{},\"admitted\":{},\"search_ms\":{search_ms:.2},\"total_ms\":{total_ms:.2}}}",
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
