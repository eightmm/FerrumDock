//! A04 CPU benchmark: per-pose rebuild vs shared receptor cells and scratch
//! across 1, 9, 20, 50, 100, 1000 poses. Not an allocation benchmark.

use fd_chem::descriptors::{build_receptor_chem_cache, build_static_chem_topology};
use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule};
use fd_core::{MolecularKinematics, Pose, Vec3};
use fd_scoring::empirical::{
    EmpiricalEvalScratch, EmpiricalScoringProfile, HydrogenGeometryMode, PreparedEmpiricalEvaluator,
};
use fd_scoring::{
    GridEvalScratch, PreparedDirectEvaluator, ScoringProfileId, SearchBox, VinaPairScorer,
};
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fdir = Path::new("fixtures/pdb_complexes/10gs");
    let receptor = load_prepared_molecule(&fdir.join("receptor.fdmol"))?;
    let ligand = load_prepared_molecule(&fdir.join("ligand.fdmol"))?;
    let lig_coords: Vec<Vec3> = ligand
        .atoms
        .iter()
        .map(|a| a.raw.position_angstrom)
        .collect();
    let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut hi = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &p in &lig_coords {
        lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    let center = (lo + hi) * 0.5;
    let size = (hi - lo) + Vec3::new(10.0, 10.0, 10.0);
    let sbox = SearchBox::new(center, size)?;
    let system = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        sbox,
        VinaPairScorer::for_profile(ScoringProfileId::Vina),
        ScoringProfileId::Vina,
    )?;

    let h_mode = HydrogenGeometryMode::Explicit;
    let rec_cache = build_receptor_chem_cache(&receptor, h_mode, 8.0)?;
    let lig_topo = build_static_chem_topology(&ligand, h_mode)?;
    let emp_eval = PreparedEmpiricalEvaluator::new(
        &rec_cache,
        &lig_topo,
        EmpiricalScoringProfile::core_v1(),
        h_mode,
    )?;

    // Generate 1,000 deterministically perturbed rigid translations around crystal pose.
    let poses: Vec<Vec<Vec3>> = (0..1000)
        .map(|i| {
            let t = i as f64;
            let shift = Vec3::new(
                0.5 * (t * 0.13).sin(),
                0.5 * (t * 0.17).cos(),
                0.5 * (t * 0.23).sin(),
            );
            lig_coords.iter().map(|&p| p + shift).collect()
        })
        .collect();

    println!("{{\"complex\":\"10gs\",\"rows\":[");
    let counts = [1usize, 9, 20, 50, 100, 1000];
    for (ci, &n) in counts.iter().enumerate() {
        let reps = if n <= 50 { 5 } else { 3 };
        let mut old_ms = Vec::with_capacity(reps);
        let mut new_ms = Vec::with_capacity(reps);
        let mut max_diff = 0.0f64;

        for _ in 0..reps {
            let mut old_scores = Vec::with_capacity(n);
            let t0 = Instant::now();
            let mut base_sys = system.clone();
            let mut emp_scratch = EmpiricalEvalScratch::new(&lig_topo);
            for coords in &poses[..n] {
                base_sys.kinematics = MolecularKinematics::new(coords.clone(), Vec3::ZERO, vec![])?;
                let direct =
                    PreparedDirectEvaluator::new(&base_sys)?.evaluate_pose(&Pose::identity(0))?;
                let emp =
                    emp_eval.evaluate_energy(coords, Some(direct.breakdown), &mut emp_scratch)?;
                old_scores.push(emp.empirical_total);
            }
            old_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let mut new_scores = Vec::with_capacity(n);
            let t1 = Instant::now();
            let direct_eval = PreparedDirectEvaluator::new(&system)?;
            let mut direct_scratch = GridEvalScratch::new();
            let mut emp_scratch2 = EmpiricalEvalScratch::new(&lig_topo);
            for coords in &poses[..n] {
                let direct =
                    direct_eval.evaluate_cartesian_with_scratch(coords, &mut direct_scratch)?;
                let emp =
                    emp_eval.evaluate_energy(coords, Some(direct.breakdown), &mut emp_scratch2)?;
                new_scores.push(emp.empirical_total);
            }
            new_ms.push(t1.elapsed().as_secs_f64() * 1000.0);

            for (a, b) in old_scores.iter().zip(&new_scores) {
                if !a.is_finite() || a.to_bits() != b.to_bits() {
                    return Err(format!("reranking mismatch for {n} poses: {a} vs {b}").into());
                }
                max_diff = max_diff.max((a - b).abs());
            }
        }
        old_ms.sort_by(f64::total_cmp);
        new_ms.sort_by(f64::total_cmp);
        let om = old_ms[old_ms.len() / 2];
        let nm = new_ms[new_ms.len() / 2];
        let speedup = om / nm;
        let comma = if ci + 1 < counts.len() { "," } else { "" };
        println!(
            "  {{\"poses\":{n},\"old_med_ms\":{om:.3},\"new_med_ms\":{nm:.3},\"speedup\":{speedup:.3},\"new_poses_per_s\":{:.1},\"max_abs_diff\":{max_diff:.3e}}}{comma}",
            (n as f64) / (nm / 1000.0)
        );
    }
    println!("]}}");
    Ok(())
}
