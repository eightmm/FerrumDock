//! Integration tests for `fd_chem::descriptors` and `fd_scoring::empirical`
//! on real prepared complexes (`fixtures/pdb_complexes/{10gs,1hsg,1stp,3ptb}`).

use fd_chem::descriptors::{build_receptor_chem_cache, build_static_chem_topology};
use fd_chem::load_prepared_molecule;
use fd_core::{Pose, Vec3};
use fd_scoring::empirical::{
    EmpiricalEvalScratch, EmpiricalScoringProfile, HydrogenGeometryMode,
    PreparedEmpiricalEvaluator, UnsupportedChemFlag,
};
use std::path::Path;

fn fixture_dir(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(name)
}

#[test]
fn real_complexes_build_descriptors_and_flag_metals() {
    for name in ["10gs", "1hsg", "1stp", "3ptb"] {
        let dir = fixture_dir(name);
        let rec = load_prepared_molecule(&dir.join("receptor.fdmol")).unwrap();
        let lig = load_prepared_molecule(&dir.join("ligand.fdmol")).unwrap();

        let rec_cache =
            build_receptor_chem_cache(&rec, HydrogenGeometryMode::Explicit, 8.0).unwrap();
        let lig_topo = build_static_chem_topology(&lig, HydrogenGeometryMode::Explicit).unwrap();
        let lig_coords: Vec<Vec3> = lig.atoms.iter().map(|a| a.raw.position_angstrom).collect();

        assert!(rec_cache.topology.heavy_atom_count > 100);
        assert!(
            !rec_cache.topology.rings.is_empty(),
            "{name}: expected receptor aromatic rings"
        );
        assert!(
            !rec_cache.topology.donors.is_empty(),
            "{name}: expected receptor donors"
        );
        assert!(
            !rec_cache.topology.acceptors.is_empty(),
            "{name}: expected receptor acceptors"
        );
        assert!(lig_topo.heavy_atom_count > 5);

        if name == "3ptb" {
            assert!(
                rec_cache
                    .topology
                    .provenance
                    .unsupported_flags
                    .contains(&UnsupportedChemFlag::MetalAtom),
                "3ptb contains Ca and must flag MetalAtom explicitly"
            );
            assert!(rec_cache.topology.provenance.metal_atom_count >= 1);
        }

        let mut scratch = EmpiricalEvalScratch::new(&lig_topo);
        let eval = PreparedEmpiricalEvaluator::new(
            &rec_cache,
            &lig_topo,
            EmpiricalScoringProfile::pure_v1(),
            HydrogenGeometryMode::Explicit,
        )
        .unwrap();
        let b = eval
            .evaluate_all_raw_terms(&lig_coords, None, None, &mut scratch)
            .unwrap();
        assert!(
            b.valid && b.empirical_total.is_finite(),
            "{name}: invalid breakdown"
        );

        // Compare cell-list binned vs brute-force reference on real complex
        let b_bin = eval
            .evaluate_energy(&lig_coords, None, &mut scratch)
            .unwrap();
        let b_bf = eval
            .evaluate_bruteforce_reference(&lig_coords, None, &mut scratch, None)
            .unwrap();
        assert!(
            (b_bin.empirical_total - b_bf.empirical_total).abs() < 1e-11,
            "{name}: binned vs brute-force drift: {} vs {}",
            b_bin.empirical_total,
            b_bf.empirical_total
        );
    }
}

#[test]
fn real_complex_pose_dof_gradient_matches_central_difference() {
    let dir = fixture_dir("10gs");
    let rec = load_prepared_molecule(&dir.join("receptor.fdmol")).unwrap();
    let lig = load_prepared_molecule(&dir.join("ligand.fdmol")).unwrap();
    let kin = lig.to_kinematics().unwrap();

    let rec_cache = build_receptor_chem_cache(&rec, HydrogenGeometryMode::Explicit, 8.0).unwrap();
    let lig_topo = build_static_chem_topology(&lig, HydrogenGeometryMode::Explicit).unwrap();

    // Test a slightly perturbed pose (non-zero translation, rotation, torsions)
    let mut pose = Pose::identity(lig.active_torsion_count);
    pose.translation = Vec3::new(0.15, -0.1, 0.2);
    pose.torsions[0] = 0.25;
    if pose.torsions.len() > 2 {
        pose.torsions[2] = -0.3;
    }

    let mut prof = EmpiricalScoringProfile::pure_v1();
    // buried_polar treats hbond satisfaction as frozen in its analytic gradient
    prof.weights.buried_polar = 0.0;
    let eval = PreparedEmpiricalEvaluator::new(
        &rec_cache,
        &lig_topo,
        prof,
        HydrogenGeometryMode::Explicit,
    )
    .unwrap();
    let mut scratch = EmpiricalEvalScratch::new(&lig_topo);

    let n_atoms = lig.atoms.len();
    let n_dof = 6 + lig.active_torsion_count;
    let mut coords = vec![Vec3::ZERO; n_atoms];
    let mut cart_grad = vec![Vec3::ZERO; n_atoms];
    let mut pose_grad = vec![0.0_f64; n_dof];

    kin.apply_pose(&pose, &mut coords).unwrap();
    let b0 = eval
        .evaluate_energy_and_gradient(&coords, None, &mut scratch, &mut cart_grad)
        .unwrap();
    assert!(b0.valid);
    kin.project_gradient(&pose, &coords, &cart_grad, &mut pose_grad)
        .unwrap();

    let h = 1e-6;
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    let mut cp = vec![Vec3::ZERO; n_atoms];
    let mut cm = vec![Vec3::ZERO; n_atoms];
    for d in 0..pose_grad.len() {
        let mut dp = vec![0.0; pose_grad.len()];
        dp[d] = h;
        let pp = pose.retract(&dp).unwrap();
        kin.apply_pose(&pp, &mut cp).unwrap();
        let ep = eval
            .evaluate_energy(&cp, None, &mut scratch)
            .unwrap()
            .empirical_total;

        dp[d] = -h;
        let pm = pose.retract(&dp).unwrap();
        kin.apply_pose(&pm, &mut cm).unwrap();
        let em = eval
            .evaluate_energy(&cm, None, &mut scratch)
            .unwrap()
            .empirical_total;

        let fd = (ep - em) / (2.0 * h);
        let an = pose_grad[d];
        let err = (an - fd).abs();
        let rel = err / fd.abs().max(an.abs()).max(1.0);
        max_abs = max_abs.max(err);
        max_rel = max_rel.max(rel);
        assert!(
            err <= 1e-6 || rel <= 1e-5,
            "10gs dof {d}: analytic={an:.12e} fd={fd:.12e} abs={err:.3e} rel={rel:.3e}"
        );
    }
    eprintln!(
        "[10gs POSE FD OK] dofs={} max_abs={max_abs:.3e} max_rel={max_rel:.3e}",
        pose_grad.len()
    );
}
