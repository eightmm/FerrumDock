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

        let core = PreparedEmpiricalEvaluator::new(
            &rec_cache,
            &lig_topo,
            EmpiricalScoringProfile::core_v1(),
            HydrogenGeometryMode::Explicit,
        )
        .unwrap();
        let ms3 = core
            .core_v1_ms3_key(-5.0, &lig_coords, &mut scratch)
            .unwrap();
        assert_eq!(
            ms3.to_bits(),
            (-5.0 + 1.125 * b.metal_coord + 0.0625 * b.torsion_strain).to_bits()
        );
        assert!(core
            .core_v1_ms3_key(f64::NAN, &lig_coords, &mut scratch)
            .is_err());

        // Frozen reranking must reproduce on-demand evaluation, including
        // the H-bond occupancy on which buried polar depends. Keep vdw off
        // for a Vina base, even when the diagnostic dump includes it.
        let mut profile = EmpiricalScoringProfile::core_v1();
        let w = &mut profile.weights;
        w.hbond = 0.15;
        w.pi_parallel = 0.125;
        w.pi_tshaped = 0.35;
        w.cation_pi = 0.5;
        w.torsion_strain = 0.0625;
        w.electrostatic = 0.25;
        w.buried_polar = 0.15;
        w.pb_wall = 1.0;
        w.metal_coord = 1.125;
        w.hbond_geom_resid = 0.5;
        w.torsion_strain_hinge = 0.1;
        let mixed = PreparedEmpiricalEvaluator::new(
            &rec_cache,
            &lig_topo,
            profile,
            HydrogenGeometryMode::Explicit,
        )
        .unwrap();
        let full = mixed
            .evaluate_all_raw_terms(&lig_coords, None, None, &mut scratch)
            .unwrap();
        let sparse = mixed
            .evaluate_energy(&lig_coords, None, &mut scratch)
            .unwrap();
        assert!(full.valid && sparse.valid);
        assert_eq!(
            full.empirical_total.to_bits(),
            sparse.empirical_total.to_bits(),
            "{name}"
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

#[test]
fn r1_torsion_strain_is_permutation_invariant_across_bond_order() {
    use fd_scoring::empirical::terms::eval_torsion_strain;

    let lig = load_prepared_molecule(&fixture_dir("10gs").join("ligand.fdmol")).unwrap();
    let mut lig_rev = lig.clone();
    lig_rev.bonds.reverse();
    for b in &mut lig_rev.bonds {
        std::mem::swap(&mut b.atom_a, &mut b.atom_b);
    }

    let topo_a = build_static_chem_topology(&lig, HydrogenGeometryMode::Explicit).unwrap();
    let topo_b = build_static_chem_topology(&lig_rev, HydrogenGeometryMode::Explicit).unwrap();
    assert!(!topo_a.torsions.is_empty());
    assert_eq!(topo_a.torsions.len(), topo_b.torsions.len());

    let coords: Vec<Vec3> = lig.atoms.iter().map(|a| a.raw.position_angstrom).collect();
    let mut grad_a = vec![Vec3::ZERO; coords.len()];
    let mut grad_b = vec![Vec3::ZERO; coords.len()];
    let (e_a, n_a) = eval_torsion_strain(&topo_a, &coords, Some(&mut grad_a)).unwrap();
    let (e_b, n_b) = eval_torsion_strain(&topo_b, &coords, Some(&mut grad_b)).unwrap();
    assert_eq!(n_a, n_b);
    assert!(
        (e_a - e_b).abs() < 1e-12,
        "torsion strain must be invariant to bond order: {e_a} vs {e_b}"
    );
    for (i, (ga, gb)) in grad_a.iter().zip(grad_b.iter()).enumerate() {
        let diff = *ga - *gb;
        let norm = (diff.x * diff.x + diff.y * diff.y + diff.z * diff.z).sqrt();
        assert!(
            norm < 1e-12,
            "torsion gradient atom {i} differs under bond reversal: {ga:?} vs {gb:?}"
        );
    }
}

#[test]
fn r1_r3_metal_atoms_excluded_from_charge_groups_and_classified_in_metals() {
    use fd_chem::Element;
    use fd_scoring::empirical::{ChemElement, MetalKind};

    let mut rec = load_prepared_molecule(&fixture_dir("3ptb").join("receptor.fdmol")).unwrap();
    let base_idx = rec.atoms.len();
    let base_serial = rec.atoms.iter().map(|a| a.raw.serial).max().unwrap_or(0) + 1;

    let mut zn_atom = rec.atoms[0].clone();
    zn_atom.raw.serial = base_serial;
    zn_atom.raw.atom_name = "ZN".to_owned();
    zn_atom.raw.position_angstrom = Vec3::new(0.0, 0.0, 0.0);
    zn_atom.raw.partial_charge = 2.0;
    zn_atom.element = Element::Zn;
    zn_atom.formal_charge = Some(2);
    rec.atoms.push(zn_atom);

    let mut na_atom = rec.atoms[0].clone();
    na_atom.raw.serial = base_serial + 1;
    na_atom.raw.atom_name = "NA".to_owned();
    na_atom.raw.position_angstrom = Vec3::new(20.0, 0.0, 0.0);
    na_atom.raw.partial_charge = 1.0;
    na_atom.element = Element::Na;
    na_atom.formal_charge = Some(1);
    rec.atoms.push(na_atom);

    let cache = build_receptor_chem_cache(&rec, HydrogenGeometryMode::Explicit, 8.0).unwrap();
    let topo = &cache.topology;
    // R1: Metal atoms must NEVER appear in charge_groups (which would otherwise
    // create artificial ionic salt-bridge attractions).
    for cg in &topo.charge_groups {
        for &atom_idx in &cg.members[..cg.len as usize] {
            assert_ne!(
                topo.atoms[atom_idx].element,
                ChemElement::Metal,
                "metal atom {atom_idx} leaked into charge_groups"
            );
        }
    }
    // R3: Coordinating Zn (and 3ptb's Ca) and non-coordinating Na must be typed cleanly,
    // and Na must have vacancy == 0.0 (excluded from R3 coordination bonus).
    let zn = topo
        .metals
        .iter()
        .find(|m| m.atom_index == base_idx)
        .expect("ZN metal site missing");
    assert_eq!(zn.kind, MetalKind::TransitionDivalent { is_zinc: true });
    assert!(zn.kind.is_coordinating());
    assert!(
        topo.metals.iter().any(|m| m.kind == MetalKind::Ca),
        "expected real 3ptb Ca metal site"
    );
    let na_pos = topo
        .metals
        .iter()
        .position(|m| m.atom_index == base_idx + 1);
    if let Some(pos) = na_pos {
        assert_eq!(topo.metals[pos].kind, MetalKind::MonovalentWeak);
        assert!(!topo.metals[pos].kind.is_coordinating());
        assert_eq!(
            topo.metals[pos].vacancy, 0.0,
            "non-coordinating Na must have zero vacancy"
        );
    }
    assert_eq!(
        topo.atoms[base_idx + 1].metal_kind,
        Some(MetalKind::MonovalentWeak)
    );
    assert!(!MetalKind::MonovalentWeak.is_coordinating());
}
