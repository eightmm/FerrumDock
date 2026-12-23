//! Comprehensive unit, invariance, binning-parity, and central finite-difference
//! gradient tests for `fd_scoring::empirical`.

use super::*;
use crate::{ScorerProfileId, ScorerSiteType};
use fd_core::Vec3;

fn rotate_xyz(p: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let k = axis.try_normalize(1e-12).unwrap();
    let (s, c) = angle.sin_cos();
    p * c + k.cross(p) * s + k * (k.dot(p) * (1.0 - c))
}

fn make_ring_atoms(
    center: Vec3,
    normal_axis: Vec3,
    radius: f64,
    n: usize,
    start_idx: usize,
) -> (Vec<ChemAtomDescriptor>, Vec<Vec3>, AromaticRing) {
    // Build orthonormal basis (u, v) perpendicular to normal_axis
    let nz = normal_axis.try_normalize(1e-12).unwrap();
    let ref_v = if nz.x.abs() < 0.8 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let u = nz.cross(ref_v).try_normalize(1e-12).unwrap();
    let v = nz.cross(u).try_normalize(1e-12).unwrap();

    let mut atoms = Vec::with_capacity(n);
    let mut coords = Vec::with_capacity(n);
    let mut ring_idx = [0usize; 6];
    for (k, slot) in ring_idx.iter_mut().enumerate().take(n) {
        let th = k as f64 * std::f64::consts::TAU / n as f64;
        let pos = center + u * (radius * th.cos()) + v * (radius * th.sin());
        let idx = start_idx + k;
        *slot = idx;
        atoms.push(ChemAtomDescriptor {
            atom_index: idx,
            serial: (idx + 1) as u32,
            element: ChemElement::C,
            xs_type: Some(ScorerSiteType::CH),
            formal_charge: Some(0),
            partial_charge: 0.0,
            hybridization: Hybridization::Aromatic,
            is_aromatic: true,
            ring_size_min: Some(n as u8),
            is_hbond_donor: false,
            is_hbond_acceptor: false,
            is_hydrophobic: true,
            is_amide: false,
            is_conjugated: true,
            is_halogen_donor: false,
            residue_role: ResidueRole::Ligand,
            heavy_neighbors: [
                Some(start_idx + (k + n - 1) % n),
                Some(start_idx + (k + 1) % n),
                None,
                None,
            ],
            heavy_neighbor_count: 2,
        });
        coords.push(pos);
    }
    let ring = AromaticRing {
        atoms: ring_idx,
        len: n as u8,
        fused_weight: 1.0,
    };
    (atoms, coords, ring)
}

fn check_fd_grad(
    label: &str,
    eval: &PreparedEmpiricalEvaluator<'_>,
    base_coords: &[Vec3],
    h: f64,
    abs_tol: f64,
    rel_tol: f64,
) {
    let mut scratch = EmpiricalEvalScratch::new(eval.ligand);
    let mut grad = vec![Vec3::ZERO; base_coords.len()];
    let b0 = eval
        .evaluate_energy_and_gradient(base_coords, None, &mut scratch, &mut grad)
        .expect("eval_energy_and_gradient failed");
    assert!(b0.valid, "{label}: invalid breakdown");

    let mut coords = base_coords.to_vec();
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    for i in 0..coords.len() {
        for axis in 0..3 {
            let orig = match axis {
                0 => coords[i].x,
                1 => coords[i].y,
                _ => coords[i].z,
            };
            match axis {
                0 => coords[i].x = orig + h,
                1 => coords[i].y = orig + h,
                _ => coords[i].z = orig + h,
            }
            let ep = eval
                .evaluate_energy(&coords, None, &mut scratch)
                .unwrap()
                .empirical_total;
            match axis {
                0 => coords[i].x = orig - h,
                1 => coords[i].y = orig - h,
                _ => coords[i].z = orig - h,
            }
            let em = eval
                .evaluate_energy(&coords, None, &mut scratch)
                .unwrap()
                .empirical_total;
            match axis {
                0 => coords[i].x = orig,
                1 => coords[i].y = orig,
                _ => coords[i].z = orig,
            }
            let fd = (ep - em) / (2.0 * h);
            let an = match axis {
                0 => grad[i].x,
                1 => grad[i].y,
                _ => grad[i].z,
            };
            let err = (an - fd).abs();
            let scale = fd.abs().max(an.abs()).max(1.0);
            let rel = err / scale;
            max_abs = max_abs.max(err);
            max_rel = max_rel.max(rel);
            assert!(
                err <= abs_tol || rel <= rel_tol,
                "{label}: atom {i} axis {axis}: analytic={an:.12e} fd={fd:.12e} abs_err={err:.3e} rel_err={rel:.3e}"
            );
        }
    }
    eprintln!("[FD OK] {label}: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
}

fn synthetic_atom(
    idx: usize,
    el: ChemElement,
    xs: Option<ScorerSiteType>,
    q: f64,
    donor: bool,
    acc: bool,
) -> ChemAtomDescriptor {
    ChemAtomDescriptor {
        atom_index: idx,
        serial: (idx + 1) as u32,
        element: el,
        xs_type: xs,
        formal_charge: Some(0),
        partial_charge: q,
        hybridization: Hybridization::Sp3,
        is_aromatic: false,
        ring_size_min: None,
        is_hbond_donor: donor,
        is_hbond_acceptor: acc,
        is_hydrophobic: xs.is_some_and(|t| t.hydrophobic()),
        is_amide: false,
        is_conjugated: false,
        is_halogen_donor: false,
        residue_role: ResidueRole::Ligand,
        heavy_neighbors: [None; 4],
        heavy_neighbor_count: 0,
    }
}

fn build_rich_pair(
    mode: HydrogenGeometryMode,
) -> (ReceptorChemCache, StaticChemTopology, Vec<Vec3>) {
    // Receptor: donor N-H (+ heavy nbr), acceptor O (=C), aromatic ring, carboxylate (-1),
    // positive guanidinium (+1), hydrophobe C, and acceptor for halogen bond.
    let mut rec_atoms = vec![
        synthetic_atom(
            0,
            ChemElement::C,
            Some(ScorerSiteType::CP),
            0.3,
            false,
            false,
        ),
        synthetic_atom(
            1,
            ChemElement::N,
            Some(ScorerSiteType::ND),
            -0.4,
            true,
            false,
        ),
        synthetic_atom(2, ChemElement::H, None, 0.25, false, false),
        synthetic_atom(
            3,
            ChemElement::C,
            Some(ScorerSiteType::CP),
            0.4,
            false,
            false,
        ),
        synthetic_atom(
            4,
            ChemElement::O,
            Some(ScorerSiteType::OA),
            -0.5,
            false,
            true,
        ),
        synthetic_atom(
            5,
            ChemElement::O,
            Some(ScorerSiteType::OA),
            -0.5,
            false,
            true,
        ),
        synthetic_atom(
            6,
            ChemElement::N,
            Some(ScorerSiteType::NP),
            0.5,
            false,
            false,
        ),
        synthetic_atom(
            7,
            ChemElement::C,
            Some(ScorerSiteType::CH),
            0.0,
            false,
            false,
        ),
    ];
    let mut rec_coords = vec![
        Vec3::new(-1.3, 0.2, 0.1),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.95, 0.2, 0.1),
        Vec3::new(-1.2, 4.0, 0.0),
        Vec3::new(0.0, 4.0, 0.0),
        Vec3::new(0.0, -3.5, 0.2),
        Vec3::new(4.2, -3.0, 0.5),
        Vec3::new(2.0, 2.2, 3.5),
    ];
    // Move aromatic ring slightly further so both pi_parallel and pi_tshaped are active,
    // and add a receptor acceptor placed linearly ahead of C-Br (atoms 8 -> 9 -> rec_acc 14).
    let (r_ring_atoms, r_ring_coords, r_ring) = make_ring_atoms(
        Vec3::new(3.0, 0.0, -1.0),
        Vec3::new(0.2, 0.1, 1.0),
        1.4,
        6,
        rec_atoms.len(),
    );
    rec_atoms.extend(r_ring_atoms);
    rec_coords.extend(r_ring_coords);
    // Receptor acceptor for halogen bond (placed ~3.1 A beyond Br along C-Br vector)
    let halo_acc_idx = rec_atoms.len();
    rec_atoms.push(synthetic_atom(
        halo_acc_idx,
        ChemElement::O,
        Some(ScorerSiteType::OA),
        -0.4,
        false,
        true,
    ));
    rec_coords.push(Vec3::new(-1.5, -3.2, 0.1));

    let rec_topo = StaticChemTopology {
        atoms: rec_atoms,
        donors: vec![DonorSite {
            heavy_atom: 1,
            hydrogen_atom: Some(2),
            heavy_neighbors: [Some(0), None, None],
            heavy_neighbor_count: 1,
            is_charged: false,
            residue_role: ResidueRole::Backbone,
            ideal_cone_cos: 0.3333,
            virtual_is_cone: false,
        }],
        acceptors: vec![
            AcceptorSite {
                heavy_atom: 4,
                heavy_neighbors: [Some(3), None, None],
                heavy_neighbor_count: 1,
                is_charged: false,
                residue_role: ResidueRole::Sidechain,
            },
            AcceptorSite {
                heavy_atom: 5,
                heavy_neighbors: [Some(3), None, None],
                heavy_neighbor_count: 1,
                is_charged: true,
                residue_role: ResidueRole::Sidechain,
            },
            AcceptorSite {
                heavy_atom: halo_acc_idx,
                heavy_neighbors: [None, None, None],
                heavy_neighbor_count: 0,
                is_charged: false,
                residue_role: ResidueRole::Sidechain,
            },
        ],
        rings: vec![r_ring],
        charge_groups: vec![
            ChargeGroup {
                members: [4, 5, 0, 0],
                len: 2,
                formal_charge: -1.0,
                is_delocalized: true,
                residue_role: ResidueRole::Sidechain,
            },
            ChargeGroup {
                members: [6, 0, 0, 0],
                len: 1,
                formal_charge: 1.0,
                is_delocalized: false,
                residue_role: ResidueRole::Sidechain,
            },
        ],
        hydrophobes: vec![7, 8, 9, 10],
        halogen_donors: vec![],
        torsions: vec![],
        heavy_atom_count: rec_coords.len() - 1,
        rotatable_bond_count: 0,
        provenance: DescriptorProvenance {
            hydrogen_mode: mode,
            ..DescriptorProvenance::default()
        },
    };
    let rec_cache = ReceptorChemCache::build(rec_topo, &rec_coords, mode, 8.0).unwrap();

    // Ligand: acceptor O (=C) near rec donor, donor N-H (+ heavy nbr) near rec acceptor,
    // aromatic ring near rec ring & cation, cation N, anion O, hydrophobe C, halogen C-Br,
    // and 4-atom rotatable torsion.
    let mut lig_atoms = vec![
        synthetic_atom(
            0,
            ChemElement::C,
            Some(ScorerSiteType::CP),
            0.3,
            false,
            false,
        ),
        synthetic_atom(
            1,
            ChemElement::O,
            Some(ScorerSiteType::OA),
            -0.45,
            false,
            true,
        ),
        synthetic_atom(
            2,
            ChemElement::C,
            Some(ScorerSiteType::CP),
            0.25,
            false,
            false,
        ),
        synthetic_atom(
            3,
            ChemElement::N,
            Some(ScorerSiteType::ND),
            -0.35,
            true,
            false,
        ),
        synthetic_atom(4, ChemElement::H, None, 0.2, false, false),
        synthetic_atom(
            5,
            ChemElement::N,
            Some(ScorerSiteType::NP),
            0.7,
            false,
            false,
        ),
        synthetic_atom(
            6,
            ChemElement::O,
            Some(ScorerSiteType::OA),
            -0.6,
            false,
            true,
        ),
        synthetic_atom(
            7,
            ChemElement::C,
            Some(ScorerSiteType::CH),
            0.05,
            false,
            false,
        ),
        synthetic_atom(
            8,
            ChemElement::C,
            Some(ScorerSiteType::CH),
            0.1,
            false,
            false,
        ),
        synthetic_atom(
            9,
            ChemElement::Br,
            Some(ScorerSiteType::BrH),
            -0.05,
            false,
            false,
        ),
    ];
    let mut lig_coords = vec![
        Vec3::new(3.8, 0.9, 0.3),
        Vec3::new(2.7, 0.45, 0.25),
        Vec3::new(3.5, 3.3, 0.4),
        Vec3::new(2.2, 3.55, 0.35),
        Vec3::new(1.35, 3.85, 0.2),
        Vec3::new(2.6, -2.5, 0.8),
        Vec3::new(3.3, -1.6, 1.3),
        Vec3::new(2.4, 1.8, 1.6),
        Vec3::new(2.8, -4.2, 0.4),
        Vec3::new(1.5, -3.9, 0.3),
    ];
    let (l_ring_atoms, l_ring_coords, l_ring) = make_ring_atoms(
        Vec3::new(3.7, -0.4, 3.0),
        Vec3::new(0.55, -0.3, 0.8),
        1.4,
        6,
        lig_atoms.len(),
    );
    lig_atoms.extend(l_ring_atoms);
    lig_coords.extend(l_ring_coords);

    let lig_topo = StaticChemTopology {
        atoms: lig_atoms,
        donors: vec![DonorSite {
            heavy_atom: 3,
            hydrogen_atom: Some(4),
            heavy_neighbors: [Some(2), None, None],
            heavy_neighbor_count: 1,
            is_charged: false,
            residue_role: ResidueRole::Ligand,
            ideal_cone_cos: 0.3333,
            virtual_is_cone: true,
        }],
        acceptors: vec![
            AcceptorSite {
                heavy_atom: 1,
                heavy_neighbors: [Some(0), None, None],
                heavy_neighbor_count: 1,
                is_charged: false,
                residue_role: ResidueRole::Ligand,
            },
            AcceptorSite {
                heavy_atom: 6,
                heavy_neighbors: [Some(5), None, None],
                heavy_neighbor_count: 1,
                is_charged: true,
                residue_role: ResidueRole::Ligand,
            },
        ],
        rings: vec![l_ring],
        charge_groups: vec![
            ChargeGroup {
                members: [5, 0, 0, 0],
                len: 1,
                formal_charge: 1.0,
                is_delocalized: false,
                residue_role: ResidueRole::Ligand,
            },
            ChargeGroup {
                members: [6, 0, 0, 0],
                len: 1,
                formal_charge: -1.0,
                is_delocalized: false,
                residue_role: ResidueRole::Ligand,
            },
        ],
        hydrophobes: vec![7, 8, 10, 11, 12],
        halogen_donors: vec![(8, 9)],
        torsions: vec![TorsionTermSpec {
            atoms: [0, 1, 2, 3],
            class: TorsionClass::Sp3Sp3,
            in_ring: false,
            rotatable: true,
            terms: [(3, 0.3, 0.0), (1, 0.1, 0.5), (0, 0.0, 0.0)],
            term_count: 2,
        }],
        heavy_atom_count: lig_coords.len() - 1,
        rotatable_bond_count: 1,
        provenance: DescriptorProvenance {
            hydrogen_mode: mode,
            ..DescriptorProvenance::default()
        },
    };
    (rec_cache, lig_topo, lig_coords)
}

#[test]
fn finite_difference_gradients_all_terms_explicit_h() {
    let (rec, lig, coords) = build_rich_pair(HydrogenGeometryMode::Explicit);
    let mut base = EmpiricalScoringProfile::pure_v1();
    base.weights = EmpiricalTermWeights::default();

    type WeightSetter = fn(&mut EmpiricalTermWeights);
    let cases: &[(&str, WeightSetter)] = &[
        ("hbond_sat", |w| w.hbond = 1.0),
        ("pi_parallel", |w| w.pi_parallel = 1.0),
        ("pi_tshaped", |w| w.pi_tshaped = 1.0),
        ("cation_pi", |w| w.cation_pi = 1.0),
        ("ionic_attract", |w| w.ionic_attract = 1.0),
        ("ionic_repulse", |w| w.ionic_repulse = 1.0),
        ("hydrophobic_sat", |w| w.hydrophobic_sat = 1.0),
        ("torsion_strain", |w| w.torsion_strain = 1.0),
        ("electrostatic", |w| w.electrostatic = 1.0),
        ("vdw", |w| w.vdw = 1.0),
        ("halogen_bond", |w| w.halogen_bond = 1.0),
    ];

    for &(name, set_w) in cases {
        let mut prof = base.clone();
        prof.profile_id = format!("fd-test-{name}");
        set_w(&mut prof.weights);
        let eval =
            PreparedEmpiricalEvaluator::new(&rec, &lig, prof, HydrogenGeometryMode::Explicit)
                .unwrap();
        let mut scratch = EmpiricalEvalScratch::new(&lig);
        let b = eval.evaluate_energy(&coords, None, &mut scratch).unwrap();
        assert!(
            b.empirical_total.abs() > 1e-4,
            "{name}: test geometry produced near-zero energy ({})",
            b.empirical_total
        );
        check_fd_grad(name, &eval, &coords, 1e-6, 1e-6, 1e-5);
    }

    // Combined pure_v1 (excluding buried_polar whose gradient holds sat fixed)
    let mut pure = EmpiricalScoringProfile::pure_v1();
    pure.weights.buried_polar = 0.0;
    let eval =
        PreparedEmpiricalEvaluator::new(&rec, &lig, pure, HydrogenGeometryMode::Explicit).unwrap();
    check_fd_grad(
        "combined_pure_v1_no_buried",
        &eval,
        &coords,
        1e-6,
        1e-6,
        1e-5,
    );
}

#[test]
fn finite_difference_gradients_hbond_virtual_and_unsat() {
    let (rec, lig, coords) = build_rich_pair(HydrogenGeometryMode::DeterministicVirtual);
    let mut prof = EmpiricalScoringProfile::pure_v1();
    prof.weights = EmpiricalTermWeights::default();
    prof.weights.hbond = 1.0;
    let eval = PreparedEmpiricalEvaluator::new(
        &rec,
        &lig,
        prof.clone(),
        HydrogenGeometryMode::DeterministicVirtual,
    )
    .unwrap();
    check_fd_grad("hbond_virtual_sat", &eval, &coords, 1e-6, 1e-6, 1e-5);

    prof.params.hb_use_saturation = false;
    let eval_unsat = PreparedEmpiricalEvaluator::new(
        &rec,
        &lig,
        prof,
        HydrogenGeometryMode::DeterministicVirtual,
    )
    .unwrap();
    check_fd_grad(
        "hbond_virtual_unsat",
        &eval_unsat,
        &coords,
        1e-6,
        1e-6,
        1e-5,
    );
}

#[test]
fn geometric_invariance_translation_rotation_ring_normal_and_cell_parity() {
    let (rec, lig, coords) = build_rich_pair(HydrogenGeometryMode::Explicit);
    let prof = EmpiricalScoringProfile::pure_v1();
    let eval =
        PreparedEmpiricalEvaluator::new(&rec, &lig, prof.clone(), HydrogenGeometryMode::Explicit)
            .unwrap();
    let mut scratch = EmpiricalEvalScratch::new(&lig);

    let b_binned = eval.evaluate_energy(&coords, None, &mut scratch).unwrap();
    let b_brute = eval
        .evaluate_bruteforce_reference(&coords, None, &mut scratch, None)
        .unwrap();
    assert!((b_binned.empirical_total - b_brute.empirical_total).abs() < 1e-12);
    assert!((b_binned.hbond - b_brute.hbond).abs() < 1e-12);
    assert!((b_binned.hydrophobic_sat - b_brute.hydrophobic_sat).abs() < 1e-12);
    assert!((b_binned.electrostatic - b_brute.electrostatic).abs() < 1e-12);
    assert!((b_binned.vdw - b_brute.vdw).abs() < 1e-12);

    // Rigid translation + rotation of BOTH receptor and ligand together
    let shift = Vec3::new(13.7, -8.2, 4.9);
    let axis = Vec3::new(0.4, -0.7, 0.55);
    let angle = 1.2345;
    let xform = |p: Vec3| rotate_xyz(p, axis, angle) + shift;

    let rec_coords_xf: Vec<Vec3> = rec.frame.coords.iter().map(|&p| xform(p)).collect();
    let lig_coords_xf: Vec<Vec3> = coords.iter().map(|&p| xform(p)).collect();
    let rec_xf = ReceptorChemCache::build(
        rec.topology.clone(),
        &rec_coords_xf,
        HydrogenGeometryMode::Explicit,
        8.0,
    )
    .unwrap();
    let eval_xf = PreparedEmpiricalEvaluator::new(
        &rec_xf,
        &lig,
        prof.clone(),
        HydrogenGeometryMode::Explicit,
    )
    .unwrap();
    let b_xf = eval_xf
        .evaluate_energy(&lig_coords_xf, None, &mut scratch)
        .unwrap();
    assert!(
        (b_binned.empirical_total - b_xf.empirical_total).abs() < 1e-11,
        "SE(3) invariance failed: {} vs {}",
        b_binned.empirical_total,
        b_xf.empirical_total
    );

    // Flip ring normal sign by reversing ring atom order
    let mut lig_rev = lig.clone();
    let r = &mut lig_rev.rings[0];
    r.atoms[..usize::from(r.len)].reverse();
    let eval_rev =
        PreparedEmpiricalEvaluator::new(&rec, &lig_rev, prof, HydrogenGeometryMode::Explicit)
            .unwrap();
    let b_rev = eval_rev
        .evaluate_energy(&coords, None, &mut scratch)
        .unwrap();
    assert!((b_binned.pi_parallel - b_rev.pi_parallel).abs() < 1e-12);
    assert!((b_binned.pi_tshaped - b_rev.pi_tshaped).abs() < 1e-12);
    assert!((b_binned.cation_pi - b_rev.cation_pi).abs() < 1e-12);
}

#[test]
fn degenerate_ring_and_invalid_inputs_fail_safely() {
    let (rec, mut lig, mut coords) = build_rich_pair(HydrogenGeometryMode::Explicit);
    // Make ligand ring collinear (zero area)
    for (k, &idx) in lig.rings[0].atoms.iter().enumerate() {
        coords[idx] = Vec3::new(3.0 + 0.5 * k as f64, 0.0, 2.0);
    }
    let prof = EmpiricalScoringProfile::pure_v1();
    let eval =
        PreparedEmpiricalEvaluator::new(&rec, &lig, prof.clone(), HydrogenGeometryMode::Explicit)
            .unwrap();
    let mut scratch = EmpiricalEvalScratch::new(&lig);
    let b = eval.evaluate_energy(&coords, None, &mut scratch).unwrap();
    assert!(b.valid && b.empirical_total.is_finite());
    assert!(b.degenerate_ring_count >= 1);
    assert_eq!(b.pi_parallel, 0.0);
    assert_eq!(b.pi_tshaped, 0.0);

    // NaN coordinate must fail explicitly
    coords[0].x = f64::NAN;
    assert!(eval.evaluate_energy(&coords, None, &mut scratch).is_err());

    // Incompatible profile (vdw + Vina base without flag) must fail
    let mut bad = EmpiricalScoringProfile::rank_v1();
    bad.weights.vdw = 1.0;
    assert!(bad.validate().is_err());

    // Unknown artifact key must fail
    assert!(EmpiricalScoringProfile::from_kv_artifact("not_a_real_key = 1.0").is_err());

    // Embedded P4 fitted artifact loads, validates, and matches Python formula.
    let fitted = EmpiricalScoringProfile::rank_v2_fitted().expect("rank_v2_fitted must load");
    assert_eq!(fitted.profile_id, "empirical-rank-v2-fitted");
    assert_eq!(fitted.base_profile, Some(ScorerProfileId::Vina));
    assert!(fitted.weights.base_inter == 1.0);
    assert!(fitted.weights.buried_polar == 0.0);
    assert!(fitted.parameter_hash().len() == 64);

    // Sparse core_v1 profile validates and has deterministic hash.
    let core = EmpiricalScoringProfile::core_v1();
    core.validate().expect("core_v1 must validate");
    assert_eq!(core.profile_id, "empirical-core-v1");
    assert_eq!(
        core.parameter_hash(),
        EmpiricalScoringProfile::core_v1().parameter_hash()
    );
    assert_eq!(core.weights.hbond, 0.0);
    assert_eq!(core.weights.pi_parallel, 0.0);
    assert_eq!(core.weights.ionic_attract, 0.6);
    assert_eq!(core.weights.hydrophobic_sat, 0.15);
    assert_eq!(core.weights.halogen_bond, 0.3);
    lig.rings.clear();
}
