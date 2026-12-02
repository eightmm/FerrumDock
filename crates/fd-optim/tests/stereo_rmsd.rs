use fd_core::Vec3;
use fd_optim::rmsd::{
    compute_rmsd, direct_rmsd, sym_rmsd_stereo, AutomorphismCache, AutomorphismGroup,
    ChiralCenterConstraint, DoubleBondConstraint, DoubleBondParity, EquivalenceClassConstraint,
    GraphNodeLabel, RmsdMetric, RmsdSymmetryStatus, StereoConstraints, StereoParity,
};

fn node(element_key: u64, aromatic: bool, formal_charge: Option<i8>) -> GraphNodeLabel {
    GraphNodeLabel {
        element_key,
        formal_charge,
        isotope: None,
        aromatic,
        xs_type_id: None,
    }
}

#[test]
fn enantiomer_rs_flip_does_not_collapse_to_zero_rmsd() {
    // Tetrahedral center 0 bonded to [1, 2, 3, 4], where 1 and 2 have identical
    // GraphNodeLabels (so a stereo-blind graph search treats 1 <-> 2 as symmetric).
    let labels = [
        node(6, false, None), // 0: chiral carbon
        node(6, false, None), // 1: substituent A
        node(6, false, None), // 2: substituent B (identical graph label to A)
        node(8, false, None), // 3: O
        node(9, false, None), // 4: F
    ];
    let bonds = [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)];

    let r_coords = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.2, 1.0, 0.5),
        Vec3::new(-1.2, 1.0, -0.5),
        Vec3::new(0.0, -1.2, 1.0),
        Vec3::new(0.0, -1.2, -1.0),
    ];
    // Enantiomer (S) formed by swapping 1 and 2 in 3D coordinates.
    let s_coords = vec![
        r_coords[0],
        r_coords[2],
        r_coords[1],
        r_coords[3],
        r_coords[4],
    ];

    // Stereo-blind graph search falsely collapses (R) and (S) to 0.0 A RMSD.
    let blind_group = AutomorphismGroup::compute(&labels, &bonds, 64).unwrap();
    assert_eq!(blind_group.permutations.len(), 2);
    let blind_rmsd = compute_rmsd(
        &r_coords,
        &s_coords,
        &RmsdMetric::SymmetryAware(blind_group),
    )
    .unwrap();
    assert!(blind_rmsd.rmsd_angstrom < 1e-12);

    // Stereo-aware search rejects the parity-flipping 1 <-> 2 swap.
    let stereo = StereoConstraints {
        tetrahedral_centers: vec![ChiralCenterConstraint {
            center_atom: 0,
            neighbors: vec![1, 2, 3, 4],
            parity: StereoParity::Cw,
            implicit_hydrogen: false,
        }],
        ..StereoConstraints::default()
    };
    let result = sym_rmsd_stereo(&r_coords, &s_coords, &labels, &bonds, &stereo, 64, None).unwrap();
    assert_eq!(result.status, RmsdSymmetryStatus::Exact { count: 1 });
    assert_eq!(result.best_permutation, vec![0, 1, 2, 3, 4]);
    assert!(result.rmsd_angstrom > 1.0);
    assert!((result.rmsd_angstrom - direct_rmsd(&r_coords, &s_coords).unwrap()).abs() < 1e-12);
}

#[test]
fn ez_double_bond_flip_does_not_collapse_while_c2_symmetry_is_preserved() {
    // Alkene C0=C1 where C0 carries identical-label substituents (2, 3) and C1 carries (4, 5).
    // Without double-bond stereo, swapping 2 <-> 3 collapses E onto Z.
    let labels = [
        node(6, false, None),  // 0: C=
        node(6, false, None),  // 1: =C
        node(6, false, None),  // 2: ref_a on C0
        node(6, false, None),  // 3: other on C0 (identical GraphNodeLabel to 2)
        node(17, false, None), // 4: ref_b (Cl) on C1
        node(9, false, None),  // 5: F on C1
    ];
    let bonds = [(0, 1, 2), (0, 2, 1), (0, 3, 1), (1, 4, 1), (1, 5, 1)];
    let e_coords = vec![
        Vec3::new(-0.67, 0.0, 0.0),
        Vec3::new(0.67, 0.0, 0.0),
        Vec3::new(-1.4, 1.2, 0.0),  // 2: +y
        Vec3::new(-1.4, -1.2, 0.0), // 3: -y
        Vec3::new(1.4, -1.2, 0.0),  // 4 (Cl): -y (trans/E to 2)
        Vec3::new(1.4, 1.2, 0.0),   // 5 (F): +y
    ];
    // E -> Z diastereomer flip swaps substituents 2 and 3 in 3D.
    let z_coords = vec![
        e_coords[0],
        e_coords[1],
        e_coords[3],
        e_coords[2],
        e_coords[4],
        e_coords[5],
    ];

    let blind_group = AutomorphismGroup::compute(&labels, &bonds, 64).unwrap();
    assert_eq!(blind_group.permutations.len(), 2);
    let blind_rmsd = compute_rmsd(
        &e_coords,
        &z_coords,
        &RmsdMetric::SymmetryAware(blind_group),
    )
    .unwrap();
    assert!(blind_rmsd.rmsd_angstrom < 1e-12);

    let stereo = StereoConstraints {
        double_bonds: vec![DoubleBondConstraint {
            atom_a: 0,
            atom_b: 1,
            ref_a: Some(2),
            ref_b: Some(4),
            stereo: DoubleBondParity::E,
        }],
        ..StereoConstraints::default()
    };
    let ez_res = sym_rmsd_stereo(&e_coords, &z_coords, &labels, &bonds, &stereo, 64, None).unwrap();
    assert_eq!(ez_res.status, RmsdSymmetryStatus::Exact { count: 1 });
    assert!(ez_res.rmsd_angstrom > 1.0);

    // Symmetric (E)-Cl-CH=CH-Cl: 180-deg C2 rotation swaps (0,2)<->(1,3) and DOES preserve E.
    let sym_labels = [
        node(6, false, None),
        node(6, false, None),
        node(17, false, None),
        node(17, false, None),
    ];
    let sym_bonds = [(0, 1, 2), (0, 2, 1), (1, 3, 1)];
    let sym_stereo = StereoConstraints {
        double_bonds: vec![DoubleBondConstraint {
            atom_a: 0,
            atom_b: 1,
            ref_a: Some(2),
            ref_b: Some(3),
            stereo: DoubleBondParity::E,
        }],
        ..StereoConstraints::default()
    };
    let sym_a = vec![
        Vec3::new(-0.67, 0.0, 0.0),
        Vec3::new(0.67, 0.0, 0.0),
        Vec3::new(-1.4, 1.2, 0.0),
        Vec3::new(1.4, -1.2, 0.0),
    ];
    let sym_b = vec![sym_a[1], sym_a[0], sym_a[3], sym_a[2]];
    let sym_res = sym_rmsd_stereo(
        &sym_a,
        &sym_b,
        &sym_labels,
        &sym_bonds,
        &sym_stereo,
        64,
        None,
    )
    .unwrap();
    assert_eq!(sym_res.status, RmsdSymmetryStatus::Exact { count: 2 });
    assert!(sym_res.rmsd_angstrom < 1e-12);
}

#[test]
fn symmetric_phenyl_rotation_collapses_with_exact_count_2_and_cache_hit() {
    // Chiral center 0 (with neighbors 1=O, 2=N, 3=C_ipso, implicit H) attached to a
    // para-substituted phenyl ring: 3(ipso), 4/5(ortho), 6/7(meta), 8(para), 9(F).
    // Phenyl rotation swaps (4<->5, 6<->7) while keeping chiral center 0 fixed.
    let c_arom = node(6, true, None);
    let labels = [
        node(6, false, None), // 0: chiral center
        node(8, false, None), // 1: O
        node(7, false, None), // 2: N
        c_arom,               // 3: C_ipso
        c_arom,               // 4: C_ortho1
        c_arom,               // 5: C_ortho2
        c_arom,               // 6: C_meta1
        c_arom,               // 7: C_meta2
        c_arom,               // 8: C_para
        node(9, false, None), // 9: F
    ];
    let bonds = [
        (0, 1, 1),
        (0, 2, 1),
        (0, 3, 1),
        (3, 4, 4),
        (3, 5, 4),
        (4, 6, 4),
        (5, 7, 4),
        (6, 8, 4),
        (7, 8, 4),
        (8, 9, 1),
    ];
    let stereo = StereoConstraints {
        tetrahedral_centers: vec![ChiralCenterConstraint {
            center_atom: 0,
            neighbors: vec![1, 2, 3],
            parity: StereoParity::Cw,
            implicit_hydrogen: true,
        }],
        equivalence_classes: vec![
            EquivalenceClassConstraint {
                class_id: 1,
                atom_indices: vec![4, 5],
            },
            EquivalenceClassConstraint {
                class_id: 2,
                atom_indices: vec![6, 7],
            },
        ],
        ..StereoConstraints::default()
    };

    let pose_a = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(-1.0, 1.0, 0.8),
        Vec3::new(-1.0, -1.0, 0.8),
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::new(2.2, 1.2, 0.0),
        Vec3::new(2.2, -1.2, 0.0),
        Vec3::new(3.6, 1.2, 0.0),
        Vec3::new(3.6, -1.2, 0.0),
        Vec3::new(4.3, 0.0, 0.0),
        Vec3::new(5.7, 0.0, 0.0),
    ];
    // 180-deg phenyl flip swaps 4<->5 and 6<->7.
    let pose_b = vec![
        pose_a[0], pose_a[1], pose_a[2], pose_a[3], pose_a[5], pose_a[4], pose_a[7], pose_a[6],
        pose_a[8], pose_a[9],
    ];
    assert!(direct_rmsd(&pose_a, &pose_b).unwrap() > 1.0);

    let mut cache = AutomorphismCache::new(4).unwrap();
    let first = sym_rmsd_stereo(
        &pose_a,
        &pose_b,
        &labels,
        &bonds,
        &stereo,
        64,
        Some(&mut cache),
    )
    .unwrap();
    assert_eq!(first.status, RmsdSymmetryStatus::Exact { count: 2 });
    assert!(!first.cache_hit);
    assert!(first.rmsd_angstrom < 1e-12);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 0);

    let second = sym_rmsd_stereo(
        &pose_b,
        &pose_a,
        &labels,
        &bonds,
        &stereo,
        64,
        Some(&mut cache),
    )
    .unwrap();
    assert_eq!(second.status, RmsdSymmetryStatus::Exact { count: 2 });
    assert!(second.cache_hit);
    assert!(second.rmsd_angstrom < 1e-12);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 1);
}

#[test]
fn bounded_cap_raw_fallback_and_cache_eviction_are_explicit() {
    // Carboxylate-like 4-atom symmetric Y: 0=R, 1=C, 2=O1, 3=O2 (2 automorphisms).
    let labels = [
        node(6, false, None),
        node(6, false, None),
        node(8, true, None),
        node(8, true, None),
    ];
    let bonds = [(0, 1, 1), (1, 2, 4), (1, 3, 4)];
    let stereo = StereoConstraints::default();
    let a = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::new(2.2, 1.1, 0.0),
        Vec3::new(2.2, -1.1, 0.0),
    ];
    let b = vec![a[0], a[1], a[3], a[2]];

    // Cap = 1 stops and explicitly reports Bounded { cap: 1, truncated: true }.
    let bounded = sym_rmsd_stereo(&a, &b, &labels, &bonds, &stereo, 1, None).unwrap();
    assert_eq!(
        bounded.status,
        RmsdSymmetryStatus::Bounded {
            cap: 1,
            truncated: true
        }
    );
    assert!(bounded.rmsd_angstrom > 1.0);

    // max_automorphisms = 0 explicitly selects RawFallback.
    let fallback = sym_rmsd_stereo(&a, &b, &labels, &bonds, &stereo, 0, None).unwrap();
    assert_eq!(fallback.status, RmsdSymmetryStatus::RawFallback);
    assert!((fallback.rmsd_angstrom - direct_rmsd(&a, &b).unwrap()).abs() < 1e-12);

    // Bounded LRU cache of capacity 1 deterministically evicts older keys.
    let mut tiny_cache = AutomorphismCache::new(1).unwrap();
    let _ = sym_rmsd_stereo(&a, &b, &labels, &bonds, &stereo, 64, Some(&mut tiny_cache)).unwrap();
    let other_stereo = StereoConstraints {
        equivalence_classes: vec![EquivalenceClassConstraint {
            class_id: 9,
            atom_indices: vec![2, 3],
        }],
        ..StereoConstraints::default()
    };
    let _ = sym_rmsd_stereo(
        &a,
        &b,
        &labels,
        &bonds,
        &other_stereo,
        64,
        Some(&mut tiny_cache),
    )
    .unwrap();
    assert_eq!(tiny_cache.len(), 1);
    assert_eq!(tiny_cache.evictions(), 1);
}
