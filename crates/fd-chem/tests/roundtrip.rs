//! Round-trip verifier invariants. Geometry expectations are worked out by
//! hand from the CTfile parity rule in comments, not taken from the code.

use fd_chem::gateway::parse_sdf_v2000;
use fd_chem::load_prepared_molecule;
use fd_chem::roundtrip::{
    verify_chain, AtomSnapshot, BondSnapshot, IsotopeSpec, MoleculeSnapshot, RoundTripPolicy,
    SnapshotBondOrder as B, SnapshotError, ViolationKind as V,
};
use fd_core::Vec3;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

fn atom(id: u64, el: &str, p: (f64, f64, f64)) -> AtomSnapshot {
    AtomSnapshot {
        id,
        element: el.into(),
        formal_charge: Some(0),
        isotope: IsotopeSpec::Default,
        position: Some(Vec3::new(p.0, p.1, p.2)),
    }
}

fn bond(a: u64, b: u64, order: B) -> BondSnapshot {
    BondSnapshot { a, b, order }
}

/// Centre 1 (C) with N2, O3, F4, H5 at tetrahedron vertices, and a separate
/// cis C10=C11 with F12 on 10 and Br13 on 11.
///
/// Parity by the CTfile rule: the three lowest neighbours (2,3,4) seen with
/// the highest (5) pointing away. With v2=(1,1,1), v3=(1,-1,-1), v4=(-1,1,-1)
/// the triple product v2.(v3 x v4) = +4 > 0: counter-clockwise, so parity 2.
fn base() -> MoleculeSnapshot {
    MoleculeSnapshot::new(
        vec![
            atom(1, "C", (0.0, 0.0, 0.0)),
            atom(2, "N", (1.0, 1.0, 1.0)),
            atom(3, "O", (1.0, -1.0, -1.0)),
            atom(4, "F", (-1.0, 1.0, -1.0)),
            atom(5, "H", (-1.0, -1.0, 1.0)),
            atom(10, "C", (5.0, 0.0, 0.0)),
            atom(11, "C", (6.3, 0.0, 0.0)),
            atom(12, "F", (4.5, 1.0, 0.0)),
            atom(13, "Br", (6.8, 1.0, 0.0)),
        ],
        vec![
            bond(1, 2, B::Single),
            bond(1, 3, B::Single),
            bond(1, 4, B::Single),
            bond(1, 5, B::Single),
            bond(10, 11, B::Double),
            bond(10, 12, B::Single),
            bond(11, 13, B::Single),
        ],
        BTreeMap::from([(1, 2)]),
        BTreeSet::new(),
        true,
    )
    .unwrap()
}

fn moved(m: &MoleculeSnapshot, f: impl Fn(u64, Vec3) -> Vec3) -> MoleculeSnapshot {
    let pos: Vec<Vec3> = m
        .atoms()
        .iter()
        .map(|a| f(a.id, a.position.unwrap()))
        .collect();
    m.with_positions(&pos).unwrap()
}

fn kinds(src: &MoleculeSnapshot, cand: &MoleculeSnapshot) -> Vec<V> {
    kinds_with(src, cand, &RoundTripPolicy::default())
}

fn kinds_with(src: &MoleculeSnapshot, cand: &MoleculeSnapshot, p: &RoundTripPolicy) -> Vec<V> {
    match verify_chain(&[("source", src), ("out", cand)], p) {
        Ok(_) => vec![],
        Err(v) => v.into_iter().map(|x| x.kind).collect(),
    }
}

fn rot_z(p: Vec3, deg: f64) -> Vec3 {
    let (s, c) = deg.to_radians().sin_cos();
    Vec3::new(c * p.x - s * p.y, s * p.x + c * p.y, p.z)
}

// ------------------------------------------------- stereo retained or not

#[test]
fn rigid_motion_and_small_jitter_retain_all_declared_stereo() {
    let src = base();
    let rigid = moved(&src, |_, p| rot_z(p, 77.0) + Vec3::new(10.0, -4.0, 3.0));
    let jitter = moved(&src, |id, p| {
        p + Vec3::new(0.1, -0.1, 0.05) * if id % 2 == 0 { 1.0 } else { -1.0 }
    });
    let report = verify_chain(
        &[("source", &src), ("pose", &rigid), ("jittered", &jitter)],
        &RoundTripPolicy::default(),
    )
    .expect("stereo is retained");
    assert_eq!(report.stages_compared, 2);
    assert_eq!(report.atoms_checked, 18);
    assert!(report.tetrahedral_centers_checked >= 1 && report.double_bonds_checked >= 1);
    assert!(report.skipped.is_empty(), "{:?}", report.skipped);
}

#[test]
fn inverted_and_swapped_centres_and_flipped_double_bonds_are_found_separately() {
    let src = base();
    // Mirror image: the centre inverts; cis/trans of the double bond is unchanged.
    let mirror = moved(&src, |_, p| Vec3::new(-p.x, p.y, p.z));
    assert_eq!(
        kinds(&src, &mirror),
        vec![
            V::ChiralityInverted { id: 1 },
            // The copied declaration (parity 2) now also contradicts the geometry.
            V::DeclaredParityDisagreesWithGeometry {
                id: 1,
                declared: 2,
                derived: 1
            }
        ]
    );
    // Exchanging two substituents' positions is the same inversion.
    let swapped = moved(&src, |id, p| match id {
        2 => Vec3::new(1.0, -1.0, -1.0),
        3 => Vec3::new(1.0, 1.0, 1.0),
        _ => p,
    });
    assert_eq!(
        kinds(&src, &swapped),
        vec![
            V::ChiralityInverted { id: 1 },
            // The copied declaration (parity 2) now also contradicts the geometry.
            V::DeclaredParityDisagreesWithGeometry {
                id: 1,
                declared: 2,
                derived: 1
            }
        ]
    );
    // Bromine moved across the double bond: cis becomes trans, centre untouched.
    let flipped = moved(&src, |id, p| {
        if id == 13 {
            Vec3::new(p.x, -1.0, 0.0)
        } else {
            p
        }
    });
    assert_eq!(
        kinds(&src, &flipped),
        vec![V::DoubleBondGeometryChanged { a: 10, b: 11 }]
    );
}

#[test]
fn declared_parity_must_agree_with_geometry_and_across_stages() {
    // Same geometry declared as parity 1: the source contradicts its own coordinates.
    let mut atoms = base().atoms().to_vec();
    atoms[0].position = Some(Vec3::ZERO);
    let wrong = MoleculeSnapshot::new(
        atoms,
        base().bonds().to_vec(),
        BTreeMap::from([(1, 1)]),
        BTreeSet::new(),
        true,
    )
    .unwrap();
    let err = verify_chain(&[("source", &wrong)], &RoundTripPolicy::default()).unwrap_err();
    assert_eq!(
        err[0].kind,
        V::DeclaredParityDisagreesWithGeometry {
            id: 1,
            declared: 1,
            derived: 2
        }
    );
    assert_eq!(err[0].stage, "source");
    let lax = RoundTripPolicy {
        require_declared_parity_matches_geometry: false,
        ..Default::default()
    };
    assert!(verify_chain(&[("source", &wrong)], &lax).is_ok());

    // An output that declares a different parity than the source is a violation,
    // and one that declares nothing while others do is too.
    let src = base();
    let out_parity = |p: Option<u8>| {
        MoleculeSnapshot::new(
            src.atoms().to_vec(),
            src.bonds().to_vec(),
            p.map(|v| BTreeMap::from([(1, v)])).unwrap_or_default(),
            BTreeSet::new(),
            true,
        )
        .unwrap()
    };
    assert!(kinds(&src, &out_parity(Some(2))).is_empty());
    assert!(
        kinds(&src, &out_parity(None)).is_empty(),
        "no declarations at all is not a contradiction"
    );
    let k = kinds(&src, &out_parity(Some(1)));
    assert!(k.contains(&V::DeclaredParityChanged {
        id: 1,
        expected: 2,
        actual: Some(1)
    }));
    assert!(k.contains(&V::DeclaredParityDisagreesWithGeometry {
        id: 1,
        declared: 1,
        derived: 2
    }));
}

#[test]
fn lost_geometry_is_a_violation_but_unmeasurable_stereo_is_reported_as_skipped() {
    let src = base();
    // Centre flattened into a plane: determinate in the source, not afterwards.
    let flat = moved(
        &src,
        |id, p| if id == 1 { Vec3::new(1.0, 0.0, 0.0) } else { p },
    );
    assert!(kinds(&src, &flat).contains(&V::ChiralityLost { id: 1 }));
    // Stage without coordinates (for example built from SMILES-derived data).
    let no_coords = MoleculeSnapshot::new(
        src.atoms()
            .iter()
            .map(|a| AtomSnapshot {
                position: None,
                ..a.clone()
            })
            .collect(),
        src.bonds().to_vec(),
        BTreeMap::new(),
        BTreeSet::new(),
        true,
    )
    .unwrap();
    let k = kinds(&src, &no_coords);
    assert!(
        k.contains(&V::MissingCoordinates { id: 1 })
            && k.contains(&V::MissingCoordinates { id: 10 })
    );

    // When the source cannot be measured the checks are skipped, loudly.
    let report = verify_chain(
        &[("source", &no_coords), ("out", &no_coords)],
        &RoundTripPolicy::default(),
    );
    assert!(report.is_ok());
    let planar_src = moved(
        &src,
        |id, p| if id == 1 { Vec3::new(1.0, 0.0, 0.0) } else { p },
    );
    let r = verify_chain(
        &[("source", &planar_src), ("out", &planar_src)],
        &RoundTripPolicy::default(),
    )
    .unwrap();
    assert_eq!(r.tetrahedral_centers_checked, 0);
    assert!(r
        .skipped
        .iter()
        .any(|s| s.what == "atom 1" && s.reason.contains("planar")));

    // 2D and "either" declarations are skipped with their reason, never passed.
    let two_d = MoleculeSnapshot::new(
        src.atoms().to_vec(),
        src.bonds().to_vec(),
        BTreeMap::from([(1, 2), (2, 3)]),
        BTreeSet::from([(10, 11)]),
        false,
    )
    .unwrap();
    let r = verify_chain(
        &[("source", &two_d), ("out", &two_d)],
        &RoundTripPolicy::default(),
    )
    .unwrap();
    let reasons: Vec<_> = r
        .skipped
        .iter()
        .map(|s| (s.what.as_str(), s.reason))
        .collect();
    assert!(reasons
        .iter()
        .any(|(w, why)| *w == "atom 1" && why.contains("2D")));
    assert!(reasons
        .iter()
        .any(|(w, why)| *w == "atom 2" && why.contains("either")));
    assert!(reasons
        .iter()
        .any(|(w, why)| *w == "bond 10-11" && why.contains("either")));
    assert_eq!(
        (r.tetrahedral_centers_checked, r.double_bonds_checked),
        (0, 0)
    );
}

// --------------------------------------------- identity, order, conservation

#[test]
fn dropped_added_and_reordered_atoms_are_rejected() {
    let src = base();
    let without = |drop: u64| {
        MoleculeSnapshot::new(
            src.atoms()
                .iter()
                .filter(|a| a.id != drop)
                .cloned()
                .collect(),
            src.bonds()
                .iter()
                .filter(|b| b.a != drop && b.b != drop)
                .copied()
                .collect(),
            BTreeMap::new(),
            BTreeSet::new(),
            true,
        )
        .unwrap()
    };
    let k = kinds(&src, &without(4));
    assert!(k.contains(&V::HeavyAtomDropped {
        id: 4,
        element: "F".into()
    }));
    assert!(!k.iter().any(|v| matches!(v, V::ChiralityInverted { .. })));
    // The dropped neighbour makes the centre unmeasurable: that is reported, not passed.
    let report = verify_chain(
        &[("source", &src), ("out", &without(4))],
        &RoundTripPolicy::default(),
    );
    assert!(report.is_err());

    // A hydrogen may not vanish silently; with the policy flag it may, and the
    // stereo that depended on it is then skipped rather than assumed.
    assert!(kinds(&src, &without(5)).contains(&V::HydrogenRemoved { id: 5 }));
    let allow = RoundTripPolicy {
        allow_hydrogen_changes: true,
        ..Default::default()
    };
    assert!(!kinds_with(&src, &without(5), &allow).contains(&V::HydrogenRemoved { id: 5 }));

    // A new heavy atom is rejected even though nothing was lost.
    let mut atoms = src.atoms().to_vec();
    atoms.push(atom(99, "C", (9.0, 9.0, 9.0)));
    let added = MoleculeSnapshot::new(
        atoms,
        src.bonds().to_vec(),
        BTreeMap::new(),
        BTreeSet::new(),
        true,
    )
    .unwrap();
    assert_eq!(
        kinds(&src, &added),
        vec![V::HeavyAtomAdded {
            id: 99,
            element: "C".into()
        }]
    );
    let mut atoms = src.atoms().to_vec();
    atoms.push(atom(98, "H", (9.0, 9.0, 9.0)));
    let h = MoleculeSnapshot::new(
        atoms,
        src.bonds().to_vec(),
        BTreeMap::new(),
        BTreeSet::new(),
        true,
    )
    .unwrap();
    assert_eq!(kinds(&src, &h), vec![V::HydrogenAdded { id: 98 }]);

    // Same atoms, same coordinates per id, different order: serials reordered.
    let mut atoms = src.atoms().to_vec();
    atoms.swap(7, 8);
    let reordered = MoleculeSnapshot::new(
        atoms,
        src.bonds().to_vec(),
        BTreeMap::new(),
        BTreeSet::new(),
        true,
    )
    .unwrap();
    assert_eq!(
        kinds(&src, &reordered),
        vec![V::SerialReordered {
            position: 7,
            expected: 12,
            actual: 13
        }]
    );
}

#[test]
fn element_charge_and_isotope_changes_are_each_reported_once() {
    let src = base();
    let edit = |f: &dyn Fn(&mut AtomSnapshot)| {
        let mut atoms = src.atoms().to_vec();
        f(&mut atoms[1]);
        MoleculeSnapshot::new(
            atoms,
            src.bonds().to_vec(),
            BTreeMap::new(),
            BTreeSet::new(),
            true,
        )
        .unwrap()
    };
    assert_eq!(
        kinds(&src, &edit(&|a| a.element = "P".into())),
        vec![V::ElementChanged {
            id: 2,
            expected: "N".into(),
            actual: "P".into()
        }]
    );
    assert_eq!(
        kinds(&src, &edit(&|a| a.formal_charge = Some(1))),
        vec![V::FormalChargeChanged {
            id: 2,
            expected: Some(0),
            actual: Some(1)
        }]
    );
    assert_eq!(
        kinds(&src, &edit(&|a| a.isotope = IsotopeSpec::MassNumber(15))),
        vec![V::IsotopeChanged {
            id: 2,
            expected: IsotopeSpec::Default,
            actual: IsotopeSpec::MassNumber(15)
        }]
    );
    // An undeclared charge is not a declared zero unless the policy says so.
    let undeclared = edit(&|a| a.formal_charge = None);
    assert_eq!(
        kinds(&src, &undeclared),
        vec![V::FormalChargeChanged {
            id: 2,
            expected: Some(0),
            actual: None
        }]
    );
    let lenient = RoundTripPolicy {
        undeclared_formal_charge_equals_zero: true,
        ..Default::default()
    };
    assert!(kinds_with(&src, &undeclared, &lenient).is_empty());
    // A raw mass difference never equals a mass number.
    let with_diff = {
        let mut atoms = src.atoms().to_vec();
        atoms[1].isotope = IsotopeSpec::MassDifference(1);
        MoleculeSnapshot::new(
            atoms,
            src.bonds().to_vec(),
            BTreeMap::new(),
            BTreeSet::new(),
            true,
        )
        .unwrap()
    };
    let with_number = edit(&|a| a.isotope = IsotopeSpec::MassNumber(15));
    assert_eq!(kinds(&with_diff, &with_number).len(), 1);
}

#[test]
fn bond_graph_changes_are_reported_and_order_check_is_optional() {
    let src = base();
    let with_bonds = |bonds: Vec<BondSnapshot>| {
        MoleculeSnapshot::new(
            src.atoms().to_vec(),
            bonds,
            BTreeMap::new(),
            BTreeSet::new(),
            true,
        )
        .unwrap()
    };
    let mut b = src.bonds().to_vec();
    let removed = b.remove(1);
    assert_eq!(
        kinds(&src, &with_bonds(b.clone())),
        vec![V::BondMissing {
            a: removed.a,
            b: removed.b
        }]
    );
    b.insert(1, removed);
    b[4].order = B::Single; // C10=C11 written as single
    assert_eq!(
        kinds(&src, &with_bonds(b.clone())),
        vec![V::BondOrderChanged { a: 10, b: 11 }]
    );
    let ignore = RoundTripPolicy {
        compare_bond_orders: false,
        ..Default::default()
    };
    assert!(kinds_with(&src, &with_bonds(b), &ignore).is_empty());
    let mut b = src.bonds().to_vec();
    b.push(bond(2, 3, B::Single));
    assert_eq!(
        kinds(&src, &with_bonds(b)),
        vec![V::BondAdded { a: 2, b: 3 }]
    );
}

#[test]
fn malformed_snapshots_and_id_remaps_are_rejected() {
    let src = base();
    let mut atoms = src.atoms().to_vec();
    atoms.push(atom(2, "C", (0.0, 0.0, 0.0)));
    assert_eq!(
        MoleculeSnapshot::new(atoms, vec![], BTreeMap::new(), BTreeSet::new(), true).unwrap_err(),
        SnapshotError::DuplicateAtomId(2)
    );
    assert!(MoleculeSnapshot::new(
        src.atoms().to_vec(),
        vec![bond(1, 77, B::Single)],
        BTreeMap::new(),
        BTreeSet::new(),
        true
    )
    .is_err());
    assert!(MoleculeSnapshot::new(
        src.atoms().to_vec(),
        vec![bond(1, 1, B::Single)],
        BTreeMap::new(),
        BTreeSet::new(),
        true
    )
    .is_err());
    assert!(MoleculeSnapshot::new(
        src.atoms().to_vec(),
        vec![bond(1, 2, B::Single), bond(2, 1, B::Double)],
        BTreeMap::new(),
        BTreeSet::new(),
        true
    )
    .is_err());
    assert!(MoleculeSnapshot::new(
        src.atoms().to_vec(),
        vec![],
        BTreeMap::from([(1, 4)]),
        BTreeSet::new(),
        true
    )
    .is_err());
    assert!(src.with_positions(&[Vec3::ZERO]).is_err());
    let mut p: Vec<Vec3> = src.atoms().iter().map(|a| a.position.unwrap()).collect();
    p[3].x = f64::NAN;
    assert_eq!(
        src.with_positions(&p).unwrap_err(),
        SnapshotError::NonFinitePosition(4)
    );

    // A renumbering must cover every atom once; a valid one keeps verification
    // meaningful because the map is explicit.
    let shift: BTreeMap<u64, u64> = src.atoms().iter().map(|a| (a.id, a.id + 100)).collect();
    let renumbered = src.remap_ids(&shift).unwrap();
    assert_eq!(renumbered.atoms()[0].id, 101);
    assert!(kinds(&src.remap_ids(&shift).unwrap(), &renumbered).is_empty());

    // Swapping two neighbor IDs induces an odd neighbor permutation and must flip
    // CTfile declared parity so the remapped snapshot remains self-consistent.
    let mut swap23: BTreeMap<u64, u64> = src.atoms().iter().map(|a| (a.id, a.id)).collect();
    swap23.insert(2, 3);
    swap23.insert(3, 2);
    let swapped = src.remap_ids(&swap23).unwrap();
    assert!(kinds(&swapped, &swapped).is_empty());
    let mut collide = shift.clone();
    collide.insert(2, 101);
    assert_eq!(
        src.remap_ids(&collide).unwrap_err(),
        SnapshotError::InvalidRemap
    );
    collide.remove(&2);
    assert_eq!(
        src.remap_ids(&collide).unwrap_err(),
        SnapshotError::InvalidRemap
    );
}

// --------------------------------------------------------------- adapters

const SDF: &str = "chiral\n     RDKit          3D\n\n  5  4  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  2  0  0  0  0  0  0  0  0  0\n    1.0000    1.0000    1.0000 N   0  0  0  0  0  0  0  0  0  0  0  0\n    1.0000   -1.0000   -1.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n   -1.0000    1.0000   -1.0000 F   0  0  0  0  0  0  0  0  0  0  0  0\n   -1.0000   -1.0000    1.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0\n  1  3  1  0\n  1  4  1  0\n  1  5  1  0\nM  CHG  1   2   1\nM  ISO  1   4  19\nM  END\n$$$$\n";

#[test]
fn sdf_record_snapshot_keeps_ids_charges_isotopes_and_declared_parity() {
    let doc = parse_sdf_v2000(SDF.as_bytes()).expect("sdf");
    let snap = MoleculeSnapshot::from_sdf_record(&doc.records[0]).unwrap();
    let ids: Vec<u64> = snap.atoms().iter().map(|a| a.id).collect();
    assert_eq!(ids, [1, 2, 3, 4, 5]);
    assert_eq!(snap.atoms()[1].formal_charge, Some(1));
    assert_eq!(snap.atoms()[0].formal_charge, Some(0));
    assert_eq!(snap.atoms()[3].isotope, IsotopeSpec::MassNumber(19));
    assert_eq!(snap.atoms()[2].isotope, IsotopeSpec::Default);
    // Parity 2 written in the atom block agrees with the tetrahedral geometry above.
    let moved_out = moved(&snap, |_, p| rot_z(p, 33.0) + Vec3::new(1.0, 2.0, 3.0));
    let report = verify_chain(
        &[("sdf", &snap), ("pose", &moved_out)],
        &RoundTripPolicy::default(),
    )
    .unwrap();
    assert_eq!(report.tetrahedral_centers_checked, 1);
    // The mirror image contradicts both the geometry-derived and the declared parity.
    let mirror = moved(&snap, |_, p| Vec3::new(-p.x, p.y, p.z));
    assert_eq!(
        kinds(&snap, &mirror),
        vec![
            V::ChiralityInverted { id: 1 },
            // The copied declaration (parity 2) now also contradicts the geometry.
            V::DeclaredParityDisagreesWithGeometry {
                id: 1,
                declared: 2,
                derived: 1
            }
        ]
    );
    // Changing the isotope in the output is caught through the adapter too.
    let mut atoms = snap.atoms().to_vec();
    atoms[3].isotope = IsotopeSpec::Default;
    let lost = MoleculeSnapshot::new(
        atoms,
        snap.bonds().to_vec(),
        BTreeMap::from([(1, 2)]),
        BTreeSet::new(),
        true,
    )
    .unwrap();
    assert_eq!(kinds(&snap, &lost).len(), 1);
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

#[test]
fn prepared_molecule_snapshot_keeps_pdbqt_serials_and_declared_chemistry() {
    let mol = load_prepared_molecule(&fixture("rigid_ligand.fdmol")).unwrap();
    let snap = MoleculeSnapshot::from_prepared(&mol).unwrap();
    assert_eq!(snap.atoms().len(), mol.atoms.len());
    for (s, a) in snap.atoms().iter().zip(&mol.atoms) {
        assert_eq!(
            s.id,
            u64::from(a.raw.serial),
            "ids are the input serials in input order"
        );
    }
    // Fixture README: isotope 13 on serial 10, explicit formal charge 0 on serial 15,
    // everything else undeclared.
    let by_id = |id: u64| snap.atoms().iter().find(|a| a.id == id).unwrap();
    assert_eq!(by_id(10).isotope, IsotopeSpec::MassNumber(13));
    assert_eq!(by_id(15).formal_charge, Some(0));
    assert_eq!(by_id(12).formal_charge, None);
    assert_eq!(by_id(12).isotope, IsotopeSpec::Default);

    // A pose written from the same molecule (rotated and translated) round-trips.
    let pose = moved(&snap, |_, p| rot_z(p, 41.0) + Vec3::new(3.0, -2.0, 7.5));
    verify_chain(
        &[("prepared", &snap), ("pose", &pose)],
        &RoundTripPolicy::default(),
    )
    .unwrap();
    // Serial 18 dropped from the output is a dropped heavy atom (N_DA in the fixture).
    let mut atoms = snap.atoms().to_vec();
    atoms.retain(|a| a.id != 18);
    let bonds: Vec<_> = snap
        .bonds()
        .iter()
        .copied()
        .filter(|b| b.a != 18 && b.b != 18)
        .collect();
    let dropped =
        MoleculeSnapshot::new(atoms, bonds, BTreeMap::new(), BTreeSet::new(), true).unwrap();
    assert!(kinds(&snap, &dropped)
        .iter()
        .any(|k| matches!(k, V::HeavyAtomDropped { id: 18, .. })));
}
