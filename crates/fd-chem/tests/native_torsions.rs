use fd_chem::gateway::{
    AtomId, NativeLigandError, NativeLigandRejection, NativeTorsionError, NativeTorsions,
    SdfVersion, ValidatedChemicalState, NATIVE_TORSION_POLICY_ID,
};
use fd_chem::native_ligand::{
    prepare_sdf_ligand, HydrogenAddition, NativeAtomId, NativeLigandOptions,
    NativeLigandPreparation, NativeProfile,
};
use fd_core::{EvalError, MolecularKinematics, Pose, Vec3};
use std::collections::BTreeSet;
use std::fmt::Write;

type Edge = (usize, usize, usize);

#[derive(Clone, Copy)]
struct Atom {
    symbol: &'static str,
    pos: Vec3,
    charge: i8,
    valence: usize,
}

fn heavy(symbol: &'static str, index: usize) -> Atom {
    Atom {
        symbol,
        pos: Vec3::new(
            index as f64 * 1.4 + 0.0123456789012345,
            (index % 2) as f64,
            -0.0,
        ),
        charge: 0,
        valence: match symbol {
            "C" => 4,
            "N" => 3,
            "O" | "S" => 2,
            "F" => 1,
            _ => unreachable!(),
        },
    }
}

fn explicit_h(mut atoms: Vec<Atom>, mut bonds: Vec<Edge>) -> (Vec<Atom>, Vec<Edge>) {
    let mut used = vec![0; atoms.len()];
    for &(a, b, order) in &bonds {
        used[a] += order;
        used[b] += order;
    }
    for (parent, used) in used.into_iter().enumerate() {
        for h in 0..atoms[parent].valence - used {
            let index = atoms.len();
            atoms.push(Atom {
                symbol: "H",
                pos: atoms[parent].pos + Vec3::new(-0.034, h as f64 * 0.52 - 0.48, 1.04),
                charge: 0,
                valence: 1,
            });
            bonds.push((parent, index, 1));
        }
    }
    (atoms, bonds)
}

fn alkane(carbons: usize) -> (Vec<Atom>, Vec<Edge>) {
    explicit_h(
        (0..carbons).map(|i| heavy("C", i)).collect(),
        (1..carbons).map(|i| (i - 1, i, 1)).collect(),
    )
}

fn sdf(atoms: &[Atom], bonds: &[Edge]) -> String {
    let mut text = format!(
        "synthetic torsions\n     FerrumDock     3D\n\n  0  0  0  0  0  0            999 V3000\nM  V30 BEGIN CTAB\nM  V30 COUNTS {} {} 0 0 0\nM  V30 BEGIN ATOM\n",
        atoms.len(),
        bonds.len(),
    );
    for (i, atom) in atoms.iter().enumerate() {
        writeln!(
            text,
            "M  V30 {} {} {} {} {} 0 CHG={}",
            i + 1,
            atom.symbol,
            atom.pos.x,
            atom.pos.y,
            atom.pos.z,
            atom.charge
        )
        .unwrap();
    }
    text.push_str("M  V30 END ATOM\nM  V30 BEGIN BOND\n");
    for (i, &(a, b, order)) in bonds.iter().enumerate() {
        writeln!(text, "M  V30 {} {order} {} {}", i + 1, a + 1, b + 1).unwrap();
    }
    text.push_str("M  V30 END BOND\nM  V30 END CTAB\nM  END\n$$$$\n");
    text
}

fn admit(atoms: &[Atom], bonds: &[Edge]) -> Result<ValidatedChemicalState, NativeLigandError> {
    ValidatedChemicalState::from_sdf(sdf(atoms, bonds).as_bytes(), SdfVersion::V3000, 1)
}

fn geometry(atoms: &[Atom], bonds: &[Edge]) -> NativeTorsions {
    NativeTorsions::from_state(&admit(atoms, bonds).unwrap()).unwrap()
}

fn prepare_explicit(atoms: &[Atom], bonds: &[Edge]) -> NativeLigandPreparation {
    prepare_sdf_ligand(
        sdf(atoms, bonds).as_bytes(),
        SdfVersion::V3000,
        NativeLigandOptions {
            profile: NativeProfile::FerrumS0,
            hydrogen_addition: HydrogenAddition::ExplicitOnly,
        },
    )
    .unwrap()
}

fn joint_bonds(
    kinematics: &MolecularKinematics,
    atom_id: impl Fn(usize) -> AtomId,
) -> BTreeSet<[AtomId; 2]> {
    kinematics
        .joints()
        .iter()
        .map(|joint| {
            let mut endpoints = [atom_id(joint.parent_atom), atom_id(joint.child_atom)];
            endpoints.sort_unstable();
            endpoints
        })
        .collect()
}

fn prepared_joint_bonds(preparation: &NativeLigandPreparation) -> BTreeSet<[AtomId; 2]> {
    let prepared = preparation.prepared();
    joint_bonds(prepared.kinematics(), |index| {
        let NativeAtomId::Source(id) = prepared.atoms()[index].id else {
            panic!("the explicit fixture supplies every atom");
        };
        id
    })
}

fn rotors(geometry: &NativeTorsions) -> Vec<(usize, usize)> {
    geometry
        .kinematics()
        .joints()
        .iter()
        .map(|joint| (joint.parent_atom, joint.child_atom))
        .collect()
}

fn bits(v: Vec3) -> [u64; 3] {
    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
}

#[test]
fn terminal_heavy_atoms_and_hydrogens_stay_rigid() {
    let (atoms, bonds) = alkane(3);
    let tree = geometry(&atoms, &bonds);
    assert_eq!(tree.active_torsion_count(), 0);
    assert_eq!(
        tree.root_atom_indices(),
        (0..atoms.len()).collect::<Vec<_>>()
    );

    let (atoms, bonds) = alkane(4);
    let tree = geometry(&atoms, &bonds);
    assert_eq!(rotors(&tree), [(1, 2)]);
    assert_eq!(tree.active_torsion_count(), 1);
    assert_eq!(tree.reported_torsdof(), None);
    assert_eq!(tree.effective_torsions(), None);

    // The charged nitrogen rotates if internal and remains rigid if terminal.
    let mut ammonium = heavy("N", 2);
    ammonium.charge = 1;
    ammonium.valence = 4;
    let carbons = || (0..5).map(|i| heavy("C", i)).collect::<Vec<_>>();
    let mut internal = carbons();
    internal[2] = ammonium;
    let (atoms, bonds) = explicit_h(internal, (1..5).map(|i| (i - 1, i, 1)).collect());
    assert_eq!(rotors(&geometry(&atoms, &bonds)), [(1, 2), (2, 3)]);

    let (atoms, bonds) = explicit_h(
        vec![carbons()[0], carbons()[1], ammonium],
        vec![(0, 1, 1), (1, 2, 1)],
    );
    assert!(rotors(&geometry(&atoms, &bonds)).is_empty());
}

#[test]
fn triple_bond_neighbors_and_terminal_polar_hydrogens_stay_rigid() {
    // Hex-3-yne: the two single bonds incident to the triple-bond atoms do
    // not add redundant coaxial joints. Terminal single bonds stay rigid by
    // the existing heavy-substituent rule.
    let (atoms, bonds) = explicit_h(
        (0..6).map(|i| heavy("C", i)).collect(),
        vec![(0, 1, 1), (1, 2, 1), (2, 3, 3), (3, 4, 1), (4, 5, 1)],
    );
    assert_eq!(rotors(&geometry(&atoms, &bonds)), []);

    // The same rule leaves ordinary internal rotors active outside those
    // immediate triple-bond neighbors.
    let (atoms, bonds) = explicit_h(
        (0..8).map(|i| heavy("C", i)).collect(),
        vec![
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 4, 3),
            (4, 5, 1),
            (5, 6, 1),
            (6, 7, 1),
        ],
    );
    assert_eq!(rotors(&geometry(&atoms, &bonds)), [(1, 2), (5, 6)]);

    for terminal in ["O", "S", "N"] {
        let (atoms, bonds) = explicit_h(
            vec![
                heavy("C", 0),
                heavy("C", 1),
                heavy("C", 2),
                heavy(terminal, 3),
            ],
            vec![(0, 1, 1), (1, 2, 1), (2, 3, 1)],
        );
        assert_eq!(
            rotors(&geometry(&atoms, &bonds)),
            [(1, 2)],
            "terminal {terminal}"
        );
    }
}

#[test]
fn prepared_propionitrile_has_zero_torsions() {
    let mut atoms = vec![heavy("C", 0), heavy("C", 1), heavy("C", 2), heavy("N", 3)];
    for (atom, position) in atoms.iter_mut().zip([
        Vec3::new(0.0, 1.4, 0.0),
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(1.96, 0.0, 0.0),
        Vec3::new(3.12, 0.0, 0.0),
    ]) {
        atom.pos = position;
    }
    let (atoms, bonds) = explicit_h(atoms, vec![(0, 1, 1), (1, 2, 1), (2, 3, 3)]);
    let preparation = prepare_explicit(&atoms, &bonds);
    let torsions = preparation.prepared().torsions();
    assert_eq!(torsions.active, 0);
    assert_eq!(torsions.torsdof, 0);
    assert_eq!(torsions.vina_effective, 0.0);
    assert!(prepared_joint_bonds(&preparation).is_empty());
}

fn oct_4_yne() -> (Vec<Atom>, Vec<Edge>) {
    let mut atoms: Vec<_> = (0..8).map(|i| heavy("C", i)).collect();
    for atom in &mut atoms[2..=5] {
        atom.pos.y = 0.0;
    }
    explicit_h(
        atoms,
        (0..7)
            .map(|i| (i, i + 1, if i == 3 { 3 } else { 1 }))
            .collect(),
    )
}

#[test]
fn prepared_alkyne_excludes_the_bonds_next_to_the_triple_bond() {
    let (atoms, bonds) = oct_4_yne();
    assert_eq!(
        prepared_joint_bonds(&prepare_explicit(&atoms, &bonds)),
        BTreeSet::from([[AtomId(2), AtomId(3)], [AtomId(6), AtomId(7)]])
    );
}

#[test]
fn prepared_and_a04_joint_bonds_agree_on_shared_cases() {
    let cyclohexane = (0..6)
        .map(|i| {
            let mut atom = heavy("C", i);
            let angle = i as f64 * std::f64::consts::FRAC_PI_3;
            atom.pos = Vec3::new(1.5 * angle.cos(), 1.5 * angle.sin(), 0.0);
            atom
        })
        .collect();
    let mut amide: Vec<_> = ["C", "C", "C", "C", "O", "N"]
        .into_iter()
        .enumerate()
        .map(|(i, symbol)| heavy(symbol, i))
        .collect();
    amide[5].pos = amide[3].pos + Vec3::new(-0.35, 1.33, 0.3);
    let cases = [
        ("pentane", alkane(5)),
        (
            "cyclohexane",
            explicit_h(cyclohexane, (0..6).map(|i| (i, (i + 1) % 6, 1)).collect()),
        ),
        (
            "butanamide",
            explicit_h(
                amide,
                vec![(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 2), (3, 5, 1)],
            ),
        ),
        ("oct-4-yne", oct_4_yne()),
    ];
    for (name, (atoms, bonds)) in cases {
        let a04 = geometry(&atoms, &bonds);
        let preparation = prepare_explicit(&atoms, &bonds);
        assert_eq!(
            prepared_joint_bonds(&preparation),
            joint_bonds(a04.kinematics(), |index| a04.atom_ids()[index]),
            "{name}"
        );
    }
}

#[test]
fn declared_amide_and_thioamide_bonds_do_not_rotate() {
    for chalcogen in ["O", "S"] {
        let (atoms, mut bonds) = explicit_h(
            ["C", "C", "C", chalcogen, "N", "F", "F"]
                .into_iter()
                .enumerate()
                .map(|(i, symbol)| heavy(symbol, i))
                .collect(),
            vec![
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 2),
                (4, 2, 1),
                (4, 5, 1),
                (4, 6, 1),
            ],
        );
        assert_eq!(rotors(&geometry(&atoms, &bonds)), [(1, 2)]);
        for (a, b, _) in &mut bonds {
            std::mem::swap(a, b);
        }
        assert_eq!(rotors(&geometry(&atoms, &bonds)), [(1, 2)]);
    }
}

#[test]
fn bridges_flanked_by_declared_multiple_bonds_stay_rigid() {
    for (orders, expected) in [
        ([2, 1, 2], &[][..]),
        ([3, 1, 3], &[]),
        ([2, 1, 1], &[(1, 2)]),
    ] {
        let (atoms, bonds) = explicit_h(
            (0..4).map(|i| heavy("C", i)).collect(),
            orders
                .into_iter()
                .enumerate()
                .map(|(i, order)| (i, i + 1, order))
                .collect(),
        );
        assert_eq!(rotors(&geometry(&atoms, &bonds)), expected);
    }
}

#[test]
fn ring_bonds_stay_rigid_and_admission_guards_polycycles() {
    let ring = |n, edges| explicit_h((0..n).map(|i| heavy("C", i)).collect(), edges);
    let (atoms, bonds) = ring(6, (0..6).map(|i| (i, (i + 1) % 6, 1)).collect());
    assert!(rotors(&geometry(&atoms, &bonds)).is_empty());

    // The admission stereo gate cannot resolve the locally distinct ring
    // substituents at these shared vertices.
    let fused = [(0, 1), (1, 2), (2, 0), (1, 3), (3, 2)];
    let spiro = [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)];
    let bridged = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 2)];
    for (n, edges) in [(4, &fused[..]), (5, &spiro[..]), (5, &bridged[..])] {
        let (atoms, bonds) = ring(n, edges.iter().map(|&(a, b)| (a, b, 1)).collect());
        assert!(matches!(
            admit(&atoms, &bonds),
            Err(NativeLigandError::Rejected {
                reason: NativeLigandRejection::PotentialTetrahedralStereo { .. },
                ..
            })
        ));
    }
}

#[test]
fn nested_rotation_preserves_reference_and_covalent_geometry() {
    let (atoms, bonds) = alkane(5);
    let state = admit(&atoms, &bonds).unwrap();
    let tree = NativeTorsions::from_state(&state).unwrap();
    assert_eq!(tree.policy_id(), NATIVE_TORSION_POLICY_ID);
    assert_eq!(tree.source_state_id(), state.as_state().state_id);
    assert_eq!(
        tree.atom_ids(),
        (1..=atoms.len()).map(AtomId).collect::<Vec<_>>()
    );
    assert_eq!(rotors(&tree), [(1, 2), (2, 3)]);
    let kinematics = tree.kinematics();
    let reference = kinematics.reference_coords();
    assert_eq!(
        reference.iter().copied().map(bits).collect::<Vec<_>>(),
        atoms.iter().map(|atom| bits(atom.pos)).collect::<Vec<_>>()
    );
    assert_eq!(kinematics.pivot_ref(), (atoms[0].pos + atoms[1].pos) * 0.5);

    let check = |a: usize, b: usize, moved: &[Vec3]| {
        let before = (reference[a] - reference[b]).norm();
        let after = (moved[a] - moved[b]).norm();
        assert!(
            (before - after).abs() < 1e-12,
            "pair ({a}, {b}): {before} → {after}"
        );
    };
    let mut pose = Pose::identity(2);
    let mut moved = vec![Vec3::ZERO; atoms.len()];
    kinematics.apply_pose(&pose, &mut moved).unwrap();
    for (&observed, &expected) in moved.iter().zip(reference) {
        assert_eq!(bits(observed), bits(expected));
    }

    let [outer, inner] = kinematics.joints() else {
        unreachable!()
    };
    for &atom in &inner.moving_atoms {
        assert!(outer.moving_atoms.contains(&atom));
    }
    for &(parent, h, _) in bonds.iter().filter(|&&(_, h, _)| atoms[h].symbol == "H") {
        for joint in [outer, inner] {
            assert_eq!(
                joint.moving_atoms.contains(&parent),
                joint.moving_atoms.contains(&h)
            );
        }
    }
    assert_eq!(
        tree.root_atom_indices().len() + outer.moving_atoms.len(),
        atoms.len()
    );
    pose.torsions = vec![0.38, -0.91];
    kinematics.apply_pose(&pose, &mut moved).unwrap();
    let mut sequential = vec![Vec3::ZERO; atoms.len()];
    kinematics
        .apply_pose_reference(&pose, &mut sequential)
        .unwrap();
    for (&observed, expected) in moved.iter().zip(sequential) {
        assert!((observed - expected).norm() < 1e-12);
    }
    for &root in tree.root_atom_indices() {
        assert_eq!(bits(moved[root]), bits(reference[root]));
    }
    assert!((moved[4] - reference[4]).norm() > 0.1);
    for &(a, b, _) in &bonds {
        check(a, b, &moved);
        // Preserving both bond lengths and each 1–3 distance preserves
        // the corresponding bond angle, including explicit hydrogens.
        for &(c, d, _) in &bonds {
            if c == a {
                check(b, d, &moved);
            }
            if d == a {
                check(b, c, &moved);
            }
            if c == b {
                check(a, d, &moved);
            }
            if d == b {
                check(a, c, &moved);
            }
        }
    }
}

#[test]
fn reordering_keeps_the_mapped_rotor_set_and_siblings_are_disjoint() {
    let (atoms, mut bonds) = alkane(5);
    let original = geometry(&atoms, &bonds);
    let permutation = [2, 3, 0, 4, 1]
        .into_iter()
        .chain(5..atoms.len())
        .collect::<Vec<_>>();
    let reordered: Vec<_> = permutation.iter().map(|&i| atoms[i]).collect();
    let mut inverse = vec![0; atoms.len()];
    for (i, &j) in permutation.iter().enumerate() {
        inverse[j] = i;
    }
    for (a, b, _) in &mut bonds {
        (*a, *b) = (inverse[*b], inverse[*a]);
    }
    let tree = geometry(&reordered, &bonds);
    assert_eq!(rotors(&tree), [(0, 1), (0, 4)]);
    let [first, second] = tree.kinematics().joints() else {
        unreachable!()
    };
    let mut membership = BTreeSet::new();
    for &atom in tree
        .root_atom_indices()
        .iter()
        .chain(&first.moving_atoms)
        .chain(&second.moving_atoms)
    {
        assert!(membership.insert(atom));
    }
    assert_eq!(membership, (0..atoms.len()).collect());

    let mut mapped: Vec<_> = rotors(&tree)
        .into_iter()
        .map(|(a, b)| {
            let (a, b) = (permutation[a], permutation[b]);
            (a.min(b), a.max(b))
        })
        .collect();
    mapped.sort_unstable();
    assert_eq!(mapped, rotors(&original));
    bonds.reverse();
    assert_eq!(rotors(&geometry(&reordered, &bonds)), rotors(&tree));
}

#[test]
fn invalid_input_and_singular_rotor_fail_closed() {
    let (mut atoms, mut bonds) = alkane(4);
    let (a, b, _) = bonds[1];
    bonds[1].2 = 8;
    assert!(matches!(
        admit(&atoms, &bonds),
        Err(NativeLigandError::Parse(_))
    ));
    bonds[1].2 = 1;

    atoms[b].pos = atoms[a].pos + Vec3::new(0.0000001, 0.0, 0.0);
    assert!(matches!(
        NativeTorsions::from_state(&admit(&atoms, &bonds).unwrap()),
        Err(NativeTorsionError::Kinematics(EvalError::SingularGeometry(
            _
        )))
    ));

    bonds.remove(1);
    assert!(matches!(
        admit(&atoms, &bonds),
        Err(NativeLigandError::Rejected {
            reason: NativeLigandRejection::Disconnected { components: 2 },
            ..
        })
    ));
}

#[test]
fn oversized_ligands_and_torsion_counts_are_reported() {
    let (atoms, bonds) = alkane(68);
    assert_eq!(
        NativeTorsions::from_state(&admit(&atoms, &bonds).unwrap()),
        Err(NativeTorsionError::TooManyActiveTorsions {
            count: 65,
            limit: 64
        })
    );
    let (atoms, bonds) = alkane(1365);
    assert_eq!(
        NativeTorsions::from_state(&admit(&atoms, &bonds).unwrap()),
        Err(NativeTorsionError::TooManyAtoms {
            count: 4097,
            limit: 4096
        })
    );
}
