use fd_chem::gateway::{
    parse_sdf_v2000, AtomId, AtomOrigin, BondStereo, ChemicalState, Connectivity, Declared,
    DeclaredBondOrder, Dimensionality, Isotope, NativeLigandError, NativeLigandRejection, Radical,
    SdfError, SdfErrorKind, SdfVersion, SourceReader, SourceSelection, StateError,
    ValidatedChemicalState,
};
use fd_chem::sha256_hex;
use fd_core::Vec3;
use std::fmt::Write;

// Hand-authored synthetic records exercise source ordering and numerical
// preservation independently of any chemistry toolkit.
const V2000_FORMALDEHYDE: &str = r"synthetic formaldehyde
     FerrumDock     3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    1.2391   -0.0000    0.0123 O   0  0  0  0  0  0
   -0.5667    0.9502   -0.0012 H   0  0  0  0  0  0
    0.0135    0.0000    0.0013 C   0  0  0  0  0  4
   -0.5688   -0.9539    0.0000 H   0  0  0  0  0  0
  3  2  1  0
  1  3  2  0
  4  3  1  0
M  END
$$$$
";

const V3000_ACETATE: &str = r"synthetic acetate
     FerrumDock     3D

  0  0  0  0  0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 7 6 0 0 0
M  V30 BEGIN ATOM
M  V30 1 O 0.6512345678901234 1.0512345678901234 -0.0 0 CHG=-1 MASS=18 VAL=1
M  V30 2 C 0.012345678901234567 0.0 0.0 0
M  V30 3 H -1.7412345678901234 -1.0 0.0 0
M  V30 4 O 0.6512345678901234 -1.05 0.0 0
M  V30 5 C -1.5001234567890123 0.0 0.0 0 MASS=13
M  V30 6 H -1.7245678901234567 1.03 0.0 0
M  V30 7 H -2.5789012345678901 0.0 0.0 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 2 2 4
M  V30 3 1 2 5
M  V30 4 1 3 5
M  V30 5 1 5 6
M  V30 6 1 5 7
M  V30 END BOND
M  V30 END CTAB
M  END
$$$$
";

fn position_bits(position: Vec3) -> [u64; 3] {
    [
        position.x.to_bits(),
        position.y.to_bits(),
        position.z.to_bits(),
    ]
}

fn check_atoms(state: &ChemicalState, expected: &[(&str, [f64; 3])]) {
    assert_eq!(state.atoms.len(), expected.len());
    for (index, (atom, (element, coordinates))) in state.atoms.iter().zip(expected).enumerate() {
        assert_eq!(atom.id, AtomId(index + 1));
        assert_eq!(atom.element.known().map(String::as_str), Some(*element));
        assert_eq!(position_bits(atom.position), coordinates.map(f64::to_bits));
    }
}

fn check_bonds(state: &ChemicalState, expected: &[(usize, usize, DeclaredBondOrder)]) {
    assert_eq!(state.bonds.len(), expected.len());
    for (bond, &(first, second, order)) in state.bonds.iter().zip(expected) {
        assert_eq!((bond.first, bond.second), (AtomId(first), AtomId(second)));
        assert_eq!(bond.order, Declared::Known(order));
        assert_eq!(bond.stereo, Declared::Known(BondStereo::None));
        assert_eq!(bond.aromatic, Declared::Unknown);
    }
}

fn admit(sdf: &str, version: SdfVersion) -> Result<ValidatedChemicalState, NativeLigandError> {
    ValidatedChemicalState::from_sdf(sdf.as_bytes(), version, 1)
}

fn check_rejection(sdf: &str, line: usize, reason: NativeLigandRejection) {
    assert_eq!(
        admit(sdf, SdfVersion::V3000),
        Err(NativeLigandError::Rejected {
            record: 1,
            line,
            reason
        })
    );
}

#[test]
fn v2000_retains_exact_order_coordinates_and_declared_state() {
    let state = admit(V2000_FORMALDEHYDE, SdfVersion::V2000).unwrap();
    let state = state.as_state();
    check_atoms(
        state,
        &[
            ("O", [1.2391, -0.0, 0.0123]),
            ("H", [-0.5667, 0.9502, -0.0012]),
            ("C", [0.0135, 0.0, 0.0013]),
            ("H", [-0.5688, -0.9539, 0.0]),
        ],
    );
    assert_eq!(state.connectivity, Connectivity::CompleteDeclared);
    assert_eq!(
        state.atoms[2].origin,
        AtomOrigin::Sdf {
            stereo_parity: 0,
            declared_valence: 4
        }
    );
    for (index, atom) in state.atoms.iter().enumerate() {
        assert_eq!(atom.source_line, 5 + index);
        assert_eq!(atom.formal_charge, Declared::Known(0));
        assert_eq!(atom.isotope, Declared::Known(Isotope::Default));
        assert_eq!(atom.radical, Declared::Known(Radical::Absent));
    }
    check_bonds(
        state,
        &[
            (3, 2, DeclaredBondOrder::Single),
            (1, 3, DeclaredBondOrder::Double),
            (4, 3, DeclaredBondOrder::Single),
        ],
    );
    let document = parse_sdf_v2000(V2000_FORMALDEHYDE.as_bytes()).unwrap();
    assert_eq!(
        state,
        &ChemicalState::from_sdf_record(&document, 1).unwrap()
    );
}

#[test]
fn v3000_retains_exact_planar_3d_coordinates_charge_and_isotopes() {
    let state = admit(V3000_ACETATE, SdfVersion::V3000).unwrap();
    let state = state.as_state();
    check_atoms(
        state,
        &[
            ("O", [0.6512345678901234, 1.0512345678901234, -0.0]),
            ("C", [0.012345678901234567, 0.0, 0.0]),
            ("H", [-1.7412345678901234, -1.0, 0.0]),
            ("O", [0.6512345678901234, -1.05, 0.0]),
            ("C", [-1.5001234567890123, 0.0, 0.0]),
            ("H", [-1.7245678901234567, 1.03, 0.0]),
            ("H", [-2.578_901_234_567_89, 0.0, 0.0]),
        ],
    );
    check_bonds(
        state,
        &[
            (1, 2, DeclaredBondOrder::Single),
            (2, 4, DeclaredBondOrder::Double),
            (2, 5, DeclaredBondOrder::Single),
            (3, 5, DeclaredBondOrder::Single),
            (5, 6, DeclaredBondOrder::Single),
            (5, 7, DeclaredBondOrder::Single),
        ],
    );
    assert_eq!(state.dimensionality, Dimensionality::Declared3d);
    assert_eq!(state.atoms[0].source_line, 8);
    assert_eq!(state.atoms[0].formal_charge, Declared::Known(-1));
    assert_eq!(
        state.atoms[0].isotope,
        Declared::Known(Isotope::MassNumber(18))
    );
    assert_eq!(
        state.atoms[4].isotope,
        Declared::Known(Isotope::MassNumber(13))
    );
    assert_eq!(
        state.provenance.source_sha256,
        sha256_hex(V3000_ACETATE.as_bytes())
    );
    assert_eq!(state.provenance.reader, SourceReader::SdfV3000);
    assert_eq!(state.provenance.selection, SourceSelection::SdfRecord(1));
}

#[test]
fn selection_is_explicit_and_chemistry_is_checked_for_the_selected_record() {
    let file = format!("{}{V3000_ACETATE}", V3000_ACETATE.replace("3D", "2D"));
    let state = ValidatedChemicalState::from_sdf(file.as_bytes(), SdfVersion::V3000, 2).unwrap();
    assert_eq!(
        state.as_state().provenance.selection,
        SourceSelection::SdfRecord(2)
    );
    assert_eq!(
        state.as_state().provenance.source_sha256,
        sha256_hex(file.as_bytes())
    );
    assert_eq!(
        ValidatedChemicalState::from_sdf(file.as_bytes(), SdfVersion::V3000, 0),
        Err(NativeLigandError::Selection(StateError::RecordOutOfRange {
            ordinal: 0,
            records: 2
        }))
    );
    check_rejection(
        &file,
        2,
        NativeLigandRejection::RequiresDeclared3d(Dimensionality::Declared2d),
    );
    check_rejection(
        &V3000_ACETATE.replace("3D", "  "),
        2,
        NativeLigandRejection::RequiresDeclared3d(Dimensionality::Undeclared),
    );
}

#[test]
fn rejects_disconnected_metal_radical_aromatic_and_unsupported_charge() {
    use NativeLigandRejection as Reject;

    let disconnected = V3000_ACETATE
        .replace("COUNTS 7 6", "COUNTS 7 5")
        .replace("M  V30 6 1 5 7\n", "");
    check_rejection(&disconnected, 1, Reject::Disconnected { components: 2 });
    check_rejection(
        &V3000_ACETATE.replace("1 O ", "1 Zn "),
        8,
        Reject::UnsupportedElement {
            atom: AtomId(1),
            symbol: "Zn".to_owned(),
        },
    );
    check_rejection(
        &V3000_ACETATE.replace("MASS=18", "MASS=18 RAD=2"),
        8,
        Reject::Radical {
            atom: AtomId(1),
            radical: Radical::Doublet,
        },
    );
    check_rejection(
        &V3000_ACETATE.replace("1 1 1 2\n", "1 4 1 2\n"),
        17,
        Reject::AromaticBond {
            first: AtomId(1),
            second: AtomId(2),
        },
    );
    check_rejection(
        &V3000_ACETATE.replace("CHG=-1", "CHG=1"),
        8,
        Reject::UnsupportedCharge {
            atom: AtomId(1),
            charge: 1,
        },
    );
}

#[test]
fn rejects_implicit_h_and_conflicting_explicit_valence() {
    use NativeLigandRejection as Reject;

    let missing_hydrogen = V3000_ACETATE
        .replace("COUNTS 7 6", "COUNTS 6 5")
        .replace("M  V30 7 H -2.5789012345678901 0.0 0.0 0\n", "")
        .replace("M  V30 6 1 5 7\n", "");
    check_rejection(
        &missing_hydrogen,
        12,
        Reject::UnsatisfiedValence {
            atom: AtomId(5),
            bond_order_sum: 3,
            expected: 4,
        },
    );
    check_rejection(
        &V3000_ACETATE.replace("VAL=1", "VAL=2"),
        8,
        Reject::ConflictingValence {
            atom: AtomId(1),
            bond_order_sum: 1,
            declared: 2,
        },
    );
}

#[test]
fn strict_reader_rejects_queries_unknown_elements_and_bad_geometry() {
    for (source, kind, line) in [
        (
            V3000_ACETATE.replace("1 1 1 2\n", "1 5 1 2\n"),
            SdfErrorKind::QueryBondType(5),
            17,
        ),
        (
            V3000_ACETATE.replace("1 O ", "1 Xx "),
            SdfErrorKind::UnsupportedAtomSymbol("Xx".to_owned()),
            8,
        ),
        (
            V3000_ACETATE.replace("0.6512345678901234 1.05", "NaN 1.05"),
            SdfErrorKind::InvalidNumber {
                field: "x",
                text: "NaN".to_owned(),
            },
            8,
        ),
        (
            V3000_ACETATE.replace("M  V30 2 C", "M  V30 1 C"),
            SdfErrorKind::AtomIndexNotSequential {
                expected: 2,
                found: 1,
            },
            9,
        ),
    ] {
        assert_eq!(
            admit(&source, SdfVersion::V3000),
            Err(NativeLigandError::Parse(SdfError {
                record: 1,
                line,
                kind
            }))
        );
    }
}

fn stereo_fixture(atoms: &[&str], bonds: &[(usize, usize, u8)]) -> String {
    let mut sdf = String::from(
        "synthetic stereo graph\n     FerrumDock     3D\n\n  0  0  0  0  0  0            999 V3000\n\
         M  V30 BEGIN CTAB\n",
    );
    writeln!(sdf, "M  V30 COUNTS {} {} 0 0 0", atoms.len(), bonds.len()).unwrap();
    sdf.push_str("M  V30 BEGIN ATOM\n");
    for (index, atom) in atoms.iter().enumerate() {
        let (symbol, options) = atom.split_once(' ').unwrap_or((atom, ""));
        writeln!(sdf, "M  V30 {} {symbol} {index} 0 0 0 {options}", index + 1).unwrap();
    }
    sdf.push_str("M  V30 END ATOM\nM  V30 BEGIN BOND\n");
    for (index, (first, second, order)) in bonds.iter().enumerate() {
        writeln!(sdf, "M  V30 {} {order} {first} {second}", index + 1).unwrap();
    }
    sdf.push_str("M  V30 END BOND\nM  V30 END CTAB\nM  END\n$$$$\n");
    sdf
}

#[test]
fn rejects_hydrogen_only_inputs_and_coincident_bonded_positions() {
    use NativeLigandRejection as Reject;

    check_rejection(
        &stereo_fixture(&["H", "H"], &[(1, 2, 1)]),
        1,
        Reject::NoHeavyAtoms,
    );
    let coincident = V3000_ACETATE.replace(
        "0.6512345678901234 1.0512345678901234 -0.0",
        "0.012345678901234567 0.0 -0.0",
    );
    check_rejection(
        &coincident,
        17,
        Reject::CoincidentBondedAtoms {
            first: AtomId(1),
            second: AtomId(2),
        },
    );
}

#[test]
fn rejects_stereo_flags_and_unresolved_isotope_dependent_tetrahedral_stereo() {
    use NativeLigandRejection as Reject;

    let bonds = [(1, 2, 1), (1, 3, 1), (1, 4, 1), (1, 5, 1)];
    let difluoromethane = stereo_fixture(&["C", "F", "F", "H MASS=2", "H"], &bonds);
    assert!(admit(&difluoromethane, SdfVersion::V3000).is_ok());
    check_rejection(
        &stereo_fixture(&["C", "F", "Cl", "H MASS=2", "H"], &bonds),
        8,
        Reject::PotentialTetrahedralStereo { atom: AtomId(1) },
    );
    check_rejection(
        &difluoromethane.replace("COUNTS 5 4 0 0 0", "COUNTS 5 4 0 0 1"),
        1,
        Reject::ChiralFlag,
    );
    for parity in [1, 3] {
        check_rejection(
            &difluoromethane.replace("1 C 0 0 0 0", &format!("1 C 0 0 0 0 CFG={parity}")),
            8,
            Reject::AtomStereo {
                atom: AtomId(1),
                parity,
            },
        );
    }
    check_rejection(
        &difluoromethane.replace("1 1 1 2\n", "1 1 1 2 CFG=1\n"),
        15,
        Reject::BondStereo {
            first: AtomId(1),
            second: AtomId(2),
            stereo: BondStereo::Up,
        },
    );
}

#[test]
fn double_bond_stereo_needs_an_unambiguous_endpoint() {
    use NativeLigandRejection as Reject;

    let bonds = [(1, 2, 2), (1, 3, 1), (1, 4, 1), (2, 5, 1), (2, 6, 1)];
    let vinyl_fluoride = stereo_fixture(&["C", "C", "F", "H", "H", "H"], &bonds);
    assert!(admit(&vinyl_fluoride, SdfVersion::V3000).is_ok());
    check_rejection(
        &stereo_fixture(&["C", "C", "F", "H", "H", "H MASS=2"], &bonds),
        16,
        Reject::PotentialDoubleBondStereo {
            first: AtomId(1),
            second: AtomId(2),
        },
    );
    check_rejection(
        &vinyl_fluoride.replace("1 2 1 2\n", "1 2 1 2 CFG=2\n"),
        16,
        Reject::BondStereo {
            first: AtomId(1),
            second: AtomId(2),
            stereo: BondStereo::CisTransEither,
        },
    );
    let allene = stereo_fixture(
        &["C", "C", "C", "H", "H", "H", "H"],
        &[
            (1, 2, 2),
            (2, 3, 2),
            (1, 4, 1),
            (1, 5, 1),
            (3, 6, 1),
            (3, 7, 1),
        ],
    );
    check_rejection(&allene, 9, Reject::CumulatedDoubleBonds { atom: AtomId(2) });
}
