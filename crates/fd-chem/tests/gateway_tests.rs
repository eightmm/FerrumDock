//! Gateway foundation: format detection, raw SDF V2000 / PDB readers, policy
//! enforcement and the adapter cache-key contract. Expected values are written
//! from the input text (or computed by independent scans of fixture text),
//! never copied from parser output.

#![forbid(unsafe_code)]

use fd_chem::gateway::*;
use fd_chem::{sha256_hex, MoleculeRole};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------- inputs

/// Glycine zwitterion, 3D header. Atom-block charge codes: N code 3 (+1),
/// O5 code 5 (-1). Bond 2-3 has stereo 6 (down).
const GLY_3D: &str = r"glycine
     RDKit          3D
comment line
  5  4  0  0  0  0  0  0  0  0999 V2000
    1.2000   -0.5000    0.3000 N   0  3  0  0  0  0  0  0  0  0  0  0
    0.0000    0.2500   -0.1000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2500   -0.5000    0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.3000   -1.7000    0.0500 O   0  0  0  0  0  0  0  0  0  0  0  0
   -2.2000    0.2000    0.6000 O   0  5  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  6
  3  4  2  0
  3  5  1  0
M  END
> <ID>
gly-1

$$$$
";

/// Aromatic benzene (bond type 4), every z = 0, header code `DIM`.
const BENZENE_TEMPLATE: &str = r"benzene
     RDKit          DIM

  6  6  0  0  0  0  0  0  0  0999 V2000
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7500   -1.2990    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7500   -1.2990    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7500    1.2990    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7500    1.2990    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  4  0
  2  3  4  0
  3  4  4  0
  4  5  4  0
  5  6  4  0
  6  1  4  0
M  END
$$$$
";

const V3000: &str = r"v3000
     RDKit          3D

  0  0  0  0  0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 1 0 0 0 0
M  V30 BEGIN ATOM
M  V30 1 C 0 0 0 0
M  V30 END ATOM
M  V30 END CTAB
M  END
$$$$
";

fn benzene(code: &str) -> String {
    BENZENE_TEMPLATE.replacen("DIM", code, 1)
}

/// Replaces exactly one occurrence, so every malformed case is targeted.
fn mutate(base: &str, from: &str, to: &str) -> String {
    assert_eq!(
        base.matches(from).count(),
        1,
        "pattern {from:?} must be unique"
    );
    base.replacen(from, to, 1)
}

#[allow(clippy::too_many_arguments)]
fn pdb_atom(
    kind: &str,
    serial: u32,
    name: &str,
    altloc: char,
    residue: &str,
    chain: char,
    seq: i32,
    xyz: [f64; 3],
    occupancy: f64,
    element: &str,
    charge: &str,
) -> String {
    let [x, y, z] = xyz;
    format!(
        "{kind:<6}{serial:>5} {name:<4}{altloc}{residue:>3} {chain}{seq:>4}    \
         {x:>8.3}{y:>8.3}{z:>8.3}{occupancy:>6.2}{:>6.2}          {element:>2}{charge:<2}",
        20.0
    )
}

fn conect(serial: u32, partners: &[u32]) -> String {
    let mut line = format!("CONECT{serial:>5}");
    for partner in partners {
        line.push_str(&format!("{partner:>5}"));
    }
    line
}

/// Chain A: GLY 1, SER 2 (OG altloc A/B), CYS 3; chain B: ALA 1 (CA element
/// blank); HETATM HOH A 101 and ZN A 201 (2+). CONECT ZN-SG mentioned three
/// times. One SSBOND declaration.
fn synthetic_pdb() -> String {
    let mut lines = vec![
        "HEADER    SYNTHETIC GATEWAY TEST".to_owned(),
        "REMARK   1 hand-written".to_owned(),
        "SSBOND   1 CYS A    3    CYS B    5".to_owned(),
    ];
    let a = |serial, name, altloc, residue, seq, occupancy, element| {
        pdb_atom(
            "ATOM",
            serial,
            name,
            altloc,
            residue,
            'A',
            seq,
            [serial as f64, -(serial as f64), 0.5 * serial as f64],
            occupancy,
            element,
            "",
        )
    };
    lines.push(a(1, " N  ", ' ', "GLY", 1, 1.0, "N"));
    lines.push(a(2, " CA ", ' ', "GLY", 1, 1.0, "C"));
    lines.push(a(3, " C  ", ' ', "GLY", 1, 1.0, "C"));
    lines.push(a(4, " O  ", ' ', "GLY", 1, 1.0, "O"));
    lines.push(a(5, " N  ", ' ', "SER", 2, 1.0, "N"));
    lines.push(a(6, " CA ", ' ', "SER", 2, 1.0, "C"));
    lines.push(a(7, " CB ", ' ', "SER", 2, 1.0, "C"));
    lines.push(a(8, " OG ", 'A', "SER", 2, 0.6, "O"));
    lines.push(a(9, " OG ", 'B', "SER", 2, 0.4, "O"));
    lines.push(a(10, " SG ", ' ', "CYS", 3, 1.0, "S"));
    lines.push("TER      11      CYS A   3".to_owned());
    let b = |serial, name, element| {
        pdb_atom(
            "ATOM",
            serial,
            name,
            ' ',
            "ALA",
            'B',
            1,
            [1.0, 2.0, 3.0],
            1.0,
            element,
            "",
        )
    };
    lines.push(b(11, " N  ", "N"));
    lines.push(b(12, " CA ", ""));
    lines.push("TER".to_owned());
    lines.push(pdb_atom(
        "HETATM",
        13,
        " O  ",
        ' ',
        "HOH",
        'A',
        101,
        [9.0, 9.0, 9.0],
        1.0,
        "O",
        "",
    ));
    lines.push(pdb_atom(
        "HETATM",
        14,
        "ZN  ",
        ' ',
        "ZN",
        'A',
        201,
        [5.0, 5.0, 5.0],
        1.0,
        "ZN",
        "2+",
    ));
    lines.push(conect(14, &[10, 10]));
    lines.push(conect(10, &[14]));
    lines.push("END".to_owned());
    lines.join("\n") + "\n"
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(name)
}

fn explicit_policy(mode: PreparationMode) -> PreparationPolicy {
    PreparationPolicy {
        coordinates: CoordinatePolicy::Require3d,
        protonation: ProtonationPolicy::RetainSupplied,
        formal_charges: FormalChargePolicy::RetainSupplied,
        ..PreparationPolicy::unspecified(mode, "test-policy-v1")
    }
}

fn issue_choices(error: &PolicyError) -> BTreeSet<PolicyChoice> {
    error.issues.iter().map(PolicyIssue::choice).collect()
}

fn pdb_state(text: &str) -> ChemicalState {
    let records = parse_pdb_raw_records(text.as_bytes(), PdbDialect::Pdb).unwrap();
    ChemicalState::from_pdb_records(&records, PdbModelSelection::NoModelRecords).unwrap()
}

fn ids(state: &ChemicalState) -> Vec<usize> {
    state.atoms.iter().map(|atom| atom.id.0).collect()
}

// ---------------------------------------------------------------- detection

#[test]
fn format_detection_requires_extension_and_content_to_agree() {
    let pdb = synthetic_pdb();
    let pdbqt = fs::read(fixture("3ptb/receptor.pdbqt")).unwrap();
    let detect = |name: &str, bytes: &[u8]| detect_input_format(Path::new(name), bytes);

    let sdf = detect("lig.SDF", GLY_3D.as_bytes()).unwrap();
    assert_eq!(sdf.format, InputFormat::SdfV2000);
    assert_eq!(sdf.extension, "sdf");
    assert_eq!(sdf.support, ParseSupport::RawRecordReader);
    assert_eq!(
        detect("lig.mol", GLY_3D.as_bytes()).unwrap().format,
        InputFormat::SdfV2000
    );
    let v3000 = detect("lig.sdf", V3000.as_bytes()).unwrap();
    assert_eq!(v3000.format, InputFormat::SdfV3000);
    assert_eq!(v3000.support, ParseSupport::RawRecordReader);
    assert_eq!(&V3000.lines().nth(3).unwrap()[33..39], " V3000");
    assert_eq!(
        detect("rec.pdb", pdb.as_bytes()).unwrap().format,
        InputFormat::Pdb
    );
    let prepared = detect("rec.pdbqt", &pdbqt).unwrap();
    assert_eq!(prepared.format, InputFormat::PreparedPdbqtFdmol);
    assert_eq!(prepared.support, ParseSupport::PreparedImporterWithManifest);
    let smiles = detect("l.smi", b"CCO ethanol\nc1ccccc1 benzene\n").unwrap();
    assert_eq!(smiles.format, InputFormat::Smiles);
    assert_eq!(smiles.support, ParseSupport::NotImplemented);
    let mol2 = detect("l.mol2", b"# comment\n@<TRIPOS>MOLECULE\nx\n").unwrap();
    assert_eq!(mol2.format, InputFormat::Mol2);
    assert_eq!(
        detect("r.cif", b"data_x\n").unwrap().format,
        InputFormat::Mmcif
    );
    // CIF data-block keywords are case-insensitive.
    for header in [&b"DATA_X\n"[..], b"Data_x\n"] {
        assert_eq!(
            detect("r.cif", header).unwrap().format,
            InputFormat::Mmcif,
            "{header:?}"
        );
    }
    assert_eq!(
        detect("r.cif.gz", &[0x1f, 0x8b, 8, 0]).unwrap().format,
        InputFormat::Unsupported(UnsupportedFormat::Compressed)
    );
    // Extension-only formats still get byte-level and cross-format checks.
    assert_eq!(detect("r.cif", b""), Err(FormatError::Empty));
    assert_eq!(detect("r.gz", b""), Err(FormatError::Empty));
    assert!(matches!(
        detect("r.xyz", b"3\0"),
        Err(FormatError::NotText { .. })
    ));
    assert!(matches!(
        detect("r.cif", GLY_3D.as_bytes()),
        Err(FormatError::ContentMismatch {
            found: ContentGuess::SdfV2000,
            ..
        })
    ));

    let mismatch = |name: &str, bytes: &[u8], found| match detect(name, bytes) {
        Err(FormatError::ContentMismatch { found: actual, .. }) => {
            assert_eq!(actual, found, "{name}")
        }
        other => panic!("{name}: expected mismatch, got {other:?}"),
    };
    mismatch("rec.pdb", &pdbqt, ContentGuess::Pdbqt);
    mismatch("rec.pdbqt", pdb.as_bytes(), ContentGuess::Pdb);
    mismatch("lig.sdf", pdb.as_bytes(), ContentGuess::Pdb);
    mismatch("rec.pdb", GLY_3D.as_bytes(), ContentGuess::SdfV2000);
    mismatch("l.smi", GLY_3D.as_bytes(), ContentGuess::SdfV2000);
    mismatch("l.mol2", b"CCO\n", ContentGuess::Smiles);
    // A truncated SDF header no longer validates as SDF.
    let header_only = GLY_3D.lines().take(3).collect::<Vec<_>>().join("\n");
    mismatch(
        "lig.sdf",
        header_only.as_bytes(),
        ContentGuess::Unrecognized,
    );
    // An unknown PDB record makes PDB content invalid.
    mismatch(
        "rec.pdb",
        (pdb.clone() + "FOOBAR\n").as_bytes(),
        ContentGuess::Unrecognized,
    );

    assert_eq!(detect("noext", b"x"), Err(FormatError::MissingExtension));
    assert_eq!(
        detect("a.txt", b"x"),
        Err(FormatError::UnknownExtension("txt".into()))
    );
    assert_eq!(detect("a.sdf", b" \n\n"), Err(FormatError::Empty));
    assert!(matches!(
        detect("a.sdf", b"ab\0c"),
        Err(FormatError::NotText { .. })
    ));
    assert!(matches!(
        detect("a.sdf", &[0x1f, 0x8b, 8, 0]),
        Err(FormatError::NotText { .. })
    ));
    assert!(matches!(
        detect("a.pdb", &[0xff, 0xfe, b'A']),
        Err(FormatError::NotText { .. })
    ));
}

// ---------------------------------------------------------------- SDF

#[test]
fn sdf_v2000_preserves_atom_order_ids_bonds_and_charges() {
    // Guard the hand-written columns before trusting them as expectations.
    let lines: Vec<&str> = GLY_3D.lines().collect();
    assert_eq!(&lines[1][20..22], "3D");
    assert!(lines[4..9].iter().all(|line| line.len() == 69));

    let document = parse_sdf_v2000(GLY_3D.as_bytes()).unwrap();
    assert_eq!(document.source_sha256, sha256_hex(GLY_3D.as_bytes()));
    let record = document.single().unwrap();
    assert_eq!(record.title, "glycine");
    assert_eq!(record.comment, "comment line");
    assert_eq!(record.dimensionality, Dimensionality::Declared3d);
    assert_eq!(record.charge_source, SdfChargeSource::AtomBlock);
    assert_eq!(record.data_items.len(), 1);
    assert_eq!(record.data_items[0].name, "ID");
    assert_eq!(record.data_items[0].value_lines, ["gly-1"]);

    let state = ChemicalState::from_sdf_record(&document, 1).unwrap();
    let expected = [
        ("N", [1.2, -0.5, 0.3], 1),
        ("C", [0.0, 0.25, -0.1], 0),
        ("C", [-1.25, -0.5, 0.2], 0),
        ("O", [-1.3, -1.7, 0.05], 0),
        ("O", [-2.2, 0.2, 0.6], -1),
    ];
    assert_eq!(state.atoms.len(), expected.len());
    for (index, (atom, (symbol, xyz, charge))) in state.atoms.iter().zip(expected).enumerate() {
        assert_eq!(atom.id, AtomId(index + 1));
        assert_eq!(atom.source_line, index + 5);
        assert_eq!(atom.element, Declared::Known(symbol.to_owned()));
        assert_eq!(atom.formal_charge, Declared::Known(charge));
        assert_eq!(atom.radical, Declared::Known(Radical::Absent));
        assert_eq!(atom.isotope, Declared::Known(Isotope::Default));
        assert_eq!([atom.position.x, atom.position.y, atom.position.z], xyz);
    }
    let bonds: Vec<_> = state
        .bonds
        .iter()
        .map(|bond| {
            (
                bond.first.0,
                bond.second.0,
                bond.order,
                bond.stereo,
                bond.aromatic,
            )
        })
        .collect();
    let single = Declared::Known(DeclaredBondOrder::Single);
    let none = Declared::Known(BondStereo::None);
    assert_eq!(
        bonds,
        [
            (1, 2, single, none, Declared::Unknown),
            (
                2,
                3,
                single,
                Declared::Known(BondStereo::Down),
                Declared::Unknown
            ),
            (
                3,
                4,
                Declared::Known(DeclaredBondOrder::Double),
                none,
                Declared::Unknown
            ),
            (3, 5, single, none, Declared::Unknown),
        ]
    );
    assert_eq!(state.connectivity, Connectivity::CompleteDeclared);
    assert_eq!(state.dimensionality, Dimensionality::Declared3d);
    assert_eq!(state.provenance.selection, SourceSelection::SdfRecord(1));
    assert!(state.lineage.is_none());
}

#[test]
fn sdf_charge_radical_isotope_rules() {
    // Code 4 is a doublet radical, not a charge.
    let radical = mutate(
        GLY_3D,
        "C   0  0  0  0  0  0  0  0  0  0  0  0\n   -1.2500",
        "C   0  4  0  0  0  0  0  0  0  0  0  0\n   -1.2500",
    );
    let document = parse_sdf_v2000(radical.as_bytes()).unwrap();
    let atom = &document.records[0].atoms[1];
    assert_eq!((atom.formal_charge, atom.radical), (0, Radical::Doublet));

    // Any M  CHG supersedes every atom-block charge and radical code.
    let supersede = mutate(
        &radical,
        "M  END",
        "M  CHG  2   1   1   4  -1\nM  RAD  1   3   3\nM  ISO  1   3  13\nM  END",
    );
    let record = &parse_sdf_v2000(supersede.as_bytes()).unwrap().records[0];
    assert_eq!(record.charge_source, SdfChargeSource::PropertyBlock);
    let charges: Vec<i8> = record.atoms.iter().map(|atom| atom.formal_charge).collect();
    assert_eq!(charges, [1, 0, 0, -1, 0]);
    let radicals: Vec<Radical> = record.atoms.iter().map(|atom| atom.radical).collect();
    assert_eq!(
        radicals,
        [
            Radical::Absent,
            Radical::Absent,
            Radical::Triplet,
            Radical::Absent,
            Radical::Absent
        ]
    );
    assert_eq!(record.atoms[2].isotope, Isotope::MassNumber(13));
    assert_eq!(record.superseded_atom_block_codes, [(1, 3), (2, 4), (5, 5)]);

    let conflict = mutate(
        &mutate(
            GLY_3D,
            "C   0  0  0  0  0  0  0  0  0  0  0  0\n   -1.2500",
            "C   1  0  0  0  0  0  0  0  0  0  0  0\n   -1.2500",
        ),
        "M  END",
        "M  ISO  1   2  13\nM  END",
    );
    assert_kind(&conflict, |kind| {
        matches!(kind, SdfErrorKind::ConflictingIsotope { atom: 2 })
    });
    let duplicate = mutate(
        GLY_3D,
        "M  END",
        "M  CHG  1   1   1\nM  CHG  1   1   1\nM  END",
    );
    assert_kind(&duplicate, |kind| {
        matches!(kind, SdfErrorKind::DuplicatePropertyEntry { atom: 1, .. })
    });
    let bad_count = mutate(GLY_3D, "M  END", "M  CHG  2   1   1\nM  END");
    assert_kind(&bad_count, |kind| {
        matches!(kind, SdfErrorKind::MalformedPropertyLine { .. })
    });
    // Any M  ISO plus any atom-block mass difference, even on another atom.
    let mixed = mutate(
        &mutate(
            GLY_3D,
            "C   0  0  0  0  0  0  0  0  0  0  0  0\n   -1.2500",
            "C   1  0  0  0  0  0  0  0  0  0  0  0\n   -1.2500",
        ),
        "M  END",
        "M  ISO  1   4  18\nM  END",
    );
    assert_kind(&mixed, |kind| {
        matches!(kind, SdfErrorKind::ConflictingIsotope { atom: 2 })
    });
    // A mass difference alone is kept raw.
    let raw = mutate(
        GLY_3D,
        "C   0  0  0  0  0  0  0  0  0  0  0  0\n   -1.2500",
        "C  -1  0  0  0  0  0  0  0  0  0  0  0\n   -1.2500",
    );
    let record = &parse_sdf_v2000(raw.as_bytes()).unwrap().records[0];
    assert_eq!(record.atoms[1].isotope, Isotope::MassDifference(-1));
    let out_of_range = mutate(GLY_3D, "M  END", "M  CHG  1   6   1\nM  END");
    assert_kind(&out_of_range, |kind| {
        *kind == SdfErrorKind::PropertyAtomOutOfRange { atom: 6 }
    });
}

fn sdf_error(text: &str) -> SdfError {
    parse_sdf_v2000(text.as_bytes()).expect_err("input must be rejected")
}

fn assert_kind(text: &str, check: impl Fn(&SdfErrorKind) -> bool) {
    let error = sdf_error(text);
    assert!(check(&error.kind), "unexpected error {error}");
}

#[test]
fn sdf_dimensionality_follows_header_code_and_policy() {
    let require_3d = explicit_policy(PreparationMode::Strict);
    let state_of = |text: &str| {
        let document = parse_sdf_v2000(text.as_bytes()).unwrap();
        ChemicalState::from_sdf_record(&document, 1).unwrap()
    };

    // A 2D depiction is rejected when 3D is required, in every mode.
    let flat_2d = state_of(&benzene("2D"));
    assert_eq!(flat_2d.dimensionality, Dimensionality::Declared2d);
    for mode in [
        PreparationMode::Strict,
        PreparationMode::Auto,
        PreparationMode::Prepared,
    ] {
        let error = apply_preparation_policy(&flat_2d, &explicit_policy(mode)).unwrap_err();
        assert!(
            error.issues.iter().any(|issue| matches!(
                issue,
                PolicyIssue::Rejected {
                    choice: PolicyChoice::Coordinates,
                    ..
                }
            )),
            "{mode:?}: {error}"
        );
    }
    let auto_default = PreparationPolicy::unspecified(PreparationMode::Auto, "auto");
    assert!(apply_preparation_policy(&flat_2d, &auto_default).is_err());
    let allow_2d = PreparationPolicy {
        coordinates: CoordinatePolicy::Allow2d,
        ..require_3d.clone()
    };
    let kept = apply_preparation_policy(&flat_2d, &allow_2d).unwrap();
    assert_eq!(kept.dimensionality, Dimensionality::Declared2d);

    // A genuinely planar molecule declared 3D passes, z = 0 notwithstanding.
    let planar = state_of(&benzene("3D"));
    assert!(planar.atoms.iter().all(|atom| atom.position.z == 0.0));
    let planar = apply_preparation_policy(&planar, &require_3d).unwrap();
    assert_eq!(planar.dimensionality, Dimensionality::Declared3d);
    let aromatic = &planar.bonds[0];
    assert_eq!(aromatic.order, Declared::Known(DeclaredBondOrder::Aromatic));
    assert_eq!(aromatic.aromatic, Declared::Known(true));

    // An undeclared code is never guessed, even with z = 0.
    let undeclared = state_of(&benzene("  "));
    assert_eq!(undeclared.dimensionality, Dimensionality::Undeclared);
    assert!(apply_preparation_policy(&undeclared, &require_3d).is_err());

    // A 2D header with nonzero z is contradictory.
    let contradictory = mutate(
        &benzene("2D"),
        "    1.5000    0.0000    0.0000",
        "    1.5000    0.0000    0.1000",
    );
    assert_kind(&contradictory, |kind| {
        *kind == SdfErrorKind::InconsistentDimensionality
    });
}

#[test]
fn sdf_malformed_inputs_are_rejected_with_location() {
    type Check = fn(&SdfErrorKind) -> bool;
    let cases: Vec<(String, Check)> = vec![
        (mutate(GLY_3D, "M  END\n", ""), |k| {
            *k == SdfErrorKind::MissingMEnd
        }),
        (
            mutate(GLY_3D, "M  END", "M  STY  1   1 SUP\nM  END"),
            |k| matches!(k, SdfErrorKind::UnsupportedPropertyLine { tag } if tag == "M  STY"),
        ),
        (mutate(GLY_3D, "M  END", "A    1\nCH3\nM  END"), |k| {
            matches!(k, SdfErrorKind::UnsupportedPropertyLine { .. })
        }),
        (mutate(GLY_3D, "  3  4  2  0", "  3  4  5  0"), |k| {
            *k == SdfErrorKind::QueryBondType(5)
        }),
        (mutate(GLY_3D, "  3  4  2  0", "  3  4  8  0"), |k| {
            *k == SdfErrorKind::QueryBondType(8)
        }),
        (mutate(GLY_3D, "  3  4  2  0", "  3  4  9  0"), |k| {
            *k == SdfErrorKind::InvalidBondType(9)
        }),
        (mutate(GLY_3D, "  3  4  2  0", "  3  4  2  1"), |k| {
            matches!(
                k,
                SdfErrorKind::InvalidBondStereo {
                    bond_type: 2,
                    stereo: 1
                }
            )
        }),
        (mutate(GLY_3D, "  3  5  1  0", "  2  1  1  0"), |k| {
            matches!(
                k,
                SdfErrorKind::DuplicateBond {
                    first: 2,
                    second: 1
                }
            )
        }),
        (mutate(GLY_3D, "  3  5  1  0", "  3  3  1  0"), |k| {
            *k == SdfErrorKind::SelfBond { atom: 3 }
        }),
        (mutate(GLY_3D, "  3  5  1  0", "  3  9  1  0"), |k| {
            *k == SdfErrorKind::BondAtomOutOfRange { atom: 9 }
        }),
        (
            mutate(GLY_3D, "    1.2000   -0.5000", "       nan   -0.5000"),
            |k| matches!(k, SdfErrorKind::InvalidNumber { field: "x", .. }),
        ),
        (
            mutate(GLY_3D, "    1.2000   -0.5000", "    1.2000      -inf"),
            |k| matches!(k, SdfErrorKind::InvalidNumber { field: "y", .. }),
        ),
        (
            mutate(GLY_3D, "    1.2000   -0.5000", "    1.2000    1e999 "),
            |k| matches!(k, SdfErrorKind::InvalidNumber { field: "y", .. }),
        ),
        (
            mutate(GLY_3D, "    1.2000   -0.5000", "    1.2é00   -0.5000"),
            |k| *k == SdfErrorKind::NonAsciiField { field: "x" },
        ),
        (mutate(GLY_3D, "0.3000 N   0  3", "0.3000 A   0  3"), |k| {
            *k == SdfErrorKind::UnsupportedAtomSymbol("A".into())
        }),
        (mutate(GLY_3D, "0.3000 N   0  3", "0.3000 D   0  3"), |k| {
            *k == SdfErrorKind::UnsupportedAtomSymbol("D".into())
        }),
        (
            mutate(GLY_3D, "0.3000 N   0  3  0  0", "0.3000 N   0  3  0  1"),
            |k| {
                matches!(
                    k,
                    SdfErrorKind::QueryOrReactionField {
                        field: "query hydrogen count",
                        value: 1
                    }
                )
            },
        ),
        (mutate(GLY_3D, "  5  4  0  0", "  5  4  1  0"), |k| {
            matches!(
                k,
                SdfErrorKind::QueryOrReactionField {
                    field: "atom list count",
                    ..
                }
            )
        }),
        (mutate(GLY_3D, "0999 V2000", "0999 V2001"), |k| {
            *k == SdfErrorKind::UnknownCountsVersion("V2001".into())
        }),
        (mutate(GLY_3D, "0999 V2000", ""), |k| {
            *k == SdfErrorKind::MissingCountsVersion
        }),
        (mutate(GLY_3D, "  5  4  0", "  0  0  0"), |k| {
            *k == SdfErrorKind::NoAtoms
        }),
        (mutate(GLY_3D, "  5  4  0", "  x  4  0"), |k| {
            matches!(
                k,
                SdfErrorKind::InvalidNumber {
                    field: "atom count",
                    ..
                }
            )
        }),
        (
            mutate(GLY_3D, "gly-1\n", "gly-1\nstray\n\nstray line\n"),
            |k| *k == SdfErrorKind::UnexpectedDataLine,
        ),
        (mutate(GLY_3D, "> <ID>", "> ID"), |k| {
            *k == SdfErrorKind::MalformedDataHeader
        }),
        (V3000.to_owned(), |k| *k == SdfErrorKind::V3000Unsupported),
        (GLY_3D.lines().take(7).collect::<Vec<_>>().join("\n"), |k| {
            *k == SdfErrorKind::Truncated {
                section: "atom block",
            }
        }),
        (String::from("\n\n"), |k| *k == SdfErrorKind::Empty),
    ];
    for (text, check) in cases {
        let error = sdf_error(&text);
        assert!(check(&error.kind), "unexpected {error} for:\n{text}");
        assert_eq!(
            error.record,
            if error.kind == SdfErrorKind::Empty {
                0
            } else {
                1
            }
        );
    }
    // The location is reported: the bad bond is on line 12.
    let error = sdf_error(&mutate(GLY_3D, "  3  4  2  0", "  3  4  9  0"));
    assert_eq!(error.line, 12);
}

#[test]
fn sdf_multi_record_files_require_explicit_selection() {
    let two = format!("{GLY_3D}{}", benzene("3D"));
    let document = parse_sdf_v2000(two.as_bytes()).unwrap();
    assert_eq!(document.records.len(), 2);
    assert_eq!(
        document.single(),
        Err(StateError::RecordSelectionRequired { records: 2 })
    );
    let second = ChemicalState::from_sdf_record(&document, 2).unwrap();
    assert_eq!(second.atoms.len(), 6);
    assert_eq!(second.atoms[0].source_line, GLY_3D.lines().count() + 5);
    let first = ChemicalState::from_sdf_record(&document, 1).unwrap();
    assert_ne!(first.state_id, second.state_id);
    assert_eq!(
        ChemicalState::from_sdf_record(&document, 3),
        Err(StateError::RecordOutOfRange {
            ordinal: 3,
            records: 2
        })
    );
    assert!(ChemicalState::from_sdf_record(&document, 0).is_err());

    // A second record that is malformed rejects the file with its ordinal.
    let broken = format!("{GLY_3D}{}", mutate(&benzene("3D"), "M  END\n", ""));
    let error = sdf_error(&broken);
    assert_eq!((error.record, error.kind), (2, SdfErrorKind::MissingMEnd));

    // MOL-file form without `$$$$` is one record; trailing blank lines are fine.
    let mol = GLY_3D.replace("$$$$\n", "\n\n");
    assert_eq!(parse_sdf_v2000(mol.as_bytes()).unwrap().records.len(), 1);
    // CRLF line endings are handled.
    let crlf = GLY_3D.replace('\n', "\r\n");
    let record = &parse_sdf_v2000(crlf.as_bytes()).unwrap().records[0];
    assert_eq!(record.atoms.len(), 5);
    assert_eq!(record.data_items[0].value_lines, ["gly-1"]);
}

#[test]
fn sdf_components_need_an_explicit_policy() {
    let salt = mutate(
        &mutate(GLY_3D, "  5  4  0", "  6  4  0"),
        "  1  2  1  0",
        "    5.0000    5.0000    5.0000 Na  0  3  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0",
    );
    let document = parse_sdf_v2000(salt.as_bytes()).unwrap();
    let state = ChemicalState::from_sdf_record(&document, 1).unwrap();
    assert_eq!(state.atoms[5].formal_charge, Declared::Known(1));
    let auto = explicit_policy(PreparationMode::Auto);
    let error = apply_preparation_policy(&state, &auto).unwrap_err();
    assert!(matches!(
        error.issues.as_slice(),
        [PolicyIssue::Unresolved {
            choice: PolicyChoice::Components,
            ..
        }]
    ));
    let single = PreparationPolicy {
        components: ComponentPolicy::RequireSingle,
        ..auto.clone()
    };
    assert!(apply_preparation_policy(&state, &single).is_err());
    let keep = PreparationPolicy {
        components: ComponentPolicy::KeepAll,
        ..auto
    };
    let kept = apply_preparation_policy(&state, &keep).unwrap();
    assert_eq!(ids(&kept), [1, 2, 3, 4, 5, 6]);
}

// ---------------------------------------------------------------- PDB

#[test]
fn pdb_records_preserve_declared_columns_chains_and_altlocs() {
    let text = synthetic_pdb();
    let records = parse_pdb_raw_records(text.as_bytes(), PdbDialect::Pdb).unwrap();
    assert_eq!(records.source_sha256, sha256_hex(text.as_bytes()));
    assert_eq!(records.atoms.len(), 14);
    assert_eq!(records.ter_lines.len(), 2);
    assert!(records.end_line.is_some());

    let inspection = records.inspect();
    assert_eq!(inspection.atom_records, 12);
    assert_eq!(inspection.hetatm_records, 2);
    assert_eq!(inspection.chains, BTreeMap::from([('A', 12), ('B', 2)]));
    assert_eq!(inspection.altlocs, BTreeMap::from([('A', 1), ('B', 1)]));
    assert_eq!(
        inspection.altloc_residues.iter().collect::<Vec<_>>(),
        [&ResidueKey {
            model: None,
            chain: 'A',
            residue_seq: 2,
            insertion_code: None
        }]
    );
    assert_eq!(
        inspection.hetero_residue_names,
        BTreeSet::from(["HOH".to_owned(), "ZN".to_owned()])
    );
    assert_eq!(
        inspection.chemistry_declarations,
        BTreeMap::from([("SSBOND".to_owned(), 1)])
    );

    // Element columns as declared; the atom name "CA" is never calcium.
    let ca = &records.atoms[1];
    assert_eq!(
        (ca.info.name.as_str(), &ca.element),
        ("CA", &Declared::Known("C".into()))
    );
    let zinc = &records.atoms[13];
    assert_eq!(zinc.element, Declared::Known("Zn".into()));
    assert_eq!(zinc.formal_charge, Declared::Known(2));
    assert_eq!(records.atoms[11].element, Declared::Unknown);
    assert!(records.atoms[..13]
        .iter()
        .all(|atom| atom.formal_charge.is_unknown()));
    assert_eq!(records.atoms[7].info.altloc, Some('A'));
    assert_eq!(records.atoms[7].info.occupancy, Some(0.6));

    // A literal wwPDB calcium record: element "CA" means calcium.
    let literal =
        "HETATM 2010 CA    CA A 480     -10.300   4.358  36.895  1.00  0.00          CA2+\n";
    assert_eq!(&literal[76..80], "CA2+");
    let calcium = &parse_pdb_raw_records(literal.as_bytes(), PdbDialect::Pdb)
        .unwrap()
        .atoms[0];
    assert_eq!(calcium.element, Declared::Known("Ca".into()));
    assert_eq!(calcium.formal_charge, Declared::Known(2));
    assert_eq!(calcium.info.residue_seq, 480);
    assert_eq!(calcium.position, fd_core::Vec3::new(-10.3, 4.358, 36.895));

    // CONECT: duplicates and the symmetric record collapse to one bond of
    // unknown order; repeated mentions are not a bond order.
    let state = pdb_state(&text);
    assert_eq!(state.connectivity, Connectivity::PartialDeclared);
    assert_eq!(state.dimensionality, Dimensionality::Declared3d);
    assert_eq!(state.bonds.len(), 1);
    let bond = &state.bonds[0];
    assert_eq!((bond.first, bond.second), (AtomId(10), AtomId(14)));
    assert_eq!(bond.order, Declared::Unknown);
    assert_eq!(bond.aromatic, Declared::Unknown);
    assert_eq!(bond.origin, BondOrigin::PdbConect { mentions: 3 });
    assert_eq!(state.declarations.len(), 1);
    assert_eq!(ids(&state), (1..=14).collect::<Vec<_>>());
}

#[test]
fn pdb_malformed_and_ambiguous_records_are_rejected() {
    let text = synthetic_pdb();
    let error = |input: &str, dialect| {
        parse_pdb_raw_records(input.as_bytes(), dialect).expect_err("input must be rejected")
    };
    let pdbqt_line =
        "ATOM      1  C   PRO A   2      29.975   2.923  37.197  1.00  0.00    +0.243 C \n";
    assert_eq!(
        error(pdbqt_line, PdbDialect::Pdb).kind,
        PdbErrorKind::LooksLikePdbqt
    );
    assert_eq!(
        error(&text, PdbDialect::PdbqtCoordinatesOnly).kind,
        PdbErrorKind::NotPdbqtAtomRecord
    );
    let after_end = text.clone() + "REMARK after end\n";
    assert!(matches!(
        error(&after_end, PdbDialect::Pdb).kind,
        PdbErrorKind::RecordAfterEnd { .. }
    ));
    let unknown = text.replace("REMARK   1 hand-written", "FOOBAR   1 hand-written");
    let unknown_error = error(&unknown, PdbDialect::Pdb);
    assert_eq!(
        unknown_error.kind,
        PdbErrorKind::UnknownRecord("FOOBAR".into())
    );
    assert_eq!(unknown_error.line, 2);
    let torsion = text.replace("REMARK   1 hand-written", "ROOT");
    assert_eq!(
        error(&torsion, PdbDialect::Pdb).kind,
        PdbErrorKind::TorsionTreeInPdbDialect
    );
    let duplicate = text.replace("ATOM      2  CA", "ATOM      1  CA");
    assert!(matches!(
        error(&duplicate, PdbDialect::Pdb).kind,
        PdbErrorKind::DuplicateSerial { serial: 1, .. }
    ));
    let bad_element = text.replace("          ZN2+", "          XX2+");
    assert_eq!(
        error(&bad_element, PdbDialect::Pdb).kind,
        PdbErrorKind::InvalidElement("XX".into())
    );
    let bad_charge = text.replace("          ZN2+", "          ZN+2");
    assert_eq!(
        error(&bad_charge, PdbDialect::Pdb).kind,
        PdbErrorKind::InvalidCharge("+2".into())
    );
    let legacy_conect = text.replace(
        &conect(10, &[14]),
        &(conect(10, &[14]) + "                   7"),
    );
    assert_eq!(
        error(&legacy_conect, PdbDialect::Pdb).kind,
        PdbErrorKind::UnsupportedConectColumns
    );
    let nan = text.replace("   1.000  -1.000", "     nan  -1.000");
    assert!(matches!(
        error(&nan, PdbDialect::Pdb).kind,
        PdbErrorKind::InvalidNumber { field: "x", .. }
    ));
    let non_ascii = text.replace("   1.000  -1.000", "   1.0é0  -1.000");
    assert_eq!(
        error(&non_ascii, PdbDialect::Pdb).kind,
        PdbErrorKind::NonAsciiField { field: "x" }
    );
    assert_eq!(
        error("ATOM      1\n", PdbDialect::Pdb).kind,
        PdbErrorKind::MissingField { field: "atom name" }
    );
    assert_eq!(
        error("REMARK only\n", PdbDialect::Pdb).kind,
        PdbErrorKind::NoAtomRecords
    );

    // CONECT references are resolved, never guessed.
    let missing = text.replace(&conect(10, &[14]), &conect(10, &[99]));
    let records = parse_pdb_raw_records(missing.as_bytes(), PdbDialect::Pdb).unwrap();
    assert!(matches!(
        ChemicalState::from_pdb_records(&records, PdbModelSelection::NoModelRecords),
        Err(StateError::ConectUnknownSerial { serial: 99, .. })
    ));
    let self_bond = text.replace(&conect(10, &[14]), &conect(10, &[10]));
    let records = parse_pdb_raw_records(self_bond.as_bytes(), PdbDialect::Pdb).unwrap();
    assert!(matches!(
        ChemicalState::from_pdb_records(&records, PdbModelSelection::NoModelRecords),
        Err(StateError::ConectSelfBond { serial: 10, .. })
    ));
}

#[test]
fn pdb_models_require_explicit_selection() {
    let atom = |serial, xyz| {
        pdb_atom(
            "ATOM", serial, " N  ", ' ', "GLY", 'A', 1, xyz, 1.0, "N", "",
        )
    };
    let text = [
        "MODEL        1".to_owned(),
        atom(1, [1.0, 2.0, 3.0]),
        "ENDMDL".to_owned(),
        "MODEL        2".to_owned(),
        atom(1, [4.0, 5.0, 6.0]),
        "ENDMDL".to_owned(),
        "END".to_owned(),
    ]
    .join("\n");
    let records = parse_pdb_raw_records(text.as_bytes(), PdbDialect::Pdb).unwrap();
    assert_eq!(records.inspect().models, [1, 2]);
    assert_eq!(
        ChemicalState::from_pdb_records(&records, PdbModelSelection::NoModelRecords),
        Err(StateError::ModelSelectionRequired { models: vec![1, 2] })
    );
    let second = ChemicalState::from_pdb_records(&records, PdbModelSelection::Model(2)).unwrap();
    assert_eq!(ids(&second), [2]);
    assert_eq!(second.atoms[0].position, fd_core::Vec3::new(4.0, 5.0, 6.0));
    assert_eq!(second.provenance.selection, SourceSelection::PdbModel(2));
    assert_eq!(
        ChemicalState::from_pdb_records(&records, PdbModelSelection::Model(3)),
        Err(StateError::ModelNotFound(3))
    );
    let plain = pdb_state(&synthetic_pdb());
    assert_eq!(
        plain.provenance.selection,
        SourceSelection::PdbWithoutModels
    );

    let unterminated = text.replace("ENDMDL\nEND", "END");
    let kinds = |input: &str| {
        parse_pdb_raw_records(input.as_bytes(), PdbDialect::Pdb)
            .unwrap_err()
            .kind
    };
    assert!(matches!(
        kinds(&unterminated),
        PdbErrorKind::UnterminatedModel { serial: 2 } | PdbErrorKind::RecordAfterEnd { .. }
    ));
    let unterminated = text.replace("ENDMDL\nEND", "");
    assert_eq!(
        kinds(&unterminated),
        PdbErrorKind::UnterminatedModel { serial: 2 }
    );
    let outside = format!("{}\n{text}", atom(9, [0.0, 0.0, 0.0]));
    assert_eq!(kinds(&outside), PdbErrorKind::AtomsOutsideModel);
    let nested = text.replacen("ENDMDL\n", "", 1);
    assert_eq!(kinds(&nested), PdbErrorKind::NestedModel);
}

// ---------------------------------------------------------------- policy

#[test]
fn strict_policy_lists_every_unresolved_choice() {
    let state = pdb_state(&synthetic_pdb());
    let strict = PreparationPolicy::unspecified(PreparationMode::Strict, "strict-v1");
    let error = apply_preparation_policy(&state, &strict).unwrap_err();
    assert!(error
        .issues
        .iter()
        .all(|issue| matches!(issue, PolicyIssue::Unresolved { .. })));
    assert_eq!(
        issue_choices(&error),
        BTreeSet::from([
            PolicyChoice::Coordinates,
            PolicyChoice::Chains,
            PolicyChoice::Altloc,
            PolicyChoice::Hetero,
            PolicyChoice::Disulfides,
            PolicyChoice::Protonation,
            PolicyChoice::FormalCharges,
        ])
    );

    let explicit = PreparationPolicy {
        chains: ChainPolicy::Only(BTreeSet::from(['A'])),
        altloc: AltlocPolicy::Select('B'),
        hetero: HeteroPolicy::Explicit {
            keep: BTreeSet::from(["ZN".to_owned()]),
            remove: BTreeSet::from(["HOH".to_owned()]),
        },
        disulfides: DisulfidePolicy::DeclaredOnly,
        ..explicit_policy(PreparationMode::Strict)
    };
    let derived = apply_preparation_policy(&state, &explicit).unwrap();
    assert_eq!(ids(&derived), [1, 2, 3, 4, 5, 6, 7, 9, 10, 14]);
    assert_eq!(derived.bonds.len(), 1);
    let lineage = derived.lineage.as_ref().unwrap();
    assert_eq!(lineage.parent_state_id, state.state_id);
    assert_ne!(derived.state_id, state.state_id);
    let removed: Vec<(usize, RemovalReason)> = lineage
        .atom_map
        .iter()
        .filter_map(|entry| entry.removal.map(|reason| (entry.parent.0, reason)))
        .collect();
    assert_eq!(
        removed,
        [
            (8, RemovalReason::AlternateLocationNotSelected),
            (11, RemovalReason::ChainNotSelected),
            (12, RemovalReason::ChainNotSelected),
            (13, RemovalReason::HeteroResidueRemoved),
        ]
    );
    assert!(lineage
        .atom_map
        .iter()
        .all(|entry| entry.child == entry.removal.is_none().then_some(entry.parent)));
    assert_eq!(lineage.atom_map.len(), state.atoms.len());
}

#[test]
fn auto_policy_retains_supplied_state_and_fails_on_ambiguity() {
    let state = pdb_state(&synthetic_pdb());
    let auto = PreparationPolicy::unspecified(PreparationMode::Auto, "auto-v1");
    let error = apply_preparation_policy(&state, &auto).unwrap_err();
    assert!(matches!(
        error.issues.as_slice(),
        [PolicyIssue::Unresolved {
            choice: PolicyChoice::Altloc,
            ..
        }]
    ));

    let select = PreparationPolicy {
        altloc: AltlocPolicy::Select('A'),
        ..auto.clone()
    };
    let derived = apply_preparation_policy(&state, &select).unwrap();
    // Only the unselected alternate is removed: hetero residues, chains,
    // charges and hydrogens are retained as supplied, and every choice logged.
    assert_eq!(ids(&derived), [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14]);
    let logged: BTreeSet<PolicyChoice> = derived
        .provenance
        .decisions
        .iter()
        .map(|decision| decision.choice)
        .collect();
    assert!(logged.is_superset(&BTreeSet::from([
        PolicyChoice::Coordinates,
        PolicyChoice::Chains,
        PolicyChoice::Altloc,
        PolicyChoice::Hetero,
        PolicyChoice::Disulfides,
        PolicyChoice::Protonation,
        PolicyChoice::FormalCharges,
    ])));
    assert_eq!(
        derived.atom(AtomId(14)).unwrap().formal_charge,
        Declared::Known(2)
    );
    assert_eq!(
        derived.atom(AtomId(12)).unwrap().formal_charge,
        Declared::Unknown
    );

    // Prepared mode never removes atoms.
    let prepared = PreparationPolicy {
        mode: PreparationMode::Prepared,
        ..select.clone()
    };
    let error = apply_preparation_policy(&state, &prepared).unwrap_err();
    assert!(issue_choices(&error).contains(&PolicyChoice::Mode));

    // Explicit options are checked against the input.
    let checks: Vec<(PreparationPolicy, PolicyChoice)> = vec![
        (
            PreparationPolicy {
                chains: ChainPolicy::Only(BTreeSet::from(['C'])),
                ..auto.clone()
            },
            PolicyChoice::Chains,
        ),
        (
            PreparationPolicy {
                altloc: AltlocPolicy::Select('C'),
                ..auto.clone()
            },
            PolicyChoice::Altloc,
        ),
        (
            PreparationPolicy {
                altloc: AltlocPolicy::RequireNone,
                ..auto.clone()
            },
            PolicyChoice::Altloc,
        ),
        (
            PreparationPolicy {
                hetero: HeteroPolicy::Explicit {
                    keep: BTreeSet::from(["ZN".to_owned(), "HEM".to_owned()]),
                    remove: BTreeSet::from(["HOH".to_owned()]),
                },
                ..select.clone()
            },
            PolicyChoice::Hetero,
        ),
        (
            PreparationPolicy {
                hetero: HeteroPolicy::Explicit {
                    keep: BTreeSet::from(["ZN".to_owned()]),
                    remove: BTreeSet::new(),
                },
                ..select.clone()
            },
            PolicyChoice::Hetero,
        ),
        (
            PreparationPolicy {
                hetero: HeteroPolicy::Explicit {
                    keep: BTreeSet::from(["ZN".to_owned(), "HOH".to_owned()]),
                    remove: BTreeSet::from(["HOH".to_owned()]),
                },
                ..select.clone()
            },
            PolicyChoice::Hetero,
        ),
        (
            PreparationPolicy {
                components: ComponentPolicy::RequireSingle,
                ..select.clone()
            },
            PolicyChoice::Components,
        ),
        (
            PreparationPolicy {
                policy_id: " ".into(),
                ..select.clone()
            },
            PolicyChoice::PolicyId,
        ),
    ];
    for (policy, choice) in checks {
        let error = apply_preparation_policy(&state, &policy).unwrap_err();
        assert_eq!(issue_choices(&error), BTreeSet::from([choice]), "{error}");
    }
}

#[test]
fn unexecutable_options_fail_in_every_mode() {
    let pdb = pdb_state(&synthetic_pdb());
    let ligand =
        ChemicalState::from_sdf_record(&parse_sdf_v2000(GLY_3D.as_bytes()).unwrap(), 1).unwrap();
    type Set = fn(&mut PreparationPolicy);
    let unsupported: [(Set, PolicyChoice); 4] = [
        (
            |p| p.protonation = ProtonationPolicy::AddHydrogens,
            PolicyChoice::Protonation,
        ),
        (
            |p| p.protonation = ProtonationPolicy::AssignAtPh(7.4),
            PolicyChoice::Protonation,
        ),
        (
            |p| p.formal_charges = FormalChargePolicy::Neutralize,
            PolicyChoice::FormalCharges,
        ),
        (
            |p| p.disulfides = DisulfidePolicy::InferFromGeometry,
            PolicyChoice::Disulfides,
        ),
    ];
    for mode in [
        PreparationMode::Prepared,
        PreparationMode::Strict,
        PreparationMode::Auto,
    ] {
        for (set, choice) in unsupported {
            for state in [&pdb, &ligand] {
                let mut policy = PreparationPolicy::unspecified(mode, "p");
                set(&mut policy);
                let error = apply_preparation_policy(state, &policy).unwrap_err();
                assert!(
                    error.issues.iter().any(|issue| matches!(
                        issue,
                        PolicyIssue::Unsupported { choice: c, .. } if *c == choice
                    )),
                    "{mode:?} {choice:?}: {error}"
                );
            }
        }
    }
    // Receptor-only options on a ligand are not silently ignored.
    let chains = PreparationPolicy {
        chains: ChainPolicy::All,
        ..explicit_policy(PreparationMode::Auto)
    };
    let error = apply_preparation_policy(&ligand, &chains).unwrap_err();
    assert!(matches!(
        error.issues.as_slice(),
        [PolicyIssue::NotApplicable {
            choice: PolicyChoice::Chains,
            ..
        }]
    ));
    // Prepared mode on a fully specified ligand validates without change.
    let prepared =
        apply_preparation_policy(&ligand, &explicit_policy(PreparationMode::Prepared)).unwrap();
    assert_eq!(prepared.atoms, ligand.atoms);
    assert_eq!(prepared.bonds, ligand.bonds);
}

// ---------------------------------------------------------------- real fixtures

/// Independent scan: ATOM/HETATM lines, chain (column 22) and altloc (17).
fn scan_pdbqt(text: &str) -> (usize, BTreeMap<char, usize>, BTreeSet<char>) {
    let mut count = 0;
    let mut chains = BTreeMap::new();
    let mut altlocs = BTreeSet::new();
    for line in text.lines() {
        if line.starts_with("ATOM") || line.starts_with("HETATM") {
            count += 1;
            let bytes = line.as_bytes();
            *chains.entry(bytes[21] as char).or_insert(0) += 1;
            if bytes[16] != b' ' {
                altlocs.insert(bytes[16] as char);
            }
        }
    }
    (count, chains, altlocs)
}

#[test]
fn pdbqt_fixtures_expose_chains_and_altlocs_but_not_charge_or_type_columns() {
    // (id, receptor atoms, chains) from fixtures/pdb_complexes/README.md.
    for (id, atoms, chains) in [("10gs", 3972, "AB"), ("3ptb", 2010, "A")] {
        let path = fixture(&format!("{id}/receptor.pdbqt"));
        let bytes = fs::read(&path).unwrap();
        let text = String::from_utf8(bytes.clone()).unwrap();
        let detection = detect_input_format(&path, &bytes).unwrap();
        assert_eq!(detection.format, InputFormat::PreparedPdbqtFdmol);

        let records = parse_pdb_raw_records(&bytes, PdbDialect::PdbqtCoordinatesOnly).unwrap();
        let manifest = fs::read_to_string(fixture(&format!("{id}/receptor.fdmol"))).unwrap();
        let declared_sha = manifest
            .lines()
            .find_map(|line| line.strip_prefix("input_sha256 "))
            .unwrap();
        assert_eq!(records.source_sha256, declared_sha);

        let (count, scanned_chains, scanned_altlocs) = scan_pdbqt(&text);
        assert_eq!((records.atoms.len(), count), (atoms, atoms));
        let inspection = records.inspect();
        assert_eq!(inspection.chains, scanned_chains);
        assert_eq!(inspection.chains.keys().collect::<String>(), chains);
        assert!(scanned_altlocs.is_empty() && inspection.altlocs.is_empty());
        assert!(inspection.models.is_empty());
        // PDBQT columns 67-80 are partial charge and AD type: never read.
        assert!(records
            .atoms
            .iter()
            .all(|atom| atom.element.is_unknown() && atom.formal_charge.is_unknown()));

        // Coordinates of the last atom, from a whitespace split of its line.
        let last = text
            .lines()
            .rev()
            .find(|line| line.starts_with("ATOM"))
            .unwrap();
        let fields: Vec<&str> = last.split_whitespace().collect();
        let xyz: Vec<f64> = fields[6..9].iter().map(|f| f.parse().unwrap()).collect();
        let parsed = records.atoms.last().unwrap().position;
        assert_eq!([parsed.x, parsed.y, parsed.z], [xyz[0], xyz[1], xyz[2]]);

        // The same bytes are not PDB: columns 67-72 hold the partial charge.
        let error = parse_pdb_raw_records(&bytes, PdbDialect::Pdb).unwrap_err();
        assert_eq!((error.line, error.kind), (1, PdbErrorKind::LooksLikePdbqt));

        let state =
            ChemicalState::from_pdb_records(&records, PdbModelSelection::NoModelRecords).unwrap();
        let auto = PreparationPolicy::unspecified(PreparationMode::Auto, "auto-v1");
        let derived = apply_preparation_policy(&state, &auto).unwrap();
        assert_eq!(derived.atoms.len(), atoms);
        assert!(derived
            .provenance
            .notes
            .iter()
            .any(|note| note.contains("PDBQT")));
    }

    // 3PTB's structural calcium: atom name and residue "CA", AD type "Ca" in
    // the PDBQT columns. The gateway reports neither carbon nor calcium.
    let bytes = fs::read(fixture("3ptb/receptor.pdbqt")).unwrap();
    let records = parse_pdb_raw_records(&bytes, PdbDialect::PdbqtCoordinatesOnly).unwrap();
    let calcium = records
        .atoms
        .iter()
        .find(|atom| atom.info.residue_name == "CA")
        .unwrap();
    assert_eq!((calcium.info.serial, calcium.info.residue_seq), (2010, 480));
    assert_eq!(calcium.element, Declared::Unknown);

    // A ligand PDBQT: torsion-tree records retained, not interpreted.
    let ligand = fs::read_to_string(fixture("3ptb/ligand.pdbqt")).unwrap();
    let records =
        parse_pdb_raw_records(ligand.as_bytes(), PdbDialect::PdbqtCoordinatesOnly).unwrap();
    let (count, _, _) = scan_pdbqt(&ligand);
    assert_eq!(records.atoms.len(), count);
    let torsion = records
        .other
        .iter()
        .filter(|record| record.class == OtherRecordClass::PdbqtTorsionTree)
        .count();
    let expected_torsion = ligand
        .lines()
        .filter(|line| {
            ["ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF"]
                .contains(&line.split_whitespace().next().unwrap_or(""))
        })
        .count();
    assert_eq!(torsion, expected_torsion);
    assert!(torsion > 0);
}

// ---------------------------------------------------------------- robustness

#[test]
fn readers_never_panic_on_truncated_or_non_ascii_input() {
    let pdb = synthetic_pdb();
    let pdbqt = fs::read(fixture("3ptb/ligand.pdbqt")).unwrap();
    let inputs: [&[u8]; 4] = [GLY_3D.as_bytes(), V3000.as_bytes(), pdb.as_bytes(), &pdbqt];
    let exercise = |bytes: &[u8]| {
        let _ = parse_sdf_v2000(bytes);
        let _ = parse_pdb_raw_records(bytes, PdbDialect::Pdb);
        let _ = parse_pdb_raw_records(bytes, PdbDialect::PdbqtCoordinatesOnly);
        for name in ["a.sdf", "a.pdb", "a.pdbqt", "a.smi", "a.mol2"] {
            let _ = detect_input_format(Path::new(name), bytes);
        }
    };
    for input in inputs {
        for end in 0..=input.len() {
            exercise(&input[..end]);
        }
        // Invalid UTF-8 and a multibyte character straddling column limits.
        for insert in [&[0xff_u8][..], "é".as_bytes(), "€".as_bytes()] {
            for position in (0..input.len()).step_by(3) {
                let mut corrupted = input[..position].to_vec();
                corrupted.extend_from_slice(insert);
                corrupted.extend_from_slice(&input[position..]);
                exercise(&corrupted);
            }
        }
    }
}

// ---------------------------------------------------------------- adapter contract

fn allowlist() -> AdapterCommandAllowlist {
    AdapterCommandAllowlist::new(["/opt/fd/bin/prepare-ligand", "fd-prepare"]).unwrap()
}

fn base_request() -> ChemistryAdapterRequest {
    ChemistryAdapterRequest {
        adapter_name: "rdkit-meeko".into(),
        adapter_version: "0.1.0".into(),
        environment_lock_sha256: "a".repeat(64),
        command: "/opt/fd/bin/prepare-ligand".into(),
        args: vec!["--input".into(), "ligand.sdf".into()],
        source_sha256: sha256_hex(GLY_3D.as_bytes()),
        role: MoleculeRole::Ligand,
        selection: SourceSelection::SdfRecord(1),
        policy: explicit_policy(PreparationMode::Strict),
        scorer_requirement: "vina-xs-bb64e5e-v1".into(),
        seed: Some(7),
        settings: BTreeMap::from([("charge_model".into(), "gasteiger".into())]),
        limits: AdapterLimits {
            timeout_ms: 60_000,
            max_stdout_bytes: 1 << 20,
            max_stderr_bytes: 1 << 20,
            max_output_bytes: 1 << 26,
        },
    }
}

#[test]
fn adapter_cache_key_changes_with_every_key_field() {
    let list = allowlist();
    let base = base_request();
    let key = base.cache_key(&list).unwrap();
    assert_eq!(key, base_request().cache_key(&list).unwrap());
    assert_eq!(key.as_str().len(), 64);

    type Mutation = fn(&mut ChemistryAdapterRequest);
    let mutations: Vec<(&str, Mutation)> = vec![
        ("adapter_name", |r| r.adapter_name = "other".into()),
        ("adapter_version", |r| r.adapter_version = "0.1.1".into()),
        ("environment_lock", |r| {
            r.environment_lock_sha256 = "b".repeat(64)
        }),
        ("command", |r| r.command = "fd-prepare".into()),
        ("args value", |r| r.args[1] = "other.sdf".into()),
        ("args split", |r| r.args = vec!["--inputligand.sdf".into()]),
        ("args boundary", |r| {
            r.args = vec!["--inputl".into(), "igand.sdf".into()]
        }),
        ("args extra empty", |r| r.args.push(String::new())),
        ("source", |r| r.source_sha256 = "c".repeat(64)),
        ("role", |r| r.role = MoleculeRole::Receptor),
        ("selection", |r| r.selection = SourceSelection::SdfRecord(2)),
        ("selection kind", |r| {
            r.selection = SourceSelection::WholeInput
        }),
        ("mode", |r| r.policy.mode = PreparationMode::Auto),
        ("policy_id", |r| {
            r.policy.policy_id = "test-policy-v2".into()
        }),
        ("coordinates", |r| {
            r.policy.coordinates = CoordinatePolicy::Allow2d
        }),
        ("chains", |r| r.policy.chains = ChainPolicy::All),
        ("chain ids", |r| {
            r.policy.chains = ChainPolicy::Only(BTreeSet::from(['A']))
        }),
        ("altloc", |r| r.policy.altloc = AltlocPolicy::Select('A')),
        ("protonation", |r| {
            r.policy.protonation = ProtonationPolicy::AssignAtPh(7.4)
        }),
        ("formal_charges", |r| {
            r.policy.formal_charges = FormalChargePolicy::Unspecified
        }),
        ("disulfides", |r| {
            r.policy.disulfides = DisulfidePolicy::DeclaredOnly
        }),
        ("hetero", |r| r.policy.hetero = HeteroPolicy::KeepAll),
        ("components", |r| {
            r.policy.components = ComponentPolicy::KeepAll
        }),
        ("scorer", |r| r.scorer_requirement = "vinardo".into()),
        ("seed none", |r| r.seed = None),
        ("seed value", |r| r.seed = Some(8)),
        ("settings value", |r| {
            r.settings.insert("charge_model".into(), "zero".into());
        }),
        ("settings extra", |r| {
            r.settings.insert("schema".into(), "fdmol-v1".into());
        }),
        ("settings boundary", |r| {
            r.settings = BTreeMap::from([("charge_modelg".into(), "asteiger".into())]);
        }),
    ];
    let mut seen = BTreeMap::from([(key.clone(), "base")]);
    for (label, mutate_request) in mutations {
        let mut request = base_request();
        mutate_request(&mut request);
        let changed = request.cache_key(&list).unwrap();
        if let Some(previous) = seen.insert(changed, label) {
            panic!("{label} produced the same key as {previous}");
        }
    }
    // Nested policy sets are part of the key too.
    let hetero = |keep: &[&str], remove: &[&str]| {
        let mut request = base_request();
        request.policy.hetero = HeteroPolicy::Explicit {
            keep: keep.iter().map(|s| s.to_string()).collect(),
            remove: remove.iter().map(|s| s.to_string()).collect(),
        };
        request.cache_key(&list).unwrap()
    };
    assert_ne!(hetero(&["ZN"], &["HOH"]), hetero(&["ZN", "HOH"], &[]));
    assert_ne!(hetero(&["ZN"], &["HOH"]), hetero(&["HOH"], &["ZN"]));

    // Limits bound success or failure, not output content.
    let mut limits = base_request();
    limits.limits.timeout_ms = 120_000;
    assert_eq!(limits.cache_key(&list).unwrap(), key);
}

#[test]
fn adapter_requests_are_validated_before_keying() {
    let list = allowlist();
    let rejects = |mutate_request: fn(&mut ChemistryAdapterRequest)| {
        let mut request = base_request();
        mutate_request(&mut request);
        let validated = request.validate(&list);
        assert!(validated.is_err());
        assert_eq!(request.cache_key(&list).err(), validated.err());
    };
    rejects(|r| r.command = "/usr/bin/python3".into());
    rejects(|r| r.command = "bin/prepare".into());
    rejects(|r| r.command = "fd-prepare ; rm -rf /".into());
    rejects(|r| r.args.push("a\0b".into()));
    rejects(|r| r.args = vec![String::new(); MAX_ADAPTER_ARGS + 1]);
    rejects(|r| r.args.push("x".repeat(MAX_ADAPTER_ARG_BYTES + 1)));
    rejects(|r| r.source_sha256 = "A".repeat(64));
    rejects(|r| r.environment_lock_sha256 = "abc".into());
    rejects(|r| r.adapter_name = " ".into());
    rejects(|r| r.policy.policy_id = String::new());
    rejects(|r| {
        r.settings.insert(String::new(), "x".into());
    });
    rejects(|r| r.limits.timeout_ms = 0);
    rejects(|r| r.limits.timeout_ms = MAX_ADAPTER_TIMEOUT_MS + 1);
    rejects(|r| r.limits.max_stdout_bytes = MAX_ADAPTER_STDOUT_BYTES + 1);
    rejects(|r| r.limits.max_stderr_bytes = 0);
    rejects(|r| r.limits.max_output_bytes = MAX_ADAPTER_OUTPUT_BYTES + 1);

    assert_eq!(
        AdapterCommandAllowlist::new(Vec::<String>::new()),
        Err(AdapterContractError::EmptyAllowlist)
    );
    for program in ["", "rel/prog", "/opt/../bin/x", "/opt//x", "prog name"] {
        assert!(
            matches!(
                AdapterCommandAllowlist::new([program]),
                Err(AdapterContractError::InvalidProgram { .. })
            ),
            "{program:?}"
        );
    }
}

// ------------------------------------------------- review-gate regressions

#[test]
fn pdb_truncated_coordinate_field_is_rejected() {
    let line = pdb_atom(
        "ATOM",
        1,
        " N  ",
        ' ',
        "GLY",
        'A',
        1,
        [1.0, 2.0, 36.895],
        1.0,
        "N",
        "",
    );
    assert_eq!(&line[46..54], "  36.895");
    assert!(parse_pdb_raw_records(line.as_bytes(), PdbDialect::Pdb).is_ok());
    // Cut mid-z (byte 53): must not silently become 36.89.
    let error = parse_pdb_raw_records(&line.as_bytes()[..53], PdbDialect::Pdb).unwrap_err();
    assert!(matches!(
        error.kind,
        PdbErrorKind::MissingField { field: "z" }
    ));
    // Trailing optional columns may still be absent.
    assert!(parse_pdb_raw_records(&line.as_bytes()[..54], PdbDialect::Pdb).is_ok());
}

fn pdbqt_atom_with_charge(charge: f64) -> String {
    let prefix = pdb_atom(
        "ATOM",
        1,
        " C  ",
        ' ',
        "GLY",
        'A',
        1,
        [1.0, 2.0, 3.0],
        1.0,
        "",
        "",
    );
    format!("{}  {charge:>8.5} C ", &prefix[..66])
}

#[test]
fn pdbqt_eight_column_charge_matches_importer() {
    let line = pdbqt_atom_with_charge(-0.12345);
    assert_eq!(&line[68..76], aligned(&line));
    assert!(fd_chem::parse_atom_record(&line).is_ok());
    let detection = detect_input_format(Path::new("rec.pdbqt"), line.as_bytes()).unwrap();
    assert_eq!(detection.format, InputFormat::PreparedPdbqtFdmol);
    let records = parse_pdb_raw_records(line.as_bytes(), PdbDialect::PdbqtCoordinatesOnly).unwrap();
    assert_eq!(records.atoms.len(), 1);
}

fn aligned(line: &str) -> &str {
    assert_eq!(line.len(), 79);
    "-0.12345"
}

#[test]
fn pdb_conect_is_scoped_to_its_model() {
    let atom = |serial, x| {
        pdb_atom(
            "ATOM",
            serial,
            " C  ",
            ' ',
            "GLY",
            'A',
            1,
            [x, 0.0, 0.0],
            1.0,
            "C",
            "",
        )
    };
    let text = [
        "MODEL        1".to_owned(),
        atom(1, 0.0),
        atom(2, 1.0),
        atom(3, 2.0),
        conect(1, &[2]),
        "ENDMDL".to_owned(),
        "MODEL        2".to_owned(),
        atom(1, 0.0),
        atom(2, 1.0),
        atom(3, 2.0),
        conect(1, &[3]),
        "ENDMDL".to_owned(),
        "END".to_owned(),
    ]
    .join("\n");
    let records = parse_pdb_raw_records(text.as_bytes(), PdbDialect::Pdb).unwrap();
    let pairs = |model| {
        let state =
            ChemicalState::from_pdb_records(&records, PdbModelSelection::Model(model)).unwrap();
        state
            .bonds
            .iter()
            .map(|bond| (bond.first.0, bond.second.0))
            .collect::<Vec<_>>()
    };
    assert_eq!(pairs(1), [(1, 2)]);
    assert_eq!(pairs(2), [(4, 6)]);
}

#[test]
fn policy_rejects_empty_retained_state() {
    let water = [
        pdb_atom(
            "HETATM", 1, " O  ", ' ', "HOH", 'A', 1, [0.0; 3], 1.0, "O", "",
        ),
        "END".to_owned(),
    ]
    .join("\n");
    let state = pdb_state(&water);
    let base = PreparationPolicy::unspecified(PreparationMode::Auto, "empty-v1");
    let remove_water = PreparationPolicy {
        hetero: HeteroPolicy::Explicit {
            keep: BTreeSet::new(),
            remove: BTreeSet::from(["HOH".to_owned()]),
        },
        ..base.clone()
    };
    let error = apply_preparation_policy(&state, &remove_water).unwrap_err();
    assert!(issue_choices(&error).contains(&PolicyChoice::Hetero));

    let no_chain = PreparationPolicy {
        chains: ChainPolicy::Only(BTreeSet::new()),
        ..base.clone()
    };
    let error = apply_preparation_policy(&state, &no_chain).unwrap_err();
    assert!(issue_choices(&error).contains(&PolicyChoice::Chains));

    let unmatched = PreparationPolicy {
        chains: ChainPolicy::Only(BTreeSet::from(['Z'])),
        ..base
    };
    assert!(apply_preparation_policy(&state, &unmatched).is_err());
}

#[test]
fn pdb_truncated_conect_serial_is_rejected() {
    let mut text = String::new();
    for serial in [1u32, 2, 23] {
        text.push_str(&pdb_atom(
            "ATOM",
            serial,
            " CA ",
            ' ',
            "GLY",
            'A',
            serial as i32,
            [0.0, 0.0, f64::from(serial)],
            1.0,
            "C",
            "",
        ));
        text.push('\n');
    }
    let full = format!("{text}{}\n", conect(1, &[23]));
    assert!(parse_pdb_raw_records(full.as_bytes(), PdbDialect::Pdb).is_ok());
    // `CONECT    1   2` is `CONECT    1   23` cut mid-serial.
    let truncated = format!("{text}{}\n", &conect(1, &[23])[..15]);
    assert_eq!(truncated.lines().last().unwrap(), "CONECT    1   2");
    let error = parse_pdb_raw_records(truncated.as_bytes(), PdbDialect::Pdb).unwrap_err();
    assert!(matches!(
        error.kind,
        PdbErrorKind::MissingField {
            field: "CONECT partner"
        }
    ));
    let short_base = format!("{text}CONECT  1\n");
    assert!(parse_pdb_raw_records(short_base.as_bytes(), PdbDialect::Pdb).is_err());
}

#[test]
fn explicit_require_3d_records_coordinates_decision() {
    let state = pdb_state(&synthetic_pdb());
    let policy = PreparationPolicy {
        altloc: AltlocPolicy::Select('A'),
        ..explicit_policy(PreparationMode::Auto)
    };
    let derived = apply_preparation_policy(&state, &policy).unwrap();
    assert!(derived
        .provenance
        .decisions
        .iter()
        .any(|d| d.choice == PolicyChoice::Coordinates));
}

#[test]
fn pdb_partially_present_optional_fixed_width_fields_are_rejected() {
    let line = pdb_atom(
        "HETATM",
        1,
        "CA  ",
        ' ',
        "CA",
        'A',
        1,
        [1.0, 2.0, 3.0],
        1.0,
        "CA",
        "2+",
    );
    let line = format!("{}SEG1{}", &line[..72], &line[76..]);
    assert_eq!(&line[72..80], "SEG1CA2+");
    let parse = |text: &str| parse_pdb_raw_records(text.as_bytes(), PdbDialect::Pdb);
    assert!(parse(&line).is_ok());
    // Wholly absent or blank-padded optional tails stay valid.
    for cut in [54, 60, 66, 72, 76] {
        assert!(parse(&line[..cut]).is_ok(), "cut at {cut}");
    }
    assert!(parse(&format!("{}   ", &line[..76])).is_ok());
    // Calcium cut to `C` must not become carbon; likewise every other field.
    for (cut, label) in [
        (57, "occupancy"),
        (62, "tempFactor"),
        (74, "segment"),
        (77, "element"),
        (79, "charge"),
    ] {
        assert!(parse(&line[..cut]).is_err(), "{label} cut at {cut}");
    }
}

#[test]
fn pdb_truncated_model_serial_and_conect_tail_are_rejected() {
    let atom = pdb_atom(
        "ATOM",
        1,
        " N  ",
        ' ',
        "GLY",
        'A',
        1,
        [1.0, 2.0, 3.0],
        1.0,
        "N",
        "",
    );
    // MODEL serial is the fixed 4-column field 11-14: a cut or shifted serial is rejected.
    let model = |head: &str| format!("{head}\n{atom}\nENDMDL");
    assert!(parse_pdb_raw_records(model("MODEL       12").as_bytes(), PdbDialect::Pdb).is_ok());
    assert!(parse_pdb_raw_records(model("MODEL       1").as_bytes(), PdbDialect::Pdb).is_err());
    assert!(parse_pdb_raw_records(model("MODEL       12 3").as_bytes(), PdbDialect::Pdb).is_err());
    assert!(parse_pdb_raw_records(model("MODEL    1   12").as_bytes(), PdbDialect::Pdb).is_err());
    // A CONECT partner cut mid-field is rejected, not read as another atom.
    let cut = format!("{atom}\nCONECT    1    2   3");
    assert!(parse_pdb_raw_records(cut.as_bytes(), PdbDialect::Pdb).is_err());
}

#[test]
fn sdf_truncated_fixed_width_field_is_rejected() {
    let ok = benzene("  3");
    assert!(parse_sdf_v2000((ok).as_bytes()).is_ok());
    // Cut mid-coordinate on the first atom line (line index 4): `0.0000` -> `0.00`.
    let mut lines: Vec<String> = ok.lines().map(str::to_owned).collect();
    let atom = lines[4].clone();
    lines[4] = atom[..atom.len().min(7)].to_owned();
    assert!(parse_sdf_v2000((lines.join("\n")).as_bytes()).is_err());
}

#[test]
fn retention_summary_counts_describe_retained_atoms_only() {
    let state = pdb_state(&synthetic_pdb());
    let policy = PreparationPolicy {
        chains: ChainPolicy::Only(BTreeSet::from(['A'])),
        altloc: AltlocPolicy::Select('B'),
        hetero: HeteroPolicy::Explicit {
            keep: BTreeSet::from(["ZN".to_owned()]),
            remove: BTreeSet::from(["HOH".to_owned()]),
        },
        disulfides: DisulfidePolicy::DeclaredOnly,
        ..explicit_policy(PreparationMode::Strict)
    };
    let derived = apply_preparation_policy(&state, &policy).unwrap();
    let unknown = derived
        .atoms
        .iter()
        .filter(|atom| atom.formal_charge.is_unknown())
        .count();
    let all_unknown = state
        .atoms
        .iter()
        .filter(|atom| atom.formal_charge.is_unknown())
        .count();
    assert!(
        unknown < all_unknown,
        "fixture must remove unknown-charge atoms"
    );
    let text = |choice| {
        format!(
            "{:?}",
            derived
                .provenance
                .decisions
                .iter()
                .find(|d| d.choice == choice)
                .unwrap()
        )
    };
    assert!(
        text(PolicyChoice::FormalCharges).contains(&format!("{unknown} undeclared")),
        "{}",
        text(PolicyChoice::FormalCharges)
    );
    let hydrogens = derived
        .atoms
        .iter()
        .filter(|atom| atom.element.known().is_some_and(|s| s == "H"))
        .count();
    assert!(text(PolicyChoice::Protonation).contains(&format!("{hydrogens} declared H")));
}

// ---------------------------------------------------------------- Wave F1: V3000, mmCIF, XYZ

/// Ethanol-like V3000 record: a continuation line (atom 3, `CHG=-1` split
/// across lines), mass, radical, parity, a stereo bond and one data item.
const V3000_ETHANOL: &str = "ethanol
     RDKit          3D

  0  0  0     0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 3 2 0 0 1
M  V30 BEGIN ATOM
M  V30 1 C 0.0 0.0 0.0 0 MASS=13 CFG=1
M  V30 2 C 1.5 0.0 0.0 0 RAD=2
M  V30 3 O 2.1 1.2 0.0 0 -
M  V30 CHG=-1 VAL=2
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2 CFG=1
M  V30 2 4 2 3
M  V30 END BOND
M  V30 END CTAB
M  END
> <ID>
eth-1

$$$$
";

fn v3000_error(input: &str) -> SdfError {
    parse_sdf_v3000(input.as_bytes()).expect_err("input must be rejected")
}

#[test]
fn sdf_v3000_parses_atoms_bonds_and_options() {
    let document = parse_sdf_v3000(V3000_ETHANOL.as_bytes()).unwrap();
    assert_eq!(document.version, SdfVersion::V3000);
    assert_eq!(document.source_sha256, sha256_hex(V3000_ETHANOL.as_bytes()));
    let record = document.single().unwrap();
    assert_eq!(record.dimensionality, Dimensionality::Declared3d);
    assert!(record.chiral_flag);
    assert_eq!(record.atoms.len(), 3);
    let [c1, c2, o3] = [&record.atoms[0], &record.atoms[1], &record.atoms[2]];
    assert_eq!((c1.number, c1.symbol.as_str()), (1, "C"));
    assert_eq!(c1.isotope, Isotope::MassNumber(13));
    assert_eq!(c1.stereo_parity, 1);
    assert_eq!(c2.radical, Radical::Doublet);
    assert_eq!(c2.position, fd_core::Vec3::new(1.5, 0.0, 0.0));
    assert_eq!((o3.formal_charge, o3.declared_valence), (-1, 2));
    assert_eq!(o3.line, 10, "atom line is where the logical line starts");
    assert_eq!(record.bonds.len(), 2);
    assert_eq!(record.bonds[0].order, DeclaredBondOrder::Single);
    assert_eq!(record.bonds[0].stereo, BondStereo::Up);
    assert_eq!(record.bonds[1].order, DeclaredBondOrder::Aromatic);
    assert_eq!((record.bonds[1].first, record.bonds[1].second), (2, 3));
    assert_eq!(record.data_items[0].name, "ID");

    let state = ChemicalState::from_sdf_record(&document, 1).unwrap();
    assert_eq!(state.provenance.reader, SourceReader::SdfV3000);
    assert_eq!(state.atoms.len(), 3);
    // The V2000 reader still refuses V3000 and vice versa.
    assert_eq!(
        parse_sdf_v2000(V3000_ETHANOL.as_bytes()).unwrap_err().kind,
        SdfErrorKind::V3000Unsupported
    );
    assert!(matches!(
        v3000_error(GLY_3D).kind,
        SdfErrorKind::UnknownCountsVersion(version) if version == "V2000"
    ));
}

#[test]
fn sdf_v3000_rejects_malformed_input_with_line_numbers() {
    let check = |from: &str, to: &str, line: usize, kind: SdfErrorKind| {
        let error = v3000_error(&mutate(V3000_ETHANOL, from, to));
        assert_eq!(error.kind, kind, "{from:?} -> {to:?}");
        assert_eq!(error.line, line, "{from:?} -> {to:?}");
        assert_eq!(error.record, 1);
    };
    // Truncated / mismatched counts.
    check(
        "COUNTS 3 2 0 0 1",
        "COUNTS 4 2 0 0 1",
        12,
        SdfErrorKind::CountMismatch {
            block: "ATOM",
            declared: 4,
            found: 3,
        },
    );
    check(
        "COUNTS 3 2 0 0 1",
        "COUNTS 2 2 0 0 1",
        10,
        SdfErrorKind::CountMismatch {
            block: "ATOM",
            declared: 2,
            found: 3,
        },
    );
    check(
        "COUNTS 3 2 0 0 1",
        "COUNTS 3 3 0 0 1",
        16,
        SdfErrorKind::CountMismatch {
            block: "BOND",
            declared: 3,
            found: 2,
        },
    );
    check(
        "COUNTS 3 2 0 0 1",
        "COUNTS 3 2 1 0 1",
        6,
        SdfErrorKind::QueryOrReactionField {
            field: "sgroup count",
            value: 1,
        },
    );
    // Bond endpoints out of range, self and duplicate bonds.
    check(
        "M  V30 2 4 2 3",
        "M  V30 2 4 2 4",
        15,
        SdfErrorKind::BondAtomOutOfRange { atom: 4 },
    );
    check(
        "M  V30 2 4 2 3",
        "M  V30 2 4 2 2",
        15,
        SdfErrorKind::SelfBond { atom: 2 },
    );
    check(
        "M  V30 2 4 2 3",
        "M  V30 2 4 2 1",
        15,
        SdfErrorKind::DuplicateBond {
            first: 2,
            second: 1,
        },
    );
    check(
        "M  V30 2 4 2 3",
        "M  V30 2 5 2 3",
        15,
        SdfErrorKind::QueryBondType(5),
    );
    // Non-finite and non-numeric coordinates, bad symbols and options.
    for text in ["NaN", "inf", "1e999", "abc"] {
        check(
            "M  V30 2 C 1.5 0.0 0.0 0 RAD=2",
            &format!("M  V30 2 C {text} 0.0 0.0 0 RAD=2"),
            9,
            SdfErrorKind::InvalidNumber {
                field: "x",
                text: text.to_owned(),
            },
        );
    }
    check(
        "M  V30 2 C 1.5",
        "M  V30 2 Xx 1.5",
        9,
        SdfErrorKind::UnsupportedAtomSymbol("Xx".to_owned()),
    );
    check(
        "M  V30 2 C 1.5",
        "M  V30 3 C 1.5",
        9,
        SdfErrorKind::AtomIndexNotSequential {
            expected: 2,
            found: 3,
        },
    );
    check(
        "RAD=2",
        "RAD=9",
        9,
        SdfErrorKind::InvalidV30Option {
            key: "RAD",
            text: "9".to_owned(),
        },
    );
    check(
        "RAD=2",
        "RGROUPS=(1 1)",
        9,
        SdfErrorKind::UnsupportedV30Option {
            block: "atom",
            key: "RGROUPS".to_owned(),
        },
    );
    check(
        "RAD=2",
        "RAD=2 RAD=1",
        9,
        SdfErrorKind::DuplicateV30Option("RAD".to_owned()),
    );
    // Malformed prefix and continuation lines.
    check(
        "M  V30 2 C 1.5 0.0 0.0 0 RAD=2",
        "M  V3 2 C 1.5 0.0 0.0 0 RAD=2",
        9,
        SdfErrorKind::MalformedV30Line,
    );
    check(
        "M  V30 CHG=-1 VAL=2\nM  V30 END ATOM",
        "M  V30 CHG=-1 VAL=2 -\nBOGUS\nM  V30 END ATOM",
        12,
        SdfErrorKind::MalformedContinuation,
    );
    // Block structure: END CTAB mismatches, unsupported and duplicate blocks.
    check(
        "M  V30 END CTAB\nM  END",
        "M  V30 END BOND\nM  END",
        17,
        SdfErrorKind::UnexpectedBlockKeyword {
            expected: "END CTAB",
            found: "END BOND".to_owned(),
        },
    );
    check(
        "M  V30 END CTAB\n",
        "",
        17,
        SdfErrorKind::UnexpectedBlockKeyword {
            expected: "END CTAB",
            found: "M  END".to_owned(),
        },
    );
    check(
        "M  V30 END CTAB",
        "M  V30 BEGIN SGROUP\nM  V30 END SGROUP\nM  V30 END CTAB",
        17,
        SdfErrorKind::UnsupportedBlock("SGROUP".to_owned()),
    );
    check(
        "M  V30 END CTAB",
        "M  V30 BEGIN BOND\nM  V30 END BOND\nM  V30 END CTAB",
        17,
        SdfErrorKind::DuplicateBlock("BOND"),
    );
    check(
        "M  V30 END BOND",
        "M  V30 END ATOM",
        16,
        SdfErrorKind::UnexpectedBlockKeyword {
            expected: "END BOND",
            found: "END ATOM".to_owned(),
        },
    );
    check("M  END\n", "", 18, SdfErrorKind::MissingMEnd);
    // A continuation pending at end of file is malformed, not truncated data.
    let dangling = "x\n     RDKit          3D\n\n  0  0  0     0  0            999 V3000\nM  V30 BEGIN CTAB -\n";
    assert_eq!(
        parse_sdf_v3000(dangling.as_bytes()).unwrap_err().kind,
        SdfErrorKind::MalformedContinuation
    );
    // Truncation anywhere is an error, never a partial record.
    let truncated = V3000_ETHANOL.lines().take(9).collect::<Vec<_>>().join("\n");
    assert_eq!(
        parse_sdf_v3000(truncated.as_bytes()).unwrap_err().kind,
        SdfErrorKind::Truncated {
            section: "atom block"
        }
    );
    assert_eq!(parse_sdf_v3000(b"").unwrap_err().kind, SdfErrorKind::Empty);
    // 2D header with a nonzero z is inconsistent.
    let flat = mutate(V3000_ETHANOL, "RDKit          3D", "RDKit          2D");
    let flat = mutate(&flat, "2.1 1.2 0.0", "2.1 1.2 0.5");
    assert_eq!(
        v3000_error(&flat).kind,
        SdfErrorKind::InconsistentDimensionality
    );
}

#[test]
fn sdf_v3000_reads_multiple_records_and_empty_bond_block() {
    let two = format!("{}{}", V3000, V3000.replacen("v3000", "second", 1));
    let document = parse_sdf_v3000(two.as_bytes()).unwrap();
    assert_eq!(document.records.len(), 2);
    assert_eq!(document.records[1].title, "second");
    assert!(document.records[0].bonds.is_empty());
    assert_eq!(
        document.single().unwrap_err(),
        StateError::RecordSelectionRequired { records: 2 }
    );
}

const MMCIF: &str = "data_TEST
# comment
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_formal_charge
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . GLY A 1 ? 1.000 2.000 3.000 1.00 10.50 ? 7 A 1
ATOM 2 C CA A GLY A 1 ? 1.500 2.500 3.500 0.60 11.00 ? 7 A 1
ATOM 3 C CA B GLY A 1 ? 1.600 2.600 3.600 0.40 12.00 ? 7 A 1
HETATM 4 O \"O5'\" . HOH B . ? 4.0 5.0 6.0 1.00 20.0 1 101 B 1
HETATM 5 FE FE . HEM A . ? 7.0 8.0 9.0 1.00 ? 2 8 A 1
ATOM 6 N N . GLY A 1 ? 1.0 2.0 3.0 1.00 10.5 ? 7 A 2
#
";

fn mmcif_error(input: &str) -> PdbError {
    parse_mmcif_atom_sites(input.as_bytes()).expect_err("input must be rejected")
}

#[test]
fn mmcif_atom_sites_parse_into_pdb_records() {
    let records = parse_mmcif_atom_sites(MMCIF.as_bytes()).unwrap();
    assert_eq!(records.dialect, PdbDialect::Mmcif);
    assert_eq!(records.source_sha256, sha256_hex(MMCIF.as_bytes()));
    assert_eq!(records.atoms.len(), 6);
    let models: Vec<_> = records.models.iter().map(|m| m.serial).collect();
    assert_eq!(models, [1, 2]);
    assert_eq!(records.models[0].model_line, 22);
    assert_eq!(records.models[0].endmdl_line, 26);

    let n = &records.atoms[0];
    assert_eq!((n.ordinal, n.line), (1, 22));
    assert_eq!(n.info.kind, AtomRecordKind::Atom);
    assert_eq!(n.info.serial, 1);
    assert_eq!(n.info.name, "N");
    assert_eq!(
        n.info.altloc, None,
        "'.' is absent, not a blank altloc char"
    );
    assert_eq!(n.info.chain, 'A');
    assert_eq!(n.info.residue_seq, 7, "auth_seq_id is preferred");
    assert_eq!(n.info.insertion_code, None);
    assert_eq!(n.info.occupancy, Some(1.0));
    assert_eq!(n.info.b_factor, Some(10.5));
    assert_eq!(n.info.model, Some(1));
    assert_eq!(n.element, Declared::Known("N".to_owned()));
    assert_eq!(
        n.formal_charge,
        Declared::Unknown,
        "'?' is unknown, not zero"
    );
    assert_eq!(n.position, fd_core::Vec3::new(1.0, 2.0, 3.0));

    assert_eq!(records.atoms[1].info.altloc, Some('A'));
    assert_eq!(records.atoms[2].info.altloc, Some('B'));
    let water = &records.atoms[3];
    assert_eq!(water.info.kind, AtomRecordKind::Hetatm);
    assert_eq!(
        water.info.name, "O5'",
        "double-quoted token keeps its apostrophe"
    );
    assert_eq!(water.info.chain, 'B');
    assert_eq!(
        water.info.residue_seq, 101,
        "label_seq_id '.' falls back to auth"
    );
    assert_eq!(water.formal_charge, Declared::Known(1));
    let iron = &records.atoms[4];
    assert_eq!(iron.element, Declared::Known("Fe".to_owned()));
    assert_eq!(iron.info.b_factor, None);

    // Format detection and the PDB-dialect entry point agree.
    let detected = detect_input_format(Path::new("r.mmcif"), MMCIF.as_bytes()).unwrap();
    assert_eq!(detected.format, InputFormat::Mmcif);
    assert_eq!(detected.support, ParseSupport::RawRecordReader);
    assert_eq!(
        parse_pdb_raw_records(MMCIF.as_bytes(), PdbDialect::Mmcif).unwrap(),
        records
    );
    let inspection = records.inspect();
    assert_eq!(inspection.models, [1, 2]);
    assert_eq!(inspection.altlocs.get(&'A'), Some(&1));
    assert_eq!(inspection.chains.get(&'A'), Some(&5));
    assert_eq!(inspection.hetatm_records, 2);

    // Existing model/chain/altloc selection applies unchanged.
    assert_eq!(
        ChemicalState::from_pdb_records(&records, PdbModelSelection::NoModelRecords),
        Err(StateError::ModelSelectionRequired { models: vec![1, 2] })
    );
    let state = ChemicalState::from_pdb_records(&records, PdbModelSelection::Model(1)).unwrap();
    assert_eq!(ids(&state), [1, 2, 3, 4, 5]);
    assert_eq!(
        state.provenance.reader,
        SourceReader::Pdb(PdbDialect::Mmcif)
    );
    assert!(state.bonds.is_empty());
    let mut policy = PreparationPolicy::unspecified(PreparationMode::Auto, "mmcif-test");
    policy.altloc = AltlocPolicy::Select('A');
    policy.chains = ChainPolicy::Only(BTreeSet::from(['A']));
    let selected = apply_preparation_policy(&state, &policy).unwrap();
    assert_eq!(ids(&selected), [1, 2, 5]);
}

#[test]
fn uppercase_data_header_mmcif_is_detected_and_parsed() {
    let upper = MMCIF.replacen("data_", "DATA_", 1);
    assert!(upper.contains("DATA_"));
    let detected = detect_input_format(Path::new("r.cif"), upper.as_bytes()).unwrap();
    assert_eq!(detected.format, InputFormat::Mmcif);
    assert_eq!(
        parse_mmcif_atom_sites(upper.as_bytes()).unwrap().atoms,
        parse_mmcif_atom_sites(MMCIF.as_bytes()).unwrap().atoms
    );
}

#[test]
fn indented_comment_and_data_header_are_sniffed_as_mmcif() {
    let indented = format!(
        "  # comment\n\t  DATA_indented\n{}",
        MMCIF.replacen("data_TEST\n", "", 1)
    );
    // The content sniff must agree with the .cif extension.
    let detected = detect_input_format(Path::new("r.cif"), indented.as_bytes()).unwrap();
    assert_eq!(detected.format, InputFormat::Mmcif);
}

#[test]
fn mmcif_rejects_missing_columns_and_malformed_rows() {
    let drop_column = |tag: &str| mutate(MMCIF, &format!("_atom_site.{tag}\n"), "");
    // Dropping a column also shifts every row, so only the missing-column
    // diagnostic (raised before rows are read) is asserted.
    for (tag, name) in [
        ("Cartn_z", "Cartn_z"),
        ("id", "id"),
        ("type_symbol", "type_symbol"),
        ("group_PDB", "group_PDB"),
    ] {
        let error = mmcif_error(&drop_column(tag));
        assert_eq!(error.kind, PdbErrorKind::MmcifMissingColumn(name), "{tag}");
        assert_eq!(error.line, 3, "{tag}: reported at the loop");
    }
    let no_chain = mutate(
        &drop_column("auth_asym_id"),
        "_atom_site.label_asym_id\n",
        "",
    );
    assert_eq!(
        mmcif_error(&no_chain).kind,
        PdbErrorKind::MmcifMissingColumn("auth_asym_id")
    );

    let row_error = |from: &str, to: &str, line: usize, kind: PdbErrorKind| {
        let error = mmcif_error(&mutate(MMCIF, from, to));
        assert_eq!(error.kind, kind, "{from:?} -> {to:?}");
        assert_eq!(error.line, line, "{from:?} -> {to:?}");
    };
    row_error(
        "ATOM 2 C CA A GLY A 1 ? 1.500 2.500 3.500 0.60 11.00 ? 7 A 1\n",
        "ATOM 2 C CA A GLY A 1 ? 1.500 2.500 3.500 0.60 11.00 ? 7 A\n",
        27,
        PdbErrorKind::MmcifMalformedLoop {
            columns: 18,
            values: 6 * 18 - 1,
        },
    );
    for text in ["NaN", "inf", "1e999", "x"] {
        row_error(
            "1.500 2.500 3.500",
            &format!("{text} 2.500 3.500"),
            23,
            PdbErrorKind::InvalidNumber {
                field: "x",
                text: text.to_owned(),
            },
        );
    }
    row_error(
        "ATOM 2 C CA",
        "ATOM 2 C ?",
        23,
        PdbErrorKind::MissingField { field: "atom name" },
    );
    row_error(
        "1.500 2.500 3.500",
        "1.500 ? 3.500",
        23,
        PdbErrorKind::MissingField { field: "y" },
    );
    row_error(
        "ATOM 2 C",
        "ATOM 2 Zz",
        23,
        PdbErrorKind::InvalidElement("Zz".to_owned()),
    );
    row_error(
        "ATOM 2 C",
        "ATOM two C",
        23,
        PdbErrorKind::InvalidNumber {
            field: "id",
            text: "two".to_owned(),
        },
    );
    row_error(
        "ATOM 3 C CA B",
        "ATOM 2 C CA B",
        24,
        PdbErrorKind::DuplicateSerial {
            serial: 2,
            first_line: 23,
        },
    );
    // label_asym_id is shadowed by auth_asym_id, so only the auth chain counts.
    assert!(parse_mmcif_atom_sites(
        mutate(MMCIF, "ATOM 1 N N . GLY A", "ATOM 1 N N . GLY AA").as_bytes()
    )
    .is_ok());
    row_error(
        "? 7 A 1\nATOM 2",
        "? 7 AA 1\nATOM 2",
        22,
        PdbErrorKind::MmcifInvalidValue {
            field: "chain",
            text: "AA".to_owned(),
        },
    );
    row_error(
        "ATOM 1 N",
        "WATER 1 N",
        22,
        PdbErrorKind::MmcifInvalidValue {
            field: "group_PDB",
            text: "WATER".to_owned(),
        },
    );
    row_error(
        "HETATM 5 FE FE . HEM A . ? 7.0 8.0 9.0 1.00 ? 2 8 A 1",
        "HETATM 5 FE FE . HEM A . ? 7.0 8.0 9.0 1.00 ? 2 8 A 1\nATOM 7 C C . GLY A 1 ? 0 0 0 1 1 ? 7 A 1\nATOM 8 C C . GLY A 1 ? 0 0 0 1 1 ? 7 A 2\nATOM 9 C C . GLY A 1 ? 0 0 0 1 1 ? 7 A 1",
        29,
        PdbErrorKind::DuplicateModel(1),
    );
    // Lexical errors.
    let unterminated = mutate(MMCIF, "\"O5'\"", "\"O5'");
    let error = mmcif_error(&unterminated);
    assert_eq!(error.kind, PdbErrorKind::MmcifUnterminatedQuote);
    assert_eq!(error.line, 25);
    let text_field = format!("{MMCIF}_entry.title\n;never closed\n");
    assert_eq!(
        mmcif_error(&text_field).kind,
        PdbErrorKind::MmcifUnterminatedTextField
    );
    // Structure errors.
    assert_eq!(
        mmcif_error("loop_\n_atom_site.id\n1\n").kind,
        PdbErrorKind::MmcifNoDataBlock
    );
    assert_eq!(
        mmcif_error(&format!("{MMCIF}data_second\n")).kind,
        PdbErrorKind::MmcifMultipleDataBlocks
    );
    assert_eq!(
        mmcif_error("data_x\n_atom_site.id 1\n").kind,
        PdbErrorKind::MmcifAtomSiteNotLoop
    );
    assert_eq!(
        mmcif_error("data_x\n_entry.id 1abc\n").kind,
        PdbErrorKind::NoAtomRecords
    );
    assert_eq!(
        mmcif_error("data_x\nloop_\n_atom_site.id\n_atom_site.id\n1 2\n").kind,
        PdbErrorKind::MmcifDuplicateColumn("_atom_site.id".to_owned())
    );
    assert_eq!(
        mmcif_error("\u{ff}\u{fe}").kind,
        PdbErrorKind::MmcifNoDataBlock
    );
    assert_eq!(
        parse_mmcif_atom_sites(&[0x64, 0xff]).unwrap_err().kind,
        PdbErrorKind::InvalidUtf8
    );
    assert_eq!(
        parse_pdb_raw_records(b"", PdbDialect::Mmcif)
            .unwrap_err()
            .kind,
        PdbErrorKind::MmcifNoDataBlock
    );
}

#[test]
fn mmcif_text_fields_and_other_categories_are_skipped_safely() {
    let input = format!(
        "{}_entry.title\n;multi\nline\n;\nloop_\n_chem_comp.id\n_chem_comp.name\nGLY 'glycine, free'\nHEM ?\n",
        MMCIF.trim_end_matches("#\n")
    );
    assert_eq!(
        parse_mmcif_atom_sites(input.as_bytes())
            .unwrap()
            .atoms
            .len(),
        6
    );
}

#[test]
fn xyz_parses_exact_rows_and_rejects_malformed_input() {
    let valid =
        "3\nwater  molecule\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n";
    let document = parse_xyz(valid.as_bytes()).unwrap();
    assert_eq!(document.comment, "water  molecule");
    assert_eq!(document.source_sha256, sha256_hex(valid.as_bytes()));
    let symbols: Vec<_> = document.atoms.iter().map(|a| a.symbol.as_str()).collect();
    assert_eq!(symbols, ["O", "H", "H"]);
    assert_eq!(document.atoms[1].number, 2);
    assert_eq!(document.atoms[1].line, 4);
    assert_eq!(
        document.atoms[2].position,
        fd_core::Vec3::new(0.0, -0.7572, -0.4692)
    );
    // A blank comment line and CRLF endings are fine.
    assert!(parse_xyz(b"1\r\n\r\nHe 1 2 3\r\n").is_ok());

    let error = |input: &str| parse_xyz(input.as_bytes()).expect_err("input must be rejected");
    let expect = |input: &str, line: usize, kind: XyzErrorKind| {
        let found = error(input);
        assert_eq!((found.line, found.kind), (line, kind), "{input:?}");
    };
    expect("", 0, XyzErrorKind::Empty);
    expect("0\nc\n", 1, XyzErrorKind::InvalidAtomCount("0".to_owned()));
    expect(
        "-1\nc\n",
        1,
        XyzErrorKind::InvalidAtomCount("-1".to_owned()),
    );
    expect(
        "2.5\nc\nC 0 0 0\n",
        1,
        XyzErrorKind::InvalidAtomCount("2.5".to_owned()),
    );
    expect(
        "x\nc\nC 0 0 0\n",
        1,
        XyzErrorKind::InvalidAtomCount("x".to_owned()),
    );
    expect("1\n", 1, XyzErrorKind::MissingComment);
    expect(
        "2\nc\nC 0 0 0\n",
        3,
        XyzErrorKind::Truncated {
            declared: 2,
            found: 1,
        },
    );
    expect("1\nc\nC 0 0 0\nH 1 1 1\n", 4, XyzErrorKind::TrailingContent);
    expect(
        "1\nc\nC 0 0\n",
        3,
        XyzErrorKind::MalformedAtomRow { fields: 3 },
    );
    expect(
        "1\nc\nC 0 0 0 0\n",
        3,
        XyzErrorKind::MalformedAtomRow { fields: 5 },
    );
    expect(
        "1\nc\nXx 0 0 0\n",
        3,
        XyzErrorKind::UnknownElement("Xx".to_owned()),
    );
    expect(
        "1\nc\nc 0 0 0\n",
        3,
        XyzErrorKind::UnknownElement("c".to_owned()),
    );
    expect(
        "1\nc\n6 0 0 0\n",
        3,
        XyzErrorKind::UnknownElement("6".to_owned()),
    );
    for text in ["NaN", "inf", "-inf", "1e999", "1,5"] {
        expect(
            &format!("1\nc\nC 0 {text} 0\n"),
            3,
            XyzErrorKind::InvalidCoordinate {
                axis: "y",
                text: text.to_owned(),
            },
        );
    }
    assert_eq!(
        parse_xyz(&[b'1', b'\n', 0xff]).unwrap_err().kind,
        XyzErrorKind::InvalidUtf8
    );

    // Detection recognizes XYZ by extension plus a numeric first line.
    let detected = detect_input_format(Path::new("m.XYZ"), valid.as_bytes()).unwrap();
    assert_eq!(detected.format, InputFormat::Xyz);
    assert_eq!(detected.support, ParseSupport::RawRecordReader);
    assert!(matches!(
        detect_input_format(Path::new("m.xyz"), GLY_3D.as_bytes()),
        Err(FormatError::ContentMismatch {
            found: ContentGuess::SdfV2000,
            ..
        })
    ));
    assert!(matches!(
        detect_input_format(Path::new("m.sdf"), valid.as_bytes()),
        Err(FormatError::ContentMismatch {
            found: ContentGuess::Xyz,
            ..
        })
    ));
}

#[test]
fn remaining_unsupported_formats_stay_explicit() {
    let detect = |name: &str, bytes: &[u8]| detect_input_format(Path::new(name), bytes).unwrap();
    for (name, bytes, kind) in [
        (
            "x.inchi",
            &b"InChI=1S/CH4/h1H4"[..],
            UnsupportedFormat::InChI,
        ),
        ("x.fasta", b">seq\nMKV\n", UnsupportedFormat::Fasta),
        (
            "x.zst",
            &[0x28, 0xb5, 0x2f, 0xfd],
            UnsupportedFormat::Compressed,
        ),
    ] {
        let detected = detect(name, bytes);
        assert_eq!(detected.format, InputFormat::Unsupported(kind), "{name}");
        assert_eq!(detected.support, ParseSupport::NotImplemented, "{name}");
    }
    let sdf = detect("x.sdf", V3000_ETHANOL.as_bytes());
    assert_eq!(sdf.format, InputFormat::SdfV3000);
    assert_eq!(sdf.support, ParseSupport::RawRecordReader);
    assert_eq!(
        detect("x.sdf", GLY_3D.as_bytes()).format,
        InputFormat::SdfV2000
    );
}
