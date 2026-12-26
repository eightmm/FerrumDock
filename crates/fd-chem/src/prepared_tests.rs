#![cfg(test)]
use super::*;
use std::path::PathBuf;

macro_rules! fixture {
    ($name:literal) => {
        (
            include_str!(concat!("../../../fixtures/", $name, ".fdmol")),
            include_str!(concat!("../../../fixtures/", $name, ".pdbqt")),
        )
    };
}

const RIGID: (&str, &str) = fixture!("rigid_ligand");
const ONE: (&str, &str) = fixture!("one_torsion_ligand");
const TWO: (&str, &str) = fixture!("two_torsion_ligand");
const RECEPTOR: (&str, &str) = fixture!("mini_receptor");

fn atom(serial: u32, kind: &str) -> String {
    format!(
        "ATOM  {serial:>5}  X   LIG A   1    {:>8}{:>8}{:>8}              {:>8} {kind}",
        "0.000", "0.000", "0.000", "0.000"
    )
}

fn without_lines(text: &str, prefix: &str) -> String {
    let kept: Vec<&str> = text
        .lines()
        .filter(|line| !line.starts_with(prefix))
        .collect();
    kept.join(
        "
",
    ) + "
"
}

/// Remove the declared hash so a test may alter the PDBQT.
fn unhashed(manifest: &str) -> String {
    without_lines(manifest, "input_sha256 ")
}

fn replaced(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "missing {from:?}");
    text.replacen(from, to, 1)
}

fn prepared(pair: (&str, &str)) -> PreparedMolecule {
    prepare_molecule(pair.0, pair.1).unwrap()
}

fn fails(manifest: &str, pdbqt: &str) -> PrepareError {
    prepare_molecule(manifest, pdbqt).unwrap_err()
}

fn types(molecule: &PreparedMolecule) -> Vec<(u32, &'static str)> {
    molecule
        .atoms
        .iter()
        .map(|a| (a.raw.serial, a.xs_type.map_or("-", XsAtomType::code)))
        .collect()
}

fn document_error(result: Result<RawPdbqtLigand, ParseError>) -> DocumentError {
    match result.unwrap_err() {
        ParseError::Document { error, .. } => error,
        other => panic!("expected a document error, got {other}"),
    }
}

#[test]
fn sha256_matches_coreutils_across_padding_boundaries() {
    // Expected values were produced by `sha256sum`.
    for (length, expected) in [
        (
            0,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            55,
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
        ),
        (
            56,
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a",
        ),
        (
            64,
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
        ),
        (
            200,
            "c2a908d98f5df987ade41b5fce213067efbcc21ef2240212a41e54b5e7c28ae5",
        ),
    ] {
        assert_eq!(sha256_hex(&vec![b'a'; length]), expected, "{length}");
    }
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn ion02_requires_explicit_isolated_receptor_ions() {
    for (label, charge) in [("Na", 1), ("K", 1), ("Co", 2), ("Cu", 2), ("Cd", 2)] {
        let record = format!("HETATM    1  X   ION A   1       0.000   0.000   6.000  1.00  0.00    +{charge}.000 {label}\n");
        let manifest = format!(
            "{}atom 1 formal_charge={charge}\n",
            without_lines(&unhashed(RECEPTOR.0), "bond ")
                .replace("preparation_options ", "preparation_options pb2-308-ion02 ")
        );
        let ion = prepare_molecule(&manifest, &record).unwrap();
        assert_eq!(ion.atoms[0].element.symbol(), label);
        assert_eq!(ion.atoms[0].xs_type, Some(XsAtomType::MetD));
        let rejected = |m: &str, p: &str| {
            assert!(fails(m, p).to_string().contains("ion02 requires"));
        };
        rejected(&manifest.replace("pb2-308-ion02 ", ""), &record);
        rejected(&without_lines(&manifest, "atom "), &record);
        rejected(
            &manifest.replace(&format!("formal_charge={charge}"), "formal_charge=0"),
            &record,
        );
        rejected(
            &manifest,
            &record.replace(&format!("+{charge}.000"), "+0.000"),
        );
        rejected(&manifest, &record.replace("HETATM", "ATOM  "));
        rejected(
            &manifest.replace("role receptor", "role ligand"),
            &format!("ROOT\n{record}ENDROOT\nTORSDOF 0\n"),
        );
        rejected(
            &format!("{manifest}bond 1 2 single aromatic=false rotatable=false\n"),
            &format!("{record}{}\n", atom(2, "C")),
        );
    }
}

#[test]
fn bonded_cofactor_co_requires_dual_provenance_and_blocks_ad4() {
    let co = "HETATM    1 CO   B12 B 301      14.527   3.575  42.309  1.00 13.69    +0.000 Co\n";
    let n21 = "HETATM    2  N21 B12 B 301      14.005   4.877  43.495  1.00 14.82    -0.250 N \n";
    let remark = "REMARK FerrumDock charge-domain cofactor-unassigned-v1\n";
    let pdbqt = format!("{remark}{co}{n21}");
    let manifest = format!(
        "{}bond 1 2 single aromatic=false rotatable=false\n",
        without_lines(&unhashed(RECEPTOR.0), "bond ").replace(
            "preparation_options ",
            "preparation_options fdprep-v2 charge-domain=cofactor-unassigned-v1 "
        )
    );

    // Valid bonded Co with unknown formal charge (None) and +0.000 partial charge.
    let mol = prepare_molecule(&manifest, &pdbqt).unwrap();
    assert_eq!(mol.atoms[0].element, Element::Co);
    assert_eq!(mol.atoms[0].formal_charge, None);
    assert_eq!(mol.atoms[0].xs_type, Some(XsAtomType::MetD));
    assert!(crate::ad4::validate_prepared_charge_domain(&mol).is_err());

    // Valid bonded Co with explicit formal_charge=2 also succeeds for Vina and fails AD4.
    let with_fc = format!("{manifest}atom 1 formal_charge=2\n");
    let mol_fc = prepare_molecule(&with_fc, &pdbqt).unwrap();
    assert_eq!(mol_fc.atoms[0].formal_charge, Some(2));
    assert!(crate::ad4::validate_prepared_charge_domain(&mol_fc).is_err());

    // Coexistence: receptor with both isolated K+ (pb2-308-ion02) and bonded B12 Co.
    let k_ion = "HETATM    3  K     K A 603      14.714  -7.613  35.911  1.00 12.82    +1.000 K \n";
    let mixed_pdbqt = format!("{pdbqt}{k_ion}");
    let mixed_manifest = format!(
        "{}atom 3 formal_charge=1\n",
        manifest.replace(
            "preparation_options fdprep-v2 ",
            "preparation_options pb2-308-ion02 fdprep-v2 "
        )
    );
    let mixed = prepare_molecule(&mixed_manifest, &mixed_pdbqt).unwrap();
    assert_eq!(mixed.atoms[0].xs_type, Some(XsAtomType::MetD));
    assert_eq!(mixed.atoms[2].xs_type, Some(XsAtomType::MetD));
    assert!(crate::ad4::validate_prepared_charge_domain(&mixed).is_err());

    // Fail-closed negative controls:
    let rejected = |m: &str, p: &str, label: &str| {
        assert!(
            fails(m, p).to_string().contains("ion02 requires"),
            "expected rejection for {label}"
        );
    };
    // Missing PDBQT remark alone.
    rejected(&manifest, &format!("{co}{n21}"), "missing remark");
    // Missing preparation_options token alone.
    rejected(
        &manifest.replace("charge-domain=cofactor-unassigned-v1 ", ""),
        &pdbqt,
        "missing preparation_options token",
    );
    // Wrong domain token (sf4-unassigned-v1 does not unlock bonded Co).
    rejected(
        &manifest.replace("cofactor-unassigned-v1", "sf4-unassigned-v1"),
        &pdbqt.replace("cofactor-unassigned-v1", "sf4-unassigned-v1"),
        "wrong domain sf4-unassigned-v1",
    );
    // ATOM record instead of HETATM.
    rejected(
        &manifest,
        &pdbqt.replace("HETATM    1", "ATOM      1"),
        "ATOM record",
    );
    // Ligand role rejected.
    rejected(
        &manifest.replace("role receptor", "role ligand"),
        &format!("{remark}ROOT\n{co}{n21}ENDROOT\nTORSDOF 0\n"),
        "ligand role",
    );
    // Disconnected Co still requires strict ion02 (not cofactor-unassigned-v1).
    rejected(
        &without_lines(&manifest, "bond "),
        &format!("{remark}{co}"),
        "disconnected Co without ion02",
    );
    // Non-zero partial charge placeholder or unphysical formal charge on bonded Co fails.
    rejected(
        &manifest,
        &pdbqt.replace("+0.000 Co", "+2.000 Co"),
        "non-zero partial charge on cofactor-unassigned Co",
    );
    rejected(
        &format!("{manifest}atom 1 formal_charge=0\n"),
        &pdbqt,
        "formal_charge=0 on bonded Co",
    );
    // Other ion02 elements (Na, K, Cu, Cd) remain rejected when bonded even with cofactor-unassigned-v1.
    for other in ["Na", "K ", "Cu", "Cd"] {
        rejected(
            &manifest,
            &pdbqt.replace(" Co\n", &format!(" {other}\n")),
            other,
        );
    }
}

#[test]
fn bonded_cofactor_ni_requires_dual_provenance_and_blocks_ad4() {
    let ni = "HETATM    1 NI   F43 A 602       1.000   2.000   3.000  1.00 10.00    +0.000 Ni\n";
    let na = "HETATM    2  NA  F43 A 602       2.900   2.000   3.000  1.00 10.00    -0.250 N \n";
    let remark = "REMARK FerrumDock charge-domain cofactor-unassigned-v1\n";
    let pdbqt = format!("{remark}{ni}{na}");
    let manifest = format!(
        "{}bond 1 2 single aromatic=false rotatable=false\n",
        without_lines(&unhashed(RECEPTOR.0), "bond ").replace(
            "preparation_options ",
            "preparation_options fdprep-v2 charge-domain=cofactor-unassigned-v1 "
        )
    );

    // Valid bonded Ni with unknown formal charge (None) and +0.000 partial charge.
    let mol = prepare_molecule(&manifest, &pdbqt).unwrap();
    assert_eq!(mol.atoms[0].element, Element::Ni);
    assert_eq!(mol.atoms[0].formal_charge, None);
    assert_eq!(mol.atoms[0].xs_type, Some(XsAtomType::MetD));
    assert!(crate::ad4::validate_prepared_charge_domain(&mol).is_err());

    // Valid bonded Ni with formal_charge=1 (e.g. F43 Ni1+) succeeds for Vina and fails AD4.
    let with_fc = format!("{manifest}atom 1 formal_charge=1\n");
    let mol_fc = prepare_molecule(&with_fc, &pdbqt).unwrap();
    assert_eq!(mol_fc.atoms[0].formal_charge, Some(1));
    assert!(crate::ad4::validate_prepared_charge_domain(&mol_fc).is_err());

    let rejected = |m: &str, p: &str, label: &str| {
        assert!(
            fails(m, p).to_string().contains("Ni requires"),
            "expected Ni rejection for {label}"
        );
    };
    rejected(&manifest, &format!("{ni}{na}"), "missing remark");
    rejected(
        &manifest.replace("charge-domain=cofactor-unassigned-v1 ", ""),
        &pdbqt,
        "missing preparation_options token",
    );
    rejected(
        &manifest.replace("cofactor-unassigned-v1", "sf4-unassigned-v1"),
        &pdbqt.replace("cofactor-unassigned-v1", "sf4-unassigned-v1"),
        "wrong domain",
    );
    rejected(
        &manifest,
        &pdbqt.replace("HETATM    1", "ATOM      1"),
        "ATOM record",
    );
    rejected(
        &manifest.replace("role receptor", "role ligand"),
        &format!("{remark}ROOT\n{ni}{na}ENDROOT\nTORSDOF 0\n"),
        "ligand role",
    );
    // Disconnected Ni is always rejected (even with cofactor-unassigned-v1 or pb2-308-ion02).
    rejected(
        &without_lines(&manifest, "bond "),
        &format!("{remark}{ni}"),
        "disconnected Ni",
    );
    rejected(
        &format!(
            "{}atom 1 formal_charge=2\n",
            without_lines(&unhashed(RECEPTOR.0), "bond ")
                .replace("preparation_options ", "preparation_options pb2-308-ion02 ")
        ),
        &ni.replace("+0.000 Ni", "+2.000 Ni"),
        "disconnected Ni with pb2-308-ion02",
    );
    rejected(
        &manifest,
        &pdbqt.replace("+0.000 Ni", "+1.000 Ni"),
        "non-zero partial charge",
    );
    rejected(
        &format!("{manifest}atom 1 formal_charge=0\n"),
        &pdbqt,
        "formal_charge=0",
    );
}

#[test]
fn vina_se_requires_dual_provenance_and_blocks_ad4() {
    let se_het =
        "HETATM    1 SE   MSE A  10       1.000   2.000   3.000  1.00 10.00    -0.125 Se\n";
    let se_atom =
        "ATOM      1 SE   MSE A  10       1.000   2.000   3.000  1.00 10.00    -0.125 Se\n";
    let cg = "HETATM    2  CG  MSE A  10       2.950   2.000   3.000  1.00 10.00    +0.080 C \n";
    let remark = "REMARK FerrumDock charge-domain vina-se-v1\n";
    let manifest = format!(
        "{}bond 1 2 single aromatic=false rotatable=false\n",
        without_lines(&unhashed(RECEPTOR.0), "bond ").replace(
            "preparation_options ",
            "preparation_options fdprep-v2 charge-domain=vina-se-v1 "
        )
    );

    // Valid receptor HETATM and ATOM Se with Gasteiger partial charge and None/0 formal charge.
    for (rec_line, fc_line) in [
        (se_het, ""),
        (se_atom, ""),
        (se_het, "atom 1 formal_charge=0\n"),
    ] {
        let mol = prepare_molecule(
            &format!("{manifest}{fc_line}"),
            &format!("{remark}{rec_line}{cg}"),
        )
        .unwrap();
        assert_eq!(mol.atoms[0].element, Element::Se);
        assert_eq!(mol.atoms[0].xs_type, Some(XsAtomType::SP));
        assert!(crate::ad4::validate_prepared_charge_domain(&mol).is_err());
    }

    let pdbqt = format!("{remark}{se_het}{cg}");
    let rejected = |m: &str, p: &str, label: &str| {
        assert!(
            fails(m, p).to_string().contains("Se requires"),
            "expected Se rejection for {label}"
        );
    };
    rejected(&manifest, &format!("{se_het}{cg}"), "missing remark");
    rejected(
        &manifest.replace("charge-domain=vina-se-v1 ", ""),
        &pdbqt,
        "missing preparation_options token",
    );
    rejected(
        &manifest.replace("vina-se-v1", "cofactor-unassigned-v1"),
        &pdbqt.replace("vina-se-v1", "cofactor-unassigned-v1"),
        "wrong domain",
    );
    rejected(
        &manifest.replace("role receptor", "role ligand"),
        &format!("{remark}ROOT\n{se_het}{cg}ENDROOT\nTORSDOF 0\n"),
        "ligand role",
    );
    rejected(
        &format!("{manifest}atom 1 formal_charge=1\n"),
        &pdbqt,
        "non-zero formal charge +1",
    );
    rejected(
        &format!("{manifest}atom 1 formal_charge=-1\n"),
        &pdbqt,
        "non-zero formal charge -1",
    );
}

#[test]
fn experimental_mo_requires_dual_provenance_and_blocks_ad4() {
    let mo = "HETATM    1 MO   MOS A 901       1.000   2.000   3.000  1.00 10.00    +0.000 Mo\n";
    let o1 = "HETATM    2  O1  MOS A 901       2.700   2.000   3.000  1.00 10.00    -0.500 OA\n";
    let remark = "REMARK FerrumDock charge-domain experimental-mo-metd-v1\n";
    let pdbqt = format!("{remark}{mo}{o1}");
    let manifest = format!(
        "{}bond 1 2 double aromatic=false rotatable=false\n",
        without_lines(&unhashed(RECEPTOR.0), "bond ").replace(
            "preparation_options ",
            "preparation_options fdprep-v2 charge-domain=experimental-mo-metd-v1 "
        )
    );

    // Valid bonded receptor HETATM Mo with formal_charge None, 0, and 6.
    for (fc_line, expected_fc) in [
        ("", None),
        ("atom 1 formal_charge=0\n", Some(0)),
        ("atom 1 formal_charge=6\n", Some(6)),
    ] {
        let mol = prepare_molecule(&format!("{manifest}{fc_line}"), &pdbqt).unwrap();
        assert_eq!(mol.atoms[0].element, Element::Mo);
        assert_eq!(mol.atoms[0].formal_charge, expected_fc);
        assert_eq!(mol.atoms[0].xs_type, Some(XsAtomType::MetD));
        assert!(crate::ad4::validate_prepared_charge_domain(&mol).is_err());
    }

    let rejected = |m: &str, p: &str, label: &str| {
        assert!(
            fails(m, p).to_string().contains("Mo requires"),
            "expected Mo rejection for {label}"
        );
    };
    rejected(&manifest, &format!("{mo}{o1}"), "missing remark");
    rejected(
        &manifest.replace("charge-domain=experimental-mo-metd-v1 ", ""),
        &pdbqt,
        "missing preparation_options token",
    );
    rejected(
        &manifest.replace("experimental-mo-metd-v1", "cofactor-unassigned-v1"),
        &pdbqt.replace("experimental-mo-metd-v1", "cofactor-unassigned-v1"),
        "wrong domain",
    );
    rejected(
        &manifest,
        &pdbqt.replace("HETATM    1", "ATOM      1"),
        "ATOM record",
    );
    rejected(
        &manifest.replace("role receptor", "role ligand"),
        &format!("{remark}ROOT\n{mo}{o1}ENDROOT\nTORSDOF 0\n"),
        "ligand role",
    );
    rejected(
        &without_lines(&manifest, "bond "),
        &format!("{remark}{mo}"),
        "disconnected Mo",
    );
    rejected(
        &manifest,
        &pdbqt.replace("+0.000 Mo", "+2.000 Mo"),
        "non-zero partial charge",
    );
    rejected(
        &format!("{manifest}atom 1 formal_charge=-1\n"),
        &pdbqt,
        "formal_charge=-1",
    );
    rejected(
        &format!("{manifest}atom 1 formal_charge=7\n"),
        &pdbqt,
        "formal_charge=7",
    );
}

#[test]
fn receptor_keeps_order_identity_and_remarks_and_rejects_other_records() {
    let receptor = parse_receptor_pdbqt(RECEPTOR.1).unwrap();
    let serials: Vec<u32> = receptor.atoms.iter().map(|a| a.serial).collect();
    assert_eq!(
        serials,
        [101, 102, 103, 104, 105, 106, 107, 108, 120, 121, 122, 200]
    );
    for (index, a) in receptor.atoms.iter().enumerate() {
        assert_eq!(receptor.serial_to_index[&a.serial], index);
    }
    assert_eq!(receptor.remarks.len(), 1);
    let crlf = RECEPTOR.1.replace('\n', "\r\n");
    assert_eq!(parse_receptor_pdbqt(&crlf).unwrap(), receptor);

    for record in [
        "MODEL        1",
        "ENDMDL",
        "BEGIN_RES SER A 1",
        "END_RES SER A 1",
        "ROOT",
        "ENDROOT",
        "BRANCH 1 2",
        "ENDBRANCH 1 2",
        "TORSDOF 0",
        "CONECT 1 2",
        "END",
    ] {
        let text = format!("{}\n{record}\n", atom(1, "C"));
        assert!(
            matches!(
                parse_receptor_pdbqt(&text),
                Err(ParseError::Document {
                    line: 2,
                    error: DocumentError::UnsupportedRecord(_)
                })
            ),
            "{record}"
        );
    }
    for kind in ["G0", "CG0", "W", "SE", "MO", "Xe", "CL", "cl", "na", "CU"] {
        assert!(
            matches!(
                parse_receptor_pdbqt(&atom(1, kind)),
                Err(ParseError::Line { line: 1, error })
                    if *error == ParseError::UnknownAdType(kind.to_owned())
            ),
            "{kind}"
        );
    }
    assert!(matches!(
        parse_receptor_pdbqt(&format!("{}\n{}", atom(1, "C"), atom(1, "C"))),
        Err(ParseError::Document {
            line: 2,
            error: DocumentError::DuplicateSerial(1)
        })
    ));
    for empty in ["", "REMARK nothing\nTER\n"] {
        assert!(matches!(
            parse_receptor_pdbqt(empty),
            Err(ParseError::Document {
                error: DocumentError::NoAtoms,
                ..
            })
        ));
    }
    for bad in ["REMARK \u{d55c}", "REMARK a\tb"] {
        assert!(parse_receptor_pdbqt(&format!("{bad}\n{}", atom(1, "C"))).is_err());
        assert!(parse_ligand_pdbqt(&format!("{bad}\n{}", ONE.1)).is_err());
    }
    let mut missing_charge = atom(1, "C");
    missing_charge.replace_range(68..76, "        ");
    assert!(parse_receptor_pdbqt(&missing_charge).is_err());
    let mut nonfinite = atom(1, "C");
    nonfinite.replace_range(30..38, "     inf");
    assert!(parse_receptor_pdbqt(&nonfinite).is_err());
}

#[test]
fn nested_ligand_tree_preserves_hierarchy_and_noncontiguous_serials() {
    let ligand = parse_ligand_pdbqt(TWO.1).unwrap();
    let serials: Vec<u32> = ligand.atoms.iter().map(|a| a.serial).collect();
    assert_eq!(serials, [40, 7, 19, 3, 25]);
    assert_eq!(ligand.serial_to_index[&3], 3);
    assert_eq!(ligand.root_atom_indices, [0, 1]);
    assert_eq!(ligand.torsdof, 1);
    assert_eq!(
        ligand.branches,
        [
            PdbqtBranch {
                parent_serial: 7,
                child_serial: 19,
                parent_atom_index: 1,
                child_atom_index: 2,
                parent_branch: None,
                subtree_atom_indices: vec![2, 3, 4],
            },
            PdbqtBranch {
                parent_serial: 19,
                child_serial: 3,
                parent_atom_index: 2,
                child_atom_index: 3,
                parent_branch: Some(0),
                subtree_atom_indices: vec![3, 4],
            },
        ]
    );
    let one = parse_ligand_pdbqt(ONE.1).unwrap();
    assert_eq!(
        one.remarks,
        [
            "REMARK SMILES CCCO",
            "REMARK SMILES IDX 1 2 2 5 3 8 4 11",
            "REMARK H PARENT 4 12"
        ]
    );
    // The child need not be the first atom of its block.
    let reordered = format!(
        "ROOT\n{}\nENDROOT\nBRANCH 1 3\n{}\n{}\nENDBRANCH 1 3\nTORSDOF 1\n",
        atom(1, "C"),
        atom(2, "C"),
        atom(3, "C")
    );
    let reordered = parse_ligand_pdbqt(&reordered).unwrap();
    assert_eq!(reordered.branches[0].child_atom_index, 2);
}

#[test]
fn malformed_ligand_trees_are_rejected_explicitly() {
    use DocumentError as E;
    let (a, b, c) = (atom(1, "C"), atom(2, "C"), atom(3, "C"));
    let root = format!("ROOT\n{a}\nENDROOT");
    let branch = format!("BRANCH 1 2\n{b}\nENDBRANCH 1 2");
    let cases: Vec<(String, E)> = vec![
        ("TORSDOF 0".into(), E::MissingRoot),
        ("REMARK x".into(), E::MissingRoot),
        (format!("{a}\n{root}\nTORSDOF 0"), E::AtomOutsideBlock),
        (format!("{root}\n{b}\nTORSDOF 0"), E::AtomOutsideBlock),
        (format!("{root}\n{root}\nTORSDOF 0"), E::DuplicateRoot),
        (format!("ROOT\nROOT\n{a}"), E::DuplicateRoot),
        ("ENDROOT".into(), E::UnmatchedEndRoot),
        (format!("ROOT\n{a}"), E::UnclosedRoot),
        (format!("ROOT\n{a}\nTORSDOF 0"), E::UnclosedRoot),
        ("ROOT\nENDROOT\nTORSDOF 0".into(), E::EmptyRoot),
        (format!("ROOT\n{a}\n{branch}"), E::BranchOutsideTree),
        (format!("{root}\nENDBRANCH 1 2"), E::UnmatchedEndBranch),
        (
            format!("{root}\nBRANCH 1 2\n{b}\nENDBRANCH 2 1\nTORSDOF 1"),
            E::MismatchedEndBranch {
                expected: (1, 2),
                found: (2, 1),
            },
        ),
        (
            format!("{root}\nBRANCH 1 2\n{b}\nTORSDOF 1"),
            E::UnclosedBranch {
                parent_serial: 1,
                child_serial: 2,
            },
        ),
        (
            format!("{root}\nBRANCH 1 2\n{b}"),
            E::UnclosedBranch {
                parent_serial: 1,
                child_serial: 2,
            },
        ),
        (
            format!("{root}\nBRANCH 9 2\n{b}\nENDBRANCH 9 2\nTORSDOF 1"),
            E::UnknownBranchParent(9),
        ),
        // A grandparent atom is not part of the enclosing block.
        (
            format!("{root}\nBRANCH 1 2\n{b}\nBRANCH 1 3\n{c}"),
            E::UnknownBranchParent(1),
        ),
        (
            format!("{root}\nBRANCH 1 9\n{b}\nENDBRANCH 1 9\nTORSDOF 1"),
            E::UnknownBranchChild(9),
        ),
        (
            format!("{root}\nBRANCH 1 1\n{b}\nENDBRANCH 1 1\nTORSDOF 1"),
            E::UnknownBranchChild(1),
        ),
        // The child must be direct, not inside a nested block.
        (
            format!("{root}\nBRANCH 1 3\n{b}\nBRANCH 2 3\n{c}\nENDBRANCH 2 3\nENDBRANCH 1 3"),
            E::UnknownBranchChild(3),
        ),
        (
            format!("{root}\nBRANCH 1\n{b}"),
            E::MalformedRecord("BRANCH"),
        ),
        (format!("{root}\n{branch}"), E::MissingTorsdof),
        (format!("{root}\nTORSDOF 0\nTORSDOF 0"), E::DuplicateTorsdof),
        (
            format!("{root}\nTORSDOF -1"),
            E::InvalidTorsdof("-1".into()),
        ),
        (
            format!("{root}\nTORSDOF +1"),
            E::InvalidTorsdof("+1".into()),
        ),
        (
            format!("{root}\nTORSDOF 1.5"),
            E::InvalidTorsdof("1.5".into()),
        ),
        (format!("{root}\nTORSDOF"), E::MalformedRecord("TORSDOF")),
        (format!("{root}\nTORSDOF 0\n{b}"), E::RecordAfterTorsdof),
        (
            format!("ROOT\n{a}\n{a}\nENDROOT\nTORSDOF 0"),
            E::DuplicateSerial(1),
        ),
    ];
    for (text, expected) in cases {
        assert_eq!(
            document_error(parse_ligand_pdbqt(&text)),
            expected,
            "{text}"
        );
    }
    for record in ["MODEL 1", "ENDMDL", "BEGIN_RES A", "END_RES A", "TER"] {
        assert!(matches!(
            document_error(parse_ligand_pdbqt(&format!("{record}\n{root}\nTORSDOF 0"))),
            E::UnsupportedRecord(_)
        ));
    }
    for kind in ["G0", "CG0", "W", "SE", "MO", "Xe", "CL"] {
        let text = format!("ROOT\n{}\nENDROOT\nTORSDOF 0", atom(1, kind));
        assert!(matches!(
            parse_ligand_pdbqt(&text),
            Err(ParseError::Line { .. })
        ));
    }
}

#[test]
fn golden_fixtures_have_expected_types_torsions_and_hashes() {
    let rigid = prepared(RIGID);
    assert_eq!(
        types(&rigid),
        [
            (10, "C_H"),
            (12, "C_P"),
            (15, "O_A"),
            (18, "N_DA"),
            (21, "-"),
            (24, "S_P"),
            (27, "C_P"),
            (29, "Cl_H"),
            (31, "-"),
            (33, "-"),
            (35, "-"),
            (40, "-"),
            (41, "-"),
        ]
    );
    assert_eq!(rigid.atoms[0].isotope, Some(13));
    assert_eq!(rigid.atoms[0].formal_charge, None);
    assert_eq!(rigid.atoms[2].formal_charge, Some(0));
    assert_eq!(rigid.atoms[2].isotope, None);
    assert_eq!(rigid.atoms[4].retained_parent_serial, Some(18));
    assert_eq!(rigid.atoms[8].retained_parent_serial, None);
    assert_eq!(rigid.reported_torsdof, Some(0));
    assert_eq!(rigid.active_torsion_count, 0);
    assert_eq!(rigid.vina_effective_torsions, 0.0);
    assert!(rigid.atoms.iter().all(|a| a.rigid_fragment == 0));

    let one = prepared(ONE);
    assert_eq!(
        types(&one),
        [(2, "C_H"), (5, "C_H"), (8, "C_P"), (11, "O_DA"), (12, "-")]
    );
    assert_eq!(one.branches[0].subtree_atom_indices, [2, 3, 4]);
    assert_eq!(one.active_torsion_count, 1);
    assert_eq!(one.reported_torsdof, Some(1));
    assert_eq!(one.vina_effective_torsions, 1.0);

    let two = prepared(TWO);
    assert_eq!(
        types(&two),
        [(40, "C_H"), (7, "C_H"), (19, "C_P"), (3, "O_DA"), (25, "-")]
    );
    assert_eq!(two.active_torsion_count, 2);
    assert_eq!(two.reported_torsdof, Some(1));
    // C2-C3 contributes two halves; C3-O contributes only the oxygen's half.
    assert_eq!(two.vina_effective_torsions, 1.5);
    let fragments: Vec<usize> = two.atoms.iter().map(|a| a.rigid_fragment).collect();
    assert_eq!(fragments, [0, 0, 1, 2, 2]);

    let receptor = prepared(RECEPTOR);
    assert_eq!(
        types(&receptor),
        [
            (101, "N_D"),
            (102, "-"),
            (103, "C_P"),
            (104, "C_P"),
            (105, "O_A"),
            (106, "C_P"),
            (107, "O_DA"),
            (108, "-"),
            (120, "C_H"),
            (121, "C_P"),
            (122, "N_A"),
            (200, "Met_D"),
        ]
    );
    assert_eq!(receptor.atoms[2].raw.atom_name, " CA ");
    assert_eq!(receptor.atoms[2].element, Element::C);
    assert_eq!(receptor.reported_torsdof, None);
    assert_eq!(receptor.vina_effective_torsions, 0.0);

    for (pair, molecule) in [(RIGID, rigid), (ONE, one), (TWO, two), (RECEPTOR, receptor)] {
        assert_eq!(
            molecule.provenance.input_sha256,
            sha256_hex(pair.1.as_bytes())
        );
        assert!(pair.0.contains(&molecule.provenance.input_sha256));
        for (index, a) in molecule.atoms.iter().enumerate() {
            assert_eq!(molecule.serial_to_index[&a.raw.serial], index);
        }
    }
}

#[test]
fn exclusions_are_shortest_paths_of_at_most_three_bonds() {
    let two = prepared(TWO);
    let expected = [
        ((0, 1), 1),
        ((0, 2), 2),
        ((0, 3), 3),
        ((1, 2), 1),
        ((1, 3), 2),
        ((1, 4), 3),
        ((2, 3), 1),
        ((2, 4), 2),
        ((3, 4), 1),
    ];
    assert_eq!(two.bonded_exclusions, expected.into_iter().collect());

    // In a four-membered ring the shortest path wins over the longer one.
    let pdbqt = [1, 2, 3, 4].map(|serial| atom(serial, "C")).join("\n");
    let mut manifest = without_lines(&unhashed(RECEPTOR.0), "bond ");
    for (a, b) in [(1, 2), (2, 3), (3, 4), (4, 1)] {
        manifest += &format!("bond {a} {b} single aromatic=false rotatable=false\n");
    }
    let ring = prepare_molecule(&manifest, &pdbqt).unwrap();
    assert_eq!(ring.bonded_exclusions[&(0, 3)], 1);
    assert_eq!(ring.bonded_exclusions[&(0, 2)], 2);
    assert_eq!(ring.bonded_exclusions.len(), 6);
}

#[test]
fn every_typing_table_row_depends_on_declared_neighbors() {
    use AdAtomType as Ad;
    use XsAtomType as Xs;
    let assign = |kinds: &[Ad], bonded: bool| {
        let bonds: Vec<Bond> = (1..kinds.len())
            .filter(|_| bonded)
            .map(|other| Bond {
                atom_a: 0,
                atom_b: other,
                order: BondOrder::Single,
                aromatic: false,
                rotatable: false,
            })
            .collect();
        assign_xs_types(
            kinds,
            &bonds,
            BondSource::AuthoritativeGraph,
            HydrogenPolicy::ExplicitAll,
        )
        .unwrap()[0]
    };
    for carbon in [Ad::C, Ad::A] {
        assert_eq!(assign(&[carbon], true), Some(Xs::CH));
        assert_eq!(assign(&[carbon, Ad::C, Ad::H, Ad::HD], true), Some(Xs::CH));
        for hetero in [Ad::N, Ad::OA, Ad::S, Ad::P, Ad::Cl, Ad::Si, Ad::Zn] {
            assert_eq!(assign(&[carbon, hetero], true), Some(Xs::CP), "{hetero}");
        }
        // Presence in the molecule without a bond has no effect.
        assert_eq!(assign(&[carbon, Ad::OA], false), Some(Xs::CH));
    }
    for (kind, without, with) in [
        (Ad::N, Xs::NP, Xs::ND),
        (Ad::NA, Xs::NA, Xs::NDA),
        (Ad::O, Xs::OP, Xs::OD),
        (Ad::OA, Xs::OA, Xs::ODA),
    ] {
        assert_eq!(assign(&[kind, Ad::C, Ad::H], true), Some(without));
        assert_eq!(assign(&[kind, Ad::HD], true), Some(with));
        assert_eq!(assign(&[kind, Ad::HD], false), Some(without));
    }
    for (kind, expected) in [
        (Ad::S, Xs::SP),
        (Ad::SA, Xs::SP),
        (Ad::P, Xs::PP),
        (Ad::F, Xs::FH),
        (Ad::Cl, Xs::ClH),
        (Ad::Br, Xs::BrH),
        (Ad::I, Xs::IH),
        (Ad::Si, Xs::Si),
        (Ad::At, Xs::At),
        (Ad::Mg, Xs::MetD),
        (Ad::Mn, Xs::MetD),
        (Ad::Zn, Xs::MetD),
        (Ad::Ca, Xs::MetD),
        (Ad::Fe, Xs::MetD),
    ] {
        assert_eq!(assign(&[kind], true), Some(expected), "{kind}");
        assert_eq!(assign(&[kind, Ad::HD], true), Some(expected), "{kind}");
    }
    for hydrogen in [Ad::H, Ad::HD] {
        assert_eq!(assign(&[hydrogen, Ad::C], true), None);
    }
}

#[test]
fn unknown_state_is_never_read_as_an_empty_neighbor_list() {
    let typing = |source, policy| assign_xs_types(&[AdAtomType::C], &[], source, policy);
    assert_eq!(
        typing(BondSource::Unknown, HydrogenPolicy::ExplicitAll),
        Err(TypingError::NeedsConnectivity)
    );
    assert_eq!(
        typing(BondSource::AuthoritativeGraph, HydrogenPolicy::Unknown),
        Err(TypingError::NeedsHydrogenState)
    );
    for (a, b) in [(0, 0), (0, 1)] {
        let bond = Bond {
            atom_a: a,
            atom_b: b,
            order: BondOrder::Single,
            aromatic: false,
            rotatable: false,
        };
        assert_eq!(
            assign_xs_types(
                &[AdAtomType::C],
                &[bond],
                BondSource::AuthoritativeGraph,
                HydrogenPolicy::ExplicitAll
            ),
            Err(TypingError::InvalidBond {
                atom_a: a,
                atom_b: b
            })
        );
    }
    let no_graph: String = without_lines(&unhashed(ONE.0), "bond ");
    let no_graph = replaced(
        &no_graph,
        "bond_source authoritative-graph",
        "bond_source unknown",
    );
    assert!(matches!(
        fails(&no_graph, ONE.1),
        PrepareError::Typing(TypingError::NeedsConnectivity)
    ));
    let no_hydrogens = replaced(ONE.0, "united-nonpolar-polar-retained", "unknown");
    assert!(matches!(
        fails(&no_hydrogens, ONE.1),
        PrepareError::Typing(TypingError::NeedsHydrogenState)
    ));
    let contradiction = replaced(ONE.0, "authoritative-graph", "unknown");
    assert!(matches!(
        fails(&contradiction, ONE.1),
        PrepareError::Manifest(ManifestError {
            kind: ManifestErrorKind::BondsWithUnknownSource,
            ..
        })
    ));
}

#[test]
fn provenance_and_optional_chemistry_are_preserved_and_hash_is_enforced() {
    let molecule = prepared(ONE);
    let p = &molecule.provenance;
    assert_eq!(p.schema_version, "fdmol-v1");
    assert_eq!(p.molecule_id, "synthetic-one-torsion-ligand");
    assert_eq!(p.role, MoleculeRole::Ligand);
    assert_eq!(p.preparation_tool, "hand-authored-synthetic");
    assert_eq!(p.preparation_version, "1");
    assert_eq!(p.typing_policy, TYPING_POLICY);
    assert_eq!(p.bond_source, BondSource::AuthoritativeGraph);
    assert!(molecule
        .atoms
        .iter()
        .all(|a| a.formal_charge.is_none() && a.isotope.is_none()));

    let charged = format!("{}atom 11 formal_charge=-1 isotope=18\n", ONE.0);
    let charged = prepare_molecule(&charged, ONE.1).unwrap();
    assert_eq!(charged.atoms[3].formal_charge, Some(-1));
    assert_eq!(charged.atoms[3].isotope, Some(18));

    let changed = format!("{}REMARK changed\n", ONE.1);
    assert!(matches!(
        fails(ONE.0, &changed),
        PrepareError::HashMismatch { .. }
    ));
    // Without a declaration the hash of the actual bytes is still stored.
    let computed = prepare_molecule(&unhashed(ONE.0), &changed).unwrap();
    assert_eq!(
        computed.provenance.input_sha256,
        sha256_hex(changed.as_bytes())
    );
}

#[test]
fn strict_manifest_rejects_ambiguity_and_missing_declarations() {
    let base = ONE.0;
    for key in [
        "molecule_id",
        "role",
        "coordinate_unit",
        "charge_unit",
        "preparation_tool",
        "preparation_version",
        "preparation_options",
        "typing_policy",
        "hydrogen_policy",
        "bond_source",
    ] {
        let without = without_lines(base, &format!("{key} "));
        assert_eq!(
            parse_manifest(&without).unwrap_err().kind,
            ManifestErrorKind::MissingKey(key)
        );
    }
    for (from, to) in [
        ("schema_version fdmol-v1", "schema_version fdmol-v2"),
        ("role ligand", "role cofactor"),
        ("coordinate_unit angstrom", "coordinate_unit nanometer"),
        ("charge_unit elementary_charge", "charge_unit coulomb"),
        (
            "preparation_tool hand-authored-synthetic",
            "preparation_tool",
        ),
        ("preparation_version 1", "preparation_version "),
        ("vina-xs-bb64e5e-v1", "other"),
        ("united-nonpolar-polar-retained", "implicit"),
        ("authoritative-graph", "geometry"),
        ("input_sha256 ", "input_sha256 Z"),
        ("retained_parent=11", "retained_parent=+11"),
        ("retained_parent=11", "isotope=0"),
        ("retained_parent=11", "formal_charge=200"),
        ("atom 12 retained_parent=11", "atom 12"),
        ("single aromatic=false", "quadruple aromatic=false"),
        ("rotatable=true", "rotatable=yes"),
        (" rotatable=true", ""),
    ] {
        let changed = replaced(base, from, to);
        assert!(
            matches!(
                parse_manifest(&changed).unwrap_err().kind,
                ManifestErrorKind::InvalidValue { .. }
            ),
            "{from} -> {to}"
        );
    }
    let kind = |text: String| parse_manifest(&text).unwrap_err().kind;
    assert_eq!(kind(String::new()), ManifestErrorKind::MissingSchemaVersion);
    assert_eq!(
        kind(format!("role ligand\n{base}")),
        ManifestErrorKind::MissingSchemaVersion
    );
    assert!(matches!(
        kind(format!("{base}charges zero\n")),
        ManifestErrorKind::UnknownKey(_)
    ));
    assert!(matches!(
        kind(format!("{base}role ligand\n")),
        ManifestErrorKind::DuplicateKey(_)
    ));
    assert_eq!(
        kind(format!("{base}atom 12 isotope=2\n")),
        ManifestErrorKind::DuplicateAtom(12)
    );
    assert!(matches!(
        kind(format!("{base}atom 2 isotope=2 isotope=3\n")),
        ManifestErrorKind::DuplicateKey(_)
    ));
    assert!(matches!(
        kind(format!("{base}atom 2 charge=1\n")),
        ManifestErrorKind::UnknownKey(_)
    ));
    assert_eq!(
        kind(format!("{base}# \u{d55c}\n")),
        ManifestErrorKind::InvalidText
    );
}

#[test]
fn invalid_graphs_and_identity_references_are_rejected() {
    let single = "single aromatic=false rotatable=false";
    let with = |line: String| format!("{}{line}\n", ONE.0);
    assert!(matches!(
        fails(&with(format!("bond 2 99 {single}")), ONE.1),
        PrepareError::UnknownSerial(99)
    ));
    // Serial 1 does not exist even though index 1 does.
    assert!(matches!(
        fails(&with("atom 1 isotope=13".into()), ONE.1),
        PrepareError::UnknownSerial(1)
    ));
    assert!(matches!(
        fails(&with(format!("bond 2 2 {single}")), ONE.1),
        PrepareError::SelfBond(2)
    ));
    assert!(matches!(
        fails(&with(format!("bond 5 2 {single}")), ONE.1),
        PrepareError::DuplicateBond(5, 2)
    ));
    for flags in [
        "aromatic aromatic=false rotatable=false",
        "double aromatic=false rotatable=true",
        "single aromatic=true rotatable=true",
    ] {
        let changed = replaced(
            ONE.0,
            "bond 5 8 single aromatic=false rotatable=true",
            &format!("bond 5 8 {flags}"),
        );
        assert!(matches!(
            fails(&changed, ONE.1),
            PrepareError::InconsistentBond(5, 8)
        ));
    }
    let disconnected = replaced(ONE.0, &format!("bond 2 5 {single}\n"), "");
    assert!(matches!(
        fails(&disconnected, ONE.1),
        PrepareError::DisconnectedLigand { .. }
    ));
    let flexible = replaced(
        RECEPTOR.0,
        "bond 103 106 single aromatic=false rotatable=false",
        "bond 103 106 single aromatic=false rotatable=true",
    );
    assert!(matches!(
        fails(&flexible, RECEPTOR.1),
        PrepareError::ReceptorRotatableBond(103, 106)
    ));
    // A receptor document cannot be relabeled as a ligand, or the reverse.
    assert!(matches!(
        fails(
            &replaced(RECEPTOR.0, "role receptor", "role ligand"),
            RECEPTOR.1
        ),
        PrepareError::Pdbqt(_)
    ));
    assert!(matches!(
        fails(&replaced(ONE.0, "role ligand", "role receptor"), ONE.1),
        PrepareError::Pdbqt(_)
    ));
}

#[test]
fn branch_graph_mismatches_and_ring_closures_are_distinct_errors() {
    let axis = "bond 5 8 single aromatic=false rotatable=true\n";
    assert!(matches!(
        fails(&replaced(ONE.0, axis, ""), ONE.1),
        PrepareError::BranchWithoutBond {
            parent_serial: 5,
            child_serial: 8
        }
    ));
    assert!(matches!(
        fails(&replaced(ONE.0, "rotatable=true", "rotatable=false"), ONE.1),
        PrepareError::BranchBondNotRotatable { .. }
    ));
    let extra_rotor = replaced(
        ONE.0,
        "bond 2 5 single aromatic=false rotatable=false",
        "bond 2 5 single aromatic=false rotatable=true",
    );
    assert!(matches!(
        fails(&extra_rotor, ONE.1),
        PrepareError::RotatableBondWithoutBranch(2, 5)
    ));
    // A ring closing across the single branch, and across the outer of two.
    for (pair, closure, expected) in [
        (ONE, "bond 2 11", (5, 8)),
        (TWO, "bond 40 19", (7, 19)),
        (TWO, "bond 40 3", (7, 19)),
    ] {
        let manifest = format!(
            "{}{closure} single aromatic=false rotatable=false\n",
            pair.0
        );
        let error = fails(&manifest, pair.1);
        assert!(error.to_string().contains("UnsupportedCyclicTorsion"));
        assert!(
            matches!(
                error,
                PrepareError::UnsupportedCyclicTorsion { parent_serial, child_serial }
                    if (parent_serial, child_serial) == expected
            ),
            "{closure}"
        );
    }
    // The graph hangs ROOT atom 2 from moving atom 8 instead of ROOT atom 5.
    let misplaced = replaced(ONE.0, "bond 2 5 ", "bond 2 8 ");
    assert!(matches!(
        fails(&misplaced, ONE.1),
        PrepareError::BranchSubtreeMismatch {
            parent_serial: 5,
            child_serial: 8
        }
    ));
}

#[test]
fn hydrogens_keep_a_validated_heavy_parent() {
    let hydrogen_bond = "bond 11 12 single aromatic=false rotatable=false";
    // An unbonded HD would silently turn O_DA into O_A.
    let receptor = replaced(
        RECEPTOR.0,
        "bond 107 108 single aromatic=false rotatable=false\n",
        "",
    );
    assert!(matches!(
        fails(&receptor, RECEPTOR.1),
        PrepareError::InvalidHydrogenBonding { serial: 108 }
    ));
    let twice = format!("{}bond 8 12 single aromatic=false rotatable=false\n", ONE.0);
    assert!(matches!(
        fails(&twice, ONE.1),
        PrepareError::InvalidHydrogenBonding { serial: 12 }
    ));
    for (from, to, serial, parent) in [
        ("retained_parent=11", "retained_parent=8", 12, 8),
        (
            "atom 12 retained_parent=11",
            "atom 11 retained_parent=8",
            11,
            8,
        ),
    ] {
        assert!(matches!(
            fails(&replaced(ONE.0, from, to), ONE.1),
            PrepareError::InvalidRetainedParent { serial: s, parent_serial: p }
                if (s, p) == (serial, parent)
        ));
    }
    // Move HD onto carbon: forbidden for a united-nonpolar preparation.
    let on_carbon = replaced(
        ONE.0,
        hydrogen_bond,
        "bond 8 12 single aromatic=false rotatable=false",
    );
    let on_carbon = replaced(&on_carbon, "atom 12 retained_parent=11\n", "");
    assert!(matches!(
        fails(&on_carbon, ONE.1),
        PrepareError::HydrogenPolicyViolation { serial: 12 }
    ));
    assert!(matches!(
        fails(
            &replaced(RIGID.0, "explicit-all", "united-nonpolar-polar-retained"),
            RIGID.1
        ),
        PrepareError::HydrogenPolicyViolation { serial: 31 }
    ));
}

#[test]
fn loader_resolves_relative_paths_and_rejects_escapes() {
    let fixtures = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures"));
    let loaded = load_prepared_molecule(&fixtures.join("two_torsion_ligand.fdmol")).unwrap();
    assert_eq!(loaded, prepared(TWO));

    let directory =
        std::env::temp_dir().join(format!("ferrumdock-chem-load-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("case.fdmol");
    let load = |text: String| {
        std::fs::write(&path, text).unwrap();
        load_prepared_molecule(&path).unwrap_err()
    };
    let named = "pdbqt one_torsion_ligand.pdbqt\n";
    for unsafe_path in ["../x.pdbqt", "/etc/hostname"] {
        let text = replaced(ONE.0, named, &format!("pdbqt {unsafe_path}\n"));
        assert!(matches!(load(text), PrepareError::UnsafePdbqtPath(_)));
    }
    assert!(matches!(
        load(replaced(ONE.0, named, "")),
        PrepareError::MissingPdbqtPath
    ));
    assert!(matches!(load(ONE.0.to_owned()), PrepareError::Io { .. }));
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(&directory).unwrap();
}

#[test]
fn fixture_kinematics_gradients_and_receptor_rejection() {
    use fd_core::{Pose, Vec3};
    for fixture in [RIGID, ONE, TWO] {
        let molecule = prepare_molecule(fixture.0, fixture.1).unwrap();
        let k = molecule.to_kinematics().unwrap();
        let mut pose = Pose::identity(k.joints().len());
        let delta: Vec<_> = (0..pose.dof())
            .map(|i| if i < 3 { 0.2 } else { 0.3 })
            .collect();
        pose = pose.retract(&delta).unwrap();
        let mut coords = vec![Vec3::ZERO; k.reference_coords().len()];
        k.apply_pose(&pose, &mut coords).unwrap();
        let grads: Vec<_> = coords
            .iter()
            .map(|x| *x - Vec3::new(0.3, -0.7, 0.8))
            .collect();
        let mut projected = vec![0.0; pose.dof()];
        k.project_gradient(&pose, &coords, &grads, &mut projected)
            .unwrap();
        let energy = |x: &[Vec3]| -> f64 {
            x.iter()
                .map(|v| (*v - Vec3::new(0.3, -0.7, 0.8)).norm_sq() * 0.5)
                .sum()
        };
        for i in 0..pose.dof() {
            let mut d = vec![0.0; pose.dof()];
            d[i] = 1e-6;
            let mut plus = coords.clone();
            k.apply_pose(&pose.retract(&d).unwrap(), &mut plus).unwrap();
            d[i] = -1e-6;
            let mut minus = coords.clone();
            k.apply_pose(&pose.retract(&d).unwrap(), &mut minus)
                .unwrap();
            assert!(((energy(&plus) - energy(&minus)) / 2e-6 - projected[i]).abs() < 1e-7);
        }
    }
    assert!(matches!(
        prepare_molecule(RECEPTOR.0, RECEPTOR.1)
            .unwrap()
            .to_kinematics(),
        Err(PrepareError::ReceptorKinematics)
    ));
}

/// A methanol-like ligand whose root holds a carbon, an oxygen and a hydrogen
/// on the oxygen (`HD`) or carbon (`H`), with a one-atom branch.
fn root_hydrogen_ligand(hydrogen_type: &str, parent: u32, policy: &str) -> PreparedMolecule {
    let atom = |serial: u32, name: &str, x: f64, y: f64, kind: &str| {
        format!(
            "ATOM  {serial:>5}  {name:<3} LIG A   1    {x:>8.3}{y:>8.3}{:>8.3}  1.00  0.00    {:>6.3} {kind}",
            0.0, 0.0
        )
    };
    let pdbqt = [
        "ROOT".to_owned(),
        atom(1, "C1", 0.0, 0.0, "C"),
        atom(2, "O1", 1.4, 0.0, "OA"),
        atom(3, "H1", 5.0, 7.0, hydrogen_type),
        "ENDROOT".to_owned(),
        "BRANCH   1   4".to_owned(),
        atom(4, "C2", -0.6, 1.4, "C"),
        atom(5, "C3", -2.1, 1.4, "C"),
        "ENDBRANCH   1   4".to_owned(),
        "TORSDOF 1".to_owned(),
    ]
    .join("\n");
    let manifest = format!(
        "schema_version fdmol-v1\nmolecule_id root-hydrogen\nrole ligand\n\
         coordinate_unit angstrom\ncharge_unit elementary_charge\n\
         preparation_tool hand-authored-synthetic\npreparation_version 1\n\
         preparation_options written in a test\ntyping_policy vina-xs-bb64e5e-v1\n\
         hydrogen_policy {policy}\nbond_source authoritative-graph\n\
         bond 1 2 single aromatic=false rotatable=false\n\
         bond {parent} 3 single aromatic=false rotatable=false\n\
         bond 1 4 single aromatic=false rotatable=true\n\
         bond 4 5 single aromatic=false rotatable=false\n"
    );
    prepare_molecule(&manifest, &pdbqt).unwrap()
}

#[test]
fn root_hydrogens_do_not_shift_the_anchor() {
    for (hydrogen_type, parent, policy) in [
        ("HD", 2, "united-nonpolar-polar-retained"),
        ("H", 1, "explicit-all"),
    ] {
        let molecule = root_hydrogen_ligand(hydrogen_type, parent, policy);
        assert_eq!(molecule.root_atom_indices, [0, 1, 2]);
        let kinematics = molecule.to_kinematics().unwrap();
        assert!(
            (kinematics.pivot_ref() - fd_core::Vec3::new(0.7, 0.0, 0.0)).norm() < 1e-12,
            "{hydrogen_type}: {:?}",
            kinematics.pivot_ref()
        );
        // The hydrogen is still part of the pose geometry.
        assert_eq!(kinematics.reference_coords().len(), 5);
    }
}

#[test]
fn invalid_root_lists_are_rejected_without_fallback() {
    use fd_core::EvalError;
    let molecule = root_hydrogen_ligand("HD", 2, "united-nonpolar-polar-retained");
    for (roots, expected) in [
        (vec![], "ligand has no root atoms"),
        (vec![0, 99], "root atom index out of bounds"),
        (vec![0, 1, 0], "duplicate root atom index"),
        // The branch child and another moving atom.
        (vec![0, 3], "a root atom is in a moving branch subtree"),
        (vec![0, 4], "a root atom is in a moving branch subtree"),
        (vec![2], "root fragment has no heavy atom"),
    ] {
        let mut bad = molecule.clone();
        bad.root_atom_indices = roots;
        match bad.to_kinematics() {
            Err(PrepareError::Kinematics(EvalError::InvalidInput(message))) => {
                assert_eq!(message, expected, "{:?}", bad.root_atom_indices)
            }
            other => panic!("{:?}: {other:?}", bad.root_atom_indices),
        }
    }
}
