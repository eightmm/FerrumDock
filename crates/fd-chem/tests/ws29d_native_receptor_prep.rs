//! Integration tests for WS29-D pure-Rust Gasteiger-Marsili standard-protein
//! receptor preparation (`fd_chem::native_receptor`).

use fd_chem::gateway::{Declared, PdbModelSelection};
use fd_chem::molecule::{Bond, BondOrder, MoleculeRole};
use fd_chem::native_ligand::NativeProfile;
use fd_chem::native_receptor::geometry::{
    find_severe_undeclared_contact, validate_no_severe_undeclared_contact, SevereContact,
    MAX_SEVERE_CONTACT_BONDS,
};
use fd_chem::native_receptor::{
    prepare_mmcif_receptor, prepare_pdb_receptor, prepare_pdb_receptor_composed,
    prepare_pdb_receptor_omitting_solvent, prepare_pdb_receptor_retaining_dms,
    prepare_pdb_receptor_retaining_peg, prepare_pdb_receptor_retaining_solvent,
    prepare_pdb_receptor_retaining_solvent_and_sulfate,
    prepare_pdb_receptor_retaining_solvent_modeling_gol_oh, prepare_pdb_receptor_retaining_sulfate,
    prepare_pdb_receptor_typed, AltlocPolicy, DisulfidePolicy, DmsComposition, FixedIonPolicy,
    HeteroPolicy, HistidineState, NativeReceptorAtomOrigin, NativeReceptorError,
    NativeReceptorOptions, ReceptorComposition, SolventSourceHydrogenDisposition as DmsDisposition,
    TerminiPolicy, TYPED_RECEPTOR_POLICY,
};
use fd_chem::{
    load_prepared_molecule, sha256_hex, BondSource, Element, HydrogenPolicy, PreparedMolecule,
    RecordKind,
};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

/// Generate a valid minimal synthetic multi-residue PDB covering all 20
/// standard amino acids + disulfide (CYX) + N/C termini + insertion code.
fn twenty_residue_pdb() -> String {
    // Use well-separated coordinates along X so heavy atoms and generated H never clash,
    // keeping adjacent C->N peptide bond lengths at ~1.33 A.
    struct ResSpec {
        name: &'static str,
        resseq: i32,
        icode: char,
        chain: char,
        extras: &'static [(&'static str, &'static str, [f64; 3])],
    }

    let residues = [
        ResSpec {
            name: "ALA",
            resseq: 1,
            icode: ' ',
            chain: 'A',
            extras: &[("CB", "C", [0.0, 2.9, 0.0])],
        },
        ResSpec {
            name: "GLY",
            resseq: 2,
            icode: ' ',
            chain: 'A',
            extras: &[],
        },
        ResSpec {
            name: "VAL",
            resseq: 3,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG1", "C", [-1.2, 3.8, 0.5]),
                ("CG2", "C", [1.2, 3.8, -0.5]),
            ],
        },
        ResSpec {
            name: "LEU",
            resseq: 4,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("CD1", "C", [-1.2, 5.2, 0.5]),
                ("CD2", "C", [1.2, 5.2, -0.5]),
            ],
        },
        ResSpec {
            name: "ILE",
            resseq: 5,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG1", "C", [-1.2, 3.8, 0.4]),
                ("CG2", "C", [1.2, 3.8, -0.4]),
                ("CD1", "C", [-1.2, 5.3, 0.4]),
            ],
        },
        ResSpec {
            name: "PRO",
            resseq: 6,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.3, 2.9, 0.0]),
                ("CG", "C", [-0.7, 3.6, 0.0]),
                ("CD", "C", [-1.6, 2.4, 0.0]),
            ],
        },
        ResSpec {
            name: "SER",
            resseq: 7,
            icode: ' ',
            chain: 'A',
            extras: &[("CB", "C", [0.0, 2.9, 0.0]), ("OG", "O", [0.0, 4.3, 0.0])],
        },
        ResSpec {
            name: "THR",
            resseq: 8,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("OG1", "O", [-1.1, 3.8, 0.0]),
                ("CG2", "C", [1.1, 3.8, 0.0]),
            ],
        },
        ResSpec {
            name: "CYS",
            resseq: 9,
            icode: ' ',
            chain: 'A',
            extras: &[("CB", "C", [0.0, 2.9, 0.0]), ("SG", "S", [0.0, 4.7, 0.0])],
        },
        ResSpec {
            name: "MET",
            resseq: 10,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("SD", "S", [0.0, 6.2, 0.0]),
                ("CE", "C", [1.5, 7.0, 0.0]),
            ],
        },
        ResSpec {
            name: "ASN",
            resseq: 11,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("OD1", "O", [-1.0, 5.1, 0.0]),
                ("ND2", "N", [1.1, 5.1, 0.0]),
            ],
        },
        ResSpec {
            name: "GLN",
            resseq: 12,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("CD", "C", [0.0, 5.9, 0.0]),
                ("OE1", "O", [-1.0, 6.6, 0.0]),
                ("NE2", "N", [1.1, 6.6, 0.0]),
            ],
        },
        ResSpec {
            name: "ASP",
            resseq: 13,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("OD1", "O", [-1.0, 5.2, 0.0]),
                ("OD2", "O", [1.0, 5.2, 0.0]),
            ],
        },
        ResSpec {
            name: "GLU",
            resseq: 14,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("CD", "C", [0.0, 5.9, 0.0]),
                ("OE1", "O", [-1.0, 6.7, 0.0]),
                ("OE2", "O", [1.0, 6.7, 0.0]),
            ],
        },
        ResSpec {
            name: "LYS",
            resseq: 15,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("CD", "C", [0.0, 5.9, 0.0]),
                ("CE", "C", [0.0, 7.4, 0.0]),
                ("NZ", "N", [0.0, 8.9, 0.0]),
            ],
        },
        ResSpec {
            name: "ARG",
            resseq: 16,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("CD", "C", [0.0, 5.9, 0.0]),
                ("NE", "N", [0.0, 7.3, 0.0]),
                ("CZ", "C", [0.0, 8.7, 0.0]),
                ("NH1", "N", [-1.1, 9.4, 0.0]),
                ("NH2", "N", [1.1, 9.4, 0.0]),
            ],
        },
        ResSpec {
            name: "HIS",
            resseq: 17,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("ND1", "N", [-1.1, 5.2, 0.0]),
                ("CD2", "C", [1.1, 5.2, 0.0]),
                ("CE1", "C", [-0.7, 6.5, 0.0]),
                ("NE2", "N", [0.7, 6.5, 0.0]),
            ],
        },
        ResSpec {
            name: "PHE",
            resseq: 18,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("CD1", "C", [-1.2, 5.1, 0.0]),
                ("CD2", "C", [1.2, 5.1, 0.0]),
                ("CE1", "C", [-1.2, 6.5, 0.0]),
                ("CE2", "C", [1.2, 6.5, 0.0]),
                ("CZ", "C", [0.0, 7.2, 0.0]),
            ],
        },
        ResSpec {
            name: "TYR",
            resseq: 19,
            icode: ' ',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("CD1", "C", [-1.2, 5.1, 0.0]),
                ("CD2", "C", [1.2, 5.1, 0.0]),
                ("CE1", "C", [-1.2, 6.5, 0.0]),
                ("CE2", "C", [1.2, 6.5, 0.0]),
                ("CZ", "C", [0.0, 7.2, 0.0]),
                ("OH", "O", [0.0, 8.6, 0.0]),
            ],
        },
        ResSpec {
            name: "TRP",
            resseq: 19,
            icode: 'A',
            chain: 'A',
            extras: &[
                ("CB", "C", [0.0, 2.9, 0.0]),
                ("CG", "C", [0.0, 4.4, 0.0]),
                ("CD1", "C", [-1.1, 5.2, 0.0]),
                ("CD2", "C", [1.1, 5.2, 0.0]),
                ("NE1", "N", [-0.7, 6.5, 0.0]),
                ("CE2", "C", [0.7, 6.5, 0.0]),
                ("CE3", "C", [2.4, 5.0, 0.0]),
                ("CZ2", "C", [1.6, 7.6, 0.0]),
                ("CZ3", "C", [3.3, 6.1, 0.0]),
                ("CH2", "C", [2.9, 7.4, 0.0]),
            ],
        },
        // Disulfide partner on chain B with SG 2.04 A away from CYS A 9 SG (at [8*4.33, 4.7, 0.0]).
        ResSpec {
            name: "CYS",
            resseq: 1,
            icode: ' ',
            chain: 'B',
            extras: &[
                ("CB", "C", [0.0, 2.9, 2.04]),
                ("SG", "S", [-43.3, 4.7, 2.04]), // overwritten cleanly below
            ],
        },
    ];

    let mut out = String::new();
    // Chain A CYS 9 has x_base = 8 * 4.33 = 34.64, so SG is at (34.64, 4.700, 0.000).
    let _ = writeln!(
        out,
        "SSBOND   1 CYS A    9    CYS B    1                          1555   1555  2.04"
    );

    let mut serial = 1usize;
    let mut prev_chain = ' ';
    for (idx, r) in residues.iter().enumerate() {
        if prev_chain == 'A' && r.chain == 'B' {
            let _ = writeln!(out, "TER");
        }
        prev_chain = r.chain;
        let x0 = if r.chain == 'A' {
            (idx as f64) * 4.33
        } else {
            34.64
        };
        let z0 = if r.chain == 'A' { 0.0 } else { 8.0 };

        let n = [x0 - 1.5, 0.0, z0];
        let ca = [x0, 1.4, z0];
        let c = [x0 + 1.5, 0.0, z0];
        let o = [x0 + 1.5, -1.2, z0];

        let mut push_atom = |name: &str, elem: &str, pos: [f64; 3]| {
            let formatted_name = format!(" {name:<3}");
            let _ = writeln!(
                out,
                "ATOM  {:>5} {} {:>3} {}{:>4}{}   {:>8.3}{:>8.3}{:>8.3}  1.00 20.00          {:>2}",
                serial,
                formatted_name,
                r.name,
                r.chain,
                r.resseq,
                r.icode,
                pos[0],
                pos[1],
                pos[2],
                elem
            );
            serial += 1;
        };

        push_atom("N", "N", n);
        push_atom("CA", "C", ca);
        push_atom("C", "C", c);
        push_atom("O", "O", o);
        if r.name == "TRP" {
            // Terminal carboxylate OXT on chain A end
            push_atom("OXT", "O", [x0 + 2.6, 0.6, z0]);
        }
        for &(ename, elem, rel) in r.extras {
            let pos = if r.chain == 'B' && ename == "SG" {
                [34.64, 4.700, 2.040]
            } else if r.chain == 'B' && ename == "CB" {
                [34.64, 3.000, 3.000]
            } else {
                [x0 + rel[0], rel[1], z0 + rel[2]]
            };
            push_atom(ename, elem, pos);
        }
    }
    let _ = writeln!(out, "TER\nEND");
    out
}

#[test]
fn prepares_all_twenty_residues_disulfides_termini_and_roundtrips() {
    let pdb = twenty_residue_pdb();
    let opts = NativeReceptorOptions {
        his_default: HistidineState::Hie,
        termini: TerminiPolicy::Charged,
        profile: NativeProfile::Vina,
        ..Default::default()
    };
    let rec = prepare_pdb_receptor(pdb.as_bytes(), &opts).expect("20-aa + CYX PDB prepares");
    assert_eq!(rec.residue_count, 21);
    assert_eq!(rec.disulfide_count, 1);
    assert_eq!(rec.peptide_bond_count, 19);
    assert_eq!(rec.n_termini_count, 2);
    assert_eq!(rec.c_termini_count, 1);
    // Expected formal charge:
    // +1 (chain A N-term) +1 (chain B N-term) -1 (chain A OXT) -1 (ASP) -1 (GLU) +1 (LYS) +1 (ARG) = +1
    assert_eq!(rec.charges.formal_total_e, 1);
    assert!((rec.charges.partial_total_e - 1.0).abs() < 1e-8);
    assert!(rec.charges.model.contains("GasteigerMarsili"));
    assert!(rec.nonpolar_h_merged_count > 40);

    // Every disulfide CYX SG must be typed SA (no H), not S.
    let cyx_sgs: Vec<_> = rec
        .prepared
        .atoms
        .iter()
        .filter(|a| a.raw.raw_record.contains("CYX") && a.raw.atom_name.trim() == "SG")
        .collect();
    assert_eq!(cyx_sgs.len(), 2);
    for a in &cyx_sgs {
        assert_eq!(a.raw.raw_ad_type, "SA");
    }

    // Write files and reload via path-based load_prepared_molecule.
    let dir = std::env::temp_dir().join(format!("fd-ws29d-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("receptor.pdbqt"), &rec.pdbqt).unwrap();
    fs::write(dir.join("receptor.fdmol"), &rec.fdmol).unwrap();
    let loaded = load_prepared_molecule(&PathBuf::from(&dir).join("receptor.fdmol")).unwrap();
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(loaded.atoms.len(), rec.prepared.atoms.len());
    assert_eq!(loaded.bonds.len(), rec.prepared.bonds.len());
}

#[test]
fn glycine_fixture_prepares_across_his_and_explicit_h_policies() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/native_score/glycine.pdb"
    );
    let bytes = fs::read(path).unwrap();
    let zwitterion = prepare_pdb_receptor(
        &bytes,
        &NativeReceptorOptions {
            termini: TerminiPolicy::Charged,
            hydrogen_policy: HydrogenPolicy::ExplicitAll,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(zwitterion.residue_count, 1);
    assert_eq!(zwitterion.nonpolar_h_merged_count, 0);
    assert_eq!(zwitterion.charges.formal_total_e, 0);
    assert!(zwitterion.charges.partial_total_e.abs() < 1e-8);

    // `glycine.pdb` has C-terminal OXT (-1), so NeutralN yields formal charge -1.
    let neutral_n = prepare_pdb_receptor(
        &bytes,
        &NativeReceptorOptions {
            termini: TerminiPolicy::NeutralN,
            hydrogen_policy: HydrogenPolicy::UnitedNonpolarPolarRetained,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(neutral_n.charges.formal_total_e, -1);
    assert!((neutral_n.charges.partial_total_e + 1.0).abs() < 1e-8);
}

#[test]
fn prepares_mmcif_standard_protein_and_rejects_bad_inputs_fail_closed() {
    let mmcif = "\
data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 0.000 0.000 0.000 1.00 10.00 1
ATOM 2 C CA . ALA A 1 1.450 0.000 0.000 1.00 10.00 1
ATOM 3 C C . ALA A 1 2.000 1.420 0.000 1.00 10.00 1
ATOM 4 O O . ALA A 1 1.250 2.400 0.000 1.00 10.00 1
ATOM 5 C CB . ALA A 1 1.950 -0.750 1.250 1.00 10.00 1
";
    let opts = NativeReceptorOptions {
        model: PdbModelSelection::Model(1),
        ..Default::default()
    };
    let rec = prepare_mmcif_receptor(mmcif.as_bytes(), &opts).unwrap();
    assert_eq!(rec.residue_count, 1);

    // Reject missing heavy atom (drop CB).
    let missing_cb = mmcif.replace(
        "ATOM 5 C CB . ALA A 1 1.950 -0.750 1.250 1.00 10.00 1\n",
        "",
    );
    assert!(matches!(
        prepare_mmcif_receptor(missing_cb.as_bytes(), &opts),
        Err(NativeReceptorError::Chemistry(_))
    ));

    // Reject HETATM by default.
    let het_pdb = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       2.000   1.420   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.250   2.400   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       1.950  -0.750   1.250  1.00 10.00           C
HETATM    6  ZN   ZN A   2       5.000   5.000   5.000  1.00 10.00          ZN
";
    assert!(matches!(
        prepare_pdb_receptor(het_pdb.as_bytes(), &NativeReceptorOptions::default()),
        Err(NativeReceptorError::Policy(_))
    ));
    let dropped = prepare_pdb_receptor(
        het_pdb.as_bytes(),
        &NativeReceptorOptions {
            hetero: HeteroPolicy::DropSelected,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(dropped.dropped_hetero_count, 1);

    // Reject close undeclared CYS SG-SG contact without SSBOND.
    let close_cys = "\
ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  CYS A   1       1.450   0.000   0.000  1.00 10.00           C
ATOM      3  C   CYS A   1       2.000   1.420   0.000  1.00 10.00           C
ATOM      4  O   CYS A   1       1.250   2.400   0.000  1.00 10.00           O
ATOM      5  CB  CYS A   1       1.950  -0.750   1.250  1.00 10.00           C
ATOM      6  SG  CYS A   1       2.000  -2.500   1.250  1.00 10.00           S
TER
ATOM      7  N   CYS B   1       0.000   0.000   5.000  1.00 10.00           N
ATOM      8  CA  CYS B   1       1.450   0.000   5.000  1.00 10.00           C
ATOM      9  C   CYS B   1       2.000   1.420   5.000  1.00 10.00           C
ATOM     10  O   CYS B   1       1.250   2.400   5.000  1.00 10.00           O
ATOM     11  CB  CYS B   1       1.950  -0.750   3.750  1.00 10.00           C
ATOM     12  SG  CYS B   1       2.000  -2.500   3.280  1.00 10.00           S
";
    assert!(matches!(
        prepare_pdb_receptor(close_cys.as_bytes(), &NativeReceptorOptions::default()),
        Err(NativeReceptorError::Chemistry(_))
    ));

    // Infer rejects a second SG contact (three mutually close SG atoms).
    let triple_cys = format!(
        "{close_cys}TER\n\
ATOM     13  N   CYS C   1       0.000   0.000   2.000  1.00 10.00           N\n\
ATOM     14  CA  CYS C   1       1.450   0.000   2.000  1.00 10.00           C\n\
ATOM     15  C   CYS C   1       2.000   1.420   2.000  1.00 10.00           C\n\
ATOM     16  O   CYS C   1       1.250   2.400   2.000  1.00 10.00           O\n\
ATOM     17  CB  CYS C   1       1.950  -0.750   2.500  1.00 10.00           C\n\
ATOM     18  SG  CYS C   1       2.000  -2.500   2.200  1.00 10.00           S\n"
    );
    let ambiguous = prepare_pdb_receptor(
        triple_cys.as_bytes(),
        &NativeReceptorOptions {
            disulfides: DisulfidePolicy::Infer,
            ..Default::default()
        },
    );
    assert!(
        matches!(&ambiguous, Err(NativeReceptorError::Chemistry(m)) if m.contains("ambiguous CYS SG contacts")),
        "{ambiguous:?}"
    );

    // Omission boxes are validated at the library boundary.
    let missing_cb_pdb = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       2.000   1.420   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.250   2.400   0.000  1.00 10.00           O
";
    for (size, stiffness) in [
        (fd_core::Vec3::new(-1.0, 1.0, 1.0), 1000.0),
        (fd_core::Vec3::new(0.0, 1.0, 1.0), 1000.0),
        (fd_core::Vec3::new(f64::NAN, 1.0, 1.0), 1000.0),
        (fd_core::Vec3::new(f64::INFINITY, 1.0, 1.0), 1000.0),
        (fd_core::Vec3::new(1.0, 1.0, 1.0), f64::NAN),
    ] {
        let opts = NativeReceptorOptions {
            omit_incomplete_outside_box: Some(fd_scoring::SearchBox {
                center: fd_core::Vec3::new(100.0, 100.0, 100.0),
                size,
                penalty_stiffness: stiffness,
            }),
            ..Default::default()
        };
        assert!(
            matches!(
                prepare_pdb_receptor(missing_cb_pdb.as_bytes(), &opts),
                Err(NativeReceptorError::Policy(ref m)) if m.contains("invalid omit-incomplete search box")
            ),
            "size {size:?}"
        );
    }

    // Reject ambiguous altloc unless explicitly selected.
    let alt_pdb = "\
ATOM      1  N  AALA A   1       0.000   0.000   0.000  0.50 10.00           N
ATOM      2  N  BALA A   1       0.100   0.000   0.000  0.50 10.00           N
ATOM      3  CA  ALA A   1       1.450   0.000   0.000  1.00 10.00           C
ATOM      4  C   ALA A   1       2.000   1.420   0.000  1.00 10.00           C
ATOM      5  O   ALA A   1       1.250   2.400   0.000  1.00 10.00           O
ATOM      6  CB  ALA A   1       1.950  -0.750   1.250  1.00 10.00           C
";
    assert!(matches!(
        prepare_pdb_receptor(alt_pdb.as_bytes(), &NativeReceptorOptions::default()),
        Err(NativeReceptorError::Policy(_))
    ));
    let alt_ok = prepare_pdb_receptor(
        alt_pdb.as_bytes(),
        &NativeReceptorOptions {
            altloc: AltlocPolicy::Select('A'),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(alt_ok.residue_count, 1);

    // Reject ferrum-s0 and unknown histidine/noncanonical residue.
    assert!(matches!(
        prepare_mmcif_receptor(
            mmcif.as_bytes(),
            &NativeReceptorOptions {
                profile: NativeProfile::FerrumS0,
                ..opts
            }
        ),
        Err(NativeReceptorError::Policy(_))
    ));
    assert_eq!(DisulfidePolicy::default(), DisulfidePolicy::DeclaredSsbond);
}

// ---- opt-in fixed divalent PDB ions (#214: Zn and Zn/Mg/Ca/Mn) --------------

const ZN_MINI_PROTEIN: &str = "\
ATOM      1  N   ALA A   1      -1.500   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       0.000   1.400   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       1.500   0.000   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.500  -1.200   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       0.000   2.900   0.000  1.00 10.00           C
ATOM      6  N   SER A   2       2.830   0.000   0.000  1.00 10.00           N
ATOM      7  CA  SER A   2       4.330   1.400   0.000  1.00 10.00           C
ATOM      8  C   SER A   2       5.830   0.000   0.000  1.00 10.00           C
ATOM      9  O   SER A   2       5.830  -1.200   0.000  1.00 10.00           O
ATOM     10  CB  SER A   2       4.330   2.900   0.000  1.00 10.00           C
ATOM     11  OG  SER A   2       4.330   4.300   0.000  1.00 10.00           O
ATOM     12  OXT SER A   2       6.930   0.600   0.000  1.00 10.00           O
TER
";

#[allow(clippy::too_many_arguments)]
fn hetatm(
    serial: u32,
    name: &str,
    altloc: char,
    resname: &str,
    chain: char,
    seq: i32,
    xyz: [f64; 3],
    occ: f64,
    element: &str,
    charge: &str,
) -> String {
    format!(
        "HETATM{serial:>5} {name:<4}{altloc}{resname:>3} {chain}{seq:>4}    {:>8.3}{:>8.3}{:>8.3}{occ:>6.2}{:>6.2}          {element:>2}{charge:>2}\n",
        xyz[0], xyz[1], xyz[2], 20.0
    )
}

fn good_divalent(serial: u32, code: &str, seq: i32, xyz: [f64; 3]) -> String {
    hetatm(serial, code, ' ', code, 'A', seq, xyz, 1.0, code, "2+")
}

fn with_ions(body: &str) -> String {
    format!("{ZN_MINI_PROTEIN}{body}END\n")
}

fn ion_options(fixed_ions: FixedIonPolicy) -> NativeReceptorOptions {
    NativeReceptorOptions {
        fixed_ions,
        ..Default::default()
    }
}

fn link_record(kind: &str, a: (&str, &str, char, i32), b: (&str, &str, char, i32)) -> String {
    let mut line = vec![b' '; 78];
    let mut put =
        |at: usize, text: &str| line[at..at + text.len()].copy_from_slice(text.as_bytes());
    put(0, kind);
    for (base, (name, res, chain, seq)) in [(12, a), (42, b)] {
        put(base, &format!("{name:<4}"));
        put(base + 5, &format!("{res:>3}"));
        put(base + 9, &chain.to_string());
        put(base + 10, &format!("{seq:>4}"));
    }
    format!("{}\n", String::from_utf8(line).unwrap())
}

#[test]
fn fixed_ion_policies_retain_explicit_divalent_sites_preserve_polymer_charges_and_close_ad4_and_ferrum(
) {
    let plain_pdb = format!("{ZN_MINI_PROTEIN}END\n");
    let plain =
        prepare_pdb_receptor(plain_pdb.as_bytes(), &NativeReceptorOptions::default()).unwrap();
    let zn_body = good_divalent(13, "ZN", 101, [3.0, 6.0, 2.0]);
    let mixed_body = [
        good_divalent(13, "ZN", 101, [3.0, 6.0, 2.0]),
        good_divalent(14, "MG", 102, [6.0, 6.0, 2.0]),
        good_divalent(15, "CA", 103, [9.0, 6.0, 2.0]),
        good_divalent(16, "MN", 104, [12.0, 6.0, 2.0]),
    ]
    .concat();

    let lig_3ptb = load_prepared_molecule(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes/3ptb/ligand.fdmol"),
    )
    .unwrap();
    let rec_3ptb = load_prepared_molecule(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes/3ptb/receptor.fdmol"),
    )
    .unwrap();
    let mini_rec = load_prepared_molecule(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/mini_receptor.fdmol"),
    )
    .unwrap();
    // External metal-bearing fixtures and ordinary native receptors stay open to AD4.
    fd_chem::ad4::validate_prepared_charge_domain(&rec_3ptb).unwrap();
    fd_chem::ad4::validate_prepared_charge_domain(&mini_rec).unwrap();
    fd_chem::ad4::validate_prepared_charge_domain(&plain.prepared).unwrap();

    for (policy, token, body, expected) in [
        (
            FixedIonPolicy::ZincPdbHetatm,
            "fixed-ions=zn-pdb-hetatm-v1",
            zn_body.as_str(),
            &[(
                13_i64,
                14_usize,
                101,
                "ZN",
                fd_chem::Element::Zn,
                "Zn",
                [3.0, 6.0, 2.0],
            )][..],
        ),
        (
            FixedIonPolicy::DivalentPdbHetatm,
            "fixed-ions=divalent-pdb-hetatm-v1",
            mixed_body.as_str(),
            &[
                (
                    13,
                    14,
                    101,
                    "ZN",
                    fd_chem::Element::Zn,
                    "Zn",
                    [3.0, 6.0, 2.0],
                ),
                (
                    14,
                    15,
                    102,
                    "MG",
                    fd_chem::Element::Mg,
                    "Mg",
                    [6.0, 6.0, 2.0],
                ),
                (
                    15,
                    16,
                    103,
                    "CA",
                    fd_chem::Element::Ca,
                    "Ca",
                    [9.0, 6.0, 2.0],
                ),
                (
                    16,
                    17,
                    104,
                    "MN",
                    fd_chem::Element::Mn,
                    "Mn",
                    [12.0, 6.0, 2.0],
                ),
            ][..],
        ),
    ] {
        let pdb = with_ions(body);
        for profile in [NativeProfile::Vina, NativeProfile::Vinardo] {
            let rec = prepare_pdb_receptor(
                pdb.as_bytes(),
                &NativeReceptorOptions {
                    profile,
                    ..ion_options(policy)
                },
            )
            .unwrap();
            let count = expected.len();
            assert_eq!(rec.residue_count, 2);
            assert_eq!(rec.prepared.atoms.len(), plain.prepared.atoms.len() + count);
            assert_eq!(rec.prepared.bonds.len(), plain.prepared.bonds.len());
            assert_eq!(rec.dropped_hetero_count, 0);
            assert_eq!(rec.fixed_ions.len(), count);

            for (k, &(serial, line, seq, code, element, ad_code, xyz)) in
                expected.iter().enumerate()
            {
                let ion = &rec.fixed_ions[k];
                let out_idx = plain.prepared.atoms.len() + k;
                assert_eq!(
                    (ion.source_serial, ion.source_line, ion.model),
                    (serial, line, None)
                );
                assert_eq!(
                    (ion.chain, ion.residue_seq, ion.insertion_code),
                    ('A', seq, None)
                );
                assert_eq!(
                    (ion.residue_name.as_str(), ion.atom_name.as_str()),
                    (code, code)
                );
                assert_eq!((ion.element, ion.formal_charge), (element, 2));
                assert_eq!(
                    (
                        ion.position_angstrom.x,
                        ion.position_angstrom.y,
                        ion.position_angstrom.z
                    ),
                    (xyz[0], xyz[1], xyz[2])
                );
                assert_eq!(ion.output_serial, out_idx + 1);

                let atom = &rec.prepared.atoms[out_idx];
                assert_eq!(atom.element, element);
                assert_eq!(atom.raw.raw_ad_type, ad_code);
                assert_eq!(atom.raw.serial as usize, ion.output_serial);
                assert_eq!(atom.raw.partial_charge, 2.0);
                assert_eq!(rec.xs_types[out_idx], Some(fd_chem::XsAtomType::MetD));
                assert_eq!(atom.xs_type, Some(fd_chem::XsAtomType::MetD));
                assert!(rec
                    .pdbqt
                    .lines()
                    .any(|l| l.starts_with("HETATM") && l.contains(&format!(" {code} A {seq}"))));
                assert!(rec
                    .fdmol
                    .contains(&format!("atom {} formal_charge=2", ion.output_serial)));
            }

            let charge_delta = (2 * count) as i32;
            assert_eq!(
                rec.charges.formal_total_e,
                plain.charges.formal_total_e + charge_delta
            );
            assert!(
                (rec.charges.partial_total_e
                    - plain.charges.partial_total_e
                    - f64::from(charge_delta))
                .abs()
                    < 1e-8
            );
            for (a, b) in rec.prepared.atoms.iter().zip(&plain.prepared.atoms) {
                assert_eq!(a.raw.partial_charge, b.raw.partial_charge);
            }
            assert!(rec.pdbqt.contains(
                "REMARK FerrumDock charge-domain native-gasteiger12-fixed-formal-ion-v1"
            ));
            assert!(rec.prepared.provenance.preparation_options.contains(token));
        }

        // Reload check: AD4 rejects both remark-marked and remark-stripped fixed-ion artifacts,
        // and FerrumScore rejects fixed-ion receptors.
        let rec = prepare_pdb_receptor(pdb.as_bytes(), &ion_options(policy)).unwrap();
        assert!(fd_chem::ad4::validate_prepared_charge_domain(&rec.prepared).is_err());
        let dir = std::env::temp_dir().join(format!(
            "fd-ws29d-ions-{}-{:?}",
            std::process::id(),
            policy.policy_id().unwrap()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("receptor.pdbqt"), &rec.pdbqt).unwrap();
        fs::write(dir.join("receptor.fdmol"), &rec.fdmol).unwrap();
        let loaded = load_prepared_molecule(&dir.join("receptor.fdmol")).unwrap();
        let _ = fs::remove_dir_all(&dir);
        let mut stripped = loaded.clone();
        stripped.remarks.retain(|r| !r.contains("charge-domain"));
        let mut marker_only = loaded.clone();
        marker_only.provenance.preparation_tool = "external".to_owned();
        marker_only.provenance.preparation_options.clear();
        assert!(fd_chem::ad4::validate_prepared_charge_domain(&loaded).is_err());
        assert!(fd_chem::ad4::validate_prepared_charge_domain(&stripped).is_err());
        assert!(fd_chem::ad4::validate_prepared_charge_domain(&marker_only).is_err());
        assert!(fd_chem::ad4::PreparedAd4::new(&marker_only, &lig_3ptb).is_err());
        assert!(fd_chem::ferrum::PreparedFerrum::new(&loaded, &lig_3ptb).is_err());

        // Ion-free input under the opt-in produces byte-identical ordinary outputs without markers.
        let free = prepare_pdb_receptor(plain_pdb.as_bytes(), &ion_options(policy)).unwrap();
        assert!(free.fixed_ions.is_empty());
        assert_eq!(free.pdbqt, plain.pdbqt);
        assert_eq!(free.fdmol, plain.fdmol);
        assert!(!free
            .prepared
            .provenance
            .preparation_options
            .contains("fixed-ions"));
        fd_chem::ad4::validate_prepared_charge_domain(&free.prepared).unwrap();
    }
}

#[test]
fn fixed_ion_policies_fail_closed_on_chemistry_identity_link_and_policy_violations() {
    let zn = good_divalent(13, "ZN", 101, [3.0, 6.0, 2.0]);
    let zn_pdb = with_ions(&zn);

    // Strict default rejects HETATM ions; DropSelected drops without retaining fixed ions.
    assert!(prepare_pdb_receptor(zn_pdb.as_bytes(), &NativeReceptorOptions::default()).is_err());
    let dropped = prepare_pdb_receptor(
        zn_pdb.as_bytes(),
        &NativeReceptorOptions {
            hetero: HeteroPolicy::DropSelected,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (dropped.dropped_hetero_count, dropped.fixed_ions.len()),
        (1, 0)
    );

    // Legacy zinc-only policy rejects Mg, Ca, and Mn (alone or mixed with Zn).
    for (code, seq) in [("MG", 102), ("CA", 103), ("MN", 104)] {
        let ion = good_divalent(14, code, seq, [6.0, 6.0, 2.0]);
        for body in [ion.clone(), format!("{zn}{ion}")] {
            let err = prepare_pdb_receptor(
                with_ions(&body).as_bytes(),
                &ion_options(FixedIonPolicy::ZincPdbHetatm),
            )
            .unwrap_err();
            assert!(
                matches!(err, NativeReceptorError::Policy(_))
                    && err
                        .to_string()
                        .contains(&format!("unsupported HETATM {code}")),
                "{code}: {err}"
            );
        }
    }

    let mk = |name, alt, res, seq, occ, el, q| {
        hetatm(13, name, alt, res, 'A', seq, [3., 6., 2.], occ, el, q)
    };
    let zn_link = link_record("LINK", ("ZN", "ZN", 'A', 101), ("OG", "SER", 'A', 2));
    let mg_sltbrg = link_record("SLTBRG", ("MG", "MG", 'A', 102), ("OG", "SER", 'A', 2));
    let clipped_mg = link_record("LINK", ("OG", "SER", 'A', 2), ("MG", "MG", 'A', 102));
    let cases: Vec<(&str, FixedIonPolicy, String, &str)> = vec![
        (
            "zn blank element",
            FixedIonPolicy::ZincPdbHetatm,
            mk("ZN", ' ', "ZN", 101, 1.0, "", "2+"),
            "element Zn",
        ),
        (
            "zn wrong element",
            FixedIonPolicy::ZincPdbHetatm,
            mk("ZN", ' ', "ZN", 101, 1.0, "CU", "2+"),
            "element Zn",
        ),
        (
            "zn wrong residue",
            FixedIonPolicy::ZincPdbHetatm,
            mk("ZN", ' ', "HOH", 101, 1.0, "ZN", "2+"),
            "both be ZN",
        ),
        (
            "zn atom alias",
            FixedIonPolicy::ZincPdbHetatm,
            mk("ZN1", ' ', "ZN", 101, 1.0, "ZN", "2+"),
            "both be ZN",
        ),
        (
            "zn missing charge",
            FixedIonPolicy::ZincPdbHetatm,
            mk("ZN", ' ', "ZN", 101, 1.0, "ZN", ""),
            "2+ formal charge",
        ),
        (
            "zn charge 1+",
            FixedIonPolicy::ZincPdbHetatm,
            mk("ZN", ' ', "ZN", 101, 1.0, "ZN", "1+"),
            "2+ formal charge",
        ),
        (
            "zn charge 2-",
            FixedIonPolicy::ZincPdbHetatm,
            mk("ZN", ' ', "ZN", 101, 1.0, "ZN", "2-"),
            "2+ formal charge",
        ),
        (
            "zn partial occ",
            FixedIonPolicy::ZincPdbHetatm,
            mk("ZN", ' ', "ZN", 101, 0.5, "ZN", "2+"),
            "occupancy",
        ),
        (
            "zn altloc",
            FixedIonPolicy::ZincPdbHetatm,
            mk("ZN", 'A', "ZN", 101, 1.0, "ZN", "2+"),
            "alternate locations",
        ),
        (
            "zn polymer key collision",
            FixedIonPolicy::ZincPdbHetatm,
            mk("ZN", ' ', "ZN", 2, 1.0, "ZN", "2+"),
            "shared with another",
        ),
        (
            "duplicate zn key",
            FixedIonPolicy::ZincPdbHetatm,
            format!(
                "{zn}{}",
                hetatm(14, "ZN", ' ', "ZN", 'A', 101, [9., 6., 2.], 1.0, "ZN", "2+")
            ),
            "shared with another",
        ),
        (
            "CONECT on zn",
            FixedIonPolicy::ZincPdbHetatm,
            format!("{zn}CONECT   13    3\n"),
            "CONECT",
        ),
        (
            "CONECT partner zn",
            FixedIonPolicy::ZincPdbHetatm,
            format!("{zn}CONECT    3   13\n"),
            "CONECT",
        ),
        (
            "LINK to zn",
            FixedIonPolicy::ZincPdbHetatm,
            format!("{zn_link}{zn}"),
            "LINK/SLTBRG record involves",
        ),
        (
            "LINK conflicting residue spelling",
            FixedIonPolicy::ZincPdbHetatm,
            format!(
                "{}{zn}",
                link_record("LINK", ("ZN", "HOH", 'A', 101), ("OG", "SER", 'A', 2))
            ),
            "LINK/SLTBRG record involves",
        ),
        (
            "unreadable LINK",
            FixedIonPolicy::ZincPdbHetatm,
            format!("LINK   garbage\n{zn}"),
            "LINK/SLTBRG",
        ),
        (
            "mg missing charge",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("MG", ' ', "MG", 102, 1.0, "MG", ""),
            "2+ formal charge",
        ),
        (
            "ca charge 3+",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("CA", ' ', "CA", 103, 1.0, "CA", "3+"),
            "2+ formal charge",
        ),
        (
            "mn charge 2-",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("MN", ' ', "MN", 104, 1.0, "MN", "2-"),
            "2+ formal charge",
        ),
        (
            "mg blank element",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("MG", ' ', "MG", 102, 1.0, "", "2+"),
            "element Mg",
        ),
        (
            "ca element mismatch",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("CA", ' ', "CA", 103, 1.0, "CU", "2+"),
            "element Ca",
        ),
        (
            "ca atom alias",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("CA2", ' ', "CA", 103, 1.0, "CA", "2+"),
            "both be CA",
        ),
        (
            "mn residue mismatch",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("MN", ' ', "HOH", 104, 1.0, "MN", "2+"),
            "both be MN",
        ),
        (
            "mg SLTBRG",
            FixedIonPolicy::DivalentPdbHetatm,
            format!("{mg_sltbrg}{}", good_divalent(13, "MG", 102, [3., 6., 2.])),
            "LINK/SLTBRG record involves",
        ),
        (
            "clipped LINK <56 cols",
            FixedIonPolicy::DivalentPdbHetatm,
            format!(
                "{}\n{}",
                &clipped_mg[..55],
                good_divalent(13, "MG", 102, [3., 6., 2.])
            ),
            "not column-readable",
        ),
        (
            "fe2+ stays closed",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("FE", ' ', "FE", 105, 1.0, "FE", "2+"),
            "unsupported HETATM FE",
        ),
        (
            "fe3+ stays closed",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("FE", ' ', "FE", 105, 1.0, "FE", "3+"),
            "unsupported HETATM FE",
        ),
        (
            "na+ stays closed",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("NA", ' ', "NA", 106, 1.0, "NA", "1+"),
            "unsupported HETATM NA",
        ),
        (
            "k+ stays closed",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("K", ' ', "K", 107, 1.0, "K", "1+"),
            "unsupported HETATM K",
        ),
        (
            "cl- stays closed",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("CL", ' ', "CL", 108, 1.0, "CL", "1-"),
            "unsupported HETATM CL",
        ),
        (
            "unknown HETATM",
            FixedIonPolicy::DivalentPdbHetatm,
            mk("O", ' ', "SO4", 112, 1.0, "O", ""),
            "unsupported HETATM SO4",
        ),
    ];
    for (label, policy, body, expect) in cases {
        let err = prepare_pdb_receptor(with_ions(&body).as_bytes(), &ion_options(policy))
            .map(|_| ())
            .expect_err(label);
        assert!(
            matches!(err, NativeReceptorError::Policy(_)) && err.to_string().contains(expect),
            "{label}: {err}"
        );
    }

    // Trimmed 57-col LINK still keys the ion; unrelated complete LINK and malformed LINK without ion candidate pass.
    let zn_57 = format!("{}\n{zn}", &zn_link[..57]);
    assert!(prepare_pdb_receptor(
        with_ions(&zn_57).as_bytes(),
        &ion_options(FixedIonPolicy::ZincPdbHetatm)
    )
    .is_err());
    let unrelated = link_record("LINK", ("OG", "SER", 'A', 2), ("CB", "ALA", 'A', 1));
    assert!(prepare_pdb_receptor(
        with_ions(&format!("{}{zn}", unrelated.trim_end()))
            .replace(&zn, &format!("\n{zn}"))
            .as_bytes(),
        &ion_options(FixedIonPolicy::ZincPdbHetatm)
    )
    .is_ok());
    assert!(prepare_pdb_receptor(
        format!("LINK   garbage\n{ZN_MINI_PROTEIN}END\n").as_bytes(),
        &ion_options(FixedIonPolicy::ZincPdbHetatm)
    )
    .is_ok());

    // ATOM-record ZN is not a HETATM ion site; selected altloc neither rescues an altloc ion
    // nor hides an altloc-B unsupported HETATM in a selected chain.
    let atom_zn = zn.replacen("HETATM", "ATOM  ", 1);
    assert!(prepare_pdb_receptor(
        with_ions(&atom_zn).as_bytes(),
        &ion_options(FixedIonPolicy::ZincPdbHetatm)
    )
    .is_err());
    let mut select_a = ion_options(FixedIonPolicy::DivalentPdbHetatm);
    select_a.altloc = AltlocPolicy::Select('A');
    assert!(prepare_pdb_receptor(
        with_ions(&mk("MG", 'A', "MG", 102, 1.0, "MG", "2+")).as_bytes(),
        &select_a
    )
    .is_err());
    let fe_alt_b = hetatm(20, "FE", 'B', "FE", 'A', 205, [9., 6., 2.], 0.5, "FE", "2+");
    let err = prepare_pdb_receptor(
        with_ions(&format!(
            "{}{fe_alt_b}",
            good_divalent(13, "MG", 102, [3., 6., 2.])
        ))
        .as_bytes(),
        &select_a,
    )
    .unwrap_err();
    assert!(err.to_string().contains("unsupported HETATM FE"), "{err}");

    // Incompatible options (DropSelected, AD4, FerrumS0) and mmCIF fail closed for both policies.
    let mmcif = "data_x\nloop_\n_atom_site.group_PDB\n_atom_site.id\n";
    for policy in [
        FixedIonPolicy::ZincPdbHetatm,
        FixedIonPolicy::DivalentPdbHetatm,
    ] {
        for bad in [
            NativeReceptorOptions {
                hetero: HeteroPolicy::DropSelected,
                ..ion_options(policy)
            },
            NativeReceptorOptions {
                profile: NativeProfile::Ad4,
                ..ion_options(policy)
            },
            NativeReceptorOptions {
                profile: NativeProfile::FerrumS0,
                ..ion_options(policy)
            },
        ] {
            assert!(prepare_pdb_receptor(zn_pdb.as_bytes(), &bad).is_err());
        }
        let err = prepare_mmcif_receptor(mmcif.as_bytes(), &ion_options(policy)).unwrap_err();
        assert!(err.to_string().contains("mmCIF"), "{err}");
    }
}

#[test]
fn fixed_ion_exact_pdbqt_colocation_guard_covers_ion_ion_and_ion_ordinary_without_altering_normal_geometry(
) {
    let raw_ion = |serial: u32, code: &str, seq: i32, xyz: [&str; 3]| -> String {
        for axis in xyz {
            assert_eq!(axis.len(), 8, "{axis:?}");
        }
        format!(
            "HETATM{serial:>5} {code:<4} {code:>3} A{seq:>4}    {}{}{}  1.00 20.00          {code:>2}2+\n",
            xyz[0], xyz[1], xyz[2]
        )
    };

    let plain_pdb = format!("{ZN_MINI_PROTEIN}END\n");
    let plain =
        prepare_pdb_receptor(plain_pdb.as_bytes(), &NativeReceptorOptions::default()).unwrap();
    let polar_h = plain
        .prepared
        .atoms
        .iter()
        .find(|a| a.element == fd_chem::Element::H)
        .expect("retained polar H");
    let [hx, hy, hz] = [
        format!("{:>8.3}", polar_h.raw.position_angstrom.x),
        format!("{:>8.3}", polar_h.raw.position_angstrom.y),
        format!("{:>8.3}", polar_h.raw.position_angstrom.z),
    ];

    // Exact emitted 8.3 PDBQT co-location fails closed across ion-ion and ion-ordinary
    // pairs, including sub-milli-angstrom rounding and signed zero (-0.000 vs 0.000).
    let overlap_cases: Vec<(&str, FixedIonPolicy, String, &str)> = vec![
        (
            "ion-ion exact",
            FixedIonPolicy::DivalentPdbHetatm,
            format!(
                "{}{}",
                raw_ion(13, "ZN", 101, ["   3.000", "   6.000", "   2.000"]),
                raw_ion(14, "MG", 102, ["   3.000", "   6.000", "   2.000"]),
            ),
            "(3.000, 6.000, 2.000)",
        ),
        (
            "ion-ion sub-milli rounding",
            FixedIonPolicy::ZincPdbHetatm,
            format!(
                "{}{}",
                raw_ion(13, "ZN", 101, ["  3.0001", "   6.000", "   2.000"]),
                raw_ion(14, "ZN", 102, ["  3.0004", "   6.000", "   2.000"]),
            ),
            "(3.000, 6.000, 2.000)",
        ),
        (
            "ion-ion signed zero",
            FixedIonPolicy::DivalentPdbHetatm,
            format!(
                "{}{}",
                raw_ion(13, "ZN", 101, ["  -0.000", "   6.000", " -0.0004"]),
                raw_ion(14, "MG", 102, ["   0.000", "   6.000", "  0.0004"]),
            ),
            "(0.000, 6.000, 0.000)",
        ),
        (
            "ion-polymer heavy atom signed zero",
            FixedIonPolicy::ZincPdbHetatm,
            // ALA A 1 CA is at (0.000, 1.400, 0.000).
            raw_ion(13, "ZN", 101, [" -0.0004", "  1.4002", "  -0.000"]),
            "CA ALA A1",
        ),
        (
            "ion-retained polar hydrogen",
            FixedIonPolicy::DivalentPdbHetatm,
            raw_ion(13, "CA", 103, [&hx, &hy, &hz]),
            "shares exact 8.3 PDBQT coordinate",
        ),
    ];
    for (label, policy, body, expect) in overlap_cases {
        let err = prepare_pdb_receptor(with_ions(&body).as_bytes(), &ion_options(policy))
            .map(|_| ())
            .expect_err(label);
        assert!(
            matches!(&err, NativeReceptorError::Geometry(m) if m.contains(expect)),
            "{label}: {err:?}"
        );
    }

    // Distinct emitted 8.3 coordinates (even 0.001 A apart) stay admitted: no inferred
    // coordination or real-distance tolerance is applied.
    let near_valid = format!(
        "{}{}{}{}",
        raw_ion(13, "ZN", 101, ["   0.001", "   1.400", "   0.000"]),
        raw_ion(14, "MG", 102, ["  -0.001", "   1.400", "   0.000"]),
        raw_ion(15, "CA", 103, ["  3.0004", "   6.000", "   2.000"]),
        raw_ion(16, "MN", 104, ["  3.0006", "   6.000", "   2.000"]),
    );
    let kept = prepare_pdb_receptor(
        with_ions(&near_valid).as_bytes(),
        &ion_options(FixedIonPolicy::DivalentPdbHetatm),
    )
    .unwrap();
    assert_eq!(kept.fixed_ions.len(), 4);

    // Ordinary polymer-polymer geometry policy stays unchanged both without ions and
    // when a retained fixed ion sits at a distinct coordinate.
    let dup_polymer_chain_b = "\
ATOM     21  N   ALA B   1      -1.500   0.000   0.000  1.00 10.00           N
ATOM     22  CA  ALA B   1       0.000   1.400   0.000  1.00 10.00           C
ATOM     23  C   ALA B   1       1.500   0.000   0.000  1.00 10.00           C
ATOM     24  O   ALA B   1       1.500  -1.200   0.000  1.00 10.00           O
ATOM     25  CB  ALA B   1       0.000   2.900   0.000  1.00 10.00           C
ATOM     26  OXT ALA B   1       2.400   0.700   0.000  1.00 10.00           O
TER
";
    let ordinary_overlap = format!("{ZN_MINI_PROTEIN}{dup_polymer_chain_b}END\n");
    assert!(prepare_pdb_receptor(
        ordinary_overlap.as_bytes(),
        &NativeReceptorOptions::default()
    )
    .is_ok());
    let ordinary_overlap_with_ion = format!(
        "{ZN_MINI_PROTEIN}{dup_polymer_chain_b}{}END\n",
        good_divalent(27, "ZN", 101, [3.0, 6.0, 2.0])
    );
    let with_ion = prepare_pdb_receptor(
        ordinary_overlap_with_ion.as_bytes(),
        &ion_options(FixedIonPolicy::ZincPdbHetatm),
    )
    .unwrap();
    assert_eq!(with_ion.fixed_ions.len(), 1);
}

// ---- Typed receptor lane (PreparedMolecule with native atom records) --------

const GLYCINE: &[u8] = include_bytes!("fixtures/native_score/glycine.pdb");

/// PDB coordinates and the PDBQT export use three decimals.
const EXPORT_ROUNDING_ANGSTROM: f64 = 0.5e-3 + 1e-12;

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

#[test]
fn typed_lane_matches_legacy_export_within_stated_rounding_and_keeps_fp64() {
    let twenty = twenty_residue_pdb();
    let cases: [(&str, &[u8], HydrogenPolicy); 4] = [
        (
            "twenty/united",
            twenty.as_bytes(),
            HydrogenPolicy::UnitedNonpolarPolarRetained,
        ),
        (
            "twenty/explicit",
            twenty.as_bytes(),
            HydrogenPolicy::ExplicitAll,
        ),
        (
            "gly/united",
            GLYCINE,
            HydrogenPolicy::UnitedNonpolarPolarRetained,
        ),
        ("gly/explicit", GLYCINE, HydrogenPolicy::ExplicitAll),
    ];
    for (label, bytes, hydrogen_policy) in cases {
        let options = NativeReceptorOptions {
            hydrogen_policy,
            ..Default::default()
        };
        let legacy = prepare_pdb_receptor(bytes, &options).unwrap();
        let typed = prepare_pdb_receptor_typed(bytes, &options).unwrap();
        let (a, b) = (&legacy.prepared, &typed.prepared);

        assert_eq!(a.atoms.len(), b.atoms.len(), "{label}");
        assert_eq!(a.bonds, b.bonds, "{label}: normalized bond list");
        assert_eq!(a.bonded_exclusions, b.bonded_exclusions, "{label}");
        assert_eq!(a.serial_to_index.len(), b.serial_to_index.len(), "{label}");
        assert_eq!(
            a.vina_effective_torsions, b.vina_effective_torsions,
            "{label}"
        );
        assert_eq!(a.active_torsion_count, 0);
        assert!(b.branches.is_empty() && b.root_atom_indices.is_empty());
        assert_eq!(a.reported_torsdof, b.reported_torsdof);
        let mut partial_sum = 0.0;
        for (i, (x, y)) in a.atoms.iter().zip(&b.atoms).enumerate() {
            let at = format!("{label} atom {}", i + 1);
            assert_eq!(x.element, y.element, "{at}");
            assert_eq!(x.xs_type, y.xs_type, "{at}: one typing path");
            assert_eq!(x.rigid_fragment, y.rigid_fragment, "{at}");
            assert_eq!(
                x.retained_parent_serial.is_some(),
                y.retained_parent_serial.is_some()
            );
            if y.element == fd_chem::Element::H {
                assert_eq!(x.retained_parent_serial, y.retained_parent_serial, "{at}");
            }
            // Legacy manifests omit a zero formal charge on heavy atoms.
            assert_eq!(
                x.formal_charge.unwrap_or(0),
                y.formal_charge.unwrap(),
                "{at}"
            );
            assert_eq!(x.raw.serial, y.raw.serial, "{at}: prepared serial");
            assert_eq!(x.raw.ad_type, y.raw.ad_type, "{at}");
            for (legacy_value, typed_value) in [
                (x.raw.position_angstrom.x, y.raw.position_angstrom.x),
                (x.raw.position_angstrom.y, y.raw.position_angstrom.y),
                (x.raw.position_angstrom.z, y.raw.position_angstrom.z),
                (x.raw.partial_charge, y.raw.partial_charge_e),
            ] {
                assert!(
                    (legacy_value - typed_value).abs() <= EXPORT_ROUNDING_ANGSTROM,
                    "{at}: {legacy_value} vs {typed_value}"
                );
                assert_eq!(
                    legacy_value,
                    round3(typed_value),
                    "{at}: legacy is the 8.3 rounding"
                );
            }
            partial_sum += y.raw.partial_charge_e;
        }
        assert!(
            (partial_sum - f64::from(typed.charges.formal_total_e)).abs() < 1e-8,
            "{label}"
        );
        assert_eq!(typed.charges, legacy.charges);
        assert_eq!(
            typed.nonpolar_h_merged_count,
            legacy.nonpolar_h_merged_count
        );
        assert_eq!(typed.residue_count, legacy.residue_count);
        assert_eq!(typed.disulfide_count, legacy.disulfide_count);

        // Raw-input identity and a policy distinct from fdmol-v1 / the prototype.
        assert_eq!(typed.source_sha256, sha256_hex(bytes), "{label}");
        assert_eq!(b.provenance.input_sha256, sha256_hex(bytes));
        assert_eq!(b.provenance.schema_version, TYPED_RECEPTOR_POLICY);
        assert_ne!(b.provenance.schema_version, a.provenance.schema_version);
        // Typed lane appends its explicit model/altloc selection identity.
        assert_eq!(
            b.provenance.preparation_options,
            format!(
                "{} model=none altloc=reject-ambiguous",
                a.provenance.preparation_options
            )
        );
        assert_eq!(b.provenance.hydrogen_policy, hydrogen_policy);
        assert!(b.remarks.is_empty());

        // Deterministic.
        assert_eq!(
            typed.prepared,
            prepare_pdb_receptor_typed(bytes, &options)
                .unwrap()
                .prepared
        );
    }

    // FP64 preservation: some generated hydrogen is not on the 8.3 grid.
    let explicit = NativeReceptorOptions {
        hydrogen_policy: HydrogenPolicy::ExplicitAll,
        ..Default::default()
    };
    let typed = prepare_pdb_receptor_typed(twenty.as_bytes(), &explicit).unwrap();
    assert!(typed.generated_hydrogen_count > 0 && typed.source_hydrogen_count == 0);
    assert!(typed.prepared.atoms.iter().any(|atom| {
        matches!(
            atom.raw.origin,
            NativeReceptorAtomOrigin::GeneratedHydrogen { .. }
        ) && round3(atom.raw.position_angstrom.x) != atom.raw.position_angstrom.x
    }));
}

#[test]
fn typed_lane_records_source_and_hydrogen_origin_and_parents() {
    let options = NativeReceptorOptions {
        hydrogen_policy: HydrogenPolicy::ExplicitAll,
        altloc: AltlocPolicy::Select('A'),
        ..Default::default()
    };
    // Altloc 'A' (column 17) on every record, source serials offset by 100.
    let source = std::str::from_utf8(GLYCINE)
        .unwrap()
        .lines()
        .map(|line| {
            if let Some(rest) = line.strip_prefix("ATOM  ") {
                let serial: u32 = rest[..5].trim().parse().unwrap();
                format!("ATOM  {:>5}{}A{}", serial + 100, &rest[5..10], &rest[11..])
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let typed = prepare_pdb_receptor_typed(source.as_bytes(), &options).unwrap();
    let atoms = &typed.prepared.atoms;
    assert_eq!(typed.source_hydrogen_count, 5);
    assert_eq!(typed.generated_hydrogen_count, 0);
    for (index, atom) in atoms.iter().enumerate() {
        assert_eq!(atom.raw.serial as usize, index + 1);
        assert_eq!(typed.prepared.serial_to_index[&atom.raw.serial], index);
        match &atom.raw.origin {
            NativeReceptorAtomOrigin::Source { info, line, .. }
            | NativeReceptorAtomOrigin::SourceHydrogen { info, line, .. } => {
                assert_eq!(info.serial, 101 + index as i64, "original PDB serial kept");
                assert_eq!(*line, index + 1);
                assert_eq!(info.altloc, Some('A'));
                assert_eq!(
                    (
                        info.chain,
                        info.residue_seq,
                        info.name.as_str() == atom.raw.atom_name
                    ),
                    ('A', 1, true)
                );
            }
            NativeReceptorAtomOrigin::GeneratedHydrogen { .. } => panic!("all H are in the source"),
        }
        if let NativeReceptorAtomOrigin::SourceHydrogen { parent_serial, .. } = atom.raw.origin {
            assert_eq!(atom.retained_parent_serial, Some(parent_serial));
            let parent = &atoms[typed.prepared.serial_to_index[&parent_serial]];
            assert_ne!(parent.element, fd_chem::Element::H);
        }
    }

    // Without the source hydrogens every retained H is generated, and each
    // records its parent heavy atom.
    let heavy_only = std::str::from_utf8(GLYCINE)
        .unwrap()
        .lines()
        .filter(|line| !line.starts_with("ATOM") || !line[12..16].trim().starts_with('H'))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let generated = prepare_pdb_receptor_typed(heavy_only.as_bytes(), &options.clone()).unwrap();
    assert_eq!(generated.source_hydrogen_count, 0);
    assert_eq!(generated.generated_hydrogen_count, 5);
    for atom in &generated.prepared.atoms {
        if let NativeReceptorAtomOrigin::GeneratedHydrogen { parent_serial } = atom.raw.origin {
            assert_eq!(atom.retained_parent_serial, Some(parent_serial));
            assert_eq!(atom.element, fd_chem::Element::H);
        }
    }

    // United-atom policy: merged C-H leave no atom, charge moves to the parent,
    // and the bookkeeping matches the legacy lane.
    let united = prepare_pdb_receptor_typed(GLYCINE, &NativeReceptorOptions::default()).unwrap();
    assert_eq!(united.nonpolar_h_merged_count, 2);
    assert_eq!(united.prepared.atoms.len(), 8);
    assert!(united.nonpolar_h_transferred_charge_e.is_finite());
}

#[test]
fn typed_lane_fails_closed_and_matches_legacy_rejections() {
    let reject = |options: &NativeReceptorOptions| {
        let err = prepare_pdb_receptor_typed(GLYCINE, options).unwrap_err();
        assert!(matches!(err, NativeReceptorError::Policy(_)), "{err}");
    };
    for profile in [
        NativeProfile::Vinardo,
        NativeProfile::Ad4,
        NativeProfile::FerrumS0,
    ] {
        reject(&NativeReceptorOptions {
            profile,
            ..Default::default()
        });
    }
    reject(&NativeReceptorOptions {
        fixed_ions: FixedIonPolicy::ZincPdbHetatm,
        ..Default::default()
    });
    reject(&NativeReceptorOptions {
        hydrogen_policy: HydrogenPolicy::Unknown,
        ..Default::default()
    });

    let text = std::str::from_utf8(GLYCINE).unwrap();
    let malformed = [
        // Missing heavy atom.
        text.replace("ATOM      3    C GLY A   1       1.150  -1.200  -0.140  1.00 20.00           C  \n", ""),
        // Unsupported residue.
        text.replace("GLY", "XYZ"),
        // Unparseable coordinate field (rejected by the shared source parser).
        text.replace("1.150  -1.200", "99999.000  -1.200"),
        // Hetero atom without an explicit policy.
        format!("{text}HETATM   11  O   HOH A   2       5.000   5.000   5.000  1.00 20.00           O  \n"),
        // No atoms.
        "END\n".to_owned(),
    ];
    let options = NativeReceptorOptions::default();
    for (i, input) in malformed.iter().enumerate() {
        let legacy = prepare_pdb_receptor(input.as_bytes(), &options).unwrap_err();
        let typed = prepare_pdb_receptor_typed(input.as_bytes(), &options).unwrap_err();
        assert_eq!(legacy, typed, "malformed case {i}");
    }
}

#[test]
fn typed_lane_keeps_full_fp64_range_beyond_the_pdbqt_column() {
    // Heavy atoms are mirrored in x so the generated N hydrogens land beyond
    // the PDBQT 8.3 column (9999.999): only the export is range-limited.
    let heavy: String = std::str::from_utf8(GLYCINE).unwrap().lines().take(5).fold(
        String::new(),
        |mut out, line| {
            let x: f64 = line[30..38].trim().parse().unwrap();
            out.push_str(&format!(
                "{}{:8.3}{}\n",
                &line[..30],
                9998.5 - x,
                &line[38..]
            ));
            out
        },
    );
    let options = NativeReceptorOptions {
        hydrogen_policy: HydrogenPolicy::ExplicitAll,
        ..Default::default()
    };
    let legacy = prepare_pdb_receptor(heavy.as_bytes(), &options).unwrap_err();
    assert!(matches!(legacy, NativeReceptorError::Export(_)), "{legacy}");
    let typed = prepare_pdb_receptor_typed(heavy.as_bytes(), &options).unwrap();
    assert!(typed
        .prepared
        .atoms
        .iter()
        .any(|atom| atom.raw.position_angstrom.x > 9999.999));
}

#[test]
fn typed_lane_leaves_legacy_export_bytes_unchanged() {
    // Recorded at d3a0c3a before the typed lane existed.
    let gly = |hydrogen_policy| {
        let r = prepare_pdb_receptor(
            GLYCINE,
            &NativeReceptorOptions {
                hydrogen_policy,
                ..Default::default()
            },
        )
        .unwrap();
        (r.pdbqt_sha256, r.fdmol_sha256)
    };
    assert_eq!(
        gly(HydrogenPolicy::ExplicitAll),
        (
            "a54442fc20e5a36a5b031fd1f9deffa9f1f7cfabcc94af23e49247aa210b113d".to_owned(),
            "70e8976c2bd86a427896486ba844a31c603c077159c2e674982ae3e289d8bc97".to_owned(),
        )
    );
    assert_eq!(
        gly(HydrogenPolicy::UnitedNonpolarPolarRetained),
        (
            "23489c2c8d5d6ffa8cc01be885a04c622550cd0725deca81af029f6e0bb0b857".to_owned(),
            "23f925fa251aa01c167cc7a6f4039cdb3d36cc51828a6fb661c7f1d75fd89895".to_owned(),
        )
    );
    let twenty = prepare_pdb_receptor(
        twenty_residue_pdb().as_bytes(),
        &NativeReceptorOptions::default(),
    )
    .unwrap();
    assert_eq!(
        (twenty.pdbqt_sha256.as_str(), twenty.fdmol_sha256.as_str()),
        (
            "8e319a7b2c0c626f8d072943a8ba72bbb8f244845592ba42a6af7a092dffdc27",
            "b6d31c5890fb8f07b886fc96b10d305c3ed59ca0c95ec6f42ab070ded1989cd8",
        )
    );
}

fn atom_lines() -> Vec<String> {
    std::str::from_utf8(GLYCINE)
        .unwrap()
        .lines()
        .filter(|l| l.starts_with("ATOM"))
        .map(str::to_owned)
        .collect()
}

#[test]
fn typed_lane_preserves_source_ordinal_and_declared_charge() {
    let options = NativeReceptorOptions {
        hydrogen_policy: HydrogenPolicy::ExplicitAll,
        ..Default::default()
    };
    let typed = prepare_pdb_receptor_typed(GLYCINE, &options).unwrap();
    let mut saw = (false, false);
    for atom in &typed.prepared.atoms {
        let (info, ordinal, declared) = match &atom.raw.origin {
            NativeReceptorAtomOrigin::Source {
                info,
                ordinal,
                declared_formal_charge,
                ..
            }
            | NativeReceptorAtomOrigin::SourceHydrogen {
                info,
                ordinal,
                declared_formal_charge,
                ..
            } => (info, *ordinal, declared_formal_charge),
            NativeReceptorAtomOrigin::GeneratedHydrogen { .. } => continue,
        };
        assert_eq!(ordinal as i64, info.serial, "ordinal is file position");
        match info.name.as_str() {
            // Declared "1+" in the source stays known and distinct from blank.
            "N" => {
                assert_eq!(*declared, Declared::Known(1));
                saw.0 = true;
            }
            "CA" => {
                assert_eq!(*declared, Declared::Unknown, "blank is not zero");
                saw.1 = true;
            }
            _ => {}
        }
    }
    assert!(saw.0 && saw.1);
}

#[test]
fn typed_lane_distinguishes_model_and_altloc_selection_of_one_source() {
    let atoms = atom_lines();
    let shift = |line: &str| line.replacen("  -1.220", "  -2.220", 1);
    // Two models; model 2 has every atom duplicated as altloc A and B.
    let mut text = String::from("MODEL        1\n");
    atoms.iter().for_each(|l| writeln!(text, "{l}").unwrap());
    text.push_str("ENDMDL\nMODEL        2\n");
    for (i, l) in atoms.iter().enumerate() {
        let a = format!("{}A{}", &l[..16], &l[17..]);
        let b = shift(&format!("{}B{}", &l[..16], &l[17..]));
        let b = format!("ATOM  {:>5}{}", 100 + i, &b[11..]);
        writeln!(text, "{a}\n{b}").unwrap();
    }
    text.push_str("ENDMDL\n");
    let make = |model, altloc| {
        prepare_pdb_receptor_typed(
            text.as_bytes(),
            &NativeReceptorOptions {
                model: PdbModelSelection::Model(model),
                altloc,
                hydrogen_policy: HydrogenPolicy::ExplicitAll,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let m1 = make(1, AltlocPolicy::RejectAmbiguous);
    let m2a = make(2, AltlocPolicy::Select('A'));
    let m2b = make(2, AltlocPolicy::Select('B'));
    let opts = |t: &fd_chem::native_receptor::NativeTypedReceptor| {
        t.prepared.provenance.preparation_options.clone()
    };
    assert_eq!(m1.source_sha256, m2a.source_sha256);
    assert_eq!(m2a.source_sha256, m2b.source_sha256);
    assert_ne!(opts(&m1), opts(&m2a));
    assert_ne!(opts(&m2a), opts(&m2b));
    assert!(opts(&m2b).contains("model=2 altloc=select:B"));
    assert_eq!(
        m2a.prepared.provenance.molecule_id, m2b.prepared.provenance.molecule_id,
        "molecule_id stays source-derived; selection lives in options"
    );
    assert_eq!(m2a.prepared.atoms.len(), m2b.prepared.atoms.len());
}

// ---- opt-in omission of complete unlinked far EDO/GOL (#232 follow-up) -------

const SOLVENT_GRID_SPACING: f64 = 0.375;

fn solvent_box() -> fd_scoring::SearchBox {
    fd_scoring::SearchBox {
        center: fd_core::Vec3::new(0.0, 0.0, 0.0),
        size: fd_core::Vec3::new(10.0, 10.0, 10.0),
        penalty_stiffness: 1000.0,
    }
}

struct SolventAtom {
    name: &'static str,
    altloc: char,
    occ: f64,
    element: &'static str,
    charge: &'static str,
    x: f64,
}

fn solvent_atoms(code: &str, dx: f64) -> Vec<SolventAtom> {
    let names: &[&'static str] = if code == "EDO" {
        &["C1", "O1", "C2", "O2"]
    } else {
        &["C1", "O1", "C2", "O2", "C3", "O3"]
    };
    names
        .iter()
        .enumerate()
        .map(|(i, name)| SolventAtom {
            name,
            altloc: ' ',
            occ: 1.0,
            element: &name[..1],
            charge: "",
            x: dx + 1.4 * i as f64,
        })
        .collect()
}

fn solvent_text(code: &str, serial: u32, seq: i32, atoms: &[SolventAtom]) -> String {
    atoms
        .iter()
        .enumerate()
        .map(|(i, a)| {
            hetatm(
                serial + i as u32,
                a.name,
                a.altloc,
                code,
                'A',
                seq,
                [a.x, 0.0, 0.0],
                a.occ,
                a.element,
                a.charge,
            )
        })
        .collect()
}

/// Complete group `dx` A along x from the origin; serials start at 20.
fn solvent_group(code: &str, serial: u32, seq: i32, dx: f64) -> String {
    solvent_text(code, serial, seq, &solvent_atoms(code, dx))
}

fn omit(
    body: &str,
    options: &NativeReceptorOptions,
) -> Result<fd_chem::native_receptor::PreparedReceptor, NativeReceptorError> {
    prepare_pdb_receptor_omitting_solvent(
        with_ions(body).as_bytes(),
        options,
        &solvent_box(),
        SOLVENT_GRID_SPACING,
    )
}

fn expect_policy(body: &str, needle: &str) {
    match omit(body, &NativeReceptorOptions::default()) {
        Err(NativeReceptorError::Policy(m)) => {
            assert!(m.contains(needle), "{m:?} lacks {needle:?}")
        }
        other => panic!("expected Policy error containing {needle:?}, got {other:?}"),
    }
}

fn edited(code: &str, f: impl FnOnce(&mut Vec<SolventAtom>)) -> String {
    let mut atoms = solvent_atoms(code, 30.0);
    f(&mut atoms);
    solvent_text(code, 20, 201, &atoms)
}

#[test]
fn far_complete_edo_gol_are_omitted_with_records_and_strict_default_unchanged() {
    let body = [
        solvent_group("EDO", 20, 201, 30.0),
        solvent_group("GOL", 30, 202, -40.0),
    ]
    .concat();
    let pdb = with_ions(&body);
    assert!(matches!(
        prepare_pdb_receptor(pdb.as_bytes(), &NativeReceptorOptions::default()),
        Err(NativeReceptorError::Policy(_))
    ));
    let plain =
        prepare_pdb_receptor(with_ions("").as_bytes(), &NativeReceptorOptions::default()).unwrap();
    let omitted = omit(&body, &NativeReceptorOptions::default()).unwrap();
    // Only the source-derived molecule id in the REMARK line differs.
    assert_eq!(
        omitted.pdbqt.lines().skip(1).collect::<Vec<_>>(),
        plain.pdbqt.lines().skip(1).collect::<Vec<_>>()
    );
    assert_eq!(omitted.prepared.atoms.len(), plain.prepared.atoms.len());
    assert!(plain.omitted_solvent_groups.is_empty());
    assert_eq!(omitted.source_sha256, sha256_hex(pdb.as_bytes()));
    assert_ne!(omitted.source_sha256, plain.source_sha256);
    let g = &omitted.omitted_solvent_groups;
    assert_eq!(g.len(), 2);
    assert_eq!((g[0].residue_name.as_str(), g[0].residue_seq), ("EDO", 201));
    assert_eq!(g[0].atom_names, ["C1", "O1", "C2", "O2"]);
    assert_eq!(g[0].source_serials, [20, 21, 22, 23]);
    // 12 ATOM lines + TER precede the first solvent line.
    assert_eq!(g[0].source_lines, [14, 15, 16, 17]);
    assert!((g[0].min_distance_to_box_angstrom - 25.0).abs() < 1e-9);
    assert_eq!(
        (g[1].residue_name.as_str(), g[1].atom_names.len()),
        ("GOL", 6)
    );
    assert!(omitted
        .prepared
        .provenance
        .preparation_options
        .contains("omit-solvent-outside-box=EDO,GOL"));
    assert!(!plain
        .prepared
        .provenance
        .preparation_options
        .contains("omit-solvent"));
}

#[test]
fn solvent_omission_composes_with_fixed_ions_and_still_rejects_other_hetero() {
    let ion = good_divalent(13, "ZN", 101, [3.0, 6.0, 2.0]);
    let solvent = solvent_group("EDO", 20, 201, 30.0);
    let options = ion_options(FixedIonPolicy::ZincPdbHetatm);
    let rec = omit(&format!("{ion}{solvent}"), &options).unwrap();
    assert_eq!(rec.fixed_ions.len(), 1);
    assert_eq!(rec.omitted_solvent_groups.len(), 1);
    let ion_only = prepare_pdb_receptor(with_ions(&ion).as_bytes(), &options).unwrap();
    // Only the source-derived molecule id in the REMARK line differs.
    assert_eq!(
        rec.pdbqt.lines().skip(1).collect::<Vec<_>>(),
        ion_only.pdbqt.lines().skip(1).collect::<Vec<_>>()
    );
    // Water, un-opted ions and other ligands stay rejected.
    let hoh = hetatm(
        40,
        "O",
        ' ',
        "HOH",
        'A',
        300,
        [50.0, 0.0, 0.0],
        1.0,
        "O",
        "",
    );
    expect_policy(&format!("{solvent}{hoh}"), "unsupported HETATM");
    expect_policy(&format!("{solvent}{ion}"), "unsupported HETATM");
}

#[test]
fn solvent_omission_rejects_in_pocket_partial_and_shared_key_groups() {
    // In-pocket EDO is never omitted, even beside an omittable far group.
    expect_policy(
        &format!(
            "{}{}",
            solvent_group("EDO", 20, 201, 3.0),
            solvent_group("GOL", 30, 202, 30.0)
        ),
        "in-pocket solvent",
    );
    // The guard is cutoff (8 A) + sqrt(3) x grid spacing (3-axis diagonal of
    // the lattice overshoot) beyond the box face: an atom at exactly x = 5 + 8
    // and one inside the lattice overshoot are refused, the first one strictly
    // beyond the clearance is admitted.
    expect_policy(&solvent_group("EDO", 20, 201, 13.0), "in-pocket solvent");
    expect_policy(
        &solvent_group("EDO", 20, 201, 13.5),
        "cutoff+grid clearance",
    );
    assert!(omit(
        &solvent_group("EDO", 20, 201, 13.7),
        &NativeReceptorOptions::default()
    )
    .is_ok());
    // A single atom of an otherwise far group inside the shell.
    expect_policy(&edited("GOL", |a| a[5].x = 6.0), "in-pocket solvent");
    // Partial and extended groups, duplicate/unknown names, hydrogens.
    expect_policy(
        &edited("EDO", |a| {
            a.pop();
        }),
        "expected the complete 4-atom set",
    );
    expect_policy(
        &edited("GOL", |a| {
            a.push(SolventAtom {
                name: "O4",
                ..solvent_atoms("EDO", 40.0).remove(1)
            })
        }),
        "expected the complete 6-atom set",
    );
    expect_policy(&edited("EDO", |a| a[3].name = "O1"), "duplicate atom");
    expect_policy(&edited("EDO", |a| a[2].name = "CX"), "unexpected atom name");
    expect_policy(
        &edited("EDO", |a| {
            a.push(SolventAtom {
                name: "H11",
                element: "H",
                ..solvent_atoms("EDO", 40.0).remove(0)
            })
        }),
        "expected the complete 4-atom set",
    );
    // Residue key shared with a polymer residue or another HETATM name.
    expect_policy(
        &solvent_text("EDO", 20, 1, &solvent_atoms("EDO", 30.0)),
        "residue key",
    );
    let hoh_same_key = hetatm(
        40,
        "O",
        ' ',
        "HOH",
        'A',
        201,
        [50.0, 0.0, 0.0],
        1.0,
        "O",
        "",
    );
    expect_policy(
        &format!("{}{hoh_same_key}", solvent_group("EDO", 20, 201, 30.0)),
        "residue key",
    );
    // Non-contiguous records of one residue key.
    let hoh = hetatm(
        40,
        "O",
        ' ',
        "HOH",
        'A',
        300,
        [50.0, 0.0, 0.0],
        1.0,
        "O",
        "",
    );
    let edo = solvent_group("EDO", 20, 201, 30.0);
    let mut lines: Vec<String> = edo.lines().map(|l| format!("{l}\n")).collect();
    lines.insert(2, hoh);
    expect_policy(&lines.concat(), "not contiguous");
}

#[test]
fn solvent_omission_rejects_contrary_metadata_and_topology() {
    expect_policy(&edited("EDO", |a| a[1].altloc = 'A'), "alternate locations");
    expect_policy(&edited("EDO", |a| a[1].occ = 0.5), "occupancy");
    expect_policy(
        &edited("EDO", |a| a[1].charge = "1-"),
        "nonzero formal charge",
    );
    expect_policy(
        &edited("EDO", |a| a[1].element = ""),
        "must declare element O",
    );
    expect_policy(
        &edited("EDO", |a| a[1].element = "N"),
        "must declare element O",
    );
    // An explicit zero charge is ordinary neutral metadata.
    assert!(omit(
        &edited("EDO", |a| a[1].charge = "0+"),
        &NativeReceptorOptions::default()
    )
    .is_ok());

    let edo = solvent_group("EDO", 20, 201, 30.0);
    // Standard intra-residue CONECT (all three CCD bonds, both directions) is
    // admitted; partial, non-CCD, repeated or external records are not.
    let full = "CONECT   20   21   22\nCONECT   21   20\nCONECT   22   20   23\nCONECT   23   22\n";
    assert!(omit(&format!("{edo}{full}"), &NativeReceptorOptions::default()).is_ok());
    expect_policy(&format!("{edo}CONECT   20   21\n"), "only part of the CCD");
    expect_policy(&format!("{edo}CONECT   20   23\n"), "not a EDO CCD bond");
    expect_policy(&format!("{edo}{full}CONECT   21   20\n"), "repeated");
    expect_policy(&format!("{edo}CONECT   99   21\n"), "another atom");
    expect_policy(&format!("{edo}CONECT   21   99\n"), "another atom");
    for kind in ["LINK  ", "SLTBRG"] {
        let link = link_record(kind, ("O1", "EDO", 'A', 201), ("OG", "SER", 'A', 2));
        expect_policy(&format!("{edo}{link}"), "LINK/SLTBRG");
    }
    // A link naming the key under another residue spelling is still ambiguous.
    let link = link_record("LINK  ", ("O1", "XXX", 'A', 201), ("OG", "SER", 'A', 2));
    expect_policy(&format!("{edo}{link}"), "LINK/SLTBRG");
    // An unrelated link elsewhere does not block omission.
    let other = link_record("LINK  ", ("OG", "SER", 'A', 2), ("O", "ALA", 'A', 1));
    assert!(omit(&format!("{edo}{other}"), &NativeReceptorOptions::default()).is_ok());
}

#[test]
fn solvent_omission_api_scope_is_vina_vinardo_pdb_only() {
    let edo = solvent_group("EDO", 20, 201, 30.0);
    for profile in [NativeProfile::Vina, NativeProfile::Vinardo] {
        let options = NativeReceptorOptions {
            profile,
            ..Default::default()
        };
        assert_eq!(
            omit(&edo, &options).unwrap().omitted_solvent_groups.len(),
            1
        );
    }
    for profile in [NativeProfile::Ad4, NativeProfile::FerrumS0] {
        let options = NativeReceptorOptions {
            profile,
            ..Default::default()
        };
        assert!(matches!(
            omit(&edo, &options),
            Err(NativeReceptorError::Policy(_))
        ));
    }
    let drop = NativeReceptorOptions {
        hetero: HeteroPolicy::DropSelected,
        ..Default::default()
    };
    assert!(
        matches!(omit(&edo, &drop), Err(NativeReceptorError::Policy(m)) if m.contains("drop-hetero"))
    );
    let bad_box = fd_scoring::SearchBox {
        size: fd_core::Vec3::new(0.0, 1.0, 1.0),
        ..solvent_box()
    };
    assert!(matches!(
        prepare_pdb_receptor_omitting_solvent(
            with_ions(&edo).as_bytes(),
            &NativeReceptorOptions::default(),
            &bad_box,
            SOLVENT_GRID_SPACING
        ),
        Err(NativeReceptorError::Policy(m)) if m.contains("search box")
    ));
}

#[test]
fn solvent_omission_rejects_unsupported_hetatm_before_altloc_selection() {
    // Without fixed ions, an altloc-filtered unsupported HETATM must still fail.
    let hoh = hetatm(
        40,
        "O",
        'B',
        "HOH",
        'A',
        300,
        [50.0, 0.0, 0.0],
        1.0,
        "O",
        "",
    );
    let options = NativeReceptorOptions {
        altloc: fd_chem::native_receptor::AltlocPolicy::Select('A'),
        ..Default::default()
    };
    let body = format!("{}{hoh}", solvent_group("EDO", 20, 201, 30.0));
    match omit(&body, &options) {
        Err(NativeReceptorError::Policy(m)) => assert!(m.contains("unsupported HETATM"), "{m}"),
        other => panic!("expected unsupported HETATM, got {other:?}"),
    }
}

#[test]
fn solvent_omission_rejects_ter_inside_group_and_dual_boxes() {
    let edo = solvent_group("EDO", 20, 201, 30.0);
    let mut lines: Vec<String> = edo.lines().map(|l| format!("{l}\n")).collect();
    lines.insert(2, "TER\n".to_owned());
    expect_policy(&lines.concat(), "TER inside the group");

    let other = fd_scoring::SearchBox {
        center: fd_core::Vec3::new(1.0, 0.0, 0.0),
        ..solvent_box()
    };
    let options = NativeReceptorOptions {
        omit_incomplete_outside_box: Some(other),
        ..Default::default()
    };
    match omit(&edo, &options) {
        Err(NativeReceptorError::Policy(m)) => assert!(m.contains("identical"), "{m}"),
        other => panic!("expected dual-box rejection, got {other:?}"),
    }
    let same = NativeReceptorOptions {
        omit_incomplete_outside_box: Some(solvent_box()),
        ..Default::default()
    };
    assert!(omit(&edo, &same).is_ok());
}

#[test]
fn solvent_omission_handles_extreme_coordinates_and_spacing() {
    // Squaring a ~1e308 axis excess overflows; the scaled distance stays
    // finite and the reported value is a real, finite number.
    let edo = solvent_group("EDO", 20, 201, 30.0);
    let far = fd_scoring::SearchBox {
        center: fd_core::Vec3::new(1.0e308, 1.0e308, 1.0e308),
        size: fd_core::Vec3::new(10.0, 10.0, 10.0),
        penalty_stiffness: 1000.0,
    };
    let r = prepare_pdb_receptor_omitting_solvent(
        with_ions(&edo).as_bytes(),
        &NativeReceptorOptions::default(),
        &far,
        SOLVENT_GRID_SPACING,
    )
    .unwrap();
    let d = r.omitted_solvent_groups[0].min_distance_to_box_angstrom;
    assert!(d.is_finite() && d > 1.0e308, "{d}");
    // A box that is huge but finite and contains the group rejects it.
    let wide = fd_scoring::SearchBox {
        size: fd_core::Vec3::new(1.0e308, 1.0e308, 1.0e308),
        ..solvent_box()
    };
    assert!(matches!(
        prepare_pdb_receptor_omitting_solvent(
            with_ions(&edo).as_bytes(),
            &NativeReceptorOptions::default(),
            &wide,
            SOLVENT_GRID_SPACING
        ),
        Err(NativeReceptorError::Policy(m)) if m.contains("in-pocket")
    ));
    for spacing in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(
            matches!(
                prepare_pdb_receptor_omitting_solvent(
                    with_ions(&edo).as_bytes(),
                    &NativeReceptorOptions::default(),
                    &solvent_box(),
                    spacing
                ),
                Err(NativeReceptorError::Policy(_))
            ),
            "spacing {spacing}"
        );
    }
}

/// EDO whose first atom sits `corner` A beyond the box face on all three axes
/// (Euclidean distance `sqrt(3) * corner`), the remaining atoms moving outward.
fn corner_edo(corner: f64) -> String {
    let u = 1.0 / 3.0_f64.sqrt();
    ["C1", "O1", "C2", "O2"]
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let c = 5.0 + corner + 1.4 * u * i as f64;
            hetatm(
                20 + i as u32,
                name,
                ' ',
                "EDO",
                'A',
                201,
                [c, c, c],
                1.0,
                &name[..1],
                "",
            )
        })
        .collect()
}

#[test]
fn solvent_omission_clearance_covers_the_lattice_corner_diagonal() {
    // Euclidean distance 8.5 A: beyond cutoff + one spacing (8.375) but a
    // corner lattice node overshooting the box by one spacing on every axis
    // (sqrt(3) x 0.375 = 0.65 A) is only 7.85 A away, inside the 8 A cutoff.
    let corner = 8.5 / 3.0_f64.sqrt();
    assert!(8.5 > 8.0 + SOLVENT_GRID_SPACING && 8.5 - 3.0_f64.sqrt() * SOLVENT_GRID_SPACING < 8.0);
    expect_policy(&corner_edo(corner), "cutoff+grid clearance");
    let admitted = omit(
        &corner_edo(8.8 / 3.0_f64.sqrt()),
        &NativeReceptorOptions::default(),
    );
    assert!(admitted.is_ok(), "{admitted:?}");
}

#[test]
fn solvent_omission_scope_is_recorded_and_bound_to_identity() {
    let edo = solvent_group("EDO", 20, 201, 30.0);
    let r = omit(&edo, &NativeReceptorOptions::default()).unwrap();
    let scope = r.solvent_omission_scope.as_ref().unwrap();
    assert_eq!(scope.profile, "vina");
    assert_eq!(scope.cutoff_angstrom, 8.0);
    assert_eq!(scope.grid_spacing_angstrom, SOLVENT_GRID_SPACING);
    assert_eq!(
        scope.required_clearance_angstrom,
        8.0 + 3.0_f64.sqrt() * SOLVENT_GRID_SPACING
    );
    assert_eq!(scope.query_domain, "ligand-sites-inside-search-box");
    let opts = &r.prepared.provenance.preparation_options;
    assert!(opts.contains("grid-spacing:0.375") && opts.contains("query:ligand-sites-inside"));
    // A different spacing yields a different preparation identity.
    let wide = prepare_pdb_receptor_omitting_solvent(
        with_ions(&edo).as_bytes(),
        &NativeReceptorOptions::default(),
        &solvent_box(),
        1.0,
    )
    .unwrap();
    assert_ne!(r.fdmol_sha256, wide.fdmol_sha256);
    let plain =
        prepare_pdb_receptor(with_ions("").as_bytes(), &NativeReceptorOptions::default()).unwrap();
    assert!(plain.solvent_omission_scope.is_none());
}

// ---- opt-in retention of complete neutral unlinked EDO/GOL (#232 follow-up) --

type Xyz = [f64; 3];

fn shifted(base: &[(&'static str, Xyz)], off: Xyz) -> Vec<(&'static str, Xyz)> {
    base.iter()
        .map(|(n, p)| (*n, [p[0] + off[0], p[1] + off[1], p[2] + off[2]]))
        .collect()
}

const EDO_XYZ: [(&str, Xyz); 4] = [
    ("C1", [0.0, 0.0, 0.0]),
    ("O1", [-0.7, 1.2, 0.3]),
    ("C2", [1.52, 0.0, 0.0]),
    ("O2", [2.22, 1.2, -0.3]),
];
const GOL_XYZ: [(&str, Xyz); 6] = [
    ("C1", [0.0, 0.0, 0.0]),
    ("O1", [-0.7, 1.2, 0.3]),
    ("C2", [1.52, 0.0, 0.0]),
    ("O2", [2.0, -1.0, 0.8]),
    ("C3", [2.28, 1.3, 0.0]),
    ("O3", [3.4, 1.9, -0.6]),
];

fn retained_text(code: &str, serial: u32, seq: i32, atoms: &[(&str, Xyz)]) -> String {
    atoms
        .iter()
        .enumerate()
        .map(|(i, (n, p))| {
            hetatm(
                serial + i as u32,
                n,
                ' ',
                code,
                'A',
                seq,
                *p,
                1.0,
                &n[..1],
                "",
            )
        })
        .collect()
}

/// In-pocket EDO (201) and GOL (202), 3-5 A from the mini protein.
fn pocket_solvent() -> String {
    [
        retained_text("EDO", 20, 201, &shifted(&EDO_XYZ, [8.0, 0.5, 1.0])),
        retained_text("GOL", 30, 202, &shifted(&GOL_XYZ, [2.0, -4.5, 0.5])),
    ]
    .concat()
}

fn retain(body: &str) -> Result<fd_chem::native_receptor::PreparedReceptor, NativeReceptorError> {
    retain_with(body, &NativeReceptorOptions::default())
}

fn retain_with(
    body: &str,
    options: &NativeReceptorOptions,
) -> Result<fd_chem::native_receptor::PreparedReceptor, NativeReceptorError> {
    prepare_pdb_receptor_retaining_solvent(with_ions(body).as_bytes(), options)
}

fn retain_policy(body: &str, needle: &str) {
    match retain(body) {
        Err(NativeReceptorError::Policy(m)) => {
            assert!(m.contains(needle), "{m:?} lacks {needle:?}")
        }
        other => panic!("expected Policy error containing {needle:?}, got {other:?}"),
    }
}

#[test]
fn retained_edo_gol_keep_source_coordinates_graph_and_identity() {
    let body = pocket_solvent();
    let pdb = with_ions(&body);
    // The strict default and the ordinary API are unchanged.
    assert!(matches!(
        prepare_pdb_receptor(pdb.as_bytes(), &NativeReceptorOptions::default()),
        Err(NativeReceptorError::Policy(_))
    ));
    let plain =
        prepare_pdb_receptor(with_ions("").as_bytes(), &NativeReceptorOptions::default()).unwrap();
    let same = retain("").unwrap();
    assert_eq!((&same.pdbqt, &same.fdmol), (&plain.pdbqt, &plain.fdmol));
    assert!(same.retained_solvent_groups.is_empty());

    let r = retain(&body).unwrap();
    assert_eq!(r.source_sha256, sha256_hex(pdb.as_bytes()));
    let n_plain = plain.prepared.atoms.len();
    // Polymer prefix is byte-identical; EDO then GOL follow.
    let lines: Vec<&str> = r.pdbqt.lines().collect();
    let plain_lines: Vec<&str> = plain.pdbqt.lines().collect();
    assert_eq!(&lines[2..2 + n_plain], &plain_lines[2..2 + n_plain]);
    let solvent: Vec<&str> = lines[2 + n_plain..].to_vec();
    // United-atom policy: CH2/CH merge into C, hydroxyl H retained as HD.
    // EDO: C O C O HO1 HO2 (6); GOL: C O C O C O + 3 HO (9).
    assert_eq!(solvent.len(), 15);
    assert!(solvent.iter().all(|l| l.starts_with("HETATM")));
    let types: Vec<&str> = solvent.iter().map(|l| l[77..].trim()).collect();
    assert_eq!(
        types,
        ["C", "OA", "C", "OA", "HD", "HD", "C", "OA", "C", "OA", "C", "OA", "HD", "HD", "HD"]
    );
    // Heavy-atom coordinates are the original ones, to PDBQT precision.
    assert_eq!(&solvent[0][30..54], "   8.000   0.500   1.000");
    assert_eq!(&solvent[1][30..54], "   7.300   1.700   1.300");
    assert_eq!(&solvent[8][30..54], "   3.520  -4.500   0.500");
    assert!(solvent[0].contains(" EDO A 201") && solvent[6].contains(" GOL A 202"));
    // Neutral, charge-conserving, explicit CCD graph with parent hydrogens.
    assert_eq!(r.charges.formal_total_e, 0);
    assert!(r.charges.partial_total_e.abs() < 1e-8);
    let groups = &r.retained_solvent_groups;
    assert_eq!(groups.len(), 2);
    assert_eq!(
        (groups[0].residue_name.as_str(), groups[0].residue_seq),
        ("EDO", 201)
    );
    assert_eq!(groups[0].atom_names, ["C1", "O1", "C2", "O2"]);
    assert_eq!(groups[0].source_serials, [20, 21, 22, 23]);
    assert_eq!(groups[0].source_lines, [14, 15, 16, 17]);
    let first = n_plain + 1;
    assert_eq!(
        groups[0].output_serials,
        (first..first + 6).collect::<Vec<_>>()
    );
    assert_eq!(groups[1].atom_names.len(), 6);
    assert_eq!(groups[1].output_serials.len(), 9);
    let bonds: Vec<&str> = r.fdmol.lines().filter(|l| l.starts_with("bond ")).collect();
    let plain_bonds = plain
        .fdmol
        .lines()
        .filter(|l| l.starts_with("bond "))
        .count();
    // EDO 3 CCD + 2 O-H; GOL 5 CCD + 3 O-H.
    assert_eq!(bonds.len(), plain_bonds + 5 + 8);
    let e = first;
    for want in [
        format!("bond {} {} single", e, e + 1),
        format!("bond {} {} single", e, e + 2),
        format!("bond {} {} single", e + 2, e + 3),
        format!("bond {} {} single", e + 1, e + 4),
        format!("bond {} {} single", e + 3, e + 5),
    ] {
        assert!(bonds.iter().any(|b| b.starts_with(&want)), "{want}");
    }
    let opts = &r.prepared.provenance.preparation_options;
    assert!(opts.contains("retain-solvent=edo-gol-ccd-v1"));
    assert!(!plain
        .prepared
        .provenance
        .preparation_options
        .contains("retain-solvent"));
    assert_eq!(r.prepared.atoms.len(), n_plain + 15);
    // Prepared molecule round-trips from the exported text.
    let reloaded = fd_chem::prepare_molecule(&r.fdmol, &r.pdbqt).unwrap();
    assert_eq!(reloaded.atoms.len(), r.prepared.atoms.len());
}

#[test]
fn retained_solvent_explicit_hydrogen_policy_and_profiles() {
    let body = retained_text("EDO", 20, 201, &shifted(&EDO_XYZ, [8.0, 0.5, 1.0]));
    let explicit = retain_with(
        &body,
        &NativeReceptorOptions {
            hydrogen_policy: HydrogenPolicy::ExplicitAll,
            ..Default::default()
        },
    )
    .unwrap();
    let united = retain(&body).unwrap();
    // ExplicitAll keeps the six C-H hydrogens a united-atom export merges.
    assert_eq!(
        explicit.retained_solvent_groups[0].output_serials.len(),
        4 + 6
    );
    assert!(
        explicit
            .pdbqt
            .lines()
            .filter(|l| l.contains(" EDO A 201"))
            .count()
            == 10
    );
    assert_eq!(united.retained_solvent_groups[0].output_serials.len(), 6);
    let vinardo = retain_with(
        &body,
        &NativeReceptorOptions {
            profile: NativeProfile::Vinardo,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(vinardo.retained_solvent_groups.len(), 1);
    for profile in [NativeProfile::Ad4, NativeProfile::FerrumS0] {
        let r = retain_with(
            &body,
            &NativeReceptorOptions {
                profile,
                ..Default::default()
            },
        );
        assert!(
            matches!(r, Err(NativeReceptorError::Policy(_))),
            "{profile:?}"
        );
    }
    let drop = retain_with(
        &body,
        &NativeReceptorOptions {
            hetero: HeteroPolicy::DropSelected,
            ..Default::default()
        },
    );
    assert!(matches!(drop, Err(NativeReceptorError::Policy(m)) if m.contains("drop-hetero")));
}

#[test]
fn retained_solvent_rejects_malformed_incomplete_and_conflated_groups() {
    let edo = shifted(&EDO_XYZ, [8.0, 0.5, 1.0]);
    let text = |atoms: &[(&str, Xyz)]| retained_text("EDO", 20, 201, atoms);
    // Partial, extra, duplicate, unknown atoms.
    retain_policy(&text(&edo[..3]), "expected the complete 4-atom");
    retain_policy(
        &text(&[edo.clone(), vec![("C3", [0.0, 0.0, 9.0])]].concat()),
        "expected the complete 4-atom",
    );
    let mut dup = edo.clone();
    dup[3].0 = "O1";
    retain_policy(&text(&dup), "duplicate atom");
    let mut unk = edo.clone();
    unk[3].0 = "OX";
    retain_policy(&text(&unk), "unexpected atom name");
    // GOL residue holding the EDO atom set (conflated class) and vice versa.
    retain_policy(
        &retained_text("GOL", 20, 201, &edo),
        "expected the complete 6-atom",
    );
    // Implausible bond lengths (collapsed or stretched).
    let mut stretched = edo.clone();
    stretched[3].1[0] += 3.0;
    retain_policy(&text(&stretched), "plausible");
    // Non-C/O element, charge, altloc, partial occupancy.
    let line = |i: usize, f: &dyn Fn(&mut String)| {
        let mut t = text(&edo).lines().map(str::to_owned).collect::<Vec<_>>();
        f(&mut t[i]);
        t.join("\n") + "\n"
    };
    retain_policy(
        &line(0, &|l| l.replace_range(76..78, " N")),
        "must declare element C",
    );
    retain_policy(
        &line(1, &|l| l.replace_range(78..80, "1-")),
        "nonzero formal charge",
    );
    retain_policy(
        &line(2, &|l| l.replace_range(16..17, "A")),
        "alternate locations",
    );
    retain_policy(
        &line(3, &|l| l.replace_range(54..60, "  0.50")),
        "occupancy",
    );
    // Shared residue key with another residue or a protein atom.
    let hoh = hetatm(
        40,
        "O",
        ' ',
        "HOH",
        'A',
        201,
        [20.0, 0.0, 0.0],
        1.0,
        "O",
        "",
    );
    retain_policy(&format!("{}{hoh}", text(&edo)), "complete 4-atom");
    retain_policy(&format!("{hoh}{}", text(&edo)), "unsupported HETATM");
    // A partial source hydrogen set is not admitted (complete sets are: see
    // the observed-hydrogen tests below).
    let h = hetatm(
        24,
        "H11",
        ' ',
        "EDO",
        'A',
        201,
        [9.0, 0.0, 1.0],
        1.0,
        "H",
        "",
    );
    retain_policy(&format!("{}{h}", text(&edo)), "no partial hydrogen set");
    // Other hetero classes are never silently accepted beside retained EDO.
    let hem = hetatm(
        50,
        "FE",
        ' ',
        "HEM",
        'A',
        300,
        [20.0, 0.0, 0.0],
        1.0,
        "FE",
        "2+",
    );
    retain_policy(&format!("{}{hem}", text(&edo)), "unsupported HETATM");
    retain_policy(&format!("{hem}{}", text(&edo)), "unsupported HETATM");
    let zn = good_divalent(51, "ZN", 301, [20.0, 0.0, 0.0]);
    retain_policy(&format!("{}{zn}", text(&edo)), "unsupported HETATM");
    // TER inside the group.
    let mut split = text(&edo).lines().map(str::to_owned).collect::<Vec<_>>();
    split.insert(2, "TER".to_owned());
    retain_policy(&(split.join("\n") + "\n"), "TER inside");
    // Duplicate residue key as two separate groups.
    retain_policy(
        &format!(
            "{}{}",
            text(&edo),
            retained_text("EDO", 30, 201, &shifted(&EDO_XYZ, [0.0, 9.0, 0.0]))
        ),
        "complete 4-atom",
    );
}

#[test]
fn retained_solvent_rejects_external_and_malformed_links() {
    let edo = shifted(&EDO_XYZ, [8.0, 0.5, 1.0]);
    let body = retained_text("EDO", 20, 201, &edo);
    let conect = |a: u32, bs: &[u32]| {
        format!(
            "CONECT{a:>5}{}\n",
            bs.iter().fold(String::new(), |mut acc, b| {
                use std::fmt::Write as _;
                write!(acc, "{b:>5}").unwrap();
                acc
            })
        )
    };
    // External CONECT to a protein atom, unknown pair, partial and exact sets.
    retain_policy(&format!("{body}{}", conect(21, &[2])), "another atom");
    retain_policy(
        &format!("{body}{}", conect(20, &[23])),
        "not a EDO CCD bond",
    );
    retain_policy(&format!("{body}{}", conect(20, &[21])), "only part of");
    let exact = format!(
        "{body}{}{}{}{}",
        conect(20, &[21, 22]),
        conect(21, &[20]),
        conect(22, &[20, 23]),
        conect(23, &[22])
    );
    assert!(retain(&exact).is_ok());
    // LINK / SLTBRG to the residue (covalent substituent or ion linkage).
    let link = link_record(
        "LINK        ",
        ("O1", "EDO", 'A', 201),
        ("OG", "SER", 'A', 2),
    );
    retain_policy(&format!("{link}{body}"), "LINK/SLTBRG");
}

#[test]
fn solvent_omission_requires_reciprocal_supplied_conect_while_retention_is_unchanged() {
    // D07: supplied CONECT must declare every CCD bond in both directions to
    // allow omission; absent CONECT stays accepted and retention keeps its rule.
    let one_way = [
        // Ascending only.
        "CONECT   20   21   22\nCONECT   22   23\n",
        // Descending only.
        "CONECT   21   20\nCONECT   22   20\nCONECT   23   22\n",
        // Mixed directions, each bond once.
        "CONECT   20   21\nCONECT   22   20   23\n",
        // Two bonds reciprocal, C2-O2 declared only from C2.
        "CONECT   20   21   22\nCONECT   21   20\nCONECT   22   20   23\n",
        // Two bonds reciprocal, C2-O2 declared only from O2.
        "CONECT   20   21   22\nCONECT   21   20\nCONECT   22   20\nCONECT   23   22\n",
    ];
    let reciprocal =
        "CONECT   20   21   22\nCONECT   21   20\nCONECT   22   20   23\nCONECT   23   22\n";

    let edo = solvent_group("EDO", 20, 201, 30.0);
    for conect in one_way {
        expect_policy(&format!("{edo}{conect}"), "both directions");
    }
    let omitted = omit(
        &format!("{edo}{reciprocal}"),
        &NativeReceptorOptions::default(),
    )
    .unwrap();
    assert_eq!(omitted.omitted_solvent_groups.len(), 1);
    let omitted = omit(&edo, &NativeReceptorOptions::default()).unwrap();
    assert_eq!(omitted.omitted_solvent_groups.len(), 1);
    // A one-way GOL set rejects too.
    let gol = solvent_group("GOL", 20, 201, 30.0);
    expect_policy(
        &format!("{gol}CONECT   20   21   22\nCONECT   22   23   24\nCONECT   24   25\n"),
        "both directions",
    );

    let body = retained_text("EDO", 20, 201, &shifted(&EDO_XYZ, [8.0, 0.5, 1.0]));
    for conect in one_way.iter().chain([&reciprocal]) {
        let r = retain(&format!("{body}{conect}")).unwrap();
        assert_eq!(r.retained_solvent_groups.len(), 1);
    }
    assert_eq!(retain(&body).unwrap().retained_solvent_groups.len(), 1);
}

#[test]
fn retained_solvent_composes_with_fixed_ions_and_rejects_coincident_atoms() {
    let edo = retained_text("EDO", 20, 201, &shifted(&EDO_XYZ, [8.0, 0.5, 1.0]));
    let zn = good_divalent(40, "ZN", 301, [14.0, 0.0, 0.0]);
    let r = retain_with(
        &format!("{edo}{zn}"),
        &NativeReceptorOptions {
            fixed_ions: FixedIonPolicy::ZincPdbHetatm,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r.fixed_ions.len(), 1);
    assert_eq!(r.retained_solvent_groups.len(), 1);
    assert_eq!(r.charges.formal_total_e, 2);
    // A retained atom on the exact 8.3 coordinate of a polymer atom is refused.
    let clash = retained_text("EDO", 20, 201, &shifted(&EDO_XYZ, [4.330, 1.400, 0.000]));
    assert!(matches!(
        retain(&clash),
        Err(NativeReceptorError::Geometry(m)) if m.contains("shares exact")
    ));
}

/// Hand-written explicit fixture of the retained EDO (united-atom H policy,
/// PDBQT 3-decimal coordinates, Gasteiger charges as pinned by the polymer
/// SER CB/OG/HG analogue): appended to the polymer-only export it must score
/// bit-identically to the retained-solvent receptor.
const EXPLICIT_EDO_PDBQT: &str = "\
HETATM   18  C1  EDO A 201       8.000   0.500   1.000  1.00  0.00    +0.184 C
HETATM   19  O1  EDO A 201       7.300   1.700   1.300  1.00  0.00    -0.394 OA
HETATM   20  C2  EDO A 201       9.520   0.500   1.000  1.00  0.00    +0.184 C
HETATM   21  O2  EDO A 201      10.220   1.700   0.700  1.00  0.00    -0.394 OA
HETATM   22  HO1 EDO A 201       6.355   1.538   1.259  1.00  0.00    +0.210 HD
HETATM   23  HO2 EDO A 201      11.165   1.538   0.741  1.00  0.00    +0.210 HD
";
const EXPLICIT_EDO_FDMOL: &str = "\
atom 22 retained_parent=19 formal_charge=0
atom 23 retained_parent=21 formal_charge=0
bond 18 19 single aromatic=false rotatable=false
bond 18 20 single aromatic=false rotatable=false
bond 20 21 single aromatic=false rotatable=false
bond 19 22 single aromatic=false rotatable=false
bond 21 23 single aromatic=false rotatable=false
";

fn explicit_edo_receptor(
    plain: &fd_chem::native_receptor::PreparedReceptor,
) -> fd_chem::PreparedMolecule {
    let pdbqt = format!("{}{EXPLICIT_EDO_PDBQT}", plain.pdbqt);
    let mut fdmol: Vec<String> = plain
        .fdmol
        .lines()
        .map(|l| {
            if l.starts_with("input_sha256 ") {
                format!("input_sha256 {}", sha256_hex(pdbqt.as_bytes()))
            } else {
                l.to_owned()
            }
        })
        .collect();
    let first_bond = fdmol.iter().position(|l| l.starts_with("bond ")).unwrap();
    let (atoms, bonds) = EXPLICIT_EDO_FDMOL
        .lines()
        .partition::<Vec<_>, _>(|l| l.starts_with("atom"));
    fdmol.splice(
        first_bond..first_bond,
        atoms.iter().map(|l| (*l).to_owned()),
    );
    fdmol.extend(bonds.iter().map(|l| (*l).to_owned()));
    fd_chem::prepare_molecule(&(fdmol.join("\n") + "\n"), &pdbqt).unwrap()
}

fn probe_ligand() -> fd_chem::PreparedMolecule {
    let pdbqt = "\
ROOT
ATOM      1  C   UNL     1       9.500  -2.500   1.000  1.00  0.00    +0.000 C
ENDROOT
TORSDOF 0
";
    let fdmol = format!(
        "schema_version fdmol-v1\nmolecule_id probe\nrole ligand\npdbqt ligand.pdbqt\ninput_sha256 {}\ncoordinate_unit angstrom\ncharge_unit elementary_charge\npreparation_tool test\npreparation_version 1\npreparation_options probe\ntyping_policy vina-xs-bb64e5e-v1\nhydrogen_policy united-nonpolar-polar-retained\nbond_source authoritative-graph\n",
        sha256_hex(pdbqt.as_bytes())
    );
    fd_chem::prepare_molecule(&fdmol, pdbqt).unwrap()
}

#[test]
fn retained_edo_scores_identically_to_explicit_fixture_for_vina_and_vinardo() {
    use fd_scoring::{ScoringProfileId, SearchBox, VinaPairScorer};
    let body = retained_text("EDO", 20, 201, &shifted(&EDO_XYZ, [8.0, 0.5, 1.0]));
    let ligand = probe_ligand();
    let search_box = SearchBox::new(
        fd_core::Vec3::new(9.0, 0.0, 1.0),
        fd_core::Vec3::new(14.0, 14.0, 14.0),
    )
    .unwrap();
    for (native, profile) in [
        (NativeProfile::Vina, ScoringProfileId::Vina),
        (NativeProfile::Vinardo, ScoringProfileId::Vinardo),
    ] {
        let options = NativeReceptorOptions {
            profile: native,
            ..Default::default()
        };
        let plain = prepare_pdb_receptor(with_ions("").as_bytes(), &options).unwrap();
        let retained = retain_with(&body, &options).unwrap();
        let energy = |receptor: &fd_chem::PreparedMolecule| {
            let system = fd_chem::build_molecular_system_with_profile(
                receptor,
                &ligand,
                search_box,
                VinaPairScorer::for_profile(profile),
                profile,
            )
            .unwrap();
            let pose = fd_core::Pose::identity(ligand.active_torsion_count);
            system
                .evaluate_direct(&pose)
                .unwrap()
                .breakdown
                .intermolecular
        };
        let explicit = energy(&explicit_edo_receptor(&plain));
        let from_retained = energy(&retained.prepared);
        assert!(explicit.is_finite() && from_retained.is_finite());
        assert_eq!(explicit.to_bits(), from_retained.to_bits(), "{profile:?}");
        // The EDO is a real, in-pocket contributor: ordinary scoring without it differs.
        let without = energy(&plain.prepared);
        assert!(
            (from_retained - without).abs() > 1e-3,
            "{profile:?}: {from_retained} vs {without}"
        );
        // Ordinary receptors score unchanged through the retaining API.
        let same = retain_with("", &options).unwrap();
        assert_eq!(energy(&same.prepared).to_bits(), without.to_bits());
    }
}

// ---- complete observed EDO/GOL hydrogens (#244 follow-up) -------------------

type Named = Vec<(String, Xyz)>;

const EXPLICIT_ALL: NativeReceptorOptions = NativeReceptorOptions {
    model: PdbModelSelection::NoModelRecords,
    chains: None,
    altloc: AltlocPolicy::RejectAmbiguous,
    hetero: HeteroPolicy::Reject,
    his_default: HistidineState::Hie,
    disulfides: DisulfidePolicy::Declared,
    termini: TerminiPolicy::Charged,
    profile: NativeProfile::Vina,
    hydrogen_policy: HydrogenPolicy::ExplicitAll,
    molecule_id: None,
    omit_incomplete_outside_box: None,
    fixed_ions: FixedIonPolicy::None,
};

fn round3_xyz(p: Xyz) -> Xyz {
    p.map(|v| (v * 1000.0).round() / 1000.0)
}

/// Heavy atoms followed by the CCD hydrogens (spec order) of one solvent group
/// at the coordinates the generated-hydrogen path produces (3 decimals).
fn observed_group(code: &str, seq: i32, base: &[(&'static str, Xyz)]) -> Named {
    let explicit =
        retain_with(&retained_text(code, 20, seq, base), &EXPLICIT_ALL).expect("heavy-only");
    explicit
        .pdbqt
        .lines()
        .filter(|l| l.starts_with("HETATM"))
        .map(|l| {
            let c = |a: usize, b: usize| l[a..b].trim().parse::<f64>().unwrap();
            (
                l[12..16].trim().to_owned(),
                [c(30, 38), c(38, 46), c(46, 54)],
            )
        })
        .collect()
}

fn at(group: &Named, name: &str) -> Xyz {
    group.iter().find(|(n, _)| n == name).unwrap().1
}

fn set(group: &mut Named, name: &str, p: Xyz) {
    group.iter_mut().find(|(n, _)| n == name).unwrap().1 = round3_xyz(p);
}

/// Rotate hydrogen `h` about the `parent` -> `toward` bond axis (keeps its bond
/// length and angle, changes only the torsion).
fn rotate_h(group: &mut Named, h: &str, parent: &str, toward: &str, degrees: f64) {
    let (o, t, p) = (at(group, parent), at(group, toward), at(group, h));
    let sub = |a: Xyz, b: Xyz| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: Xyz, b: Xyz| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: Xyz, b: Xyz| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let k = sub(t, o);
    let n = dot(k, k).sqrt();
    let k = [k[0] / n, k[1] / n, k[2] / n];
    let v = sub(p, o);
    let (sin, cos) = degrees.to_radians().sin_cos();
    let kv = cross(k, v);
    let kd = dot(k, v);
    let rotated = [0, 1, 2].map(|i| o[i] + v[i] * cos + kv[i] * sin + k[i] * kd * (1.0 - cos));
    set(group, h, rotated);
}

/// PDB records of one group in `order` (indices into `group`), serials
/// `serial0 + file position`; returns the text and name -> serial.
fn observed_text(
    code: &str,
    serial0: u32,
    seq: i32,
    group: &Named,
    order: &[usize],
) -> (String, std::collections::BTreeMap<String, u32>) {
    let mut text = String::new();
    let mut serials = std::collections::BTreeMap::new();
    for (pos, &i) in order.iter().enumerate() {
        let (name, xyz) = &group[i];
        let serial = serial0 + pos as u32;
        serials.insert(name.clone(), serial);
        text.push_str(&hetatm(
            serial,
            name,
            ' ',
            code,
            'A',
            seq,
            *xyz,
            1.0,
            &name[..1],
            "",
        ));
    }
    (text, serials)
}

fn reversed(n: usize) -> Vec<usize> {
    (0..n).rev().collect()
}

fn observed_edo() -> Named {
    observed_group("EDO", 201, &shifted(&EDO_XYZ, [8.0, 0.5, 1.0]))
}

fn observed_gol() -> Named {
    observed_group("GOL", 202, &shifted(&GOL_XYZ, [2.0, -4.5, 0.5]))
}

fn pdbqt_atom_line(pdbqt: &str, serial: usize) -> &str {
    pdbqt
        .lines()
        .filter(|l| l.starts_with("ATOM") || l.starts_with("HETATM"))
        .nth(serial - 1)
        .unwrap()
}

fn pdbqt_xyz(line: &str) -> Xyz {
    let c = |a: usize, b: usize| line[a..b].trim().parse::<f64>().unwrap();
    [c(30, 38), c(38, 46), c(46, 54)]
}

#[test]
fn observed_edo_gol_hydrogens_are_retained_not_regenerated_with_receipts() {
    use fd_chem::native_receptor::{
        RetainedSolventSourceHydrogen, SolventSourceHydrogenDisposition,
    };
    let (mut edo, mut gol) = (observed_edo(), observed_gol());
    // Observed polar hydrogens in a different torsion than the generated ones.
    rotate_h(&mut edo, "HO1", "O1", "C1", 120.0);
    rotate_h(&mut edo, "HO2", "O2", "C2", 240.0);
    rotate_h(&mut gol, "HO2", "O2", "C2", 120.0);
    let heavy_only = retain(&pocket_solvent()).unwrap();
    // Reordered source records: reverse order for EDO, hydroxyls first for GOL.
    let (edo_text, edo_serials) = observed_text("EDO", 20, 201, &edo, &reversed(edo.len()));
    let gol_order: Vec<usize> = [10, 12, 13, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11].into();
    let (gol_text, gol_serials) = observed_text("GOL", 40, 202, &gol, &gol_order);
    let body = format!("{edo_text}{gol_text}");
    let r = retain(&body).unwrap();
    let n_plain = r.prepared.atoms.len() - 15;
    // Same atoms, order and charges as the heavy-only receptor; only the two
    // polar hydrogens moved to their observed coordinates.
    assert_eq!(r.prepared.atoms.len(), heavy_only.prepared.atoms.len());
    // Observed C-H merge into their parents exactly like generated ones.
    assert_eq!(
        r.nonpolar_h_merged_count,
        heavy_only.nonpolar_h_merged_count
    );
    assert_eq!(
        r.nonpolar_h_transferred_charge_e.to_bits(),
        heavy_only.nonpolar_h_transferred_charge_e.to_bits()
    );
    let (a, b): (Vec<&str>, Vec<&str>) = (
        r.pdbqt.lines().collect(),
        heavy_only.pdbqt.lines().collect(),
    );
    let moved = a.iter().zip(&b).skip(1).filter(|(x, y)| x != y).count();
    assert_eq!(
        moved, 3,
        "HO1/HO2 of EDO and HO2 of GOL moved (header id aside)"
    );
    let mut merged_charge = 0.0_f64;
    let explicit_run = retain_with(&body, &EXPLICIT_ALL).unwrap();
    for (g, c, serials) in [(0usize, &edo, &edo_serials), (1, &gol, &gol_serials)] {
        let group = &r.retained_solvent_groups[g];
        // Heavy fields keep CCD order and source identity of the heavy atoms.
        let heavy: Vec<&str> = c
            .iter()
            .map(|(n, _)| n.as_str())
            .filter(|n| !n.starts_with('H'))
            .collect();
        assert_eq!(group.atom_names, heavy);
        assert_eq!(
            group.source_serials,
            heavy
                .iter()
                .map(|n| i64::from(serials[*n]))
                .collect::<Vec<_>>()
        );
        let want_h = if g == 0 { 6 } else { 8 };
        assert_eq!(group.source_hydrogens.len(), want_h);
        let mut merged = 0;
        for RetainedSolventSourceHydrogen {
            atom_name,
            parent_atom_name,
            source_serial,
            source_line,
            source_ordinal,
            source_formal_charge,
            disposition,
        } in &group.source_hydrogens
        {
            assert_eq!(*source_serial, i64::from(serials[atom_name]));
            assert!(*source_line >= 1);
            // Serials were assigned by file position, so ordinal - serial is
            // constant inside a group; the charge column was blank.
            assert_eq!(
                *source_ordinal as i64 - *source_serial,
                group.source_hydrogens[0].source_ordinal as i64
                    - group.source_hydrogens[0].source_serial
            );
            assert_eq!(*source_formal_charge, None);
            let parent_idx = group
                .atom_names
                .iter()
                .position(|n| n == parent_atom_name)
                .unwrap();
            match disposition {
                SolventSourceHydrogenDisposition::Retained { output_serial } => {
                    assert!(atom_name.starts_with("HO"), "{atom_name}");
                    let line = pdbqt_atom_line(&r.pdbqt, *output_serial);
                    assert_eq!(line[12..16].trim(), atom_name);
                    assert!(line.ends_with(" HD"));
                    assert_eq!(
                        pdbqt_xyz(line),
                        round3_xyz(at(c, atom_name)),
                        "{atom_name} not source"
                    );
                }
                SolventSourceHydrogenDisposition::MergedIntoParent {
                    parent_output_serial,
                    transferred_charge_e,
                } => {
                    merged += 1;
                    merged_charge += transferred_charge_e;
                    // The merge loop's per-H charge equals the Gasteiger charge
                    // the same H carries when nothing is merged (3 d.p. text).
                    let explicit_h = explicit_run.retained_solvent_groups[g]
                        .source_hydrogens
                        .iter()
                        .find(|h| h.atom_name == *atom_name)
                        .unwrap();
                    let SolventSourceHydrogenDisposition::Retained { output_serial } =
                        explicit_h.disposition
                    else {
                        panic!("{explicit_h:?}")
                    };
                    let q: f64 = pdbqt_atom_line(&explicit_run.pdbqt, output_serial)[70..76]
                        .trim()
                        .parse()
                        .unwrap();
                    assert!(
                        (q - transferred_charge_e).abs() < 6e-4,
                        "{atom_name}: {q} vs {transferred_charge_e}"
                    );
                    assert!(!atom_name.starts_with("HO"));
                    let line = pdbqt_atom_line(&r.pdbqt, *parent_output_serial);
                    assert_eq!(line[12..16].trim(), parent_atom_name);
                    assert_eq!(*parent_output_serial, group.output_serials[parent_idx]);
                }
            }
        }
        assert_eq!(merged, want_h - if g == 0 { 2 } else { 3 });
        // Charge conservation inside the group after the merge transfer.
        let q: f64 = group
            .output_serials
            .iter()
            .map(|s| {
                pdbqt_atom_line(&r.pdbqt, *s)[70..76]
                    .trim()
                    .parse::<f64>()
                    .unwrap()
            })
            .sum();
        assert!(q.abs() < 0.005, "group charge {q}");
    }
    assert!(merged_charge != 0.0);
    assert!(r.charges.partial_total_e.abs() < 1e-8);
    // Heavy-only receptors report no receipts and keep the old identity token.
    assert!(heavy_only
        .retained_solvent_groups
        .iter()
        .all(|g| g.source_hydrogens.is_empty()));
    let opts = &r.prepared.provenance.preparation_options;
    assert!(opts.contains("retain-solvent=edo-gol-ccd-v1 solvent-hydrogens=observed-complete-v1"));
    assert!(!heavy_only
        .prepared
        .provenance
        .preparation_options
        .contains("solvent-hydrogens"));
    // Production artifact round trip keeps the observed coordinates.
    let reloaded = fd_chem::prepare_molecule(&r.fdmol, &r.pdbqt).unwrap();
    assert_eq!(reloaded.atoms.len(), r.prepared.atoms.len());
    let serial = n_plain + 5; // EDO HO1 output serial
    assert_eq!(
        pdbqt_xyz(pdbqt_atom_line(&r.pdbqt, serial)),
        round3_xyz(at(&edo, "HO1"))
    );
    // ExplicitAll keeps every observed hydrogen as an atom (nothing merged).
    let explicit = retain_with(&body, &EXPLICIT_ALL).unwrap();
    let g = &explicit.retained_solvent_groups[0];
    assert_eq!(g.output_serials.len(), 10);
    for h in &g.source_hydrogens {
        let SolventSourceHydrogenDisposition::Retained { output_serial } = h.disposition else {
            panic!("{h:?}")
        };
        assert_eq!(
            pdbqt_xyz(pdbqt_atom_line(&explicit.pdbqt, output_serial)),
            round3_xyz(at(&edo, &h.atom_name))
        );
    }
    assert_eq!(explicit.nonpolar_h_merged_count, 0);
}

#[test]
fn observed_hydrogens_at_generated_positions_reproduce_heavy_only_bytes() {
    let edo = observed_edo();
    let options = NativeReceptorOptions {
        molecule_id: Some("same-id".to_owned()),
        ..Default::default()
    };
    let heavy_only = retain_with(&pocket_solvent(), &options).unwrap();
    let (edo_text, _) = observed_text("EDO", 20, 201, &edo, &(0..edo.len()).collect::<Vec<_>>());
    let gol = observed_gol();
    let (gol_text, _) = observed_text("GOL", 30, 202, &gol, &reversed(gol.len()));
    let r = retain_with(&format!("{edo_text}{gol_text}"), &options).unwrap();
    assert_eq!(r.pdbqt, heavy_only.pdbqt);
    let strip = |t: &str| {
        t.lines()
            .map(|l| l.replace(" solvent-hydrogens=observed-complete-v1", ""))
            .collect::<Vec<_>>()
    };
    let (a, b) = (strip(&r.fdmol), strip(&heavy_only.fdmol));
    // Only the source hash line differs besides the provenance token.
    let diff: Vec<_> = a.iter().zip(&b).filter(|(x, y)| x != y).collect();
    assert!(
        diff.is_empty() || diff.iter().all(|(x, _)| x.starts_with("input_sha256")),
        "{diff:?}"
    );
}

#[test]
fn observed_edo_scores_identically_to_independent_fixture_for_vina_and_vinardo() {
    use fd_scoring::{ScoringProfileId, SearchBox, VinaPairScorer};
    let mut edo = observed_edo();
    rotate_h(&mut edo, "HO1", "O1", "C1", 120.0);
    rotate_h(&mut edo, "HO2", "O2", "C2", 240.0);
    let (text, _) = observed_text("EDO", 20, 201, &edo, &reversed(edo.len()));
    let ligand = probe_ligand();
    let search_box = SearchBox::new(
        fd_core::Vec3::new(9.0, 0.0, 1.0),
        fd_core::Vec3::new(14.0, 14.0, 14.0),
    )
    .unwrap();
    for (native, profile) in [
        (NativeProfile::Vina, ScoringProfileId::Vina),
        (NativeProfile::Vinardo, ScoringProfileId::Vinardo),
    ] {
        let options = NativeReceptorOptions {
            profile: native,
            ..Default::default()
        };
        let plain = prepare_pdb_receptor(with_ions("").as_bytes(), &options).unwrap();
        // Independent fixture: the hand-written EDO with the observed HO coordinates.
        let mut fixture = plain.clone();
        let edited: String = EXPLICIT_EDO_PDBQT
            .lines()
            .map(|l| {
                let xyz = match l[12..16].trim() {
                    "HO1" => Some(at(&edo, "HO1")),
                    "HO2" => Some(at(&edo, "HO2")),
                    _ => None,
                };
                match xyz {
                    Some(p) => format!(
                        "{}{:8.3}{:8.3}{:8.3}{}\n",
                        &l[..30],
                        p[0],
                        p[1],
                        p[2],
                        &l[54..]
                    ),
                    None => format!("{l}\n"),
                }
            })
            .collect();
        assert!(edited.contains(&format!("{:8.3}", at(&edo, "HO1")[0])));
        // Reuse the fixture builder through a swapped constant-equivalent receptor.
        fixture.pdbqt = format!("{}{edited}", plain.pdbqt);
        let observed = retain_with(&text, &options).unwrap();
        let fixture_mol = {
            let mut fdmol: Vec<String> = plain
                .fdmol
                .lines()
                .map(|l| {
                    if l.starts_with("input_sha256 ") {
                        format!("input_sha256 {}", sha256_hex(fixture.pdbqt.as_bytes()))
                    } else {
                        l.to_owned()
                    }
                })
                .collect();
            let first_bond = fdmol.iter().position(|l| l.starts_with("bond ")).unwrap();
            let (atoms, bonds) = EXPLICIT_EDO_FDMOL
                .lines()
                .partition::<Vec<_>, _>(|l| l.starts_with("atom"));
            fdmol.splice(
                first_bond..first_bond,
                atoms.iter().map(|l| (*l).to_owned()),
            );
            fdmol.extend(bonds.iter().map(|l| (*l).to_owned()));
            fd_chem::prepare_molecule(&(fdmol.join("\n") + "\n"), &fixture.pdbqt).unwrap()
        };
        let energy = |receptor: &fd_chem::PreparedMolecule| {
            let system = fd_chem::build_molecular_system_with_profile(
                receptor,
                &ligand,
                search_box,
                VinaPairScorer::for_profile(profile),
                profile,
            )
            .unwrap();
            let pose = fd_core::Pose::identity(ligand.active_torsion_count);
            system
                .evaluate_direct(&pose)
                .unwrap()
                .breakdown
                .intermolecular
        };
        let (from_fixture, from_observed) = (energy(&fixture_mol), energy(&observed.prepared));
        assert!(from_fixture.is_finite() && from_observed.is_finite());
        assert_eq!(
            from_fixture.to_bits(),
            from_observed.to_bits(),
            "{profile:?}"
        );
        // Polar hydrogens carry no Vina/Vinardo pair term, so the observed
        // torsion is verified by coordinates in the receipt test; the EDO
        // itself is a real contributor.
        let without = energy(&plain.prepared);
        assert!((from_observed - without).abs() > 1e-3, "{profile:?}");
    }
}

#[test]
fn observed_hydrogens_fail_closed_on_malformed_geometry_and_metadata() {
    let edo = observed_edo();
    let n = edo.len();
    let text = |g: &Named| observed_text("EDO", 20, 201, g, &(0..g.len()).collect::<Vec<_>>()).0;
    assert!(retain(&text(&edo)).is_ok());
    let without =
        |name: &str| -> Named { edo.iter().filter(|(k, _)| k != name).cloned().collect() };
    // Partial hydrogen sets (one missing, only polar, only C-H) and extras.
    retain_policy(&text(&without("H22")), "no partial hydrogen set");
    let polar: Named = edo
        .iter()
        .filter(|(k, _)| !k.starts_with("H") || k.starts_with("HO"))
        .cloned()
        .collect();
    retain_policy(&text(&polar), "no partial hydrogen set");
    let mut extra = edo.clone();
    extra.push(("H13".to_owned(), [9.0, 0.0, 2.0]));
    retain_policy(&text(&extra), "no partial hydrogen set");
    // Duplicate and unknown hydrogen names (the record count stays complete).
    let mut dup = edo.clone();
    dup[n - 1].0 = "HO1".to_owned();
    retain_policy(&text(&dup), "duplicate atom");
    let mut unk = edo.clone();
    unk[n - 1].0 = "HO3".to_owned();
    retain_policy(&text(&unk), "unexpected atom name");
    let mut heavy_missing = edo.clone();
    heavy_missing[3].0 = "H13".to_owned();
    retain_policy(&text(&heavy_missing), "unexpected atom name");
    // GOL-only hydrogen name in an EDO residue; EDO atoms in a GOL residue.
    let mut cross = edo.clone();
    cross[n - 1].0 = "H2".to_owned();
    retain_policy(&text(&cross), "unexpected atom name");
    let gol_as_edo = observed_text("GOL", 20, 201, &edo, &(0..n).collect::<Vec<_>>()).0;
    retain_policy(&gol_as_edo, "complete 6-atom");
    // Literal element: hydrogen must declare H; heavy atoms still C/O.
    let line_edit = |i: usize, f: &dyn Fn(&mut String)| {
        let mut t: Vec<String> = text(&edo).lines().map(str::to_owned).collect();
        f(&mut t[i]);
        t.join("\n") + "\n"
    };
    retain_policy(
        &line_edit(4, &|l| l.replace_range(76..78, " C")),
        "must declare element H",
    );
    retain_policy(
        &line_edit(4, &|l| l.replace_range(76..78, "  ")),
        "must declare element H",
    );
    retain_policy(
        &line_edit(n - 1, &|l| l.replace_range(78..80, "1+")),
        "nonzero formal charge",
    );
    retain_policy(
        &line_edit(5, &|l| l.replace_range(16..17, "A")),
        "alternate locations",
    );
    retain_policy(
        &line_edit(6, &|l| l.replace_range(54..60, "  0.50")),
        "occupancy",
    );
    // Geometry: stretched, collapsed onto the parent, coincident H-H, collinear.
    let mut far = edo.clone();
    set(&mut far, "HO2", {
        let p = at(&edo, "HO2");
        [p[0] + 2.5, p[1], p[2]]
    });
    retain_policy(&text(&far), "plausible");
    let mut collapsed = edo.clone();
    let o2 = at(&edo, "O2");
    set(&mut collapsed, "HO2", o2);
    retain_policy(&text(&collapsed), "plausible");
    let mut same = edo.clone();
    let h11 = at(&edo, "H11");
    set(&mut same, "H12", h11);
    retain_policy(&text(&same), "coincident");
    let mut linear = edo.clone();
    let (o1, c1) = (at(&edo, "O1"), at(&edo, "C1"));
    let u: Vec<f64> = (0..3).map(|i| (o1[i] - c1[i]) / 1.4).collect();
    set(
        &mut linear,
        "HO1",
        [
            o1[0] + 0.96 * u[0],
            o1[1] + 0.96 * u[1],
            o1[2] + 0.96 * u[2],
        ],
    );
    retain_policy(&text(&linear), "angle");
    // Wrong parent: HO1 swapped onto O2's side, and an in-range H nearer to
    // another heavy atom than to its CCD parent.
    let mut swapped = edo.clone();
    let (a, b) = (at(&edo, "HO1"), at(&edo, "HO2"));
    set(&mut swapped, "HO1", b);
    set(&mut swapped, "HO2", a);
    retain_policy(&text(&swapped), "plausible");
    let mut wrong = edo.clone();
    let (v, w) = (
        [c1[0] - o1[0], c1[1] - o1[1], c1[2] - o1[2]],
        [0.0, 0.0, 1.0],
    );
    let (vn, k) = (1.4, 0.5);
    // Point 1.0 A from O1 at 60 degrees to O1->C1: 1.25 A from C1 (in range), nearer O1.
    let perp = {
        let d = (v[0] * w[0] + v[1] * w[1] + v[2] * w[2]) / (vn * vn);
        let q = [w[0] - d * v[0], w[1] - d * v[1], w[2] - d * v[2]];
        let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        [q[0] / l, q[1] / l, q[2] / l]
    };
    let p: Vec<f64> = (0..3)
        .map(|i| o1[i] + k * v[i] / vn + (0.75_f64).sqrt() * perp[i])
        .collect();
    set(&mut wrong, "H11", [p[0], p[1], p[2]]);
    retain_policy(&text(&wrong), "not clearly bonded to its CCD parent C1");
    // Contiguity, TER and shared key.
    let mut split: Vec<String> = text(&edo).lines().map(str::to_owned).collect();
    split.insert(5, "TER".to_owned());
    retain_policy(&(split.join("\n") + "\n"), "TER inside");
    let hoh = hetatm(
        90,
        "O",
        ' ',
        "HOH",
        'A',
        201,
        [20.0, 0.0, 0.0],
        1.0,
        "O",
        "",
    );
    retain_policy(&format!("{}{hoh}", text(&edo)), "complete 4-atom");
    let mut gap: Vec<String> = text(&edo).lines().map(str::to_owned).collect();
    gap.insert(
        5,
        hetatm(
            91,
            "N",
            ' ',
            "HOH",
            'A',
            777,
            [20.0, 0.0, 0.0],
            1.0,
            "N",
            "",
        )
        .trim_end()
        .to_owned(),
    );
    retain_policy(&(gap.join("\n") + "\n"), "not contiguous");
}

#[test]
fn observed_hydrogens_follow_the_selected_model_only() {
    let edo = observed_edo();
    let n = edo.len();
    let complete = observed_text("EDO", 20, 201, &edo, &(0..n).collect::<Vec<_>>()).0;
    let partial = observed_text(
        "EDO",
        20,
        201,
        &edo[..n - 1].to_vec(),
        &(0..n - 1).collect::<Vec<_>>(),
    )
    .0;
    let protein = ZN_MINI_PROTEIN
        .lines()
        .filter(|l| l.starts_with("ATOM"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let file = |a: &str, b: &str| {
        format!("MODEL        1\n{protein}{a}ENDMDL\nMODEL        2\n{protein}{b}ENDMDL\nEND\n")
    };
    let pick = |m: i64, text: &str| {
        prepare_pdb_receptor_retaining_solvent(
            text.as_bytes(),
            &NativeReceptorOptions {
                model: PdbModelSelection::Model(m),
                ..Default::default()
            },
        )
    };
    let f = file(&partial, &complete);
    let ok = pick(2, &f).unwrap();
    assert_eq!(ok.retained_solvent_groups[0].source_hydrogens.len(), 6);
    assert_eq!(ok.retained_solvent_groups[0].model, Some(2));
    assert!(
        matches!(pick(1, &f), Err(NativeReceptorError::Policy(m)) if m.contains("no partial hydrogen set"))
    );
}

#[test]
fn observed_hydrogen_conect_policy_is_none_heavy_only_or_full() {
    let edo = observed_edo();
    let n = edo.len();
    let (text, s) = observed_text("EDO", 20, 201, &edo, &reversed(n));
    let conect = |pairs: &[(&str, &str)]| -> String {
        let mut out = String::new();
        for (a, b) in pairs {
            out.push_str(&format!("CONECT{:>5}{:>5}\n", s[*a], s[*b]));
            out.push_str(&format!("CONECT{:>5}{:>5}\n", s[*b], s[*a]));
        }
        out
    };
    let heavy = [("C1", "O1"), ("C1", "C2"), ("C2", "O2")];
    let h_all = [
        ("C1", "H11"),
        ("C1", "H12"),
        ("O1", "HO1"),
        ("C2", "H21"),
        ("C2", "H22"),
        ("O2", "HO2"),
    ];
    let cases = |extra: &[(&str, &str)]| conect(&[&heavy[..], extra].concat());
    // Absent, heavy-only declaration and full declaration are admitted.
    assert!(retain(&text).is_ok());
    assert!(retain(&format!("{text}{}", cases(&[]))).is_ok());
    let full = retain(&format!("{text}{}", cases(&h_all))).unwrap();
    assert_eq!(full.retained_solvent_groups[0].source_hydrogens.len(), 6);
    // Partial hydrogen declaration, H-only declaration, wrong parent, H-H,
    // unknown atom and external links fail closed.
    retain_policy(
        &format!("{text}{}", cases(&h_all[..5])),
        "only part of the CCD hydrogen bond set",
    );
    retain_policy(
        &format!("{text}{}", conect(&h_all)),
        "only part of the CCD bond set",
    );
    retain_policy(
        &format!("{text}{}", cases(&[("C1", "HO2")])),
        "not a EDO CCD bond",
    );
    retain_policy(
        &format!("{text}{}", cases(&[("H11", "H12")])),
        "not a EDO CCD bond",
    );
    retain_policy(
        &format!("{text}{}", cases(&[("O1", "HO2")])),
        "not a EDO CCD bond",
    );
    let ext = format!("CONECT{:>5}{:>5}\n", s["HO1"], 2);
    retain_policy(&format!("{text}{}{ext}", cases(&[])), "another atom");
    let repeated = format!("{}CONECT{:>5}{:>5}\n", cases(&h_all), s["O1"], s["HO1"]);
    retain_policy(&format!("{text}{repeated}"), "repeated");
    let link = link_record(
        "LINK        ",
        ("HO1", "EDO", 'A', 201),
        ("OG", "SER", 'A', 2),
    );
    retain_policy(&format!("{link}{text}"), "LINK/SLTBRG");
    // Observed lane: every declared pair must be listed from both atoms (wwPDB
    // CONECT is directed). One-way heavy-only, one-way full, and a full set
    // missing a single reverse edge are rejected.
    let one_way = |pairs: &[(&str, &str)]| -> String {
        let mut out = String::new();
        for (a, b) in pairs {
            out.push_str(&format!("CONECT{:>5}{:>5}\n", s[*a], s[*b]));
        }
        out
    };
    retain_policy(
        &format!("{text}{}", one_way(&heavy)),
        "not declared reciprocally",
    );
    retain_policy(
        &format!("{text}{}", one_way(&[&heavy[..], &h_all[..]].concat())),
        "not declared reciprocally",
    );
    let missing_reverse = format!("{}{}", cases(&h_all[..5]), one_way(&[("O2", "HO2")]));
    retain_policy(
        &format!("{text}{missing_reverse}"),
        "not declared reciprocally",
    );
    // Heavy-only groups keep the historical directed-set acceptance.
    let heavy_text = retained_text("EDO", 20, 201, &shifted(&EDO_XYZ, [8.0, 0.5, 1.0]));
    assert!(retain(&format!(
        "{heavy_text}CONECT   20   21   22\nCONECT   22   23\n"
    ))
    .is_ok());
}

use fd_chem::native_receptor::SolventSourceHydrogenDisposition;

#[test]
fn observed_riding_length_hydrogens_are_admitted_at_source_coordinates() {
    // Crystallographic/riding-style short X-H (x0.9 of the generated length).
    let edo = observed_edo();
    let mut short = edo.clone();
    for (h, parent) in [("H11", "C1"), ("H12", "C1"), ("HO1", "O1"), ("HO2", "O2")] {
        let (p, q) = (at(&edo, parent), at(&edo, h));
        set(&mut short, h, [0, 1, 2].map(|i| p[i] + 0.9 * (q[i] - p[i])));
    }
    let order: Vec<usize> = (0..short.len()).collect();
    let r = retain(&observed_text("EDO", 20, 201, &short, &order).0).unwrap();
    let ho2 = r.retained_solvent_groups[0]
        .source_hydrogens
        .iter()
        .find(|h| h.atom_name == "HO2")
        .unwrap();
    let SolventSourceHydrogenDisposition::Retained { output_serial } = ho2.disposition else {
        panic!("{ho2:?}")
    };
    assert_eq!(
        pdbqt_xyz(pdbqt_atom_line(&r.pdbqt, output_serial)),
        round3_xyz(at(&short, "HO2"))
    );
}

#[test]
fn observed_geminal_hydrogens_must_sit_in_opposite_hemispheres() {
    let edo = observed_edo();
    let text = |g: &Named| observed_text("EDO", 20, 201, g, &(0..g.len()).collect::<Vec<_>>()).0;
    // Plausible bond lengths, angles and H-H spacing, but both C1 hydrogens on
    // the same side of the O1-C1-C2 plane (local C1-origin offsets).
    let c1 = at(&edo, "C1");
    let off = |v: Xyz| [c1[0] + v[0], c1[1] + v[1], c1[2] + v[2]];
    let mut same_side = edo.clone();
    set(&mut same_side, "H11", off([0.0036, -0.0468, -1.0890]));
    set(&mut same_side, "H12", off([-0.5582, -0.7567, -0.5513]));
    retain_policy(&text(&same_side), "opposite hemispheres");
    // The generated straddling pair is admitted.
    assert!(retain(&text(&edo)).is_ok());
}

#[test]
fn observed_hydrogens_are_vina_vinardo_pdb_retention_only() {
    let edo = observed_edo();
    let text = observed_text("EDO", 20, 201, &edo, &(0..edo.len()).collect::<Vec<_>>()).0;
    let pdb = with_ions(&text);
    for profile in [NativeProfile::Ad4, NativeProfile::FerrumS0] {
        let r = retain_with(
            &text,
            &NativeReceptorOptions {
                profile,
                ..Default::default()
            },
        );
        assert!(
            matches!(r, Err(NativeReceptorError::Policy(_))),
            "{profile:?}"
        );
    }
    assert!(retain_with(
        &text,
        &NativeReceptorOptions {
            profile: NativeProfile::Vinardo,
            ..Default::default()
        }
    )
    .is_ok());
    // Ordinary, typed and omission entry points never admit the group.
    assert!(matches!(
        prepare_pdb_receptor(pdb.as_bytes(), &NativeReceptorOptions::default()),
        Err(NativeReceptorError::Policy(m)) if m.contains("unsupported HETATM")
    ));
    assert!(prepare_pdb_receptor_typed(pdb.as_bytes(), &NativeReceptorOptions::default()).is_err());
    let far = observed_group("EDO", 201, &shifted(&EDO_XYZ, [60.0, 0.0, 0.0]));
    let far_text =
        with_ions(&observed_text("EDO", 20, 201, &far, &(0..far.len()).collect::<Vec<_>>()).0);
    let omitted = prepare_pdb_receptor_omitting_solvent(
        far_text.as_bytes(),
        &NativeReceptorOptions::default(),
        &solvent_box(),
        SOLVENT_GRID_SPACING,
    );
    assert!(
        matches!(omitted, Err(NativeReceptorError::Policy(m)) if m.contains("source hydrogens are not admitted"))
    );
    assert!(matches!(
        retain_with(
            &text,
            &NativeReceptorOptions {
                hetero: HeteroPolicy::DropSelected,
                ..Default::default()
            }
        ),
        Err(NativeReceptorError::Policy(_))
    ));
    // Default heavy-only bytes of the retaining API are untouched by H support.
    let plain =
        prepare_pdb_receptor(with_ions("").as_bytes(), &NativeReceptorOptions::default()).unwrap();
    let same = retain("").unwrap();
    assert_eq!((&same.pdbqt, &same.fdmol), (&plain.pdbqt, &plain.fdmol));
}

/// Heavy-only retention bytes measured on the #244 seed (4a57f414) and pinned
/// here: observed-hydrogen support must not move generated-hydrogen output.
#[test]
fn heavy_only_retention_bytes_match_the_244_seed_goldens() {
    const PDBQT: &str = "fa9b42e4bf5afe53c033e443f7d03ff9c68b8438ea8fd3330774486afd111d4c";
    const EXPLICIT_PDBQT: &str = "1bcdb9e8c5f7a738fead5870663c3c5620a7f496e7c7aa391106d629c58a6ae9";
    for (profile, fdmol, explicit_fdmol) in [
        (
            NativeProfile::Vina,
            "8964c575ea04ef54d19b4c3367d9ff148e56b3302e464b0c1a5488ad79329b08",
            "f4d94251c84904449697800594d0791708fb4d67d0d26a9720e13f9b871f5c46",
        ),
        (
            NativeProfile::Vinardo,
            "00e20a54e6355e930ec260cdea179c7b25eb3c246d0f7b2744a65cbf333a8fb0",
            "8cddc9d1cc09a488f9469e0abfa54600071387b53415982134dff97cd34d8acc",
        ),
    ] {
        let options = NativeReceptorOptions {
            profile,
            ..Default::default()
        };
        let united = retain_with(&pocket_solvent(), &options).unwrap();
        let explicit = retain_with(
            &pocket_solvent(),
            &NativeReceptorOptions {
                hydrogen_policy: HydrogenPolicy::ExplicitAll,
                ..options
            },
        )
        .unwrap();
        assert_eq!(sha256_hex(united.pdbqt.as_bytes()), PDBQT, "{profile:?}");
        assert_eq!(sha256_hex(united.fdmol.as_bytes()), fdmol, "{profile:?}");
        assert_eq!(sha256_hex(explicit.pdbqt.as_bytes()), EXPLICIT_PDBQT);
        assert_eq!(sha256_hex(explicit.fdmol.as_bytes()), explicit_fdmol);
    }
}

// ---- opt-in retention of a standalone sulfate dianion (SO4, library API) ----

type SulfateAtoms = [(&'static str, Xyz); 5];

/// Ideal tetrahedral SO4 (S-O 1.47 A) centred at `s`, in CCD atom order.
fn sulfate_atoms(s: Xyz) -> SulfateAtoms {
    let d = 0.849;
    let o = |sx: f64, sy: f64, sz: f64| [s[0] + sx * d, s[1] + sy * d, s[2] + sz * d];
    [
        ("S", s),
        ("O1", o(1.0, 1.0, 1.0)),
        ("O2", o(1.0, -1.0, -1.0)),
        ("O3", o(-1.0, 1.0, -1.0)),
        ("O4", o(-1.0, -1.0, 1.0)),
    ]
}

fn sulfate_text_with(serial: u32, seq: i32, atoms: &SulfateAtoms, charges: [&str; 5]) -> String {
    atoms
        .iter()
        .zip(charges)
        .enumerate()
        .map(|(i, ((n, p), q))| {
            hetatm(
                serial + i as u32,
                n,
                ' ',
                "SO4",
                'A',
                seq,
                *p,
                1.0,
                &n[..1],
                q,
            )
        })
        .collect()
}

fn sulfate_text(serial: u32, seq: i32, s: Xyz) -> String {
    sulfate_text_with(serial, seq, &sulfate_atoms(s), [""; 5])
}

type SulfateRow = (&'static str, char, f64, &'static str, &'static str, Xyz);

fn sulfate_rows(s: Xyz) -> Vec<SulfateRow> {
    sulfate_atoms(s)
        .iter()
        .map(|&(n, p)| (n, ' ', 1.0, &n[..1], "", p))
        .collect()
}

fn sulfate_from(rows: &[SulfateRow], serial: u32, seq: i32) -> String {
    rows.iter()
        .enumerate()
        .map(|(i, &(n, alt, occ, el, q, p))| {
            hetatm(serial + i as u32, n, alt, "SO4", 'A', seq, p, occ, el, q)
        })
        .collect()
}

const SULFATE_AT: Xyz = [11.0, 0.5, 1.0];

fn conect_line(from: u32, to: &[u32]) -> String {
    let mut line = format!("CONECT{from:>5}");
    for t in to {
        write!(line, "{t:>5}").unwrap();
    }
    line.push('\n');
    line
}

fn sulfate_ok(body: &str) -> fd_chem::native_receptor::PreparedReceptor {
    prepare_pdb_receptor_retaining_sulfate(
        with_ions(body).as_bytes(),
        &NativeReceptorOptions::default(),
    )
    .unwrap()
}

fn sulfate_policy(body: &str, needle: &str) {
    sulfate_policy_with(body, needle, &NativeReceptorOptions::default());
}

fn sulfate_policy_with(body: &str, needle: &str, options: &NativeReceptorOptions) {
    match prepare_pdb_receptor_retaining_sulfate(with_ions(body).as_bytes(), options) {
        Err(NativeReceptorError::Policy(m)) => {
            assert!(m.contains(needle), "{m:?} lacks {needle:?}")
        }
        other => panic!("expected Policy error containing {needle:?}, got {other:?}"),
    }
}

/// Independent re-derivation (a separate 12-iteration Gasteiger-Marsili script
/// seeded with -0.5 on each O, carboxylate-O and sp3-S parameter rows).
const SULFATE_S_CHARGE: f64 = 0.013_220_501_717_265_04;
const SULFATE_O_CHARGE: f64 = -0.503_305_125_429_316_2;

#[test]
fn retained_sulfate_keeps_ccd_graph_types_charges_receipts_and_default_bytes() {
    let plain_pdb = with_ions("");
    let body = sulfate_text(20, 301, SULFATE_AT);
    for (native, xs_profile) in [
        (NativeProfile::Vina, fd_scoring::ScoringProfileId::Vina),
        (
            NativeProfile::Vinardo,
            fd_scoring::ScoringProfileId::Vinardo,
        ),
    ] {
        let options = NativeReceptorOptions {
            profile: native,
            ..Default::default()
        };
        let plain = prepare_pdb_receptor(plain_pdb.as_bytes(), &options).unwrap();
        // Sulfate-free input is byte-identical through the opt-in API.
        let free = prepare_pdb_receptor_retaining_sulfate(plain_pdb.as_bytes(), &options).unwrap();
        assert_eq!((&free.pdbqt, &free.fdmol), (&plain.pdbqt, &plain.fdmol));
        assert!(free.retained_sulfate_groups.is_empty());
        let both =
            prepare_pdb_receptor_retaining_solvent_and_sulfate(plain_pdb.as_bytes(), &options)
                .unwrap();
        assert_eq!((&both.pdbqt, &both.fdmol), (&plain.pdbqt, &plain.fdmol));
        fd_chem::ad4::validate_prepared_charge_domain(&free.prepared).unwrap();

        let rec =
            prepare_pdb_receptor_retaining_sulfate(with_ions(&body).as_bytes(), &options).unwrap();
        let n = plain.prepared.atoms.len();
        assert_eq!(rec.prepared.atoms.len(), n + 5);
        assert_eq!(rec.xs_profile, xs_profile);
        // Existing S and OA labels map to generic S_P and four O_A.
        let tail = &rec.prepared.atoms[n..];
        let adtypes: Vec<&str> = tail.iter().map(|a| a.raw.raw_ad_type.as_str()).collect();
        assert_eq!(adtypes, ["S", "OA", "OA", "OA", "OA"]);
        assert_eq!(
            rec.xs_types[n..],
            [
                Some(fd_chem::XsAtomType::SP),
                Some(fd_chem::XsAtomType::OA),
                Some(fd_chem::XsAtomType::OA),
                Some(fd_chem::XsAtomType::OA),
                Some(fd_chem::XsAtomType::OA),
            ]
        );
        // Polymer charges are untouched; totals shift by exactly the dianion.
        for (a, b) in rec.prepared.atoms.iter().zip(&plain.prepared.atoms) {
            assert_eq!(
                a.raw.partial_charge.to_bits(),
                b.raw.partial_charge.to_bits()
            );
        }
        assert_eq!(rec.charges.formal_total_e, plain.charges.formal_total_e - 2);
        assert!((rec.charges.partial_total_e - plain.charges.partial_total_e + 2.0).abs() < 1e-8);
        assert_eq!(rec.nonpolar_h_merged_count, plain.nonpolar_h_merged_count);
        // Receipt: identity, versioned policy/domain, declared vs written charge.
        let [g] = rec.retained_sulfate_groups.as_slice() else {
            panic!("one sulfate group");
        };
        assert_eq!(g.policy, "so4-ccd-v1");
        assert_eq!(g.charge_domain, "native-gasteiger12-sulfate-approx-v1");
        assert_eq!(g.atom_names, ["S", "O1", "O2", "O3", "O4"]);
        assert_eq!(g.source_serials, [20, 21, 22, 23, 24]);
        assert_eq!(g.source_formal_charges, [None; 5]);
        assert_eq!(g.formal_charges, [0, 0, 0, -1, -1]);
        assert_eq!(g.formal_total_e, -2);
        assert_eq!(g.output_serials, (n + 1..=n + 5).collect::<Vec<usize>>());
        assert!((g.partial_total_e + 2.0).abs() < 1e-8);
        assert!((g.partial_charges_e[0] - SULFATE_S_CHARGE).abs() < 1e-12);
        for q in &g.partial_charges_e[1..] {
            assert_eq!(q.to_bits(), g.partial_charges_e[1].to_bits(), "O symmetry");
            assert!((q - SULFATE_O_CHARGE).abs() < 1e-12);
        }
        // Source coordinates, CCD bond orders and formal charges in the artifact.
        for (atom, (_, p)) in tail.iter().zip(sulfate_atoms(SULFATE_AT)) {
            assert!(
                (atom.raw.position_angstrom - fd_core::Vec3::new(p[0], p[1], p[2])).norm() < 1e-9
            );
        }
        for expect in [
            "atom 21 formal_charge=-1",
            "atom 22 formal_charge=-1",
            "bond 18 19 double aromatic=false rotatable=false",
            "bond 18 20 double aromatic=false rotatable=false",
            "bond 18 21 single aromatic=false rotatable=false",
            "bond 18 22 single aromatic=false rotatable=false",
        ] {
            assert!(rec.fdmol.lines().any(|l| l == expect), "{expect}");
        }
        assert!(!rec.fdmol.contains("atom 18 ") && !rec.fdmol.contains("atom 19 "));
        assert_eq!(
            rec.pdbqt
                .lines()
                .filter(|l| l.contains(" SO4 A 301"))
                .count(),
            5
        );
        assert!(rec
            .pdbqt
            .contains("REMARK FerrumDock charge-domain native-gasteiger12-sulfate-approx-v1"));
        assert!(!rec.pdbqt.contains("rdkit-gasteiger12-v1"));
        let opts = &rec.prepared.provenance.preparation_options;
        assert!(opts.ends_with("retain-sulfate=so4-ccd-v1"), "{opts}");
        assert!(!opts.contains("retain-solvent") && !opts.contains("fixed-ions"));
        assert_ne!(rec.fdmol_sha256, plain.fdmol_sha256);
        // Deterministic, and the same artifact through the composing API.
        let again = prepare_pdb_receptor_retaining_solvent_and_sulfate(
            with_ions(&body).as_bytes(),
            &options,
        )
        .unwrap();
        assert_eq!((&again.pdbqt, &again.fdmol), (&rec.pdbqt, &rec.fdmol));
    }
    // Every pre-existing API still rejects SO4 and the typed lane never sees it.
    let pdb = with_ions(&body);
    let opts = NativeReceptorOptions::default();
    assert!(matches!(
        prepare_pdb_receptor(pdb.as_bytes(), &opts),
        Err(NativeReceptorError::Policy(_))
    ));
    assert!(matches!(
        prepare_pdb_receptor_retaining_solvent(pdb.as_bytes(), &opts),
        Err(NativeReceptorError::Policy(m)) if m.contains("unsupported HETATM")
    ));
    assert!(matches!(
        prepare_pdb_receptor_omitting_solvent(pdb.as_bytes(), &opts, &solvent_box(), 0.375),
        Err(NativeReceptorError::Policy(_))
    ));
    assert!(matches!(
        prepare_pdb_receptor_typed(pdb.as_bytes(), &opts),
        Err(NativeReceptorError::Policy(_))
    ));
}

#[test]
fn retained_sulfate_preserves_canonical_source_charges_and_rejects_conflicts() {
    // Mixed blank and canonical declarations are accepted and recorded per atom.
    let mut rows = sulfate_rows(SULFATE_AT);
    rows[0].4 = "0+";
    rows[3].4 = "1-";
    rows[4].4 = "1-";
    let r = sulfate_ok(&sulfate_from(&rows, 20, 301));
    let [g] = r.retained_sulfate_groups.as_slice() else {
        panic!()
    };
    assert_eq!(
        g.source_formal_charges,
        [Some(0), None, None, Some(-1), Some(-1)]
    );
    assert_eq!(g.formal_charges, [0, 0, 0, -1, -1]);
    let plain = sulfate_ok(&sulfate_text(20, 301, SULFATE_AT));
    assert_eq!(
        r.prepared.atoms.last().unwrap().raw.partial_charge,
        plain.prepared.atoms.last().unwrap().raw.partial_charge
    );
    for (idx, charge, needle) in [
        (1, "1-", "conflicting with the CCD SO4 charge 0"),
        (2, "2-", "conflicting"),
        (3, "0+", "conflicting with the CCD SO4 charge -1"),
        (4, "2-", "conflicting"),
        (0, "2+", "conflicting"),
        (0, "2-", "conflicting"),
    ] {
        let mut rows = sulfate_rows(SULFATE_AT);
        rows[idx].4 = charge;
        sulfate_policy(&sulfate_from(&rows, 20, 301), needle);
    }
}

#[test]
fn retained_sulfate_rejects_malformed_identity_occupancy_and_geometry() {
    let base = sulfate_rows(SULFATE_AT);
    let text = |rows: &[SulfateRow]| sulfate_from(rows, 20, 301);
    // Partial, duplicate, unknown, hydrogen-bearing and wrong-element groups.
    sulfate_policy(&text(&base[..4]), "expected exactly the 5 CCD atoms");
    let mut with_h = base.clone();
    with_h.push(("H1", ' ', 1.0, "H", "", [12.5, 0.5, 1.0]));
    sulfate_policy(&text(&with_h), "no source hydrogen");
    let mut dup = base.clone();
    dup[4].0 = "O3";
    sulfate_policy(&text(&dup), "duplicate atom O3");
    let mut unknown = base.clone();
    unknown[4].0 = "O5";
    sulfate_policy(&text(&unknown), "unexpected atom name");
    let mut wrong_el = base.clone();
    wrong_el[1].3 = "N";
    sulfate_policy(&text(&wrong_el), "must declare element O");
    let mut blank_el = base.clone();
    blank_el[0].3 = "";
    sulfate_policy(&text(&blank_el), "must declare element S");
    // Occupancy and altloc.
    let mut half = base.clone();
    half[2].2 = 0.5;
    sulfate_policy(&text(&half), "occupancy must be exactly 1.00");
    let mut alt = base.clone();
    alt[2].1 = 'A';
    sulfate_policy(&text(&alt), "alternate locations");
    // The altloc/occupancy gates also hold when --altloc selects a location.
    sulfate_policy_with(
        &text(&alt),
        "alternate locations",
        &NativeReceptorOptions {
            altloc: AltlocPolicy::Select('A'),
            ..Default::default()
        },
    );
    // Off-spec geometry: stretched S-O, flattened O-S-O, collapsed S-O.
    let mut long = base.clone();
    long[1].5 = [SULFATE_AT[0] + 1.9, SULFATE_AT[1], SULFATE_AT[2]];
    sulfate_policy(&text(&long), "S-O1 distance");
    let mut short = base.clone();
    short[1].5 = [SULFATE_AT[0] + 1.0, SULFATE_AT[1], SULFATE_AT[2]];
    sulfate_policy(&text(&short), "S-O1 distance");
    let mut flat = base.clone();
    for (i, (dx, dy)) in [(1.47, 0.0), (0.0, 1.47), (-1.47, 0.0), (0.0, -1.47)]
        .into_iter()
        .enumerate()
    {
        flat[i + 1].5 = [SULFATE_AT[0] + dx, SULFATE_AT[1] + dy, SULFATE_AT[2]];
    }
    sulfate_policy(&text(&flat), "angle");
    // Shared key, a residue split by TER, and non-contiguous records.
    let shared = format!(
        "{}{}",
        text(&base),
        hetatm(
            25,
            "O",
            ' ',
            "HOH",
            'A',
            301,
            [20.0, 20.0, 20.0],
            1.0,
            "O",
            ""
        )
    );
    sulfate_policy(&shared, "expected exactly the 5 CCD atoms");
    let wrong_resname = hetatm(
        25,
        "O6",
        ' ',
        "SO3",
        'A',
        301,
        [20.0, 20.0, 20.0],
        1.0,
        "O",
        "",
    );
    sulfate_policy(
        &format!("{}{wrong_resname}", text(&base[..4])),
        "shared with a different residue",
    );
    let ter = format!(
        "{}TER\n{}",
        sulfate_from(&base[..2], 20, 301),
        sulfate_from(&base[2..], 22, 301)
    );
    sulfate_policy(&ter, "TER inside the group");
    let gap = format!(
        "{}{}{}",
        sulfate_from(&base[..2], 20, 301),
        hetatm(
            40,
            "O",
            ' ',
            "HOH",
            'A',
            400,
            [20.0, 20.0, 20.0],
            1.0,
            "O",
            ""
        ),
        sulfate_from(&base[2..], 22, 301)
    );
    sulfate_policy(&gap, "not contiguous");
    // Exact 8.3 coordinate co-location with a polymer atom is refused.
    let mut clash = base.clone();
    clash[0].5 = [4.330, 1.400, 0.000];
    for (i, r) in clash.iter_mut().enumerate().skip(1) {
        r.5 = [
            4.330 + base[i].5[0] - SULFATE_AT[0],
            1.4 + base[i].5[1] - SULFATE_AT[1],
            base[i].5[2] - SULFATE_AT[2],
        ];
    }
    assert!(matches!(
        prepare_pdb_receptor_retaining_sulfate(
            with_ions(&text(&clash)).as_bytes(),
            &NativeReceptorOptions::default()
        ),
        Err(NativeReceptorError::Policy(m)) if m.contains("covalent-range")
    ));
}

#[test]
fn retained_sulfate_rejects_bad_conect_link_and_unsafe_contact_context() {
    let body = sulfate_text(20, 301, SULFATE_AT);
    let exact = [
        conect_line(20, &[21, 22, 23, 24]),
        conect_line(21, &[20]),
        conect_line(22, &[20]),
        conect_line(23, &[20]),
        conect_line(24, &[20]),
    ]
    .concat();
    // The exact directed set is admitted; only the source digest (molecule id
    // line) differs from the CONECT-free artifact.
    let body_of = |pdbqt: String| pdbqt.split_once('\n').unwrap().1.to_owned();
    assert_eq!(
        body_of(sulfate_ok(&format!("{body}{exact}")).pdbqt),
        body_of(sulfate_ok(&body).pdbqt)
    );
    let with = |extra: String| format!("{body}{extra}");
    sulfate_policy(&with(conect_line(20, &[21])), "only part of");
    sulfate_policy(
        &with([conect_line(20, &[21, 22, 23, 24]), conect_line(21, &[20])].concat()),
        "only part of",
    );
    // Wrong pair (O-O), external partner, repeated and one-way edges.
    sulfate_policy(&with(conect_line(21, &[22])), "not an SO4 CCD bond");
    sulfate_policy(&with(conect_line(20, &[2])), "another atom");
    sulfate_policy(&with(conect_line(21, &[20, 20])), "repeated");
    sulfate_policy(
        &with(
            [
                conect_line(20, &[21, 22, 23, 24]),
                conect_line(21, &[20]),
                conect_line(22, &[20]),
                conect_line(23, &[20]),
                conect_line(20, &[21]),
            ]
            .concat(),
        ),
        "repeated",
    );
    sulfate_policy(
        &with(
            [
                conect_line(20, &[21, 22, 23, 24]),
                conect_line(21, &[20]),
                conect_line(22, &[20]),
                conect_line(23, &[20]),
            ]
            .concat(),
        ),
        "from both atoms",
    );
    // LINK / SLTBRG naming the residue key.
    for kind in ["LINK        ", "SLTBRG      "] {
        let link = link_record(kind, ("O1", "SO4", 'A', 301), ("OG", "SER", 'A', 2));
        sulfate_policy(&format!("{link}{body}"), "LINK/SLTBRG");
    }
    // Covalent-range neighbours: a polymer heavy atom within 2.0 A of an O (or
    // 2.4 A of S) is not a standalone dianion.
    let near_o = hetatm(
        40,
        "N",
        ' ',
        "HOH",
        'A',
        400,
        [12.7, 1.349, 1.849],
        1.0,
        "N",
        "",
    );
    sulfate_policy(&format!("{body}{near_o}"), "covalent-range");
    // Metal contact: Zn (declared) within coordination distance, with and
    // without the fixed-ion policy; an undeclared-element HETATM too.
    let zn = good_divalent(40, "ZN", 401, [14.6, 1.349, 1.849]);
    sulfate_policy(&format!("{body}{zn}"), "metal coordination context");
    sulfate_policy_with(
        &format!("{body}{zn}"),
        "metal coordination context",
        &ion_options(FixedIonPolicy::ZincPdbHetatm),
    );
    let unknown = hetatm(
        40,
        "XX",
        ' ',
        "XXX",
        'A',
        401,
        [14.6, 1.349, 1.849],
        1.0,
        "",
        "",
    );
    sulfate_policy(&format!("{body}{unknown}"), "metal coordination context");
    let cl = hetatm(
        41,
        "CL",
        ' ',
        "CL",
        'A',
        402,
        [30.0, 30.0, 30.0],
        1.0,
        "Cl",
        "1-",
    );
    sulfate_policy(&format!("{body}{cl}"), "unsupported HETATM");
    // A distant fixed ion composes; charges add.
    let far_zn = good_divalent(40, "ZN", 401, [30.0, 30.0, 30.0]);
    let both = prepare_pdb_receptor_retaining_sulfate(
        with_ions(&format!("{body}{far_zn}")).as_bytes(),
        &ion_options(FixedIonPolicy::ZincPdbHetatm),
    )
    .unwrap();
    assert_eq!(
        (both.fixed_ions.len(), both.retained_sulfate_groups.len()),
        (1, 1)
    );
    let plain =
        prepare_pdb_receptor(with_ions("").as_bytes(), &NativeReceptorOptions::default()).unwrap();
    assert_eq!(both.charges.formal_total_e, plain.charges.formal_total_e);
    assert!(both
        .pdbqt
        .contains("charge-domain native-gasteiger12-fixed-formal-ion-v1"));
    assert!(both
        .pdbqt
        .contains("charge-domain native-gasteiger12-sulfate-approx-v1"));
    let opts = &both.prepared.provenance.preparation_options;
    assert!(
        opts.contains("retain-sulfate=so4-ccd-v1") && opts.contains("fixed-ions=zn-pdb-hetatm-v1")
    );
}

#[test]
fn retained_sulfate_scope_is_vina_vinardo_pdb_retention_only_and_composes_with_edo_gol() {
    let body = sulfate_text(20, 301, SULFATE_AT);
    for profile in [NativeProfile::Ad4, NativeProfile::FerrumS0] {
        sulfate_policy_with(
            &body,
            "generic vina and vinardo",
            &NativeReceptorOptions {
                profile,
                ..Default::default()
            },
        );
    }
    sulfate_policy_with(
        &body,
        "incompatible with --drop-hetero",
        &NativeReceptorOptions {
            hetero: HeteroPolicy::DropSelected,
            ..Default::default()
        },
    );
    // EDO/GOL stay rejected unless the composing API is used; both keep their
    // own receipts and tokens.
    let edo = retained_text("EDO", 40, 201, &shifted(&EDO_XYZ, [8.0, 6.5, 1.0]));
    let mixed = format!("{body}{edo}");
    sulfate_policy(&mixed, "unsupported HETATM");
    let r = prepare_pdb_receptor_retaining_solvent_and_sulfate(
        with_ions(&mixed).as_bytes(),
        &NativeReceptorOptions::default(),
    )
    .unwrap();
    assert_eq!(
        (
            r.retained_solvent_groups.len(),
            r.retained_sulfate_groups.len()
        ),
        (1, 1)
    );
    let opts = &r.prepared.provenance.preparation_options;
    assert!(
        opts.contains("retain-solvent=edo-gol-ccd-v1")
            && opts.contains("retain-sulfate=so4-ccd-v1")
    );
    // Two sulfates are two independent groups.
    let two = format!("{body}{}", sulfate_text(30, 302, [11.0, 8.0, 1.0]));
    let r2 = sulfate_ok(&two);
    assert_eq!(r2.retained_sulfate_groups.len(), 2);
    assert_eq!(
        r2.charges.formal_total_e,
        sulfate_ok("").charges.formal_total_e - 4
    );
    // The EDO-only retention API is unchanged and rejects SO4 (checked above).
    assert!(prepare_pdb_receptor_retaining_solvent(
        with_ions(&edo).as_bytes(),
        &NativeReceptorOptions::default()
    )
    .is_ok());
}

const EXPLICIT_SULFATE_PDBQT: &str = "\
HETATM   18  S   SO4 A 301      11.000   0.500   1.000  1.00  0.00    +0.013 S\x20
HETATM   19  O1  SO4 A 301      11.849   1.349   1.849  1.00  0.00    -0.503 OA
HETATM   20  O2  SO4 A 301      11.849  -0.349   0.151  1.00  0.00    -0.503 OA
HETATM   21  O3  SO4 A 301      10.151   1.349   0.151  1.00  0.00    -0.503 OA
HETATM   22  O4  SO4 A 301      10.151  -0.349   1.849  1.00  0.00    -0.503 OA
";
const EXPLICIT_SULFATE_FDMOL: &str = "\
atom 21 formal_charge=-1
atom 22 formal_charge=-1
bond 18 19 double aromatic=false rotatable=false
bond 18 20 double aromatic=false rotatable=false
bond 18 21 single aromatic=false rotatable=false
bond 18 22 single aromatic=false rotatable=false
";

fn explicit_sulfate_receptor(
    plain: &fd_chem::native_receptor::PreparedReceptor,
) -> fd_chem::PreparedMolecule {
    let pdbqt = format!("{}{EXPLICIT_SULFATE_PDBQT}", plain.pdbqt);
    let mut fdmol: Vec<String> = plain
        .fdmol
        .lines()
        .map(|l| {
            if l.starts_with("input_sha256 ") {
                format!("input_sha256 {}", sha256_hex(pdbqt.as_bytes()))
            } else {
                l.to_owned()
            }
        })
        .collect();
    let first_bond = fdmol.iter().position(|l| l.starts_with("bond ")).unwrap();
    let (atoms, bonds) = EXPLICIT_SULFATE_FDMOL
        .lines()
        .partition::<Vec<_>, _>(|l| l.starts_with("atom"));
    fdmol.splice(
        first_bond..first_bond,
        atoms.iter().map(|l| (*l).to_owned()),
    );
    fdmol.extend(bonds.iter().map(|l| (*l).to_owned()));
    fd_chem::prepare_molecule(&(fdmol.join("\n") + "\n"), &pdbqt).unwrap()
}

#[test]
fn retained_sulfate_scores_identically_to_explicit_fixture_direct_and_grid_for_vina_and_vinardo() {
    use fd_scoring::{ReceptorGrid, ScoringProfileId, SearchBox, VinaPairScorer};
    let body = sulfate_text(20, 301, SULFATE_AT);
    let ligand = probe_ligand();
    let search_box = SearchBox::new(
        fd_core::Vec3::new(9.0, 0.0, 1.0),
        fd_core::Vec3::new(14.0, 14.0, 14.0),
    )
    .unwrap();
    for (native, profile) in [
        (NativeProfile::Vina, ScoringProfileId::Vina),
        (NativeProfile::Vinardo, ScoringProfileId::Vinardo),
    ] {
        let options = NativeReceptorOptions {
            profile: native,
            ..Default::default()
        };
        let plain = prepare_pdb_receptor(with_ions("").as_bytes(), &options).unwrap();
        let retained =
            prepare_pdb_receptor_retaining_sulfate(with_ions(&body).as_bytes(), &options).unwrap();
        let fixture = explicit_sulfate_receptor(&plain);
        let eval = |receptor: &fd_chem::PreparedMolecule| {
            let system = fd_chem::build_molecular_system_with_profile(
                receptor,
                &ligand,
                search_box,
                VinaPairScorer::for_profile(profile),
                profile,
            )
            .unwrap();
            let pose = fd_core::Pose::identity(ligand.active_torsion_count);
            let grid = ReceptorGrid::build(
                &system,
                &receptor.provenance.input_sha256,
                &receptor.provenance.typing_policy,
                0.5,
            )
            .unwrap();
            let direct = system
                .evaluate_direct(&pose)
                .unwrap()
                .breakdown
                .intermolecular;
            let gridded = system
                .evaluate_grid(&grid, &pose)
                .unwrap()
                .breakdown
                .intermolecular;
            (direct, gridded, grid.key().clone())
        };
        let (fd, fg, fkey) = eval(&fixture);
        let (rd, rg, rkey) = eval(&retained.prepared);
        let (pd, pg, pkey) = eval(&plain.prepared);
        assert!([fd, fg, rd, rg, pd, pg].iter().all(|v| v.is_finite()));
        assert_eq!(fd.to_bits(), rd.to_bits(), "{profile:?} direct");
        assert_eq!(fg.to_bits(), rg.to_bits(), "{profile:?} grid");
        // The sulfate is a real contributor and the grid tracks the direct value.
        assert!((rd - pd).abs() > 1e-3, "{profile:?}: {rd} vs {pd}");
        assert!((rg - pg).abs() > 1e-3, "{profile:?}: {rg} vs {pg}");
        assert!((rd - rg).abs() < 0.05, "{profile:?}: {rd} vs {rg}");
        // Grid identity follows the receptor digest (cache provenance).
        assert_ne!(rkey, pkey);
        assert_ne!(
            fkey, rkey,
            "different input digest than the hand-written fixture"
        );
    }
}

#[test]
fn retained_sulfate_artifacts_are_refused_by_ad4_and_ferrum_even_when_markers_are_stripped() {
    let lig = load_prepared_molecule(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes/3ptb/ligand.fdmol"),
    )
    .unwrap();
    let rec = sulfate_ok(&sulfate_text(20, 301, SULFATE_AT));
    let dir = std::env::temp_dir().join(format!("fd-ws29d-sulfate-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("receptor.pdbqt"), &rec.pdbqt).unwrap();
    fs::write(dir.join("receptor.fdmol"), &rec.fdmol).unwrap();
    let loaded = load_prepared_molecule(&dir.join("receptor.fdmol")).unwrap();
    let _ = fs::remove_dir_all(&dir);
    // Remark stripped (options token remains) and tool relabelled (remark remains).
    let mut stripped = loaded.clone();
    stripped.remarks.retain(|r| !r.contains("charge-domain"));
    let mut marker_only = loaded.clone();
    marker_only.provenance.preparation_tool = "external".to_owned();
    marker_only.provenance.preparation_options.clear();
    for molecule in [&rec.prepared, &loaded, &stripped, &marker_only] {
        assert!(
            matches!(
                fd_chem::ad4::validate_prepared_charge_domain(molecule),
                Err(fd_core::EvalError::InvalidInput(m)) if m.contains("fixed-sulfate")
            ),
            "{:?}",
            molecule.provenance
        );
        assert!(fd_chem::ad4::PreparedAd4::new(molecule, &lig).is_err());
        assert!(matches!(
            fd_chem::ferrum::PreparedFerrum::new(molecule, &lig),
            Err(fd_core::EvalError::InvalidInput(m)) if m.contains("fixed-sulfate")
        ));
    }
    // Ordinary receptors and retained EDO/GOL are unaffected by the new check.
    let plain =
        prepare_pdb_receptor(with_ions("").as_bytes(), &NativeReceptorOptions::default()).unwrap();
    fd_chem::ad4::validate_prepared_charge_domain(&plain.prepared).unwrap();
    let edo = retain(&pocket_solvent()).unwrap();
    fd_chem::ad4::validate_prepared_charge_domain(&edo.prepared).unwrap();
}

#[test]
fn typed_lane_rejects_hetero_before_altloc_selection_and_counts_hidden_drops() {
    // #232: an unselected alternate must not hide a HETATM from typed Reject,
    // nor drop it from the typed DropSelected count.
    let body = std::str::from_utf8(GLYCINE).unwrap().replace("END\n", "");
    let with_het = |het: &[String]| format!("{body}{}END\n", het.concat());
    let water = |serial, altloc, seq| {
        hetatm(
            serial,
            "O",
            altloc,
            "HOH",
            'A',
            seq,
            [5., 5., 5.],
            0.5,
            "O",
            "",
        )
    };
    let only_b = with_het(&[water(11, 'B', 2)]);
    let mixed = with_het(&[water(11, 'A', 2), water(12, 'B', 2), water(13, ' ', 3)]);
    let select_a = |hetero| NativeReceptorOptions {
        altloc: AltlocPolicy::Select('A'),
        hetero,
        ..Default::default()
    };

    // Reject: unselected-only and mixed alternates fail closed on the typed lane.
    for input in [&only_b, &mixed] {
        let err = prepare_pdb_receptor_typed(input.as_bytes(), &select_a(HeteroPolicy::Reject))
            .unwrap_err();
        assert!(
            matches!(&err, NativeReceptorError::Policy(m) if m.contains("unsupported HETATM HOH")),
            "{err}"
        );
    }
    // Reject precedence also holds against an ambiguous-altloc rejection.
    let err = prepare_pdb_receptor_typed(only_b.as_bytes(), &NativeReceptorOptions::default())
        .unwrap_err();
    assert!(err.to_string().contains("unsupported HETATM HOH"), "{err}");

    // DropSelected: unselected alternates are counted and the policy is recorded.
    for (input, expected) in [(&only_b, 1), (&mixed, 3)] {
        let typed =
            prepare_pdb_receptor_typed(input.as_bytes(), &select_a(HeteroPolicy::DropSelected))
                .unwrap();
        assert_eq!(typed.dropped_hetero_count, expected);
        assert!(typed
            .prepared
            .provenance
            .preparation_options
            .ends_with(" model=none altloc=select:A hetero=drop-selected"));
    }
    // DropSelected is not an altloc relaxation: an altloc-tagged HETATM still
    // needs an explicit selection.
    let err = prepare_pdb_receptor_typed(
        only_b.as_bytes(),
        &NativeReceptorOptions {
            hetero: HeteroPolicy::DropSelected,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("ambiguous alternate location"),
        "{err}"
    );

    // The original export lane keeps its admission order and counts.
    let legacy = prepare_pdb_receptor(only_b.as_bytes(), &select_a(HeteroPolicy::Reject)).unwrap();
    assert_eq!(legacy.dropped_hetero_count, 0);
    let legacy =
        prepare_pdb_receptor(mixed.as_bytes(), &select_a(HeteroPolicy::DropSelected)).unwrap();
    assert_eq!(legacy.dropped_hetero_count, 2);
    assert!(!legacy
        .prepared
        .provenance
        .preparation_options
        .contains("hetero="));
    let err =
        prepare_pdb_receptor(only_b.as_bytes(), &NativeReceptorOptions::default()).unwrap_err();
    assert!(
        err.to_string().contains("ambiguous alternate location"),
        "{err}"
    );
}

// ---- opt-in retention of standalone neutral DMS (CCD `DMS`, library API) ----

/// CCD-order DMS: S=O 1.50 A, S-C 1.80 A, O-S-C 107 deg, C-S-C 97 deg, staggered
/// tetrahedral methyl H (C-H 1.09 A); 3-decimal values so PDB text is exact.
const DMS_ROWS: [(&str, Xyz); 10] = [
    ("S", [11.000, 0.500, 1.000]),
    ("O", [12.500, 0.500, 1.000]),
    ("C1", [10.474, 1.570, 2.348]),
    ("C2", [10.474, 1.570, -0.348]),
    ("H11", [9.399, 1.739, 2.280]),
    ("H12", [10.996, 2.524, 2.280]),
    ("H13", [10.707, 1.096, 3.301]),
    ("H21", [9.739, 1.048, -0.961]),
    ("H22", [11.336, 1.834, -0.961]),
    ("H23", [10.028, 2.477, 0.061]),
];

type DmsRows = Vec<(String, Xyz)>;

fn dms_rows(n: usize, shift: Xyz) -> DmsRows {
    DMS_ROWS[..n]
        .iter()
        .map(|&(name, p)| (name.to_owned(), [0, 1, 2].map(|i| p[i] + shift[i])))
        .collect()
}

fn dms_from(rows: &[(String, Xyz)], serial: u32, seq: i32) -> String {
    rows.iter()
        .enumerate()
        .map(|(i, (n, p))| {
            hetatm(
                serial + i as u32,
                n,
                ' ',
                "DMS",
                'A',
                seq,
                *p,
                1.0,
                &n[..1],
                "",
            )
        })
        .collect()
}

/// Heavy-only (`n == 4`) or complete observed-H (`n == 10`) group at the origin shift.
fn dms_text(serial: u32, seq: i32, n: usize) -> String {
    dms_from(&dms_rows(n, [0.0; 3]), serial, seq)
}

fn dms_with(
    body: &str,
    options: &NativeReceptorOptions,
    composition: DmsComposition,
) -> Result<fd_chem::native_receptor::PreparedReceptor, NativeReceptorError> {
    prepare_pdb_receptor_retaining_dms(with_ions(body).as_bytes(), options, composition)
}

fn dms_ok(body: &str) -> fd_chem::native_receptor::PreparedReceptor {
    dms_with(
        body,
        &NativeReceptorOptions::default(),
        DmsComposition::default(),
    )
    .unwrap()
}

fn dms_policy(body: &str, needle: &str) {
    dms_policy_with(
        body,
        needle,
        &NativeReceptorOptions::default(),
        DmsComposition::default(),
    );
}

fn dms_policy_with(body: &str, needle: &str, options: &NativeReceptorOptions, c: DmsComposition) {
    match dms_with(body, options, c) {
        Err(NativeReceptorError::Policy(m)) => {
            assert!(m.contains(needle), "{m:?} lacks {needle:?}")
        }
        other => panic!("expected Policy error containing {needle:?}, got {other:?}"),
    }
}

/// Independent re-derivation: a separate 12-iteration Gasteiger-Marsili script
/// (double-bonded sp2 O row, sp3 S row, sp3 C rows, six methyl H merged into C).
const DMS_S_CHARGE: f64 = 0.014_804_214_088_221_84;
const DMS_O_CHARGE: f64 = -0.260_157_962_657_737_7;
const DMS_C_CHARGE: f64 = 0.122_676_874_284_757_94;
const DMS_H_CHARGE: f64 = 0.037_010_837_088_717_274;

fn pdbqt_charge(pdbqt: &str, serial: usize) -> f64 {
    let line = pdbqt_atom_line(pdbqt, serial);
    line.split_whitespace()
        .rev()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn retained_dms_heavy_only_keeps_ccd_graph_types_modeled_h_and_default_bytes() {
    let plain_pdb = with_ions("");
    for native in [NativeProfile::Vina, NativeProfile::Vinardo] {
        let options = NativeReceptorOptions {
            profile: native,
            ..Default::default()
        };
        let plain = prepare_pdb_receptor(plain_pdb.as_bytes(), &options).unwrap();
        for composition in [
            DmsComposition::default(),
            DmsComposition {
                solvent: true,
                sulfate: true,
            },
        ] {
            let free =
                prepare_pdb_receptor_retaining_dms(plain_pdb.as_bytes(), &options, composition)
                    .unwrap();
            assert_eq!((&free.pdbqt, &free.fdmol), (&plain.pdbqt, &plain.fdmol));
        }
        let r = dms_with(&dms_text(20, 401, 4), &options, DmsComposition::default()).unwrap();
        assert!(r.retained_solvent_groups.is_empty() && r.retained_sulfate_groups.is_empty());
        let [g] = r.retained_dms_groups.as_slice() else {
            panic!("one DMS group")
        };
        assert_eq!(g.atom_names, ["S", "O", "C1", "C2"]);
        assert_eq!(g.source_serials, [20, 21, 22, 23]);
        assert!(
            g.source_hydrogens.is_empty(),
            "modeled H are never source H"
        );
        assert_eq!(g.output_serials, [18, 19, 20, 21]);
        // Source coordinates, CCD names and atom types; united-atom C-H merged.
        for (i, (name, ad)) in [("S", "S"), ("O", "OA"), ("C1", "C"), ("C2", "C")]
            .into_iter()
            .enumerate()
        {
            let line = pdbqt_atom_line(&r.pdbqt, 18 + i);
            assert!(
                line.starts_with("HETATM") && line.contains(" DMS A 401"),
                "{line}"
            );
            assert_eq!(line[12..16].trim(), name);
            assert_eq!(line[77..].trim(), ad, "{line}");
            assert_eq!(pdbqt_xyz(line), DMS_ROWS[i].1);
        }
        assert_eq!(r.prepared.atoms.len(), plain.prepared.atoms.len() + 4);
        assert_eq!(r.nonpolar_h_merged_count, plain.nonpolar_h_merged_count + 6);
        for (serial, want) in [
            (18, DMS_S_CHARGE),
            (19, DMS_O_CHARGE),
            (20, DMS_C_CHARGE),
            (21, DMS_C_CHARGE),
        ] {
            assert!(
                (pdbqt_charge(&r.pdbqt, serial) - want).abs() < 6e-4,
                "{serial}"
            );
        }
        assert!(
            (r.nonpolar_h_transferred_charge_e
                - plain.nonpolar_h_transferred_charge_e
                - 6.0 * DMS_H_CHARGE)
                .abs()
                < 1e-9
        );
        // CCD graph: S=O double, two S-C single; provenance and charge domain.
        assert!(r
            .fdmol
            .contains("bond 18 19 double aromatic=false rotatable=false"));
        assert!(r.fdmol.contains("bond 18 20 single") && r.fdmol.contains("bond 18 21 single"));
        assert!(r.fdmol.contains("retain-dms=dms-ccd-v1"));
        assert!(!r.fdmol.contains("dms-hydrogens="));
        assert!(r
            .pdbqt
            .contains("REMARK FerrumDock charge-domain native-gasteiger12-dms-approx-v1"));
        assert!(!r.pdbqt.contains("rdkit-gasteiger12-v1"));
        // Without an explicit DMS API the same bytes refuse (old policies).
        assert!(
            prepare_pdb_receptor(with_ions(&dms_text(20, 401, 4)).as_bytes(), &options).is_err()
        );
    }
    // ExplicitAll keeps the six modeled H as generated atoms (no source record).
    let explicit = dms_with(
        &dms_text(20, 401, 4),
        &NativeReceptorOptions {
            hydrogen_policy: HydrogenPolicy::ExplicitAll,
            ..Default::default()
        },
        DmsComposition::default(),
    )
    .unwrap();
    let g = &explicit.retained_dms_groups[0];
    assert_eq!(g.output_serials.len(), 10);
    assert!(g.source_hydrogens.is_empty());
}

#[test]
fn retained_dms_observed_hydrogens_are_receipted_with_actual_merge_and_charge() {
    let body = dms_text(20, 401, 10);
    let united = dms_ok(&body);
    let heavy = dms_ok(&dms_text(20, 401, 4));
    let g = &united.retained_dms_groups[0];
    assert_eq!(g.source_hydrogens.len(), 6);
    assert_eq!(g.output_serials, [18, 19, 20, 21]);
    for (k, h) in g.source_hydrogens.iter().enumerate() {
        assert_eq!(h.atom_name, DMS_ROWS[4 + k].0);
        assert_eq!(h.parent_atom_name, if k < 3 { "C1" } else { "C2" });
        assert_eq!(h.source_serial, 24 + k as i64);
        assert_eq!(h.source_formal_charge, None);
        let DmsDisposition::MergedIntoParent {
            parent_output_serial,
            transferred_charge_e,
        } = h.disposition
        else {
            panic!("united-atom policy merges every methyl H")
        };
        assert_eq!(parent_output_serial, if k < 3 { 20 } else { 21 });
        assert!((transferred_charge_e - DMS_H_CHARGE).abs() < 1e-12);
    }
    assert!(united.fdmol.contains("dms-hydrogens=observed-complete-v1"));
    // Heavy-atom output is the same whether the C-H were observed or modeled
    // under this symmetric geometry, but the receipts differ in provenance.
    assert_eq!(united.pdbqt.lines().count(), heavy.pdbqt.lines().count());
    // ExplicitAll retains observed H at their source coordinates, never regenerated.
    let explicit = dms_with(
        &body,
        &NativeReceptorOptions {
            hydrogen_policy: HydrogenPolicy::ExplicitAll,
            ..Default::default()
        },
        DmsComposition::default(),
    )
    .unwrap();
    let g = &explicit.retained_dms_groups[0];
    assert_eq!(g.output_serials.len(), 10);
    for h in &g.source_hydrogens {
        let DmsDisposition::Retained { output_serial } = h.disposition else {
            panic!("explicit-all retains H")
        };
        let i = DMS_ROWS
            .iter()
            .position(|(n, _)| *n == h.atom_name)
            .unwrap();
        assert_eq!(
            pdbqt_xyz(pdbqt_atom_line(&explicit.pdbqt, output_serial)),
            DMS_ROWS[i].1
        );
    }
    // Declared zero H charges are recorded; a nonzero one rejects.
    let zero = dms_text(20, 401, 10).replace(" H  \n", " H0+\n");
    assert!(zero.contains(" H0+\n"));
    let r = dms_ok(&zero);
    assert_eq!(
        r.retained_dms_groups[0].source_hydrogens[0].source_formal_charge,
        Some(0)
    );
    dms_policy(
        &dms_text(20, 401, 10).replace(" H  \n", " H1+\n"),
        "nonzero formal charge",
    );
}

#[test]
fn retained_dms_rejects_wrong_fields_partial_misbound_and_disordered_groups() {
    let swap_h = {
        let mut rows = dms_rows(10, [0.0; 3]);
        let (a, b) = (rows[4].1, rows[7].1);
        rows[4].1 = b;
        rows[7].1 = a;
        dms_from(&rows, 20, 401)
    };
    let edited = |n: usize, f: &dyn Fn(&mut DmsRows)| {
        let mut rows = dms_rows(n, [0.0; 3]);
        f(&mut rows);
        dms_from(&rows, 20, 401)
    };
    let heavy = dms_text(20, 401, 4);
    let dms_alt = || {
        let rows = dms_rows(4, [0.0; 3]);
        let mut text = hetatm(20, "S", 'A', "DMS", 'A', 401, rows[0].1, 1.0, "S", "");
        text.push_str(&dms_from(&rows[1..], 21, 401));
        text
    };
    let cases: Vec<(String, &str)> = vec![
        (dms_text(20, 401, 9), "no partial hydrogen set"),
        (dms_text(20, 401, 5), "no partial hydrogen set"),
        (dms_text(20, 401, 3), "residue key has 3 atom"),
        (swap_h, "outside the plausible"),
        (edited(10, &|r| r[9].0 = "H11".to_owned()), "duplicate atom"),
        (
            edited(10, &|r| r[9].0 = "HX".to_owned()),
            "unexpected atom name",
        ),
        (
            edited(10, &|r| r[4].1 = [20.0, 20.0, 20.0]),
            "outside the plausible",
        ),
        (
            edited(4, &|r| r[0].0 = "SD".to_owned()),
            "unexpected atom name",
        ),
        (
            heavy.replacen(" S  \n", " O  \n", 1),
            "must declare element S",
        ),
        (
            heavy.replacen(" O  \n", "    \n", 1),
            "must declare element O",
        ),
        (
            heavy.replacen(" O  \n", " O1+\n", 1),
            "nonzero formal charge",
        ),
        (
            heavy.replacen(" S  \n", " S1-\n", 1),
            "nonzero formal charge",
        ),
        (
            heavy.replacen("  1.00 20.00", "  0.50 20.00", 1),
            "occupancy",
        ),
        (dms_alt(), "alternate locations"),
        (
            format!(
                "{heavy}{}",
                hetatm(
                    40,
                    "O",
                    ' ',
                    "DMS",
                    'A',
                    401,
                    [30.0, 0.0, 0.0],
                    1.0,
                    "O",
                    ""
                )
            ),
            "atom record(s)",
        ),
    ];
    for (body, needle) in &cases {
        dms_policy(body, needle);
    }
    // Altloc stays ambiguous even when the polymer altloc is selected.
    dms_policy_with(
        &dms_alt(),
        "alternate locations",
        &NativeReceptorOptions {
            altloc: AltlocPolicy::Select('A'),
            ..Default::default()
        },
        DmsComposition::default(),
    );
}

#[test]
fn retained_dms_geometry_windows_and_contacts_fail_closed() {
    let moved = |name: &str, p: Xyz| {
        let mut rows = dms_rows(4, [0.0; 3]);
        rows.iter_mut().find(|(n, _)| n == name).unwrap().1 = p;
        dms_from(&rows, 20, 401)
    };
    dms_policy(&moved("O", [12.800, 0.500, 1.000]), "S-O distance");
    dms_policy(&moved("C1", [10.4, 1.2, 2.0]), "S-C1 distance");
    // Swapped O/C labels (long S=O, short S-C) reject on bond length.
    let mut swapped = dms_rows(4, [0.0; 3]);
    swapped[1].1 = DMS_ROWS[2].1;
    swapped[2].1 = DMS_ROWS[1].1;
    dms_policy(&dms_from(&swapped, 20, 401), "distance");
    // Planar sulfur (both C and O in one plane at 120 deg) rejects on angle.
    let mut flat = dms_rows(4, [0.0; 3]);
    flat[2].1 = [11.0 - 0.9, 0.5 + 1.5588, 1.0];
    flat[3].1 = [11.0 - 0.9, 0.5 - 1.5588, 1.0];
    dms_policy(&dms_from(&flat, 20, 401), "angle");
    // A second DMS overlapping the first is a covalent-range contact.
    let overlap = format!(
        "{}{}",
        dms_text(20, 401, 4),
        dms_from(&dms_rows(4, [0.0, 0.0, 1.0]), 30, 402)
    );
    dms_policy(&overlap, "covalent-range contact");
    // Polymer heavy atom within covalent range of S.
    let clash = format!(
        "{}HETATM   99  O   HOH A 999      11.000   0.500   3.000  1.00 20.00           O\n",
        dms_text(20, 401, 4)
    );
    dms_policy(&clash, "covalent-range contact");
    // Metal near O, and near S (both possible coordinating sites), by distance
    // only and also when the metal is an admitted fixed ion.
    let zn = |p: Xyz| hetatm(60, "ZN", ' ', "ZN", 'A', 501, p, 1.0, "ZN", "2+");
    for (label, site) in [("O", [15.1, 0.5, 1.0]), ("S", [11.0, -2.4, 1.0])] {
        let body = format!("{}{}", dms_text(20, 401, 4), zn(site));
        dms_policy(&body, "metal coordination");
        let ions = NativeReceptorOptions {
            fixed_ions: FixedIonPolicy::ZincPdbHetatm,
            ..Default::default()
        };
        dms_policy_with(
            &body,
            "metal coordination",
            &ions,
            DmsComposition::default(),
        );
        let msg = match dms_with(&body, &ions, DmsComposition::default()) {
            Err(NativeReceptorError::Policy(m)) => m,
            other => panic!("{other:?}"),
        };
        assert!(msg.contains(&format!("{label} lies")), "{label}: {msg}");
    }
    // A distant admitted fixed zinc composes.
    let far_zn = format!("{}{}", dms_text(20, 401, 4), zn([11.0, -9.0, 1.0]));
    let r = dms_with(
        &far_zn,
        &NativeReceptorOptions {
            fixed_ions: FixedIonPolicy::ZincPdbHetatm,
            ..Default::default()
        },
        DmsComposition::default(),
    )
    .unwrap();
    assert_eq!((r.fixed_ions.len(), r.retained_dms_groups.len()), (1, 1));
    // Unknown neighbouring HETATM keeps the existing refusal.
    let hem = format!(
        "{}{}",
        dms_text(20, 401, 4),
        hetatm(
            60,
            "FE",
            ' ',
            "HEM",
            'A',
            600,
            [11.0, 8.0, 1.0],
            1.0,
            "FE",
            ""
        )
    );
    dms_policy(&hem, "unsupported HETATM HEM");
}

#[test]
fn retained_dms_conect_and_link_must_be_exact_internal_and_reciprocal() {
    let heavy = dms_text(20, 401, 4);
    let both = [
        conect_line(20, &[21, 22, 23]),
        conect_line(21, &[20]),
        conect_line(22, &[20]),
        conect_line(23, &[20]),
    ]
    .concat();
    // Exact reciprocal CONECT is accepted (heavy-only and observed-H).
    dms_ok(&format!("{heavy}{both}"));
    let all = dms_text(20, 401, 10);
    let all_conect = [
        conect_line(20, &[21, 22, 23]),
        conect_line(21, &[20]),
        conect_line(22, &[20, 24, 25, 26]),
        conect_line(23, &[20, 27, 28, 29]),
        conect_line(24, &[22]),
        conect_line(25, &[22]),
        conect_line(26, &[22]),
        conect_line(27, &[23]),
        conect_line(28, &[23]),
        conect_line(29, &[23]),
    ]
    .concat();
    dms_ok(&format!("{all}{all_conect}"));
    let cases = [
        // One-directional declaration.
        (
            format!("{heavy}{}", conect_line(20, &[21, 22, 23])),
            "from both atoms",
        ),
        // Partial bond set.
        (
            format!(
                "{heavy}{}{}",
                conect_line(20, &[21]),
                conect_line(21, &[20])
            ),
            "part of the CCD bond set",
        ),
        // Non-CCD pair (O-C1) and an external partner.
        (
            format!(
                "{heavy}{}{}",
                conect_line(21, &[22]),
                conect_line(22, &[21])
            ),
            "not a DMS CCD bond",
        ),
        (
            format!("{heavy}{}", conect_line(20, &[1])),
            "links this group to another atom",
        ),
        // Partial hydrogen bond set.
        (
            format!(
                "{all}{both}{}{}",
                conect_line(22, &[24]),
                conect_line(24, &[22])
            ),
            "part of the CCD hydrogen bond set",
        ),
    ];
    for (body, needle) in &cases {
        dms_policy(body, needle);
    }
    for link in [
        link_record("LINK", ("ZN", "ZN", 'A', 501), ("O", "DMS", 'A', 401)),
        link_record("LINK", ("O", "DMS", 'A', 401), ("OG", "SER", 'A', 2)),
        link_record("SLTBRG", ("S", "DMS", 'A', 401), ("OG", "SER", 'A', 2)),
    ] {
        dms_policy(&format!("{link}{heavy}"), "LINK/SLTBRG");
    }
}

#[test]
fn retained_dms_scope_is_vina_vinardo_pdb_retention_only() {
    let body = dms_text(20, 401, 4);
    for (profile, n) in [
        (NativeProfile::Ad4, "vina and vinardo"),
        (NativeProfile::FerrumS0, "vina and vinardo"),
    ] {
        dms_policy_with(
            &body,
            n,
            &NativeReceptorOptions {
                profile,
                ..Default::default()
            },
            DmsComposition::default(),
        );
    }
    dms_policy_with(
        &body,
        "--drop-hetero",
        &NativeReceptorOptions {
            hetero: HeteroPolicy::DropSelected,
            ..Default::default()
        },
        DmsComposition::default(),
    );
    // Older APIs and the typed lane keep refusing DMS.
    let pdb = with_ions(&body);
    let options = NativeReceptorOptions::default();
    for result in [
        prepare_pdb_receptor(pdb.as_bytes(), &options).map(|_| ()),
        prepare_pdb_receptor_retaining_solvent(pdb.as_bytes(), &options).map(|_| ()),
        prepare_pdb_receptor_retaining_sulfate(pdb.as_bytes(), &options).map(|_| ()),
        prepare_pdb_receptor_retaining_solvent_and_sulfate(pdb.as_bytes(), &options).map(|_| ()),
        prepare_pdb_receptor_typed(pdb.as_bytes(), &options).map(|_| ()),
    ] {
        assert!(
            matches!(result, Err(NativeReceptorError::Policy(m)) if m.contains("unsupported HETATM DMS")),
        );
    }
    // Sulfate and chloride are not mapped to DMS.
    dms_policy(&sulfate_text(20, 301, SULFATE_AT), "unsupported HETATM SO4");
}

#[test]
fn retained_dms_composes_with_edo_gol_sulfate_and_fixed_ions_without_moving_old_bytes() {
    let shift = [0.0, 8.0, 0.0];
    let dms = dms_from(&dms_rows(10, shift), 70, 401);
    let body = format!(
        "{}{}{dms}{}",
        pocket_solvent(),
        sulfate_text(50, 301, [11.0, -6.0, 1.0]),
        hetatm(
            90,
            "ZN",
            ' ',
            "ZN",
            'A',
            501,
            [20.0, -9.0, 1.0],
            1.0,
            "ZN",
            "2+"
        )
    );
    let options = NativeReceptorOptions {
        fixed_ions: FixedIonPolicy::ZincPdbHetatm,
        ..Default::default()
    };
    let all = DmsComposition {
        solvent: true,
        sulfate: true,
    };
    let r = dms_with(&body, &options, all).unwrap();
    assert_eq!(r.retained_solvent_groups.len(), 2);
    assert_eq!(r.retained_sulfate_groups.len(), 1);
    assert_eq!(r.retained_dms_groups.len(), 1);
    assert_eq!(r.fixed_ions.len(), 1);
    assert_eq!(r.retained_dms_groups[0].source_hydrogens.len(), 6);
    for token in [
        "retain-solvent=edo-gol-ccd-v1",
        "retain-sulfate=so4-ccd-v1",
        "retain-dms=dms-ccd-v1",
        "dms-hydrogens=observed-complete-v1",
        "fixed-ions=zn-pdb-hetatm-v1",
    ] {
        assert!(r.fdmol.contains(token), "{token}");
    }
    assert!(!r.fdmol.contains("solvent-hydrogens="));
    // Each family only when enabled: EDO/GOL and SO4 still refuse without it.
    dms_policy_with(
        &body,
        "unsupported HETATM",
        &options,
        DmsComposition::default(),
    );
    dms_policy_with(
        &body,
        "unsupported HETATM",
        &options,
        DmsComposition {
            solvent: true,
            sulfate: false,
        },
    );
    // Old entry points are unchanged: no DMS, identical bytes through the DMS API.
    let no_dms = format!(
        "{}{}",
        pocket_solvent(),
        sulfate_text(50, 301, [11.0, -6.0, 1.0])
    );
    let old = prepare_pdb_receptor_retaining_solvent_and_sulfate(
        with_ions(&no_dms).as_bytes(),
        &NativeReceptorOptions::default(),
    )
    .unwrap();
    let via_dms = dms_with(&no_dms, &NativeReceptorOptions::default(), all).unwrap();
    assert_eq!((&old.pdbqt, &old.fdmol), (&via_dms.pdbqt, &via_dms.fdmol));
}

const EXPLICIT_DMS_PDBQT: &str = "\
HETATM   18  S   DMS A 401      11.000   0.500   1.000  1.00  0.00    +0.015 S\x20
HETATM   19  O   DMS A 401      12.500   0.500   1.000  1.00  0.00    -0.260 OA
HETATM   20  C1  DMS A 401      10.474   1.570   2.348  1.00  0.00    +0.123 C\x20
HETATM   21  C2  DMS A 401      10.474   1.570  -0.348  1.00  0.00    +0.123 C\x20
";
const EXPLICIT_DMS_FDMOL: &str = "\
bond 18 19 double aromatic=false rotatable=false
bond 18 20 single aromatic=false rotatable=false
bond 18 21 single aromatic=false rotatable=false
";

fn explicit_dms_receptor(
    plain: &fd_chem::native_receptor::PreparedReceptor,
) -> fd_chem::PreparedMolecule {
    let pdbqt = format!("{}{EXPLICIT_DMS_PDBQT}", plain.pdbqt);
    let mut fdmol: Vec<String> = plain
        .fdmol
        .lines()
        .map(|l| {
            if l.starts_with("input_sha256 ") {
                format!("input_sha256 {}", sha256_hex(pdbqt.as_bytes()))
            } else {
                l.to_owned()
            }
        })
        .collect();
    fdmol.extend(EXPLICIT_DMS_FDMOL.lines().map(str::to_owned));
    fd_chem::prepare_molecule(&(fdmol.join("\n") + "\n"), &pdbqt).unwrap()
}

#[test]
fn retained_dms_scores_identically_to_explicit_fixture_direct_and_grid_for_vina_and_vinardo() {
    use fd_scoring::{ReceptorGrid, ScoringProfileId, SearchBox, VinaPairScorer};
    let ligand = probe_ligand();
    let search_box = SearchBox::new(
        fd_core::Vec3::new(9.0, 0.0, 1.0),
        fd_core::Vec3::new(14.0, 14.0, 14.0),
    )
    .unwrap();
    for (native, profile) in [
        (NativeProfile::Vina, ScoringProfileId::Vina),
        (NativeProfile::Vinardo, ScoringProfileId::Vinardo),
    ] {
        let options = NativeReceptorOptions {
            profile: native,
            ..Default::default()
        };
        let plain = prepare_pdb_receptor(with_ions("").as_bytes(), &options).unwrap();
        let fixture = explicit_dms_receptor(&plain);
        let eval = |receptor: &fd_chem::PreparedMolecule| {
            let system = fd_chem::build_molecular_system_with_profile(
                receptor,
                &ligand,
                search_box,
                VinaPairScorer::for_profile(profile),
                profile,
            )
            .unwrap();
            let pose = fd_core::Pose::identity(ligand.active_torsion_count);
            let grid = ReceptorGrid::build(
                &system,
                &receptor.provenance.input_sha256,
                &receptor.provenance.typing_policy,
                0.5,
            )
            .unwrap();
            let direct = system
                .evaluate_direct(&pose)
                .unwrap()
                .breakdown
                .intermolecular;
            let gridded = system
                .evaluate_grid(&grid, &pose)
                .unwrap()
                .breakdown
                .intermolecular;
            (direct, gridded)
        };
        let (fd, fg) = eval(&fixture);
        let (pd, pg) = eval(&plain.prepared);
        // Heavy-only and observed-hydrogen retention type identically.
        for n in [4, 10] {
            let r = dms_with(&dms_text(20, 401, n), &options, DmsComposition::default()).unwrap();
            let (rd, rg) = eval(&r.prepared);
            assert!([fd, fg, rd, rg, pd, pg].iter().all(|v| v.is_finite()));
            assert_eq!(fd.to_bits(), rd.to_bits(), "{profile:?} direct n={n}");
            assert_eq!(fg.to_bits(), rg.to_bits(), "{profile:?} grid n={n}");
            assert!((rd - pd).abs() > 1e-3, "{profile:?}: {rd} vs {pd}");
            assert!((rd - rg).abs() < 0.05, "{profile:?}: {rd} vs {rg}");
        }
    }
}

#[test]
fn retained_dms_artifacts_are_refused_by_ad4_and_ferrum_even_when_markers_are_stripped() {
    let lig = load_prepared_molecule(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes/3ptb/ligand.fdmol"),
    )
    .unwrap();
    let rec = dms_ok(&dms_text(20, 401, 4));
    let dir = std::env::temp_dir().join(format!("fd-ws29d-dms-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("receptor.pdbqt"), &rec.pdbqt).unwrap();
    fs::write(dir.join("receptor.fdmol"), &rec.fdmol).unwrap();
    let loaded = load_prepared_molecule(&dir.join("receptor.fdmol")).unwrap();
    let _ = fs::remove_dir_all(&dir);
    let mut stripped = loaded.clone();
    stripped.remarks.retain(|r| !r.contains("charge-domain"));
    let mut marker_only = loaded.clone();
    marker_only.provenance.preparation_tool = "external".to_owned();
    marker_only.provenance.preparation_options.clear();
    for molecule in [&rec.prepared, &loaded, &stripped, &marker_only] {
        assert!(
            matches!(
                fd_chem::ad4::validate_prepared_charge_domain(molecule),
                Err(fd_core::EvalError::InvalidInput(m)) if m.contains("fixed-DMS")
            ),
            "{:?}",
            molecule.provenance
        );
        assert!(fd_chem::ad4::PreparedAd4::new(molecule, &lig).is_err());
        assert!(matches!(
            fd_chem::ferrum::PreparedFerrum::new(molecule, &lig),
            Err(fd_core::EvalError::InvalidInput(m)) if m.contains("fixed-DMS")
        ));
    }
    // Ordinary, EDO/GOL and sulfate artifacts keep their own verdicts.
    let plain =
        prepare_pdb_receptor(with_ions("").as_bytes(), &NativeReceptorOptions::default()).unwrap();
    fd_chem::ad4::validate_prepared_charge_domain(&plain.prepared).unwrap();
    let edo = retain(&pocket_solvent()).unwrap();
    fd_chem::ad4::validate_prepared_charge_domain(&edo.prepared).unwrap();
    let so4 = sulfate_ok(&sulfate_text(20, 301, SULFATE_AT));
    assert!(matches!(
        fd_chem::ad4::validate_prepared_charge_domain(&so4.prepared),
        Err(fd_core::EvalError::InvalidInput(m)) if m.contains("fixed-sulfate")
    ));
}

// ---- modelled single GOL hydroxyl hydrogen (#214 P1) -----------------------

/// Clear of the mini protein (> 2 A from every heavy atom) unlike the pocket GOL.
const MODEL_GOL_SHIFT: Xyz = [2.0, -7.0, 0.5];

fn model_gol() -> Named {
    observed_group("GOL", 202, &shifted(&GOL_XYZ, MODEL_GOL_SHIFT))
}

fn gol_model(
    body: &str,
) -> Result<fd_chem::native_receptor::ModeledGolOhReceptor, NativeReceptorError> {
    gol_model_with(body, &NativeReceptorOptions::default())
}

fn gol_model_with(
    body: &str,
    options: &NativeReceptorOptions,
) -> Result<fd_chem::native_receptor::ModeledGolOhReceptor, NativeReceptorError> {
    prepare_pdb_receptor_retaining_solvent_modeling_gol_oh(with_ions(body).as_bytes(), options)
}

fn gol_model_policy(body: &str, needle: &str) {
    match gol_model(body) {
        Err(NativeReceptorError::Policy(m)) => {
            assert!(m.contains(needle), "{m:?} lacks {needle:?}")
        }
        other => panic!("expected Policy error containing {needle:?}, got {other:?}"),
    }
}

/// Observed GOL 202 (polar H torsions moved) without the named atoms; returns
/// the text and name -> serial.
fn gol_without(
    absent: &[&str],
    tweak: impl FnOnce(&mut Named),
) -> (String, std::collections::BTreeMap<String, u32>) {
    let mut gol = model_gol();
    rotate_h(&mut gol, "HO2", "O2", "C2", 120.0);
    rotate_h(&mut gol, "HO1", "O1", "C1", 200.0);
    tweak(&mut gol);
    let order: Vec<usize> = (0..gol.len())
        .filter(|&i| !absent.contains(&gol[i].0.as_str()))
        .collect();
    observed_text("GOL", 40, 202, &gol, &order)
}

fn gol_conect(s: &std::collections::BTreeMap<String, u32>, pairs: &[(&str, &str)]) -> String {
    let mut out = String::new();
    for (a, b) in pairs {
        writeln!(out, "CONECT{:>5}{:>5}", s[*a], s[*b]).unwrap();
        writeln!(out, "CONECT{:>5}{:>5}", s[*b], s[*a]).unwrap();
    }
    out
}

const GOL_HEAVY_BONDS: [(&str, &str); 5] = [
    ("C1", "O1"),
    ("C1", "C2"),
    ("C2", "O2"),
    ("C2", "C3"),
    ("C3", "O3"),
];
const GOL_OBSERVED_H_NO_HO3: [(&str, &str); 7] = [
    ("C1", "H11"),
    ("C1", "H12"),
    ("O1", "HO1"),
    ("C2", "H2"),
    ("O2", "HO2"),
    ("C3", "H31"),
    ("C3", "H32"),
];

#[test]
fn modeled_gol_oh_supplements_one_hydroxyl_with_mixed_receipts_and_exact_mapping() {
    use fd_chem::native_receptor::MODELED_GOL_OH_POLICY;
    for (absent, parent) in [("HO1", "O1"), ("HO2", "O2"), ("HO3", "O3")] {
        let (text, s) = gol_without(&[absent], |_| {});
        // The base API and the strict default still refuse the partial group.
        retain_policy(&text, "no partial hydrogen set");
        assert!(matches!(
            prepare_pdb_receptor(
                with_ions(&text).as_bytes(),
                &NativeReceptorOptions::default()
            ),
            Err(NativeReceptorError::Policy(_))
        ));
        let out = gol_model(&text).unwrap();
        let (r, m) = (&out.receptor, &out.modeled_hydrogens);
        let heavy_only = retain(&retained_text(
            "GOL",
            40,
            202,
            &shifted(&GOL_XYZ, MODEL_GOL_SHIFT),
        ))
        .unwrap();
        assert_eq!(r.prepared.atoms.len(), heavy_only.prepared.atoms.len());
        assert_eq!(m.len(), 1, "{absent}");
        assert_eq!(
            (m[0].atom_name.as_str(), m[0].parent_atom_name.as_str()),
            (absent, parent)
        );
        assert_eq!(
            (m[0].chain, m[0].residue_seq, m[0].policy),
            ('A', 202, MODELED_GOL_OH_POLICY)
        );
        assert_eq!(
            pdbqt_atom_line(&r.pdbqt, m[0].output_serial)[12..16].trim(),
            absent
        );
        assert_eq!(
            pdbqt_atom_line(&r.pdbqt, m[0].parent_output_serial)[12..16].trim(),
            parent
        );
        // Modelled position equals the deterministic heavy-only placement.
        let want = pdbqt_xyz(pdbqt_atom_line(&heavy_only.pdbqt, m[0].output_serial));
        assert_eq!(
            pdbqt_xyz(pdbqt_atom_line(&r.pdbqt, m[0].output_serial)),
            want
        );
        // Receipts: seven observed H (no modelled one), no source record for it.
        let g = &r.retained_solvent_groups[0];
        let names: Vec<&str> = g
            .source_hydrogens
            .iter()
            .map(|h| h.atom_name.as_str())
            .collect();
        assert_eq!(names.len(), 7);
        assert!(!names.contains(&absent));
        assert!(g.output_serials.contains(&m[0].output_serial));
        assert_eq!(g.atom_names, ["C1", "O1", "C2", "O2", "C3", "O3"]);
        assert_eq!(g.source_serials.len(), 6);
        for h in &g.source_hydrogens {
            assert_eq!(h.source_serial, i64::from(s[&h.atom_name]));
        }
        // Mixed provenance: never labelled observed-complete.
        let opts = &r.prepared.provenance.preparation_options;
        assert!(opts.contains("retain-solvent=edo-gol-ccd-v1"), "{opts}");
        assert!(
            opts.contains("solvent-hydrogens=observed-with-modeled-gol-oh-v1"),
            "{opts}"
        );
        assert!(!opts.contains("observed-complete"), "{opts}");
        // Observed heavy and H coordinates are untouched (explicit lane).
        let ex_out = gol_model_with(&text, &EXPLICIT_ALL).unwrap();
        let ex = &ex_out.receptor;
        let hs = &ex.retained_solvent_groups[0].source_hydrogens;
        for h in hs {
            let SolventSourceHydrogenDisposition::Retained { output_serial } = h.disposition else {
                panic!("explicit-all must retain every observed H");
            };
            let mut want = model_gol();
            rotate_h(&mut want, "HO2", "O2", "C2", 120.0);
            rotate_h(&mut want, "HO1", "O1", "C1", 200.0);
            assert_eq!(
                pdbqt_xyz(pdbqt_atom_line(&ex.pdbqt, output_serial)),
                at(&want, &h.atom_name),
                "{}",
                h.atom_name
            );
        }
        assert_eq!(ex_out.modeled_hydrogens.len(), 1);
        // Vinardo composes; charge/provenance is the ordinary retained one.
        let vinardo = NativeReceptorOptions {
            profile: NativeProfile::Vinardo,
            ..Default::default()
        };
        assert_eq!(
            gol_model_with(&text, &vinardo)
                .unwrap()
                .modeled_hydrogens
                .len(),
            1
        );
    }
}

#[test]
fn modeled_gol_oh_leaves_ordinary_complete_and_heavy_only_artifacts_byte_identical() {
    let same = |a: &fd_chem::native_receptor::PreparedReceptor,
                b: &fd_chem::native_receptor::PreparedReceptor| {
        assert_eq!(a.pdbqt, b.pdbqt);
        assert_eq!(a.fdmol, b.fdmol);
        assert_eq!(a.retained_solvent_groups, b.retained_solvent_groups);
    };
    let same = |a: &fd_chem::native_receptor::ModeledGolOhReceptor,
                b: &fd_chem::native_receptor::PreparedReceptor| {
        assert!(a.modeled_hydrogens.is_empty());
        same(&a.receptor, b);
    };
    // Truly ordinary PDB, pocket EDO+GOL heavy-only, complete observed GOL.
    same(&gol_model("").unwrap(), &retain("").unwrap());
    let pocket = pocket_solvent();
    same(&gol_model(&pocket).unwrap(), &retain(&pocket).unwrap());
    let (full, _) = gol_without(&[], |_| {});
    same(&gol_model(&full).unwrap(), &retain(&full).unwrap());
    assert!(gol_model(&full)
        .unwrap()
        .receptor
        .prepared
        .provenance
        .preparation_options
        .contains("observed-complete-v1"));
    // Existing lanes (omission/DMS/sulfate/fixed ions) are still the old code.
    let plain =
        prepare_pdb_receptor(with_ions("").as_bytes(), &NativeReceptorOptions::default()).unwrap();
    assert_eq!(gol_model("").unwrap().receptor.pdbqt, plain.pdbqt);
}

#[test]
fn modeled_gol_oh_accepts_only_absent_or_reciprocal_ccd_conect() {
    let (text, s) = gol_without(&["HO3"], |_| {});
    let heavy = gol_conect(&s, &GOL_HEAVY_BONDS);
    let all = format!("{heavy}{}", gol_conect(&s, &GOL_OBSERVED_H_NO_HO3));
    assert!(gol_model(&text).is_ok());
    assert!(gol_model(&format!("{text}{heavy}")).is_ok());
    assert!(gol_model(&format!("{text}{all}")).is_ok());
    let one_way = |pairs: &[(&str, &str)]| -> String {
        let mut out = String::new();
        for (a, b) in pairs {
            writeln!(out, "CONECT{:>5}{:>5}", s[*a], s[*b]).unwrap();
        }
        out
    };
    gol_model_policy(
        &format!("{text}{}", one_way(&GOL_HEAVY_BONDS)),
        "not declared reciprocally",
    );
    gol_model_policy(
        &format!("{text}{heavy}{}", one_way(&GOL_OBSERVED_H_NO_HO3)),
        "not declared reciprocally",
    );
    // Partial observed-H declaration, H-only, wrong pair, repeated, external.
    gol_model_policy(
        &format!(
            "{text}{heavy}{}",
            gol_conect(&s, &GOL_OBSERVED_H_NO_HO3[..6])
        ),
        "only part of the CCD hydrogen bond set",
    );
    gol_model_policy(
        &format!("{text}{}", gol_conect(&s, &GOL_OBSERVED_H_NO_HO3)),
        "only part of the CCD bond set",
    );
    gol_model_policy(
        &format!("{text}{all}{}", gol_conect(&s, &[("O1", "HO2")])),
        "not a GOL CCD bond",
    );
    gol_model_policy(
        &format!("{text}{all}CONECT{:>5}{:>5}\n", s["O1"], s["HO1"]),
        "repeated",
    );
    gol_model_policy(
        &format!("{text}{all}CONECT{:>5}{:>5}\n", s["HO1"], 2),
        "another atom",
    );
    // A CONECT pointing at the absent hydroxyl H has no record to bind to.
    gol_model_policy(
        &format!(
            "{text}{heavy}CONECT{:>5}{:>5}\nCONECT{:>5}{:>5}\n",
            s["O3"], 999, 999, s["O3"]
        ),
        "another atom",
    );
}

#[test]
fn modeled_gol_oh_refuses_everything_but_one_missing_hydroxyl_hydrogen() {
    // C-bound H missing, two missing, hydroxyl plus C-bound, heavy missing.
    for absent in [
        vec!["H2"],
        vec!["H11"],
        vec!["H32"],
        vec!["HO1", "HO2"],
        vec!["HO3", "H2"],
        vec!["HO1", "HO2", "HO3"],
        vec!["O3"],
        vec!["C2"],
        vec!["O1", "HO3"],
    ] {
        let (text, _) = gol_without(&absent, |_| {});
        gol_model_policy(&text, "GOL");
    }
    gol_model_policy(&gol_without(&["H2"], |_| {}).0, "C-bound");
    // Duplicate H, unknown name, wrong element, EDO partial is not modelled.
    let (mut dup, _) = gol_without(&["HO3"], |_| {});
    dup.push_str(&hetatm(
        60, "HO1", ' ', "GOL", 'A', 202, [0.0; 3], 1.0, "H", "",
    ));
    gol_model_policy(&dup, "duplicate atom HO1");
    let (mut unknown, _) = gol_without(&["HO3"], |_| {});
    unknown.push_str(&hetatm(
        60, "HX", ' ', "GOL", 'A', 202, [0.0; 3], 1.0, "H", "",
    ));
    gol_model_policy(&unknown, "unexpected atom name");
    let mut edo = observed_edo();
    edo.retain(|(n, _)| n != "HO2");
    let order: Vec<usize> = (0..edo.len()).collect();
    gol_model_policy(&observed_text("EDO", 20, 201, &edo, &order).0, "EDO");
    // Column-exact element/geometry faults are in the discriminating test below.
    let (t, _) = gol_without(&["HO3"], |g| set(g, "HO1", at(g, "O1")));
    gol_model_policy(&t, "lies 0.000 A from its parent O1");
    // Contradictory observed H geometry (H sent to the far side of a heavy atom).
    let (t, _) = gol_without(&["HO3"], |g| {
        let o = at(g, "O2");
        set(g, "HO2", [o[0] + 3.0, o[1], o[2]]);
    });
    gol_model_policy(&t, "hydrogen HO2");
    // LINK on the group, and a non-modelled opt-out stays strict.
    let (t, _) = gol_without(&["HO3"], |_| {});
    let link = link_record(
        "LINK        ",
        ("O3", "GOL", 'A', 202),
        ("OG", "SER", 'A', 2),
    );
    gol_model_policy(&format!("{link}{t}"), "LINK/SLTBRG");
    // Unsupported scope: AD4/Ferrum profiles and --drop-hetero fail closed.
    for profile in [NativeProfile::Ad4, NativeProfile::FerrumS0] {
        let opts = NativeReceptorOptions {
            profile,
            ..Default::default()
        };
        assert!(matches!(
            gol_model_with(&t, &opts),
            Err(NativeReceptorError::Policy(_))
        ));
    }
    let drop = NativeReceptorOptions {
        hetero: HeteroPolicy::DropSelected,
        ..Default::default()
    };
    assert!(matches!(
        gol_model_with(&t, &drop),
        Err(NativeReceptorError::Policy(_))
    ));
}

/// Replace `new` at 0-based byte columns `cols` of the GOL record named `atom`,
/// asserting the old content so a misplaced column cannot pass silently.
fn edit_gol_column(
    text: &str,
    atom: &str,
    cols: std::ops::Range<usize>,
    old: &str,
    new: &str,
) -> String {
    assert_eq!(old.len(), new.len());
    let mut hit = 0;
    let out: String = text
        .split_inclusive('\n')
        .map(|l| {
            if l.starts_with("HETATM") && l[12..16].trim() == atom && &l[17..20] == "GOL" {
                hit += 1;
                assert_eq!(&l[cols.clone()], old, "{atom} cols {cols:?} in {l:?}");
                format!("{}{new}{}", &l[..cols.start], &l[cols.end..])
            } else {
                l.to_owned()
            }
        })
        .collect();
    assert_eq!(hit, 1, "{atom}");
    assert_ne!(out, text);
    out
}

fn gol_model_policy_exact(body: &str, needle: &str, not: &[&str]) {
    match gol_model(body) {
        Err(NativeReceptorError::Policy(m)) => {
            assert!(m.contains(needle), "{m:?} lacks {needle:?}");
            for n in not {
                assert!(!m.contains(n), "{m:?} wrongly contains {n:?}");
            }
        }
        other => panic!(
            "expected Policy error containing {needle:?}, got {:?}",
            other.map(|_| ())
        ),
    }
}

#[test]
fn modeled_gol_oh_refuses_columnar_source_faults_at_their_specific_gate() {
    let (text, _) = gol_without(&["HO3"], |_| {});
    // Altloc is column 17 (index 16); atom name is columns 13-16.
    for atom in ["HO1", "H2", "O2", "C1"] {
        let t = edit_gol_column(&text, atom, 16..17, " ", "A");
        gol_model_policy_exact(&t, "alternate locations", &["unexpected atom name"]);
    }
    // Formal charge is columns 79-80 (index 78..80), observed H and heavy.
    for (atom, el) in [("HO1", "H"), ("H11", "H"), ("O3", "O"), ("C3", "C")] {
        let t = edit_gol_column(
            &text,
            atom,
            76..80,
            &format!(" {el}  "),
            &format!(" {el}1+"),
        );
        gol_model_policy_exact(&t, "nonzero formal charge", &[]);
    }
    // Occupancy is columns 55-60 (index 54..60).
    for atom in ["HO2", "H32", "O1", "C2"] {
        let t = edit_gol_column(&text, atom, 54..60, "  1.00", "  0.50");
        gol_model_policy_exact(&t, "occupancy must be exactly 1.00", &[]);
    }
    // Declared element is columns 77-78 (index 76..78).
    let t = edit_gol_column(&text, "HO1", 76..78, " H", " O");
    gol_model_policy_exact(&t, "must declare element H", &[]);
    // Missing and extra records.
    gol_model_policy_exact(
        &gol_without(&["HO3", "HO2"], |_| {}).0,
        "residue key has 12",
        &[],
    );
    gol_model_policy_exact(
        &gol_without(&["O3"], |_| {}).0,
        "heavy-atom set is incomplete",
        &[],
    );
    gol_model_policy_exact(&gol_without(&["H2"], |_| {}).0, "C-bound", &[]);
    let mut extra = text.clone();
    extra.push_str(&hetatm(
        60, "HX", ' ', "GOL", 'A', 202, [0.0; 3], 1.0, "H", "",
    ));
    gol_model_policy_exact(&extra, "unexpected atom name", &[]);
    let mut extra = text.clone();
    extra.push_str(&hetatm(
        60, "O2", ' ', "GOL", 'A', 202, [0.0; 3], 1.0, "O", "",
    ));
    gol_model_policy_exact(&extra, "duplicate atom O2", &[]);
    // An observed H too close to a non-parent heavy atom (0.97 A from O1 toward O2).
    let (t, _) = gol_without(&["HO3"], |g| {
        let (o1, o2) = (at(g, "O1"), at(g, "O2"));
        let d = [o2[0] - o1[0], o2[1] - o1[1], o2[2] - o1[2]];
        let n = (d.iter().map(|v| v * v).sum::<f64>()).sqrt();
        set(g, "HO1", [0, 1, 2].map(|i| o1[i] + d[i] / n * 0.97));
    });
    gol_model_policy_exact(&t, "not clearly bonded", &[]);
}

/// Rodrigues rotation of `p` about the axis through the origin.
fn rot_about(p: Xyz, axis: Xyz, ang: f64) -> Xyz {
    let n = (axis.iter().map(|v| v * v).sum::<f64>()).sqrt();
    let k = axis.map(|v| v / n);
    let (c, s) = (ang.cos(), ang.sin());
    let kxp = [
        k[1] * p[2] - k[2] * p[1],
        k[2] * p[0] - k[0] * p[2],
        k[0] * p[1] - k[1] * p[0],
    ];
    let kdp = k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
    [0, 1, 2].map(|i| p[i] * c + kxp[i] * s + k[i] * kdp * (1.0 - c))
}

#[test]
fn modeled_gol_oh_refuses_a_new_hydrogen_closer_than_one_angstrom_to_another_hydrogen() {
    let (text, _) = gol_without(&["HO3"], |_| {});
    let base = gol_model(&text).unwrap();
    let ho3 = pdbqt_xyz(pdbqt_atom_line(
        &base.receptor.pdbqt,
        base.modeled_hydrogens[0].output_serial,
    ));
    let o3 = at(&model_gol(), "O3");
    let u = {
        let d = [ho3[0] - o3[0], ho3[1] - o3[1], ho3[2] - o3[2]];
        let n = (d.iter().map(|v| v * v).sum::<f64>()).sqrt();
        d.map(|v| v / n)
    };
    // Observed EDO whose HO1 sits `gap` A beyond the modelled H along O3->H and
    // whose O1 continues another ~0.97 A in that direction (so the O stays
    // >= 1.5 A from the modelled H). The rest of the EDO is spun to be clear.
    let edo_with_clash = |gap: f64, spin: f64| -> String {
        let mut edo = observed_edo();
        rotate_h(&mut edo, "HO1", "O1", "C1", 120.0);
        rotate_h(&mut edo, "HO2", "O2", "C2", 240.0);
        let (o1, h1) = (at(&edo, "O1"), at(&edo, "HO1"));
        let v = [h1[0] - o1[0], h1[1] - o1[1], h1[2] - o1[2]];
        // Rotate the whole EDO so that O1->HO1 points along -u, then spin.
        let n = (v.iter().map(|x| x * x).sum::<f64>()).sqrt();
        let from = v.map(|x| x / n);
        let to = u.map(|x| -x);
        let axis = [
            from[1] * to[2] - from[2] * to[1],
            from[2] * to[0] - from[0] * to[2],
            from[0] * to[1] - from[1] * to[0],
        ];
        let dotv: f64 = (0..3).map(|i| from[i] * to[i]).sum();
        let ang = dotv.clamp(-1.0, 1.0).acos();
        let o_target = [0, 1, 2].map(|i| ho3[i] + u[i] * (gap + n));
        for (_, p) in edo.iter_mut() {
            let rel = [p[0] - o1[0], p[1] - o1[1], p[2] - o1[2]];
            let r = rot_about(rot_about(rel, axis, ang), to, spin);
            *p = [0, 1, 2].map(|i| ((o_target[i] + r[i]) * 1000.0).round() / 1000.0);
        }
        observed_text("EDO", 80, 203, &edo, &(0..edo.len()).collect::<Vec<_>>()).0
    };
    // Control: the same EDO 2.5 A beyond the modelled H clears every floor, so
    // the refusal below is the H-H floor and not a contrived-pose artifact.
    let ok = gol_model(&format!("{text}{}", edo_with_clash(2.5, 0.0)));
    let accepted = ok.is_ok();
    let mut seen = vec![format!("control accepted={accepted}")];
    for spin in [0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0] {
        match gol_model(&format!("{text}{}", edo_with_clash(0.8, spin))) {
            Err(NativeReceptorError::Geometry(m)) if m.contains("(< 1 A)") => return,
            other => seen.push(format!("{:?}", other.map(|_| ()))),
        }
    }
    assert!(accepted, "control refused: {seen:#?}");
    panic!("no spin produced the 1.0 A H-H refusal: {seen:#?}");
}

#[test]
fn modeled_gol_oh_keeps_the_prepared_receptor_struct_shape() {
    use fd_chem::native_receptor::PreparedReceptor;
    // Exhaustive destructuring: adding or removing a field breaks this test.
    let PreparedReceptor {
        prepared: _,
        pdbqt: _,
        fdmol: _,
        pdbqt_sha256: _,
        fdmol_sha256: _,
        source_sha256: _,
        charges: _,
        xs_profile: _,
        xs_types: _,
        residue_count: _,
        disulfide_count: _,
        inferred_disulfides: _,
        omitted_incomplete_residues: _,
        omitted_solvent_groups: _,
        solvent_omission_scope: _,
        retained_solvent_groups: _,
        retained_sulfate_groups: _,
        retained_dms_groups: _,
        peptide_bond_count: _,
        chain_breaks: _,
        dropped_hetero_count: _,
        n_termini_count: _,
        c_termini_count: _,
        nonpolar_h_merged_count: _,
        nonpolar_h_transferred_charge_e: _,
        fixed_ions: _,
    } = gol_model("").unwrap().receptor;
}

#[test]
fn modeled_gol_oh_refuses_metal_covalent_neighbour_and_clashing_hydrogen() {
    let (text, _) = gol_without(&["HO3"], |_| {});
    let base = gol_model(&text).unwrap();
    let ho3 = pdbqt_xyz(pdbqt_atom_line(
        &base.receptor.pdbqt,
        base.modeled_hydrogens[0].output_serial,
    ));
    let o3 = at(&model_gol(), "O3");
    // A listed metal at O3 (modelled hydroxyl) refuses; the same metal at the
    // observed-H hydroxyl O1 is outside the modelled hydroxyl and is not.
    let zn_at = |p: Xyz| good_divalent(70, "ZN", 300, p);
    let near = [o3[0] + 2.0, o3[1] + 0.2, o3[2] + 0.2];
    let opts = ion_options(FixedIonPolicy::ZincPdbHetatm);
    let with_zn = format!("{text}{}", zn_at(near));
    gol_model_policy_with(
        &with_zn,
        &NativeReceptorOptions::default(),
        "metal coordination",
    );
    match gol_model_with(&with_zn, &opts) {
        Err(NativeReceptorError::Policy(m)) => assert!(m.contains("metal"), "{m}"),
        other => panic!("expected metal refusal, got {other:?}"),
    }
    let o1 = at(&model_gol(), "O1");
    let far = format!("{text}{}", zn_at([o1[0] - 2.0, o1[1] + 0.2, o1[2] + 0.2]));
    assert!(gol_model_with(&far, &opts).is_ok());
    // Covalent-range neighbour: an EDO atom 1.9 A from a GOL heavy atom.
    let mut edo = shifted(&EDO_XYZ, [40.0, 40.0, 40.0]);
    edo[0].1 = [o3[0] + 1.9, o3[1], o3[2]];
    edo[1].1 = [o3[0] + 3.3, o3[1], o3[2]];
    edo[2].1 = [o3[0] + 1.9, o3[1] + 1.5, o3[2]];
    edo[3].1 = [o3[0] + 1.9, o3[1] + 1.5, o3[2] + 1.4];
    gol_model_policy(
        &format!("{text}{}", retained_text("EDO", 80, 203, &edo)),
        "covalent-range",
    );
    // Clash: another group's heavy atom 1.2 A beyond the modelled H (2.2 A from
    // O3, so no covalent-range hit) violates the 1.5 A H-heavy floor.
    let o3_to_h = [ho3[0] - o3[0], ho3[1] - o3[1], ho3[2] - o3[2]];
    let len = (o3_to_h.iter().map(|v| v * v).sum::<f64>()).sqrt();
    let x = [0, 1, 2].map(|i| ho3[i] + o3_to_h[i] / len * 1.2);
    let perp = [-o3_to_h[1] / len, o3_to_h[0] / len, 0.0];
    let step = |k: f64| [0, 1, 2].map(|i| x[i] + perp[i] * k);
    let edo = [
        ("C1", x),
        ("O1", step(1.4)),
        ("C2", step(-1.4)),
        ("O2", step(-2.8)),
    ];
    // Heavy-only EDO atoms may not satisfy CCD bonds in this contrived pose;
    // any rejection must be a Policy/Geometry failure that names no success.
    match gol_model(&format!("{text}{}", retained_text("EDO", 80, 203, &edo))) {
        Err(NativeReceptorError::Geometry(m)) => assert!(m.contains("would lie"), "{m}"),
        other => panic!("expected clash refusal, got {:?}", other.map(|_| ())),
    }
}

fn gol_model_policy_with(body: &str, options: &NativeReceptorOptions, needle: &str) {
    match gol_model_with(body, options) {
        Err(NativeReceptorError::Policy(m)) => {
            assert!(m.contains(needle), "{m:?} lacks {needle:?}")
        }
        other => panic!("expected Policy error containing {needle:?}, got {other:?}"),
    }
}

#[test]
fn modeled_gol_oh_composes_with_fixed_ions_and_is_refused_by_ad4_and_ferrum() {
    let lig = load_prepared_molecule(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes/3ptb/ligand.fdmol"),
    )
    .unwrap();
    let (text, _) = gol_without(&["HO2"], |_| {});
    let zn = good_divalent(70, "ZN", 300, [30.0, 30.0, 30.0]);
    let opts = ion_options(FixedIonPolicy::ZincPdbHetatm);
    let out = gol_model_with(&format!("{text}{zn}"), &opts).unwrap();
    let r = &out.receptor;
    assert_eq!(r.fixed_ions.len(), 1);
    assert_eq!(out.modeled_hydrogens.len(), 1);
    assert!(fd_chem::ad4::validate_prepared_charge_domain(&r.prepared).is_err());
    assert!(matches!(
        fd_chem::ferrum::PreparedFerrum::new(&r.prepared, &lig),
        Err(fd_core::EvalError::InvalidInput(_))
    ));
    let m = gol_model(&text).unwrap().receptor;
    assert!(matches!(
        fd_chem::ad4::validate_prepared_charge_domain(&m.prepared),
        Err(fd_core::EvalError::InvalidInput(e)) if e.contains("modelled GOL hydroxyl")
    ));
    assert!(matches!(
        fd_chem::ferrum::PreparedFerrum::new(&m.prepared, &lig),
        Err(fd_core::EvalError::InvalidInput(e)) if e.contains("modelled GOL hydroxyl")
    ));
    // A complete observed GOL receptor is not affected by the guard.
    let (full, _) = gol_without(&[], |_| {});
    fd_chem::ad4::validate_prepared_charge_domain(&gol_model(&full).unwrap().receptor.prepared)
        .unwrap();
}

// ---- opt-in retention of standalone neutral PEG (CCD `PEG`, library API) ----

/// CCD-order PEG (di(hydroxyethyl)ether): C-C 1.52 A, C-O 1.43 A, tetrahedral
/// angles, O-C-C-O gauche and C-O-C-C anti-ish, C-H 1.09 A, O-H 0.96 A. Raw
/// 3-decimal coordinates (no shift); the first seven rows are the heavy atoms.
const PEG_ROWS: [(&str, Xyz); 17] = [
    ("O1", [0.000, 0.000, 0.000]),
    ("C1", [1.430, 0.000, 0.000]),
    ("C2", [1.950, 1.428, 0.000]),
    ("O2", [1.578, 2.072, 1.222]),
    ("C3", [2.042, 3.423, 1.278]),
    ("C4", [1.512, 4.089, 2.538]),
    ("O4", [0.087, 4.182, 2.466]),
    ("HO1", [-0.305, -0.910, 0.000]),
    ("H11", [1.791, -0.516, -0.890]),
    ("H12", [1.791, -0.516, 0.890]),
    ("H21", [1.520, 1.971, -0.842]),
    ("H22", [3.036, 1.419, -0.090]),
    ("H31", [1.685, 3.966, 0.403]),
    ("H32", [3.132, 3.433, 1.293]),
    ("H41", [1.937, 5.089, 2.626]),
    ("H42", [1.794, 3.496, 3.408]),
    ("HO4", [-0.232, 4.604, 3.267]),
];
const PEG_SHIFT: Xyz = [1.0, -9.0, 0.5];
/// Output PEG hydrogens that survive united-atom merging, by CCD name.
const PEG_POLAR_H: [&str; 2] = ["HO1", "HO4"];
/// Pinned independent RDKit 2026.09.3 12-iteration Gasteiger values of an
/// isolated, unmerged PEG (not produced by this crate).
const PEG_Q_O_TERMINAL: f64 = -0.393_980_324_9;
const PEG_Q_C_TERMINAL: f64 = 0.066_503_144_0;
const PEG_Q_C_MIDDLE: f64 = 0.069_837_709_0;
const PEG_Q_O_ETHER: f64 = -0.376_688_071_2;
const PEG_Q_H_HYDROXYL: f64 = 0.210_155_630_2;
const PEG_Q_H_TERMINAL_C: f64 = 0.058_814_264_4;
const PEG_Q_H_MIDDLE_C: f64 = 0.059_099_674_2;

fn peg_q(name: &str) -> f64 {
    match name {
        "O1" | "O4" => PEG_Q_O_TERMINAL,
        "C1" | "C4" => PEG_Q_C_TERMINAL,
        "C2" | "C3" => PEG_Q_C_MIDDLE,
        "O2" => PEG_Q_O_ETHER,
        "HO1" | "HO4" => PEG_Q_H_HYDROXYL,
        "H11" | "H12" | "H41" | "H42" => PEG_Q_H_TERMINAL_C,
        "H21" | "H22" | "H31" | "H32" => PEG_Q_H_MIDDLE_C,
        other => panic!("{other}"),
    }
}

fn peg_rows(n: usize, shift: Xyz) -> DmsRows {
    PEG_ROWS[..n]
        .iter()
        .map(|&(name, p)| (name.to_owned(), [0, 1, 2].map(|i| p[i] + shift[i])))
        .collect()
}

fn peg_from(rows: &[(String, Xyz)], serial: u32, seq: i32) -> String {
    rows.iter()
        .enumerate()
        .map(|(i, (n, p))| {
            hetatm(
                serial + i as u32,
                n,
                ' ',
                "PEG",
                'A',
                seq,
                *p,
                1.0,
                &n[..1],
                "",
            )
        })
        .collect()
}

/// Heavy-only (`n == 7`) or complete observed-H (`n == 17`) group.
fn peg_text(serial: u32, seq: i32, n: usize) -> String {
    peg_from(&peg_rows(n, PEG_SHIFT), serial, seq)
}

fn peg_with(
    body: &str,
    options: &NativeReceptorOptions,
) -> Result<fd_chem::native_receptor::PegReceptor, NativeReceptorError> {
    prepare_pdb_receptor_retaining_peg(with_ions(body).as_bytes(), options)
}

fn peg_ok(body: &str) -> fd_chem::native_receptor::PegReceptor {
    peg_with(body, &NativeReceptorOptions::default()).unwrap()
}

fn peg_policy_with(body: &str, needle: &str, options: &NativeReceptorOptions) {
    match peg_with(body, options) {
        Err(NativeReceptorError::Policy(m)) => {
            assert!(m.contains(needle), "{m:?} lacks {needle:?}")
        }
        other => panic!("expected Policy error containing {needle:?}, got {other:?}"),
    }
}

fn peg_policy(body: &str, needle: &str) {
    peg_policy_with(body, needle, &NativeReceptorOptions::default());
}

/// Names, residue names, AD labels and charges of the HETATM rows of a PDBQT.
fn pdbqt_hetatms(pdbqt: &str) -> Vec<(String, String, String, f64)> {
    pdbqt
        .lines()
        .filter(|l| l.starts_with("HETATM"))
        .map(|l| {
            (
                l[12..16].trim().to_owned(),
                l[17..20].trim().to_owned(),
                l.split_whitespace().last().unwrap().to_owned(),
                l.split_whitespace().rev().nth(1).unwrap().parse().unwrap(),
            )
        })
        .collect()
}

/// Reciprocal (or, with `one_way`, forward-only) CONECT lines of CCD name pairs.
fn peg_conect(pairs: &[(&str, &str)], serial: u32, one_way: bool) -> String {
    let id = |n: &str| serial + PEG_ROWS.iter().position(|(m, _)| *m == n).unwrap() as u32;
    let mut adj: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
    for (a, b) in pairs {
        adj.entry(id(a)).or_default().push(id(b));
        if !one_way {
            adj.entry(id(b)).or_default().push(id(a));
        }
    }
    adj.iter().map(|(f, t)| conect_line(*f, t)).collect()
}

const PEG_HEAVY_BONDS: [(&str, &str); 6] = [
    ("O1", "C1"),
    ("C1", "C2"),
    ("C2", "O2"),
    ("O2", "C3"),
    ("C3", "C4"),
    ("C4", "O4"),
];
const PEG_H_BONDS: [(&str, &str); 10] = [
    ("O1", "HO1"),
    ("C1", "H11"),
    ("C1", "H12"),
    ("C2", "H21"),
    ("C2", "H22"),
    ("C3", "H31"),
    ("C3", "H32"),
    ("C4", "H41"),
    ("C4", "H42"),
    ("O4", "HO4"),
];

#[test]
fn retained_peg_both_shapes_keep_ccd_graph_roles_charges_and_receipts() {
    let n0 = prepare_pdb_receptor(with_ions("").as_bytes(), &NativeReceptorOptions::default())
        .unwrap()
        .pdbqt
        .lines()
        .filter(|l| l.starts_with("ATOM"))
        .count();
    let explicit_opts = NativeReceptorOptions {
        hydrogen_policy: HydrogenPolicy::ExplicitAll,
        ..Default::default()
    };
    let n0_explicit = prepare_pdb_receptor(with_ions("").as_bytes(), &explicit_opts)
        .unwrap()
        .pdbqt
        .lines()
        .filter(|l| l.starts_with("ATOM"))
        .count();
    for n in [7usize, 17] {
        let body = peg_text(20, 401, n);
        // United-atom policy: C-bound H merge into their carbons.
        let united = peg_ok(&body);
        let rec = &united.receptor;
        let atoms = pdbqt_hetatms(&rec.pdbqt);
        let names: Vec<&str> = atoms.iter().map(|a| a.0.as_str()).collect();
        assert_eq!(
            names,
            ["O1", "C1", "C2", "O2", "C3", "C4", "O4", "HO1", "HO4"],
            "n={n}"
        );
        assert!(atoms.iter().all(|a| a.1 == "PEG"));
        let merged = |name: &str| match name {
            "C1" | "C4" => PEG_Q_C_TERMINAL + 2.0 * PEG_Q_H_TERMINAL_C,
            "C2" | "C3" => PEG_Q_C_MIDDLE + 2.0 * PEG_Q_H_MIDDLE_C,
            other => peg_q(other),
        };
        let mut total = 0.0;
        for (name, _, ad, q) in &atoms {
            // PDBQT carries three decimals.
            assert!((q - merged(name)).abs() < 5.1e-4, "{name}: {q}");
            total += q;
            let want = match name.as_str() {
                "O1" | "O2" | "O4" => "OA",
                "HO1" | "HO4" => "HD",
                _ => "C",
            };
            assert_eq!(ad, want, "{name}");
        }
        assert!(total.abs() < 5e-3, "neutral: {total}");
        // Donor/acceptor roles: terminal hydroxyls DA, ether acceptor, C polar.
        let xs = |name: &str| rec.xs_types[n0 + names.iter().position(|m| *m == name).unwrap()];
        use fd_chem::XsAtomType::{CP, OA, ODA};
        assert_eq!(
            ["O1", "O2", "O4", "C1", "C2", "C3", "C4"].map(xs),
            [ODA, OA, ODA, CP, CP, CP, CP].map(Some)
        );
        assert_eq!(rec.charges.formal_total_e, 0);
        // Graph: six single heavy bonds, two O-H after merging, none external.
        let bonds: Vec<&str> = rec
            .fdmol
            .lines()
            .filter(|l| l.starts_with("bond "))
            .collect();
        let peg_bonds: Vec<&&str> = bonds
            .iter()
            .filter(|l| {
                let f: Vec<usize> = l
                    .split_whitespace()
                    .skip(1)
                    .take(2)
                    .map(|x| x.parse().unwrap())
                    .collect();
                f.iter().all(|i| *i > n0)
            })
            .collect();
        assert_eq!(peg_bonds.len(), 8);
        assert!(peg_bonds.iter().all(|l| l.contains(" single ")));
        assert!(bonds.iter().all(|l| {
            let f: Vec<usize> = l
                .split_whitespace()
                .skip(1)
                .take(2)
                .map(|x| x.parse().unwrap())
                .collect();
            f.iter().all(|i| *i > n0) == f.iter().any(|i| *i > n0)
        }));
        // Provenance marker only with PEG; observed H add their own token.
        assert!(rec.fdmol.contains("retain-peg=peg-ccd-v1"));
        assert_eq!(
            rec.fdmol.contains("peg-hydrogens=observed-complete-v1"),
            n == 17
        );
        assert!(!rec.fdmol.contains("retain-solvent"));
        assert!(rec.retained_solvent_groups.is_empty() && rec.retained_dms_groups.is_empty());
        let g = &united.retained_peg_groups[0];
        assert_eq!(
            (g.chain, g.residue_seq, g.residue_name.as_str()),
            ('A', 401, "PEG")
        );
        assert_eq!(g.atom_names, ["O1", "C1", "C2", "O2", "C3", "C4", "O4"]);
        assert_eq!(g.source_serials, [20, 21, 22, 23, 24, 25, 26]);
        assert_eq!(g.output_serials, (n0 + 1..=n0 + 9).collect::<Vec<_>>());
        if n == 7 {
            // Modelled hydrogens claim no source record.
            assert!(g.source_hydrogens.is_empty());
        } else {
            assert_eq!(g.source_hydrogens.len(), 10);
            for (h, (name, _)) in g.source_hydrogens.iter().zip(&PEG_ROWS[7..]) {
                assert_eq!(h.atom_name, *name);
                assert_eq!(h.source_serial, 20 + (7 + h_index(name)) as i64);
                match h.disposition {
                    DmsDisposition::Retained { output_serial } => {
                        assert!(PEG_POLAR_H.contains(&h.atom_name.as_str()));
                        assert_eq!(names[output_serial - n0 - 1], h.atom_name);
                    }
                    DmsDisposition::MergedIntoParent {
                        parent_output_serial,
                        transferred_charge_e,
                    } => {
                        assert_eq!(
                            names[parent_output_serial - n0 - 1],
                            h.parent_atom_name,
                            "{name}"
                        );
                        assert!((transferred_charge_e - peg_q(name)).abs() < 1e-9, "{name}");
                    }
                }
            }
        }
        // ExplicitAll keeps every H; observed H keep their source coordinates.
        let explicit = peg_with(&body, &explicit_opts).unwrap();
        let rows = pdbqt_hetatms(&explicit.receptor.pdbqt);
        assert_eq!(rows.len(), 17, "n={n}");
        for (name, _, ad, q) in &rows {
            assert!((q - peg_q(name)).abs() < 5.1e-4, "{name}: {q}");
            let want = match name.as_str() {
                "O1" | "O2" | "O4" => "OA",
                "HO1" | "HO4" => "HD",
                n if n.starts_with('H') => "H",
                _ => "C",
            };
            assert_eq!(ad, want, "{name}");
        }
        for (i, (name, p)) in peg_rows(n, PEG_SHIFT).iter().enumerate() {
            let got = pdbqt_xyz(pdbqt_atom_line(
                &explicit.receptor.pdbqt,
                n0_explicit + 1 + i,
            ));
            assert!((0..3).all(|k| (got[k] - p[k]).abs() < 5e-4), "{name}");
        }
        assert_eq!(explicit.retained_peg_groups[0].output_serials.len(), 17);
    }
}

fn h_index(name: &str) -> usize {
    PEG_ROWS[7..].iter().position(|(n, _)| *n == name).unwrap()
}

#[test]
fn retained_peg_is_additive_and_leaves_every_other_lane_byte_identical() {
    let pocket = pocket_solvent();
    let plain = retain(&pocket).unwrap();
    let with_peg_api = peg_ok(&pocket);
    assert_eq!(with_peg_api.receptor.pdbqt, plain.pdbqt);
    assert_eq!(with_peg_api.receptor.fdmol, plain.fdmol);
    assert!(with_peg_api.retained_peg_groups.is_empty());
    assert!(!plain.fdmol.contains("retain-peg"));
    // Fixed ions compose through options exactly as in the base API.
    let ion = format!("{pocket}{}", good_divalent(60, "ZN", 501, [3.0, 6.0, 2.0]));
    let ions = ion_options(FixedIonPolicy::ZincPdbHetatm);
    let base = retain_with(&ion, &ions).unwrap();
    let via_peg = peg_with(&ion, &ions).unwrap();
    assert_eq!(base.pdbqt, via_peg.receptor.pdbqt);
    assert_eq!(base.fdmol, via_peg.receptor.fdmol);
    // PEG coexists with ordinary EDO/GOL retention.
    let mixed = format!(
        "{pocket}{}",
        peg_from(&peg_rows(7, [15.0, -9.0, 0.5]), 80, 401)
    );
    let r = peg_ok(&mixed);
    assert_eq!(r.retained_peg_groups.len(), 1);
    assert_eq!(
        r.receptor.retained_solvent_groups.len(),
        plain.retained_solvent_groups.len()
    );
    assert!(r.receptor.fdmol.contains("retain-solvent=edo-gol-ccd-v1"));
    assert!(r.receptor.fdmol.contains("retain-peg=peg-ccd-v1"));
    // Every existing entry point keeps refusing a PEG HETATM.
    let body = peg_text(20, 401, 7);
    let text = with_ions(&body);
    let opts = NativeReceptorOptions::default();
    let refusals = [
        prepare_pdb_receptor(text.as_bytes(), &opts).map(|_| ()),
        prepare_pdb_receptor_retaining_solvent(text.as_bytes(), &opts).map(|_| ()),
        prepare_pdb_receptor_retaining_sulfate(text.as_bytes(), &opts).map(|_| ()),
        prepare_pdb_receptor_retaining_solvent_and_sulfate(text.as_bytes(), &opts).map(|_| ()),
        prepare_pdb_receptor_retaining_dms(text.as_bytes(), &opts, DmsComposition::default())
            .map(|_| ()),
        prepare_pdb_receptor_retaining_solvent_modeling_gol_oh(text.as_bytes(), &opts).map(|_| ()),
        prepare_pdb_receptor_typed(text.as_bytes(), &opts).map(|_| ()),
    ];
    for r in refusals {
        assert!(
            matches!(&r, Err(NativeReceptorError::Policy(m)) if m.contains("unsupported HETATM PEG")),
            "{r:?}"
        );
    }
    // Scope: PDB Vina/Vinardo only, no --drop-hetero.
    for profile in [NativeProfile::Ad4, NativeProfile::FerrumS0] {
        peg_policy_with(
            &body,
            "PEG retention supports only",
            &NativeReceptorOptions {
                profile,
                ..Default::default()
            },
        );
    }
    peg_policy_with(
        &body,
        "incompatible with --drop-hetero",
        &NativeReceptorOptions {
            hetero: HeteroPolicy::DropSelected,
            ..Default::default()
        },
    );
    peg_ok(&body);
    peg_with(
        &body,
        &NativeReceptorOptions {
            profile: NativeProfile::Vinardo,
            ..Default::default()
        },
    )
    .unwrap();
}

/// Two complete observed-H PEG residues related by a point reflection whose
/// heavy atoms stay > 2.0 A apart while the retained HO1 pair is ~0.2 A apart.
fn reciprocal_peg_pair(second_mirrored: bool) -> String {
    let first = PEG_ROWS
        .iter()
        .map(|&(n, p)| (n.to_owned(), [p[0] + 20.0, p[1] - 20.0, p[2]]))
        .collect::<Vec<_>>();
    let second = PEG_ROWS
        .iter()
        .map(|&(n, p)| {
            let q = if second_mirrored {
                [19.326 - p[0], -22.010 - p[1], p[2]]
            } else {
                [p[0] + 40.0, p[1] - 20.0, p[2]]
            };
            (n.to_owned(), q)
        })
        .collect::<Vec<_>>();
    if second_mirrored {
        let dist = |a: &[f64; 3], b: &[f64; 3]| {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };
        let (mut heavy, mut ho1) = (f64::INFINITY, f64::INFINITY);
        for (i, (an, a)) in first.iter().enumerate() {
            for (j, (bn, b)) in second.iter().enumerate() {
                if i < 7 && j < 7 {
                    heavy = heavy.min(dist(a, b));
                }
                if an == "HO1" && bn == "HO1" {
                    ho1 = dist(a, b);
                }
            }
        }
        assert!(heavy > 2.0, "heavy-atom floor {heavy}");
        assert!((ho1 - 0.2).abs() < 0.05, "HO1 separation {ho1}");
    }
    format!(
        "{}{}",
        peg_from(&first, 20, 401),
        peg_from(&second, 60, 402)
    )
}

#[test]
fn observed_peg_hydrogens_are_clash_checked_against_other_groups() {
    let clash = reciprocal_peg_pair(true);
    match peg_with(&clash, &NativeReceptorOptions::default()) {
        Err(NativeReceptorError::Geometry(m)) => {
            assert!(m.contains("observed hydrogen HO1 of PEG"), "{m}");
            assert!(m.contains("PEG402") && m.contains("(< 1.5 A)"), "{m}");
        }
        other => panic!("expected observed-H contact rejection, got {other:?}"),
    }
    let ok = peg_ok(&reciprocal_peg_pair(false));
    assert_eq!(ok.retained_peg_groups.len(), 2);
}

#[test]
fn retained_peg_rejects_wrong_partial_disordered_and_nonneutral_groups() {
    let heavy = peg_text(20, 401, 7);
    let all = peg_text(20, 401, 17);
    let lines = |t: &str| t.lines().map(|l| format!("{l}\n")).collect::<Vec<_>>();
    let drop = |t: &str, k: usize| {
        let mut l = lines(t);
        l.remove(k);
        l.concat()
    };
    let edit = |t: &str, k: usize, from: &str, to: &str| {
        let mut l = lines(t);
        assert!(l[k].contains(from), "{:?}", l[k]);
        l[k] = l[k].replacen(from, to, 1);
        l.concat()
    };
    let cases = [
        // Missing heavy atom; partial hydrogen set (9, 12 and 16 of 17 rows).
        (drop(&heavy, 3), "residue key has 6 atom record(s)"),
        (drop(&all, 16), "residue key has 16 atom record(s)"),
        (drop(&all, 9), "residue key has 16 atom record(s)"),
        (
            lines(&all)[..12].concat(),
            "residue key has 12 atom record(s)",
        ),
        // Wrong, disordered and duplicate names.
        (edit(&heavy, 3, "O2  ", "O3  "), "unexpected atom name"),
        (edit(&heavy, 1, "C1  ", "C5  "), "unexpected atom name"),
        (edit(&all, 9, "H12 ", "H11 "), "duplicate atom H11"),
        (edit(&all, 10, "H21 ", "H1  "), "unexpected atom name"),
        // Source fields.
        (edit(&heavy, 2, "  1.00", "  0.50"), "occupancy"),
        (
            edit(&heavy, 2, "PEG", "PEG").replace("          C", "          N"),
            "must declare element",
        ),
        (
            edit(&heavy, 6, "           O", "           O1+"),
            "nonzero formal charge",
        ),
        (
            edit(&all, 7, "           H", "           H1+"),
            "nonzero formal charge",
        ),
        (
            edit(&heavy, 0, "O1   PEG", "O1  APEG"),
            "alternate locations",
        ),
    ];
    for (body, needle) in &cases {
        peg_policy(body, needle);
    }
    // A heavy bond stretched to 2.1 A (C4-O4) leaves the CCD length window.
    let mut rows = peg_rows(7, PEG_SHIFT);
    let (c4, o4) = (rows[5].1, rows[6].1);
    rows[6].1 = [0, 1, 2].map(|k| o4[k] + (o4[k] - c4[k]) * 0.5);
    peg_policy(&peg_from(&rows, 20, 401), "distance");
    // Swapped O1/C1 labels reject by bond length.
    let mut rows = peg_rows(7, PEG_SHIFT);
    let (a, b) = (rows[1].1, rows[2].1);
    rows[1].1 = b;
    rows[2].1 = a;
    peg_policy(&peg_from(&rows, 20, 401), "distance");
    // Invalid but complete H sets: far H, H on the wrong parent, coincident H.
    let moved = |name: &str, p: Xyz| {
        let mut rows = peg_rows(17, PEG_SHIFT);
        rows.iter_mut().find(|(n, _)| n == name).unwrap().1 = p;
        peg_from(&rows, 20, 401)
    };
    let at = |name: &str| peg_rows(17, PEG_SHIFT)[h_index(name) + 7].1;
    peg_policy(&moved("HO1", [0.0, -12.0, 0.5]), "outside the plausible");
    peg_policy(&moved("H11", at("H31")), "hydrogen H11");
    peg_policy(&moved("H12", at("H11")), "coincident");
    // A geminal H flipped into the heavy-neighbour plane is refused.
    let mut flat = at("H22");
    flat[2] = at("H21")[2];
    peg_policy(&moved("H22", flat), "hydrogen H22");
}

#[test]
fn retained_peg_contact_context_link_and_conect_fail_closed() {
    let heavy = peg_text(20, 401, 7);
    let all = peg_text(20, 401, 17);
    let o2 = peg_rows(7, PEG_SHIFT)[3].1;
    // Another residue within covalent range of a PEG heavy atom.
    let clash = format!(
        "{heavy}HETATM   99  O   HOH A 999    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           O\n",
        o2[0] + 1.0,
        o2[1] + 1.0,
        o2[2]
    );
    peg_policy(&clash, "covalent-range contact");
    // Metal (and undeclared-element HETATM) near an O, even as a fixed ion.
    let zn = |p: Xyz| hetatm(60, "ZN", ' ', "ZN", 'A', 501, p, 1.0, "ZN", "2+");
    let near_o2 = [o2[0] + 2.2, o2[1], o2[2]];
    peg_policy(&format!("{heavy}{}", zn(near_o2)), "metal coordination");
    peg_policy_with(
        &format!("{heavy}{}", zn(near_o2)),
        "metal coordination",
        &ion_options(FixedIonPolicy::ZincPdbHetatm),
    );
    let far = peg_with(
        &format!("{heavy}{}", zn([o2[0] + 2.2, o2[1] - 9.0, o2[2]])),
        &ion_options(FixedIonPolicy::ZincPdbHetatm),
    )
    .unwrap();
    assert_eq!(
        (far.receptor.fixed_ions.len(), far.retained_peg_groups.len()),
        (1, 1)
    );
    // Terminal carbon contacts are covalent-range only, never coordination.
    peg_policy(
        &format!(
            "{heavy}{}",
            hetatm(
                60,
                "FE",
                ' ',
                "HEM",
                'A',
                600,
                [11.0, 8.0, 1.0],
                1.0,
                "FE",
                ""
            )
        ),
        "unsupported HETATM HEM",
    );
    // LINK/SLTBRG on either end.
    for link in [
        link_record("LINK", ("O1", "PEG", 'A', 401), ("OG", "SER", 'A', 2)),
        link_record("SLTBRG", ("O4", "PEG", 'A', 401), ("OG", "SER", 'A', 2)),
    ] {
        peg_policy(&format!("{link}{heavy}"), "LINK/SLTBRG");
    }
    // CONECT: absent, exact reciprocal heavy-only, exact reciprocal full.
    let heavy_conect = peg_conect(&PEG_HEAVY_BONDS, 20, false);
    let full_pairs: Vec<(&str, &str)> = PEG_HEAVY_BONDS
        .iter()
        .chain(&PEG_H_BONDS)
        .copied()
        .collect();
    let full_conect = peg_conect(&full_pairs, 20, false);
    peg_ok(&format!("{heavy}{heavy_conect}"));
    peg_ok(&format!("{all}{heavy_conect}"));
    peg_ok(&format!("{all}{full_conect}"));
    let cases = [
        // One-way edges.
        (
            format!("{heavy}{}", peg_conect(&PEG_HEAVY_BONDS, 20, true)),
            "from both atoms",
        ),
        (
            format!("{all}{}", peg_conect(&full_pairs, 20, true)),
            "from both atoms",
        ),
        // Partial heavy and partial hydrogen sets.
        (
            format!("{heavy}{}", peg_conect(&PEG_HEAVY_BONDS[..5], 20, false)),
            "part of the CCD bond set",
        ),
        (
            format!("{all}{}", peg_conect(&full_pairs[..14], 20, false)),
            "part of the CCD hydrogen bond set",
        ),
        // Non-CCD pair and a dangling/external partner.
        (
            format!("{heavy}{}", peg_conect(&[("O1", "C2")], 20, false)),
            "not a PEG CCD bond",
        ),
        (
            format!("{heavy}{}", conect_line(20, &[1])),
            "links this group to another atom",
        ),
        (
            format!("{heavy}{}", conect_line(20, &[9999])),
            "links this group to another atom",
        ),
        // Hydrogen CONECT without observed hydrogens dangles.
        (
            format!("{heavy}{}", peg_conect(&full_pairs, 20, false)),
            "links this group to another atom",
        ),
    ];
    for (body, needle) in &cases {
        peg_policy(body, needle);
    }
}

/// Heavy-only PEG whose constructed HO1 lands on a neighbouring residue while
/// every heavy-atom separation passes the 2 A admission floor.
#[test]
fn retained_peg_modeled_hydrogen_external_clash_fails_closed() {
    const CLASH_SHIFT: Xyz = [5.030, 6.290, 0.000];
    let rows = peg_rows(7, CLASH_SHIFT);
    let heavy = peg_from(&rows, 20, 401);
    let receptor =
        prepare_pdb_receptor(with_ions("").as_bytes(), &NativeReceptorOptions::default()).unwrap();
    let min_heavy = receptor
        .pdbqt
        .lines()
        .filter(|l| l.starts_with("ATOM") && !l.ends_with("HD") && !l.ends_with(" H"))
        .map(pdbqt_xyz)
        .flat_map(|a| {
            rows.iter()
                .map(move |(_, p)| (0..3).map(|k| (a[k] - p[k]).powi(2)).sum::<f64>().sqrt())
        })
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_heavy > 2.0,
        "premise: heavy atoms are clear ({min_heavy})"
    );
    // Heavy-only admission passes every early gate; the constructed hydrogen
    // is what collides, so the group is refused rather than retained.
    match peg_with(&heavy, &NativeReceptorOptions::default()) {
        Err(NativeReceptorError::Geometry(m)) => {
            assert!(m.contains("modelled hydrogen HO1 of PEG A401"), "{m}");
            assert!(m.contains("OG") && m.contains("< 1.5 A"), "{m}");
        }
        other => panic!("expected Geometry clash, got {other:?}"),
    }
    // Adjacent far control: same group translated away from the residue passes
    // the same guard and keeps the ordinary PEG graph.
    let far = peg_ok(&peg_text(20, 401, 7));
    assert_eq!(far.retained_peg_groups.len(), 1);
    assert_eq!(pdbqt_hetatms(&far.receptor.pdbqt).len(), 9);
}

#[test]
fn retained_peg_scores_identically_to_explicit_fixture_for_vina_and_vinardo() {
    use fd_scoring::{ReceptorGrid, ScoringProfileId, SearchBox, VinaPairScorer};
    let shift: Xyz = [7.5, -7.0, 0.5];
    let ligand = probe_ligand();
    let search_box = SearchBox::new(
        fd_core::Vec3::new(9.0, 0.0, 1.0),
        fd_core::Vec3::new(14.0, 14.0, 14.0),
    )
    .unwrap();
    for (native, profile) in [
        (NativeProfile::Vina, ScoringProfileId::Vina),
        (NativeProfile::Vinardo, ScoringProfileId::Vinardo),
    ] {
        let options = NativeReceptorOptions {
            profile: native,
            ..Default::default()
        };
        let plain = prepare_pdb_receptor(with_ions("").as_bytes(), &options).unwrap();
        let n0 = plain
            .pdbqt
            .lines()
            .filter(|l| l.starts_with("ATOM"))
            .count();
        // Independent fixture: hand-composed rows and bonds from the CCD graph
        // and the pinned RDKit charges (merged into C), appended to the plain
        // receptor; no PEG admission or export code involved.
        let rows = peg_rows(17, shift);
        let merged_q = |name: &str| match name {
            "C1" | "C4" => PEG_Q_C_TERMINAL + 2.0 * PEG_Q_H_TERMINAL_C,
            "C2" | "C3" => PEG_Q_C_MIDDLE + 2.0 * PEG_Q_H_MIDDLE_C,
            other => peg_q(other),
        };
        let kept: Vec<&(String, Xyz)> = rows
            .iter()
            .filter(|(n, _)| !n.starts_with('H') || n.starts_with("HO"))
            .collect();
        let mut pdbqt = plain.pdbqt.clone();
        for (i, (name, p)) in kept.iter().enumerate() {
            let ad = match name.as_str() {
                n if n.starts_with("HO") => "HD",
                n if n.starts_with('O') => "OA",
                _ => "C",
            };
            writeln!(
                pdbqt,
                "HETATM{:>5}  {name:<3} PEG A 401    {:>8.3}{:>8.3}{:>8.3}  1.00  0.00  {:>8.3} {ad:<2}",
                n0 + 1 + i,
                p[0],
                p[1],
                p[2],
                merged_q(name)
            )
            .unwrap();
        }
        // The hand-written fixture carries the physically expected charges
        // (not just coordinates), independent of the coordinate-only score.
        let fixture_rows = pdbqt_hetatms(&pdbqt);
        assert_eq!(fixture_rows.len(), 9);
        for (name, _, _, q) in &fixture_rows {
            assert!((q - merged_q(name)).abs() < 5.1e-4, "{name}: {q}");
        }
        assert!(fixture_rows.iter().map(|r| r.3).sum::<f64>().abs() < 5e-3);
        assert!(fixture_rows.iter().any(|r| r.0 == "O1" && r.3 < -0.39));
        let id = |n: &str| n0 + 1 + kept.iter().position(|(m, _)| m == n).unwrap();
        let mut fdmol: Vec<String> = plain
            .fdmol
            .lines()
            .map(|l| {
                if l.starts_with("input_sha256 ") {
                    format!("input_sha256 {}", sha256_hex(pdbqt.as_bytes()))
                } else {
                    l.to_owned()
                }
            })
            .collect();
        for h in PEG_POLAR_H {
            let parent = if h == "HO1" { "O1" } else { "O4" };
            fdmol.push(format!(
                "atom {} retained_parent={} formal_charge=0",
                id(h),
                id(parent)
            ));
        }
        for (a, b) in PEG_HEAVY_BONDS
            .iter()
            .chain(&[("O1", "HO1"), ("O4", "HO4")])
        {
            fdmol.push(format!(
                "bond {} {} single aromatic=false rotatable=false",
                id(a),
                id(b)
            ));
        }
        let fixture = fd_chem::prepare_molecule(&(fdmol.join("\n") + "\n"), &pdbqt).unwrap();
        let eval = |receptor: &fd_chem::PreparedMolecule| {
            let system = fd_chem::build_molecular_system_with_profile(
                receptor,
                &ligand,
                search_box,
                VinaPairScorer::for_profile(profile),
                profile,
            )
            .unwrap();
            let pose = fd_core::Pose::identity(ligand.active_torsion_count);
            let grid = ReceptorGrid::build(
                &system,
                &receptor.provenance.input_sha256,
                &receptor.provenance.typing_policy,
                0.5,
            )
            .unwrap();
            (
                system
                    .evaluate_direct(&pose)
                    .unwrap()
                    .breakdown
                    .intermolecular,
                system
                    .evaluate_grid(&grid, &pose)
                    .unwrap()
                    .breakdown
                    .intermolecular,
            )
        };
        let (fd, fg) = eval(&fixture);
        let (pd, _) = eval(&plain.prepared);
        for n in [7, 17] {
            let r = peg_with(&peg_text_shift(20, 401, n, shift), &options).unwrap();
            let (rd, rg) = eval(&r.receptor.prepared);
            assert!([fd, fg, rd, rg, pd].iter().all(|v| v.is_finite()));
            assert!(
                (fd - rd).abs() < 1e-9,
                "{profile:?} direct n={n}: {fd} {rd}"
            );
            assert!((fg - rg).abs() < 1e-9, "{profile:?} grid n={n}: {fg} {rg}");
            assert!((rd - pd).abs() > 1e-3, "{profile:?}: {rd} vs {pd}");
        }
    }
}

fn peg_text_shift(serial: u32, seq: i32, n: usize, shift: Xyz) -> String {
    peg_from(&peg_rows(n, shift), serial, seq)
}

#[test]
fn retained_peg_artifacts_are_refused_by_ad4_and_ferrum() {
    let lig = load_prepared_molecule(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes/3ptb/ligand.fdmol"),
    )
    .unwrap();
    for n in [7, 17] {
        let rec = peg_ok(&peg_text(20, 401, n)).receptor;
        let dir = std::env::temp_dir().join(format!("fd-ws29d-peg-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("receptor.pdbqt"), &rec.pdbqt).unwrap();
        fs::write(dir.join("receptor.fdmol"), &rec.fdmol).unwrap();
        let loaded = load_prepared_molecule(&dir.join("receptor.fdmol")).unwrap();
        let _ = fs::remove_dir_all(&dir);
        // PEG keeps the generic charge domain; the option token is the marker.
        let mut stripped = loaded.clone();
        stripped.remarks.retain(|r| !r.contains("charge-domain"));
        for molecule in [&rec.prepared, &loaded, &stripped] {
            assert!(
                matches!(
                    fd_chem::ad4::validate_prepared_charge_domain(molecule),
                    Err(fd_core::EvalError::InvalidInput(m)) if m.contains("fixed-PEG")
                ),
                "{:?}",
                molecule.provenance
            );
            assert!(fd_chem::ad4::PreparedAd4::new(molecule, &lig).is_err());
            assert!(matches!(
                fd_chem::ferrum::PreparedFerrum::new(molecule, &lig),
                Err(fd_core::EvalError::InvalidInput(m)) if m.contains("fixed-PEG")
            ));
        }
    }
    // Artifacts without PEG keep their own verdicts.
    let edo = retain(&pocket_solvent()).unwrap();
    fd_chem::ad4::validate_prepared_charge_domain(&edo.prepared).unwrap();
    let via_peg_api = peg_ok(&pocket_solvent()).receptor;
    fd_chem::ad4::validate_prepared_charge_domain(&via_peg_api.prepared).unwrap();
}

// ---- composed GOL-OH + PEG + SO4/DMS + fixed ions (one build path) ---------

fn composed(
    body: &str,
    options: &NativeReceptorOptions,
    c: ReceptorComposition,
) -> Result<fd_chem::native_receptor::ComposedReceptor, NativeReceptorError> {
    prepare_pdb_receptor_composed(with_ions(body).as_bytes(), options, c)
}

const ALL_COMPONENTS: ReceptorComposition = ReceptorComposition {
    solvent: true,
    model_gol_oh: true,
    peg: true,
    sulfate: true,
    dms: true,
};

/// GOL 202 missing HO3, PEG 401 (heavy-only), SO4 301, DMS 501 (observed H) and
/// a fixed zinc, all in one roster and mutually clear.
fn mixed_roster(peg_shift: Xyz) -> String {
    let (gol, _) = gol_without(&["HO3"], |_| {});
    format!(
        "{gol}{}{}{}{}",
        sulfate_text(100, 301, [11.0, -6.0, 1.0]),
        peg_from(&peg_rows(7, peg_shift), 120, 401),
        dms_from(&dms_rows(10, [0.0, 8.0, 0.0]), 140, 501),
        good_divalent(160, "ZN", 601, [20.0, -9.0, 1.0]),
    )
}

#[test]
fn composed_mixed_roster_returns_typed_gol_oh_and_peg_receipts() {
    let body = mixed_roster([-12.0, -9.0, 0.5]);
    let options = ion_options(FixedIonPolicy::ZincPdbHetatm);
    let out = composed(&body, &options, ALL_COMPONENTS).unwrap();
    let r = &out.receptor;
    assert_eq!(out.modeled_gol_oh_hydrogens.len(), 1);
    assert_eq!(out.modeled_gol_oh_hydrogens[0].atom_name, "HO3");
    assert_eq!(out.retained_peg_groups.len(), 1);
    assert!(out.retained_peg_groups[0].source_hydrogens.is_empty());
    assert_eq!(r.retained_solvent_groups.len(), 1);
    assert_eq!(r.retained_sulfate_groups.len(), 1);
    assert_eq!(r.retained_dms_groups.len(), 1);
    assert_eq!(r.fixed_ions.len(), 1);
    for token in [
        "retain-solvent=edo-gol-ccd-v1",
        "solvent-hydrogens=observed-with-modeled-gol-oh-v1",
        "retain-peg=peg-ccd-v1",
        "retain-sulfate=so4-ccd-v1",
        "retain-dms=dms-ccd-v1",
        "fixed-ions=zn-pdb-hetatm-v1",
    ] {
        assert!(r.fdmol.contains(token), "{token}");
    }
    // The same roster without the GOL/PEG components still refuses them, and
    // `model_gol_oh` alone implies EDO/GOL retention.
    let no_gol_peg = ReceptorComposition {
        model_gol_oh: false,
        peg: false,
        ..ALL_COMPONENTS
    };
    for c in [
        no_gol_peg,
        ReceptorComposition {
            solvent: false,
            peg: false,
            ..ALL_COMPONENTS
        },
    ] {
        match composed(&body, &options, c) {
            Err(NativeReceptorError::Policy(m) | NativeReceptorError::Geometry(m)) => {
                assert!(
                    m.contains("unsupported HETATM") || m.contains("partial"),
                    "{m}"
                )
            }
            other => panic!("expected refusal, got {:?}", other.map(|_| ())),
        }
    }
    let implied = ReceptorComposition {
        solvent: false,
        ..ALL_COMPONENTS
    };
    let via_implied = composed(&body, &options, implied).unwrap();
    assert_eq!(
        (&via_implied.receptor.pdbqt, &via_implied.receptor.fdmol),
        (&r.pdbqt, &r.fdmol)
    );
    // Same receipts as each dedicated entry point on its own sub-roster.
    let (gol, _) = gol_without(&["HO3"], |_| {});
    let old_gol = gol_model(&gol).unwrap();
    let new_gol = composed(
        &gol,
        &NativeReceptorOptions::default(),
        ReceptorComposition {
            model_gol_oh: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(new_gol.modeled_gol_oh_hydrogens, old_gol.modeled_hydrogens);
    assert_eq!(
        (&new_gol.receptor.pdbqt, &new_gol.receptor.fdmol),
        (&old_gol.receptor.pdbqt, &old_gol.receptor.fdmol)
    );
}

#[test]
fn composed_with_new_components_off_matches_every_old_entry_point_bytes() {
    let o = NativeReceptorOptions::default();
    let so4 = sulfate_text(50, 301, [11.0, -6.0, 1.0]);
    let dms = dms_from(&dms_rows(10, [0.0, 8.0, 0.0]), 70, 401);
    let same = |a: &fd_chem::native_receptor::PreparedReceptor,
                b: &fd_chem::native_receptor::PreparedReceptor,
                what: &str| {
        assert_eq!((&a.pdbqt, &a.fdmol), (&b.pdbqt, &b.fdmol), "{what}");
        assert_eq!(
            a.retained_solvent_groups, b.retained_solvent_groups,
            "{what}"
        );
        assert_eq!(
            a.retained_sulfate_groups, b.retained_sulfate_groups,
            "{what}"
        );
        assert_eq!(a.retained_dms_groups, b.retained_dms_groups, "{what}");
        assert_eq!(a.fixed_ions, b.fixed_ions, "{what}");
    };
    let with = |body: &str, c| composed(body, &o, c).unwrap();
    let old = |f: fn(
        &[u8],
        &NativeReceptorOptions,
    )
        -> Result<fd_chem::native_receptor::PreparedReceptor, NativeReceptorError>,
               body: &str| f(with_ions(body).as_bytes(), &o).unwrap();
    // Plain, EDO/GOL (with and without the GOL-OH option), SO4, EDO/GOL + SO4.
    let plain = with("", ReceptorComposition::default());
    same(&plain.receptor, &old(prepare_pdb_receptor, ""), "plain");
    let pocket = pocket_solvent();
    for c in [
        ReceptorComposition {
            solvent: true,
            ..Default::default()
        },
        ReceptorComposition {
            model_gol_oh: true,
            ..Default::default()
        },
    ] {
        let n = with(&pocket, c);
        same(
            &n.receptor,
            &old(prepare_pdb_receptor_retaining_solvent, &pocket),
            "solvent",
        );
        assert!(n.modeled_gol_oh_hydrogens.is_empty() && n.retained_peg_groups.is_empty());
    }
    let so4_only = ReceptorComposition {
        sulfate: true,
        ..Default::default()
    };
    same(
        &with(&so4, so4_only).receptor,
        &old(prepare_pdb_receptor_retaining_sulfate, &so4),
        "sulfate",
    );
    let both = format!("{pocket}{so4}");
    for solvent in [(true, false), (false, true)] {
        let c = ReceptorComposition {
            solvent: solvent.0,
            model_gol_oh: solvent.1,
            sulfate: true,
            ..Default::default()
        };
        same(
            &with(&both, c).receptor,
            &old(prepare_pdb_receptor_retaining_solvent_and_sulfate, &both),
            "solvent+sulfate",
        );
    }
    // DMS with every old composition.
    for (solvent, sulfate, body) in [
        (false, false, dms.clone()),
        (true, false, format!("{pocket}{dms}")),
        (false, true, format!("{so4}{dms}")),
        (true, true, format!("{pocket}{so4}{dms}")),
    ] {
        let want = dms_with(&body, &o, DmsComposition { solvent, sulfate }).unwrap();
        let c = ReceptorComposition {
            solvent,
            sulfate,
            dms: true,
            ..Default::default()
        };
        same(&with(&body, c).receptor, &want, "dms");
    }
    // PEG: old API implies EDO/GOL; receipts and bytes match with PEG on.
    for n in [7, 17] {
        let body = format!(
            "{pocket}{}",
            peg_text_shift(120, 401, n, [-12.0, -9.0, 0.5])
        );
        let want = peg_ok(&body);
        let got = with(
            &body,
            ReceptorComposition {
                solvent: true,
                peg: true,
                ..Default::default()
            },
        );
        same(&got.receptor, &want.receptor, "peg");
        assert_eq!(got.retained_peg_groups, want.retained_peg_groups);
        assert!(got.modeled_gol_oh_hydrogens.is_empty());
    }
    // PEG enabled on a source without PEG, and GOL-OH on a source without a
    // partial GOL, leave the bytes of the corresponding base entry untouched.
    let c = ReceptorComposition {
        peg: true,
        model_gol_oh: true,
        ..Default::default()
    };
    same(
        &with(&pocket, c).receptor,
        &old(prepare_pdb_receptor_retaining_solvent, &pocket),
        "no-op flags",
    );
}

#[test]
fn composed_controls_refuse_wrong_species_profile_drop_hetero_and_partial_gol() {
    let policy = |r: Result<fd_chem::native_receptor::ComposedReceptor, _>, needle: &str| match r {
        Err(NativeReceptorError::Policy(m)) => {
            assert!(m.contains(needle), "{m:?} lacks {needle:?}")
        }
        other => panic!("expected Policy {needle:?}, got {:?}", other.map(|_| ())),
    };
    let o = ion_options(FixedIonPolicy::ZincPdbHetatm);
    let body = mixed_roster([-12.0, -9.0, 0.5]);
    // Profile / drop-hetero are refused as soon as any component is enabled.
    for profile in [NativeProfile::Ad4, NativeProfile::FerrumS0] {
        let bad = NativeReceptorOptions {
            profile,
            ..o.clone()
        };
        policy(
            composed(&body, &bad, ALL_COMPONENTS),
            "generic vina and vinardo",
        );
    }
    let drop = NativeReceptorOptions {
        hetero: HeteroPolicy::DropSelected,
        ..o.clone()
    };
    policy(composed(&body, &drop, ALL_COMPONENTS), "--drop-hetero");
    // Wrong species stays refused with every component on.
    let pge = retained_text("PGE", 200, 700, &shifted(&EDO_XYZ, [-12.0, 12.0, 0.5]));
    policy(
        composed(&format!("{body}{pge}"), &o, ALL_COMPONENTS),
        "unsupported HETATM PGE",
    );
    // Partial GOL missing two hydrogens is not broadened by the GOL-OH option.
    let (two_missing, _) = gol_without(&["HO2", "HO3"], |_| {});
    match composed(&two_missing, &o, ALL_COMPONENTS) {
        Err(NativeReceptorError::Policy(m)) => assert!(m.contains("partial"), "{m}"),
        other => panic!("expected partial refusal, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn composed_pair_clash_guard_spans_gol_oh_and_peg_and_far_control_passes() {
    let (gol, _) = gol_without(&["HO3"], |_| {});
    let base = gol_model(&gol).unwrap();
    let ho3 = pdbqt_xyz(pdbqt_atom_line(
        &base.receptor.pdbqt,
        base.modeled_hydrogens[0].output_serial,
    ));
    let o3 = at(&model_gol(), "O3");
    let u = {
        let d = [0, 1, 2].map(|i| ho3[i] - o3[i]);
        let n = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        d.map(|v| v / n)
    };
    let o = NativeReceptorOptions::default();
    let c = ReceptorComposition {
        model_gol_oh: true,
        peg: true,
        ..Default::default()
    };
    // Control: PEG far from the GOL composes.
    let ok = composed(
        &format!(
            "{gol}{}",
            peg_from(&peg_rows(7, [-12.0, -9.0, 0.5]), 120, 401)
        ),
        &o,
        c,
    )
    .unwrap();
    assert_eq!(ok.modeled_gol_oh_hydrogens.len(), 1);
    assert_eq!(ok.retained_peg_groups.len(), 1);
    // Rigid PEG with one heavy atom 1.2 A beyond the modelled H (2.2 A from
    // O3, so no covalent-range hit): scan anchors/orientations for the guard.
    let mut seen = Vec::new();
    for &(_, pivot) in &PEG_ROWS[..7] {
        for k in 0..12 {
            let ang = k as f64 * std::f64::consts::PI / 6.0;
            let target = [0, 1, 2].map(|i| ho3[i] + u[i] * 1.2);
            let rows: Vec<(String, Xyz)> = PEG_ROWS[..7]
                .iter()
                .map(|&(n, p)| {
                    let rel = [0, 1, 2].map(|i| p[i] - pivot[i]);
                    let r = rot_about(rel, [0.3, 1.0, 0.6], ang);
                    (n.to_owned(), [0, 1, 2].map(|i| target[i] + r[i]))
                })
                .collect();
            match composed(&format!("{gol}{}", peg_from(&rows, 120, 401)), &o, c) {
                Err(NativeReceptorError::Geometry(m)) if m.contains("would lie") => return,
                other => seen.push(format!("{:?}", other.map(|_| ()))),
            }
        }
    }
    panic!("no placement hit the pair clash guard: {seen:#?}");
}

fn severe_fixture() -> PreparedMolecule {
    prepare_pdb_receptor(twenty_residue_pdb().as_bytes(), &Default::default())
        .expect("fixture prepares")
        .prepared
}

fn find(mol: &PreparedMolecule, chain: char, resseq: i32, name: &str) -> usize {
    let key = format!("{chain}{resseq:>4}");
    mol.atoms
        .iter()
        .position(|a| a.raw.atom_name.trim() == name && a.raw.raw_record[21..26] == key)
        .unwrap_or_else(|| panic!("{name} {key}"))
}

fn put(mol: &mut PreparedMolecule, i: usize, at: [f64; 3]) {
    let p = &mut mol.atoms[i].raw.position_angstrom;
    (p.x, p.y, p.z) = (at[0], at[1], at[2]);
}

/// Isolate `a` and `b` at `distance` along x, far from every fixture atom.
fn isolate_pair(mol: &mut PreparedMolecule, a: usize, b: usize, distance: f64) {
    isolate_pair_at(mol, a, b, distance, 500.0);
}

fn isolate_pair_at(mol: &mut PreparedMolecule, a: usize, b: usize, distance: f64, y: f64) {
    put(mol, a, [0.0, y, 500.0]);
    put(mol, b, [distance, y, 500.0]);
}

fn lys_asp(mol: &PreparedMolecule) -> (usize, usize) {
    // Standard Lys NZ and Asp OD2 with no declared bond, as in native PB2 7WKL.
    (find(mol, 'A', 15, "NZ"), find(mol, 'A', 13, "OD2"))
}

#[test]
fn severe_contact_reports_unbonded_n_o_at_exact_range_edge() {
    let mut mol = severe_fixture();
    assert_eq!(find_severe_undeclared_contact(&mol), Ok(None));
    let (nz, od2) = lys_asp(&mol);
    isolate_pair(&mut mol, nz, od2, 1.3815);
    let hit = find_severe_undeclared_contact(&mol).unwrap().unwrap();
    let (a, b) = (nz.min(od2), nz.max(od2));
    assert_eq!((hit.atom_a, hit.atom_b), (a, b));
    assert_eq!(
        (hit.serial_a, hit.serial_b),
        (mol.atoms[a].raw.serial, mol.atoms[b].raw.serial)
    );
    assert_eq!(hit.distance_angstrom, 1.3815);
    // Cordero N 0.71 + O 0.66 + 0.20 tolerance.
    assert!((hit.limit_angstrom - 1.57).abs() < 1e-12);
    let message = validate_no_severe_undeclared_contact(&mol)
        .unwrap_err()
        .to_string();
    assert!(message.contains(&format!("serial {}-{}", hit.serial_a, hit.serial_b)));
    assert!(matches!(
        validate_no_severe_undeclared_contact(&mol),
        Err(NativeReceptorError::Geometry(_))
    ));

    // Inclusive at the limit, clear one ulp beyond; C-C uses its own limit.
    isolate_pair(&mut mol, nz, od2, hit.limit_angstrom);
    assert!(find_severe_undeclared_contact(&mol).unwrap().is_some());
    let beyond = f64::from_bits(hit.limit_angstrom.to_bits() + 1);
    isolate_pair(&mut mol, nz, od2, beyond);
    assert_eq!(find_severe_undeclared_contact(&mol), Ok(None));
    let (ca, cb) = (find(&mol, 'A', 3, "CG1"), find(&mol, 'A', 4, "CD1"));
    isolate_pair_at(&mut mol, ca, cb, 1.72 - 1e-9, 700.0);
    assert!(find_severe_undeclared_contact(&mol).unwrap().is_some());
    isolate_pair_at(&mut mol, ca, cb, 3.4, 700.0);
    assert_eq!(find_severe_undeclared_contact(&mol), Ok(None));
}

#[test]
fn severe_contact_honors_declared_peptide_and_disulfide_bonds() {
    let mol = severe_fixture();
    let (c, n) = (find(&mol, 'A', 1, "C"), find(&mol, 'A', 2, "N"));
    let (sa, sb) = (find(&mol, 'A', 9, "SG"), find(&mol, 'B', 1, "SG"));
    let dist = |i: usize, j: usize| {
        (mol.atoms[i].raw.position_angstrom - mol.atoms[j].raw.position_angstrom).norm()
    };
    assert!(dist(c, n) < 1.67 && dist(sa, sb) < 2.30);
    assert_eq!(find_severe_undeclared_contact(&mol), Ok(None));
    for (x, y, serials) in [(c, n, (c, n)), (sa, sb, (sa, sb))] {
        let mut stripped = mol.clone();
        let key = (x.min(y), x.max(y));
        stripped
            .bonds
            .retain(|b| (b.atom_a.min(b.atom_b), b.atom_a.max(b.atom_b)) != key);
        // The cached exclusions still list the pair: the graph is authoritative.
        assert!(stripped.bonded_exclusions.contains_key(&key));
        let hit = find_severe_undeclared_contact(&stripped).unwrap().unwrap();
        assert_eq!((hit.atom_a, hit.atom_b), key);
        assert_eq!(hit.serial_a, mol.atoms[serials.0].raw.serial);
    }
}

#[test]
fn severe_contact_first_violation_is_lowest_prepared_identity() {
    let mut mol = severe_fixture();
    let first = find(&mol, 'A', 1, "N");
    let lower = find(&mol, 'A', 13, "OD2");
    let higher = find(&mol, 'A', 15, "NZ");
    assert!(first < lower && lower < higher);
    // The negative-x cell is visited first, despite holding the higher index.
    put(&mut mol, first, [0.0, 500.0, 500.0]);
    put(&mut mol, lower, [1.4, 500.0, 500.0]);
    put(&mut mol, higher, [-1.4, 500.0, 500.0]);
    let hit: SevereContact = find_severe_undeclared_contact(&mol).unwrap().unwrap();
    assert_eq!((hit.atom_a, hit.atom_b), (first, lower));
}

#[test]
fn severe_contact_ignores_hetero_records_and_metals() {
    let mut mol = severe_fixture();
    let (nz, od2) = lys_asp(&mol);
    isolate_pair(&mut mol, nz, od2, 1.0);
    assert!(find_severe_undeclared_contact(&mol).unwrap().is_some());
    let mut hetero = mol.clone();
    hetero.atoms[od2].raw.record_kind = RecordKind::Hetatm;
    assert_eq!(find_severe_undeclared_contact(&hetero), Ok(None));
    hetero.atoms[od2].element = Element::Zn;
    assert_eq!(find_severe_undeclared_contact(&hetero), Ok(None));
    // A metal outside the C/N/O/S initial domain is not a candidate either.
    mol.atoms[od2].element = Element::Zn;
    assert_eq!(find_severe_undeclared_contact(&mol), Ok(None));
}

#[test]
fn severe_contact_rejects_unknown_connectivity_even_when_clear() {
    let base = severe_fixture();
    assert_eq!(find_severe_undeclared_contact(&base), Ok(None));
    for empty in [false, true] {
        let mut mol = base.clone();
        mol.provenance.bond_source = BondSource::Unknown;
        if empty {
            mol.bonds.clear();
            // Keep all candidates farther apart than the largest cutoff.
            for (i, atom) in mol.atoms.iter_mut().enumerate() {
                atom.raw.position_angstrom = fd_core::Vec3::new(i as f64 * 3.0, 0.0, 0.0);
            }
        }
        assert!(matches!(
            find_severe_undeclared_contact(&mol),
            Err(NativeReceptorError::Policy(_))
        ));
    }
}

#[test]
fn severe_contact_rejects_unsupported_role_graph_and_geometry() {
    let base = severe_fixture();
    let mut ligand = base.clone();
    ligand.provenance.role = MoleculeRole::Ligand;
    assert!(matches!(
        find_severe_undeclared_contact(&ligand),
        Err(NativeReceptorError::Policy(_))
    ));
    let mut bad = base.clone();
    bad.bonds[0].atom_b = bad.atoms.len();
    assert!(matches!(
        find_severe_undeclared_contact(&bad),
        Err(NativeReceptorError::Chemistry(_))
    ));
    let mut dup = base.clone();
    let first = dup.bonds[0];
    dup.bonds.push(Bond {
        atom_a: first.atom_b,
        atom_b: first.atom_a,
        ..first
    });
    assert!(matches!(
        find_severe_undeclared_contact(&dup),
        Err(NativeReceptorError::Chemistry(_))
    ));
    let mut slot = base.clone();
    slot.bonds[0].atom_a = slot.bonds[0].atom_b;
    assert!(matches!(
        find_severe_undeclared_contact(&slot),
        Err(NativeReceptorError::Chemistry(_))
    ));
    let mut many = base.clone();
    many.bonds
        .resize(MAX_SEVERE_CONTACT_BONDS + 1, many.bonds[0]);
    assert!(matches!(
        find_severe_undeclared_contact(&many),
        Err(NativeReceptorError::Limit(_))
    ));
    for bad_value in [f64::NAN, f64::INFINITY, 2.0e6] {
        // Even a HETATM atom must have usable coordinates: no false clear.
        let mut bad = base.clone();
        let i = find(&bad, 'A', 13, "OD2");
        bad.atoms[i].raw.record_kind = RecordKind::Hetatm;
        put(&mut bad, i, [bad_value, 0.0, 0.0]);
        assert!(matches!(
            find_severe_undeclared_contact(&bad),
            Err(NativeReceptorError::Geometry(_))
        ));
    }
    let mut big = base.clone();
    let atom = big.atoms[0].clone();
    big.atoms
        .resize(fd_chem::native_receptor::MAX_RECEPTOR_ATOMS + 1, atom);
    assert!(matches!(
        find_severe_undeclared_contact(&big),
        Err(NativeReceptorError::Limit(_))
    ));
}

/// Cutoff for an S-S pair, taken from the reported contact limit.
fn sulfur_pair(mol: &mut PreparedMolecule) -> (usize, usize, f64) {
    let (a, b) = lys_asp(mol);
    mol.atoms[a].element = Element::S;
    mol.atoms[b].element = Element::S;
    isolate_pair(mol, a, b, 2.0);
    let hit = find_severe_undeclared_contact(mol).unwrap().unwrap();
    assert!((hit.limit_angstrom - 2.30).abs() < 1e-12);
    (a, b, hit.limit_angstrom)
}

#[test]
fn severe_contact_cell_boundary_is_inclusive_and_exact() {
    let mut mol = severe_fixture();
    let (a, b, limit) = sulfur_pair(&mut mol);
    // Straddle the cell -1/0 boundary: -1e-17 floors to cell -1; the cell width
    // exceeds the cutoff, so the cutoff point stays in cell 0.
    for (x0, x1, expect) in [
        (-1e-17, limit, true),
        (-1e-17, 2.3000000000000003, limit >= 2.3000000000000003),
        (0.0, f64::from_bits(limit.to_bits() + 1), false),
    ] {
        put(&mut mol, a, [x0, 500.0, 500.0]);
        put(&mut mol, b, [x1, 500.0, 500.0]);
        assert_eq!(
            find_severe_undeclared_contact(&mol).unwrap().is_some(),
            expect,
            "{x0} {x1}"
        );
    }
}

/// Append an isolated `HETATM` link atom far from the fixture.
fn add_link(mol: &mut PreparedMolecule, slot: usize) -> usize {
    let mut atom = mol.atoms[0].clone();
    atom.raw.record_kind = RecordKind::Hetatm;
    atom.element = Element::Zn;
    atom.raw.position_angstrom = fd_core::Vec3::new(0.0, 900.0, 40.0 * slot as f64);
    mol.atoms.push(atom);
    mol.atoms.len() - 1
}

fn link(mol: &mut PreparedMolecule, a: usize, b: usize) {
    mol.bonds.push(Bond {
        atom_a: a,
        atom_b: b,
        order: BondOrder::Single,
        aromatic: false,
        rotatable: false,
    });
}

#[test]
fn severe_contact_uses_graph_depth_not_cached_exclusions() {
    let base = severe_fixture();
    let (nz, od2) = lys_asp(&base);
    let key = (nz.min(od2), nz.max(od2));

    // A forged cache entry cannot hide a pair that has no bond path.
    let mut forged = base.clone();
    isolate_pair(&mut forged, nz, od2, 1.4);
    forged.bonded_exclusions.insert(key, 1);
    assert!(find_severe_undeclared_contact(&forged).unwrap().is_some());

    // Genuine paths through HETATM intermediates exclude the pair with an
    // empty cache; a fourth bond does not, even with a stale cache entry.
    for (edges, excluded) in [(2, true), (3, true), (4, false)] {
        let mut mol = base.clone();
        isolate_pair(&mut mol, nz, od2, 1.4);
        mol.bonded_exclusions.remove(&key);
        let mut prev = nz;
        for slot in 1..edges {
            let h = add_link(&mut mol, slot);
            link(&mut mol, prev, h);
            prev = h;
        }
        link(&mut mol, prev, od2);
        assert_eq!(
            find_severe_undeclared_contact(&mol).unwrap().is_none(),
            excluded,
            "{edges} edges"
        );
        if !excluded {
            mol.bonded_exclusions.insert(key, 3);
            assert!(find_severe_undeclared_contact(&mol).unwrap().is_some());
        }
    }
}

mod spectator_ion_cleanup {
    use fd_chem::native_receptor::cleanup::{
        clean_isolated_spectator_ions, IonRetention, SpectatorIonCleanupScope, CLEANUP_SCOPE_ID,
    };
    use fd_chem::sha256_hex;
    use fd_core::Vec3;
    use fd_scoring::{ScorerProfileId, SearchBox};

    fn scope() -> SpectatorIonCleanupScope {
        SpectatorIonCleanupScope {
            search_box: SearchBox::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(10.0, 10.0, 10.0))
                .unwrap(),
            max_grid_spacing_angstrom: 1.0,
            profiles: vec![ScorerProfileId::Vina, ScorerProfileId::Vinardo],
        }
    }

    fn het(serial: i64, name: &str, res: &str, seq: i32, x: f64, elem: &str, chg: &str) -> String {
        format!(
            "HETATM{serial:>5} {name:<4} {res:>3} A{seq:>4}    {x:8.3}{:8.3}{:8.3}  1.00 20.00          {elem:>2}{chg:>2}",
            0.0, 0.0
        )
    }

    fn protein() -> String {
        "ATOM      1  CA  GLY A   1       0.000   0.000   0.000  1.00 10.00           C".to_owned()
    }

    fn file(lines: &[String], eol: &str) -> Vec<u8> {
        (lines.join(eol) + eol).into_bytes()
    }

    #[test]
    fn removes_far_ion_preserving_bytes_crlf_and_receipt() {
        let lines = [
            protein(),
            "REMARK keep me".to_owned(),
            het(2, "CL", "CL", 301, 40.0, "Cl", "1-"),
            het(3, "ZN", "ZN", 302, 40.0, "Zn", "2+"),
            "END".to_owned(),
        ];
        let src = file(&lines, "\r\n");
        let mut requested = scope();
        requested.search_box.penalty_stiffness = 42.0;
        requested.profiles.reverse();
        let out = clean_isolated_spectator_ions(&src, &requested).unwrap();
        let expected = file(
            &[
                lines[0].clone(),
                lines[1].clone(),
                lines[3].clone(),
                lines[4].clone(),
            ],
            "\r\n",
        );
        assert_eq!(out.cleaned_bytes, expected);
        assert_eq!(out.scope_id, CLEANUP_SCOPE_ID);
        assert_eq!(out.search_box, requested.search_box);
        assert_eq!(out.profiles, requested.profiles);
        assert_eq!(
            out.max_grid_spacing_angstrom,
            requested.max_grid_spacing_angstrom
        );
        assert_eq!(out.original_sha256, sha256_hex(&src));
        assert_eq!(out.derived_sha256, sha256_hex(&expected));
        assert_eq!(out.removed.len(), 1);
        let r = &out.removed[0];
        assert_eq!((r.serial, r.line, r.residue_seq), (2, 3, 301));
        assert!((r.box_distance_angstrom - 35.0).abs() < 1e-9);
        assert_eq!(out.cutoff_angstrom, 8.0);
        assert!(out.required_clearance_angstrom > 8.0 + 3f64.sqrt());
    }

    #[test]
    fn near_or_padded_boundary_ions_are_unchanged_with_same_sha() {
        // Box edge at 5; padded clearance 8 + sqrt(3) = 9.7320508...
        for x in [6.0, 14.0, 14.732] {
            let src = file(&[protein(), het(2, "NA", "NA", 301, x, "Na", "1+")], "\n");
            let out = clean_isolated_spectator_ions(&src, &scope()).unwrap();
            assert!(out.removed.is_empty(), "x={x}");
            assert_eq!(out.cleaned_bytes, src);
            assert_eq!(out.derived_sha256, out.original_sha256);
            assert_eq!(out.retained[0].reason, IonRetention::WithinPaddedCutoff);
        }
        let src = file(&[protein(), het(2, "K", "K", 301, 14.733, "K", "")], "\n");
        let out = clean_isolated_spectator_ions(&src, &scope()).unwrap();
        assert_eq!(out.removed.len(), 1);
    }

    #[test]
    fn comparisons_keep_large_finite_distances_and_bounds_in_range() {
        let src = file(
            &[protein(), het(2, "CL", "CL", 301, 40.0, "Cl", "1-")],
            "\n",
        );
        let mut requested = scope();
        requested.search_box.center.x = 1e200;
        requested.max_grid_spacing_angstrom = 1e199;
        let out = clean_isolated_spectator_ions(&src, &requested).unwrap();
        assert_eq!(out.removed[0].box_distance_angstrom, 1e200);
        assert!(out.required_clearance_angstrom.is_finite());

        requested.max_grid_spacing_angstrom = 1e200;
        let out = clean_isolated_spectator_ions(&src, &requested).unwrap();
        assert_eq!(out.cleaned_bytes, src);
        assert_eq!(out.retained[0].reason, IonRetention::WithinPaddedCutoff);
    }

    #[test]
    fn bonded_and_cross_record_ions_are_retained() {
        let ion = het(2, "CL", "CL", 301, 40.0, "Cl", "1-");
        let anisou = "ANISOU    2  CL    CL A 301     1000   1000   1000      0      0      0";
        let cases: Vec<Vec<String>> = vec![
            vec![protein(), ion.clone(), "CONECT    2    1".to_owned()],
            vec![protein(), ion.clone(), "CONECT    1    2".to_owned()],
            vec![protein(), ion.clone(), anisou.to_owned()],
            vec![
                "HET     CL  A 301       1".to_owned(),
                protein(),
                ion.clone(),
            ],
            vec![
                "LINK         CA  GLY A   1                CL    CL A 301".to_owned(),
                protein(),
                ion.clone(),
            ],
            vec![
                protein(),
                ion.clone(),
                "MASTER        0    0    1".to_owned(),
            ],
        ];
        for lines in cases {
            let src = file(&lines, "\n");
            let out = clean_isolated_spectator_ions(&src, &scope()).unwrap();
            assert!(out.removed.is_empty(), "{lines:?}");
            assert_eq!(out.cleaned_bytes, src);
            assert_eq!(out.retained.len(), 1);
        }
        // Unrelated ANISOU for another atom does not protect the ion.
        let other = "ANISOU    1  CA  GLY A   1     1000   1000   1000      0      0      0";
        let src = file(&[protein(), other.to_owned(), ion], "\n");
        assert_eq!(
            clean_isolated_spectator_ions(&src, &scope())
                .unwrap()
                .removed
                .len(),
            1
        );
    }

    #[test]
    fn fixed_column_link_protects_only_the_referenced_site() {
        let link = format!(
            "LINK        {:4}{}{:3} A{:>4}{:16}{:4} {} A{:>4}",
            "  CL", 'A', "CL", 301, "", " CA ", "GLY", 1
        );
        assert_eq!(&link[12..20], "  CLACL ");
        assert!(!link.split_whitespace().any(|word| word == "CL"));
        let linked = het(2, "CL", "CL", 301, 40.0, "Cl", "1-");
        let unrelated = het(3, "CL", "CL", 302, 41.0, "Cl", "1-");
        let expected = [link, protein(), linked];
        let src = file(&[expected.as_slice(), &[unrelated]].concat(), "\r\n");
        let out = clean_isolated_spectator_ions(&src, &scope()).unwrap();
        assert_eq!(out.cleaned_bytes, file(&expected, "\r\n"));
        assert_eq!(out.removed[0].serial, 3);
        assert!(matches!(
            out.retained[0].reason,
            IonRetention::CrossRecordReference(_)
        ));
    }

    #[test]
    fn malformed_named_record_protects_ions_and_preserves_annotation_bytes() {
        for record in ["LINK  unparsed", "SITE  unparsed", "HETNAM"] {
            let src = file(
                &[
                    record.to_owned(),
                    protein(),
                    het(2, "CL", "CL", 301, 40.0, "Cl", "1-"),
                ],
                "\r\n",
            );
            let out = clean_isolated_spectator_ions(&src, &scope()).unwrap();
            assert_eq!(out.cleaned_bytes, src, "{record}");
            assert!(out.removed.is_empty());
            assert!(matches!(
                out.retained[0].reason,
                IonRetention::CrossRecordReference(_)
            ));
        }
    }

    #[test]
    fn seqres_protects_declared_ions_and_holds_malformed_references() {
        let ion = het(2, "CL", "CL", 301, 40.0, "Cl", "1-");
        for (record, protects) in [
            ("SEQRES   1 A    2  GLY CL ", true),
            ("SEQRES   1 A    2  GLY", true),
            ("SEQRES   1 A    1  GLY", false),
        ] {
            let kept = [record.to_owned(), protein()];
            let src = file(&[kept.as_slice(), &[ion.clone()]].concat(), "\r\n");
            let out = clean_isolated_spectator_ions(&src, &scope()).unwrap();
            if protects {
                assert_eq!(out.cleaned_bytes, src, "{record}");
                assert!(matches!(
                    out.retained[0].reason,
                    IonRetention::CrossRecordReference(_)
                ));
            } else {
                assert_eq!(out.cleaned_bytes, file(&kept, "\r\n"));
            }
        }
    }

    #[test]
    fn ter_protects_logical_predecessor_and_explicit_residue() {
        let ion = het(2, "CL", "CL", 301, 40.0, "Cl", "1-");
        let ter = "TER       3       CL A 301";
        for lines in [
            vec![
                protein(),
                ion.clone(),
                "REMARK separator".into(),
                ter.into(),
            ],
            vec![protein(), ion.clone(), String::new(), "TER".into()],
            vec![ion.clone(), protein(), ter.into()],
            vec!["TER       3       CL A bad".into(), protein(), ion.clone()],
        ] {
            let src = file(&lines, "\r\n");
            let out = clean_isolated_spectator_ions(&src, &scope()).unwrap();
            assert_eq!(out.cleaned_bytes, src, "{lines:?}");
            assert_eq!(out.retained[0].reason, IonRetention::TerFollows);
        }
        let kept = [protein(), "TER       3      GLY A   1".into()];
        let src = file(&[kept.as_slice(), &[ion]].concat(), "\n");
        let out = clean_isolated_spectator_ions(&src, &scope()).unwrap();
        assert_eq!(out.cleaned_bytes, file(&kept, "\n"));
    }

    #[test]
    fn unqualified_ions_and_other_chemistry_are_retained() {
        let cases = [
            het(2, "CL", "CL", 301, 40.0, "Cl", "1+"),
            het(2, "CL", "CL", 301, 40.0, "Cl", "2-"),
            het(2, "CL", "CL", 301, 40.0, "Na", "1-"),
            het(2, "FE", "FE", 301, 40.0, "Fe", "3+"),
            het(2, "O", "HOH", 301, 40.0, "O", ""),
            het(2, "CL", "CL", 301, 40.0, "Cl", "1-").replace("  1.00", "  0.50"),
            het(2, "CL", "CL", 301, 40.0, "Cl", "1-").replace("CL    CL", "CL  A CL"),
        ];
        assert_ne!(cases[6], het(2, "CL", "CL", 301, 40.0, "Cl", "1-"));
        for ion in cases {
            let src = file(&[protein(), ion.clone()], "\n");
            let out = clean_isolated_spectator_ions(&src, &scope()).unwrap();
            assert!(out.removed.is_empty(), "{ion}");
            assert_eq!(out.cleaned_bytes, src);
        }
        // Residue shared with a second atom is not isolated.
        let src = file(
            &[
                protein(),
                het(2, "CL", "CL", 301, 40.0, "Cl", "1-"),
                het(3, "CL", "CL", 301, 41.0, "Cl", "1-"),
            ],
            "\n",
        );
        let out = clean_isolated_spectator_ions(&src, &scope()).unwrap();
        assert!(out.removed.is_empty());
        assert!(out
            .retained
            .iter()
            .all(|r| r.reason == IonRetention::NotMonatomicResidue));
    }

    #[test]
    fn invalid_source_scope_and_models_are_rejected() {
        let ion = het(2, "CL", "CL", 301, 40.0, "Cl", "1-");
        let bad = file(&[protein(), "BOGUS   record".to_owned(), ion.clone()], "\n");
        assert!(clean_isolated_spectator_ions(&bad, &scope()).is_err());
        let dup = file(
            &[protein(), het(1, "CL", "CL", 301, 40.0, "Cl", "1-")],
            "\n",
        );
        assert!(clean_isolated_spectator_ions(&dup, &scope()).is_err());
        let models = file(
            &[
                "MODEL        1".to_owned(),
                protein(),
                ion.clone(),
                "ENDMDL".to_owned(),
            ],
            "\n",
        );
        assert!(clean_isolated_spectator_ions(&models, &scope()).is_err());
        let src = file(&[protein(), ion], "\n");
        for spacing in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MAX] {
            let mut s = scope();
            s.max_grid_spacing_angstrom = spacing;
            assert!(clean_isolated_spectator_ions(&src, &s).is_err());
        }
        let mut s = scope();
        s.search_box.center = Vec3::new(f64::MAX, f64::MAX, 0.0);
        assert!(clean_isolated_spectator_ions(&src, &s).is_err());
        let mut s = scope();
        s.profiles.clear();
        assert!(clean_isolated_spectator_ions(&src, &s).is_err());
    }
}
