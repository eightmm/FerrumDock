//! Integration tests for WS29-D pure-Rust Gasteiger-Marsili standard-protein
//! receptor preparation (`fd_chem::native_receptor`).

use fd_chem::gateway::PdbModelSelection;
use fd_chem::native_ligand::NativeProfile;
use fd_chem::native_receptor::{
    prepare_mmcif_receptor, prepare_pdb_receptor, AltlocPolicy, DisulfidePolicy, FixedIonPolicy,
    HeteroPolicy, HistidineState, NativeReceptorError, NativeReceptorOptions, TerminiPolicy,
};
use fd_chem::{load_prepared_molecule, HydrogenPolicy};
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
