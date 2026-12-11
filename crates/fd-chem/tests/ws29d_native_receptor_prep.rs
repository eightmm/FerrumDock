//! Integration tests for WS29-D pure-Rust Gasteiger-Marsili standard-protein
//! receptor preparation (`fd_chem::native_receptor`).

use fd_chem::gateway::PdbModelSelection;
use fd_chem::molecule::{Bond, BondOrder, MoleculeRole};
use fd_chem::native_ligand::NativeProfile;
use fd_chem::native_receptor::geometry::{
    find_severe_undeclared_contact, validate_no_severe_undeclared_contact, SevereContact,
    MAX_SEVERE_CONTACT_BONDS,
};
use fd_chem::native_receptor::{
    prepare_mmcif_receptor, prepare_pdb_receptor, AltlocPolicy, DisulfidePolicy, HeteroPolicy,
    HistidineState, NativeReceptorError, NativeReceptorOptions, TerminiPolicy,
};
use fd_chem::{
    load_prepared_molecule, BondSource, Element, HydrogenPolicy, PreparedMolecule, RecordKind,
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
    // Straddle two cell boundaries: -1e-17 floors to -1, the cutoff lands in cell 1.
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
