//! Integration tests for WS29-D pure-Rust Gasteiger-Marsili standard-protein
//! receptor preparation (`fd_chem::native_receptor`).

use fd_chem::gateway::PdbModelSelection;
use fd_chem::native_ligand::NativeProfile;
use fd_chem::native_receptor::{
    prepare_mmcif_receptor, prepare_pdb_receptor, AltlocPolicy, DisulfidePolicy, HeteroPolicy,
    HistidineState, NativeReceptorError, NativeReceptorOptions, TerminiPolicy,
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
