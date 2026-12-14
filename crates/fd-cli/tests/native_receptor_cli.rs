//! End-to-end 100% pure-Rust CLI coverage (`prepare-receptor-native` +
//! `prepare-ligand-native` -> `inspect-prepared` -> `score-complex` -> `dock`)
//! with zero Python/RDKit/Meeko/AmberTools dependency.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .env_clear()
        .args(args)
        .output()
        .unwrap()
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "ferrumdock-native-receptor-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn assert_ok(output: &Output) {
    assert!(output.status.success(), "{}", stderr(output));
}

const MINI_RECEPTOR_PDB: &str = "\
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
END
";

#[test]
fn pure_rust_receptor_and_ligand_end_to_end_score_and_dock() {
    let scratch = Scratch::new("e2e");
    let pdb = scratch.path("mini.pdb");
    fs::write(&pdb, MINI_RECEPTOR_PDB).unwrap();
    let rec_dir = scratch.path("receptor");
    let lig_dir = scratch.path("ligand");
    let lig_ad4_dir = scratch.path("ligand_ad4");
    let dock_dir = scratch.path("dock");
    let box_json = scratch.path("box.json");
    fs::write(
        &box_json,
        "{\"center\": [2.0, 2.0, 5.0], \"size\": [16.0, 16.0, 16.0]}\n",
    )
    .unwrap();

    assert_ok(&bin(&[
        "prepare-receptor-native",
        "--pdb",
        &pdb,
        "--chains",
        "A",
        "--termini",
        "charged",
        "--out-dir",
        &rec_dir,
    ]));
    for name in ["receptor.pdbqt", "receptor.fdmol", "preparation.json"] {
        assert!(Path::new(&rec_dir).join(name).is_file(), "{name}");
    }
    let report = fs::read_to_string(Path::new(&rec_dir).join("preparation.json")).unwrap();
    assert!(
        report.contains("ferrumdock-native-receptor-preparation-v1"),
        "{report}"
    );
    assert!(report.contains("GasteigerMarsili12V1"), "{report}");

    let rec_fdmol = format!("{rec_dir}/receptor.fdmol");
    assert_ok(&bin(&["inspect-prepared", &rec_fdmol]));

    assert_ok(&bin(&[
        "prepare-ligand-native",
        "--smiles",
        "OCCc1ccccc1C(N)=O",
        "--out-dir",
        &lig_dir,
        "--seed",
        "1",
    ]));
    assert_ok(&bin(&[
        "prepare-ligand-native",
        "--smiles",
        "OCCO",
        "--scoring",
        "ad4",
        "--out-dir",
        &lig_ad4_dir,
        "--seed",
        "1",
    ]));

    let lig_fdmol = format!("{lig_dir}/ligand.fdmol");
    let lig_ad4_fdmol = format!("{lig_ad4_dir}/ligand.fdmol");
    for scoring in ["vina", "vinardo"] {
        assert_ok(&bin(&[
            "score-complex",
            "--receptor",
            &rec_fdmol,
            "--ligand",
            &lig_fdmol,
            "--scoring",
            scoring,
        ]));
    }
    assert_ok(&bin(&[
        "score-complex",
        "--receptor",
        &rec_fdmol,
        "--ligand",
        &lig_ad4_fdmol,
        "--scoring",
        "ad4",
    ]));

    assert_ok(&bin(&[
        "dock",
        "--receptor",
        &rec_fdmol,
        "--ligand",
        &lig_fdmol,
        "--box-json",
        &box_json,
        "--out-dir",
        &dock_dir,
        "--backend",
        "cpu",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "4",
        "--local-evals",
        "16",
        "--seed",
        "1",
    ]));
    assert!(
        fs::metadata(Path::new(&dock_dir).join("poses.pdbqt"))
            .unwrap()
            .len()
            > 0
    );
}

#[test]
fn overwrite_and_fail_closed_cli_guards() {
    let scratch = Scratch::new("guards");
    let pdb = scratch.path("mini.pdb");
    fs::write(&pdb, MINI_RECEPTOR_PDB).unwrap();
    let rec_dir = scratch.path("receptor");

    assert_ok(&bin(&[
        "prepare-receptor-native",
        "--pdb",
        &pdb,
        "--out-dir",
        &rec_dir,
    ]));
    let blocked = bin(&[
        "prepare-receptor-native",
        "--pdb",
        &pdb,
        "--out-dir",
        &rec_dir,
    ]);
    assert_eq!(blocked.status.code(), Some(2));
    assert!(stderr(&blocked).contains("--overwrite"));

    assert_ok(&bin(&[
        "prepare-receptor-native",
        "--pdb",
        &pdb,
        "--his-state",
        "hip",
        "--out-dir",
        &rec_dir,
        "--overwrite",
    ]));

    let bad = bin(&[
        "prepare-receptor-native",
        "--pdb",
        &pdb,
        "--chains",
        "Z",
        "--out-dir",
        &scratch.path("bad"),
    ]);
    assert!(!bad.status.success());
    assert!(!Path::new(&scratch.path("bad"))
        .join("receptor.pdbqt")
        .exists());
}

fn pdb_line(serial: usize, name: &str, res: &str, chain: char, seq: i32, p: [f64; 3]) -> String {
    let el = &name[..1];
    format!(
        "ATOM  {serial:>5}  {name:<3} {res:3} {chain}{seq:>4}    {:8.3}{:8.3}{:8.3}  1.00 10.00          {el:>2}\n",
        p[0], p[1], p[2]
    )
}

/// Single-residue CYS chains; chain B (and C) are point reflections of chain A
/// through a point `sg_gap` from A's SG, so SG-SG is exactly `sg_gap` apart.
fn cys_chain_pdb(reflect_dirs: &[[f64; 3]], sg_gap: f64) -> String {
    let atoms: [(&str, [f64; 3]); 6] = [
        ("N", [-1.5, 0.0, 0.0]),
        ("CA", [0.0, 1.4, 0.0]),
        ("C", [1.5, 0.0, 0.0]),
        ("O", [1.5, -1.2, 0.0]),
        ("CB", [0.0, 2.9, 0.0]),
        ("SG", [1.0, 3.9, 1.0]),
    ];
    let sg = atoms[5].1;
    let mut out = String::new();
    let mut serial = 0;
    let mut emit = |chain: char, f: &dyn Fn([f64; 3]) -> [f64; 3]| {
        for (name, p) in &atoms {
            serial += 1;
            out.push_str(&pdb_line(serial, name, "CYS", chain, 1, f(*p)));
        }
        out.push_str("TER\n");
    };
    emit('A', &|p| p);
    for (i, dir) in reflect_dirs.iter().enumerate() {
        let mid = [
            sg[0] + dir[0] * sg_gap / 2.0,
            sg[1] + dir[1] * sg_gap / 2.0,
            sg[2] + dir[2] * sg_gap / 2.0,
        ];
        emit((b'B' + i as u8) as char, &|p| {
            [
                2.0 * mid[0] - p[0],
                2.0 * mid[1] - p[1],
                2.0 * mid[2] - p[2],
            ]
        });
    }
    out.push_str("END\n");
    out
}

fn prepare(pdb: &str, dir: &str, extra: &[&str]) -> Output {
    let mut args = vec!["prepare-receptor-native", "--pdb", pdb, "--out-dir", dir];
    args.extend_from_slice(extra);
    bin(&args)
}

#[test]
fn disulfides_infer_is_opt_in_and_rejects_ambiguous_clusters() {
    let scratch = Scratch::new("disulfide-infer");
    let pair = scratch.path("pair.pdb");
    fs::write(&pair, cys_chain_pdb(&[[1.0, 0.0, 0.0]], 2.05)).unwrap();

    let declared = prepare(&pair, &scratch.path("declared"), &[]);
    assert!(!declared.status.success());
    assert!(
        stderr(&declared).contains("undeclared close CYS SG-SG contact"),
        "{}",
        stderr(&declared)
    );

    let dir = scratch.path("infer");
    assert_ok(&prepare(&pair, &dir, &["--disulfides", "infer"]));
    assert_ok(&bin(&[
        "inspect-prepared",
        &format!("{dir}/receptor.fdmol"),
    ]));
    let report = fs::read_to_string(format!("{dir}/preparation.json")).unwrap();
    assert!(report.contains("\"disulfide_count\": 1"), "{report}");
    assert!(
        report.contains("\"inferred_disulfides\": [{\"first\": \"A1\", \"second\": \"B1\""),
        "{report}"
    );
    let pdbqt = fs::read_to_string(format!("{dir}/receptor.pdbqt")).unwrap();
    assert!(pdbqt.contains("CYX"), "{pdbqt}");
    assert!(!pdbqt.contains(" HG "), "{pdbqt}");

    let triple = scratch.path("triple.pdb");
    fs::write(
        &triple,
        cys_chain_pdb(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 2.05),
    )
    .unwrap();
    let rejected = prepare(&triple, &scratch.path("triple"), &["--disulfides", "infer"]);
    assert!(!rejected.status.success());
    assert!(
        stderr(&rejected).contains("ambiguous CYS SG contacts"),
        "{}",
        stderr(&rejected)
    );
    assert!(!Path::new(&scratch.path("triple"))
        .join("receptor.pdbqt")
        .exists());
}

fn incomplete_far_pdb(offset_x: f64) -> String {
    let mut text = MINI_RECEPTOR_PDB.replace("END\n", "");
    let atoms: [(&str, [f64; 3]); 5] = [
        ("N", [-1.5, 0.0, 0.0]),
        ("CA", [0.0, 1.4, 0.0]),
        ("C", [1.5, 0.0, 0.0]),
        ("O", [1.5, -1.2, 0.0]),
        ("CB", [0.0, 2.9, 0.0]),
    ];
    for (i, (name, p)) in atoms.iter().enumerate() {
        text.push_str(&pdb_line(
            20 + i,
            name,
            "SER",
            'B',
            1,
            [p[0] + offset_x, p[1], p[2]],
        ));
    }
    text.push_str("TER\nEND\n");
    text
}

#[test]
fn omit_incomplete_outside_box_requires_distance_beyond_shell() {
    let scratch = Scratch::new("omit-incomplete");
    let box_json = scratch.path("box.json");
    fs::write(
        &box_json,
        "{\"center\": [3.0, 1.0, 0.0], \"size\": [10.0, 10.0, 10.0]}\n",
    )
    .unwrap();

    // Default stays strict regardless of distance.
    let far = scratch.path("far.pdb");
    fs::write(&far, incomplete_far_pdb(60.0)).unwrap();
    let strict = prepare(&far, &scratch.path("strict"), &[]);
    assert!(!strict.status.success());
    assert!(stderr(&strict).contains("missing required heavy atom"));

    let dir = scratch.path("far_out");
    assert_ok(&prepare(
        &far,
        &dir,
        &["--omit-incomplete-outside-box", &box_json],
    ));
    assert_ok(&bin(&[
        "inspect-prepared",
        &format!("{dir}/receptor.fdmol"),
    ]));
    let report = fs::read_to_string(format!("{dir}/preparation.json")).unwrap();
    assert!(report.contains("\"residue_count\": 2"), "{report}");
    assert!(
        report.contains("\"omitted_incomplete_residues\": [{\"chain\": \"B\", \"resseq\": 1, \"insertion_code\": null, \"resname\": \"SER\", \"missing_atoms\": [\"OG\"], \"min_distance_to_box_angstrom\":"),
        "{report}"
    );

    // Residue within the 8 A shell of the box still fails closed.
    let near = scratch.path("near.pdb");
    fs::write(&near, incomplete_far_pdb(14.0)).unwrap();
    let refused = prepare(
        &near,
        &scratch.path("near_out"),
        &["--omit-incomplete-outside-box", &box_json],
    );
    assert!(!refused.status.success());
    assert!(
        stderr(&refused).contains("min_distance_to_box"),
        "{}",
        stderr(&refused)
    );
    assert!(!Path::new(&scratch.path("near_out"))
        .join("receptor.pdbqt")
        .exists());
}

const ZN_SITE: &str =
    "HETATM   13 ZN    ZN A 101       3.000   6.000   2.000  1.00 20.00          ZN2+\n";

const MIXED_DIVALENT_SITES: &str = "\
HETATM   13 ZN    ZN A 101       3.000   6.000   2.000  1.00 20.00          ZN2+
HETATM   14 MG    MG A 102       6.000   6.000   2.000  1.00 20.00          MG2+
HETATM   15 CA    CA A 103       3.000   6.000   5.000  1.00 20.00          CA2+
HETATM   16 MN    MN A 104       6.000   6.000   5.000  1.00 20.00          MN2+
";

fn with_sites(sites: &str) -> String {
    MINI_RECEPTOR_PDB.replace("TER\nEND\n", &format!("TER\n{sites}END\n"))
}

fn field(report: &str, key: &str) -> f64 {
    report
        .lines()
        .find_map(|l| l.trim().strip_prefix(&format!("{key} = ")))
        .unwrap_or_else(|| panic!("{key} missing in {report}"))
        .parse()
        .unwrap()
}

#[test]
fn fixed_ion_policies_cli_prepare_score_and_dock_while_closing_ad4_and_ferrum() {
    let scratch = Scratch::new("fixed-ions-e2e");
    let zn_pdb = scratch.path("zn.pdb");
    let mixed_pdb = scratch.path("mixed.pdb");
    let plain_pdb = scratch.path("plain.pdb");
    fs::write(&zn_pdb, with_sites(ZN_SITE)).unwrap();
    fs::write(&mixed_pdb, with_sites(MIXED_DIVALENT_SITES)).unwrap();
    fs::write(&plain_pdb, MINI_RECEPTOR_PDB).unwrap();

    // Strict default rejects Zn and mixed divalent HETATM; --allow-fixed-zinc rejects MG/CA/MN.
    for (tag, pdb, extra) in [
        ("strict_zn", &zn_pdb, &[][..]),
        ("strict_mix", &mixed_pdb, &[][..]),
        ("zn_on_mix", &mixed_pdb, &["--allow-fixed-zinc"][..]),
    ] {
        let out = scratch.path(tag);
        let res = prepare(pdb, &out, extra);
        assert!(!res.status.success(), "{tag}");
        assert!(
            stderr(&res).contains("unsupported HETATM"),
            "{tag}: {}",
            stderr(&res)
        );
        assert!(!Path::new(&out).join("receptor.pdbqt").exists());
    }

    let (zn_dir, div_dir, plain_dir) = (
        scratch.path("zn"),
        scratch.path("divalent"),
        scratch.path("plain"),
    );
    assert_ok(&prepare(&zn_pdb, &zn_dir, &["--allow-fixed-zinc"]));
    assert_ok(&prepare(
        &mixed_pdb,
        &div_dir,
        &["--allow-fixed-divalent-ions"],
    ));
    assert_ok(&prepare(&plain_pdb, &plain_dir, &[]));

    let zn_report = fs::read_to_string(Path::new(&zn_dir).join("preparation.json")).unwrap();
    for needle in [
        "\"fixed_ion_policy\": \"zn-pdb-hetatm-v1\"",
        "\"charge_domain\": \"native-gasteiger12-fixed-formal-ion-v1\"",
        "\"ad4_compatible\": false",
        "\"fixed_ion_count\": 1",
        "\"source_serial\": 13",
        "\"source_line\": 14",
        "\"output_serial\": 18",
        "\"formal_charge_sum\": 2",
        "fixed-ions=zn-pdb-hetatm-v1",
    ] {
        assert!(zn_report.contains(needle), "{needle}\n{zn_report}");
    }
    let div_report = fs::read_to_string(Path::new(&div_dir).join("preparation.json")).unwrap();
    for needle in [
        "\"fixed_ion_policy\": \"divalent-pdb-hetatm-v1\"",
        "\"fixed_ion_count\": 4",
        "\"formal_charge_sum\": 8",
        "fixed-ions=divalent-pdb-hetatm-v1",
        "\"element\": \"Zn\"",
        "\"element\": \"Mg\"",
        "\"element\": \"Ca\"",
        "\"element\": \"Mn\"",
    ] {
        assert!(div_report.contains(needle), "{needle}\n{div_report}");
    }
    let div_pdbqt = fs::read_to_string(Path::new(&div_dir).join("receptor.pdbqt")).unwrap();
    for line in [
        "HETATM   18 ZN    ZN A 101       3.000   6.000   2.000  1.00  0.00    +2.000 Zn",
        "HETATM   19 MG    MG A 102       6.000   6.000   2.000  1.00  0.00    +2.000 Mg",
        "HETATM   20 CA    CA A 103       3.000   6.000   5.000  1.00  0.00    +2.000 Ca",
        "HETATM   21 MN    MN A 104       6.000   6.000   5.000  1.00  0.00    +2.000 Mn",
    ] {
        assert!(div_pdbqt.contains(line), "{line}\n{div_pdbqt}");
    }

    // Requested policy is recorded on Zn-only under divalent; ion-free opt-ins match plain bytes.
    let zn_under_div = scratch.path("zn_under_div");
    assert_ok(&prepare(
        &zn_pdb,
        &zn_under_div,
        &["--allow-fixed-divalent-ions"],
    ));
    assert!(
        fs::read_to_string(Path::new(&zn_under_div).join("preparation.json"))
            .unwrap()
            .contains("\"fixed_ion_policy\": \"divalent-pdb-hetatm-v1\"")
    );
    for (tag, flag) in [
        ("no_ion_zn", "--allow-fixed-zinc"),
        ("no_ion_div", "--allow-fixed-divalent-ions"),
    ] {
        let dir = scratch.path(tag);
        assert_ok(&prepare(&plain_pdb, &dir, &[flag]));
        for name in ["receptor.pdbqt", "receptor.fdmol", "preparation.json"] {
            assert_eq!(
                fs::read(Path::new(&dir).join(name)).unwrap(),
                fs::read(Path::new(&plain_dir).join(name)).unwrap(),
                "{tag}/{name}"
            );
        }
    }

    let (zn_fdmol, div_fdmol, plain_fdmol) = (
        format!("{zn_dir}/receptor.fdmol"),
        format!("{div_dir}/receptor.fdmol"),
        format!("{plain_dir}/receptor.fdmol"),
    );
    assert_ok(&bin(&["inspect-prepared", &zn_fdmol]));
    assert_ok(&bin(&["inspect-prepared", &div_fdmol]));

    let (lig_dir, lig_ad4_dir) = (scratch.path("lig"), scratch.path("lig_ad4"));
    assert_ok(&bin(&[
        "prepare-ligand-native",
        "--smiles",
        "OCCO",
        "--out-dir",
        &lig_dir,
        "--seed",
        "1",
    ]));
    assert_ok(&bin(&[
        "prepare-ligand-native",
        "--smiles",
        "OCCO",
        "--scoring",
        "ad4",
        "--out-dir",
        &lig_ad4_dir,
        "--seed",
        "1",
    ]));
    let (lig, lig_ad4) = (
        format!("{lig_dir}/ligand.fdmol"),
        format!("{lig_ad4_dir}/ligand.fdmol"),
    );

    for scoring in ["vina", "vinardo"] {
        for mode in ["direct", "grid"] {
            let score = |rec: &str| {
                let out = bin(&[
                    "score-complex",
                    "--receptor",
                    rec,
                    "--ligand",
                    &lig,
                    "--scoring",
                    scoring,
                    "--mode",
                    mode,
                ]);
                assert_ok(&out);
                String::from_utf8_lossy(&out.stdout).into_owned()
            };
            let (s_plain, s_zn, s_div) = (score(&plain_fdmol), score(&zn_fdmol), score(&div_fdmol));
            assert_eq!(
                field(&s_zn, "receptor_xs_sites"),
                field(&s_plain, "receptor_xs_sites") + 1.0
            );
            assert_eq!(
                field(&s_div, "receptor_xs_sites"),
                field(&s_plain, "receptor_xs_sites") + 4.0
            );
            assert!(
                (field(&s_zn, "intermolecular") - field(&s_plain, "intermolecular")).abs() > 1e-9
            );
        }
    }

    // Tiny CPU dock succeeds on the fixed-ion receptor.
    let box_json = scratch.path("box.json");
    fs::write(
        &box_json,
        "{\"center\": [2.0, 2.0, 5.0], \"size\": [16.0, 16.0, 16.0]}\n",
    )
    .unwrap();
    let dock_dir = scratch.path("dock");
    assert_ok(&bin(&[
        "dock",
        "--receptor",
        &zn_fdmol,
        "--ligand",
        &lig,
        "--box-json",
        &box_json,
        "--out-dir",
        &dock_dir,
        "--backend",
        "cpu",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "4",
        "--local-evals",
        "16",
        "--seed",
        "1",
    ]));
    assert!(
        fs::metadata(Path::new(&dock_dir).join("poses.pdbqt"))
            .unwrap()
            .len()
            > 0
    );

    // Reloaded fixed-ion receptors fail closed for AD4 and FerrumScore; plain native and pinned
    // external metal fixtures (3ptb Ca, mini_receptor Zn) keep AD4 open.
    for rec in [&zn_fdmol, &div_fdmol] {
        let ad4 = bin(&[
            "score-complex",
            "--receptor",
            rec,
            "--ligand",
            &lig_ad4,
            "--scoring",
            "ad4",
        ]);
        assert!(!ad4.status.success());
        assert!(stderr(&ad4).contains("fixed-ion"), "{}", stderr(&ad4));
        let ferrum = bin(&[
            "score-complex",
            "--receptor",
            rec,
            "--ligand",
            &lig,
            "--scoring",
            "ferrum-s0",
        ]);
        assert!(!ferrum.status.success());
    }
    assert_ok(&bin(&[
        "score-complex",
        "--receptor",
        &plain_fdmol,
        "--ligand",
        &lig_ad4,
        "--scoring",
        "ad4",
    ]));
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let lig_3ptb = root.join("fixtures/pdb_complexes/3ptb/ligand.fdmol");
    for rec_rel in [
        "fixtures/pdb_complexes/3ptb/receptor.fdmol",
        "fixtures/mini_receptor.fdmol",
    ] {
        assert_ok(&bin(&[
            "score-complex",
            "--receptor",
            root.join(rec_rel).to_str().unwrap(),
            "--ligand",
            lig_3ptb.to_str().unwrap(),
            "--scoring",
            "ad4",
        ]));
    }
}

#[test]
fn fixed_ion_cli_conflicts_bad_records_and_composable_receptor_policies() {
    let scratch = Scratch::new("fixed-ions-guards");
    let zn_pdb = scratch.path("zn.pdb");
    let mixed_pdb = scratch.path("mixed.pdb");
    let mmcif = scratch.path("x.cif");
    fs::write(&zn_pdb, with_sites(ZN_SITE)).unwrap();
    fs::write(&mixed_pdb, with_sites(MIXED_DIVALENT_SITES)).unwrap();
    fs::write(&mmcif, "data_x\n").unwrap();

    // Charge mismatch (MG1+), unsupported species (FE2+), and exact 8.3 coordinate
    // co-location (ion-ion and ion-polymer incl signed zero) fail closed with no partial output.
    for (tag, site, expect) in [
        (
            "bad_charge",
            "HETATM   13 MG    MG A 102       6.000   6.000   2.000  1.00 20.00          MG1+\n",
            "2+ formal charge",
        ),
        (
            "fe_closed",
            "HETATM   13 FE    FE A 105       6.000   6.000   2.000  1.00 20.00          FE2+\n",
            "unsupported HETATM FE",
        ),
        (
            "ion_ion_colocated",
            "HETATM   13 ZN    ZN A 101      3.0001  -0.000   2.000  1.00 20.00          ZN2+\n\
             HETATM   14 MG    MG A 102      3.0004   0.000   2.000  1.00 20.00          MG2+\n",
            "shares exact 8.3 PDBQT coordinate (3.000, 0.000, 2.000)",
        ),
        (
            "ion_polymer_colocated",
            "HETATM   13 ZN    ZN A 101     -0.0004   1.400  -0.000  1.00 20.00          ZN2+\n",
            "shares exact 8.3 PDBQT coordinate (0.000, 1.400, 0.000)",
        ),
    ] {
        let pdb = scratch.path(&format!("{tag}.pdb"));
        let out = scratch.path(&format!("{tag}_out"));
        fs::write(&pdb, with_sites(site)).unwrap();
        let res = prepare(&pdb, &out, &["--allow-fixed-divalent-ions"]);
        assert!(!res.status.success(), "{tag}");
        assert!(stderr(&res).contains(expect), "{tag}: {}", stderr(&res));
        assert!(!Path::new(&out).join("receptor.pdbqt").exists());
    }

    // Option conflicts return exit code 2 across both CLI entrypoints.
    for flag in ["--allow-fixed-zinc", "--allow-fixed-divalent-ions"] {
        for bad in [
            vec![
                "prepare-receptor-native",
                "--pdb",
                &mixed_pdb,
                flag,
                "--drop-hetero",
            ],
            vec!["prepare-receptor-native", "--mmcif", &mmcif, flag],
            vec![
                "prepare-receptor-native",
                "--pdb",
                &mixed_pdb,
                flag,
                "--scoring",
                "ad4",
            ],
            vec![
                "prepare-complex-native",
                "--pdb",
                &mixed_pdb,
                flag,
                "--drop-hetero",
                "--smiles",
                "OCCO",
            ],
            vec![
                "prepare-complex-native",
                "--mmcif",
                &mmcif,
                flag,
                "--smiles",
                "OCCO",
            ],
            vec![
                "prepare-complex-native",
                "--pdb",
                &mixed_pdb,
                flag,
                "--scoring",
                "ad4",
                "--smiles",
                "OCCO",
            ],
        ] {
            let out = scratch.path("conflict");
            let mut args = bad;
            args.extend(["--out-dir", &out]);
            let r = bin(&args);
            assert_eq!(r.status.code(), Some(2), "{args:?}: {}", stderr(&r));
            assert!(!Path::new(&out).join("receptor.pdbqt").exists());
        }
    }
    for cmd in [
        vec![
            "prepare-receptor-native",
            "--pdb",
            &mixed_pdb,
            "--allow-fixed-zinc",
            "--allow-fixed-divalent-ions",
        ],
        vec![
            "prepare-complex-native",
            "--pdb",
            &mixed_pdb,
            "--allow-fixed-zinc",
            "--allow-fixed-divalent-ions",
            "--smiles",
            "OCCO",
        ],
    ] {
        let out = scratch.path("mutex");
        let mut args = cmd;
        args.extend(["--out-dir", &out]);
        assert_eq!(bin(&args).status.code(), Some(2));
    }

    // prepare-complex-native succeeds for both opt-in policies.
    for (tag, pdb, flag, policy_id, count) in [
        ("c_zn", &zn_pdb, "--allow-fixed-zinc", "zn-pdb-hetatm-v1", 1),
        (
            "c_div",
            &mixed_pdb,
            "--allow-fixed-divalent-ions",
            "divalent-pdb-hetatm-v1",
            4,
        ),
    ] {
        let dir = scratch.path(tag);
        assert_ok(&bin(&[
            "prepare-complex-native",
            "--pdb",
            pdb,
            flag,
            "--smiles",
            "OCCO",
            "--seed",
            "1",
            "--out-dir",
            &dir,
        ]));
        let rep = fs::read_to_string(Path::new(&dir).join("complex-preparation.json")).unwrap();
        assert!(rep.contains(&format!("\"fixed_ion_policy\": \"{policy_id}\"")));
        assert!(rep.contains(&format!("\"fixed_ion_count\": {count}")));
    }

    // Composes cleanly with #207 --omit-incomplete-outside-box and --disulfides infer.
    let box_json = scratch.path("box.json");
    fs::write(
        &box_json,
        "{\"center\": [3.0, 1.0, 0.0], \"size\": [10.0, 10.0, 10.0]}\n",
    )
    .unwrap();
    let omit_pdb = scratch.path("omit.pdb");
    fs::write(
        &omit_pdb,
        incomplete_far_pdb(60.0)
            .replace("TER\nEND\n", &format!("TER\n{MIXED_DIVALENT_SITES}END\n")),
    )
    .unwrap();
    let omit_dir = scratch.path("omit_out");
    assert_ok(&prepare(
        &omit_pdb,
        &omit_dir,
        &[
            "--allow-fixed-divalent-ions",
            "--omit-incomplete-outside-box",
            &box_json,
        ],
    ));
    let omit_rep = fs::read_to_string(format!("{omit_dir}/preparation.json")).unwrap();
    assert!(
        omit_rep.contains("\"fixed_ion_count\": 4")
            && omit_rep.contains("\"omitted_incomplete_residues\": [{")
    );

    let cys_pdb = scratch.path("cys.pdb");
    fs::write(
        &cys_pdb,
        cys_chain_pdb(&[[1.0, 0.0, 0.0]], 2.05)
            .replace("END\n", &format!("{MIXED_DIVALENT_SITES}END\n")),
    )
    .unwrap();
    let cys_dir = scratch.path("cys_out");
    assert_ok(&prepare(
        &cys_pdb,
        &cys_dir,
        &["--allow-fixed-divalent-ions", "--disulfides", "infer"],
    ));
    let cys_rep = fs::read_to_string(format!("{cys_dir}/preparation.json")).unwrap();
    assert!(
        cys_rep.contains("\"fixed_ion_count\": 4") && cys_rep.contains("\"disulfide_count\": 1")
    );
    assert_ok(&bin(&[
        "inspect-prepared",
        &format!("{cys_dir}/receptor.fdmol"),
    ]));
}

const EDO_NEAR: &str = "\
HETATM   20  C1  EDO A 201       8.000   0.500   1.000  1.00 20.00           C
HETATM   21  O1  EDO A 201       7.300   1.700   1.300  1.00 20.00           O
HETATM   22  C2  EDO A 201       9.520   0.500   1.000  1.00 20.00           C
HETATM   23  O2  EDO A 201      10.220   1.700   0.700  1.00 20.00           O
";

#[test]
fn retain_edo_gol_is_an_explicit_recorded_opt_in_with_closed_conflicts() {
    let scratch = Scratch::new("retain-edo");
    let edo_pdb = scratch.path("edo.pdb");
    let plain_pdb = scratch.path("plain.pdb");
    fs::write(&edo_pdb, with_sites(EDO_NEAR)).unwrap();
    fs::write(&plain_pdb, MINI_RECEPTOR_PDB).unwrap();

    // Strict default still rejects any HETATM.
    let strict_dir = scratch.path("strict");
    let strict = prepare(&edo_pdb, &strict_dir, &[]);
    assert!(!strict.status.success());
    assert!(
        stderr(&strict).contains("unsupported HETATM"),
        "{}",
        stderr(&strict)
    );

    let dir = scratch.path("retained");
    assert_ok(&prepare(&edo_pdb, &dir, &["--retain-edo-gol"]));
    let report = fs::read_to_string(Path::new(&dir).join("preparation.json")).unwrap();
    assert!(
        report.contains("\"retained_solvent_policy\": \"edo-gol-ccd-v1\""),
        "{report}"
    );
    assert!(report.contains("\"retained_solvent_group_count\": 1"));
    assert!(report.contains("\"residue_name\": \"EDO\""));
    assert!(report.contains("\"source_serials\": [20, 21, 22, 23]"));
    assert!(report.contains("\"atom_names\": [\"C1\", \"O1\", \"C2\", \"O2\"]"));
    assert!(report.contains("\"output_serials\": ["));
    assert!(report.contains("retain-solvent=edo-gol-ccd-v1"));
    assert!(fs::read_to_string(Path::new(&dir).join("receptor.pdbqt"))
        .unwrap()
        .contains("HETATM"));

    // No solvent in the input: same molecule files as the default, empty receipt;
    // default reports carry no retention keys.
    let (default_dir, empty_dir) = (scratch.path("default"), scratch.path("empty"));
    assert_ok(&prepare(&plain_pdb, &default_dir, &[]));
    assert_ok(&prepare(&plain_pdb, &empty_dir, &["--retain-edo-gol"]));
    for name in ["receptor.pdbqt", "receptor.fdmol"] {
        assert_eq!(
            fs::read(Path::new(&default_dir).join(name)).unwrap(),
            fs::read(Path::new(&empty_dir).join(name)).unwrap()
        );
    }
    let default_report =
        fs::read_to_string(Path::new(&default_dir).join("preparation.json")).unwrap();
    assert!(!default_report.contains("retained_solvent"));
    let empty_report = fs::read_to_string(Path::new(&empty_dir).join("preparation.json")).unwrap();
    assert!(empty_report.contains("\"retained_solvent_groups\": []"));

    // Composes with an already-qualified fixed-ion policy and disulfide inference.
    let mixed_pdb = scratch.path("mixed.pdb");
    fs::write(&mixed_pdb, with_sites(&format!("{EDO_NEAR}{ZN_SITE}"))).unwrap();
    let both = scratch.path("both");
    assert_ok(&prepare(
        &mixed_pdb,
        &both,
        &[
            "--retain-edo-gol",
            "--allow-fixed-zinc",
            "--disulfides",
            "infer",
        ],
    ));
    let both_report = fs::read_to_string(Path::new(&both).join("preparation.json")).unwrap();
    assert!(both_report.contains("\"fixed_ion_count\": 1"));
    assert!(both_report.contains("\"retained_solvent_group_count\": 1"));
    // Without retention the same Zn-only run still rejects the EDO group.
    assert!(!prepare(
        &mixed_pdb,
        &scratch.path("zn_only"),
        &["--allow-fixed-zinc"]
    )
    .status
    .success());

    // Unsupported configurations fail closed with explicit usage errors.
    for (tag, extra) in [
        ("drop", vec!["--retain-edo-gol", "--drop-hetero"]),
        ("ad4", vec!["--retain-edo-gol", "--scoring", "ad4"]),
    ] {
        let out = scratch.path(tag);
        let res = prepare(&edo_pdb, &out, &extra);
        assert!(!res.status.success(), "{tag}");
        assert!(
            stderr(&res).contains("--retain-edo-gol"),
            "{tag}: {}",
            stderr(&res)
        );
        assert!(!Path::new(&out).join("receptor.pdbqt").exists());
    }
    let cif = scratch.path("x.cif");
    fs::write(&cif, "data_x\n").unwrap();
    let res = bin(&[
        "prepare-receptor-native",
        "--mmcif",
        &cif,
        "--out-dir",
        &scratch.path("cif"),
        "--retain-edo-gol",
    ]);
    assert!(!res.status.success());
    assert!(
        stderr(&res).contains("--retain-edo-gol requires --pdb"),
        "{}",
        stderr(&res)
    );

    for sub in ["prepare-receptor-native", "prepare-complex-native"] {
        let help = bin(&[sub, "--help"]);
        assert!(
            String::from_utf8_lossy(&help.stdout).contains("--retain-edo-gol"),
            "{sub}"
        );
    }
}

fn so4_at(serial: usize, seq: i32, s: [f64; 3]) -> String {
    let d = 0.849;
    let o = |sx: f64, sy: f64, sz: f64| [s[0] + sx * d, s[1] + sy * d, s[2] + sz * d];
    let atoms = [
        ("S", s),
        ("O1", o(1.0, 1.0, 1.0)),
        ("O2", o(1.0, -1.0, -1.0)),
        ("O3", o(-1.0, 1.0, -1.0)),
        ("O4", o(-1.0, -1.0, 1.0)),
    ];
    let lines: Vec<String> = atoms
        .iter()
        .enumerate()
        .map(|(i, (n, p))| {
            format!(
                "HETATM{:>5}  {n:<3} SO4 A{seq:>4}    {:8.3}{:8.3}{:8.3}  1.00 20.00          {:>2}\n",
                serial + i,
                p[0],
                p[1],
                p[2],
                &n[..1]
            )
        })
        .collect();
    lines.concat()
}

fn report_of(dir: &str) -> String {
    fs::read_to_string(Path::new(dir).join("preparation.json")).unwrap()
}

#[test]
fn retain_sulfate_is_an_explicit_recorded_opt_in_independent_of_edo_gol() {
    let scratch = Scratch::new("retain-sulfate");
    let so4 = so4_at(30, 301, [10.0, -6.0, 1.0]);
    let so4_pdb = scratch.path("so4.pdb");
    let both_pdb = scratch.path("both.pdb");
    let plain_pdb = scratch.path("plain.pdb");
    fs::write(&so4_pdb, with_sites(&so4)).unwrap();
    fs::write(&both_pdb, with_sites(&format!("{EDO_NEAR}{so4}"))).unwrap();
    fs::write(&plain_pdb, MINI_RECEPTOR_PDB).unwrap();

    // Off: sulfate fails closed like any other HETATM, nothing is written.
    let off = scratch.path("off");
    let res = prepare(&so4_pdb, &off, &[]);
    assert!(!res.status.success());
    assert!(
        stderr(&res).contains("unsupported HETATM"),
        "{}",
        stderr(&res)
    );
    assert!(!Path::new(&off).exists() || !Path::new(&off).join("receptor.pdbqt").exists());

    // On: versioned policy, count, per-atom source identity and charge receipts.
    let on = scratch.path("on");
    assert_ok(&prepare(&so4_pdb, &on, &["--retain-sulfate"]));
    let report = report_of(&on);
    for needle in [
        "\"retained_sulfate_policy\": \"so4-ccd-v1\"",
        "\"retained_sulfate_charge_domain\": \"native-gasteiger12-sulfate-approx-v1\"",
        "\"retained_sulfate_group_count\": 1",
        "\"atom_names\": [\"S\", \"O1\", \"O2\", \"O3\", \"O4\"]",
        "\"source_serials\": [30, 31, 32, 33, 34]",
        "\"source_ordinals\": [",
        "\"source_formal_charges\": [null, null, null, null, null]",
        "\"formal_charges\": [0, 0, 0, -1, -1]",
        "\"formal_total_e\": -2",
        "\"partial_charges_e\": [",
        "retain-sulfate=so4-ccd-v1",
    ] {
        assert!(report.contains(needle), "{needle}\n{report}");
    }
    assert!(
        !report.contains("retained_solvent"),
        "independent of EDO/GOL"
    );
    assert!(fs::read_to_string(Path::new(&on).join("receptor.pdbqt"))
        .unwrap()
        .contains("SO4"));

    // Requested with zero groups: explicit empty receipt, same molecule bytes as default.
    let (default_dir, empty_dir) = (scratch.path("default"), scratch.path("empty"));
    assert_ok(&prepare(&plain_pdb, &default_dir, &[]));
    assert_ok(&prepare(&plain_pdb, &empty_dir, &["--retain-sulfate"]));
    for name in ["receptor.pdbqt", "receptor.fdmol"] {
        assert_eq!(
            fs::read(Path::new(&default_dir).join(name)).unwrap(),
            fs::read(Path::new(&empty_dir).join(name)).unwrap(),
            "{name}"
        );
    }
    let empty_report = report_of(&empty_dir);
    assert!(empty_report.contains("\"retained_sulfate_policy\": \"so4-ccd-v1\""));
    assert!(empty_report.contains("\"retained_sulfate_group_count\": 0"));
    assert!(empty_report.contains("\"retained_sulfate_groups\": []"));
    assert!(!report_of(&default_dir).contains("sulfate"));

    // Independent toggles: EDO/GOL alone still rejects SO4; sulfate alone still
    // rejects EDO; both together keep each family's receipts.
    assert!(
        !prepare(&both_pdb, &scratch.path("edo_only"), &["--retain-edo-gol"])
            .status
            .success()
    );
    assert!(
        !prepare(&both_pdb, &scratch.path("so4_only"), &["--retain-sulfate"])
            .status
            .success()
    );
    let combined = scratch.path("combined");
    assert_ok(&prepare(
        &both_pdb,
        &combined,
        &["--retain-edo-gol", "--retain-sulfate", "--allow-fixed-zinc"],
    ));
    let combined_report = report_of(&combined);
    assert!(combined_report.contains("\"retained_solvent_group_count\": 1"));
    assert!(combined_report.contains("\"retained_sulfate_group_count\": 1"));

    // Closed conflicts fail before any output with a usage error naming the flag.
    let ad4 = ["--retain-sulfate", "--scoring", "ad4"];
    let drop = ["--retain-sulfate", "--drop-hetero"];
    for (tag, extra) in [("drop", &drop[..]), ("ad4", &ad4[..])] {
        let out = scratch.path(tag);
        let res = prepare(&so4_pdb, &out, extra);
        assert!(!res.status.success(), "{tag}");
        assert!(
            stderr(&res).contains("--retain-sulfate"),
            "{}",
            stderr(&res)
        );
        assert!(!Path::new(&out).join("receptor.pdbqt").exists());
    }
    let cif = scratch.path("x.cif");
    fs::write(&cif, "data_x\n").unwrap();
    let res = bin(&[
        "prepare-receptor-native",
        "--mmcif",
        &cif,
        "--out-dir",
        &scratch.path("cif"),
        "--retain-sulfate",
    ]);
    assert!(!res.status.success());
    assert!(
        stderr(&res).contains("--retain-sulfate requires --pdb"),
        "{}",
        stderr(&res)
    );

    // No clobber: an unsupported (partial) sulfate leaves an existing output intact.
    let partial_pdb = scratch.path("partial.pdb");
    let partial = so4.lines().take(4).collect::<Vec<_>>().join("\n") + "\n";
    fs::write(&partial_pdb, with_sites(&partial)).unwrap();
    let before = fs::read(Path::new(&on).join("receptor.pdbqt")).unwrap();
    let res = prepare(&partial_pdb, &on, &["--retain-sulfate", "--overwrite"]);
    assert!(!res.status.success());
    assert_eq!(
        fs::read(Path::new(&on).join("receptor.pdbqt")).unwrap(),
        before
    );

    for sub in ["prepare-receptor-native", "prepare-complex-native"] {
        let help = bin(&[sub, "--help"]);
        assert!(
            String::from_utf8_lossy(&help.stdout).contains("--retain-sulfate"),
            "{sub}"
        );
    }

    // Complex command: the same flag reaches the receptor report.
    let complex = scratch.path("complex");
    assert_ok(&bin(&[
        "prepare-complex-native",
        "--pdb",
        &both_pdb,
        "--smiles",
        "CCO",
        "--retain-edo-gol",
        "--retain-sulfate",
        "--out-dir",
        &complex,
    ]));
    let creport = fs::read_to_string(Path::new(&complex).join("complex-preparation.json")).unwrap();
    assert!(
        creport.contains("\"retained_sulfate_group_count\": 1"),
        "{creport}"
    );
    assert!(creport.contains("\"retained_solvent_group_count\": 1"));
}

const EDO_OBSERVED_H: &str = "\
HETATM   20  C1  EDO A 201       8.000   0.500   1.000  1.00 20.00           C
HETATM   21  O1  EDO A 201       7.300   1.700   1.300  1.00 20.00           O
HETATM   22  C2  EDO A 201       9.520   0.500   1.000  1.00 20.00           C
HETATM   23  O2  EDO A 201      10.220   1.700   0.700  1.00 20.00           O
HETATM   24  H11 EDO A 201       7.683   0.188   0.005  1.00 20.00           H
HETATM   25  H12 EDO A 201       7.683  -0.243   1.732  1.00 20.00           H
HETATM   26  HO1 EDO A 201       6.355   1.538   1.259  1.00 20.00           H
HETATM   27  H21 EDO A 201       9.837  -0.243   0.268  1.00 20.00           H
HETATM   28  H22 EDO A 201       9.837   0.188   1.995  1.00 20.00           H
HETATM   29  HO2 EDO A 201      11.165   1.538   0.741  1.00 20.00           H
";

#[test]
fn retain_edo_gol_reports_observed_source_hydrogens_and_rejects_partial_sets() {
    let scratch = Scratch::new("observed-h");
    let observed_pdb = scratch.path("observed.pdb");
    let modeled_pdb = scratch.path("modeled.pdb");
    let partial_pdb = scratch.path("partial.pdb");
    fs::write(&observed_pdb, with_sites(EDO_OBSERVED_H)).unwrap();
    fs::write(&modeled_pdb, with_sites(EDO_NEAR)).unwrap();
    let partial = EDO_OBSERVED_H
        .lines()
        .filter(|l| !l.contains(" H22 "))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    fs::write(&partial_pdb, with_sites(&partial)).unwrap();

    let observed = scratch.path("observed");
    assert_ok(&prepare(&observed_pdb, &observed, &["--retain-edo-gol"]));
    let report = report_of(&observed);
    assert!(
        report.contains("\"hydrogen_source\": \"observed-source\""),
        "{report}"
    );
    for name in ["H11", "H12", "HO1", "H21", "H22", "HO2"] {
        assert!(
            report.contains(&format!("\"atom_name\": \"{name}\"")),
            "{name}"
        );
    }
    assert!(report.contains("\"parent_atom_name\": \"C1\""));
    assert!(report.contains("\"parent_atom_name\": \"O2\""));
    // Polar H stay explicit; non-polar C-H merge into their parent carbon.
    assert!(report.contains("\"output_identity\": \"retained\""));
    assert!(report.contains("\"output_identity\": \"merged-into-parent\""));
    assert!(report.contains("\"transferred_charge_e\": "));
    assert!(report.contains("\"source_ordinal\": "));
    assert!(report.contains("\"source_formal_charge\": null"));
    assert!(report.contains("retain-solvent=edo-gol-ccd-v1"));

    // Heavy-only group: generated hydrogens are explicitly modeled, not observed.
    let modeled = scratch.path("modeled");
    assert_ok(&prepare(&modeled_pdb, &modeled, &["--retain-edo-gol"]));
    let modeled_report = report_of(&modeled);
    assert!(modeled_report.contains("\"hydrogen_source\": \"modeled-heavy-only\""));
    assert!(modeled_report.contains("\"source_hydrogens\": []"));
    assert!(!modeled_report.contains("observed-source"));

    // Observed H at the generated positions give the same atoms as heavy-only
    // (the molecule id embeds the source digest, so only atom records compare).
    let atoms = |dir: &str| -> Vec<String> {
        fs::read_to_string(Path::new(dir).join("receptor.pdbqt"))
            .unwrap()
            .lines()
            .filter(|l| l.starts_with("ATOM") || l.starts_with("HETATM"))
            .map(str::to_owned)
            .collect()
    };
    assert_eq!(atoms(&observed), atoms(&modeled));

    // A partial hydrogen set fails closed and never clobbers an existing output.
    let before = fs::read(Path::new(&observed).join("receptor.pdbqt")).unwrap();
    let res = prepare(
        &partial_pdb,
        &observed,
        &["--retain-edo-gol", "--overwrite"],
    );
    assert!(!res.status.success());
    assert_eq!(
        fs::read(Path::new(&observed).join("receptor.pdbqt")).unwrap(),
        before
    );
    assert_eq!(report_of(&observed), report);
}

const DMS_ROWS: [(&str, [f64; 3]); 10] = [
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

/// CCD DMS (4 heavy atoms, or 10 with the complete observed hydrogens), shifted in y.
fn dms_at(serial: usize, seq: i32, n: usize, dy: f64) -> String {
    let mut out = String::new();
    for (i, (name, p)) in DMS_ROWS[..n].iter().enumerate() {
        out.push_str(&format!(
            "HETATM{:>5} {name:<4} DMS A{seq:>4}    {:8.3}{:8.3}{:8.3}  1.00 20.00          {:>2}\n",
            serial + i,
            p[0],
            p[1] + dy,
            p[2],
            &name[..1]
        ));
    }
    out
}

#[test]
fn retain_dms_is_an_explicit_recorded_opt_in_composing_with_other_retention() {
    let scratch = Scratch::new("retain-dms");
    let dms4 = dms_at(40, 401, 4, -14.0);
    let dms10 = dms_at(40, 401, 10, -14.0);
    let (heavy_pdb, obs_pdb, plain_pdb, all_pdb) = (
        scratch.path("heavy.pdb"),
        scratch.path("obs.pdb"),
        scratch.path("plain.pdb"),
        scratch.path("all.pdb"),
    );
    fs::write(&heavy_pdb, with_sites(&dms4)).unwrap();
    fs::write(&obs_pdb, with_sites(&dms10)).unwrap();
    fs::write(&plain_pdb, MINI_RECEPTOR_PDB).unwrap();
    let so4 = so4_at(30, 301, [10.0, -6.0, 1.0]);
    fs::write(
        &all_pdb,
        with_sites(&format!("{ZN_SITE}{EDO_NEAR}{so4}{dms10}")),
    )
    .unwrap();

    // Off: DMS fails closed like any other HETATM; nothing is written.
    let off = scratch.path("off");
    let res = prepare(&heavy_pdb, &off, &[]);
    assert!(!res.status.success());
    assert!(
        stderr(&res).contains("unsupported HETATM"),
        "{}",
        stderr(&res)
    );
    assert!(!Path::new(&off).join("receptor.pdbqt").exists());

    // Heavy-only: four output atoms, modeled-heavy-only marker, empty H receipts.
    let heavy = scratch.path("heavy");
    assert_ok(&prepare(&heavy_pdb, &heavy, &["--retain-dms"]));
    let report = report_of(&heavy);
    for needle in [
        "\"retained_dms_policy\": \"dms-ccd-v1\"",
        "\"retained_dms_charge_domain\": \"native-gasteiger12-dms-approx-v1\"",
        "\"retained_dms_group_count\": 1",
        "\"residue_name\": \"DMS\"",
        "\"atom_names\": [\"S\", \"O\", \"C1\", \"C2\"]",
        "\"source_serials\": [40, 41, 42, 43]",
        "\"hydrogen_source\": \"modeled-heavy-only\", \"source_hydrogens\": []",
        "retain-dms=dms-ccd-v1",
    ] {
        assert!(report.contains(needle), "{needle}\n{report}");
    }
    assert!(!report.contains("retained_solvent") && !report.contains("retained_sulfate"));
    let pdbqt = fs::read_to_string(Path::new(&heavy).join("receptor.pdbqt")).unwrap();
    assert_eq!(pdbqt.lines().filter(|l| l.contains(" DMS ")).count(), 4);
    assert!(pdbqt.contains("native-gasteiger12-dms-approx-v1"));

    // Observed complete six H: true merged parent and transferred charge per hydrogen.
    let obs = scratch.path("obs");
    assert_ok(&prepare(&obs_pdb, &obs, &["--retain-dms"]));
    let report = report_of(&obs);
    assert!(
        report.contains("\"hydrogen_source\": \"observed-source\""),
        "{report}"
    );
    assert_eq!(
        report
            .matches("\"output_identity\": \"merged-into-parent\"")
            .count(),
        6
    );
    assert_eq!(report.matches("\"transferred_charge_e\": null").count(), 0);
    assert!(report.contains("\"atom_name\": \"H13\", \"parent_atom_name\": \"C1\""));
    assert!(report.contains("\"atom_name\": \"H23\", \"parent_atom_name\": \"C2\""));
    let pdbqt = fs::read_to_string(Path::new(&obs).join("receptor.pdbqt")).unwrap();
    assert_eq!(pdbqt.lines().filter(|l| l.contains(" DMS ")).count(), 4);

    // Requested with zero groups: explicit true-zero receipt; molecule bytes equal default.
    let (default_dir, empty_dir) = (scratch.path("default"), scratch.path("empty"));
    assert_ok(&prepare(&plain_pdb, &default_dir, &[]));
    assert_ok(&prepare(&plain_pdb, &empty_dir, &["--retain-dms"]));
    for name in ["receptor.pdbqt", "receptor.fdmol"] {
        assert_eq!(
            fs::read(Path::new(&default_dir).join(name)).unwrap(),
            fs::read(Path::new(&empty_dir).join(name)).unwrap(),
            "{name}"
        );
    }
    let empty_report = report_of(&empty_dir);
    assert!(empty_report.contains("\"retained_dms_policy\": \"dms-ccd-v1\""));
    assert!(empty_report.contains("\"retained_dms_group_count\": 0"));
    assert!(empty_report.contains("\"retained_dms_groups\": []"));
    assert!(!report_of(&default_dir).contains("dms"));

    // Every other opt-in is independent: DMS never admits EDO/SO4 and vice versa.
    for flag in ["--retain-edo-gol", "--retain-sulfate"] {
        assert!(
            !prepare(&heavy_pdb, &scratch.path("other"), &[flag])
                .status
                .success(),
            "{flag}"
        );
    }
    let all = scratch.path("all");
    assert!(
        !prepare(&all_pdb, &all, &["--retain-dms", "--allow-fixed-zinc"])
            .status
            .success()
    );
    assert_ok(&prepare(
        &all_pdb,
        &all,
        &[
            "--retain-dms",
            "--retain-edo-gol",
            "--retain-sulfate",
            "--allow-fixed-zinc",
        ],
    ));
    let report = report_of(&all);
    for needle in [
        "\"retained_dms_group_count\": 1",
        "\"retained_solvent_group_count\": 1",
        "\"retained_sulfate_group_count\": 1",
        "\"fixed_ion_count\": 1",
    ] {
        assert!(report.contains(needle), "{needle}\n{report}");
    }
    // Disjoint output identity across the retained families.
    let serials = |key: &str| -> Vec<usize> {
        let tail = &report[report.find(key).unwrap()..];
        let tail = &tail[tail.find("\"output_serials\": [").unwrap() + 19..];
        tail[..tail.find(']').unwrap()]
            .split(", ")
            .map(|n| n.parse().unwrap())
            .collect()
    };
    let (dms, edo, so) = (
        serials("\"retained_dms_groups\""),
        serials("\"retained_solvent_groups\""),
        serials("\"retained_sulfate_groups\""),
    );
    assert_eq!(dms.len(), 4);
    let total = dms.len() + edo.len() + so.len();
    let mut union: Vec<usize> = [dms, edo, so].concat();
    union.sort_unstable();
    union.dedup();
    assert_eq!(union.len(), total);

    // Closed conflicts fail before any output with a usage error naming the flag.
    let ad4 = ["--retain-dms", "--scoring", "ad4"];
    let drop = ["--retain-dms", "--drop-hetero"];
    for (tag, extra) in [("drop", &drop[..]), ("ad4", &ad4[..])] {
        let out = scratch.path(tag);
        let res = prepare(&heavy_pdb, &out, extra);
        assert!(!res.status.success(), "{tag}");
        assert!(stderr(&res).contains("--retain-dms"), "{}", stderr(&res));
        assert!(!Path::new(&out).join("receptor.pdbqt").exists());
    }
    let cif = scratch.path("x.cif");
    fs::write(&cif, "data_x\n").unwrap();
    let res = bin(&[
        "prepare-receptor-native",
        "--mmcif",
        &cif,
        "--out-dir",
        &scratch.path("cif"),
        "--retain-dms",
    ]);
    assert!(!res.status.success());
    assert!(
        stderr(&res).contains("--retain-dms requires --pdb"),
        "{}",
        stderr(&res)
    );

    // Disordered, partial and linked groups fail closed and never clobber output.
    let altloc = dms4.replacen("S    DMS", "S   ADMS", 1);
    let partial_heavy = dms_at(40, 401, 3, -14.0);
    let partial_h = dms_at(40, 401, 7, -14.0);
    let linked = format!(
        "LINK         S   DMS A 401                 OG  SER A   2     1555   1555  1.80\n{dms4}"
    );
    let before = fs::read(Path::new(&heavy).join("receptor.pdbqt")).unwrap();
    for (tag, text) in [
        ("altloc", altloc.clone()),
        ("partial-heavy", partial_heavy),
        ("partial-h", partial_h),
    ] {
        let bad = scratch.path(&format!("{tag}.pdb"));
        fs::write(&bad, with_sites(&text)).unwrap();
        let res = prepare(&bad, &heavy, &["--retain-dms", "--overwrite"]);
        assert!(!res.status.success(), "{tag}");
        assert_eq!(
            fs::read(Path::new(&heavy).join("receptor.pdbqt")).unwrap(),
            before,
            "{tag}"
        );
    }
    let bad = scratch.path("linked.pdb");
    fs::write(
        &bad,
        MINI_RECEPTOR_PDB.replace("ATOM      1", &format!("{linked}ATOM      1")),
    )
    .unwrap();
    assert!(!prepare(&bad, &scratch.path("linked"), &["--retain-dms"])
        .status
        .success());

    for sub in ["prepare-receptor-native", "prepare-complex-native"] {
        let help = bin(&[sub, "--help"]);
        assert!(
            String::from_utf8_lossy(&help.stdout).contains("--retain-dms"),
            "{sub}"
        );
    }

    // Complex command: the same flag reaches the receptor report.
    let complex = scratch.path("complex");
    assert_ok(&bin(&[
        "prepare-complex-native",
        "--pdb",
        &obs_pdb,
        "--smiles",
        "CCO",
        "--retain-dms",
        "--out-dir",
        &complex,
    ]));
    let creport = fs::read_to_string(Path::new(&complex).join("complex-preparation.json")).unwrap();
    assert!(
        creport.contains("\"retained_dms_group_count\": 1"),
        "{creport}"
    );
}

// ---- --model-gol-oh / --retain-peg (one composed typed preparation) ---------

/// GOL 202 with seven observed hydrogens (HO3 absent), PEG 401 and a fixed zinc,
/// mutually clear of each other and of the mini protein.
const GOL_NO_HO3: &str = "\
HETATM   40 C1   GOL A 202       2.000  -7.000   0.500  1.00 20.00           C
HETATM   41 O1   GOL A 202       1.300  -5.800   0.800  1.00 20.00           O
HETATM   42 C2   GOL A 202       3.520  -7.000   0.500  1.00 20.00           C
HETATM   43 O2   GOL A 202       4.000  -8.000   1.300  1.00 20.00           O
HETATM   44 C3   GOL A 202       4.280  -5.700   0.500  1.00 20.00           C
HETATM   45 O3   GOL A 202       5.400  -5.100  -0.100  1.00 20.00           O
HETATM   46 H11  GOL A 202       1.683  -7.312  -0.495  1.00 20.00           H
HETATM   47 H12  GOL A 202       1.683  -7.743   1.232  1.00 20.00           H
HETATM   48 HO1  GOL A 202       1.882  -5.199   1.270  1.00 20.00           H
HETATM   49 H2   GOL A 202       3.775  -7.233  -0.534  1.00 20.00           H
HETATM   50 HO2  GOL A 202       3.689  -8.848   0.974  1.00 20.00           H
HETATM   51 H31  GOL A 202       4.523  -5.595   1.557  1.00 20.00           H
HETATM   52 H32  GOL A 202       3.493  -4.993   0.237  1.00 20.00           H
";
const GOL_HO3_ROW: &str =
    "HETATM   53 HO3  GOL A 202       5.499  -4.204   0.231  1.00 20.00           H\n";
const PEG_HEAVY: &str = "\
HETATM  120 O1   PEG A 401     -12.000  -9.000   0.500  1.00 20.00           O
HETATM  121 C1   PEG A 401     -10.570  -9.000   0.500  1.00 20.00           C
HETATM  122 C2   PEG A 401     -10.050  -7.572   0.500  1.00 20.00           C
HETATM  123 O2   PEG A 401     -10.422  -6.928   1.722  1.00 20.00           O
HETATM  124 C3   PEG A 401      -9.958  -5.577   1.778  1.00 20.00           C
HETATM  125 C4   PEG A 401     -10.488  -4.911   3.038  1.00 20.00           C
HETATM  126 O4   PEG A 401     -11.913  -4.818   2.966  1.00 20.00           O
";
const PEG_H: &str = "\
HETATM  127 HO1  PEG A 401     -12.305  -9.910   0.500  1.00 20.00           H
HETATM  128 H11  PEG A 401     -10.209  -9.516  -0.390  1.00 20.00           H
HETATM  129 H12  PEG A 401     -10.209  -9.516   1.390  1.00 20.00           H
HETATM  130 H21  PEG A 401     -10.480  -7.029  -0.342  1.00 20.00           H
HETATM  131 H22  PEG A 401      -8.964  -7.581   0.410  1.00 20.00           H
HETATM  132 H31  PEG A 401     -10.315  -5.034   0.903  1.00 20.00           H
HETATM  133 H32  PEG A 401      -8.868  -5.567   1.793  1.00 20.00           H
HETATM  134 H41  PEG A 401     -10.063  -3.911   3.126  1.00 20.00           H
HETATM  135 H42  PEG A 401     -10.206  -5.504   3.908  1.00 20.00           H
HETATM  136 HO4  PEG A 401     -12.232  -4.396   3.767  1.00 20.00           H
";
const ZN_FAR: &str =
    "HETATM  160 ZN    ZN A 601      20.000  -9.000   1.000  1.00 20.00          ZN2+\n";

fn top_level_keys(report: &str) -> Vec<String> {
    report
        .lines()
        .filter_map(|l| l.strip_prefix("  \""))
        .filter_map(|l| l.split('"').next())
        .map(str::to_owned)
        .collect()
}

fn pdbqt_of(dir: &str) -> String {
    fs::read_to_string(Path::new(dir).join("receptor.pdbqt")).unwrap()
}

fn same_molecule_bytes(a: &str, b: &str) {
    for name in ["receptor.pdbqt", "receptor.fdmol"] {
        assert_eq!(
            fs::read(Path::new(a).join(name)).unwrap(),
            fs::read(Path::new(b).join(name)).unwrap(),
            "{name}"
        );
    }
}

#[test]
fn model_gol_oh_and_retain_peg_compose_with_ions_and_stay_independent_and_closed() {
    let s = Scratch::new("gol-oh-peg");
    let write = |name: &str, sites: &str| {
        let p = s.path(name);
        fs::write(&p, with_sites(sites)).unwrap();
        p
    };
    let mixed = write("mixed.pdb", &format!("{GOL_NO_HO3}{PEG_HEAVY}{ZN_FAR}"));

    // Default and every older flag combination still fail closed.
    for (tag, extra) in [
        ("default", vec![]),
        ("zn", vec!["--allow-fixed-zinc"]),
        (
            "edo-peg",
            vec!["--retain-edo-gol", "--retain-peg", "--allow-fixed-zinc"],
        ),
        ("gol-only", vec!["--model-gol-oh", "--allow-fixed-zinc"]),
        ("peg-only", vec!["--retain-peg", "--allow-fixed-zinc"]),
    ] {
        let out = s.path(tag);
        let res = prepare(&mixed, &out, &extra);
        assert!(!res.status.success(), "{tag}");
        assert!(!Path::new(&out).join("receptor.pdbqt").exists(), "{tag}");
    }
    let default = prepare(&mixed, &s.path("default2"), &[]);
    assert!(
        stderr(&default).contains("unsupported HETATM") || stderr(&default).contains("partial"),
        "{}",
        stderr(&default)
    );

    // Both bits plus the old qualified ion: one typed preparation.
    let both = s.path("both");
    assert_ok(&prepare(
        &mixed,
        &both,
        &["--model-gol-oh", "--retain-peg", "--allow-fixed-zinc"],
    ));
    let report = report_of(&both);
    for needle in [
        "\"modeled_gol_oh_policy\": \"gol-missing-oh-modeled-v1\"",
        "\"modeled_gol_oh_count\": 1",
        "\"atom_name\": \"HO3\", \"parent_atom_name\": \"O3\", \"parent_source_serial\": 45",
        "\"source_serial\": null, \"hydrogen_source\": \"modeled\"",
        "\"retained_peg_policy\": \"peg-ccd-v1\"",
        "\"retained_peg_group_count\": 1",
        "\"retained_solvent_policy\": \"edo-gol-ccd-v1\"",
        "\"retained_solvent_group_count\": 1",
        "\"fixed_ion_count\": 1",
        "solvent-hydrogens=observed-with-modeled-gol-oh-v1",
        "retain-peg=peg-ccd-v1",
        "fixed-ions=zn-pdb-hetatm-v1",
    ] {
        assert!(report.contains(needle), "{needle}\n{report}");
    }
    // Exactly seven observed GOL hydrogens are receipted; the modelled HO3 and the
    // heavy-only PEG add none, so nothing is double counted.
    assert_eq!(report.matches("\"output_identity\"").count(), 7);
    assert!(!report
        .contains("\"atom_name\": \"HO3\", \"parent_atom_name\": \"O3\", \"source_serial\": 5"));
    assert_eq!(
        report
            .matches("\"hydrogen_source\": \"modeled-heavy-only\"")
            .count(),
        1
    );
    let keys = top_level_keys(&report);
    let mut unique = keys.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(
        keys.len(),
        unique.len(),
        "duplicate top-level keys: {keys:?}"
    );
    assert_eq!(report.matches("\"charge_domain\"").count(), 1);
    let pdbqt = pdbqt_of(&both);
    assert!(pdbqt
        .lines()
        .any(|l| l.contains(" HO3 ") && l.contains(" GOL ")));
    assert_eq!(pdbqt.lines().filter(|l| l.contains(" PEG ")).count(), 9);

    // Each bit stands alone: GOL-OH implies EDO/GOL retention, PEG does not.
    let gol = write("gol.pdb", GOL_NO_HO3);
    let gol_out = s.path("gol_out");
    assert_ok(&prepare(&gol, &gol_out, &["--model-gol-oh"]));
    let r = report_of(&gol_out);
    assert!(
        r.contains("\"modeled_gol_oh_count\": 1")
            && r.contains("\"retained_solvent_group_count\": 1")
    );
    assert!(!r.contains("retained_peg") && !r.contains("fixed_ion"));
    assert!(!prepare(&gol, &s.path("gol_edo"), &["--retain-edo-gol"])
        .status
        .success());
    for peg_text in [PEG_HEAVY.to_owned(), format!("{PEG_HEAVY}{PEG_H}")] {
        let peg = write("peg.pdb", &peg_text);
        let out = s.path(&format!("peg_{}", peg_text.len()));
        assert_ok(&prepare(&peg, &out, &["--retain-peg"]));
        let r = report_of(&out);
        assert!(r.contains("\"retained_peg_group_count\": 1"), "{r}");
        assert!(!r.contains("modeled_gol_oh") && !r.contains("retained_solvent"));
        let observed = peg_text.len() > PEG_HEAVY.len();
        assert_eq!(
            r.contains("\"hydrogen_source\": \"observed-source\""),
            observed
        );
        assert_eq!(
            r.matches("\"output_identity\"").count(),
            if observed { 10 } else { 0 }
        );
        assert!(!prepare(&peg, &s.path("peg_gol"), &["--model-gol-oh"])
            .status
            .success());
        assert!(!prepare(&peg, &s.path("peg_edo"), &["--retain-edo-gol"])
            .status
            .success());
    }

    // A GOL that already has all eight hydrogens: no modelled hydrogen, and the
    // molecule bytes equal the ordinary EDO/GOL retention (prior observed H kept).
    let full = write("full.pdb", &format!("{GOL_NO_HO3}{GOL_HO3_ROW}"));
    let (full_old, full_new) = (s.path("full_old"), s.path("full_new"));
    assert_ok(&prepare(&full, &full_old, &["--retain-edo-gol"]));
    assert_ok(&prepare(&full, &full_new, &["--model-gol-oh"]));
    same_molecule_bytes(&full_old, &full_new);
    let r = report_of(&full_new);
    assert!(
        r.contains("\"modeled_gol_oh_count\": 0") && r.contains("\"modeled_gol_oh_hydrogens\": []")
    );
    assert_eq!(r.matches("\"output_identity\"").count(), 8);

    // Strictly compatible control: an input the older policies accept keeps its
    // molecule bytes, and its provenance has no new token, with the new bits on.
    let control = write("control.pdb", &format!("{ZN_SITE}{EDO_OBSERVED_H}"));
    let (old, new) = (s.path("control_old"), s.path("control_new"));
    let old_flags = ["--retain-edo-gol", "--allow-fixed-zinc"];
    assert_ok(&prepare(&control, &old, &old_flags));
    assert_ok(&prepare(
        &control,
        &new,
        &[
            "--retain-edo-gol",
            "--allow-fixed-zinc",
            "--model-gol-oh",
            "--retain-peg",
        ],
    ));
    same_molecule_bytes(&old, &new);
    let r = report_of(&new);
    assert!(
        r.contains("\"modeled_gol_oh_count\": 0") && r.contains("\"retained_peg_group_count\": 0")
    );
    assert!(!r.contains("solvent-hydrogens=observed-with-modeled"));

    // Requested but absent: molecule bytes equal the default, report has true zeros.
    let plain = write("plain.pdb", "");
    let (d, e) = (s.path("plain_default"), s.path("plain_new"));
    assert_ok(&prepare(&plain, &d, &[]));
    assert_ok(&prepare(&plain, &e, &["--model-gol-oh", "--retain-peg"]));
    same_molecule_bytes(&d, &e);
    let default_report = report_of(&d);
    assert!(!default_report.contains("gol_oh") && !default_report.contains("peg"));

    // PDB only, vina/vinardo only, no --drop-hetero: usage errors naming the flag.
    let cif = s.path("x.cif");
    fs::write(&cif, "data_x\n").unwrap();
    for flag in ["--model-gol-oh", "--retain-peg"] {
        let res = bin(&[
            "prepare-receptor-native",
            "--mmcif",
            &cif,
            "--out-dir",
            &s.path("cif"),
            flag,
        ]);
        assert!(!res.status.success());
        assert!(
            stderr(&res).contains(&format!("{flag} requires --pdb")),
            "{}",
            stderr(&res)
        );
        for extra in [["--scoring", "ad4"], ["--drop-hetero", ""]] {
            let extra: Vec<&str> = [flag]
                .into_iter()
                .chain(extra.into_iter().filter(|e| !e.is_empty()))
                .collect();
            let out = s.path("closed");
            let res = prepare(&mixed, &out, &extra);
            assert!(!res.status.success(), "{flag} {extra:?}");
            assert!(stderr(&res).contains(flag), "{}", stderr(&res));
            assert!(!Path::new(&out).join("receptor.pdbqt").exists());
        }
    }
    // Fixed-ion switches keep their mutual exclusion alongside the new bits.
    assert!(!prepare(
        &mixed,
        &s.path("ions"),
        &[
            "--model-gol-oh",
            "--allow-fixed-zinc",
            "--allow-fixed-divalent-ions"
        ]
    )
    .status
    .success());

    // Help and the complex command.
    for sub in ["prepare-receptor-native", "prepare-complex-native"] {
        let help = String::from_utf8_lossy(&bin(&[sub, "--help"]).stdout).into_owned();
        assert!(
            help.contains("--model-gol-oh")
                && help.contains("--retain-peg")
                && (sub != "prepare-receptor-native"
                    || (help.contains("By default HETATM input fails closed.")
                        && help.contains("--drop-hetero is a separate path that drops HETATM records and retains none.")
                        && help.contains("The --retain-* switches and --model-gol-oh are independent opt-ins that may be combined with each other and with at most one --allow-fixed-* flag, but not with --drop-hetero.")
                        && help.contains("With any retention or fixed-ion opt-in, a HETATM that no selected option admits still fails closed, and each selected class keeps its own requirements.")))
                && !help.contains("Without --drop-hetero or a fixed-ion opt-in, any HETATM fails closed")
                && !help.contains("still reject every other HETATM")
                && !help.contains("every other HETATM still fails closed")
                && !help.contains("or other HETATM fails closed"),
            "{sub}"
        );
    }
    let complex = s.path("complex");
    assert_ok(&bin(&[
        "prepare-complex-native",
        "--pdb",
        &mixed,
        "--smiles",
        "CCO",
        "--model-gol-oh",
        "--retain-peg",
        "--allow-fixed-zinc",
        "--out-dir",
        &complex,
    ]));
    let creport = fs::read_to_string(Path::new(&complex).join("complex-preparation.json")).unwrap();
    assert!(creport.contains("\"modeled_gol_oh_count\": 1"), "{creport}");
    assert!(
        creport.contains("\"retained_peg_group_count\": 1"),
        "{creport}"
    );
}
