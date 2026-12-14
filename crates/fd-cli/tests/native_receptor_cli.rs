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
