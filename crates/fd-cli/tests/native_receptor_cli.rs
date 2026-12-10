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
