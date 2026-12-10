//! End-to-end `prepare-ligand-native` coverage: native SMILES/SDF preparation
//! feeds the existing prepared-input commands without Python or RDKit.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BUTANOL_V3000: &str = include_str!("../../fd-chem/tests/fixtures/native_score/butanol.sdf");

fn bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .env_clear()
        .args(args)
        .output()
        .unwrap()
}

fn fixture(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes/3ptb")
        .join(name)
        .to_str()
        .unwrap()
        .to_owned()
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "ferrumdock-native-ligand-{label}-{}",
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

#[test]
fn smiles_prepares_inspects_and_docks_on_cpu() {
    let scratch = Scratch::new("smiles");
    let out = scratch.path("ligand");
    // Native embedding rejects unspecified C=N stereo (benzamidine), so use a
    // flexible aromatic amide with two nested active torsions.
    let prepared = bin(&[
        "prepare-ligand-native",
        "--smiles",
        "OCCc1ccccc1C(N)=O",
        "--out-dir",
        &out,
        "--seed",
        "3",
    ]);
    assert_ok(&prepared);
    for name in ["ligand.pdbqt", "ligand.fdmol", "preparation.json"] {
        assert!(Path::new(&out).join(name).is_file(), "{name}");
    }
    let report = fs::read_to_string(Path::new(&out).join("preparation.json")).unwrap();
    assert!(report.contains("\"source_kind\": \"smiles\""), "{report}");
    assert!(report.contains("\"formal_charge_sum\": 0"), "{report}");
    let pdbqt = fs::read_to_string(Path::new(&out).join("ligand.pdbqt")).unwrap();
    assert!(
        pdbqt.contains("\nBRANCH ") && pdbqt.contains("\nTORSDOF 2\n"),
        "{pdbqt}"
    );

    let fdmol = format!("{out}/ligand.fdmol");
    let inspected = bin(&["inspect-prepared", &fdmol]);
    assert_ok(&inspected);
    assert!(String::from_utf8_lossy(&inspected.stdout).contains("active_torsion_count = 2"));

    let dock_dir = scratch.path("dock");
    let docked = bin(&[
        "dock",
        "--receptor",
        &fixture("receptor.fdmol"),
        "--ligand",
        &fdmol,
        "--box-json",
        &fixture("box.json"),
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
    ]);
    assert_ok(&docked);
    let poses = fs::metadata(Path::new(&dock_dir).join("poses.pdbqt")).unwrap();
    assert!(poses.len() > 0);
}

#[test]
fn sdf_prepares_inspects_and_scores() {
    let scratch = Scratch::new("sdf");
    let sdf = scratch.path("butanol.sdf");
    fs::write(&sdf, BUTANOL_V3000).unwrap();
    let out = scratch.path("ligand");
    for scoring in ["vina", "vinardo", "ad4"] {
        let dir = format!("{out}-{scoring}");
        assert_ok(&bin(&[
            "prepare-ligand-native",
            "--sdf",
            &sdf,
            "--sdf-version",
            "v3000",
            "--scoring",
            scoring,
            "--out-dir",
            &dir,
        ]));
        assert_ok(&bin(&["inspect-prepared", &format!("{dir}/ligand.fdmol")]));
    }
    assert_ok(&bin(&[
        "score-complex",
        "--scoring",
        "ad4",
        "--receptor",
        &fixture("receptor.fdmol"),
        "--ligand",
        &format!("{out}-ad4/ligand.fdmol"),
    ]));
    let fdmol = format!("{out}-vina/ligand.fdmol");
    let scored = bin(&[
        "score-complex",
        "--receptor",
        &fixture("receptor.fdmol"),
        "--ligand",
        &fdmol,
    ]);
    assert_ok(&scored);
    assert!(String::from_utf8_lossy(&scored.stdout).contains("reported_score = "));
    // Version autodetection matches the explicit dialect.
    let auto = scratch.path("auto");
    assert_ok(&bin(&[
        "prepare-ligand-native",
        "--sdf",
        &sdf,
        "--out-dir",
        &auto,
    ]));
    assert_eq!(
        fs::read(format!("{auto}/ligand.pdbqt")).unwrap(),
        fs::read(format!("{out}-vina/ligand.pdbqt")).unwrap()
    );
}

#[test]
fn invalid_input_fails_closed_without_outputs() {
    let scratch = Scratch::new("invalid");
    let out = scratch.path("ligand");
    let sdf = scratch.path("bad.sdf");
    fs::write(&sdf, "not an sdf\n").unwrap();
    let cases: [&[&str]; 6] = [
        &["--smiles", "NC(=N)c1ccccc1"],
        &["--smiles", "[Xx]C"],
        &["--smiles", "C", "--hydrogens", "complete"],
        &["--sdf", &sdf],
        &["--sdf", "/nonexistent/ligand.sdf"],
        &[],
    ];
    for case in cases {
        let mut args = vec!["prepare-ligand-native", "--out-dir", &out];
        args.extend_from_slice(case);
        let output = bin(&args);
        assert!(!output.status.success(), "{case:?} succeeded");
        assert!(!stderr(&output).is_empty());
        assert!(!Path::new(&out).join("ligand.pdbqt").exists(), "{case:?}");
        assert!(!Path::new(&out).join("ligand.fdmol").exists(), "{case:?}");
    }
}

#[test]
fn overwrite_guard_blocks_until_requested() {
    let scratch = Scratch::new("overwrite");
    let out = scratch.path("ligand");
    let args = |smiles: &'static str| ["prepare-ligand-native", "--smiles", smiles, "--out-dir"];
    let run = |smiles, extra: &[&str]| {
        let mut command: Vec<&str> = args(smiles).to_vec();
        command.push(&out);
        command.extend_from_slice(extra);
        bin(&command)
    };
    assert_ok(&run("CCO", &[]));
    let before = fs::read(format!("{out}/ligand.fdmol")).unwrap();
    let blocked = run("CCN", &[]);
    assert_eq!(blocked.status.code(), Some(2));
    assert!(stderr(&blocked).contains("--overwrite"));
    assert_eq!(fs::read(format!("{out}/ligand.fdmol")).unwrap(), before);
    assert_ok(&run("CCN", &["--overwrite"]));
    assert_ne!(fs::read(format!("{out}/ligand.fdmol")).unwrap(), before);
}

#[test]
fn approximate_charges_remain_restricted_after_export() {
    let scratch = Scratch::new("charge-domain");
    for profile in ["vina", "vinardo", "ad4"] {
        let out = scratch.path(profile);
        let prepared = bin(&[
            "prepare-ligand-native",
            "--smiles",
            "Nc1ccc(S(N)(=O)=O)cc1",
            "--scoring",
            profile,
            "--out-dir",
            &out,
        ]);
        if profile == "ad4" {
            assert!(!prepared.status.success());
            assert!(
                stderr(&prepared).contains("charge"),
                "{}",
                stderr(&prepared)
            );
            assert!(!Path::new(&out).join("ligand.fdmol").exists());
            continue;
        }
        assert_ok(&prepared);
        let score = |scoring| {
            bin(&[
                "score-complex",
                "--receptor",
                &fixture("receptor.fdmol"),
                "--ligand",
                &format!("{out}/ligand.fdmol"),
                "--scoring",
                scoring,
            ])
        };
        assert_ok(&score(profile));
        let rejected = score("ad4");
        assert!(!rejected.status.success());
        assert!(
            stderr(&rejected)
                .contains("AD4 scoring does not support approximate-sigma-v1 ligand charges"),
            "{}",
            stderr(&rejected)
        );
    }
}
