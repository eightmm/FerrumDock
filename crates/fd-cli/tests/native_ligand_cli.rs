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

const METHYL_PHOSPHATE_V3000: &str =
    "methyl phosphate\n     FerrumDock     3D\n\n  0  0  0  0  0  0            999 V3000\n\
M  V30 BEGIN CTAB\nM  V30 COUNTS 6 5 0 0 0\nM  V30 BEGIN ATOM\n\
M  V30 1 C 0 0 0 0\nM  V30 2 O 1.43 0 0 0\nM  V30 3 P 2.2 1.2 0 0\n\
M  V30 4 O 3.4 1.2 0.6 0\nM  V30 5 O 1.7 2.3 1.2 0\nM  V30 6 O 1.7 2.3 -1.2 0\n\
M  V30 END ATOM\nM  V30 BEGIN BOND\nM  V30 1 1 1 2\nM  V30 2 1 2 3\nM  V30 3 2 3 4\n\
M  V30 4 1 3 5\nM  V30 5 1 3 6\nM  V30 END BOND\nM  V30 END CTAB\nM  END\n$$$$\n";

#[test]
fn phosphate_ligand_prepares_for_vina_and_keeps_ad4_closed() {
    let scratch = Scratch::new("phosphate");
    let sdf = scratch.path("phosphate.sdf");
    fs::write(&sdf, METHYL_PHOSPHATE_V3000).unwrap();
    let out = scratch.path("vina");
    assert_ok(&bin(&[
        "prepare-ligand-native",
        "--sdf",
        &sdf,
        "--sdf-version",
        "v3000",
        "--hydrogens",
        "complete",
        "--out-dir",
        &out,
    ]));
    assert_ok(&bin(&["inspect-prepared", &format!("{out}/ligand.fdmol")]));
    let scored = bin(&[
        "score-complex",
        "--scoring",
        "vina",
        "--receptor",
        &fixture("receptor.fdmol"),
        "--ligand",
        &format!("{out}/ligand.fdmol"),
    ]);
    assert_ok(&scored);
    assert!(String::from_utf8_lossy(&scored.stdout).contains("reported_score = "));
    // P charges are approximate, so AD4 stays closed instead of overclaiming.
    let ad4 = bin(&[
        "prepare-ligand-native",
        "--sdf",
        &sdf,
        "--sdf-version",
        "v3000",
        "--hydrogens",
        "complete",
        "--scoring",
        "ad4",
        "--out-dir",
        &scratch.path("ad4"),
    ]);
    assert!(!ad4.status.success());
    assert!(stderr(&ad4).contains("charge"), "{}", stderr(&ad4));
}

#[test]
fn v2000_wedge_bonds_are_accepted_in_3d_and_rejected_for_2d_input() {
    let scratch = Scratch::new("wedge");
    let atom = |x: f64, y: f64, z: f64, symbol: &str| {
        format!("{x:10.4}{y:10.4}{z:10.4} {symbol:3} 0  0  0  0  0  0  0  0  0  0  0  0\n")
    };
    let sdf3d = format!(
        "wedge ethanol\n     FerrumDock     3D\n\n  3  2  0  0  0  0            999 V2000\n{}{}{}  1  2  1  1\n  2  3  1  0\nM  END\n$$$$\n",
        atom(0., 0., 0., "C"),
        atom(1.53, 0., 0., "C"),
        atom(2.04, 1.44, 0., "O"),
    );
    let path = scratch.path("wedge3d.sdf");
    fs::write(&path, &sdf3d).unwrap();
    let args = |sdf: &str, out: &str, two_d: bool| {
        let mut args = vec!["prepare-ligand-native", "--sdf", sdf, "--out-dir", out];
        if two_d {
            args.push("--2d");
        } else {
            args.extend(["--hydrogens", "complete"]);
        }
        bin(&args)
    };
    assert_ok(&args(&path, &scratch.path("out3d"), false));
    let either = scratch.path("either.sdf");
    fs::write(&either, sdf3d.replace("  1  2  1  1\n", "  1  2  1  4\n")).unwrap();
    assert!(!args(&either, &scratch.path("either"), false)
        .status
        .success());
    let sdf2d = sdf3d.replace("     3D", "     2D");
    let path2d = scratch.path("wedge2d.sdf");
    fs::write(&path2d, &sdf2d).unwrap();
    // Control: the same 2D record without the wedge embeds.
    let plain2d = scratch.path("plain2d.sdf");
    fs::write(&plain2d, sdf2d.replace("  1  2  1  1\n", "  1  2  1  0\n")).unwrap();
    assert_ok(&args(&plain2d, &scratch.path("plain-out"), true));
    let rejected = args(&path2d, &scratch.path("out2d"), true);
    assert!(!rejected.status.success());
    assert!(!Path::new(&scratch.path("out2d"))
        .join("ligand.fdmol")
        .exists());
}

/// CHFClBr with explicit H and atom parity 2; the chiral flag is a parameter.
fn parity_sdf(chiral: bool, version_tag: &str) -> String {
    let atom = |x: f64, y: f64, z: f64, symbol: &str, parity: u8| {
        format!("{x:10.4}{y:10.4}{z:10.4} {symbol:3} 0  0{parity:3}  0  0  0  0  0  0  0  0  0\n")
    };
    format!(
        "parity\n     FerrumDock     3D\n\n  5  4  0  0{:>3}  0            999 {version_tag}\n{}{}{}{}{}  1  2  1  0  0  0  0\n  1  3  1  0  0  0  0\n  1  4  1  0  0  0  0\n  1  5  1  0  0  0  0\nM  END\n$$$$\n",
        u8::from(chiral),
        atom(0., 0., 0., "C", 2),
        atom(0.8, 0.8, 0.8, "F", 0),
        atom(1., -1., -1., "Cl", 0),
        atom(-1.1, 1.1, -1.1, "Br", 0),
        atom(-0.63, -0.63, 0.63, "H", 0),
    )
}

#[test]
fn observed_v2000_carbon_stereo_is_an_explicit_recorded_opt_in() {
    let scratch = Scratch::new("observed-stereo");
    let clear = scratch.path("clear.sdf");
    let flagged = scratch.path("flagged.sdf");
    fs::write(&clear, parity_sdf(false, "V2000")).unwrap();
    fs::write(&flagged, parity_sdf(true, "V2000")).unwrap();
    let prep = |sdf: &str, dir: &str, extra: &[&str]| {
        let mut args = vec!["prepare-ligand-native", "--sdf", sdf, "--out-dir", dir];
        args.extend_from_slice(extra);
        bin(&args)
    };

    // Strict default is unchanged: the clear chiral flag with parity fails closed.
    let strict_dir = scratch.path("strict");
    let strict = prep(&clear, &strict_dir, &[]);
    assert!(!strict.status.success());
    assert!(
        stderr(&strict).contains("absolute CTfile parity"),
        "{}",
        stderr(&strict)
    );
    assert!(!Path::new(&strict_dir).join("ligand.pdbqt").exists());

    let observed_dir = scratch.path("observed");
    assert_ok(&prep(
        &clear,
        &observed_dir,
        &["--observed-v2000-carbon-stereo"],
    ));
    let report = fs::read_to_string(Path::new(&observed_dir).join("preparation.json")).unwrap();
    assert!(
        report.contains("\"stereo_policy\": \"native-stereo-v2000-observed-carbon-parity-3d-v1\""),
        "{report}"
    );
    assert!(report.contains("\"stereo_coordinates\": \"source-atom-block-3d-angstrom-v1\""));
    assert!(report.contains("\"observed_parity_source_atoms\": [1]"));
    assert!(report.contains("stereo=native-stereo-v2000-observed-carbon-parity-3d-v1"));
    assert!(report.contains("validation=monocycle-proof-v1"), "{report}");
    assert!(report.ends_with("]\n}\n"));

    // A flagged record needs no relaxation: identical molecule files, default
    // report bytes unchanged (no stereo keys), opt-in only adds the receipt.
    let default_dir = scratch.path("flagged-default");
    let opt_dir = scratch.path("flagged-opt");
    assert_ok(&prep(&flagged, &default_dir, &[]));
    assert_ok(&prep(
        &flagged,
        &opt_dir,
        &["--observed-v2000-carbon-stereo"],
    ));
    let default_report =
        fs::read_to_string(Path::new(&default_dir).join("preparation.json")).unwrap();
    assert!(!default_report.contains("stereo"));
    let opt_report = fs::read_to_string(Path::new(&opt_dir).join("preparation.json")).unwrap();
    assert!(opt_report.contains("\"observed_parity_source_atoms\": []"));
    assert_eq!(
        fs::read(Path::new(&default_dir).join("ligand.pdbqt")).unwrap(),
        fs::read(Path::new(&opt_dir).join("ligand.pdbqt")).unwrap()
    );

    // Unsupported configurations are explicit usage errors, not silent no-ops.
    let v3000 = scratch.path("v3000.sdf");
    fs::write(&v3000, BUTANOL_V3000).unwrap();
    for (tag, args) in [
        (
            "smiles",
            vec!["--smiles", "CCO", "--observed-v2000-carbon-stereo"],
        ),
        (
            "v3000",
            vec!["--sdf", v3000.as_str(), "--observed-v2000-carbon-stereo"],
        ),
        (
            "2d",
            vec![
                "--sdf",
                clear.as_str(),
                "--2d",
                "--observed-v2000-carbon-stereo",
            ],
        ),
    ] {
        let out = scratch.path(tag);
        let mut full = vec!["prepare-ligand-native", "--out-dir", out.as_str()];
        full.extend(args);
        let res = bin(&full);
        assert!(!res.status.success(), "{tag}");
        assert!(
            stderr(&res).contains("--observed-v2000-carbon-stereo"),
            "{tag}: {}",
            stderr(&res)
        );
        assert!(!Path::new(&out).join("ligand.pdbqt").exists());
    }

    let help = bin(&["prepare-ligand-native", "--help"]);
    assert!(String::from_utf8_lossy(&help.stdout).contains("--observed-v2000-carbon-stereo"));
}
