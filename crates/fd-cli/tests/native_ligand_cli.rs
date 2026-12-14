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

use std::fmt::Write as _;
#[derive(Clone, Copy)]
struct Atom<'a> {
    symbol: &'a str,
    position: [f64; 3],
    parity: u8,
}

type Connection = (usize, usize, u8);

fn v2000(atoms: &[Atom<'_>], bonds: &[Connection], chiral: bool) -> String {
    let mut text = format!(
        "WS29-A fixture\n{:20}3D\n\n{:>3}{:>3}  0  0{:>3}  0            999 V2000\n",
        "FerrumDock",
        atoms.len(),
        bonds.len(),
        u8::from(chiral)
    );
    for atom in atoms {
        let [x, y, z] = atom.position;
        writeln!(
            text,
            "{x:10.4}{y:10.4}{z:10.4} {:3} 0  0{:3}  0  0  0  0  0  0  0  0  0",
            atom.symbol, atom.parity
        )
        .unwrap();
    }
    for &(a, b, order) in bonds {
        writeln!(text, "{a:3}{b:3}{order:3}  0  0  0  0").unwrap();
    }
    text.push_str("M  END\n$$$$\n");
    text
}

fn p_motif(
    order: &[usize],
    rotate: bool,
    parity: u8,
    ethyl: bool,
) -> (Vec<Atom<'static>>, Vec<Connection>) {
    let dirs: [[f64; 3]; 4] = [[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]];
    let unit = |v: [f64; 3]| {
        let n = v.iter().map(|c| c * c).sum::<f64>().sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    };
    let add =
        |a: [f64; 3], b: [f64; 3], k: f64| [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    // Three hydrogens (or fewer) around `c`, pointing away along `u`.
    let fan = |c: [f64; 3], u: [f64; 3], n: usize| -> Vec<[f64; 3]> {
        let e1 = unit(cross(u, [0.3, 0.5, 0.8]));
        let e2 = cross(u, e1);
        (0..n)
            .map(|k| {
                let phi = 2.0 * std::f64::consts::PI * k as f64 / n as f64 + 0.4;
                let radial = add([0.; 3], e1, phi.cos());
                let radial = add(radial, e2, phi.sin());
                add(add(c, u, 0.36), radial, 1.03)
            })
            .collect()
    };
    let mut atoms: Vec<([f64; 3], &'static str)> = vec![([0.; 3], "P")];
    let mut bonds: Vec<Connection> = vec![(1, 2, 2), (1, 3, 1), (1, 4, 1), (1, 5, 1)];
    let mut oxygen = [[0.; 3]; 4];
    for (k, d) in dirs.iter().enumerate() {
        oxygen[k] = add([0.; 3], unit(*d), if k == 0 { 1.48 } else { 1.60 });
        atoms.push((oxygen[k], "O"));
    }
    let u = |k: usize| unit(dirs[k]);
    atoms.push((add(oxygen[1], u(1), 0.96), "H"));
    bonds.push((3, 6, 1));
    let carbon = |from: usize,
                  k: usize,
                  hydrogens: usize,
                  atoms: &mut Vec<_>,
                  bonds: &mut Vec<Connection>| {
        let c = add(oxygen[k], u(k), 1.43);
        atoms.push((c, "C"));
        let ci = atoms.len();
        bonds.push((from, ci, 1));
        for h in fan(c, u(k), hydrogens) {
            atoms.push((h, "H"));
            bonds.push((ci, atoms.len(), 1));
        }
        (ci, c)
    };
    carbon(4, 2, 3, &mut atoms, &mut bonds);
    if ethyl {
        let (ci, c) = carbon(5, 3, 2, &mut atoms, &mut bonds);
        let methyl = add(c, u(3), 1.52);
        atoms.push((methyl, "C"));
        let mi = atoms.len();
        bonds.push((ci, mi, 1));
        for h in fan(methyl, u(3), 3) {
            atoms.push((h, "H"));
            bonds.push((mi, atoms.len(), 1));
        }
    } else {
        carbon(5, 3, 3, &mut atoms, &mut bonds);
    }
    let rotate_point = |p: [f64; 3]| {
        if rotate {
            // 90 degrees about z, then 90 degrees about x.
            let q = [-p[1], p[0], p[2]];
            [q[0], -q[2], q[1]]
        } else {
            p
        }
    };
    let total = atoms.len();
    let mut placed: Vec<Option<Atom<'static>>> = vec![None; total];
    for (l, (position, symbol)) in atoms.into_iter().enumerate() {
        let row = if l < order.len() { order[l] } else { l };
        let [x, y, z] = rotate_point(position);
        placed[row] = Some(Atom {
            symbol,
            position: [x, y, z],
            parity: if l == 0 { parity } else { 0 },
        });
    }
    let remap = |l: usize| {
        if l <= order.len() {
            order[l - 1] + 1
        } else {
            l
        }
    };
    (
        placed.into_iter().map(Option::unwrap).collect(),
        bonds
            .into_iter()
            .map(|(a, b, o)| (remap(a), remap(b), o))
            .collect(),
    )
}

#[test]
fn phosphorus_opt_in_receipts_and_cache() {
    use fd_chem::gateway::SdfVersion;
    use fd_chem::native_ligand::{
        prepare_sdf_ligand_with_observed_phosphorus, NativeLigandOptions, NativeStereoPolicy,
    };
    let scratch = Scratch::new("phosphorus");
    // Move a nonpolar H before phosphorus to exercise source/prepared offsets.
    let mut order: Vec<usize> = (0..16).collect();
    order.swap(0, 7);
    let texts: Vec<_> = [1, 2]
        .into_iter()
        .map(|parity| {
            let (atoms, bonds) = p_motif(&order, false, parity, true);
            v2000(&atoms, &bonds, false)
        })
        .collect();
    let good = texts
        .iter()
        .position(|text| {
            prepare_sdf_ligand_with_observed_phosphorus(
                text.as_bytes(),
                SdfVersion::V2000,
                NativeLigandOptions {
                    profile: fd_chem::native_ligand::NativeProfile::Vina,
                    hydrogen_addition: fd_chem::native_ligand::HydrogenAddition::ExplicitOnly,
                },
                NativeStereoPolicy::Strict,
            )
            .is_ok()
        })
        .unwrap();
    let input = scratch.path("p.sdf");
    fs::write(&input, &texts[good]).unwrap();
    let cache = scratch.path("cache");
    let mut reports = Vec::new();
    for (i, flags) in [
        vec![],
        vec!["--observed-v2000-carbon-stereo"],
        vec!["--observed-v2000-phosphorus-stereo"],
        vec![
            "--observed-v2000-carbon-stereo",
            "--observed-v2000-phosphorus-stereo",
        ],
        vec!["--observed-v2000-phosphorus-stereo"],
    ]
    .iter()
    .enumerate()
    {
        let out = scratch.path(&format!("out{i}"));
        let mut args = vec![
            "prepare-ligand-native",
            "--sdf",
            &input,
            "--out-dir",
            &out,
            "--cache-dir",
            &cache,
        ];
        args.extend(flags);
        let result = bin(&args);
        if i < 2 {
            assert_eq!(result.status.code(), Some(1), "{}", stderr(&result));
            assert!(
                stderr(&result).contains("stereogenic phosphorus center is unsupported"),
                "{}",
                stderr(&result)
            );
            continue;
        }
        assert_ok(&result);
        let stdout = String::from_utf8_lossy(&result.stdout);
        assert!(
            stdout.contains(if i == 4 {
                "cache_hit = true"
            } else {
                "cache_hit = false"
            }),
            "{stdout}"
        );
        let report = fs::read_to_string(Path::new(&out).join("preparation.json")).unwrap();
        assert!(report.contains("\"source_center\": 8"), "{report}");
        assert!(report.contains("\"prepared_center_index\": 6"), "{report}");
        assert!(
            report.contains("\"source_hydroxyl_hydrogen\": 6"),
            "{report}"
        );
        reports.push(report);
    }
    assert_eq!(reports[0], reports[2]);
    assert!(
        reports[1].contains("native-stereo-v2000-observed-carbon-and-neutral-oxo-pv-parity-3d-v1")
    );
    let receptor = scratch.path("receptor.pdb");
    fs::write(&receptor, MINI_PHOSPHORUS_TEST_RECEPTOR).unwrap();
    let complex_out = scratch.path("complex");
    let complex = bin(&[
        "prepare-complex-native",
        "--pdb",
        &receptor,
        "--sdf",
        &input,
        "--out-dir",
        &complex_out,
        "--cache-dir",
        &cache,
        "--observed-v2000-phosphorus-stereo",
    ]);
    assert_ok(&complex);
    let complex_report =
        fs::read_to_string(Path::new(&complex_out).join("complex-preparation.json")).unwrap();
    assert!(complex_report.contains("\"source_center\": 8"));
    assert!(complex_report.contains("\"cache_hit\": true"));
    let (mut planar, bonds) = p_motif(&order, false, (good + 1) as u8, true);
    // Make the four P neighbors a coplanar square about P while every
    // substituent subtree moves rigidly with its oxygen, so all bond lengths
    // stay valid and only the stereo geometry is wrong.
    let row = |logical: usize| {
        if logical < order.len() {
            order[logical]
        } else {
            logical
        }
    };
    let subtrees: [&[usize]; 4] = [
        &[1],
        &[2, 5],
        &[3, 6, 7, 8, 9],
        &[4, 10, 11, 12, 13, 14, 15, 16],
    ];
    for (k, members) in subtrees.iter().enumerate() {
        let angle = k as f64 * std::f64::consts::FRAC_PI_2;
        let length = if k == 0 { 1.48 } else { 1.60 };
        let old = planar[row(members[0])].position;
        let delta = [
            length * angle.cos() - old[0],
            length * angle.sin() - old[1],
            -old[2],
        ];
        for &logical in *members {
            let position = &mut planar[row(logical)].position;
            for axis in 0..3 {
                position[axis] += delta[axis];
            }
        }
    }
    fs::write(&input, v2000(&planar, &bonds, false)).unwrap();
    let planar_out = scratch.path("planar");
    let planar_run = bin(&[
        "prepare-ligand-native",
        "--sdf",
        &input,
        "--out-dir",
        &planar_out,
        "--observed-v2000-phosphorus-stereo",
    ]);
    assert_eq!(planar_run.status.code(), Some(1), "{}", stderr(&planar_run));
    assert!(
        stderr(&planar_run).contains("tetrahedral parity disagrees with the 3D conformer"),
        "{}",
        stderr(&planar_run)
    );
    fs::write(&input, &texts[1 - good]).unwrap();
    let out = scratch.path("bad");
    let inverted_run = bin(&[
        "prepare-ligand-native",
        "--sdf",
        &input,
        "--out-dir",
        &out,
        "--observed-v2000-phosphorus-stereo",
    ]);
    assert_eq!(
        inverted_run.status.code(),
        Some(1),
        "{}",
        stderr(&inverted_run)
    );
    assert!(
        stderr(&inverted_run).contains("tetrahedral parity disagrees with the 3D conformer"),
        "{}",
        stderr(&inverted_run)
    );
    fs::write(&input, &texts[good]).unwrap();
    for extra in [
        vec!["--2d"],
        vec!["--sdf-version", "v3000"],
        vec!["--hydrogens", "complete"],
        vec!["--scoring", "ad4"],
    ] {
        let mut args = vec![
            "prepare-ligand-native",
            "--sdf",
            &input,
            "--out-dir",
            &out,
            "--observed-v2000-phosphorus-stereo",
        ];
        args.extend(extra);
        let result = bin(&args);
        assert_eq!(result.status.code(), Some(2), "{}", stderr(&result));
    }
    let result = bin(&[
        "prepare-ligand-native",
        "--smiles",
        "CCO",
        "--out-dir",
        &out,
        "--observed-v2000-phosphorus-stereo",
    ]);
    assert_eq!(result.status.code(), Some(2));
}

const MINI_PHOSPHORUS_TEST_RECEPTOR: &str = "\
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
fn phosphorus_request_without_phosphorus_has_distinct_cache_identity() {
    let scratch = Scratch::new("phosphorus-absent");
    let input = scratch.path("carbon.sdf");
    fs::write(&input, parity_sdf(true, "V2000")).unwrap();
    let cache = scratch.path("cache");
    for (i, flags) in [
        vec![],
        vec!["--observed-v2000-carbon-stereo"],
        vec!["--observed-v2000-phosphorus-stereo"],
        vec![
            "--observed-v2000-carbon-stereo",
            "--observed-v2000-phosphorus-stereo",
        ],
    ]
    .iter()
    .enumerate()
    {
        let out = scratch.path(&format!("out{i}"));
        let mut args = vec![
            "prepare-ligand-native",
            "--sdf",
            &input,
            "--out-dir",
            &out,
            "--cache-dir",
            &cache,
        ];
        args.extend(flags);
        let result = bin(&args);
        assert_ok(&result);
        assert!(String::from_utf8_lossy(&result.stdout).contains("cache_hit = false"));
        let report = fs::read_to_string(Path::new(&out).join("preparation.json")).unwrap();
        if i >= 2 {
            assert!(report.contains("\"observed_phosphorus_centers\": []"));
        }
        if i == 0 {
            assert!(!report.contains("stereo"));
        }
    }
}

const GOL_PEG_ROWS: &str = "\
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
HETATM  120 O1   PEG A 401     -12.000  -9.000   0.500  1.00 20.00           O
HETATM  121 C1   PEG A 401     -10.570  -9.000   0.500  1.00 20.00           C
HETATM  122 C2   PEG A 401     -10.050  -7.572   0.500  1.00 20.00           C
HETATM  123 O2   PEG A 401     -10.422  -6.928   1.722  1.00 20.00           O
HETATM  124 C3   PEG A 401      -9.958  -5.577   1.778  1.00 20.00           C
HETATM  125 C4   PEG A 401     -10.488  -4.911   3.038  1.00 20.00           C
HETATM  126 O4   PEG A 401     -11.913  -4.818   2.966  1.00 20.00           O
";

#[test]
fn complex_composes_phosphorus_stereo_with_gol_and_peg_receptor_policies() {
    let scratch = Scratch::new("p-gol-peg");
    // Same parity-agreeing P(V) fixture as the phosphorus receipts test.
    let mut order: Vec<usize> = (0..16).collect();
    order.swap(0, 7);
    let sdf = scratch.path("p.sdf");
    let agreeing = [1, 2]
        .into_iter()
        .find_map(|parity| {
            let (atoms, bonds) = p_motif(&order, false, parity, true);
            let text = v2000(&atoms, &bonds, false);
            fs::write(&sdf, &text).unwrap();
            let probe = bin(&[
                "prepare-ligand-native",
                "--sdf",
                &sdf,
                "--out-dir",
                &scratch.path(&format!("probe{parity}")),
                "--observed-v2000-phosphorus-stereo",
            ]);
            probe.status.success().then_some(text)
        })
        .expect("one parity mark agrees with the geometry");
    fs::write(&sdf, agreeing).unwrap();

    let with_groups = scratch.path("groups.pdb");
    fs::write(
        &with_groups,
        MINI_PHOSPHORUS_TEST_RECEPTOR.replace("TER\nEND\n", &format!("TER\n{GOL_PEG_ROWS}END\n")),
    )
    .unwrap();
    let plain = scratch.path("plain.pdb");
    fs::write(&plain, MINI_PHOSPHORUS_TEST_RECEPTOR).unwrap();

    // Every receptor and ligand switch is discoverable from the complex help.
    let help = bin(&["prepare-complex-native", "--help"]);
    let help = String::from_utf8_lossy(&help.stdout).into_owned();
    for flag in [
        "--retain-edo-gol",
        "--retain-sulfate",
        "--retain-dms",
        "--model-gol-oh",
        "--retain-peg",
        "--drop-hetero",
        "--allow-fixed-zinc",
        "--allow-fixed-divalent-ions",
        "--observed-v2000-carbon-stereo",
        "--observed-v2000-phosphorus-stereo",
    ] {
        assert!(help.contains(flag), "{flag} missing from complex help");
    }

    let run = |pdb: &str, name: &str, extra: &[&str]| {
        let out = scratch.path(name);
        let mut args = vec![
            "prepare-complex-native",
            "--pdb",
            pdb,
            "--sdf",
            &sdf,
            "--out-dir",
            &out,
            "--model-gol-oh",
            "--retain-peg",
        ];
        args.extend_from_slice(extra);
        let result = bin(&args);
        assert_ok(&result);
        fs::read_to_string(Path::new(&out).join("complex-preparation.json")).unwrap()
    };
    let both = run(
        &with_groups,
        "both",
        &["--observed-v2000-phosphorus-stereo"],
    );
    // Receptor role: both group policies took effect exactly once.
    assert!(both.contains("\"modeled_gol_oh_count\": 1"), "{both}");
    assert!(both.contains("\"retained_peg_group_count\": 1"), "{both}");
    // Ligand role: the phosphorus receipt for source atom 8 / prepared 6.
    assert!(both.contains("\"source_center\": 8"), "{both}");
    assert!(both.contains("\"prepared_center_index\": 6"), "{both}");
    assert!(both.contains("\"phosphorus_stereo_policy\""), "{both}");
    assert_eq!(both.matches("\"observed_phosphorus_centers\"").count(), 1);

    // Absent-group control: the same switches on a receptor without GOL/PEG
    // leave no group receipt while the ligand receipt is unchanged.
    let control = run(&plain, "control", &["--observed-v2000-phosphorus-stereo"]);
    assert!(control.contains("\"modeled_gol_oh_count\": 0"), "{control}");
    assert!(
        control.contains("\"retained_peg_group_count\": 0"),
        "{control}"
    );
    assert!(
        control.contains("\"retained_solvent_group_count\": 0"),
        "{control}"
    );
    assert!(control.contains("\"source_center\": 8"), "{control}");

    // Without the P switch the ligand is rejected for the real reason even
    // when the receptor options are present.
    let out = scratch.path("no_p");
    let rejected = bin(&[
        "prepare-complex-native",
        "--pdb",
        &with_groups,
        "--sdf",
        &sdf,
        "--out-dir",
        &out,
        "--model-gol-oh",
        "--retain-peg",
    ]);
    assert_eq!(rejected.status.code(), Some(1), "{}", stderr(&rejected));
    assert!(stderr(&rejected).contains("stereogenic phosphorus center is unsupported"));
    assert!(!Path::new(&out).join("receptor.pdbqt").exists());
}

/// Explicit-hydrogen V2000 phosphines: `methyl_hydroxy` is P(CH3)(OH)H
/// (three distinct substituents), otherwise trimethylphosphine.
fn phosphine_sdf(methyl_hydroxy: bool) -> String {
    let mut atoms = vec![Atom {
        symbol: "P",
        position: [0., 0., 0.],
        parity: 0,
    }];
    let mut bonds: Vec<Connection> = Vec::new();
    let centers: Vec<[f64; 3]> = if methyl_hydroxy {
        vec![[1.85, 0., 0.5]]
    } else {
        vec![[1.4, 1.0, 0.8], [-1.4, 1.0, 0.8], [0., -1.6, 0.8]]
    };
    for c in &centers {
        atoms.push(Atom {
            symbol: "C",
            position: *c,
            parity: 0,
        });
        let carbon = atoms.len();
        bonds.push((1, carbon, 1));
        let norm = c.iter().map(|v| v * v).sum::<f64>().sqrt();
        let u = [c[0] / norm, c[1] / norm, c[2] / norm];
        let seed = if u[0].abs() < 0.9 {
            [1., 0., 0.]
        } else {
            [0., 1., 0.]
        };
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let e1 = cross(u, seed);
        let n1 = e1.iter().map(|v| v * v).sum::<f64>().sqrt();
        let e1 = [e1[0] / n1, e1[1] / n1, e1[2] / n1];
        let e2 = cross(u, e1);
        for k in 0..3 {
            let phi = k as f64 * std::f64::consts::TAU / 3.;
            let h: [f64; 3] = std::array::from_fn(|a| {
                c[a] + 1.09 * (0.334 * u[a] + 0.943 * (phi.cos() * e1[a] + phi.sin() * e2[a]))
            });
            atoms.push(Atom {
                symbol: "H",
                position: h,
                parity: 0,
            });
            bonds.push((carbon, atoms.len(), 1));
        }
    }
    if methyl_hydroxy {
        atoms.push(Atom {
            symbol: "O",
            position: [-0.8, 1.3, 0.5],
            parity: 0,
        });
        bonds.push((1, atoms.len(), 1));
        let oxygen = atoms.len();
        atoms.push(Atom {
            symbol: "H",
            position: [-1.4, 2.0, 0.9],
            parity: 0,
        });
        bonds.push((oxygen, atoms.len(), 1));
        atoms.push(Atom {
            symbol: "H",
            position: [-0.7, -1.0, 0.6],
            parity: 0,
        });
        bonds.push((1, atoms.len(), 1));
    }
    v2000(&atoms, &bonds, false)
}

/// Cache key of a 3D-SDF ligand job, mirroring `native_prep_cache::cache_key`.
/// The build fingerprint is the build-script input, not a reported key.
fn ligand_cache_key(sdf: &str, options: &str) -> String {
    let digest = fd_chem::sha256_hex(&fs::read(sdf).unwrap());
    fd_chem::sha256_hex(
        format!(
            "native-prep-cache-v2\0{}\0{}\0ligand\0{digest}\0{options}",
            env!("CARGO_PKG_VERSION"),
            env!("FD_NATIVE_PREP_BUILD_ID")
        )
        .as_bytes(),
    )
}

#[test]
fn trivalent_phosphorus_is_closed_on_every_route_with_a_versioned_cache_identity() {
    let scratch = Scratch::new("phosphine");
    let cache = scratch.path("cache");
    let run = |name: &str, sdf: &str, flags: &[&str]| {
        let out = scratch.path(name);
        let mut args = vec![
            "prepare-ligand-native",
            "--sdf",
            sdf,
            "--out-dir",
            &out,
            "--cache-dir",
            &cache,
        ];
        args.extend_from_slice(flags);
        bin(&args)
    };
    let distinct = scratch.path("distinct.sdf");
    fs::write(&distinct, phosphine_sdf(true)).unwrap();
    let symmetric = scratch.path("trimethyl.sdf");
    fs::write(&symmetric, phosphine_sdf(false)).unwrap();
    let carbon = "--observed-v2000-carbon-stereo";
    let phosphorus = "--observed-v2000-phosphorus-stereo";
    let routes: [(&str, Vec<&str>); 4] = [
        ("none", vec![]),
        ("carbon", vec![carbon]),
        ("p", vec![phosphorus]),
        ("both", vec![carbon, phosphorus]),
    ];

    // Old (pre-closure) cache option texts of the routes that admitted the
    // lone-pair center; their entries must be unreachable now.
    let carbon_text = "native 3d sdf v2000 scoring=vina hydrogens=keep stereo=native-stereo-v2000-observed-carbon-parity-3d-v1 validation=monocycle-proof-v1";
    let strict_text = "native 3d sdf v2000 scoring=vina hydrogens=keep";
    let admission = " admission=trivalent-p-closed-v2";

    // Supported symmetric trimethyl control on every route: cold, then replay.
    let mut planted = Vec::new();
    for (index, (name, flags)) in routes.iter().enumerate() {
        let first = run(&format!("s{index}a"), &symmetric, flags);
        assert_ok(&first);
        let text = String::from_utf8_lossy(&first.stdout).into_owned();
        assert!(text.contains("cache_hit = false"), "{name}: {text}");
        let second = run(&format!("s{index}b"), &symmetric, flags);
        assert_ok(&second);
        assert!(String::from_utf8_lossy(&second.stdout).contains("cache_hit = true"));
        let key = text
            .split("cache_key = ")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .to_owned();
        // The report keeps its pre-existing option line: no admission token.
        let report = fs::read_to_string(
            Path::new(&scratch.path(&format!("s{index}a"))).join("preparation.json"),
        )
        .unwrap();
        assert!(
            !report.contains("admission="),
            "{name}: report options changed"
        );
        let old = match *name {
            "none" => strict_text.to_owned(),
            "carbon" => carbon_text.to_owned(),
            "p" => format!("{strict_text} phosphorus-stereo=native-stereo-v2000-observed-neutral-oxo-pv-parity-3d-v1"),
            _ => format!("{carbon_text} phosphorus-stereo=native-stereo-v2000-observed-carbon-and-neutral-oxo-pv-parity-3d-v1"),
        };
        assert_eq!(
            key,
            ligand_cache_key(&symmetric, &format!("{old}{admission}")),
            "{name}"
        );
        planted.push((flags.clone(), old.clone(), key.clone()));
        planted.push((
            flags.clone(),
            format!("{old} admission=trivalent-p-closed-v1"),
            key,
        ));
    }

    // Distinct and unresolved branch equivalence are rejected on every route.
    for (index, (name, flags)) in routes.iter().enumerate() {
        let result = run(&format!("d{index}"), &distinct, flags);
        assert_eq!(result.status.code(), Some(1), "{name}: {}", stderr(&result));
        assert!(
            stderr(&result).contains("stereogenic phosphorus center is unsupported"),
            "{name}: {}",
            stderr(&result)
        );
        assert!(!Path::new(&scratch.path(&format!("d{index}"))).exists());
    }

    // Plant a verifiable entry at the OLD key of the distinct phosphine for the
    // routes that previously admitted it: the old unsafe replay is inaccessible.
    for (index, (flags, old, source_key)) in planted.iter().enumerate() {
        let old_key = ligand_cache_key(&distinct, old);
        let entry = Path::new(&cache).join(&old_key);
        fs::create_dir_all(&entry).unwrap();
        let source = Path::new(&cache).join(source_key);
        for file in ["ligand.pdbqt", "ligand.fdmol", "preparation.json"] {
            fs::copy(source.join(file), entry.join(file)).unwrap();
        }
        let sidecar = fs::read_to_string(source.join("entry.json")).unwrap();
        fs::write(
            entry.join("entry.json"),
            sidecar.replace(source_key, &old_key),
        )
        .unwrap();
        let result = run(&format!("old{index}"), &distinct, flags);
        assert_eq!(result.status.code(), Some(1), "{old}: {}", stderr(&result));
        assert!(stderr(&result).contains("stereogenic phosphorus center is unsupported"));
        assert!(!stderr(&result).contains("corrupt"), "{}", stderr(&result));
    }
}
