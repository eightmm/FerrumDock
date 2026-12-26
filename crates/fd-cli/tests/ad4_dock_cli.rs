//! AD4 docking, minimization and optional CUDA comparison to classical AutoDock.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

#[path = "../../fd-chem/tests/support/imported_autogrid.rs"]
mod autogrid;
#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes/3ptb")
        .join(name)
}

/// An exclusively owned directory and its uncreated `out` destination, which
/// lives only as long as the owner.
fn destination(case: &str) -> (Scratch, PathBuf) {
    let owner = Scratch::new(&format!("fd-ad4-dock-{case}"));
    let out = owner.0.join("out");
    (owner, out)
}

fn dock_with(ligand: &Path, out: &Path, backend: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(["dock", "--scoring", "ad4", "--backend", backend])
        .arg("--receptor")
        .arg(fixture("receptor.fdmol"))
        .arg("--ligand")
        .arg(ligand)
        .arg("--box-json")
        .arg(fixture("box.json"))
        .arg("--out-dir")
        .arg(out)
        .args([
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "3",
            "--local-evals",
            "32",
            "--num-modes",
            "3",
            "--seed",
            "7",
            "--spacing",
            "0.5",
        ])
        .args(extra)
        .output()
        .unwrap()
}

fn dock(out: &Path, backend: &str, extra: &[&str]) -> Output {
    dock_with(&fixture("ligand.fdmol"), out, backend, extra)
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn score_rows(out: &Path) -> Vec<Vec<String>> {
    fs::read_to_string(out.join("scores.tsv"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|line| line.split('\t').map(str::to_owned).collect())
        .collect()
}

#[test]
fn cpu_dock_publishes_finite_ad4_poses_and_manifest() {
    let (_out_owner, out) = destination("cpu");
    let result = dock(
        &out,
        "cpu",
        &[
            "--reference-ligand",
            fixture("ligand.fdmol").to_str().unwrap(),
        ],
    );
    assert!(result.status.success(), "{}", stderr(&result));
    let manifest = fs::read_to_string(out.join("manifest.json")).unwrap();
    for fragment in [
        r#""schema_version": "fd-ad4-dock-v1""#,
        r#""backend": "cpu""#,
        r#""mode": "grid""#,
        r#""optimizer": "opt00""#,
        r#""seed": 7"#,
        r#""reference_ligand": true"#,
        r#""cuda_execution": null"#,
        r#""timing_ms""#,
        r#""stop_reason": "Completed""#,
    ] {
        assert!(
            manifest.contains(fragment),
            "missing {fragment}\n{manifest}"
        );
    }
    let rows = score_rows(&out);
    assert!((1..=3).contains(&rows.len()));
    for row in &rows {
        let reported: f64 = row[4].parse().unwrap();
        let inter: f64 = row[5].parse().unwrap();
        let torsional: f64 = row[7].parse().unwrap();
        assert!(reported.is_finite());
        assert!((reported - (inter + torsional)).abs() < 1e-9);
        assert!(row.last().unwrap().parse::<f64>().unwrap().is_finite());
        // The CPU search objective and its FP64 replay are the same evaluator.
        assert_eq!(row[9], row[10]);
    }
    let pdbqt = fs::read_to_string(out.join("poses.pdbqt")).unwrap();
    assert_eq!(
        pdbqt.lines().filter(|l| l.starts_with("MODEL ")).count(),
        rows.len()
    );
    assert!(pdbqt.contains("PROFILE=ad4"));
    assert_eq!(
        fs::read_to_string(out.join("poses.sdf"))
            .unwrap()
            .matches("$$$$")
            .count(),
        rows.len()
    );
    // The same seed reproduces the same ranked scores.
    let (_again_owner, again) = destination("cpu-again");
    assert!(dock(&again, "cpu", &[]).status.success());
    let strip = |dir: &Path| -> Vec<String> {
        score_rows(dir)
            .into_iter()
            .map(|r| r[..11].join("\t"))
            .collect()
    };
    assert_eq!(strip(&out), strip(&again));
}

#[test]
fn unsupported_ad4_combinations_fail_before_creating_output() {
    for (case, extra, message) in [
        (
            "seeds",
            &["--seeds", "1,2"][..],
            "'--seeds' is not supported",
        ),
        (
            "num-seeds",
            &["--num-seeds", "2"][..],
            "'--num-seeds' is not supported",
        ),
        (
            "pockets",
            &["--pocket-set", "pockets.json"][..],
            "'--pocket-set' is not supported",
        ),
        (
            "sidechains",
            &["--receptor-sidechains", "x.json"][..],
            "'--receptor-sidechains' is not supported",
        ),
        (
            "ensemble",
            &["--ligand-ensemble", "x.json"][..],
            "'--ligand-ensemble' is not supported",
        ),
        (
            "resident-mc",
            &["--resident-mc"][..],
            "'--resident-mc' is not supported",
        ),
        (
            "resident-csa",
            &["--resident-csa"][..],
            "'--resident-csa' is not supported",
        ),
        (
            "lga",
            &["--search-strategy", "lga"][..],
            "--search-strategy mc",
        ),
        (
            "csa",
            &["--search-strategy", "csa"][..],
            "--search-strategy mc",
        ),
        (
            "optimizer",
            &["--optimizer", "opt01"][..],
            "--optimizer opt00",
        ),
        (
            "refine",
            &["--refine-direct", "rescore"][..],
            "'--refine-direct' is not supported",
        ),
    ] {
        for backend in ["cpu", "cuda"] {
            let (_out_owner, out) = destination(case);
            let result = dock(&out, backend, extra);
            assert_eq!(
                result.status.code(),
                Some(2),
                "{case}/{backend}: {}",
                stderr(&result)
            );
            assert!(
                stderr(&result).contains(message),
                "{case}/{backend}: {}",
                stderr(&result)
            );
            assert!(!out.exists(), "{case}/{backend}");
        }
    }
}

#[test]
fn explicit_cuda_never_falls_back_to_cpu() {
    let (_out_owner, out) = destination("device");
    let result = dock(&out, "cuda", &["--device-ordinal", "2147483647"]);
    assert_eq!(result.status.code(), Some(1));
    assert!(
        stderr(&result).contains("CPU fallback is disabled"),
        "{}",
        stderr(&result)
    );
    assert!(!out.exists());
}

#[test]
fn approximate_charge_ligand_is_rejected_before_search() {
    let (_prepared_owner, prepared) = destination("approximate-ligand");
    fs::create_dir(&prepared).unwrap();
    let pdbqt = format!(
        "REMARK FerrumDock charge-domain approximate-sigma-v1\n{}",
        fs::read_to_string(fixture("ligand.pdbqt")).unwrap()
    );
    let manifest = fs::read_to_string(fixture("ligand.fdmol")).unwrap();
    let hash = fd_chem::sha256_hex(pdbqt.as_bytes());
    let updated = manifest
        .lines()
        .map(|l| {
            if l.starts_with("input_sha256 ") {
                format!("input_sha256 {hash}")
            } else {
                l.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(prepared.join("ligand.fdmol"), updated).unwrap();
    fs::write(prepared.join("ligand.pdbqt"), pdbqt).unwrap();
    let (_out_owner, out) = destination("approximate");
    let result = dock_with(&prepared.join("ligand.fdmol"), &out, "cpu", &[]);
    assert_eq!(result.status.code(), Some(2), "{}", stderr(&result));
    assert!(
        stderr(&result)
            .contains("AD4 scoring does not support approximate-sigma-v1 ligand charges"),
        "{}",
        stderr(&result)
    );
    assert!(!out.exists());
}

#[test]
#[ignore = "requires a live NVIDIA GPU and bundled Rust PTX"]
fn live_cuda_dock_matches_cpu_fp64_replay() {
    let (_out_owner, out) = destination("cuda");
    let result = dock(&out, "cuda", &[]);
    assert!(result.status.success(), "{}", stderr(&result));
    let manifest = fs::read_to_string(out.join("manifest.json")).unwrap();
    for fragment in [
        r#""backend": "cuda""#,
        r#""search_precision": "fp32""#,
        r#""replay_precision": "fp64""#,
        r#""grid_source": "native-analytic""#,
        r#""execution": "host-mc-device-opt00""#,
    ] {
        assert!(
            manifest.contains(fragment),
            "missing {fragment}\n{manifest}"
        );
    }
    let rows = score_rows(&out);
    assert!(!rows.is_empty());
    for row in &rows {
        let replay: f64 = row[9].parse().unwrap();
        let device: f64 = row[10].parse().unwrap();
        assert!(replay.is_finite() && device.is_finite());
        assert!(
            (replay - device).abs() <= 5e-2 + 1e-2 * replay.abs(),
            "CPU FP64 replay {replay} vs CUDA {device}"
        );
    }
    assert_eq!(
        fs::read_to_string(out.join("poses.pdbqt"))
            .unwrap()
            .lines()
            .filter(|l| l.starts_with("MODEL "))
            .count(),
        rows.len()
    );
}

fn value(text: &str, key: &str) -> f64 {
    text.lines()
        .find_map(|l| l.strip_prefix(&format!("{key} = ")))
        .unwrap_or_else(|| panic!("missing {key}"))
        .parse()
        .unwrap()
}

#[test]
fn minimize_publishes_native_profile_terms_and_charges_only_the_solver_budget() {
    #[allow(dead_code)]
    #[path = "../src/json_min.rs"]
    mod json_min;
    use json_min::{into_object, take, take_number, take_string, Parser};

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/1stp");
    let root = Scratch::new("fd-ad4-minimize");
    let command = |cmd: &str| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_ferrumdock"));
        c.arg(cmd)
            .args(["--scoring", "ad4"])
            .arg("--receptor")
            .arg(fixture.join("receptor.fdmol"))
            .arg("--ligand")
            .arg(fixture.join("ligand.fdmol"));
        c
    };
    let initial = command("score-complex").output().unwrap();
    assert!(initial.status.success(), "{}", stderr(&initial));
    let expected = value(
        &String::from_utf8(initial.stdout).unwrap(),
        "ad4_inter_plus_tors_kcal_mol",
    );
    let out = root.0.join("ad4");
    let output = command("minimize")
        .arg("--out-dir")
        .arg(&out)
        .args(["--local-evals", "1"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let raw = fs::read_to_string(out.join("manifest.json")).unwrap();
    let mut doc = into_object(Parser::new(&raw).parse_document().unwrap(), "manifest").unwrap();
    assert_eq!(
        take_string(&mut doc, "schema_version").unwrap(),
        "fd-minimize-direct-v1"
    );
    assert_eq!(take_string(&mut doc, "scoring").unwrap(), "ad4");
    assert_eq!(
        take_number(&mut doc, "local_joint_evaluations").unwrap(),
        1.
    );
    assert_eq!(take_number(&mut doc, "total_evaluations").unwrap(), 1.);
    for key in ["initial_score", "final_score"] {
        let mut score = into_object(take(&mut doc, key).unwrap(), key).unwrap();
        let e = take_number(&mut score, "reported_score").unwrap();
        assert!((e - expected).abs() < 1e-7, "ad4 {e} {expected}");
    }
    assert!(!raw.contains("conformational_divisor"));
    let pdbqt = fs::read_to_string(out.join("poses.pdbqt")).unwrap();
    assert!(pdbqt.contains("PROFILE=ad4"));
    assert!(!pdbqt.contains("VINA RESULT"));
    let original = fs::read_to_string(fixture.join("ligand.pdbqt")).unwrap();
    let atoms = |text: &str| {
        text.lines()
            .filter(|l| l.starts_with("ATOM") || l.starts_with("HETATM"))
            .map(|l| fd_chem::parse_atom_record(l).unwrap())
            .collect::<Vec<_>>()
    };
    let original = atoms(&original);
    let final_atoms = atoms(&pdbqt);
    assert_eq!(original.len(), final_atoms.len());
    for (a, b) in original.iter().zip(&final_atoms) {
        assert_eq!(
            (a.serial, a.ad_type, a.partial_charge, a.position_angstrom),
            (b.serial, b.ad_type, b.partial_charge, b.position_angstrom)
        );
    }
    let sdf = fs::read_to_string(out.join("poses.sdf")).unwrap();
    let counts = sdf.lines().nth(3).unwrap();
    assert!(counts.ends_with("V2000"));
    assert_eq!(counts[..3].trim().parse::<usize>().unwrap(), original.len());
    assert!(sdf.contains("\n>  <FERRUMDOCK_PROFILE>\nad4\n\n"));
    assert_eq!(sdf.lines().filter(|l| *l == "$$$$").count(), 1);
    let bad = command("minimize")
        .arg("--out-dir")
        .arg(root.0.join("wrong-optimizer"))
        .args(["--optimizer", "opt01"])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
    assert!(!root.0.join("wrong-optimizer").exists());
}

fn minimize_cuda(out_dir: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args([
            "minimize",
            "--scoring",
            "ad4",
            "--mode",
            "grid",
            "--backend",
            "cuda",
        ])
        .arg("--receptor")
        .arg(fixture("receptor.fdmol"))
        .arg("--ligand")
        .arg(fixture("ligand.fdmol"))
        .arg("--out-dir")
        .arg(out_dir)
        .args(extra)
        .output()
        .unwrap()
}

#[test]
fn cuda_ad4_grid_requires_explicit_opt00_budget_before_creating_output() {
    for (case, extra, message) in [
        ("cap", &[][..], "requires an explicit --local-evals"),
        (
            "optimizer",
            &["--optimizer", "opt01", "--local-evals", "1"][..],
            "supports --optimizer opt00",
        ),
        (
            "device",
            &["--device-ordinal", "2147483647", "--local-evals", "1"][..],
            "",
        ),
    ] {
        let (_out_owner, out_dir) = destination(case);
        let result = minimize_cuda(&out_dir, extra);
        assert!(!result.status.success());
        assert!(stderr(&result).contains(message));
        assert!(!out_dir.exists());
    }
}

#[test]
#[ignore = "requires a live NVIDIA GPU and bundled Rust PTX"]
fn live_cuda_ad4_grid_budget_one_publishes_replayed_pose() {
    let (_out_owner, out_dir) = destination("live");
    let result = minimize_cuda(&out_dir, &["--local-evals", "1", "--spacing", "0.5"]);
    assert!(result.status.success(), "{}", stderr(&result));
    let manifest = fs::read_to_string(out_dir.join("manifest.json")).unwrap();
    for fragment in [
        r#""backend":"cuda""#,
        r#""source":"native-analytic""#,
        r#""local_joint_evaluations":1"#,
        r#""initial_energy_only_evaluations":1"#,
        r#""final_energy_only_evaluations":1"#,
        r#""total_evaluations":3"#,
    ] {
        assert!(
            manifest.contains(fragment),
            "missing {fragment} in {manifest}"
        );
    }
    assert!(out_dir.join("poses.pdbqt").is_file());
    assert!(out_dir.join("poses.sdf").is_file());
}

#[test]
#[ignore = "requires live CUDA and FD_AD4_1IEP_SOLUTION"]
fn live_imported_ad4_matches_classical_autodock426() {
    use fd_core::{MolecularKinematics, Pose, Vec3};
    use fd_cuda::{ad4, CudaSession};
    use fd_scoring::{
        ad4::{Ad4Profile, Ad4Site},
        SearchBox,
    };

    let session = CudaSession::new(0).unwrap();
    let (raw, maps) = autogrid::load();
    let grid = ad4::import_autogrid(&maps, &Ad4Profile::default()).unwrap();
    assert!(
        matches!(grid.source(),ad4::GridSource::ImportedAutoGrid{channel_digests} if channel_digests.len()==8)
    );
    let ligand: Vec<_> = raw
        .atoms
        .iter()
        .map(|atom| Ad4Site {
            position: atom.position_angstrom,
            atom_type: atom.raw_ad_type.parse().unwrap(),
            charge: atom.partial_charge,
        })
        .collect();
    let kin = MolecularKinematics::new(
        ligand.iter().map(|a| a.position).collect(),
        ligand[0].position,
        vec![],
    )
    .unwrap();
    let bbox = SearchBox::new(maps.metadata().center, Vec3::new(19., 19., 19.)).unwrap();
    for (offset, expected) in autogrid::epdb_references() {
        let pose = Pose {
            translation: offset,
            ..Pose::identity(0)
        };
        let req = ad4::GridOptRequest {
            grid: &grid,
            ligand: &ligand,
            kinematics: &kin,
            pose: &pose,
            pairs: &[],
            search_box: &bbox,
            torsion_count: 0,
            options: fd_cuda::LocalOptOptions {
                max_evaluations: 1,
                ..Default::default()
            },
        };
        let value = ad4::evaluate_grid_pose(&session, &req, false).unwrap();
        let joint = ad4::evaluate_grid_pose(&session, &req, true).unwrap();
        let fixed = ad4::minimize_grid_opt00(&session, &req).unwrap();
        eprintln!(
            "offset={offset:?} CUDA={} AutoDock4={expected:.4}",
            value.inter
        );
        assert!((value.inter - expected).abs() < 1e-4);
        assert_eq!(value.inter, joint.inter);
        assert!((f64::from(fixed.summary.inter_energy) - expected).abs() < 1e-4);
        assert_eq!(fixed.summary.evaluations, 1);
        for (g, site) in joint.atom_gradients.unwrap().into_iter().zip(&ligand) {
            let p = site.position + offset;
            let gradient = |point| {
                maps.evaluate(site.atom_type, site.charge, point)
                    .unwrap()
                    .gradient
            };
            let expected = gradient(p);
            let origin = maps.bounds().0;
            let local = (p - origin) * (1. / maps.metadata().spacing);
            // At an exact face either adjacent cell supplies a one-sided slope
            // after FP32 packing. Tangential derivatives remain continuous.
            for (axis, f, got, reference) in [
                (Vec3::new(1., 0., 0.), local.x, g.x, expected.x),
                (Vec3::new(0., 1., 0.), local.y, g.y, expected.y),
                (Vec3::new(0., 0., 1.), local.z, g.z, expected.z),
            ] {
                let mut error = (got - reference).abs();
                if (f - f.round()).abs() < 1e-12 {
                    for sign in [-1., 1.] {
                        let slope = gradient(p + axis * (sign * 1e-7)).dot(axis);
                        error = error.min((got - slope).abs());
                    }
                }
                assert!(error < 1e-4, "{p:?}, {axis:?}, {got} vs {reference}");
            }
        }
    }
}
