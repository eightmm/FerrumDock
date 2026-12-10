use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fd_cli::research_api::{
    dock, dock_grid, Backend, BoxSpec, DockError, DockRequest, MoleculeSource,
};
use fd_core::Vec3;

fn fixture(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(path)
}

fn command(command: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ferrumdock"));
    cmd.arg(command);
    cmd
}

fn prepared(command_name: &str, receptor: &str, ligand: &str) -> Command {
    let mut cmd = command(command_name);
    cmd.arg("--receptor")
        .arg(fixture(receptor))
        .arg("--ligand")
        .arg(fixture(ligand));
    cmd
}

fn text(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn field(text: &str, key: &str) -> f64 {
    text.lines()
        .find_map(|line| line.strip_prefix(key))
        .unwrap_or_else(|| panic!("missing {key} in {text}"))
        .parse()
        .unwrap()
}

fn number(json: &str, key: &str) -> f64 {
    let key = format!("\"{key}\":");
    let value = json.split_once(&key).unwrap().1;
    value.split([',', '}']).next().unwrap().parse().unwrap()
}

fn object<'a>(json: &'a str, key: &str) -> &'a str {
    let key = format!("\"{key}\":{{");
    json.split_once(&key).unwrap().1.split_once('}').unwrap().0
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let parent = std::env::temp_dir();
        for attempt in 0..100 {
            let path = parent.join(format!("fd-ws21-{label}-{}-{attempt}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("{error}"),
            }
        }
        panic!("no scratch directory");
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

const RECEPTOR: &str = "pdb_complexes/3ptb/receptor.fdmol";
const LIGAND: &str = "pdb_complexes/3ptb/ligand.fdmol";

#[test]
fn cpu_minimize_matches_score_start_and_preserves_prepared_identity() {
    let scratch = Scratch::new("cpu");
    let ligand = fd_chem::load_prepared_molecule(&fixture(LIGAND)).unwrap();
    for scoring in ["vina", "vinardo"] {
        for mode in ["direct", "grid"] {
            let args = ["--mode", mode, "--scoring", scoring, "--backend", "cpu"];
            let scored = text(
                prepared("score-complex", RECEPTOR, LIGAND)
                    .args(args)
                    .output()
                    .unwrap(),
            );
            let initial = field(&scored, "reported_score = ");
            let start_energy = field(&scored, "search_objective = ");
            for optimizer in ["opt00", "opt01", "opt02", "opt03"] {
                let out = scratch.0.join(format!("{mode}-{scoring}-{optimizer}"));
                let mut cmd = prepared("minimize", RECEPTOR, LIGAND);
                cmd.args(args)
                    .args(["--optimizer", optimizer, "--local-evals", "16", "--out-dir"])
                    .arg(&out);
                let minimized = text(cmd.output().unwrap());
                assert_eq!(field(&minimized, "initial_reported_score = "), initial);
                let manifest_path = out.join("manifest.json");
                let manifest = fs::read_to_string(&manifest_path).unwrap();
                assert!(manifest.contains("\"schema_version\":\"fd-minimize-v1\""));
                assert!(manifest.contains(&format!("\"optimizer\":\"{optimizer}\"")));
                let actual = number(&manifest, "local_joint_evaluations");
                assert!((1.0..=16.0).contains(&actual));
                assert_eq!(number(&manifest, "initial_joint_evaluations"), 1.0);
                assert_eq!(number(&manifest, "initial_energy_only_evaluations"), 0.0);
                assert_eq!(number(&manifest, "total_evaluations"), actual + 1.0);
                let final_score = object(&manifest, "final_score");
                assert!(number(final_score, "search_objective") <= start_energy + 1e-10);
                let pdbqt = fs::read_to_string(out.join("poses.pdbqt")).unwrap();
                let atoms: Vec<_> = pdbqt
                    .lines()
                    .filter(|line| line.starts_with("ATOM") || line.starts_with("HETATM"))
                    .map(|line| fd_chem::parse_atom_record(line).unwrap())
                    .collect();
                assert_eq!(atoms.len(), ligand.atoms.len());
                assert!(atoms
                    .iter()
                    .zip(&ligand.atoms)
                    .all(|(got, expected)| got.serial == expected.raw.serial
                        && got.raw_ad_type == expected.raw.raw_ad_type));
                let sdf = fs::read_to_string(out.join("poses.sdf")).unwrap();
                assert_eq!(sdf.lines().filter(|line| *line == "$$$$").count(), 1);
                assert!(sdf.lines().nth(3).unwrap().contains("V2000"));
                assert_eq!(cmd.output().unwrap().status.code(), Some(2));
                assert_eq!(fs::read_to_string(manifest_path).unwrap(), manifest);
            }
        }
    }
}

#[test]
fn exhausted_minimize_budget_keeps_initial_pose_and_reports_work() {
    let scratch = Scratch::new("one-eval");
    let out = scratch.0.join("result");
    let result = text(
        prepared("minimize", RECEPTOR, LIGAND)
            .args(["--local-evals", "1", "--out-dir"])
            .arg(&out)
            .output()
            .unwrap(),
    );
    assert!(result.contains("termination = maximum-evaluations"));
    let manifest = fs::read_to_string(out.join("manifest.json")).unwrap();
    assert_eq!(
        object(&manifest, "initial_score"),
        object(&manifest, "final_score")
    );
    assert_eq!(number(&manifest, "local_joint_evaluations"), 1.0);
    assert_eq!(number(&manifest, "local_iterations"), 0.0);
    let ligand = fd_chem::load_prepared_molecule(&fixture(LIGAND)).unwrap();
    let pdbqt = fs::read_to_string(out.join("poses.pdbqt")).unwrap();
    let positions: Vec<_> = pdbqt
        .lines()
        .filter(|line| line.starts_with("ATOM") || line.starts_with("HETATM"))
        .map(|line| fd_chem::parse_atom_record(line).unwrap().position_angstrom)
        .collect();
    assert_eq!(
        positions,
        ligand
            .atoms
            .iter()
            .map(|atom| atom.raw.position_angstrom)
            .collect::<Vec<_>>()
    );
}

#[test]
fn unsupported_cuda_requests_fail_before_opening_inputs_or_creating_output() {
    let scratch = Scratch::new("unsupported");
    let out = scratch.0.join("result");
    for (command_name, scoring, mode) in [
        ("score-complex", "ad4", "grid"),
        ("score-complex", "ferrum-s0", "grid"),
        ("score-complex", "ferrum-s1", "direct"),
        ("minimize", "vinardo", "direct"),
        ("minimize", "ferrum-s0", "grid"),
    ] {
        let mut cmd = prepared(command_name, "missing-receptor", "missing-ligand");
        cmd.args([
            "--backend",
            "cuda",
            "--scoring",
            scoring,
            "--mode",
            mode,
            "--device-ordinal",
            "9999",
        ]);
        if command_name == "minimize" {
            cmd.arg("--out-dir").arg(&out);
        }
        let output = cmd.output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(2),
            "{command_name} {scoring} {mode}"
        );
        assert!(output.stdout.is_empty());
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(error.contains("unsupported --backend cuda"), "{error}");
        assert!(!out.exists());
    }
    for name in ["dock", "screen"] {
        let mut cmd = if name == "dock" {
            prepared(name, "missing-receptor", "missing-ligand")
        } else {
            let mut cmd = command(name);
            cmd.args(["--manifest", "missing.json"]);
            cmd
        };
        let output = cmd
            .args([
                "--backend",
                "cuda",
                "--scoring",
                "ad4",
                "--refine-direct",
                "rescore",
                "--out-dir",
            ])
            .arg(&out)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        let err = String::from_utf8(output.stderr).unwrap();
        // AD4 dock has its own single-seed surface and rejects the refinement flag.
        let expected = if name == "dock" {
            "'--refine-direct' is not supported"
        } else {
            "unsupported --backend cuda"
        };
        assert!(err.contains(expected), "{err}");
        assert!(!out.exists());

        // With a supported CUDA grid profile, `--refine-direct rescore` is allowed as
        // a declared CPU direct stage and reaches input opening rather than exiting 2.
        let mut hybrid = if name == "dock" {
            prepared(name, "missing-receptor", "missing-ligand")
        } else {
            let mut cmd = command(name);
            cmd.args(["--manifest", "missing.json"]);
            cmd
        };
        let hybrid_out = hybrid
            .args([
                "--backend",
                "cuda",
                "--refine-direct",
                "rescore",
                "--out-dir",
            ])
            .arg(&out)
            .output()
            .unwrap();
        let hybrid_err = String::from_utf8(hybrid_out.stderr).unwrap();
        assert!(
            !hybrid_err.contains("unsupported --backend cuda")
                && !hybrid_err.contains("--refine-direct:"),
            "{hybrid_err}"
        );
        assert!(!out.exists());
    }
}

#[test]
fn supported_cuda_requests_report_unavailable_device_without_artifacts() {
    let scratch = Scratch::new("unavailable");
    let out = scratch.0.join("result");
    for command_name in ["score-complex", "minimize"] {
        let mut cmd = prepared(command_name, RECEPTOR, LIGAND);
        cmd.args([
            "--backend",
            "cuda",
            "--mode",
            "grid",
            "--scoring",
            "vinardo",
            "--device-ordinal",
            "9999",
        ]);
        if command_name == "minimize" {
            cmd.arg("--out-dir").arg(&out);
        }
        let output = cmd.output().unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        assert!(!out.exists());
    }
}

fn research_request() -> DockRequest {
    let mut req = DockRequest::new(
        MoleculeSource::Manifest(fixture(RECEPTOR)),
        MoleculeSource::Manifest(fixture(LIGAND)),
        BoxSpec {
            center: Vec3::new(-2.0, 14.0, 17.0),
            size: Vec3::new(16.0, 16.0, 16.0),
        },
    );
    req.exhaustiveness = 3;
    req.mc_steps = 1;
    req.local_evals = 32;
    req.evaluation_budget = Some(192);
    req
}

#[test]
fn native_research_cpu_preserves_results_and_invalid_cuda_never_falls_back() {
    let mut req = research_request();
    let legacy = dock(&req, None).unwrap();
    let native = dock_grid(&req, None).unwrap();
    assert_eq!(legacy.provenance, native.provenance);
    assert_eq!(legacy.poses, native.poses);
    req.backend = Backend::Cuda { ordinal: 9999 };
    assert!(matches!(
        dock_grid(&req, None),
        Err(DockError::BackendUnavailable { .. })
    ));
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_cuda_direct_scores_flexible_ligand_and_box_against_cpu() {
    for profile in ["vina", "vinardo"] {
        let score = |backend| {
            text(
                prepared("score-complex", RECEPTOR, LIGAND)
                    .args([
                        "--backend",
                        backend,
                        "--mode",
                        "direct",
                        "--scoring",
                        profile,
                        "--center",
                        "-2,14,17",
                        "--size",
                        "4,4,4",
                    ])
                    .output()
                    .unwrap(),
            )
        };
        let cpu = score("cpu");
        let gpu = score("cuda");
        assert!(gpu.contains("kernel_mapping = block-per-pose"));
        assert!(gpu.contains("local_optimizer_evaluations = 0"));
        for term in [
            "intermolecular = ",
            "intramolecular = ",
            "box_penalty = ",
            "search_objective = ",
        ] {
            let expected = field(&cpu, term);
            assert!(
                (field(&gpu, term) - expected).abs() < 2e-3 + expected.abs() * 2e-6,
                "{profile}: {term}"
            );
        }
        assert_ne!(field(&gpu, "intramolecular = "), 0.0);
        assert!(field(&gpu, "box_penalty = ") > 0.0);
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_cuda_score_and_minimize_reuse_fixed_pose_grid() {
    let scratch = Scratch::new("cuda");
    for (scoring, receptor, ligand) in [("vina", RECEPTOR, LIGAND), ("vinardo", RECEPTOR, LIGAND)] {
        let flags = ["--mode", "grid", "--scoring", scoring, "--spacing", "0.5"];
        let cpu = text(
            prepared("score-complex", receptor, ligand)
                .args(flags)
                .output()
                .unwrap(),
        );
        let device = text(
            prepared("score-complex", receptor, ligand)
                .args(flags)
                .args(["--backend", "cuda"])
                .output()
                .unwrap(),
        );
        assert!(device.contains("energy_only_evaluations = 1"));
        assert!(device.contains("local_optimizer_evaluations = 0"));
        assert!(device.contains("local_optimizer_iterations = 0"));
        for component in [
            "intermolecular = ",
            "intramolecular = ",
            "box_penalty = ",
            "search_objective = ",
        ] {
            assert!(
                (field(&cpu, component) - field(&device, component)).abs() < 2e-3,
                "{scoring} {component}"
            );
        }
        for optimizer in ["opt00", "opt01", "opt02", "opt03"] {
            let out = scratch.0.join(format!("{scoring}-{optimizer}"));
            let result = text(
                prepared("minimize", receptor, ligand)
                    .args(flags)
                    .args([
                        "--backend",
                        "cuda",
                        "--optimizer",
                        optimizer,
                        "--local-evals",
                        "8",
                        "--out-dir",
                    ])
                    .arg(&out)
                    .output()
                    .unwrap(),
            );
            assert_eq!(
                field(&result, "initial_reported_score = "),
                field(&device, "reported_score = ")
            );
            let manifest = fs::read_to_string(out.join("manifest.json")).unwrap();
            assert_eq!(number(&manifest, "initial_energy_only_evaluations"), 1.0);
            assert!((1.0..=8.0).contains(&number(&manifest, "local_joint_evaluations")));
            assert!(out.join("poses.pdbqt").is_file() && out.join("poses.sdf").is_file());
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ad4_and_ferrum_fixed_pose_cli_report_the_cpu_component_convention() {
    let profiles: &[(&str, &[&str])] = &[
        (
            "ad4",
            &[
                "vdw",
                "hbond",
                "elec",
                "desolv",
                "intermolecular_ad4_kcal_mol",
                "ad4_inter_plus_tors_kcal_mol",
            ],
        ),
        (
            "ferrum-s0",
            &[
                "inter_lj_repulsive",
                "inter_lj_attractive",
                "inter_steric_barrier",
                "intra_lj_repulsive",
                "intra_lj_attractive",
                "ferrum_physical_score",
            ],
        ),
    ];
    for &(profile, fields) in profiles {
        let evaluate = |backend| {
            text(
                prepared("score-complex", RECEPTOR, LIGAND)
                    .args([
                        "--backend",
                        backend,
                        "--mode",
                        "direct",
                        "--scoring",
                        profile,
                    ])
                    .output()
                    .unwrap(),
            )
        };
        let cpu = evaluate("cpu");
        let gpu = evaluate("cuda");
        assert!(gpu.lines().any(|line| line == "backend = cuda"));
        assert!(gpu.contains(&format!("ptx_sha256 = {}", fd_cuda::grid_ptx_sha256())));
        assert_eq!(field(&gpu, "joint_evaluations = "), 1.0);
        assert_eq!(field(&gpu, "local_optimizer_evaluations = "), 0.0);
        for &component in fields {
            let key = format!("{component} = ");
            let reference = field(&cpu, &key);
            let actual = field(&gpu, &key);
            assert!(
                (actual - reference).abs() <= 0.002 + reference.abs() * 5e-5,
                "{profile} {component}: {actual} versus {reference}"
            );
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_research_grid_selects_cuda_and_preserves_evaluation_cap() {
    let mut req = research_request();
    req.backend = Backend::Cuda { ordinal: 0 };
    let result = dock_grid(&req, None).unwrap();
    assert_eq!(result.provenance.backend, "cuda:0");
    assert_eq!(
        result.provenance.kernel_digest,
        Some(fd_cuda::grid_ptx_sha256())
    );
    assert!(!result.poses.is_empty());
    assert!((1..=192).contains(&result.accounting.total_joint_evaluations));
}
