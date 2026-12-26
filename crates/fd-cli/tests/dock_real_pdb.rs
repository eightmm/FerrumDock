use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fd_chem::{
    build_molecular_system_with_profile, load_prepared_molecule, parse_atom_record,
    parse_ligand_pdbqt, prepare_molecule, sha256_hex, Element,
};
use fd_core::Pose;
use fd_scoring::{
    profile_for, report_score, ReportingMode, ScoringProfileId, SearchBox, TorsionAccounting,
    VinaPairScorer,
};

#[allow(dead_code)]
#[path = "../src/json_min.rs"]
mod json_min;
use json_min::{into_object, take, take_number, Parser, Value};

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

mod support;
use support::{assert_success, run as bin};

fn complex_file(id: &str, name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(id)
        .join(name)
}

/// `command --receptor R --ligand L` on fixture `id`, then `options`.
fn complex_argv(id: &str, command: &str, options: &[&str]) -> Vec<String> {
    let receptor = complex_file(id, "receptor.fdmol")
        .to_str()
        .unwrap()
        .to_owned();
    let ligand = complex_file(id, "ligand.fdmol")
        .to_str()
        .unwrap()
        .to_owned();
    let prefix = [command, "--receptor", &receptor, "--ligand", &ligand];
    [&prefix[..], options]
        .concat()
        .into_iter()
        .map(str::to_owned)
        .collect()
}

/// `dock` on fixture `id` with its `--box-json` and `--out-dir`, then `options`.
fn box_argv(id: &str, out_dir: &Path, options: &[&str]) -> Vec<String> {
    let box_json = complex_file(id, "box.json").to_str().unwrap().to_owned();
    let out_dir = out_dir.to_str().unwrap().to_owned();
    let prefix = ["--box-json", &box_json, "--out-dir", &out_dir];
    complex_argv(id, "dock", &[&prefix[..], options].concat())
}

fn run_argv(args: &[String]) -> Output {
    bin(&args.iter().map(String::as_str).collect::<Vec<_>>())
}

fn run_complex(id: &str, command: &str, options: &[&str]) -> Output {
    run_argv(&complex_argv(id, command, options))
}

fn dock_box(id: &str, out_dir: &Path, options: &[&str]) -> Output {
    run_argv(&box_argv(id, out_dir, options))
}

/// Docks 3PTB in an explicit `--center`/`--size` box into `out_dir`, then `options`.
fn dock_3ptb_at(center: &str, size: &str, out_dir: &Path, options: &[&str]) -> Output {
    let out_dir = out_dir.to_str().unwrap();
    let prefix = ["--center", center, "--size", size, "--out-dir", out_dir];
    run_complex("3ptb", "dock", &[&prefix[..], options].concat())
}

/// The search-effort flag group, in the order every caller passes it.
fn effort<'a>(
    seed: &'a str,
    exhaustiveness: &'a str,
    mc_steps: &'a str,
    local_evals: &'a str,
) -> [&'a str; 8] {
    [
        "--seed",
        seed,
        "--exhaustiveness",
        exhaustiveness,
        "--mc-steps",
        mc_steps,
        "--local-evals",
        local_evals,
    ]
}

/// The mode-count, optimizer, backend and grid-spacing flag group.
fn mode_flags<'a>(
    num_modes: &'a str,
    optimizer: &'a str,
    backend: &'a str,
    spacing: &'a str,
) -> [&'a str; 8] {
    [
        "--num-modes",
        num_modes,
        "--optimizer",
        optimizer,
        "--backend",
        backend,
        "--spacing",
        spacing,
    ]
}

const SDF_COUNTS_3PTB: &str = " 12 12  0  0  0  0  0  0  0  0999 V2000\n";
const SDF_COUNTS_10GS: &str = " 39 40  0  0  0  0  0  0  0  0999 V2000\n";

/// `(id, atoms, branches, SDF counts line, grid spacing)` of the live GPU pairs.
const GPU_COMPLEXES: [(&str, usize, usize, &str, &str); 2] = [
    ("3ptb", 12, 1, SDF_COUNTS_3PTB, "0.5"),
    ("10gs", 39, 16, SDF_COUNTS_10GS, "0.75"),
];

/// An exclusively owned directory and its uncreated `out` destination, which
/// lives only as long as the owner.
fn temp_dir(label: &str) -> (Scratch, PathBuf) {
    let owner = Scratch::new(&format!("ferrumdock-dock-{label}"));
    let out = owner.0.join("out");
    (owner, out)
}

/// Extract heavy-atom `[x, y, z]` coordinates from `crystal_ligand_heavy.json`.
fn load_crystal_heavy_coords(id: &str) -> Vec<[f64; 3]> {
    let text = fs::read_to_string(complex_file(id, "crystal_ligand_heavy.json")).unwrap();
    let mut coords = Vec::new();
    let mut rest = text.as_str();
    while let Some(pos) = rest.find("\"coords\"") {
        let after = &rest[pos + 8..];
        let lb = after.find('[').unwrap();
        let rb = after[lb + 1..].find(']').unwrap();
        let slice = &after[lb + 1..lb + 1 + rb];
        let vals: Vec<f64> = slice
            .split(',')
            .map(|s| s.trim().parse::<f64>().unwrap())
            .collect();
        assert_eq!(vals.len(), 3);
        coords.push([vals[0], vals[1], vals[2]]);
        rest = &after[lb + 1 + rb + 1..];
    }
    coords
}

fn rmsd_heavy(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2))
        .sum();
    (sum / a.len() as f64).sqrt()
}

fn assert_manifest_artifacts_match_disk(dir: &Path, manifest_text: &str) {
    for name in ["poses.pdbqt", "poses.sdf", "scores.tsv"] {
        let bytes = fs::read(dir.join(name)).unwrap();
        let digest = sha256_hex(&bytes);
        assert!(
            manifest_text.contains(&format!("\"sha256\": \"{digest}\"")),
            "manifest missing artifact sha256 for {name}"
        );
    }
}

fn verify_complex_outputs(
    dir: &Path,
    complex_id: &str,
    expected_backend: &str,
    expected_optimizer: &str,
    expected_atoms: usize,
    expected_branches: usize,
    expected_sdf_counts: &str,
) -> (f64, f64) {
    let manifest_text = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(manifest_text.contains("\"schema_version\": \"fd-dock-run-v1\""));
    assert!(manifest_text.contains("\"status\": \"completed\""));
    assert!(manifest_text.contains("\"exit_code\": 0"));
    assert!(manifest_text.contains(&format!("\"backend\": \"{expected_backend}\"")));
    assert!(manifest_text.contains(&format!("\"optimizer\": \"{expected_optimizer}\"")));
    assert_manifest_artifacts_match_disk(dir, &manifest_text);

    let pdbqt_text = fs::read_to_string(dir.join("poses.pdbqt")).unwrap();
    let first_model_end = pdbqt_text.find("ENDMDL\n").unwrap();
    let first_model_body: String = pdbqt_text[..first_model_end]
        .lines()
        .filter(|l| !l.starts_with("MODEL "))
        .flat_map(|l| [l, "\n"])
        .collect();
    let parsed_pose = parse_ligand_pdbqt(&first_model_body).unwrap();
    let ligand_path = complex_file(complex_id, "ligand.fdmol");
    let prepared_lig = load_prepared_molecule(&ligand_path).unwrap();
    assert_eq!(parsed_pose.atoms.len(), expected_atoms);
    assert_eq!(parsed_pose.branches.len(), expected_branches);
    assert_eq!(parsed_pose.branches, prepared_lig.branches);
    for (orig, out_atom) in prepared_lig.atoms.iter().zip(&parsed_pose.atoms) {
        assert_eq!(orig.raw.serial, out_atom.serial);
        assert_eq!(orig.raw.atom_name, out_atom.atom_name);
        assert_eq!(orig.raw.ad_type, out_atom.ad_type);
        assert_eq!(orig.raw.partial_charge, out_atom.partial_charge);
    }

    let sdf_text = fs::read_to_string(dir.join("poses.sdf")).unwrap();
    assert!(sdf_text.contains(expected_sdf_counts));
    assert!(sdf_text.contains(">  <FERRUMDOCK_ATOM_SERIAL_MAP>\n"));
    assert!(sdf_text.contains(">  <FERRUMDOCK_REPORTED_SCORE>\n"));

    let tsv_text = fs::read_to_string(dir.join("scores.tsv")).unwrap();
    let mut tsv_lines = tsv_text.lines();
    let header = tsv_lines.next().unwrap();
    assert!(header.starts_with("rank\tcandidate_id\t"));
    let row: Vec<&str> = tsv_lines.next().unwrap().split('\t').collect();
    assert_eq!(row[0], "1");
    let reported: f64 = row[4].parse().unwrap();
    let inter: f64 = row[5].parse().unwrap();
    let intra: f64 = row[6].parse().unwrap();
    let intra_ref: f64 = row[7].parse().unwrap();
    let box_pen: f64 = row[8].parse().unwrap();
    assert!(reported.is_finite(), "reported={reported}");
    assert!(box_pen <= 1e-3, "box_pen={box_pen}");
    let expected_reported =
        (inter + intra - intra_ref) / (1.0 + 0.05846 * prepared_lig.vina_effective_torsions);
    assert!(
        (reported - expected_reported).abs() < 1e-4,
        "reported={reported} vs expected={expected_reported}"
    );

    let crystal_heavy = load_crystal_heavy_coords(complex_id);
    let docked_heavy: Vec<[f64; 3]> = parsed_pose
        .atoms
        .iter()
        .zip(&prepared_lig.atoms)
        .filter(|(_, prep)| prep.element != fd_chem::Element::H)
        .map(|(atom, _)| {
            let p = atom.position_angstrom;
            [p.x, p.y, p.z]
        })
        .collect();
    let crystal_rmsd = rmsd_heavy(&crystal_heavy, &docked_heavy);
    assert!(crystal_rmsd.is_finite());
    (reported, crystal_rmsd)
}

fn verify_3ptb_outputs(dir: &Path, backend: &str, optimizer: &str) -> (f64, f64) {
    verify_complex_outputs(dir, "3ptb", backend, optimizer, 12, 1, SDF_COUNTS_3PTB)
}

#[test]
fn dock_3ptb_end_to_end_is_deterministic_and_preserves_identity() {
    let (_dir_a_owner, dir_a) = temp_dir("3ptb-a");
    let (_dir_b_owner, dir_b) = temp_dir("3ptb-b");

    let run_3ptb = |out_dir: &Path| {
        let flags = [
            effort("42", "4", "6", "96"),
            mode_flags("5", "opt00", "cpu", "0.5"),
        ];
        dock_box("3ptb", out_dir, &flags.concat())
    };

    let out_a = run_3ptb(&dir_a);
    assert!(
        out_a.status.success(),
        "3ptb dock failed: {}",
        String::from_utf8_lossy(&out_a.stderr)
    );
    let out_b = run_3ptb(&dir_b);
    assert!(
        out_b.status.success(),
        "3ptb dock repeat failed: {}",
        String::from_utf8_lossy(&out_b.stderr)
    );

    assert_eq!(
        fs::read_to_string(dir_a.join("poses.pdbqt")).unwrap(),
        fs::read_to_string(dir_b.join("poses.pdbqt")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(dir_a.join("poses.sdf")).unwrap(),
        fs::read_to_string(dir_b.join("poses.sdf")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(dir_a.join("scores.tsv")).unwrap(),
        fs::read_to_string(dir_b.join("scores.tsv")).unwrap()
    );

    let (reported, rmsd) = verify_3ptb_outputs(&dir_a, "cpu", "opt00");
    assert!(reported < 0.0, "reported={reported}");
    assert!(rmsd < 15.0, "rmsd={rmsd}");

    let manifest_a = fs::read_to_string(dir_a.join("manifest.json")).unwrap();
    assert!(manifest_a.contains("\"seed\": 42"));
    assert!(manifest_a.contains("\"cuda_execution\": null"));
    assert!(manifest_a.contains(
        "\"pdbqt_sha256\": \"b9d4a18532748c5bf061fb6d01a33a10ece8416636f31a9df0b669d246f1b297\""
    ));

    // Overwrite protection check.
    let no_overwrite = run_3ptb(&dir_a);
    assert_eq!(no_overwrite.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&no_overwrite.stderr).contains("--overwrite"));
}

#[test]
fn dock_10gs_quick_budget_lbfgs_writes_all_artifacts() {
    let (_dir_owner, dir) = temp_dir("10gs-quick");

    let flags = [
        effort("7", "2", "2", "32"),
        mode_flags("3", "opt01", "cpu", "0.75"),
    ];
    let out = dock_box("10gs", &dir, &flags.concat());
    assert!(
        out.status.success(),
        "10gs dock failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let (_reported, rmsd) =
        verify_complex_outputs(&dir, "10gs", "cpu", "opt01", 39, 16, SDF_COUNTS_10GS);
    assert!(rmsd < 25.0, "10gs rmsd={rmsd}");
}

#[test]
fn dock_cpu_optimizer_variants_opt00_to_opt03_comparison_3ptb() {
    for opt in ["opt00", "opt01", "opt02", "opt03"] {
        let (_dir_owner, dir) = temp_dir(&format!("3ptb-{opt}"));
        let flags = [
            effort("42", "2", "4", "64"),
            mode_flags("3", opt, "cpu", "0.75"),
        ];
        let out = dock_box("3ptb", &dir, &flags.concat());
        assert!(
            out.status.success(),
            "3ptb {opt} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (reported, rmsd) = verify_3ptb_outputs(&dir, "cpu", opt);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let evals = stdout
            .lines()
            .find_map(|l| l.strip_prefix("total_evaluations = "))
            .unwrap_or("?");
        let total_ms = stdout
            .lines()
            .find_map(|l| l.strip_prefix("total_ms = "))
            .unwrap_or("?");
        eprintln!(
            "3PTB CPU {opt}: best_reported={reported:.4} kcal/mol, crystal_rmsd={rmsd:.3} A, evals={evals}, total_ms={total_ms}"
        );
    }
}

#[test]
fn dock_3ptb_vinardo_cpu_reports_its_profile_and_differs_from_vina() {
    let run_profile = |profile: &str| {
        let (owner, dir) = temp_dir(&format!("3ptb-{profile}-profile"));
        let tail = [
            "--num-modes",
            "3",
            "--optimizer",
            "opt01",
            "--scoring",
            profile,
            "--spacing",
            "0.75",
        ];
        let flags = [effort("42", "2", "4", "64"), tail];
        let out = dock_box("3ptb", &dir, &flags.concat());
        assert!(
            out.status.success(),
            "{profile}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        (
            owner,
            dir,
            String::from_utf8_lossy(&out.stdout).into_owned(),
        )
    };
    let (_vina_owner, vina_dir, vina_out) = run_profile("vina");
    let (_vinardo_owner, vinardo_dir, vinardo_out) = run_profile("vinardo");
    assert!(vina_out.lines().any(|l| l == "scoring = vina"));
    assert!(vinardo_out.lines().any(|l| l == "scoring = vinardo"));
    let manifest = fs::read_to_string(vinardo_dir.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"scoring_profile\": \"vinardo\""));
    assert!(manifest.contains("\"grid_cache\": \"not-applicable\""));
    assert!(fs::read_to_string(vina_dir.join("manifest.json"))
        .unwrap()
        .contains("\"scoring_profile\": \"vina\""));
    let (reported, rmsd) = verify_3ptb_outputs(&vinardo_dir, "cpu", "opt01");
    assert!(reported < 0.0, "vinardo reported={reported}");
    assert!(rmsd.is_finite());
    assert_ne!(
        fs::read_to_string(vina_dir.join("scores.tsv")).unwrap(),
        fs::read_to_string(vinardo_dir.join("scores.tsv")).unwrap(),
        "profiles must produce different energies"
    );
}

#[test]
fn dock_cuda_error_boundaries_and_tiny_box_no_valid_pose() {
    let (_dir_cuda_opt_owner, dir_cuda_opt) = temp_dir("cuda-bad-opt");

    // An unknown scoring profile is a usage error that writes nothing, on any backend.
    for backend in ["cpu", "cuda"] {
        let bad_scoring = dock_3ptb_at(
            "-1.8555,14.366,16.748",
            "20,20,20",
            &dir_cuda_opt,
            &["--backend", backend, "--scoring", "gnina"],
        );
        assert_eq!(bad_scoring.status.code(), Some(2), "{backend}");
        assert!(String::from_utf8_lossy(&bad_scoring.stderr).contains("vina, vinardo"));
        assert!(!dir_cuda_opt.exists());
    }

    // Invalid CUDA device ordinal must fail explicitly (exit 1) and never fall back to CPU.
    let (_dir_cuda_ord_owner, dir_cuda_ord) = temp_dir("cuda-bad-ordinal");
    let bad_ord = dock_3ptb_at(
        "-1.8555,14.366,16.748",
        "20,20,20",
        &dir_cuda_ord,
        &["--backend", "cuda", "--device-ordinal", "9999"],
    );
    assert_eq!(bad_ord.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad_ord.stderr).contains("CPU fallback is disabled"));
    assert!(!dir_cuda_ord.exists());

    // Box too small for any heavy-atom placement triggers explicit no_valid_pose (exit 1).
    let (_dir_empty_owner, dir_empty) = temp_dir("no-valid-pose");
    let empty_flags = [
        &effort("1", "1", "1", "8")[..],
        &["--optimizer", "opt02", "--spacing", "0.5"],
    ];
    let empty_out = dock_3ptb_at(
        "-1.8555,14.366,16.748",
        "0.5,0.5,0.5",
        &dir_empty,
        &empty_flags.concat(),
    );
    assert_eq!(empty_out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&empty_out.stderr).contains("no_valid_pose"));
    let manifest_text = fs::read_to_string(dir_empty.join("manifest.json")).unwrap();
    assert!(manifest_text.contains("\"status\": \"no_valid_pose\""));
    assert!(!dir_empty.join("poses.pdbqt").exists());
    assert!(!dir_empty.join("poses.sdf").exists());
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_dock_3ptb_rust_kernels_reports_rust_bundled_provenance() {
    let (_dir_owner, dir) = temp_dir("gpu-3ptb-rust");
    let flags = [&effort("42", "4", "4", "64")[..], &["--backend", "cuda"]];
    let output = dock_box("3ptb", &dir, &flags.concat());
    assert_success(&output);
    verify_3ptb_outputs(&dir, "cuda", "opt00");
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"ptx_source\": \"rust-bundled\""));
    assert!(manifest.contains("\"cuda_kernels\": \"rust\""));
    assert!(manifest.contains("\"search_execution\": \"host-mc\""));
    assert!(manifest.contains("\"rng_policy\": \"pcg64-host-v1\""));
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_final_snapshot_bank_3ptb_reports_published_ranks() {
    let (_run_dir_owner, run_dir) = temp_dir("gpu-final-snapshot-bank");
    let flags = [
        &["--backend", "cuda", "--resident-mc"][..],
        &effort("42", "128", "30", "128"),
        &["--audit-resident-mc-admit-final-current"],
    ];
    let result = dock_box("3ptb", &run_dir, &flags.concat());
    let stderr = String::from_utf8(result.stderr).unwrap();
    assert!(result.status.success(), "{stderr}");
    assert!(!stderr.contains("FD_RESIDENT_MC_AUDIT\t"));
    let mut receipts = stderr
        .lines()
        .filter_map(|s| s.strip_prefix("FD_RESIDENT_MC_FINAL_BANK\t"));
    let mut fields = into_object(
        Parser::new(receipts.next().unwrap())
            .parse_document()
            .unwrap(),
        "final bank",
    )
    .unwrap();
    assert!(receipts.next().is_none());
    let first = take_number(&mut fields, "first_admitted_id").unwrap() as u64;
    let count = take_number(&mut fields, "added_candidates").unwrap() as u64;
    assert!((1..=128).contains(&count));
    let Value::Array(ids) = take(&mut fields, "ranked_candidate_ids").unwrap() else {
        panic!("expected rank IDs")
    };
    let rows = tsv_rows(&run_dir);
    let published: Vec<_> = rows
        .iter()
        .map(|r| r["candidate_id"].parse::<u64>().unwrap())
        .collect();
    assert_eq!(ids.len(), published.len());
    for (id, expected) in ids.iter().zip(&published) {
        assert!(matches!(id, Value::Number(n) if *n == *expected as f64));
        assert!(*expected < first + count);
    }
    let admitted: Vec<_> = published.iter().map(|&id| id >= first).collect();
    assert!(stderr.contains(&format!("\"ranked_admitted\":{admitted:?}")));
    let manifest = fs::read_to_string(run_dir.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"resident_mc_admit_final_current\": true"));
    assert!(manifest.contains("\"batches_executed\": 3"));
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_dock_3ptb_resident_mc_produces_feasible_poses() {
    // Keep the existing hardware gate selectable with its established filter.
    eprintln!("3ptb resident MC regression: cooperative paired grids and hard promotion");
    check_resident_steric_boundary();
    eprintln!("3ptb resident MC regression: independent search and work trace");
    let (dir_owner, dir) = temp_dir("gpu-3ptb-resident");
    let resident = ["--backend", "cuda", "--resident-mc"];
    let flags = [&effort("42", "4", "4", "64")[..], &resident];
    let output = dock_box("3ptb", &dir, &flags.concat());
    assert_success(&output);
    verify_3ptb_outputs(&dir, "cuda", "opt00");
    let rows = tsv_rows(&dir);
    assert!(!rows.is_empty());
    assert!(rows.iter().all(|row| row["feasible"] == "true"));
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"ptx_source\": \"rust-bundled\""));
    assert!(manifest.contains("\"cuda_kernels\": \"rust\""));
    assert!(manifest.contains("\"search_execution\": \"resident-mc\""));
    assert!(manifest.contains("\"rng_policy\": \"pcg32-device-splitmix-v1\""));
    // Even four initialization attempts plus four proposals on all four
    // chains cannot spend 2049 evaluations at 64 per solve.
    let (_loose_owner, loose_dir) = temp_dir("gpu-3ptb-resident-loose");
    let loose = [&flags.concat()[..], &["--search-evaluation-budget", "2049"]].concat();
    assert_success(&dock_box("3ptb", &loose_dir, &loose));
    let receipt = fs::read_to_string(loose_dir.join("manifest.json")).unwrap();
    assert!(receipt.contains("\"diagnostics\": null"));
    assert_eq!(
        manifest_effort(&receipt, "total_evaluations"),
        manifest_effort(&manifest, "total_evaluations")
    );
    assert_eq!(
        fs::read(loose_dir.join("poses.pdbqt")).unwrap(),
        fs::read(dir.join("poses.pdbqt")).unwrap()
    );
    drop(dir_owner);

    // Even with a single chain (--exhaustiveness 1), bounded sub-chunks harvest diverse modes.
    let (_dir_single_owner, dir_single) = temp_dir("gpu-3ptb-resident-single-chain");
    let flags = [
        &effort("42", "1", "16", "64")[..],
        &["--num-modes", "9"],
        &resident,
    ];
    let single = dock_box("3ptb", &dir_single, &flags.concat());
    assert_success(&single);
    let single_rows = tsv_rows(&dir_single);
    assert!(
        single_rows.len() > 1,
        "expected sub-chunking to retain > 1 mode with 1 chain, got {}",
        single_rows.len()
    );

    // The benchmark control requests physical bounds on a partial cell.
    let (_projected_owner, projected_dir) = temp_dir("gpu-3ptb-projected-control");
    let projected = [
        &effort("42", "16", "256", "128")[..],
        &resident,
        &[
            "--spacing",
            "0.375",
            "--search-evaluation-budget",
            "4096",
            "--benchmark-steric-control",
        ],
    ];
    assert_success(&dock_box("3ptb", &projected_dir, &projected.concat()));
    verify_3ptb_outputs(&projected_dir, "cuda", "opt00");
    let control = fs::read_to_string(projected_dir.join("manifest.json")).unwrap();
    assert!(control.contains(r#""search_execution": "resident-mc""#));
    assert!(control.contains(r#""grid_projection": "search-box-v1""#));
    assert!(control.contains(r#""steric_control": "projected-mc""#));
    assert!(!control.contains(r#""steric_cooperative":"#));
    assert_eq!(manifest_effort(&control, "total_evaluations"), 4096);
    assert!(!manifest.contains("grid_projection"));
    assert!(!manifest.contains("steric_control"));

    // Tight caps exercise even and uneven quotas, down to one call per chain.
    let mut identities = Vec::new();
    for cap in ["4096", "4097", "16"] {
        let (_counted_owner, counted_dir) = temp_dir(&format!("gpu-3ptb-resident-cap-{cap}"));
        let flags = [
            &effort("42", "16", "256", "48")[..],
            &resident,
            &["--spacing", "0.5", "--search-evaluation-budget", cap],
        ];
        let counted = dock_box("3ptb", &counted_dir, &flags.concat());
        assert_success(&counted);
        verify_3ptb_outputs(&counted_dir, "cuda", "opt00");
        let manifest = fs::read_to_string(counted_dir.join("manifest.json")).unwrap();
        assert!(manifest.contains(&format!("\"search_evaluation_budget\": {cap}")));
        assert!(manifest.contains("\"search_execution\": \"resident-mc\""));
        assert_eq!(
            manifest_effort(&manifest, "total_evaluations"),
            cap.parse::<usize>().unwrap()
        );
        // Two single-step chunks plus eight suffix chunks without the cap.
        let chunks = manifest_effort(&manifest, "batches_executed");
        if cap == "4097" {
            let (_observed_owner, observed_dir) = temp_dir("gpu-3ptb-counted-trace");
            let mut traced = flags.concat();
            traced.push("--audit-resident-mc-work");
            let run = dock_box("3ptb", &observed_dir, &traced);
            assert_success(&run);
            let other = fs::read_to_string(observed_dir.join("manifest.json")).unwrap();
            for field in [
                "total_evaluations",
                "total_local_solves",
                "failed_local_solves",
                "mc_proposals_completed",
                "batches_executed",
            ] {
                assert_eq!(
                    manifest_effort(&manifest, field),
                    manifest_effort(&other, field),
                    "{field}"
                );
            }
            for name in ["poses.pdbqt", "poses.sdf", "scores.tsv"] {
                assert_eq!(
                    fs::read(counted_dir.join(name)).unwrap(),
                    fs::read(observed_dir.join(name)).unwrap(),
                    "{name}"
                );
            }
            let log = String::from_utf8(run.stderr).unwrap();
            let rows: Vec<_> = log
                .lines()
                .filter_map(|line| line.strip_prefix("FD_RESIDENT_MC_WORK\t"))
                .collect();
            assert_eq!(rows.len(), 16 * chunks);
            let mut spent = [0.; 16];
            for (i, json) in rows.iter().enumerate() {
                let mut fields =
                    into_object(Parser::new(json).parse_document().unwrap(), "work").unwrap();
                let mut number = |key| take_number(&mut fields, key).unwrap();
                let chain = i % 16;
                assert_eq!(number("round"), (i / 16) as f64);
                assert_eq!(number("chain"), chain as f64);
                assert_eq!(number("steps"), if i < 32 { 1. } else { 32. });
                let evaluations = number("evaluations");
                assert!(evaluations >= spent[chain]);
                assert_eq!(
                    evaluations + number("remaining"),
                    if chain == 0 { 257. } else { 256. }
                );
                spent[chain] = evaluations;
                assert!(
                    matches!(take(&mut fields, "pose_energy_sha256"), Ok(Value::String(v)) if v.len()==64)
                );
            }
            assert_eq!(spent.iter().sum::<f64>(), 4097.);
        }
        if cap == "16" {
            assert_eq!(chunks, 1);
            assert_eq!(manifest_effort(&manifest, "mc_proposals_completed"), 0);
        } else {
            assert!((3..10).contains(&chunks), "counted chunks={chunks}");
        }
        assert!(manifest.contains("\"diagnostics\": \"search evaluation budget exhausted\""));
        let run_id = manifest
            .lines()
            .find_map(|line| line.trim().strip_prefix("\"run_id\": "))
            .unwrap()
            .to_owned();
        identities.push(run_id);
    }
    assert_ne!(identities[0], identities[1]);
    assert_ne!(identities[0], identities[2]);
    assert_ne!(identities[1], identities[2]);
    let (_empty_owner, empty_dir) = temp_dir("gpu-3ptb-resident-tiny-box");
    let tiny = [
        &effort("42", "1", "1", "8")[..],
        &resident,
        &["--spacing", "0.5", "--search-evaluation-budget", "1"],
    ];
    let empty = dock_3ptb_at("0,0,0", "2,2,2", &empty_dir, &tiny.concat());
    assert_eq!(empty.status.code(), Some(1));
    let receipt = fs::read_to_string(empty_dir.join("manifest.json")).unwrap();
    assert!(receipt.contains("\"status\": \"no_valid_pose\""));
    assert_eq!(manifest_effort(&receipt, "total_evaluations"), 1);
    assert_eq!(manifest_effort(&receipt, "num_modes_written"), 0);
    assert!(!empty_dir.join("poses.pdbqt").exists());
    assert!(!empty_dir.join("poses.sdf").exists());
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_dock_3ptb_and_10gs_end_to_end() {
    // 1. 3PTB on live GPU (--backend cuda --optimizer opt00)
    let (dir_3ptb_owner, dir_3ptb) = temp_dir("gpu-3ptb");
    let flags = [
        effort("42", "8", "16", "128"),
        mode_flags("9", "opt00", "cuda", "0.375"),
    ];
    let out_3ptb = dock_box("3ptb", &dir_3ptb, &flags.concat());
    assert!(
        out_3ptb.status.success(),
        "GPU 3ptb dock failed: {}",
        String::from_utf8_lossy(&out_3ptb.stderr)
    );
    let (reported_3ptb, rmsd_3ptb) = verify_3ptb_outputs(&dir_3ptb, "cuda", "opt00");
    let manifest_3ptb = fs::read_to_string(dir_3ptb.join("manifest.json")).unwrap();
    assert!(manifest_3ptb.contains("\"cuda_execution\": {"));
    assert!(reported_3ptb < 0.0, "3ptb GPU reported={reported_3ptb}");
    eprintln!(
        "GPU 3PTB E2E: reported={reported_3ptb:.4} kcal/mol, crystal_rmsd={rmsd_3ptb:.3} A\n{}",
        String::from_utf8_lossy(&out_3ptb.stdout)
    );
    drop(dir_3ptb_owner);

    // 2. 10GS on live GPU (--backend cuda --optimizer opt00)
    let (_dir_10gs_owner, dir_10gs) = temp_dir("gpu-10gs");
    let flags = [
        effort("7", "4", "8", "128"),
        mode_flags("5", "opt00", "cuda", "0.5"),
    ];
    let out_10gs = dock_box("10gs", &dir_10gs, &flags.concat());
    assert!(
        out_10gs.status.success(),
        "GPU 10gs dock failed: {}",
        String::from_utf8_lossy(&out_10gs.stderr)
    );
    let (reported_10gs, rmsd_10gs) =
        verify_complex_outputs(&dir_10gs, "10gs", "cuda", "opt00", 39, 16, SDF_COUNTS_10GS);
    let manifest_10gs = fs::read_to_string(dir_10gs.join("manifest.json")).unwrap();
    assert!(manifest_10gs.contains("\"cuda_execution\": {"));
    eprintln!(
        "GPU 10GS E2E: reported={reported_10gs:.4} kcal/mol, crystal_rmsd={rmsd_10gs:.3} A\n{}",
        String::from_utf8_lossy(&out_10gs.stdout)
    );
}

fn gpu_dock(
    label: &str,
    id: &str,
    optimizer: &str,
    scoring: &str,
    seed: &str,
    spacing: &str,
) -> (Scratch, PathBuf, Output) {
    let (owner, dir) = temp_dir(&format!("gpu-{label}"));
    let tail = [
        "--num-modes",
        "5",
        "--optimizer",
        optimizer,
        "--scoring",
        scoring,
        "--backend",
        "cuda",
        "--spacing",
        spacing,
    ];
    let flags = [&effort(seed, "8", "8", "128")[..], &tail];
    let out = dock_box(id, &dir, &flags.concat());
    assert!(
        out.status.success(),
        "GPU {id} {optimizer} {scoring} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    (owner, dir, out)
}

#[test]
#[ignore = "requires live NVIDIA GPU"]
fn live_gpu_resident_steric_re8_charges_crosses_without_creating_local_solves() {
    let (_owner, dir) = temp_dir("gpu-steric-re8");
    let out = dock_box(
        "3ptb",
        &dir,
        &[
            "--backend",
            "cuda",
            "--policy-preset",
            "steric-cooperative-v1",
            "--search-evaluation-budget",
            "32768",
            "--local-evals",
            "48",
            "--seed",
            "42",
            "--benchmark-steric-re8",
        ],
    );
    assert_success(&out);
    let m = fs::read_to_string(dir.join("manifest.json")).unwrap();
    Parser::new(&m).parse_document().unwrap();
    assert_manifest_artifacts_match_disk(&dir, &m);
    assert!(m.contains(r#""search_execution": "experimental-steric-cooperative-re8-v1""#));
    let n = |key| manifest_effort(&m, key);
    assert_eq!(n("exchange_interval"), 8);
    assert!(n("exchange_launches_included") >= 2 && n("exchanges") > 0);
    assert!(n("exchange_accepts") <= n("exchanges"));
    assert_eq!(n("cross_joint_evaluations"), 2 * n("exchanges"));
    assert_eq!(
        n("exploration_device_evaluations"),
        n("initialization_evaluations") + n("mutation_evaluations") + n("cross_joint_evaluations")
    );
    assert_eq!(n("total_evaluations") + n("unused_evaluations"), 32768);
    assert_eq!(
        n("total_local_solves"),
        n("initialization_attempts")
            + n("mutation_attempts")
            + n("fresh_restarts_attempted")
            + n("checkpoint_promotions_attempted")
            + n("terminal_promotions_attempted")
    );
}

fn check_resident_steric_boundary() {
    let (owner, first) = temp_dir("gpu-cooperative-3ptb");
    let run = |dir: &Path, spacing: &str, trace: bool, serial: bool| {
        let mut args = vec![
            "--backend",
            "cuda",
            "--device-ordinal",
            "0",
            "--policy-preset",
            "steric-cooperative-v1",
            "--search-evaluation-budget",
            "4096",
            "--local-evals",
            "48",
            "--seed",
            "42",
            "--spacing",
            spacing,
        ];
        if serial {
            args.push("--benchmark-steric-control");
        }
        if trace {
            args.extend(["--audit-steric-lineage", "--audit-steric-hard-poses"]);
        }
        let out = dock_box("3ptb", dir, &args);
        assert_success(&out);
        assert_gpu_manifest(dir, "vina");
        let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
        Parser::new(&manifest).parse_document().unwrap();
        assert_manifest_artifacts_match_disk(dir, &manifest);
        assert!(
            manifest.contains("\"rng_policy\": \"pcg32-device-splitmix-v1+pcg64-host-steric-v1\"")
        );
        assert!(manifest.contains("\"search_execution\": \"steric-cooperative-v1\""));
        assert!(manifest.contains("\"ranking_lambda\": 1.0"));
        assert!(manifest.contains("\"ptx_source\": \"rust-bundled\""));
        assert!(manifest.contains("\"resident_epochs\": {"));
        assert!(manifest.contains("\"grid_projection\": \"search-box-v1\""));
        let n = |key| manifest_effort(&manifest, key);
        assert_eq!(n("chains_completed"), 16);
        assert_eq!(n("promotion_reserve"), 614);
        let stderr = String::from_utf8(out.stderr).unwrap();
        let count = if trace { n("hard_archive_entries") } else { 0 };
        for prefix in ["FD_STERIC_LINEAGE\t", "FD_STERIC_HARD_POSE\t"] {
            let mut observed = 0;
            for json in stderr.lines().filter_map(|line| line.strip_prefix(prefix)) {
                Parser::new(json).parse_document().unwrap();
                observed += 1;
            }
            assert_eq!(observed, count, "{prefix}");
        }
        assert!(n("interval_launches") >= 2);
        assert!(n("observation_bytes_included") > 0);
        assert!(n("interval_dtoh_bytes") > n("observation_bytes_included"));
        assert!(n("checkpoint_htod_bytes") > 0);
        assert!(n("device_payload_bytes") > 2 * n("repulsion_grid_bytes"));
        assert_eq!(n("bank_restarts_installed"), 2);
        assert_eq!(n("fresh_restarts_attempted"), 2);
        let promotions = n("checkpoint_promotions_attempted") + n("terminal_promotions_attempted");
        let batches = n("hard_solve_batches") - n("fresh_restarts_attempted");
        if serial {
            assert_eq!(batches, promotions);
            assert!(manifest.contains(r#""steric_control": "serial-promotion""#));
        } else {
            assert!(batches >= 2 && batches < promotions);
            assert!(!manifest.contains("steric_control"));
        }
        assert!(promotions <= batches * 16);
        let prefix = n("checkpoint_promotion_evaluations");
        let suffix = n("terminal_promotion_evaluations");
        assert!(prefix > 0 && prefix <= 307 && suffix > 0 && prefix + suffix <= 614);
        assert_eq!(
            n("exploration_device_evaluations"),
            n("initialization_evaluations") + n("mutation_evaluations")
        );
        assert_eq!(
            n("total_evaluations"),
            n("exploration_device_evaluations") + n("fresh_restart_evaluations") + prefix + suffix
        );
        assert_eq!(n("total_evaluations") + n("unused_evaluations"), 4096);
        assert_eq!(
            n("mc_proposals_completed"),
            n("mutation_attempts") + n("fresh_restarts_attempted")
        );
        let rows = tsv_rows(dir);
        assert!(!rows.is_empty() && rows.iter().all(|row| row["feasible"] == "true"));
        [
            n("total_evaluations"),
            n("interval_launches"),
            n("checkpoint_htod_bytes"),
            n("interval_dtoh_bytes"),
            n("hard_solve_batches"),
        ]
    };
    let expected = run(&first, "0.5", false, false);
    let replay = owner.0.join("repeat");
    assert_eq!(expected, run(&replay, "0.5", true, false));
    run(&owner.0.join("partial-cell"), "0.375", false, false);
    let serial = owner.0.join("serial");
    let scalar = run(&serial, "0.5", true, true);
    assert_eq!(expected[..4], scalar[..4]);
    assert!(scalar[4] > expected[4]);
    eprintln!("serial hard solve batches {}", scalar[4]);
    for name in ["poses.pdbqt", "poses.sdf", "scores.tsv"] {
        assert_eq!(
            fs::read(first.join(name)).unwrap(),
            fs::read(serial.join(name)).unwrap(),
            "{name}"
        );
        assert_eq!(
            fs::read(first.join(name)).unwrap(),
            fs::read(replay.join(name)).unwrap(),
            "{name}"
        );
    }
    eprintln!("cooperative 3ptb evaluations, chunks, checkpoint bytes, readback bytes, hard batches: {expected:?}");
}

fn assert_gpu_manifest(dir: &Path, scoring: &str) {
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"cuda_execution\": {"));
    assert!(manifest.contains(&format!("\"scoring_profile\": \"{scoring}\"")));
    // The grid is built on the device: the build kernel time is recorded.
    let kernel: f64 = manifest
        .lines()
        .find_map(|l| l.trim().strip_prefix("\"grid_kernel_ms\": "))
        .unwrap()
        .trim_end_matches(',')
        .parse()
        .unwrap();
    assert!(kernel > 0.0, "grid_kernel_ms={kernel}");
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_all_optimizers_dock_3ptb_and_10gs_with_device_grid() {
    for (id, atoms, branches, counts, spacing) in GPU_COMPLEXES {
        for optimizer in ["opt00", "opt01", "opt02", "opt03"] {
            let (_dir_owner, dir, out) = gpu_dock(
                &format!("{id}-{optimizer}"),
                id,
                optimizer,
                "vina",
                "11",
                spacing,
            );
            let (reported, rmsd) =
                verify_complex_outputs(&dir, id, "cuda", optimizer, atoms, branches, counts);
            assert_gpu_manifest(&dir, "vina");
            assert!(reported.is_finite());
            eprintln!(
                "GPU {id} {optimizer}: reported={reported:.4} kcal/mol, crystal_rmsd={rmsd:.3} A\n{}",
                String::from_utf8_lossy(&out.stdout)
            );
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_vinardo_end_to_end_on_3ptb_and_10gs() {
    for (id, atoms, branches, counts, spacing) in GPU_COMPLEXES {
        let (_dir_owner, dir, out) = gpu_dock(
            &format!("{id}-vinardo"),
            id,
            "opt02",
            "vinardo",
            "5",
            spacing,
        );
        let (reported, rmsd) =
            verify_complex_outputs(&dir, id, "cuda", "opt02", atoms, branches, counts);
        assert_gpu_manifest(&dir, "vinardo");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.lines().any(|l| l == "scoring = vinardo"));
        assert!(reported < 0.0, "{id} GPU vinardo reported={reported}");
        eprintln!(
            "GPU {id} vinardo: reported={reported:.4} kcal/mol, crystal_rmsd={rmsd:.3} A\n{stdout}"
        );
    }
}

fn tsv_rows(dir: &Path) -> Vec<BTreeMap<String, String>> {
    support::tsv(dir.join("scores.tsv"))
}

fn pdbqt_heavy_models(dir: &Path) -> Vec<Vec<[f64; 3]>> {
    fs::read_to_string(dir.join("poses.pdbqt"))
        .unwrap()
        .split_terminator("ENDMDL\n")
        .map(|model| {
            model
                .lines()
                .filter(|line| line.starts_with("ATOM  ") || line.starts_with("HETATM"))
                .map(|line| parse_atom_record(line).unwrap())
                .filter(|atom| atom.ad_type.element() != Element::H)
                .map(|atom| {
                    let p = atom.position_angstrom;
                    [p.x, p.y, p.z]
                })
                .collect()
        })
        .collect()
}

fn run_3ptb_refine(
    out_dir: &Path,
    backend: &str,
    optimizer: &str,
    scoring: &str,
    refine_direct: Option<&str>,
    budget: (&str, &str, &str, &str),
) -> Output {
    let (exhaustiveness, mc_steps, local_evals, num_modes) = budget;
    let mut args = effort("42", exhaustiveness, mc_steps, local_evals).to_vec();
    args.extend([
        "--num-modes",
        num_modes,
        "--optimizer",
        optimizer,
        "--scoring",
        scoring,
        "--backend",
        backend,
        "--spacing",
        "0.375",
    ]);
    if let Some(mode) = refine_direct {
        args.push("--refine-direct");
        args.push(mode);
    }
    dock_box("3ptb", out_dir, &args)
}

fn verify_refined_3ptb_outputs(
    dir: &Path,
    backend: &str,
    optimizer: &str,
    scoring: &str,
    refine_mode: &str,
) -> (f64, f64, f64, f64) {
    let (reported, rmsd) = verify_3ptb_outputs(dir, backend, optimizer);
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(manifest.contains(&format!("\"scoring_profile\": \"{scoring}\"")));
    assert!(manifest.contains(&format!("\"refine_direct\": \"{refine_mode}\"")));
    assert!(manifest.contains(&format!(
        "\"evaluation_mode\": \"grid+direct-{refine_mode}\""
    )));
    assert!(manifest.contains("\"direct_refine_evaluations\":"));
    assert!(manifest.contains("\"refine_direct_ms\":"));
    assert!(manifest.contains("\"direct_intermolecular\":"));
    assert!(manifest.contains("\"direct_intramolecular\":"));
    assert!(manifest.contains("\"direct_reported_score\":"));
    assert!(manifest.contains("\"grid_intermolecular\":"));
    assert!(manifest.contains("\"grid_intramolecular\":"));
    assert!(manifest.contains("\"grid_reported_score\":"));

    let rows = tsv_rows(dir);
    assert!(!rows.is_empty());
    for (idx, row) in rows.iter().enumerate() {
        assert_eq!(row["rank"], (idx + 1).to_string());
        assert_eq!(row["evaluation_mode"], "direct");
        assert_eq!(row["feasible"], "true");
        let rep: f64 = row["reported_score"].parse().unwrap();
        let d_rep: f64 = row["direct_reported_score"].parse().unwrap();
        let d_inter: f64 = row["direct_intermolecular"].parse().unwrap();
        let d_intra: f64 = row["direct_intramolecular"].parse().unwrap();
        let g_rep: f64 = row["grid_reported_score"].parse().unwrap();
        let g_inter: f64 = row["grid_intermolecular"].parse().unwrap();
        let g_intra: f64 = row["grid_intramolecular"].parse().unwrap();
        assert!([rep, d_rep, d_inter, d_intra, g_rep, g_inter, g_intra]
            .iter()
            .all(|v| v.is_finite()));
        assert!((rep - d_rep).abs() < 1e-12);
        assert!((row["intermolecular"].parse::<f64>().unwrap() - d_inter).abs() < 1e-12);
        assert!((row["intramolecular"].parse::<f64>().unwrap() - d_intra).abs() < 1e-12);
    }

    // Rank 1 direct score matches independent CPU direct evaluation of the
    // serialized rank-1 PDBQT pose within 3-decimal PDBQT coordinate rounding.
    let pdbqt = fs::read_to_string(dir.join("poses.pdbqt")).unwrap();
    let end = pdbqt.find("ENDMDL\n").unwrap();
    let body: String = pdbqt[..end]
        .lines()
        .filter(|l| !l.starts_with("MODEL "))
        .flat_map(|l| [l, "\n"])
        .collect();
    let fdmol_text = fs::read_to_string(complex_file("3ptb", "ligand.fdmol")).unwrap();
    let unhashed: String = fdmol_text
        .lines()
        .filter(|l| !l.starts_with("input_sha256 "))
        .flat_map(|l| [l, "\n"])
        .collect();
    let posed_ligand = prepare_molecule(&unhashed, &body).unwrap();
    let receptor = load_prepared_molecule(&complex_file("3ptb", "receptor.fdmol")).unwrap();
    let box_text = fs::read_to_string(complex_file("3ptb", "box.json")).unwrap();
    let center_start = box_text.find("\"center\"").unwrap();
    let parse_vec3 = |s: &str| -> fd_core::Vec3 {
        let lb = s.find('[').unwrap();
        let rb = s[lb + 1..].find(']').unwrap();
        let nums: Vec<f64> = s[lb + 1..lb + 1 + rb]
            .split(',')
            .map(|p| p.trim().parse().unwrap())
            .collect();
        fd_core::Vec3::new(nums[0], nums[1], nums[2])
    };
    let size_start = box_text.find("\"size\"").unwrap();
    let search_box = SearchBox::new(
        parse_vec3(&box_text[center_start..]),
        parse_vec3(&box_text[size_start..]),
    )
    .unwrap();
    let profile = match scoring {
        "vina" => ScoringProfileId::Vina,
        "vinardo" => ScoringProfileId::Vinardo,
        other => panic!("unexpected scoring {other}"),
    };
    let sys = build_molecular_system_with_profile(
        &receptor,
        &posed_ligand,
        search_box,
        VinaPairScorer::for_profile(profile),
        profile,
    )
    .unwrap();
    let direct_eval = sys
        .evaluate_direct(&Pose::identity(posed_ligand.active_torsion_count))
        .unwrap();
    let exact_direct = report_score(
        &direct_eval.breakdown,
        ReportingMode::Docking {
            best_pose_intra_energy: direct_eval.breakdown.intramolecular,
        },
        TorsionAccounting {
            vina_effective_torsions: posed_ligand.vina_effective_torsions,
            active_torsion_count: posed_ligand.active_torsion_count,
            reported_torsdof: posed_ligand.reported_torsdof,
        },
        profile_for(profile).rotor_weight(),
    )
    .unwrap();

    let best = &rows[0];
    let direct_rep: f64 = best["direct_reported_score"].parse().unwrap();
    let direct_inter: f64 = best["direct_intermolecular"].parse().unwrap();
    let grid_rep: f64 = best["grid_reported_score"].parse().unwrap();
    let grid_inter: f64 = best["grid_intermolecular"].parse().unwrap();
    assert!((reported - direct_rep).abs() < 1e-12);
    assert!(
        (direct_inter - direct_eval.breakdown.intermolecular).abs() < 0.02,
        "direct_inter={direct_inter} vs pdbqt_direct={}",
        direct_eval.breakdown.intermolecular
    );
    assert!(
        (direct_rep - exact_direct.reported_score).abs() < 0.02,
        "direct_rep={direct_rep} vs pdbqt_direct={}",
        exact_direct.reported_score
    );
    assert!(rmsd.is_finite());
    (grid_rep, direct_rep, grid_inter, direct_inter)
}

#[test]
fn dock_3ptb_refine_direct_cpu_vina_and_vinardo() {
    let cpu_budget = ("2", "3", "48", "3");
    for scoring in ["vina", "vinardo"] {
        let (_dir_default_owner, dir_default) = temp_dir(&format!("3ptb-refine-default-{scoring}"));
        let (_dir_none_owner, dir_none) = temp_dir(&format!("3ptb-refine-none-{scoring}"));
        let (_dir_rescore_owner, dir_rescore) = temp_dir(&format!("3ptb-refine-rescore-{scoring}"));
        let (_dir_min_a_owner, dir_min_a) = temp_dir(&format!("3ptb-refine-min-a-{scoring}"));
        let (_dir_min_b_owner, dir_min_b) = temp_dir(&format!("3ptb-refine-min-b-{scoring}"));

        let refine = |dir: &Path, mode: Option<&str>| {
            run_3ptb_refine(dir, "cpu", "opt00", scoring, mode, cpu_budget)
        };
        let out_default = refine(&dir_default, None);
        assert!(out_default.status.success());
        let out_none = refine(&dir_none, Some("none"));
        assert!(out_none.status.success());

        // Default and explicit `--refine-direct none` are bit-identical.
        assert_eq!(
            fs::read_to_string(dir_default.join("poses.pdbqt")).unwrap(),
            fs::read_to_string(dir_none.join("poses.pdbqt")).unwrap()
        );
        assert_eq!(
            fs::read_to_string(dir_default.join("poses.sdf")).unwrap(),
            fs::read_to_string(dir_none.join("poses.sdf")).unwrap()
        );
        assert_eq!(
            fs::read_to_string(dir_default.join("scores.tsv")).unwrap(),
            fs::read_to_string(dir_none.join("scores.tsv")).unwrap()
        );
        assert!(!fs::read_to_string(dir_none.join("scores.tsv"))
            .unwrap()
            .contains("direct_reported_score"));

        let out_rescore = refine(&dir_rescore, Some("rescore"));
        assert!(
            out_rescore.status.success(),
            "rescore {scoring} failed: {}",
            String::from_utf8_lossy(&out_rescore.stderr)
        );
        let (rescore_grid, rescore_direct, rescore_g_inter, rescore_d_inter) =
            verify_refined_3ptb_outputs(&dir_rescore, "cpu", "opt00", scoring, "rescore");
        assert_eq!(tsv_rows(&dir_rescore).len(), tsv_rows(&dir_none).len());
        assert!(
            (rescore_grid - rescore_direct).abs() > 0.01,
            "{scoring}: rescore must expose non-zero grid-vs-direct bias (grid={rescore_grid}, direct={rescore_direct})"
        );
        assert!(
            rescore_g_inter > rescore_d_inter,
            "{scoring}: grid intermolecular ({rescore_g_inter}) should exceed direct ({rescore_d_inter})"
        );

        let out_min_a = refine(&dir_min_a, Some("minimize"));
        assert!(
            out_min_a.status.success(),
            "minimize {scoring} failed: {}",
            String::from_utf8_lossy(&out_min_a.stderr)
        );
        let out_min_b = refine(&dir_min_b, Some("minimize"));
        assert!(out_min_b.status.success());

        // Determinism of minimize outputs and manifest config_sha256 / poses.
        assert_eq!(
            fs::read_to_string(dir_min_a.join("poses.pdbqt")).unwrap(),
            fs::read_to_string(dir_min_b.join("poses.pdbqt")).unwrap()
        );
        assert_eq!(
            fs::read_to_string(dir_min_a.join("poses.sdf")).unwrap(),
            fs::read_to_string(dir_min_b.join("poses.sdf")).unwrap()
        );
        assert_eq!(
            fs::read_to_string(dir_min_a.join("scores.tsv")).unwrap(),
            fs::read_to_string(dir_min_b.join("scores.tsv")).unwrap()
        );
        let man_a = fs::read_to_string(dir_min_a.join("manifest.json")).unwrap();
        let man_b = fs::read_to_string(dir_min_b.join("manifest.json")).unwrap();
        let cfg_sha = |m: &str| {
            m.lines()
                .find(|l| l.contains("\"config_sha256\""))
                .unwrap()
                .to_owned()
        };
        assert_eq!(cfg_sha(&man_a), cfg_sha(&man_b));
        assert_ne!(
            cfg_sha(&man_a),
            cfg_sha(&fs::read_to_string(dir_none.join("manifest.json")).unwrap())
        );

        let (min_grid, min_direct, _, _) =
            verify_refined_3ptb_outputs(&dir_min_a, "cpu", "opt00", scoring, "minimize");
        assert!(
            min_direct <= rescore_direct + 1e-6,
            "{scoring}: minimize ({min_direct}) should not worsen rescore ({rescore_direct})"
        );
        eprintln!(
            "CPU 3PTB {scoring}: none/rescore grid={rescore_grid:.4}, rescore direct={rescore_direct:.4} (bias={:+.4}), minimize grid={min_grid:.4}, minimize direct={min_direct:.4}",
            rescore_grid - rescore_direct
        );
    }
}

#[test]
fn dock_3ptb_prefilters_diverse_top_k_before_direct_refinement() {
    let (_grid_owner, grid) = temp_dir("3ptb-top-k-grid");
    let (_rescore_owner, rescore) = temp_dir("3ptb-top-k-rescore");
    let (_minimize_owner, minimize) = temp_dir("3ptb-top-k-minimize");
    let run = |dir: &Path, selection: Option<(&str, &str)>| {
        let mut args = vec!["--seed", "1", "--exhaustiveness", "4", "--mc-steps", "6"];
        args.extend([
            "--local-evals",
            "64",
            "--num-modes",
            "8",
            "--spacing",
            "0.75",
        ]);
        if let Some((mode, k)) = selection {
            args.extend(["--refine-direct", mode, "--refine-top-k", k]);
        }
        dock_box("3ptb", dir, &args)
    };
    let invalid = run(&rescore, Some(("rescore", "0")));
    assert_eq!(invalid.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("--refine-top-k"));
    assert!(!rescore.exists());
    for (dir, selection) in [
        (&grid, None),
        (&rescore, Some(("rescore", "3"))),
        (&minimize, Some(("minimize", "3"))),
    ] {
        let output = run(dir, selection);
        assert_success(&output);
    }

    let grid_rows = tsv_rows(&grid);
    let grid_models = pdbqt_heavy_models(&grid);
    // Search trajectories can change after a numerically equivalent grid or
    // optimizer implementation change. Independently compute the expected
    // greedy shortlist from this run, not historical fixed seed rank numbers.
    // PDBQT writes coordinates to 0.001 A; refuse an ambiguous boundary rather
    // than silently choosing a different side of the 3 A cutoff.
    assert_eq!(grid_rows.len(), grid_models.len());
    let mut selected: Vec<usize> = Vec::new();
    for (idx, model) in grid_models.iter().enumerate() {
        let mut distinct = true;
        for &kept in &selected {
            let distance = rmsd_heavy(model, &grid_models[kept]);
            assert!(
                (distance - 3.0).abs() > 0.002,
                "ambiguous 3 A shortlist cutoff in rounded coordinates: ranks {idx}/{kept}, RMSD {distance}"
            );
            if distance < 3.0 {
                distinct = false;
                break;
            }
        }
        if distinct {
            selected.push(idx);
            if selected.len() == 3 {
                break;
            }
        }
    }
    assert_eq!(selected.len(), 3, "fixture must supply three diverse poses");
    let rescore_rows = tsv_rows(&rescore);
    let rescore_models = pdbqt_heavy_models(&rescore);
    let min_rows = tsv_rows(&minimize);
    let min_models = pdbqt_heavy_models(&minimize);
    assert_eq!(rescore_rows.len(), 3);
    assert_eq!(min_rows.len(), 3);
    let manifest = fs::read_to_string(rescore.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"refine_top_k\": 3,"));
    assert!(manifest.contains("\"refine_rmsd_cutoff_angstrom\": 3.000000"));
    assert!(manifest.contains("\"direct_refine_evaluations\": 3"));

    let find = |rows: &[BTreeMap<String, String>], key: &str| {
        rows.iter()
            .position(|row| row["candidate_id"] == key)
            .unwrap()
    };
    let manifest = fs::read_to_string(minimize.join("manifest.json")).unwrap();
    let (_, poses) = manifest.split_once("  \"poses\": [\n").unwrap();
    let pose_objects: Vec<_> = poses
        .split_once("\n  ],")
        .unwrap()
        .0
        .split("    {")
        .skip(1)
        .collect();
    let mut moved_and_improved = false;
    for idx in selected {
        let grid_row = &grid_rows[idx];
        let rescore_idx = find(&rescore_rows, &grid_row["candidate_id"]);
        let min_idx = find(&min_rows, &grid_row["candidate_id"]);
        let before = &rescore_rows[rescore_idx];
        let after = &min_rows[min_idx];
        for field in ["chain_id", "proposal_index"] {
            assert_eq!(before[field], grid_row[field]);
            assert_eq!(after[field], grid_row[field]);
        }
        assert_eq!(rescore_models[rescore_idx], grid_models[idx]);
        assert_eq!(before["energy_delta"], "0.000000");
        assert_eq!(before["refinement_rmsd_delta_angstrom"], "0.000000");
        assert_eq!(before["direct_pre_score"], before["direct_post_score"]);
        assert_eq!(after["direct_pre_score"], before["direct_post_score"]);
        assert_eq!(before["search_score"], grid_row["search_objective"]);
        assert_eq!(after["search_score"], grid_row["search_objective"]);
        assert_eq!(after["direct_post_score"], after["search_objective"]);

        let value = |field: &str| after[field].parse::<f64>().unwrap();
        let delta = value("energy_delta");
        let rmsd = value("refinement_rmsd_delta_angstrom");
        assert!(delta <= 0.0);
        assert!((delta - (value("direct_post_score") - value("direct_pre_score"))).abs() < 2e-6);
        assert!((rmsd - rmsd_heavy(&grid_models[idx], &min_models[min_idx])).abs() < 0.002);
        moved_and_improved |= delta < -1e-3 && rmsd > 1e-3;
        for field in [
            "candidate_id",
            "search_score",
            "direct_pre_score",
            "direct_post_score",
            "energy_delta",
            "refinement_rmsd_delta_angstrom",
        ] {
            let expected = format!("\"{field}\": {}", after[field]);
            assert!(pose_objects[min_idx]
                .lines()
                .any(|line| line.trim().trim_end_matches(',') == expected));
        }
    }
    assert!(moved_and_improved);
}

#[test]
fn grid_spacing_converges_to_direct_3ptb_crystal_pose() {
    // Compare the same crystal pose on a compact box to isolate interpolation error.
    let evaluate = |extra: &[&str]| {
        let mut args = vec!["--scoring", "vinardo", "--size", "10,5,5"];
        args.extend_from_slice(extra);
        let output = run_complex("3ptb", "score-complex", &args);
        assert_success(&output);
        String::from_utf8(output.stdout).unwrap()
    };
    let objective = |stdout: &str| {
        assert!(stdout
            .lines()
            .any(|line| line == "box_penalty = 0.000000000000"));
        stdout
            .lines()
            .find_map(|line| line.strip_prefix("search_objective = "))
            .unwrap()
            .parse::<f64>()
            .unwrap()
    };
    let direct = objective(&evaluate(&["--mode", "direct"]));
    let coarse = evaluate(&["--mode", "grid", "--spacing", "0.75"]);
    let default = evaluate(&["--mode", "grid"]);
    let fine = evaluate(&["--mode", "grid", "--spacing", "0.1875"]);
    assert!(default
        .lines()
        .any(|line| line == "grid_spacing_angstrom = 0.375"));
    let [coarse_error, default_error, fine_error] =
        [&coarse, &default, &fine].map(|stdout| (objective(stdout) - direct).abs());
    assert!(
        coarse_error > default_error && default_error > fine_error && fine_error < 0.1,
        "grid objective errors at 0.75, 0.375, 0.1875 Å: {coarse_error}, {default_error}, {fine_error}"
    );
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_dock_3ptb_refine_direct_vina_and_vinardo() {
    let gpu_budget = ("4", "6", "96", "5");
    for scoring in ["vina", "vinardo"] {
        let (_dir_none_owner, dir_none) = temp_dir(&format!("gpu-3ptb-refine-none-{scoring}"));
        let (_dir_rescore_owner, dir_rescore) =
            temp_dir(&format!("gpu-3ptb-refine-rescore-{scoring}"));
        let (_dir_min_owner, dir_min) = temp_dir(&format!("gpu-3ptb-refine-min-{scoring}"));

        let refine = |dir: &Path, mode: Option<&str>| {
            run_3ptb_refine(dir, "cuda", "opt02", scoring, mode, gpu_budget)
        };
        let out_none = refine(&dir_none, Some("none"));
        assert!(
            out_none.status.success(),
            "GPU none {scoring}: {}",
            String::from_utf8_lossy(&out_none.stderr)
        );
        let (none_reported, _) = verify_3ptb_outputs(&dir_none, "cuda", "opt02");
        assert_gpu_manifest(&dir_none, scoring);

        let out_rescore = refine(&dir_rescore, Some("rescore"));
        assert!(
            out_rescore.status.success(),
            "GPU rescore {scoring}: {}",
            String::from_utf8_lossy(&out_rescore.stderr)
        );
        assert_gpu_manifest(&dir_rescore, scoring);
        let (rescore_grid, rescore_direct, rescore_g_inter, rescore_d_inter) =
            verify_refined_3ptb_outputs(&dir_rescore, "cuda", "opt02", scoring, "rescore");
        assert!(
            (rescore_grid - rescore_direct).abs() > 0.01,
            "GPU {scoring}: rescore must eliminate grid-vs-direct bias"
        );
        assert!(rescore_g_inter > rescore_d_inter);

        let out_min = refine(&dir_min, Some("minimize"));
        assert!(
            out_min.status.success(),
            "GPU minimize {scoring}: {}",
            String::from_utf8_lossy(&out_min.stderr)
        );
        assert_gpu_manifest(&dir_min, scoring);
        let (min_grid, min_direct, _, _) =
            verify_refined_3ptb_outputs(&dir_min, "cuda", "opt02", scoring, "minimize");
        assert!(min_direct <= rescore_direct + 1e-6);

        eprintln!(
            "GPU 3PTB {scoring}: none={none_reported:.4}, rescore(grid={rescore_grid:.4}, direct={rescore_direct:.4}, bias={:+.4}), minimize(grid={min_grid:.4}, direct={min_direct:.4})",
            rescore_grid - rescore_direct
        );
    }
}

fn parse_scores_best_and_evals(dir: &Path) -> (String, usize) {
    let scores = fs::read_to_string(dir.join("scores.tsv")).unwrap();
    let mut lines = scores.lines();
    let header: Vec<&str> = lines.next().expect("scores header").split('\t').collect();
    let score_col = header
        .iter()
        .position(|&h| h == "reported_score")
        .expect("reported_score column in scores.tsv");
    let best_line = lines.next().expect("mode 1 line");
    let cols: Vec<&str> = best_line.split('\t').collect();
    let best_score = cols[score_col].to_owned();
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    let evals = manifest
        .lines()
        .find_map(|l| {
            l.trim()
                .strip_prefix("\"total_evaluations\": ")
                .and_then(|rest| rest.trim_end_matches(',').parse::<usize>().ok())
        })
        .expect("total_evaluations in manifest");
    (best_score, evals)
}

#[test]
fn dock_3ptb_multiseed_matches_solo_cpu() {
    let (_dir_ms_owner, dir_ms) = temp_dir("cpu-ms");
    let (_dir_num_owner, dir_num) = temp_dir("cpu-ms-num");
    let (_dir_42_owner, dir_42) = temp_dir("cpu-solo-42");
    let (_dir_43_owner, dir_43) = temp_dir("cpu-solo-43");

    let common = [
        "--backend",
        "cpu",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "3",
        "--local-evals",
        "32",
        "--num-modes",
        "3",
        "--spacing",
        "0.75",
    ];

    for (out, extra) in [
        (&dir_42, vec!["--seed", "42"]),
        (&dir_43, vec!["--seed", "43", "--cpu-threads", "2"]),
        (&dir_ms, vec!["--seeds", "42,43"]),
        (
            &dir_num,
            vec!["--seed", "42", "--num-seeds", "2", "--cpu-threads", "2"],
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
            .args(box_argv("3ptb", out, &[&common[..], &extra].concat()))
            .env("SLURM_CPUS_PER_TASK", "1")
            .env("SLURM_CPUS_ON_NODE", "32")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "cpu multiseed failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let summary_ms = fs::read_to_string(dir_ms.join("multi_seed_summary.tsv")).unwrap();
    let summary_num = fs::read_to_string(dir_num.join("multi_seed_summary.tsv")).unwrap();
    let lines_ms: Vec<&str> = summary_ms.lines().collect();
    let lines_num: Vec<&str> = summary_num.lines().collect();
    assert_eq!(lines_ms.len(), 3);
    assert_eq!(lines_num.len(), 3);
    // Scores and evaluations match across --seeds and --num-seeds and single-seed solo runs.
    let solo_42 = parse_scores_best_and_evals(&dir_42);
    let solo_43 = parse_scores_best_and_evals(&dir_43);
    assert_eq!(
        parse_scores_best_and_evals(&dir_ms.join("seeds/seed_42")),
        solo_42
    );
    assert_eq!(
        parse_scores_best_and_evals(&dir_ms.join("seeds/seed_43")),
        solo_43
    );
    assert_eq!(
        parse_scores_best_and_evals(&dir_num.join("seeds/seed_42")),
        solo_42
    );
    assert_eq!(
        parse_scores_best_and_evals(&dir_num.join("seeds/seed_43")),
        solo_43
    );
    let manifest_ms = fs::read_to_string(dir_ms.join("multi_seed_manifest.json")).unwrap();
    assert!(manifest_ms.contains("\"schema_version\": \"fd-dock-multiseed-v1\""));

    let assert_budget = |path: &Path, threads, source: &str| {
        let artifact = fs::read_to_string(path).unwrap();
        assert!(artifact.contains(&format!("\"cpu_threads\": {threads},")));
        assert!(artifact.contains(&format!("\"cpu_threads_source\": \"{source}\",")));
        artifact
    };
    let id = |artifact: String| {
        artifact
            .lines()
            .find(|line| line.trim_start().starts_with("\"config_sha256\":"))
            .unwrap()
            .to_owned()
    };
    let solo_default = assert_budget(&dir_42.join("manifest.json"), 1, "slurm-cpus-per-task");
    let solo_explicit = assert_budget(&dir_43.join("manifest.json"), 2, "explicit");
    assert_budget(
        &dir_ms.join("multi_seed_manifest.json"),
        1,
        "slurm-cpus-per-task",
    );
    assert_budget(&dir_num.join("multi_seed_manifest.json"), 2, "explicit");
    let multi_default = assert_budget(
        &dir_ms.join("seeds/seed_43/manifest.json"),
        1,
        "slurm-cpus-per-task",
    );
    let multi_explicit = assert_budget(&dir_num.join("seeds/seed_42/manifest.json"), 2, "explicit");
    for artifact in [
        &solo_default,
        &solo_explicit,
        &multi_default,
        &multi_explicit,
    ] {
        assert!(
            artifact.contains("\"mc_steps_per_chain\": 3,"),
            "{artifact}"
        );
        assert!(
            artifact.contains("\"mc_proposals_requested\": 6,"),
            "{artifact}"
        );
    }
    assert_eq!(id(solo_default), id(multi_explicit));
    assert_eq!(id(solo_explicit), id(multi_default));
}

#[test]
#[ignore = "requires live NVIDIA GPU"]
fn live_gpu_dock_multiseed_packed_matches_solo_host_and_resident_mc() {
    for (label, resident) in [("host", false), ("resident", true)] {
        let (_dir_ms_owner, dir_ms) = temp_dir(&format!("gpu-ms-{label}"));
        let mut solo_dirs = Vec::new();
        let dock_packed = |out: &Path, seeds: &[&str]| {
            let mut args = vec![
                "--backend",
                "cuda",
                "--exhaustiveness",
                "4",
                "--mc-steps",
                "6",
                "--local-evals",
                "64",
                "--num-modes",
                "5",
                "--spacing",
                "0.5",
            ];
            if resident {
                args.push("--resident-mc");
            }
            args.extend_from_slice(seeds);
            dock_box("3ptb", out, &args)
        };

        let ms_out = dock_packed(&dir_ms, &["--seed", "100", "--num-seeds", "8"]);
        assert!(
            ms_out.status.success(),
            "GPU multiseed {label} failed: {}",
            String::from_utf8_lossy(&ms_out.stderr)
        );
        let ms_stdout = String::from_utf8_lossy(&ms_out.stdout);
        assert!(ms_stdout.contains("packed_launches = 1"), "{ms_stdout}");
        assert!(ms_stdout.contains("seeds_completed = 8"), "{ms_stdout}");

        for s in 100u64..108 {
            let (dir_s_owner, dir_s) = temp_dir(&format!("gpu-solo-{label}-{s}"));
            let out = dock_packed(&dir_s, &["--seed", &s.to_string()]);
            assert!(out.status.success());
            let solo = parse_scores_best_and_evals(&dir_s);
            let packed =
                parse_scores_best_and_evals(&dir_ms.join("seeds").join(format!("seed_{s}")));
            assert_eq!(packed, solo, "{label} seed {s} packed vs solo mismatch");
            solo_dirs.push(dir_s_owner);
        }
    }
}

#[test]
fn dock_3ptb_multiseed_writes_summary_and_manifest_on_no_valid_pose() {
    let (_dir_owner, dir) = temp_dir("cpu-ms-novalid");
    let flags = [
        "--backend",
        "cpu",
        "--seeds",
        "42,43",
        "--exhaustiveness",
        "1",
        "--mc-steps",
        "1",
        "--local-evals",
        "8",
        "--num-modes",
        "2",
        "--spacing",
        "0.5",
    ];
    let out = dock_3ptb_at("500,500,500", "0.5,0.5,0.5", &dir, &flags);
    assert_eq!(out.status.code(), Some(1));

    let summary = fs::read_to_string(dir.join("multi_seed_summary.tsv")).unwrap();
    let lines: Vec<&str> = summary.lines().collect();
    assert_eq!(lines.len(), 3, "{summary}");
    assert!(lines[1].starts_with("42\tfailed\t-\t0\t"), "{summary}");
    assert!(lines[2].starts_with("43\tfailed\t-\t0\t"), "{summary}");

    let ms_manifest = fs::read_to_string(dir.join("multi_seed_manifest.json")).unwrap();
    assert!(
        ms_manifest.contains("\"status\": \"failed\""),
        "{ms_manifest}"
    );
    assert!(
        ms_manifest.contains("\"seeds_completed\": 0"),
        "{ms_manifest}"
    );
    assert!(ms_manifest.contains("\"seeds_failed\": 2"), "{ms_manifest}");

    for seed in [42, 43] {
        let seed_manifest =
            fs::read_to_string(dir.join(format!("seeds/seed_{seed}/manifest.json"))).unwrap();
        assert!(seed_manifest.contains("\"status\": \"no_valid_pose\""));
    }
}

#[test]
fn dock_3ptb_cpu_multithread_matches_single_thread_bit_for_bit() {
    let (_dir_1_owner, dir_1) = temp_dir("cpu-1t");
    let (_dir_4_owner, dir_4) = temp_dir("cpu-4t");
    for (threads, out_dir) in [("1", &dir_1), ("4", &dir_4)] {
        let flags = [
            &["--backend", "cpu", "--cpu-threads", threads][..],
            &effort("42", "4", "6", "64"),
            &["--num-modes", "5", "--spacing", "0.5"],
        ];
        let out = dock_box("3ptb", out_dir, &flags.concat());
        assert!(
            out.status.success(),
            "{threads}T dock failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let scores_1 = fs::read_to_string(dir_1.join("scores.tsv")).unwrap();
    let scores_4 = fs::read_to_string(dir_4.join("scores.tsv")).unwrap();
    assert_eq!(scores_1, scores_4);
    assert_eq!(
        parse_scores_best_and_evals(&dir_1),
        parse_scores_best_and_evals(&dir_4)
    );
}

#[test]
fn dock_3ptb_auto_budget_resolves_dof_scaled_effort() {
    let (_dir_owner, dir) = temp_dir("cpu-auto-budget");
    let flags = [
        "--backend",
        "cpu",
        "--cpu-threads",
        "4",
        "--seed",
        "42",
        "--exhaustiveness",
        "2",
        "--spacing",
        "0.5",
    ];
    let out = dock_box("3ptb", &dir, &flags);
    assert_success(&out);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("budget_policy = dof-scaled-v1"), "{stdout}");
    assert!(stdout.contains("mc_steps = 45"), "{stdout}");
    assert!(stdout.contains("local_evals = 128"), "{stdout}");

    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(
        manifest.contains("\"mc_steps_per_chain\": 45,"),
        "{manifest}"
    );
    assert!(
        manifest.contains("\"mc_proposals_requested\": 90"),
        "{manifest}"
    );
    assert!(
        manifest.contains("\"local_max_evaluations\": 128"),
        "{manifest}"
    );
}

/// The CUDA mapping scenario; only the seed selection, optimizer and mapping vary.
fn dock_warp(id: &str, dir: &Path, seeds: &[&str], optimizer: &str, mapping: &str) -> Output {
    let tail = [
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "4",
        "--local-evals",
        "64",
        "--num-modes",
        "3",
        "--optimizer",
        optimizer,
        "--spacing",
        "0.5",
        "--backend",
        "cuda",
        "--cuda-mapping",
        mapping,
    ];
    dock_box(id, dir, &[seeds, &tail].concat())
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_dock_rust_warp_mapping_3ptb_and_1hsg() {
    for (id, optimizer, mapping, atoms, branches, counts, expected_mapping) in [
        (
            "3ptb",
            "opt00",
            "warp",
            12usize,
            1usize,
            SDF_COUNTS_3PTB,
            "warp-per-pose",
        ),
        (
            "1hsg",
            "opt01",
            "auto",
            49usize,
            14usize,
            " 49 53  0  0  0  0  0  0  0  0999 V2000\n",
            "warp-per-pose",
        ),
    ] {
        let (_dir_owner, dir) = temp_dir(&format!("gpu-{id}-{optimizer}-{mapping}"));
        let out = dock_warp(id, &dir, &["--seed", "42"], optimizer, mapping);
        assert!(
            out.status.success(),
            "{id} {optimizer} {mapping}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (reported, _rmsd) =
            verify_complex_outputs(&dir, id, "cuda", optimizer, atoms, branches, counts);
        assert!(reported.is_finite());
        let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
        assert!(
            manifest.contains("\"ptx_source\": \"rust-bundled\""),
            "{manifest}"
        );
        assert!(
            manifest.contains("\"cuda_kernels\": \"rust\""),
            "{manifest}"
        );
        assert!(
            manifest.contains(&format!("\"cuda_mapping\": \"{expected_mapping}\"")),
            "{manifest}"
        );
        assert!(
            manifest.contains(&format!("\"kernel_mapping\": \"{expected_mapping}\"")),
            "{manifest}"
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(&format!("cuda_mapping = {expected_mapping}")),
            "{stdout}"
        );
    }

    // Verify that packed multi-seed execution with `--cuda-mapping auto`
    // resolves the exact same mapping as solo execution and preserves bit-identical outcomes
    // and config_sha256.
    let (_dir_solo_owner, dir_solo) = temp_dir("gpu-rust-auto-solo");
    let (_dir_packed_owner, dir_packed) = temp_dir("gpu-rust-auto-packed");
    let solo_out = dock_warp("3ptb", &dir_solo, &["--seed", "42"], "opt00", "auto");
    assert!(
        solo_out.status.success(),
        "solo rust auto failed: {}",
        String::from_utf8_lossy(&solo_out.stderr)
    );
    let packed_out = dock_warp("3ptb", &dir_packed, &["--seeds", "42,43"], "opt00", "auto");
    assert!(
        packed_out.status.success(),
        "packed rust auto failed: {}",
        String::from_utf8_lossy(&packed_out.stderr)
    );
    let packed_seed_dir = dir_packed.join("seeds").join("seed_42");
    assert_eq!(
        parse_scores_best_and_evals(&packed_seed_dir),
        parse_scores_best_and_evals(&dir_solo),
        "packed rust auto seed 42 must match solo bit-for-bit"
    );
    let solo_manifest = fs::read_to_string(dir_solo.join("manifest.json")).unwrap();
    let packed_manifest = fs::read_to_string(packed_seed_dir.join("manifest.json")).unwrap();
    assert!(solo_manifest.contains("\"cuda_mapping\": \"warp-per-pose\""));
    assert!(packed_manifest.contains("\"cuda_mapping\": \"warp-per-pose\""));
    let summary = fs::read_to_string(dir_packed.join("multi_seed_manifest.json")).unwrap();
    assert!(summary.contains("\"cuda_kernels\": \"rust\""));
    assert!(summary.contains("\"ptx_source\": \"rust-bundled\""));
    let extract_line = |text: &str, key: &str| {
        text.lines()
            .find(|l| l.contains(key))
            .unwrap_or_else(|| panic!("missing {key} in {text}"))
            .to_owned()
    };
    assert_eq!(
        extract_line(&packed_manifest, "\"config_sha256\":"),
        extract_line(&solo_manifest, "\"config_sha256\":"),
        "packed vs solo config_sha256 must match"
    );
}

#[test]
fn cpu_dock_3ptb_lga_csa_and_symmetry_rmsd_end_to_end() {
    for (strategy, expected_id) in [("lga", "lga@1"), ("csa", "csa@1")] {
        let (_dir_a_owner, dir_a) = temp_dir(&format!("cpu-3ptb-{strategy}-a"));
        let (_dir_b_owner, dir_b) = temp_dir(&format!("cpu-3ptb-{strategy}-b"));
        for dir in [&dir_a, &dir_b] {
            let tail = [
                "--num-modes",
                "4",
                "--spacing",
                "0.75",
                "--backend",
                "cpu",
                "--cpu-threads",
                "2",
                "--search-strategy",
                strategy,
                "--rmsd-metric",
                "symmetry",
            ];
            let flags = [&effort("42", "2", "4", "64")[..], &tail];
            let out = dock_box("3ptb", dir, &flags.concat());
            assert!(
                out.status.success(),
                "{strategy} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(stdout.contains(&format!("search_strategy = {expected_id}")));
            assert!(stdout.contains("rmsd_metric = symmetry"));
            let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
            assert!(manifest.contains(&format!("\"search_strategy\": \"{expected_id}\"")));
            assert!(manifest.contains("\"rmsd_metric\": \"symmetry\""));
            let (reported, rmsd) = verify_3ptb_outputs(dir, "cpu", "opt00");
            assert!(reported < 0.0, "{strategy} reported={reported}");
            assert!(rmsd.is_finite());
        }
        assert_eq!(
            fs::read_to_string(dir_a.join("scores.tsv")).unwrap(),
            fs::read_to_string(dir_b.join("scores.tsv")).unwrap()
        );
    }

    // Multi-seed with non-MC strategy and symmetry RMSD exercises single-parse clone_for_seed.
    let (_ms_dir_owner, ms_dir) = temp_dir("cpu-3ptb-ms-csa");
    let ms_flags = [
        "--seeds",
        "42,43",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "4",
        "--local-evals",
        "64",
        "--num-modes",
        "3",
        "--spacing",
        "0.75",
        "--backend",
        "cpu",
        "--search-strategy",
        "csa",
        "--rmsd-metric",
        "symmetry",
    ];
    let ms_out = dock_box("3ptb", &ms_dir, &ms_flags);
    assert!(
        ms_out.status.success(),
        "multiseed csa failed: {}",
        String::from_utf8_lossy(&ms_out.stderr)
    );
    let ms_manifest = fs::read_to_string(ms_dir.join("multi_seed_manifest.json")).unwrap();
    assert!(ms_manifest.contains("\"search_strategy\": \"csa@1\""));
    assert!(ms_manifest.contains("\"rmsd_metric\": \"symmetry\""));
    assert!(ms_manifest.contains("\"cuda_kernels\": \"none\""));
    assert!(!ms_manifest.contains("\"ptx_source\""));
    assert!(ms_manifest.contains("\"seeds_completed\": 2"));
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_dock_3ptb_lga_csa_and_symmetry_rmsd() {
    for (strategy, expected_id, mapping) in [
        ("lga", "lga@1", "thread"),
        ("lga", "lga@1", "auto"),
        ("csa", "csa@1", "auto"),
    ] {
        let (_dir_owner, dir) = temp_dir(&format!("gpu-3ptb-{strategy}-{mapping}"));
        let tail = [
            "--num-modes",
            "4",
            "--spacing",
            "0.5",
            "--backend",
            "cuda",
            "--cuda-mapping",
            mapping,
            "--search-strategy",
            strategy,
            "--rmsd-metric",
            "symmetry",
        ];
        let flags = [&effort("42", "4", "4", "64")[..], &tail];
        let out = dock_box("3ptb", &dir, &flags.concat());
        assert!(
            out.status.success(),
            "gpu {strategy}/{mapping} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
        assert!(manifest.contains(&format!("\"search_strategy\": \"{expected_id}\"")));
        assert!(manifest.contains("\"rmsd_metric\": \"symmetry\""));
        assert!(!manifest.contains("\"cuda_execution\": null"));
        assert!(manifest.contains("\"cuda_kernels\": \"rust\""));
        assert!(manifest.contains("\"ptx_source\": \"rust-bundled\""));
        let interface = fd_cuda::bundled_ptx_launch_interface().unwrap();
        assert!(manifest.contains(&format!(
            "\"entry_signature_sha256\": \"{}\"",
            interface.signature_sha256
        )));
        if mapping == "thread" {
            assert!(manifest.contains("\"cuda_mapping\": \"thread-per-pose\""));
        }
        let (reported, _) = verify_3ptb_outputs(&dir, "cuda", "opt00");
        assert!(
            reported < 0.0,
            "gpu {strategy}/{mapping} reported={reported}"
        );
    }
}

#[test]
fn multi_seed_manifest_pools_a_diverse_ensemble_and_keeps_per_seed_runs() {
    let (_dir_owner, dir) = temp_dir("ensemble");
    let out = dir.join("out");
    let output = dock_box(
        "1stp",
        &out,
        &[
            "--seeds",
            "3,4,5",
            "--exhaustiveness",
            "4",
            "--num-modes",
            "4",
            "--mc-steps",
            "50",
            "--backend",
            "cpu",
        ],
    );
    assert_success(&output);
    let text = fs::read_to_string(out.join("multi_seed_manifest.json")).unwrap();
    // Existing fields are untouched.
    for key in ["\"runs\": [", "\"seeds_total\": 3", "\"best_seed\":"] {
        assert!(text.contains(key), "{key}");
    }
    let ensemble = text
        .split("\"ensemble_poses\": [")
        .nth(1)
        .and_then(|rest| rest.split("],").next())
        .expect("ensemble_poses array");
    let entries = ensemble.matches("\"ensemble_rank\"").count();
    assert!((1..=4).contains(&entries), "{entries} ensemble poses");
    assert!(ensemble.contains("\"ensemble_rank\": 1"));
    assert!(ensemble.contains("\"rmsd_from_ensemble_best\": 0.000000"));
    assert!(text.contains("\"ensemble_rmsd_cutoff_angstrom\": 2.000000"));
    for seed in [3, 4, 5] {
        assert!(out
            .join(format!("seeds/seed_{seed}/manifest.json"))
            .is_file());
    }
}

const LEGACY_3PTB_RUN_ID: &str = "fd-c385f86c5e3f7069";

fn run_3ptb_search_budget(
    label: &str,
    exhaustiveness: &str,
    extra: &[&str],
) -> (Scratch, PathBuf, Output, String) {
    let (owner, dir) = temp_dir(label);
    let search = effort("42", exhaustiveness, "6", "96");
    let modes = mode_flags("5", "opt00", "cpu", "0.5");
    let output = dock_box("3ptb", &dir, &[&search[..], &modes, extra].concat());
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap_or_default();
    (owner, dir, output, manifest)
}

fn manifest_effort(manifest: &str, key: &str) -> usize {
    let line = manifest
        .lines()
        .find(|line| line.trim_start().starts_with(&format!("\"{key}\":")))
        .unwrap_or_else(|| panic!("manifest lacks {key}"));
    line.split(':')
        .nth(1)
        .unwrap()
        .trim()
        .trim_end_matches(',')
        .parse()
        .unwrap()
}

#[test]
fn steric_cooperative_v1_counts_both_promotions_and_replays_outputs() {
    let (owner, first) = temp_dir("cooperative-v1");
    let run = |dir: &Path, extra: &[&str]| {
        let out = dock_box(
            "3ptb",
            dir,
            &[
                &[
                    "--policy-preset",
                    "steric-cooperative-v1",
                    "--search-evaluation-budget",
                    "4096",
                    "--local-evals",
                    "48",
                    "--cpu-threads",
                    "1",
                    "--seed",
                    "42",
                    "--spacing",
                    "0.5",
                ][..],
                extra,
            ]
            .concat(),
        );
        assert_success(&out);
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(stdout.contains("search_strategy = steric-cooperative-v1"));
        let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
        Parser::new(&manifest).parse_document().unwrap();
        assert_manifest_artifacts_match_disk(dir, &manifest);
        (manifest, String::from_utf8(out.stderr).unwrap())
    };
    let (manifest, plain_stderr) = run(&first, &[]);
    assert!(!plain_stderr.contains("FD_STERIC_LINEAGE"));
    let repeat_dir = owner.0.join("repeat");
    let (replay, _) = run(&repeat_dir, &[]);
    let trace_dir = owner.0.join("trace");
    let (traced, lineage_stderr) = run(&trace_dir, &["--audit-steric-lineage"]);
    let pose_dir = owner.0.join("pose_trace");
    let (with_poses, pose_stderr) = run(
        &pose_dir,
        &["--audit-steric-lineage", "--audit-steric-hard-poses"],
    );
    const POSE: &str = "FD_STERIC_HARD_POSE\t";
    assert!(!plain_stderr.contains(POSE) && !lineage_stderr.contains(POSE));
    let origins = |s: &str| {
        s.lines()
            .filter(|l| l.starts_with("FD_STERIC_LINEAGE\t"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(origins(&lineage_stderr), origins(&pose_stderr));
    for file in ["poses.pdbqt", "poses.sdf", "scores.tsv"] {
        let expected = fs::read(first.join(file)).unwrap();
        assert_eq!(expected, fs::read(repeat_dir.join(file)).unwrap());
        assert_eq!(expected, fs::read(trace_dir.join(file)).unwrap());
        assert_eq!(expected, fs::read(pose_dir.join(file)).unwrap());
    }
    fn without_timing(text: &str) -> (&str, &str) {
        let (prefix, timed) = text.split_once("\"timing_ms\":").unwrap();
        let (_, suffix) = timed.split_once("\"cuda_execution\":").unwrap();
        (prefix, suffix)
    }
    assert_eq!(without_timing(&manifest), without_timing(&replay));
    assert_eq!(without_timing(&manifest), without_timing(&traced));
    assert_eq!(without_timing(&manifest), without_timing(&with_poses));
    let n = |key| manifest_effort(&manifest, key);
    let mut ids = BTreeMap::new();
    let mut promotions = [0_usize; 2];
    for line in lineage_stderr.lines() {
        let Some(json) = line.strip_prefix("FD_STERIC_LINEAGE\t") else {
            continue;
        };
        let mut f = into_object(Parser::new(json).parse_document().unwrap(), "lineage").unwrap();
        let mut num = |key| u64::from(json_min::take_serial(&mut f, key).unwrap());
        assert_eq!((num("version"), num("seed")), (1, 42));
        let id = num("candidate_id");
        let row = (num("chain"), num("proposal_index"));
        let root = num("root_id");
        let original = num("original_walker");
        assert!(id > 0 && root > 0 && original < 16);
        assert_eq!(num("slot"), row.0);
        assert_eq!(num("current_level"), 0);
        assert_eq!(num("source_level"), original % 4);
        let objective = take_number(&mut f, "search_objective").unwrap();
        let event = json_min::take_string(&mut f, "event").unwrap();
        let parent = take(&mut f, "parent_id").unwrap();
        if matches!(event.as_str(), "initialization" | "fresh_restart") {
            assert!(matches!(parent, Value::Null));
            assert_eq!(root, id);
        } else {
            assert!(matches!(parent, Value::Number(p) if p > 0.0 && p < id as f64));
            match event.as_str() {
                "checkpoint_promotion" => promotions[0] += 1,
                "terminal_promotion" => promotions[1] += 1,
                "prefix_mc" | "suffix_mc" => {}
                _ => panic!("unknown lineage event {event}"),
            }
        }
        assert!(ids.insert(id, (row, objective)).is_none(), "duplicate {id}");
    }
    assert!(!ids.is_empty());
    assert_eq!(
        promotions,
        [
            n("checkpoint_promotions_qualified"),
            n("terminal_promotions_qualified")
        ]
    );
    assert_eq!(ids.len(), n("hard_archive_entries"));
    let mut positions = BTreeMap::new();
    for json in pose_stderr.lines().filter_map(|l| l.strip_prefix(POSE)) {
        let mut f = into_object(Parser::new(json).parse_document().unwrap(), "pose").unwrap();
        let mut number = |key| u64::from(json_min::take_serial(&mut f, key).unwrap());
        assert_eq!((number("version"), number("seed")), (1, 42));
        let id = number("candidate_id");
        let Value::Array(serials) = take(&mut f, "heavy_serials").unwrap() else {
            panic!()
        };
        let Value::Array(points) = take(&mut f, "heavy_coords").unwrap() else {
            panic!()
        };
        assert_eq!(serials.len(), points.len());
        let number = |v| match v {
            Value::Number(x) if x.is_finite() => x,
            _ => panic!("expected finite coordinate or serial"),
        };
        assert_eq!(
            serials.into_iter().map(number).collect::<Vec<_>>(),
            [1., 2., 3., 7., 8., 9., 10., 11., 12.]
        );
        let coords: Vec<[f64; 3]> = points
            .into_iter()
            .map(|v| {
                let Value::Array(row) = v else { panic!() };
                row.into_iter()
                    .map(number)
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap()
            })
            .collect();
        assert!(positions.insert(id, coords).is_none());
    }
    assert!(positions.keys().eq(ids.keys()));
    let tsv = fs::read_to_string(first.join("scores.tsv")).unwrap();
    assert!(tsv.lines().nth(1).is_some());
    let models = pdbqt_heavy_models(&first);
    assert_eq!(models.len(), tsv.lines().skip(1).count());
    for (model, row) in models.iter().zip(tsv.lines().skip(1)) {
        let c: Vec<_> = row.split('\t').collect();
        let coords = &positions[&c[1].parse::<u64>().unwrap()];
        assert_eq!(coords.len(), model.len());
        for (recorded, printed) in coords.iter().flatten().zip(model.iter().flatten()) {
            assert!((recorded - printed).abs() <= 0.0005, "PDBQT rounding");
        }
        let ((chain, proposal), objective) = ids[&c[1].parse::<u64>().unwrap()];
        assert_eq!((c[2].parse(), c[3].parse()), (Ok(chain), Ok(proposal)));
        assert!((c[10].parse::<f64>().unwrap() - objective).abs() <= 5e-7);
    }
    assert!(manifest.contains("\"search_execution\": \"steric-cooperative-v1\""));
    assert!(manifest.contains("\"slot_lambdas_repeating\": [1.0, 0.8, 0.6, 0.4]"));
    assert_eq!(n("chains_completed"), 16);
    assert_eq!(n("promotion_reserve"), 614);
    assert!(n("repulsion_grid_bytes") > 0);
    assert_eq!(n("exchanges"), 0);
    assert!(n("checkpoint_promotions_qualified") > 0);
    assert!(n("terminal_promotions_qualified") > 0);
    assert_eq!(n("bank_restarts_installed"), 2);
    assert_eq!(n("fresh_restarts_attempted"), 2);
    assert_eq!(
        n("fresh_restarts_attempted"),
        n("fresh_restarts_installed")
            + n("fresh_restarts_rejected")
            + n("fresh_restarts_failed_local")
    );
    assert_eq!(
        n("mutation_attempts"),
        n("mutations_accepted") + n("mutations_rejected_mc") + n("mutations_failed_local")
    );
    assert_eq!(
        n("mc_proposals_completed"),
        n("mutation_attempts") + n("fresh_restarts_attempted")
    );
    let checkpoint = n("checkpoint_promotion_evaluations");
    let terminal = n("terminal_promotion_evaluations");
    assert!(checkpoint <= 307 && checkpoint + terminal <= 614);
    assert_eq!(
        n("total_evaluations"),
        n("initialization_evaluations")
            + n("mutation_evaluations")
            + n("fresh_restart_evaluations")
            + checkpoint
            + terminal
    );
    assert_eq!(n("total_evaluations") + n("unused_evaluations"), 4096);
    assert_eq!(
        n("total_local_solves"),
        n("initialization_attempts")
            + n("mc_proposals_completed")
            + n("checkpoint_promotions_attempted")
            + n("terminal_promotions_attempted")
    );
}

#[test]
fn search_evaluation_budget_cpu_mc_is_opt_in_counted_and_identified() {
    let (_legacy_owner, _, legacy, legacy_manifest) =
        run_3ptb_search_budget("seb-legacy", "4", &[]);
    assert!(legacy.status.success());
    assert!(legacy_manifest.contains(&format!("\"run_id\": \"{LEGACY_3PTB_RUN_ID}\"")));
    assert!(!legacy_manifest.contains("search_evaluation_budget"));
    assert!(!String::from_utf8_lossy(&legacy.stdout).contains("search_evaluation_budget"));
    let legacy_total = manifest_effort(&legacy_manifest, "total_evaluations");

    let (_dir_owner, _, output, manifest) =
        run_3ptb_search_budget("seb-low", "4", &["--search-evaluation-budget", "1000"]);
    assert_success(&output);
    assert!(manifest.contains("\"search_evaluation_budget\": 1000"));
    assert!(!manifest.contains(LEGACY_3PTB_RUN_ID));
    assert!(String::from_utf8_lossy(&output.stdout).contains("search_evaluation_budget = 1000"));
    let total = manifest_effort(&manifest, "total_evaluations");
    assert!(
        total <= 1000 && total < legacy_total,
        "{total} vs {legacy_total}"
    );

    // One evaluation per chain: exact work equals the budget and truncation is recorded.
    let (_tiny_owner, tiny_dir, tiny, tiny_manifest) =
        run_3ptb_search_budget("seb-tiny", "4", &["--search-evaluation-budget", "4"]);
    assert_success(&tiny);
    assert_eq!(manifest_effort(&tiny_manifest, "total_evaluations"), 4);
    assert!(tiny_manifest.contains("\"diagnostics\": \"search evaluation budget exhausted\""));
    assert_eq!(manifest_effort(&tiny_manifest, "chains_completed"), 4);
    assert_eq!(
        fs::read_to_string(tiny_dir.join("poses.pdbqt"))
            .unwrap()
            .matches("ENDMDL")
            .count(),
        manifest_effort(&tiny_manifest, "num_modes_written")
    );

    // Direct refinement stays outside the search cap.
    let (_refine_owner, _, refine, refine_manifest) = run_3ptb_search_budget(
        "seb-refine",
        "4",
        &[
            "--search-evaluation-budget",
            "40",
            "--refine-direct",
            "rescore",
        ],
    );
    assert_success(&refine);
    assert!(manifest_effort(&refine_manifest, "total_evaluations") <= 40);
    assert!(manifest_effort(&refine_manifest, "direct_refine_evaluations") > 0);
}

#[test]
fn search_evaluation_budget_no_pose_publishes_work_without_rows() {
    let (_dir_owner, dir) = temp_dir("seb-nopose-box");
    let tail = [
        "--backend",
        "cpu",
        "--spacing",
        "0.5",
        "--search-evaluation-budget",
        "1",
    ];
    let flags = [&effort("42", "1", "6", "96")[..], &tail];
    let output = dock_3ptb_at("0,0,0", "2,2,2", &dir, &flags.concat());
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("no_valid_pose"));
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"status\": \"no_valid_pose\""));
    assert!(manifest.contains("\"search_evaluation_budget\": 1"));
    assert_eq!(manifest_effort(&manifest, "total_evaluations"), 1);
    assert_eq!(manifest_effort(&manifest, "num_modes_written"), 0);
    assert_eq!(
        fs::read_to_string(dir.join("scores.tsv"))
            .unwrap()
            .lines()
            .count(),
        1
    );
    assert!(!dir.join("poses.pdbqt").exists());
}

#[test]
fn search_evaluation_budget_rejects_invalid_and_incompatible_requests() {
    let cases: &[(&[&str], &str)] = &[
        (&["--search-evaluation-budget", "0"], "greater than zero"),
        (&["--search-evaluation-budget", "-3"], "positive integer"),
        (&["--search-evaluation-budget", "1.5"], "positive integer"),
        (
            &["--search-evaluation-budget", "7"],
            "below --exhaustiveness",
        ),
        (
            &[
                "--search-evaluation-budget",
                "9",
                "--search-evaluation-budget",
                "9",
            ],
            "duplicate option",
        ),
        (
            &["--search-evaluation-budget", "99", "--seeds", "1,2"],
            "requires a single seed",
        ),
        (
            &[
                "--search-evaluation-budget",
                "99",
                "--search-strategy",
                "lga",
            ],
            "--search-strategy mc",
        ),
        (
            &["--search-evaluation-budget", "99", "--scoring", "ad4"],
            "single-pair Vina or Vinardo",
        ),
        (
            &["--search-evaluation-budget", "99", "--pocket-set", "x.json"],
            "single-pair Vina or Vinardo",
        ),
        (
            &[
                "--search-evaluation-budget",
                "99",
                "--init-sampler",
                "halton",
            ],
            "--init-sampler",
        ),
    ];
    for (extra, needle) in cases {
        let (_dir_owner, dir) = temp_dir("seb-invalid");
        let mut args = vec!["--exhaustiveness", "8"];
        args.extend_from_slice(extra);
        let output = dock_box("3ptb", &dir, &args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{extra:?}: {stderr}");
        assert!(stderr.contains(needle), "{extra:?}: {stderr}");
        assert!(!dir.exists(), "{extra:?} wrote output");
    }
    // Incompatible CUDA options fail before device discovery.
    let cuda_cases: &[(&str, &[&str], &str)] = &[
        ("99", &[], "requires --backend cpu"),
        ("4294967295", &["--resident-mc"], "below u32::MAX"),
        ("7", &["--resident-mc"], "below --exhaustiveness"),
        ("x", &["--resident-mc"], "positive integer"),
        ("99", &["--resident-mc", "--optimizer", "opt01"], "opt00"),
        ("99", &["--resident-mc", "--scoring", "vinardo"], "Vina"),
        (
            "99",
            &["--resident-mc", "--refine-direct", "rescore"],
            "--refine-direct none",
        ),
        (
            "99",
            &["--resident-mc", "--rmsd-metric", "symmetry"],
            "direct RMSD",
        ),
        ("99", &["--resident-mc", "--seeds", "1,2"], "single seed"),
        (
            "99",
            &["--resident-mc", "--init-sampler", "halton"],
            "--init-sampler",
        ),
        (
            "99",
            &["--resident-mc", "--device-diversity"],
            "--device-diversity",
        ),
        (
            "99",
            &["--resident-mc", "--audit-resident-mc-candidates"],
            "candidate tracing",
        ),
        (
            "99",
            &["--resident-mc", "--audit-resident-mc-admit-final-current"],
            "candidate tracing",
        ),
        (
            "99",
            &["--policy-preset", "resident-wide@1"],
            "explicit --backend cuda --resident-mc",
        ),
        (
            "99",
            &["--resident-mc", "--parquet-dir", "x"],
            "--parquet-dir",
        ),
    ];
    for &(cap, extra, needle) in cuda_cases {
        let (_dir_owner, dir) = temp_dir("seb-cuda");
        let mut args = vec![
            "--backend",
            "cuda",
            "--exhaustiveness",
            "8",
            "--search-evaluation-budget",
            cap,
        ];
        args.extend_from_slice(extra);
        let output = dock_box("3ptb", &dir, &args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{extra:?}: {stderr}");
        assert!(stderr.contains(needle), "{extra:?}: {stderr}");
        assert!(!dir.exists(), "{extra:?} wrote output");
    }
}
