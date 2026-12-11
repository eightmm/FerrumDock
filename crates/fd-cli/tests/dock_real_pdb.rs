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
use json_min::{into_object, take, take_number, take_string, Parser, Value};

fn bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

fn complex_file(id: &str, name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(id)
        .join(name)
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ferrumdock-dock-{label}-{}", std::process::id()));
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    dir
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

#[test]
fn dock_3ptb_end_to_end_is_deterministic_and_preserves_identity() {
    let dir_a = temp_dir("3ptb-a");
    let dir_b = temp_dir("3ptb-b");
    let receptor = complex_file("3ptb", "receptor.fdmol");
    let ligand = complex_file("3ptb", "ligand.fdmol");
    let box_json = complex_file("3ptb", "box.json");

    let run_3ptb = |out_dir: &Path| {
        bin(&[
            "dock",
            "--receptor",
            receptor.to_str().unwrap(),
            "--ligand",
            ligand.to_str().unwrap(),
            "--box-json",
            box_json.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--seed",
            "42",
            "--exhaustiveness",
            "4",
            "--mc-steps",
            "6",
            "--local-evals",
            "96",
            "--num-modes",
            "5",
            "--optimizer",
            "opt00",
            "--backend",
            "cpu",
            "--spacing",
            "0.5",
        ])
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

    let (reported, rmsd) = verify_complex_outputs(
        &dir_a,
        "3ptb",
        "cpu",
        "opt00",
        12,
        1,
        " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
    );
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

    fs::remove_dir_all(&dir_a).unwrap();
    fs::remove_dir_all(&dir_b).unwrap();
}

#[test]
fn dock_10gs_quick_budget_lbfgs_writes_all_artifacts() {
    let dir = temp_dir("10gs-quick");
    let receptor = complex_file("10gs", "receptor.fdmol");
    let ligand = complex_file("10gs", "ligand.fdmol");
    let box_json = complex_file("10gs", "box.json");

    let out = bin(&[
        "dock",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--box-json",
        box_json.to_str().unwrap(),
        "--out-dir",
        dir.to_str().unwrap(),
        "--seed",
        "7",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "2",
        "--local-evals",
        "32",
        "--num-modes",
        "3",
        "--optimizer",
        "opt01",
        "--backend",
        "cpu",
        "--spacing",
        "0.75",
    ]);
    assert!(
        out.status.success(),
        "10gs dock failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let (_reported, rmsd) = verify_complex_outputs(
        &dir,
        "10gs",
        "cpu",
        "opt01",
        39,
        16,
        " 39 40  0  0  0  0  0  0  0  0999 V2000\n",
    );
    assert!(rmsd < 25.0, "10gs rmsd={rmsd}");

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn dock_cpu_optimizer_variants_opt00_to_opt03_comparison_3ptb() {
    let receptor = complex_file("3ptb", "receptor.fdmol");
    let ligand = complex_file("3ptb", "ligand.fdmol");
    let box_json = complex_file("3ptb", "box.json");

    for opt in ["opt00", "opt01", "opt02", "opt03"] {
        let dir = temp_dir(&format!("3ptb-{opt}"));
        let out = bin(&[
            "dock",
            "--receptor",
            receptor.to_str().unwrap(),
            "--ligand",
            ligand.to_str().unwrap(),
            "--box-json",
            box_json.to_str().unwrap(),
            "--out-dir",
            dir.to_str().unwrap(),
            "--seed",
            "42",
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "4",
            "--local-evals",
            "64",
            "--num-modes",
            "3",
            "--optimizer",
            opt,
            "--backend",
            "cpu",
            "--spacing",
            "0.75",
        ]);
        assert!(
            out.status.success(),
            "3ptb {opt} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (reported, rmsd) = verify_complex_outputs(
            &dir,
            "3ptb",
            "cpu",
            opt,
            12,
            1,
            " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
        );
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
        fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn dock_3ptb_vinardo_cpu_reports_its_profile_and_differs_from_vina() {
    let receptor = complex_file("3ptb", "receptor.fdmol");
    let ligand = complex_file("3ptb", "ligand.fdmol");
    let box_json = complex_file("3ptb", "box.json");
    let run_profile = |profile: &str| {
        let dir = temp_dir(&format!("3ptb-{profile}-profile"));
        let out = bin(&[
            "dock",
            "--receptor",
            receptor.to_str().unwrap(),
            "--ligand",
            ligand.to_str().unwrap(),
            "--box-json",
            box_json.to_str().unwrap(),
            "--out-dir",
            dir.to_str().unwrap(),
            "--seed",
            "42",
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "4",
            "--local-evals",
            "64",
            "--num-modes",
            "3",
            "--optimizer",
            "opt01",
            "--scoring",
            profile,
            "--spacing",
            "0.75",
        ]);
        assert!(
            out.status.success(),
            "{profile}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        (dir, String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let (vina_dir, vina_out) = run_profile("vina");
    let (vinardo_dir, vinardo_out) = run_profile("vinardo");
    assert!(vina_out.lines().any(|l| l == "scoring = vina"));
    assert!(vinardo_out.lines().any(|l| l == "scoring = vinardo"));
    let manifest = fs::read_to_string(vinardo_dir.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"scoring_profile\": \"vinardo\""));
    assert!(manifest.contains("\"grid_cache\": \"not-applicable\""));
    assert!(fs::read_to_string(vina_dir.join("manifest.json"))
        .unwrap()
        .contains("\"scoring_profile\": \"vina\""));
    let (reported, rmsd) = verify_complex_outputs(
        &vinardo_dir,
        "3ptb",
        "cpu",
        "opt01",
        12,
        1,
        " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
    );
    assert!(reported < 0.0, "vinardo reported={reported}");
    assert!(rmsd.is_finite());
    assert_ne!(
        fs::read_to_string(vina_dir.join("scores.tsv")).unwrap(),
        fs::read_to_string(vinardo_dir.join("scores.tsv")).unwrap(),
        "profiles must produce different energies"
    );
    fs::remove_dir_all(&vina_dir).unwrap();
    fs::remove_dir_all(&vinardo_dir).unwrap();
}

#[test]
fn dock_cuda_error_boundaries_and_tiny_box_no_valid_pose() {
    let dir_cuda_opt = temp_dir("cuda-bad-opt");
    let receptor = complex_file("3ptb", "receptor.fdmol");
    let ligand = complex_file("3ptb", "ligand.fdmol");

    // An unknown scoring profile is a usage error that writes nothing, on any backend.
    for backend in ["cpu", "cuda"] {
        let bad_scoring = bin(&[
            "dock",
            "--receptor",
            receptor.to_str().unwrap(),
            "--ligand",
            ligand.to_str().unwrap(),
            "--center",
            "-1.8555,14.366,16.748",
            "--size",
            "20,20,20",
            "--out-dir",
            dir_cuda_opt.to_str().unwrap(),
            "--backend",
            backend,
            "--scoring",
            "gnina",
        ]);
        assert_eq!(bad_scoring.status.code(), Some(2), "{backend}");
        assert!(String::from_utf8_lossy(&bad_scoring.stderr).contains("vina, vinardo"));
        assert!(!dir_cuda_opt.exists());
    }

    // Invalid CUDA device ordinal must fail explicitly (exit 1) and never fall back to CPU.
    let dir_cuda_ord = temp_dir("cuda-bad-ordinal");
    let bad_ord = bin(&[
        "dock",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--center",
        "-1.8555,14.366,16.748",
        "--size",
        "20,20,20",
        "--out-dir",
        dir_cuda_ord.to_str().unwrap(),
        "--backend",
        "cuda",
        "--device-ordinal",
        "9999",
    ]);
    assert_eq!(bad_ord.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad_ord.stderr).contains("CPU fallback is disabled"));
    assert!(!dir_cuda_ord.exists());

    // Box too small for any heavy-atom placement triggers explicit no_valid_pose (exit 1).
    let dir_empty = temp_dir("no-valid-pose");
    let empty_out = bin(&[
        "dock",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--center",
        "-1.8555,14.366,16.748",
        "--size",
        "0.5,0.5,0.5",
        "--out-dir",
        dir_empty.to_str().unwrap(),
        "--seed",
        "1",
        "--exhaustiveness",
        "1",
        "--mc-steps",
        "1",
        "--local-evals",
        "8",
        "--optimizer",
        "opt02",
        "--spacing",
        "0.5",
    ]);
    assert_eq!(empty_out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&empty_out.stderr).contains("no_valid_pose"));
    let manifest_text = fs::read_to_string(dir_empty.join("manifest.json")).unwrap();
    assert!(manifest_text.contains("\"status\": \"no_valid_pose\""));
    assert!(!dir_empty.join("poses.pdbqt").exists());
    assert!(!dir_empty.join("poses.sdf").exists());
    fs::remove_dir_all(&dir_empty).unwrap();
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_dock_3ptb_rust_kernels_reports_rust_bundled_provenance() {
    let dir = temp_dir("gpu-3ptb-rust");
    let output = bin(&[
        "dock",
        "--receptor",
        complex_file("3ptb", "receptor.fdmol").to_str().unwrap(),
        "--ligand",
        complex_file("3ptb", "ligand.fdmol").to_str().unwrap(),
        "--box-json",
        complex_file("3ptb", "box.json").to_str().unwrap(),
        "--out-dir",
        dir.to_str().unwrap(),
        "--seed",
        "42",
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "4",
        "--local-evals",
        "64",
        "--backend",
        "cuda",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    verify_complex_outputs(
        &dir,
        "3ptb",
        "cuda",
        "opt00",
        12,
        1,
        " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
    );
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"ptx_source\": \"rust-bundled\""));
    assert!(manifest.contains("\"cuda_kernels\": \"rust\""));
    assert!(manifest.contains("\"search_execution\": \"host-mc\""));
    assert!(manifest.contains("\"rng_policy\": \"pcg64-host-v1\""));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_final_snapshot_bank_3ptb_reports_published_ranks() {
    let run_dir = temp_dir("gpu-final-snapshot-bank");
    let receptor = complex_file("3ptb", "receptor.fdmol");
    let ligand = complex_file("3ptb", "ligand.fdmol");
    let search_box = complex_file("3ptb", "box.json");
    let result = bin(&[
        "dock",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--box-json",
        search_box.to_str().unwrap(),
        "--out-dir",
        run_dir.to_str().unwrap(),
        "--backend",
        "cuda",
        "--resident-mc",
        "--seed",
        "42",
        "--exhaustiveness",
        "128",
        "--mc-steps",
        "30",
        "--local-evals",
        "128",
        "--audit-resident-mc-admit-final-current",
    ]);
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
    fs::remove_dir_all(run_dir).unwrap();
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_dock_3ptb_resident_mc_produces_feasible_poses() {
    let dir = temp_dir("gpu-3ptb-resident");
    let output = bin(&[
        "dock",
        "--receptor",
        complex_file("3ptb", "receptor.fdmol").to_str().unwrap(),
        "--ligand",
        complex_file("3ptb", "ligand.fdmol").to_str().unwrap(),
        "--box-json",
        complex_file("3ptb", "box.json").to_str().unwrap(),
        "--out-dir",
        dir.to_str().unwrap(),
        "--seed",
        "42",
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "4",
        "--local-evals",
        "64",
        "--backend",
        "cuda",
        "--resident-mc",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    verify_complex_outputs(
        &dir,
        "3ptb",
        "cuda",
        "opt00",
        12,
        1,
        " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
    );
    let rows = tsv_rows(&dir);
    assert!(!rows.is_empty());
    assert!(rows.iter().all(|row| row["feasible"] == "true"));
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"ptx_source\": \"rust-bundled\""));
    assert!(manifest.contains("\"cuda_kernels\": \"rust\""));
    assert!(manifest.contains("\"search_execution\": \"resident-mc\""));
    assert!(manifest.contains("\"rng_policy\": \"pcg32-device-splitmix-v1\""));
    fs::remove_dir_all(&dir).unwrap();

    // Even with a single chain (--exhaustiveness 1), bounded sub-chunks harvest diverse modes.
    let dir_single = temp_dir("gpu-3ptb-resident-single-chain");
    let single = bin(&[
        "dock",
        "--receptor",
        complex_file("3ptb", "receptor.fdmol").to_str().unwrap(),
        "--ligand",
        complex_file("3ptb", "ligand.fdmol").to_str().unwrap(),
        "--box-json",
        complex_file("3ptb", "box.json").to_str().unwrap(),
        "--out-dir",
        dir_single.to_str().unwrap(),
        "--seed",
        "42",
        "--exhaustiveness",
        "1",
        "--mc-steps",
        "16",
        "--local-evals",
        "64",
        "--num-modes",
        "9",
        "--backend",
        "cuda",
        "--resident-mc",
    ]);
    assert!(
        single.status.success(),
        "{}",
        String::from_utf8_lossy(&single.stderr)
    );
    let single_rows = tsv_rows(&dir_single);
    assert!(
        single_rows.len() > 1,
        "expected sub-chunking to retain > 1 mode with 1 chain, got {}",
        single_rows.len()
    );
    fs::remove_dir_all(&dir_single).unwrap();
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_dock_3ptb_and_10gs_end_to_end() {
    // 1. 3PTB on live GPU (--backend cuda --optimizer opt00)
    let dir_3ptb = temp_dir("gpu-3ptb");
    let out_3ptb = bin(&[
        "dock",
        "--receptor",
        complex_file("3ptb", "receptor.fdmol").to_str().unwrap(),
        "--ligand",
        complex_file("3ptb", "ligand.fdmol").to_str().unwrap(),
        "--box-json",
        complex_file("3ptb", "box.json").to_str().unwrap(),
        "--out-dir",
        dir_3ptb.to_str().unwrap(),
        "--seed",
        "42",
        "--exhaustiveness",
        "8",
        "--mc-steps",
        "16",
        "--local-evals",
        "128",
        "--num-modes",
        "9",
        "--optimizer",
        "opt00",
        "--backend",
        "cuda",
        "--spacing",
        "0.375",
    ]);
    assert!(
        out_3ptb.status.success(),
        "GPU 3ptb dock failed: {}",
        String::from_utf8_lossy(&out_3ptb.stderr)
    );
    let (reported_3ptb, rmsd_3ptb) = verify_complex_outputs(
        &dir_3ptb,
        "3ptb",
        "cuda",
        "opt00",
        12,
        1,
        " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
    );
    let manifest_3ptb = fs::read_to_string(dir_3ptb.join("manifest.json")).unwrap();
    assert!(manifest_3ptb.contains("\"cuda_execution\": {"));
    assert!(reported_3ptb < 0.0, "3ptb GPU reported={reported_3ptb}");
    eprintln!(
        "GPU 3PTB E2E: reported={reported_3ptb:.4} kcal/mol, crystal_rmsd={rmsd_3ptb:.3} A\n{}",
        String::from_utf8_lossy(&out_3ptb.stdout)
    );
    fs::remove_dir_all(&dir_3ptb).unwrap();

    // 2. 10GS on live GPU (--backend cuda --optimizer opt00)
    let dir_10gs = temp_dir("gpu-10gs");
    let out_10gs = bin(&[
        "dock",
        "--receptor",
        complex_file("10gs", "receptor.fdmol").to_str().unwrap(),
        "--ligand",
        complex_file("10gs", "ligand.fdmol").to_str().unwrap(),
        "--box-json",
        complex_file("10gs", "box.json").to_str().unwrap(),
        "--out-dir",
        dir_10gs.to_str().unwrap(),
        "--seed",
        "7",
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "8",
        "--local-evals",
        "128",
        "--num-modes",
        "5",
        "--optimizer",
        "opt00",
        "--backend",
        "cuda",
        "--spacing",
        "0.5",
    ]);
    assert!(
        out_10gs.status.success(),
        "GPU 10gs dock failed: {}",
        String::from_utf8_lossy(&out_10gs.stderr)
    );
    let (reported_10gs, rmsd_10gs) = verify_complex_outputs(
        &dir_10gs,
        "10gs",
        "cuda",
        "opt00",
        39,
        16,
        " 39 40  0  0  0  0  0  0  0  0999 V2000\n",
    );
    let manifest_10gs = fs::read_to_string(dir_10gs.join("manifest.json")).unwrap();
    assert!(manifest_10gs.contains("\"cuda_execution\": {"));
    eprintln!(
        "GPU 10GS E2E: reported={reported_10gs:.4} kcal/mol, crystal_rmsd={rmsd_10gs:.3} A\n{}",
        String::from_utf8_lossy(&out_10gs.stdout)
    );
    fs::remove_dir_all(&dir_10gs).unwrap();
}

fn gpu_dock(
    label: &str,
    id: &str,
    optimizer: &str,
    scoring: &str,
    seed: &str,
    spacing: &str,
) -> (PathBuf, Output) {
    let dir = temp_dir(&format!("gpu-{label}"));
    let out = bin(&[
        "dock",
        "--receptor",
        complex_file(id, "receptor.fdmol").to_str().unwrap(),
        "--ligand",
        complex_file(id, "ligand.fdmol").to_str().unwrap(),
        "--box-json",
        complex_file(id, "box.json").to_str().unwrap(),
        "--out-dir",
        dir.to_str().unwrap(),
        "--seed",
        seed,
        "--exhaustiveness",
        "8",
        "--mc-steps",
        "8",
        "--local-evals",
        "128",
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
    ]);
    assert!(
        out.status.success(),
        "GPU {id} {optimizer} {scoring} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    (dir, out)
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
    for (id, atoms, branches, counts, spacing) in [
        (
            "3ptb",
            12,
            1,
            " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
            "0.5",
        ),
        (
            "10gs",
            39,
            16,
            " 39 40  0  0  0  0  0  0  0  0999 V2000\n",
            "0.75",
        ),
    ] {
        for optimizer in ["opt00", "opt01", "opt02", "opt03"] {
            let (dir, out) = gpu_dock(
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
            fs::remove_dir_all(&dir).unwrap();
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_vinardo_end_to_end_on_3ptb_and_10gs() {
    for (id, atoms, branches, counts, spacing) in [
        (
            "3ptb",
            12,
            1,
            " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
            "0.5",
        ),
        (
            "10gs",
            39,
            16,
            " 39 40  0  0  0  0  0  0  0  0999 V2000\n",
            "0.75",
        ),
    ] {
        let (dir, out) = gpu_dock(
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
        fs::remove_dir_all(&dir).unwrap();
    }
}

fn tsv_rows(dir: &Path) -> Vec<BTreeMap<String, String>> {
    let text = fs::read_to_string(dir.join("scores.tsv")).unwrap();
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
    lines
        .map(|line| {
            header
                .iter()
                .map(|h| (*h).to_owned())
                .zip(line.split('\t').map(str::to_owned))
                .collect()
        })
        .collect()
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

fn run_3ptb(command: &str, options: &[&str]) -> Output {
    let receptor = complex_file("3ptb", "receptor.fdmol");
    let ligand = complex_file("3ptb", "ligand.fdmol");
    let mut args = vec![
        command,
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
    ];
    args.extend_from_slice(options);
    bin(&args)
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
    let box_json = complex_file("3ptb", "box.json");
    let mut args = vec![
        "--box-json",
        box_json.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--seed",
        "42",
        "--exhaustiveness",
        exhaustiveness,
        "--mc-steps",
        mc_steps,
        "--local-evals",
        local_evals,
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
    ];
    if let Some(mode) = refine_direct {
        args.push("--refine-direct");
        args.push(mode);
    }
    run_3ptb("dock", &args)
}

fn verify_refined_3ptb_outputs(
    dir: &Path,
    backend: &str,
    optimizer: &str,
    scoring: &str,
    refine_mode: &str,
) -> (f64, f64, f64, f64) {
    let (reported, rmsd) = verify_complex_outputs(
        dir,
        "3ptb",
        backend,
        optimizer,
        12,
        1,
        " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
    );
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
        let dir_default = temp_dir(&format!("3ptb-refine-default-{scoring}"));
        let dir_none = temp_dir(&format!("3ptb-refine-none-{scoring}"));
        let dir_rescore = temp_dir(&format!("3ptb-refine-rescore-{scoring}"));
        let dir_min_a = temp_dir(&format!("3ptb-refine-min-a-{scoring}"));
        let dir_min_b = temp_dir(&format!("3ptb-refine-min-b-{scoring}"));

        let out_default = run_3ptb_refine(&dir_default, "cpu", "opt00", scoring, None, cpu_budget);
        assert!(out_default.status.success());
        let out_none =
            run_3ptb_refine(&dir_none, "cpu", "opt00", scoring, Some("none"), cpu_budget);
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

        let out_rescore = run_3ptb_refine(
            &dir_rescore,
            "cpu",
            "opt00",
            scoring,
            Some("rescore"),
            cpu_budget,
        );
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

        let out_min_a = run_3ptb_refine(
            &dir_min_a,
            "cpu",
            "opt00",
            scoring,
            Some("minimize"),
            cpu_budget,
        );
        assert!(
            out_min_a.status.success(),
            "minimize {scoring} failed: {}",
            String::from_utf8_lossy(&out_min_a.stderr)
        );
        let out_min_b = run_3ptb_refine(
            &dir_min_b,
            "cpu",
            "opt00",
            scoring,
            Some("minimize"),
            cpu_budget,
        );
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

        for d in [dir_default, dir_none, dir_rescore, dir_min_a, dir_min_b] {
            fs::remove_dir_all(d).unwrap();
        }
    }
}

#[test]
fn dock_3ptb_prefilters_diverse_top_k_before_direct_refinement() {
    let grid = temp_dir("3ptb-top-k-grid");
    let rescore = temp_dir("3ptb-top-k-rescore");
    let minimize = temp_dir("3ptb-top-k-minimize");
    let box_json = complex_file("3ptb", "box.json");
    let run = |dir: &Path, selection: Option<(&str, &str)>| {
        let mut args = vec![
            "--box-json",
            box_json.to_str().unwrap(),
            "--out-dir",
            dir.to_str().unwrap(),
        ];
        args.extend(["--seed", "1", "--exhaustiveness", "4", "--mc-steps", "6"]);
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
        run_3ptb("dock", &args)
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
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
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
    for dir in [grid, rescore, minimize] {
        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn grid_spacing_converges_to_direct_3ptb_crystal_pose() {
    // Compare the same crystal pose on a compact box to isolate interpolation error.
    let evaluate = |extra: &[&str]| {
        let mut args = vec!["--scoring", "vinardo", "--size", "10,5,5"];
        args.extend_from_slice(extra);
        let output = run_3ptb("score-complex", &args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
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
        let dir_none = temp_dir(&format!("gpu-3ptb-refine-none-{scoring}"));
        let dir_rescore = temp_dir(&format!("gpu-3ptb-refine-rescore-{scoring}"));
        let dir_min = temp_dir(&format!("gpu-3ptb-refine-min-{scoring}"));

        let out_none = run_3ptb_refine(
            &dir_none,
            "cuda",
            "opt02",
            scoring,
            Some("none"),
            gpu_budget,
        );
        assert!(
            out_none.status.success(),
            "GPU none {scoring}: {}",
            String::from_utf8_lossy(&out_none.stderr)
        );
        let (none_reported, _) = verify_complex_outputs(
            &dir_none,
            "3ptb",
            "cuda",
            "opt02",
            12,
            1,
            " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
        );
        assert_gpu_manifest(&dir_none, scoring);

        let out_rescore = run_3ptb_refine(
            &dir_rescore,
            "cuda",
            "opt02",
            scoring,
            Some("rescore"),
            gpu_budget,
        );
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

        let out_min = run_3ptb_refine(
            &dir_min,
            "cuda",
            "opt02",
            scoring,
            Some("minimize"),
            gpu_budget,
        );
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

        for d in [dir_none, dir_rescore, dir_min] {
            fs::remove_dir_all(d).unwrap();
        }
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
    let dir_ms = temp_dir("cpu-ms");
    let dir_num = temp_dir("cpu-ms-num");
    let dir_42 = temp_dir("cpu-solo-42");
    let dir_43 = temp_dir("cpu-solo-43");

    let common = |out: &Path| {
        vec![
            "dock".to_owned(),
            "--receptor".to_owned(),
            complex_file("3ptb", "receptor.fdmol").display().to_string(),
            "--ligand".to_owned(),
            complex_file("3ptb", "ligand.fdmol").display().to_string(),
            "--box-json".to_owned(),
            complex_file("3ptb", "box.json").display().to_string(),
            "--out-dir".to_owned(),
            out.display().to_string(),
            "--backend".to_owned(),
            "cpu".to_owned(),
            "--exhaustiveness".to_owned(),
            "2".to_owned(),
            "--mc-steps".to_owned(),
            "3".to_owned(),
            "--local-evals".to_owned(),
            "32".to_owned(),
            "--num-modes".to_owned(),
            "3".to_owned(),
            "--spacing".to_owned(),
            "0.75".to_owned(),
        ]
    };

    for (out, extra) in [
        (&dir_42, vec!["--seed", "42"]),
        (&dir_43, vec!["--seed", "43", "--cpu-threads", "2"]),
        (&dir_ms, vec!["--seeds", "42,43"]),
        (
            &dir_num,
            vec!["--seed", "42", "--num-seeds", "2", "--cpu-threads", "2"],
        ),
    ] {
        let mut args = common(out);
        args.extend(extra.into_iter().map(str::to_owned));
        let output = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
            .args(args)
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

    for d in [dir_ms, dir_num, dir_42, dir_43] {
        fs::remove_dir_all(d).unwrap();
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU"]
fn live_gpu_dock_multiseed_packed_matches_solo_host_and_resident_mc() {
    for (label, resident) in [("host", false), ("resident", true)] {
        let dir_ms = temp_dir(&format!("gpu-ms-{label}"));
        let mut solo_dirs = Vec::new();
        let base_cmd = |out: &Path| {
            let mut v = vec![
                "dock".to_owned(),
                "--receptor".to_owned(),
                complex_file("3ptb", "receptor.fdmol").display().to_string(),
                "--ligand".to_owned(),
                complex_file("3ptb", "ligand.fdmol").display().to_string(),
                "--box-json".to_owned(),
                complex_file("3ptb", "box.json").display().to_string(),
                "--out-dir".to_owned(),
                out.display().to_string(),
                "--backend".to_owned(),
                "cuda".to_owned(),
                "--exhaustiveness".to_owned(),
                "4".to_owned(),
                "--mc-steps".to_owned(),
                "6".to_owned(),
                "--local-evals".to_owned(),
                "64".to_owned(),
                "--num-modes".to_owned(),
                "5".to_owned(),
                "--spacing".to_owned(),
                "0.5".to_owned(),
            ];
            if resident {
                v.push("--resident-mc".to_owned());
            }
            v
        };

        let mut ms_args = base_cmd(&dir_ms);
        ms_args.extend([
            "--seed".to_owned(),
            "100".to_owned(),
            "--num-seeds".to_owned(),
            "8".to_owned(),
        ]);
        let ms_refs: Vec<&str> = ms_args.iter().map(String::as_str).collect();
        let ms_out = bin(&ms_refs);
        assert!(
            ms_out.status.success(),
            "GPU multiseed {label} failed: {}",
            String::from_utf8_lossy(&ms_out.stderr)
        );
        let ms_stdout = String::from_utf8_lossy(&ms_out.stdout);
        assert!(ms_stdout.contains("packed_launches = 1"), "{ms_stdout}");
        assert!(ms_stdout.contains("seeds_completed = 8"), "{ms_stdout}");

        for s in 100u64..108 {
            let dir_s = temp_dir(&format!("gpu-solo-{label}-{s}"));
            let mut args = base_cmd(&dir_s);
            args.extend(["--seed".to_owned(), s.to_string()]);
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let out = bin(&refs);
            assert!(out.status.success());
            let solo = parse_scores_best_and_evals(&dir_s);
            let packed =
                parse_scores_best_and_evals(&dir_ms.join("seeds").join(format!("seed_{s}")));
            assert_eq!(packed, solo, "{label} seed {s} packed vs solo mismatch");
            solo_dirs.push(dir_s);
        }

        fs::remove_dir_all(dir_ms).unwrap();
        for d in solo_dirs {
            fs::remove_dir_all(d).unwrap();
        }
    }
}

#[test]
fn dock_3ptb_multiseed_writes_summary_and_manifest_on_no_valid_pose() {
    let dir = temp_dir("cpu-ms-novalid");
    let rec = complex_file("3ptb", "receptor.fdmol").display().to_string();
    let lig = complex_file("3ptb", "ligand.fdmol").display().to_string();
    let out_dir = dir.display().to_string();
    let out = bin(&[
        "dock",
        "--receptor",
        &rec,
        "--ligand",
        &lig,
        "--center",
        "500,500,500",
        "--size",
        "0.5,0.5,0.5",
        "--out-dir",
        &out_dir,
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
    ]);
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

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn dock_3ptb_cpu_multithread_matches_single_thread_bit_for_bit() {
    let dir_1 = temp_dir("cpu-1t");
    let dir_4 = temp_dir("cpu-4t");
    let rec = complex_file("3ptb", "receptor.fdmol").display().to_string();
    let lig = complex_file("3ptb", "ligand.fdmol").display().to_string();
    let box_json = complex_file("3ptb", "box.json").display().to_string();

    for (threads, out_dir) in [("1", &dir_1), ("4", &dir_4)] {
        let out_str = out_dir.display().to_string();
        let out = bin(&[
            "dock",
            "--receptor",
            &rec,
            "--ligand",
            &lig,
            "--box-json",
            &box_json,
            "--out-dir",
            &out_str,
            "--backend",
            "cpu",
            "--cpu-threads",
            threads,
            "--seed",
            "42",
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
        ]);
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

    fs::remove_dir_all(dir_1).unwrap();
    fs::remove_dir_all(dir_4).unwrap();
}

#[test]
fn dock_3ptb_auto_budget_resolves_dof_scaled_effort() {
    let dir = temp_dir("cpu-auto-budget");
    let rec = complex_file("3ptb", "receptor.fdmol").display().to_string();
    let lig = complex_file("3ptb", "ligand.fdmol").display().to_string();
    let box_json = complex_file("3ptb", "box.json").display().to_string();
    let out_str = dir.display().to_string();

    let out = bin(&[
        "dock",
        "--receptor",
        &rec,
        "--ligand",
        &lig,
        "--box-json",
        &box_json,
        "--out-dir",
        &out_str,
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
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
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

    fs::remove_dir_all(dir).unwrap();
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
            " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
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
        let dir = temp_dir(&format!("gpu-{id}-{optimizer}-{mapping}"));
        let rec = complex_file(id, "receptor.fdmol").display().to_string();
        let lig = complex_file(id, "ligand.fdmol").display().to_string();
        let box_json = complex_file(id, "box.json").display().to_string();
        let out_str = dir.display().to_string();
        let out = bin(&[
            "dock",
            "--receptor",
            &rec,
            "--ligand",
            &lig,
            "--box-json",
            &box_json,
            "--out-dir",
            &out_str,
            "--seed",
            "42",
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
        ]);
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
        fs::remove_dir_all(&dir).unwrap();
    }

    // Verify that packed multi-seed execution with `--cuda-mapping auto`
    // resolves the exact same mapping as solo execution and preserves bit-identical outcomes
    // and config_sha256.
    let dir_solo = temp_dir("gpu-rust-auto-solo");
    let dir_packed = temp_dir("gpu-rust-auto-packed");
    let rec = complex_file("3ptb", "receptor.fdmol").display().to_string();
    let lig = complex_file("3ptb", "ligand.fdmol").display().to_string();
    let box_json = complex_file("3ptb", "box.json").display().to_string();
    let solo_out = bin(&[
        "dock",
        "--receptor",
        &rec,
        "--ligand",
        &lig,
        "--box-json",
        &box_json,
        "--out-dir",
        &dir_solo.display().to_string(),
        "--seed",
        "42",
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "4",
        "--local-evals",
        "64",
        "--num-modes",
        "3",
        "--optimizer",
        "opt00",
        "--spacing",
        "0.5",
        "--backend",
        "cuda",
        "--cuda-mapping",
        "auto",
    ]);
    assert!(
        solo_out.status.success(),
        "solo rust auto failed: {}",
        String::from_utf8_lossy(&solo_out.stderr)
    );
    let packed_out = bin(&[
        "dock",
        "--receptor",
        &rec,
        "--ligand",
        &lig,
        "--box-json",
        &box_json,
        "--out-dir",
        &dir_packed.display().to_string(),
        "--seeds",
        "42,43",
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "4",
        "--local-evals",
        "64",
        "--num-modes",
        "3",
        "--optimizer",
        "opt00",
        "--spacing",
        "0.5",
        "--backend",
        "cuda",
        "--cuda-mapping",
        "auto",
    ]);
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
    fs::remove_dir_all(&dir_solo).unwrap();
    fs::remove_dir_all(&dir_packed).unwrap();
}

#[test]
fn cpu_dock_3ptb_lga_csa_and_symmetry_rmsd_end_to_end() {
    let rec = complex_file("3ptb", "receptor.fdmol").display().to_string();
    let lig = complex_file("3ptb", "ligand.fdmol").display().to_string();
    let box_json = complex_file("3ptb", "box.json").display().to_string();

    for (strategy, expected_id) in [("lga", "lga@1"), ("csa", "csa@1")] {
        let dir_a = temp_dir(&format!("cpu-3ptb-{strategy}-a"));
        let dir_b = temp_dir(&format!("cpu-3ptb-{strategy}-b"));
        for dir in [&dir_a, &dir_b] {
            let out = bin(&[
                "dock",
                "--receptor",
                &rec,
                "--ligand",
                &lig,
                "--box-json",
                &box_json,
                "--out-dir",
                dir.to_str().unwrap(),
                "--seed",
                "42",
                "--exhaustiveness",
                "2",
                "--mc-steps",
                "4",
                "--local-evals",
                "64",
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
            ]);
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
            let (reported, rmsd) = verify_complex_outputs(
                dir,
                "3ptb",
                "cpu",
                "opt00",
                12,
                1,
                " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
            );
            assert!(reported < 0.0, "{strategy} reported={reported}");
            assert!(rmsd.is_finite());
        }
        assert_eq!(
            fs::read_to_string(dir_a.join("scores.tsv")).unwrap(),
            fs::read_to_string(dir_b.join("scores.tsv")).unwrap()
        );
        fs::remove_dir_all(&dir_a).unwrap();
        fs::remove_dir_all(&dir_b).unwrap();
    }

    // Multi-seed with non-MC strategy and symmetry RMSD exercises single-parse clone_for_seed.
    let ms_dir = temp_dir("cpu-3ptb-ms-csa");
    let ms_out = bin(&[
        "dock",
        "--receptor",
        &rec,
        "--ligand",
        &lig,
        "--box-json",
        &box_json,
        "--out-dir",
        ms_dir.to_str().unwrap(),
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
    ]);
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
    fs::remove_dir_all(&ms_dir).unwrap();
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_dock_3ptb_lga_csa_and_symmetry_rmsd() {
    let rec = complex_file("3ptb", "receptor.fdmol").display().to_string();
    let lig = complex_file("3ptb", "ligand.fdmol").display().to_string();
    let box_json = complex_file("3ptb", "box.json").display().to_string();

    for (strategy, expected_id, mapping) in [
        ("lga", "lga@1", "thread"),
        ("lga", "lga@1", "auto"),
        ("csa", "csa@1", "auto"),
    ] {
        let dir = temp_dir(&format!("gpu-3ptb-{strategy}-{mapping}"));
        let out = bin(&[
            "dock",
            "--receptor",
            &rec,
            "--ligand",
            &lig,
            "--box-json",
            &box_json,
            "--out-dir",
            dir.to_str().unwrap(),
            "--seed",
            "42",
            "--exhaustiveness",
            "4",
            "--mc-steps",
            "4",
            "--local-evals",
            "64",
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
        ]);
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
        if mapping == "thread" {
            assert!(manifest.contains("\"cuda_mapping\": \"thread-per-pose\""));
        }
        let (reported, _) = verify_complex_outputs(
            &dir,
            "3ptb",
            "cuda",
            "opt00",
            12,
            1,
            " 12 12  0  0  0  0  0  0  0  0999 V2000\n",
        );
        assert!(
            reported < 0.0,
            "gpu {strategy}/{mapping} reported={reported}"
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn multi_seed_manifest_pools_a_diverse_ensemble_and_keeps_per_seed_runs() {
    let dir = temp_dir("ensemble");
    let out = dir.join("out");
    let output = bin(&[
        "dock",
        "--receptor",
        complex_file("1stp", "receptor.fdmol").to_str().unwrap(),
        "--ligand",
        complex_file("1stp", "ligand.fdmol").to_str().unwrap(),
        "--box-json",
        complex_file("1stp", "box.json").to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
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
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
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
    let _ = fs::remove_dir_all(dir);
}

fn dock_ferrum(id: &str, out: &Path, options: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .arg("dock")
        .arg("--receptor")
        .arg(complex_file(id, "receptor.fdmol"))
        .arg("--ligand")
        .arg(complex_file(id, "ligand.fdmol"))
        .arg("--box-json")
        .arg(complex_file(id, "box.json"))
        .arg("--out-dir")
        .arg(out)
        .args([
            "--backend",
            "cpu",
            "--cpu-threads",
            "1",
            "--mc-steps",
            "2",
            "--num-modes",
            "2",
            "--exhaustiveness",
            "2",
            "--spacing",
            "2",
        ])
        .args(options)
        .output()
        .unwrap()
}

#[test]
fn ferrum_refinement_scores_the_search_pose_and_reports_the_written_pose_separately() {
    let root = temp_dir("ferrum-s1-refine");
    fs::create_dir_all(&root).unwrap();
    let side = |donors: &str, acceptors: &str| {
        format!(
            r#"{{"hydrophobes":[],"charge_groups":[],"hbond_donors":[{donors}],"hbond_acceptors":[{acceptors}]}}"#
        )
    };
    let features = root.join("features.json");
    for id in ["1stp", "10gs", "3ptb"] {
        let (rec, lig) = if id == "1stp" {
            (
                side(
                    r#"{"serial":262,"neighbors":[261],"target_cosine":0.3333333333333333}"#,
                    "",
                ),
                side("", r#"{"serial":17,"neighbors":[16],"target_cosine":0.5}"#),
            )
        } else {
            (side("", ""), side("", ""))
        };
        let declaration =
            format!(r#"{{"schema":"fd-ferrum-features-v1","receptor":{rec},"ligand":{lig}}}"#);
        fs::write(&features, &declaration).unwrap();
        let dir = root.join(id);
        let seed = if id == "1stp" { "42" } else { "0" };
        let scorer = if id == "10gs" { "vinardo" } else { "vina" };
        let result = dock_ferrum(
            id,
            &dir,
            &[
                "--seed",
                seed,
                "--scoring",
                scorer,
                "--local-evals",
                "16",
                "--refine-direct",
                "minimize",
                "--refine-top-k",
                "1",
                "--refine-scoring",
                "ferrum-s1",
                "--ferrum-features",
                features.to_str().unwrap(),
            ],
        );
        if id == "3ptb" {
            assert_eq!(result.status.code(), Some(2));
            assert!(String::from_utf8_lossy(&result.stderr)
                .contains("unsupported prepared element or metal"));
            assert!(!dir.join("manifest.json").exists());
            continue;
        }
        assert!(
            result.status.success(),
            "{id}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
        assert_manifest_artifacts_match_disk(&dir, &manifest);
        assert!(manifest.contains(&format!(
            r#""features_sha256": "{}""#,
            sha256_hex(declaration.as_bytes())
        )));
        for legacy_field in [
            &format!(r#""scoring_profile": "{scorer}""#),
            r#""reporting_mode": "Docking""#,
            r#""cutoff_angstrom": 8.000000"#,
            r#""rotational_weight": 0.058460"#,
        ] {
            assert!(manifest.contains(legacy_field), "{legacy_field}");
        }
        assert!(manifest.contains(r#""refine_reporting_mode": "FerrumDirectEnergy""#));
        assert!(manifest.contains(r#""refine_scoring": "ferrum-s1""#));
        assert!(manifest.contains(&format!(r#""search_scoring_profile": "{scorer}""#)));
        assert!(manifest.contains(r#""refine_precision": "fp64""#));
        let calls: usize = manifest
            .split(r#""direct_refine_evaluations": "#)
            .nth(1)
            .unwrap()
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!((2..=18).contains(&calls));
        let rows = tsv_rows(&dir);
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        let num = |key: &str| row[key].parse::<f64>().unwrap();
        let refine_profile = fd_scoring::ferrum::S1_PROFILE_ID;
        assert_eq!(row["refine_profile_id"], refine_profile);
        assert_eq!(row["search_scoring_profile"], scorer);
        assert!(!row.contains_key("search_objective"));
        assert_eq!(num("reported_score"), num("refined_reported_score"));
        assert_eq!(num("intermolecular"), num("refined_intermolecular"));
        assert_eq!(num("intramolecular"), num("refined_intramolecular"));
        assert!(
            (num("refined_reported_score") - num("intermolecular") - num("intramolecular")).abs()
                < 2e-6
        );
        assert!(
            (num("refined_objective") - num("refined_reported_score") - num("box_penalty")).abs()
                < 2e-6
        );
        assert!(
            (num("refined_objective")
                - num("refine_objective_at_search_pose")
                - num("refined_objective_delta"))
            .abs()
                < 2e-6
        );
        assert!(num("refined_objective_delta") <= 1e-6);
        assert_eq!(num("search_rank"), 1.);
        assert_eq!(num("search_rmsd_from_search_best_angstrom"), 0.);
        assert_eq!(num("rmsd_from_best"), 0.);

        let mut parsed =
            into_object(Parser::new(&manifest).parse_document().unwrap(), "manifest").unwrap();
        let Value::Array(mut poses) = take(&mut parsed, "poses").unwrap() else {
            panic!("expected poses array")
        };
        assert_eq!(poses.len(), 1);
        let mut pose = into_object(poses.pop().unwrap(), "pose").unwrap();
        assert!(pose.iter().all(|(key, _)| key != "search_objective"));

        let sdf = fs::read_to_string(dir.join("poses.sdf")).unwrap();
        let property = |key: &str| {
            let name = format!(">  <FERRUMDOCK_{}>\n", key.to_ascii_uppercase());
            sdf.split_once(&name).unwrap().1.lines().next().unwrap()
        };
        assert!(!sdf.contains(">  <FERRUMDOCK_SEARCH_OBJECTIVE>"));
        for key in ["search_scoring_profile", "refine_profile_id"] {
            assert_eq!(take_string(&mut pose, key).unwrap(), row[key]);
            assert_eq!(property(key), row[key]);
        }
        for key in [
            "reported_score",
            "intermolecular",
            "intramolecular",
            "box_penalty",
            "search_intermolecular_search_stage",
            "search_intramolecular_search_stage",
            "search_reported_score_search_stage",
            "search_objective_search_stage",
            "refined_reported_score",
            "refined_objective",
            "refine_objective_at_search_pose",
            "refined_objective_delta",
        ] {
            assert_eq!(take_number(&mut pose, key).unwrap(), num(key), "{key}");
            assert_eq!(property(key), row[key], "{key}");
        }

        let pdbqt = fs::read_to_string(dir.join("poses.pdbqt")).unwrap();
        assert!(!pdbqt.contains("REMARK VINA RESULT:"));
        assert!(!pdbqt.contains(" SEARCH_OBJ="));
        let remark = |key: &str| {
            let prefix = format!("REMARK FERRUMDOCK {key}=");
            pdbqt
                .lines()
                .find(|line| line.starts_with(&prefix))
                .unwrap()
        };
        let search_remark = remark("SEARCH_SCORING_PROFILE");
        let refine_remark = remark("REFINE_PROFILE_ID");
        for (line, fields) in [
            (
                search_remark,
                &[
                    ("SEARCH_SCORING_PROFILE", "search_scoring_profile"),
                    (
                        "SEARCH_REPORTED_SCORE_SEARCH_STAGE",
                        "search_reported_score_search_stage",
                    ),
                    (
                        "SEARCH_OBJECTIVE_SEARCH_STAGE",
                        "search_objective_search_stage",
                    ),
                ][..],
            ),
            (
                refine_remark,
                &[
                    ("REFINE_PROFILE_ID", "refine_profile_id"),
                    ("REFINED_REPORTED_SCORE", "refined_reported_score"),
                    ("INTER", "intermolecular"),
                    ("INTRA", "intramolecular"),
                    ("BOX_PENALTY", "box_penalty"),
                    ("REFINED_OBJECTIVE", "refined_objective"),
                ][..],
            ),
            (
                remark("REFINE_OBJECTIVE_AT_SEARCH_POSE"),
                &[
                    (
                        "REFINE_OBJECTIVE_AT_SEARCH_POSE",
                        "refine_objective_at_search_pose",
                    ),
                    ("REFINED_OBJECTIVE_DELTA", "refined_objective_delta"),
                ][..],
            ),
        ] {
            for (term, key) in fields {
                let expected = format!("{term}={}", row[*key]);
                assert!(
                    line.split_ascii_whitespace().any(|t| t == expected),
                    "{line}"
                );
            }
        }
        let stdout = String::from_utf8(result.stdout).unwrap();
        assert!(stdout.contains(&format!("reported_score_profile_id = {refine_profile}")));
        if id == "1stp" {
            assert!(num("refined_objective_delta") < -1e-6);
            let search_objective = num("search_objective_search_stage");
            let refined_objective = num("refined_objective");
            assert!(search_objective.abs() > 1e-6 && refined_objective.abs() > 1e-6);
            assert!((search_objective - refined_objective).abs() > 1e-6);
            assert!(num("refinement_rmsd_delta_angstrom") > 0.001);
            let search_dir = root.join("grid");
            let original = dock_ferrum(id, &search_dir, &["--seed", seed, "--local-evals", "16"]);
            assert!(
                original.status.success(),
                "{}",
                String::from_utf8_lossy(&original.stderr)
            );
            let search = &tsv_rows(&search_dir)[0];
            assert_eq!(row["candidate_id"], search["candidate_id"]);
            assert_eq!(
                row["search_reported_score_search_stage"],
                search["reported_score"]
            );
            assert_eq!(
                row["search_objective_search_stage"],
                search["search_objective"]
            );
            let grid_manifest = fs::read_to_string(search_dir.join("manifest.json")).unwrap();
            let mut grid = into_object(
                Parser::new(&grid_manifest).parse_document().unwrap(),
                "grid manifest",
            )
            .unwrap();
            let mut grid_effort =
                into_object(take(&mut grid, "effort").unwrap(), "grid effort").unwrap();
            let mut refined_effort =
                into_object(take(&mut parsed, "effort").unwrap(), "refined effort").unwrap();
            for field in [
                "chains_completed",
                "mc_proposals_completed",
                "total_evaluations",
            ] {
                assert_eq!(
                    take_number(&mut grid_effort, field).unwrap(),
                    take_number(&mut refined_effort, field).unwrap()
                );
            }
            let delta = rmsd_heavy(
                &pdbqt_heavy_models(&search_dir)[0],
                &pdbqt_heavy_models(&dir)[0],
            );
            // Both PDBQT outputs round each Cartesian coordinate to 0.001 angstrom.
            assert!((num("refinement_rmsd_delta_angstrom") - delta).abs() < 0.002);
        }
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn ferrum_refinement_s2_requires_bound_inputs_and_labels_both_scorers() {
    const PARAMETERS: &str = include_str!("data/ferrum_s2_synthetic_parameters.json");
    let root = temp_dir("ferrum-s2-refine");
    fs::create_dir_all(&root).unwrap();
    let side = |role: &str, rings: &str| {
        let molecule = load_prepared_molecule(&complex_file("10gs", role)).unwrap();
        let identity = fd_chem::ferrum::molecule_identity(&molecule);
        let input = &molecule.provenance.input_sha256;
        format!(
            r#"{{"input_sha256":"{input}","prepared_sha256":"{identity}","hydrophobes":[],"charge_groups":[],"hbond_donors":[],"hbond_acceptors":[],"ring_systems":{rings},"halogen_donors":[]}}"#
        )
    };
    let receptor = side("receptor.fdmol", "[[[358,359,361,362,360]]]");
    let ligand = side("ligand.fdmol", "[[[30,31,33,35,34,32]]]");
    let declaration = format!(
        r#"{{"schema":"fd-ferrum-features-v2","source":"Synthetic docking regression with selected cycles from fixture aromatic bonds","receptor":{receptor},"ligand":{ligand}}}"#
    );
    let features = root.join("features.json");
    let parameters = root.join("parameters.json");
    fs::write(&parameters, PARAMETERS).unwrap();
    let dir = root.join("dock");
    let args = [
        "--seed",
        "0",
        "--scoring",
        "vinardo",
        "--local-evals",
        "16",
        "--refine-direct",
        "minimize",
        "--refine-top-k",
        "1",
        "--refine-scoring",
        "ferrum-s2",
        "--ferrum-features",
        features.to_str().unwrap(),
        "--ferrum-s2-parameters",
        parameters.to_str().unwrap(),
    ];

    fs::write(
        &features,
        declaration.replace("fd-ferrum-features-v2", "fd-ferrum-features-v1"),
    )
    .unwrap();
    let invalid = dock_ferrum("10gs", &dir, &args);
    assert_eq!(invalid.status.code(), Some(2));
    let stderr = String::from_utf8(invalid.stderr).unwrap();
    assert!(
        stderr.contains("expected schema fd-ferrum-features-v2"),
        "{stderr}"
    );
    assert!(!dir.exists());

    fs::write(&features, &declaration).unwrap();
    let result = dock_ferrum("10gs", &dir, &args);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let profile = fd_scoring::ferrum_s2::S2_PROFILE_ID;
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert_manifest_artifacts_match_disk(&dir, &manifest);
    let mut parsed =
        into_object(Parser::new(&manifest).parse_document().unwrap(), "manifest").unwrap();
    let mut objective = into_object(take(&mut parsed, "objective").unwrap(), "objective").unwrap();
    for (key, expected) in [
        ("search_scoring_profile", "vinardo"),
        ("refine_scoring", "ferrum-s2"),
        ("refine_profile_id", profile),
        ("evaluated_refine_profile_id", profile),
        ("refine_backend", "cpu"),
        ("refine_precision", "fp64"),
        ("features_sha256", &sha256_hex(declaration.as_bytes())),
        (
            "refine_parameters_sha256",
            &sha256_hex(PARAMETERS.as_bytes()),
        ),
    ] {
        assert_eq!(take_string(&mut objective, key).unwrap(), expected, "{key}");
    }
    let Value::Array(mut poses) = take(&mut parsed, "poses").unwrap() else {
        panic!("expected poses array");
    };
    let rows = tsv_rows(&dir);
    assert_eq!(rows.len(), 1);
    assert_eq!(poses.len(), 1);
    let mut pose = into_object(poses.pop().unwrap(), "pose").unwrap();
    let sdf = fs::read_to_string(dir.join("poses.sdf")).unwrap();
    let pdbqt = fs::read_to_string(dir.join("poses.pdbqt")).unwrap();
    for (key, expected) in [
        ("search_scoring_profile", "vinardo"),
        ("refine_profile_id", profile),
    ] {
        assert_eq!(rows[0][key], expected, "{key}");
        assert_eq!(take_string(&mut pose, key).unwrap(), expected, "{key}");
        let label = key.to_ascii_uppercase();
        assert!(sdf.contains(&format!(">  <FERRUMDOCK_{label}>\n{expected}\n")));
        assert!(pdbqt.contains(&format!("REMARK FERRUMDOCK {label}={expected} ")));
    }
    assert_eq!(rows[0]["reported_score"], rows[0]["refined_reported_score"]);
    assert!(!pdbqt.contains("REMARK VINA RESULT:"));
    let stdout = String::from_utf8(result.stdout).unwrap();
    assert!(stdout.contains(&format!("reported_score_profile_id = {profile}")));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn ferrum_refinement_multiseed_rescore_counts_each_call_and_keeps_physical_energy() {
    let dir = temp_dir("ferrum-s0-multiseed");
    let output = dock_ferrum(
        "1stp",
        &dir,
        &[
            "--seeds",
            "0,42",
            "--local-evals",
            "16",
            "--refine-top-k",
            "1",
            "--refine-direct",
            "rescore",
            "--refine-scoring",
            "ferrum-s0",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    for seed in ["0", "42"] {
        let part = dir.join("seeds").join(format!("seed_{seed}"));
        let manifest = fs::read_to_string(part.join("manifest.json")).unwrap();
        assert!(manifest.contains(r#""direct_refine_evaluations": 1"#));
        let rows = tsv_rows(&part);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["refinement_rmsd_delta_angstrom"], "0.000000");
        assert_eq!(
            rows[0]["refine_objective_at_search_pose"],
            rows[0]["refined_objective"]
        );
    }
    let manifest = fs::read_to_string(dir.join("multi_seed_manifest.json")).unwrap();
    assert!(manifest.contains(r#""direct_refine_evaluations": 2"#));
    let profile = fd_scoring::ferrum::PROFILE_ID;
    assert!(manifest.contains(&format!(r#""reported_score_profile_id": "{profile}""#)));
    let tsv = fs::read_to_string(dir.join("multi_seed_summary.tsv")).unwrap();
    assert!(tsv
        .lines()
        .next()
        .unwrap()
        .contains("\treported_score_profile_id\t"));
    assert!(tsv
        .lines()
        .skip(1)
        .all(|row| row.split('\t').nth(8) == Some(profile)));
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(&format!("reported_score_profile_id = {profile}")));
    let rows: Vec<_> = manifest
        .lines()
        .filter(|l| l.contains("pooled_reported_score"))
        .collect();
    assert!(!rows.is_empty());
    for row in rows {
        let number = |field: &str| {
            row.split(&format!(r#""{field}": "#))
                .nth(1)
                .unwrap()
                .split(',')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };
        assert_eq!(
            number("pooled_reported_score"),
            number("seed_reported_score")
        );
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ferrum_refinement_rejects_unresolved_profiles_features_and_datasets() {
    let dir = temp_dir("ferrum-reject");
    for (args, why) in [
        (
            &["--refine-scoring", "ferrum-s0"][..],
            "requires --refine-direct",
        ),
        (
            &[
                "--refine-direct",
                "rescore",
                "--refine-scoring",
                "ferrum-s1",
            ],
            "requires --ferrum-features",
        ),
        (
            &[
                "--refine-direct",
                "rescore",
                "--refine-scoring",
                "ferrum-s0",
                "--ferrum-features",
                "unused",
            ],
            "does not accept",
        ),
        (
            &[
                "--refine-direct",
                "rescore",
                "--refine-scoring",
                "ferrum-s2",
                "--ferrum-features",
                "unused",
            ],
            "requires --ferrum-features and --ferrum-s2-parameters",
        ),
        (
            &[
                "--refine-direct",
                "rescore",
                "--refine-scoring",
                "ferrum-s2",
                "--ferrum-s2-parameters",
                "unused",
            ],
            "requires --ferrum-features and --ferrum-s2-parameters",
        ),
        (
            &[
                "--refine-direct",
                "minimize",
                "--refine-scoring",
                "ferrum-s0",
                "--parquet-dir",
                "unused",
            ],
            "mixed-profile --parquet-dir supports only",
        ),
    ] {
        let o = dock_ferrum("1stp", &dir, args);
        assert_eq!(o.status.code(), Some(2));
        assert!(
            String::from_utf8_lossy(&o.stderr).contains(why),
            "{}",
            String::from_utf8_lossy(&o.stderr)
        );
        assert!(!dir.exists());
    }
}

#[test]
#[ignore = "requires an authorized CUDA device"]
fn live_ferrum_s0_dock_writes_direct_host_mc_results() {
    let dir = temp_dir("ferrum-s0-cuda");
    let receptor = complex_file("1stp", "receptor.fdmol");
    let ligand = complex_file("1stp", "ligand.fdmol");
    let bounds = complex_file("1stp", "box.json");
    let output = bin(&[
        "dock",
        "--backend",
        "cuda",
        "--scoring",
        "ferrum-s0",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--box-json",
        bounds.to_str().unwrap(),
        "--out-dir",
        dir.to_str().unwrap(),
        "--seed",
        "42",
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "2",
        "--local-evals",
        "32",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert_manifest_artifacts_match_disk(&dir, &manifest);
    let mut fields =
        into_object(Parser::new(&manifest).parse_document().unwrap(), "manifest").unwrap();
    for (key, expected) in [
        ("backend", "cuda"),
        ("scoring", "ferrum-s0"),
        ("mode", "direct"),
        ("execution", "host-mc"),
        ("optimizer", "opt00"),
    ] {
        assert_eq!(take_string(&mut fields, key).unwrap(), expected);
    }
    assert_eq!(take_number(&mut fields, "chains").unwrap(), 4.);
    assert_eq!(take_number(&mut fields, "mc_steps").unwrap(), 2.);
    assert!(take_number(&mut fields, "joint_evaluations").unwrap() > 0.);
    assert!(take_number(&mut fields, "replay_evaluations").unwrap() >= 4.);
    let scores = fs::read_to_string(dir.join("scores.tsv")).unwrap();
    let mut count = 0;
    for row in scores.lines().skip(1) {
        let fields: Vec<_> = row.split('\t').collect();
        let energy: Vec<f64> = fields[4..]
            .iter()
            .map(|v| v.parse::<f64>().unwrap())
            .collect();
        assert!((energy[0] + energy[1] - energy[2]).abs() < 1e-8);
        count += 1;
    }
    assert!(count > 0);
    let sdf = fs::read_to_string(dir.join("poses.sdf")).unwrap();
    assert_eq!(sdf.matches("$$$$").count(), count);
    fs::remove_dir_all(dir).unwrap();
}

const LEGACY_3PTB_RUN_ID: &str = "fd-c385f86c5e3f7069";

fn run_3ptb_search_budget(
    label: &str,
    exhaustiveness: &str,
    extra: &[&str],
) -> (PathBuf, Output, String) {
    let dir = temp_dir(label);
    let receptor = complex_file("3ptb", "receptor.fdmol");
    let ligand = complex_file("3ptb", "ligand.fdmol");
    let box_json = complex_file("3ptb", "box.json");
    let mut args = vec![
        "dock",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--box-json",
        box_json.to_str().unwrap(),
        "--out-dir",
        dir.to_str().unwrap(),
        "--seed",
        "42",
        "--exhaustiveness",
        exhaustiveness,
        "--mc-steps",
        "6",
        "--local-evals",
        "96",
        "--num-modes",
        "5",
        "--optimizer",
        "opt00",
        "--backend",
        "cpu",
        "--spacing",
        "0.5",
    ];
    args.extend_from_slice(extra);
    let output = bin(&args);
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap_or_default();
    (dir, output, manifest)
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
fn search_evaluation_budget_cpu_mc_is_opt_in_counted_and_identified() {
    let (legacy_dir, legacy, legacy_manifest) = run_3ptb_search_budget("seb-legacy", "4", &[]);
    assert!(legacy.status.success());
    assert!(legacy_manifest.contains(&format!("\"run_id\": \"{LEGACY_3PTB_RUN_ID}\"")));
    assert!(!legacy_manifest.contains("search_evaluation_budget"));
    assert!(!String::from_utf8_lossy(&legacy.stdout).contains("search_evaluation_budget"));
    let legacy_total = manifest_effort(&legacy_manifest, "total_evaluations");

    let (dir, output, manifest) =
        run_3ptb_search_budget("seb-low", "4", &["--search-evaluation-budget", "1000"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(manifest.contains("\"search_evaluation_budget\": 1000"));
    assert!(!manifest.contains(LEGACY_3PTB_RUN_ID));
    assert!(String::from_utf8_lossy(&output.stdout).contains("search_evaluation_budget = 1000"));
    let total = manifest_effort(&manifest, "total_evaluations");
    assert!(
        total <= 1000 && total < legacy_total,
        "{total} vs {legacy_total}"
    );

    // One evaluation per chain: exact work equals the budget and truncation is recorded.
    let (tiny_dir, tiny, tiny_manifest) =
        run_3ptb_search_budget("seb-tiny", "4", &["--search-evaluation-budget", "4"]);
    assert!(
        tiny.status.success(),
        "{}",
        String::from_utf8_lossy(&tiny.stderr)
    );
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
    let (refine_dir, refine, refine_manifest) = run_3ptb_search_budget(
        "seb-refine",
        "4",
        &[
            "--search-evaluation-budget",
            "40",
            "--refine-direct",
            "rescore",
        ],
    );
    assert!(
        refine.status.success(),
        "{}",
        String::from_utf8_lossy(&refine.stderr)
    );
    assert!(manifest_effort(&refine_manifest, "total_evaluations") <= 40);
    assert!(manifest_effort(&refine_manifest, "direct_refine_evaluations") > 0);

    for d in [legacy_dir, dir, tiny_dir, refine_dir] {
        fs::remove_dir_all(d).unwrap();
    }
}

#[test]
fn search_evaluation_budget_no_pose_publishes_work_without_rows() {
    let dir = temp_dir("seb-nopose-box");
    let receptor = complex_file("3ptb", "receptor.fdmol");
    let ligand = complex_file("3ptb", "ligand.fdmol");
    let output = bin(&[
        "dock",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--center",
        "0,0,0",
        "--size",
        "2,2,2",
        "--out-dir",
        dir.to_str().unwrap(),
        "--seed",
        "42",
        "--exhaustiveness",
        "1",
        "--mc-steps",
        "6",
        "--local-evals",
        "96",
        "--backend",
        "cpu",
        "--spacing",
        "0.5",
        "--search-evaluation-budget",
        "1",
    ]);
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
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn search_evaluation_budget_rejects_invalid_and_incompatible_requests() {
    let receptor = complex_file("3ptb", "receptor.fdmol");
    let ligand = complex_file("3ptb", "ligand.fdmol");
    let box_json = complex_file("3ptb", "box.json");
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
        let dir = temp_dir("seb-invalid");
        let mut args = vec![
            "dock",
            "--receptor",
            receptor.to_str().unwrap(),
            "--ligand",
            ligand.to_str().unwrap(),
            "--box-json",
            box_json.to_str().unwrap(),
            "--out-dir",
            dir.to_str().unwrap(),
            "--exhaustiveness",
            "8",
        ];
        args.extend_from_slice(extra);
        let output = bin(&args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{extra:?}: {stderr}");
        assert!(stderr.contains(needle), "{extra:?}: {stderr}");
        assert!(!dir.exists(), "{extra:?} wrote output");
    }
    // CUDA is rejected at parse time, before device discovery.
    let dir = temp_dir("seb-cuda");
    let output = bin(&[
        "dock",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--box-json",
        box_json.to_str().unwrap(),
        "--out-dir",
        dir.to_str().unwrap(),
        "--backend",
        "cuda",
        "--search-evaluation-budget",
        "99",
    ]);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("requires --backend cpu"));
    assert!(!dir.exists());
}
