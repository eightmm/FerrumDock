use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fd_chem::{load_prepared_molecule, parse_ligand_pdbqt, sha256_hex};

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
