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

    // Fixed-seed determinism across pose files and scores table.
    let pdbqt_a = fs::read_to_string(dir_a.join("poses.pdbqt")).unwrap();
    let pdbqt_b = fs::read_to_string(dir_b.join("poses.pdbqt")).unwrap();
    assert_eq!(pdbqt_a, pdbqt_b);

    let sdf_a = fs::read_to_string(dir_a.join("poses.sdf")).unwrap();
    let sdf_b = fs::read_to_string(dir_b.join("poses.sdf")).unwrap();
    assert_eq!(sdf_a, sdf_b);

    let tsv_a = fs::read_to_string(dir_a.join("scores.tsv")).unwrap();
    let tsv_b = fs::read_to_string(dir_b.join("scores.tsv")).unwrap();
    assert_eq!(tsv_a, tsv_b);

    let manifest_a = fs::read_to_string(dir_a.join("manifest.json")).unwrap();
    assert!(manifest_a.contains("\"schema_version\": \"fd-dock-run-v1\""));
    assert!(manifest_a.contains("\"status\": \"completed\""));
    assert!(manifest_a.contains("\"exit_code\": 0"));
    assert!(manifest_a.contains("\"backend\": \"cpu\""));
    assert!(manifest_a.contains("\"optimizer\": \"opt00\""));
    assert!(manifest_a.contains("\"seed\": 42"));
    assert!(manifest_a.contains(
        "\"pdbqt_sha256\": \"b9d4a18532748c5bf061fb6d01a33a10ece8416636f31a9df0b669d246f1b297\""
    ));
    assert!(manifest_a.contains("\"pdbqt_sha256\": \"31f336a8d3458bc766e9d9b3e1a75fcbbe079f101c6022dd471ba308d1c53d86\"")
        || manifest_a.contains("\"pdbqt_sha256\": \"f267a051be815192071562817bb3e49659f96d3fed12a1be05e0b7601b7a91de\""));
    assert_manifest_artifacts_match_disk(&dir_a, &manifest_a);

    // Overwrite protection check.
    let no_overwrite = run_3ptb(&dir_a);
    assert_eq!(no_overwrite.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&no_overwrite.stderr).contains("--overwrite"));

    // Verify exact atom identity preservation in PDBQT MODEL 1 and crystal heavy-atom RMSD.
    let prepared_lig = load_prepared_molecule(&ligand).unwrap();
    let first_model_end = pdbqt_a.find("ENDMDL\n").unwrap();
    let first_model_body: String = pdbqt_a[..first_model_end]
        .lines()
        .filter(|l| !l.starts_with("MODEL "))
        .flat_map(|l| [l, "\n"])
        .collect();
    let parsed_pose = parse_ligand_pdbqt(&first_model_body).unwrap();
    assert_eq!(parsed_pose.atoms.len(), prepared_lig.atoms.len());
    assert_eq!(parsed_pose.torsdof, 1);
    assert_eq!(parsed_pose.branches, prepared_lig.branches);
    for (orig, out_atom) in prepared_lig.atoms.iter().zip(&parsed_pose.atoms) {
        assert_eq!(orig.raw.serial, out_atom.serial);
        assert_eq!(orig.raw.atom_name, out_atom.atom_name);
        assert_eq!(orig.raw.ad_type, out_atom.ad_type);
        assert_eq!(orig.raw.partial_charge, out_atom.partial_charge);
    }

    let crystal_heavy = load_crystal_heavy_coords("3ptb");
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
    assert!(
        crystal_rmsd.is_finite() && crystal_rmsd < 15.0,
        "rmsd={crystal_rmsd}"
    );

    // Verify SDF V2000 structure and tags.
    assert!(sdf_a.contains(" 12 12  0  0  0  0  0  0  0  0999 V2000\n"));
    assert!(sdf_a.contains(
        ">  <FERRUMDOCK_ATOM_SERIAL_MAP>\n1:1,2:2,3:3,4:4,5:5,6:6,7:7,8:8,9:9,10:10,11:11,12:12\n"
    ));
    assert!(sdf_a.contains(">  <FERRUMDOCK_REPORTED_SCORE>\n"));

    // Verify scores.tsv finite values and scoring identity.
    let mut tsv_lines = tsv_a.lines();
    let header = tsv_lines.next().unwrap();
    assert!(header.starts_with("rank\tcandidate_id\t"));
    let row: Vec<&str> = tsv_lines.next().unwrap().split('\t').collect();
    assert_eq!(row[0], "1");
    let reported: f64 = row[4].parse().unwrap();
    let inter: f64 = row[5].parse().unwrap();
    let intra: f64 = row[6].parse().unwrap();
    let intra_ref: f64 = row[7].parse().unwrap();
    let box_pen: f64 = row[8].parse().unwrap();
    assert!(
        reported.is_finite() && reported < 0.0,
        "reported={reported}"
    );
    assert!(box_pen <= 1e-4, "box_pen={box_pen}");
    let expected_reported =
        (inter + intra - intra_ref) / (1.0 + 0.05846 * prepared_lig.vina_effective_torsions);
    assert!(
        (reported - expected_reported).abs() < 1e-5,
        "reported={reported} vs expected={expected_reported}"
    );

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

    let manifest_text = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(manifest_text.contains("\"optimizer\": \"opt01\""));
    assert!(manifest_text.contains("\"active_torsion_count\": 16"));
    assert_manifest_artifacts_match_disk(&dir, &manifest_text);

    let pdbqt_text = fs::read_to_string(dir.join("poses.pdbqt")).unwrap();
    let first_model_end = pdbqt_text.find("ENDMDL\n").unwrap();
    let first_model_body: String = pdbqt_text[..first_model_end]
        .lines()
        .filter(|l| !l.starts_with("MODEL "))
        .flat_map(|l| [l, "\n"])
        .collect();
    let parsed_pose = parse_ligand_pdbqt(&first_model_body).unwrap();
    assert_eq!(parsed_pose.atoms.len(), 39);
    assert_eq!(parsed_pose.branches.len(), 16);

    let sdf_text = fs::read_to_string(dir.join("poses.sdf")).unwrap();
    assert!(sdf_text.contains(" 39 40  0  0  0  0  0  0  0  0999 V2000\n"));

    let crystal_heavy = load_crystal_heavy_coords("10gs");
    let prepared_lig = load_prepared_molecule(&ligand).unwrap();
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
    let rmsd = rmsd_heavy(&crystal_heavy, &docked_heavy);
    assert!(rmsd.is_finite() && rmsd < 25.0, "10gs rmsd={rmsd}");

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn dock_cuda_backend_fails_explicitly_and_tiny_box_reports_no_valid_pose() {
    let dir_cuda = temp_dir("cuda-reject");
    let receptor = complex_file("3ptb", "receptor.fdmol");
    let ligand = complex_file("3ptb", "ligand.fdmol");

    let cuda_out = bin(&[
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
        dir_cuda.to_str().unwrap(),
        "--backend",
        "cuda",
    ]);
    assert_eq!(cuda_out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&cuda_out.stderr).contains("not implemented"));
    assert!(!dir_cuda.exists());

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
