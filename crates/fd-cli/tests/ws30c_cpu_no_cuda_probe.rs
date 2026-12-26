use std::path::{Path, PathBuf};
use std::process::{Command, Output};

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_ferrumdock")
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes/3ptb")
        .join(name)
}

fn trace_cpu(args: &[&str]) -> Output {
    let output = Command::new(binary())
        .env("LD_DEBUG", "libs")
        .env_remove("LD_DEBUG_OUTPUT")
        .env("SLURM_CPUS_PER_TASK", "1")
        .env_remove("SLURM_CPUS_ON_NODE")
        .args(args)
        .output()
        .unwrap();
    let loader = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{args:?}: {loader}");
    assert!(
        loader.contains("find library="),
        "missing loader trace: {args:?}"
    );
    assert!(
        !loader.contains("libcuda.so") && !loader.contains("libcudart"),
        "CUDA library lookup: {args:?}"
    );
    output
}

#[test]
fn cpu_operations_do_not_load_cuda_under_glibc_loader_trace() {
    if !cfg!(all(target_os = "linux", target_env = "gnu")) {
        eprintln!("capability absent: LD_DEBUG=libs probe requires Linux/glibc");
        return;
    }
    let glibc = Command::new("getconf")
        .arg("GNU_LIBC_VERSION")
        .output()
        .ok()
        .filter(|result| result.status.success())
        .map(|result| String::from_utf8_lossy(&result.stdout).to_string());
    if glibc.is_none() {
        eprintln!("capability absent: glibc getconf probe unavailable");
        return;
    }
    let python = Command::new("python3").arg("--version").output();
    if !python.is_ok_and(|output| output.status.success()) {
        eprintln!("capability absent: python3 positive-control helper unavailable");
        return;
    }

    let positive = Command::new("python3")
        .env("LD_DEBUG", "libs")
        .env_remove("LD_DEBUG_OUTPUT")
        .args([
            "-c",
            "import ctypes\ntry: ctypes.CDLL('libcuda.so.1')\nexcept OSError: pass",
        ])
        .output()
        .unwrap();
    assert!(positive.status.success());
    let trace = String::from_utf8_lossy(&positive.stderr);
    assert!(
        trace.contains("libcuda.so.1"),
        "positive control did not observe lookup: {trace}"
    );

    let scratch = Scratch::new("ws30c-cpu-no-cuda");
    let directory = scratch.0.as_path();
    let receptor = fixture("receptor.fdmol");
    let ligand = fixture("ligand.fdmol");
    let box_json = fixture("box.json");
    let manifest = directory.join("screen.json");
    let manifest_json = format!(
        r#"{{"tasks":[{{"task_id":"cpu-probe","receptor":"{}","ligand":"{}","box_json":"{}","seed":17}}]}}"#,
        receptor.display(),
        ligand.display(),
        box_json.display()
    );
    std::fs::write(&manifest, manifest_json).unwrap();

    let mut operations = vec![
        vec!["--help".to_owned()],
        vec!["--version".to_owned()],
        vec!["status".to_owned()],
    ];
    operations.push(vec![
        "score-complex".into(),
        "--receptor".into(),
        receptor.display().to_string(),
        "--ligand".into(),
        ligand.display().to_string(),
        "--backend".into(),
        "cpu".into(),
    ]);
    operations.push(vec![
        "minimize".into(),
        "--receptor".into(),
        receptor.display().to_string(),
        "--ligand".into(),
        ligand.display().to_string(),
        "--box-json".into(),
        box_json.display().to_string(),
        "--out-dir".into(),
        directory.join("minimize").display().to_string(),
        "--backend".into(),
        "cpu".into(),
        "--local-evals".into(),
        "4".into(),
    ]);
    operations.push(vec![
        "dock".into(),
        "--receptor".into(),
        receptor.display().to_string(),
        "--ligand".into(),
        ligand.display().to_string(),
        "--box-json".into(),
        box_json.display().to_string(),
        "--out-dir".into(),
        directory.join("dock").display().to_string(),
        "--backend".into(),
        "cpu".into(),
        "--exhaustiveness".into(),
        "1".into(),
        "--mc-steps".into(),
        "1".into(),
        "--local-evals".into(),
        "4".into(),
        "--num-modes".into(),
        "1".into(),
        "--cpu-threads".into(),
        "1".into(),
    ]);
    operations.push(vec![
        "screen".into(),
        "--manifest".into(),
        manifest.display().to_string(),
        "--out-dir".into(),
        directory.join("screen").display().to_string(),
        "--backend".into(),
        "cpu".into(),
        "--exhaustiveness".into(),
        "1".into(),
        "--mc-steps".into(),
        "1".into(),
        "--local-evals".into(),
        "4".into(),
        "--num-modes".into(),
        "1".into(),
        "--cpu-threads".into(),
        "1".into(),
    ]);
    for args in &operations {
        trace_cpu(&args.iter().map(String::as_str).collect::<Vec<_>>());
    }

    let doctor = trace_cpu(&["doctor", "--backend", "cpu", "--json"]);
    let report = String::from_utf8(doctor.stdout).unwrap();
    assert!(report.contains(r#""cpu_threads":1,"cpu_threads_source":"slurm-cpus-per-task""#));
    let doctor = trace_cpu(&["doctor", "--backend", "cpu"]);
    let report = String::from_utf8(doctor.stdout).unwrap();
    assert!(report.contains("CPU threads 1 (slurm-cpus-per-task)"));

    let preview = directory.join("preview");
    trace_cpu(&[
        "dock",
        "--backend",
        "cpu",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--center",
        "-1.8555,14.366,16.748",
        "--size",
        "20,20,20",
        "--seed",
        "42",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "2",
        "--local-evals",
        "48",
        "--spacing",
        "1",
        "--num-modes",
        "2",
        "--out-dir",
        directory.join("dock-parquet").to_str().unwrap(),
        "--parquet-dir",
        preview.to_str().unwrap(),
    ]);
    let poses = std::fs::File::open(preview.join("chunks/000000/poses.parquet")).unwrap();
    let reader =
        parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(poses).unwrap();
    assert!(reader.metadata().file_metadata().num_rows() > 0);
    trace_cpu(&["inspect-results", preview.to_str().unwrap()]);
    trace_cpu(&["validate-results", preview.to_str().unwrap()]);
    for (suffix, signature) in [("tsv", "pose_id\ttask_id"), ("sdf", "<FERRUMDOCK_POSE_ID>")] {
        let dest = directory.join(format!("top.{suffix}"));
        trace_cpu(&[
            "export",
            preview.to_str().unwrap(),
            "--out",
            dest.to_str().unwrap(),
            "--top-k",
            "1",
        ]);
        let exported = std::fs::read_to_string(dest).unwrap();
        assert!(exported.contains(signature) && exported.lines().count() > 1);
    }

    for name in ["ligand.fdmol", "ligand.pdbqt"] {
        std::fs::copy(fixture(name), directory.join(name)).unwrap();
    }
    let list = directory.join("ligands.txt");
    std::fs::write(&list, "ligand.fdmol\n").unwrap();
    let library = directory.join("library");
    let dir = library.to_str().unwrap();
    trace_cpu(&[
        "prepared-library",
        "build",
        "--fdmol-list",
        list.to_str().unwrap(),
        "--out",
        dir,
    ]);
    trace_cpu(&["prepared-library", "inspect", dir, "--row", "0"]);
    trace_cpu(&["prepared-library", "verify", dir]);
}
