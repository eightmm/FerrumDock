use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let parent = std::env::temp_dir();
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        for attempt in 0..32 {
            let path = parent.join(format!(
                "ws30c-cpu-no-cuda-{}-{nonce}-{attempt}",
                std::process::id()
            ));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("cannot create isolated scratch directory: {error}"),
            }
        }
        panic!("could not allocate unique scratch directory")
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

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

    let scratch = Scratch::new();
    let directory = scratch.path();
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

    let input = directory.join("ligand.xyz");
    std::fs::write(
        &input,
        "9\nsource\nC 0 0 0\nC 1.5 0 0\nO 2 1 0\nN 2 -1 0\nH 1.6 -2 0\nS 3.8 -1 0\nC 4.4 0.5 0\nCl 6 0.5 0\nH -0.3 1 0\n",
    )
    .unwrap();
    trace_cpu(&["inspect-input", input.to_str().unwrap()]);

    // The adapter supplies the pinned synthetic fixture.
    let fixture_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let adapter = directory.join("adapter.sh");
    std::fs::write(
        &adapter,
        "set -eu\n/bin/cp \"$1/rigid_ligand.fdmol\" \"$3/molecule.fdmol\"\n/bin/cp \"$1/rigid_ligand.pdbqt\" \"$3/rigid_ligand.pdbqt\"\n",
    )
    .unwrap();
    let prepared = directory.join("prepared");
    trace_cpu(&[
        "prepare-input",
        "--input",
        input.to_str().unwrap(),
        "--role",
        "ligand",
        "--adapter-exe",
        "/bin/sh",
        "--adapter-version",
        "mock-1",
        "--adapter-arg",
        adapter.to_str().unwrap(),
        "--adapter-arg",
        fixture_root.to_str().unwrap(),
        "--out-dir",
        prepared.to_str().unwrap(),
    ]);

    use std::fmt::Write as _;
    let molecule = fd_chem::load_prepared_molecule(&prepared.join("molecule.fdmol")).unwrap();
    let mut ensemble = String::from(
        "fdensemble-v1\nrole=ligand\nstate_id=synthetic\nreference=rigid\nframe=synthetic-pocket\ncenter=0,0,0\nsize=10,10,10\nmember rigid molecule.fdmol synthetic\n",
    );
    for atom in &molecule.atoms {
        let serial = atom.raw.serial;
        writeln!(ensemble, "atom rigid a{serial} {serial}").unwrap();
    }
    let ensemble_path = prepared.join("ligand.fdensemble");
    std::fs::write(&ensemble_path, ensemble).unwrap();
    let generated = directory.join("conformers");
    trace_cpu(&[
        "conformers",
        "--ligand-ensemble",
        ensemble_path.to_str().unwrap(),
        "--out-dir",
        generated.to_str().unwrap(),
        "--count",
        "2",
        "--seed",
        "927",
    ]);
    let generated =
        fd_chem::ensemble::load_ligand_ensemble(&generated.join("ligand.fdensemble")).unwrap();
    assert_eq!(generated.reference_member_id, "rigid");
}
