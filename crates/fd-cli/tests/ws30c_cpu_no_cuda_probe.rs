use std::path::{Path, PathBuf};
use std::process::Command;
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

#[test]
fn cpu_operations_do_not_load_cuda_under_glibc_loader_trace() {
    if !cfg!(target_os = "linux") {
        eprintln!("capability absent: LD_DEBUG=libs probe is Linux-only");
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
    if python.is_err() {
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
    for args in operations {
        let output = Command::new(binary())
            .env("LD_DEBUG", "libs")
            .env_remove("LD_DEBUG_OUTPUT")
            .args(&args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{:?}: {}",
            args,
            String::from_utf8_lossy(&output.stderr)
        );
        let loader = String::from_utf8_lossy(&output.stderr);
        assert!(
            loader.contains("find library="),
            "LD_DEBUG produced no loader trace: {:?}",
            args
        );
        assert!(
            !loader.contains("libcuda.so"),
            "CPU command attempted CUDA lookup: {:?}",
            args
        );
        assert!(
            !loader.contains("libcudart"),
            "CPU command loaded CUDA runtime: {:?}",
            args
        );
    }
}
