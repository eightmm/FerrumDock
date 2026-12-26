//! The dock manifest `build` receipt, checked against a real CPU run.
#![cfg(target_os = "linux")]
#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[allow(dead_code)]
#[path = "../src/json_min.rs"]
mod json_min;
use json_min::{into_object, reject_unknown, take, take_string, Fields, Parser, Value};

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

fn take_object(fields: &mut Fields, key: &str) -> Fields {
    into_object(take(fields, key).unwrap(), key).unwrap()
}

fn is_lower_hex(value: &str) -> bool {
    value
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Docks the mini fixtures and returns the manifest text.
/// The environment is empty, so no `PATH`, Git or toolchain is available.
fn dock(binary: &Path, cwd: &Path, out: &str) -> String {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let result = Command::new(binary)
        .env_clear()
        .current_dir(cwd)
        .arg("dock")
        .arg("--receptor")
        .arg(fixtures.join("mini_receptor.fdmol"))
        .arg("--ligand")
        .arg(fixtures.join("rigid_ligand.fdmol"))
        .args(["--center", "4,0,0", "--size", "24,24,24"])
        .args([
            "--backend",
            "cpu",
            "--exhaustiveness",
            "1",
            "--mc-steps",
            "4",
        ])
        .args(["--local-evals", "48", "--num-modes", "1", "--out-dir", out])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    fs::read_to_string(cwd.join(out).join("manifest.json")).unwrap()
}

/// Parses the complete manifest and returns `(run_id, config_sha256, build)`.
fn checked_manifest(text: &str) -> (String, String, Fields) {
    let document = Parser::new(text).parse_document().unwrap();
    let mut manifest = into_object(document, "manifest").unwrap();
    let mut string = |key: &str| take_string(&mut manifest, key).unwrap();
    assert_eq!(string("schema_version"), "fd-dock-run-v1");
    assert_eq!(string("status"), "completed");
    let run_id = string("run_id");
    let mut configuration = take_object(&mut manifest, "configuration");
    assert_eq!(take_string(&mut configuration, "backend").unwrap(), "cpu");
    let config = take_string(&mut configuration, "config_sha256").unwrap();
    assert!(config.len() == 64 && is_lower_hex(&config), "{config}");
    assert_eq!(run_id, format!("fd-{}", &config[..16]));
    (run_id, config, take_object(&mut manifest, "build"))
}

/// The `build` member as written, for exact comparison between runs.
fn build_text(manifest: &str) -> &str {
    let block = manifest.split_once("\"build\": ").unwrap().1;
    &block[..=block.find('}').unwrap()]
}

const CRATES: [&str; 6] = [
    "fd-core",
    "fd-chem",
    "fd-scoring",
    "fd-optim",
    "fd-cli",
    "fd-cuda",
];

/// Inputs outside the six crates that the host binary embeds, in digest order.
const EXTERNAL_INPUTS: [&str; 4] = [
    "device/fd-cuda-kernels/src/ad4_abi.rs",
    "device/fd-cuda-kernels/src/neighbor_abi.rs",
    "device/fd-cuda-kernels/src/vina127_abi.rs",
    "kernels/rust-ptx/fd_cuda_kernels.ptx",
];

fn workspace_root() -> PathBuf {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    here.join("../..").canonicalize().unwrap()
}

fn walk(path: PathBuf, files: &mut Vec<PathBuf>) {
    if path.is_dir() {
        for entry in fs::read_dir(path).unwrap() {
            walk(entry.unwrap().path(), files);
        }
    } else if path.exists() {
        files.push(path);
    }
}

/// Recomputes `source_sha256` from the checkout, without the build script.
fn expected_source_sha256(root: &Path) -> String {
    let mut files = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml"]
        .map(|name| root.join(name))
        .to_vec();
    for name in CRATES {
        for input in ["Cargo.toml", "src", "data", "build.rs"] {
            walk(root.join("crates").join(name).join(input), &mut files);
        }
    }
    files.sort();
    files.extend(EXTERNAL_INPUTS.map(|name| root.join(name)));
    let lines: String = files
        .iter()
        .map(|file| {
            let digest = fd_chem::sha256_hex(&fs::read(file).unwrap());
            let relative = file.strip_prefix(root).unwrap();
            format!("{}:{digest}\n", relative.display())
        })
        .collect();
    fd_chem::sha256_hex(lines.as_bytes())
}

/// A new host module taken from outside the crates must join the receipt.
#[test]
fn every_external_host_module_is_a_receipt_input() {
    let root = workspace_root();
    let mut external = Vec::new();
    for name in CRATES {
        let mut files = Vec::new();
        let source = root.join("crates").join(name).join("src");
        walk(source.clone(), &mut files);
        files.retain(|file| file.extension().is_some_and(|ext| ext == "rs"));
        for file in files {
            let text = fs::read_to_string(&file).unwrap();
            let mut test_only = false;
            for line in text.lines().map(str::trim) {
                let path = line
                    .strip_prefix("#[path = \"")
                    .and_then(|rest| rest.strip_suffix("\"]"));
                if let Some(path) = path.filter(|_| !test_only) {
                    let module = file.parent().unwrap().join(path).canonicalize().unwrap();
                    if !module.starts_with(&source) {
                        let relative = module.strip_prefix(&root).unwrap();
                        external.push(relative.to_str().unwrap().to_owned());
                    }
                }
                // `#[cfg(test)]` applies through the attributes that follow it.
                test_only = line.starts_with("#[") && (test_only || line == "#[cfg(test)]");
            }
        }
    }
    external.sort();
    assert_eq!(external, EXTERNAL_INPUTS[..EXTERNAL_INPUTS.len() - 1]);
}

#[test]
fn cpu_dock_records_a_stable_portable_receipt_of_the_running_binary() {
    let scratch = Scratch::new("fd-build-receipt");
    let binary = Path::new(env!("CARGO_BIN_EXE_ferrumdock"));
    let first = dock(binary, &scratch.0, "first");
    let (run_id, config, mut receipt) = checked_manifest(&first);
    // A relocated copy run from another directory reports the same identities.
    let relocated = scratch.0.join("relocated");
    fs::create_dir(&relocated).unwrap();
    fs::copy(binary, relocated.join("fd")).unwrap();
    let second = dock(&relocated.join("fd"), &relocated, "second");
    let (second_run_id, second_config, _) = checked_manifest(&second);
    assert_eq!((second_run_id, second_config), (run_id, config));
    let build = build_text(&first);
    assert_eq!(build_text(&second), build);
    assert!(!build.contains('/'), "receipt holds a path: {build}");

    let mut string = |key: &str| take_string(&mut receipt, key).unwrap();
    assert_eq!(string("schema_version"), "fd-build-receipt-v1");
    // One-shot hash of the file on disk, against the streamed `/proc/self/exe`.
    assert_eq!(
        string("executable_sha256"),
        fd_chem::sha256_hex(&fs::read(binary).unwrap())
    );
    assert_eq!(
        string("source_sha256"),
        expected_source_sha256(&workspace_root())
    );
    for key in ["build_id", "rustc_vv_sha256", "numeric_flags_sha256"] {
        let digest = string(key);
        assert!(digest.len() == 64 && is_lower_hex(&digest), "{key}");
    }
    for key in ["rustc_release", "target", "profile"] {
        assert!(!string(key).is_empty(), "{key}");
    }
    let revision = take(&mut receipt, "source_revision").unwrap();
    match (option_env!("FD_BUILD_REVISION"), revision) {
        (None, Value::Null) => {}
        (Some(expected), Value::String(actual)) => assert_eq!(actual, expected),
        _ => panic!("source_revision must be exactly the supplied revision: {build}"),
    }
    match take(&mut receipt, "source_dirty").unwrap() {
        Value::Null => assert!(option_env!("FD_PACKAGE_DIRTY").is_none(), "{build}"),
        Value::Bool(_) => assert!(option_env!("FD_PACKAGE_DIRTY").is_some(), "{build}"),
        _ => panic!("source_dirty must be null or a boolean: {build}"),
    }
    match take(&mut receipt, "rustc_commit_hash").unwrap() {
        Value::Null => {}
        Value::String(hash) => assert!(!hash.is_empty() && is_lower_hex(&hash), "{build}"),
        _ => panic!("rustc_commit_hash must be null or a string: {build}"),
    }
    match take(&mut receipt, "llvm_version").unwrap() {
        Value::Null => {}
        Value::String(version) => assert!(!version.is_empty(), "{build}"),
        _ => panic!("llvm_version must be null or a string: {build}"),
    }
    reject_unknown(&receipt, "build receipt").unwrap();
}
