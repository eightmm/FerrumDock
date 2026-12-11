//! Stable source fingerprint for native preparation cache identity.
//!
//! No git command, timestamp, absolute source path or new dependency is needed.
//! Cargo watches the actual input files and source directories, so dirty-tree
//! and same-package-version chemistry changes invalidate the cache as well.
#![forbid(unsafe_code)]

#[path = "../fd-chem/src/sha256.rs"]
mod sha256;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn collect(path: &Path, files: &mut Vec<PathBuf>) {
    println!("cargo:rerun-if-changed={}", path.display());
    let meta = fs::symlink_metadata(path).expect("read preparation fingerprint input metadata");
    assert!(
        !meta.file_type().is_symlink(),
        "unexpected symlink in build input"
    );
    if meta.is_dir() {
        for entry in fs::read_dir(path).expect("read preparation fingerprint directory") {
            collect(
                &entry.expect("read preparation fingerprint entry").path(),
                files,
            );
        }
    } else {
        assert!(
            meta.is_file(),
            "unexpected preparation fingerprint input type"
        );
        files.push(path.to_owned());
    }
}

fn main() {
    let here = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let root = here.join("../..").canonicalize().expect("workspace root");
    let mut files = Vec::new();
    for name in ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml"] {
        collect(&root.join(name), &mut files);
    }
    for name in [
        "fd-core",
        "fd-chem",
        "fd-scoring",
        "fd-optim",
        "fd-cli",
        "fd-cuda",
    ] {
        let krate = root.join("crates").join(name);
        collect(&krate.join("Cargo.toml"), &mut files);
        collect(&krate.join("src"), &mut files);
        for optional in ["data", "build.rs"] {
            let path = krate.join(optional);
            if path.exists() {
                collect(&path, &mut files);
            }
        }
    }
    files.sort();
    let mut material = String::from("fd-native-prep-build-v1\n");
    for file in files {
        let relative = file.strip_prefix(&root).expect("workspace-relative input");
        let bytes = fs::read(&file).expect("read preparation fingerprint input");
        let digest = sha256::sha256_hex(&bytes);
        material.push_str(&format!("{}:{}\n", relative.display(), digest));
    }
    // Cargo automatically reruns the script for changes in its target/profile
    // settings. Include them so different numerical builds are not mixed.
    for name in ["TARGET", "PROFILE", "OPT_LEVEL", "CARGO_CFG_TARGET_FEATURE"] {
        material.push_str(&format!("{name}={}\n", env::var(name).unwrap_or_default()));
    }
    let compiler = Command::new(env::var_os("RUSTC").expect("rustc path"))
        .arg("-vV")
        .output()
        .expect("query rustc version");
    assert!(compiler.status.success(), "cannot identify rustc");
    material.push_str(&String::from_utf8(compiler.stdout).expect("rustc version text"));
    println!(
        "cargo:rustc-env=FD_NATIVE_PREP_BUILD_ID={}",
        sha256::sha256_hex(material.as_bytes())
    );
}
