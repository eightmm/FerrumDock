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

/// Drops diagnostic/debug path remapping (`--remap-path-prefix[=| ]FROM=TO` and
/// `--remap-path-scope`) from Cargo's 0x1f-separated rustc flags, so packaging
/// that only relocates checkout/target paths keeps one identity. Codegen, cfg
/// and every other flag are kept verbatim; empty and unset are equivalent.
#[allow(dead_code)] // also compiled by the unit test in native_prep_cache.rs
pub(crate) fn identity_flags(encoded: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    let mut skip_value = false;
    for arg in encoded.split('\x1f') {
        if std::mem::take(&mut skip_value) || arg.is_empty() {
            continue;
        }
        let name = arg.split('=').next().unwrap_or(arg);
        if name == "--remap-path-prefix" || name == "--remap-path-scope" {
            skip_value = !arg.contains('=');
            continue;
        }
        kept.push(arg);
    }
    kept.join("\x1f")
}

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
    // Effective Cargo-provided rustc flags change generated numerics (e.g. opt-level,
    // target-cpu) without altering the settings above. Only a digest is recorded;
    // the raw flags are never emitted. Path remapping is ignored (see
    // `identity_flags`); other path-bearing flags remain literal configuration.
    let flags = identity_flags(&env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default());
    material.push_str(&format!(
        "rustflags_sha256={}\n",
        sha256::sha256_hex(flags.as_bytes())
    ));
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
