//! Stable source fingerprint for native preparation cache identity and the
//! dock manifest build receipt.
//!
//! No git command, timestamp, absolute source path or new dependency is needed.
//! Cargo watches the actual input files and source directories, so dirty-tree
//! and same-package-version chemistry changes invalidate the cache as well.
#![forbid(unsafe_code)]

#[path = "../fd-core/src/sha256.rs"]
mod sha256;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Drops diagnostic/debug path remapping (`--remap-path-prefix[=| ]FROM=TO` and
/// `--remap-path-scope`) from Cargo's 0x1f-separated rustc flags, so packaging
/// that only relocates checkout/target paths keeps one identity. Codegen, cfg
/// and every other flag are kept verbatim; empty and unset are equivalent.
///
/// An operand of another option is kept even when spelled like a remap flag.
/// Options not listed as operand-free are assumed to take one, and everything
/// from `--` or an `@argfile` on is kept: ambiguity must split identities,
/// never merge them. An `@argfile` and the arguments after it are kept literally;
/// the file's contents are not read.
#[allow(dead_code)] // also compiled by the unit test in native_prep_cache.rs
pub(crate) fn identity_flags(encoded: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    // rustc expands `@path` in any position, so it is never consumed as an operand.
    let literal = |value: &&str| !value.starts_with('@');
    let mut args = encoded.split('\x1f').peekable();
    while let Some(arg) = args.next() {
        if arg == "--" || arg.starts_with('@') {
            kept.push(arg);
            kept.extend(args.by_ref());
            break;
        }
        let name = arg.split('=').next().unwrap_or(arg);
        if name == "--remap-path-prefix" || name == "--remap-path-scope" {
            // A split value is dropped with its option, unless it is an argfile.
            if name != arg || args.next_if(literal).is_some() || args.peek().is_none() {
                continue;
            }
        }
        if arg.is_empty() {
            continue;
        }
        kept.push(arg);
        let takes_next = if let Some(long) = arg.strip_prefix("--") {
            // rustc also accepts its operand-free short flags as `--g`, `--O`, ...
            let flag = matches!(long, "help" | "test" | "verbose" | "version")
                || matches!(long, "g" | "h" | "O" | "v" | "V");
            !long.contains('=') && !flag
        } else if let Some(short) = arg.strip_prefix('-') {
            // Short flags cluster; a last-position option takes the next argument.
            short
                .trim_start_matches(['g', 'h', 'O', 'v', 'V'])
                .chars()
                .count()
                == 1
        } else {
            false
        };
        if takes_next {
            kept.extend(args.next_if(literal));
        }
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

/// Checks package-supplied source identity for the manifest build receipt.
/// Unset stays unknown; a supplied value must be a full lowercase Git object ID
/// and `true`/`false`, and a dirty flag needs a revision. Errors omit the value.
pub(crate) fn check_source_identity(
    revision: Option<&str>,
    dirty: Option<&str>,
) -> Result<(), &'static str> {
    if let Some(revision) = revision {
        let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
        if !matches!(revision.len(), 40 | 64) || !revision.bytes().all(hex) {
            return Err("FD_BUILD_REVISION must be 40 or 64 lowercase hex characters");
        }
    }
    match dirty {
        None => Ok(()),
        Some("true" | "false") if revision.is_some() => Ok(()),
        Some("true" | "false") => Err("FD_PACKAGE_DIRTY requires FD_BUILD_REVISION"),
        Some(_) => Err("FD_PACKAGE_DIRTY must be true or false"),
    }
}

/// Receipt entries for the compiler that built the binary, from its `rustc -vV`
/// text. The digest covers that text verbatim, so compilers sharing a release
/// string stay distinct. Fields rustc omits or calls `unknown` are empty.
pub(crate) fn compiler_receipt(verbose: &str) -> [(&'static str, String); 4] {
    let field = |key: &str| {
        let value = verbose.lines().find_map(|line| line.strip_prefix(key));
        value
            .filter(|value| *value != "unknown")
            .unwrap_or_default()
            .to_owned()
    };
    [
        ("RUSTC_RELEASE", field("release: ")),
        ("RUSTC_COMMIT_HASH", field("commit-hash: ")),
        ("RUSTC_VV_SHA256", sha256::sha256_hex(verbose.as_bytes())),
        ("LLVM", field("LLVM version: ")),
    ]
}

/// Receipt build ID. Revision and dirty are packager labels, so they are left
/// out: the ID binds the recorded content and settings only.
pub(crate) fn receipt_build_id(receipt: &[(&str, String)]) -> String {
    let mut identity = String::from("fd-build-receipt-v1\n");
    for (name, value) in receipt {
        if !matches!(*name, "SOURCE_REVISION" | "SOURCE_DIRTY") {
            identity.push_str(&format!("{name}={value}\n"));
        }
    }
    sha256::sha256_hex(identity.as_bytes())
}

fn supplied(name: &str) -> Option<String> {
    println!("cargo:rerun-if-env-changed={name}");
    match env::var(name) {
        Ok(value) => Some(value),
        Err(env::VarError::NotPresent) => None,
        Err(env::VarError::NotUnicode(_)) => panic!("{name} is not valid Unicode"),
    }
}

/// Device-crate files that `fd-cuda` compiles into the host binary by `#[path]`.
/// The receipt covers them; the preparation ID does not.
const HOST_ABI_MODULES: [&str; 2] = [
    "device/fd-cuda-kernels/src/ad4_abi.rs",
    "device/fd-cuda-kernels/src/neighbor_abi.rs",
];

/// Modules declared `#[cfg(test)]` whose own first line repeats that guard, so
/// rustc drops the whole file from every build without the `test` cfg.
pub(crate) const TEST_ONLY_SOURCES: [&str; 6] = [
    "crates/fd-chem/src/prepared_tests.rs",
    "crates/fd-chem/src/scoring_tests.rs",
    "crates/fd-chem/src/sidechains/tests.rs",
    "crates/fd-optim/src/mc_search/replica/steric/tests.rs",
    "crates/fd-optim/src/mc_search/replica/tests.rs",
    "crates/fd-optim/src/mc_search/restart/tests.rs",
];

/// Whether this build might compile `#[cfg(test)]` code. Any flag mentioning
/// `test` and any unread `@argfile` count: a false positive only splits identities.
pub(crate) fn test_cfg_possible(cargo_cfg_test: bool, flags: &str) -> bool {
    cargo_cfg_test || flags.contains("test") || flags.contains('@')
}

/// `path:sha256` lines for the receipt (every file) and for the preparation ID,
/// which omits a listed test-only file while its guard is in force.
pub(crate) fn source_digests(root: &Path, files: &[PathBuf], test_cfg: bool) -> (String, String) {
    let (mut receipt, mut preparation) = (String::new(), String::new());
    for file in files {
        let relative = file.strip_prefix(root).expect("workspace-relative input");
        let bytes = fs::read(file).expect("read preparation fingerprint input");
        let line = format!("{}:{}\n", relative.display(), sha256::sha256_hex(&bytes));
        let test_only = !test_cfg
            && TEST_ONLY_SOURCES
                .iter()
                .any(|path| relative == Path::new(path))
            && bytes.starts_with(b"#![cfg(test)]\n");
        if !test_only {
            preparation.push_str(&line);
        }
        receipt.push_str(&line);
    }
    (receipt, preparation)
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
    // Effective Cargo-provided rustc flags change generated numerics (e.g. opt-level,
    // target-cpu) without altering the settings below. Only a digest is recorded;
    // the raw flags are never emitted. Path remapping is ignored (see
    // `identity_flags`); other path-bearing flags remain literal configuration.
    let flags = identity_flags(&env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default());
    let test_cfg = test_cfg_possible(env::var_os("CARGO_CFG_TEST").is_some(), &flags);
    let (mut sources, preparation) = source_digests(&root, &files, test_cfg);
    let mut material = format!("fd-native-prep-build-v1\n{preparation}");
    let mut modules = Vec::new();
    for name in HOST_ABI_MODULES {
        collect(&root.join(name), &mut modules);
    }
    sources.push_str(&source_digests(&root, &modules, test_cfg).0);
    // The receipt also covers the embedded PTX; the preparation ID does not.
    let ptx = root.join("kernels/rust-ptx/fd_cuda_kernels.ptx");
    println!("cargo:rerun-if-changed={}", ptx.display());
    sources.push_str(&source_digests(&root, &[ptx], test_cfg).0);
    // Cargo automatically reruns the script for changes in its target/profile
    // settings. Include them so different numerical builds are not mixed.
    for name in ["TARGET", "PROFILE", "OPT_LEVEL", "CARGO_CFG_TARGET_FEATURE"] {
        material.push_str(&format!("{name}={}\n", env::var(name).unwrap_or_default()));
    }
    material.push_str(&format!(
        "rustflags_sha256={}\n",
        sha256::sha256_hex(flags.as_bytes())
    ));
    let compiler = Command::new(env::var_os("RUSTC").expect("rustc path"))
        .arg("-vV")
        .output()
        .expect("query rustc version");
    assert!(compiler.status.success(), "cannot identify rustc");
    let compiler = String::from_utf8(compiler.stdout).expect("rustc version text");
    material.push_str(&compiler);
    println!(
        "cargo:rustc-env=FD_NATIVE_PREP_BUILD_ID={}",
        sha256::sha256_hex(material.as_bytes())
    );

    // Manifest build receipt. Empty means unknown; no Git is consulted.
    let revision = supplied("FD_BUILD_REVISION");
    let dirty = supplied("FD_PACKAGE_DIRTY");
    if let Err(error) = check_source_identity(revision.as_deref(), dirty.as_deref()) {
        panic!("{error}");
    }
    let cargo = |name: &str| env::var(name).unwrap_or_else(|_| panic!("Cargo sets {name}"));
    // Only what Cargo tells this package's build script: not LTO, codegen-units or
    // another crate's profile override.
    let numeric_flags = format!(
        "opt_level={}\ntarget_feature={}\nrustflags={flags}",
        cargo("OPT_LEVEL"),
        env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default(),
    );
    let mut receipt = vec![
        ("SOURCE_SHA256", sha256::sha256_hex(sources.as_bytes())),
        ("SOURCE_REVISION", revision.unwrap_or_default()),
        ("SOURCE_DIRTY", dirty.unwrap_or_default()),
        ("TARGET", cargo("TARGET")),
        ("PROFILE", cargo("PROFILE")),
        (
            "NUMERIC_FLAGS_SHA256",
            sha256::sha256_hex(numeric_flags.as_bytes()),
        ),
    ];
    let compiler = compiler_receipt(&compiler);
    assert!(!compiler[0].1.is_empty(), "rustc release");
    receipt.extend(compiler);
    for (name, value) in &receipt {
        println!("cargo:rustc-env=FD_RECEIPT_{name}={value}");
    }
    println!(
        "cargo:rustc-env=FD_RECEIPT_BUILD_ID={}",
        receipt_build_id(&receipt)
    );
}
