//! Host build provenance of a dock run manifest. It identifies the binary, not
//! the request: nothing here enters `config_sha256` or `run_id`.

use std::fmt::Write as _;
use std::fs::File;
use std::sync::OnceLock;

use fd_optim::cache::sha256_reader;

use super::json_escape;

const SCHEMA: &str = "fd-build-receipt-v1";

/// `None` is unknown and serializes as `null`.
pub(super) struct BuildReceipt {
    build_id: &'static str,
    source_sha256: &'static str,
    source_revision: Option<&'static str>,
    source_dirty: Option<bool>,
    rustc_release: &'static str,
    rustc_commit_hash: Option<&'static str>,
    rustc_vv_sha256: &'static str,
    llvm_version: Option<&'static str>,
    target: &'static str,
    profile: &'static str,
    numeric_flags_sha256: &'static str,
    executable_sha256: Option<&'static str>,
}

fn known(value: &'static str) -> Option<&'static str> {
    Some(value).filter(|value| !value.is_empty())
}

fn file_sha256(path: &str) -> Option<String> {
    let digest = File::open(path).and_then(sha256_reader).ok()?;
    Some(digest.to_string())
}

/// Digest of the running image, read once per process; unknown without `/proc`.
/// `/proc/self/exe` is the file the kernel executed even if its path was since
/// replaced. That is this binary only when it is invoked directly: under an
/// explicit loader (`ld-linux-x86-64.so.2 ferrumdock`) it is the loader.
fn executable_sha256() -> Option<&'static str> {
    static DIGEST: OnceLock<Option<String>> = OnceLock::new();
    DIGEST
        .get_or_init(|| file_sha256("/proc/self/exe"))
        .as_deref()
}

impl BuildReceipt {
    pub(super) fn current() -> Self {
        Self {
            build_id: env!("FD_RECEIPT_BUILD_ID"),
            source_sha256: env!("FD_RECEIPT_SOURCE_SHA256"),
            source_revision: known(env!("FD_RECEIPT_SOURCE_REVISION")),
            source_dirty: known(env!("FD_RECEIPT_SOURCE_DIRTY")).map(|dirty| dirty == "true"),
            rustc_release: env!("FD_RECEIPT_RUSTC_RELEASE"),
            rustc_commit_hash: known(env!("FD_RECEIPT_RUSTC_COMMIT_HASH")),
            rustc_vv_sha256: env!("FD_RECEIPT_RUSTC_VV_SHA256"),
            llvm_version: known(env!("FD_RECEIPT_LLVM")),
            target: env!("FD_RECEIPT_TARGET"),
            profile: env!("FD_RECEIPT_PROFILE"),
            numeric_flags_sha256: env!("FD_RECEIPT_NUMERIC_FLAGS_SHA256"),
            executable_sha256: executable_sha256(),
        }
    }

    /// Appends the `build` member, including its trailing comma.
    pub(super) fn write_json(&self, out: &mut String) {
        let optional = |value: Option<&str>| value.map_or_else(|| "null".to_owned(), json_escape);
        let dirty = self
            .source_dirty
            .map_or_else(|| "null".to_owned(), |dirty| dirty.to_string());
        let fields = [
            ("schema_version", json_escape(SCHEMA)),
            ("build_id", json_escape(self.build_id)),
            ("source_sha256", json_escape(self.source_sha256)),
            ("source_revision", optional(self.source_revision)),
            ("source_dirty", dirty),
            ("rustc_release", json_escape(self.rustc_release)),
            ("rustc_commit_hash", optional(self.rustc_commit_hash)),
            ("rustc_vv_sha256", json_escape(self.rustc_vv_sha256)),
            ("llvm_version", optional(self.llvm_version)),
            ("target", json_escape(self.target)),
            ("profile", json_escape(self.profile)),
            (
                "numeric_flags_sha256",
                json_escape(self.numeric_flags_sha256),
            ),
            ("executable_sha256", optional(self.executable_sha256)),
        ];
        let body = fields
            .map(|(name, value)| format!("    \"{name}\": {value}"))
            .join(",\n");
        let _ = writeln!(out, "  \"build\": {{\n{body}\n  }},");
    }
}

#[cfg(test)]
#[allow(dead_code, clippy::all)]
#[path = "../../build.rs"]
mod build_script;

#[cfg(test)]
mod tests {
    #[test]
    fn rustflag_identity_ignores_only_path_remapping() {
        let id = super::build_script::identity_flags;
        let package = |root: &str, target: &str| {
            [
                "-C",
                "opt-level=3",
                "--remap-path-prefix",
                &format!("{root}=/ferrumdock"),
                "--remap-path-prefix",
                &format!("{target}=/ferrumdock-target"),
            ]
            .join("\x1f")
        };
        assert_eq!(id(&package("/a", "/t1")), id(&package("/b/c", "/t2")));
        assert_eq!(id(&package("/a", "/t1")), "-C\x1fopt-level=3");
        assert_eq!(id(""), id("--remap-path-prefix=/x=/y"));
        assert_eq!(
            id("--remap-path-prefix=/x=/y\x1f-Copt-level=1"),
            "-Copt-level=1"
        );
        assert_ne!(id("-C\x1fopt-level=1"), id(&package("/a", "/t1")));
        assert_ne!(id("-Ctarget-cpu=native"), id(""));

        // Operands of other options are kept, however they are spelled.
        let join = |args: &[&str]| args.join("\x1f");
        for args in [
            &["-L", "--remap-path-prefix", "-Copt-level=1"][..],
            &["-L", "--remap-path-scope", "-Copt-level=2"],
            &["-L", "--remap-path-prefix=/a=/b", "-Copt-level=1"],
            &["--cfg", "--remap-path-prefix", "-Copt-level=1"],
            &["-gL", "--remap-path-scope", "-Copt-level=1"],
            &["--g", "-L", "--remap-path-prefix", "-Copt-level=1"],
            &["-L", "-L", "-L", "--remap-path-prefix", "-g"],
            &["-L", "--", "-L", "--remap-path-scope", "-g"],
            &["--", "--remap-path-prefix", "/a=/b"],
            &["@args", "--remap-path-prefix=/a=/b"],
            &["-L", "@args", "--remap-path-prefix=/a=/b"],
            &["--remap-path-prefix", "@args", "--remap-path-scope=all"],
        ] {
            assert_eq!(id(&join(args)), join(args), "{args:?}");
        }
        // Genuine remapping is still dropped after self-contained arguments.
        for prior in [
            &["-g"][..],
            &["-O"],
            &["--test"],
            &["-Copt-level=1"],
            &["--cfg=x"],
            &["-L", "--remap-path-prefix"],
            &["-L", "--"],
            &["-Lv"],
            &["--g"],
            &["--O"],
            &["--v"],
            &["--h"],
            &["--V"],
        ] {
            for remap in [
                &["--remap-path-prefix", "/a=/b"][..],
                &["--remap-path-prefix=/a=/b"],
                &["--remap-path-scope", "all"],
                &["--remap-path-scope=all"],
            ] {
                let args = [prior, remap].concat();
                assert_eq!(id(&join(&args)), join(prior), "{args:?}");
            }
        }
    }

    use super::*;

    #[test]
    fn supplied_source_identity_is_validated() {
        let check = super::build_script::check_source_identity;
        let sha1 = "0123456789abcdef0123456789abcdef01234567";
        let sha256 = "a".repeat(64);
        for (revision, dirty) in [
            (None, None),
            (Some(sha1), None),
            (Some(sha1), Some("true")),
            (Some(sha256.as_str()), Some("false")),
        ] {
            assert_eq!(check(revision, dirty), Ok(()), "{revision:?} {dirty:?}");
        }
        let uppercase = sha1.to_uppercase();
        let padded = format!("{sha1}\n");
        for revision in ["", "unknown", "e8164c6", &uppercase, &padded] {
            assert!(check(Some(revision), None).is_err(), "{revision:?}");
        }
        for (revision, dirty) in [(None, "false"), (Some(sha1), ""), (Some(sha1), "1")] {
            assert!(
                check(revision, Some(dirty)).is_err(),
                "{revision:?} {dirty:?}"
            );
        }
    }

    #[test]
    fn same_release_compilers_have_distinct_receipts() {
        let verbose = |commit: &str, host: &str| {
            format!(
                "rustc 1.100.1\nbinary: rustc\ncommit-hash: {commit}\n\
                 commit-date: unknown\nhost: {host}\nrelease: 1.100.1\nLLVM version: 23.1.5\n"
            )
        };
        let sha1 = "0123456789abcdef0123456789abcdef01234567";
        let other = sha1.replace('0', "f");
        let gnu = "x86_64-unknown-linux-gnu";
        // The last pair differs only outside every separately recorded field.
        let texts = [
            (verbose(sha1, gnu), sha1),
            (verbose(&other, gnu), other.as_str()),
            (verbose("unknown", gnu), ""),
            (verbose("unknown", "x86_64-unknown-linux-musl"), ""),
        ];
        let mut digests = std::collections::BTreeSet::new();
        let mut build_ids = std::collections::BTreeSet::new();
        for (text, commit) in &texts {
            let receipt = super::build_script::compiler_receipt(text);
            let [release, commit_hash, digest, llvm] = &receipt;
            assert_eq!(release, &("RUSTC_RELEASE", "1.100.1".to_owned()));
            assert_eq!(commit_hash, &("RUSTC_COMMIT_HASH", (*commit).to_owned()));
            assert_eq!(llvm, &("LLVM", "23.1.5".to_owned()));
            assert_eq!(digest.0, "RUSTC_VV_SHA256");
            assert_eq!(digest.1, fd_chem::sha256_hex(text.as_bytes()));
            digests.insert(digest.1.clone());
            build_ids.insert(super::build_script::receipt_build_id(&receipt));
        }
        assert_eq!((digests.len(), build_ids.len()), (texts.len(), texts.len()));
    }

    #[test]
    fn embedded_build_id_binds_the_embedded_compiler_digest() {
        let receipt = BuildReceipt::current();
        // Entry names and order follow the build script's `main`.
        let id = |rustc_vv_sha256: &str| {
            super::build_script::receipt_build_id(
                &[
                    ("SOURCE_SHA256", receipt.source_sha256),
                    ("TARGET", receipt.target),
                    ("PROFILE", receipt.profile),
                    ("NUMERIC_FLAGS_SHA256", receipt.numeric_flags_sha256),
                    ("RUSTC_RELEASE", receipt.rustc_release),
                    (
                        "RUSTC_COMMIT_HASH",
                        receipt.rustc_commit_hash.unwrap_or_default(),
                    ),
                    ("RUSTC_VV_SHA256", rustc_vv_sha256),
                    ("LLVM", receipt.llvm_version.unwrap_or_default()),
                ]
                .map(|(name, value)| (name, value.to_owned())),
            )
        };
        assert_eq!(id(receipt.rustc_vv_sha256), receipt.build_id);
        assert_ne!(id(&"0".repeat(64)), receipt.build_id);
    }

    #[test]
    fn build_id_ignores_packager_labels_only() {
        let id = |name: &'static str, value: &str| {
            super::build_script::receipt_build_id(&[(name, value.to_owned())])
        };
        for label in ["SOURCE_REVISION", "SOURCE_DIRTY"] {
            assert_eq!(id(label, "a"), id(label, "b"), "{label}");
        }
        assert_ne!(id("SOURCE_SHA256", "a"), id("SOURCE_SHA256", "b"));
    }

    #[test]
    fn unknown_identity_is_null() {
        let mut receipt = BuildReceipt::current();
        receipt.source_revision = None;
        receipt.source_dirty = None;
        receipt.rustc_commit_hash = None;
        receipt.llvm_version = None;
        assert_eq!(file_sha256("/nonexistent/self/exe"), None);
        receipt.executable_sha256 = None;
        let mut json = String::new();
        receipt.write_json(&mut json);
        for name in [
            "source_revision",
            "source_dirty",
            "rustc_commit_hash",
            "llvm_version",
            "executable_sha256",
        ] {
            assert!(json.contains(&format!("\"{name}\": null")), "{json}");
        }

        receipt.source_revision = Some("0123456789abcdef0123456789abcdef01234567");
        receipt.source_dirty = Some(false);
        json.clear();
        receipt.write_json(&mut json);
        assert!(json.contains("\"source_revision\": \"0123456789abcdef"));
        assert!(json.contains("\"source_dirty\": false"));
    }
}
