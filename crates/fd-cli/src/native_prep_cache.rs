//! Content-addressed cache for native ligand/receptor preparation and the
//! shared no-clobber publication used by the native preparation commands.
//!
//! An entry is `<cache-dir>/<key>/{<kind>.pdbqt,<kind>.fdmol,preparation.json,
//! entry.json}`. The key hashes the schema/tool version, operation kind, raw
//! input digest, normalized options and a build-time preparation fingerprint.
//! Hits are re-verified (sidecar, file
//! digests and an in-memory `prepare_molecule` reload); a damaged entry is an
//! error, never silently recomputed or trusted.

use crate::prepare_input::open_nofollow;
use crate::CliError;
use fd_chem::sha256_hex;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const SCHEMA: &str = "native-prep-cache-v2";
const PREP_BUILD_ID: &str = env!("FD_NATIVE_PREP_BUILD_ID");
const REPORT_NAME: &str = "preparation.json";
const SIDECAR_NAME: &str = "entry.json";
const MAX_ENTRY_FILE_BYTES: u64 = 512 * 1024 * 1024;

fn exec(error: impl std::fmt::Display) -> CliError {
    CliError::execution(error)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Ligand,
    Receptor,
}

impl Kind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Kind::Ligand => "ligand",
            Kind::Receptor => "receptor",
        }
    }

    pub(crate) fn pdbqt_name(self) -> String {
        format!("{}.pdbqt", self.label())
    }

    pub(crate) fn fdmol_name(self) -> String {
        format!("{}.fdmol", self.label())
    }
}

/// Output of one native preparation, independent of where it is published.
#[derive(Clone)]
pub(crate) struct Bundle {
    pub pdbqt: String,
    pub fdmol: String,
    pub report: String,
}

pub(crate) struct Resolved {
    pub bundle: Bundle,
    pub cache_hit: bool,
    pub cache_key: Option<String>,
}

pub(crate) struct Cache {
    dir: PathBuf,
}

pub(crate) fn cache_key(kind: Kind, input_sha256: &str, normalized_options: &str) -> String {
    cache_key_for_build(kind, input_sha256, normalized_options, PREP_BUILD_ID)
}

fn cache_key_for_build(
    kind: Kind,
    input_sha256: &str,
    normalized_options: &str,
    build_id: &str,
) -> String {
    sha256_hex(
        format!(
            "{SCHEMA}\0{}\0{build_id}\0{}\0{input_sha256}\0{normalized_options}",
            env!("CARGO_PKG_VERSION"),
            kind.label()
        )
        .as_bytes(),
    )
}

fn sidecar_text(kind: Kind, key: &str, bundle: &Bundle) -> String {
    format!(
        "{{\n  \"schema\": \"{SCHEMA}\",\n  \"tool_version\": \"{}\",\n  \"preparation_build_id\": \"{PREP_BUILD_ID}\",\n  \"kind\": \"{}\",\n  \"key\": \"{key}\",\n  \"{}_sha256\": \"{}\",\n  \"{}_sha256\": \"{}\",\n  \"report_sha256\": \"{}\"\n}}\n",
        env!("CARGO_PKG_VERSION"),
        kind.label(),
        kind.pdbqt_name(),
        sha256_hex(bundle.pdbqt.as_bytes()),
        kind.fdmol_name(),
        sha256_hex(bundle.fdmol.as_bytes()),
        sha256_hex(bundle.report.as_bytes()),
    )
}

fn read_entry_file(path: &Path) -> Result<String, CliError> {
    let mut text = String::new();
    open_nofollow(path)
        .and_then(|f| {
            let meta = f.metadata()?;
            if !meta.is_file() {
                return Err(std::io::Error::other("not a regular file"));
            }
            f.take(MAX_ENTRY_FILE_BYTES + 1).read_to_string(&mut text)
        })
        .map_err(|e| exec(format!("cache entry {}: {e}", path.display())))?;
    if text.len() as u64 > MAX_ENTRY_FILE_BYTES {
        return Err(exec(format!("cache entry {} is too large", path.display())));
    }
    Ok(text)
}

fn is_real_dir(path: &Path) -> Result<bool, CliError> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_symlink() => Err(exec(format!(
            "{} is a symlink; refusing to use it as cache storage",
            path.display()
        ))),
        Ok(m) if m.is_dir() => Ok(true),
        Ok(_) => Err(exec(format!("{} is not a directory", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(exec(format!("{}: {e}", path.display()))),
    }
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| exec(format!("{}: {e}", path.display())))?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|e| exec(format!("{}: {e}", path.display())))
}

impl Cache {
    pub(crate) fn open(dir: &str) -> Result<Self, CliError> {
        let dir = PathBuf::from(dir);
        is_real_dir(&dir)?;
        Ok(Self { dir })
    }

    /// Verified entry for `key`, `None` if absent. Any inconsistency is an error.
    pub(crate) fn lookup(&self, kind: Kind, key: &str) -> Result<Option<Bundle>, CliError> {
        let entry = self.dir.join(key);
        if !is_real_dir(&self.dir)? || !is_real_dir(&entry)? {
            return Ok(None);
        }
        let corrupt = |why: &str| {
            exec(format!(
                "cache entry {} is corrupt ({why}); remove it or use another --cache-dir",
                entry.display()
            ))
        };
        let bundle = Bundle {
            pdbqt: read_entry_file(&entry.join(kind.pdbqt_name()))?,
            fdmol: read_entry_file(&entry.join(kind.fdmol_name()))?,
            report: read_entry_file(&entry.join(REPORT_NAME))?,
        };
        let sidecar = read_entry_file(&entry.join(SIDECAR_NAME))?;
        if sidecar != sidecar_text(kind, key, &bundle) {
            return Err(corrupt("metadata digest mismatch"));
        }
        let loaded = fd_chem::prepare_molecule(&bundle.fdmol, &bundle.pdbqt)
            .map_err(|e| corrupt(&e.to_string()))?;
        if loaded.provenance.input_sha256 != sha256_hex(bundle.pdbqt.as_bytes()) {
            return Err(corrupt("fdmol/pdbqt provenance mismatch"));
        }
        Ok(Some(bundle))
    }

    /// Publishes a new entry via a staged directory and no-clobber rename. A
    /// concurrent writer that wins the rename leaves an identical entry.
    pub(crate) fn store(&self, kind: Kind, key: &str, bundle: &Bundle) -> Result<(), CliError> {
        fs::create_dir_all(&self.dir).map_err(|e| exec(format!("{}: {e}", self.dir.display())))?;
        is_real_dir(&self.dir)?;
        let entry = self.dir.join(key);
        if is_real_dir(&entry)? {
            return Ok(());
        }
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let stage = self.dir.join(format!(
            ".stage-{}-{}-{nanos}",
            &key[..16],
            std::process::id()
        ));
        fs::create_dir(&stage).map_err(|e| exec(format!("{}: {e}", stage.display())))?;
        let result = (|| {
            write_new(&stage.join(kind.pdbqt_name()), bundle.pdbqt.as_bytes())?;
            write_new(&stage.join(kind.fdmol_name()), bundle.fdmol.as_bytes())?;
            write_new(&stage.join(REPORT_NAME), bundle.report.as_bytes())?;
            write_new(
                &stage.join(SIDECAR_NAME),
                sidecar_text(kind, key, bundle).as_bytes(),
            )
        })();
        let result = result.and_then(|()| match fs::rename(&stage, &entry) {
            Ok(()) => Ok(()),
            Err(_) if is_real_dir(&entry).unwrap_or(false) => Ok(()),
            Err(e) => Err(exec(format!("{}: {e}", entry.display()))),
        });
        if stage.exists() {
            let _ = fs::remove_dir_all(&stage);
        }
        result
    }
}

/// Cache lookup, falling back to `build`; the caller stores after all of its
/// inputs have been validated (see [`Cache::store`]).
pub(crate) fn resolve(
    cache: Option<&Cache>,
    kind: Kind,
    input_sha256: &str,
    normalized_options: &str,
    build: impl FnOnce() -> Result<Bundle, CliError>,
) -> Result<Resolved, CliError> {
    let Some(cache) = cache else {
        return Ok(Resolved {
            bundle: build()?,
            cache_hit: false,
            cache_key: None,
        });
    };
    let key = cache_key(kind, input_sha256, normalized_options);
    if let Some(bundle) = cache.lookup(kind, &key)? {
        return Ok(Resolved {
            bundle,
            cache_hit: true,
            cache_key: Some(key),
        });
    }
    Ok(Resolved {
        bundle: build()?,
        cache_hit: false,
        cache_key: Some(key),
    })
}

pub(crate) fn commit(
    cache: Option<&Cache>,
    kind: Kind,
    resolved: &Resolved,
) -> Result<(), CliError> {
    match (cache, &resolved.cache_key, resolved.cache_hit) {
        (Some(cache), Some(key), false) => cache.store(kind, key, &resolved.bundle),
        _ => Ok(()),
    }
}

/// Refuses existing targets unless `overwrite`, creates `out_dir`, writes the
/// files with `create_new` (rolling back on any failure) and runs `validate`.
pub(crate) fn publish(
    out_dir: &Path,
    files: &[(String, &[u8])],
    overwrite: bool,
    validate: impl FnOnce() -> Result<(), CliError>,
) -> Result<(), CliError> {
    if fs::symlink_metadata(out_dir).is_ok_and(|m| !m.is_dir()) {
        return Err(CliError::usage(format!(
            "{} exists and is not a directory",
            out_dir.display()
        )));
    }
    fs::create_dir_all(out_dir).map_err(|e| exec(format!("{}: {e}", out_dir.display())))?;
    let mut written: Vec<PathBuf> = Vec::new();
    let result = (|| {
        for (name, bytes) in files {
            let path = out_dir.join(name);
            if overwrite && fs::symlink_metadata(&path).is_ok() {
                fs::remove_file(&path).map_err(|e| exec(format!("{}: {e}", path.display())))?;
            }
            // Track only files we actually created. In particular, a failed
            // create_new must never put another writer's file on the rollback list.
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|e| exec(format!("{}: {e}", path.display())))?;
            written.push(path.clone());
            file.write_all(bytes)
                .and_then(|()| file.sync_all())
                .map_err(|e| exec(format!("{}: {e}", path.display())))?;
        }
        validate()
    })();
    if result.is_err() {
        for path in &written {
            let _ = fs::remove_file(path);
        }
    }
    result
}

pub(crate) fn ensure_free(
    out_dir: &Path,
    names: &[String],
    overwrite: bool,
) -> Result<(), CliError> {
    if overwrite {
        return Ok(());
    }
    if let Some(path) = names
        .iter()
        .map(|n| out_dir.join(n))
        .find(|p| fs::symlink_metadata(p).is_ok())
    {
        return Err(CliError::usage(format!(
            "{} already exists; pass --overwrite to replace it",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
#[allow(dead_code, clippy::all)]
#[path = "../build.rs"]
mod build_script;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scratch::Scratch;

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

    #[test]
    fn build_id_is_in_the_cache_identity() {
        let key = |build_id| cache_key_for_build(Kind::Ligand, "input", "options", build_id);
        assert_ne!(key("a"), key("b"));
        assert_eq!(key("a"), key("a"));
        assert_eq!(PREP_BUILD_ID.len(), 64);
        assert!(PREP_BUILD_ID.bytes().all(|b| b.is_ascii_hexdigit()));
    }

    #[test]
    fn only_guarded_listed_test_sources_leave_the_preparation_material() {
        use super::build_script::{source_digests, test_cfg_possible, TEST_ONLY_SOURCES};
        let scratch = Scratch::new("fd-prep-test-sources");
        let root = &scratch.0;
        let digests = |relative: &str, text: &str, test_cfg: bool| {
            let path = root.join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, text).unwrap();
            source_digests(root, &[path], test_cfg)
        };
        let hashed = |relative: &str, text: &str, test_cfg: bool| {
            let (receipt, preparation) = digests(relative, text, test_cfg);
            assert_eq!(receipt, preparation, "{relative} {text:?}");
            assert!(preparation.starts_with(relative), "{preparation}");
            preparation
        };
        let (before, after) = ("#![cfg(test)]\nfn a() {}\n", "#![cfg(test)]\nfn b() {}\n");

        for relative in TEST_ONLY_SOURCES {
            let (receipt, preparation) = digests(relative, before, false);
            let (changed_receipt, changed_preparation) = digests(relative, after, false);
            assert_ne!(receipt, changed_receipt, "{relative}");
            assert_eq!(preparation, "", "{relative}");
            assert_eq!(changed_preparation, "", "{relative}");

            for unguarded in [
                "fn a() {}\n",
                "// #![cfg(test)]\n",
                "#![cfg(any(test, unix))]\n",
                "#![cfg(test)] fn a() {}\n",
            ] {
                hashed(relative, unguarded, false);
            }
            assert_ne!(
                hashed(relative, before, true),
                hashed(relative, after, true)
            );

            let real = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(relative);
            assert!(
                fs::read(real).unwrap().starts_with(b"#![cfg(test)]\n"),
                "{relative} lost its guard"
            );
        }

        for relative in [
            "crates/fd-chem/src/lib.rs",
            "crates/fd-chem/src/unknown_tests.rs",
            "crates/fd-cli/src/sidechains/tests.rs",
        ] {
            assert_ne!(
                hashed(relative, before, false),
                hashed(relative, after, false)
            );
        }

        assert!(!test_cfg_possible(false, ""));
        assert!(!test_cfg_possible(false, "-C\x1fopt-level=1"));
        assert!(test_cfg_possible(true, ""));
        for flags in ["--cfg\x1ftest", "--cfg=test", "--test", "@args"] {
            assert!(test_cfg_possible(false, flags), "{flags:?}");
        }
    }

    #[test]
    fn publish_rollback_preserves_existing_file_on_create_new_failure() {
        let scratch = Scratch::new("fd-native-publish-rollback");
        let root = &scratch.0;
        fs::write(root.join("existing"), b"another writer").unwrap();
        let files = [
            ("new".to_owned(), b"ours".as_slice()),
            ("existing".to_owned(), b"not ours".as_slice()),
        ];
        assert!(publish(root, &files, false, || Ok(())).is_err());
        assert!(!root.join("new").exists());
        assert_eq!(fs::read(root.join("existing")).unwrap(), b"another writer");
    }
}
