//! `PreparedFileReuse::load_pinned`: bounded, identity-checked receptor reads.

use fd_chem::molecule::{PinnedFile, PinnedPreparedFiles, PreparedFileReuse};
use fd_chem::{load_prepared_molecule, PrepareError};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct Receptor {
    dir: PathBuf,
    manifest: PathBuf,
    pdbqt: PathBuf,
    pins: PinnedPreparedFiles,
}

impl Receptor {
    fn new(name: &str) -> Self {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let dir = std::env::temp_dir().join(format!("fd-pinned-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let manifest = dir.join("mini_receptor.fdmol");
        let pdbqt = dir.join("mini_receptor.pdbqt");
        fs::copy(fixtures.join("mini_receptor.fdmol"), &manifest).unwrap();
        fs::copy(fixtures.join("mini_receptor.pdbqt"), &pdbqt).unwrap();
        let pins = PinnedPreparedFiles {
            manifest: pin(&fs::read(&manifest).unwrap()),
            pdbqt: pin(&fs::read(&pdbqt).unwrap()),
        };
        Self {
            dir,
            manifest,
            pdbqt,
            pins,
        }
    }
}

impl Drop for Receptor {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn pin(bytes: &[u8]) -> PinnedFile {
    PinnedFile {
        len: bytes.len() as u64,
        sha256: fd_core::sha256::sha256(bytes),
    }
}

fn mismatch(
    cache: &mut PreparedFileReuse,
    manifest: &Path,
    pins: &PinnedPreparedFiles,
    file: &Path,
    expected: &str,
) {
    match cache.load_pinned(manifest, pins).unwrap_err() {
        PrepareError::PinMismatch { path, field } => {
            assert_eq!(path, file.display().to_string());
            assert_eq!(field, expected);
        }
        other => panic!("expected a pin mismatch, got {other}"),
    }
}

/// Change, growth and truncation of one file, both without and with a live
/// molecule available for reuse.
fn rejects_altered(name: &str, companion: bool) {
    let receptor = Receptor::new(name);
    let file = if companion {
        &receptor.pdbqt
    } else {
        &receptor.manifest
    };
    let original = fs::read(file).unwrap();
    let mut changed = original.clone();
    changed[0] ^= 1;
    let grown = [original.as_slice(), b"\n"].concat();
    let truncated = &original[..original.len() - 1];
    let mut cache = PreparedFileReuse::default();
    let mut live = None;
    for _ in 0..2 {
        for (bytes, field) in [
            (changed.as_slice(), "sha256"),
            (grown.as_slice(), "length"),
            (truncated, "length"),
            (&[][..], "length"),
        ] {
            fs::write(file, bytes).unwrap();
            mismatch(&mut cache, &receptor.manifest, &receptor.pins, file, field);
        }
        fs::write(file, &original).unwrap();
        let (molecule, returned) = cache
            .load_pinned(&receptor.manifest, &receptor.pins)
            .unwrap();
        assert_eq!(returned, fs::read(&receptor.manifest).unwrap());
        if let Some(previous) = &live {
            assert!(Arc::ptr_eq(previous, &molecule));
        }
        live = Some(molecule);
    }
    fs::remove_file(file).unwrap();
    assert!(matches!(
        cache.load_pinned(&receptor.manifest, &receptor.pins),
        Err(PrepareError::Io { .. })
    ));
}

#[test]
fn altered_manifest_is_rejected() {
    rejects_altered("manifest", false);
}

#[test]
fn altered_companion_is_rejected() {
    rejects_altered("companion", true);
}

#[test]
fn reuse_is_weak_and_shared_with_the_default_load() {
    let receptor = Receptor::new("reuse");
    let mut cache = PreparedFileReuse::default();
    let (first, _) = cache.load(&receptor.manifest).unwrap();
    let (second, _) = cache
        .load_pinned(&receptor.manifest, &receptor.pins)
        .unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(*first, load_prepared_molecule(&receptor.manifest).unwrap());
    let weak = Arc::downgrade(&first);
    drop((first, second));
    assert!(weak.upgrade().is_none());
    assert!(cache
        .load_pinned(&receptor.manifest, &receptor.pins)
        .is_ok());
}

#[test]
fn live_molecule_does_not_bypass_the_pins() {
    let receptor = Receptor::new("bypass");
    let mut cache = PreparedFileReuse::default();
    let _live = cache.load(&receptor.manifest).unwrap();
    let mut other = receptor.pins;
    other.manifest.sha256[0] ^= 1;
    mismatch(
        &mut cache,
        &receptor.manifest,
        &other,
        &receptor.manifest,
        "sha256",
    );
    let mut other = receptor.pins;
    other.pdbqt.sha256[0] ^= 1;
    mismatch(
        &mut cache,
        &receptor.manifest,
        &other,
        &receptor.pdbqt,
        "sha256",
    );
}

/// Bytes no parser accepts still report the pin, so the check comes first.
#[test]
fn unverified_bytes_are_not_parsed() {
    let receptor = Receptor::new("unparsed");
    let mut cache = PreparedFileReuse::default();
    for file in [&receptor.pdbqt, &receptor.manifest] {
        let length = fs::read(file).unwrap().len();
        fs::write(file, vec![0xff; length]).unwrap();
        mismatch(
            &mut cache,
            &receptor.manifest,
            &receptor.pins,
            file,
            "sha256",
        );
    }
}

#[test]
fn unbounded_or_irregular_inputs_are_rejected() {
    let receptor = Receptor::new("irregular");
    let mut cache = PreparedFileReuse::default();
    let mut huge = receptor.pins;
    huge.pdbqt.len = u64::MAX;
    assert!(matches!(
        cache.load_pinned(&receptor.manifest, &huge),
        Err(PrepareError::ResourceLimit("pinned input length"))
    ));
    // A large pin must not be preallocated.
    huge.pdbqt.len = u64::MAX - 1;
    mismatch(
        &mut cache,
        &receptor.manifest,
        &huge,
        &receptor.pdbqt,
        "length",
    );
    assert!(matches!(
        cache.load_pinned(&receptor.dir, &receptor.pins),
        Err(PrepareError::Io { error, .. }) if error.kind() == ErrorKind::InvalidData
    ));
}

#[cfg(target_os = "linux")]
#[test]
fn fifo_and_endless_companions_do_not_block() {
    let receptor = Receptor::new("special");
    let mut cache = PreparedFileReuse::default();
    let mut rejected = || {
        assert!(matches!(
            cache.load_pinned(&receptor.manifest, &receptor.pins),
            Err(PrepareError::Io { error, .. }) if error.kind() == ErrorKind::InvalidData
        ));
    };
    fs::remove_file(&receptor.pdbqt).unwrap();
    std::os::unix::fs::symlink("/dev/zero", &receptor.pdbqt).unwrap();
    rejected();
    fs::remove_file(&receptor.pdbqt).unwrap();
    assert!(std::process::Command::new("mkfifo")
        .arg(&receptor.pdbqt)
        .status()
        .unwrap()
        .success());
    rejected();
}
