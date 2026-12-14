//! `ferrumdock prepare-input`: run an external preparation adapter through
//! [`fd_chem::prep_adapter`] and keep its output only if it validates as an
//! `fdmol-v1` manifest plus PDBQT of the requested role. The opt-in native
//! score path shares this input module and prepares its pair in memory.

use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use fd_chem::gateway::{
    detect_input_format, parse_pdb_raw_records, parse_sdf_v2000, parse_sdf_v3000, parse_xyz,
    InputFormat, PdbDialect, SdfVersion,
};
use fd_chem::manifest::parse_manifest;
use fd_chem::native_preparation::{
    prepare_native_ligand, prepare_native_receptor, NativeAtomRecord, MAX_NATIVE_SOURCE_BYTES,
};
use fd_chem::prep_adapter::{
    ExternalPrepAdapter, PrepAdapterConfig, PrepAdapterError, PrepRequest, OUTPUT_MANIFEST_NAME,
};
use fd_chem::{MoleculeRole, PreparedMolecule};

use crate::inspect_input::{read_bounded, read_bounded_file};
use crate::manifest::json_escape;

type CliResult = Result<(), (u8, String)>;

const DEFAULT_TIMEOUT_SECS: u64 = 600;

fn usage_err(message: impl Into<String>) -> (u8, String) {
    (2, message.into())
}

type NativeMolecule = PreparedMolecule<NativeAtomRecord>;

pub(crate) fn load_native_score_pair(
    receptor_path: &str,
    ligand_path: &str,
) -> Result<(NativeMolecule, NativeMolecule), (u8, String)> {
    let receptor = read_native_source(receptor_path)?;
    let ligand = read_native_source(ligand_path)?;
    let format = |path: &str, bytes: &[u8]| {
        detect_input_format(Path::new(path), bytes)
            .map(|detection| detection.format)
            .map_err(|error| usage_err(format!("{path}: {error}")))
    };
    if format(receptor_path, &receptor)? != InputFormat::Pdb {
        return Err(usage_err("--native requires a PDB receptor"));
    }
    let version = match format(ligand_path, &ligand)? {
        InputFormat::SdfV2000 => SdfVersion::V2000,
        InputFormat::SdfV3000 => SdfVersion::V3000,
        _ => return Err(usage_err("--native requires an SDF ligand")),
    };
    let receptor = prepare_native_receptor(&receptor)
        .map_err(|error| usage_err(format!("{receptor_path}: {error}")))?;
    let ligand = prepare_native_ligand(&ligand, version)
        .map_err(|error| usage_err(format!("{ligand_path}: {error}")))?;
    Ok((receptor, ligand))
}

fn read_native_source(path: &str) -> Result<Vec<u8>, (u8, String)> {
    let io_error = |error: std::io::Error| (1, format!("cannot read {path}: {error}"));
    let canonical = Path::new(path).canonicalize().map_err(io_error)?;
    let regular_file_required = || {
        usage_err(format!(
            "{path}: native preparation requires a regular file"
        ))
    };
    if !canonical.metadata().map_err(io_error)?.is_file() {
        return Err(regular_file_required());
    }
    let file = open_nofollow(&canonical).map_err(io_error)?;
    if !file.metadata().map_err(io_error)?.is_file() {
        return Err(regular_file_required());
    }
    read_bounded(file, MAX_NATIVE_SOURCE_BYTES, path)
}

struct Args {
    input: String,
    role: MoleculeRole,
    adapter_exe: String,
    adapter_version: String,
    out_dir: PathBuf,
    adapter_args: Vec<String>,
    timeout_secs: u64,
    json: bool,
}

fn parse_args(args: &[String]) -> Result<Args, (u8, String)> {
    let mut single = std::collections::BTreeMap::<String, String>::new();
    let mut adapter_args = Vec::new();
    let mut json = false;
    let mut items = args.iter();
    while let Some(key) = items.next() {
        match key.as_str() {
            "--json" => {
                if std::mem::replace(&mut json, true) {
                    return Err(usage_err("duplicate option '--json'"));
                }
            }
            "--adapter-arg" | "--input" | "--role" | "--adapter-exe" | "--adapter-version"
            | "--out-dir" | "--timeout-secs" => {
                // Adapter arguments may legitimately start with `--`.
                let value = items
                    .next()
                    .filter(|value| key == "--adapter-arg" || !value.starts_with("--"))
                    .ok_or_else(|| usage_err(format!("missing value for '{key}'")))?;
                if key == "--adapter-arg" {
                    adapter_args.push(value.clone());
                } else if single.insert(key.clone(), value.clone()).is_some() {
                    return Err(usage_err(format!("duplicate option '{key}'")));
                }
            }
            other => return Err(usage_err(format!("unknown option '{other}'; use --help"))),
        }
    }
    let required = |key: &str| {
        single
            .get(key)
            .cloned()
            .ok_or_else(|| usage_err(format!("prepare-input requires {key}")))
    };
    let role = match required("--role")?.as_str() {
        "receptor" => MoleculeRole::Receptor,
        "ligand" => MoleculeRole::Ligand,
        other => {
            return Err(usage_err(format!(
                "unsupported --role '{other}'; choose receptor, ligand"
            )))
        }
    };
    let timeout_secs = match single.get("--timeout-secs") {
        Some(raw) => raw
            .parse::<u64>()
            .ok()
            .filter(|secs| *secs > 0)
            .ok_or_else(|| usage_err("--timeout-secs requires a positive integer"))?,
        None => DEFAULT_TIMEOUT_SECS,
    };
    Ok(Args {
        input: required("--input")?,
        role,
        adapter_exe: required("--adapter-exe")?,
        adapter_version: required("--adapter-version")?,
        out_dir: PathBuf::from(required("--out-dir")?),
        adapter_args,
        timeout_secs,
        json,
    })
}

fn role_name(role: MoleculeRole) -> &'static str {
    match role {
        MoleculeRole::Receptor => "receptor",
        MoleculeRole::Ligand => "ligand",
    }
}

fn adapter_error(error: PrepAdapterError) -> (u8, String) {
    let code = match &error {
        PrepAdapterError::InvalidConfig(_)
        | PrepAdapterError::InvalidRequest(_)
        | PrepAdapterError::UnsupportedInputFormat(_)
        | PrepAdapterError::InputTooLarge { .. }
        | PrepAdapterError::WorkingDirUnavailable(_)
        | PrepAdapterError::MissingOutput(_)
        | PrepAdapterError::OutputTooLarge { .. }
        | PrepAdapterError::UnsafeOutputPath(_)
        | PrepAdapterError::InvalidPreparedOutput(_)
        | PrepAdapterError::RoleMismatch { .. }
        | PrepAdapterError::AtomsReordered { .. }
        | PrepAdapterError::AtomMappingMismatch { .. } => 2,
        PrepAdapterError::ExecutableNotFound(_)
        | PrepAdapterError::ExecutableNotRunnable { .. }
        | PrepAdapterError::Io { .. }
        | PrepAdapterError::Timeout { .. }
        | PrepAdapterError::NonZeroExit { .. } => 1,
    };
    (code, format!("{error}; nothing was kept"))
}

/// `(device, inode)` of a filesystem object.
type FileId = (u64, u64);

fn file_id(meta: &fs::Metadata) -> FileId {
    use std::os::unix::fs::MetadataExt;
    (meta.dev(), meta.ino())
}

/// A directory checked or created by this run, pinned by identity.
struct PinnedDir {
    path: PathBuf,
    id: FileId,
}

/// Fails unless every pinned directory is still the same real directory (not a
/// symbolic link or a replacement) it was when checked or created.
fn verify_dirs(chain: &[PinnedDir]) -> CliResult {
    for dir in chain {
        let same = fs::symlink_metadata(&dir.path)
            .is_ok_and(|meta| meta.is_dir() && file_id(&meta) == dir.id);
        if !same {
            return Err((
                1,
                format!(
                    "{} changed during publication; refusing to continue",
                    dir.path.display()
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_NOFOLLOW: i32 = 0x8000;
#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "aarch64", target_arch = "arm"))
))]
const O_NOFOLLOW: i32 = 0x20000;
#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0x800;

/// Opens `path` read-only without following a final symlink or blocking on a FIFO.
pub(crate) fn open_nofollow(path: &Path) -> std::io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(O_NOFOLLOW | O_NONBLOCK);
    }
    options.open(path)
}

/// On Linux the open descriptor's `/proc/self/fd` target must be a live absolute
/// path under `root`; elsewhere only the path checks apply.
fn descriptor_inside(file: &fs::File, root: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).is_ok_and(|target| {
            target.is_absolute()
                && !target.to_string_lossy().ends_with(" (deleted)")
                && target.starts_with(root)
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, root);
        true
    }
}

/// Unique staged temp file, removed on drop (the published hard link, if any,
/// keeps the data). Drop checks recorded `(dev, ino)` before path-based
/// removal (best-effort under safe `std::fs` without `openat`/`unlinkat`,
/// subject to a narrow check-then-unlink race).
/// The open descriptor pins the staged inode until the guard drops, so its
/// `(dev, ino)` cannot be recycled for a different object while checked.
struct Staged {
    path: PathBuf,
    id: FileId,
    _file: fs::File,
}

impl Drop for Staged {
    fn drop(&mut self) {
        if fs::symlink_metadata(&self.path).is_ok_and(|meta| file_id(&meta) == self.id) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

static STAGE_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Writes `text` into a fresh sibling temp file next to `dest` with
/// `create_new` and mode `0o600`. The inode identity comes from the opened
/// descriptor, so nothing can be swapped between creation and recording. The
/// parent chain is re-verified first and the descriptor must resolve inside
/// `canonical_root`.
fn stage(
    dest: &Path,
    text: &str,
    parents: &[PinnedDir],
    canonical_root: &Path,
    reserved: &[&Path],
) -> Result<Staged, (u8, String)> {
    use std::os::unix::fs::OpenOptionsExt as _;
    if dest.file_name().is_none() {
        return Err(usage_err(format!("{} has no file name", dest.display())));
    }
    // Fixed short name: a 255-byte destination basename must not push the
    // sibling temp past NAME_MAX.
    // The name must never equal a final output path (an adapter may name its
    // PDBQT like a stage file), so skip any reserved candidate.
    let temp = loop {
        let candidate = dest.with_file_name(format!(
            ".fd-stage-{}-{}.tmp",
            std::process::id(),
            STAGE_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        if !reserved.contains(&candidate.as_path()) && fs::symlink_metadata(&candidate).is_err() {
            break candidate;
        }
    };
    verify_dirs(parents)?;
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)
        .map_err(|error| (1, format!("cannot create {}: {error}", temp.display())))?;
    // Construct the guard only once the descriptor's identity is known so Drop
    // always checks `(dev, ino)` before path-based removal.
    let meta = file
        .metadata()
        .map_err(|error| (1, format!("cannot inspect {}: {error}", temp.display())))?;
    let mut staged = Staged {
        id: file_id(&meta),
        path: temp,
        _file: file,
    };
    if !descriptor_inside(&staged._file, canonical_root) {
        return Err((
            1,
            format!(
                "{} resolved outside the output directory",
                staged.path.display()
            ),
        ));
    }
    staged
        ._file
        .write_all(text.as_bytes())
        .and_then(|()| staged._file.sync_all())
        .map_err(|error| {
            (
                1,
                format!("cannot write {}: {error}", staged.path.display()),
            )
        })?;
    Ok(staged)
}

/// Publishes a staged file with a hard link, which fails if anything (including
/// a symbolic link) already exists at `dest`; readers never see a partial file.
/// The new link is recorded for rollback by the staged identity immediately, then the
/// destination is reopened (`O_NOFOLLOW | O_NONBLOCK`) and must be the staged
/// inode inside `canonical_root` under an unchanged parent chain.
///
/// Under `#![forbid(unsafe_code)]`, `std::fs` exposes only path-based
/// `create_dir`/`create_new`/`hard_link`/`remove_file`, not raw
/// `openat`/`linkat`/`unlinkat` FFI. Per-file link visibility at the
/// destination is atomic and no-clobber, but parent directories are not fsynced
/// and a crash between linking the PDBQT and `molecule.fdmol` can leave an
/// orphaned PDBQT. Protection against a concurrent same-UID process mutating
/// `--out-dir` or the staged temp path is best-effort.
fn publish(
    staged: &Staged,
    dest: &Path,
    parents: &[PinnedDir],
    canonical_root: &Path,
    rollback: &mut Rollback,
) -> Result<fs::File, (u8, String)> {
    let id = staged.id;
    verify_dirs(parents)?;
    if !fs::symlink_metadata(&staged.path).is_ok_and(|meta| meta.is_file() && file_id(&meta) == id)
    {
        return Err((
            1,
            format!("{} changed before publication", staged.path.display()),
        ));
    }
    fs::hard_link(&staged.path, dest).map_err(|error| {
        (
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                2
            } else {
                1
            },
            format!("cannot create {}: {error}", dest.display()),
        )
    })?;
    // Rollback checks recorded (dev, ino) before path-based removal (best-effort under safe std::fs).
    rollback.files.push((dest.to_path_buf(), id));
    let published = open_nofollow(dest)
        .map_err(|error| (1, format!("cannot reopen {}: {error}", dest.display())))?;
    let same = published
        .metadata()
        .is_ok_and(|meta| meta.is_file() && file_id(&meta) == id);
    if !same || !descriptor_inside(&published, canonical_root) {
        return Err((
            1,
            format!(
                "{} is not the staged file inside the output directory",
                dest.display()
            ),
        ));
    }
    verify_dirs(parents)?;
    Ok(published)
}

/// Re-resolves a published path and requires it to still be the verified inode
/// inside the verified parent chain and output root.
fn confirm_published(
    dest: &Path,
    expected_canonical_path: &Path,
    expected_id: FileId,
    parents: &[PinnedDir],
) -> CliResult {
    let changed = || {
        (
            1,
            format!(
                "{} changed during publication; refusing to continue",
                dest.display()
            ),
        )
    };
    let file = open_nofollow(dest).map_err(|_| changed())?;
    let meta = file.metadata().map_err(|_| changed())?;
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let exact = fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd()))
            .is_ok_and(|target| target == expected_canonical_path);
        if !exact {
            return Err(changed());
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = expected_canonical_path;
    if !(meta.is_file() && file_id(&meta) == expected_id) {
        return Err(changed());
    }
    verify_dirs(parents)
}

/// Bounded read of a verified published descriptor; it must equal the bytes
/// the adapter layer already validated through `fd_chem::prep_adapter` (`prepare_molecule`).
fn verify_published(mut file: fs::File, expected: &str, dest: &Path) -> CliResult {
    use std::io::Read as _;
    let mut actual = Vec::with_capacity(expected.len());
    (&mut file)
        .take(expected.len() as u64 + 1)
        .read_to_end(&mut actual)
        .map_err(|error| (1, format!("cannot read {}: {error}", dest.display())))?;
    if actual != expected.as_bytes() {
        return Err((
            1,
            format!(
                "{} differs from the validated adapter output",
                dest.display()
            ),
        ));
    }
    Ok(())
}

/// Removes everything created for a run unless [`Rollback::commit`] is called,
/// so a failed preparation attempts best-effort cleanup of created outputs; unlink
/// errors (ignored on drop) or a post-`create_new` metadata failure can still
/// leave a file that blocks a retry. Entries are
/// removed only while they still have the recorded `(dev, ino)`, so a
/// replacement objects seen by that check are skipped (subject to the narrow
/// safe-Rust path race below). Under `#![forbid(unsafe_code)]` this is
/// a safe `std` `(dev, ino)` check followed by a path-based unlink, not an
/// `unlinkat` on a pinned directory descriptor, so a narrow race between the
/// check and the removal remains. `std::fs` offers no raw
/// `openat`/`linkat`/`unlinkat`, so protection against a concurrent same-UID
/// process mutating `--out-dir` is best-effort; per-file link
/// visibility is atomic and no-clobber, but parent directories are not fsynced
/// and a crash can leave an orphaned PDBQT.
///
/// Exception: if `file.metadata()` fails right after `create_new` succeeds
/// (before `Staged` records the `(dev, ino)` identity), the unverified staging
/// file is intentionally preserved rather than unlinked blindly. That can
/// prevent rollback from removing a newly created, otherwise empty parent
/// directory.
#[derive(Default)]
struct Rollback {
    files: Vec<(PathBuf, FileId)>,
    dirs: Vec<(PathBuf, FileId)>,
    committed: bool,
}

impl Rollback {
    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for Rollback {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let unchanged = |path: &Path, id: FileId| {
            fs::symlink_metadata(path).is_ok_and(|meta| file_id(&meta) == id)
        };
        for (file, id) in self.files.iter().rev() {
            if unchanged(file, *id) {
                let _ = fs::remove_file(file);
            }
        }
        // Only empty directories are removed: pre-existing content stays.
        for (dir, id) in self.dirs.iter().rev() {
            if unchanged(dir, *id) {
                let _ = fs::remove_dir(dir);
            }
        }
    }
}

/// Walks every component of `target`: an existing one must be a real directory
/// (symbolic links and files are rejected), a missing one is created and
/// recorded for rollback. Returns each walked directory with its `(dev, ino)`.
fn ensure_safe_dir(target: &Path, rollback: &mut Rollback) -> Result<Vec<PinnedDir>, (u8, String)> {
    let mut current = PathBuf::new();
    let mut chain = Vec::new();
    for part in target.components() {
        current.push(part);
        if matches!(part, Component::CurDir) {
            continue;
        }
        if matches!(part, Component::RootDir | Component::Prefix(_)) {
            let meta = fs::symlink_metadata(&current)
                .map_err(|error| (1, format!("cannot inspect {}: {error}", current.display())))?;
            chain.push(PinnedDir {
                path: current.clone(),
                id: file_id(&meta),
            });
            continue;
        }
        let meta = match fs::symlink_metadata(&current) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(usage_err(format!(
                    "{} is a symbolic link; prepare-input refuses to write through it",
                    current.display()
                )))
            }
            Ok(meta) if meta.is_dir() => meta,
            Ok(_) => {
                return Err(usage_err(format!(
                    "{} is not a directory",
                    current.display()
                )))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&current).map_err(|error| {
                    (1, format!("cannot create {}: {error}", current.display()))
                })?;
                let meta = fs::symlink_metadata(&current).map_err(|error| {
                    (1, format!("cannot inspect {}: {error}", current.display()))
                })?;
                if !meta.is_dir() {
                    return Err((1, format!("{} is not a directory", current.display())));
                }
                rollback.dirs.push((current.clone(), file_id(&meta)));
                meta
            }
            Err(error) => {
                return Err((1, format!("cannot inspect {}: {error}", current.display())))
            }
        };
        chain.push(PinnedDir {
            path: current.clone(),
            id: file_id(&meta),
        });
    }
    Ok(chain)
}

/// Exact non-hydrogen element sequence of the raw input, in source order.
/// Inputs whose atom identity cannot be read without guessing are rejected.
fn source_heavy_elements(
    format: InputFormat,
    bytes: &[u8],
    path: &str,
) -> Result<Vec<String>, (u8, String)> {
    let is_hydrogen = |symbol: &str| matches!(symbol, "H" | "D" | "T");
    let canonical = |symbol: &str| {
        let mut chars = symbol.trim().chars();
        chars.next().map_or_else(String::new, |first| {
            first.to_ascii_uppercase().to_string() + &chars.as_str().to_ascii_lowercase()
        })
    };
    let mut elements = Vec::new();
    let mut push = |symbol: &str| {
        let symbol = canonical(symbol);
        if !is_hydrogen(&symbol) {
            elements.push(symbol);
        }
    };
    match format {
        InputFormat::Pdb | InputFormat::Mmcif => {
            let dialect = if format == InputFormat::Pdb {
                PdbDialect::Pdb
            } else {
                PdbDialect::Mmcif
            };
            let records = parse_pdb_raw_records(bytes, dialect)
                .map_err(|e| usage_err(format!("{path}: line {}: {:?}", e.line, e.kind)))?;
            if records.models.len() > 1 {
                return Err(usage_err(format!(
                    "{path}: {} models; prepare-input cannot tell which model the adapter prepares, split the input first",
                    records.models.len()
                )));
            }
            for atom in &records.atoms {
                if atom.info.altloc.is_some() {
                    return Err(usage_err(format!(
                        "{path}: line {}: alternate locations make the prepared atom set ambiguous; resolve them first",
                        atom.line
                    )));
                }
                match &atom.element {
                    fd_chem::gateway::Declared::Known(symbol) => push(symbol),
                    fd_chem::gateway::Declared::Unknown => {
                        return Err(usage_err(format!(
                            "{path}: line {}: element is not declared; atom identity cannot be verified",
                            atom.line
                        )))
                    }
                }
            }
        }
        InputFormat::SdfV2000 | InputFormat::SdfV3000 => {
            let document = if format == InputFormat::SdfV2000 {
                parse_sdf_v2000(bytes)
            } else {
                parse_sdf_v3000(bytes)
            }
            .map_err(|e| usage_err(format!("{path}: line {}: {:?}", e.line, e.kind)))?;
            let [record] = document.records.as_slice() else {
                return Err(usage_err(format!(
                    "{path}: {} SDF records; prepare-input accepts exactly one",
                    document.records.len()
                )));
            };
            for atom in &record.atoms {
                push(&atom.symbol);
            }
        }
        InputFormat::Xyz => {
            let document = parse_xyz(bytes)
                .map_err(|e| usage_err(format!("{path}: line {}: {:?}", e.line, e.kind)))?;
            for atom in &document.atoms {
                push(&atom.symbol);
            }
        }
        other => {
            return Err(usage_err(format!(
                "{path}: format {other:?} has no source atom reader, so heavy-atom identity cannot be verified; prepare-input needs PDB, mmCIF, SDF or XYZ input"
            )))
        }
    }
    Ok(elements)
}

pub fn run(args: &[String]) -> CliResult {
    let args = parse_args(args)?;
    let bytes = read_bounded_file(&args.input)?;
    let detection = detect_input_format(Path::new(&args.input), &bytes)
        .map_err(|error| usage_err(format!("{}: {error}", args.input)))?;
    let expected_heavy = source_heavy_elements(detection.format, &bytes, &args.input)?;
    let adapter = ExternalPrepAdapter::new(PrepAdapterConfig {
        executable: PathBuf::from(&args.adapter_exe),
        args: args.adapter_args.clone(),
        adapter_version: args.adapter_version.clone(),
        binary_sha256: None,
        timeout: Duration::from_secs(args.timeout_secs),
        working_dir: None,
    })
    .map_err(adapter_error)?;
    let request = PrepRequest {
        input: bytes,
        input_format: detection.format,
        role: args.role,
        policy_flags: Default::default(),
        expected_heavy_atom_elements: Some(expected_heavy),
    };
    let result = adapter.run(&request).map_err(adapter_error)?;

    // Output paths come from the validated manifest; the runner has already
    // rejected anything but plain relative components.
    let manifest = parse_manifest(&result.manifest_text)
        .map_err(|error| usage_err(format!("prepared manifest: {error:?}")))?;
    let relative = manifest
        .pdbqt_path
        .ok_or_else(|| usage_err("prepared manifest names no PDBQT"))?;
    let components: Vec<_> = Path::new(&relative).components().collect();
    if components.is_empty()
        || !components
            .iter()
            .all(|part| matches!(part, Component::Normal(_)))
        || relative == OUTPUT_MANIFEST_NAME
    {
        return Err(usage_err(format!("unsafe PDBQT path '{relative}'")));
    }
    let manifest_out = args.out_dir.join(OUTPUT_MANIFEST_NAME);
    let pdbqt_out = args.out_dir.join(&relative);
    for target in [&manifest_out, &pdbqt_out] {
        // `symlink_metadata` also catches dangling symbolic links.
        if fs::symlink_metadata(target).is_ok() {
            return Err(usage_err(format!(
                "{} already exists; prepare-input never overwrites",
                target.display()
            )));
        }
    }
    let mut rollback = Rollback::default();
    let out_chain = ensure_safe_dir(&args.out_dir, &mut rollback)?;
    let pdbqt_chain = ensure_safe_dir(pdbqt_out.parent().unwrap_or(&args.out_dir), &mut rollback)?;
    let canonical_out = fs::canonicalize(&args.out_dir).map_err(|error| {
        (
            1,
            format!("cannot resolve {}: {error}", args.out_dir.display()),
        )
    })?;
    let staged_pdbqt = stage(
        &pdbqt_out,
        &result.pdbqt_text,
        &pdbqt_chain,
        &canonical_out,
        &[&pdbqt_out, &manifest_out],
    )?;
    let staged_manifest = stage(
        &manifest_out,
        &result.manifest_text,
        &out_chain,
        &canonical_out,
        &[&pdbqt_out, &manifest_out],
    )?;
    let pdbqt_file = publish(
        &staged_pdbqt,
        &pdbqt_out,
        &pdbqt_chain,
        &canonical_out,
        &mut rollback,
    )?;
    let manifest_file = publish(
        &staged_manifest,
        &manifest_out,
        &out_chain,
        &canonical_out,
        &mut rollback,
    )?;
    // The kept files are checked through the pinned descriptors, never by
    // reopening a path: content must match what `prepare_molecule` accepted.
    verify_published(pdbqt_file, &result.pdbqt_text, &pdbqt_out)?;
    verify_published(manifest_file, &result.manifest_text, &manifest_out)?;
    // Point-in-time confirmation of each path/inode before commit (best-effort under safe std::fs).
    confirm_published(
        &pdbqt_out,
        &canonical_out.join(&relative),
        staged_pdbqt.id,
        &pdbqt_chain,
    )?;
    confirm_published(
        &manifest_out,
        &canonical_out.join(OUTPUT_MANIFEST_NAME),
        staged_manifest.id,
        &out_chain,
    )?;
    let provenance = &result.provenance;
    let atom_count = result.molecule.atoms.len();

    let mut out = String::new();
    if args.json {
        out.push_str("{\n");
        let _ = writeln!(
            out,
            "  \"cache_key\": {},",
            json_escape(provenance.cache_key.as_str())
        );
        let _ = writeln!(
            out,
            "  \"role\": {},",
            json_escape(role_name(provenance.role))
        );
        let _ = writeln!(
            out,
            "  \"input_sha256\": {},",
            json_escape(&provenance.input_sha256)
        );
        let _ = writeln!(
            out,
            "  \"adapter_executable\": {},",
            json_escape(&provenance.executable)
        );
        let _ = writeln!(
            out,
            "  \"adapter_version\": {},",
            json_escape(&provenance.adapter_version)
        );
        let arg_list: Vec<String> = provenance.args.iter().map(|arg| json_escape(arg)).collect();
        let _ = writeln!(out, "  \"adapter_args\": [{}],", arg_list.join(", "));
        let _ = writeln!(
            out,
            "  \"manifest_sha256\": {},",
            json_escape(&provenance.manifest_sha256)
        );
        let _ = writeln!(
            out,
            "  \"pdbqt_sha256\": {},",
            json_escape(&provenance.pdbqt_sha256)
        );
        let _ = writeln!(
            out,
            "  \"elapsed_ms\": {:.3},",
            provenance.elapsed.as_secs_f64() * 1000.0
        );
        let _ = writeln!(
            out,
            "  \"fdmol_path\": {},",
            json_escape(&manifest_out.display().to_string())
        );
        let _ = writeln!(
            out,
            "  \"pdbqt_path\": {},",
            json_escape(&pdbqt_out.display().to_string())
        );
        let _ = writeln!(out, "  \"atom_count\": {atom_count}");
        out.push_str("}\n");
    } else {
        out.push_str("External preparation accepted — chemistry declared by the adapter, not by FerrumDock\n");
        let _ = writeln!(out, "cache_key = {}", provenance.cache_key);
        let _ = writeln!(out, "role = {}", role_name(provenance.role));
        let _ = writeln!(out, "input_sha256 = {}", provenance.input_sha256);
        let _ = writeln!(out, "adapter_executable = {}", provenance.executable);
        let _ = writeln!(out, "adapter_version = {}", provenance.adapter_version);
        let _ = writeln!(out, "adapter_args = {}", provenance.args.join(" "));
        let _ = writeln!(out, "manifest_sha256 = {}", provenance.manifest_sha256);
        let _ = writeln!(out, "pdbqt_sha256 = {}", provenance.pdbqt_sha256);
        let _ = writeln!(
            out,
            "elapsed_ms = {:.3}",
            provenance.elapsed.as_secs_f64() * 1000.0
        );
        let _ = writeln!(out, "fdmol_path = {}", manifest_out.display());
        let _ = writeln!(out, "pdbqt_path = {}", pdbqt_out.display());
        let _ = writeln!(out, "atom_count = {atom_count}");
        out.push_str("Validated as fdmol-v1; hydrogens, charges, bond orders and protonation are the adapter's declarations.\n");
    }
    rollback.commit();
    print!("{out}");
    Ok(())
}
