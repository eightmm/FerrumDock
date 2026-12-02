//! Runner for an *external* preparation command that turns a raw input into a
//! validated `fdmol-v1` manifest plus PDBQT.
//!
//! FerrumDock does not prepare molecules: no hydrogens, protonation, charges,
//! bond orders or typing are invented here. [`ExternalPrepAdapter::run`] only
//! (1) writes the raw input bytes to a private scratch directory, (2) runs the
//! configured executable *without a shell* as
//! `<executable> <args...> <input file> <output dir>` with a timeout, and
//! (3) accepts the result only if `<output dir>/molecule.fdmol` and the PDBQT
//! it names pass the existing `fdmol-v1` importer ([`prepare_molecule`]), the
//! declared role matches the request, atom serials are in ascending (source)
//! order, and, when the request supplies them, the heavy-atom elements equal
//! the expected sequence. Any failure is a [`PrepAdapterError`]; nothing is
//! cached or silently repaired.
//!
//! The child inherits the parent environment and stdin is closed. Output
//! capture is bounded, so a chatty adapter cannot exhaust memory.
//!
//! Scope: the scratch directory lives under [`std::env::temp_dir`] and is
//! removed on drop, including on error and timeout.

use crate::gateway::{InputFormat, UnsupportedFormat};
use crate::manifest::parse_manifest;
use crate::molecule::{prepare_molecule, MoleculeRole, PrepareError, PreparedMolecule};
use crate::sha256_hex;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Longest timeout a config may request.
pub const MAX_PREP_TIMEOUT: Duration = Duration::from_secs(6 * 60 * 60);
/// Largest raw input accepted by [`ExternalPrepAdapter::run`].
pub const MAX_PREP_INPUT_BYTES: usize = 512 * 1024 * 1024;
/// Largest manifest or PDBQT the runner reads back.
pub const MAX_PREP_OUTPUT_BYTES: u64 = 1024 * 1024 * 1024;
/// Bytes of the adapter's stderr kept in an error message.
pub const MAX_STDERR_EXCERPT_BYTES: usize = 4096;
/// File the adapter must write in its output directory.
pub const OUTPUT_MANIFEST_NAME: &str = "molecule.fdmol";
const MAX_ARGS: usize = 256;
const MAX_ARG_BYTES: usize = 4096;
/// Largest stdout or stderr log the adapter may write before it is killed.
const MAX_STDIO_LOG_BYTES: u64 = 4 * 1024 * 1024;
const POLL_INTERVAL: Duration = Duration::from_millis(5);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrepAdapterConfig {
    /// Program to execute: an absolute path or a bare name resolved through
    /// `PATH`. Never interpreted by a shell.
    pub executable: PathBuf,
    /// Fixed arguments placed before the input file and output directory.
    pub args: Vec<String>,
    /// Adapter version identifier; part of the cache key.
    pub adapter_version: String,
    /// Optional pin of the executable's SHA-256 (64 lowercase hex); recorded
    /// in the cache key. The runner does not hash the binary itself.
    pub binary_sha256: Option<String>,
    /// Hard wall-clock limit; the child is killed when it elapses.
    pub timeout: Duration,
    /// Directory the child starts in. Must exist and be a directory. `None`
    /// uses the per-run scratch directory.
    pub working_dir: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrepRequest {
    pub input: Vec<u8>,
    pub input_format: InputFormat,
    pub role: MoleculeRole,
    /// Every preparation policy flag that affects the output (pH, altloc,
    /// chain selection, charge model, ...). Sorted, so insertion order does not
    /// change the cache key.
    pub policy_flags: BTreeMap<String, String>,
    /// If set, the non-hydrogen atoms of the prepared PDBQT, in file order,
    /// must have exactly these element symbols.
    pub expected_heavy_atom_elements: Option<Vec<String>>,
}

/// Lowercase hex SHA-256 of the canonical request encoding.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PrepCacheKey(String);

impl PrepCacheKey {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PrepCacheKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrepProvenance {
    pub cache_key: PrepCacheKey,
    pub input_sha256: String,
    pub input_format: InputFormat,
    pub role: MoleculeRole,
    pub executable: String,
    pub adapter_version: String,
    pub args: Vec<String>,
    pub policy_flags: BTreeMap<String, String>,
    pub manifest_sha256: String,
    pub pdbqt_sha256: String,
    /// Wall-clock time of the adapter process.
    pub elapsed: Duration,
}

#[derive(Debug)]
pub struct PrepResult {
    pub molecule: PreparedMolecule,
    pub manifest_text: String,
    pub pdbqt_text: String,
    pub provenance: PrepProvenance,
}

#[derive(Debug)]
pub enum PrepAdapterError {
    InvalidConfig(&'static str),
    InvalidRequest(&'static str),
    /// The input format has no preparation route (InChI, FASTA, compressed).
    UnsupportedInputFormat(InputFormat),
    InputTooLarge {
        bytes: usize,
        limit: usize,
    },
    /// `working_dir` is missing or not a directory.
    WorkingDirUnavailable(PathBuf),
    ExecutableNotFound(PathBuf),
    ExecutableNotRunnable {
        path: PathBuf,
        error: std::io::Error,
    },
    Io {
        what: &'static str,
        error: std::io::Error,
    },
    Timeout {
        limit: Duration,
        stderr: String,
    },
    NonZeroExit {
        /// `None` when the process was ended by a signal.
        code: Option<i32>,
        stderr: String,
    },
    /// The adapter exited successfully without a required output file.
    MissingOutput(&'static str),
    OutputTooLarge {
        file: String,
        bytes: u64,
        limit: u64,
    },
    /// The manifest names a PDBQT outside the output directory.
    UnsafeOutputPath(String),
    /// The `.fdmol` or PDBQT failed the `fdmol-v1` importer.
    InvalidPreparedOutput(PrepareError),
    RoleMismatch {
        requested: MoleculeRole,
        declared: MoleculeRole,
    },
    /// PDBQT atom serials are not strictly ascending: the atom order (and thus
    /// the input-to-output mapping) is not the source order.
    AtomsReordered {
        index: usize,
        serial: u32,
        previous: u32,
    },
    /// Heavy-atom elements differ from `expected_heavy_atom_elements`.
    AtomMappingMismatch {
        heavy_index: usize,
        expected: Option<String>,
        found: Option<String>,
    },
}

impl fmt::Display for PrepAdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "external preparation failed: {self:?}")
    }
}

impl std::error::Error for PrepAdapterError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidPreparedOutput(error) => Some(error),
            Self::Io { error, .. } | Self::ExecutableNotRunnable { error, .. } => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExternalPrepAdapter {
    config: PrepAdapterConfig,
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// Stable tag per input format; exhaustive so a new format must pick one.
fn format_tag(format: InputFormat) -> Result<(&'static str, &'static str), PrepAdapterError> {
    Ok(match format {
        InputFormat::PreparedPdbqtFdmol => ("pdbqt", "pdbqt"),
        InputFormat::SdfV2000 => ("sdf-v2000", "sdf"),
        InputFormat::Pdb => ("pdb", "pdb"),
        InputFormat::Smiles => ("smiles", "smi"),
        InputFormat::Mol2 => ("mol2", "mol2"),
        InputFormat::SdfV3000 => ("sdf-v3000", "sdf"),
        InputFormat::Mmcif => ("mmcif", "cif"),
        InputFormat::Xyz => ("xyz", "xyz"),
        InputFormat::Unsupported(
            UnsupportedFormat::InChI | UnsupportedFormat::Fasta | UnsupportedFormat::Compressed,
        ) => return Err(PrepAdapterError::UnsupportedInputFormat(format)),
    })
}

fn role_tag(role: MoleculeRole) -> &'static str {
    match role {
        MoleculeRole::Receptor => "receptor",
        MoleculeRole::Ligand => "ligand",
    }
}

/// Length-prefixed canonical encoding: unambiguous across field boundaries.
struct KeyEncoder(Vec<u8>);

impl KeyEncoder {
    fn raw(&mut self, value: &[u8]) {
        self.0
            .extend_from_slice(&(value.len() as u64).to_le_bytes());
        self.0.extend_from_slice(value);
    }

    fn field(&mut self, name: &str, value: &[u8]) {
        self.raw(name.as_bytes());
        self.raw(value);
    }
}

impl ExternalPrepAdapter {
    pub fn new(config: PrepAdapterConfig) -> Result<Self, PrepAdapterError> {
        use PrepAdapterError::InvalidConfig;
        let executable = config.executable.to_string_lossy();
        if executable.is_empty() {
            return Err(InvalidConfig("executable is empty"));
        }
        if executable.contains('\0') {
            return Err(InvalidConfig("executable contains a NUL byte"));
        }
        if config.adapter_version.trim().is_empty() || config.adapter_version.contains('\0') {
            return Err(InvalidConfig("adapter_version must be non-empty text"));
        }
        if config.args.len() > MAX_ARGS {
            return Err(InvalidConfig("too many arguments"));
        }
        if config
            .args
            .iter()
            .any(|arg| arg.len() > MAX_ARG_BYTES || arg.contains('\0'))
        {
            return Err(InvalidConfig("argument too long or contains a NUL byte"));
        }
        if config.timeout.is_zero() || config.timeout > MAX_PREP_TIMEOUT {
            return Err(InvalidConfig("timeout must be in (0, 6 h]"));
        }
        if config
            .binary_sha256
            .as_deref()
            .is_some_and(|digest| !is_sha256_hex(digest))
        {
            return Err(InvalidConfig("binary_sha256 must be 64 lowercase hex"));
        }
        if let Some(dir) = &config.working_dir {
            if !dir.is_dir() {
                return Err(PrepAdapterError::WorkingDirUnavailable(dir.clone()));
            }
        }
        Ok(Self { config })
    }

    pub fn config(&self) -> &PrepAdapterConfig {
        &self.config
    }

    fn validate_request(request: &PrepRequest) -> Result<(), PrepAdapterError> {
        format_tag(request.input_format)?;
        if request.input.is_empty() {
            return Err(PrepAdapterError::InvalidRequest("input is empty"));
        }
        if request.input.len() > MAX_PREP_INPUT_BYTES {
            return Err(PrepAdapterError::InputTooLarge {
                bytes: request.input.len(),
                limit: MAX_PREP_INPUT_BYTES,
            });
        }
        if request
            .policy_flags
            .iter()
            .any(|(key, value)| key.trim().is_empty() || key.contains('\0') || value.contains('\0'))
        {
            return Err(PrepAdapterError::InvalidRequest(
                "policy flag key is empty or text contains a NUL byte",
            ));
        }
        Ok(())
    }

    /// Content-addressed key over: input bytes (SHA-256), input format, role,
    /// policy flags, executable, adapter version, optional binary pin, fixed
    /// arguments and the heavy-atom expectation. The timeout and working
    /// directory are excluded: they bound success or failure, not the content
    /// of a successful output.
    pub fn cache_key(&self, request: &PrepRequest) -> Result<PrepCacheKey, PrepAdapterError> {
        Self::validate_request(request)?;
        let (format, _) = format_tag(request.input_format)?;
        let mut encoder = KeyEncoder(Vec::new());
        encoder.raw(b"fd-chem/prep-adapter/cache-key/v1");
        encoder.field("input_sha256", sha256_hex(&request.input).as_bytes());
        encoder.field("input_format", format.as_bytes());
        encoder.field("role", role_tag(request.role).as_bytes());
        encoder.field(
            "policy_flags",
            &(request.policy_flags.len() as u64).to_le_bytes(),
        );
        for (key, value) in &request.policy_flags {
            encoder.raw(key.as_bytes());
            encoder.raw(value.as_bytes());
        }
        encoder.field(
            "executable",
            self.config.executable.to_string_lossy().as_bytes(),
        );
        encoder.field("adapter_version", self.config.adapter_version.as_bytes());
        encoder.field(
            "binary_sha256",
            self.config
                .binary_sha256
                .as_deref()
                .unwrap_or("unpinned")
                .as_bytes(),
        );
        encoder.field("args", &(self.config.args.len() as u64).to_le_bytes());
        for arg in &self.config.args {
            encoder.raw(arg.as_bytes());
        }
        match &request.expected_heavy_atom_elements {
            Some(elements) => {
                encoder.field("heavy_elements", &(elements.len() as u64).to_le_bytes());
                for element in elements {
                    encoder.raw(element.as_bytes());
                }
            }
            None => encoder.field("heavy_elements", b"none"),
        }
        Ok(PrepCacheKey(sha256_hex(&encoder.0)))
    }

    /// Runs the adapter and validates its output. See the module docs.
    pub fn run(&self, request: &PrepRequest) -> Result<PrepResult, PrepAdapterError> {
        let cache_key = self.cache_key(request)?;
        let (_, extension) = format_tag(request.input_format)?;
        if let Some(dir) = &self.config.working_dir {
            if !dir.is_dir() {
                return Err(PrepAdapterError::WorkingDirUnavailable(dir.clone()));
            }
        }
        let scratch = Scratch::create()?;
        let input_dir = scratch.path.join("in");
        let output_dir = scratch.path.join("out");
        for dir in [&input_dir, &output_dir] {
            create_private_dir(dir)?;
        }
        // Immutable root captured before the child runs; output containment is
        // judged against it, never against a path the child could re-point.
        let original_out_dir = output_dir
            .canonicalize()
            .map_err(io("canonicalize output directory"))?;
        let root_dev = output_device(&original_out_dir)?;
        let input_path = input_dir.join(format!("input.{extension}"));
        create_private_file(&input_path)?
            .write_all(&request.input)
            .map_err(io("write input file"))?;

        // Child stdio goes to private files in a scratch directory outside the
        // adapter output directory: no pipes and no reader threads, so a
        // descendant that inherits stdio cannot block the parent's I/O.
        // The parent keeps its own descriptors and never reopens by path.
        let log_dir = scratch.path.join("log");
        create_private_dir(&log_dir)?;
        let stdout_file = create_private_log(&log_dir.join("stdout"))?;
        let mut stderr_file = create_private_log(&log_dir.join("stderr"))?;
        let stdout_child = stdout_file.try_clone().map_err(io("clone stdout log"))?;
        let stderr_child = stderr_file.try_clone().map_err(io("clone stderr log"))?;

        let mut command = Command::new(&self.config.executable);
        command
            .args(&self.config.args)
            .arg(&input_path)
            .arg(&output_dir)
            .current_dir(self.config.working_dir.as_deref().unwrap_or(&scratch.path))
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout_child))
            .stderr(Stdio::from(stderr_child));
        let started = Instant::now();
        let mut child = command.spawn().map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => {
                PrepAdapterError::ExecutableNotFound(self.config.executable.clone())
            }
            _ => PrepAdapterError::ExecutableNotRunnable {
                path: self.config.executable.clone(),
                error,
            },
        })?;
        // `command` still owns the child-side descriptors; release them.
        drop(command);
        let kill = |child: &mut std::process::Child| {
            // Best effort: the process may have exited in between.
            let _ = child.kill();
            let _ = child.wait();
        };
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => {}
                Err(error) => {
                    kill(&mut child);
                    return Err(PrepAdapterError::Io {
                        what: "wait for adapter",
                        error,
                    });
                }
            }
            for (name, file) in [("stdout", &stdout_file), ("stderr", &stderr_file)] {
                let len = file.metadata().map_or(0, |meta| meta.len());
                if len > MAX_STDIO_LOG_BYTES {
                    kill(&mut child);
                    return Err(PrepAdapterError::OutputTooLarge {
                        file: name.to_owned(),
                        bytes: len,
                        limit: MAX_STDIO_LOG_BYTES,
                    });
                }
            }
            if started.elapsed() >= self.config.timeout {
                kill(&mut child);
                return Err(PrepAdapterError::Timeout {
                    limit: self.config.timeout,
                    stderr: excerpt(&read_log_head(&mut stderr_file)),
                });
            }
            std::thread::sleep(POLL_INTERVAL);
        };
        let elapsed = started.elapsed();
        // A fast-exiting child can flood stdio between the last poll and exit.
        for (name, file) in [("stdout", &stdout_file), ("stderr", &stderr_file)] {
            let len = file.metadata().map_or(0, |meta| meta.len());
            if len > MAX_STDIO_LOG_BYTES {
                return Err(PrepAdapterError::OutputTooLarge {
                    file: name.to_owned(),
                    bytes: len,
                    limit: MAX_STDIO_LOG_BYTES,
                });
            }
        }
        let stderr_bytes = read_log_head(&mut stderr_file);
        if !status.success() {
            return Err(PrepAdapterError::NonZeroExit {
                code: status.code(),
                stderr: excerpt(&stderr_bytes),
            });
        }

        let manifest_text = read_output_text(
            &original_out_dir,
            root_dev,
            Path::new(OUTPUT_MANIFEST_NAME),
            OUTPUT_MANIFEST_NAME,
            OUTPUT_MANIFEST_NAME,
        )?;
        let manifest = parse_manifest(&manifest_text)
            .map_err(|error| PrepAdapterError::InvalidPreparedOutput(error.into()))?;
        let relative =
            manifest
                .pdbqt_path
                .as_deref()
                .ok_or(PrepAdapterError::InvalidPreparedOutput(
                    PrepareError::MissingPdbqtPath,
                ))?;
        let lexically_safe = Path::new(relative)
            .components()
            .all(|part| matches!(part, Component::Normal(_)));
        if !lexically_safe {
            return Err(PrepAdapterError::UnsafeOutputPath(relative.to_owned()));
        }
        let pdbqt_text = read_output_text(
            &original_out_dir,
            root_dev,
            Path::new(relative),
            relative,
            "pdbqt named by manifest",
        )?;
        let molecule = prepare_molecule(&manifest_text, &pdbqt_text)
            .map_err(PrepAdapterError::InvalidPreparedOutput)?;

        let declared = molecule.provenance.role;
        if declared != request.role {
            return Err(PrepAdapterError::RoleMismatch {
                requested: request.role,
                declared,
            });
        }
        let mut previous: Option<u32> = None;
        for (index, atom) in molecule.atoms.iter().enumerate() {
            let serial = atom.raw.serial;
            if let Some(previous) = previous.filter(|previous| *previous >= serial) {
                return Err(PrepAdapterError::AtomsReordered {
                    index,
                    serial,
                    previous,
                });
            }
            previous = Some(serial);
        }
        if let Some(expected) = &request.expected_heavy_atom_elements {
            let found: Vec<&str> = molecule
                .atoms
                .iter()
                .filter(|atom| atom.element != crate::Element::H)
                .map(|atom| atom.element.symbol())
                .collect();
            for heavy_index in 0..expected.len().max(found.len()) {
                let want = expected.get(heavy_index);
                let have = found.get(heavy_index);
                if want.map(String::as_str) != have.copied() {
                    return Err(PrepAdapterError::AtomMappingMismatch {
                        heavy_index,
                        expected: want.cloned(),
                        found: have.map(|symbol| (*symbol).to_owned()),
                    });
                }
            }
        }

        let provenance = PrepProvenance {
            cache_key,
            input_sha256: sha256_hex(&request.input),
            input_format: request.input_format,
            role: request.role,
            executable: self.config.executable.to_string_lossy().into_owned(),
            adapter_version: self.config.adapter_version.clone(),
            args: self.config.args.clone(),
            policy_flags: request.policy_flags.clone(),
            manifest_sha256: sha256_hex(manifest_text.as_bytes()),
            pdbqt_sha256: sha256_hex(pdbqt_text.as_bytes()),
            elapsed,
        };
        Ok(PrepResult {
            molecule,
            manifest_text,
            pdbqt_text,
            provenance,
        })
    }
}

fn io(what: &'static str) -> impl FnOnce(std::io::Error) -> PrepAdapterError {
    move |error| PrepAdapterError::Io { what, error }
}

/// Reads an adapter output file named by `relative` under `root` (the output
/// directory canonicalized before the child ran). Every intermediate component
/// must be a real directory, the final component is opened with
/// `O_NOFOLLOW | O_NONBLOCK` (so symlinks fail and FIFOs cannot block), must be a
/// regular file whose canonical path stays inside `root`, and the read is bounded.
fn read_output_text(
    root: &Path,
    root_dev: u64,
    relative: &Path,
    name: &str,
    missing: &'static str,
) -> Result<String, PrepAdapterError> {
    let unsafe_path = || PrepAdapterError::UnsafeOutputPath(name.to_owned());
    let parts: Vec<&std::ffi::OsStr> = relative
        .components()
        .map(|part| match part {
            Component::Normal(part) => Ok(part),
            _ => Err(unsafe_path()),
        })
        .collect::<Result<_, _>>()?;
    let mut current = root.to_path_buf();
    for (index, part) in parts.iter().enumerate() {
        current.push(part);
        let meta = match fs::symlink_metadata(&current) {
            Ok(meta) => meta,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(PrepAdapterError::MissingOutput(missing));
            }
            Err(error) => {
                return Err(PrepAdapterError::Io {
                    what: "stat adapter output",
                    error,
                })
            }
        };
        let last = index + 1 == parts.len();
        let acceptable = if last { meta.is_file() } else { meta.is_dir() };
        if meta.file_type().is_symlink() || !acceptable {
            return Err(unsafe_path());
        }
    }
    let file = open_regular_nofollow(&current).map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => PrepAdapterError::MissingOutput(missing),
        _ if is_nofollow_error(&error) => unsafe_path(),
        _ => PrepAdapterError::Io {
            what: "open adapter output",
            error,
        },
    })?;
    let regular = file.metadata().is_ok_and(|meta| meta.file_type().is_file());
    let inside = current
        .canonicalize()
        .is_ok_and(|file| file.starts_with(root));
    if !regular || !inside || !descriptor_inside(&file, root, root_dev) {
        return Err(unsafe_path());
    }
    read_text(file, name)
}

/// Validates the opened descriptor itself (not a path that could be re-pointed):
/// on Linux its `/proc/self/fd` target must be a live absolute path under `root`
/// on the same device. Other platforms rely on the path checks alone.
fn descriptor_inside(file: &File, root: &Path, root_dev: u64) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::MetadataExt;
        let Ok(meta) = file.metadata() else {
            return false;
        };
        let Ok(target) = fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())) else {
            return false;
        };
        target.is_absolute()
            && !target.to_string_lossy().ends_with(" (deleted)")
            && target.starts_with(root)
            && meta.dev() == root_dev
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, root, root_dev);
        true
    }
}

/// Device of the output root, captured before the child runs (0 off Linux).
fn output_device(root: &Path) -> Result<u64, PrepAdapterError> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(fs::metadata(root)
            .map_err(io("stat output directory"))?
            .dev())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = root;
        Ok(0)
    }
}

/// `O_NOFOLLOW` on Linux: the platform value differs by architecture.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_NOFOLLOW: i32 = 0x8000;
#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "aarch64", target_arch = "arm"))
))]
const O_NOFOLLOW: i32 = 0x20000;
#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0x800;
#[cfg(target_os = "linux")]
const ELOOP: i32 = 40;

fn is_nofollow_error(error: &std::io::Error) -> bool {
    #[cfg(target_os = "linux")]
    {
        error.raw_os_error() == Some(ELOOP)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = error;
        false
    }
}

/// Opens `path` read-only without following a final symlink and without
/// blocking on a FIFO (Linux); callers must still check `is_file` on the handle.
fn open_regular_nofollow(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(O_NOFOLLOW | O_NONBLOCK);
    }
    options.open(path)
}

/// Reads a bounded UTF-8 file; non-UTF-8 content is reported as I/O invalid data.
fn read_text(file: File, name: &str) -> Result<String, PrepAdapterError> {
    let mut text = Vec::new();
    file.take(MAX_PREP_OUTPUT_BYTES + 1)
        .read_to_end(&mut text)
        .map_err(io("read adapter output"))?;
    if text.len() as u64 > MAX_PREP_OUTPUT_BYTES {
        return Err(PrepAdapterError::OutputTooLarge {
            file: name.to_owned(),
            bytes: text.len() as u64,
            limit: MAX_PREP_OUTPUT_BYTES,
        });
    }
    String::from_utf8(text).map_err(|_| PrepAdapterError::Io {
        what: "adapter output is not UTF-8",
        error: std::io::ErrorKind::InvalidData.into(),
    })
}

/// Creates a directory readable only by the current user (`0o700` on Unix).
fn create_private_dir(path: &Path) -> Result<(), PrepAdapterError> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path).map_err(io("create scratch directory"))
}

/// Creates a new file (never following or truncating an existing one) that is
/// readable only by the current user (`0o600` on Unix).
fn create_private_file(path: &Path) -> Result<File, PrepAdapterError> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path).map_err(io("create scratch file"))
}

/// First bytes of captured stderr as lossy text.
fn excerpt(bytes: &[u8]) -> String {
    let end = bytes.len().min(MAX_STDERR_EXCERPT_BYTES);
    String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
}

/// Creates a private stdio log file; `create_new` fails on any existing path
/// or symlink. The scratch directory owns cleanup, so no extra guard is needed
/// before `try_clone`.
fn create_private_log(path: &Path) -> Result<File, PrepAdapterError> {
    let mut options = OpenOptions::new();
    options.write(true).read(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path).map_err(io("create stdio log"))
}

/// Reads at most [`MAX_STDERR_EXCERPT_BYTES`] from the start of an already-open
/// log descriptor (never reopened by path).
fn read_log_head(file: &mut File) -> Vec<u8> {
    use std::io::{Seek, SeekFrom};
    let mut bytes = Vec::new();
    if file.seek(SeekFrom::Start(0)).is_ok() {
        let _ = file
            .take(MAX_STDERR_EXCERPT_BYTES as u64)
            .read_to_end(&mut bytes);
    }
    bytes
}

/// Per-run scratch directory, removed on drop.
struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn create() -> Result<Self, PrepAdapterError> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "fd-prep-{}-{nanos}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        create_private_dir(&path)?;
        Ok(Self { path })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
