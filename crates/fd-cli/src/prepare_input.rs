//! `ferrumdock prepare-input`: run an external preparation adapter through
//! [`fd_chem::prep_adapter`] and keep its output only if it validates as an
//! `fdmol-v1` manifest plus PDBQT of the requested role. FerrumDock never
//! prepares, repairs or invents chemistry here.

use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use fd_chem::gateway::{
    detect_input_format, parse_pdb_raw_records, parse_sdf_v2000, parse_sdf_v3000, parse_xyz,
    InputFormat, PdbDialect,
};
use fd_chem::manifest::parse_manifest;
use fd_chem::prep_adapter::{
    ExternalPrepAdapter, PrepAdapterConfig, PrepAdapterError, PrepRequest, OUTPUT_MANIFEST_NAME,
};
use fd_chem::{load_prepared_molecule, MoleculeRole};

use crate::inspect_input::read_bounded_file;
use crate::manifest::json_escape;

type CliResult = Result<(), (u8, String)>;

const DEFAULT_TIMEOUT_SECS: u64 = 600;

fn usage_err(message: impl Into<String>) -> (u8, String) {
    (2, message.into())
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

/// Unique sibling temp file, removed on drop (the published hard link, if any,
/// keeps the data).
struct Staged(PathBuf);

impl Drop for Staged {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Writes `text` to a fresh sibling of `dest` with `create_new`. The guard is
/// armed only after creation succeeded, so a collision never unlinks a file this
/// run does not own.
fn stage(dest: &Path, text: &str) -> Result<Staged, (u8, String)> {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let name = dest
        .file_name()
        .ok_or_else(|| usage_err(format!("{} has no file name", dest.display())))?
        .to_string_lossy();
    let temp = dest.with_file_name(format!(
        ".{name}.tmp-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|error| (1, format!("cannot create {}: {error}", temp.display())))?;
    let staged = Staged(temp);
    file.write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|error| (1, format!("cannot write {}: {error}", staged.0.display())))?;
    Ok(staged)
}

/// Publishes a staged file with a hard link, which fails if anything (including
/// a symbolic link) already exists at `dest`; readers never see a partial file.
fn publish(staged: &Staged, dest: &Path, rollback: &mut Rollback) -> CliResult {
    fs::hard_link(&staged.0, dest).map_err(|error| {
        (
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                2
            } else {
                1
            },
            format!("cannot create {}: {error}", dest.display()),
        )
    })?;
    // Recorded only once this run owns the link.
    rollback.files.push(dest.to_path_buf());
    Ok(())
}

/// Removes everything created for a run unless [`Rollback::commit`] is called,
/// so a failed preparation never leaves a file that blocks a retry.
#[derive(Default)]
struct Rollback {
    files: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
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
        for file in self.files.iter().rev() {
            let _ = fs::remove_file(file);
        }
        // Only empty directories are removed: pre-existing content stays.
        for dir in self.dirs.iter().rev() {
            let _ = fs::remove_dir(dir);
        }
    }
}

/// Walks every component of `target`: an existing one must be a real directory
/// (symbolic links and files are rejected), a missing one is created and
/// recorded for rollback.
fn ensure_safe_dir(target: &Path, rollback: &mut Rollback) -> CliResult {
    let mut current = PathBuf::new();
    for part in target.components() {
        current.push(part);
        if matches!(
            part,
            Component::RootDir | Component::Prefix(_) | Component::CurDir
        ) {
            continue;
        }
        match fs::symlink_metadata(&current) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(usage_err(format!(
                    "{} is a symbolic link; prepare-input refuses to write through it",
                    current.display()
                )))
            }
            Ok(meta) if meta.is_dir() => {}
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
                rollback.dirs.push(current.clone());
            }
            Err(error) => {
                return Err((1, format!("cannot inspect {}: {error}", current.display())))
            }
        }
    }
    Ok(())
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
    ensure_safe_dir(pdbqt_out.parent().unwrap_or(&args.out_dir), &mut rollback)?;
    let staged_pdbqt = stage(&pdbqt_out, &result.pdbqt_text)?;
    let staged_manifest = stage(&manifest_out, &result.manifest_text)?;
    publish(&staged_pdbqt, &pdbqt_out, &mut rollback)?;
    publish(&staged_manifest, &manifest_out, &mut rollback)?;
    // The kept files must pass the same importer that dock and screen use.
    let reloaded = load_prepared_molecule(&manifest_out).map_err(|error| {
        (
            2,
            format!(
                "{}: written output failed re-import: {error}",
                manifest_out.display()
            ),
        )
    })?;
    let provenance = &result.provenance;
    let atom_count = reloaded.atoms.len();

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
