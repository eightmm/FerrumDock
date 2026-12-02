//! `ferrumdock prepare-input`: run an external preparation adapter through
//! [`fd_chem::prep_adapter`] and keep its output only if it validates as an
//! `fdmol-v1` manifest plus PDBQT of the requested role. FerrumDock never
//! prepares, repairs or invents chemistry here.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use fd_chem::gateway::detect_input_format;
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

/// Create a new file; an existing one is never replaced.
fn write_new(path: &Path, text: &str) -> CliResult {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| {
            let message = format!("cannot create {}: {error}", path.display());
            (
                if error.kind() == std::io::ErrorKind::AlreadyExists {
                    2
                } else {
                    1
                },
                message,
            )
        })?;
    file.write_all(text.as_bytes())
        .map_err(|error| (1, format!("cannot write {}: {error}", path.display())))
}

pub fn run(args: &[String]) -> CliResult {
    let args = parse_args(args)?;
    let bytes = read_bounded_file(&args.input)?;
    let detection = detect_input_format(Path::new(&args.input), &bytes)
        .map_err(|error| usage_err(format!("{}: {error}", args.input)))?;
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
        expected_heavy_atom_elements: None,
    };
    let result = adapter.run(&request).map_err(adapter_error)?;

    // Output paths come from the validated manifest; the runner has already
    // rejected anything but plain relative components.
    let manifest = parse_manifest(&result.manifest_text)
        .map_err(|error| usage_err(format!("prepared manifest: {error:?}")))?;
    let relative = manifest
        .pdbqt_path
        .ok_or_else(|| usage_err("prepared manifest names no PDBQT"))?;
    if !Path::new(&relative)
        .components()
        .all(|part| matches!(part, Component::Normal(_)))
        || relative == OUTPUT_MANIFEST_NAME
    {
        return Err(usage_err(format!("unsafe PDBQT path '{relative}'")));
    }
    let manifest_out = args.out_dir.join(OUTPUT_MANIFEST_NAME);
    let pdbqt_out = args.out_dir.join(&relative);
    for target in [&manifest_out, &pdbqt_out] {
        if target.exists() {
            return Err(usage_err(format!(
                "{} already exists; prepare-input never overwrites",
                target.display()
            )));
        }
    }
    for dir in [Some(args.out_dir.as_path()), pdbqt_out.parent()]
        .into_iter()
        .flatten()
        .collect::<BTreeSet<_>>()
    {
        fs::create_dir_all(dir)
            .map_err(|error| (1, format!("cannot create {}: {error}", dir.display())))?;
    }
    write_new(&pdbqt_out, &result.pdbqt_text)?;
    write_new(&manifest_out, &result.manifest_text)?;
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
    print!("{out}");
    Ok(())
}
