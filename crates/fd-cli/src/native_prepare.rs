//! `prepare-ligand-native`: pure-Rust ligand preparation to `ligand.pdbqt` +
//! `ligand.fdmol` + `preparation.json`.

use crate::{CliError, Options};
use fd_chem::gateway::SdfVersion;
use fd_chem::native_embedding::{embed, parse_sdf_2d, parse_smiles, EmbedOptions};
use fd_chem::native_ligand::export::{export_ligand, ExportOptions, PDBQT_NAME};
use fd_chem::native_ligand::{
    prepare_sdf_ligand, HydrogenAddition, HydrogenProvenance, NativeLigandOptions, NativeProfile,
    PreparedLigandSystem, MAX_SDF_BYTES,
};
use fd_chem::{load_prepared_molecule, sha256_hex, Element};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write as _};
use std::path::{Path, PathBuf};

pub(super) const HELP: &str = "ferrumdock prepare-ligand-native (--sdf PATH [--sdf-version v2000|v3000] [--2d] | --smiles TEXT) --out-dir DIR [--seed N] [--scoring vina|vinardo|ad4] [--hydrogens keep|complete] [--overwrite]\n\
     Prepare one ligand with the built-in native chemistry (no Python/RDKit/Meeko).\n\
     --sdf reads one 3D record (or a declared 2D record with --2d); --smiles embeds one conformer.\n\
     Writes ligand.pdbqt, ligand.fdmol and preparation.json, then reloads and validates them.\n\
     --hydrogens complete adds missing hydrogens to a 3D SDF only. --seed applies to embedding.\n\
     Existing outputs are never replaced without --overwrite. Defaults: vina, keep, seed 0.\n";

const FDMOL_NAME: &str = "ligand.fdmol";
const REPORT_NAME: &str = "preparation.json";

fn exec(error: impl std::fmt::Display) -> CliError {
    CliError::execution(error)
}

enum Source {
    Sdf3d(Vec<u8>, SdfVersion),
    Sdf2d(Vec<u8>),
    Smiles(String),
}

fn read_sdf(path: &str) -> Result<Vec<u8>, CliError> {
    let path = Path::new(path);
    let meta = fs::metadata(path).map_err(|e| exec(format!("{}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(CliError::usage(format!(
            "{}: native preparation requires a regular file",
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(MAX_SDF_BYTES as u64 + 1).read_to_end(&mut bytes))
        .map_err(|e| exec(format!("{}: {e}", path.display())))?;
    if bytes.len() > MAX_SDF_BYTES {
        return Err(exec(format!(
            "{}: exceeds the {MAX_SDF_BYTES}-byte native SDF limit",
            path.display()
        )));
    }
    Ok(bytes)
}

fn detect_version(bytes: &[u8]) -> SdfVersion {
    let counts = bytes.split(|&b| b == b'\n').nth(3).unwrap_or_default();
    if counts.windows(5).any(|w| w == b"V3000") {
        SdfVersion::V3000
    } else {
        SdfVersion::V2000
    }
}

fn json_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() || !c.is_ascii() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Prepared {
    system: PreparedLigandSystem,
    hydrogens: Vec<HydrogenProvenance>,
    charge_model: String,
    source_kind: &'static str,
    source_sha256: String,
    smiles: Option<String>,
    options_text: String,
}

fn prepare(
    source: Source,
    profile: NativeProfile,
    hydrogens: HydrogenAddition,
    seed: u64,
) -> Result<Prepared, CliError> {
    let scoring = match profile {
        NativeProfile::Vina => "vina",
        NativeProfile::Vinardo => "vinardo",
        _ => "ad4",
    };
    let embed_one = |graph: &fd_chem::native_embedding::Graph| {
        let ensemble = embed(
            graph,
            EmbedOptions {
                seed,
                ..Default::default()
            },
        )
        .map_err(exec)?;
        let conformer = ensemble
            .conformers
            .first()
            .ok_or_else(|| exec("embedding produced no conformer"))?;
        conformer.prepare(graph, profile).map_err(exec)
    };
    let (prep, kind, digest, smiles, options_text) = match source {
        Source::Smiles(text) => {
            let graph = parse_smiles(&text).map_err(exec)?;
            (
                embed_one(&graph)?,
                "smiles",
                sha256_hex(text.as_bytes()),
                Some(text),
                format!("native smiles embedding fd-dg-v1 seed={seed} scoring={scoring}"),
            )
        }
        Source::Sdf2d(bytes) => {
            let graph = parse_sdf_2d(&bytes).map_err(exec)?;
            (
                embed_one(&graph)?,
                "sdf-2d",
                sha256_hex(&bytes),
                None,
                format!("native 2d sdf embedding fd-dg-v1 seed={seed} scoring={scoring}"),
            )
        }
        Source::Sdf3d(bytes, version) => {
            let prepared = prepare_sdf_ligand(
                &bytes,
                version,
                NativeLigandOptions {
                    profile,
                    hydrogen_addition: hydrogens,
                },
            )
            .map_err(exec)?;
            let addition = match hydrogens {
                HydrogenAddition::ExplicitOnly => "keep",
                HydrogenAddition::CompleteValence => "complete",
            };
            (
                fd_chem::native_ligand::NativeConformerPreparation {
                    charges: prepared.charges().clone(),
                    hydrogens: prepared.hydrogens().to_vec(),
                    prepared: prepared.prepared().clone(),
                },
                "sdf-3d",
                sha256_hex(&bytes),
                None,
                format!("native 3d sdf {version:?} scoring={scoring} hydrogens={addition}"),
            )
        }
    };
    Ok(Prepared {
        system: prep.prepared,
        hydrogens: prep.hydrogens,
        charge_model: format!("{:?}", prep.charges.model),
        source_kind: kind,
        source_sha256: digest,
        smiles,
        options_text: options_text.to_ascii_lowercase(),
    })
}

struct Written(Vec<PathBuf>);

impl Written {
    fn create(&mut self, path: &Path, bytes: &[u8], overwrite: bool) -> Result<(), CliError> {
        if overwrite && fs::symlink_metadata(path).is_ok() {
            fs::remove_file(path).map_err(|e| exec(format!("{}: {e}", path.display())))?;
        }
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| exec(format!("{}: {e}", path.display())))?;
        self.0.push(path.to_owned());
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|e| exec(format!("{}: {e}", path.display())))
    }

    fn rollback(&self) {
        for path in &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

pub(super) fn run(args: &[String]) -> Result<(), CliError> {
    let opt = Options::parse(
        args,
        &[
            "--sdf",
            "--sdf-version",
            "--smiles",
            "--out-dir",
            "--seed",
            "--scoring",
            "--hydrogens",
        ],
        &["--2d", "--overwrite"],
    )?;
    let has = |key: &str| opt.values.contains_key(key);
    let out_dir = PathBuf::from(
        opt.values
            .get("--out-dir")
            .ok_or_else(|| CliError::usage("prepare-ligand-native requires --out-dir"))?,
    );
    let profile = match opt.choice("--scoring", "vina", &["vina", "vinardo", "ad4"])? {
        "vina" => NativeProfile::Vina,
        "vinardo" => NativeProfile::Vinardo,
        _ => NativeProfile::Ad4,
    };
    let hydrogens = match opt.choice("--hydrogens", "keep", &["keep", "complete"])? {
        "keep" => HydrogenAddition::ExplicitOnly,
        _ => HydrogenAddition::CompleteValence,
    };
    let seed = opt.unsigned("--seed", 0, false)?;
    let source = match (opt.values.get("--sdf"), opt.values.get("--smiles")) {
        (Some(_), Some(_)) | (None, None) => {
            return Err(CliError::usage(
                "prepare-ligand-native requires exactly one of --sdf or --smiles",
            ))
        }
        (Some(path), None) => {
            let version = match opt.choice("--sdf-version", "auto", &["auto", "v2000", "v3000"])? {
                "v2000" => Some(SdfVersion::V2000),
                "v3000" => Some(SdfVersion::V3000),
                _ => None,
            };
            if opt.switches.contains("--2d") {
                if hydrogens == HydrogenAddition::CompleteValence || version.is_some() {
                    return Err(CliError::usage(
                        "--2d reads the CTfile version itself and always completes hydrogens; \
                         omit --sdf-version and --hydrogens",
                    ));
                }
                Source::Sdf2d(read_sdf(path)?)
            } else {
                let bytes = read_sdf(path)?;
                let version = version.unwrap_or_else(|| detect_version(&bytes));
                Source::Sdf3d(bytes, version)
            }
        }
        (None, Some(text)) => {
            if has("--sdf-version") || opt.switches.contains("--2d") || has("--hydrogens") {
                return Err(CliError::usage(
                    "--sdf-version, --2d and --hydrogens apply only to --sdf",
                ));
            }
            Source::Smiles(text.clone())
        }
    };
    if !matches!(source, Source::Smiles(_) | Source::Sdf2d(_)) && has("--seed") {
        return Err(CliError::usage("--seed applies only to embedding input"));
    }
    let overwrite = opt.switches.contains("--overwrite");

    let targets = [PDBQT_NAME, FDMOL_NAME, REPORT_NAME].map(|name| out_dir.join(name));
    if !overwrite {
        if let Some(path) = targets.iter().find(|p| fs::symlink_metadata(p).is_ok()) {
            return Err(CliError::usage(format!(
                "{} already exists; pass --overwrite to replace it",
                path.display()
            )));
        }
    }

    let prepared = prepare(source, profile, hydrogens, seed)?;
    let id = format!("native-ligand-{}", &prepared.source_sha256[..12]);
    let exported = export_ligand(
        &prepared.system,
        ExportOptions {
            molecule_id: &id,
            preparation_options: &prepared.options_text,
            hydrogens: &prepared.hydrogens,
        },
    )
    .map_err(exec)?;

    // Validate in memory before touching the output directory.
    let loaded = fd_chem::prepare_molecule(&exported.fdmol, &exported.pdbqt).map_err(exec)?;
    let system = &prepared.system;
    let torsions = system.torsions();
    if loaded.atoms.len() != system.atoms().len() || loaded.active_torsion_count != torsions.active
    {
        return Err(exec("exported ligand does not match the prepared system"));
    }
    let formal_sum: i32 = system
        .atoms()
        .iter()
        .map(|a| i32::from(a.formal_charge))
        .sum();
    let native_sum: f64 = system.atoms().iter().map(|a| a.partial_charge_e).sum();
    let written_sum: f64 = loaded.atoms.iter().map(|a| a.raw.partial_charge).sum();
    let hydrogen_count = system
        .atoms()
        .iter()
        .filter(|a| a.element == Element::H)
        .count();
    let pdbqt_sha = sha256_hex(exported.pdbqt.as_bytes());
    let fdmol_sha = sha256_hex(exported.fdmol.as_bytes());
    let mut report = String::new();
    let _ = write!(
        report,
        "{{\n  \"schema\": \"ferrumdock-native-ligand-preparation-v1\",\n  \"tool\": \"ferrumdock prepare-ligand-native\",\n  \"molecule_id\": {},\n  \"source_kind\": \"{}\",\n  \"source_sha256\": \"{}\",\n",
        json_string(&id),
        prepared.source_kind,
        prepared.source_sha256
    );
    if let Some(smiles) = &prepared.smiles {
        let _ = writeln!(report, "  \"smiles\": {},", json_string(smiles));
    }
    let _ = write!(
        report,
        "  \"options\": {},\n  \"charge_model\": \"{}\",\n  \"atom_count\": {},\n  \"retained_hydrogen_count\": {},\n  \"active_torsions\": {},\n  \"torsdof\": {},\n  \"formal_charge_sum\": {},\n  \"partial_charge_sum_native\": {:.6},\n  \"partial_charge_sum_written\": {:.6},\n  \"ligand_pdbqt_sha256\": \"{}\",\n  \"ligand_fdmol_sha256\": \"{}\"\n}}\n",
        json_string(&prepared.options_text),
        prepared.charge_model,
        system.atoms().len(),
        hydrogen_count,
        torsions.active,
        torsions.torsdof,
        formal_sum,
        native_sum,
        written_sum,
        pdbqt_sha,
        fdmol_sha
    );

    if fs::symlink_metadata(&out_dir).is_ok_and(|m| !m.is_dir()) {
        return Err(CliError::usage(format!(
            "{} exists and is not a directory",
            out_dir.display()
        )));
    }
    fs::create_dir_all(&out_dir).map_err(|e| exec(format!("{}: {e}", out_dir.display())))?;
    let mut written = Written(Vec::new());
    let result = (|| {
        written.create(&targets[0], exported.pdbqt.as_bytes(), overwrite)?;
        written.create(&targets[1], exported.fdmol.as_bytes(), overwrite)?;
        written.create(&targets[2], report.as_bytes(), overwrite)?;
        // Reload through the same path-based loader that downstream commands use.
        let reloaded = load_prepared_molecule(&targets[1]).map_err(exec)?;
        if reloaded.atoms.len() != system.atoms().len()
            || reloaded.active_torsion_count != torsions.active
            || reloaded.provenance.input_sha256 != pdbqt_sha
        {
            return Err(exec("written ligand files failed round-trip validation"));
        }
        Ok(())
    })();
    if let Err(error) = result {
        written.rollback();
        return Err(error);
    }
    println!(
        "prepared ligand {id}: atoms = {}, active_torsions = {}, out_dir = {}",
        system.atoms().len(),
        torsions.active,
        out_dir.display()
    );
    Ok(())
}
