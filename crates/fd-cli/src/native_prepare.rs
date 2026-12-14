//! `prepare-ligand-native`: pure-Rust ligand preparation to `ligand.pdbqt` +
//! `ligand.fdmol` + `preparation.json`.

use crate::native_prep_cache::{self, Bundle, Cache, Kind, Resolved};
use crate::{CliError, Options};
use fd_chem::gateway::SdfVersion;
use fd_chem::native_embedding::{embed, parse_sdf_2d, parse_smiles, EmbedOptions};
use fd_chem::native_ligand::export::{export_ligand, ExportOptions, PDBQT_NAME};
use fd_chem::native_ligand::{
    prepare_sdf_ligand_with_observed_phosphorus, prepare_sdf_ligand_with_stereo_policy,
    HydrogenAddition, HydrogenProvenance, NativeAtomId, NativeLigandOptions, NativeProfile,
    NativeStereoPolicy, ObservedPhosphorusCenter, PreparedLigandSystem, StereoProvenance,
    MAX_SDF_BYTES, STEREO_POLICY_OBSERVED_CARBON_AND_PHOSPHORUS, STEREO_POLICY_OBSERVED_PHOSPHORUS,
};
use fd_chem::{load_prepared_molecule, sha256_hex, Element};
use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

pub(super) const HELP: &str = "ferrumdock prepare-ligand-native (--sdf PATH [--sdf-version v2000|v3000] [--2d] | --smiles TEXT) --out-dir DIR [--seed N] [--scoring vina|vinardo|ad4] [--hydrogens keep|complete] [--observed-v2000-carbon-stereo] [--observed-v2000-phosphorus-stereo] [--cache-dir DIR] [--overwrite]\n\
     Prepare one ligand with the built-in native chemistry (no Python/RDKit/Meeko).\n\
     --sdf reads one 3D record (or a declared 2D record with --2d); --smiles embeds one conformer.\n\
     Writes ligand.pdbqt, ligand.fdmol and preparation.json, then reloads and validates them.\n\
     --hydrogens complete adds missing hydrogens to a 3D SDF only. --seed applies to embedding.\n\
     --observed-v2000-carbon-stereo (3D V2000 --sdf only) admits an ordinary neutral carbon center with explicit atom parity 1/2 and a clear chiral flag only if the source coordinates independently reproduce that parity and are robustly tetrahedral; every other center stays strict. Source atom numbers of such centers are listed in preparation.json.\n\
     --observed-v2000-phosphorus-stereo admits observed neutral all-oxygen P(V) parity in 3D V2000 with explicit hydrogens and vina/vinardo only; receipts identify source atoms and prepared indices.\n\
     --cache-dir reuses a verified content-addressed preparation (key: input digest + options + build fingerprint).\n\
     Existing outputs are never replaced without --overwrite. Defaults: vina, keep, seed 0.\n";

const REPORT_NAME: &str = "preparation.json";

fn exec(error: impl std::fmt::Display) -> CliError {
    CliError::execution(error)
}

pub(crate) enum Source {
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
    stereo: Option<StereoProvenance>,
    phosphorus: Option<(&'static str, Vec<ObservedPhosphorusCenter>)>,
}

/// Cache-admission version of the neutral trivalent-P fail-closed validation.
/// Version 2 also excludes equality proofs across marked carbon substituents.
const TRIVALENT_P_ADMISSION: &str = "trivalent-p-closed-v2";

fn scoring_label(profile: NativeProfile) -> &'static str {
    match profile {
        NativeProfile::Vina => "vina",
        NativeProfile::Vinardo => "vinardo",
        _ => "ad4",
    }
}

/// Source kind, raw-input digest, reported option text and cache-key option text.
fn describe(
    source: &Source,
    profile: NativeProfile,
    hydrogens: HydrogenAddition,
    seed: u64,
    stereo: NativeStereoPolicy,
    phosphorus: bool,
) -> (&'static str, String, String, String) {
    let scoring = scoring_label(profile);
    let (kind, digest, text) = match source {
        Source::Smiles(text) => (
            "smiles",
            sha256_hex(text.as_bytes()),
            format!("native smiles embedding fd-dg-v1 seed={seed} scoring={scoring}"),
        ),
        Source::Sdf2d(bytes) => (
            "sdf-2d",
            sha256_hex(bytes),
            format!("native 2d sdf embedding fd-dg-v1 seed={seed} scoring={scoring}"),
        ),
        Source::Sdf3d(bytes, version) => {
            let addition = match hydrogens {
                HydrogenAddition::ExplicitOnly => "keep",
                HydrogenAddition::CompleteValence => "complete",
            };
            (
                "sdf-3d",
                sha256_hex(bytes),
                match stereo {
                    NativeStereoPolicy::Strict => {
                        format!("native 3d sdf {version:?} scoring={scoring} hydrogens={addition}")
                    }
                    // `validation=monocycle-proof-v1` versions only this opt-in
                    // namespace: entries cached before the isolated-monocycle
                    // equivalence proof are never replayed. Strict text is unchanged.
                    other => format!(
                        "native 3d sdf {version:?} scoring={scoring} hydrogens={addition} stereo={} validation=monocycle-proof-v1",
                        other.identifier()
                    ),
                },
            )
        }
    };
    let text = if phosphorus {
        let policy = if stereo == NativeStereoPolicy::Strict {
            STEREO_POLICY_OBSERVED_PHOSPHORUS
        } else {
            STEREO_POLICY_OBSERVED_CARBON_AND_PHOSPHORUS
        };
        format!("{text} phosphorus-stereo={policy}")
    } else {
        text
    };
    let report = text.to_ascii_lowercase();
    // Every 3D SDF route validates trivalent P; `admission` versions the cache
    // identity only (never the report), so entries cached before that
    // fail-closed rule are unreachable while reported options stay unchanged.
    let cache = if kind == "sdf-3d" {
        format!("{report} admission={TRIVALENT_P_ADMISSION}")
    } else {
        report.clone()
    };
    (kind, digest, report, cache)
}

fn prepare(
    source: Source,
    profile: NativeProfile,
    hydrogens: HydrogenAddition,
    seed: u64,
    stereo: NativeStereoPolicy,
    phosphorus: bool,
) -> Result<Prepared, CliError> {
    let (kind, digest, options_text, _) =
        describe(&source, profile, hydrogens, seed, stereo, phosphorus);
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
    let mut stereo_provenance = None;
    let mut phosphorus_provenance = None;
    let (prep, smiles) = match source {
        Source::Smiles(text) => {
            let graph = parse_smiles(&text).map_err(exec)?;
            (embed_one(&graph)?, Some(text))
        }
        Source::Sdf2d(bytes) => {
            let graph = parse_sdf_2d(&bytes).map_err(exec)?;
            (embed_one(&graph)?, None)
        }
        Source::Sdf3d(bytes, version) => {
            let options = NativeLigandOptions {
                profile,
                hydrogen_addition: hydrogens,
            };
            let prepared = if phosphorus {
                let result =
                    prepare_sdf_ligand_with_observed_phosphorus(&bytes, version, options, stereo)
                        .map_err(exec)?;
                phosphorus_provenance = Some((
                    result.policy_identifier(),
                    result.observed_phosphorus_centers().to_vec(),
                ));
                result.into_preparation()
            } else {
                prepare_sdf_ligand_with_stereo_policy(&bytes, version, options, stereo)
                    .map_err(exec)?
            };
            if stereo != NativeStereoPolicy::Strict {
                stereo_provenance = Some(prepared.stereo_provenance().clone());
            }
            (
                fd_chem::native_ligand::NativeConformerPreparation {
                    charges: prepared.charges().clone(),
                    hydrogens: prepared.hydrogens().to_vec(),
                    prepared: prepared.prepared().clone(),
                },
                None,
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
        options_text,
        stereo: stereo_provenance,
        phosphorus: phosphorus_provenance,
    })
}

/// Validated ligand request shared by `prepare-ligand-native` and
/// `prepare-complex-native`.
pub(crate) struct LigandJob {
    source: Source,
    profile: NativeProfile,
    hydrogens: HydrogenAddition,
    seed: u64,
    stereo: NativeStereoPolicy,
    phosphorus: bool,
}

pub(crate) const LIGAND_SWITCHES: [&str; 3] = [
    "--2d",
    "--observed-v2000-carbon-stereo",
    "--observed-v2000-phosphorus-stereo",
];

pub(crate) const LIGAND_VALUED: [&str; 5] = [
    "--sdf",
    "--sdf-version",
    "--smiles",
    "--seed",
    "--hydrogens",
];

pub(crate) fn profile_from(opt: &Options) -> Result<NativeProfile, CliError> {
    Ok(
        match opt.choice("--scoring", "vina", &["vina", "vinardo", "ad4"])? {
            "vina" => NativeProfile::Vina,
            "vinardo" => NativeProfile::Vinardo,
            _ => NativeProfile::Ad4,
        },
    )
}

pub(crate) fn job_from(
    opt: &Options,
    command: &str,
    profile: NativeProfile,
) -> Result<LigandJob, CliError> {
    let has = |key: &str| opt.values.contains_key(key);
    let hydrogens = match opt.choice("--hydrogens", "keep", &["keep", "complete"])? {
        "keep" => HydrogenAddition::ExplicitOnly,
        _ => HydrogenAddition::CompleteValence,
    };
    let seed = opt.unsigned("--seed", 0, false)?;
    let source = match (opt.values.get("--sdf"), opt.values.get("--smiles")) {
        (Some(_), Some(_)) | (None, None) => {
            return Err(CliError::usage(format!(
                "{command} requires exactly one of --sdf or --smiles"
            )))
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
    let stereo = if opt.switches.contains("--observed-v2000-carbon-stereo") {
        match &source {
            Source::Sdf3d(_, SdfVersion::V2000) => NativeStereoPolicy::ObservedV2000CarbonParity3d,
            _ => {
                return Err(CliError::usage(
                    "--observed-v2000-carbon-stereo applies only to a 3D V2000 --sdf input",
                ))
            }
        }
    } else {
        NativeStereoPolicy::Strict
    };
    let phosphorus = opt.switches.contains("--observed-v2000-phosphorus-stereo");
    if phosphorus
        && (!matches!(source, Source::Sdf3d(_, SdfVersion::V2000))
            || hydrogens != HydrogenAddition::ExplicitOnly
            || !matches!(profile, NativeProfile::Vina | NativeProfile::Vinardo))
    {
        return Err(CliError::usage("--observed-v2000-phosphorus-stereo requires 3D V2000 --sdf, --hydrogens keep and vina or vinardo scoring"));
    }
    Ok(LigandJob {
        source,
        profile,
        hydrogens,
        seed,
        stereo,
        phosphorus,
    })
}

/// Cache lookup or fresh preparation; does not touch the output directory.
pub(crate) fn resolve_job(job: LigandJob, cache: Option<&Cache>) -> Result<Resolved, CliError> {
    let (_, digest, _, cache_text) = describe(
        &job.source,
        job.profile,
        job.hydrogens,
        job.seed,
        job.stereo,
        job.phosphorus,
    );
    native_prep_cache::resolve(cache, Kind::Ligand, &digest, &cache_text, || build(job))
}

fn build(job: LigandJob) -> Result<Bundle, CliError> {
    let prepared = prepare(
        job.source,
        job.profile,
        job.hydrogens,
        job.seed,
        job.stereo,
        job.phosphorus,
    )?;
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

    // Validate in memory before anything is cached or published.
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
    if let Some(stereo) = &prepared.stereo {
        // Additive, opt-in only: default reports stay byte-identical.
        let centers = stereo
            .observed_parity_centers
            .iter()
            .filter_map(|id| match id {
                NativeAtomId::Source(atom) => Some(atom.0.to_string()),
                NativeAtomId::GeneratedHydrogen { .. } => None,
            })
            .collect::<Vec<_>>()
            .join(", ");
        let tail = format!(
            ",\n  \"stereo_policy\": {},\n  \"stereo_coordinates\": {},\n  \"observed_parity_source_atoms\": [{centers}]\n}}\n",
            json_string(stereo.policy_identifier),
            json_string(stereo.coordinates),
        );
        let end = report
            .rfind("\n}\n")
            .ok_or_else(|| exec("malformed report"))?;
        report.truncate(end);
        report.push_str(&tail);
    }
    if let Some((policy, centers)) = &prepared.phosphorus {
        let receipts = centers.iter().map(|c| format!(
            "{{\"source_center\": {}, \"source_ordered_neighbors\": [{}, {}, {}, {}], \"source_terminal_oxo\": {}, \"source_hydroxyl_oxygen\": {}, \"source_hydroxyl_hydrogen\": {}, \"source_bridging_oxygens\": [{}, {}], \"source_parity\": {}, \"parity\": \"{:?}\", \"prepared_center_index\": {}, \"prepared_ordered_neighbor_indices\": [{}, {}, {}, {}]}}",
            c.center.0, c.ordered_neighbors[0].0, c.ordered_neighbors[1].0, c.ordered_neighbors[2].0, c.ordered_neighbors[3].0,
            c.terminal_oxo.0, c.hydroxyl_oxygen.0, c.hydroxyl_hydrogen.0, c.bridging_oxygens[0].0, c.bridging_oxygens[1].0,
            c.source_parity, c.parity, c.prepared_center, c.prepared_ordered_neighbors[0], c.prepared_ordered_neighbors[1], c.prepared_ordered_neighbors[2], c.prepared_ordered_neighbors[3]
        )).collect::<Vec<_>>().join(", ");
        let end = report
            .rfind("\n}\n")
            .ok_or_else(|| exec("malformed report"))?;
        report.truncate(end);
        let _ = write!(
            report,
            ",\n  \"phosphorus_stereo_policy\": {},\n  \"observed_phosphorus_centers\": [{}]\n}}\n",
            json_string(policy),
            receipts
        );
    }
    Ok(Bundle {
        pdbqt: exported.pdbqt,
        fdmol: exported.fdmol,
        report,
    })
}

pub(crate) fn target_names() -> [String; 3] {
    [
        PDBQT_NAME.to_owned(),
        Kind::Ligand.fdmol_name(),
        REPORT_NAME.to_owned(),
    ]
}

/// Atom and active-torsion counts re-derived from the bundle, so hits and
/// misses report identically.
pub(crate) struct Summary {
    pub id: String,
    pub atoms: usize,
    pub torsions: usize,
}

pub(crate) fn summarize(bundle: &Bundle) -> Result<Summary, CliError> {
    let loaded = fd_chem::prepare_molecule(&bundle.fdmol, &bundle.pdbqt).map_err(exec)?;
    Ok(Summary {
        id: loaded.provenance.molecule_id.clone(),
        atoms: loaded.atoms.len(),
        torsions: loaded.active_torsion_count,
    })
}

/// Post-write check through the loader downstream commands use.
pub(crate) fn validate_written(dir: &Path, bundle: &Bundle) -> Result<(), CliError> {
    let reloaded = load_prepared_molecule(&dir.join(Kind::Ligand.fdmol_name())).map_err(exec)?;
    let expected = summarize(bundle)?;
    if reloaded.atoms.len() != expected.atoms
        || reloaded.active_torsion_count != expected.torsions
        || reloaded.provenance.input_sha256 != sha256_hex(bundle.pdbqt.as_bytes())
    {
        return Err(exec("written ligand files failed round-trip validation"));
    }
    Ok(())
}

pub(crate) fn files(bundle: &Bundle) -> [(String, &[u8]); 3] {
    [
        (PDBQT_NAME.to_owned(), bundle.pdbqt.as_bytes()),
        (Kind::Ligand.fdmol_name(), bundle.fdmol.as_bytes()),
        (REPORT_NAME.to_owned(), bundle.report.as_bytes()),
    ]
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
            "--cache-dir",
        ],
        &[
            "--2d",
            "--observed-v2000-carbon-stereo",
            "--observed-v2000-phosphorus-stereo",
            "--overwrite",
        ],
    )?;
    let out_dir = PathBuf::from(
        opt.values
            .get("--out-dir")
            .ok_or_else(|| CliError::usage("prepare-ligand-native requires --out-dir"))?,
    );
    let profile = profile_from(&opt)?;
    let job = job_from(&opt, "prepare-ligand-native", profile)?;
    let overwrite = opt.switches.contains("--overwrite");
    let cache = opt
        .values
        .get("--cache-dir")
        .map(|dir| Cache::open(dir))
        .transpose()?;
    native_prep_cache::ensure_free(&out_dir, &target_names(), overwrite)?;

    let resolved = resolve_job(job, cache.as_ref())?;
    let summary = summarize(&resolved.bundle)?;
    native_prep_cache::publish(&out_dir, &files(&resolved.bundle), overwrite, || {
        validate_written(&out_dir, &resolved.bundle)
    })?;
    native_prep_cache::commit(cache.as_ref(), Kind::Ligand, &resolved)?;
    let cache_note = resolved.cache_key.as_ref().map_or(String::new(), |key| {
        format!(", cache_hit = {}, cache_key = {key}", resolved.cache_hit)
    });
    println!(
        "prepared ligand {}: atoms = {}, active_torsions = {}, out_dir = {}{cache_note}",
        summary.id,
        summary.atoms,
        summary.torsions,
        out_dir.display()
    );
    Ok(())
}

pub(super) const COMPLEX_HELP: &str = "ferrumdock prepare-complex-native (--pdb PATH | --mmcif PATH) [--chains IDs] [--model N] [--altloc CHAR] [--drop-hetero | --allow-fixed-zinc | --allow-fixed-divalent-ions] [--his-state hie|hid|hip] [--termini charged|neutral-n] [--disulfides declared|infer] [--omit-incomplete-outside-box BOX_JSON] [--retain-edo-gol] [--retain-sulfate] [--retain-dms] [--model-gol-oh] [--retain-peg] (--sdf PATH [--sdf-version v2000|v3000] [--2d] [--hydrogens keep|complete] [--observed-v2000-carbon-stereo] [--observed-v2000-phosphorus-stereo] | --smiles TEXT) [--seed N] [--scoring vina|vinardo|ad4] --out-dir DIR [--cache-dir DIR] [--overwrite] [--json]\n\
     Prepare a receptor and a ligand natively in one step. Writes receptor.pdbqt, receptor.fdmol,\n\
     ligand.pdbqt, ligand.fdmol and complex-preparation.json (both reports) to --out-dir.\n\
     Both inputs are prepared and validated before any file is written, so a failure leaves no partial output.\n\
     --allow-fixed-zinc / --allow-fixed-divalent-ions keep explicit source PDB Zn or Zn/Mg/Ca/Mn HETATM sites as fixed +2 ions (PDB, vina/vinardo only; see prepare-receptor-native).\n\
     --retain-edo-gol keeps complete neutral unlinked EDO/GOL HETATM groups as fixed receptor atoms (observed source hydrogens are receipted); --retain-sulfate keeps complete standalone SO4 groups as fixed receptor atoms (PDB, vina/vinardo only, incompatible with --drop-hetero, independent of --retain-edo-gol); --retain-dms keeps standalone neutral DMS HETATM groups (four CCD heavy atoms, modeled or complete observed hydrogens) as fixed receptor components with approximate native charges (PDB, vina/vinardo only, incompatible with --drop-hetero, independent of the other retention flags); --model-gol-oh additionally models the one missing hydroxyl hydrogen of an otherwise complete GOL (implies EDO/GOL retention) and --retain-peg keeps complete standalone PEG groups, both PDB, vina/vinardo only, incompatible with --drop-hetero and receipted in preparation.json; --observed-v2000-carbon-stereo applies the observed-parity carbon rule to a 3D V2000 --sdf; --observed-v2000-phosphorus-stereo applies the observed neutral all-oxygen P(V) parity rule to a 3D V2000 --sdf with explicit hydrogens (vina/vinardo only) and is independent of the carbon option. All are independent opt-ins recorded in the reports and cache identity.\n\
     --scoring applies to both molecules. --cache-dir reuses verified per-molecule preparations.\n";

const COMPLEX_REPORT_NAME: &str = "complex-preparation.json";

pub(super) fn run_complex(args: &[String]) -> Result<(), CliError> {
    let mut valued = vec!["--out-dir", "--termini", "--scoring", "--cache-dir"];
    valued.extend(crate::native_receptor_prepare::RECEPTOR_VALUED);
    valued.extend(LIGAND_VALUED);
    let mut switches = Vec::from(crate::native_receptor_prepare::RECEPTOR_SWITCHES);
    switches.extend(LIGAND_SWITCHES);
    switches.extend(["--overwrite", "--json"]);
    let opt = Options::parse(args, &valued, &switches)?;
    let out_dir = PathBuf::from(
        opt.values
            .get("--out-dir")
            .ok_or_else(|| CliError::usage("prepare-complex-native requires --out-dir"))?,
    );
    let profile = profile_from(&opt)?;
    let receptor_job =
        crate::native_receptor_prepare::job_from(&opt, "prepare-complex-native", profile)?;
    let ligand_job = job_from(&opt, "prepare-complex-native", profile)?;
    let overwrite = opt.switches.contains("--overwrite");
    let cache = opt
        .values
        .get("--cache-dir")
        .map(|dir| Cache::open(dir))
        .transpose()?;
    let names: Vec<String> = [
        Kind::Receptor.pdbqt_name(),
        Kind::Receptor.fdmol_name(),
        Kind::Ligand.pdbqt_name(),
        Kind::Ligand.fdmol_name(),
        COMPLEX_REPORT_NAME.to_owned(),
    ]
    .into();
    native_prep_cache::ensure_free(&out_dir, &names, overwrite)?;

    // Nothing is written (output or cache) until both molecules are valid.
    let receptor = crate::native_receptor_prepare::resolve_job(receptor_job, cache.as_ref())?;
    let ligand = resolve_job(ligand_job, cache.as_ref())?;
    let rs = crate::native_receptor_prepare::summarize(&receptor.bundle)?;
    let ls = summarize(&ligand.bundle)?;
    let note = |r: &Resolved| match &r.cache_key {
        Some(key) => format!(
            "{{\"cache_hit\": {}, \"cache_key\": \"{key}\"}}",
            r.cache_hit
        ),
        None => "null".to_owned(),
    };
    let indent = |text: &str| text.trim_end().replace('\n', "\n    ");
    let report = format!(
        "{{\n  \"schema\": \"ferrumdock-native-complex-preparation-v1\",\n  \"receptor\": {},\n  \"receptor_cache\": {},\n  \"ligand\": {},\n  \"ligand_cache\": {}\n}}\n",
        indent(&receptor.bundle.report),
        note(&receptor),
        indent(&ligand.bundle.report),
        note(&ligand),
    );
    let files: [(String, &[u8]); 5] = [
        (
            Kind::Receptor.pdbqt_name(),
            receptor.bundle.pdbqt.as_bytes(),
        ),
        (
            Kind::Receptor.fdmol_name(),
            receptor.bundle.fdmol.as_bytes(),
        ),
        (Kind::Ligand.pdbqt_name(), ligand.bundle.pdbqt.as_bytes()),
        (Kind::Ligand.fdmol_name(), ligand.bundle.fdmol.as_bytes()),
        (COMPLEX_REPORT_NAME.to_owned(), report.as_bytes()),
    ];
    native_prep_cache::publish(&out_dir, &files, overwrite, || {
        crate::native_receptor_prepare::validate_written(&out_dir, &receptor.bundle)?;
        validate_written(&out_dir, &ligand.bundle)
    })?;
    native_prep_cache::commit(cache.as_ref(), Kind::Receptor, &receptor)?;
    native_prep_cache::commit(cache.as_ref(), Kind::Ligand, &ligand)?;
    if opt.switches.contains("--json") {
        print!("{report}");
    } else {
        println!(
            "prepared complex: receptor {} atoms = {}, ligand {} atoms = {}, out_dir = {}",
            rs.id,
            rs.atoms,
            ls.id,
            ls.atoms,
            out_dir.display()
        );
        for (label, r) in [("receptor", &receptor), ("ligand", &ligand)] {
            if let Some(key) = &r.cache_key {
                println!("{label} cache_hit = {}, cache_key = {key}", r.cache_hit);
            }
        }
    }
    Ok(())
}
