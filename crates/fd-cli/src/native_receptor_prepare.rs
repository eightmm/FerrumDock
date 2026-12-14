//! `prepare-receptor-native`: pure-Rust standard-protein receptor preparation
//! to `receptor.pdbqt` + `receptor.fdmol` + `preparation.json`.

use crate::native_prep_cache::{self, Bundle, Cache, Kind, Resolved};
use crate::{CliError, Options};
use fd_chem::gateway::PdbModelSelection;
use fd_chem::native_ligand::NativeProfile;
use fd_chem::native_receptor::export::{FDMOL_NAME, PDBQT_NAME};
use fd_chem::native_receptor::{
    prepare_mmcif_receptor, prepare_pdb_receptor, AltlocPolicy, DisulfidePolicy, HeteroPolicy,
    HistidineState, NativeReceptorOptions, TerminiPolicy, MAX_RECEPTOR_BYTES,
};
use fd_chem::{load_prepared_molecule, sha256_hex, HydrogenPolicy};
use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

pub(super) const HELP: &str = "ferrumdock prepare-receptor-native (--pdb PATH | --mmcif PATH) --out-dir DIR [--chains IDs] [--model N] [--altloc CHAR] [--drop-hetero] [--his-state hie|hid|hip] [--termini charged|neutral-n] [--disulfides declared|infer] [--omit-incomplete-outside-box BOX_JSON] [--scoring vina|vinardo|ad4] [--cache-dir DIR] [--overwrite]\n\
     Prepare one standard-protein receptor with built-in Gasteiger-Marsili partial charges (no Python/RDKit/Meeko/AmberTools).\n\
     --chains accepts single-character chain IDs (e.g. A or AB). Without --drop-hetero, any HETATM fails closed.\n\
     --disulfides infer also bonds undeclared CYS SG pairs < 2.5 A where each SG has exactly one such contact (an SG with 2+ contacts fails closed; pairs < 1.6 A fail closed).\n\
     --omit-incomplete-outside-box omits residues with missing heavy atoms only if > 8 A from the box ({center,size}); closer ones fail closed.\n\
     Writes receptor.pdbqt, receptor.fdmol and preparation.json, then reloads and validates them.\n\
     --cache-dir reuses a verified content-addressed preparation (key: input digest + options + build fingerprint).\n\
     Existing outputs are never replaced without --overwrite. Defaults: his=hie, termini=charged, scoring=vina.\n";

const REPORT_NAME: &str = "preparation.json";

fn exec(error: impl std::fmt::Display) -> CliError {
    CliError::execution(error)
}

fn read_input(path: &str) -> Result<Vec<u8>, CliError> {
    let p = Path::new(path);
    let meta = fs::metadata(p).map_err(|e| exec(format!("{}: {e}", p.display())))?;
    if !meta.is_file() {
        return Err(CliError::usage(format!(
            "{}: native receptor preparation requires a regular file",
            p.display()
        )));
    }
    let mut bytes = Vec::new();
    fs::File::open(p)
        .and_then(|f| {
            f.take(MAX_RECEPTOR_BYTES as u64 + 1)
                .read_to_end(&mut bytes)
        })
        .map_err(|e| exec(format!("{}: {e}", p.display())))?;
    if bytes.len() > MAX_RECEPTOR_BYTES {
        return Err(exec(format!(
            "{}: exceeds the {MAX_RECEPTOR_BYTES}-byte native receptor limit",
            p.display()
        )));
    }
    Ok(bytes)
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

pub(crate) enum InputKind {
    Pdb(String),
    Mmcif(String),
}

/// Validated receptor request shared by `prepare-receptor-native` and
/// `prepare-complex-native`.
pub(crate) struct ReceptorJob {
    input: InputKind,
    options: NativeReceptorOptions,
}

pub(crate) const RECEPTOR_VALUED: [&str; 8] = [
    "--pdb",
    "--mmcif",
    "--chains",
    "--model",
    "--altloc",
    "--his-state",
    "--disulfides",
    "--omit-incomplete-outside-box",
];

pub(crate) fn job_from(
    opt: &Options,
    command: &str,
    profile: NativeProfile,
) -> Result<ReceptorJob, CliError> {
    let input = match (opt.values.get("--pdb"), opt.values.get("--mmcif")) {
        (Some(_), Some(_)) | (None, None) => {
            return Err(CliError::usage(format!(
                "{command} requires exactly one of --pdb or --mmcif"
            )));
        }
        (Some(p), None) => InputKind::Pdb(p.clone()),
        (None, Some(p)) => InputKind::Mmcif(p.clone()),
    };

    let chains = match opt.values.get("--chains") {
        None => None,
        Some(raw) => {
            let cleaned: Vec<char> = raw.chars().filter(|&c| c != ',').collect();
            if cleaned.is_empty() || !cleaned.iter().all(|c| c.is_ascii_alphanumeric()) {
                return Err(CliError::usage(
                    "--chains must list one or more ASCII chain characters (e.g. A or A,B)",
                ));
            }
            Some(cleaned)
        }
    };

    let model = match opt.values.get("--model") {
        None => PdbModelSelection::NoModelRecords,
        Some(raw) => {
            let n: i64 = raw
                .parse()
                .map_err(|_| CliError::usage(format!("invalid --model value {raw:?}")))?;
            PdbModelSelection::Model(n)
        }
    };

    let altloc = match opt.values.get("--altloc") {
        None => AltlocPolicy::RejectAmbiguous,
        Some(raw) => {
            let mut chars = raw.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) if c.is_ascii() => AltlocPolicy::Select(c),
                _ => {
                    return Err(CliError::usage("--altloc must be a single ASCII character"));
                }
            }
        }
    };

    let hetero = if opt.switches.contains("--drop-hetero") {
        HeteroPolicy::DropSelected
    } else {
        HeteroPolicy::Reject
    };

    let his_default = match opt.choice("--his-state", "hie", &["hie", "hid", "hip"])? {
        "hie" => HistidineState::Hie,
        "hid" => HistidineState::Hid,
        _ => HistidineState::Hip,
    };

    let termini = match opt.choice("--termini", "charged", &["charged", "neutral-n"])? {
        "charged" => TerminiPolicy::Charged,
        _ => TerminiPolicy::NeutralN,
    };

    let disulfides = match opt.choice("--disulfides", "declared", &["declared", "infer"])? {
        "declared" => DisulfidePolicy::Declared,
        _ => DisulfidePolicy::Infer,
    };

    let omit_incomplete_outside_box = opt
        .values
        .get("--omit-incomplete-outside-box")
        .map(|path| {
            crate::dock::load_box_json(path).map_err(|(code, message)| CliError { message, code })
        })
        .transpose()?;

    let options = NativeReceptorOptions {
        model,
        chains,
        altloc,
        hetero,
        his_default,
        disulfides,
        termini,
        profile,
        hydrogen_policy: HydrogenPolicy::UnitedNonpolarPolarRetained,
        molecule_id: None,
        omit_incomplete_outside_box,
    };
    Ok(ReceptorJob { input, options })
}

pub(crate) fn resolve_job(job: ReceptorJob, cache: Option<&Cache>) -> Result<Resolved, CliError> {
    let (source_kind, path_str) = match &job.input {
        InputKind::Pdb(p) => ("pdb", p.as_str()),
        InputKind::Mmcif(p) => ("mmcif", p.as_str()),
    };
    let bytes = read_input(path_str)?;
    // Every option that affects the output, via Debug of the typed values.
    let options_text = format!(
        "{source_kind} {:?} disulfide_policy={:?} omit_incomplete_outside_box={} min_distance={:?}",
        job.options,
        job.options.disulfides,
        job.options
            .omit_incomplete_outside_box
            .as_ref()
            .map_or_else(
                || "none".to_owned(),
                |b| format!("center={:?},size={:?}", b.center, b.size)
            ),
        fd_chem::native_receptor::OMIT_INCOMPLETE_MIN_DISTANCE_ANGSTROM
    );
    native_prep_cache::resolve(
        cache,
        Kind::Receptor,
        &sha256_hex(&bytes),
        &options_text,
        || build(&job, source_kind, &bytes),
    )
}

fn build(job: &ReceptorJob, source_kind: &str, bytes: &[u8]) -> Result<Bundle, CliError> {
    let options = &job.options;
    let receptor = match job.input {
        InputKind::Pdb(_) => prepare_pdb_receptor(bytes, options),
        InputKind::Mmcif(_) => prepare_mmcif_receptor(bytes, options),
    }
    .map_err(exec)?;

    let written_sum: f64 = receptor
        .prepared
        .atoms
        .iter()
        .map(|a| a.raw.partial_charge)
        .sum();
    let mol_id = receptor.prepared.provenance.molecule_id.clone();
    let inferred_json = format!(
        "[{}]",
        receptor
            .inferred_disulfides
            .iter()
            .map(|d| {
                format!(
                    "{{\"first\": {}, \"second\": {}, \"sg_distance_angstrom\": {:.3}}}",
                    json_string(&d.first.to_string()),
                    json_string(&d.second.to_string()),
                    d.sg_distance_angstrom
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    );
    let omitted_json = format!(
        "[{}]",
        receptor
            .omitted_incomplete_residues
            .iter()
            .map(|r| {
                let atoms = r
                    .missing_atoms
                    .iter()
                    .map(|a| json_string(a))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "{{\"chain\": {}, \"resseq\": {}, \"insertion_code\": {}, \"resname\": {}, \"missing_atoms\": [{atoms}], \"min_distance_to_box_angstrom\": {:.3}}}",
                    json_string(&r.chain.to_string()),
                    r.residue_seq,
                    r.insertion_code
                        .map_or_else(|| "null".to_owned(), |c| json_string(&c.to_string())),
                    json_string(&r.residue_name),
                    r.min_distance_to_box_angstrom
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    );
    let mut report = String::new();
    let _ = write!(
        report,
        "{{\n  \"schema\": \"ferrumdock-native-receptor-preparation-v1\",\n  \"tool\": \"ferrumdock prepare-receptor-native\",\n  \"molecule_id\": {},\n  \"source_kind\": \"{}\",\n  \"source_sha256\": \"{}\",\n  \"options\": {},\n  \"charge_model\": \"{}\",\n  \"residue_count\": {},\n  \"atom_count\": {},\n  \"bond_count\": {},\n  \"disulfide_count\": {},\n  \"peptide_bond_count\": {},\n  \"chain_breaks\": {},\n  \"dropped_hetero_count\": {},\n  \"inferred_disulfides\": {},\n  \"omitted_incomplete_residues\": {},\n  \"formal_charge_sum\": {},\n  \"partial_charge_sum_native\": {:.6},\n  \"partial_charge_sum_written\": {:.6},\n  \"receptor_pdbqt_sha256\": \"{}\",\n  \"receptor_fdmol_sha256\": \"{}\"\n}}\n",
        json_string(&mol_id),
        source_kind,
        receptor.source_sha256,
        json_string(&receptor.prepared.provenance.preparation_options),
        receptor.charges.model,
        receptor.residue_count,
        receptor.prepared.atoms.len(),
        receptor.prepared.bonds.len(),
        receptor.disulfide_count,
        receptor.peptide_bond_count,
        receptor.chain_breaks,
        receptor.dropped_hetero_count,
        inferred_json,
        omitted_json,
        receptor.charges.formal_total_e,
        receptor.charges.partial_total_e,
        written_sum,
        receptor.pdbqt_sha256,
        receptor.fdmol_sha256,
    );
    Ok(Bundle {
        pdbqt: receptor.pdbqt,
        fdmol: receptor.fdmol,
        report,
    })
}

pub(crate) fn target_names() -> [String; 3] {
    [
        PDBQT_NAME.to_owned(),
        FDMOL_NAME.to_owned(),
        REPORT_NAME.to_owned(),
    ]
}

pub(crate) struct Summary {
    pub id: String,
    pub residues: String,
    pub atoms: usize,
    pub bonds: usize,
}

pub(crate) fn summarize(bundle: &Bundle) -> Result<Summary, CliError> {
    let loaded = fd_chem::prepare_molecule(&bundle.fdmol, &bundle.pdbqt).map_err(exec)?;
    let count = |key: &str| {
        bundle
            .report
            .lines()
            .find_map(|l| l.trim().strip_prefix(&format!("\"{key}\": ")))
            .map_or("?", |v| v.trim_end_matches(','))
            .to_owned()
    };
    Ok(Summary {
        id: loaded.provenance.molecule_id.clone(),
        residues: count("residue_count"),
        atoms: loaded.atoms.len(),
        bonds: loaded.bonds.len(),
    })
}

pub(crate) fn validate_written(dir: &Path, bundle: &Bundle) -> Result<(), CliError> {
    let reloaded = load_prepared_molecule(&dir.join(FDMOL_NAME)).map_err(exec)?;
    let expected = summarize(bundle)?;
    if reloaded.atoms.len() != expected.atoms
        || reloaded.provenance.input_sha256 != sha256_hex(bundle.pdbqt.as_bytes())
    {
        return Err(exec("written receptor files failed round-trip validation"));
    }
    Ok(())
}

pub(crate) fn files(bundle: &Bundle) -> [(String, &[u8]); 3] {
    [
        (PDBQT_NAME.to_owned(), bundle.pdbqt.as_bytes()),
        (FDMOL_NAME.to_owned(), bundle.fdmol.as_bytes()),
        (REPORT_NAME.to_owned(), bundle.report.as_bytes()),
    ]
}

pub(super) fn run(args: &[String]) -> Result<(), CliError> {
    let opt = Options::parse(
        args,
        &[
            "--pdb",
            "--mmcif",
            "--out-dir",
            "--chains",
            "--model",
            "--altloc",
            "--his-state",
            "--disulfides",
            "--omit-incomplete-outside-box",
            "--termini",
            "--scoring",
            "--cache-dir",
        ],
        &["--drop-hetero", "--overwrite"],
    )?;
    let out_dir = PathBuf::from(
        opt.values
            .get("--out-dir")
            .ok_or_else(|| CliError::usage("prepare-receptor-native requires --out-dir"))?,
    );
    let profile = crate::native_prepare::profile_from(&opt)?;
    let job = job_from(&opt, "prepare-receptor-native", profile)?;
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
    native_prep_cache::commit(cache.as_ref(), Kind::Receptor, &resolved)?;
    let cache_note = resolved.cache_key.as_ref().map_or(String::new(), |key| {
        format!(", cache_hit = {}, cache_key = {key}", resolved.cache_hit)
    });
    println!(
        "prepared receptor {}: residues = {}, atoms = {}, bonds = {}, out_dir = {}{cache_note}",
        summary.id,
        summary.residues,
        summary.atoms,
        summary.bonds,
        out_dir.display()
    );
    Ok(())
}
