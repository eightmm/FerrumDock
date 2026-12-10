//! `prepare-receptor-native`: pure-Rust standard-protein receptor preparation
//! to `receptor.pdbqt` + `receptor.fdmol` + `preparation.json`.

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
use std::fs::{self, OpenOptions};
use std::io::{Read, Write as _};
use std::path::{Path, PathBuf};

pub(super) const HELP: &str = "ferrumdock prepare-receptor-native (--pdb PATH | --mmcif PATH) --out-dir DIR [--chains IDs] [--model N] [--altloc CHAR] [--drop-hetero] [--his-state hie|hid|hip] [--termini charged|neutral-n] [--scoring vina|vinardo|ad4] [--overwrite]\n\
     Prepare one standard-protein receptor with built-in Gasteiger-Marsili partial charges (no Python/RDKit/Meeko/AmberTools).\n\
     --chains accepts single-character chain IDs (e.g. A or AB). Without --drop-hetero, any HETATM fails closed.\n\
     Writes receptor.pdbqt, receptor.fdmol and preparation.json, then reloads and validates them.\n\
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
            "--pdb",
            "--mmcif",
            "--out-dir",
            "--chains",
            "--model",
            "--altloc",
            "--his-state",
            "--termini",
            "--scoring",
        ],
        &["--drop-hetero", "--overwrite"],
    )?;

    let out_dir = PathBuf::from(
        opt.values
            .get("--out-dir")
            .ok_or_else(|| CliError::usage("prepare-receptor-native requires --out-dir"))?,
    );

    enum InputKind {
        Pdb(String),
        Mmcif(String),
    }
    let input = match (opt.values.get("--pdb"), opt.values.get("--mmcif")) {
        (Some(_), Some(_)) | (None, None) => {
            return Err(CliError::usage(
                "prepare-receptor-native requires exactly one of --pdb or --mmcif",
            ));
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

    let profile = match opt.choice("--scoring", "vina", &["vina", "vinardo", "ad4"])? {
        "vina" => NativeProfile::Vina,
        "vinardo" => NativeProfile::Vinardo,
        _ => NativeProfile::Ad4,
    };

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

    let options = NativeReceptorOptions {
        model,
        chains,
        altloc,
        hetero,
        his_default,
        disulfides: DisulfidePolicy::DeclaredSsbond,
        termini,
        profile,
        hydrogen_policy: HydrogenPolicy::UnitedNonpolarPolarRetained,
        molecule_id: None,
    };

    let (source_kind, path_str) = match &input {
        InputKind::Pdb(p) => ("pdb", p.as_str()),
        InputKind::Mmcif(p) => ("mmcif", p.as_str()),
    };
    let bytes = read_input(path_str)?;
    let receptor = match input {
        InputKind::Pdb(_) => prepare_pdb_receptor(&bytes, &options),
        InputKind::Mmcif(_) => prepare_mmcif_receptor(&bytes, &options),
    }
    .map_err(exec)?;

    let written_sum: f64 = receptor
        .prepared
        .atoms
        .iter()
        .map(|a| a.raw.partial_charge)
        .sum();
    let mol_id = receptor.prepared.provenance.molecule_id.clone();
    let mut report = String::new();
    let _ = write!(
        report,
        "{{\n  \"schema\": \"ferrumdock-native-receptor-preparation-v1\",\n  \"tool\": \"ferrumdock prepare-receptor-native\",\n  \"molecule_id\": {},\n  \"source_kind\": \"{}\",\n  \"source_sha256\": \"{}\",\n  \"options\": {},\n  \"charge_model\": \"{}\",\n  \"residue_count\": {},\n  \"atom_count\": {},\n  \"bond_count\": {},\n  \"disulfide_count\": {},\n  \"peptide_bond_count\": {},\n  \"chain_breaks\": {},\n  \"dropped_hetero_count\": {},\n  \"formal_charge_sum\": {},\n  \"partial_charge_sum_native\": {:.6},\n  \"partial_charge_sum_written\": {:.6},\n  \"receptor_pdbqt_sha256\": \"{}\",\n  \"receptor_fdmol_sha256\": \"{}\"\n}}\n",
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
        receptor.charges.formal_total_e,
        receptor.charges.partial_total_e,
        written_sum,
        receptor.pdbqt_sha256,
        receptor.fdmol_sha256,
    );

    if fs::symlink_metadata(&out_dir).is_ok_and(|m| !m.is_dir()) {
        return Err(CliError::usage(format!(
            "{} exists and is not a directory",
            out_dir.display()
        )));
    }
    fs::create_dir_all(&out_dir).map_err(|e| exec(format!("{}: {e}", out_dir.display())))?;

    let mut written = Written(Vec::new());
    let res = (|| {
        written.create(&targets[0], receptor.pdbqt.as_bytes(), overwrite)?;
        written.create(&targets[1], receptor.fdmol.as_bytes(), overwrite)?;
        written.create(&targets[2], report.as_bytes(), overwrite)?;
        let reloaded = load_prepared_molecule(&targets[1]).map_err(exec)?;
        let expected_sha = sha256_hex(receptor.pdbqt.as_bytes());
        if reloaded.atoms.len() != receptor.prepared.atoms.len()
            || reloaded.provenance.input_sha256 != expected_sha
        {
            return Err(exec("written receptor files failed round-trip validation"));
        }
        Ok(())
    })();
    if let Err(err) = res {
        written.rollback();
        return Err(err);
    }

    println!(
        "prepared receptor {mol_id}: residues = {}, atoms = {}, bonds = {}, disulfides = {}, out_dir = {}",
        receptor.residue_count,
        receptor.prepared.atoms.len(),
        receptor.prepared.bonds.len(),
        receptor.disulfide_count,
        out_dir.display()
    );
    Ok(())
}
