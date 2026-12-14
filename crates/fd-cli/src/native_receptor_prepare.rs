//! `prepare-receptor-native`: pure-Rust standard-protein receptor preparation
//! to `receptor.pdbqt` + `receptor.fdmol` + `preparation.json`.

use crate::native_prep_cache::{self, Bundle, Cache, Kind, Resolved};
use crate::{CliError, Options};
use fd_chem::gateway::PdbModelSelection;
use fd_chem::native_ligand::NativeProfile;
use fd_chem::native_receptor::export::{FDMOL_NAME, PDBQT_NAME};
use fd_chem::native_receptor::{
    prepare_mmcif_receptor, prepare_pdb_receptor, prepare_pdb_receptor_composed,
    prepare_pdb_receptor_retaining_dms, prepare_pdb_receptor_retaining_solvent,
    prepare_pdb_receptor_retaining_solvent_and_sulfate, prepare_pdb_receptor_retaining_sulfate,
    AltlocPolicy, DisulfidePolicy, DmsComposition, FixedIonPolicy, HeteroPolicy, HistidineState,
    ModeledSolventHydrogen, NativeReceptorOptions, ReceptorComposition, RetainedSolventGroup,
    SolventSourceHydrogenDisposition, TerminiPolicy, MAX_RECEPTOR_BYTES, MODELED_GOL_OH_POLICY,
    RETAINED_DMS_POLICY, RETAINED_PEG_POLICY, RETAINED_SULFATE_POLICY,
};
use fd_chem::{load_prepared_molecule, sha256_hex, HydrogenPolicy};
use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

pub(super) const HELP: &str = "ferrumdock prepare-receptor-native (--pdb PATH | --mmcif PATH) --out-dir DIR [--chains IDs] [--model N] [--altloc CHAR] [--drop-hetero | --allow-fixed-zinc | --allow-fixed-divalent-ions] [--his-state hie|hid|hip] [--termini charged|neutral-n] [--disulfides declared|infer] [--omit-incomplete-outside-box BOX_JSON] [--retain-edo-gol] [--retain-sulfate] [--retain-dms] [--model-gol-oh] [--retain-peg] [--scoring vina|vinardo|ad4] [--cache-dir DIR] [--overwrite]\n\
     Prepare one standard-protein receptor with built-in Gasteiger-Marsili partial charges (no Python/RDKit/Meeko/AmberTools).\n\
     --allow-fixed-zinc and --allow-fixed-divalent-ions (mutually exclusive, PDB only, vina/vinardo only, incompatible with --drop-hetero) keep explicit source HETATM records as bond-free fixed +2 ions (--allow-fixed-zinc: Zn only; --allow-fixed-divalent-ions: Zn, Mg, Ca, Mn; an ion-free PDB prepares as usual);\n\
     each needs exact PDB element and matching atom/residue name (ZN, MG, CA, MN), a 2+ charge, occupancy 1.00, no altloc/residue/coordinate collision and no CONECT/LINK/SLTBRG. Not usable with AD4 or FerrumScore.\n\
     --chains accepts single-character chain IDs (e.g. A or AB). By default HETATM input fails closed. --drop-hetero is a separate path that drops HETATM records and retains none. The --retain-* switches and --model-gol-oh are independent opt-ins that may be combined with each other and with at most one --allow-fixed-* flag, but not with --drop-hetero. With any retention or fixed-ion opt-in, a HETATM that no selected option admits still fails closed, and each selected class keeps its own requirements.\n\
     --retain-edo-gol (PDB only, vina/vinardo only, incompatible with --drop-hetero) keeps every complete, neutral, unlinked standard EDO/GOL HETATM group as fixed receptor atoms with the exact CCD C/O graph; any partial, altloc, charged or linked group fails closed. Source and output atom identity of each group is listed in preparation.json, together with the observed source-hydrogen receipts (named parent, source ordinal, retained or merged output identity, transferred charge) when a group carries its complete CCD hydrogen set, or an explicit modeled-heavy-only marker when hydrogens were generated; a partial or invalid hydrogen set fails closed. It composes with --allow-fixed-*, --disulfides and --omit-incomplete-outside-box.\n\
     --retain-sulfate (PDB only, vina/vinardo only, incompatible with --drop-hetero; independent of --retain-edo-gol and --allow-fixed-*) keeps every complete standalone SO4 HETATM group (exactly S,O1-O4, no hydrogen/altloc/partial occupancy/link, CCD graph, formal charges O3/O4 -1) as a fixed receptor component with approximate native charges (domain native-gasteiger12-sulfate-approx-v1; AD4/FerrumScore refuse it). A non-qualifying SO4 group fails closed. preparation.json lists policy so4-ccd-v1, the group count (0 when requested but absent), per-atom source identity (name, serial, line, ordinal), declared and assigned formal charges, native partial charges and output serials.\n\
     --model-gol-oh (PDB only, vina/vinardo only, incompatible with --drop-hetero; implies EDO/GOL retention, independent of --retain-edo-gol and the other retention flags) also admits a standard GOL group missing exactly one hydroxyl hydrogen (seven observed hydrogens, the absent one HO1/HO2/HO3) and models that one hydrogen; every other fault still fails closed. preparation.json adds modeled_gol_oh_policy gol-missing-oh-modeled-v1, modeled_gol_oh_count (0 when requested but absent) and per-hydrogen source/output mapping (source_serial null: modeled, never one of the observed retained_solvent_groups source_hydrogens). AD4/FerrumScore refuse it.\n\
     --retain-peg (PDB only, vina/vinardo only, incompatible with --drop-hetero; independent of --retain-edo-gol, which stays off unless requested) keeps every complete standalone neutral PEG HETATM group (seven CCD heavy atoms, either alone with the ten hydrogens modeled or with the complete ten observed hydrogens) as a fixed receptor component with generic Gasteiger charges. A non-qualifying PEG group fails closed. preparation.json adds retained_peg_policy peg-ccd-v1, retained_peg_group_count (0 when requested but absent) and per-group source/output identity with hydrogen_source modeled-heavy-only or observed-source. AD4/FerrumScore refuse it. Both flags use one composed typed preparation; omitting them leaves every artifact and cache key unchanged.\n\
     --retain-dms (PDB only, vina/vinardo only, incompatible with --drop-hetero; independent of --retain-edo-gol, --retain-sulfate and --allow-fixed-*) keeps every standalone neutral DMS HETATM group (exactly the four CCD heavy atoms S, O, C1, C2, either alone with the six methyl hydrogens modeled, or with the complete six observed H11-H13/H21-H23; occupancy 1.00, no altloc, no LINK/SLTBRG, CCD S=O/S-C1/S-C2 graph, sulfoxide geometry windows) as a fixed receptor component with approximate native charges (domain native-gasteiger12-dms-approx-v1; AD4/FerrumScore refuse it). A non-qualifying DMS group fails closed. preparation.json lists policy dms-ccd-v1, the charge domain, the group count (0 when requested but absent), per-group source identity and output serials, and either hydrogen_source modeled-heavy-only or observed-source with each source hydrogen's retained/merged disposition and transferred charge.\n\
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
    retain_solvent: bool,
    retain_sulfate: bool,
    retain_dms: bool,
    model_gol_oh: bool,
    retain_peg: bool,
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

pub(crate) const RECEPTOR_SWITCHES: [&str; 8] = [
    "--retain-edo-gol",
    "--retain-sulfate",
    "--retain-dms",
    "--model-gol-oh",
    "--retain-peg",
    "--drop-hetero",
    "--allow-fixed-zinc",
    "--allow-fixed-divalent-ions",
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

    let allow_zn = opt.switches.contains("--allow-fixed-zinc");
    let allow_divalent = opt.switches.contains("--allow-fixed-divalent-ions");
    if allow_zn && allow_divalent {
        return Err(CliError::usage(
            "--allow-fixed-zinc and --allow-fixed-divalent-ions are mutually exclusive",
        ));
    }
    let fixed_ions = if let Some((flag, policy)) = allow_zn
        .then_some(("--allow-fixed-zinc", FixedIonPolicy::ZincPdbHetatm))
        .or_else(|| {
            allow_divalent.then_some((
                "--allow-fixed-divalent-ions",
                FixedIonPolicy::DivalentPdbHetatm,
            ))
        }) {
        if opt.switches.contains("--drop-hetero") {
            return Err(CliError::usage(format!(
                "{flag} is incompatible with --drop-hetero"
            )));
        }
        if matches!(input, InputKind::Mmcif(_)) {
            return Err(CliError::usage(format!(
                "{flag} requires --pdb; mmCIF struct_conn is not handled"
            )));
        }
        if !matches!(profile, NativeProfile::Vina | NativeProfile::Vinardo) {
            return Err(CliError::usage(format!(
                "{flag} supports only --scoring vina or vinardo"
            )));
        }
        policy
    } else {
        FixedIonPolicy::None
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

    let retain_solvent = opt.switches.contains("--retain-edo-gol");
    let retain_sulfate = opt.switches.contains("--retain-sulfate");
    let retain_dms = opt.switches.contains("--retain-dms");
    let model_gol_oh = opt.switches.contains("--model-gol-oh");
    let retain_peg = opt.switches.contains("--retain-peg");
    for (enabled, flag) in [
        (retain_solvent, "--retain-edo-gol"),
        (retain_sulfate, "--retain-sulfate"),
        (retain_dms, "--retain-dms"),
        (model_gol_oh, "--model-gol-oh"),
        (retain_peg, "--retain-peg"),
    ] {
        if !enabled {
            continue;
        }
        if opt.switches.contains("--drop-hetero") {
            return Err(CliError::usage(format!(
                "{flag} is incompatible with --drop-hetero"
            )));
        }
        if matches!(input, InputKind::Mmcif(_)) {
            return Err(CliError::usage(format!(
                "{flag} requires --pdb; mmCIF linkage is not handled"
            )));
        }
        if !matches!(profile, NativeProfile::Vina | NativeProfile::Vinardo) {
            return Err(CliError::usage(format!(
                "{flag} supports only --scoring vina or vinardo"
            )));
        }
    }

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
        fixed_ions,
    };
    Ok(ReceptorJob {
        input,
        options,
        retain_solvent,
        retain_sulfate,
        retain_dms,
        model_gol_oh,
        retain_peg,
    })
}

/// Every option that affects the output, via Debug of the typed values.
fn cache_options_text(job: &ReceptorJob, source_kind: &str) -> String {
    let mut options_text = format!(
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
    // Requested policy is part of the cache identity even if no group exists.
    // The solvent token carries the report revision (`report=source-h-v1`:
    // observed source-hydrogen receipts) so entries cached before those fields
    // existed are never replayed; the default (unrequested) text is unchanged.
    if job.retain_solvent {
        options_text.push_str(" retain-solvent=edo-gol-ccd-v1 report=source-h-v1");
    }
    if job.retain_sulfate {
        let _ = write!(options_text, " retain-sulfate={RETAINED_SULFATE_POLICY}");
    }
    if job.retain_dms {
        let _ = write!(options_text, " retain-dms={RETAINED_DMS_POLICY}");
    }
    // Appended after the older tokens so every legacy text stays a prefix.
    // Each bit is versioned (`report=`) and independent of `retain-solvent`.
    if job.model_gol_oh {
        let _ = write!(
            options_text,
            " model-gol-oh={MODELED_GOL_OH_POLICY} report=modeled-gol-oh-v1"
        );
    }
    if job.retain_peg {
        let _ = write!(
            options_text,
            " retain-peg={RETAINED_PEG_POLICY} report=peg-v1"
        );
    }
    options_text
}

pub(crate) fn resolve_job(job: ReceptorJob, cache: Option<&Cache>) -> Result<Resolved, CliError> {
    let (source_kind, path_str) = match &job.input {
        InputKind::Pdb(p) => ("pdb", p.as_str()),
        InputKind::Mmcif(p) => ("mmcif", p.as_str()),
    };
    let bytes = read_input(path_str)?;
    let options_text = cache_options_text(&job, source_kind);
    native_prep_cache::resolve(
        cache,
        Kind::Receptor,
        &sha256_hex(&bytes),
        &options_text,
        || build(&job, source_kind, &bytes),
    )
}

fn json_list<T>(items: &[T], f: impl Fn(&T) -> String) -> String {
    items.iter().map(f).collect::<Vec<_>>().join(", ")
}

fn source_hydrogen_json(h: &fd_chem::native_receptor::RetainedSolventSourceHydrogen) -> String {
    let disposition = match &h.disposition {
        SolventSourceHydrogenDisposition::Retained { output_serial } => format!(
            "\"output_identity\": \"retained\", \"output_serial\": {output_serial}, \"merged_parent_output_serial\": null, \"transferred_charge_e\": null"
        ),
        SolventSourceHydrogenDisposition::MergedIntoParent {
            parent_output_serial,
            transferred_charge_e,
        } => format!(
            "\"output_identity\": \"merged-into-parent\", \"output_serial\": null, \"merged_parent_output_serial\": {parent_output_serial}, \"transferred_charge_e\": {transferred_charge_e:.6}"
        ),
    };
    format!(
        "{{\"atom_name\": {}, \"parent_atom_name\": {}, \"source_serial\": {}, \"source_line\": {}, \"source_ordinal\": {}, \"source_formal_charge\": {}, {disposition}}}",
        json_string(&h.atom_name),
        json_string(&h.parent_atom_name),
        h.source_serial,
        h.source_line,
        h.source_ordinal,
        h.source_formal_charge
            .map_or_else(|| "null".to_owned(), |c| c.to_string()),
    )
}

fn solvent_group_json(g: &RetainedSolventGroup) -> String {
    let join = |v: &mut dyn Iterator<Item = String>| v.collect::<Vec<_>>().join(", ");
    format!(
        "    {{\"model\": {}, \"chain\": {}, \"residue_name\": {}, \"residue_seq\": {}, \"insertion_code\": {}, \"atom_names\": [{}], \"source_serials\": [{}], \"source_lines\": [{}], \"output_serials\": [{}], \"hydrogen_source\": {}, \"source_hydrogens\": [{}]}}",
        g.model.map_or("null".to_owned(), |m| m.to_string()),
        json_string(&g.chain.to_string()),
        json_string(&g.residue_name),
        g.residue_seq,
        g.insertion_code
            .map_or("null".to_owned(), |c| json_string(&c.to_string())),
        join(&mut g.atom_names.iter().map(|n| json_string(n))),
        join(&mut g.source_serials.iter().map(|n| n.to_string())),
        join(&mut g.source_lines.iter().map(|n| n.to_string())),
        join(&mut g.output_serials.iter().map(|n| n.to_string())),
        json_string(if g.source_hydrogens.is_empty() {
            "modeled-heavy-only"
        } else {
            "observed-source"
        }),
        join(&mut g.source_hydrogens.iter().map(source_hydrogen_json)),
    )
}

/// One modelled GOL hydroxyl hydrogen, mapped to its group's source and output
/// identity. It has no source record (`source_serial` null) and is never one of
/// the group's observed source hydrogens, so it is counted exactly once.
fn modeled_gol_oh_json(h: &ModeledSolventHydrogen, groups: &[RetainedSolventGroup]) -> String {
    let group = groups.iter().find(|g| {
        g.chain == h.chain
            && g.residue_seq == h.residue_seq
            && g.insertion_code == h.insertion_code
            && g.residue_name == h.residue_name
    });
    let parent_source = group.and_then(|g| {
        let i = g.atom_names.iter().position(|n| *n == h.parent_atom_name)?;
        Some((g.model, *g.source_serials.get(i)?, *g.source_lines.get(i)?))
    });
    format!(
        "    {{\"model\": {}, \"chain\": {}, \"residue_name\": {}, \"residue_seq\": {}, \"insertion_code\": {}, \"atom_name\": {}, \"parent_atom_name\": {}, \"parent_source_serial\": {}, \"parent_source_line\": {}, \"source_serial\": null, \"hydrogen_source\": \"modeled\", \"output_serial\": {}, \"parent_output_serial\": {}, \"position_angstrom\": [{:.3}, {:.3}, {:.3}], \"policy\": {}}}",
        parent_source
            .and_then(|(m, _, _)| m)
            .map_or("null".to_owned(), |m| m.to_string()),
        json_string(&h.chain.to_string()),
        json_string(&h.residue_name),
        h.residue_seq,
        h.insertion_code
            .map_or("null".to_owned(), |c| json_string(&c.to_string())),
        json_string(&h.atom_name),
        json_string(&h.parent_atom_name),
        parent_source.map_or("null".to_owned(), |(_, s, _)| s.to_string()),
        parent_source.map_or("null".to_owned(), |(_, _, l)| l.to_string()),
        h.output_serial,
        h.parent_output_serial,
        h.position_angstrom.x,
        h.position_angstrom.y,
        h.position_angstrom.z,
        json_string(h.policy),
    )
}

fn sulfate_group_json(g: &fd_chem::native_receptor::RetainedSulfateGroup) -> String {
    format!(
        "    {{\"model\": {}, \"chain\": {}, \"residue_name\": {}, \"residue_seq\": {}, \"insertion_code\": {}, \"policy\": {}, \"charge_domain\": {}, \"atom_names\": [{}], \"source_serials\": [{}], \"source_lines\": [{}], \"source_ordinals\": [{}], \"source_formal_charges\": [{}], \"formal_charges\": [{}], \"partial_charges_e\": [{}], \"formal_total_e\": {}, \"partial_total_e\": {:.6}, \"output_serials\": [{}]}}",
        g.model.map_or("null".to_owned(), |m| m.to_string()),
        json_string(&g.chain.to_string()),
        json_string(&g.residue_name),
        g.residue_seq,
        g.insertion_code
            .map_or("null".to_owned(), |c| json_string(&c.to_string())),
        json_string(g.policy),
        json_string(g.charge_domain),
        json_list(&g.atom_names, |n| json_string(n)),
        json_list(&g.source_serials, |n| n.to_string()),
        json_list(&g.source_lines, |n| n.to_string()),
        json_list(&g.source_ordinals, |n| n.to_string()),
        json_list(&g.source_formal_charges, |c| {
            c.map_or_else(|| "null".to_owned(), |c| c.to_string())
        }),
        json_list(&g.formal_charges, |c| c.to_string()),
        json_list(&g.partial_charges_e, |c| format!("{c:.6}")),
        g.formal_total_e,
        g.partial_total_e,
        json_list(&g.output_serials, |n| n.to_string()),
    )
}

fn build(job: &ReceptorJob, source_kind: &str, bytes: &[u8]) -> Result<Bundle, CliError> {
    let options = &job.options;
    let mut modeled_gol_oh = Vec::new();
    let mut retained_peg = Vec::new();
    let receptor = match job.input {
        InputKind::Pdb(_) if job.model_gol_oh || job.retain_peg => prepare_pdb_receptor_composed(
            bytes,
            options,
            ReceptorComposition {
                solvent: job.retain_solvent,
                model_gol_oh: job.model_gol_oh,
                peg: job.retain_peg,
                sulfate: job.retain_sulfate,
                dms: job.retain_dms,
            },
        )
        .map(|c| {
            modeled_gol_oh = c.modeled_gol_oh_hydrogens;
            retained_peg = c.retained_peg_groups;
            c.receptor
        }),
        InputKind::Pdb(_) if job.retain_dms => prepare_pdb_receptor_retaining_dms(
            bytes,
            options,
            DmsComposition {
                solvent: job.retain_solvent,
                sulfate: job.retain_sulfate,
            },
        ),
        InputKind::Pdb(_) => match (job.retain_solvent, job.retain_sulfate) {
            (true, true) => prepare_pdb_receptor_retaining_solvent_and_sulfate(bytes, options),
            (true, false) => prepare_pdb_receptor_retaining_solvent(bytes, options),
            (false, true) => prepare_pdb_receptor_retaining_sulfate(bytes, options),
            (false, false) => prepare_pdb_receptor(bytes, options),
        },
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
    // Additive metadata: absent (byte-identical report) unless ions were retained.
    let mut extra = if receptor.fixed_ions.is_empty() {
        String::new()
    } else {
        let policy_id = options
            .fixed_ions
            .policy_id()
            .ok_or_else(|| exec("retained fixed ions without an active fixed-ion policy"))?;
        let sites: Vec<String> = receptor
            .fixed_ions
            .iter()
            .map(|ion| {
                format!(
                    "    {{\"source_serial\": {}, \"source_line\": {}, \"model\": {}, \"chain\": {}, \"residue_name\": {}, \"residue_seq\": {}, \"insertion_code\": {}, \"atom_name\": {}, \"element\": {}, \"formal_charge\": {}, \"position_angstrom\": [{:.3}, {:.3}, {:.3}], \"output_serial\": {}}}",
                    ion.source_serial,
                    ion.source_line,
                    ion.model.map_or("null".to_owned(), |m| m.to_string()),
                    json_string(&ion.chain.to_string()),
                    json_string(&ion.residue_name),
                    ion.residue_seq,
                    ion.insertion_code
                        .map_or("null".to_owned(), |c| json_string(&c.to_string())),
                    json_string(&ion.atom_name),
                    json_string(ion.element.symbol()),
                    ion.formal_charge,
                    ion.position_angstrom.x,
                    ion.position_angstrom.y,
                    ion.position_angstrom.z,
                    ion.output_serial,
                )
            })
            .collect();
        format!(
            ",\n  \"fixed_ion_policy\": {},\n  \"charge_domain\": \"{}\",\n  \"ad4_compatible\": false,\n  \"fixed_ion_count\": {},\n  \"fixed_ions\": [\n{}\n  ]",
            json_string(policy_id),
            fd_chem::native_receptor::export::FIXED_ION_CHARGE_DOMAIN,
            sites.len(),
            sites.join(",\n"),
        )
    };
    if job.retain_solvent || job.model_gol_oh {
        let groups: Vec<String> = receptor
            .retained_solvent_groups
            .iter()
            .map(solvent_group_json)
            .collect();
        let _ = write!(
            extra,
            ",\n  \"retained_solvent_policy\": \"edo-gol-ccd-v1\",\n  \"retained_solvent_group_count\": {},\n  \"retained_solvent_groups\": [{}{}]",
            groups.len(),
            if groups.is_empty() { "" } else { "\n" },
            if groups.is_empty() {
                String::new()
            } else {
                format!("{}\n  ", groups.join(",\n"))
            },
        );
    }
    if job.model_gol_oh {
        let hydrogens: Vec<String> = modeled_gol_oh
            .iter()
            .map(|h| modeled_gol_oh_json(h, &receptor.retained_solvent_groups))
            .collect();
        let _ = write!(
            extra,
            ",\n  \"modeled_gol_oh_policy\": {},\n  \"modeled_gol_oh_count\": {},\n  \"modeled_gol_oh_hydrogens\": [{}{}]",
            json_string(MODELED_GOL_OH_POLICY),
            hydrogens.len(),
            if hydrogens.is_empty() { "" } else { "\n" },
            if hydrogens.is_empty() {
                String::new()
            } else {
                format!("{}\n  ", hydrogens.join(",\n"))
            },
        );
    }
    if job.retain_peg {
        let groups: Vec<String> = retained_peg.iter().map(solvent_group_json).collect();
        let _ = write!(
            extra,
            ",\n  \"retained_peg_policy\": {},\n  \"retained_peg_group_count\": {},\n  \"retained_peg_groups\": [{}{}]",
            json_string(RETAINED_PEG_POLICY),
            groups.len(),
            if groups.is_empty() { "" } else { "\n" },
            if groups.is_empty() {
                String::new()
            } else {
                format!("{}\n  ", groups.join(",\n"))
            },
        );
    }
    if job.retain_sulfate {
        let groups: Vec<String> = receptor
            .retained_sulfate_groups
            .iter()
            .map(sulfate_group_json)
            .collect();
        let _ = write!(
            extra,
            ",\n  \"retained_sulfate_policy\": {},\n  \"retained_sulfate_charge_domain\": {},\n  \"retained_sulfate_group_count\": {},\n  \"retained_sulfate_groups\": [{}{}]",
            json_string(RETAINED_SULFATE_POLICY),
            json_string(fd_chem::native_receptor::export::SULFATE_CHARGE_DOMAIN),
            groups.len(),
            if groups.is_empty() { "" } else { "\n" },
            if groups.is_empty() {
                String::new()
            } else {
                format!("{}\n  ", groups.join(",\n"))
            },
        );
    }
    if job.retain_dms {
        let groups: Vec<String> = receptor
            .retained_dms_groups
            .iter()
            .map(solvent_group_json)
            .collect();
        let _ = write!(
            extra,
            ",\n  \"retained_dms_policy\": {},\n  \"retained_dms_charge_domain\": {},\n  \"retained_dms_group_count\": {},\n  \"retained_dms_groups\": [{}{}]",
            json_string(RETAINED_DMS_POLICY),
            json_string(fd_chem::native_receptor::export::DMS_CHARGE_DOMAIN),
            groups.len(),
            if groups.is_empty() { "" } else { "\n" },
            if groups.is_empty() {
                String::new()
            } else {
                format!("{}\n  ", groups.join(",\n"))
            },
        );
    }
    let mut report = String::new();
    let _ = write!(
        report,
        "{{\n  \"schema\": \"ferrumdock-native-receptor-preparation-v1\",\n  \"tool\": \"ferrumdock prepare-receptor-native\",\n  \"molecule_id\": {},\n  \"source_kind\": \"{}\",\n  \"source_sha256\": \"{}\",\n  \"options\": {},\n  \"charge_model\": \"{}\",\n  \"residue_count\": {},\n  \"atom_count\": {},\n  \"bond_count\": {},\n  \"disulfide_count\": {},\n  \"peptide_bond_count\": {},\n  \"chain_breaks\": {},\n  \"dropped_hetero_count\": {},\n  \"inferred_disulfides\": {},\n  \"omitted_incomplete_residues\": {},\n  \"formal_charge_sum\": {},\n  \"partial_charge_sum_native\": {:.6},\n  \"partial_charge_sum_written\": {:.6},\n  \"receptor_pdbqt_sha256\": \"{}\",\n  \"receptor_fdmol_sha256\": \"{}\"{}\n}}\n",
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
        extra,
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
    let mut switches = Vec::from(RECEPTOR_SWITCHES);
    switches.push("--overwrite");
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
        &switches,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn job(retain_solvent: bool, retain_sulfate: bool) -> ReceptorJob {
        job3(retain_solvent, retain_sulfate, false)
    }

    #[test]
    fn gol_oh_and_peg_bits_are_versioned_independent_suffixes_of_the_legacy_text() {
        let text = |gol, peg| {
            let mut j = job3(false, true, true);
            j.model_gol_oh = gol;
            j.retain_peg = peg;
            cache_options_text(&j, "pdb")
        };
        let legacy = text(false, false);
        assert!(!legacy.contains("model-gol-oh") && !legacy.contains("retain-peg"));
        let key = |t: &str| native_prep_cache::cache_key(Kind::Receptor, "abc", t);
        let all = [
            legacy.clone(),
            text(true, false),
            text(false, true),
            text(true, true),
        ];
        assert!(all[1].starts_with(&legacy) && all[1].contains("report=modeled-gol-oh-v1"));
        assert!(all[2].starts_with(&legacy) && all[2].contains("report=peg-v1"));
        assert!(all[3].starts_with(&all[1]));
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(key(a), key(b));
            }
        }
    }

    fn job3(retain_solvent: bool, retain_sulfate: bool, retain_dms: bool) -> ReceptorJob {
        ReceptorJob {
            input: InputKind::Pdb("x.pdb".to_owned()),
            options: NativeReceptorOptions::default(),
            retain_solvent,
            retain_sulfate,
            retain_dms,
            model_gol_oh: false,
            retain_peg: false,
        }
    }

    #[test]
    fn retention_policies_version_only_their_cache_namespaces() {
        let text = |s, o| cache_options_text(&job(s, o), "pdb");
        let default = text(false, false);
        assert!(!default.contains("retain-"), "default text must not change");
        // Solvent text carries the report revision: the pre-source-H identity
        // (no `report=` token) can never be replayed for a requested policy.
        let legacy_solvent = format!("{default} retain-solvent=edo-gol-ccd-v1");
        let key = |t: &str| native_prep_cache::cache_key(Kind::Receptor, "abc", t);
        assert_ne!(key(&legacy_solvent), key(&text(true, false)));
        let all = [
            text(false, false),
            text(true, false),
            text(false, true),
            text(true, true),
        ];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(key(a), key(b));
            }
        }
        // The sulfate token does not alter the EDO/GOL namespace.
        assert!(text(true, true).starts_with(&text(true, false)));
    }

    #[test]
    fn dms_retention_segregates_cache_and_leaves_older_texts_unchanged() {
        let text = |s, o, d| cache_options_text(&job3(s, o, d), "pdb");
        let key = |t: &str| native_prep_cache::cache_key(Kind::Receptor, "abc", t);
        for (s, o) in [(false, false), (true, false), (false, true), (true, true)] {
            let base = text(s, o, false);
            let with = text(s, o, true);
            assert!(with.starts_with(&base), "older namespaces stay a prefix");
            assert!(with.ends_with(" retain-dms=dms-ccd-v1"));
            assert_ne!(key(&base), key(&with));
        }
        assert!(!text(true, true, false).contains("retain-dms"));
    }

    #[test]
    fn fixed_ion_policies_change_receptor_cache_identity() {
        let key = |fixed_ions| {
            let options = NativeReceptorOptions {
                fixed_ions,
                ..Default::default()
            };
            native_prep_cache::cache_key(Kind::Receptor, "abc", &format!("pdb {options:?}"))
        };
        assert_ne!(
            key(FixedIonPolicy::None),
            key(FixedIonPolicy::ZincPdbHetatm)
        );
        assert_ne!(
            key(FixedIonPolicy::None),
            key(FixedIonPolicy::DivalentPdbHetatm)
        );
        assert_ne!(
            key(FixedIonPolicy::ZincPdbHetatm),
            key(FixedIonPolicy::DivalentPdbHetatm)
        );
    }
}
