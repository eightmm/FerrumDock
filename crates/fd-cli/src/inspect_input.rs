//! `ferrumdock inspect-input`: raw PDB/PDBQT/SDF/mmCIF/XYZ inspection through
//! [`fd_chem::gateway`]. Nothing is prepared, perceived or generated; the
//! command reports what the records declare and which preparation choices
//! remain unresolved.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use fd_chem::gateway::{
    apply_preparation_policy, detect_input_format, parse_pdb_raw_records, parse_sdf_v2000,
    parse_sdf_v3000, parse_xyz, AltlocPolicy, ChainPolicy, ChemicalState, ComponentPolicy,
    Connectivity, CoordinatePolicy, DisulfidePolicy, FormalChargePolicy, FormatError, HeteroPolicy,
    InputFormat, ParseSupport, PdbDialect, PdbModelSelection, PolicyIssue, PreparationMode,
    PreparationPolicy, ProtonationPolicy, SourceSelection,
};

use crate::manifest::json_escape;

type CliResult = Result<(), (u8, String)>;

fn usage_err(msg: impl Into<String>) -> (u8, String) {
    (2, msg.into())
}

/// Minimal JSON tree used for both `--json` and the flattened text report.
enum J {
    S(String),
    N(String),
    A(Vec<J>),
    O(Vec<(String, J)>),
}

impl J {
    fn s(text: impl Into<String>) -> Self {
        Self::S(text.into())
    }

    fn n(value: impl std::fmt::Display) -> Self {
        Self::N(value.to_string())
    }

    fn obj(items: Vec<(&str, J)>) -> Self {
        Self::O(items.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
    }

    fn render_json(&self, out: &mut String, indent: usize) {
        let pad = "  ".repeat(indent + 1);
        let close = "  ".repeat(indent);
        match self {
            Self::S(text) => out.push_str(&json_escape(text)),
            Self::N(text) => out.push_str(text),
            Self::A(items) if items.is_empty() => out.push_str("[]"),
            Self::A(items) => {
                out.push_str("[\n");
                for (index, item) in items.iter().enumerate() {
                    out.push_str(&pad);
                    item.render_json(out, indent + 1);
                    out.push_str(if index + 1 < items.len() { ",\n" } else { "\n" });
                }
                let _ = write!(out, "{close}]");
            }
            Self::O(items) if items.is_empty() => out.push_str("{}"),
            Self::O(items) => {
                out.push_str("{\n");
                for (index, (key, item)) in items.iter().enumerate() {
                    let _ = write!(out, "{pad}{}: ", json_escape(key));
                    item.render_json(out, indent + 1);
                    out.push_str(if index + 1 < items.len() { ",\n" } else { "\n" });
                }
                let _ = write!(out, "{close}}}");
            }
        }
    }

    fn render_text(&self, prefix: &str, out: &mut String) {
        match self {
            Self::S(text) => {
                let _ = writeln!(out, "{prefix} = {text}");
            }
            Self::N(text) => {
                let _ = writeln!(out, "{prefix} = {text}");
            }
            Self::A(items) => {
                if items
                    .iter()
                    .all(|item| matches!(item, Self::S(_) | Self::N(_)))
                {
                    let joined: Vec<&str> = items
                        .iter()
                        .map(|item| match item {
                            Self::S(text) | Self::N(text) => text.as_str(),
                            _ => "",
                        })
                        .collect();
                    let _ = writeln!(out, "{prefix} = {}", joined.join(","));
                } else {
                    for (index, item) in items.iter().enumerate() {
                        item.render_text(&format!("{prefix}[{index}]"), out);
                    }
                }
            }
            Self::O(items) => {
                for (key, item) in items {
                    let path = if prefix.is_empty() {
                        key.clone()
                    } else {
                        format!("{prefix}.{key}")
                    };
                    item.render_text(&path, out);
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Declared {
    Pdb,
    Pdbqt,
    Sdf,
    Mmcif,
    Xyz,
}

impl Declared {
    fn name(self) -> &'static str {
        match self {
            Self::Pdb => "pdb",
            Self::Pdbqt => "pdbqt",
            Self::Sdf => "sdf",
            Self::Mmcif => "mmcif",
            Self::Xyz => "xyz",
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Mmcif => "cif",
            other => other.name(),
        }
    }

    fn matches(self, format: InputFormat) -> bool {
        matches!(
            (self, format),
            (Self::Pdb, InputFormat::Pdb)
                | (Self::Pdbqt, InputFormat::PreparedPdbqtFdmol)
                | (Self::Sdf, InputFormat::SdfV2000 | InputFormat::SdfV3000)
                | (Self::Mmcif, InputFormat::Mmcif)
                | (Self::Xyz, InputFormat::Xyz)
        )
    }
}

struct Args {
    path: String,
    format: Option<Declared>,
    strict: bool,
    model: Option<i64>,
    chains: Option<BTreeSet<char>>,
    json: bool,
}

fn parse_args(args: &[String]) -> Result<Args, (u8, String)> {
    let mut path = None;
    let mut format = None;
    let mut policy: Option<bool> = None;
    let mut model = None;
    let mut chains = None;
    let mut json = false;
    let mut seen = BTreeSet::new();
    let mut items = args.iter();
    while let Some(arg) = items.next() {
        if !arg.starts_with("--") {
            if path.replace(arg.clone()).is_some() {
                return Err(usage_err("inspect-input accepts exactly one PATH"));
            }
            continue;
        }
        if !seen.insert(arg.clone()) {
            return Err(usage_err(format!("duplicate option '{arg}'")));
        }
        let mut value = |key: &str| {
            items
                .next()
                .filter(|value| !value.starts_with("--"))
                .cloned()
                .ok_or_else(|| usage_err(format!("missing value for '{key}'")))
        };
        match arg.as_str() {
            "--format" => {
                format = Some(match value(arg)?.as_str() {
                    "pdb" => Declared::Pdb,
                    "pdbqt" => Declared::Pdbqt,
                    "sdf" => Declared::Sdf,
                    "mmcif" => Declared::Mmcif,
                    "xyz" => Declared::Xyz,
                    other => {
                        return Err(usage_err(format!(
                            "unsupported --format '{other}'; choose pdb, pdbqt, sdf, mmcif, xyz"
                        )))
                    }
                })
            }
            "--policy" => {
                policy = Some(match value(arg)?.as_str() {
                    "strict" => true,
                    "auto" => false,
                    other => {
                        return Err(usage_err(format!(
                            "unsupported --policy '{other}'; choose strict, auto"
                        )))
                    }
                })
            }
            "--model" => {
                let raw = value(arg)?;
                model = Some(
                    raw.parse::<i64>()
                        .map_err(|_| usage_err("--model requires an integer MODEL serial"))?,
                );
            }
            "--chains" => {
                let raw = value(arg)?;
                let mut set = BTreeSet::new();
                for part in raw.split(',') {
                    let mut letters = part.chars();
                    match (letters.next(), letters.next()) {
                        (Some(chain), None) if chain == ' ' || chain.is_ascii_graphic() => {
                            if !set.insert(chain) {
                                return Err(usage_err(format!("duplicate chain '{chain}'")));
                            }
                        }
                        _ => {
                            return Err(usage_err(
                                "--chains requires comma-separated single-character chain IDs",
                            ))
                        }
                    }
                }
                chains = Some(set);
            }
            "--json" => json = true,
            other => return Err(usage_err(format!("unknown option '{other}'; use --help"))),
        }
    }
    Ok(Args {
        path: path.ok_or_else(|| usage_err("inspect-input requires one PATH"))?,
        format,
        strict: policy.unwrap_or(true),
        model,
        chains,
        json,
    })
}

/// A blank chain ID is a real chain; show it readably.
fn chain_label(chain: char) -> String {
    if chain == ' ' {
        "(blank)".to_owned()
    } else {
        chain.to_string()
    }
}

fn format_name(format: InputFormat) -> String {
    match format {
        InputFormat::PreparedPdbqtFdmol => "pdbqt".to_owned(),
        InputFormat::SdfV2000 => "sdf-v2000".to_owned(),
        InputFormat::SdfV3000 => "sdf-v3000".to_owned(),
        InputFormat::Mmcif => "mmcif".to_owned(),
        InputFormat::Xyz => "xyz".to_owned(),
        InputFormat::Pdb => "pdb".to_owned(),
        InputFormat::Smiles => "smiles".to_owned(),
        InputFormat::Mol2 => "mol2".to_owned(),
        InputFormat::Unsupported(kind) => format!("unsupported:{kind:?}"),
    }
}

fn support_name(support: ParseSupport) -> &'static str {
    match support {
        ParseSupport::PreparedImporterWithManifest => "prepared-importer-with-manifest",
        ParseSupport::RawRecordReader => "raw-record-reader",
        ParseSupport::NotImplemented => "not-implemented",
    }
}

/// Detect the format; a declared format must agree with the detected one, and
/// supplies the extension only when the file name has none that is known.
fn detect(args: &Args, bytes: &[u8]) -> Result<fd_chem::gateway::FormatDetection, (u8, String)> {
    let path = Path::new(&args.path);
    let detected = detect_input_format(path, bytes);
    match (detected, args.format) {
        (Ok(detection), Some(declared)) => {
            if declared.matches(detection.format) {
                Ok(detection)
            } else {
                Err(usage_err(format!(
                    "declared --format {} conflicts with detected format {}",
                    declared.name(),
                    format_name(detection.format)
                )))
            }
        }
        (Ok(detection), None) => Ok(detection),
        (Err(FormatError::UnknownExtension(_) | FormatError::MissingExtension), Some(declared)) => {
            let synthetic: PathBuf = Path::new("input").with_extension(declared.extension());
            detect_input_format(&synthetic, bytes)
                .map_err(|e| usage_err(format!("{}: {e}", args.path)))
        }
        (Err(error), _) => Err(usage_err(format!("{}: {error}", args.path))),
    }
}

fn policy_for(args: &Args, is_pdb: bool) -> PreparationPolicy {
    let mode = if args.strict {
        PreparationMode::Strict
    } else {
        PreparationMode::Auto
    };
    let id = if args.strict {
        "inspect-input-strict-v1"
    } else {
        "inspect-input-auto-v1"
    };
    let mut policy = PreparationPolicy::unspecified(mode, id);
    if let Some(chains) = &args.chains {
        policy.chains = ChainPolicy::Only(chains.clone());
    }
    if args.strict {
        // Strict makes the retain-as-supplied choices explicit and rejects
        // ambiguity; it never selects among alternatives.
        policy.coordinates = CoordinatePolicy::Require3d;
        policy.protonation = ProtonationPolicy::RetainSupplied;
        policy.formal_charges = FormalChargePolicy::RetainSupplied;
        if is_pdb {
            policy.altloc = AltlocPolicy::RequireNone;
            policy.hetero = HeteroPolicy::KeepAll;
            policy.disulfides = DisulfidePolicy::DeclaredOnly;
        } else {
            policy.components = ComponentPolicy::RequireSingle;
        }
    }
    policy
}

fn issue_json(issue: &PolicyIssue) -> J {
    let (kind, choice, detail) = match issue {
        PolicyIssue::Unresolved { choice, detail } => ("unresolved", choice, detail.clone()),
        PolicyIssue::Unsupported { choice, option } => {
            ("unsupported", choice, (*option).to_owned())
        }
        PolicyIssue::NotApplicable { choice, detail } => ("not-applicable", choice, detail.clone()),
        PolicyIssue::Rejected { choice, detail } => ("rejected", choice, detail.clone()),
    };
    J::obj(vec![
        ("kind", J::s(kind)),
        ("choice", J::s(format!("{choice:?}"))),
        ("detail", J::S(detail)),
    ])
}

fn selection_name(selection: SourceSelection) -> String {
    match selection {
        SourceSelection::WholeInput => "whole-input".to_owned(),
        SourceSelection::SdfRecord(ordinal) => format!("sdf-record-{ordinal}"),
        SourceSelection::PdbWithoutModels => "pdb-without-models".to_owned(),
        SourceSelection::PdbModel(serial) => format!("pdb-model-{serial}"),
    }
}

/// Read at most `limit` bytes; one extra byte distinguishes "exactly at the
/// limit" from "over it" without buffering an oversized input.
pub(crate) fn read_bounded<R: Read>(
    reader: R,
    limit: usize,
    label: &str,
) -> Result<Vec<u8>, (u8, String)> {
    let cap = (limit as u64).saturating_add(1);
    let mut bytes = Vec::new();
    reader
        .take(cap)
        .read_to_end(&mut bytes)
        .map_err(|error| (1, format!("cannot read {label}: {error}")))?;
    if bytes.len() > limit {
        return Err(usage_err(format!(
            "{label}: input exceeds the {limit}-byte limit"
        )));
    }
    Ok(bytes)
}

pub(crate) fn read_bounded_file(path: &str) -> Result<Vec<u8>, (u8, String)> {
    let limit = fd_chem::gateway::MAX_INPUT_BYTES;
    let file = fs::File::open(path).map_err(|error| (1, format!("cannot read {path}: {error}")))?;
    if let Ok(meta) = file.metadata() {
        if meta.is_file() && meta.len() > limit as u64 {
            return Err(usage_err(format!(
                "{path}: input is {} bytes, over the {limit}-byte limit",
                meta.len()
            )));
        }
    }
    read_bounded(file, limit, path)
}

pub fn run(args: &[String]) -> CliResult {
    let args = parse_args(args)?;
    let bytes = read_bounded_file(&args.path)?;
    let detection = detect(&args, &bytes)?;
    let (is_pdb, dialect) = match detection.format {
        InputFormat::Pdb => (true, Some(PdbDialect::Pdb)),
        InputFormat::PreparedPdbqtFdmol => (true, Some(PdbDialect::PdbqtCoordinatesOnly)),
        InputFormat::Mmcif => (true, Some(PdbDialect::Mmcif)),
        InputFormat::SdfV2000 | InputFormat::SdfV3000 => (false, None),
        InputFormat::Xyz => return inspect_xyz(&args, &bytes, &detection),
        other => {
            return Err(usage_err(format!(
                "{}: format {} is recognized but has no reader (support: {})",
                args.path,
                format_name(other),
                support_name(detection.support)
            )))
        }
    };
    if !is_pdb && (args.model.is_some() || args.chains.is_some()) {
        return Err(usage_err(
            "--model and --chains apply only to PDB/PDBQT/mmCIF input; SDF records carry no models or chains",
        ));
    }

    let mut report = vec![
        ("path", J::s(args.path.clone())),
        ("format", J::S(format_name(detection.format))),
        ("extension", J::S(detection.extension.clone())),
        ("parse_support", J::s(support_name(detection.support))),
        (
            "policy_mode",
            J::s(if args.strict { "strict" } else { "auto" }),
        ),
    ];

    let (state, input_facts) = if let Some(dialect) = dialect {
        let records = parse_pdb_raw_records(&bytes, dialect)
            .map_err(|e| usage_err(format!("{}: line {}: {:?}", args.path, e.line, e.kind)))?;
        let inspection = records.inspect();
        let facts = J::obj(vec![
            ("source_sha256", J::S(records.source_sha256.clone())),
            ("atom_records", J::n(inspection.atom_records)),
            ("hetatm_records", J::n(inspection.hetatm_records)),
            (
                "chains",
                J::O(
                    inspection
                        .chains
                        .iter()
                        .map(|(chain, count)| (chain_label(*chain), J::n(count)))
                        .collect(),
                ),
            ),
            ("models", J::A(inspection.models.iter().map(J::n).collect())),
            (
                "altloc_atoms",
                J::O(
                    inspection
                        .altlocs
                        .iter()
                        .map(|(alt, count)| (alt.to_string(), J::n(count)))
                        .collect(),
                ),
            ),
            ("altloc_residues", J::n(inspection.altloc_residues.len())),
            (
                "hetero_residue_names",
                J::A(inspection.hetero_residue_names.iter().map(J::s).collect()),
            ),
            ("conect_records", J::n(inspection.conect_records)),
            (
                "connectivity",
                J::s(if dialect == PdbDialect::Mmcif {
                    "mmCIF _atom_site only (connectivity records skipped)"
                } else {
                    "partial-declared (CONECT only; standard-residue bonds are absent, not 'no bond')"
                }),
            ),
            (
                "chemistry_declarations",
                J::O(
                    inspection
                        .chemistry_declarations
                        .iter()
                        .map(|(name, count)| (name.clone(), J::n(count)))
                        .collect(),
                ),
            ),
            ("ter_records", J::n(records.ter_lines.len())),
        ]);
        let selection = match (args.model, records.models.as_slice()) {
            (Some(serial), _) => PdbModelSelection::Model(serial),
            (None, []) => PdbModelSelection::NoModelRecords,
            (None, [only]) if !args.strict => PdbModelSelection::Model(only.serial),
            (None, models) => {
                return Err(usage_err(format!(
                    "{}: {} MODEL record(s) {:?}; select one with --model N{}",
                    args.path,
                    models.len(),
                    models.iter().map(|m| m.serial).collect::<Vec<_>>(),
                    if args.strict {
                        " (strict never selects a model implicitly)"
                    } else {
                        ""
                    }
                )))
            }
        };
        let state = ChemicalState::from_pdb_records(&records, selection)
            .map_err(|e| usage_err(format!("{}: {e}", args.path)))?;
        (state, facts)
    } else {
        let parsed = if detection.format == InputFormat::SdfV3000 {
            parse_sdf_v3000(&bytes)
        } else {
            parse_sdf_v2000(&bytes)
        };
        let document = parsed.map_err(|e| usage_err(format!("{}: {e}", args.path)))?;
        let records: Vec<J> = document
            .records
            .iter()
            .map(|record| {
                J::obj(vec![
                    ("ordinal", J::n(record.ordinal)),
                    ("title", J::s(record.title.clone())),
                    ("atoms", J::n(record.atoms.len())),
                    ("bonds", J::n(record.bonds.len())),
                    (
                        "dimensionality",
                        J::s(format!("{:?}", record.dimensionality)),
                    ),
                    ("data_items", J::n(record.data_items.len())),
                ])
            })
            .collect();
        let record = document.single().map_err(|_| {
            usage_err(format!(
                "{}: {} SDF records; a multi-record file needs an explicit record selection, which inspect-input does not provide",
                args.path,
                document.records.len()
            ))
        })?;
        let topology = record.ring_topology().map_err(usage_err)?;
        let facts = J::obj(vec![
            ("source_sha256", J::S(document.source_sha256.clone())),
            ("record_count", J::n(document.records.len())),
            ("records", J::A(records)),
            ("connected_components", J::n(topology.components)),
            ("independent_cycles", J::n(topology.cycle_rank)),
            (
                "bonds_in_cycles",
                J::n(topology.bond_in_ring.iter().filter(|&&ring| ring).count()),
            ),
            (
                "connectivity",
                J::s("complete-declared (SDF connection table)"),
            ),
        ]);
        let state = ChemicalState::from_sdf_record(&document, record.ordinal)
            .map_err(|e| usage_err(format!("{}: {e}", args.path)))?;
        (state, facts)
    };
    report.push(("input", input_facts));

    let policy = policy_for(&args, is_pdb);
    report.push((
        "policy",
        J::obj(vec![
            ("policy_id", J::s(policy.policy_id.clone())),
            ("coordinates", J::s(format!("{:?}", policy.coordinates))),
            ("chains", J::s(format!("{:?}", policy.chains))),
            ("altloc", J::s(format!("{:?}", policy.altloc))),
            ("hetero", J::s(format!("{:?}", policy.hetero))),
            ("protonation", J::s(format!("{:?}", policy.protonation))),
            (
                "formal_charges",
                J::s(format!("{:?}", policy.formal_charges)),
            ),
            ("disulfides", J::s(format!("{:?}", policy.disulfides))),
            ("components", J::s(format!("{:?}", policy.components))),
        ]),
    ));
    report.push((
        "source_state",
        J::obj(vec![
            ("state_id", J::s(state.state_id.clone())),
            (
                "selection",
                J::s(selection_name(state.provenance.selection)),
            ),
            (
                "dimensionality",
                J::s(format!("{:?}", state.dimensionality)),
            ),
            (
                "connectivity",
                J::s(match state.connectivity {
                    Connectivity::CompleteDeclared => "complete-declared",
                    Connectivity::PartialDeclared => "partial-declared",
                }),
            ),
            ("atoms", J::n(state.atoms.len())),
            ("bonds", J::n(state.bonds.len())),
        ]),
    ));
    report.push((
        "adapter_cache_key",
        J::s("not computed: no chemistry adapter is configured, so no adapter identity exists to key on"),
    ));

    let mut failure = None;
    match apply_preparation_policy(&state, &policy) {
        Ok(derived) => {
            let removed = derived.lineage.as_ref().map_or(0, |lineage| {
                lineage
                    .atom_map
                    .iter()
                    .filter(|entry| entry.child.is_none())
                    .count()
            });
            report.push(("status", J::s("policy-satisfied")));
            report.push((
                "retained",
                J::obj(vec![
                    ("derived_state_id", J::s(derived.state_id.clone())),
                    ("atoms", J::n(derived.atoms.len())),
                    ("bonds", J::n(derived.bonds.len())),
                    ("atoms_removed", J::n(removed)),
                ]),
            ));
            report.push((
                "decisions",
                J::A(
                    derived
                        .provenance
                        .decisions
                        .iter()
                        .map(|d| J::s(format!("{:?}: {}", d.choice, d.action)))
                        .collect(),
                ),
            ));
            report.push(("issues", J::A(Vec::new())));
        }
        Err(error) => {
            report.push(("status", J::s("policy-not-satisfied")));
            report.push((
                "issues",
                J::A(error.issues.iter().map(issue_json).collect()),
            ));
            failure = Some(format!(
                "{}: preparation policy not satisfied ({} issue(s)); no chemistry was changed",
                args.path,
                error.issues.len()
            ));
        }
    }
    report.push((
        "note",
        J::s("Inspection only: no hydrogens, charges, bond orders or protonation were added or perceived."),
    ));

    let tree = J::obj(report);
    let mut out = String::new();
    if args.json {
        tree.render_json(&mut out, 0);
        out.push('\n');
    } else {
        out.push_str("Raw input gateway inspection\n");
        tree.render_text("", &mut out);
    }
    print!("{out}");
    match failure {
        Some(message) => Err(usage_err(message)),
        None => Ok(()),
    }
}

/// XYZ declares only element symbols and coordinates: there is no
/// `ChemicalState` for it, so no preparation policy can be applied and no
/// bonds, charges or dimensionality are reported or invented.
fn inspect_xyz(
    args: &Args,
    bytes: &[u8],
    detection: &fd_chem::gateway::FormatDetection,
) -> CliResult {
    if args.model.is_some() || args.chains.is_some() {
        return Err(usage_err(
            "--model and --chains apply only to PDB/PDBQT/mmCIF input; XYZ carries no models or chains",
        ));
    }
    let document = parse_xyz(bytes).map_err(|e| usage_err(format!("{}: {e}", args.path)))?;
    let mut elements = std::collections::BTreeMap::<&str, usize>::new();
    for atom in &document.atoms {
        *elements.entry(atom.symbol.as_str()).or_default() += 1;
    }
    let tree = J::obj(vec![
        ("path", J::s(args.path.clone())),
        ("format", J::S(format_name(detection.format))),
        ("extension", J::S(detection.extension.clone())),
        ("parse_support", J::s(support_name(detection.support))),
        (
            "input",
            J::obj(vec![
                ("source_sha256", J::S(document.source_sha256.clone())),
                ("comment", J::s(document.comment.clone())),
                ("atom_count", J::n(document.atoms.len())),
                (
                    "elements",
                    J::O(
                        elements
                            .into_iter()
                            .map(|(symbol, count)| (symbol.to_owned(), J::n(count)))
                            .collect(),
                    ),
                ),
                (
                    "connectivity",
                    J::s("none declared (XYZ has no bonds, charges, units or dimensionality)"),
                ),
            ]),
        ),
        (
            "status",
            J::s("inspected-only (no preparation policy applicable to XYZ)"),
        ),
        ("issues", J::A(Vec::new())),
        (
            "note",
            J::s("Inspection only: coordinates are taken as Cartesian angstrom by convention; no bonds, hydrogens, charges or protonation were added or perceived."),
        ),
    ]);
    let mut out = String::new();
    if args.json {
        tree.render_json(&mut out, 0);
        out.push('\n');
    } else {
        out.push_str("Raw input gateway inspection\n");
        tree.render_text("", &mut out);
    }
    print!("{out}");
    Ok(())
}

#[cfg(test)]
mod bounded_read_tests {
    use super::read_bounded;
    use std::io::{Cursor, Read};

    #[test]
    fn accepts_input_at_limit() {
        let data = vec![7u8; 16];
        assert_eq!(read_bounded(Cursor::new(&data), 16, "t").unwrap(), data);
    }

    #[test]
    fn rejects_over_limit_without_reading_everything() {
        struct Counting(u64);
        impl Read for Counting {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.0 += buf.len() as u64;
                buf.fill(b'x');
                Ok(buf.len())
            }
        }
        // Endless source: only terminates because of the take() bound.
        let err = read_bounded(Counting(0), 1024, "endless").unwrap_err();
        assert_eq!(err.0, 2);
        assert!(err.1.contains("exceeds"));
    }
}
