//! Strict line-based `fdmol-v1` manifest.
//!
//! ```text
//! schema_version fdmol-v1            # must be the first significant line
//! molecule_id <text>
//! role receptor|ligand
//! pdbqt <relative path>              # optional for in-memory preparation
//! input_sha256 <64 lowercase hex>    # optional; verified when present
//! coordinate_unit angstrom
//! charge_unit elementary_charge
//! preparation_tool <text>
//! preparation_version <text>
//! preparation_options [text]         # key required, value may be empty
//! typing_policy vina-xs-bb64e5e-v1
//! hydrogen_policy explicit-all|united-nonpolar-polar-retained|unknown
//! bond_source authoritative-graph|unknown
//! atom <serial> [formal_charge=<i8>] [isotope=<u16>] [retained_parent=<serial>]
//! bond <serial> <serial> single|double|triple|aromatic aromatic=<bool> rotatable=<bool>
//! ```
//!
//! The text is ASCII. Blank lines and lines starting with `#` are ignored;
//! there are no trailing comments (the annotations above are explanatory only).
//! Header keys appear once. Unknown keys are errors. `atom` lines need at least
//! one field; an omitted field stays unknown. All atoms are named by PDBQT serial.

use crate::molecule::{BondOrder, BondSource, HydrogenPolicy, MoleculeRole};
use crate::TYPING_POLICY;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub const SCHEMA_VERSION: &str = "fdmol-v1";

/// Declared preparation facts plus the computed hash of the PDBQT bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparationProvenance {
    pub schema_version: String,
    pub molecule_id: String,
    pub role: MoleculeRole,
    pub coordinate_unit: String,
    pub charge_unit: String,
    pub preparation_tool: String,
    pub preparation_version: String,
    pub preparation_options: String,
    pub typing_policy: String,
    pub hydrogen_policy: HydrogenPolicy,
    pub bond_source: BondSource,
    /// SHA-256 of the source bytes used to construct the prepared molecule.
    /// For PDBQT import this is the raw PDBQT digest, filled during preparation
    /// rather than by `fdmol-v1` manifest parsing.
    pub input_sha256: String,
}

/// Optional per-atom chemistry. `None` means unknown, never zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AtomMetadata {
    pub formal_charge: Option<i8>,
    pub isotope: Option<u16>,
    pub retained_parent_serial: Option<u32>,
}

/// A bond as written in the manifest, identified by PDBQT serials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ManifestBond {
    pub serial_a: u32,
    pub serial_b: u32,
    pub order: BondOrder,
    pub aromatic: bool,
    pub rotatable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub provenance: PreparationProvenance,
    pub pdbqt_path: Option<String>,
    pub declared_sha256: Option<String>,
    pub atom_metadata: BTreeMap<u32, AtomMetadata>,
    pub bonds: Vec<ManifestBond>,
}

/// A manifest syntax or policy error. `line` is 0 for whole-file errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestError {
    pub line: usize,
    pub kind: ManifestErrorKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ManifestErrorKind {
    InvalidText,
    MissingSchemaVersion,
    UnknownKey(String),
    DuplicateKey(String),
    MissingKey(&'static str),
    InvalidValue {
        key: &'static str,
        value: String,
    },
    DuplicateAtom(u32),
    /// `bond` lines contradict `bond_source unknown`.
    BondsWithUnknownSource,
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "manifest")?;
        if self.line != 0 {
            write!(f, " line {}", self.line)?;
        }
        f.write_str(": ")?;
        match &self.kind {
            ManifestErrorKind::InvalidText => f.write_str("non-ASCII or control character"),
            ManifestErrorKind::MissingSchemaVersion => {
                f.write_str("first significant line must be 'schema_version fdmol-v1'")
            }
            ManifestErrorKind::UnknownKey(key) => write!(f, "unknown key {key:?}"),
            ManifestErrorKind::DuplicateKey(key) => write!(f, "duplicate key {key:?}"),
            ManifestErrorKind::MissingKey(key) => write!(f, "missing required key '{key}'"),
            ManifestErrorKind::InvalidValue { key, value } => {
                write!(f, "invalid {key}: {value:?}")
            }
            ManifestErrorKind::DuplicateAtom(serial) => {
                write!(f, "duplicate atom metadata for serial {serial}")
            }
            ManifestErrorKind::BondsWithUnknownSource => {
                f.write_str("bond lines are not allowed when bond_source is unknown")
            }
        }
    }
}

impl std::error::Error for ManifestError {}

const HEADER_KEYS: [&str; 13] = [
    "schema_version",
    "molecule_id",
    "role",
    "pdbqt",
    "input_sha256",
    "coordinate_unit",
    "charge_unit",
    "preparation_tool",
    "preparation_version",
    "preparation_options",
    "typing_policy",
    "hydrogen_policy",
    "bond_source",
];

type Headers<'a> = BTreeMap<&'a str, (usize, &'a str)>;

fn error(line: usize, kind: ManifestErrorKind) -> ManifestError {
    ManifestError { line, kind }
}

fn invalid(line: usize, key: &'static str, value: &str) -> ManifestError {
    error(
        line,
        ManifestErrorKind::InvalidValue {
            key,
            value: value.to_owned(),
        },
    )
}

fn required<'a>(
    headers: &Headers<'a>,
    key: &'static str,
) -> Result<(usize, &'a str), ManifestError> {
    headers
        .get(key)
        .copied()
        .ok_or_else(|| error(0, ManifestErrorKind::MissingKey(key)))
}

fn non_empty(headers: &Headers<'_>, key: &'static str) -> Result<String, ManifestError> {
    let (line, value) = required(headers, key)?;
    if value.is_empty() {
        Err(invalid(line, key, value))
    } else {
        Ok(value.to_owned())
    }
}

fn exactly(
    headers: &Headers<'_>,
    key: &'static str,
    expected: &str,
) -> Result<String, ManifestError> {
    let (line, value) = required(headers, key)?;
    if value == expected {
        Ok(value.to_owned())
    } else {
        Err(invalid(line, key, value))
    }
}

/// Unsigned decimal without a sign.
fn serial(line: usize, key: &'static str, value: &str) -> Result<u32, ManifestError> {
    value
        .bytes()
        .all(|byte| byte.is_ascii_digit())
        .then(|| value.parse().ok())
        .flatten()
        .ok_or_else(|| invalid(line, key, value))
}

fn parse_atom_line(line: usize, rest: &str) -> Result<(u32, AtomMetadata), ManifestError> {
    let mut fields = rest.split_ascii_whitespace();
    let atom = serial(line, "atom", fields.next().unwrap_or_default())?;
    let mut metadata = AtomMetadata::default();
    for field in fields {
        let (key, value) = field
            .split_once('=')
            .ok_or_else(|| invalid(line, "atom field", field))?;
        let duplicate = match key {
            "formal_charge" => metadata
                .formal_charge
                .replace(
                    value
                        .parse()
                        .map_err(|_| invalid(line, "atom field", field))?,
                )
                .is_some(),
            "isotope" => {
                let isotope = value
                    .parse::<u16>()
                    .ok()
                    .filter(|mass| *mass > 0)
                    .ok_or_else(|| invalid(line, "atom field", field))?;
                metadata.isotope.replace(isotope).is_some()
            }
            "retained_parent" => metadata
                .retained_parent_serial
                .replace(serial(line, "atom field", value)?)
                .is_some(),
            _ => return Err(error(line, ManifestErrorKind::UnknownKey(key.to_owned()))),
        };
        if duplicate {
            return Err(error(line, ManifestErrorKind::DuplicateKey(key.to_owned())));
        }
    }
    if metadata == AtomMetadata::default() {
        return Err(invalid(line, "atom", rest));
    }
    Ok((atom, metadata))
}

fn parse_bond_line(line: usize, rest: &str) -> Result<ManifestBond, ManifestError> {
    let fields: Vec<&str> = rest.split_ascii_whitespace().collect();
    let [a, b, order, aromatic, rotatable] = fields[..] else {
        return Err(invalid(line, "bond", rest));
    };
    let flag = |text: &str, prefix: &str| match text.strip_prefix(prefix) {
        Some("true") => Ok(true),
        Some("false") => Ok(false),
        _ => Err(invalid(line, "bond flag", text)),
    };
    Ok(ManifestBond {
        serial_a: serial(line, "bond", a)?,
        serial_b: serial(line, "bond", b)?,
        order: match order {
            "single" => BondOrder::Single,
            "double" => BondOrder::Double,
            "triple" => BondOrder::Triple,
            "aromatic" => BondOrder::Aromatic,
            _ => return Err(invalid(line, "bond order", order)),
        },
        aromatic: flag(aromatic, "aromatic=")?,
        rotatable: flag(rotatable, "rotatable=")?,
    })
}

/// Parse manifest text. Serials and graph consistency are checked against the
/// PDBQT during preparation, not here.
pub fn parse_manifest(text: &str) -> Result<Manifest, ManifestError> {
    let mut headers = Headers::new();
    let mut atom_metadata = BTreeMap::new();
    let mut bonds = Vec::new();
    let mut first_bond_line = 0;
    let mut atom_lines = BTreeSet::new();
    for (index, raw) in text.lines().enumerate() {
        let number = index + 1;
        if !raw
            .bytes()
            .all(|byte| byte == b' ' || byte.is_ascii_graphic())
        {
            return Err(error(number, ManifestErrorKind::InvalidText));
        }
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, value) = line.split_once(' ').unwrap_or((line, ""));
        let value = value.trim();
        if headers.is_empty() && key != "schema_version" {
            return Err(error(number, ManifestErrorKind::MissingSchemaVersion));
        }
        match key {
            "atom" => {
                let (atom, metadata) = parse_atom_line(number, value)?;
                if !atom_lines.insert(atom) {
                    return Err(error(number, ManifestErrorKind::DuplicateAtom(atom)));
                }
                atom_metadata.insert(atom, metadata);
            }
            "bond" => {
                if first_bond_line == 0 {
                    first_bond_line = number;
                }
                bonds.push(parse_bond_line(number, value)?);
            }
            _ if HEADER_KEYS.contains(&key) => {
                if headers.insert(key, (number, value)).is_some() {
                    return Err(error(
                        number,
                        ManifestErrorKind::DuplicateKey(key.to_owned()),
                    ));
                }
                // Reject a foreign schema before interpreting its other lines.
                if key == "schema_version" && value != SCHEMA_VERSION {
                    return Err(invalid(number, "schema_version", value));
                }
            }
            _ => return Err(error(number, ManifestErrorKind::UnknownKey(key.to_owned()))),
        }
    }
    if headers.is_empty() {
        return Err(error(0, ManifestErrorKind::MissingSchemaVersion));
    }

    let (role_line, role) = required(&headers, "role")?;
    let role = match role {
        "receptor" => MoleculeRole::Receptor,
        "ligand" => MoleculeRole::Ligand,
        _ => return Err(invalid(role_line, "role", role)),
    };
    let (policy_line, policy) = required(&headers, "hydrogen_policy")?;
    let hydrogen_policy = match policy {
        "explicit-all" => HydrogenPolicy::ExplicitAll,
        "united-nonpolar-polar-retained" => HydrogenPolicy::UnitedNonpolarPolarRetained,
        "unknown" => HydrogenPolicy::Unknown,
        _ => return Err(invalid(policy_line, "hydrogen_policy", policy)),
    };
    let (source_line, source) = required(&headers, "bond_source")?;
    let bond_source = match source {
        "authoritative-graph" => BondSource::AuthoritativeGraph,
        "unknown" => BondSource::Unknown,
        _ => return Err(invalid(source_line, "bond_source", source)),
    };
    if bond_source == BondSource::Unknown && !bonds.is_empty() {
        return Err(error(
            first_bond_line,
            ManifestErrorKind::BondsWithUnknownSource,
        ));
    }
    let declared_sha256 = match headers.get("input_sha256") {
        Some(&(line, value)) => {
            let hex = value.len() == 64
                && value
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'));
            if !hex {
                return Err(invalid(line, "input_sha256", value));
            }
            Some(value.to_owned())
        }
        None => None,
    };
    let pdbqt_path = headers
        .contains_key("pdbqt")
        .then(|| non_empty(&headers, "pdbqt"))
        .transpose()?;

    Ok(Manifest {
        provenance: PreparationProvenance {
            schema_version: exactly(&headers, "schema_version", SCHEMA_VERSION)?,
            molecule_id: non_empty(&headers, "molecule_id")?,
            role,
            coordinate_unit: exactly(&headers, "coordinate_unit", "angstrom")?,
            charge_unit: exactly(&headers, "charge_unit", "elementary_charge")?,
            preparation_tool: non_empty(&headers, "preparation_tool")?,
            preparation_version: non_empty(&headers, "preparation_version")?,
            preparation_options: required(&headers, "preparation_options")?.1.to_owned(),
            typing_policy: exactly(&headers, "typing_policy", TYPING_POLICY)?,
            hydrogen_policy,
            bond_source,
            input_sha256: String::new(),
        },
        pdbqt_path,
        declared_sha256,
        atom_metadata,
        bonds,
    })
}
