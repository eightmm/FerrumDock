//! Prepared-PDBQT parsing, explicit atom-type registries and prepared-molecule
//! import with declared chemistry and provenance.
//!
//! [`parse_atom_record`] reads one record and the whole-file parsers read the
//! declared record tree; neither establishes chemistry. A [`PreparedMolecule`]
//! from the PDBQT importer requires an `fdmol-v1` manifest ([`manifest`])
//! supplying the authoritative covalent graph, hydrogen policy and provenance.
//! Parsing an AD label alone does not determine its Vina XS type: use
//! [`assign_xs_types`] with a declared graph. Atom names are not element
//! identifiers. [`build_molecular_system`] derives scoring sites and
//! intramolecular pairs for `fd-scoring`. Docking is not here.
//!
//! Field locations, supported labels, Vina XS radii, and feature flags were
//! checked against AutoDock Vina commit
//! `bb64e5e26b520569a86360d69248069b5e665b3f`, `src/lib/parse_pdbqt.cpp` and
//! `src/lib/atom_constants.h`. The parser intentionally rejects a blank charge
//! rather than adopting upstream's zero default. Macrocycle glue atoms, hydrated
//! ligand types, non-AD metal aliases, and Se aliases are outside this profile.

#![forbid(unsafe_code)]

pub mod ad4;
pub mod descriptors;
pub mod document;
pub mod ensemble;
pub mod manifest;
pub mod molecule;
pub mod result_identity;
pub mod sidechains;

pub mod stereo;
pub mod typing;

pub use document::{
    parse_ligand_pdbqt, parse_receptor_pdbqt, DocumentError, PdbqtBranch, RawPdbqtLigand,
    RawPdbqtReceptor,
};
pub use manifest::{
    parse_manifest, AtomMetadata, Manifest, ManifestBond, ManifestError, ManifestErrorKind,
    PreparationProvenance, SCHEMA_VERSION,
};
pub use molecule::{
    build_molecular_system, build_molecular_system_with_profile, load_prepared_molecule,
    prepare_molecule, Bond, BondOrder, BondSource, HydrogenPolicy, MoleculeRole, PrepareError,
    PreparedAtom, PreparedAtomCoordinates, PreparedMolecule,
};
pub use sha256::sha256_hex;
pub use typing::{assign_xs_types, TypingError, TYPING_POLICY};

use fd_core::sha256;
use fd_core::{EvalError, Vec3};
use fd_scoring::{profile_for, AtomSite, ScorerSiteType, ScoringProfileId};
use std::fmt;
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    H,
    C,
    N,
    O,
    P,
    S,
    F,
    I,
    Mg,
    Mn,
    Zn,
    Ca,
    Fe,
    Cl,
    Br,
    Si,
    At,
    Na,
    K,
    Co,
    Ni,
    Cu,
    Cd,
    Se,
    Mo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementCategory {
    Hydrogen,
    Carbon,
    Halogen,
    Metal,
    OtherHeteroatom,
}

impl Element {
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::H => "H",
            Self::C => "C",
            Self::N => "N",
            Self::O => "O",
            Self::P => "P",
            Self::S => "S",
            Self::F => "F",
            Self::I => "I",
            Self::Mg => "Mg",
            Self::Mn => "Mn",
            Self::Zn => "Zn",
            Self::Ca => "Ca",
            Self::Fe => "Fe",
            Self::Cl => "Cl",
            Self::Br => "Br",
            Self::Si => "Si",
            Self::At => "At",
            Self::Na => "Na",
            Self::K => "K",
            Self::Co => "Co",
            Self::Ni => "Ni",
            Self::Cu => "Cu",
            Self::Cd => "Cd",
            Self::Se => "Se",
            Self::Mo => "Mo",
        }
    }

    pub(crate) const fn ion02_charge(self) -> Option<i8> {
        match self {
            Self::Na | Self::K => Some(1),
            Self::Co | Self::Cu | Self::Cd => Some(2),
            _ => None,
        }
    }

    pub const fn category(self) -> ElementCategory {
        match self {
            Self::H => ElementCategory::Hydrogen,
            Self::C => ElementCategory::Carbon,
            Self::F | Self::Cl | Self::Br | Self::I | Self::At => ElementCategory::Halogen,
            Self::Mg
            | Self::Mn
            | Self::Zn
            | Self::Ca
            | Self::Fe
            | Self::Na
            | Self::K
            | Self::Co
            | Self::Ni
            | Self::Cu
            | Self::Cd
            | Self::Mo => ElementCategory::Metal,
            _ => ElementCategory::OtherHeteroatom,
        }
    }
}

impl fmt::Display for Element {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol())
    }
}

/// Supported raw AD atom labels, case-sensitive. This is not an XS type and
/// supplies no donor, acceptor, hydrophobic flag, or scoring radius by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdAtomType {
    C,
    A,
    N,
    O,
    P,
    S,
    H,
    F,
    I,
    NA,
    OA,
    SA,
    HD,
    Mg,
    Mn,
    Zn,
    Ca,
    Fe,
    Cl,
    Br,
    Si,
    At,
    Na,
    K,
    Co,
    Ni,
    Cu,
    Cd,
    Se,
    Mo,
}

impl AdAtomType {
    pub const ALL: &'static [Self] = &[
        Self::C,
        Self::A,
        Self::N,
        Self::O,
        Self::P,
        Self::S,
        Self::H,
        Self::F,
        Self::I,
        Self::NA,
        Self::OA,
        Self::SA,
        Self::HD,
        Self::Mg,
        Self::Mn,
        Self::Zn,
        Self::Ca,
        Self::Fe,
        Self::Cl,
        Self::Br,
        Self::Si,
        Self::At,
        Self::Na,
        Self::K,
        Self::Co,
        Self::Ni,
        Self::Cu,
        Self::Cd,
        Self::Se,
        Self::Mo,
    ];

    pub const fn code(self) -> &'static str {
        match self {
            Self::C => "C",
            Self::A => "A",
            Self::N => "N",
            Self::O => "O",
            Self::P => "P",
            Self::S => "S",
            Self::H => "H",
            Self::F => "F",
            Self::I => "I",
            Self::NA => "NA",
            Self::OA => "OA",
            Self::SA => "SA",
            Self::HD => "HD",
            Self::Mg => "Mg",
            Self::Mn => "Mn",
            Self::Zn => "Zn",
            Self::Ca => "Ca",
            Self::Fe => "Fe",
            Self::Cl => "Cl",
            Self::Br => "Br",
            Self::Si => "Si",
            Self::At => "At",
            Self::Na
            | Self::K
            | Self::Co
            | Self::Ni
            | Self::Cu
            | Self::Cd
            | Self::Se
            | Self::Mo => self.element().symbol(),
        }
    }

    pub const fn element(self) -> Element {
        match self {
            Self::C | Self::A => Element::C,
            Self::N | Self::NA => Element::N,
            Self::O | Self::OA => Element::O,
            Self::S | Self::SA => Element::S,
            Self::H | Self::HD => Element::H,
            Self::P => Element::P,
            Self::F => Element::F,
            Self::I => Element::I,
            Self::Mg => Element::Mg,
            Self::Mn => Element::Mn,
            Self::Zn => Element::Zn,
            Self::Ca => Element::Ca,
            Self::Fe => Element::Fe,
            Self::Cl => Element::Cl,
            Self::Br => Element::Br,
            Self::Si => Element::Si,
            Self::At => Element::At,
            Self::Na => Element::Na,
            Self::K => Element::K,
            Self::Co => Element::Co,
            Self::Ni => Element::Ni,
            Self::Cu => Element::Cu,
            Self::Cd => Element::Cd,
            Self::Se => Element::Se,
            Self::Mo => Element::Mo,
        }
    }

    pub const fn category(self) -> ElementCategory {
        self.element().category()
    }
}

impl FromStr for AdAtomType {
    type Err = ParseError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|kind| kind.code() == value)
            .ok_or_else(|| ParseError::UnknownAdType(value.to_owned()))
    }
}

impl fmt::Display for AdAtomType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// Explicit standard Vina XS types. The caller must select an already validated
/// type; this registry does not infer one from an element or a PDBQT atom record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XsAtomType {
    CH,
    CP,
    NP,
    ND,
    NA,
    NDA,
    OP,
    OD,
    OA,
    ODA,
    SP,
    PP,
    FH,
    ClH,
    BrH,
    IH,
    Si,
    At,
    MetD,
}

impl XsAtomType {
    pub const ALL: &'static [Self] = &[
        Self::CH,
        Self::CP,
        Self::NP,
        Self::ND,
        Self::NA,
        Self::NDA,
        Self::OP,
        Self::OD,
        Self::OA,
        Self::ODA,
        Self::SP,
        Self::PP,
        Self::FH,
        Self::ClH,
        Self::BrH,
        Self::IH,
        Self::Si,
        Self::At,
        Self::MetD,
    ];

    pub const fn code(self) -> &'static str {
        self.scorer_site_type().code()
    }

    /// Vina XS van der Waals radius in angstroms, **not** the AD4 radius.
    pub const fn radius_angstrom(self) -> f64 {
        match self {
            Self::CH | Self::CP => 1.9,
            Self::NP | Self::ND | Self::NA | Self::NDA => 1.8,
            Self::OP | Self::OD | Self::OA | Self::ODA => 1.7,
            Self::SP | Self::BrH => 2.0,
            Self::PP => 2.1,
            Self::FH => 1.5,
            Self::ClH => 1.8,
            Self::IH | Self::Si => 2.2,
            Self::At => 2.3,
            Self::MetD => 1.2,
        }
    }

    /// The same type in `fd-scoring`'s profile tables.
    pub const fn scorer_site_type(self) -> ScorerSiteType {
        match self {
            Self::CH => ScorerSiteType::CH,
            Self::CP => ScorerSiteType::CP,
            Self::NP => ScorerSiteType::NP,
            Self::ND => ScorerSiteType::ND,
            Self::NA => ScorerSiteType::NA,
            Self::NDA => ScorerSiteType::NDA,
            Self::OP => ScorerSiteType::OP,
            Self::OD => ScorerSiteType::OD,
            Self::OA => ScorerSiteType::OA,
            Self::ODA => ScorerSiteType::ODA,
            Self::SP => ScorerSiteType::SP,
            Self::PP => ScorerSiteType::PP,
            Self::FH => ScorerSiteType::FH,
            Self::ClH => ScorerSiteType::ClH,
            Self::BrH => ScorerSiteType::BrH,
            Self::IH => ScorerSiteType::IH,
            Self::Si => ScorerSiteType::Si,
            Self::At => ScorerSiteType::At,
            Self::MetD => ScorerSiteType::MetD,
        }
    }

    /// Radius under `profile`; [`Self::radius_angstrom`] is the Vina value.
    pub fn profile_radius(self, profile: ScoringProfileId) -> f64 {
        profile_for(profile).radius_angstrom(self.scorer_site_type())
    }

    pub const fn hydrophobic(self) -> bool {
        self.scorer_site_type().hydrophobic()
    }

    pub const fn donor(self) -> bool {
        self.scorer_site_type().donor()
    }

    pub const fn acceptor(self) -> bool {
        self.scorer_site_type().acceptor()
    }

    /// Construct a numerical pair site from an explicitly supplied XS type.
    /// It is the caller's responsibility to validate the molecular assignment.
    /// Met_D follows the upstream generic potential; it does not establish the
    /// physical validity of any particular metal coordination environment.
    pub fn to_explicit_site(self, position: Vec3) -> Result<AtomSite, EvalError> {
        let site = AtomSite {
            position,
            radius_angstrom: self.radius_angstrom(),
            hydrophobic: self.hydrophobic(),
            donor: self.donor(),
            acceptor: self.acceptor(),
        };
        site.validate()?;
        Ok(site)
    }
}

impl FromStr for XsAtomType {
    type Err = ParseError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|kind| kind.code() == value)
            .ok_or_else(|| ParseError::UnknownXsType(value.to_owned()))
    }
}

impl fmt::Display for XsAtomType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordKind {
    Atom,
    Hetatm,
}

impl fmt::Display for RecordKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Atom => "ATOM",
            Self::Hetatm => "HETATM",
        })
    }
}

/// One raw atom record. Its provenance and raw AD label are retained; no atoms
/// are deleted or reordered. Duplicate serials and molecular record ordering
/// require a separate file-level validator.
#[derive(Clone, Debug, PartialEq)]
pub struct RawPdbqtAtom {
    pub record_kind: RecordKind,
    pub serial: u32,
    /// Original columns 13-16 including spaces. This is not an element label.
    pub atom_name: String,
    pub position_angstrom: Vec3,
    /// Charge in elementary-charge units, preserved even for a Vina pair scorer
    /// that does not consume it. It is not a formal charge.
    pub partial_charge: f64,
    pub raw_ad_type: String,
    pub ad_type: AdAtomType,
    /// Original ASCII record without its optional CR/LF line terminator.
    pub raw_record: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    NonAscii,
    ControlCharacter,
    Truncated {
        minimum: usize,
        actual: usize,
    },
    UnsupportedRecord(String),
    MissingField(&'static str),
    InvalidField {
        field: &'static str,
        value: String,
    },
    NonFinite(&'static str),
    UnknownAdType(String),
    UnknownXsType(String),
    /// A field-level error located at a 1-based line of a whole document.
    Line {
        line: usize,
        error: Box<ParseError>,
    },
    /// A document structure error; `line` is 0 when no single line applies.
    Document {
        line: usize,
        error: DocumentError,
    },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonAscii => f.write_str("PDBQT atom record must contain ASCII text only"),
            Self::ControlCharacter => f.write_str("PDBQT fixed columns cannot contain tabs or control characters"),
            Self::Truncated { minimum, actual } => write!(f, "truncated PDBQT atom record: need at least {minimum} columns, got {actual}"),
            Self::UnsupportedRecord(kind) => write!(f, "expected ATOM or HETATM record, got {kind:?}"),
            Self::MissingField(field) => write!(f, "missing PDBQT {field}; no default is permitted"),
            Self::InvalidField { field, value } => write!(f, "invalid PDBQT {field}: {value:?}"),
            Self::NonFinite(field) => write!(f, "non-finite PDBQT {field}"),
            Self::UnknownAdType(code) => write!(f, "unsupported AD atom type {code:?}; labels are case-sensitive and no fallback is permitted"),
            Self::UnknownXsType(code) => write!(f, "unsupported explicit Vina XS atom type {code:?}; AD labels and XS labels are different namespaces"),
            Self::Line { line, error } => write!(f, "PDBQT line {line}: {error}"),
            Self::Document { line: 0, error } => write!(f, "PDBQT: {error}"),
            Self::Document { line, error } => write!(f, "PDBQT line {line}: {error}"),
        }
    }
}

impl std::error::Error for ParseError {}

/// Parse exactly one strict ATOM/HETATM record, preserving raw atom identity.
///
/// One-based inclusive fields: serial 7-11, name 13-16, x 31-38, y 39-46,
/// z 47-54, charge 69-76; the type field starts at column 78 and extends to EOL.
/// Supported ordinary labels contain one or two characters; the whole tail is
/// validated, so longer special types or extra tokens are not truncated. A
/// one-character type may end at column 78. Column 77 must be a space. Missing charge
/// is an error even though upstream Vina accepts it as zero. No ROOT/BRANCH or
/// TORSDOF interpretation is attempted, and no XS type is inferred.
pub fn parse_atom_record(line: &str) -> Result<RawPdbqtAtom, ParseError> {
    let line = line.strip_suffix('\n').unwrap_or(line);
    let line = line.strip_suffix('\r').unwrap_or(line);
    if !line.is_ascii() {
        return Err(ParseError::NonAscii);
    }
    if line.bytes().any(|byte| byte.is_ascii_control()) {
        return Err(ParseError::ControlCharacter);
    }
    if line.len() < 6 {
        return Err(ParseError::Truncated {
            minimum: 78,
            actual: line.len(),
        });
    }
    let record_kind = match &line[..6] {
        "ATOM  " => RecordKind::Atom,
        "HETATM" => RecordKind::Hetatm,
        other => return Err(ParseError::UnsupportedRecord(other.to_owned())),
    };
    if line.len() < 78 {
        return Err(ParseError::Truncated {
            minimum: 78,
            actual: line.len(),
        });
    }
    let serial_text = required_field(&line[6..11], "serial (columns 7-11)")?;
    let serial = serial_text
        .parse::<u32>()
        .map_err(|_| ParseError::InvalidField {
            field: "serial (columns 7-11)",
            value: serial_text.to_owned(),
        })?;
    required_field(&line[12..16], "atom name (columns 13-16)")?;
    let position_angstrom = Vec3::new(
        parse_finite_field(&line[30..38], "x coordinate (columns 31-38)")?,
        parse_finite_field(&line[38..46], "y coordinate (columns 39-46)")?,
        parse_finite_field(&line[46..54], "z coordinate (columns 47-54)")?,
    );
    let partial_charge = parse_finite_field(&line[68..76], "partial charge (columns 69-76)")?;
    if line.as_bytes()[76] != b' ' {
        return Err(ParseError::InvalidField {
            field: "type separator (column 77)",
            value: line[76..77].to_owned(),
        });
    }
    // Read the full tail so an unsupported third character or trailing comment
    // cannot be silently discarded and misinterpreted as a valid two-letter type.
    let raw_ad_type = required_field(&line[77..], "AD atom type (column 78 to EOL)")?;
    let ad_type = AdAtomType::from_str(raw_ad_type)?;
    Ok(RawPdbqtAtom {
        record_kind,
        serial,
        atom_name: line[12..16].to_owned(),
        position_angstrom,
        partial_charge,
        raw_ad_type: raw_ad_type.to_owned(),
        ad_type,
        raw_record: line.to_owned(),
    })
}

fn required_field<'a>(value: &'a str, field: &'static str) -> Result<&'a str, ParseError> {
    let value = value.trim();
    if value.is_empty() {
        Err(ParseError::MissingField(field))
    } else {
        Ok(value)
    }
}

fn parse_finite_field(value: &str, field: &'static str) -> Result<f64, ParseError> {
    let value = required_field(value, field)?;
    let parsed = value.parse::<f64>().map_err(|_| ParseError::InvalidField {
        field,
        value: value.to_owned(),
    })?;
    if !parsed.is_finite() {
        return Err(ParseError::NonFinite(field));
    }
    Ok(parsed)
}

#[cfg(test)]
mod prepared_tests;
#[cfg(test)]
mod scoring_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use fd_scoring::VinaPairScorer;

    fn record(kind: &str, serial: u32, name: &str, charge: &str, atom_type: &str) -> String {
        format!("{kind:<6}{serial:>5} {name:4} LIG A   1    {:>8}{:>8}{:>8}              {charge:>8} {atom_type:<2}", "1.250", "-2.500", "3.750")
    }

    #[test]
    fn preserves_identity_charge_and_case_sensitive_type() {
        let raw = record("HETATM", 42, " CL1", "-0.125", "Cl");
        assert_eq!(raw.len(), 79);
        let atom = parse_atom_record(&raw).unwrap();
        assert_eq!(atom.record_kind, RecordKind::Hetatm);
        assert_eq!(atom.serial, 42);
        assert_eq!(atom.atom_name, " CL1");
        assert_eq!(atom.position_angstrom, Vec3::new(1.25, -2.5, 3.75));
        assert_eq!(atom.partial_charge, -0.125);
        assert_eq!(atom.raw_ad_type, "Cl");
        assert_eq!(atom.ad_type, AdAtomType::Cl);
        assert_eq!(atom.ad_type.element(), Element::Cl);
        assert_eq!(atom.raw_record, raw);
        let carbon_named_ca = parse_atom_record(&record("ATOM", 3, " CA ", "0.250", "C")).unwrap();
        assert_eq!(carbon_named_ca.ad_type.element(), Element::C);
    }

    #[test]
    fn accepts_standard_registry_and_one_character_line_end() {
        for kind in AdAtomType::ALL {
            let parsed =
                parse_atom_record(&record("ATOM", 1, " X1 ", "0.000", kind.code())).unwrap();
            assert_eq!(parsed.ad_type, *kind);
            assert_eq!(kind.code().parse::<AdAtomType>().unwrap(), *kind);
        }
        let raw = record("ATOM", 1, " H1 ", "0.000", "HD");
        assert_eq!(
            parse_atom_record(&(raw.clone() + "\r\n"))
                .unwrap()
                .raw_record,
            raw
        );
        let one = record("ATOM", 2, " C1 ", "0.123", "C");
        assert!(parse_atom_record(one.trim_end()).is_ok());
    }

    #[test]
    fn unknown_aliases_and_special_types_never_fall_back() {
        for kind in [
            "CL", "cl", "na", "CU", "NI", "ni", "SE", "se", "MO", "mo", "Xe", "G0", "CG0", "W",
            "Q", "C extra",
        ] {
            assert!(
                matches!(
                    parse_atom_record(&record("ATOM", 1, " X1 ", "0.000", kind)),
                    Err(ParseError::UnknownAdType(_))
                ),
                "{kind}"
            );
        }
        assert_eq!("NA".parse::<AdAtomType>().unwrap().element(), Element::N);
        assert_eq!("Ca".parse::<AdAtomType>().unwrap().element(), Element::Ca);
        assert_eq!("SA".parse::<AdAtomType>().unwrap().element(), Element::S);
    }

    #[test]
    fn missing_malformed_and_nonfinite_values_are_rejected() {
        assert!(matches!(
            parse_atom_record(&record("ATOM", 1, " C1 ", "", "C")),
            Err(ParseError::MissingField(_))
        ));
        for charge in ["NaN", "inf", "-inf"] {
            assert!(matches!(
                parse_atom_record(&record("ATOM", 1, " C1 ", charge, "C")),
                Err(ParseError::NonFinite(_))
            ));
        }
        let mut raw = record("ATOM", 1, " C1 ", "0.000", "C");
        raw.replace_range(30..38, "     NaN");
        assert!(matches!(
            parse_atom_record(&raw),
            Err(ParseError::NonFinite(_))
        ));
        raw.replace_range(30..38, " INVALID");
        assert!(matches!(
            parse_atom_record(&raw),
            Err(ParseError::InvalidField { .. })
        ));
        let valid = record("ATOM", 1, " C1 ", "0.000", "C");
        for end in [0, 5, 53, 68, 77] {
            assert!(matches!(
                parse_atom_record(&valid[..end]),
                Err(ParseError::Truncated { .. })
            ));
        }
        assert!(matches!(
            parse_atom_record("REMARK not an atom record"),
            Err(ParseError::UnsupportedRecord(_))
        ));
        assert!(matches!(
            parse_atom_record(&(valid.clone() + "한")),
            Err(ParseError::NonAscii)
        ));
        assert!(matches!(
            parse_atom_record(&(valid + "\t")),
            Err(ParseError::ControlCharacter)
        ));
    }

    #[test]
    fn explicit_xs_registry_uses_vina_radii_and_features() {
        for kind in XsAtomType::ALL {
            assert_eq!(kind.code().parse::<XsAtomType>().unwrap(), *kind);
            assert!(kind.to_explicit_site(Vec3::ZERO).is_ok());
        }
        assert_eq!(XsAtomType::CH.radius_angstrom(), 1.9);
        assert_eq!(XsAtomType::ClH.radius_angstrom(), 1.8);
        assert!(XsAtomType::CH.hydrophobic());
        assert!(!XsAtomType::CP.hydrophobic());
        assert!(XsAtomType::NDA.donor() && XsAtomType::NDA.acceptor());
        assert!(!XsAtomType::SP.acceptor());
        assert!(!XsAtomType::SP.donor());
        assert!(!XsAtomType::At.hydrophobic());
        assert!(XsAtomType::MetD.donor());
        assert_eq!(XsAtomType::MetD.radius_angstrom(), 1.2);
        for raw_ad_label in ["A", "C", "N", "OA", "SA", "HD", "Cl"] {
            assert!(raw_ad_label.parse::<XsAtomType>().is_err());
        }
        assert!(XsAtomType::CH
            .to_explicit_site(Vec3::new(f64::NAN, 0.0, 0.0))
            .is_err());
    }

    #[test]
    fn explicit_types_drive_only_compatible_pair_terms() {
        let donor = XsAtomType::ND.to_explicit_site(Vec3::ZERO).unwrap();
        let acceptor = XsAtomType::OA
            .to_explicit_site(Vec3::new(3.15, 0.0, 0.0))
            .unwrap();
        let scorer = VinaPairScorer::default();
        let compatible = scorer.evaluate(&donor, &acceptor).unwrap();
        assert!((compatible.terms.hydrogen_bond - 0.5).abs() < 1e-12);
        let sulfur = XsAtomType::SP
            .to_explicit_site(Vec3::new(3.15, 0.0, 0.0))
            .unwrap();
        assert_eq!(
            scorer
                .evaluate(&donor, &sulfur)
                .unwrap()
                .terms
                .hydrogen_bond,
            0.0
        );
        assert_eq!(compatible.terms.hydrophobic, 0.0);
    }
}
