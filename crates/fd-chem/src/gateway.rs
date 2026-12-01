//! Raw-input gateway foundation: format detection, zero-dependency SDF V2000
//! and PDB record readers, an explicit [`ChemicalState`], preparation-policy
//! enforcement and a bounded external chemistry-adapter *contract*.
//!
//! Status: foundation contracts only, not a preparation pipeline. Nothing here
//! adds or removes hydrogens, assigns protonation or charges, perceives bonds,
//! bond orders, aromaticity or stereochemistry, or generates coordinates. A
//! [`ChemicalState`] is a validated view of declared source records, not a
//! [`crate::PreparedMolecule`], and carries no AD or XS typing. The adapter
//! types only validate a request and derive its cache key: this module never
//! spawns a process, touches the filesystem or calls Python.
//!
//! Rules enforced here:
//! - [`detect_input_format`] needs a recognized extension *and* content that
//!   validates as that format; disagreement is a [`FormatError`]. Detection is
//!   not parse support ([`ParseSupport`]). SDF V3000 content is reported as
//!   [`UnsupportedFormat::SdfV3000`] and [`parse_sdf_v2000`] rejects it.
//! - SDF dimensionality comes only from the header-line-2 dimensional code
//!   (columns 21-22). `3D` is three-dimensional even if every z is 0 (a planar
//!   molecule); `2D` is a depiction and any nonzero z is an error; anything
//!   else is [`Dimensionality::Undeclared`] and is never guessed from z.
//! - Fixed columns are sliced on bytes; non-ASCII bytes in a fixed-column
//!   field and short lines produce errors, never panics.
//! - Unknown is distinct from zero or false ([`Declared`]). Atom IDs are source
//!   ordinals; atoms are never reordered, merged or created. A policy that
//!   removes atoms yields a new state with an explicit parent-to-child map.
//! - PDBQT coordinate records are read only through the explicit
//!   [`PdbDialect::PdbqtCoordinatesOnly`] dialect, which reads columns 1-66 and
//!   never interprets the PDBQT partial-charge or AD-type columns.

use crate::{sha256_hex, MoleculeRole};
use fd_core::Vec3;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

/// Largest input accepted by the detector and readers.
pub const MAX_INPUT_BYTES: usize = 512 * 1024 * 1024;
/// Largest number of SDF records accepted in one file.
pub const MAX_SDF_RECORDS: usize = 100_000;
/// Largest number of ATOM/HETATM records accepted in one PDB file.
pub const MAX_PDB_ATOM_RECORDS: usize = 5_000_000;

/// A source value that is either declared by the input or not declared at all.
/// `Unknown` never means zero, neutral, absent or false.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Declared<T> {
    Known(T),
    Unknown,
}

impl<T> Declared<T> {
    pub fn known(&self) -> Option<&T> {
        match self {
            Self::Known(value) => Some(value),
            Self::Unknown => None,
        }
    }

    pub fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }
}

// ---------------------------------------------------------------- detection

/// A recognized input format. Recognition does not imply a reader exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputFormat {
    /// PDBQT coordinates; the existing prepared importer additionally requires
    /// an `fdmol-v1` manifest, which detection does not look for.
    PreparedPdbqtFdmol,
    SdfV2000,
    Pdb,
    Smiles,
    Mol2,
    Unsupported(UnsupportedFormat),
}

/// Formats recognized only so they can be reported explicitly. SDF V3000 is
/// identified from content. The others come from the extension; their own
/// structure is not validated because nothing reads them, but text formats
/// must be non-empty valid text that does not validate as a different known
/// format, and compressed files must be non-empty (never decompressed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsupportedFormat {
    SdfV3000,
    Mmcif,
    Xyz,
    InChI,
    Fasta,
    Compressed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseSupport {
    /// `load_prepared_molecule` with its manifest; [`parse_pdb_raw_records`]
    /// with [`PdbDialect::PdbqtCoordinatesOnly`] reads coordinates only.
    PreparedImporterWithManifest,
    /// [`parse_sdf_v2000`] or [`parse_pdb_raw_records`].
    RawRecordReader,
    NotImplemented,
}

/// What the content looked like when it disagreed with the extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentGuess {
    SdfV2000,
    SdfV3000,
    Pdb,
    Pdbqt,
    Mol2,
    Smiles,
    Unrecognized,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormatDetection {
    pub format: InputFormat,
    /// Lowercased extension used for the decision.
    pub extension: String,
    pub support: ParseSupport,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormatError {
    MissingExtension,
    UnknownExtension(String),
    InputTooLarge {
        bytes: usize,
        limit: usize,
    },
    Empty,
    NotText {
        reason: &'static str,
    },
    ContentMismatch {
        extension: String,
        expected: &'static str,
        found: ContentGuess,
    },
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ContentMismatch {
                extension,
                expected,
                found,
            } => write!(
                f,
                "extension .{extension} expects {expected} content, but content \
                 validates as {found:?}; neither is trusted alone"
            ),
            other => write!(f, "input format detection failed: {other:?}"),
        }
    }
}

impl std::error::Error for FormatError {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Expected {
    Pdbqt,
    Sdf,
    Pdb,
    Smiles,
    Mol2,
    Unsupported(UnsupportedFormat),
}

impl Expected {
    const fn name(self) -> &'static str {
        match self {
            Self::Pdbqt => "PDBQT",
            Self::Sdf => "SDF/MOL",
            Self::Pdb => "PDB",
            Self::Smiles => "SMILES",
            Self::Mol2 => "MOL2",
            Self::Unsupported(UnsupportedFormat::SdfV3000) => "SDF V3000",
            Self::Unsupported(UnsupportedFormat::Mmcif) => "mmCIF",
            Self::Unsupported(UnsupportedFormat::Xyz) => "XYZ",
            Self::Unsupported(UnsupportedFormat::InChI) => "InChI",
            Self::Unsupported(UnsupportedFormat::Fasta) => "FASTA",
            Self::Unsupported(UnsupportedFormat::Compressed) => "compressed",
        }
    }
}

/// Detects the input format from the path extension and validates the content
/// against it. Neither is trusted alone: an unknown extension, or content that
/// does not validate as the extension's format, is an error. This does not
/// read the filesystem and does not parse chemistry.
pub fn detect_input_format(path: &Path, bytes: &[u8]) -> Result<FormatDetection, FormatError> {
    let extension = path
        .extension()
        .ok_or(FormatError::MissingExtension)?
        .to_string_lossy()
        .to_ascii_lowercase();
    let expected = match extension.as_str() {
        "pdbqt" => Expected::Pdbqt,
        "sdf" | "sd" | "mol" => Expected::Sdf,
        "pdb" | "ent" => Expected::Pdb,
        "smi" | "smiles" => Expected::Smiles,
        "mol2" => Expected::Mol2,
        "cif" | "mmcif" | "pdbx" => Expected::Unsupported(UnsupportedFormat::Mmcif),
        "xyz" => Expected::Unsupported(UnsupportedFormat::Xyz),
        "inchi" => Expected::Unsupported(UnsupportedFormat::InChI),
        "fasta" | "fa" | "faa" => Expected::Unsupported(UnsupportedFormat::Fasta),
        "gz" | "bz2" | "xz" | "zip" | "zst" => Expected::Unsupported(UnsupportedFormat::Compressed),
        _ => return Err(FormatError::UnknownExtension(extension)),
    };
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(FormatError::InputTooLarge {
            bytes: bytes.len(),
            limit: MAX_INPUT_BYTES,
        });
    }
    if expected == Expected::Unsupported(UnsupportedFormat::Compressed) {
        // Binary by design; never decompressed here.
        return if bytes.is_empty() {
            Err(FormatError::Empty)
        } else {
            Ok(FormatDetection {
                format: InputFormat::Unsupported(UnsupportedFormat::Compressed),
                extension,
                support: ParseSupport::NotImplemented,
            })
        };
    }
    if bytes.starts_with(&[0x1f, 0x8b]) {
        return Err(FormatError::NotText {
            reason: "gzip-compressed content",
        });
    }
    if bytes.contains(&0) {
        return Err(FormatError::NotText {
            reason: "contains NUL bytes",
        });
    }
    let text = std::str::from_utf8(bytes).map_err(|_| FormatError::NotText {
        reason: "invalid UTF-8",
    })?;
    if text.trim().is_empty() {
        return Err(FormatError::Empty);
    }
    let found = sniff_content(bytes);
    let (format, support) = match (expected, found) {
        (Expected::Pdbqt, ContentGuess::Pdbqt) => (
            InputFormat::PreparedPdbqtFdmol,
            ParseSupport::PreparedImporterWithManifest,
        ),
        (Expected::Sdf, ContentGuess::SdfV2000) => {
            (InputFormat::SdfV2000, ParseSupport::RawRecordReader)
        }
        (Expected::Sdf, ContentGuess::SdfV3000) => (
            InputFormat::Unsupported(UnsupportedFormat::SdfV3000),
            ParseSupport::NotImplemented,
        ),
        (Expected::Pdb, ContentGuess::Pdb) => (InputFormat::Pdb, ParseSupport::RawRecordReader),
        (Expected::Smiles, ContentGuess::Smiles) => {
            (InputFormat::Smiles, ParseSupport::NotImplemented)
        }
        (Expected::Mol2, ContentGuess::Mol2) => (InputFormat::Mol2, ParseSupport::NotImplemented),
        (Expected::Unsupported(kind), ContentGuess::Unrecognized) => {
            (InputFormat::Unsupported(kind), ParseSupport::NotImplemented)
        }
        _ => {
            return Err(FormatError::ContentMismatch {
                extension,
                expected: expected.name(),
                found,
            })
        }
    };
    Ok(FormatDetection {
        format,
        extension,
        support,
    })
}

/// Content classification. A guess is returned only when the structural
/// markers of that format validate: MOL2 needs `@<TRIPOS>MOLECULE` first;
/// SDF needs a counts line with numeric counts and a `V2000`/`V3000` tag;
/// PDB/PDBQT need only known record names, at least one ATOM/HETATM record,
/// and every atom record in one column layout (PDBQT: blank columns 67-68, a
/// numeric partial charge in 69-76 and a type in 78-79; PDB: blank 67-72).
/// Torsion-tree records imply PDBQT. SMILES needs every line's first token to
/// pass [`is_smiles_token`].
fn sniff_content(bytes: &[u8]) -> ContentGuess {
    let lines = split_lines(bytes);
    let first_meaningful = lines
        .iter()
        .find(|line| !is_blank(line.bytes) && !line.bytes.starts_with(b"#"));
    if first_meaningful.is_some_and(|line| line.bytes.starts_with(b"@<TRIPOS>MOLECULE")) {
        return ContentGuess::Mol2;
    }
    if let Some(counts) = lines.get(3) {
        let numeric = |start, end| columns(counts.bytes, start, end).and_then(parse_int);
        let version = columns(counts.bytes, 33, 39).map(str::trim);
        if numeric(0, 3).is_some() && numeric(3, 6).is_some() {
            match version {
                Some("V2000") => return ContentGuess::SdfV2000,
                Some("V3000") => return ContentGuess::SdfV3000,
                _ => {}
            }
        }
    }
    let mut pdb_atoms = 0usize;
    let mut pdbqt_atoms = 0usize;
    let mut torsion_tree = false;
    let mut all_known = true;
    for line in lines.iter().filter(|line| !is_blank(line.bytes)) {
        match classify_record(line.bytes) {
            Some(RecordKind::Atom) => {
                if has_pdbqt_atom_tail(line.bytes) {
                    pdbqt_atoms += 1;
                } else if columns(line.bytes, 66, 72).is_some_and(|tail| tail.trim().is_empty()) {
                    pdb_atoms += 1;
                } else {
                    all_known = false;
                }
            }
            Some(RecordKind::TorsionTree) => torsion_tree = true,
            Some(_) => {}
            None => all_known = false,
        }
    }
    if all_known && pdb_atoms + pdbqt_atoms > 0 {
        if pdb_atoms == 0 {
            return ContentGuess::Pdbqt;
        }
        if pdbqt_atoms == 0 && !torsion_tree {
            return ContentGuess::Pdb;
        }
    }
    let smiles = lines
        .iter()
        .filter(|line| !is_blank(line.bytes))
        .all(|line| {
            text_of(line.bytes)
                .and_then(|text| text.split_whitespace().next())
                .is_some_and(is_smiles_token)
        });
    if smiles {
        return ContentGuess::Smiles;
    }
    ContentGuess::Unrecognized
}

/// Lexical SMILES check: outside brackets only organic-subset atoms (`B C N
/// O P S F Cl Br I`, aromatic `b c n o p s`, `*`) and bond, ring and branch
/// symbols; bracket atoms must close. Not a SMILES parser.
fn is_smiles_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    let mut index = 0;
    let mut atoms = 0usize;
    let mut in_bracket = false;
    while let Some(&c) = bytes.get(index) {
        if in_bracket {
            if c == b']' {
                in_bracket = false;
            } else if !(c.is_ascii_alphanumeric() || b"+-@:.".contains(&c)) {
                return false;
            }
        } else {
            match c {
                b'[' => {
                    in_bracket = true;
                    atoms += 1;
                }
                b'C' if bytes.get(index + 1) == Some(&b'l') => {
                    index += 1;
                    atoms += 1;
                }
                b'B' if bytes.get(index + 1) == Some(&b'r') => {
                    index += 1;
                    atoms += 1;
                }
                b'B' | b'C' | b'N' | b'O' | b'P' | b'S' | b'F' | b'I' | b'b' | b'c' | b'n'
                | b'o' | b'p' | b's' | b'*' => atoms += 1,
                b'0'..=b'9'
                | b'%'
                | b'('
                | b')'
                | b'='
                | b'#'
                | b'$'
                | b'/'
                | b'\\'
                | b'.'
                | b'-'
                | b':' => {}
                _ => return false,
            }
        }
        index += 1;
    }
    !in_bracket && atoms > 0
}

fn has_pdbqt_atom_tail(line: &[u8]) -> bool {
    // Same columns as `parse_atom_record` in lib.rs: gap 67-68, charge 69-76.
    let gap = columns(line, 66, 68).is_some_and(|text| text.trim().is_empty());
    let charge = line.len() >= 76 && columns(line, 68, 76).and_then(parse_finite).is_some();
    let ad_type = columns(line, 77, 79).is_some_and(|text| !text.trim().is_empty());
    gap && charge && ad_type
}

// ---------------------------------------------------------------- text utilities

struct Line<'a> {
    /// 1-based line number in the source.
    number: usize,
    /// Line bytes without the terminator (`\n` or `\r\n`).
    bytes: &'a [u8],
}

fn split_lines(bytes: &[u8]) -> Vec<Line<'_>> {
    let mut lines = Vec::new();
    let mut parts = bytes.split(|&byte| byte == b'\n').peekable();
    let mut number = 0;
    while let Some(part) = parts.next() {
        if part.is_empty() && parts.peek().is_none() {
            break;
        }
        number += 1;
        lines.push(Line {
            number,
            bytes: part.strip_suffix(b"\r").unwrap_or(part),
        });
    }
    lines
}

fn is_blank(bytes: &[u8]) -> bool {
    bytes.iter().all(u8::is_ascii_whitespace)
}

/// Fixed columns `[start, end)` (0-based), clipped to the line. `None` when the
/// clipped field contains a non-ASCII byte. Never panics.
fn columns(line: &[u8], start: usize, end: usize) -> Option<&str> {
    let start = start.min(line.len());
    let end = end.clamp(start, line.len());
    let field = line.get(start..end)?;
    if field.is_ascii() {
        std::str::from_utf8(field).ok()
    } else {
        None
    }
}

/// True when a fixed-width field `[start, end)` is cut inside its columns and
/// the present part is non-blank (e.g. `CA` element cut to `C`). Wholly absent
/// or blank-padded trailing fields are not partial.
fn partial_field(line: &[u8], start: usize, end: usize) -> bool {
    line.len() > start
        && line.len() < end
        && line[start..].iter().any(|byte| !byte.is_ascii_whitespace())
}

fn text_of(line: &[u8]) -> Option<&str> {
    std::str::from_utf8(line).ok()
}

fn parse_int(text: &str) -> Option<i64> {
    let text = text.trim();
    if text.is_empty() {
        None
    } else {
        text.parse().ok()
    }
}

/// `f64::from_str` accepts `inf`, `NaN` and overflowing exponents; all are
/// rejected here.
fn parse_finite(text: &str) -> Option<f64> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    text.parse::<f64>().ok().filter(|value| value.is_finite())
}

const ELEMENT_SYMBOLS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

fn is_element_symbol(text: &str) -> bool {
    ELEMENT_SYMBOLS.contains(&text)
}

// ---------------------------------------------------------------- SDF V2000

/// Header dimensional code; see the module rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dimensionality {
    Declared2d,
    Declared3d,
    Undeclared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Radical {
    Absent,
    Singlet,
    Doublet,
    Triplet,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isotope {
    /// No mass difference and no `M  ISO` entry.
    Default,
    /// Absolute mass number from `M  ISO`.
    MassNumber(u16),
    /// Atom-block mass difference, kept raw: converting it needs an isotope
    /// table, which FerrumDock does not carry.
    MassDifference(i8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclaredBondOrder {
    Single,
    Double,
    Triple,
    /// SDF bond type 4; no Kekulé order is chosen.
    Aromatic,
}

/// SDF bond stereo, relative to the bond's first atom. Never reinterpreted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondStereo {
    None,
    Up,
    Down,
    Either,
    CisTransEither,
}

/// Which lines supplied formal charges and radicals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdfChargeSource {
    AtomBlock,
    /// At least one `M  CHG` or `M  RAD` line: every atom-block charge and
    /// radical code is superseded, per the CTfile V2000 rule.
    PropertyBlock,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SdfAtom {
    /// 1-based atom number, as referenced by the bond block.
    pub number: usize,
    pub line: usize,
    pub symbol: String,
    pub position: Vec3,
    pub formal_charge: i8,
    pub radical: Radical,
    pub isotope: Isotope,
    /// Raw atom stereo parity (0-3), preserved, not interpreted.
    pub stereo_parity: u8,
    /// Raw valence field (0-15), preserved, not interpreted.
    pub declared_valence: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdfBond {
    pub line: usize,
    pub first: usize,
    pub second: usize,
    pub order: DeclaredBondOrder,
    pub stereo: BondStereo,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdfDataItem {
    pub line: usize,
    pub name: String,
    pub value_lines: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SdfRecord {
    /// 1-based record ordinal in the file.
    pub ordinal: usize,
    pub first_line: usize,
    pub title: String,
    pub program_line: String,
    pub comment: String,
    pub dimensionality: Dimensionality,
    pub chiral_flag: bool,
    pub atoms: Vec<SdfAtom>,
    pub bonds: Vec<SdfBond>,
    pub charge_source: SdfChargeSource,
    /// Atom number and nonzero atom-block charge code that a property line
    /// superseded.
    pub superseded_atom_block_codes: Vec<(usize, u8)>,
    pub data_items: Vec<SdfDataItem>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SdfDocument {
    pub source_sha256: String,
    pub records: Vec<SdfRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SdfErrorKind {
    InputTooLarge {
        bytes: usize,
        limit: usize,
    },
    Empty,
    TooManyRecords {
        limit: usize,
    },
    InvalidUtf8,
    NonAsciiField {
        field: &'static str,
    },
    Truncated {
        section: &'static str,
    },
    V3000Unsupported,
    MissingCountsVersion,
    UnknownCountsVersion(String),
    InvalidNumber {
        field: &'static str,
        text: String,
    },
    OutOfRange {
        field: &'static str,
        value: i64,
    },
    NoAtoms,
    QueryOrReactionField {
        field: &'static str,
        value: i64,
    },
    UnsupportedAtomSymbol(String),
    QueryBondType(i64),
    InvalidBondType(i64),
    InvalidBondStereo {
        bond_type: i64,
        stereo: i64,
    },
    BondAtomOutOfRange {
        atom: i64,
    },
    SelfBond {
        atom: usize,
    },
    DuplicateBond {
        first: usize,
        second: usize,
    },
    TrailingColumns {
        block: &'static str,
    },
    MalformedPropertyLine {
        tag: String,
    },
    DuplicatePropertyEntry {
        tag: String,
        atom: usize,
    },
    UnsupportedPropertyLine {
        tag: String,
    },
    /// Any `M  ISO` line together with any nonzero atom-block mass
    /// difference; rejected rather than applying a precedence rule.
    ConflictingIsotope {
        atom: usize,
    },
    PropertyAtomOutOfRange {
        atom: i64,
    },
    MissingMEnd,
    InconsistentDimensionality,
    MalformedDataHeader,
    UnexpectedDataLine,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdfError {
    /// 1-based record ordinal; 0 for file-level errors.
    pub record: usize,
    /// 1-based line; 0 when not tied to one line.
    pub line: usize,
    pub kind: SdfErrorKind,
}

impl fmt::Display for SdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SDF record {}, line {}: {:?}",
            self.record, self.line, self.kind
        )
    }
}

impl std::error::Error for SdfError {}

impl SdfDocument {
    /// The only record, or an error when the file has several: a multi-record
    /// file needs an explicit ordinal.
    pub fn single(&self) -> Result<&SdfRecord, StateError> {
        match self.records.as_slice() {
            [record] => Ok(record),
            records => Err(StateError::RecordSelectionRequired {
                records: records.len(),
            }),
        }
    }
}

/// Reads every record of an SDF/MOL V2000 file. Any malformed record rejects
/// the whole file with its record ordinal and line; per-record recovery is
/// not implemented. A file may end after `M  END` (and data items) without
/// `$$$$` (MOL file form); after the last `$$$$`, only blank lines may follow.
///
/// Accepted chemistry is deliberately narrow: element symbols only (query
/// atoms, `D`/`T` aliases, atom lists, query/reaction fields, bond types 5-8
/// are rejected); the property block may contain only `M  CHG`, `M  RAD`,
/// `M  ISO` and `M  END`. Every other property line (Sgroups, aliases, `A`,
/// `V`, `G`, `S  SKP`, R-groups, ...) is rejected, never dropped. Counts-line
/// fields after the chiral flag other than the version are obsolete and
/// ignored. Implicit hydrogen counts are not computed.
pub fn parse_sdf_v2000(bytes: &[u8]) -> Result<SdfDocument, SdfError> {
    let file_error = |kind| SdfError {
        record: 0,
        line: 0,
        kind,
    };
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(file_error(SdfErrorKind::InputTooLarge {
            bytes: bytes.len(),
            limit: MAX_INPUT_BYTES,
        }));
    }
    let lines = split_lines(bytes);
    if lines.iter().all(|line| is_blank(line.bytes)) {
        return Err(file_error(SdfErrorKind::Empty));
    }
    let mut records = Vec::new();
    let mut cursor = 0;
    while cursor < lines.len() {
        let rest = lines.get(cursor..).unwrap_or_default();
        if !records.is_empty() && rest.iter().all(|line| is_blank(line.bytes)) {
            break;
        }
        if records.len() == MAX_SDF_RECORDS {
            return Err(file_error(SdfErrorKind::TooManyRecords {
                limit: MAX_SDF_RECORDS,
            }));
        }
        let (record, next, terminated) = parse_sdf_record(&lines, cursor, records.len() + 1)?;
        records.push(record);
        cursor = next;
        if !terminated {
            break;
        }
    }
    Ok(SdfDocument {
        source_sha256: sha256_hex(bytes),
        records,
    })
}

struct SdfCursor<'l, 'a> {
    lines: &'l [Line<'a>],
    record: usize,
}

impl<'l, 'a> SdfCursor<'l, 'a> {
    fn error(&self, line: usize, kind: SdfErrorKind) -> SdfError {
        SdfError {
            record: self.record,
            line,
            kind,
        }
    }

    fn line(&self, index: usize, section: &'static str) -> Result<&'l Line<'a>, SdfError> {
        self.lines.get(index).ok_or_else(|| {
            let last = self.lines.last().map_or(0, |line| line.number);
            self.error(last, SdfErrorKind::Truncated { section })
        })
    }

    fn text(&self, line: &Line<'a>) -> Result<String, SdfError> {
        text_of(line.bytes)
            .map(str::to_owned)
            .ok_or_else(|| self.error(line.number, SdfErrorKind::InvalidUtf8))
    }

    fn field<'b>(
        &self,
        line: &Line<'b>,
        start: usize,
        end: usize,
        field: &'static str,
    ) -> Result<&'b str, SdfError> {
        if partial_field(line.bytes, start, end) {
            return Err(self.error(line.number, SdfErrorKind::Truncated { section: field }));
        }
        columns(line.bytes, start, end)
            .ok_or_else(|| self.error(line.number, SdfErrorKind::NonAsciiField { field }))
    }

    fn int(
        &self,
        line: &Line<'_>,
        start: usize,
        end: usize,
        field: &'static str,
        blank_is_zero: bool,
    ) -> Result<i64, SdfError> {
        let text = self.field(line, start, end, field)?;
        if text.trim().is_empty() && blank_is_zero {
            return Ok(0);
        }
        parse_int(text).ok_or_else(|| {
            self.error(
                line.number,
                SdfErrorKind::InvalidNumber {
                    field,
                    text: text.to_owned(),
                },
            )
        })
    }

    fn ranged(
        &self,
        line: &Line<'_>,
        value: i64,
        range: std::ops::RangeInclusive<i64>,
        field: &'static str,
    ) -> Result<i64, SdfError> {
        if range.contains(&value) {
            Ok(value)
        } else {
            Err(self.error(line.number, SdfErrorKind::OutOfRange { field, value }))
        }
    }

    fn coordinate(
        &self,
        line: &Line<'_>,
        start: usize,
        field: &'static str,
    ) -> Result<f64, SdfError> {
        let text = self.field(line, start, start + 10, field)?;
        parse_finite(text).ok_or_else(|| {
            self.error(
                line.number,
                SdfErrorKind::InvalidNumber {
                    field,
                    text: text.to_owned(),
                },
            )
        })
    }

    fn require_zero(
        &self,
        line: &Line<'_>,
        start: usize,
        field: &'static str,
    ) -> Result<(), SdfError> {
        let value = self.int(line, start, start + 3, field, true)?;
        if value == 0 {
            Ok(())
        } else {
            Err(self.error(
                line.number,
                SdfErrorKind::QueryOrReactionField { field, value },
            ))
        }
    }
}

fn is_record_end(line: &Line<'_>) -> bool {
    line.bytes.trim_ascii_end() == b"$$$$"
}

/// Returns the record, the index after it and whether `$$$$` terminated it.
fn parse_sdf_record(
    lines: &[Line<'_>],
    start: usize,
    ordinal: usize,
) -> Result<(SdfRecord, usize, bool), SdfError> {
    let cursor = SdfCursor {
        lines,
        record: ordinal,
    };
    let title_line = cursor.line(start, "header")?;
    let program_line = cursor.line(start + 1, "header")?;
    let comment_line = cursor.line(start + 2, "header")?;
    let counts = cursor.line(start + 3, "counts line")?;

    let version = cursor.field(counts, 33, 39, "counts version")?.trim();
    match version {
        "V2000" => {}
        "V3000" => return Err(cursor.error(counts.number, SdfErrorKind::V3000Unsupported)),
        "" => return Err(cursor.error(counts.number, SdfErrorKind::MissingCountsVersion)),
        other => {
            return Err(cursor.error(
                counts.number,
                SdfErrorKind::UnknownCountsVersion(other.to_owned()),
            ))
        }
    }
    let atom_count = cursor.int(counts, 0, 3, "atom count", false)?;
    let atom_count = cursor.ranged(counts, atom_count, 0..=999, "atom count")? as usize;
    let bond_count = cursor.int(counts, 3, 6, "bond count", false)?;
    let bond_count = cursor.ranged(counts, bond_count, 0..=999, "bond count")? as usize;
    cursor.require_zero(counts, 6, "atom list count")?;
    let chiral = cursor.int(counts, 12, 15, "chiral flag", true)?;
    let chiral_flag = cursor.ranged(counts, chiral, 0..=1, "chiral flag")? == 1;
    if atom_count == 0 {
        return Err(cursor.error(counts.number, SdfErrorKind::NoAtoms));
    }

    let code = cursor.field(program_line, 20, 22, "header dimensional code")?;
    let dimensionality = match code {
        "3D" => Dimensionality::Declared3d,
        "2D" => Dimensionality::Declared2d,
        _ => Dimensionality::Undeclared,
    };

    // Atom block: raw codes first, charges resolved after the property block.
    let mut atoms = Vec::with_capacity(atom_count);
    let mut atom_codes = Vec::with_capacity(atom_count);
    for offset in 0..atom_count {
        let line = cursor.line(start + 4 + offset, "atom block")?;
        let x = cursor.coordinate(line, 0, "x")?;
        let y = cursor.coordinate(line, 10, "y")?;
        let z = cursor.coordinate(line, 20, "z")?;
        let symbol = cursor.field(line, 31, 34, "atom symbol")?.trim();
        if !is_element_symbol(symbol) {
            return Err(cursor.error(
                line.number,
                SdfErrorKind::UnsupportedAtomSymbol(symbol.to_owned()),
            ));
        }
        let mass_difference = cursor.int(line, 34, 36, "mass difference", true)?;
        let mass_difference = cursor.ranged(line, mass_difference, -3..=4, "mass difference")?;
        let charge_code = cursor.int(line, 36, 39, "charge code", true)?;
        let charge_code = cursor.ranged(line, charge_code, 0..=7, "charge code")?;
        let parity = cursor.int(line, 39, 42, "stereo parity", true)?;
        let parity = cursor.ranged(line, parity, 0..=3, "stereo parity")?;
        cursor.require_zero(line, 42, "query hydrogen count")?;
        cursor.require_zero(line, 45, "stereo care box")?;
        let valence = cursor.int(line, 48, 51, "valence", true)?;
        let valence = cursor.ranged(line, valence, 0..=15, "valence")?;
        cursor.require_zero(line, 51, "H0 designator")?;
        cursor.require_zero(line, 54, "atom field rrr")?;
        cursor.require_zero(line, 57, "atom field iii")?;
        cursor.require_zero(line, 60, "atom-atom mapping number")?;
        cursor.require_zero(line, 63, "inversion/retention flag")?;
        cursor.require_zero(line, 66, "exact change flag")?;
        if !cursor
            .field(line, 69, line.bytes.len(), "atom line tail")?
            .trim()
            .is_empty()
        {
            return Err(cursor.error(line.number, SdfErrorKind::TrailingColumns { block: "atom" }));
        }
        atom_codes.push(charge_code as u8);
        atoms.push(SdfAtom {
            number: offset + 1,
            line: line.number,
            symbol: symbol.to_owned(),
            position: Vec3::new(x, y, z),
            formal_charge: 0,
            radical: Radical::Absent,
            isotope: if mass_difference == 0 {
                Isotope::Default
            } else {
                Isotope::MassDifference(mass_difference as i8)
            },
            stereo_parity: parity as u8,
            declared_valence: valence as u8,
        });
    }
    if dimensionality == Dimensionality::Declared2d
        && atoms.iter().any(|atom| atom.position.z != 0.0)
    {
        return Err(cursor.error(
            program_line.number,
            SdfErrorKind::InconsistentDimensionality,
        ));
    }

    // Bond block.
    let mut bonds = Vec::with_capacity(bond_count);
    let mut seen_pairs = BTreeSet::new();
    for offset in 0..bond_count {
        let line = cursor.line(start + 4 + atom_count + offset, "bond block")?;
        let endpoint = |begin: usize, field| -> Result<usize, SdfError> {
            let atom = cursor.int(line, begin, begin + 3, field, false)?;
            if atom < 1 || atom as usize > atom_count {
                return Err(cursor.error(line.number, SdfErrorKind::BondAtomOutOfRange { atom }));
            }
            Ok(atom as usize)
        };
        let first = endpoint(0, "bond first atom")?;
        let second = endpoint(3, "bond second atom")?;
        let bond_type = cursor.int(line, 6, 9, "bond type", false)?;
        let stereo_code = cursor.int(line, 9, 12, "bond stereo", true)?;
        cursor.require_zero(line, 12, "bond field xxx")?;
        cursor.require_zero(line, 15, "bond topology")?;
        cursor.require_zero(line, 18, "reacting center status")?;
        if !cursor
            .field(line, 21, line.bytes.len(), "bond line tail")?
            .trim()
            .is_empty()
        {
            return Err(cursor.error(line.number, SdfErrorKind::TrailingColumns { block: "bond" }));
        }
        let order = match bond_type {
            1 => DeclaredBondOrder::Single,
            2 => DeclaredBondOrder::Double,
            3 => DeclaredBondOrder::Triple,
            4 => DeclaredBondOrder::Aromatic,
            5..=8 => return Err(cursor.error(line.number, SdfErrorKind::QueryBondType(bond_type))),
            other => return Err(cursor.error(line.number, SdfErrorKind::InvalidBondType(other))),
        };
        let stereo = match (bond_type, stereo_code) {
            (_, 0) => BondStereo::None,
            (1, 1) => BondStereo::Up,
            (1, 4) => BondStereo::Either,
            (1, 6) => BondStereo::Down,
            (2, 3) => BondStereo::CisTransEither,
            _ => {
                return Err(cursor.error(
                    line.number,
                    SdfErrorKind::InvalidBondStereo {
                        bond_type,
                        stereo: stereo_code,
                    },
                ))
            }
        };
        if first == second {
            return Err(cursor.error(line.number, SdfErrorKind::SelfBond { atom: first }));
        }
        if !seen_pairs.insert((first.min(second), first.max(second))) {
            return Err(cursor.error(line.number, SdfErrorKind::DuplicateBond { first, second }));
        }
        bonds.push(SdfBond {
            line: line.number,
            first,
            second,
            order,
            stereo,
        });
    }

    // Property block, through the required `M  END`.
    let mut index = start + 4 + atom_count + bond_count;
    let mut charges = BTreeMap::new();
    let mut radicals = BTreeMap::new();
    let mut isotopes = BTreeMap::new();
    let mut property_charges = false;
    loop {
        let Some(line) = lines.get(index) else {
            let last = lines.last().map_or(0, |line| line.number);
            return Err(cursor.error(last, SdfErrorKind::MissingMEnd));
        };
        if is_record_end(line) || line.bytes.starts_with(b">") {
            return Err(cursor.error(line.number, SdfErrorKind::MissingMEnd));
        }
        let tag = cursor.field(line, 0, 6, "property tag")?;
        let entries = match tag {
            "M  END" => {
                if !cursor
                    .field(line, 6, line.bytes.len(), "M  END tail")?
                    .trim()
                    .is_empty()
                {
                    return Err(cursor.error(
                        line.number,
                        SdfErrorKind::MalformedPropertyLine {
                            tag: tag.to_owned(),
                        },
                    ));
                }
                break;
            }
            "M  CHG" | "M  RAD" | "M  ISO" => property_entries(&cursor, line, tag, atom_count)?,
            other => {
                return Err(cursor.error(
                    line.number,
                    SdfErrorKind::UnsupportedPropertyLine {
                        tag: other.trim_end().to_owned(),
                    },
                ))
            }
        };
        for (atom, value) in entries {
            let malformed = || {
                cursor.error(
                    line.number,
                    SdfErrorKind::MalformedPropertyLine {
                        tag: tag.to_owned(),
                    },
                )
            };
            let duplicate = match tag {
                "M  CHG" => {
                    property_charges = true;
                    let charge = i8::try_from(value)
                        .ok()
                        .filter(|charge| (-15..=15).contains(charge))
                        .ok_or_else(malformed)?;
                    charges.insert(atom, charge).is_some()
                }
                "M  RAD" => {
                    property_charges = true;
                    let radical = match value {
                        0 => Radical::Absent,
                        1 => Radical::Singlet,
                        2 => Radical::Doublet,
                        3 => Radical::Triplet,
                        _ => return Err(malformed()),
                    };
                    radicals.insert(atom, radical).is_some()
                }
                _ => {
                    let mass = u16::try_from(value)
                        .ok()
                        .filter(|mass| *mass > 0)
                        .ok_or_else(malformed)?;
                    isotopes.insert(atom, mass).is_some()
                }
            };
            if duplicate {
                return Err(cursor.error(
                    line.number,
                    SdfErrorKind::DuplicatePropertyEntry {
                        tag: tag.to_owned(),
                        atom,
                    },
                ));
            }
        }
        index += 1;
    }

    let mut superseded = Vec::new();
    for (atom, code) in atoms.iter_mut().zip(&atom_codes) {
        if property_charges {
            atom.formal_charge = charges.get(&atom.number).copied().unwrap_or(0);
            atom.radical = radicals
                .get(&atom.number)
                .copied()
                .unwrap_or(Radical::Absent);
            if *code != 0 {
                superseded.push((atom.number, *code));
            }
        } else {
            (atom.formal_charge, atom.radical) = match code {
                1 => (3, Radical::Absent),
                2 => (2, Radical::Absent),
                3 => (1, Radical::Absent),
                4 => (0, Radical::Doublet),
                5 => (-1, Radical::Absent),
                6 => (-2, Radical::Absent),
                7 => (-3, Radical::Absent),
                _ => (0, Radical::Absent),
            };
        }
        if !isotopes.is_empty() && atom.isotope != Isotope::Default {
            return Err(cursor.error(
                atom.line,
                SdfErrorKind::ConflictingIsotope { atom: atom.number },
            ));
        }
        if let Some(mass) = isotopes.get(&atom.number) {
            atom.isotope = Isotope::MassNumber(*mass);
        }
    }

    // Data items, through `$$$$` or end of file.
    index += 1;
    let mut data_items = Vec::new();
    let terminated = loop {
        let Some(line) = lines.get(index) else {
            break false;
        };
        if is_record_end(line) {
            index += 1;
            break true;
        }
        if is_blank(line.bytes) {
            index += 1;
            continue;
        }
        if !line.bytes.starts_with(b">") {
            return Err(cursor.error(line.number, SdfErrorKind::UnexpectedDataLine));
        }
        let header = cursor.text(line)?;
        let name = header
            .split_once('<')
            .and_then(|(_, rest)| rest.split_once('>'))
            .map(|(name, _)| name)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| cursor.error(line.number, SdfErrorKind::MalformedDataHeader))?;
        let mut item = SdfDataItem {
            line: line.number,
            name: name.to_owned(),
            value_lines: Vec::new(),
        };
        index += 1;
        while let Some(value) = lines.get(index) {
            if is_record_end(value) {
                break;
            }
            index += 1;
            if is_blank(value.bytes) {
                break;
            }
            item.value_lines.push(cursor.text(value)?);
        }
        data_items.push(item);
    };

    let record = SdfRecord {
        ordinal,
        first_line: title_line.number,
        title: cursor.text(title_line)?,
        program_line: cursor.text(program_line)?,
        comment: cursor.text(comment_line)?,
        dimensionality,
        chiral_flag,
        atoms,
        bonds,
        charge_source: if property_charges {
            SdfChargeSource::PropertyBlock
        } else {
            SdfChargeSource::AtomBlock
        },
        superseded_atom_block_codes: superseded,
        data_items,
    };
    Ok((record, index, terminated))
}

/// `M  CHG`/`M  RAD`/`M  ISO`: `nn8` entry count (1-8), then atom/value pairs.
fn property_entries(
    cursor: &SdfCursor<'_, '_>,
    line: &Line<'_>,
    tag: &str,
    atom_count: usize,
) -> Result<Vec<(usize, i64)>, SdfError> {
    let malformed = || {
        cursor.error(
            line.number,
            SdfErrorKind::MalformedPropertyLine {
                tag: tag.to_owned(),
            },
        )
    };
    let body = cursor.field(line, 6, line.bytes.len(), "property entries")?;
    let values = body
        .split_whitespace()
        .map(|token| token.parse::<i64>().map_err(|_| malformed()))
        .collect::<Result<Vec<_>, _>>()?;
    let (&count, pairs) = values.split_first().ok_or_else(malformed)?;
    if !(1..=8).contains(&count) || pairs.len() != 2 * count as usize {
        return Err(malformed());
    }
    pairs
        .chunks_exact(2)
        .map(|pair| match pair {
            [atom, value] if *atom >= 1 && *atom as usize <= atom_count => {
                Ok((*atom as usize, *value))
            }
            [atom, _] => Err(cursor.error(
                line.number,
                SdfErrorKind::PropertyAtomOutOfRange { atom: *atom },
            )),
            _ => Err(malformed()),
        })
        .collect()
}

// ---------------------------------------------------------------- PDB records

/// Column layout of coordinate records. Never inferred from content here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PdbDialect {
    /// wwPDB v3.3: columns 67-72 must be blank, 73-76 segment, 77-78 element,
    /// 79-80 formal charge.
    Pdb,
    /// AutoDock PDBQT atom records: only columns 1-66 are read. Columns 67-80
    /// (partial charge, AD type) are required to look like PDBQT but are not
    /// interpreted, so element and formal charge are [`Declared::Unknown`].
    /// Torsion-tree records are retained uninterpreted.
    PdbqtCoordinatesOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomRecordKind {
    Atom,
    Hetatm,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PdbAtomInfo {
    pub kind: AtomRecordKind,
    pub serial: i64,
    /// Atom name (columns 13-16, trimmed). A label only: never an element.
    pub name: String,
    pub altloc: Option<char>,
    pub residue_name: String,
    /// Chain ID; `' '` when blank.
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub occupancy: Option<f64>,
    pub b_factor: Option<f64>,
    /// Segment ID (columns 73-76); empty for the PDBQT dialect.
    pub segment: String,
    pub model: Option<i64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PdbAtomRecord {
    /// 1-based ordinal among ATOM/HETATM records in the file.
    pub ordinal: usize,
    pub line: usize,
    pub info: PdbAtomInfo,
    pub position: Vec3,
    /// Columns 77-78 with case normalized ("FE" -> "Fe"); never from the name.
    pub element: Declared<String>,
    /// Columns 79-80 ("2+", "1-"); blank is unknown, not zero.
    pub formal_charge: Declared<i8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdbConect {
    pub line: usize,
    /// Serial of the enclosing MODEL block; `None` for a top-level CONECT.
    pub model: Option<i64>,
    pub serial: i64,
    pub bonded: Vec<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OtherRecordClass {
    /// Header, crystallographic and per-atom annotation records (REMARK,
    /// CRYST1, ANISOU, ...): retained verbatim, never interpreted.
    Annotation,
    /// SSBOND, LINK, MODRES, MTRIXn, HYDBND, SLTBRG: chemistry or assembly
    /// declarations retained verbatim but not applied. Their presence is
    /// reported in state notes and policy decisions.
    ChemistryDeclaration,
    /// PDBQT ROOT/BRANCH/TORSDOF/BEGIN_RES/END_RES (PDBQT dialect only).
    PdbqtTorsionTree,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdbOtherRecord {
    pub line: usize,
    pub name: String,
    pub class: OtherRecordClass,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdbModelSpan {
    pub serial: i64,
    pub model_line: usize,
    pub endmdl_line: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PdbRecords {
    pub source_sha256: String,
    pub dialect: PdbDialect,
    pub atoms: Vec<PdbAtomRecord>,
    pub conect: Vec<PdbConect>,
    pub ter_lines: Vec<usize>,
    pub end_line: Option<usize>,
    pub models: Vec<PdbModelSpan>,
    pub other: Vec<PdbOtherRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PdbErrorKind {
    InputTooLarge {
        bytes: usize,
        limit: usize,
    },
    NoAtomRecords,
    TooManyAtomRecords {
        limit: usize,
    },
    InvalidUtf8,
    NonAsciiField {
        field: &'static str,
    },
    MissingField {
        field: &'static str,
    },
    InvalidNumber {
        field: &'static str,
        text: String,
    },
    NotBlank {
        columns: &'static str,
    },
    /// PDB dialect, but columns 67-72 are not blank (PDBQT partial charge?).
    LooksLikePdbqt,
    /// PDBQT dialect, but the atom record lacks the PDBQT charge/type tail.
    NotPdbqtAtomRecord,
    InvalidElement(String),
    InvalidCharge(String),
    DuplicateSerial {
        serial: i64,
        first_line: usize,
    },
    UnknownRecord(String),
    TorsionTreeInPdbDialect,
    RecordAfterEnd {
        end_line: usize,
    },
    NestedModel,
    EndmdlWithoutModel,
    UnterminatedModel {
        serial: i64,
    },
    DuplicateModel(i64),
    AtomsOutsideModel,
    ConectWithoutPartners,
    UnsupportedConectColumns,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdbError {
    /// 1-based line; 0 when not tied to one line.
    pub line: usize,
    pub kind: PdbErrorKind,
}

impl fmt::Display for PdbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PDB line {}: {:?}", self.line, self.kind)
    }
}

impl std::error::Error for PdbError {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RecordKind {
    Atom,
    Ter,
    End,
    Model,
    Endmdl,
    Conect,
    Annotation,
    Declaration,
    TorsionTree,
}

const PDB_ANNOTATION_RECORDS: [&str; 40] = [
    "HEADER", "OBSLTE", "TITLE", "SPLIT", "CAVEAT", "COMPND", "SOURCE", "KEYWDS", "EXPDTA",
    "NUMMDL", "MDLTYP", "AUTHOR", "REVDAT", "SPRSDE", "JRNL", "REMARK", "DBREF", "DBREF1",
    "DBREF2", "SEQADV", "SEQRES", "HET", "HETNAM", "HETSYN", "FORMUL", "HELIX", "SHEET", "SITE",
    "CRYST1", "ORIGX1", "ORIGX2", "ORIGX3", "SCALE1", "SCALE2", "SCALE3", "MASTER", "CISPEP",
    "ANISOU", "SIGATM", "SIGUIJ",
];

const PDB_CHEMISTRY_DECLARATIONS: [&str; 8] = [
    "SSBOND", "LINK", "MODRES", "MTRIX1", "MTRIX2", "MTRIX3", "HYDBND", "SLTBRG",
];

const PDBQT_TORSION_KEYWORDS: [&str; 7] = [
    "ROOT",
    "ENDROOT",
    "BRANCH",
    "ENDBRANCH",
    "TORSDOF",
    "BEGIN_RES",
    "END_RES",
];

/// The record name is columns 1-6 (so `HETATM12345` works). Rule for names not
/// listed here: the record is rejected with its line, never skipped.
fn classify_record(line: &[u8]) -> Option<RecordKind> {
    let first_token = text_of(line)
        .and_then(|text| text.split_whitespace().next())
        .unwrap_or("");
    if PDBQT_TORSION_KEYWORDS.contains(&first_token) {
        return Some(RecordKind::TorsionTree);
    }
    let name = columns(line, 0, 6)?.trim_end();
    Some(match name {
        "ATOM" | "HETATM" => RecordKind::Atom,
        "TER" => RecordKind::Ter,
        "END" => RecordKind::End,
        "MODEL" => RecordKind::Model,
        "ENDMDL" => RecordKind::Endmdl,
        "CONECT" => RecordKind::Conect,
        name if PDB_ANNOTATION_RECORDS.contains(&name) => RecordKind::Annotation,
        name if PDB_CHEMISTRY_DECLARATIONS.contains(&name) => RecordKind::Declaration,
        _ => return None,
    })
}

fn pdb_field<'a>(
    line: &'a [u8],
    start: usize,
    end: usize,
    field: &'static str,
) -> Result<&'a str, PdbErrorKind> {
    if partial_field(line, start, end) {
        return Err(PdbErrorKind::MissingField { field });
    }
    columns(line, start, end).ok_or(PdbErrorKind::NonAsciiField { field })
}

fn pdb_required_int(text: &str, field: &'static str) -> Result<i64, PdbErrorKind> {
    if text.trim().is_empty() {
        return Err(PdbErrorKind::MissingField { field });
    }
    parse_int(text).ok_or_else(|| PdbErrorKind::InvalidNumber {
        field,
        text: text.to_owned(),
    })
}

fn pdb_coordinate(line: &[u8], start: usize, field: &'static str) -> Result<f64, PdbErrorKind> {
    // Mandatory fixed columns must be complete: a truncated line would
    // otherwise parse a silently shortened number (e.g. `36.89` for `36.895`).
    if line.len() < start + 8 {
        return Err(PdbErrorKind::MissingField { field });
    }
    let text = pdb_field(line, start, start + 8, field)?;
    if text.trim().is_empty() {
        return Err(PdbErrorKind::MissingField { field });
    }
    parse_finite(text).ok_or_else(|| PdbErrorKind::InvalidNumber {
        field,
        text: text.to_owned(),
    })
}

fn pdb_optional_float(
    line: &[u8],
    start: usize,
    end: usize,
    field: &'static str,
) -> Result<Option<f64>, PdbErrorKind> {
    let text = pdb_field(line, start, end, field)?;
    if text.trim().is_empty() {
        return Ok(None);
    }
    parse_finite(text)
        .map(Some)
        .ok_or_else(|| PdbErrorKind::InvalidNumber {
            field,
            text: text.to_owned(),
        })
}

fn pdb_char(line: &[u8], column: usize, field: &'static str) -> Result<Option<char>, PdbErrorKind> {
    let text = pdb_field(line, column, column + 1, field)?;
    Ok(text.chars().next().filter(|c| *c != ' '))
}

fn require_blank(
    line: &[u8],
    start: usize,
    end: usize,
    label: &'static str,
) -> Result<(), PdbErrorKind> {
    if pdb_field(line, start, end, label)?.trim().is_empty() {
        Ok(())
    } else {
        Err(PdbErrorKind::NotBlank { columns: label })
    }
}

fn normalize_pdb_element(text: &str) -> Result<Declared<String>, PdbErrorKind> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Declared::Unknown);
    }
    let mut symbol = String::with_capacity(2);
    for (index, c) in trimmed.chars().enumerate() {
        if index == 0 {
            symbol.push(c.to_ascii_uppercase());
        } else {
            symbol.push(c.to_ascii_lowercase());
        }
    }
    if trimmed.len() <= 2 && is_element_symbol(&symbol) {
        Ok(Declared::Known(symbol))
    } else {
        Err(PdbErrorKind::InvalidElement(text.to_owned()))
    }
}

fn parse_pdb_charge(text: &str) -> Result<Declared<i8>, PdbErrorKind> {
    if text.trim().is_empty() {
        return Ok(Declared::Unknown);
    }
    let invalid = || PdbErrorKind::InvalidCharge(text.to_owned());
    match text.as_bytes() {
        [digit @ b'0'..=b'9', sign @ (b'+' | b'-')] => {
            let magnitude = (digit - b'0') as i8;
            Ok(Declared::Known(if *sign == b'-' {
                -magnitude
            } else {
                magnitude
            }))
        }
        _ => Err(invalid()),
    }
}

fn parse_pdb_atom(
    line: &[u8],
    dialect: PdbDialect,
    ordinal: usize,
    line_number: usize,
    model: Option<i64>,
) -> Result<PdbAtomRecord, PdbErrorKind> {
    let kind = if line.starts_with(b"HETATM") {
        AtomRecordKind::Hetatm
    } else {
        AtomRecordKind::Atom
    };
    if line.len() < 11 {
        return Err(PdbErrorKind::MissingField { field: "serial" });
    }
    let serial = pdb_required_int(pdb_field(line, 6, 11, "serial")?, "serial")?;
    let name = pdb_field(line, 12, 16, "atom name")?.trim();
    if name.is_empty() {
        return Err(PdbErrorKind::MissingField { field: "atom name" });
    }
    let altloc = pdb_char(line, 16, "altLoc")?;
    let residue_name = pdb_field(line, 17, 20, "residue name")?.trim();
    if residue_name.is_empty() {
        return Err(PdbErrorKind::MissingField {
            field: "residue name",
        });
    }
    require_blank(line, 20, 21, "21")?;
    let chain = pdb_char(line, 21, "chain")?.unwrap_or(' ');
    let residue_seq = pdb_required_int(pdb_field(line, 22, 26, "resSeq")?, "resSeq")?;
    let residue_seq = i32::try_from(residue_seq).map_err(|_| PdbErrorKind::InvalidNumber {
        field: "resSeq",
        text: residue_seq.to_string(),
    })?;
    let insertion_code = pdb_char(line, 26, "iCode")?;
    require_blank(line, 27, 30, "28-30")?;
    let position = Vec3::new(
        pdb_coordinate(line, 30, "x")?,
        pdb_coordinate(line, 38, "y")?,
        pdb_coordinate(line, 46, "z")?,
    );
    let occupancy = pdb_optional_float(line, 54, 60, "occupancy")?;
    let b_factor = pdb_optional_float(line, 60, 66, "tempFactor")?;
    let (segment, element, formal_charge) = match dialect {
        PdbDialect::Pdb => {
            if !pdb_field(line, 66, 72, "67-72")?.trim().is_empty() {
                return Err(PdbErrorKind::LooksLikePdbqt);
            }
            let segment = pdb_field(line, 72, 76, "segment")?.trim().to_owned();
            let element = normalize_pdb_element(pdb_field(line, 76, 78, "element")?)?;
            let charge = parse_pdb_charge(pdb_field(line, 78, 80, "charge")?)?;
            require_blank(line, 80, line.len(), "81+")?;
            (segment, element, charge)
        }
        PdbDialect::PdbqtCoordinatesOnly => {
            if !has_pdbqt_atom_tail(line) {
                return Err(PdbErrorKind::NotPdbqtAtomRecord);
            }
            (String::new(), Declared::Unknown, Declared::Unknown)
        }
    };
    Ok(PdbAtomRecord {
        ordinal,
        line: line_number,
        info: PdbAtomInfo {
            kind,
            serial,
            name: name.to_owned(),
            altloc,
            residue_name: residue_name.to_owned(),
            chain,
            residue_seq,
            insertion_code,
            occupancy,
            b_factor,
            segment,
            model,
        },
        position,
        element,
        formal_charge,
    })
}

fn parse_conect(
    line: &[u8],
    line_number: usize,
    model: Option<i64>,
) -> Result<PdbConect, PdbErrorKind> {
    // A serial cut mid-field would parse as a different atom (`23` -> `2`).
    if line.len() < 11 {
        return Err(PdbErrorKind::MissingField {
            field: "CONECT serial",
        });
    }
    let serial = pdb_required_int(pdb_field(line, 6, 11, "CONECT serial")?, "CONECT serial")?;
    let mut bonded = Vec::new();
    for start in [11, 16, 21, 26] {
        if line.len() > start && line.len() < start + 5 {
            return Err(PdbErrorKind::MissingField {
                field: "CONECT partner",
            });
        }
        let text = pdb_field(line, start, start + 5, "CONECT partner")?;
        if !text.trim().is_empty() {
            bonded.push(pdb_required_int(text, "CONECT partner")?);
        }
    }
    if pdb_field(line, 31, line.len(), "CONECT tail")?
        .trim()
        .is_empty()
    {
        if bonded.is_empty() {
            return Err(PdbErrorKind::ConectWithoutPartners);
        }
        Ok(PdbConect {
            line: line_number,
            model,
            serial,
            bonded,
        })
    } else {
        Err(PdbErrorKind::UnsupportedConectColumns)
    }
}

/// Reads PDB coordinate and topology records in an explicitly named dialect.
///
/// Rules: blank lines are skipped; ATOM/HETATM/TER/END/MODEL/ENDMDL/CONECT are
/// parsed; records in [`OtherRecordClass`] are retained verbatim; any other
/// record name is rejected with its line. `END` is optional, but any
/// non-blank line after it is an error. MODEL blocks are recorded, not chosen:
/// [`ChemicalState::from_pdb_records`] requires an explicit model. Atom serials
/// must be unique within a model. CONECT fields after column 31 (legacy
/// hydrogen-bond/salt-bridge partners) are rejected. Hybrid-36 serials are
/// rejected as invalid numbers.
pub fn parse_pdb_raw_records(bytes: &[u8], dialect: PdbDialect) -> Result<PdbRecords, PdbError> {
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(PdbError {
            line: 0,
            kind: PdbErrorKind::InputTooLarge {
                bytes: bytes.len(),
                limit: MAX_INPUT_BYTES,
            },
        });
    }
    let lines = split_lines(bytes);
    let mut atoms: Vec<PdbAtomRecord> = Vec::new();
    let mut conect = Vec::new();
    let mut ter_lines = Vec::new();
    let mut models: Vec<PdbModelSpan> = Vec::new();
    let mut other = Vec::new();
    let mut open_model: Option<(i64, usize)> = None;
    let mut atom_outside_model: Option<usize> = None;
    let mut end_line: Option<usize> = None;
    let mut serials: BTreeMap<(Option<i64>, i64), usize> = BTreeMap::new();
    for line in &lines {
        if is_blank(line.bytes) {
            continue;
        }
        let error = |kind| PdbError {
            line: line.number,
            kind,
        };
        if let Some(end) = end_line {
            return Err(error(PdbErrorKind::RecordAfterEnd { end_line: end }));
        }
        if columns(line.bytes, 0, 6).is_none() {
            return Err(error(PdbErrorKind::NonAsciiField {
                field: "record name",
            }));
        }
        let Some(kind) = classify_record(line.bytes) else {
            let name = columns(line.bytes, 0, 6).unwrap_or_default().trim_end();
            return Err(error(PdbErrorKind::UnknownRecord(name.to_owned())));
        };
        match kind {
            RecordKind::Atom => {
                if atoms.len() == MAX_PDB_ATOM_RECORDS {
                    return Err(error(PdbErrorKind::TooManyAtomRecords {
                        limit: MAX_PDB_ATOM_RECORDS,
                    }));
                }
                let model = open_model.map(|(serial, _)| serial);
                if model.is_none() && atom_outside_model.is_none() {
                    atom_outside_model = Some(line.number);
                }
                let record =
                    parse_pdb_atom(line.bytes, dialect, atoms.len() + 1, line.number, model)
                        .map_err(error)?;
                if let Some(first_line) = serials.insert((model, record.info.serial), line.number) {
                    return Err(error(PdbErrorKind::DuplicateSerial {
                        serial: record.info.serial,
                        first_line,
                    }));
                }
                atoms.push(record);
            }
            RecordKind::Ter => ter_lines.push(line.number),
            RecordKind::End => end_line = Some(line.number),
            RecordKind::Model => {
                if open_model.is_some() {
                    return Err(error(PdbErrorKind::NestedModel));
                }
                require_blank(line.bytes, 6, 10, "7-10").map_err(error)?;
                if line.bytes.len() < 14 {
                    return Err(error(PdbErrorKind::MissingField {
                        field: "model serial",
                    }));
                }
                if line.bytes[14..]
                    .iter()
                    .any(|byte| !byte.is_ascii_whitespace())
                {
                    return Err(error(PdbErrorKind::NotBlank { columns: "15-" }));
                }
                let text = pdb_field(line.bytes, 10, 14, "model serial").map_err(error)?;
                let serial = pdb_required_int(text, "model serial").map_err(error)?;
                if models.iter().any(|model| model.serial == serial) {
                    return Err(error(PdbErrorKind::DuplicateModel(serial)));
                }
                open_model = Some((serial, line.number));
            }
            RecordKind::Endmdl => {
                let (serial, model_line) = open_model
                    .take()
                    .ok_or(error(PdbErrorKind::EndmdlWithoutModel))?;
                models.push(PdbModelSpan {
                    serial,
                    model_line,
                    endmdl_line: line.number,
                });
            }
            RecordKind::Conect => {
                let model = open_model.map(|(serial, _)| serial);
                conect.push(parse_conect(line.bytes, line.number, model).map_err(error)?)
            }
            RecordKind::Annotation | RecordKind::Declaration | RecordKind::TorsionTree => {
                let class = match kind {
                    RecordKind::Annotation => OtherRecordClass::Annotation,
                    RecordKind::Declaration => OtherRecordClass::ChemistryDeclaration,
                    _ if dialect == PdbDialect::Pdb => {
                        return Err(error(PdbErrorKind::TorsionTreeInPdbDialect))
                    }
                    _ => OtherRecordClass::PdbqtTorsionTree,
                };
                let text = text_of(line.bytes).ok_or(error(PdbErrorKind::InvalidUtf8))?;
                let name = text.split_whitespace().next().unwrap_or_default();
                let name = if class == OtherRecordClass::PdbqtTorsionTree {
                    name
                } else {
                    columns(line.bytes, 0, 6).unwrap_or_default().trim_end()
                };
                other.push(PdbOtherRecord {
                    line: line.number,
                    name: name.to_owned(),
                    class,
                    text: text.to_owned(),
                });
            }
        }
    }
    if let Some((serial, model_line)) = open_model {
        return Err(PdbError {
            line: model_line,
            kind: PdbErrorKind::UnterminatedModel { serial },
        });
    }
    if let (false, Some(line)) = (models.is_empty(), atom_outside_model) {
        return Err(PdbError {
            line,
            kind: PdbErrorKind::AtomsOutsideModel,
        });
    }
    if atoms.is_empty() {
        return Err(PdbError {
            line: 0,
            kind: PdbErrorKind::NoAtomRecords,
        });
    }
    Ok(PdbRecords {
        source_sha256: sha256_hex(bytes),
        dialect,
        atoms,
        conect,
        ter_lines,
        end_line,
        models,
        other,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ResidueKey {
    pub model: Option<i64>,
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
}

impl ResidueKey {
    fn of(info: &PdbAtomInfo) -> Self {
        Self {
            model: info.model,
            chain: info.chain,
            residue_seq: info.residue_seq,
            insertion_code: info.insertion_code,
        }
    }
}

/// Counts read from the records; nothing is selected or resolved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdbInspection {
    pub atom_records: usize,
    pub hetatm_records: usize,
    pub chains: BTreeMap<char, usize>,
    pub altlocs: BTreeMap<char, usize>,
    pub altloc_residues: BTreeSet<ResidueKey>,
    pub models: Vec<i64>,
    pub hetero_residue_names: BTreeSet<String>,
    pub conect_records: usize,
    pub chemistry_declarations: BTreeMap<String, usize>,
}

impl PdbRecords {
    pub fn inspect(&self) -> PdbInspection {
        let mut inspection = PdbInspection {
            atom_records: 0,
            hetatm_records: 0,
            chains: BTreeMap::new(),
            altlocs: BTreeMap::new(),
            altloc_residues: BTreeSet::new(),
            models: self.models.iter().map(|model| model.serial).collect(),
            hetero_residue_names: BTreeSet::new(),
            conect_records: self.conect.len(),
            chemistry_declarations: BTreeMap::new(),
        };
        for atom in &self.atoms {
            let info = &atom.info;
            match info.kind {
                AtomRecordKind::Atom => inspection.atom_records += 1,
                AtomRecordKind::Hetatm => {
                    inspection.hetatm_records += 1;
                    inspection
                        .hetero_residue_names
                        .insert(info.residue_name.clone());
                }
            }
            *inspection.chains.entry(info.chain).or_default() += 1;
            if let Some(altloc) = info.altloc {
                *inspection.altlocs.entry(altloc).or_default() += 1;
                inspection.altloc_residues.insert(ResidueKey::of(info));
            }
        }
        for record in &self.other {
            if record.class == OtherRecordClass::ChemistryDeclaration {
                *inspection
                    .chemistry_declarations
                    .entry(record.name.clone())
                    .or_default() += 1;
            }
        }
        inspection
    }
}

// ---------------------------------------------------------------- chemical state

/// Stable atom identifier: the 1-based source ordinal (SDF atom number, or
/// PDB ATOM/HETATM record ordinal). Preserved across policy-derived states.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AtomId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceReader {
    SdfV2000,
    Pdb(PdbDialect),
}

/// Which part of a source file a state or adapter request refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceSelection {
    /// Adapter requests only: the whole input file.
    WholeInput,
    /// 1-based SDF record ordinal.
    SdfRecord(usize),
    PdbWithoutModels,
    PdbModel(i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PdbModelSelection {
    /// Valid only when the file has no MODEL records.
    NoModelRecords,
    Model(i64),
}

#[derive(Clone, Debug, PartialEq)]
pub enum AtomOrigin {
    Sdf {
        stereo_parity: u8,
        declared_valence: u8,
    },
    Pdb(PdbAtomInfo),
}

#[derive(Clone, Debug, PartialEq)]
pub struct StateAtom {
    pub id: AtomId,
    pub source_line: usize,
    pub element: Declared<String>,
    pub formal_charge: Declared<i8>,
    pub radical: Declared<Radical>,
    pub isotope: Declared<Isotope>,
    pub position: Vec3,
    pub origin: AtomOrigin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondOrigin {
    SdfBondBlock,
    /// Collapsed from every CONECT mention of the pair. Repeated mentions are
    /// not bond orders.
    PdbConect {
        mentions: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBond {
    pub first: AtomId,
    pub second: AtomId,
    pub order: Declared<DeclaredBondOrder>,
    /// SDF type 4 is `Known(true)`; Kekulé bonds are `Unknown` because
    /// aromaticity is never perceived.
    pub aromatic: Declared<bool>,
    pub stereo: Declared<BondStereo>,
    pub source_line: usize,
    pub origin: BondOrigin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Connectivity {
    /// SDF connection table: every bond between the listed atoms is declared.
    CompleteDeclared,
    /// PDB CONECT only: standard-residue bonds are absent, not "no bond".
    PartialDeclared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PolicyChoice {
    PolicyId,
    Mode,
    Coordinates,
    Chains,
    Altloc,
    Hetero,
    Disulfides,
    Protonation,
    FormalCharges,
    Components,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyDecision {
    pub choice: PolicyChoice,
    pub action: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StateProvenance {
    pub source_sha256: String,
    pub reader: SourceReader,
    pub selection: SourceSelection,
    /// Facts retained without interpretation (data items, declarations, ...).
    pub notes: Vec<String>,
    /// Every policy decision applied to reach this state, oldest first.
    pub decisions: Vec<PolicyDecision>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemovalReason {
    ChainNotSelected,
    AlternateLocationNotSelected,
    HeteroResidueRemoved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtomMapEntry {
    pub parent: AtomId,
    /// `Some` (same ID) when retained; `None` when removed.
    pub child: Option<AtomId>,
    pub removal: Option<RemovalReason>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StateLineage {
    pub parent_state_id: String,
    pub mode: PreparationMode,
    pub atom_map: Vec<AtomMapEntry>,
    pub removed_bonds: usize,
}

/// A validated view of one selected source record. It contains exactly the
/// declared atoms in source order; implicit hydrogens, protonation, charges,
/// bond orders and stereo are never inferred.
#[derive(Clone, Debug, PartialEq)]
pub struct ChemicalState {
    /// Digest over the source hash, reader, selection and, for derived states,
    /// parent state and policy.
    pub state_id: String,
    pub provenance: StateProvenance,
    pub dimensionality: Dimensionality,
    pub connectivity: Connectivity,
    pub atoms: Vec<StateAtom>,
    pub bonds: Vec<StateBond>,
    /// PDB chemistry declarations (SSBOND, LINK, ...) retained, not applied.
    pub declarations: Vec<PdbOtherRecord>,
    pub lineage: Option<StateLineage>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateError {
    RecordSelectionRequired { records: usize },
    RecordOutOfRange { ordinal: usize, records: usize },
    ModelSelectionRequired { models: Vec<i64> },
    NoModelRecords,
    ModelNotFound(i64),
    ConectUnknownSerial { line: usize, serial: i64 },
    ConectSelfBond { line: usize, serial: i64 },
    EmptySelection,
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cannot build chemical state: {self:?}")
    }
}

impl std::error::Error for StateError {}

fn raw_state_id(source_sha256: &str, reader: SourceReader, selection: SourceSelection) -> String {
    let mut encoder = KeyEncoder::new("fd-chem/gateway/raw-state/v1");
    encoder.text("source_sha256", source_sha256);
    encode_reader(&mut encoder, reader);
    encode_selection(&mut encoder, selection);
    encoder.finish()
}

impl ChemicalState {
    /// Builds the state of one explicitly selected SDF record (1-based).
    pub fn from_sdf_record(document: &SdfDocument, ordinal: usize) -> Result<Self, StateError> {
        let record = ordinal
            .checked_sub(1)
            .and_then(|index| document.records.get(index))
            .ok_or(StateError::RecordOutOfRange {
                ordinal,
                records: document.records.len(),
            })?;
        let atoms = record
            .atoms
            .iter()
            .map(|atom| StateAtom {
                id: AtomId(atom.number),
                source_line: atom.line,
                element: Declared::Known(atom.symbol.clone()),
                formal_charge: Declared::Known(atom.formal_charge),
                radical: Declared::Known(atom.radical),
                isotope: Declared::Known(atom.isotope),
                position: atom.position,
                origin: AtomOrigin::Sdf {
                    stereo_parity: atom.stereo_parity,
                    declared_valence: atom.declared_valence,
                },
            })
            .collect();
        let bonds = record
            .bonds
            .iter()
            .map(|bond| StateBond {
                first: AtomId(bond.first),
                second: AtomId(bond.second),
                order: Declared::Known(bond.order),
                aromatic: if bond.order == DeclaredBondOrder::Aromatic {
                    Declared::Known(true)
                } else {
                    Declared::Unknown
                },
                stereo: Declared::Known(bond.stereo),
                source_line: bond.line,
                origin: BondOrigin::SdfBondBlock,
            })
            .collect();
        let mut notes = vec![format!(
            "SDF record {ordinal} of {}; implicit hydrogens not computed",
            document.records.len()
        )];
        if !record.data_items.is_empty() {
            notes.push(format!(
                "{} SDF data items retained in the source record, not interpreted",
                record.data_items.len()
            ));
        }
        if !record.superseded_atom_block_codes.is_empty() {
            notes.push(format!(
                "atom-block charge codes superseded by M  CHG/M  RAD for atoms {:?}",
                record.superseded_atom_block_codes
            ));
        }
        let reader = SourceReader::SdfV2000;
        let selection = SourceSelection::SdfRecord(ordinal);
        Ok(Self {
            state_id: raw_state_id(&document.source_sha256, reader, selection),
            provenance: StateProvenance {
                source_sha256: document.source_sha256.clone(),
                reader,
                selection,
                notes,
                decisions: Vec::new(),
            },
            dimensionality: record.dimensionality,
            connectivity: Connectivity::CompleteDeclared,
            atoms,
            bonds,
            declarations: Vec::new(),
            lineage: None,
        })
    }

    /// Builds the state of an explicitly selected PDB model. PDB coordinate
    /// records are Cartesian, so the state is [`Dimensionality::Declared3d`].
    /// CONECT pairs are collapsed to one bond with unknown order, aromaticity
    /// and stereo, stored as (lower ID, higher ID).
    pub fn from_pdb_records(
        records: &PdbRecords,
        model: PdbModelSelection,
    ) -> Result<Self, StateError> {
        let selected_model = match (model, records.models.is_empty()) {
            (PdbModelSelection::NoModelRecords, true) => None,
            (PdbModelSelection::NoModelRecords, false) => {
                return Err(StateError::ModelSelectionRequired {
                    models: records.models.iter().map(|model| model.serial).collect(),
                })
            }
            (PdbModelSelection::Model(_), true) => return Err(StateError::NoModelRecords),
            (PdbModelSelection::Model(serial), false) => {
                if !records.models.iter().any(|model| model.serial == serial) {
                    return Err(StateError::ModelNotFound(serial));
                }
                Some(serial)
            }
        };
        let atoms: Vec<StateAtom> = records
            .atoms
            .iter()
            .filter(|atom| atom.info.model == selected_model)
            .map(|atom| StateAtom {
                id: AtomId(atom.ordinal),
                source_line: atom.line,
                element: atom.element.clone(),
                formal_charge: atom.formal_charge,
                radical: Declared::Unknown,
                isotope: Declared::Unknown,
                position: atom.position,
                origin: AtomOrigin::Pdb(atom.info.clone()),
            })
            .collect();
        if atoms.is_empty() {
            return Err(StateError::EmptySelection);
        }
        let by_serial: BTreeMap<i64, AtomId> = records
            .atoms
            .iter()
            .filter(|atom| atom.info.model == selected_model)
            .map(|atom| (atom.info.serial, AtomId(atom.ordinal)))
            .collect();
        let mut pairs: BTreeMap<(AtomId, AtomId), (usize, usize)> = BTreeMap::new();
        // A model-local CONECT belongs only to its own MODEL; top-level CONECT
        // records resolve against the selected model.
        for record in records
            .conect
            .iter()
            .filter(|record| record.model.is_none() || record.model == selected_model)
        {
            let lookup = |serial| {
                by_serial
                    .get(&serial)
                    .copied()
                    .ok_or(StateError::ConectUnknownSerial {
                        line: record.line,
                        serial,
                    })
            };
            let origin = lookup(record.serial)?;
            for &partner in &record.bonded {
                if partner == record.serial {
                    return Err(StateError::ConectSelfBond {
                        line: record.line,
                        serial: partner,
                    });
                }
                let other = lookup(partner)?;
                let key = (origin.min(other), origin.max(other));
                pairs.entry(key).or_insert((record.line, 0)).1 += 1;
            }
        }
        let bonds = pairs
            .into_iter()
            .map(|((first, second), (line, mentions))| StateBond {
                first,
                second,
                order: Declared::Unknown,
                aromatic: Declared::Unknown,
                stereo: Declared::Unknown,
                source_line: line,
                origin: BondOrigin::PdbConect { mentions },
            })
            .collect();
        let declarations: Vec<PdbOtherRecord> = records
            .other
            .iter()
            .filter(|record| record.class == OtherRecordClass::ChemistryDeclaration)
            .cloned()
            .collect();
        let mut notes = Vec::new();
        if records.dialect == PdbDialect::PdbqtCoordinatesOnly {
            notes.push(
                "PDBQT coordinate dialect: columns 67-80 (partial charge, AD type) not \
                 interpreted; element and formal charge unknown"
                    .to_owned(),
            );
        }
        if !declarations.is_empty() {
            notes.push(format!(
                "{} chemistry declaration records retained, not applied",
                declarations.len()
            ));
        }
        let annotations = records
            .other
            .iter()
            .filter(|record| record.class != OtherRecordClass::ChemistryDeclaration)
            .count();
        if annotations > 0 {
            notes.push(format!(
                "{annotations} annotation/torsion-tree records retained in the source records, not interpreted"
            ));
        }
        let reader = SourceReader::Pdb(records.dialect);
        let selection = match selected_model {
            Some(serial) => SourceSelection::PdbModel(serial),
            None => SourceSelection::PdbWithoutModels,
        };
        Ok(Self {
            state_id: raw_state_id(&records.source_sha256, reader, selection),
            provenance: StateProvenance {
                source_sha256: records.source_sha256.clone(),
                reader,
                selection,
                notes,
                decisions: Vec::new(),
            },
            dimensionality: Dimensionality::Declared3d,
            connectivity: Connectivity::PartialDeclared,
            atoms,
            bonds,
            declarations,
            lineage: None,
        })
    }

    pub fn atom(&self, id: AtomId) -> Option<&StateAtom> {
        self.atoms.iter().find(|atom| atom.id == id)
    }
}

// ---------------------------------------------------------------- policy

/// Prepared: validate only; any atom removal is rejected. Strict: every
/// choice relevant to the input must be explicit. Auto (rule set
/// `gateway-auto-v1`): retention-only choices default to retaining the
/// supplied state and are logged; ambiguous choices (altlocs, multiple
/// components, missing 3D) still fail. No named versioned preparation backend
/// exists yet, so Auto never transforms chemistry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparationMode {
    Prepared,
    Strict,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordinatePolicy {
    Unspecified,
    /// Only [`Dimensionality::Declared3d`] passes; 3D is never generated.
    Require3d,
    /// Keeps 2D or undeclared coordinates; such a state is not dockable.
    Allow2d,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChainPolicy {
    Unspecified,
    All,
    /// Keep only these chain IDs (`' '` is the blank chain).
    Only(BTreeSet<char>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AltlocPolicy {
    Unspecified,
    RequireNone,
    /// Keep blank-altloc atoms and this alternate; every residue with
    /// alternates must offer it. Occupancy is never used to choose.
    Select(char),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ProtonationPolicy {
    Unspecified,
    RetainSupplied,
    /// Not implemented: always [`PolicyIssue::Unsupported`].
    AddHydrogens,
    /// Not implemented: always [`PolicyIssue::Unsupported`].
    AssignAtPh(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormalChargePolicy {
    Unspecified,
    RetainSupplied,
    /// Not implemented: always [`PolicyIssue::Unsupported`].
    Neutralize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisulfidePolicy {
    Unspecified,
    /// Keep CONECT bonds and SSBOND records exactly as declared.
    DeclaredOnly,
    /// Not implemented: always [`PolicyIssue::Unsupported`].
    InferFromGeometry,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeteroPolicy {
    Unspecified,
    KeepAll,
    /// Every HETATM residue name present must be in exactly one set; listed
    /// names that are absent are rejected as stale.
    Explicit {
        keep: BTreeSet<String>,
        remove: BTreeSet<String>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentPolicy {
    Unspecified,
    RequireSingle,
    /// Keep every connected component; mixtures are not validated for docking.
    KeepAll,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparationPolicy {
    pub mode: PreparationMode,
    /// Caller-chosen name and version, e.g. `ligand-preserve-v1`.
    pub policy_id: String,
    pub coordinates: CoordinatePolicy,
    pub chains: ChainPolicy,
    pub altloc: AltlocPolicy,
    pub protonation: ProtonationPolicy,
    pub formal_charges: FormalChargePolicy,
    pub disulfides: DisulfidePolicy,
    pub hetero: HeteroPolicy,
    pub components: ComponentPolicy,
}

impl PreparationPolicy {
    /// Every choice `Unspecified`.
    pub fn unspecified(mode: PreparationMode, policy_id: impl Into<String>) -> Self {
        Self {
            mode,
            policy_id: policy_id.into(),
            coordinates: CoordinatePolicy::Unspecified,
            chains: ChainPolicy::Unspecified,
            altloc: AltlocPolicy::Unspecified,
            protonation: ProtonationPolicy::Unspecified,
            formal_charges: FormalChargePolicy::Unspecified,
            disulfides: DisulfidePolicy::Unspecified,
            hetero: HeteroPolicy::Unspecified,
            components: ComponentPolicy::Unspecified,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolicyIssue {
    /// A choice relevant to this input was left unspecified.
    Unresolved {
        choice: PolicyChoice,
        detail: String,
    },
    /// The requested operation is not implemented; it never no-ops.
    Unsupported {
        choice: PolicyChoice,
        option: &'static str,
    },
    /// An explicit option was given for a feature this input cannot have.
    NotApplicable {
        choice: PolicyChoice,
        detail: String,
    },
    /// The input violates the requested policy.
    Rejected {
        choice: PolicyChoice,
        detail: String,
    },
}

impl PolicyIssue {
    pub fn choice(&self) -> PolicyChoice {
        match self {
            Self::Unresolved { choice, .. }
            | Self::Unsupported { choice, .. }
            | Self::NotApplicable { choice, .. }
            | Self::Rejected { choice, .. } => *choice,
        }
    }
}

/// Every issue found; the policy is never partially applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyError {
    pub issues: Vec<PolicyIssue>,
}

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "preparation policy not satisfied: {:?}", self.issues)
    }
}

impl std::error::Error for PolicyError {}

struct PolicyRun {
    issues: Vec<PolicyIssue>,
    decisions: Vec<PolicyDecision>,
}

impl PolicyRun {
    fn unresolved(&mut self, choice: PolicyChoice, detail: String) {
        self.issues.push(PolicyIssue::Unresolved { choice, detail });
    }
    fn rejected(&mut self, choice: PolicyChoice, detail: String) {
        self.issues.push(PolicyIssue::Rejected { choice, detail });
    }
    fn unsupported(&mut self, choice: PolicyChoice, option: &'static str) {
        self.issues
            .push(PolicyIssue::Unsupported { choice, option });
    }
    fn not_applicable(&mut self, choice: PolicyChoice, detail: &str) {
        self.issues.push(PolicyIssue::NotApplicable {
            choice,
            detail: detail.to_owned(),
        });
    }
    fn decide(&mut self, choice: PolicyChoice, action: String) {
        self.decisions.push(PolicyDecision { choice, action });
    }
}

fn pdb_info(atom: &StateAtom) -> Option<&PdbAtomInfo> {
    match &atom.origin {
        AtomOrigin::Pdb(info) => Some(info),
        AtomOrigin::Sdf { .. } => None,
    }
}

fn component_count(atoms: &[&StateAtom], bonds: &[StateBond]) -> usize {
    let index: BTreeMap<AtomId, usize> = atoms
        .iter()
        .enumerate()
        .map(|(position, atom)| (atom.id, position))
        .collect();
    let mut parent: Vec<usize> = (0..atoms.len()).collect();
    fn root(parent: &mut [usize], mut node: usize) -> usize {
        while let Some(&next) = parent.get(node) {
            if next == node {
                break;
            }
            let grandparent = parent.get(next).copied().unwrap_or(next);
            if let Some(slot) = parent.get_mut(node) {
                *slot = grandparent;
            }
            node = next;
        }
        node
    }
    for bond in bonds {
        if let (Some(&a), Some(&b)) = (index.get(&bond.first), index.get(&bond.second)) {
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            if ra != rb {
                if let Some(slot) = parent.get_mut(ra) {
                    *slot = rb;
                }
            }
        }
    }
    (0..atoms.len())
        .filter(|&node| root(&mut parent, node) == node)
        .count()
}

/// Enforces `policy` on `state` and returns a derived state, or every issue
/// found. Unsupported operations (adding hydrogens, pH protonation,
/// neutralization, disulfide perception) fail in every mode. Options for
/// features the input cannot have (chains on SDF, components on partial PDB
/// connectivity) fail as not applicable. Retained atoms keep their IDs; the
/// lineage maps every parent atom to its child or removal reason.
pub fn apply_preparation_policy(
    state: &ChemicalState,
    policy: &PreparationPolicy,
) -> Result<ChemicalState, PolicyError> {
    let mut run = PolicyRun {
        issues: Vec::new(),
        decisions: Vec::new(),
    };
    let mode = policy.mode;
    let strict = mode == PreparationMode::Strict;
    let is_pdb = matches!(state.provenance.reader, SourceReader::Pdb(_));
    let mut removed: BTreeMap<AtomId, RemovalReason> = BTreeMap::new();

    if policy.policy_id.trim().is_empty() || !policy.policy_id.is_ascii() {
        run.rejected(
            PolicyChoice::PolicyId,
            "policy_id must be non-empty ASCII".to_owned(),
        );
    }

    // Coordinates.
    let require_3d = match policy.coordinates {
        CoordinatePolicy::Require3d => Some(true),
        CoordinatePolicy::Allow2d => Some(false),
        CoordinatePolicy::Unspecified if strict => {
            run.unresolved(
                PolicyChoice::Coordinates,
                "coordinate requirement (Require3d or Allow2d) must be explicit".to_owned(),
            );
            None
        }
        CoordinatePolicy::Unspecified => {
            run.decide(
                PolicyChoice::Coordinates,
                "unspecified: required declared 3D coordinates".to_owned(),
            );
            Some(true)
        }
    };
    match (require_3d, state.dimensionality) {
        (None, _) => {}
        (Some(true), Dimensionality::Declared3d) => {
            // Unspecified (non-strict) already recorded its decision above.
            if matches!(policy.coordinates, CoordinatePolicy::Require3d) {
                run.decide(
                    PolicyChoice::Coordinates,
                    "required declared 3D coordinates; source is Declared3d".to_owned(),
                );
            }
        }
        (Some(true), other) => run.rejected(
            PolicyChoice::Coordinates,
            format!("3D coordinates required but source is {other:?}; coordinates are never generated"),
        ),
        (Some(false), dimensionality) => run.decide(
            PolicyChoice::Coordinates,
            format!("allowed {dimensionality:?} coordinates; not a docking conformer unless declared 3D"),
        ),
    }

    // Chains.
    let present_chains: BTreeSet<char> = state
        .atoms
        .iter()
        .filter_map(pdb_info)
        .map(|info| info.chain)
        .collect();
    match (&policy.chains, is_pdb) {
        (ChainPolicy::Unspecified, false) => {}
        (_, false) => run.not_applicable(PolicyChoice::Chains, "input has no chains"),
        (ChainPolicy::Unspecified, true) if strict && present_chains.len() > 1 => run.unresolved(
            PolicyChoice::Chains,
            format!("chains {present_chains:?} present; select explicitly"),
        ),
        (ChainPolicy::Unspecified | ChainPolicy::All, true) => run.decide(
            PolicyChoice::Chains,
            format!("kept all chains {present_chains:?}"),
        ),
        (ChainPolicy::Only(selected), true) => {
            let missing: Vec<&char> = selected.difference(&present_chains).collect();
            if !missing.is_empty() {
                run.rejected(
                    PolicyChoice::Chains,
                    format!("requested chains {missing:?} are absent"),
                );
            }
            for atom in &state.atoms {
                if pdb_info(atom).is_some_and(|info| !selected.contains(&info.chain)) {
                    removed.insert(atom.id, RemovalReason::ChainNotSelected);
                }
            }
            run.decide(PolicyChoice::Chains, format!("kept chains {selected:?}"));
        }
    }

    // Alternate locations, among atoms still retained.
    let mut sites: BTreeMap<ResidueKey, BTreeSet<char>> = BTreeMap::new();
    for atom in state
        .atoms
        .iter()
        .filter(|atom| !removed.contains_key(&atom.id))
    {
        if let Some(info) = pdb_info(atom) {
            if let Some(altloc) = info.altloc {
                sites
                    .entry(ResidueKey::of(info))
                    .or_default()
                    .insert(altloc);
            }
        }
    }
    match (policy.altloc, is_pdb) {
        (AltlocPolicy::Unspecified, false) => {}
        (_, false) => run.not_applicable(PolicyChoice::Altloc, "input has no alternate locations"),
        (_, true) if sites.is_empty() => {
            if let AltlocPolicy::Select(wanted) = policy.altloc {
                run.rejected(
                    PolicyChoice::Altloc,
                    format!("altloc {wanted:?} requested but no alternate locations are present"),
                );
            } else {
                run.decide(PolicyChoice::Altloc, "no alternate locations present".to_owned());
            }
        }
        (AltlocPolicy::Unspecified, true) => run.unresolved(
            PolicyChoice::Altloc,
            format!(
                "{} residues have alternate locations; select one explicitly (no occupancy-based choice)",
                sites.len()
            ),
        ),
        (AltlocPolicy::RequireNone, true) => run.rejected(
            PolicyChoice::Altloc,
            format!("{} residues have alternate locations", sites.len()),
        ),
        (AltlocPolicy::Select(wanted), true) => {
            let lacking: Vec<&ResidueKey> = sites
                .iter()
                .filter(|(_, altlocs)| !altlocs.contains(&wanted))
                .map(|(key, _)| key)
                .collect();
            if lacking.is_empty() {
                for atom in &state.atoms {
                    let other = pdb_info(atom)
                        .and_then(|info| info.altloc)
                        .is_some_and(|altloc| altloc != wanted);
                    if other && !removed.contains_key(&atom.id) {
                        removed.insert(atom.id, RemovalReason::AlternateLocationNotSelected);
                    }
                }
                run.decide(
                    PolicyChoice::Altloc,
                    format!("selected altloc {wanted:?} plus blank-altloc atoms at {} residues", sites.len()),
                );
            } else {
                run.rejected(
                    PolicyChoice::Altloc,
                    format!("residues {lacking:?} lack altloc {wanted:?}; no fallback is chosen"),
                );
            }
        }
    }

    // Hetero residues, among atoms still retained.
    let hetero_names: BTreeSet<String> = state
        .atoms
        .iter()
        .filter(|atom| !removed.contains_key(&atom.id))
        .filter_map(pdb_info)
        .filter(|info| info.kind == AtomRecordKind::Hetatm)
        .map(|info| info.residue_name.clone())
        .collect();
    match (&policy.hetero, is_pdb) {
        (HeteroPolicy::Unspecified, false) => {}
        (_, false) => run.not_applicable(PolicyChoice::Hetero, "input has no HETATM records"),
        (HeteroPolicy::Unspecified, true) if strict && !hetero_names.is_empty() => run.unresolved(
            PolicyChoice::Hetero,
            format!("HETATM residues {hetero_names:?} need an explicit keep/remove policy"),
        ),
        (HeteroPolicy::Unspecified | HeteroPolicy::KeepAll, true) => run.decide(
            PolicyChoice::Hetero,
            format!("kept all HETATM residues {hetero_names:?}; none stripped"),
        ),
        (HeteroPolicy::Explicit { keep, remove }, true) => {
            let overlap: Vec<&String> = keep.intersection(remove).collect();
            let listed: BTreeSet<&String> = keep.union(remove).collect();
            let unlisted: Vec<&String> = hetero_names
                .iter()
                .filter(|name| !listed.contains(name))
                .collect();
            let stale: Vec<&&String> = listed
                .iter()
                .filter(|name| !hetero_names.contains(name.as_str()))
                .collect();
            if !overlap.is_empty() {
                run.rejected(
                    PolicyChoice::Hetero,
                    format!("residues {overlap:?} are both kept and removed"),
                );
            }
            if !unlisted.is_empty() {
                run.unresolved(
                    PolicyChoice::Hetero,
                    format!("HETATM residues {unlisted:?} are neither kept nor removed"),
                );
            }
            if !stale.is_empty() {
                run.rejected(
                    PolicyChoice::Hetero,
                    format!("listed residues {stale:?} are not present"),
                );
            }
            for atom in &state.atoms {
                let drop = pdb_info(atom).is_some_and(|info| {
                    info.kind == AtomRecordKind::Hetatm && remove.contains(&info.residue_name)
                });
                if drop && !removed.contains_key(&atom.id) {
                    removed.insert(atom.id, RemovalReason::HeteroResidueRemoved);
                }
            }
            run.decide(
                PolicyChoice::Hetero,
                format!("kept HETATM residues {keep:?}; removed {remove:?}"),
            );
        }
    }

    // Disulfides.
    let ssbond = state
        .declarations
        .iter()
        .filter(|record| record.name == "SSBOND")
        .count();
    let has_cys = state
        .atoms
        .iter()
        .filter_map(pdb_info)
        .any(|info| info.residue_name == "CYS");
    match (policy.disulfides, is_pdb) {
        (DisulfidePolicy::InferFromGeometry, _) => {
            run.unsupported(PolicyChoice::Disulfides, "InferFromGeometry")
        }
        (DisulfidePolicy::Unspecified, false) => {}
        (_, false) => run.not_applicable(PolicyChoice::Disulfides, "input has no residues"),
        (DisulfidePolicy::Unspecified, true) if strict && (ssbond > 0 || has_cys) => run.unresolved(
            PolicyChoice::Disulfides,
            format!("CYS residues or {ssbond} SSBOND records present; disulfide policy must be explicit"),
        ),
        (DisulfidePolicy::Unspecified | DisulfidePolicy::DeclaredOnly, true) => run.decide(
            PolicyChoice::Disulfides,
            format!("declared connectivity only; {ssbond} SSBOND records retained, not applied; none perceived"),
        ),
    }

    let retained: Vec<&StateAtom> = state
        .atoms
        .iter()
        .filter(|atom| !removed.contains_key(&atom.id))
        .collect();

    // Protonation and hydrogens.
    let explicit_h = retained
        .iter()
        .filter(|atom| atom.element.known().is_some_and(|symbol| symbol == "H"))
        .count();
    let unknown_elements = retained
        .iter()
        .filter(|atom| atom.element.is_unknown())
        .count();
    match policy.protonation {
        ProtonationPolicy::AddHydrogens => run.unsupported(PolicyChoice::Protonation, "AddHydrogens"),
        ProtonationPolicy::AssignAtPh(_) => run.unsupported(PolicyChoice::Protonation, "AssignAtPh"),
        ProtonationPolicy::Unspecified if strict => run.unresolved(
            PolicyChoice::Protonation,
            "protonation policy must be explicit".to_owned(),
        ),
        ProtonationPolicy::Unspecified | ProtonationPolicy::RetainSupplied => run.decide(
            PolicyChoice::Protonation,
            format!(
                "retained supplied hydrogens ({explicit_h} declared H, {unknown_elements} atoms with \
                 undeclared element); no pH selected; not validated as physiological"
            ),
        ),
    }

    // Formal charges.
    let unknown_charges = retained
        .iter()
        .filter(|atom| atom.formal_charge.is_unknown())
        .count();
    let charged = retained
        .iter()
        .filter(|atom| {
            atom.formal_charge
                .known()
                .is_some_and(|charge| *charge != 0)
        })
        .count();
    match policy.formal_charges {
        FormalChargePolicy::Neutralize => run.unsupported(PolicyChoice::FormalCharges, "Neutralize"),
        FormalChargePolicy::Unspecified if strict => run.unresolved(
            PolicyChoice::FormalCharges,
            "formal-charge policy must be explicit".to_owned(),
        ),
        FormalChargePolicy::Unspecified | FormalChargePolicy::RetainSupplied => run.decide(
            PolicyChoice::FormalCharges,
            format!("retained supplied formal charges ({charged} nonzero, {unknown_charges} undeclared and kept unknown)"),
        ),
    }

    // Connected components (complete connectivity only).
    match (policy.components, state.connectivity) {
        (ComponentPolicy::Unspecified, Connectivity::PartialDeclared) => {}
        (_, Connectivity::PartialDeclared) => run.not_applicable(
            PolicyChoice::Components,
            "connectivity is partial; components cannot be determined",
        ),
        (policy_components, Connectivity::CompleteDeclared) => {
            let components = component_count(&retained, &state.bonds);
            match policy_components {
                _ if components <= 1 => run.decide(
                    PolicyChoice::Components,
                    "single connected component".to_owned(),
                ),
                ComponentPolicy::Unspecified => run.unresolved(
                    PolicyChoice::Components,
                    format!(
                        "{components} disconnected components; no fragment is picked automatically"
                    ),
                ),
                ComponentPolicy::RequireSingle => run.rejected(
                    PolicyChoice::Components,
                    format!("{components} disconnected components"),
                ),
                ComponentPolicy::KeepAll => run.decide(
                    PolicyChoice::Components,
                    format!("kept all {components} components; mixture not validated for docking"),
                ),
            }
        }
    }

    if retained.is_empty() {
        let choice = match removed.values().next() {
            Some(RemovalReason::ChainNotSelected) => PolicyChoice::Chains,
            Some(RemovalReason::AlternateLocationNotSelected) => PolicyChoice::Altloc,
            _ => PolicyChoice::Hetero,
        };
        run.rejected(choice, "policy leaves no retained atoms".to_owned());
    }
    if mode == PreparationMode::Prepared && !removed.is_empty() {
        run.rejected(
            PolicyChoice::Mode,
            format!(
                "prepared mode forbids removing atoms; {} would be removed",
                removed.len()
            ),
        );
    }
    if !run.issues.is_empty() {
        return Err(PolicyError { issues: run.issues });
    }

    let atoms: Vec<StateAtom> = retained.into_iter().cloned().collect();
    let bonds: Vec<StateBond> = state
        .bonds
        .iter()
        .filter(|bond| !removed.contains_key(&bond.first) && !removed.contains_key(&bond.second))
        .cloned()
        .collect();
    let atom_map = state
        .atoms
        .iter()
        .map(|atom| {
            let removal = removed.get(&atom.id).copied();
            AtomMapEntry {
                parent: atom.id,
                child: removal.is_none().then_some(atom.id),
                removal,
            }
        })
        .collect();
    let mut encoder = KeyEncoder::new("fd-chem/gateway/policy-state/v1");
    encoder.text("parent_state_id", &state.state_id);
    encode_policy(&mut encoder, policy);
    let mut provenance = state.provenance.clone();
    provenance.decisions.extend(run.decisions);
    let removed_bonds = state.bonds.len() - bonds.len();
    Ok(ChemicalState {
        state_id: encoder.finish(),
        provenance,
        dimensionality: state.dimensionality,
        connectivity: state.connectivity,
        atoms,
        bonds,
        declarations: state.declarations.clone(),
        lineage: Some(StateLineage {
            parent_state_id: state.state_id.clone(),
            mode,
            atom_map,
            removed_bonds,
        }),
    })
}

// ---------------------------------------------------------------- canonical encoding

/// Unambiguous canonical encoding: every element is a u64 little-endian byte
/// length followed by the bytes; fields carry a name; lists carry a count.
struct KeyEncoder {
    bytes: Vec<u8>,
}

impl KeyEncoder {
    fn new(domain: &str) -> Self {
        let mut encoder = Self { bytes: Vec::new() };
        encoder.raw(domain.as_bytes());
        encoder
    }

    fn raw(&mut self, value: &[u8]) {
        self.bytes
            .extend_from_slice(&(value.len() as u64).to_le_bytes());
        self.bytes.extend_from_slice(value);
    }

    fn bytes(&mut self, field: &str, value: &[u8]) {
        self.raw(field.as_bytes());
        self.raw(value);
    }

    fn text(&mut self, field: &str, value: &str) {
        self.bytes(field, value.as_bytes());
    }

    fn u64(&mut self, field: &str, value: u64) {
        self.bytes(field, &value.to_le_bytes());
    }

    fn list<'v>(&mut self, field: &str, values: impl ExactSizeIterator<Item = &'v [u8]>) {
        self.u64(field, values.len() as u64);
        for value in values {
            self.raw(value);
        }
    }

    fn finish(self) -> String {
        sha256_hex(&self.bytes)
    }
}

fn encode_reader(encoder: &mut KeyEncoder, reader: SourceReader) {
    let tag = match reader {
        SourceReader::SdfV2000 => "sdf-v2000",
        SourceReader::Pdb(PdbDialect::Pdb) => "pdb",
        SourceReader::Pdb(PdbDialect::PdbqtCoordinatesOnly) => "pdbqt-coordinates-only",
    };
    encoder.text("reader", tag);
}

fn encode_selection(encoder: &mut KeyEncoder, selection: SourceSelection) {
    match selection {
        SourceSelection::WholeInput => encoder.text("selection", "whole-input"),
        SourceSelection::SdfRecord(ordinal) => {
            encoder.text("selection", "sdf-record");
            encoder.u64("ordinal", ordinal as u64);
        }
        SourceSelection::PdbWithoutModels => encoder.text("selection", "pdb-without-models"),
        SourceSelection::PdbModel(serial) => {
            encoder.text("selection", "pdb-model");
            encoder.bytes("model", &serial.to_le_bytes());
        }
    }
}

fn encode_policy(encoder: &mut KeyEncoder, policy: &PreparationPolicy) {
    // Exhaustive destructuring: a new policy field fails to compile here.
    let PreparationPolicy {
        mode,
        policy_id,
        coordinates,
        chains,
        altloc,
        protonation,
        formal_charges,
        disulfides,
        hetero,
        components,
    } = policy;
    encoder.text("mode", &format!("{mode:?}"));
    encoder.text("policy_id", policy_id);
    encoder.text("coordinates", &format!("{coordinates:?}"));
    match chains {
        ChainPolicy::Only(selected) => {
            encoder.text("chains", "only");
            let ids: Vec<String> = selected.iter().map(char::to_string).collect();
            encoder.list("chain_ids", ids.iter().map(String::as_bytes));
        }
        other => encoder.text("chains", &format!("{other:?}")),
    }
    match altloc {
        AltlocPolicy::Select(wanted) => {
            encoder.text("altloc", "select");
            encoder.text("altloc_id", &wanted.to_string());
        }
        other => encoder.text("altloc", &format!("{other:?}")),
    }
    match protonation {
        ProtonationPolicy::AssignAtPh(ph) => {
            encoder.text("protonation", "assign-at-ph");
            encoder.u64("ph_bits", ph.to_bits());
        }
        other => encoder.text("protonation", &format!("{other:?}")),
    }
    encoder.text("formal_charges", &format!("{formal_charges:?}"));
    encoder.text("disulfides", &format!("{disulfides:?}"));
    match hetero {
        HeteroPolicy::Explicit { keep, remove } => {
            encoder.text("hetero", "explicit");
            encoder.list("hetero_keep", keep.iter().map(String::as_bytes));
            encoder.list("hetero_remove", remove.iter().map(String::as_bytes));
        }
        other => encoder.text("hetero", &format!("{other:?}")),
    }
    encoder.text("components", &format!("{components:?}"));
}

// ---------------------------------------------------------------- adapter contract

pub const MAX_ADAPTER_TIMEOUT_MS: u64 = 6 * 60 * 60 * 1000;
pub const MAX_ADAPTER_STDOUT_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_ADAPTER_STDERR_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_ADAPTER_OUTPUT_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub const MAX_ADAPTER_ARGS: usize = 256;
pub const MAX_ADAPTER_ARG_BYTES: usize = 4096;

/// Resource bounds a future runner must enforce. They bound success or
/// failure, not the content of a successful output, so they are excluded from
/// the cache key; a runner must never cache a failed or truncated run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterLimits {
    pub timeout_ms: u64,
    pub max_stdout_bytes: u64,
    pub max_stderr_bytes: u64,
    pub max_output_bytes: u64,
}

/// Programs a request may name: an absolute path without `..`, or a bare
/// program name without `/`. Matching is exact; no shell is involved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterCommandAllowlist {
    programs: BTreeSet<String>,
}

impl AdapterCommandAllowlist {
    pub fn new<I, S>(programs: I) -> Result<Self, AdapterContractError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let programs: BTreeSet<String> = programs.into_iter().map(Into::into).collect();
        if programs.is_empty() {
            return Err(AdapterContractError::EmptyAllowlist);
        }
        for program in &programs {
            validate_program(program)?;
        }
        Ok(Self { programs })
    }

    pub fn contains(&self, program: &str) -> bool {
        self.programs.contains(program)
    }
}

fn validate_program(program: &str) -> Result<(), AdapterContractError> {
    let invalid = |reason| AdapterContractError::InvalidProgram {
        program: program.to_owned(),
        reason,
    };
    if program.is_empty() {
        return Err(invalid("empty"));
    }
    if program.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(invalid("control or whitespace character"));
    }
    if let Some(path) = program.strip_prefix('/') {
        if path
            .split('/')
            .any(|part| part == ".." || part == "." || part.is_empty())
        {
            return Err(invalid("non-normalized absolute path"));
        }
    } else if program.contains('/') {
        return Err(invalid("relative path"));
    }
    Ok(())
}

/// Description of one request to an optional local chemistry adapter
/// (e.g. a pinned RDKit/Meeko process). This is a contract only: FerrumDock
/// executes nothing here and has no Python dependency.
#[derive(Clone, Debug, PartialEq)]
pub struct ChemistryAdapterRequest {
    pub adapter_name: String,
    pub adapter_version: String,
    /// SHA-256 of the adapter's environment/dependency lock.
    pub environment_lock_sha256: String,
    /// Program, matched exactly against the allowlist.
    pub command: String,
    /// Argument vector, passed without shell interpolation.
    pub args: Vec<String>,
    pub source_sha256: String,
    pub role: MoleculeRole,
    pub selection: SourceSelection,
    pub policy: PreparationPolicy,
    /// Scorer/typing requirement the output must satisfy, e.g. `vina-xs-bb64e5e-v1`.
    pub scorer_requirement: String,
    pub seed: Option<u64>,
    /// Any other output-affecting setting, e.g. charge model or schema version.
    pub settings: BTreeMap<String, String>,
    pub limits: AdapterLimits,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdapterContractError {
    EmptyAllowlist,
    EmptyField(&'static str),
    InvalidDigest(&'static str),
    InvalidProgram {
        program: String,
        reason: &'static str,
    },
    CommandNotAllowed(String),
    TooManyArgs {
        count: usize,
        limit: usize,
    },
    ArgumentTooLong {
        index: usize,
        bytes: usize,
        limit: usize,
    },
    NulByte(&'static str),
    LimitOutOfRange {
        field: &'static str,
        value: u64,
        max: u64,
    },
}

impl fmt::Display for AdapterContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid chemistry adapter request: {self:?}")
    }
}

impl std::error::Error for AdapterContractError {}

/// Lowercase hex SHA-256 over the canonical request encoding.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChemistryAdapterCacheKey(String);

impl ChemistryAdapterCacheKey {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ChemistryAdapterCacheKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

impl ChemistryAdapterRequest {
    pub fn validate(
        &self,
        allowlist: &AdapterCommandAllowlist,
    ) -> Result<(), AdapterContractError> {
        use AdapterContractError as E;
        for (field, value) in [
            ("adapter_name", &self.adapter_name),
            ("adapter_version", &self.adapter_version),
            ("scorer_requirement", &self.scorer_requirement),
            ("policy_id", &self.policy.policy_id),
        ] {
            if value.trim().is_empty() {
                return Err(E::EmptyField(field));
            }
            if value.contains('\0') {
                return Err(E::NulByte(field));
            }
        }
        if !is_sha256_hex(&self.source_sha256) {
            return Err(E::InvalidDigest("source_sha256"));
        }
        if !is_sha256_hex(&self.environment_lock_sha256) {
            return Err(E::InvalidDigest("environment_lock_sha256"));
        }
        validate_program(&self.command)?;
        if !allowlist.contains(&self.command) {
            return Err(E::CommandNotAllowed(self.command.clone()));
        }
        if self.args.len() > MAX_ADAPTER_ARGS {
            return Err(E::TooManyArgs {
                count: self.args.len(),
                limit: MAX_ADAPTER_ARGS,
            });
        }
        for (index, arg) in self.args.iter().enumerate() {
            if arg.len() > MAX_ADAPTER_ARG_BYTES {
                return Err(E::ArgumentTooLong {
                    index,
                    bytes: arg.len(),
                    limit: MAX_ADAPTER_ARG_BYTES,
                });
            }
            if arg.contains('\0') {
                return Err(E::NulByte("args"));
            }
        }
        for (key, value) in &self.settings {
            if key.trim().is_empty() {
                return Err(E::EmptyField("settings key"));
            }
            if key.contains('\0') || value.contains('\0') {
                return Err(E::NulByte("settings"));
            }
        }
        let limits = self.limits;
        for (field, value, max) in [
            ("timeout_ms", limits.timeout_ms, MAX_ADAPTER_TIMEOUT_MS),
            (
                "max_stdout_bytes",
                limits.max_stdout_bytes,
                MAX_ADAPTER_STDOUT_BYTES,
            ),
            (
                "max_stderr_bytes",
                limits.max_stderr_bytes,
                MAX_ADAPTER_STDERR_BYTES,
            ),
            (
                "max_output_bytes",
                limits.max_output_bytes,
                MAX_ADAPTER_OUTPUT_BYTES,
            ),
        ] {
            if value == 0 || value > max {
                return Err(E::LimitOutOfRange { field, value, max });
            }
        }
        Ok(())
    }

    /// Validates the request, then derives its cache key from the source hash,
    /// role, selection, adapter identity and version, environment lock,
    /// command, arguments, full policy, scorer requirement, seed and settings.
    /// `limits` are excluded (see [`AdapterLimits`]).
    pub fn cache_key(
        &self,
        allowlist: &AdapterCommandAllowlist,
    ) -> Result<ChemistryAdapterCacheKey, AdapterContractError> {
        self.validate(allowlist)?;
        let Self {
            adapter_name,
            adapter_version,
            environment_lock_sha256,
            command,
            args,
            source_sha256,
            role,
            selection,
            policy,
            scorer_requirement,
            seed,
            settings,
            limits: _,
        } = self;
        let mut encoder = KeyEncoder::new("fd-chem/gateway/chemistry-adapter-cache-key/v1");
        encoder.text("source_sha256", source_sha256);
        encoder.text(
            "role",
            match role {
                MoleculeRole::Receptor => "receptor",
                MoleculeRole::Ligand => "ligand",
            },
        );
        encode_selection(&mut encoder, *selection);
        encoder.text("adapter_name", adapter_name);
        encoder.text("adapter_version", adapter_version);
        encoder.text("environment_lock_sha256", environment_lock_sha256);
        encoder.text("command", command);
        encoder.list("args", args.iter().map(String::as_bytes));
        encode_policy(&mut encoder, policy);
        encoder.text("scorer_requirement", scorer_requirement);
        match seed {
            Some(seed) => encoder.u64("seed", *seed),
            None => encoder.text("seed", "none"),
        }
        encoder.u64("settings", settings.len() as u64);
        for (key, value) in settings {
            encoder.raw(key.as_bytes());
            encoder.raw(value.as_bytes());
        }
        Ok(ChemistryAdapterCacheKey(encoder.finish()))
    }
}
