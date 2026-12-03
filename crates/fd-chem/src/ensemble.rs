//! Strict external prepared ensembles (`fdensemble-v1`).
//!
//! The first significant line is `fdensemble-v1`. Supply one each of
//! `role=receptor|ligand`, `state_id=<id>`, `reference=<member-id>`,
//! `frame=<id>`, `center=x,y,z` and `size=x,y,z` (full edge lengths in Å),
//! plus these records:
//!
//! ```text
//! member <id> <relative-fdmol-path> <generator-id>
//! atom <member-id> <canonical-id> <prepared-decimal-serial>
//! mobile <canonical-id>
//! ```
//!
//! Use ASCII, blanks and full-line `#` comments. IDs are at most 64 ASCII
//! letters, digits, periods, underscores or hyphens, starting with a letter,
//! digit or underscore. Paths are relative to the file naming them, with no
//! empty, dot, parent or symlink components under the ensemble directory.
//! Keep the input files and their directory tree stable until loading finishes.
//! The loader checks paths and reads exact bytes from each opened regular file.
//! The directory identity is unpinned across reads, and filesystem changes can
//! race with these checks. On platforms without the Linux nonblocking open,
//! replacing a file with a special file can also block access.
//! Every atom, including retained H, needs a map row in every member. The map
//! points to each member's original PDBQT order. Frame and state are caller
//! declarations. The loader checks one box per ensemble and verifies receptor
//! coordinates in the declared frame without superimposing them. Callers
//! comparing a receptor and ligand ensemble must require equal frames and boxes.
//!
//! Members must have the same declared preparation policy, authoritative
//! covalent graph, atom types, exact numeric partial charges, and identical
//! optional formal charge, isotope and retained-parent annotations. Unknown
//! annotations stay unknown. Bond order and retained H identity constrain
//! tautomer and protonation changes visible in the prepared representation.
//! Meeko `SMILES IDX`, `H PARENT` and `INDEX MAP` remarks are checked against
//! the prepared serials and, where resolvable, the retained-H graph. Accepted
//! remarks are preserved verbatim. Source indices refer to upstream records.
//! The caller must establish absolute stereo, protonation, tautomer and merged
//! H state during upstream preparation and declare the shared state ID. The
//! prepared format carries only the graph and available atom annotations.
//! The loader checks relative tetrahedral and ordinary double-bond geometry,
//! including determinate geometry in the reference. It excludes equivalent
//! terminal atoms and simple equivalent terminal groups before testing stereo.
//! Potential heteroatom centers, cumulated double bonds and potential axes
//! between unsaturated atoms retain their local bond vectors. Ring symmetry,
//! complex substituent equivalence and barriers to axial rotation require
//! upstream perception and can lead to conservative rejection here.
//! Retained REMARKs are capped at 16,384 records and 1 MiB of text per member,
//! and 32,768 records and 4 MiB of text per ensemble, before PDBQT parsing.
//!
//! Receptor `mobile` rows are optional and limited to standard amino-acid
//! side-chain atoms connected to the same residue's alpha carbon, including
//! H bonded to a side-chain heavy atom. Backbone and undeclared atoms must stay
//! within [FIXED_ATOM_TOLERANCE_ANGSTROM] by Euclidean distance in the original
//! coordinates. Each member remains rigid at search time.

use crate::molecule::{load_prepared_snapshot, read_snapshot_file, SnapshotLimits};
use crate::{
    sha256_hex, Bond, BondOrder, Element, MoleculeRole, PrepareError, PreparedMolecule, RecordKind,
};
use fd_core::Vec3;
use fd_scoring::SearchBox;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

pub const SCHEMA_VERSION: &str = "fdensemble-v1";
pub const MAX_ENSEMBLE_MEMBERS: usize = 32;
pub const MAX_ENSEMBLE_PAIRS: usize = MAX_ENSEMBLE_MEMBERS * MAX_ENSEMBLE_MEMBERS;
pub const MAX_ENSEMBLE_ATOM_RECORDS: usize = 250_000;
pub const MAX_RECEPTOR_ATOMS_PER_MEMBER: usize = 50_000;
pub const MAX_LIGAND_ATOMS_PER_MEMBER: usize = 1024;
pub const MAX_LIGAND_BRANCHES_PER_MEMBER: usize = 64;
pub const MAX_ENSEMBLE_MANIFEST_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_MEMBER_MANIFEST_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_MEMBER_PDBQT_BYTES: usize = 8 * 1024 * 1024;
/// Total retained original input bytes per ensemble, including the ensemble manifest.
pub const MAX_ENSEMBLE_SNAPSHOT_BYTES: usize = 64 * 1024 * 1024;
/// Total retained 1–2, 1–3 and 1–4 exclusions per ensemble. Along with the
/// record and branch caps this bounds parser and graph allocations separately
/// from the input-byte bound. These constants are count limits, not RSS estimates.
pub const MAX_ENSEMBLE_BONDED_EXCLUSIONS: usize = 2_000_000;
pub const FIXED_ATOM_TOLERANCE_ANGSTROM: f64 = 0.001;

const MAX_ID_LEN: usize = 64;
const ROUNDING_EPSILON: f64 = 1e-9;
// The text and owned String record counts are separate allocation bounds.
const MAX_MEMBER_REMARKS: usize = 16_384;
const MAX_MEMBER_REMARK_BYTES: usize = 1024 * 1024;
const MAX_ENSEMBLE_REMARKS: usize = 32_768;
const MAX_ENSEMBLE_REMARK_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct EnsembleMember {
    pub member_id: String,
    pub molecule: PreparedMolecule,
    pub canonical_to_index: BTreeMap<String, usize>,
    pub manifest_bytes: Vec<u8>,
    pub pdbqt_bytes: Vec<u8>,
    pub manifest_sha256: String,
    pub pdbqt_sha256: String,
    pub generator: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReceptorEnsemble {
    pub state_id: String,
    pub reference_member_id: String,
    pub frame: String,
    pub search_box: SearchBox,
    /// Sorted by member ID, independent of manifest record order.
    pub members: Vec<EnsembleMember>,
    pub manifest_sha256: String,
    pub manifest_bytes: Vec<u8>,
    pub mobile_atom_ids: BTreeSet<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LigandEnsemble {
    pub state_id: String,
    pub reference_member_id: String,
    pub frame: String,
    pub search_box: SearchBox,
    /// Sorted by member ID, independent of manifest record order.
    pub members: Vec<EnsembleMember>,
    pub manifest_sha256: String,
    pub manifest_bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PairId {
    pub receptor_member_id: String,
    pub ligand_member_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LogicalStartId {
    pub pair_id: PairId,
    /// Logical RNG seed derived by the request planner.
    pub seed: u64,
    pub start_index: usize,
}

#[derive(Debug)]
pub enum EnsembleError {
    Manifest {
        line: usize,
        message: String,
    },
    Member {
        member_id: String,
        message: String,
    },
    Snapshot {
        member_id: Option<String>,
        source: PrepareError,
    },
}

impl fmt::Display for EnsembleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Manifest { line: 0, message } => write!(f, "ensemble manifest: {message}"),
            Self::Manifest { line, message } => {
                write!(f, "ensemble manifest line {line}: {message}")
            }
            Self::Member { member_id, message } => {
                write!(f, "ensemble member {member_id:?}: {message}")
            }
            Self::Snapshot {
                member_id: Some(id),
                source,
            } => write!(f, "ensemble member {id:?}: {source}"),
            Self::Snapshot {
                member_id: None,
                source,
            } => write!(f, "ensemble manifest: {source}"),
        }
    }
}

impl std::error::Error for EnsembleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Snapshot { source, .. } => Some(source),
            _ => None,
        }
    }
}

fn manifest_error(line: usize, message: impl Into<String>) -> EnsembleError {
    EnsembleError::Manifest {
        line,
        message: message.into(),
    }
}

fn member_error(member_id: &str, message: impl Into<String>) -> EnsembleError {
    EnsembleError::Member {
        member_id: member_id.to_owned(),
        message: message.into(),
    }
}

#[derive(Default)]
struct AtomRows<'a> {
    by_id: BTreeMap<&'a str, u32>,
    serials: BTreeSet<u32>,
}

struct Manifest<'a> {
    state_id: &'a str,
    reference: &'a str,
    frame: &'a str,
    search_box: SearchBox,
    members: BTreeMap<&'a str, (&'a Path, &'a str)>,
    maps: BTreeMap<&'a str, AtomRows<'a>>,
    mobile: BTreeSet<&'a str>,
}

fn valid_id(id: &str) -> bool {
    id.len() <= MAX_ID_LEN
        && id
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn parse_vec3(line: usize, name: &str, value: &str) -> Result<Vec3, EnsembleError> {
    let invalid = || {
        manifest_error(
            line,
            format!("{name} requires three finite comma-separated numbers"),
        )
    };
    let mut values = value.split(',');
    let mut number = || {
        values
            .next()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .ok_or_else(invalid)
    };
    let vec = Vec3::new(number()?, number()?, number()?);
    if values.next().is_some() {
        return Err(invalid());
    }
    Ok(vec)
}

fn atom_limit(role: MoleculeRole) -> usize {
    match role {
        MoleculeRole::Receptor => MAX_RECEPTOR_ATOMS_PER_MEMBER,
        MoleculeRole::Ligand => MAX_LIGAND_ATOMS_PER_MEMBER,
    }
}

fn parse_manifest(text: &str, role: MoleculeRole) -> Result<Manifest<'_>, EnsembleError> {
    let mut headers = BTreeMap::new();
    let mut members = BTreeMap::new();
    let mut maps: BTreeMap<&str, AtomRows<'_>> = BTreeMap::new();
    let mut mobile = BTreeSet::new();
    let mut version_seen = false;
    let mut atom_rows = 0;
    for (i, raw) in text.lines().enumerate() {
        let line = i + 1;
        let error = |message| manifest_error(line, message);
        if !raw.bytes().all(|b| b == b' ' || b.is_ascii_graphic()) {
            return Err(error("expected printable ASCII or spaces"));
        }
        let text = raw.trim();
        if text.is_empty() || text.starts_with('#') {
            continue;
        }
        if !version_seen {
            if text != SCHEMA_VERSION {
                return Err(error("first significant line must be fdensemble-v1"));
            }
            version_seen = true;
            continue;
        }
        let mut fields = text.split_ascii_whitespace();
        let record = fields.next().expect("nonempty significant line");
        match record {
            "member" => {
                let (Some(id), Some(path), Some(generator), None) =
                    (fields.next(), fields.next(), fields.next(), fields.next())
                else {
                    return Err(error(
                        "expected member <id> <relative-fdmol-path> <generator-id>",
                    ));
                };
                if !valid_id(id) || !valid_id(generator) {
                    return Err(error("invalid member or generator ID"));
                }
                if members.contains_key(id) {
                    return Err(manifest_error(line, format!("duplicate member ID {id:?}")));
                }
                if members.len() == MAX_ENSEMBLE_MEMBERS {
                    return Err(manifest_error(
                        line,
                        format!("member count exceeds {MAX_ENSEMBLE_MEMBERS}"),
                    ));
                }
                members.insert(id, (Path::new(path), generator));
            }
            "atom" => {
                let (Some(member), Some(id), Some(serial), None) =
                    (fields.next(), fields.next(), fields.next(), fields.next())
                else {
                    return Err(error(
                        "expected atom <member-id> <canonical-id> <prepared-serial>",
                    ));
                };
                if !valid_id(member) || !valid_id(id) {
                    return Err(error("invalid mapped member or canonical atom ID"));
                }
                let serial = serial
                    .bytes()
                    .all(|b| b.is_ascii_digit())
                    .then(|| serial.parse::<u32>().ok())
                    .flatten()
                    .ok_or_else(|| error("invalid decimal prepared atom serial"))?;
                if atom_rows == MAX_ENSEMBLE_ATOM_RECORDS {
                    return Err(manifest_error(
                        line,
                        format!("total atom map rows exceed {MAX_ENSEMBLE_ATOM_RECORDS}"),
                    ));
                }
                if maps.len() == MAX_ENSEMBLE_MEMBERS && !maps.contains_key(member) {
                    return Err(error("too many distinct members in atom map"));
                }
                let rows = maps.entry(member).or_default();
                if rows.by_id.len() == atom_limit(role) {
                    return Err(manifest_error(
                        line,
                        format!(
                            "member {member:?} exceeds its atom limit of {}",
                            atom_limit(role)
                        ),
                    ));
                }
                if rows.by_id.insert(id, serial).is_some() || !rows.serials.insert(serial) {
                    return Err(manifest_error(line, format!("duplicate canonical ID or prepared serial in member {member:?} atom map")));
                }
                atom_rows += 1;
            }
            "mobile" => {
                let (Some(id), None) = (fields.next(), fields.next()) else {
                    return Err(error("expected mobile <canonical-id>"));
                };
                if role != MoleculeRole::Receptor || !valid_id(id) {
                    return Err(error(
                        "mobile requires a receptor and valid canonical atom ID",
                    ));
                }
                if mobile.len() == MAX_RECEPTOR_ATOMS_PER_MEMBER {
                    return Err(error("too many mobile atoms"));
                }
                if !mobile.insert(id) {
                    return Err(manifest_error(
                        line,
                        format!("duplicate mobile atom ID {id:?}"),
                    ));
                }
            }
            _ => {
                let Some((key, value)) = text.split_once('=') else {
                    return Err(error("expected a header or member, atom or mobile record"));
                };
                if !matches!(
                    key,
                    "role" | "state_id" | "reference" | "frame" | "center" | "size"
                ) {
                    return Err(manifest_error(
                        line,
                        format!("unknown header field {key:?}"),
                    ));
                }
                if headers.insert(key, (line, value)).is_some() {
                    return Err(manifest_error(
                        line,
                        format!("duplicate header field {key:?}"),
                    ));
                }
            }
        }
    }
    if !version_seen {
        return Err(manifest_error(0, "missing fdensemble-v1 header"));
    }
    let required = |key| {
        headers
            .get(key)
            .copied()
            .ok_or_else(|| manifest_error(0, format!("missing header field {key:?}")))
    };
    let required_id = |key| {
        let (line, value) = required(key)?;
        if valid_id(value) {
            Ok(value)
        } else {
            Err(manifest_error(line, format!("invalid {key} ID")))
        }
    };
    let (line, declared_role) = required("role")?;
    let expected = match role {
        MoleculeRole::Receptor => "receptor",
        MoleculeRole::Ligand => "ligand",
    };
    if declared_role != expected {
        return Err(manifest_error(line, format!("expected role={expected}")));
    }
    let state_id = required_id("state_id")?;
    let reference = required_id("reference")?;
    let frame = required_id("frame")?;
    let (line, center) = required("center")?;
    let center = parse_vec3(line, "center", center)?;
    let (line, size) = required("size")?;
    let size = parse_vec3(line, "size", size)?;
    let search_box = SearchBox::new(center, size)
        .map_err(|err| manifest_error(0, format!("invalid search box: {err}")))?;

    if !members.contains_key(reference) {
        return Err(manifest_error(
            0,
            format!("reference member {reference:?} was not declared"),
        ));
    }
    if let Some(id) = maps.keys().find(|id| !members.contains_key(*id)) {
        return Err(manifest_error(
            0,
            format!("atom map names undeclared member {id:?}"),
        ));
    }
    let reference_rows = maps
        .get(reference)
        .ok_or_else(|| member_error(reference, "missing atom map"))?;
    for id in members.keys() {
        let rows = maps
            .get(id)
            .ok_or_else(|| member_error(id, "missing atom map"))?;
        if !reference_rows.by_id.keys().eq(rows.by_id.keys()) {
            return Err(member_error(
                id,
                "canonical atom IDs differ from the reference map",
            ));
        }
    }
    if let Some(id) = mobile
        .iter()
        .find(|id| !reference_rows.by_id.contains_key(*id))
    {
        return Err(manifest_error(
            0,
            format!("unknown mobile canonical atom ID {id:?}"),
        ));
    }
    Ok(Manifest {
        state_id,
        reference,
        frame,
        search_box,
        members,
        maps,
        mobile,
    })
}

struct Loaded {
    state_id: String,
    reference_member_id: String,
    frame: String,
    search_box: SearchBox,
    members: Vec<EnsembleMember>,
    manifest_sha256: String,
    manifest_bytes: Vec<u8>,
    mobile_atom_ids: BTreeSet<String>,
}

pub fn load_receptor_ensemble(path: &Path) -> Result<ReceptorEnsemble, EnsembleError> {
    let loaded = load(path, MoleculeRole::Receptor)?;
    Ok(ReceptorEnsemble {
        state_id: loaded.state_id,
        reference_member_id: loaded.reference_member_id,
        frame: loaded.frame,
        search_box: loaded.search_box,
        members: loaded.members,
        manifest_sha256: loaded.manifest_sha256,
        manifest_bytes: loaded.manifest_bytes,
        mobile_atom_ids: loaded.mobile_atom_ids,
    })
}

pub fn load_ligand_ensemble(path: &Path) -> Result<LigandEnsemble, EnsembleError> {
    let loaded = load(path, MoleculeRole::Ligand)?;
    Ok(LigandEnsemble {
        state_id: loaded.state_id,
        reference_member_id: loaded.reference_member_id,
        frame: loaded.frame,
        search_box: loaded.search_box,
        members: loaded.members,
        manifest_sha256: loaded.manifest_sha256,
        manifest_bytes: loaded.manifest_bytes,
    })
}

fn load(path: &Path, role: MoleculeRole) -> Result<Loaded, EnsembleError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let root = parent
        .canonicalize()
        .map_err(|error| EnsembleError::Snapshot {
            member_id: None,
            source: PrepareError::Io {
                path: parent.display().to_string(),
                error,
            },
        })?;
    let filename = path
        .file_name()
        .ok_or_else(|| manifest_error(0, "ensemble path requires a filename"))?;
    let manifest_bytes =
        read_snapshot_file(&root, Path::new(filename), MAX_ENSEMBLE_MANIFEST_BYTES).map_err(
            |source| EnsembleError::Snapshot {
                member_id: None,
                source,
            },
        )?;
    let text = std::str::from_utf8(&manifest_bytes)
        .map_err(|_| manifest_error(0, "expected ASCII text"))?;
    let manifest = parse_manifest(text, role)?;
    let mut remaining_bytes = MAX_ENSEMBLE_SNAPSHOT_BYTES - manifest_bytes.len();
    let mut remaining_exclusions = MAX_ENSEMBLE_BONDED_EXCLUSIONS;
    let mut remaining_remarks = MAX_ENSEMBLE_REMARKS;
    let mut remaining_remark_bytes = MAX_ENSEMBLE_REMARK_BYTES;
    let mut members = Vec::with_capacity(manifest.members.len());
    // Load the reference first so incompatible members can be rejected as they
    // arrive. Sort the successful result independently of acquisition order.
    let member_ids = std::iter::once(manifest.reference).chain(
        manifest
            .members
            .keys()
            .copied()
            .filter(|id| *id != manifest.reference),
    );
    for id in member_ids {
        let (relative, generator) = manifest.members[id];
        let rows = &manifest.maps[id].by_id;
        let limits = SnapshotLimits {
            atoms: rows.len(),
            branches: match role {
                MoleculeRole::Receptor => 0,
                MoleculeRole::Ligand => MAX_LIGAND_BRANCHES_PER_MEMBER,
            },
            manifest_bytes: MAX_MEMBER_MANIFEST_BYTES,
            pdbqt_bytes: MAX_MEMBER_PDBQT_BYTES,
            total_bytes: remaining_bytes,
            exclusions: remaining_exclusions,
            remark_count: remaining_remarks.min(MAX_MEMBER_REMARKS),
            remark_bytes: remaining_remark_bytes.min(MAX_MEMBER_REMARK_BYTES),
        };
        let snapshot = load_prepared_snapshot(&root, relative, &limits).map_err(|source| {
            EnsembleError::Snapshot {
                member_id: Some(id.to_owned()),
                source,
            }
        })?;
        remaining_bytes -= snapshot.manifest_bytes.len() + snapshot.pdbqt_bytes.len();
        remaining_exclusions -= snapshot.molecule.bonded_exclusions.len();
        remaining_remarks -= snapshot.molecule.remarks.len();
        remaining_remark_bytes -= snapshot
            .molecule
            .remarks
            .iter()
            .map(String::len)
            .sum::<usize>();
        if snapshot.molecule.provenance.role != role {
            return Err(member_error(
                id,
                "fdmol role differs from the ensemble role",
            ));
        }
        let mut canonical_to_index = BTreeMap::new();
        for (&canonical, serial) in rows {
            let index = snapshot
                .molecule
                .serial_to_index
                .get(serial)
                .ok_or_else(|| {
                    member_error(
                        id,
                        format!(
                            "canonical atom {canonical:?} names unknown prepared serial {serial}"
                        ),
                    )
                })?;
            canonical_to_index.insert(canonical.to_owned(), *index);
        }
        if canonical_to_index.len() != snapshot.molecule.atoms.len() {
            return Err(member_error(id, "atom map must cover every prepared atom"));
        }
        let member = EnsembleMember {
            canonical_to_index,
            manifest_sha256: sha256_hex(&snapshot.manifest_bytes),
            pdbqt_sha256: snapshot.molecule.provenance.input_sha256.clone(),
            manifest_bytes: snapshot.manifest_bytes,
            pdbqt_bytes: snapshot.pdbqt_bytes,
            molecule: snapshot.molecule,
            member_id: id.to_owned(),
            generator: generator.to_owned(),
        };
        validate_member(&member)?;
        if let Some(reference) = members.first() {
            compare_members(reference, &member, &manifest.mobile)?;
        } else {
            if role == MoleculeRole::Receptor {
                validate_mobile_atoms(&member, &manifest.mobile)?;
            }
            let reference = CanonicalMember::new(&member);
            compare_stereo(&reference, &reference, &reference.bonds())?;
        }
        members.push(member);
    }
    members.sort_by(|a, b| a.member_id.cmp(&b.member_id));

    Ok(Loaded {
        state_id: manifest.state_id.to_owned(),
        reference_member_id: manifest.reference.to_owned(),
        frame: manifest.frame.to_owned(),
        search_box: manifest.search_box,
        members,
        manifest_sha256: sha256_hex(&manifest_bytes),
        mobile_atom_ids: manifest.mobile.into_iter().map(str::to_owned).collect(),
        manifest_bytes,
    })
}

fn validate_member(member: &EnsembleMember) -> Result<(), EnsembleError> {
    let mol = &member.molecule;
    if mol.provenance.role == MoleculeRole::Ligand {
        // Validate zero-offset geometry, root anchor and every active axis.
        mol.to_kinematics()
            .map_err(|source| EnsembleError::Snapshot {
                member_id: Some(member.member_id.clone()),
                source,
            })?;
    } else if let Some((id, _)) = member
        .canonical_to_index
        .iter()
        .find(|(_, index)| mol.atoms[**index].raw.raw_record.as_bytes()[16] != b' ')
    {
        return Err(member_error(
            &member.member_id,
            format!("receptor atom {id:?} has an unresolved alternate location"),
        ));
    }
    validate_meeko_remarks(member)
}

#[derive(Default)]
struct MeekoAtomMap {
    by_source: BTreeMap<u32, usize>,
    by_prepared: BTreeMap<usize, u32>,
}

impl MeekoAtomMap {
    fn insert(&mut self, source: u32, prepared: usize) -> bool {
        self.by_source.insert(source, prepared).is_none()
            && self.by_prepared.insert(prepared, source).is_none()
    }
}

fn validate_meeko_remarks(member: &EnsembleMember) -> Result<(), EnsembleError> {
    let mol = &member.molecule;
    let mut smiles = MeekoAtomMap::default();
    let mut input = MeekoAtomMap::default();
    let mut hydrogens = BTreeMap::new();
    for line in &mol.remarks {
        let mut fields = line.split_ascii_whitespace().skip(1);
        let kind = match (fields.next(), fields.next()) {
            (Some("SMILES"), Some("IDX")) => "SMILES IDX",
            (Some("INDEX"), Some("MAP")) => "INDEX MAP",
            (Some("H"), Some("PARENT")) => "H PARENT",
            _ => continue,
        };
        let error = |detail| member_error(&member.member_id, format!("Meeko {kind}: {detail}"));
        let decimal = |value: &str| {
            value
                .bytes()
                .all(|b| b.is_ascii_digit())
                .then(|| value.parse::<u32>().ok().filter(|&i| i != 0))
                .flatten()
        };
        while let Some(source) = fields.next() {
            let (Some(source), Some(serial)) = (decimal(source), fields.next().and_then(decimal))
            else {
                return Err(error("expected pairs of positive decimal indices"));
            };
            let &index = mol.serial_to_index.get(&serial).ok_or_else(|| {
                member_error(
                    &member.member_id,
                    format!("Meeko {kind}: unknown prepared atom serial {serial}"),
                )
            })?;
            let unique = match kind {
                "SMILES IDX" => smiles.insert(source, index),
                "INDEX MAP" => input.insert(source, index),
                _ => {
                    if mol.atoms[index].element != Element::H {
                        return Err(error("prepared serial must identify a hydrogen"));
                    }
                    hydrogens.insert(index, source).is_none()
                }
            };
            if !unique {
                return Err(error("duplicate source index or prepared serial"));
            }
        }
    }
    if hydrogens.is_empty() {
        return Ok(());
    }
    let parent_error =
        |detail| member_error(&member.member_id, format!("Meeko H PARENT: {detail}"));
    for bond in &mol.bonds {
        for (hydrogen, parent) in [(bond.atom_a, bond.atom_b), (bond.atom_b, bond.atom_a)] {
            let Some(&source) = hydrogens.get(&hydrogen) else {
                continue;
            };
            // The prepared graph has already validated the unique heavy parent.
            if smiles.by_prepared.contains_key(&hydrogen) {
                return Err(parent_error("hydrogen also appears in SMILES IDX"));
            }
            // When SMILES IDX is absent or partial, H PARENT still has to
            // assign a consistent SMILES index to each bonded heavy parent.
            match smiles.by_source.get(&source) {
                Some(&mapped) if mapped == parent => {}
                None if !smiles.by_prepared.contains_key(&parent) => {
                    smiles.insert(source, parent);
                }
                _ => {
                    return Err(parent_error(
                        "SMILES index conflicts with the bonded parent",
                    ))
                }
            }
        }
    }
    Ok(())
}

fn residue_label(record: &str) -> &str {
    &record[17..27]
}

fn side_chain_heavy_atom(residue: &str, atom: &str) -> bool {
    let names = match residue {
        "ALA" => "CB",
        "ARG" => "CB CG CD NE CZ NH1 NH2",
        "ASN" => "CB CG OD1 ND2",
        "ASP" => "CB CG OD1 OD2",
        "CYS" => "CB SG",
        "GLN" => "CB CG CD OE1 NE2",
        "GLU" => "CB CG CD OE1 OE2",
        "HIS" => "CB CG ND1 CD2 CE1 NE2",
        "ILE" => "CB CG1 CG2 CD1",
        "LEU" => "CB CG CD1 CD2",
        "LYS" => "CB CG CD CE NZ",
        "MET" => "CB CG SD CE",
        "PHE" => "CB CG CD1 CD2 CE1 CE2 CZ",
        "PRO" => "CB CG CD",
        "SER" => "CB OG",
        "THR" => "CB OG1 CG2",
        "TRP" => "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
        "TYR" => "CB CG CD1 CD2 CE1 CE2 CZ OH",
        "VAL" => "CB CG1 CG2",
        _ => "",
    };
    names.split_ascii_whitespace().any(|name| name == atom)
}

fn validate_mobile_atoms(
    member: &EnsembleMember,
    mobile: &BTreeSet<&str>,
) -> Result<(), EnsembleError> {
    if mobile.is_empty() {
        return Ok(());
    }
    let mol = &member.molecule;
    let mut neighbors = vec![Vec::new(); mol.atoms.len()];
    for bond in &mol.bonds {
        neighbors[bond.atom_a].push(bond.atom_b);
        neighbors[bond.atom_b].push(bond.atom_a);
    }
    let eligible = |i: usize| {
        let atom = &mol.atoms[i];
        let record = &atom.raw.raw_record;
        let name = atom.raw.atom_name.trim();
        atom.raw.record_kind == RecordKind::Atom
            && matches!(
                atom.element,
                Element::C | Element::N | Element::O | Element::S
            )
            && name.starts_with(atom.element.symbol())
            && side_chain_heavy_atom(record[17..20].trim(), name)
    };
    let side_chain: Vec<_> = (0..mol.atoms.len()).map(eligible).collect();
    let residue = |i: usize| residue_label(&mol.atoms[i].raw.raw_record);
    let mut pending: Vec<_> = mol
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, atom)| {
            (atom.raw.record_kind == RecordKind::Atom
                && atom.element == Element::C
                && atom.raw.atom_name.trim() == "CA")
                .then_some(i)
        })
        .collect();
    let mut anchored = vec![false; mol.atoms.len()];
    while let Some(i) = pending.pop() {
        for &j in &neighbors[i] {
            if side_chain[j] && !anchored[j] && residue(i) == residue(j) {
                anchored[j] = true;
                pending.push(j);
            }
        }
    }
    for &id in mobile {
        let index = member.canonical_to_index[id];
        let atom = &mol.atoms[index];
        let same_residue = |i: usize| neighbors[i].iter().all(|&j| residue(i) == residue(j));
        let valid = if atom.element == Element::H {
            atom.raw.record_kind == RecordKind::Atom
                && matches!(neighbors[index][..], [parent]
                if anchored[parent] && same_residue(parent))
        } else {
            anchored[index] && same_residue(index)
        };
        if !valid {
            return Err(member_error(&member.member_id, format!(
                "mobile atom {id:?} must be a standard amino-acid side-chain atom anchored to its CA without cross-residue bonds"
            )));
        }
    }
    Ok(())
}

#[derive(PartialEq, Eq)]
struct CanonicalBranch {
    axis: (usize, usize),
    parent: Option<(usize, usize)>,
    moving: Vec<usize>,
}

struct CanonicalMember<'a> {
    order: Vec<usize>,
    inverse: Vec<usize>,
    member: &'a EnsembleMember,
}

impl<'a> CanonicalMember<'a> {
    fn new(member: &'a EnsembleMember) -> Self {
        let order: Vec<_> = member.canonical_to_index.values().copied().collect();
        let mut inverse = vec![0; order.len()];
        for (canonical, &index) in order.iter().enumerate() {
            inverse[index] = canonical;
        }
        Self {
            order,
            inverse,
            member,
        }
    }

    fn coordinates(&self) -> Vec<Vec3> {
        self.order
            .iter()
            .map(|&index| self.member.molecule.atoms[index].raw.position_angstrom)
            .collect()
    }

    fn bonds(&self) -> Vec<Bond> {
        let mut bonds = Vec::with_capacity(self.member.molecule.bonds.len());
        for bond in &self.member.molecule.bonds {
            let a = self.inverse[bond.atom_a];
            let b = self.inverse[bond.atom_b];
            bonds.push(Bond {
                atom_a: a.min(b),
                atom_b: a.max(b),
                ..*bond
            });
        }
        bonds.sort_unstable_by_key(|bond| (bond.atom_a, bond.atom_b));
        bonds
    }

    fn roots(&self) -> Vec<usize> {
        let mut root: Vec<_> = self
            .member
            .molecule
            .root_atom_indices
            .iter()
            .map(|&i| self.inverse[i])
            .collect();
        root.sort_unstable();
        root
    }

    fn branches(&self) -> Vec<CanonicalBranch> {
        let branches = &self.member.molecule.branches;
        let axis = |index: usize| {
            (
                self.inverse[branches[index].parent_atom_index],
                self.inverse[branches[index].child_atom_index],
            )
        };
        let mut canonical: Vec<_> = branches
            .iter()
            .enumerate()
            .map(|(index, branch)| {
                let mut moving: Vec<_> = branch
                    .subtree_atom_indices
                    .iter()
                    .map(|&i| self.inverse[i])
                    .collect();
                moving.sort_unstable();
                CanonicalBranch {
                    axis: axis(index),
                    parent: branch.parent_branch.map(axis),
                    moving,
                }
            })
            .collect();
        canonical.sort_unstable_by_key(|branch| branch.axis);
        canonical
    }
}

fn compare_members(
    reference: &EnsembleMember,
    member: &EnsembleMember,
    mobile: &BTreeSet<&str>,
) -> Result<(), EnsembleError> {
    let reference = CanonicalMember::new(reference);
    let candidate = CanonicalMember::new(member);
    let error = |message| member_error(&member.member_id, message);
    let a = &reference.member.molecule;
    let b = &member.molecule;
    let pa = &a.provenance;
    let pb = &b.provenance;
    if pa.hydrogen_policy != pb.hydrogen_policy
        || pa.bond_source != pb.bond_source
        || pa.typing_policy != pb.typing_policy
        || pa.preparation_tool != pb.preparation_tool
        || pa.preparation_version != pb.preparation_version
        || pa.preparation_options != pb.preparation_options
    {
        return Err(error(
            "hydrogen, graph, typing or preparation policy differs from the reference",
        ));
    }
    let receptor = pa.role == MoleculeRole::Receptor;
    for (id, (&i, &j)) in member
        .canonical_to_index
        .keys()
        .zip(reference.order.iter().zip(&candidate.order))
    {
        let left = &a.atoms[i];
        let right = &b.atoms[j];
        let property = if left.element != right.element {
            "element"
        } else if left.isotope != right.isotope {
            "isotope"
        } else if left.formal_charge != right.formal_charge {
            "formal charge"
        } else if left.raw.partial_charge != right.raw.partial_charge {
            "partial charge"
        } else if left.raw.ad_type != right.raw.ad_type || left.xs_type != right.xs_type {
            "raw AD or contextual XS type"
        } else if left
            .retained_parent_serial
            .map(|s| reference.inverse[a.serial_to_index[&s]])
            != right
                .retained_parent_serial
                .map(|s| candidate.inverse[b.serial_to_index[&s]])
        {
            "retained hydrogen parent"
        } else if receptor
            && (left.raw.record_kind != right.raw.record_kind
                || left.raw.raw_record[12..27] != right.raw.raw_record[12..27])
        {
            "receptor atom or residue identity"
        } else {
            if receptor
                && !mobile.contains(id.as_str())
                && (left.raw.position_angstrom - right.raw.position_angstrom).norm()
                    > FIXED_ATOM_TOLERANCE_ANGSTROM + ROUNDING_EPSILON
            {
                return Err(member_error(&member.member_id, format!(
                    "fixed receptor atom {id:?} moved by more than {FIXED_ATOM_TOLERANCE_ANGSTROM} Å"
                )));
            }
            continue;
        };
        return Err(member_error(
            &member.member_id,
            format!("canonical atom {id:?} has a different {property} from the reference"),
        ));
    }
    let bonds = reference.bonds();
    if bonds != candidate.bonds() {
        return Err(error("canonical covalent graph or bond order/aromatic/rotatable flags differ from the reference"));
    }
    if a.reported_torsdof != b.reported_torsdof
        || a.active_torsion_count != b.active_torsion_count
        || a.vina_effective_torsions != b.vina_effective_torsions
        || reference.roots() != candidate.roots()
        || reference.branches() != candidate.branches()
    {
        return Err(error(
            "canonical ROOT, active BRANCH topology or TORSDOF differs from the reference",
        ));
    }
    compare_stereo(&reference, &candidate, &bonds)
}

fn compare_stereo(
    reference: &CanonicalMember<'_>,
    candidate: &CanonicalMember<'_>,
    bonds: &[Bond],
) -> Result<(), EnsembleError> {
    let left = reference.coordinates();
    let right = candidate.coordinates();
    let mut neighbors = vec![Vec::new(); left.len()];
    for bond in bonds {
        neighbors[bond.atom_a].push((bond.atom_b, bond));
        neighbors[bond.atom_b].push((bond.atom_a, bond));
    }
    let atom = |i: usize| &reference.member.molecule.atoms[reference.order[i]];
    let element = |i: usize| atom(i).element;
    let equivalent = |i, j| {
        let (a, b) = (atom(i), atom(j));
        a.element == b.element && a.isotope == b.isotope && a.formal_charge == b.formal_charge
    };
    let local_equal: Vec<_> = neighbors
        .iter()
        .enumerate()
        .map(|(i, adjacent)| {
            adjacent.iter().all(|&(j, _)| {
                ((left[j] - left[i]) - (right[j] - right[i])).norm() <= ROUNDING_EPSILON
            })
        })
        .collect();
    let atom_ids: Vec<_> = candidate.member.canonical_to_index.keys().collect();
    let mismatch = |location| {
        member_error(
            &candidate.member.member_id,
            format!("stereo geometry differs from the reference or is indeterminate at {location}"),
        )
    };

    for (i, adjacent) in neighbors.iter().enumerate() {
        if adjacent.len() < 3 {
            continue;
        }
        let all_single = adjacent.iter().all(|&(_, bond)| single(bond));
        let carbon = element(i) == Element::C && all_single;
        let amidic = element(i) == Element::N
            && adjacent.len() == 3
            && adjacent.iter().any(|&(j, _)| {
                element(j) == Element::C
                    && neighbors[j].iter().any(|&(k, bond)| {
                        double(bond) && matches!(element(k), Element::O | Element::S | Element::N)
                    })
            })
            // Conjugated trigonal N can be planar. Keep the conservative
            // check for appreciably pyramidal (e.g. bridged) nitrogens.
            && planar_center(&left, i, adjacent)
            && planar_center(&right, i, adjacent);
        let fixed_center = matches!(
            element(i),
            Element::O | Element::P | Element::S | Element::Si
        ) || (element(i) == Element::N && all_single && !amidic);
        if !(carbon || fixed_center)
            || has_equivalent_substituents(i, adjacent, &neighbors, equivalent)
        {
            continue;
        }
        let sense = |coords: &[Vec3]| center_sense(coords, i, adjacent, if carbon { 4 } else { 6 });
        let before = sense(&left);
        if before.is_none() || before != sense(&right) || (fixed_center && !local_equal[i]) {
            return Err(mismatch(format!("canonical atom {:?}", atom_ids[i])));
        }
    }

    let unsaturated = |i: usize| {
        neighbors[i].iter().any(|&(_, b)| b.aromatic || double(b))
            && !neighbors[i]
                .iter()
                .any(|&(_, b)| b.order == BondOrder::Triple)
    };
    let stereo_flanks = |center: usize, inward| {
        let flanks: Vec<_> = neighbors[center]
            .iter()
            .copied()
            .filter(|&(atom, _)| atom != inward)
            .collect();
        if flanks.is_empty() || has_equivalent_substituents(center, &flanks, &neighbors, equivalent)
        {
            None
        } else {
            Some(flanks)
        }
    };
    for bond in bonds {
        let (a, b) = (bond.atom_a, bond.atom_b);
        if !(single(bond) && unsaturated(a) && unsaturated(b)) {
            continue;
        }
        if let (Some(fa), Some(fb)) = (stereo_flanks(a, b), stereo_flanks(b, a)) {
            // The graph cannot establish restricted rotation or absolute axial
            // state. Keep the local vectors of each distinguishable flank.
            if !local_equal[a]
                || !local_equal[b]
                || axis_flanks(&left, &[a, b], &fa, &fb).is_none()
                || axis_flanks(&right, &[a, b], &fa, &fb).is_none()
            {
                return Err(mismatch(format!(
                    "potential stereo axis {:?}-{:?}",
                    atom_ids[a], atom_ids[b]
                )));
            }
        }
    }
    let double_neighbors: Vec<Vec<_>> = neighbors
        .iter()
        .map(|adjacent| {
            adjacent
                .iter()
                .filter_map(|&(i, b)| double(b).then_some(i))
                .collect()
        })
        .collect();
    if let Some(i) = double_neighbors
        .iter()
        .position(|adjacent| adjacent.len() > 2)
    {
        return Err(mismatch(format!(
            "branched double bonds at {:?}",
            atom_ids[i]
        )));
    }
    for (a, adjacent) in double_neighbors.iter().enumerate() {
        let &[next] = adjacent.as_slice() else {
            continue;
        };
        let mut chain = vec![a, next];
        let (mut previous, mut end) = (a, next);
        // A degree-one start in a max-degree-two component cannot reach a cycle.
        while let [p, q] = double_neighbors[end][..] {
            (previous, end) = (end, if previous == p { q } else { p });
            chain.push(end);
        }
        let b = end;
        if a > b {
            continue;
        }
        let (Some(fa), Some(fb)) = (stereo_flanks(a, next), stereo_flanks(b, previous)) else {
            continue;
        };
        let relation = |coords: &[Vec3]| {
            let (u, v) = axis_flanks(coords, &chain, &fa, &fb)?;
            let cos = u.dot(v);
            if chain.len() % 2 == 0 {
                (cos.abs() > 0.5).then_some(cos > 0.0)
            } else {
                (cos.abs() < 0.5).then_some(true)
            }
        };
        let before = relation(&left);
        let cumulated = chain.len() > 2;
        if before.is_none()
            || before != relation(&right)
            || (cumulated
                && (chain.iter().any(|&i| !local_equal[i])
                    || chain[1..chain.len() - 1]
                        .iter()
                        .any(|&i| neighbors[i].len() != 2)))
        {
            return Err(mismatch(format!(
                "double bond {:?}-{:?}",
                atom_ids[a], atom_ids[b]
            )));
        }
    }
    Ok(())
}

fn single(bond: &Bond) -> bool {
    bond.order == BondOrder::Single && !bond.aromatic
}

fn double(bond: &Bond) -> bool {
    bond.order == BondOrder::Double && !bond.aromatic
}

type Neighbors<'a> = [(usize, &'a Bond)];

fn has_equivalent_substituents(
    center: usize,
    substituents: &Neighbors<'_>,
    neighbors: &[Vec<(usize, &Bond)>],
    equivalent: impl Fn(usize, usize) -> bool,
) -> bool {
    let same_bond = |a: &Bond, b: &Bond| a.order == b.order && a.aromatic == b.aromatic;
    // Match detached atoms or simple groups with identical terminal children.
    // Distinct children can carry their own stereo even in the same graph.
    let terminal_child = |i: usize| {
        if neighbors[i].len() > 4 {
            return None;
        }
        let mut children = neighbors[i].iter().copied().filter(|&(j, _)| j != center);
        let (first, bond) = children.next()?;
        (neighbors[first].len() == 1
            && children.all(|(j, other_bond)| {
                neighbors[j].len() == 1 && same_bond(bond, other_bond) && equivalent(first, j)
            }))
        .then_some((first, bond))
    };
    for (position, &(a, a_bond)) in substituents.iter().enumerate() {
        let a_child = terminal_child(a);
        if neighbors[a].len() != 1 && a_child.is_none() {
            continue;
        }
        for &(b, b_bond) in &substituents[position + 1..] {
            if !same_bond(a_bond, b_bond)
                || !equivalent(a, b)
                || neighbors[a].len() != neighbors[b].len()
            {
                continue;
            }
            if neighbors[a].len() == 1 {
                return true;
            }
            if let (Some((i, ib)), Some((j, jb))) = (a_child, terminal_child(b)) {
                if same_bond(ib, jb) && equivalent(i, j) {
                    return true;
                }
            }
        }
    }
    false
}

fn unit(v: Vec3) -> Option<Vec3> {
    v.try_normalize(1e-6).ok()
}

fn planar_center(coords: &[Vec3], i: usize, adjacent: &Neighbors<'_>) -> bool {
    let &[(a, _), (b, _), (c, _)] = adjacent else {
        return false;
    };
    let ray = |j: usize| unit(coords[j] - coords[i]);
    let (Some(a), Some(b), Some(c)) = (ray(a), ray(b), ray(c)) else {
        return false;
    };
    a.cross(b).dot(c).abs() <= 0.25
}

fn center_sense(
    coords: &[Vec3],
    i: usize,
    adjacent: &Neighbors<'_>,
    max_neighbors: usize,
) -> Option<bool> {
    let mut vectors = [Vec3::ZERO; 6];
    if adjacent.len() > max_neighbors {
        return None;
    }
    for (out, &(j, _)) in vectors.iter_mut().zip(adjacent) {
        *out = unit(coords[j] - coords[i])?;
    }
    let vectors = &vectors[..adjacent.len()];
    if vectors.len() <= 4 {
        return tetrahedral_sense(vectors);
    }
    // Potential hypervalent centers remain fixed. Require distinct directions
    // spanning 3D without imposing a tetrahedral geometry.
    let mut sense = None;
    for (i, &a) in vectors.iter().enumerate() {
        for (j, &b) in vectors.iter().enumerate().skip(i + 1) {
            if a.dot(b) >= 1.0 - 1e-6 {
                return None;
            }
            if sense.is_none() {
                let normal = a.cross(b);
                sense = vectors[j + 1..]
                    .iter()
                    .map(|&c| normal.dot(c))
                    .find(|vol| vol.abs() > 1e-3)
                    .map(|vol| vol > 0.0);
            }
        }
    }
    sense
}

fn tetrahedral_sense(v: &[Vec3]) -> Option<bool> {
    let volume = |a: usize, b: usize, c: usize| v[a].cross(v[b]).dot(v[c]);
    let first = volume(0, 1, 2);
    if first.abs() <= 1e-3 {
        return None;
    }
    let sign = first.signum();
    if v.len() == 4 {
        // The four vectors must surround the center, with determinate
        // and alternating oriented volumes for each face.
        let faces = [-volume(0, 1, 3), volume(0, 2, 3), -volume(1, 2, 3)];
        if faces.iter().any(|face| face * sign <= 1e-3) {
            return None;
        }
    }
    Some(sign > 0.0)
}

fn axis_flanks(
    coords: &[Vec3],
    chain: &[usize],
    fa: &Neighbors<'_>,
    fb: &Neighbors<'_>,
) -> Option<(Vec3, Vec3)> {
    let a = *chain.first()?;
    let b = *chain.last()?;
    let axis = unit(coords[b] - coords[a])?;
    if chain.len() > 2 {
        for pair in chain.windows(2) {
            if unit(coords[pair[1]] - coords[pair[0]])?.dot(axis) <= 0.9 {
                return None;
            }
        }
    }
    let project = |center: usize, neighbor: usize| {
        let v = unit(coords[neighbor] - coords[center])?;
        unit(v - axis * v.dot(axis))
    };
    let flank = |center, neighbors: &Neighbors<'_>| {
        let first = project(center, neighbors[0].0)?;
        match neighbors {
            [_] => Some(first),
            [_, (other, _)] if first.dot(project(center, *other)?) < -0.5 => Some(first),
            _ => None,
        }
    };
    Some((flank(a, fa)?, flank(b, fb)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const LIGAND: &str = include_str!("../../../fixtures/one_torsion_ligand.pdbqt");
    const RECEPTOR: &str = include_str!("../../../fixtures/mini_receptor.pdbqt");
    const LIGAND_GRAPH: &str = include_str!("../../../fixtures/one_torsion_ligand.fdmol");
    const RECEPTOR_GRAPH: &str = include_str!("../../../fixtures/mini_receptor.fdmol");
    const FIXTURE_SERIALS: [u32; 5] = [2, 5, 8, 11, 12];

    struct Workspace(PathBuf);

    impl Workspace {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().canonicalize().unwrap().join(format!(
                "fd-ensemble-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn file(&self, relative: &str, contents: &str) -> PathBuf {
            let path = self.0.join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, contents).unwrap();
            path
        }

        fn member(&self, id: &str, graph: &str, pdbqt: &str) {
            self.file(&format!("members/{id}/coordinates.pdbqt"), pdbqt);
            let mut fdmol = String::new();
            for line in graph.lines() {
                if !line.starts_with("pdbqt ") && !line.starts_with("input_sha256 ") {
                    fdmol.push_str(line);
                    fdmol.push('\n');
                }
            }
            fdmol.push_str(&format!(
                "pdbqt coordinates.pdbqt\ninput_sha256 {}\n",
                sha256_hex(pdbqt.as_bytes())
            ));
            self.file(&format!("members/{id}/molecule.fdmol"), &fdmol);
        }
    }

    impl Drop for Workspace {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn request(role: &str, reference: &[(u32, u32)], alternate: &[(u32, u32)]) -> String {
        let mut manifest = format!(
            "# external members\nfdensemble-v1\nrole={role}\nstate_id=declared.1\nreference=ref\nframe=fixture\ncenter=1,2,3\nsize=8,8,8\n"
        );
        for (id, generator, rows) in [
            ("ref", "source", reference),
            ("alt", "generator-2", alternate),
        ] {
            manifest.push_str(&format!(
                "member {id} members/{id}/molecule.fdmol {generator}\n"
            ));
            for &(canonical, serial) in rows {
                manifest.push_str(&format!("atom {id} a{canonical} {serial}\n"));
            }
        }
        manifest
    }

    fn identity(serials: &[u32]) -> Vec<(u32, u32)> {
        serials.iter().map(|&s| (s, s)).collect()
    }

    fn ligand_request(workspace: &Workspace) -> PathBuf {
        let rows = identity(&FIXTURE_SERIALS);
        workspace.member("ref", LIGAND_GRAPH, LIGAND);
        workspace.file("ligand.fdensemble", &request("ligand", &rows, &rows))
    }

    fn replace_line(text: &str, serial: u32, change: impl FnOnce(&str) -> String) -> String {
        let mut change = Some(change);
        text.lines()
            .map(|line| {
                if (line.starts_with("ATOM") || line.starts_with("HETATM"))
                    && line[6..11].trim().parse::<u32>() == Ok(serial)
                {
                    change.take().unwrap()(line)
                } else {
                    line.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    }

    fn xyz(text: &str, serial: u32, x: f64, y: f64, z: f64) -> String {
        replace_line(text, serial, |line| {
            format!("{}{x:>8.3}{y:>8.3}{z:>8.3}{}", &line[..30], &line[54..])
        })
    }

    fn reject<T>(result: Result<T, EnsembleError>, expected: &str) {
        let err = result
            .err()
            .expect("expected ensemble rejection")
            .to_string();
        assert!(
            err.contains(expected),
            "{err:?} did not contain {expected:?}"
        );
    }

    #[test]
    fn reorders_members_and_maps_renumbered_pdbqt_without_reordering_atoms() {
        let workspace = Workspace::new();
        let rows = identity(&FIXTURE_SERIALS);
        let alternate: Vec<_> = rows.iter().map(|&(s, _)| (s, s + 100)).collect();
        workspace.member("ref", LIGAND_GRAPH, LIGAND);
        let renumbered = FIXTURE_SERIALS
            .iter()
            .fold(LIGAND.to_owned(), |text, &serial| {
                replace_line(&text, serial, |line| {
                    format!("{}{:>5}{}", &line[..6], serial + 100, &line[11..])
                })
            })
            .replace("BRANCH   5   8", "BRANCH 105 108")
            .replace(
                "SMILES IDX 1 2 2 5 3 8 4 11",
                "SMILES IDX 1 102 2 105 3 108 4 111",
            )
            .replace("H PARENT 4 12", "H PARENT 4 112");
        let mut lines: Vec<_> = renumbered.lines().collect();
        let root = lines.iter().position(|&l| l == "ROOT").unwrap();
        let branch = lines.iter().position(|&l| l == "BRANCH 105 108").unwrap();
        lines.swap(root + 1, root + 2);
        lines.swap(branch + 1, branch + 2);
        let pdbqt = lines.join("\n") + "\n";
        let alt_graph = LIGAND_GRAPH.lines().filter(|l| !l.starts_with("atom ") && !l.starts_with("bond ")).collect::<Vec<_>>().join("\n")
            + "\natom 112 retained_parent=111\nbond 102 105 single aromatic=false rotatable=false\nbond 108 105 single aromatic=false rotatable=true\nbond 108 111 single aromatic=false rotatable=false\nbond 111 112 single aromatic=false rotatable=false\n";
        workspace.member("alt", &alt_graph, &pdbqt);
        let text = request("ligand", &rows, &alternate);
        let path = workspace.file("ligand.fdensemble", &text);

        let loaded = load_ligand_ensemble(&path).unwrap();
        let [alt, reference] = loaded.members.as_slice() else {
            panic!("expected two members")
        };
        assert_eq!(
            (alt.member_id.as_str(), reference.member_id.as_str()),
            ("alt", "ref")
        );
        assert_eq!(loaded.reference_member_id, "ref");
        assert_eq!(loaded.frame, "fixture");
        assert_eq!(loaded.search_box.center, Vec3::new(1., 2., 3.));
        assert_eq!(alt.generator, "generator-2");
        assert_eq!(alt.canonical_to_index["a2"], 1);
        assert_eq!(alt.canonical_to_index["a8"], 3);
        assert_eq!(alt.molecule.atoms[0].raw.serial, 105);
        assert_eq!(alt.molecule.remarks[2], "REMARK H PARENT 4 112");
        assert_eq!(reference.molecule.atoms[0].raw.serial, 2);

        workspace.file("members/alt/coordinates.pdbqt", "replaced after load");
        assert_eq!(alt.pdbqt_bytes, pdbqt.as_bytes());
        assert_eq!(alt.pdbqt_sha256, sha256_hex(pdbqt.as_bytes()));
        assert_eq!(alt.manifest_sha256, sha256_hex(&alt.manifest_bytes));
        assert_eq!(loaded.manifest_bytes, text.as_bytes());
        assert_eq!(loaded.manifest_sha256, sha256_hex(text.as_bytes()));
        reject(load_ligand_ensemble(&path), "input_sha256 mismatch");
    }

    #[test]
    fn validates_meeko_serials_and_hydrogen_parents() {
        let ws = Workspace::new();
        let path = ligand_request(&ws);
        for (original, invalid) in [
            ("1 2 2 5", "1 102 2 5"),
            ("1 2 2 5", "1 2 1 5"),
            ("1 2 2 5", "1 2 2 2"),
            ("4 12", "3 12"),
            ("4 12", "4 8"),
            ("4 12", "4"),
            ("4 12", "4 12 4 12"),
            ("4 12", "4 12\nREMARK INDEX MAP 4 102"),
        ] {
            ws.member("alt", LIGAND_GRAPH, &LIGAND.replace(original, invalid));
            reject(load_ligand_ensemble(&path), "Meeko");
        }
        let correct = LIGAND
            .replace("2 5 3 8", "2 5\nREMARK SMILES IDX 3 8")
            .replace("4 12", "4 12\nREMARK INDEX MAP 3 2 4 5 9 8 12 11 15 12");
        ws.member("alt", LIGAND_GRAPH, &correct);
        let loaded = load_ligand_ensemble(&path).unwrap();
        assert_eq!(
            loaded.members[0].molecule.remarks,
            correct
                .lines()
                .filter(|line| line.starts_with("REMARK"))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn requires_bijection_and_valid_envelope_before_loading_members() {
        let ws = Workspace::new();
        let path = ligand_request(&ws);
        ws.member("alt", LIGAND_GRAPH, LIGAND);
        let text = fs::read_to_string(&path).unwrap();
        for (bad, reason) in [
            (
                text.clone() + "member ref missing.fdmol duplicate\n",
                "duplicate member ID",
            ),
            (
                text.clone() + "atom alt a100 5\n",
                "duplicate canonical ID or prepared serial",
            ),
            (
                text.clone() + "atom alt a5 100\n",
                "duplicate canonical ID or prepared serial",
            ),
            (
                text.replace("atom alt a5 5\n", ""),
                "canonical atom IDs differ",
            ),
            (
                text.replace("atom alt a5 5", "atom alt a5 999"),
                "unknown prepared serial 999",
            ),
            (
                text.replace("atom alt a5 5", "atom alt a5 4294967296"),
                "invalid decimal",
            ),
            (
                text.replace("atom alt a5 5", "atom alt a5 +5"),
                "invalid decimal",
            ),
            (text.clone() + "atom unknown a1 1\n", "undeclared member"),
            (text.clone() + "mobile a5\n", "mobile requires a receptor"),
            (text.clone() + "frame=duplicate\n", "duplicate header field"),
            (text.clone() + "unknown=value\n", "unknown header field"),
            (
                text.replace("center=1,2,3", "center=NaN,2,3"),
                "finite comma-separated",
            ),
            (
                text.replace("size=8,8,8", "size=8,0,8"),
                "positive on every axis",
            ),
            (
                text.replace("generator-2", "_invalid/generator"),
                "invalid member or generator",
            ),
            (
                text.replace("role=ligand", "role=receptor"),
                "expected role=ligand",
            ),
            (
                text.replace("reference=ref", "reference=missing"),
                "was not declared",
            ),
        ] {
            fs::write(&path, bad).unwrap();
            reject(load_ligand_ensemble(&path), reason);
        }
        fs::write(
            &path,
            text.replace("atom alt a5 5\n", "")
                .replace("atom ref a5 5\n", ""),
        )
        .unwrap();
        reject(load_ligand_ensemble(&path), "atom or active branch count");
    }

    #[test]
    fn validates_chemistry_and_ligand_topology_on_canonical_ids() {
        let ws = Workspace::new();
        let path = ligand_request(&ws);
        let original = fs::read_to_string(&path).unwrap();

        let atom_records = |serials: &[u32]| {
            LIGAND
                .lines()
                .filter(|l| {
                    l.starts_with("ATOM") && serials.contains(&l[6..11].trim().parse().unwrap())
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        let reversed_axis = format!(
            "ROOT\n{}\nENDROOT\nBRANCH 8 5\n{}\nENDBRANCH 8 5\nTORSDOF 1\n",
            atom_records(&[8, 11, 12]),
            atom_records(&[2, 5])
        );
        for (graph, pdbqt, reason) in [
            (
                LIGAND_GRAPH.to_owned() + "atom 2 formal_charge=0\n",
                LIGAND.to_owned(),
                "formal charge",
            ),
            (
                LIGAND_GRAPH.to_owned() + "atom 2 isotope=13\n",
                LIGAND.to_owned(),
                "isotope",
            ),
            (
                LIGAND_GRAPH.to_owned(),
                LIGAND.replace("0.030 C", "0.031 C"),
                "partial charge",
            ),
            (
                LIGAND_GRAPH.to_owned(),
                LIGAND.replace("0.030 C", "0.030 A"),
                "raw AD or contextual XS type",
            ),
            (
                LIGAND_GRAPH.replace("atom 12 retained_parent=11\n", ""),
                LIGAND.to_owned(),
                "retained hydrogen parent",
            ),
            (
                LIGAND_GRAPH.replace("united-nonpolar-polar-retained", "explicit-all"),
                LIGAND.to_owned(),
                "hydrogen, graph, typing or preparation policy",
            ),
            (
                LIGAND_GRAPH.replace("bond 2 5 single", "bond 2 5 double"),
                LIGAND.to_owned(),
                "canonical covalent graph",
            ),
            (
                LIGAND_GRAPH.to_owned(),
                reversed_axis,
                "ROOT, active BRANCH topology",
            ),
            (
                LIGAND_GRAPH.to_owned(),
                LIGAND.replace("TORSDOF 1", "TORSDOF 2"),
                "TORSDOF differs",
            ),
            (
                LIGAND_GRAPH.to_owned(),
                xyz(LIGAND, 8, 1.53, 0., 0.),
                "invalid kinematics",
            ),
            (
                LIGAND_GRAPH.to_owned(),
                xyz(LIGAND, 2, f64::NAN, 0., 0.),
                "coordinate",
            ),
        ] {
            ws.member("alt", &graph, &pdbqt);
            reject(load_ligand_ensemble(&path), reason);
        }

        ws.member("alt", LIGAND_GRAPH, LIGAND);
        let wrong_map = original
            .replace("atom alt a5 5", "atom alt a5 8")
            .replace("atom alt a8 8", "atom alt a8 5");
        fs::write(&path, wrong_map).unwrap();
        reject(load_ligand_ensemble(&path), "different partial charge");
    }

    #[test]
    fn protects_fixed_receptor_atoms_and_requires_anchored_side_chains() {
        let ws = Workspace::new();
        let rows = identity(&[101, 102, 103, 104, 105, 106, 107, 108, 120, 121, 122, 200]);
        let request = request("receptor", &rows, &rows);
        ws.member("ref", RECEPTOR_GRAPH, RECEPTOR);
        let candidate = xyz(
            &xyz(&xyz(RECEPTOR, 107, 3.4, -0.8, 1.4), 108, 3.72, -1.3, 2.2),
            200,
            9.901,
            1.5,
            0.,
        );
        ws.member("alt", RECEPTOR_GRAPH, &candidate);
        let moved = request.clone() + "mobile a107\nmobile a108\n";
        let path = ws.file("receptor.fdensemble", &moved);
        let loaded = load_receptor_ensemble(&path).unwrap();
        assert_eq!(
            loaded
                .mobile_atom_ids
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["a107", "a108"]
        );
        assert_ne!(
            loaded.members[0].pdbqt_sha256,
            loaded.members[1].pdbqt_sha256
        );
        for (invalid, reason) in [
            (request, "fixed receptor atom \"a107\""),
            (moved.clone() + "mobile a103\n", "side-chain atom anchored"),
            (moved.clone() + "mobile a102\n", "side-chain atom anchored"),
            (moved.clone() + "mobile a120\n", "side-chain atom anchored"),
            (moved.clone() + "mobile a200\n", "side-chain atom anchored"),
            (
                moved.clone() + "mobile a999\n",
                "unknown mobile canonical atom",
            ),
        ] {
            fs::write(&path, invalid).unwrap();
            reject(load_receptor_ensemble(&path), reason);
        }
        fs::write(&path, moved).unwrap();
        ws.member(
            "alt",
            RECEPTOR_GRAPH,
            &xyz(&candidate, 200, 9.901, 1.501, 0.),
        );
        reject(
            load_receptor_ensemble(&path),
            "fixed receptor atom \"a200\"",
        );
        let unresolved = replace_line(&candidate, 105, |line| {
            format!("{}A{}", &line[..16], &line[17..])
        });
        ws.member("alt", RECEPTOR_GRAPH, &unresolved);
        reject(
            load_receptor_ensemble(&path),
            "unresolved alternate location",
        );
    }

    #[test]
    fn allows_lysine_side_chain_rotation_with_equivalent_hydrogens() {
        let ws = Workspace::new();
        let pdbqt = include_str!("../../../fixtures/pdb_complexes/3ptb/receptor.pdbqt");
        let graph = include_str!("../../../fixtures/pdb_complexes/3ptb/receptor.fdmol");
        let receptor = crate::prepare_molecule(graph, pdbqt).unwrap();
        let rows = identity(
            &receptor
                .atoms
                .iter()
                .map(|atom| atom.raw.serial)
                .collect::<Vec<_>>(),
        );
        let coords = |serial| {
            receptor.atoms[receptor.serial_to_index[&serial]]
                .raw
                .position_angstrom
        };
        let origin = coords(383);
        let axis = (origin - coords(382)).try_normalize(1e-6).unwrap();
        let (sin, cos) = (std::f64::consts::PI / 3.).sin_cos();
        let mut rotated = pdbqt.to_owned();
        let mut manifest = request("receptor", &rows, &rows);
        for serial in 384..=387 {
            let v = coords(serial) - origin;
            let p = origin + v * cos + axis.cross(v) * sin + axis * (axis.dot(v) * (1. - cos));
            rotated = xyz(&rotated, serial, p.x, p.y, p.z);
            writeln!(manifest, "mobile a{serial}").unwrap();
        }
        ws.member("ref", graph, pdbqt);
        ws.member("alt", graph, &rotated);
        let path = ws.file("receptor.fdensemble", &manifest);
        assert_eq!(load_receptor_ensemble(&path).unwrap().members.len(), 2);
    }

    fn stereo_atom(serial: u32, x: f64, y: f64, z: f64, ad: &str) -> String {
        format!("ATOM  {serial:>5}  X   LIG A   1    {x:>8.3}{y:>8.3}{z:>8.3}              {:>8.3} {ad}\n", 0.)
    }

    fn stereo_member(
        ws: &Workspace,
        id: &str,
        atoms: &[(f64, f64, f64, &str)],
        bonds: &[&str],
    ) -> String {
        let mut pdbqt = String::from("ROOT\n");
        for (i, &(x, y, z, ad)) in atoms.iter().enumerate() {
            pdbqt.push_str(&stereo_atom(i as u32 + 1, x, y, z, ad));
        }
        pdbqt.push_str("ENDROOT\nTORSDOF 0\n");
        let graph = LIGAND_GRAPH
            .lines()
            .filter(|l| !l.starts_with("bond ") && !l.starts_with("atom "))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
            + &bonds.join("\n")
            + "\n";
        ws.member(id, &graph, &pdbqt);
        graph
    }

    #[test]
    fn rejects_tetrahedral_inversion_and_indeterminate_centers() {
        let ws = Workspace::new();
        let rows = identity(&[1, 2, 3, 4, 5]);
        let path = ws.file("ligand.fdensemble", &request("ligand", &rows, &rows));
        let bonds =
            [2, 3, 4, 5].map(|i| format!("bond 1 {i} single aromatic=false rotatable=false"));
        let bonds = bonds.each_ref().map(String::as_str);
        let atoms = [
            (0., 0., 0., "C"),
            (1., 1., 1., "F"),
            (-1., -1., 1., "Cl"),
            (-1., 1., -1., "Br"),
            (1., -1., -1., "I"),
        ];
        stereo_member(&ws, "ref", &atoms, &bonds);
        let rotated = atoms.map(|(x, y, z, ad)| (-y, x, z, ad));
        stereo_member(&ws, "alt", &rotated, &bonds);
        assert!(load_ligand_ensemble(&path).is_ok());
        for changed in [
            atoms.map(|(x, y, z, ad)| (x, y, -z, ad)),
            atoms.map(|(x, y, _, ad)| (x, y, 0., ad)),
        ] {
            stereo_member(&ws, "alt", &changed, &bonds);
            reject(load_ligand_ensemble(&path), "stereo geometry");
        }
    }

    #[test]
    fn rejects_double_bond_geometry_switch_and_unresolved_stereo() {
        let ws = Workspace::new();
        let rows = identity(&[1, 2, 3, 4]);
        let path = ws.file("ligand.fdensemble", &request("ligand", &rows, &rows));
        let bonds = [
            "bond 1 2 double aromatic=false rotatable=false",
            "bond 1 3 single aromatic=false rotatable=false",
            "bond 2 4 single aromatic=false rotatable=false",
        ];
        let atoms = [
            (0., 0., 0., "C"),
            (1.3, 0., 0., "C"),
            (-1., 1., 0., "F"),
            (2.3, 1., 0., "Cl"),
        ];
        stereo_member(&ws, "ref", &atoms, &bonds);
        let mut changed = atoms;
        changed[3].1 = 1.2;
        stereo_member(&ws, "alt", &changed, &bonds);
        assert!(load_ligand_ensemble(&path).is_ok());
        changed[3].1 = -1.;
        stereo_member(&ws, "alt", &changed, &bonds);
        reject(load_ligand_ensemble(&path), "double bond \"a1\"-\"a2\"");
        changed[3] = (2.3, 0., 1., "Cl");
        stereo_member(&ws, "ref", &changed, &bonds);
        stereo_member(&ws, "alt", &atoms, &bonds);
        reject(load_ligand_ensemble(&path), "indeterminate");
    }

    #[test]
    fn equivalent_substituents_do_not_define_double_bond_stereo() {
        let ws = Workspace::new();
        let rows = identity(&[1, 2, 3, 4, 5]);
        let path = ws.file("ligand.fdensemble", &request("ligand", &rows, &rows));
        let bonds = [
            "bond 1 2 double aromatic=false rotatable=false",
            "bond 1 3 single aromatic=false rotatable=false",
            "bond 2 4 single aromatic=false rotatable=false",
            "bond 1 5 single aromatic=false rotatable=false",
        ];
        let atoms = [
            (0., 0., 0., "C"),
            (1.3, 0., 0., "C"),
            (-1., 1., 0., "F"),
            (2.3, 1., 0., "Cl"),
            (-1., -1., 0., "F"),
        ];
        stereo_member(&ws, "ref", &atoms, &bonds);
        let mut swapped = atoms;
        swapped.swap(2, 4);
        stereo_member(&ws, "alt", &swapped, &bonds);
        assert!(load_ligand_ensemble(&path).is_ok());
    }

    #[test]
    fn isotopically_distinct_hydrogens_preserve_potential_heteroatom_stereo() {
        let ws = Workspace::new();
        let rows = identity(&[1, 2, 3, 4]);
        let path = ws.file("ligand.fdensemble", &request("ligand", &rows, &rows));
        let bonds = [
            "bond 1 2 single aromatic=false rotatable=false",
            "bond 1 3 single aromatic=false rotatable=false",
            "bond 1 4 single aromatic=false rotatable=false",
        ];
        let atoms = [
            (0., 0., 0., "N"),
            (1., 0., 1., "HD"),
            (0., 1., -1., "HD"),
            (-1., -1., -1., "Cl"),
        ];
        let rotated = atoms.map(|(x, y, z, ad)| (-y, x, z, ad));
        let graph = stereo_member(&ws, "ref", &atoms, &bonds);
        stereo_member(&ws, "alt", &rotated, &bonds);
        assert!(load_ligand_ensemble(&path).is_ok());
        for id in ["ref", "alt"] {
            let pdbqt =
                fs::read_to_string(ws.0.join(format!("members/{id}/coordinates.pdbqt"))).unwrap();
            ws.member(id, &format!("{graph}atom 3 isotope=2\n"), &pdbqt);
        }
        reject(load_ligand_ensemble(&path), "canonical atom \"a1\"");
    }

    #[test]
    fn rejects_degenerate_and_changed_potential_cumulene_stereo() {
        let ws = Workspace::new();
        let rows = identity(&[1, 2, 3, 4, 5]);
        let path = ws.file("ligand.fdensemble", &request("ligand", &rows, &rows));
        let bonds = [
            "bond 1 2 double aromatic=false rotatable=false",
            "bond 2 3 double aromatic=false rotatable=false",
            "bond 1 4 single aromatic=false rotatable=false",
            "bond 3 5 single aromatic=false rotatable=false",
        ];
        let atoms = [
            (0., 0., 0., "C"),
            (1.3, 0., 0., "C"),
            (2.6, 0., 0., "C"),
            (-0.7, 1., 0., "F"),
            (3.3, 0., 1., "Cl"),
        ];
        stereo_member(&ws, "ref", &atoms, &bonds);
        stereo_member(&ws, "alt", &atoms, &bonds);
        assert!(load_ligand_ensemble(&path).is_ok());
        let mut changed = atoms;
        changed[4].2 = -1.;
        stereo_member(&ws, "alt", &changed, &bonds);
        reject(load_ligand_ensemble(&path), "member \"alt\"");
        changed[4] = (3.3, 1., 0., "Cl");
        stereo_member(&ws, "ref", &changed, &bonds);
        reject(load_ligand_ensemble(&path), "member \"ref\"");
    }

    #[test]
    fn rejects_indeterminate_reference_in_singleton_and_identical_ensemble() {
        let ws = Workspace::new();
        let rows = identity(&[1, 2, 3, 4, 5]);
        let paired = request("ligand", &rows, &rows);
        let single = paired
            .lines()
            .take_while(|line| !line.starts_with("member alt "))
            .collect::<Vec<_>>()
            .join("\n");
        let cases = [
            (
                [
                    (0., 0., 0., "C"),
                    (1., 0., 0., "F"),
                    (-1., 0., 0., "Cl"),
                    (0., 1., 0., "Br"),
                    (0., -1., 0., "I"),
                ],
                [
                    "bond 1 2 single aromatic=false rotatable=false",
                    "bond 1 3 single aromatic=false rotatable=false",
                    "bond 1 4 single aromatic=false rotatable=false",
                    "bond 1 5 single aromatic=false rotatable=false",
                ],
            ),
            (
                [
                    (0., 0., 0., "C"),
                    (1.3, 0., 0., "C"),
                    (-1., 1., 0., "F"),
                    (2.3, 0., 1., "Cl"),
                    (-1., -1., 0., "I"),
                ],
                [
                    "bond 1 2 double aromatic=false rotatable=false",
                    "bond 1 3 single aromatic=false rotatable=false",
                    "bond 2 4 single aromatic=false rotatable=false",
                    "bond 1 5 single aromatic=false rotatable=false",
                ],
            ),
        ];
        for (atoms, bonds) in cases {
            stereo_member(&ws, "ref", &atoms, &bonds);
            stereo_member(&ws, "alt", &atoms, &bonds);
            for manifest in [&single, &paired] {
                let path = ws.file("ligand.fdensemble", manifest);
                reject(load_ligand_ensemble(&path), "indeterminate");
            }
        }
    }

    #[test]
    fn enforces_remark_limits_before_pdbqt_parse() {
        let ws = Workspace::new();
        let path = ligand_request(&ws);
        let many_short = " REMARK \r\n".repeat(MAX_MEMBER_REMARKS + 1);
        let long_line = format!("REMARK {}\n", "x".repeat(1_016));
        let many_long = long_line.repeat(MAX_MEMBER_REMARK_BYTES / (long_line.len() - 1) + 1);
        for (block, limit) in [(many_short, "REMARK count"), (many_long, "REMARK text")] {
            ws.member("alt", LIGAND_GRAPH, &format!("INVALID\n{block}{LIGAND}"));
            reject(load_ligand_ensemble(&path), limit);
        }
    }

    #[test]
    fn enforces_aggregate_remark_limits_before_next_member_parse() {
        let pdbqt = &LIGAND[LIGAND.find("ROOT").unwrap()..];
        let exact_text = format!("REMARK {}\n", "x".repeat(1_017));
        for (full_members, block, limit) in [
            (
                MAX_ENSEMBLE_REMARKS / MAX_MEMBER_REMARKS,
                "REMARK\n".repeat(MAX_MEMBER_REMARKS),
                "REMARK count",
            ),
            (
                MAX_ENSEMBLE_REMARK_BYTES / MAX_MEMBER_REMARK_BYTES,
                exact_text.repeat(MAX_MEMBER_REMARK_BYTES / (exact_text.len() - 1)),
                "REMARK text",
            ),
        ] {
            let ws = Workspace::new();
            let rows = identity(&FIXTURE_SERIALS);
            let mut manifest = request("ligand", &rows, &rows);
            let full = format!("{block}{pdbqt}");
            ws.member("ref", LIGAND_GRAPH, &full);
            ws.member("alt", LIGAND_GRAPH, &full);
            for i in 2..=full_members {
                let id = format!("m{i}");
                writeln!(manifest, "member {id} members/{id}/molecule.fdmol source").unwrap();
                for &(canonical, serial) in &rows {
                    writeln!(manifest, "atom {id} a{canonical} {serial}").unwrap();
                }
                ws.member(
                    &id,
                    LIGAND_GRAPH,
                    if i == full_members { pdbqt } else { &full },
                );
            }
            let path = ws.file("ligand.fdensemble", &manifest);
            assert_eq!(
                load_ligand_ensemble(&path).unwrap().members.len(),
                full_members + 1
            );
            ws.member(
                &format!("m{full_members}"),
                LIGAND_GRAPH,
                &format!("INVALID\nREMARK overflow\n{pdbqt}"),
            );
            reject(load_ligand_ensemble(&path), limit);
        }
    }

    #[test]
    fn enforces_file_record_and_total_workspace_limits() {
        let ws = Workspace::new();
        let path = ligand_request(&ws);
        ws.member("alt", LIGAND_GRAPH, LIGAND);
        let text = fs::read_to_string(&path).unwrap();
        let mut overflow_members = text.clone();
        for i in 0..MAX_ENSEMBLE_MEMBERS {
            writeln!(&mut overflow_members, "member m{i} a.fdmol g").unwrap();
        }
        fs::write(&path, overflow_members).unwrap();
        reject(load_ligand_ensemble(&path), "member count exceeds");
        let mut overflow_atoms = text.clone();
        for i in 100..=100 + MAX_LIGAND_ATOMS_PER_MEMBER {
            writeln!(&mut overflow_atoms, "atom alt a{i} {i}").unwrap();
        }
        fs::write(&path, overflow_atoms).unwrap();
        reject(load_ligand_ensemble(&path), "exceeds its atom limit");
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(MAX_ENSEMBLE_MANIFEST_BYTES as u64 + 1)
            .unwrap();
        reject(load_ligand_ensemble(&path), "per-file limit");
        fs::write(&path, text).unwrap();

        let relative = Path::new("members/alt/molecule.fdmol");
        let manifest_bytes = fs::metadata(ws.0.join(relative)).unwrap().len() as usize;
        let mut limits = SnapshotLimits {
            atoms: 5,
            branches: 1,
            manifest_bytes: 4096,
            pdbqt_bytes: 4096,
            total_bytes: manifest_bytes + LIGAND.len() - 1,
            exclusions: 100,
            remark_count: MAX_MEMBER_REMARKS,
            remark_bytes: MAX_MEMBER_REMARK_BYTES,
        };
        assert!(load_prepared_snapshot(&ws.0, relative, &limits)
            .unwrap_err()
            .to_string()
            .contains("remaining or per-file limit"));
        limits.total_bytes += 1;
        assert!(load_prepared_snapshot(&ws.0, relative, &limits).is_ok());
        limits.exclusions = 1;
        assert!(matches!(
            load_prepared_snapshot(&ws.0, relative, &limits),
            Err(PrepareError::ResourceLimit("total bonded exclusion count"))
        ));
        limits.branches = 0;
        assert!(matches!(
            load_prepared_snapshot(&ws.0, relative, &limits),
            Err(PrepareError::ResourceLimit(
                "PDBQT atom or active branch count"
            ))
        ));
    }

    #[test]
    fn refuses_escape_nonregular_files_and_symlinks() {
        let ws = Workspace::new();
        let path = ligand_request(&ws);
        let text = fs::read_to_string(&path).unwrap();
        ws.member("alt", LIGAND_GRAPH, LIGAND);
        for invalid in [
            "../outside.fdmol",
            "/outside.fdmol",
            "members/alt",
            "./members/alt/molecule.fdmol",
        ] {
            fs::write(&path, text.replace("members/alt/molecule.fdmol", invalid)).unwrap();
            reject(
                load_ligand_ensemble(&path),
                "snapshot requires a regular file",
            );
        }
        fs::write(&path, &text).unwrap();
        let member_path = ws.0.join("members/alt/molecule.fdmol");
        let fdmol = fs::read_to_string(&member_path).unwrap();
        fs::write(
            &member_path,
            fdmol.replace("pdbqt coordinates.pdbqt", "pdbqt ../ref/coordinates.pdbqt"),
        )
        .unwrap();
        reject(load_ligand_ensemble(&path), "pdbqt path");
        #[cfg(unix)]
        {
            fs::write(&member_path, fdmol).unwrap();
            let sidecar = ws.0.join("members/alt/coordinates.pdbqt");
            fs::remove_file(&sidecar).unwrap();
            std::os::unix::fs::symlink("../ref/coordinates.pdbqt", sidecar).unwrap();
            reject(load_ligand_ensemble(&path), "without symlinks");
        }
    }
}
