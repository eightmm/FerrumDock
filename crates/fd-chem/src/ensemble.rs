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
//! Ligand `SMILES` remarks accept a single plain token. CXSMILES and extended
//! stereo classes are unsupported. For `@`/`@@` and directional-bond stereo,
//! every SMILES atom must map to a prepared atom of matching element and
//! connectivity, covering all prepared heavy atoms. Retained H omitted from
//! SMILES needs a valid `H PARENT` record. The same SMILES spelling and
//! canonical mapping must be used across members.
//! The caller must establish absolute stereo, protonation, tautomer and merged
//! H state during upstream preparation and declare the shared state ID. The
//! prepared format carries only the graph and available atom annotations.
//! In the supplied PDBQT coordinates, mapped bond lengths and valence angles
//! may differ by at most 0.15 Å and 15° from the reference. Each ligand member
//! also uses a broad covalent length interval (0.5 Å floor and ±0.55 Å about
//! the bond-order-adjusted covalent radius sum) and a 30° minimum angle.
//! The loader requires determinate, consistent orientations at potential
//! tetrahedral, heteroatom and cumulated or ordinary double-bond stereo
//! features. Projected E/Z flanks can deviate up to 30° from parallel or
//! antiparallel across an ordinary double bond with the same sign as the
//! reference. The potential stereo check excludes equivalent terminal atoms
//! and simple equivalent terminal groups. The prepared graph has no stereo labels
//! or rotational barriers. Single-bond torsions, including aryl–carbonyl and
//! biaryl torsions, may vary. Confirm stable axial state upstream when it is
//! absent from the prepared data. Ring symmetry and complex substituent
//! equivalence can lead to conservative rejection here.
//! Retained REMARKs are capped at 16,384 records and 1 MiB of text per member,
//! and 32,768 records and 4 MiB of text per ensemble, before PDBQT parsing.
//!
//! Receptor `mobile` rows are optional and limited to standard amino-acid
//! side-chain atoms connected to the same residue's alpha carbon, including
//! H bonded to a side-chain heavy atom. Backbone and undeclared atoms must stay
//! within [FIXED_ATOM_TOLERANCE_ANGSTROM] by Euclidean distance in the original
//! coordinates. Intra-residue bonds and angles involving mobile atoms must
//! satisfy absolute geometry limits and the same relative tolerances as ligand
//! geometry. Each member remains rigid at search time.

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
// Allow preparation and conformer relaxation differences at PDBQT precision.
const MAX_BOND_LENGTH_CHANGE_ANGSTROM: f64 = 0.15;
const MAX_BOND_ANGLE_CHANGE_DEGREES: f64 = 15.0;
const MIN_LIGAND_BOND_LENGTH_ANGSTROM: f64 = 0.5;
const LIGAND_BOND_TOLERANCE_ANGSTROM: f64 = 0.55;
const MIN_LIGAND_BOND_ANGLE_DEGREES: f64 = 30.0;
const MAX_EZ_TWIST_DEGREES: f64 = 30.0;
const MOBILE_RECEPTOR_BOND_TOLERANCE_ANGSTROM: f64 = 0.20;
// Broad bounds around the tetrahedral and trigonal geometries of amino acids.
const MOBILE_RECEPTOR_ANGLE_RANGE_DEGREES: std::ops::RangeInclusive<f64> = 75.0..=150.0;
// The text and owned String record counts are separate allocation bounds.
pub(crate) const MAX_MEMBER_REMARKS: usize = 16_384;
pub(crate) const MAX_MEMBER_REMARK_BYTES: usize = 1024 * 1024;
pub const MAX_ENSEMBLE_REMARKS: usize = 32_768;
pub const MAX_ENSEMBLE_REMARK_BYTES: usize = 4 * 1024 * 1024;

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

/// Load one prepared member under the ensemble's per-member resource limits.
/// The canonical directory and relative manifest name bind both input reads.
pub fn load_bounded_member(
    root: &Path,
    relative: &Path,
    role: MoleculeRole,
) -> Result<crate::molecule::PreparedSnapshot, PrepareError> {
    let member = load_prepared_snapshot(root, relative, &member_limits(role))?;
    if member.molecule.provenance.role != role {
        return Err(PrepareError::RoleMismatch { expected: role });
    }
    Ok(member)
}

/// Validate an archived ligand with the same graph, path and storage limits as a disk member.
/// The referenced PDBQT comes from the archive, never from the original filesystem.
pub fn packed_ligand(manifest: Vec<u8>, pdbqt: Vec<u8>) -> Result<PreparedMolecule, PrepareError> {
    Ok(packed_ligand_snapshot(manifest, pdbqt)?.molecule)
}

/// Validate an archived ligand and return the exact input allocations to
/// callers retaining provenance bytes, without cloning either payload.
pub fn packed_ligand_snapshot(
    manifest: Vec<u8>,
    pdbqt: Vec<u8>,
) -> Result<crate::molecule::PreparedSnapshot, PrepareError> {
    let role = MoleculeRole::Ligand;
    let member = crate::molecule::parse_snapshot(manifest, &member_limits(role), |_, _| Ok(pdbqt))?;
    if member.molecule.provenance.role != role {
        return Err(PrepareError::RoleMismatch { expected: role });
    }
    Ok(member)
}

fn member_limits(role: MoleculeRole) -> SnapshotLimits {
    SnapshotLimits {
        atoms: atom_limit(role),
        branches: if role == MoleculeRole::Ligand {
            MAX_LIGAND_BRANCHES_PER_MEMBER
        } else {
            0
        },
        manifest_bytes: MAX_MEMBER_MANIFEST_BYTES,
        pdbqt_bytes: MAX_MEMBER_PDBQT_BYTES,
        total_bytes: MAX_ENSEMBLE_SNAPSHOT_BYTES,
        exclusions: MAX_ENSEMBLE_BONDED_EXCLUSIONS,
        remark_count: MAX_MEMBER_REMARKS,
        remark_bytes: MAX_MEMBER_REMARK_BYTES,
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
    let mut reference_stereo = None;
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
        let declared_stereo = validate_member(&member)?;
        if let Some(reference) = members.first() {
            compare_members(reference, &member, &manifest.mobile)?;
            if declared_stereo != reference_stereo {
                return Err(member_error(id, "Meeko SMILES stereo declaration or its canonical mapping differs from the reference"));
            }
        } else {
            if role == MoleculeRole::Receptor {
                validate_mobile_atoms(&member, &manifest.mobile)?;
            }
            let reference = CanonicalMember::new(&member);
            compare_geometry(&reference, &reference, &reference.bonds(), &manifest.mobile)?;
            reference_stereo = declared_stereo;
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

fn validate_member(member: &EnsembleMember) -> Result<Option<DeclaredStereo>, EnsembleError> {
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

#[derive(PartialEq, Eq)]
struct DeclaredStereo {
    smiles: String,
    mapped_atoms: Vec<usize>,
    tetrahedral_senses: Vec<bool>,
}

fn validate_meeko_remarks(
    member: &EnsembleMember,
) -> Result<Option<DeclaredStereo>, EnsembleError> {
    let mol = &member.molecule;
    let mut smiles = MeekoAtomMap::default();
    let mut input = MeekoAtomMap::default();
    let mut hydrogens = BTreeMap::new();
    let mut smiles_text = None;
    for line in &mol.remarks {
        let mut fields = line.split_ascii_whitespace().skip(1);
        let kind = match (fields.next(), fields.next()) {
            (Some("SMILES"), Some("IDX")) => "SMILES IDX",
            (Some("SMILES"), token) if mol.provenance.role == MoleculeRole::Ligand => {
                if line.contains('|') {
                    return Err(member_error(
                        &member.member_id,
                        "Meeko SMILES CXSMILES is unsupported in prepared ensembles",
                    ));
                }
                let Some(token) = token.filter(|_| fields.next().is_none()) else {
                    return Err(member_error(
                        &member.member_id,
                        "Meeko SMILES requires a single plain token",
                    ));
                };
                if smiles_text.replace(token).is_some() {
                    return Err(member_error(
                        &member.member_id,
                        "duplicate Meeko SMILES declaration",
                    ));
                }
                continue;
            }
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
    // Bind the original SMILES IDX, before H PARENT can infer any indices.
    let declared = smiles_text
        .filter(|text| text.contains(['@', '/', '\\']))
        .map(|text| {
            bind_stereo_smiles(text, &smiles, &hydrogens, &CanonicalMember::new(member)).map_err(
                |detail| {
                    member_error(
                        &member.member_id,
                        format!("Meeko SMILES stereo declaration: {detail}"),
                    )
                },
            )
        })
        .transpose()?;
    if hydrogens.is_empty() {
        return Ok(declared);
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
    Ok(declared)
}

// Check the mapping against the supported plain SMILES graph. The stereo token
// spelling is an upstream declaration. Coordinate checks use relative signs.
fn bind_stereo_smiles(
    text: &str,
    map: &MeekoAtomMap,
    hydrogens: &BTreeMap<usize, u32>,
    member: &CanonicalMember<'_>,
) -> Result<DeclaredStereo, &'static str> {
    let mol = member.molecule;
    let index_error = "SMILES IDX must cover every source and prepared atom (use H PARENT for omitted retained H)";
    let syntax_error = "unsupported plain SMILES syntax";
    let bond_error = "SMILES IDX does not match the prepared covalent graph";
    let mut prepared_bonds = BTreeMap::new();
    let mut neighbors = vec![Vec::new(); member.order.len()];
    for bond in &mol.bonds {
        let (a, b) = (bond.atom_a, bond.atom_b);
        neighbors[a].push((b, bond));
        neighbors[b].push((a, bond));
        if map.by_prepared.contains_key(&a) && map.by_prepared.contains_key(&b) {
            prepared_bonds.insert((a.min(b), a.max(b)), bond);
        }
    }
    for (i, atom) in mol.atoms.iter().enumerate() {
        let has_parent_record = atom.element == Element::H && hydrogens.contains_key(&i);
        if !(map.by_prepared.contains_key(&i) || has_parent_record) {
            return Err(index_error);
        }
    }
    let mut check_bond = |a: usize, b: usize, marker| {
        let bond = prepared_bonds
            .remove(&(a.min(b), a.max(b)))
            .ok_or(bond_error)?;
        let matches = match marker {
            Some(b'=') => double(bond),
            Some(b'#') => bond.order == BondOrder::Triple && !bond.aromatic,
            Some(b':') => bond.aromatic,
            Some(b'/' | b'\\') => {
                single(bond)
                    && [a, b]
                        .iter()
                        .any(|&i| neighbors[i].iter().any(|&(_, neighbor)| double(neighbor)))
            }
            Some(b'-') => single(bond),
            None => bond.order == BondOrder::Single || bond.aromatic,
            _ => false,
        };
        matches.then_some(()).ok_or(bond_error)
    };
    let mut remaining = text;
    let mut current = None;
    let mut pending = None;
    let mut branches = Vec::new();
    let mut rings = BTreeMap::<u8, (usize, Option<u8>)>::new();
    let mut mapped_atoms = Vec::new();
    let mut centers = Vec::new();
    while let Some(&token) = remaining.as_bytes().first() {
        match token {
            b'(' if pending.is_none() => {
                branches.push((current.ok_or(syntax_error)?, mapped_atoms.len()))
            }
            b')' if pending.is_none() => {
                let (parent, count) = branches.pop().ok_or(syntax_error)?;
                if count == mapped_atoms.len() {
                    return Err(syntax_error);
                }
                current = Some(parent);
            }
            b'-' | b'=' | b'#' | b':' | b'/' | b'\\' if current.is_some() && pending.is_none() => {
                pending = Some(token);
            }
            b'0'..=b'9' | b'%' => {
                let atom = current.ok_or(syntax_error)?;
                let ring = if token == b'%' {
                    let digits = remaining.get(1..3).ok_or(syntax_error)?;
                    if !digits.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(syntax_error);
                    }
                    remaining = &remaining[2..];
                    digits.parse::<u8>().map_err(|_| syntax_error)?
                } else {
                    token - b'0'
                };
                let marker = pending.take();
                if let Some((other, other_marker)) = rings.remove(&ring) {
                    if marker.is_some() && other_marker.is_some() && marker != other_marker {
                        return Err(syntax_error);
                    }
                    check_bond(other, atom, marker.or(other_marker))?;
                } else {
                    rings.insert(ring, (atom, marker));
                }
            }
            _ => {
                let (symbol, chiral, rest) = smiles_atom(remaining)?;
                let source = (mapped_atoms.len() + 1) as u32;
                let &atom = map.by_source.get(&source).ok_or(index_error)?;
                if !mol.atoms[atom]
                    .element
                    .symbol()
                    .eq_ignore_ascii_case(symbol)
                {
                    return Err("SMILES IDX maps a source atom to a different prepared element");
                }
                if let Some(parent) = current {
                    check_bond(parent, atom, pending.take())?;
                }
                if chiral {
                    centers.push(atom);
                }
                mapped_atoms.push(member.inverse[atom]);
                current = Some(atom);
                remaining = rest;
                continue;
            }
        }
        remaining = &remaining[1..];
    }
    if pending.is_some() || !branches.is_empty() || !rings.is_empty() {
        return Err(syntax_error);
    }
    if mapped_atoms.len() != map.by_source.len() {
        return Err(index_error);
    }
    if !prepared_bonds.is_empty() {
        return Err(bond_error);
    }
    let coords = member.coordinates();
    let mut tetrahedral_senses = Vec::with_capacity(centers.len());
    for atom in centers {
        let mut adjacent: Vec<_> = neighbors[atom]
            .iter()
            .map(|&(j, b)| (member.inverse[j], b))
            .collect();
        adjacent.sort_unstable_by_key(|&(j, _)| j);
        if !(3..=4).contains(&adjacent.len()) {
            return Err("mapped tetrahedral stereo requires three or four prepared neighbors");
        }
        let sense = center_sense(&coords, member.inverse[atom], &adjacent, 4)
            .ok_or("mapped tetrahedral stereo geometry is indeterminate")?;
        tetrahedral_senses.push(sense);
    }
    Ok(DeclaredStereo {
        smiles: text.to_owned(),
        mapped_atoms,
        tetrahedral_senses,
    })
}

fn smiles_atom(text: &str) -> Result<(&str, bool, &str), &'static str> {
    let syntax_error = "unsupported plain SMILES atom or extended stereo syntax";
    if let Some(bracket) = text.strip_prefix('[') {
        let (atom, rest) = bracket.split_once(']').ok_or(syntax_error)?;
        let atom = atom.trim_start_matches(|c: char| c.is_ascii_digit());
        let Some(&letter) = atom.as_bytes().first().filter(|b| b.is_ascii_alphabetic()) else {
            return Err(syntax_error);
        };
        let len = if letter.is_ascii_uppercase()
            && atom.as_bytes().get(1).is_some_and(u8::is_ascii_lowercase)
        {
            2
        } else {
            1
        };
        let (symbol, modifiers) = atom.split_at(len);
        let chiral = modifiers.starts_with('@');
        let modifiers = modifiers
            .strip_prefix("@@")
            .or_else(|| modifiers.strip_prefix('@'))
            .unwrap_or(modifiers);
        let modifiers = if let Some(hydrogens) = modifiers.strip_prefix('H') {
            hydrogens.trim_start_matches(|c: char| c.is_ascii_digit())
        } else {
            modifiers
        };
        let modifiers = if modifiers.starts_with(['+', '-']) {
            modifiers
                .trim_start_matches(['+', '-'])
                .trim_start_matches(|c: char| c.is_ascii_digit())
        } else {
            modifiers
        };
        if !(modifiers.is_empty()
            || modifiers
                .strip_prefix(':')
                .is_some_and(|map| !map.is_empty() && map.bytes().all(|b| b.is_ascii_digit())))
        {
            return Err(syntax_error);
        }
        return Ok((symbol, chiral, rest));
    }
    let len = if text.starts_with("Cl") || text.starts_with("Br") {
        2
    } else if b"CNOPSFIconps".contains(&text.as_bytes()[0]) {
        1
    } else {
        return Err(syntax_error);
    };
    Ok((&text[..len], false, &text[len..]))
}

pub(crate) fn residue_label(record: &str) -> &str {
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
    member_id: &'a str,
    molecule: &'a PreparedMolecule,
    canonical_to_index: &'a BTreeMap<String, usize>,
}

impl<'a> CanonicalMember<'a> {
    fn new(member: &'a EnsembleMember) -> Self {
        Self::from_parts(
            &member.member_id,
            &member.molecule,
            &member.canonical_to_index,
        )
    }

    fn from_parts(
        member_id: &'a str,
        molecule: &'a PreparedMolecule,
        canonical_to_index: &'a BTreeMap<String, usize>,
    ) -> Self {
        let order: Vec<_> = canonical_to_index.values().copied().collect();
        let mut inverse = vec![0; order.len()];
        for (canonical, &index) in order.iter().enumerate() {
            inverse[index] = canonical;
        }
        Self {
            order,
            inverse,
            molecule,
            member_id,
            canonical_to_index,
        }
    }

    fn coordinates(&self) -> Vec<Vec3> {
        self.order
            .iter()
            .map(|&index| self.molecule.atoms[index].raw.position_angstrom)
            .collect()
    }

    fn bonds(&self) -> Vec<Bond> {
        let mut bonds = Vec::with_capacity(self.molecule.bonds.len());
        for bond in &self.molecule.bonds {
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
            .molecule
            .root_atom_indices
            .iter()
            .map(|&i| self.inverse[i])
            .collect();
        root.sort_unstable();
        root
    }

    fn branches(&self) -> Vec<CanonicalBranch> {
        let branches = &self.molecule.branches;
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
    let a = reference.molecule;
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
    compare_geometry(&reference, &candidate, &bonds, mobile)
}

fn compare_geometry(
    reference: &CanonicalMember<'_>,
    candidate: &CanonicalMember<'_>,
    bonds: &[Bond],
    mobile: &BTreeSet<&str>,
) -> Result<(), EnsembleError> {
    let left = reference.coordinates();
    let right = candidate.coordinates();
    compare_coordinates(reference, candidate, &left, &right, bonds, mobile)
}

/// Validate an isolated candidate against a loaded reference ligand. Coordinates
/// use prepared atom order. The reference's graph, mapping and stereo constraints
/// remain authoritative; this also checks the absolute bond and angle limits.
pub fn check_ligand_conformer(
    reference: &EnsembleMember,
    positions: &[Vec3],
) -> Result<(), EnsembleError> {
    if reference.molecule.provenance.role != MoleculeRole::Ligand
        || positions.len() != reference.molecule.atoms.len()
        || !positions.iter().all(|p| p.is_finite())
    {
        return Err(member_error(
            &reference.member_id,
            "invalid ligand conformer coordinates",
        ));
    }
    let canonical = CanonicalMember::new(reference);
    let right: Vec<_> = canonical.order.iter().map(|&i| positions[i]).collect();
    compare_coordinates(
        &canonical,
        &canonical,
        &canonical.coordinates(),
        &right,
        &canonical.bonds(),
        &BTreeSet::new(),
    )
}

fn compare_coordinates(
    reference: &CanonicalMember<'_>,
    candidate: &CanonicalMember<'_>,
    left: &[Vec3],
    right: &[Vec3],
    bonds: &[Bond],
    mobile: &BTreeSet<&str>,
) -> Result<(), EnsembleError> {
    let mut neighbors = vec![Vec::new(); left.len()];
    for bond in bonds {
        neighbors[bond.atom_a].push((bond.atom_b, bond));
        neighbors[bond.atom_b].push((bond.atom_a, bond));
    }
    let atom_ids: Vec<_> = candidate.canonical_to_index.keys().collect();
    compare_stereo(reference, candidate, left, right, &neighbors, &atom_ids)?;
    compare_local_geometry(candidate, left, right, &neighbors, &atom_ids, mobile)
}

fn compare_local_geometry(
    candidate: &CanonicalMember<'_>,
    left: &[Vec3],
    right: &[Vec3],
    neighbors: &[Vec<(usize, &Bond)>],
    atom_ids: &[&String],
    mobile: &BTreeSet<&str>,
) -> Result<(), EnsembleError> {
    let mol = candidate.molecule;
    let receptor = mol.provenance.role == MoleculeRole::Receptor;
    if receptor && mobile.is_empty() {
        return Ok(());
    }
    let movable: Vec<_> = atom_ids
        .iter()
        .map(|id| mobile.contains(id.as_str()))
        .collect();
    let atom = |i: usize| &mol.atoms[candidate.order[i]];
    let residue = |i| residue_label(&atom(i).raw.raw_record);
    let error = |message| member_error(candidate.member_id, message);
    for (i, adjacent) in neighbors.iter().enumerate() {
        for &(j, bond) in adjacent {
            if i >= j || (receptor && (!(movable[i] || movable[j]) || residue(i) != residue(j))) {
                continue;
            }
            let before = (left[j] - left[i]).norm();
            let after = (right[j] - right[i]).norm();
            let plausible = if receptor {
                plausible_receptor_bond(atom(i).element, atom(j).element, bond, after)
            } else {
                let estimate = covalent_bond_length(atom(i).element, atom(j).element, bond);
                after >= MIN_LIGAND_BOND_LENGTH_ANGSTROM
                    && (after - estimate).abs() <= LIGAND_BOND_TOLERANCE_ANGSTROM + ROUNDING_EPSILON
            };
            if !plausible
                || (after - before).abs() > MAX_BOND_LENGTH_CHANGE_ANGSTROM + ROUNDING_EPSILON
            {
                return Err(error(format!(
                    "invalid covalent bond length {:?}-{:?}: {after:.3} Å (reference {before:.3} Å)",
                    atom_ids[i], atom_ids[j]
                )));
            }
        }
    }
    for (i, adjacent) in neighbors.iter().enumerate() {
        if receptor
            && !movable[i]
            && !adjacent
                .iter()
                .any(|&(j, _)| movable[j] && residue(i) == residue(j))
        {
            continue;
        }
        for (position, &(j, _)) in adjacent.iter().enumerate() {
            for &(k, _) in &adjacent[position + 1..] {
                if receptor
                    && (!(movable[i] || movable[j] || movable[k])
                        || residue(i) != residue(j)
                        || residue(i) != residue(k))
                {
                    continue;
                }
                let before = bond_angle_degrees(left, i, j, k);
                let after = bond_angle_degrees(right, i, j, k);
                if !before.zip(after).is_some_and(|(before, after)| {
                    (after - before).abs() <= MAX_BOND_ANGLE_CHANGE_DEGREES + ROUNDING_EPSILON
                        && if receptor {
                            plausible_receptor_angle(after)
                        } else {
                            after >= MIN_LIGAND_BOND_ANGLE_DEGREES
                        }
                }) {
                    return Err(error(format!(
                        "invalid covalent bond angle {:?}-{:?}-{:?} (maximum change from reference {MAX_BOND_ANGLE_CHANGE_DEGREES}°)",
                        atom_ids[j], atom_ids[i], atom_ids[k]
                    )));
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn plausible_receptor_bond(a: Element, b: Element, bond: &Bond, length: f64) -> bool {
    standard_receptor_bond_length(a, b, bond)
        .is_some_and(|ideal| (length - ideal).abs() <= MOBILE_RECEPTOR_BOND_TOLERANCE_ANGSTROM)
}

pub(crate) fn bond_angle_degrees(
    coords: &[Vec3],
    center: usize,
    j: usize,
    k: usize,
) -> Option<f64> {
    let a = unit(coords[j] - coords[center])?;
    let b = unit(coords[k] - coords[center])?;
    Some(a.cross(b).norm().atan2(a.dot(b)).to_degrees())
}

pub(crate) fn plausible_receptor_angle(angle: f64) -> bool {
    MOBILE_RECEPTOR_ANGLE_RANGE_DEGREES.contains(&angle)
}

fn standard_receptor_bond_length(a: Element, b: Element, bond: &Bond) -> Option<f64> {
    let allowed = |e| {
        matches!(
            e,
            Element::H | Element::C | Element::N | Element::O | Element::S
        )
    };
    (allowed(a) && allowed(b) && bond.order != BondOrder::Triple)
        .then(|| covalent_bond_length(a, b, bond))
}

fn covalent_bond_length(a: Element, b: Element, bond: &Bond) -> f64 {
    // Cordero et al. (2008), DOI 10.1039/B801115J, single-bond covalent radii.
    // Use broad bounds, with coarse bond-order corrections, for input sanity.
    let radius = |element| match element {
        Element::H => 0.31,
        Element::C => 0.76,
        Element::N => 0.71,
        Element::O => 0.66,
        Element::F => 0.57,
        Element::P => 1.07,
        Element::S => 1.05,
        Element::Cl => 1.02,
        Element::Br => 1.20,
        Element::I => 1.39,
        Element::Si => 1.11,
        Element::At => 1.50,
        Element::Na => 1.66,
        Element::K => 2.03,
        Element::Co => 1.26,
        Element::Ni => 1.24,
        Element::Cu => 1.32,
        Element::Cd => 1.44,
        Element::Se => 1.20,
        Element::Mo => 1.54,
        Element::Mg => 1.41,
        Element::Mn => 1.39,
        Element::Zn => 1.22,
        Element::Ca => 1.76,
        Element::Fe => 1.32,
    };
    let shortening = match bond.order {
        BondOrder::Single if !bond.aromatic => 0.0,
        BondOrder::Single | BondOrder::Aromatic => 0.10,
        BondOrder::Double => 0.17,
        BondOrder::Triple => 0.30,
    };
    radius(a) + radius(b) - shortening
}

fn compare_stereo(
    reference: &CanonicalMember<'_>,
    candidate: &CanonicalMember<'_>,
    left: &[Vec3],
    right: &[Vec3],
    neighbors: &[Vec<(usize, &Bond)>],
    atom_ids: &[&String],
) -> Result<(), EnsembleError> {
    let atom = |i: usize| &reference.molecule.atoms[reference.order[i]];
    let element = |i: usize| atom(i).element;
    let equivalent = |i, j| {
        let (a, b) = (atom(i), atom(j));
        a.element == b.element && a.isotope == b.isotope && a.formal_charge == b.formal_charge
    };
    let mismatch = |location| {
        member_error(
            candidate.member_id,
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
            && planar_center(left, i, adjacent)
            && planar_center(right, i, adjacent);
        let fixed_center = matches!(
            element(i),
            Element::O | Element::P | Element::S | Element::Si
        ) || (element(i) == Element::N && all_single && !amidic);
        if !(carbon || fixed_center)
            || has_equivalent_substituents(i, adjacent, neighbors, equivalent)
        {
            continue;
        }
        let sense = |coords: &[Vec3]| center_sense(coords, i, adjacent, if carbon { 4 } else { 6 });
        let before = sense(left);
        if before.is_none() || before != sense(right) {
            return Err(mismatch(format!("canonical atom {:?}", atom_ids[i])));
        }
    }

    let stereo_flanks = |center: usize, inward| {
        let flanks: Vec<_> = neighbors[center]
            .iter()
            .copied()
            .filter(|&(atom, _)| atom != inward)
            .collect();
        if flanks.is_empty() || has_equivalent_substituents(center, &flanks, neighbors, equivalent)
        {
            None
        } else {
            Some(flanks)
        }
    };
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
        let min_ez_cos = MAX_EZ_TWIST_DEGREES.to_radians().cos() - ROUNDING_EPSILON;
        let relation = |coords: &[Vec3]| {
            let (u, v) = axis_flanks(coords, &chain, &fa, &fb)?;
            let cos = u.dot(v);
            if chain.len() == 2 {
                (cos.abs() >= min_ez_cos).then_some(cos > 0.0)
            } else if chain.len() % 2 == 0 {
                (cos.abs() > 0.5).then_some(cos > 0.0)
            } else {
                let axis = unit(coords[b] - coords[a])?;
                (cos.abs() < 0.5).then_some(axis.dot(u.cross(v)) > 0.0)
            }
        };
        let before = relation(left);
        if before.is_none()
            || before != relation(right)
            || chain[1..chain.len() - 1]
                .iter()
                .any(|&i| neighbors[i].len() != 2)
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

    fn reference_only(manifest: &str) -> &str {
        manifest.split_once("member alt ").unwrap().0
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

    #[test]
    fn rejects_impossible_mobile_receptor_geometry_in_reference_and_alternate() {
        let ws = Workspace::new();
        let rows = identity(&[101, 102, 103, 104, 105, 106, 107, 108, 120, 121, 122, 200]);
        let manifest = request("receptor", &rows, &rows);
        let mobile = "mobile a107\nmobile a108\n";
        let single = ws.file(
            "single.fdensemble",
            &(reference_only(&manifest).to_owned() + mobile),
        );
        let pair = ws.file("pair.fdensemble", &(manifest + mobile));
        let cb = Vec3::new(1.98, -0.76, 1.22);
        let axis = unit(cb - Vec3::new(1.46, 0., 0.)).unwrap();
        let collinear = cb + axis * 1.42;
        let hydrogen = collinear + Vec3::new(0.32, -0.47, 0.78);
        let bad_angle = xyz(
            &xyz(RECEPTOR, 107, collinear.x, collinear.y, collinear.z),
            108,
            hydrogen.x,
            hydrogen.y,
            hydrogen.z,
        );
        for (bad, reason) in [
            (xyz(RECEPTOR, 107, cb.x, cb.y, cb.z), "bond length"),
            (xyz(RECEPTOR, 107, 4.9, -0.78, 1.22), "bond length"),
            (bad_angle, "bond angle"),
        ] {
            ws.member("ref", RECEPTOR_GRAPH, &bad);
            reject(load_receptor_ensemble(&single), reason);
            ws.member("ref", RECEPTOR_GRAPH, RECEPTOR);
            ws.member("alt", RECEPTOR_GRAPH, &bad);
            reject(load_receptor_ensemble(&pair), reason);
            reject(load_receptor_ensemble(&pair), "member \"alt\"");
        }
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
    fn ligand_accepts_active_rotor_but_rejects_changed_lengths_and_angles() {
        let ws = Workspace::new();
        let path = ligand_request(&ws);
        let origin = Vec3::new(2.04, 1.44, 0.);
        let axis = unit(origin - Vec3::new(1.53, 0., 0.)).unwrap();
        let (sin, cos) = 0.93_f64.sin_cos();
        let rotated = [(11, 3.47, 1.43), (12, 3.79, 2.34)].into_iter().fold(
            LIGAND.to_owned(),
            |pdbqt, (serial, x, y)| {
                let v = Vec3::new(x, y, 0.) - origin;
                let p = origin + v * cos + axis.cross(v) * sin + axis * (axis.dot(v) * (1. - cos));
                xyz(&pdbqt, serial, p.x, p.y, p.z)
            },
        );
        ws.member("alt", LIGAND_GRAPH, &rotated);
        assert_eq!(load_ligand_ensemble(&path).unwrap().members.len(), 2);

        // Stretch only C–O without changing the C–O–H angle.
        let stretched = xyz(&xyz(LIGAND, 11, 3.97, 1.43, 0.), 12, 4.29, 2.34, 0.);
        ws.member("alt", LIGAND_GRAPH, &stretched);
        reject(load_ligand_ensemble(&path), "bond length");

        // Keep O–H length and change only its angle at O.
        let bent = xyz(LIGAND, 12, 3.15, 2.34, 0.);
        ws.member("alt", LIGAND_GRAPH, &bent);
        reject(load_ligand_ensemble(&path), "bond angle");
    }

    #[test]
    fn ligand_accepts_aryl_carbonyl_and_biaryl_rotation() {
        let ws = Workspace::new();
        let ring = [
            (0., 0., 0., "A"),
            (-0.7, 1.212, 0., "A"),
            (-2.1, 1.212, 0., "A"),
            (-2.8, 0., 0., "A"),
            (-2.1, -1.212, 0., "A"),
            (-0.7, -1.212, 0., "A"),
        ];
        let aromatic_ring = |start| {
            (start..start + 6).map(move |i| {
                let j = if i == start + 5 { start } else { i + 1 };
                format!("bond {i} {j} aromatic aromatic=true rotatable=false")
            })
        };
        for biaryl in [false, true] {
            let mut atoms = ring.to_vec();
            let mut bonds: Vec<_> = aromatic_ring(1).collect();
            bonds.push("bond 1 7 single aromatic=false rotatable=false".into());
            if biaryl {
                atoms.extend(ring.map(|(x, y, z, ad)| (1.48 - x, y, z, ad)));
                bonds.extend(aromatic_ring(7));
            } else {
                atoms.extend([
                    (1.48, 0., 0., "C"),
                    (2.09, 1.057, 0., "OA"),
                    (2.23, -1.299, 0., "C"),
                ]);
                bonds.extend([
                    "bond 7 8 double aromatic=false rotatable=false".into(),
                    "bond 7 9 single aromatic=false rotatable=false".into(),
                ]);
            }
            let bonds: Vec<_> = bonds.iter().map(String::as_str).collect();
            let rows = identity(&(1..=atoms.len() as u32).collect::<Vec<_>>());
            let path = ws.file("ligand.fdensemble", &request("ligand", &rows, &rows));
            stereo_member(&ws, "ref", &atoms, &bonds);
            // Cross the coplanar state without any declared stable axial stereo.
            for angle in [0.91_f64, -0.91] {
                let (sin, cos) = angle.sin_cos();
                let rotated: Vec<_> = atoms[..6]
                    .iter()
                    .copied()
                    .chain(
                        atoms[6..]
                            .iter()
                            .map(|&(x, y, z, ad)| (x, cos * y - sin * z, sin * y + cos * z, ad)),
                    )
                    .collect();
                stereo_member(&ws, "alt", &rotated, &bonds);
                assert_eq!(load_ligand_ensemble(&path).unwrap().members.len(), 2);
            }
        }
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
    fn preserves_declared_smiles_stereo_and_its_canonical_mapping() {
        let ws = Workspace::new();
        let rows = identity(&[1, 2, 3, 4, 5]);
        let manifest = request("ligand", &rows, &rows);
        let path = ws.file("ligand.fdensemble", &manifest);
        let atoms = [
            (0., 0., 0., "C"),
            (0.78, 0.78, 0.78, "F"),
            (-1., -1., 1., "Cl"),
            (-1.12, 1.12, -1.12, "Br"),
            (1.23, -1.23, -1.23, "I"),
        ];
        let bonds =
            [2, 3, 4, 5].map(|i| format!("bond 1 {i} single aromatic=false rotatable=false"));
        let graph = stereo_member(&ws, "ref", &atoms, &bonds.each_ref().map(String::as_str));
        let pdbqt = fs::read_to_string(ws.0.join("members/ref/coordinates.pdbqt")).unwrap();
        let declaration = "REMARK SMILES F[C@](Cl)(Br)I\nREMARK SMILES IDX 1 2 2 1 3 3 4 4 5 5\n";
        ws.member("ref", &graph, &format!("{declaration}{pdbqt}"));
        ws.member("alt", &graph, &format!("{declaration}{pdbqt}"));
        assert_eq!(load_ligand_ensemble(&path).unwrap().members.len(), 2);
        for changed in [
            declaration.replace("C@", "C@@"),
            declaration.replace("1 2 2 1", "1 1 2 2"),
            String::new(),
        ] {
            ws.member("alt", &graph, &format!("{changed}{pdbqt}"));
            reject(
                load_ligand_ensemble(&path),
                "Meeko SMILES stereo declaration",
            );
        }
        let unsupported = declaration.replace("(Br)I\n", "(Br)I |wU:1.1|\n");
        ws.member("ref", &graph, &format!("{unsupported}{pdbqt}"));
        let single = ws.file("single.fdensemble", reference_only(&manifest));
        reject(load_ligand_ensemble(&single), "CXSMILES is unsupported");
    }

    #[test]
    fn rejects_unsupported_meeko_stereo_records() {
        let ws = Workspace::new();
        let rows = identity(&[1, 2, 3, 4, 5]);
        let manifest = request("ligand", &rows, &rows);
        let path = ws.file("single.fdensemble", reference_only(&manifest));
        let atoms = [
            (0., 0., 0., "C"),
            (0.78, 0.78, 0.78, "F"),
            (-1., -1., 1., "Cl"),
            (-1.12, 1.12, -1.12, "Br"),
            (1.23, -1.23, -1.23, "I"),
        ];
        let bonds =
            [2, 3, 4, 5].map(|i| format!("bond 1 {i} single aromatic=false rotatable=false"));
        let graph = stereo_member(&ws, "ref", &atoms, &bonds.each_ref().map(String::as_str));
        let pdbqt = fs::read_to_string(ws.0.join("members/ref/coordinates.pdbqt")).unwrap();
        for smiles in [
            "F[C@](Cl)(Br)I |a:1|",
            "F[C@](Cl)(Br)I |&1:1|",
            "F[C@](Cl)(Br)I|o1:1|",
            "FC(Cl)(Br)I |wU:1.1|",
            "F[C@SP1](Cl)(Br)I",
        ] {
            let remarks =
                format!("REMARK SMILES {smiles}\nREMARK SMILES IDX 1 2 2 1 3 3 4 4 5 5\n");
            ws.member("ref", &graph, &format!("{remarks}{pdbqt}"));
            reject(load_ligand_ensemble(&path), "unsupported");
        }
    }

    #[test]
    fn rejects_missing_or_inconsistent_stereo_source_maps() {
        let ws = Workspace::new();
        let rows = identity(&[1, 2, 3, 4, 5]);
        let manifest = request("ligand", &rows, &rows);
        let path = ws.file("ligand.fdensemble", &manifest);
        let singleton = ws.file("single.fdensemble", reference_only(&manifest));
        let atoms = [
            (0., 0., 0., "C"),
            (0.78, 0.78, 0.78, "F"),
            (-1., -1., 1., "Cl"),
            (-0.88, 0.88, -0.88, "C"),
            (-0.88, 0.88, -2.42, "C"),
        ];
        let bonds = [
            "bond 1 2 single aromatic=false rotatable=false",
            "bond 1 3 single aromatic=false rotatable=false",
            "bond 1 4 single aromatic=false rotatable=false",
            "bond 4 5 single aromatic=false rotatable=false",
        ];
        let graph = stereo_member(&ws, "ref", &atoms, &bonds);
        let pdbqt = fs::read_to_string(ws.0.join("members/ref/coordinates.pdbqt")).unwrap();
        let write_members = |pairs| {
            for id in ["ref", "alt"] {
                ws.member(
                    id,
                    &graph,
                    &format!("REMARK SMILES F[C@H](Cl)CC\n{pairs}{pdbqt}"),
                );
            }
        };
        write_members("REMARK SMILES IDX 1 2 2 1 3 3 4 4 5 5\n");
        assert_eq!(load_ligand_ensemble(&path).unwrap().members.len(), 2);
        for pairs in [
            "",
            "REMARK SMILES IDX 1 2 3 3 4 4 5 5\n",
            "REMARK SMILES IDX 1 2 2 1 3 3 4 4 6 5\n",
            "REMARK SMILES IDX 1 3 2 1 3 2 4 4 5 5\n",
            "REMARK SMILES IDX 1 2 2 1 3 3 4 5 5 4\n",
        ] {
            write_members(pairs);
            for request in [&singleton, &path] {
                reject(
                    load_ligand_ensemble(request),
                    "Meeko SMILES stereo declaration",
                );
            }
        }
    }

    #[test]
    fn rejects_impossible_ligand_bond_lengths_in_the_reference() {
        let ws = Workspace::new();
        let rows = identity(&[1, 2]);
        let manifest = request("ligand", &rows, &rows);
        let path = ws.file("ligand.fdensemble", &manifest);
        let singleton = ws.file("single.fdensemble", reference_only(&manifest));
        for length in [1.52, 3.0] {
            for id in ["ref", "alt"] {
                stereo_member(
                    &ws,
                    id,
                    &[(0., 0., 0., "C"), (length, 0., 0., "C")],
                    &["bond 1 2 single aromatic=false rotatable=false"],
                );
            }
            for request in [&singleton, &path] {
                if length == 1.52 {
                    assert!(load_ligand_ensemble(request).is_ok());
                } else {
                    reject(
                        load_ligand_ensemble(request),
                        "invalid covalent bond length",
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_twisted_double_bonds_with_unchanged_ez_sign() {
        let ws = Workspace::new();
        let rows = identity(&[1, 2, 3, 4]);
        let manifest = request("ligand", &rows, &rows);
        let path = ws.file("ligand.fdensemble", &manifest);
        let singleton = ws.file("single.fdensemble", reference_only(&manifest));
        let bonds = [
            "bond 1 2 double aromatic=false rotatable=false",
            "bond 1 3 single aromatic=false rotatable=false",
            "bond 2 4 single aromatic=false rotatable=false",
        ];
        let atoms = |degrees: f64| {
            let (sin, cos) = degrees.to_radians().sin_cos();
            [
                (0., 0., 0., "C"),
                (1.33, 0., 0., "C"),
                (-0.68, 1.18, 0., "F"),
                (2.2, 1.5 * cos, 1.5 * sin, "Cl"),
            ]
        };
        stereo_member(&ws, "ref", &atoms(0.), &bonds);
        stereo_member(&ws, "alt", &atoms(29.), &bonds);
        assert_eq!(load_ligand_ensemble(&path).unwrap().members.len(), 2);
        stereo_member(&ws, "alt", &atoms(31.), &bonds);
        reject(load_ligand_ensemble(&path), "double bond");
        stereo_member(&ws, "alt", &atoms(50.), &bonds);
        reject(load_ligand_ensemble(&path), "double bond");
        stereo_member(&ws, "ref", &atoms(50.), &bonds);
        reject(load_ligand_ensemble(&singleton), "double bond");
        reject(load_ligand_ensemble(&path), "double bond");
    }

    #[test]
    fn pinned_prepared_stereo_ligands_accept_rotated_pdbqt() {
        let ws = Workspace::new();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes");
        let axis = unit(Vec3::new(1., 2., 3.)).unwrap();
        let (sin, cos) = 0.713_f64.sin_cos();
        for name in ["1stp", "1hsg", "10gs", "3ptb"] {
            let folder = fixtures.join(name);
            let graph_path = folder.join("ligand.fdmol");
            let source = crate::load_prepared_molecule(&graph_path).unwrap();
            let graph = fs::read_to_string(graph_path).unwrap();
            let pdbqt = fs::read_to_string(folder.join("ligand.pdbqt")).unwrap();
            let rows = identity(&source.serial_to_index.keys().copied().collect::<Vec<_>>());
            let rotated = source.atoms.iter().fold(pdbqt.clone(), |pdbqt, atom| {
                let p = atom.raw.position_angstrom;
                let q = p * cos + axis.cross(p) * sin + axis * (axis.dot(p) * (1. - cos));
                xyz(&pdbqt, atom.raw.serial, q.x, q.y, q.z)
            });
            ws.member("ref", &graph, &pdbqt);
            ws.member("alt", &graph, &rotated);
            let path = ws.file("ligand.fdensemble", &request("ligand", &rows, &rows));
            let loaded =
                load_ligand_ensemble(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
            let [alt, original] = loaded.members.as_slice() else {
                panic!("{name}: expected two members")
            };
            assert_ne!(alt.pdbqt_sha256, original.pdbqt_sha256, "{name}");
            assert_eq!(
                original.pdbqt_sha256, source.provenance.input_sha256,
                "{name}"
            );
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
        assert_eq!(load_ligand_ensemble(&path).unwrap().members.len(), 2);
        let inverted = atoms.map(|(x, y, z, ad)| (x, y, -z, ad));
        let graph = stereo_member(&ws, "alt", &inverted, &bonds);
        let pdbqt = fs::read_to_string(ws.0.join("members/alt/coordinates.pdbqt")).unwrap();
        ws.member("alt", &format!("{graph}atom 3 isotope=2\n"), &pdbqt);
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
            (3.3, 0., 1.5, "Cl"),
        ];
        stereo_member(&ws, "ref", &atoms, &bonds);
        let rotated = atoms.map(|(x, y, z, ad)| (-y, x, z, ad));
        stereo_member(&ws, "alt", &rotated, &bonds);
        assert!(load_ligand_ensemble(&path).is_ok());
        let mut changed = atoms;
        changed[4].2 = -1.5;
        stereo_member(&ws, "alt", &changed, &bonds);
        reject(load_ligand_ensemble(&path), "member \"alt\"");
        changed[4] = (3.3, 1.5, 0., "Cl");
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
