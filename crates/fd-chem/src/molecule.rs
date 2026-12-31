//! Prepared molecules and the validated PDBQT plus manifest importer.
//!
//! A [`PreparedMolecule`] is produced only after identity, graph, torsion tree,
//! hydrogen and typing checks all pass. For PDBQT plus manifest inputs the
//! declared graph and hydrogen state are the external preparer's claim.

use crate::document::{
    parse_ligand_pdbqt, parse_receptor_pdbqt, PdbqtBranch, RawPdbqtLigand, RawPdbqtReceptor,
};
use crate::manifest::{
    parse_manifest, AtomMetadata, Manifest, ManifestError, PreparationProvenance,
};
use crate::sha256::{sha256, sha256_hex};
use crate::typing::{assign_xs_types, TypingError};
use crate::{Element, ParseError, RawPdbqtAtom, XsAtomType};
use fd_core::{EvalError, MolecularKinematics, TorsionJoint, Vec3};
use fd_scoring::{MolecularSystem, ScoringProfileId, SearchBox, VinaPairScorer, XsSiteTemplate};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Read};
use std::path::{Component, Path};
use std::sync::{Arc, Weak};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoleculeRole {
    Receptor,
    Ligand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HydrogenPolicy {
    /// Every hydrogen is declared as an explicit atom.
    ExplicitAll,
    /// Carbon-bound hydrogens are merged into their carbon by the external
    /// preparation; polar hydrogens are retained.
    UnitedNonpolarPolarRetained,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondSource {
    AuthoritativeGraph,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondOrder {
    Single,
    Double,
    Triple,
    Aromatic,
}

/// A covalent bond between indices into the atom array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bond {
    pub atom_a: usize,
    pub atom_b: usize,
    pub order: BondOrder,
    pub aromatic: bool,
    pub rotatable: bool,
}

/// One atom with retained input identity.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedAtom<Record = RawPdbqtAtom> {
    pub raw: Record,
    pub element: Element,
    pub formal_charge: Option<i8>,
    pub isotope: Option<u16>,
    /// As declared; `None` is not filled in from the graph.
    pub retained_parent_serial: Option<u32>,
    /// `None` only for `H`/`HD`, which are not ordinary XS pair sites.
    pub xs_type: Option<XsAtomType>,
    /// Connected component after removing rotatable bonds, numbered by the
    /// first atom of each component in input order.
    pub rigid_fragment: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedMolecule<Record = RawPdbqtAtom> {
    pub provenance: PreparationProvenance,
    /// Exact input atom order.
    pub atoms: Vec<PreparedAtom<Record>>,
    pub serial_to_index: BTreeMap<u32, usize>,
    pub remarks: Vec<String>,
    pub bonds: Vec<Bond>,
    pub branches: Vec<PdbqtBranch>,
    pub root_atom_indices: Vec<usize>,
    /// Number of pose torsions: `branches.len()`.
    pub active_torsion_count: usize,
    /// The PDBQT `TORSDOF`; `None` when the source has no such record.
    pub reported_torsdof: Option<usize>,
    /// `0.5 * sum atom_rotors(i)` over heavy atoms (specification section 6).
    pub vina_effective_torsions: f64,
    /// Pairs `(i, j)`, `i < j`, mapped to their shortest bond-path length 1..=3
    /// (1-2, 1-3 and 1-4). Fixed-distance pairs beyond that are not listed;
    /// see [`PreparedMolecule::is_excluded_intra_pair`].
    pub bonded_exclusions: BTreeMap<(usize, usize), u8>,
}

/// Coordinates of a retained source atom in the prepared reference frame.
pub trait PreparedAtomCoordinates {
    fn position_angstrom(&self) -> Vec3;
}

impl PreparedAtomCoordinates for RawPdbqtAtom {
    fn position_angstrom(&self) -> Vec3 {
        self.position_angstrom
    }
}

impl<Record: PreparedAtomCoordinates> PreparedMolecule<Record> {
    /// Ligand pose kinematics over all atoms in prepared order.
    ///
    /// The fixed anchor `c0` is the unweighted centroid of the **heavy** atoms
    /// of the root rigid fragment (`docs/search-and-pose-spec.md` section 2.1);
    /// root hydrogens do not shift it. An empty, out-of-range or duplicated
    /// root list, a root atom inside any moving subtree, and a root without a
    /// heavy atom are errors.
    pub fn to_kinematics(&self) -> Result<MolecularKinematics, PrepareError> {
        if self.provenance.role == MoleculeRole::Receptor {
            return Err(PrepareError::ReceptorKinematics);
        }
        let coords: Vec<_> = self
            .atoms
            .iter()
            .map(|a| a.raw.position_angstrom())
            .collect();
        let pivot = self.root_heavy_centroid()?;
        let joints = self
            .branches
            .iter()
            .map(|b| TorsionJoint {
                parent_atom: b.parent_atom_index,
                child_atom: b.child_atom_index,
                moving_atoms: b.subtree_atom_indices.clone(),
            })
            .collect();
        MolecularKinematics::new(coords, pivot, joints).map_err(PrepareError::Kinematics)
    }

    fn root_heavy_centroid(&self) -> Result<Vec3, PrepareError> {
        let invalid = |message| PrepareError::Kinematics(EvalError::InvalidInput(message));
        if self.root_atom_indices.is_empty() {
            return Err(invalid("ligand has no root atoms"));
        }
        let mut roots = BTreeSet::new();
        for &index in &self.root_atom_indices {
            if index >= self.atoms.len() {
                return Err(invalid("root atom index out of bounds"));
            }
            if !roots.insert(index) {
                return Err(invalid("duplicate root atom index"));
            }
        }
        if self
            .branches
            .iter()
            .any(|b| b.subtree_atom_indices.iter().any(|i| roots.contains(i)))
        {
            return Err(invalid("a root atom is in a moving branch subtree"));
        }
        let heavy: Vec<_> = roots
            .iter()
            .map(|&index| &self.atoms[index])
            .filter(|atom| atom.element != Element::H)
            .map(|atom| atom.raw.position_angstrom())
            .collect();
        if heavy.is_empty() {
            return Err(invalid("root fragment has no heavy atom"));
        }
        let sum = heavy.iter().fold(Vec3::ZERO, |sum, &x| sum + x);
        Ok(sum * (1.0 / heavy.len() as f64))
    }

    /// `(atom index, XS type)` of every XS-active atom in input order.
    /// Hydrogens have no ordinary XS pair site.
    pub fn to_scoring_sites(&self) -> Vec<(usize, XsAtomType)> {
        self.scoring_sites().collect()
    }

    fn scoring_sites(&self) -> impl Iterator<Item = (usize, XsAtomType)> + '_ {
        self.atoms
            .iter()
            .enumerate()
            .filter_map(|(index, atom)| atom.xs_type.map(|kind| (index, kind)))
    }

    fn pack_scoring_sites<T>(
        &self,
        mut pack: impl FnMut(usize, XsAtomType) -> Result<T, EvalError>,
    ) -> Result<Vec<T>, PrepareError> {
        // Count only active sites so the final vector needs no growth or temporary index list.
        let mut sites = Vec::with_capacity(self.scoring_sites().count());
        for (index, kind) in self.scoring_sites() {
            sites.push(pack(index, kind).map_err(PrepareError::Scoring)?);
        }
        Ok(sites)
    }

    /// Whether the torsion topology keeps the distance between two atoms
    /// constant. A branch can change it only if it moves exactly one of them
    /// and neither atom lies on its parent-child axis. Accidental geometric
    /// invariance, such as an atom collinear with an axis, is not detected.
    pub fn is_fixed_distance_pair(&self, i: usize, j: usize) -> bool {
        !self.branches.iter().any(|branch| {
            let moves = |atom| branch.subtree_atom_indices.contains(&atom);
            let on_axis =
                |atom| atom == branch.parent_atom_index || atom == branch.child_atom_index;
            moves(i) != moves(j) && !on_axis(i) && !on_axis(j)
        })
    }

    /// Whether an intramolecular pair is left out of the objective: 1-2, 1-3
    /// and 1-4 pairs, pairs within one rigid fragment, and pairs at a fixed
    /// distance through torsion-axis atoms.
    pub fn is_excluded_intra_pair(&self, i: usize, j: usize) -> bool {
        i == j
            || self.bonded_exclusions.contains_key(&ordered(i, j))
            || self.atoms[i].rigid_fragment == self.atoms[j].rigid_fragment
            || self.is_fixed_distance_pair(i, j)
    }
}

/// Build the scoring system of a rigid receptor and one flexible ligand from
/// their prepared chemistry under the Vina profile. Coordinates are the
/// prepared input coordinates.
pub fn build_molecular_system(
    receptor: &PreparedMolecule<impl PreparedAtomCoordinates>,
    ligand: &PreparedMolecule<impl PreparedAtomCoordinates>,
    search_box: SearchBox,
    scorer: VinaPairScorer,
) -> Result<MolecularSystem, PrepareError> {
    build_molecular_system_with_profile(
        receptor,
        ligand,
        search_box,
        scorer,
        ScoringProfileId::Vina,
    )
}

/// [`build_molecular_system`] under `profile`: every site template carries the
/// profile's radius. A non-Vina profile pins its weights, so `scorer` must be
/// [`VinaPairScorer::for_profile`]`(profile)`; other weights are rejected
/// rather than mixed with that profile's radii and shapes.
pub fn build_molecular_system_with_profile(
    receptor: &PreparedMolecule<impl PreparedAtomCoordinates>,
    ligand: &PreparedMolecule<impl PreparedAtomCoordinates>,
    search_box: SearchBox,
    scorer: VinaPairScorer,
    profile: ScoringProfileId,
) -> Result<MolecularSystem, PrepareError> {
    for (actual, expected) in [
        (receptor.provenance.role, MoleculeRole::Receptor),
        (ligand.provenance.role, MoleculeRole::Ligand),
    ] {
        if actual != expected {
            return Err(PrepareError::RoleMismatch { expected });
        }
    }
    if scorer.profile() != profile {
        return Err(PrepareError::Scoring(EvalError::InvalidInput(
            "scorer profile does not match the requested profile",
        )));
    }
    let receptor_sites = receptor.pack_scoring_sites(|index, kind| {
        Ok((
            receptor.atoms[index].raw.position_angstrom(),
            scoring_template(index, kind, profile)?,
        ))
    })?;
    let ligand_sites =
        ligand.pack_scoring_sites(|index, kind| scoring_template(index, kind, profile))?;
    let mut intra_pairs = Vec::new();
    for a in 0..ligand_sites.len() {
        for b in a + 1..ligand_sites.len() {
            if !ligand
                .is_excluded_intra_pair(ligand_sites[a].atom_index, ligand_sites[b].atom_index)
            {
                intra_pairs.push((a, b));
            }
        }
    }
    let system = MolecularSystem {
        receptor_sites,
        ligand_sites,
        intra_pairs,
        kinematics: ligand.to_kinematics()?,
        scorer,
        search_box,
    };
    system.validate().map_err(PrepareError::Scoring)?;
    Ok(system)
}

fn scoring_template(
    atom_index: usize,
    kind: XsAtomType,
    profile: ScoringProfileId,
) -> Result<XsSiteTemplate, EvalError> {
    // `XsAtomType` is declared in the order of `XsAtomType::ALL`.
    XsSiteTemplate::from_type_id_with_profile(atom_index, kind as u8, profile)
}

/// Why a manifest and PDBQT could not become a prepared molecule.
#[derive(Debug)]
pub enum PrepareError {
    Io {
        path: String,
        error: std::io::Error,
    },
    Manifest(ManifestError),
    Pdbqt(ParseError),
    Typing(TypingError),
    ReceptorKinematics,
    Kinematics(EvalError),
    /// A scoring system was given a molecule in the wrong role.
    RoleMismatch {
        expected: MoleculeRole,
    },
    Scoring(EvalError),
    MissingPdbqtPath,
    /// The `pdbqt` path is absolute or contains `..`.
    UnsafePdbqtPath(String),
    HashMismatch {
        declared: String,
        computed: String,
    },
    UnknownSerial(u32),
    SelfBond(u32),
    DuplicateBond(u32, u32),
    /// Bond order, aromatic and rotatable flags contradict each other.
    InconsistentBond(u32, u32),
    ReceptorRotatableBond(u32, u32),
    BranchWithoutBond {
        parent_serial: u32,
        child_serial: u32,
    },
    BranchBondNotRotatable {
        parent_serial: u32,
        child_serial: u32,
    },
    RotatableBondWithoutBranch(u32, u32),
    DisconnectedLigand {
        serial: u32,
    },
    /// Another bond path joins the moving atoms to the branch parent.
    UnsupportedCyclicTorsion {
        parent_serial: u32,
        child_serial: u32,
    },
    /// The graph component beyond a branch edge differs from the PDBQT subtree.
    BranchSubtreeMismatch {
        parent_serial: u32,
        child_serial: u32,
    },
    /// A hydrogen does not have exactly one bond, to a non-hydrogen atom.
    InvalidHydrogenBonding {
        serial: u32,
    },
    /// A carbon-bound hydrogen contradicts the united-nonpolar policy.
    HydrogenPolicyViolation {
        serial: u32,
    },
    /// `retained_parent` is on a non-hydrogen or is not its bonded heavy atom.
    InvalidRetainedParent {
        serial: u32,
        parent_serial: u32,
    },
    ResourceLimit(&'static str),
    /// A bounded read did not match its pinned length or SHA-256. `field` is
    /// `"length"` or `"sha256"`.
    PinMismatch {
        path: String,
        field: &'static str,
    },
}

impl fmt::Display for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, error } => write!(f, "cannot read {path}: {error}"),
            Self::Manifest(error) => error.fmt(f),
            Self::Pdbqt(error) => error.fmt(f),
            Self::Typing(error) => error.fmt(f),
            Self::ReceptorKinematics => f.write_str("receptors have no ligand pose kinematics"),
            Self::Kinematics(error) => write!(f, "invalid kinematics: {error}"),
            Self::RoleMismatch { expected } => write!(
                f,
                "scoring needs a prepared {} here",
                match expected {
                    MoleculeRole::Receptor => "receptor",
                    MoleculeRole::Ligand => "ligand",
                }
            ),
            Self::Scoring(error) => write!(f, "invalid scoring system: {error}"),
            Self::MissingPdbqtPath => f.write_str("manifest has no 'pdbqt' path"),
            Self::UnsafePdbqtPath(path) => write!(
                f,
                "pdbqt path {path:?} must be relative to the manifest directory without '..'"
            ),
            Self::HashMismatch { declared, computed } => write!(
                f,
                "input_sha256 mismatch: manifest declares {declared}, PDBQT is {computed}"
            ),
            Self::UnknownSerial(serial) => {
                write!(f, "manifest refers to unknown atom serial {serial}")
            }
            Self::SelfBond(serial) => write!(f, "self-bond on serial {serial}"),
            Self::DuplicateBond(a, b) => write!(f, "duplicate bond between serials {a} and {b}"),
            Self::InconsistentBond(a, b) => write!(
                f,
                "bond {a}-{b}: aromatic order requires aromatic=true, and a rotatable bond \
                 must be non-aromatic single"
            ),
            Self::ReceptorRotatableBond(a, b) => write!(
                f,
                "bond {a}-{b} is rotatable; flexible receptors are unsupported"
            ),
            Self::BranchWithoutBond {
                parent_serial,
                child_serial,
            } => write!(
                f,
                "BRANCH {parent_serial} {child_serial} has no bond in the authoritative graph"
            ),
            Self::BranchBondNotRotatable {
                parent_serial,
                child_serial,
            } => write!(
                f,
                "BRANCH {parent_serial} {child_serial} bond is not marked rotatable"
            ),
            Self::RotatableBondWithoutBranch(a, b) => {
                write!(f, "rotatable bond {a}-{b} has no PDBQT BRANCH")
            }
            Self::DisconnectedLigand { serial } => write!(
                f,
                "ligand graph is disconnected: serial {serial} is unreachable from the first atom"
            ),
            Self::UnsupportedCyclicTorsion {
                parent_serial,
                child_serial,
            } => write!(
                f,
                "UnsupportedCyclicTorsion: a ring closure crosses BRANCH {parent_serial} \
                 {child_serial}"
            ),
            Self::BranchSubtreeMismatch {
                parent_serial,
                child_serial,
            } => write!(
                f,
                "BRANCH {parent_serial} {child_serial} subtree disagrees with the bond graph"
            ),
            Self::InvalidHydrogenBonding { serial } => write!(
                f,
                "hydrogen serial {serial} must have exactly one bond, to a non-hydrogen atom"
            ),
            Self::HydrogenPolicyViolation { serial } => write!(
                f,
                "carbon-bound hydrogen serial {serial} contradicts \
                 united-nonpolar-polar-retained"
            ),
            Self::InvalidRetainedParent {
                serial,
                parent_serial,
            } => write!(
                f,
                "retained_parent {parent_serial} is not the bonded heavy parent of hydrogen \
                 serial {serial}"
            ),
            Self::ResourceLimit(limit) => write!(f, "prepared snapshot exceeds {limit}"),
            Self::PinMismatch { path, field } => {
                write!(f, "{path}: {field} differs from the pinned input identity")
            }
        }
    }
}

impl std::error::Error for PrepareError {}

impl From<ManifestError> for PrepareError {
    fn from(error: ManifestError) -> Self {
        Self::Manifest(error)
    }
}

impl From<ParseError> for PrepareError {
    fn from(error: ParseError) -> Self {
        Self::Pdbqt(error)
    }
}

impl From<TypingError> for PrepareError {
    fn from(error: TypingError) -> Self {
        Self::Typing(error)
    }
}

/// Read a `.fdmol` file and the PDBQT it names relative to its directory.
/// The path check is lexical; symbolic links are followed.
pub fn load_prepared_molecule(manifest_path: &Path) -> Result<PreparedMolecule, PrepareError> {
    Ok(load_prepared_files(manifest_path)?.molecule)
}

/// Read and parse the same input bytes that a result archive will persist.
pub fn load_prepared_files(manifest_path: &Path) -> Result<PreparedSnapshot, PrepareError> {
    let (manifest, manifest_bytes, pdbqt_bytes) = read_inputs(manifest_path)?;
    Ok(PreparedSnapshot {
        molecule: prepare_from_bytes(manifest, &pdbqt_bytes, None)?,
        manifest_bytes,
        pdbqt_bytes,
    })
}

/// Expected identity of one input file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedFile {
    /// Exact length in bytes.
    pub len: u64,
    pub sha256: [u8; 32],
}

/// Expected identity of a `.fdmol` manifest and its companion PDBQT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedPreparedFiles {
    pub manifest: PinnedFile,
    pub pdbqt: PinnedFile,
}

/// Worker-local, non-owning reuse for overlapping prepared tasks. Neither a
/// pathname nor the declared digest alone establishes the content identity.
#[derive(Default)]
pub struct PreparedFileReuse {
    manifest_hash: String,
    companion: String,
    previous: Weak<PreparedMolecule>,
}

impl PreparedFileReuse {
    /// Re-read both inputs on every call. Only skip chemistry preparation when
    /// the previous validated molecule is still owned by another live task.
    pub fn load(&mut self, path: &Path) -> Result<(Arc<PreparedMolecule>, Vec<u8>), PrepareError> {
        self.load_with(path, None)
    }

    /// [`Self::load`] restricted to the pinned file contents. Each call reads
    /// at most `len + 1` bytes of each file, even if it grows during the read,
    /// and checks length and SHA-256 before that file is parsed. Both files
    /// must be regular files; symbolic links are followed as in [`Self::load`].
    /// The two reads are not one transaction, and the role is not checked.
    pub fn load_pinned(
        &mut self,
        path: &Path,
        pins: &PinnedPreparedFiles,
    ) -> Result<(Arc<PreparedMolecule>, Vec<u8>), PrepareError> {
        self.load_with(path, Some(pins))
    }

    fn load_with(
        &mut self,
        path: &Path,
        pins: Option<&PinnedPreparedFiles>,
    ) -> Result<(Arc<PreparedMolecule>, Vec<u8>), PrepareError> {
        let manifest_pin = pins.map(|pins| &pins.manifest);
        let pdbqt_pin = pins.map(|pins| &pins.pdbqt);
        let text = read_manifest_text(path, manifest_pin)?;
        let digest = sha256_hex(text.as_bytes());
        let (manifest, bytes) = if let Some(molecule) = self
            .previous
            .upgrade()
            .filter(|_| self.manifest_hash == digest)
        {
            // Only the relative name is reusable. Resolve it at the current
            // path and verify the bytes even when the manifest is identical.
            let bytes = read_companion(path, &self.companion, pdbqt_pin)?;
            if molecule.provenance.input_sha256 == sha256_hex(&bytes) {
                return Ok((molecule, text.into_bytes()));
            }
            (parse_manifest(&text)?, bytes)
        } else {
            parse_inputs(path, &text, pdbqt_pin)?
        };
        let companion = manifest
            .pdbqt_path
            .clone()
            .ok_or(PrepareError::MissingPdbqtPath)?;
        let molecule = Arc::new(prepare_from_bytes(manifest, &bytes, None)?);
        self.previous = Arc::downgrade(&molecule);
        self.manifest_hash = digest;
        self.companion = companion;
        Ok((molecule, text.into_bytes()))
    }
}

fn read_inputs(manifest_path: &Path) -> Result<(Manifest, Vec<u8>, Vec<u8>), PrepareError> {
    let text = read_manifest_text(manifest_path, None)?;
    let (manifest, bytes) = parse_inputs(manifest_path, &text, None)?;
    Ok((manifest, text.into_bytes(), bytes))
}

fn read_manifest_text(path: &Path, pin: Option<&PinnedFile>) -> Result<String, PrepareError> {
    let io_error = |error| PrepareError::Io {
        path: path.display().to_string(),
        error,
    };
    match pin {
        None => fs::read_to_string(path).map_err(io_error),
        // Non-UTF-8 is an `InvalidData` I/O error, as from `read_to_string`.
        Some(pin) => String::from_utf8(read_pinned(path, pin)?)
            .map_err(|error| io_error(io::Error::new(io::ErrorKind::InvalidData, error))),
    }
}

/// Read one regular file of exactly the pinned identity, never requesting more
/// than `len + 1` bytes. Nothing is preallocated from the pinned length.
fn read_pinned(path: &Path, pin: &PinnedFile) -> Result<Vec<u8>, PrepareError> {
    let io_error = |error| PrepareError::Io {
        path: path.display().to_string(),
        error,
    };
    let mismatch = |field| PrepareError::PinMismatch {
        path: path.display().to_string(),
        field,
    };
    let cap = pin
        .len
        .checked_add(1)
        .ok_or(PrepareError::ResourceLimit("pinned input length"))?;
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Opening a FIFO must not block before its type can be rejected.
        const O_NONBLOCK: i32 = 0x800;
        options.custom_flags(O_NONBLOCK);
    }
    let file = options.open(path).map_err(io_error)?;
    if !file.metadata().map_err(io_error)?.is_file() {
        return Err(io_error(io::Error::new(
            io::ErrorKind::InvalidData,
            "pinned input is not a regular file",
        )));
    }
    let mut bytes = Vec::new();
    file.take(cap).read_to_end(&mut bytes).map_err(io_error)?;
    if bytes.len() as u64 != pin.len {
        return Err(mismatch("length"));
    }
    if sha256(&bytes) != pin.sha256 {
        return Err(mismatch("sha256"));
    }
    Ok(bytes)
}

fn parse_inputs(
    manifest_path: &Path,
    text: &str,
    pin: Option<&PinnedFile>,
) -> Result<(Manifest, Vec<u8>), PrepareError> {
    let manifest = parse_manifest(text)?;
    let relative = manifest
        .pdbqt_path
        .as_deref()
        .ok_or(PrepareError::MissingPdbqtPath)?;
    let bytes = read_companion(manifest_path, relative, pin)?;
    Ok((manifest, bytes))
}

fn read_companion(
    manifest_path: &Path,
    relative: &str,
    pin: Option<&PinnedFile>,
) -> Result<Vec<u8>, PrepareError> {
    let safe = Path::new(relative)
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir));
    if !safe {
        return Err(PrepareError::UnsafePdbqtPath(relative.to_owned()));
    }
    let pdbqt_path = manifest_path
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .join(relative);
    match pin {
        Some(pin) => read_pinned(&pdbqt_path, pin),
        None => fs::read(&pdbqt_path).map_err(|error| PrepareError::Io {
            path: pdbqt_path.display().to_string(),
            error,
        }),
    }
}

/// Prepare from in-memory manifest and PDBQT text. A `pdbqt` path in the
/// manifest, if any, is not read.
pub fn prepare_molecule(
    manifest_text: &str,
    pdbqt_text: &str,
) -> Result<PreparedMolecule, PrepareError> {
    prepare_from_bytes(parse_manifest(manifest_text)?, pdbqt_text.as_bytes(), None)
}

/// Prepare an archived manifest/template pair while limiting derived 1–2 to
/// 1–4 exclusions. Callers also bound source sizes and torsion-tree storage.
pub fn prepare_molecule_bounded(
    manifest_text: &str,
    pdbqt_text: &str,
    max_exclusions: usize,
) -> Result<PreparedMolecule, PrepareError> {
    prepare_from_bytes(
        parse_manifest(manifest_text)?,
        pdbqt_text.as_bytes(),
        Some(max_exclusions),
    )
}

/// The ensemble supplies credits before parsing, including a limit for the
/// derived bonded exclusions, whose count does not scale with file size alone.
pub(crate) struct SnapshotLimits {
    pub atoms: usize,
    pub branches: usize,
    pub manifest_bytes: usize,
    pub pdbqt_bytes: usize,
    pub total_bytes: usize,
    pub exclusions: usize,
    pub remark_count: usize,
    pub remark_bytes: usize,
}

#[derive(Debug)]
pub struct PreparedSnapshot {
    pub molecule: PreparedMolecule,
    pub manifest_bytes: Vec<u8>,
    pub pdbqt_bytes: Vec<u8>,
}

pub(crate) fn load_prepared_snapshot(
    root: &Path,
    relative: &Path,
    limits: &SnapshotLimits,
) -> Result<PreparedSnapshot, PrepareError> {
    let manifest_bytes = read_snapshot_file(
        root,
        relative,
        limits.manifest_bytes.min(limits.total_bytes),
    )?;
    parse_snapshot(manifest_bytes, limits, |pdbqt, limit| {
        read_snapshot_file(root, &relative.with_file_name(pdbqt), limit)
    })
}

pub(crate) fn parse_snapshot(
    manifest_bytes: Vec<u8>,
    limits: &SnapshotLimits,
    read_pdbqt: impl FnOnce(&Path, usize) -> Result<Vec<u8>, PrepareError>,
) -> Result<PreparedSnapshot, PrepareError> {
    if manifest_bytes.len() > limits.manifest_bytes.min(limits.total_bytes) {
        return Err(PrepareError::ResourceLimit("manifest bytes"));
    }
    let manifest_text = std::str::from_utf8(&manifest_bytes).map_err(|_| ParseError::NonAscii)?;
    let bond_limit = limits
        .atoms
        .checked_mul(4)
        .ok_or(PrepareError::ResourceLimit("fdmol bond count"))?;
    let mut atom_metadata = 0;
    let mut bonds = 0;
    for line in manifest_text.lines() {
        match line.trim_start().split(' ').next() {
            Some("atom") => atom_metadata += 1,
            Some("bond") => bonds += 1,
            _ => {}
        }
        if atom_metadata > limits.atoms || bonds > bond_limit {
            return Err(PrepareError::ResourceLimit(
                "fdmol atom metadata or bond count",
            ));
        }
    }
    let manifest = parse_manifest(manifest_text)?;
    let pdbqt = manifest
        .pdbqt_path
        .as_deref()
        .ok_or(PrepareError::MissingPdbqtPath)?;
    let pdbqt = Path::new(pdbqt);
    if !safe_snapshot_path(pdbqt) {
        return Err(PrepareError::UnsafePdbqtPath(pdbqt.display().to_string()));
    }
    let limit = limits
        .pdbqt_bytes
        .min(limits.total_bytes - manifest_bytes.len());
    let pdbqt_bytes = read_pdbqt(pdbqt, limit)?;
    if pdbqt_bytes.len() > limit {
        return Err(PrepareError::ResourceLimit("PDBQT bytes"));
    }
    let pdbqt_text = std::str::from_utf8(&pdbqt_bytes).map_err(|_| ParseError::NonAscii)?;
    let mut atoms = 0;
    let mut branches = 0;
    let mut remark_count = 0;
    let mut remark_bytes = 0;
    for line in pdbqt_text.lines() {
        if line.starts_with("ATOM") || line.starts_with("HETATM") {
            atoms += 1;
        }
        match line.split_ascii_whitespace().next() {
            Some("BRANCH") => branches += 1,
            Some("REMARK") => {
                // Match the document readers, including indented records.
                remark_count += 1;
                remark_bytes += line.len();
                if remark_count > limits.remark_count {
                    return Err(PrepareError::ResourceLimit("PDBQT REMARK count limit"));
                }
                if remark_bytes > limits.remark_bytes {
                    return Err(PrepareError::ResourceLimit("PDBQT REMARK text byte limit"));
                }
            }
            _ => {}
        }
        if atoms > limits.atoms || branches > limits.branches {
            return Err(PrepareError::ResourceLimit(
                "PDBQT atom or active branch count",
            ));
        }
    }
    let molecule = prepare_from_bytes(manifest, &pdbqt_bytes, Some(limits.exclusions))?;
    Ok(PreparedSnapshot {
        molecule,
        manifest_bytes,
        pdbqt_bytes,
    })
}

fn safe_snapshot_path(relative: &Path) -> bool {
    relative.to_str().is_some_and(|path| {
        !path.is_empty()
            && path.is_ascii()
            && !path
                .bytes()
                .any(|b| b.is_ascii_control() || matches!(b, b'\\' | b':'))
            && path.split('/').all(|part| !matches!(part, "" | "." | ".."))
            && relative
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
    })
}

/// Open one regular file under a canonical root, without following symlinks.
/// This path-based check assumes the caller keeps the input tree stable
/// throughout the load. It does not pin the root directory's identity or
/// provide a transactional snapshot of concurrently modified files.
/// Linux also verifies the opened descriptor's location and uses a nonblocking
/// no-follow open to handle a final path swapped after the initial stat.
/// Elsewhere an open racing with replacement by a special file can block
/// before the descriptor's type is checked.
pub fn open_snapshot_file(root: &Path, relative: &Path) -> Result<fs::File, PrepareError> {
    let path = root.join(relative);
    let io_error = |error| PrepareError::Io {
        path: path.display().to_string(),
        error,
    };
    let unsafe_path = || {
        io_error(io::Error::new(
            io::ErrorKind::InvalidInput,
            "snapshot requires a regular file under the manifest directory without symlinks",
        ))
    };
    if !safe_snapshot_path(relative) {
        return Err(unsafe_path());
    }
    let mut current = root.to_path_buf();
    let mut parts = relative.components().peekable();
    while let Some(part) = parts.next() {
        current.push(part);
        let kind = fs::symlink_metadata(&current)
            .map_err(io_error)?
            .file_type();
        let valid = if parts.peek().is_some() {
            kind.is_dir()
        } else {
            kind.is_file()
        };
        if !valid {
            return Err(unsafe_path());
        }
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_NOFOLLOW differs between ARM and the supported x86 Linux targets.
        #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
        const O_NOFOLLOW: i32 = 0x8000;
        #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
        const O_NOFOLLOW: i32 = 0x20000;
        const O_NONBLOCK: i32 = 0x800;
        options.custom_flags(O_NOFOLLOW | O_NONBLOCK);
    }
    let file = options.open(&path).map_err(io_error)?;
    let meta = file.metadata().map_err(io_error)?;
    if !meta.is_file() || path.canonicalize().map_err(io_error)? != path {
        return Err(unsafe_path());
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let target =
            fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).map_err(io_error)?;
        if target != path {
            return Err(unsafe_path());
        }
    }
    Ok(file)
}

/// Read a bounded file using the containment checks of [`open_snapshot_file`].
pub fn read_snapshot_file(
    root: &Path,
    relative: &Path,
    limit: usize,
) -> Result<Vec<u8>, PrepareError> {
    let file = open_snapshot_file(root, relative)?;
    let io_error = |error| PrepareError::Io {
        path: root.join(relative).display().to_string(),
        error,
    };
    let meta = file.metadata().map_err(io_error)?;
    let byte_limit = || {
        io_error(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("snapshot exceeds its remaining or per-file limit of {limit} bytes"),
        ))
    };
    if meta.len() > limit as u64 {
        return Err(byte_limit());
    }
    let mut bytes = Vec::new();
    file.take((limit as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() > limit {
        return Err(byte_limit());
    }
    if bytes.split(|&b| b == b'\n').any(|line| line.len() > 4096) {
        return Err(io_error(io::Error::new(
            io::ErrorKind::InvalidData,
            "snapshot line exceeds 4096 bytes",
        )));
    }
    Ok(bytes)
}

fn prepare_from_bytes(
    manifest: Manifest,
    bytes: &[u8],
    max_exclusions: Option<usize>,
) -> Result<PreparedMolecule, PrepareError> {
    let computed = sha256_hex(bytes);
    if let Some(declared) = &manifest.declared_sha256 {
        if *declared != computed {
            return Err(PrepareError::HashMismatch {
                declared: declared.clone(),
                computed,
            });
        }
    }
    let text = std::str::from_utf8(bytes).map_err(|_| ParseError::NonAscii)?;
    let mut provenance = manifest.provenance;
    provenance.input_sha256 = computed;
    let role = provenance.role;
    let (raw_atoms, serial_to_index, remarks, branches, reported_torsdof, root_atom_indices) =
        match role {
            MoleculeRole::Receptor => {
                let RawPdbqtReceptor {
                    atoms,
                    serial_to_index,
                    remarks,
                } = parse_receptor_pdbqt(text)?;
                (
                    atoms,
                    serial_to_index,
                    remarks,
                    Vec::new(),
                    None,
                    Vec::new(),
                )
            }
            MoleculeRole::Ligand => {
                let RawPdbqtLigand {
                    atoms,
                    serial_to_index,
                    remarks,
                    branches,
                    torsdof,
                    root_atom_indices,
                } = parse_ligand_pdbqt(text)?;
                (
                    atoms,
                    serial_to_index,
                    remarks,
                    branches,
                    Some(torsdof),
                    root_atom_indices,
                )
            }
        };

    let index_of = |serial: u32| {
        serial_to_index
            .get(&serial)
            .copied()
            .ok_or(PrepareError::UnknownSerial(serial))
    };
    let mut bonds = Vec::with_capacity(manifest.bonds.len());
    let mut bond_by_pair = BTreeMap::new();
    let mut adjacency = vec![Vec::new(); raw_atoms.len()];
    for declared in &manifest.bonds {
        let (serial_a, serial_b) = (declared.serial_a, declared.serial_b);
        let atom_a = index_of(serial_a)?;
        let atom_b = index_of(serial_b)?;
        if atom_a == atom_b {
            return Err(PrepareError::SelfBond(serial_a));
        }
        if bond_by_pair
            .insert(ordered(atom_a, atom_b), declared.rotatable)
            .is_some()
        {
            return Err(PrepareError::DuplicateBond(serial_a, serial_b));
        }
        let missing_aromatic = declared.order == BondOrder::Aromatic && !declared.aromatic;
        let bad_rotor =
            declared.rotatable && (declared.order != BondOrder::Single || declared.aromatic);
        if missing_aromatic || bad_rotor {
            return Err(PrepareError::InconsistentBond(serial_a, serial_b));
        }
        if declared.rotatable && role == MoleculeRole::Receptor {
            return Err(PrepareError::ReceptorRotatableBond(serial_a, serial_b));
        }
        adjacency[atom_a].push(atom_b);
        adjacency[atom_b].push(atom_a);
        bonds.push(Bond {
            atom_a,
            atom_b,
            order: declared.order,
            aromatic: declared.aromatic,
            rotatable: declared.rotatable,
        });
    }
    for &serial in manifest.atom_metadata.keys() {
        index_of(serial)?;
    }

    // Unknown connectivity or hydrogen state stops here, before any check that
    // would otherwise read an empty graph as complete.
    let ad_types: Vec<_> = raw_atoms.iter().map(|atom| atom.ad_type).collect();
    let xs_types = assign_xs_types(
        &ad_types,
        &bonds,
        provenance.bond_source,
        provenance.hydrogen_policy,
    )?;

    check_torsion_tree(
        |index| raw_atoms[index].serial,
        &adjacency,
        &bonds,
        &bond_by_pair,
        &branches,
        role,
    )?;

    let element = |index: usize| raw_atoms[index].ad_type.element();
    for (index, atom) in raw_atoms.iter().enumerate() {
        let metadata = manifest
            .atom_metadata
            .get(&atom.serial)
            .copied()
            .unwrap_or_default();
        let parent = match adjacency[index][..] {
            [parent] if element(parent) != Element::H => Some(parent),
            _ => None,
        };
        // The raw parser recognizes these labels, but only a tagged receptor
        // with an explicit, isolated ion (or a bonded receptor HETATM Co under
        // explicit Vina-only cofactor-unassigned-v1 provenance) can use the
        // generic Vina metal type.
        if let Some(q) = element(index).ion02_charge() {
            let bonded_cofactor_co = element(index) == Element::Co
                && !adjacency[index].is_empty()
                && role == MoleculeRole::Receptor
                && atom.record_kind == crate::RecordKind::Hetatm
                && matches!(metadata.formal_charge, None | Some(1..=3))
                && atom.partial_charge == 0.0
                && crate::ad4::has_full_cofactor_unassigned_provenance(
                    &remarks,
                    &provenance.preparation_options,
                );
            if !bonded_cofactor_co
                && (role != MoleculeRole::Receptor
                    || atom.record_kind != crate::RecordKind::Hetatm
                    || !adjacency[index].is_empty()
                    || !provenance.preparation_options.starts_with("pb2-308-ion02 ")
                    || metadata.formal_charge != Some(q)
                    || atom.partial_charge != f64::from(q))
            {
                return Err(PrepareError::Scoring(EvalError::InvalidInput(
                    "ion02 requires a declared, disconnected, charge-matched receptor HETATM ion (or bonded receptor HETATM Co with explicit cofactor-unassigned-v1 provenance)",
                )));
            }
        }
        if element(index) == Element::Ni {
            let bonded_cofactor_ni = !adjacency[index].is_empty()
                && role == MoleculeRole::Receptor
                && atom.record_kind == crate::RecordKind::Hetatm
                && matches!(metadata.formal_charge, None | Some(1..=3))
                && atom.partial_charge == 0.0
                && crate::ad4::has_full_cofactor_unassigned_provenance(
                    &remarks,
                    &provenance.preparation_options,
                );
            if !bonded_cofactor_ni {
                return Err(PrepareError::Scoring(EvalError::InvalidInput(
                    "Ni requires a bonded receptor HETATM cofactor with explicit cofactor-unassigned-v1 provenance",
                )));
            }
        }
        if element(index) == Element::Se {
            let valid_se = role == MoleculeRole::Receptor
                && atom.partial_charge.is_finite()
                && matches!(metadata.formal_charge, None | Some(0))
                && crate::ad4::has_full_vina_se_provenance(
                    &remarks,
                    &provenance.preparation_options,
                );
            if !valid_se {
                return Err(PrepareError::Scoring(EvalError::InvalidInput(
                    "Se requires a neutral receptor atom with explicit vina-se-v1 provenance",
                )));
            }
        }
        // Mo is NOT in AutoDock Vina 1.2.7 upstream; experimental-mo-metd-v1
        // is an opt-in Vina-only spherical Met_D approximation with no Mo
        // coordination or electrostatics model.
        if element(index) == Element::Mo {
            let valid_mo = !adjacency[index].is_empty()
                && role == MoleculeRole::Receptor
                && atom.record_kind == crate::RecordKind::Hetatm
                && matches!(metadata.formal_charge, None | Some(0..=6))
                && atom.partial_charge == 0.0
                && crate::ad4::has_full_experimental_mo_provenance(
                    &remarks,
                    &provenance.preparation_options,
                );
            if !valid_mo {
                return Err(PrepareError::Scoring(EvalError::InvalidInput(
                    "Mo requires a bonded receptor HETATM cofactor with explicit experimental-mo-metd-v1 provenance (opt-in Vina-only spherical Met_D approximation; no Mo coordination/electrostatics model)",
                )));
            }
        }
        let is_hydrogen = element(index) == Element::H;
        if is_hydrogen {
            let parent = parent.ok_or(PrepareError::InvalidHydrogenBonding {
                serial: atom.serial,
            })?;
            if provenance.hydrogen_policy == HydrogenPolicy::UnitedNonpolarPolarRetained
                && element(parent) == Element::C
            {
                return Err(PrepareError::HydrogenPolicyViolation {
                    serial: atom.serial,
                });
            }
        }
        if let Some(declared) = metadata.retained_parent_serial {
            if !is_hydrogen || parent.map(|index| raw_atoms[index].serial) != Some(declared) {
                return Err(PrepareError::InvalidRetainedParent {
                    serial: atom.serial,
                    parent_serial: declared,
                });
            }
        }
    }

    let vina_effective_torsions = effective_torsions(
        |index| element(index) != Element::H,
        &adjacency,
        &bond_by_pair,
    );
    let fragments = rigid_fragments(&adjacency, &bond_by_pair);
    let bonded_exclusions = bonded_exclusions(&adjacency, max_exclusions)?;
    let atoms = raw_atoms
        .into_iter()
        .zip(xs_types)
        .zip(fragments)
        .map(|((raw, xs_type), rigid_fragment)| {
            let AtomMetadata {
                formal_charge,
                isotope,
                retained_parent_serial,
            } = manifest
                .atom_metadata
                .get(&raw.serial)
                .copied()
                .unwrap_or_default();
            PreparedAtom {
                element: raw.ad_type.element(),
                raw,
                formal_charge,
                isotope,
                retained_parent_serial,
                xs_type,
                rigid_fragment,
            }
        })
        .collect();

    Ok(PreparedMolecule {
        provenance,
        root_atom_indices,
        atoms,
        serial_to_index,
        remarks,
        bonds,
        active_torsion_count: branches.len(),
        branches,
        reported_torsdof,
        vina_effective_torsions,
        bonded_exclusions,
    })
}

pub(crate) fn ordered(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

/// Atoms reachable from `start` along edges accepted by `allow`.
fn reachable(
    adjacency: &[Vec<usize>],
    start: usize,
    allow: impl Fn(usize, usize) -> bool,
) -> BTreeSet<usize> {
    let mut seen = BTreeSet::from([start]);
    let mut pending = vec![start];
    while let Some(atom) = pending.pop() {
        for &next in &adjacency[atom] {
            if allow(atom, next) && seen.insert(next) {
                pending.push(next);
            }
        }
    }
    seen
}

pub(crate) fn check_torsion_tree(
    serial: impl Fn(usize) -> u32,
    adjacency: &[Vec<usize>],
    bonds: &[Bond],
    bond_by_pair: &BTreeMap<(usize, usize), bool>,
    branches: &[PdbqtBranch],
    role: MoleculeRole,
) -> Result<(), PrepareError> {
    let mut axes = BTreeSet::new();
    for branch in branches {
        let (parent_serial, child_serial) = (branch.parent_serial, branch.child_serial);
        let axis = ordered(branch.parent_atom_index, branch.child_atom_index);
        match bond_by_pair.get(&axis) {
            None => {
                return Err(PrepareError::BranchWithoutBond {
                    parent_serial,
                    child_serial,
                })
            }
            Some(false) => {
                return Err(PrepareError::BranchBondNotRotatable {
                    parent_serial,
                    child_serial,
                })
            }
            Some(true) => {
                axes.insert(axis);
            }
        }
    }
    if let Some(bond) = bonds
        .iter()
        .find(|bond| bond.rotatable && !axes.contains(&ordered(bond.atom_a, bond.atom_b)))
    {
        return Err(PrepareError::RotatableBondWithoutBranch(
            serial(bond.atom_a),
            serial(bond.atom_b),
        ));
    }
    if role == MoleculeRole::Ligand {
        let connected = reachable(adjacency, 0, |_, _| true);
        if let Some(index) = (0..adjacency.len()).find(|index| !connected.contains(index)) {
            return Err(PrepareError::DisconnectedLigand {
                serial: serial(index),
            });
        }
    }
    // Check every ring closure before comparing subtrees, so that a cycle is
    // not reported as a mere mismatch of an enclosing branch.
    let mut components = Vec::with_capacity(branches.len());
    for branch in branches {
        let axis = ordered(branch.parent_atom_index, branch.child_atom_index);
        let component = reachable(adjacency, branch.child_atom_index, |a, b| {
            ordered(a, b) != axis
        });
        if component.contains(&branch.parent_atom_index) {
            return Err(PrepareError::UnsupportedCyclicTorsion {
                parent_serial: branch.parent_serial,
                child_serial: branch.child_serial,
            });
        }
        components.push(component);
    }
    for (branch, component) in branches.iter().zip(components) {
        if !component.iter().eq(branch.subtree_atom_indices.iter()) {
            return Err(PrepareError::BranchSubtreeMismatch {
                parent_serial: branch.parent_serial,
                child_serial: branch.child_serial,
            });
        }
    }
    Ok(())
}

pub(crate) fn effective_torsions(
    heavy: impl Fn(usize) -> bool,
    adjacency: &[Vec<usize>],
    bond_by_pair: &BTreeMap<(usize, usize), bool>,
) -> f64 {
    let heavy_degree: Vec<usize> = adjacency
        .iter()
        .map(|neighbors| neighbors.iter().filter(|&&next| heavy(next)).count())
        .collect();
    let rotors: usize = (0..adjacency.len())
        .filter(|&i| heavy(i))
        .map(|i| {
            adjacency[i]
                .iter()
                .filter(|&&j| {
                    bond_by_pair.get(&ordered(i, j)) == Some(&true)
                        && heavy(j)
                        && heavy_degree[j] > 1
                })
                .count()
        })
        .sum();
    0.5 * rotors as f64
}

pub(crate) fn rigid_fragments(
    adjacency: &[Vec<usize>],
    bond_by_pair: &BTreeMap<(usize, usize), bool>,
) -> Vec<usize> {
    let mut fragments: Vec<Option<usize>> = vec![None; adjacency.len()];
    let mut count = 0;
    for start in 0..adjacency.len() {
        if fragments[start].is_some() {
            continue;
        }
        for atom in reachable(adjacency, start, |a, b| {
            bond_by_pair.get(&ordered(a, b)) != Some(&true)
        }) {
            fragments[atom] = Some(count);
        }
        count += 1;
    }
    fragments.into_iter().flatten().collect()
}

/// Strict CPU reference experiment only: report 1–4 exclusions that depend
/// on a uniquely longest side of a three-membered ring. This is a scoring
/// mask, not a chemistry edit. Preserve bonds, types, branches and atom IDs.
pub fn triangle_exclusion_candidates(
    ligand: &PreparedMolecule,
) -> Result<Vec<(usize, usize)>, PrepareError> {
    let coords: Vec<_> = ligand
        .atoms
        .iter()
        .map(|a| a.raw.position_angstrom)
        .collect();
    let mut graph = vec![Vec::new(); coords.len()];
    for b in &ligand.bonds {
        graph[b.atom_a].push(b.atom_b);
        graph[b.atom_b].push(b.atom_a);
    }
    let mask = triangle_mask(&graph, &coords);
    let remaining = bonded_exclusions(&mask, Some(ligand.bonded_exclusions.len()))?;
    Ok(ligand
        .bonded_exclusions
        .iter()
        .filter_map(|(&(a, b), &depth)| {
            (depth == 3 && !remaining.contains_key(&(a, b)) && !ligand.is_fixed_distance_pair(a, b))
                .then_some((a, b))
        })
        .collect())
}

fn triangle_mask(graph: &[Vec<usize>], xyz: &[Vec3]) -> Vec<Vec<usize>> {
    let d = |a: usize, b: usize| (xyz[a] - xyz[b]).norm_sq();
    let mut result = graph.to_vec();
    for (a, neighbors) in result.iter_mut().enumerate() {
        neighbors.retain(|&b| {
            !graph[a]
                .iter()
                .any(|&c| graph[b].contains(&c) && d(a, c) < d(a, b) && d(b, c) < d(a, b))
        });
    }
    result
}

#[test]
fn triangle_audit_keeps_ties_and_external_links() {
    let graph = vec![vec![1, 2], vec![0, 2], vec![0, 1, 3], vec![2]];
    let coords = [
        Vec3::ZERO,
        Vec3::new(1., 0., 0.),
        Vec3::new(0., 1., 0.),
        Vec3::new(0., 2., 0.),
    ];
    assert_eq!(
        triangle_mask(&graph, &coords),
        vec![vec![1, 2], vec![0], vec![0, 3], vec![2]]
    );
    let tied = [
        Vec3::ZERO,
        Vec3::new(2., 0., 0.),
        Vec3::new(1., 2., 0.),
        Vec3::new(1., 3., 0.),
    ];
    assert_eq!(triangle_mask(&graph, &tied), graph);
}

pub(crate) fn bonded_exclusions(
    adjacency: &[Vec<usize>],
    limit: Option<usize>,
) -> Result<BTreeMap<(usize, usize), u8>, PrepareError> {
    let mut pairs = BTreeMap::new();
    for source in 0..adjacency.len() {
        let mut distance = BTreeMap::from([(source, 0_u8)]);
        let mut pending = VecDeque::from([(source, 0_u8)]);
        while let Some((atom, depth)) = pending.pop_front() {
            if depth == 3 {
                continue;
            }
            for &next in &adjacency[atom] {
                distance.entry(next).or_insert_with(|| {
                    pending.push_back((next, depth + 1));
                    depth + 1
                });
            }
        }
        for (target, depth) in distance.into_iter().filter(|&(target, _)| target > source) {
            if limit == Some(pairs.len()) {
                return Err(PrepareError::ResourceLimit("total bonded exclusion count"));
            }
            pairs.insert((source, target), depth);
        }
    }
    Ok(pairs)
}
