//! Standard native 3D SDF Vina ligand adapter into [`PreparedMolecule<NativeAtom>`].
//!
//! Converts an already validated [`NativeLigandPreparation`] directly into
//! [`PreparedMolecule<NativeAtom>`] without formatting or parsing intermediate
//! PDBQT records, inventing an artificial PDBQT digest, or duplicating the
//! source connection table, charge provenance, hydrogen ancestry or
//! stereochemistry already owned by [`NativeLigandPreparation`].
//!
//! # Source and generated atom identity
//!
//! Retained atoms stay in [`PreparedLigandSystem::atoms`] order (`0..atoms.len()`)
//! with 1-based prepared serials `1..=atoms.len() as u32`. Each
//! [`PreparedAtom::raw`] holds the authoritative [`NativeAtom`]:
//! - [`NativeAtomId::Source`]`(AtomId(k))` identifies 1-based source SDF atom `k`
//!   in [`NativeLigandPreparation::source`] and [`NativeLigandPreparation::state`].
//! - [`NativeAtomId::GeneratedHydrogen`]` { parent, ordinal }` identifies a polar
//!   hydrogen added onto `parent` under [`HydrogenAddition::CompleteValence`];
//!   [`PreparedAtom::retained_parent_serial`] records the 1-based prepared serial
//!   of that retained heavy parent atom.
//! - Nonpolar carbon-bound hydrogens merged under
//!   [`HydrogenPolicy::UnitedNonpolarPolarRetained`] remain in
//!   [`NativeLigandPreparation::hydrogens`] with `prepared_index == None` and
//!   `parent` pointing to their retained heavy carbon's source [`AtomId`].
//! - [`NativeLigandPreparation::stereo`] remains indexed by
//!   [`NativeLigandPreparation::stereo_atom_ids`] across the explicit-H graph
//!   prior to nonpolar-H merging.
//!
//! # Bounded supported subset and provenance
//!
//! This adapter admits [`NativeProfile::Vina`] on [`Dimensionality::Declared3d`]
//! V2000/V3000 SDF preparations only. Non-Vina profiles, non-3D states, non-SDF
//! readers, and relative V2000 isotope mass differences (`Isotope::MassDifference`,
//! which have no absolute `u16` mass number for [`PreparedAtom::isotope`]) fail
//! closed with [`NativePreparedLigandError`].
//! [`PreparationProvenance::schema_version`] is set to [`GRAPH_POLICY`]
//! (`native-sdf-graph-v1`, not `fdmol-v1`) so [`PreparationProvenance::input_sha256`]
//! is unambiguously the raw SDF byte SHA-256 rather than a PDBQT file digest.

use super::export::{APPROXIMATE_DOMAIN, GASTEIGER_DOMAIN, PREPARATION_TOOL};
use super::{
    ChargeProvenance, HydrogenAddition, HydrogenProvenance, NativeAtom, NativeAtomId,
    NativeLigandOptions, NativeLigandPreparation, NativeProfile, PartialChargeModel,
    PreparedLigandSystem, GRAPH_POLICY,
};
use crate::document::PdbqtBranch;
use crate::gateway::{
    AtomId, AtomOrigin, ChemicalState, DeclaredBondOrder, Dimensionality, Isotope, SourceReader,
};
use crate::manifest::PreparationProvenance;
use crate::molecule::{
    bonded_exclusions, check_torsion_tree, effective_torsions, ordered, rigid_fragments,
    PreparedAtomCoordinates,
};
use crate::stereo::{StereoError, StereoMetadata};
use crate::{
    BondOrder, BondSource, Element, MoleculeRole, PrepareError, PreparedAtom, PreparedMolecule,
};
use fd_core::Vec3;
use fd_scoring::ScoringProfileId;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

impl PreparedAtomCoordinates for NativeAtom {
    fn position_angstrom(&self) -> Vec3 {
        self.position_angstrom
    }
}

#[derive(Debug)]
pub enum NativePreparedLigandError {
    /// Only [`NativeProfile::Vina`] is admitted by this adapter.
    UnsupportedProfile(NativeProfile),
    /// Source chemical state is not declared 3D.
    Non3dState(Dimensionality),
    /// Source state did not originate from a 3D SDF V2000 or V3000 reader.
    UnsupportedReader(SourceReader),
    /// Relative CTfile mass differences or zero mass numbers have no absolute `u16` mass.
    UnsupportedIsotope {
        atom: NativeAtomId,
        isotope: Isotope,
    },
    /// Graph, torsion-tree or kinematic validation on [`PreparedMolecule`] failed.
    Prepare(PrepareError),
    /// Stereochemistry metadata on [`NativeLigandPreparation`] failed validation.
    Stereo(StereoError),
    /// Internal invariant mismatch on a supplied [`NativeLigandPreparation`].
    InconsistentPreparation(&'static str),
}

impl fmt::Display for NativePreparedLigandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedProfile(profile) => write!(
                f,
                "native PreparedMolecule adapter admits NativeProfile::Vina only, got {profile:?}"
            ),
            Self::Non3dState(dim) => write!(
                f,
                "native 3D SDF Vina adapter requires declared 3D coordinates, got {dim:?}"
            ),
            Self::UnsupportedReader(reader) => write!(
                f,
                "native 3D SDF Vina adapter requires an SDF V2000 or V3000 source, got {reader:?}"
            ),
            Self::UnsupportedIsotope { atom, isotope } => write!(
                f,
                "native atom {atom:?} isotope {isotope:?} has no absolute u16 mass number"
            ),
            Self::Prepare(err) => err.fmt(f),
            Self::Stereo(err) => err.fmt(f),
            Self::InconsistentPreparation(detail) => {
                write!(f, "inconsistent native ligand preparation: {detail}")
            }
        }
    }
}

impl std::error::Error for NativePreparedLigandError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Prepare(err) => Some(err),
            Self::Stereo(err) => Some(err),
            _ => None,
        }
    }
}

impl NativeLigandPreparation {
    /// Adapt this validated 3D SDF [`NativeProfile::Vina`] preparation into
    /// [`PreparedMolecule<NativeAtom>`] while retaining `self` as the
    /// authoritative owner of source records, hydrogen ancestry, charges and stereo.
    pub fn to_vina_prepared_molecule(
        &self,
    ) -> Result<PreparedMolecule<NativeAtom>, NativePreparedLigandError> {
        adapt_vina_ligand(self)
    }
}

/// Adapt a validated [`NativeLigandPreparation`] into [`PreparedMolecule<NativeAtom>`].
///
/// Enforces strict [`NativeProfile::Vina`] and declared-3D SDF admission,
/// preserves exact FP64 coordinates, partial charges, retained [`NativeAtomId`]s
/// and byte-derived SDF `input_sha256`, and rebuilds only the [`PdbqtBranch`]
/// index view required by [`PreparedMolecule::to_kinematics`] and
/// [`crate::build_molecular_system`].
pub fn adapt_vina_ligand(
    preparation: &NativeLigandPreparation,
) -> Result<PreparedMolecule<NativeAtom>, NativePreparedLigandError> {
    let options = preparation.options();
    if options.profile != NativeProfile::Vina {
        return Err(NativePreparedLigandError::UnsupportedProfile(
            options.profile,
        ));
    }
    let state = preparation.state();
    if state.dimensionality != Dimensionality::Declared3d {
        return Err(NativePreparedLigandError::Non3dState(state.dimensionality));
    }
    let reader_tag = match state.provenance.reader {
        SourceReader::SdfV2000 => "sdf-v2000",
        SourceReader::SdfV3000 => "sdf-v3000",
        other => return Err(NativePreparedLigandError::UnsupportedReader(other)),
    };
    if preparation.perception().len() != state.bonds.len() {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "source bond perception count disagrees with state bonds",
        ));
    }
    if state
        .atoms
        .iter()
        .any(|atom| !matches!(atom.origin, AtomOrigin::Sdf { .. }))
    {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "expected SDF AtomOrigin on source atom",
        ));
    }
    let explicit_hydrogens = explicit_hydrogens_from_sdf_state(
        state,
        preparation.stereo_atom_ids(),
        options.hydrogen_addition,
    )?;
    adapt_parts(LigandParts {
        molecule_id: &state.state_id,
        source_sha256: &state.provenance.source_sha256,
        source_tag: reader_tag.to_owned(),
        schema_version: GRAPH_POLICY,
        source_atom_ids: state.atoms.iter().map(|atom| atom.id).collect(),
        explicit_hydrogens,
        stereo: preparation.stereo(),
        stereo_atom_ids: preparation.stereo_atom_ids(),
        hydrogens: preparation.hydrogens(),
        charges: preparation.charges(),
        prepared: preparation.prepared(),
        options,
        hydrogen_geometry_policy: preparation.hydrogen_geometry_policy(),
        torsion_policy: preparation.torsion_policy(),
    })
}

/// Authoritative parent edge, isotope and profile retention role of one hydrogen
/// in the pre-merge explicit-H topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExplicitHydrogen {
    pub parent: AtomId,
    pub isotope: Isotope,
    pub merged: bool,
}

fn explicit_hydrogens_from_sdf_state(
    state: &ChemicalState,
    stereo_atom_ids: &[NativeAtomId],
    addition: HydrogenAddition,
) -> Result<BTreeMap<NativeAtomId, ExplicitHydrogen>, NativePreparedLigandError> {
    let mut atoms_by_id = BTreeMap::new();
    for atom in &state.atoms {
        if atoms_by_id.insert(atom.id, atom).is_some() {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "duplicate AtomId in ChemicalState",
            ));
        }
    }
    let mut neighbors: BTreeMap<AtomId, Vec<(AtomId, Option<DeclaredBondOrder>)>> = BTreeMap::new();
    for bond in &state.bonds {
        let order = bond.order.known().copied();
        neighbors
            .entry(bond.first)
            .or_default()
            .push((bond.second, order));
        neighbors
            .entry(bond.second)
            .or_default()
            .push((bond.first, order));
    }
    let mut explicit_hydrogens = BTreeMap::new();
    let mut generated_ordinals: BTreeMap<AtomId, u8> = BTreeMap::new();
    for &atom_id in stereo_atom_ids {
        match atom_id {
            NativeAtomId::Source(source_id) => {
                let atom = atoms_by_id.get(&source_id).copied().ok_or(
                    NativePreparedLigandError::InconsistentPreparation(
                        "stereo source atom missing from ChemicalState",
                    ),
                )?;
                let symbol = atom.element.known().map(String::as_str).ok_or(
                    NativePreparedLigandError::InconsistentPreparation(
                        "unknown source atom element in ChemicalState",
                    ),
                )?;
                if symbol != "H" {
                    continue;
                }
                let Some(&[(parent_id, Some(DeclaredBondOrder::Single))]) =
                    neighbors.get(&source_id).map(Vec::as_slice)
                else {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "source hydrogen must have one single-bonded parent in ChemicalState",
                    ));
                };
                let parent_atom = atoms_by_id.get(&parent_id).copied().ok_or(
                    NativePreparedLigandError::InconsistentPreparation(
                        "source hydrogen parent missing from ChemicalState",
                    ),
                )?;
                let parent_symbol = parent_atom.element.known().map(String::as_str).ok_or(
                    NativePreparedLigandError::InconsistentPreparation(
                        "unknown source hydrogen parent element in ChemicalState",
                    ),
                )?;
                if parent_symbol == "H" {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "source hydrogen parent cannot be hydrogen",
                    ));
                }
                let isotope = *atom.isotope.known().ok_or(
                    NativePreparedLigandError::InconsistentPreparation(
                        "unknown source hydrogen isotope in ChemicalState",
                    ),
                )?;
                if explicit_hydrogens
                    .insert(
                        atom_id,
                        ExplicitHydrogen {
                            parent: parent_id,
                            isotope,
                            merged: parent_symbol == "C",
                        },
                    )
                    .is_some()
                {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "duplicate NativeAtomId in stereo_atom_ids",
                    ));
                }
            }
            NativeAtomId::GeneratedHydrogen { parent, ordinal } => {
                if addition == HydrogenAddition::ExplicitOnly {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "generated hydrogen present under explicit-only policy",
                    ));
                }
                let parent_atom = atoms_by_id.get(&parent).copied().ok_or(
                    NativePreparedLigandError::InconsistentPreparation(
                        "generated hydrogen parent missing from ChemicalState",
                    ),
                )?;
                let parent_symbol = parent_atom.element.known().map(String::as_str).ok_or(
                    NativePreparedLigandError::InconsistentPreparation(
                        "unknown generated hydrogen parent element in ChemicalState",
                    ),
                )?;
                if parent_symbol == "H" {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "generated hydrogen parent cannot be hydrogen",
                    ));
                }
                let next_ordinal = generated_ordinals.entry(parent).or_insert(0);
                *next_ordinal = next_ordinal.checked_add(1).ok_or(
                    NativePreparedLigandError::InconsistentPreparation(
                        "generated hydrogen ordinal overflow",
                    ),
                )?;
                if ordinal != *next_ordinal {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "non-consecutive generated hydrogen ordinal in stereo_atom_ids",
                    ));
                }
                if explicit_hydrogens
                    .insert(
                        atom_id,
                        ExplicitHydrogen {
                            parent,
                            isotope: Isotope::Default,
                            merged: parent_symbol == "C",
                        },
                    )
                    .is_some()
                {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "duplicate NativeAtomId in stereo_atom_ids",
                    ));
                }
            }
        }
    }
    for atom in &state.atoms {
        if atom.element.known().map(String::as_str) == Some("H")
            && !explicit_hydrogens.contains_key(&NativeAtomId::Source(atom.id))
        {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "source hydrogen missing from stereo_atom_ids",
            ));
        }
    }
    Ok(explicit_hydrogens)
}

/// Validated pieces of one native Vina ligand, independent of how its
/// coordinates were produced (3D SDF or an embedded conformer).
pub(crate) struct LigandParts<'a> {
    pub molecule_id: &'a str,
    pub source_sha256: &'a str,
    /// Source/reader identity written verbatim after `reader=` in provenance options.
    pub source_tag: String,
    /// `PreparationProvenance::schema_version`; also written as `graph=` in the options.
    pub schema_version: &'a str,
    pub source_atom_ids: Vec<AtomId>,
    pub explicit_hydrogens: BTreeMap<NativeAtomId, ExplicitHydrogen>,
    pub stereo: &'a StereoMetadata,
    pub stereo_atom_ids: &'a [NativeAtomId],
    pub hydrogens: &'a [HydrogenProvenance],
    pub charges: &'a ChargeProvenance,
    pub prepared: &'a PreparedLigandSystem,
    pub options: NativeLigandOptions,
    pub hydrogen_geometry_policy: &'a str,
    pub torsion_policy: &'a str,
}

pub(crate) fn adapt_parts(
    parts: LigandParts<'_>,
) -> Result<PreparedMolecule<NativeAtom>, NativePreparedLigandError> {
    let LigandParts {
        molecule_id,
        source_sha256,
        source_tag,
        schema_version,
        source_atom_ids,
        explicit_hydrogens,
        stereo,
        stereo_atom_ids: stereo_ids,
        hydrogens,
        charges,
        prepared: system,
        options,
        hydrogen_geometry_policy,
        torsion_policy,
    } = parts;
    if options.profile != NativeProfile::Vina {
        return Err(NativePreparedLigandError::UnsupportedProfile(
            options.profile,
        ));
    }
    if !is_lowercase_sha256_hex(source_sha256) {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "source_sha256 must be 64 lowercase hexadecimal digits",
        ));
    }
    if stereo.atom_count != stereo_ids.len() {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "stereo atom_count disagrees with stereo_atom_ids",
        ));
    }
    stereo
        .validate()
        .map_err(NativePreparedLigandError::Stereo)?;
    let mut stereo_id_set = BTreeSet::new();
    for &id in stereo_ids {
        if !stereo_id_set.insert(id) {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "duplicate NativeAtomId in stereo_atom_ids",
            ));
        }
    }
    if explicit_hydrogens
        .keys()
        .any(|atom_id| !stereo_id_set.contains(atom_id))
    {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "explicit-H hydrogen topology contains unindexed atom identity",
        ));
    }

    let atoms = system.atoms();
    if atoms.is_empty() {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "prepared ligand contains no atoms",
        ));
    }
    let Some((ScoringProfileId::Vina, xs_types)) = system.xs_types() else {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "prepared ligand lacks Vina XS site typing",
        ));
    };
    if xs_types.len() != atoms.len() {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "XS type slice length disagrees with prepared atom count",
        ));
    }

    let mut state_atom_ids = BTreeSet::new();
    for id in source_atom_ids {
        if !state_atom_ids.insert(id) {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "duplicate AtomId in ChemicalState",
            ));
        }
    }

    let mut unmerged_by_id = BTreeMap::new();
    for &(id, q) in &charges.unmerged_charges_e {
        if !q.is_finite() || unmerged_by_id.insert(id, q).is_some() {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "invalid or duplicate unmerged charge provenance entry",
            ));
        }
    }
    if unmerged_by_id.len() != stereo_id_set.len()
        || unmerged_by_id.keys().any(|id| !stereo_id_set.contains(id))
    {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "unmerged charge provenance does not match explicit-H atom identities",
        ));
    }

    let mut source_to_prepared = BTreeMap::new();
    let mut serials = Vec::with_capacity(atoms.len());
    let mut serial_to_index = BTreeMap::new();
    for (i, atom) in atoms.iter().enumerate() {
        if !atom.position_angstrom.is_finite() || !atom.partial_charge_e.is_finite() {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "non-finite prepared atom coordinate or partial charge",
            ));
        }
        if !stereo_id_set.contains(&atom.id) {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "retained atom missing from stereo_atom_ids",
            ));
        }
        if (atom.element == Element::H) != explicit_hydrogens.contains_key(&atom.id) {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "retained atom element disagrees with explicit-H hydrogen topology",
            ));
        }
        match (atom.element == Element::H, xs_types[i]) {
            (true, Some(_)) => {
                return Err(NativePreparedLigandError::InconsistentPreparation(
                    "hydrogen cannot carry an ordinary XS pair site",
                ))
            }
            (false, None) => {
                return Err(NativePreparedLigandError::InconsistentPreparation(
                    "heavy atom missing Vina XS type",
                ))
            }
            _ => {}
        }
        let serial = i.checked_add(1).and_then(|s| u32::try_from(s).ok()).ok_or(
            NativePreparedLigandError::InconsistentPreparation("prepared atom serial overflow"),
        )?;
        serials.push(serial);
        serial_to_index.insert(serial, i);
        match atom.id {
            NativeAtomId::Source(source_id) => {
                if !state_atom_ids.contains(&source_id) {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "retained source atom missing from ChemicalState",
                    ));
                }
                if source_to_prepared.insert(source_id, i).is_some() {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "duplicate retained source AtomId",
                    ));
                }
            }
            NativeAtomId::GeneratedHydrogen { .. } => {
                if atom.element != Element::H {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "GeneratedHydrogen identity on non-hydrogen atom",
                    ));
                }
            }
        }
    }

    let bonds = system.bonds().to_vec();
    let mut adjacency = vec![Vec::new(); atoms.len()];
    let mut bond_by_pair = BTreeMap::new();
    for bond in &bonds {
        if bond.atom_a >= atoms.len() || bond.atom_b >= atoms.len() {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "prepared bond endpoint out of bounds",
            ));
        }
        let (sa, sb) = (serials[bond.atom_a], serials[bond.atom_b]);
        if bond.atom_a == bond.atom_b {
            return Err(NativePreparedLigandError::Prepare(PrepareError::SelfBond(
                sa,
            )));
        }
        if bond_by_pair
            .insert(ordered(bond.atom_a, bond.atom_b), bond.rotatable)
            .is_some()
        {
            return Err(NativePreparedLigandError::Prepare(
                PrepareError::DuplicateBond(sa, sb),
            ));
        }
        let missing_aromatic = bond.order == BondOrder::Aromatic && !bond.aromatic;
        let bad_rotor = bond.rotatable && (bond.order != BondOrder::Single || bond.aromatic);
        if missing_aromatic || bad_rotor {
            return Err(NativePreparedLigandError::Prepare(
                PrepareError::InconsistentBond(sa, sb),
            ));
        }
        adjacency[bond.atom_a].push(bond.atom_b);
        adjacency[bond.atom_b].push(bond.atom_a);
    }

    let expected_fragments = rigid_fragments(&adjacency, &bond_by_pair);
    let expected_exclusions =
        bonded_exclusions(&adjacency, None).map_err(NativePreparedLigandError::Prepare)?;
    if system.bonded_exclusions() != &expected_exclusions {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "bonded_exclusions disagree with prepared covalent graph",
        ));
    }
    let expected_vina_effective = effective_torsions(
        |i| atoms[i].element != Element::H,
        &adjacency,
        &bond_by_pair,
    );
    if (system.torsions().vina_effective - expected_vina_effective).abs() > 1e-12 {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "vina_effective_torsions disagrees with prepared covalent graph",
        ));
    }

    let mut retained_parent_serials: Vec<Option<u32>> = vec![None; atoms.len()];
    let mut merged_charge_by_parent = vec![0.0_f64; atoms.len()];
    let mut merged_count = 0_usize;
    let mut merged_source_ids = BTreeSet::new();
    let mut seen_hydrogens = BTreeSet::new();
    if hydrogens.len() != explicit_hydrogens.len() {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "hydrogen provenance count disagrees with explicit-H topology",
        ));
    }
    for row in hydrogens {
        let _ = convert_isotope(row.atom, row.isotope)?;
        if !seen_hydrogens.insert(row.atom) || !stereo_id_set.contains(&row.atom) {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "duplicate or unindexed hydrogen provenance row",
            ));
        }
        let expected_h = explicit_hydrogens.get(&row.atom).ok_or(
            NativePreparedLigandError::InconsistentPreparation(
                "hydrogen provenance atom identity disagrees with explicit-H topology",
            ),
        )?;
        if row.parent != expected_h.parent {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "hydrogen provenance parent disagrees with explicit-H topology",
            ));
        }
        if let NativeAtomId::GeneratedHydrogen { parent, ordinal } = row.atom {
            if parent != row.parent || ordinal == 0 {
                return Err(NativePreparedLigandError::InconsistentPreparation(
                    "generated hydrogen identity disagrees with hydrogen provenance parent",
                ));
            }
        }
        if row.isotope != expected_h.isotope {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "hydrogen provenance isotope disagrees with explicit-H topology",
            ));
        }
        if !row.position_angstrom.is_finite() || !row.transferred_charge_e.is_finite() {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "non-finite hydrogen provenance coordinate or transferred charge",
            ));
        }
        let parent_idx = *source_to_prepared.get(&row.parent).ok_or(
            NativePreparedLigandError::InconsistentPreparation(
                "hydrogen provenance parent missing from retained atoms",
            ),
        )?;
        let parent_element = atoms[parent_idx].element;
        if parent_element == Element::H {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "hydrogen provenance parent cannot be hydrogen",
            ));
        }
        match row.prepared_index {
            Some(h_idx) => {
                if h_idx >= atoms.len()
                    || atoms[h_idx].element != Element::H
                    || atoms[h_idx].id != row.atom
                {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "retained hydrogen index disagrees with prepared atoms",
                    ));
                }
                if adjacency[h_idx].as_slice() != [parent_idx] {
                    return Err(NativePreparedLigandError::Prepare(
                        PrepareError::InvalidHydrogenBonding {
                            serial: serials[h_idx],
                        },
                    ));
                }
                if parent_element == Element::C {
                    return Err(NativePreparedLigandError::Prepare(
                        PrepareError::HydrogenPolicyViolation {
                            serial: serials[h_idx],
                        },
                    ));
                }
                if expected_h.merged
                    || atoms[h_idx].isotope != row.isotope
                    || atoms[h_idx].formal_charge != 0
                    || vec3_bits(atoms[h_idx].position_angstrom) != vec3_bits(row.position_angstrom)
                {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "retained hydrogen atom disagrees with hydrogen provenance",
                    ));
                }
                if row.transferred_charge_e != 0.0
                    || retained_parent_serials[h_idx]
                        .replace(serials[parent_idx])
                        .is_some()
                {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "invalid or duplicate retained polar hydrogen provenance",
                    ));
                }
            }
            None => {
                if parent_element != Element::C || !expected_h.merged {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "polar hydrogen unexpectedly merged under united-nonpolar policy",
                    ));
                }
                if let NativeAtomId::Source(source_id) = row.atom {
                    if source_to_prepared.contains_key(&source_id)
                        || !state_atom_ids.contains(&source_id)
                        || !merged_source_ids.insert(source_id)
                    {
                        return Err(NativePreparedLigandError::InconsistentPreparation(
                            "merged source hydrogen conflicts with source state mapping",
                        ));
                    }
                }
                let unmerged_h_q = *unmerged_by_id.get(&row.atom).ok_or(
                    NativePreparedLigandError::InconsistentPreparation(
                        "merged hydrogen missing from unmerged charge provenance",
                    ),
                )?;
                if (row.transferred_charge_e - unmerged_h_q).abs() > 1e-12 {
                    return Err(NativePreparedLigandError::InconsistentPreparation(
                        "merged hydrogen transferred charge disagrees with unmerged charge provenance",
                    ));
                }
                merged_charge_by_parent[parent_idx] += row.transferred_charge_e;
                merged_count += 1;
            }
        }
    }

    if stereo_id_set.len() != atoms.len() + merged_count {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "stereo_atom_ids does not partition into retained atoms and merged hydrogens",
        ));
    }
    for &source_id in &state_atom_ids {
        if !source_to_prepared.contains_key(&source_id) && !merged_source_ids.contains(&source_id) {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "source SDF atom missing from both retained and merged atom mappings",
            ));
        }
    }

    let mut prepared_atoms = Vec::with_capacity(atoms.len());
    for (i, atom) in atoms.iter().enumerate() {
        if (atom.element == Element::H) != retained_parent_serials[i].is_some() {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "retained hydrogen atom and hydrogen provenance disagree",
            ));
        }
        if atom.rigid_fragment != expected_fragments[i] {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "rigid_fragment disagrees with prepared rotatable-bond partition",
            ));
        }
        let isotope = convert_isotope(atom.id, atom.isotope)?;
        let unmerged_q = *unmerged_by_id.get(&atom.id).ok_or(
            NativePreparedLigandError::InconsistentPreparation(
                "retained atom missing from unmerged charge provenance",
            ),
        )?;
        if (atom.partial_charge_e - (unmerged_q + merged_charge_by_parent[i])).abs() > 1e-12 {
            return Err(NativePreparedLigandError::InconsistentPreparation(
                "retained partial charge disagrees with unmerged charge plus merged-H transfer",
            ));
        }
        prepared_atoms.push(PreparedAtom {
            raw: atom.clone(),
            element: atom.element,
            formal_charge: Some(atom.formal_charge),
            isotope,
            retained_parent_serial: retained_parent_serials[i],
            xs_type: xs_types[i],
            rigid_fragment: atom.rigid_fragment,
        });
    }

    let joints = system.kinematics().joints();
    let branches: Vec<PdbqtBranch> = joints
        .iter()
        .enumerate()
        .map(|(i, joint)| {
            if joint.parent_atom >= atoms.len()
                || joint.child_atom >= atoms.len()
                || joint.moving_atoms.iter().any(|&idx| idx >= atoms.len())
            {
                return Err(NativePreparedLigandError::InconsistentPreparation(
                    "kinematic joint atom index out of bounds",
                ));
            }
            Ok(PdbqtBranch {
                parent_serial: serials[joint.parent_atom],
                child_serial: serials[joint.child_atom],
                parent_atom_index: joint.parent_atom,
                child_atom_index: joint.child_atom,
                parent_branch: joints[..i].iter().rposition(|parent| {
                    parent
                        .moving_atoms
                        .binary_search(&joint.parent_atom)
                        .is_ok()
                }),
                subtree_atom_indices: joint.moving_atoms.clone(),
            })
        })
        .collect::<Result<_, _>>()?;

    check_torsion_tree(
        |index| serials[index],
        &adjacency,
        &bonds,
        &bond_by_pair,
        &branches,
        MoleculeRole::Ligand,
    )
    .map_err(NativePreparedLigandError::Prepare)?;

    let torsions = system.torsions();
    if torsions.active != branches.len() {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "active torsion count disagrees with kinematic joints",
        ));
    }

    let addition_tag = match options.hydrogen_addition {
        HydrogenAddition::ExplicitOnly => "explicit-only",
        HydrogenAddition::CompleteValence => "complete-valence",
    };
    let charge_domain = match charges.model {
        PartialChargeModel::RdkitGasteiger12V1 => GASTEIGER_DOMAIN,
        PartialChargeModel::ApproximateSigmaV1 => APPROXIMATE_DOMAIN,
    };
    let preparation_options = format!(
        "reader={source_tag} graph={schema_version} hydrogens={addition_tag} hydrogen_geometry={hydrogen_geometry_policy} torsions={torsion_policy} charges={charge_domain}",
    );

    let molecule = PreparedMolecule {
        provenance: PreparationProvenance {
            schema_version: schema_version.to_owned(),
            molecule_id: molecule_id.to_owned(),
            role: MoleculeRole::Ligand,
            coordinate_unit: "angstrom".to_owned(),
            charge_unit: "elementary_charge".to_owned(),
            preparation_tool: PREPARATION_TOOL.to_owned(),
            preparation_version: format!("fd-chem-{}", env!("CARGO_PKG_VERSION")),
            preparation_options,
            typing_policy: options.profile.typing_policy().to_owned(),
            hydrogen_policy: options.profile.hydrogen_policy(),
            bond_source: BondSource::AuthoritativeGraph,
            input_sha256: source_sha256.to_owned(),
        },
        atoms: prepared_atoms,
        serial_to_index,
        remarks: Vec::new(),
        bonds,
        branches,
        root_atom_indices: system.root_atoms().to_vec(),
        active_torsion_count: torsions.active,
        reported_torsdof: None,
        vina_effective_torsions: torsions.vina_effective,
        bonded_exclusions: expected_exclusions,
    };

    let derived_kinematics = molecule
        .to_kinematics()
        .map_err(NativePreparedLigandError::Prepare)?;
    if &derived_kinematics != system.kinematics() {
        return Err(NativePreparedLigandError::InconsistentPreparation(
            "PreparedMolecule kinematics disagree with PreparedLigandSystem kinematics",
        ));
    }

    Ok(molecule)
}

fn vec3_bits(v: Vec3) -> [u64; 3] {
    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
}

fn is_lowercase_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn convert_isotope(
    atom: NativeAtomId,
    isotope: Isotope,
) -> Result<Option<u16>, NativePreparedLigandError> {
    match isotope {
        Isotope::Default => Ok(None),
        Isotope::MassNumber(mass) if mass > 0 => Ok(Some(mass)),
        Isotope::MassNumber(_) | Isotope::MassDifference(_) => {
            Err(NativePreparedLigandError::UnsupportedIsotope { atom, isotope })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gateway::{AtomId, SdfVersion};
    use crate::manifest::SCHEMA_VERSION;
    use crate::native_ligand::export::{export_ligand, ExportOptions};
    use crate::native_ligand::{prepare_sdf_ligand, NativeLigandOptions};
    use crate::{
        build_molecular_system, load_prepared_molecule, prepare_molecule, sha256_hex,
        HydrogenPolicy, XsAtomType,
    };
    use fd_core::{LocalChart, Pose};
    use fd_scoring::{
        report_score, ReceptorGrid, ReportingMode, SearchBox, TorsionAccounting, VinaPairScorer,
        VINA_ROTATIONAL_WEIGHT,
    };
    use std::path::PathBuf;

    const BUTANOL_V3000: &str = include_str!("../../tests/fixtures/native_score/butanol.sdf");

    /// Half-ULP of fixed-column PDBQT `.3f` coordinate and charge formatting (`0.0005`).
    const PDBQT_DECIMAL_HALF_ULP: f64 = 5.0e-4;

    fn repo_fixture(relative: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(relative)
    }

    #[test]
    fn paired_3d_butanol_matches_exported_reference_within_pdbqt_quantization() {
        let prep = prepare_sdf_ligand(
            BUTANOL_V3000.as_bytes(),
            SdfVersion::V3000,
            NativeLigandOptions {
                profile: NativeProfile::Vina,
                hydrogen_addition: HydrogenAddition::ExplicitOnly,
            },
        )
        .unwrap();
        let native_mol = adapt_vina_ligand(&prep).unwrap();
        assert_eq!(native_mol, prep.to_vina_prepared_molecule().unwrap());

        let exported = export_ligand(
            prep.prepared(),
            ExportOptions {
                molecule_id: "reference-export",
                preparation_options: "native-reference-compare",
                hydrogens: prep.hydrogens(),
            },
        )
        .unwrap();
        let exported_mol = prepare_molecule(&exported.fdmol, &exported.pdbqt).unwrap();

        // Provenance keeps the raw SDF byte digest and marks native schema distinct from fdmol-v1.
        assert_eq!(native_mol.provenance.schema_version, GRAPH_POLICY);
        assert_ne!(native_mol.provenance.schema_version, SCHEMA_VERSION);
        assert_eq!(
            native_mol.provenance.input_sha256,
            sha256_hex(BUTANOL_V3000.as_bytes())
        );
        assert_ne!(
            native_mol.provenance.input_sha256,
            exported_mol.provenance.input_sha256
        );
        assert_eq!(native_mol.provenance.role, MoleculeRole::Ligand);
        assert_eq!(
            native_mol.provenance.typing_policy,
            NativeProfile::Vina.typing_policy()
        );
        assert_eq!(
            native_mol.provenance.hydrogen_policy,
            HydrogenPolicy::UnitedNonpolarPolarRetained
        );
        assert_eq!(
            native_mol.provenance.bond_source,
            BondSource::AuthoritativeGraph
        );
        assert_eq!(native_mol.reported_torsdof, None);
        assert_eq!(
            exported_mol.reported_torsdof,
            Some(native_mol.active_torsion_count)
        );

        // Source-to-retained identity mapping: C1..C4, O5 and polar H15 are retained in order;
        // nonpolar C-H atoms 6..=14 remain on NativeLigandPreparation::hydrogens as merged rows.
        let retained_ids: Vec<NativeAtomId> = native_mol.atoms.iter().map(|a| a.raw.id).collect();
        assert_eq!(
            retained_ids,
            vec![
                NativeAtomId::Source(AtomId(1)),
                NativeAtomId::Source(AtomId(2)),
                NativeAtomId::Source(AtomId(3)),
                NativeAtomId::Source(AtomId(4)),
                NativeAtomId::Source(AtomId(5)),
                NativeAtomId::Source(AtomId(15)),
            ]
        );
        assert_eq!(
            prep.hydrogens()
                .iter()
                .filter(|h| h.prepared_index.is_none())
                .map(|h| h.atom)
                .collect::<Vec<_>>(),
            (6..=14)
                .map(|id| NativeAtomId::Source(AtomId(id)))
                .collect::<Vec<_>>()
        );
        assert_eq!(native_mol.atoms[5].retained_parent_serial, Some(5));

        let expected_xs = [
            Some(XsAtomType::CH),
            Some(XsAtomType::CH),
            Some(XsAtomType::CH),
            Some(XsAtomType::CP),
            Some(XsAtomType::ODA),
            None,
        ];
        assert_eq!(
            native_mol
                .atoms
                .iter()
                .map(|a| a.xs_type)
                .collect::<Vec<_>>(),
            expected_xs
        );

        // Unquantized FP64 coordinate on C1.x is preserved exactly vs .3f PDBQT rounding.
        assert_eq!(
            native_mol.atoms[0].raw.position_angstrom.x.to_bits(),
            0.012345678912_f64.to_bits()
        );
        let exported_c1 = &exported_mol.atoms[exported_mol.serial_to_index[&1]];
        let quant_dx = (native_mol.atoms[0].raw.position_angstrom().x
            - exported_c1.raw.position_angstrom.x)
            .abs();
        assert!(quant_dx > 3.0e-4 && quant_dx <= PDBQT_DECIMAL_HALF_ULP);

        assert_eq!(native_mol.atoms.len(), exported_mol.atoms.len());
        assert_eq!(native_mol.bonds.len(), exported_mol.bonds.len());
        assert_eq!(
            native_mol.active_torsion_count,
            exported_mol.active_torsion_count
        );
        assert!(
            (native_mol.vina_effective_torsions - exported_mol.vina_effective_torsions).abs()
                <= 1e-12
        );

        let max_coord_norm = (3.0_f64).sqrt() * PDBQT_DECIMAL_HALF_ULP + 1e-12;
        for (i, native_atom) in native_mol.atoms.iter().enumerate() {
            let serial = (i + 1) as u32;
            assert_eq!(native_mol.serial_to_index[&serial], i);
            let exp_atom = &exported_mol.atoms[exported_mol.serial_to_index[&serial]];
            assert_eq!(native_atom.element, exp_atom.element);
            assert_eq!(native_atom.formal_charge, exp_atom.formal_charge);
            assert_eq!(native_atom.isotope, exp_atom.isotope);
            assert_eq!(
                native_atom.retained_parent_serial,
                exp_atom.retained_parent_serial
            );
            assert_eq!(native_atom.xs_type, exp_atom.xs_type);

            let delta = native_atom.raw.position_angstrom() - exp_atom.raw.position_angstrom;
            assert!(
                delta.x.abs() <= PDBQT_DECIMAL_HALF_ULP + 1e-12
                    && delta.y.abs() <= PDBQT_DECIMAL_HALF_ULP + 1e-12
                    && delta.z.abs() <= PDBQT_DECIMAL_HALF_ULP + 1e-12
                    && delta.norm() <= max_coord_norm
            );
            assert!(
                (native_atom.raw.partial_charge_e - exp_atom.raw.partial_charge).abs()
                    <= PDBQT_DECIMAL_HALF_ULP + 1e-12
            );
        }

        let serial_of_native = |idx: usize| (idx + 1) as u32;
        let serial_of_export = |idx: usize| exported_mol.atoms[idx].raw.serial;
        let mut native_bonds: Vec<_> = native_mol
            .bonds
            .iter()
            .map(|b| {
                let (sa, sb) = (serial_of_native(b.atom_a), serial_of_native(b.atom_b));
                ((sa.min(sb), sa.max(sb)), b.order, b.aromatic, b.rotatable)
            })
            .collect();
        let mut exported_bonds: Vec<_> = exported_mol
            .bonds
            .iter()
            .map(|b| {
                let (sa, sb) = (serial_of_export(b.atom_a), serial_of_export(b.atom_b));
                ((sa.min(sb), sa.max(sb)), b.order, b.aromatic, b.rotatable)
            })
            .collect();
        native_bonds.sort_by_key(|entry| entry.0);
        exported_bonds.sort_by_key(|entry| entry.0);
        assert_eq!(native_bonds, exported_bonds);

        assert_eq!(native_mol.branches.len(), exported_mol.branches.len());
        for (nb, eb) in native_mol.branches.iter().zip(&exported_mol.branches) {
            assert_eq!(nb.parent_serial, eb.parent_serial);
            assert_eq!(nb.child_serial, eb.child_serial);
            assert_eq!(nb.parent_branch, eb.parent_branch);
            let mut n_sub: Vec<u32> = nb
                .subtree_atom_indices
                .iter()
                .map(|&idx| serial_of_native(idx))
                .collect();
            let mut e_sub: Vec<u32> = eb
                .subtree_atom_indices
                .iter()
                .map(|&idx| serial_of_export(idx))
                .collect();
            n_sub.sort_unstable();
            e_sub.sort_unstable();
            assert_eq!(n_sub, e_sub);
        }

        for s1 in 1..=(native_mol.atoms.len() as u32) {
            for s2 in 1..=(native_mol.atoms.len() as u32) {
                let (ni, nj) = (
                    native_mol.serial_to_index[&s1],
                    native_mol.serial_to_index[&s2],
                );
                let (ei, ej) = (
                    exported_mol.serial_to_index[&s1],
                    exported_mol.serial_to_index[&s2],
                );
                assert_eq!(
                    native_mol.is_fixed_distance_pair(ni, nj),
                    exported_mol.is_fixed_distance_pair(ei, ej)
                );
                assert_eq!(
                    native_mol.is_excluded_intra_pair(ni, nj),
                    exported_mol.is_excluded_intra_pair(ei, ej)
                );
            }
        }

        // Generic kinematics, direct scoring and grid scoring against pinned 3ptb receptor.
        let native_kin = native_mol.to_kinematics().unwrap();
        assert_eq!(&native_kin, prep.prepared().kinematics());
        let receptor =
            load_prepared_molecule(&repo_fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
        let search_box =
            SearchBox::new(Vec3::new(1.5, 5.0, 16.0), Vec3::new(40.0, 40.0, 40.0)).unwrap();
        let native_sys = build_molecular_system(
            &receptor,
            &native_mol,
            search_box,
            VinaPairScorer::default(),
        )
        .unwrap();
        let direct_xs_sys = prep.prepared().xs_system(&receptor, search_box).unwrap();
        let exported_sys = build_molecular_system(
            &receptor,
            &exported_mol,
            search_box,
            VinaPairScorer::default(),
        )
        .unwrap();

        let id_eval = native_sys.evaluate_direct(&Pose::identity(2)).unwrap();
        assert_eq!(
            id_eval,
            direct_xs_sys.evaluate_direct(&Pose::identity(2)).unwrap()
        );
        let native_reported = report_score(
            &id_eval.breakdown,
            ReportingMode::ScoreOnly,
            TorsionAccounting {
                vina_effective_torsions: native_mol.vina_effective_torsions,
                active_torsion_count: native_mol.active_torsion_count,
                reported_torsdof: native_mol.reported_torsdof,
            },
            VINA_ROTATIONAL_WEIGHT,
        )
        .unwrap();
        let exported_id_eval = exported_sys.evaluate_direct(&Pose::identity(2)).unwrap();
        let exported_reported = report_score(
            &exported_id_eval.breakdown,
            ReportingMode::ScoreOnly,
            TorsionAccounting {
                vina_effective_torsions: exported_mol.vina_effective_torsions,
                active_torsion_count: exported_mol.active_torsion_count,
                reported_torsdof: exported_mol.reported_torsdof,
            },
            VINA_ROTATIONAL_WEIGHT,
        )
        .unwrap();
        assert_ne!(
            native_reported.intermolecular.to_bits(),
            exported_reported.intermolecular.to_bits()
        );
        assert!(
            (native_reported.intermolecular - exported_reported.intermolecular).abs() <= 5.0e-3
                && (native_reported.intramolecular - exported_reported.intramolecular).abs()
                    <= 1.0e-4
                && (native_reported.reported_score - exported_reported.reported_score).abs()
                    <= 5.0e-3
        );

        let chart = LocalChart::new(Pose::identity(2)).unwrap();
        let z = [0.15, -0.10, 0.22, 0.08, -0.06, 0.09, 0.25, -0.30];
        let chart_pose = chart.pose_at(&z).unwrap();
        let native_direct = native_sys.evaluate_direct(&chart_pose).unwrap();
        assert_eq!(
            native_direct,
            direct_xs_sys.evaluate_direct(&chart_pose).unwrap()
        );
        let exported_direct = exported_sys.evaluate_direct(&chart_pose).unwrap();
        assert!(
            (native_direct.breakdown.search_objective - exported_direct.breakdown.search_objective)
                .abs()
                <= 1.0e-2
        );

        let grid = ReceptorGrid::build_with_profile(
            &native_sys,
            &receptor.provenance.input_sha256,
            &receptor.provenance.typing_policy,
            0.375,
            ScoringProfileId::Vina,
        )
        .unwrap();
        let native_grid = native_sys.evaluate_grid(&grid, &chart_pose).unwrap();
        let exported_grid = exported_sys.evaluate_grid(&grid, &chart_pose).unwrap();
        assert!(
            (native_grid.breakdown.search_objective - exported_grid.breakdown.search_objective)
                .abs()
                <= 1.0e-2
        );
    }

    #[test]
    fn rejects_non_vina_profiles_and_relative_mass_isotopes() {
        for profile in [
            NativeProfile::Vinardo,
            NativeProfile::Ad4,
            NativeProfile::FerrumS0,
        ] {
            let prep = prepare_sdf_ligand(
                BUTANOL_V3000.as_bytes(),
                SdfVersion::V3000,
                NativeLigandOptions {
                    profile,
                    hydrogen_addition: HydrogenAddition::ExplicitOnly,
                },
            )
            .unwrap();
            let err = prep.to_vina_prepared_molecule().unwrap_err();
            assert!(
                matches!(err, NativePreparedLigandError::UnsupportedProfile(found) if found == profile)
            );
        }

        // V2000 relative mass difference (+1 in columns 35-36) has no absolute u16 mass number.
        let v2000_mass_diff = "relative mass difference
     FerrumDock     3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    1.2391    0.0000    0.0123 O   0  0  0  0  0  0
   -0.5667    0.9502   -0.0012 H   0  0  0  0  0  0
    0.0135    0.0000    0.0013 C   1  0  0  0  0  4
   -0.5688   -0.9539    0.0000 H   0  0  0  0  0  0
  3  2  1  0
  1  3  2  0
  4  3  1  0
M  END
$$$$
";
        let prep = prepare_sdf_ligand(
            v2000_mass_diff.as_bytes(),
            SdfVersion::V2000,
            NativeLigandOptions {
                profile: NativeProfile::Vina,
                hydrogen_addition: HydrogenAddition::ExplicitOnly,
            },
        )
        .unwrap();
        let err = adapt_vina_ligand(&prep).unwrap_err();
        assert!(matches!(
            err,
            NativePreparedLigandError::UnsupportedIsotope {
                atom: NativeAtomId::Source(AtomId(3)),
                isotope: Isotope::MassDifference(1),
            }
        ));
    }
    fn v3000_fixture(
        atoms: &[(&str, [f64; 3], &str)],
        bonds: &[(u8, usize, usize)],
        chiral: bool,
    ) -> String {
        let mut text = format!(
            "typed adapter fixture\n     FerrumDock     3D\n\n  0  0  0  0  0  0            999 V3000\nM  V30 BEGIN CTAB\nM  V30 COUNTS {} {} 0 0 {}\nM  V30 BEGIN ATOM\n",
            atoms.len(),
            bonds.len(),
            u8::from(chiral)
        );
        for (i, (symbol, [x, y, z], options)) in atoms.iter().enumerate() {
            text.push_str(&format!(
                "M  V30 {} {symbol} {x} {y} {z} 0{options}\n",
                i + 1
            ));
        }
        text.push_str("M  V30 END ATOM\nM  V30 BEGIN BOND\n");
        for (i, (order, a, b)) in bonds.iter().enumerate() {
            text.push_str(&format!("M  V30 {} {order} {a} {b}\n", i + 1));
        }
        text.push_str("M  V30 END BOND\nM  V30 END CTAB\nM  END\n$$$$\n");
        text
    }

    fn bits(p: Vec3) -> [u64; 3] {
        [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]
    }

    #[test]
    fn complete_valence_generated_polar_h_and_merged_nonpolar_lineage_are_exact() {
        // Heavy-only propan-1-ol: H5 on O is retained, seven C-H are merged.
        let heavy = [
            ("C", [0.012345678912, 0.0, 0.0], ""),
            ("C", [1.53, 0.0, 0.0], ""),
            ("C", [2.04, 1.44, 0.0], ""),
            ("O", [3.47, 1.43, 0.0], ""),
        ];
        let text = v3000_fixture(&heavy, &[(1, 1, 2), (1, 2, 3), (1, 3, 4)], false);
        let prep = prepare_sdf_ligand(
            text.as_bytes(),
            SdfVersion::V3000,
            NativeLigandOptions {
                profile: NativeProfile::Vina,
                hydrogen_addition: HydrogenAddition::CompleteValence,
            },
        )
        .unwrap();
        let mol = adapt_vina_ligand(&prep).unwrap();
        assert_eq!(mol.provenance.input_sha256, sha256_hex(text.as_bytes()));

        // Source heavy atoms keep SDF ids and exact FP64 source coordinates.
        let source_ids: Vec<_> = mol.atoms.iter().map(|a| a.raw.id).collect();
        assert_eq!(mol.atoms.len(), 5);
        for (i, id) in (1..=4).map(|n| NativeAtomId::Source(AtomId(n))).enumerate() {
            assert_eq!(source_ids[i], id);
            assert_eq!(
                bits(mol.atoms[i].raw.position_angstrom),
                bits(prep.state().atoms[i].position)
            );
        }
        assert_eq!(
            mol.atoms[0].raw.position_angstrom.x.to_bits(),
            0.012345678912_f64.to_bits()
        );

        // Exactly one retained generated polar H, attached to the O parent.
        let polar_id = NativeAtomId::GeneratedHydrogen {
            parent: AtomId(4),
            ordinal: 1,
        };
        assert_eq!(source_ids[4], polar_id);
        let polar = &mol.atoms[4];
        assert_eq!(polar.element, Element::H);
        assert_eq!(polar.retained_parent_serial, Some(4));
        assert_eq!(polar.xs_type, None);
        let rows = prep.hydrogens();
        let retained: Vec<_> = rows.iter().filter(|r| r.prepared_index.is_some()).collect();
        assert_eq!(retained.len(), 1);
        assert_eq!(retained[0].atom, polar_id);
        assert_eq!(retained[0].parent, AtomId(4));
        assert_eq!(retained[0].prepared_index, Some(4));
        assert_eq!(
            bits(retained[0].position_angstrom),
            bits(polar.raw.position_angstrom)
        );
        assert_eq!(retained[0].transferred_charge_e, 0.0);
        assert_eq!(
            polar.raw.partial_charge_e.to_bits(),
            prep.prepared().atoms()[4].partial_charge_e.to_bits()
        );
        assert!(polar.raw.partial_charge_e > 0.0);

        // Seven nonpolar C-H are merged: lineage rows only, with charge moved onto the parent
        // and no retained atom or XS site.
        let merged: Vec<_> = rows.iter().filter(|r| r.prepared_index.is_none()).collect();
        assert_eq!(merged.len(), 7);
        let mut per_parent = BTreeMap::new();
        for row in &merged {
            assert!(
                matches!(row.atom, NativeAtomId::GeneratedHydrogen { parent, .. } if parent == row.parent)
            );
            assert!(row.parent.0 <= 3);
            *per_parent.entry(row.parent).or_insert(0usize) += 1;
        }
        assert_eq!(
            per_parent,
            BTreeMap::from([(AtomId(1), 3), (AtomId(2), 2), (AtomId(3), 2)])
        );
        let transferred: f64 = merged.iter().map(|r| r.transferred_charge_e).sum();
        assert!(transferred > 0.0);
        let unmerged_total: f64 = prep
            .charges()
            .unmerged_charges_e
            .iter()
            .map(|(_, q)| q)
            .sum();
        let retained_total: f64 = mol.atoms.iter().map(|a| a.raw.partial_charge_e).sum();
        assert!((unmerged_total - retained_total).abs() <= 1e-12);
        assert!((prep.charges().partial_total_e - retained_total).abs() <= 1e-12);

        // The stereo atom list still addresses merged and generated hydrogens.
        assert_eq!(prep.stereo_atom_ids().len(), 4 + rows.len());
        assert_eq!(mol.active_torsion_count, prep.prepared().torsions().active);
    }

    #[test]
    fn charged_and_chiral_topologies_keep_formal_charge_and_stereo_scope() {
        // Methylammonium: formal +1 on N survives; all C-H and N-H are generated H.
        let ammonium = v3000_fixture(
            &[
                ("C", [-0.715, -0.0066, -0.0525], ""),
                ("N", [0.7177, -0.0326, 0.0017], " CHG=1"),
            ],
            &[(1, 1, 2)],
            false,
        );
        let prep = prepare_sdf_ligand(
            ammonium.as_bytes(),
            SdfVersion::V3000,
            NativeLigandOptions {
                profile: NativeProfile::Vina,
                hydrogen_addition: HydrogenAddition::CompleteValence,
            },
        )
        .unwrap();
        let mol = adapt_vina_ligand(&prep).unwrap();
        assert_eq!(mol.atoms[1].element, Element::N);
        assert_eq!(mol.atoms[1].formal_charge, Some(1));
        assert_eq!(mol.atoms[1].raw.formal_charge, 1);
        assert_eq!(prep.charges().formal_total_e, 1);
        assert!(mol.atoms.iter().filter(|a| a.element == Element::H).count() == 3);
        assert!(mol
            .atoms
            .iter()
            .filter(|a| a.element == Element::H)
            .all(|a| a.retained_parent_serial == Some(2)
                && matches!(a.raw.id, NativeAtomId::GeneratedHydrogen { parent, .. } if parent == AtomId(2))));
        let retained_total: f64 = mol.atoms.iter().map(|a| a.raw.partial_charge_e).sum();
        assert!((retained_total - prep.charges().partial_total_e).abs() <= 1e-12);

        // Explicit-H absolute tetrahedral CHFClBr: parity and neighbor order stay attached to
        // source identities; the adapter neither reorders nor drops atoms.
        let chiral = v3000_fixture(
            &[
                ("C", [0.0, 0.0, 0.0], " CFG=2"),
                ("F", [0.8, 0.8, 0.8], ""),
                ("Cl", [1.0, -1.0, -1.0], ""),
                ("Br", [-1.1, 1.1, -1.1], ""),
                ("H", [-0.63, -0.63, 0.63], ""),
            ],
            &[(1, 1, 2), (1, 1, 3), (1, 1, 4), (1, 1, 5)],
            true,
        );
        let prep = prepare_sdf_ligand(
            chiral.as_bytes(),
            SdfVersion::V3000,
            NativeLigandOptions {
                profile: NativeProfile::Vina,
                hydrogen_addition: HydrogenAddition::ExplicitOnly,
            },
        )
        .unwrap();
        let mol = adapt_vina_ligand(&prep).unwrap();
        assert_eq!(prep.stereo().tetrahedral_centers.len(), 1);
        let center = &prep.stereo().tetrahedral_centers[0];
        assert_eq!(center.parity, crate::stereo::ChiralParity::Ccw);
        assert_eq!(center.neighbors, vec![1, 2, 3, 4]);
        let ids = prep.stereo_atom_ids();
        assert_eq!(ids[center.center_atom], NativeAtomId::Source(AtomId(1)));
        assert_eq!(
            center.neighbors.iter().map(|&n| ids[n]).collect::<Vec<_>>(),
            (2..=5)
                .map(|n| NativeAtomId::Source(AtomId(n)))
                .collect::<Vec<_>>()
        );
        // Stereo covers the full source graph; the united-atom H is merged out of the molecule.
        assert_eq!(ids.len(), 5);
        assert_eq!(
            mol.atoms.iter().map(|a| a.raw.id).collect::<Vec<_>>(),
            vec![
                NativeAtomId::Source(AtomId(1)),
                NativeAtomId::Source(AtomId(2)),
                NativeAtomId::Source(AtomId(3)),
                NativeAtomId::Source(AtomId(4)),
            ]
        );
        assert_eq!(prep.hydrogens().len(), 1);
        assert_eq!(prep.hydrogens()[0].prepared_index, None);
        assert_eq!(prep.hydrogens()[0].parent, AtomId(1));
    }

    #[test]
    fn rejects_coherently_relabeled_merged_hydrogen_parent() {
        let prep = prepare_sdf_ligand(
            BUTANOL_V3000.as_bytes(),
            SdfVersion::V3000,
            NativeLigandOptions {
                profile: NativeProfile::Vina,
                hydrogen_addition: HydrogenAddition::ExplicitOnly,
            },
        )
        .unwrap();
        let mut relabeled = prep.clone();
        let row = &mut relabeled.hydrogens[0];
        assert_eq!(row.atom, NativeAtomId::Source(AtomId(6)));
        assert_eq!(row.parent, AtomId(1));
        assert_eq!(row.prepared_index, None);
        let transfer = row.transferred_charge_e;
        row.parent = AtomId(2);
        for (id, q) in &mut relabeled.charges.unmerged_charges_e {
            if *id == NativeAtomId::Source(AtomId(1)) {
                *q += transfer;
            } else if *id == NativeAtomId::Source(AtomId(2)) {
                *q -= transfer;
            }
        }
        let err = adapt_vina_ligand(&relabeled).unwrap_err();
        assert!(
            matches!(
                err,
                NativePreparedLigandError::InconsistentPreparation(msg)
                    if msg.contains("explicit-H topology")
            ),
            "expected explicit-H topology mismatch, got {err:?}"
        );
    }
}
