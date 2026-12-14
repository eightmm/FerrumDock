//! Authoritative single-record 3D SDF preparation and native scoring inputs.

#![forbid(unsafe_code)]

pub(crate) use graph::{Graph as NativeGraph, Hybrid, TopologyAtom};
pub mod export;
mod graph;
mod hydrogens;
pub mod prepared;
mod scoring;
mod stereochemistry;
pub use prepared::{adapt_vina_ligand, NativePreparedLigandError};
pub(crate) use stereochemistry::constitutional_classes;

use crate::gateway::{
    apply_preparation_policy, parse_sdf_v2000, parse_sdf_v3000, AtomId, ChemicalState,
    ComponentPolicy, CoordinatePolicy, FormalChargePolicy, Isotope, PolicyError, PreparationMode,
    PreparationPolicy, ProtonationPolicy, SdfError, SdfRecord, SdfVersion, StateError,
    ValidatedChemicalState,
};
use crate::stereo::{ChiralParity, StereoError, StereoMetadata};
use crate::{Bond, Element, HydrogenPolicy, TypingError};
use fd_core::{EvalError, MolecularKinematics, Vec3};
use std::fmt;

pub const MAX_SDF_BYTES: usize = 256 * 1024;
pub const MAX_SOURCE_ATOMS: usize = 256;
pub const MAX_SOURCE_BONDS: usize = 512;
pub const GRAPH_POLICY: &str = "native-sdf-graph-v1";
pub const HYDROGEN_GEOMETRY: &str = "native-local-h-v1";
pub const TORSION_POLICY: &str = "native-acyclic-heavy-rotors-v1";
/// Default: tetrahedral parity requires the CTfile chiral flag.
pub const STEREO_POLICY_STRICT: &str = "native-stereo-chiral-flag-v1";
/// Opt-in: see [`NativeStereoPolicy::ObservedV2000CarbonParity3d`].
pub const STEREO_POLICY_OBSERVED_CARBON: &str = "native-stereo-v2000-observed-carbon-parity-3d-v1";
/// Explicit phosphorus option of [`prepare_sdf_ligand_with_observed_phosphorus`].
pub const STEREO_POLICY_OBSERVED_PHOSPHORUS: &str =
    "native-stereo-v2000-observed-neutral-oxo-pv-parity-3d-v1";
/// The same option composed with [`NativeStereoPolicy::ObservedV2000CarbonParity3d`].
pub const STEREO_POLICY_OBSERVED_CARBON_AND_PHOSPHORUS: &str =
    "native-stereo-v2000-observed-carbon-and-neutral-oxo-pv-parity-3d-v1";
/// Coordinate frame of every parity comparison: the source atom-block rows,
/// unmodified, in angstroms, never re-embedded. A center with one implicit H
/// (three source neighbors plus one locally derived H) is evaluated on the
/// source heavy-atom rows plus that derived H position; the parity sign comes
/// from the source rows alone.
pub const STEREO_COORDINATES: &str = "source-atom-block-3d-angstrom-v1";

/// How explicit atom parity is reconciled with the CTfile chiral flag.
///
/// Selected separately from [`NativeLigandOptions`] so existing options values,
/// struct literals and option-derived identities keep their strict meaning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NativeStereoPolicy {
    /// Parity is admitted only under a set chiral flag (the historical rule).
    #[default]
    Strict,
    /// V2000 only. With the chiral flag clear, an ordinary neutral carbon
    /// center whose explicit atom parity is 1 or 2 is admitted when the source
    /// coordinates independently reproduce that parity and are robustly
    /// tetrahedral (all four neighbor directions enclose the center, each
    /// sub-volume at least [`OBSERVED_PARITY_MIN_SUBVOLUME`]). This reads the
    /// parity as observed from the 3D atom block, not as an absolute
    /// declaration; every other center, annotation and dialect stays strict.
    ObservedV2000CarbonParity3d,
}

impl NativeStereoPolicy {
    pub const fn identifier(self) -> &'static str {
        match self {
            Self::Strict => STEREO_POLICY_STRICT,
            Self::ObservedV2000CarbonParity3d => STEREO_POLICY_OBSERVED_CARBON,
        }
    }
}

/// Minimum |det| of every three unit neighbor directions (ideal tetrahedron
/// 0.770; a planar or collapsed center is 0).
pub const OBSERVED_PARITY_MIN_SUBVOLUME: f64 = 0.25;

/// Receipt for one neutral all-oxygen P(V) tetrahedral center admitted only
/// through observed 3D V2000 parity (chiral flag clear). Source IDs are 1-based
/// atom-block rows; `prepared_*` are verified indices into
/// [`PreparedLigandSystem::atoms`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObservedPhosphorusCenter {
    pub center: AtomId,
    /// Four oxygen neighbors in ascending source order (reference frame of `parity`).
    pub ordered_neighbors: [AtomId; 4],
    pub terminal_oxo: AtomId,
    /// Terminal `P-OH` oxygen and its observed source hydrogen.
    pub hydroxyl_oxygen: AtomId,
    pub hydroxyl_hydrogen: AtomId,
    /// Singly bonded bridging oxygens (`P-O-C` or `P-O-P`) in ascending source order.
    pub bridging_oxygens: [AtomId; 2],
    /// Raw V2000 atom-block stereo parity (`1` or `2`).
    pub source_parity: u8,
    /// Validated 3D handedness in the `ordered_neighbors` frame.
    pub parity: ChiralParity,
    pub prepared_center: usize,
    /// Prepared indices parallel to `ordered_neighbors`.
    pub prepared_ordered_neighbors: [usize; 4],
}

/// Result of [`prepare_sdf_ligand_with_observed_phosphorus`]. The wrapped
/// preparation is what the ordinary entry points produce, except that its
/// source `stereo()` also carries the admitted phosphorus centers and it
/// records the phosphorus option itself (see
/// [`NativeLigandPreparation::phosphorus_policy_identifier`]), so the receipt
/// survives [`Self::preparation`] and [`Self::into_preparation`].
#[derive(Clone, Debug)]
pub struct NativePhosphorusPreparation {
    preparation: NativeLigandPreparation,
}

impl NativePhosphorusPreparation {
    pub fn preparation(&self) -> &NativeLigandPreparation {
        &self.preparation
    }
    pub fn into_preparation(self) -> NativeLigandPreparation {
        self.preparation
    }
    /// Identifier of the phosphorus option (and any composed carbon option).
    pub fn policy_identifier(&self) -> &'static str {
        self.phosphorus().policy_identifier
    }
    pub fn observed_phosphorus_centers(&self) -> &[ObservedPhosphorusCenter] {
        &self.phosphorus().centers
    }
    fn phosphorus(&self) -> &PhosphorusProvenance {
        self.preparation
            .observed_phosphorus
            .as_ref()
            .expect("constructed only with the phosphorus option")
    }
}

/// The phosphorus option's identifier and its full receipt, recorded only when
/// the option was requested.
#[derive(Clone, Debug)]
struct PhosphorusProvenance {
    policy_identifier: &'static str,
    centers: Vec<ObservedPhosphorusCenter>,
}

/// Resolved stereo policy and what it actually relied on. Strict records stay
/// distinguishable from opt-in ones even when no center needed the relaxation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StereoProvenance {
    pub policy: NativeStereoPolicy,
    pub policy_identifier: &'static str,
    pub coordinates: &'static str,
    /// Centers admitted only through observed parity (chiral flag clear).
    pub observed_parity_centers: Vec<NativeAtomId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeProfile {
    Vina,
    Vinardo,
    Ad4,
    FerrumS0,
}

impl NativeProfile {
    pub const fn hydrogen_policy(self) -> HydrogenPolicy {
        match self {
            Self::Vina | Self::Vinardo | Self::Ad4 => HydrogenPolicy::UnitedNonpolarPolarRetained,
            Self::FerrumS0 => HydrogenPolicy::ExplicitAll,
        }
    }

    pub const fn typing_policy(self) -> &'static str {
        match self {
            Self::Vina | Self::Vinardo => "native-ad-context-xs-v1",
            Self::Ad4 => "native-ad4-v1",
            Self::FerrumS0 => "ferrum-s0-heavy-elements-v1",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HydrogenAddition {
    /// Require the source to explicitly list every hydrogen.
    ExplicitOnly,
    /// Complete the supported CTfile valence without changing formal charges
    /// or heavy-atom geometry. The caller selects this policy explicitly.
    CompleteValence,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeLigandOptions {
    pub profile: NativeProfile,
    pub hydrogen_addition: HydrogenAddition,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NativeAtomId {
    Source(AtomId),
    GeneratedHydrogen { parent: AtomId, ordinal: u8 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct NativeAtom {
    pub id: NativeAtomId,
    pub element: Element,
    pub position_angstrom: Vec3,
    pub formal_charge: i8,
    pub isotope: Isotope,
    pub partial_charge_e: f64,
    pub rigid_fragment: usize,
}

/// One row for every supplied or generated H, including retained polar H.
#[derive(Clone, Debug, PartialEq)]
pub struct HydrogenProvenance {
    pub atom: NativeAtomId,
    pub parent: AtomId,
    pub position_angstrom: Vec3,
    pub isotope: Isotope,
    pub prepared_index: Option<usize>,
    pub transferred_charge_e: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartialChargeModel {
    /// Twelve RDKit Gasteiger steps on supported neutral orbital environments.
    RdkitGasteiger12V1,
    /// Native orbital and resonance assignments outside the AD4 scoring domain.
    ApproximateSigmaV1,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChargeProvenance {
    pub model: PartialChargeModel,
    pub formal_total_e: i32,
    pub partial_total_e: f64,
    pub iterations: u32,
    /// Full explicit graph order before profile-owned charge transfer.
    pub unmerged_charges_e: Vec<(NativeAtomId, f64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceBondPerception {
    pub ring: bool,
    pub aromatic: bool,
    pub amide: bool,
    pub conjugated_single: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorsionCounts {
    pub active: usize,
    /// Generated by the native torsion policy. SDF carries no TORSDOF field.
    pub torsdof: usize,
    pub vina_effective: f64,
}

#[derive(Clone, Debug)]
pub struct NativeLigandPreparation {
    source: SdfRecord,
    state: ChemicalState,
    perception: Vec<SourceBondPerception>,
    stereo: StereoMetadata,
    stereo_provenance: StereoProvenance,
    observed_phosphorus: Option<PhosphorusProvenance>,
    stereo_atom_ids: Vec<NativeAtomId>,
    hydrogens: Vec<HydrogenProvenance>,
    charges: ChargeProvenance,
    prepared: PreparedLigandSystem,
    options: NativeLigandOptions,
    hydrogen_geometry_policy: &'static str,
    torsion_policy: &'static str,
}

impl NativeLigandPreparation {
    pub fn source(&self) -> &SdfRecord {
        &self.source
    }
    pub fn state(&self) -> &ChemicalState {
        &self.state
    }
    /// Source bond order, with ring/aromatic/conjugation annotations.
    pub fn perception(&self) -> &[SourceBondPerception] {
        &self.perception
    }
    /// Indices refer to `stereo_atom_ids`, before nonpolar H merging.
    pub fn stereo(&self) -> &StereoMetadata {
        &self.stereo
    }
    /// Carbon policy only; independent of the phosphorus option below.
    pub fn stereo_provenance(&self) -> &StereoProvenance {
        &self.stereo_provenance
    }
    /// `None` when prepared without the phosphorus option (every ordinary
    /// entry point); otherwise [`STEREO_POLICY_OBSERVED_PHOSPHORUS`] or
    /// [`STEREO_POLICY_OBSERVED_CARBON_AND_PHOSPHORUS`], even when no
    /// phosphorus center was admitted.
    pub fn phosphorus_policy_identifier(&self) -> Option<&'static str> {
        self.observed_phosphorus
            .as_ref()
            .map(|receipt| receipt.policy_identifier)
    }
    /// `None` when prepared without the phosphorus option; `Some(&[])` when it
    /// was requested and admitted no center.
    pub fn observed_phosphorus_centers(&self) -> Option<&[ObservedPhosphorusCenter]> {
        self.observed_phosphorus
            .as_ref()
            .map(|receipt| receipt.centers.as_slice())
    }
    pub fn stereo_atom_ids(&self) -> &[NativeAtomId] {
        &self.stereo_atom_ids
    }
    pub fn hydrogens(&self) -> &[HydrogenProvenance] {
        &self.hydrogens
    }
    pub fn charges(&self) -> &ChargeProvenance {
        &self.charges
    }
    pub fn prepared(&self) -> &PreparedLigandSystem {
        &self.prepared
    }
    pub fn hydrogen_geometry_policy(&self) -> &'static str {
        self.hydrogen_geometry_policy
    }
    pub fn torsion_policy(&self) -> &'static str {
        self.torsion_policy
    }
    pub fn options(&self) -> NativeLigandOptions {
        self.options
    }
}

/// Validated native ligand input with immutable topology, pose and typing.
#[derive(Clone, Debug)]
pub struct PreparedLigandSystem {
    atoms: Vec<NativeAtom>,
    bonds: Vec<Bond>,
    kinematics: MolecularKinematics,
    root_atoms: Vec<usize>,
    torsions: TorsionCounts,
    bonded_exclusions: std::collections::BTreeMap<(usize, usize), u8>,
    charge_model: PartialChargeModel,
    typing: scoring::Typing,
}

impl PreparedLigandSystem {
    pub fn atoms(&self) -> &[NativeAtom] {
        &self.atoms
    }
    /// Prepared bond orders use the perceived aromatic representation.
    pub fn bonds(&self) -> &[Bond] {
        &self.bonds
    }
    pub fn kinematics(&self) -> &MolecularKinematics {
        &self.kinematics
    }
    pub fn root_atoms(&self) -> &[usize] {
        &self.root_atoms
    }
    pub fn torsions(&self) -> TorsionCounts {
        self.torsions
    }
    pub fn bonded_exclusions(&self) -> &std::collections::BTreeMap<(usize, usize), u8> {
        &self.bonded_exclusions
    }
}

#[derive(Debug)]
pub enum NativeLigandError {
    Limit(&'static str),
    Source(crate::gateway::NativeLigandRejection),
    Sdf(SdfError),
    State(StateError),
    Admission(crate::gateway::NativeLigandError),
    Policy(PolicyError),
    Atom(AtomId, &'static str),
    Bond(AtomId, AtomId, &'static str),
    Stereo(StereoError),
    Typing(TypingError),
    Evaluation(EvalError),
    InvalidPartialCharges,
}

impl fmt::Display for NativeLigandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Limit(detail) => f.write_str(detail),
            Self::Source(reason) => write!(f, "ligand source rejected ({reason:?})"),
            Self::Sdf(err) => err.fmt(f),
            Self::State(err) => err.fmt(f),
            Self::Admission(err) => err.fmt(f),
            Self::Policy(err) => err.fmt(f),
            Self::Atom(id, detail) => write!(f, "ligand atom {}: {detail}", id.0),
            Self::Bond(a, b, detail) => write!(f, "ligand bond {}–{}: {detail}", a.0, b.0),
            Self::Stereo(err) => err.fmt(f),
            Self::Typing(err) => err.fmt(f),
            Self::Evaluation(err) => err.fmt(f),
            Self::InvalidPartialCharges => f.write_str(
                "native partial charges exceed bounds or violate total charge conservation",
            ),
        }
    }
}

impl std::error::Error for NativeLigandError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sdf(err) => Some(err),
            Self::State(err) => Some(err),
            Self::Admission(err) => Some(err),
            Self::Policy(err) => Some(err),
            Self::Stereo(err) => Some(err),
            Self::Typing(err) => Some(err),
            Self::Evaluation(err) => Some(err),
            _ => None,
        }
    }
}

/// Prepare one complete 3D connection table. `version` explicitly selects the
/// CTfile dialect. A second record (even a duplicate) fails the single input
/// contract. A standalone MOL record may omit the SDF record separator.
pub fn prepare_sdf_ligand(
    bytes: &[u8],
    version: SdfVersion,
    options: NativeLigandOptions,
) -> Result<NativeLigandPreparation, NativeLigandError> {
    prepare_sdf_ligand_with_stereo_policy(bytes, version, options, NativeStereoPolicy::Strict)
}

/// As [`prepare_sdf_ligand`], with an explicit stereo policy. `Strict` is
/// identical to the default entry point.
pub fn prepare_sdf_ligand_with_stereo_policy(
    bytes: &[u8],
    version: SdfVersion,
    options: NativeLigandOptions,
    stereo_policy: NativeStereoPolicy,
) -> Result<NativeLigandPreparation, NativeLigandError> {
    prepare_inner(bytes, version, options, stereo_policy, false)
}

/// Opt-in admission of neutral nonisotopic P(V) centers bonded to four neutral
/// nonisotopic oxygens (one terminal `P=O`, one explicit source `P-OH`, two
/// distinct singly bonded bridging oxygens `P-O-C`/`P-O-P`) whose explicit
/// atom parity (1 or 2) is reproduced by robustly tetrahedral source geometry
/// with the chiral flag clear. V2000, Vina/Vinardo and
/// [`HydrogenAddition::ExplicitOnly`] only; every other phosphorus stereocenter
/// stays rejected. `carbon_policy` is applied independently, exactly as in
/// [`prepare_sdf_ligand_with_stereo_policy`].
pub fn prepare_sdf_ligand_with_observed_phosphorus(
    bytes: &[u8],
    version: SdfVersion,
    options: NativeLigandOptions,
    carbon_policy: NativeStereoPolicy,
) -> Result<NativePhosphorusPreparation, NativeLigandError> {
    let preparation = prepare_inner(bytes, version, options, carbon_policy, true)?;
    Ok(NativePhosphorusPreparation { preparation })
}

fn prepare_inner(
    bytes: &[u8],
    version: SdfVersion,
    options: NativeLigandOptions,
    stereo_policy: NativeStereoPolicy,
    observed_phosphorus: bool,
) -> Result<NativeLigandPreparation, NativeLigandError> {
    if bytes.len() > MAX_SDF_BYTES {
        return Err(NativeLigandError::Limit("native SDF byte limit exceeded"));
    }
    let mut document = match version {
        SdfVersion::V2000 => parse_sdf_v2000(bytes),
        SdfVersion::V3000 => parse_sdf_v3000(bytes),
    }
    .map_err(NativeLigandError::Sdf)?;
    let (
        admitted,
        AdmittedGeometry {
            graph,
            perception,
            stereo,
            observed_parity_centers,
            observed_phosphorus: phosphorus_centers,
        },
    ) = ValidatedChemicalState::from_preparation_document(
        &document,
        options.hydrogen_addition,
        stereo_policy,
        observed_phosphorus.then_some(options.profile),
    )?;
    let source = document.records.remove(0);
    let mut policy = PreparationPolicy::unspecified(PreparationMode::Strict, GRAPH_POLICY);
    policy.coordinates = CoordinatePolicy::Require3d;
    policy.protonation = ProtonationPolicy::RetainSupplied;
    policy.formal_charges = FormalChargePolicy::RetainSupplied;
    policy.components = ComponentPolicy::RequireSingle;
    let state = apply_preparation_policy(admitted.as_state(), &policy)
        .map_err(NativeLigandError::Policy)?;
    let stereo_atom_ids: Vec<_> = graph.atoms.iter().map(|atom| atom.id).collect();
    let stereo_provenance = StereoProvenance {
        policy: stereo_policy,
        policy_identifier: stereo_policy.identifier(),
        coordinates: STEREO_COORDINATES,
        observed_parity_centers: observed_parity_centers
            .into_iter()
            .map(|i| stereo_atom_ids[i])
            .collect(),
    };
    let NativeConformerPreparation {
        charges,
        hydrogens,
        prepared,
    } = prepare_conformer(graph, &perception, options.profile)?;
    let phosphorus_centers = phosphorus_centers
        .into_iter()
        .map(|c| map_phosphorus_center(c, &prepared))
        .collect::<Result<Vec<_>, _>>()?;
    // Presence follows the request, not the center count: zero is a receipt.
    let observed_phosphorus = observed_phosphorus.then(|| PhosphorusProvenance {
        policy_identifier: if stereo_policy == NativeStereoPolicy::ObservedV2000CarbonParity3d {
            STEREO_POLICY_OBSERVED_CARBON_AND_PHOSPHORUS
        } else {
            STEREO_POLICY_OBSERVED_PHOSPHORUS
        },
        centers: phosphorus_centers,
    });
    let preparation = NativeLigandPreparation {
        source,
        state,
        perception,
        stereo,
        stereo_provenance,
        observed_phosphorus,
        stereo_atom_ids,
        hydrogens,
        charges,
        prepared,
        options,
        hydrogen_geometry_policy: HYDROGEN_GEOMETRY,
        torsion_policy: TORSION_POLICY,
    };
    Ok(preparation)
}

/// Resolve source-indexed phosphorus/oxygen IDs to prepared atoms and verify
/// element, retained identity and the P-O bond in the prepared graph.
fn map_phosphorus_center(
    center: stereochemistry::ObservedPhosphorus,
    prepared: &PreparedLigandSystem,
) -> Result<ObservedPhosphorusCenter, NativeLigandError> {
    const BROKEN: NativeLigandError =
        NativeLigandError::Limit("observed phosphorus atoms are missing from the prepared ligand");
    let find = |id: AtomId, element: Element| {
        prepared
            .atoms()
            .iter()
            .position(|a| a.id == NativeAtomId::Source(id) && a.element == element)
            .ok_or(BROKEN)
    };
    let prepared_center = find(center.receipt.center, Element::P)?;
    let mut mapped = [0usize; 4];
    for (slot, id) in center.receipt.ordered_neighbors.iter().enumerate() {
        let o = find(*id, Element::O)?;
        let bonded = prepared.bonds().iter().any(|b| {
            (b.atom_a == prepared_center && b.atom_b == o)
                || (b.atom_a == o && b.atom_b == prepared_center)
        });
        if !bonded {
            return Err(BROKEN);
        }
        mapped[slot] = o;
    }
    Ok(ObservedPhosphorusCenter {
        prepared_center,
        prepared_ordered_neighbors: mapped,
        ..center.receipt
    })
}

pub(crate) struct AdmittedGeometry {
    graph: graph::Graph,
    perception: Vec<SourceBondPerception>,
    stereo: StereoMetadata,
    /// Graph indices of centers admitted only by observed parity.
    observed_parity_centers: Vec<usize>,
    observed_phosphorus: Vec<stereochemistry::ObservedPhosphorus>,
}

pub(crate) fn admit_geometry(
    state: &ChemicalState,
    record: &SdfRecord,
    version: SdfVersion,
    addition: HydrogenAddition,
    ring: &[bool],
    stereo_policy: NativeStereoPolicy,
    observed_phosphorus: Option<NativeProfile>,
) -> Result<AdmittedGeometry, NativeLigandError> {
    let (topology, perception) = graph::Graph::from_state(state, addition, Some(ring))?;
    let positions: Vec<_> = record.atoms.iter().map(|atom| atom.position).collect();
    let mut graph = topology.with_positions(&positions)?;
    hydrogens::complete(&mut graph, None)?;
    let phosphorus = observed_phosphorus
        .map(|profile| stereochemistry::PhosphorusAdmission { profile, addition });
    let (stereo, observed_parity_centers, observed_phosphorus) =
        stereochemistry::validate(&graph, record, version, stereo_policy, phosphorus)?;
    Ok(AdmittedGeometry {
        graph,
        perception,
        stereo,
        observed_parity_centers,
        observed_phosphorus,
    })
}

/// Profile-specific output of preparing one validated, ordered geometry.
#[derive(Clone, Debug)]
pub struct NativeConformerPreparation {
    pub charges: ChargeProvenance,
    pub hydrogens: Vec<HydrogenProvenance>,
    pub prepared: PreparedLigandSystem,
}

fn prepare_conformer(
    mut graph: graph::Graph,
    perception: &[SourceBondPerception],
    profile: NativeProfile,
) -> Result<NativeConformerPreparation, NativeLigandError> {
    let mut charges = hydrogens::assign_charges(&mut graph, perception)?;
    let hydrogens = hydrogens::apply_profile(&mut graph, profile, &mut charges)?;
    let prepared = graph.into_prepared(profile, charges.model)?;
    Ok(NativeConformerPreparation {
        charges,
        hydrogens,
        prepared,
    })
}

pub(crate) fn prepare_embedded(
    topology: &graph::Graph<TopologyAtom>,
    perception: &[SourceBondPerception],
    positions: &[Vec3],
    profile: NativeProfile,
) -> Result<NativeConformerPreparation, NativeLigandError> {
    let (source, generated) = positions
        .split_at_checked(topology.atoms.len())
        .ok_or(NativeLigandError::Limit("missing source atom coordinates"))?;
    let mut graph = topology.with_positions(source)?;
    hydrogens::complete(&mut graph, Some(generated))?;
    prepare_conformer(graph, perception, profile)
}
