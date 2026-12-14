use super::{
    aligned_rmsd, distance_bounds, metric, DistanceBounds, EmbeddingSource, Error, Graph, Origin,
    MAX_DG_CANDIDATES, PROFILE_ID,
};
use crate::gateway::{AtomId, AtomOrigin, ChemicalState, Isotope};
use crate::native_ligand::{
    ChargeProvenance, HydrogenProvenance, NativeAtom, NativeAtomId, NativeConformerPreparation,
    NativeLigandOptions, NativeProfile, PartialChargeModel,
};
use crate::stereo::{BondStereo, ChiralParity};
use crate::PreparedMolecule;
use fd_core::Vec3;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug)]
pub struct EmbedOptions {
    pub seed: u64,
    /// First logical candidate ID, independent of batch width and retention.
    pub first_member: u64,
    pub requested: usize,
    pub max_attempts: usize,
    pub rmsd_cutoff: f64,
}
impl Default for EmbedOptions {
    fn default() -> Self {
        Self {
            seed: 0,
            first_member: 0,
            requested: 1,
            max_attempts: 8,
            rmsd_cutoff: 0.35,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Conformer {
    source_state_id: String,
    pub member_id: u64,
    pub member_seed: u64,
    pub coordinates: Vec<Vec3>,
    pub refinement_steps: usize,
}
/// Seed of logical candidate `member_id` under run seed `seed`; the same rule
/// [`embed`] applies, so a stored label's deterministic relation to `seed` can
/// be checked without claiming [`embed`] was rerun.
pub fn derive_member_seed(seed: u64, member_id: u64) -> u64 {
    metric::mix(seed ^ metric::mix(member_id))
}

impl Conformer {
    pub fn source_state_id(&self) -> &str {
        &self.source_state_id
    }

    /// Bind this member to its source and check the current coordinates, including
    /// stereo, before applying native hydrogen, charge, torsion and typing policies.
    pub fn prepare(
        &self,
        graph: &Graph,
        profile: NativeProfile,
    ) -> Result<NativeConformerPreparation, Error> {
        if self.source_state_id != graph.source().state_id() {
            return Err(Error::Input("conformer and graph source identities differ"));
        }
        validate_conformer_geometry(&self.coordinates, graph)?;
        crate::native_ligand::prepare_embedded(
            &graph.topology,
            graph.perception(),
            &self.coordinates,
            profile,
        )
        .map_err(Error::chemistry)
    }
}

fn validate_conformer_geometry(coordinates: &[Vec3], graph: &Graph) -> Result<(), Error> {
    if coordinates.len() != graph.atoms().len() {
        return Err(Error::Geometry("conformer and explicit atom counts differ"));
    }
    let bounds = distance_bounds(graph)?;
    if !valid(coordinates, graph, &bounds, &restraints(graph)) {
        return Err(Error::Geometry(
            "conformer violates source geometry or stereochemistry",
        ));
    }
    Ok(())
}

fn admitted_smiles_state(graph: &Graph) -> Result<&ChemicalState<()>, Error> {
    let EmbeddingSource::Smiles { text, state } = graph.source() else {
        return Err(Error::Input(
            "embedded PreparedMolecule adapter admits SMILES sources only",
        ));
    };
    if state.provenance.source_sha256 != crate::sha256_hex(text.as_bytes())
        || state
            .atoms
            .iter()
            .any(|a| !matches!(a.origin, AtomOrigin::Smiles { .. }))
    {
        return Err(Error::Input("SMILES source state disagrees with its text"));
    }
    Ok(state)
}

fn explicit_atom_ids(graph: &Graph) -> Vec<NativeAtomId> {
    let mut ordinals = vec![0u8; graph.topology.atoms.len()];
    graph
        .atoms()
        .iter()
        .map(|atom| match atom.origin {
            Origin::Source(i) => NativeAtomId::Source(graph.topology.atoms[i].id),
            Origin::AddedHydrogen { parent } => {
                ordinals[parent] += 1;
                NativeAtomId::GeneratedHydrogen {
                    parent: graph.topology.atoms[parent].id,
                    ordinal: ordinals[parent],
                }
            }
        })
        .collect()
}

/// Reconstruct an authoritative Vina [`EmbeddedPreparedMember`] from an
/// admitted SMILES [`Graph`] and the explicit-atom coordinates persisted on a
/// stored molecule and hydrogen ledger, through the same native validation and
/// preparation path as [`Conformer::prepared_molecule`].
///
/// Equality with the persisted molecule, ledgers and explicit-H atom map proves
/// every derived field (typing, torsion tree, charges, ledgers, provenance) is
/// what the preparation policy produces without re-embedding. The member label
/// is copied, not attested.
pub fn rederive_member(
    graph: &Graph,
    molecule: &PreparedMolecule<NativeAtom>,
    hydrogens: &[HydrogenProvenance],
    member_id: u64,
    member_seed: u64,
) -> Result<EmbeddedPreparedMember, Error> {
    let state = admitted_smiles_state(graph)?;
    if molecule.provenance.schema_version != EMBEDDED_SMILES_SCHEMA
        || molecule.provenance.molecule_id != state.state_id
        || molecule.provenance.input_sha256 != state.provenance.source_sha256
    {
        return Err(Error::Input(
            "stored molecule provenance disagrees with SMILES source state",
        ));
    }
    let vec3_bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
    let ids = explicit_atom_ids(graph);
    let mut seen_hydrogens = BTreeSet::new();
    let mut at: BTreeMap<NativeAtomId, Vec3> = BTreeMap::new();
    for h in hydrogens {
        if !seen_hydrogens.insert(h.atom) {
            return Err(Error::Input(
                "stored member contains duplicate hydrogen coordinates",
            ));
        }
        at.insert(h.atom, h.position_angstrom);
    }
    let mut seen_retained = BTreeSet::new();
    for a in &molecule.atoms {
        if !seen_retained.insert(a.raw.id) {
            return Err(Error::Input(
                "stored member contains duplicate retained atom coordinates",
            ));
        }
        if let Some(&h_pos) = at.get(&a.raw.id) {
            if a.element != crate::Element::H
                || a.raw.element != crate::Element::H
                || vec3_bits(h_pos) != vec3_bits(a.raw.position_angstrom)
            {
                return Err(Error::Input(
                    "stored retained atom coordinate disagrees with hydrogen ledger",
                ));
            }
        } else {
            at.insert(a.raw.id, a.raw.position_angstrom);
        }
    }
    if at.len() != ids.len() {
        return Err(Error::Input(
            "stored member explicit atom coordinates disagree with graph",
        ));
    }
    let coordinates = ids
        .iter()
        .map(|id| at.get(id).copied())
        .collect::<Option<Vec<_>>>()
        .ok_or(Error::Input("stored member lacks a graph atom coordinate"))?;
    Conformer {
        source_state_id: state.state_id.clone(),
        member_id,
        member_seed,
        coordinates,
        refinement_steps: 0,
    }
    .prepared_molecule(graph, NativeProfile::Vina)
}

fn explicit_hydrogens_from_graph(
    graph: &Graph,
    stereo_atom_ids: &[NativeAtomId],
) -> Result<BTreeMap<NativeAtomId, crate::native_ligand::prepared::ExplicitHydrogen>, Error> {
    if stereo_atom_ids.len() != graph.atoms().len() || graph.adj.len() != graph.atoms().len() {
        return Err(Error::Chemistry(
            "explicit-H graph atom and adjacency counts disagree".to_owned(),
        ));
    }
    let mut explicit_hydrogens = BTreeMap::new();
    for (idx, atom) in graph.atoms().iter().enumerate() {
        let atom_id = stereo_atom_ids[idx];
        if atom.element != "H" {
            let Origin::Source(src_idx) = atom.origin else {
                return Err(Error::Chemistry(
                    "non-hydrogen explicit-H atom must originate from source".to_owned(),
                ));
            };
            if graph
                .topology
                .atoms
                .get(src_idx)
                .map(|src| NativeAtomId::Source(src.id))
                != Some(atom_id)
            {
                return Err(Error::Chemistry(
                    "explicit-H heavy atom identity disagrees with source topology".to_owned(),
                ));
            }
            continue;
        }
        let &[(parent_graph_idx, crate::gateway::DeclaredBondOrder::Single)] =
            graph.adj[idx].as_slice()
        else {
            return Err(Error::Chemistry(
                "explicit-H hydrogen must have one single-bonded parent".to_owned(),
            ));
        };
        let Some(parent_atom) = graph.atoms().get(parent_graph_idx) else {
            return Err(Error::Chemistry(
                "explicit-H hydrogen parent index out of bounds".to_owned(),
            ));
        };
        if parent_atom.element == "H" {
            return Err(Error::Chemistry(
                "explicit-H hydrogen parent cannot be hydrogen".to_owned(),
            ));
        }
        let Origin::Source(parent_src_idx) = parent_atom.origin else {
            return Err(Error::Chemistry(
                "explicit-H hydrogen parent must originate from source".to_owned(),
            ));
        };
        let Some(parent_topology) = graph.topology.atoms.get(parent_src_idx) else {
            return Err(Error::Chemistry(
                "explicit-H hydrogen parent missing from source topology".to_owned(),
            ));
        };
        let parent = parent_topology.id;
        match (atom.origin, atom_id) {
            (Origin::Source(src_idx), NativeAtomId::Source(source_id))
                if graph.topology.atoms.get(src_idx).map(|src| src.id) == Some(source_id) => {}
            (
                Origin::AddedHydrogen {
                    parent: origin_parent,
                },
                NativeAtomId::GeneratedHydrogen {
                    parent: id_parent,
                    ordinal,
                },
            ) if origin_parent == parent_src_idx && id_parent == parent && ordinal > 0 => {}
            _ => {
                return Err(Error::Chemistry(
                    "explicit-H hydrogen identity disagrees with graph topology".to_owned(),
                ));
            }
        }
        let isotope = atom.isotope.map_or(
            crate::gateway::Isotope::Default,
            crate::gateway::Isotope::MassNumber,
        );
        if explicit_hydrogens
            .insert(
                atom_id,
                crate::native_ligand::prepared::ExplicitHydrogen {
                    parent,
                    isotope,
                    merged: parent_atom.element == "C",
                },
            )
            .is_some()
        {
            return Err(Error::Chemistry(
                "duplicate explicit-H hydrogen identity".to_owned(),
            ));
        }
    }
    Ok(explicit_hydrogens)
}

fn adapt_smiles_preparation(
    graph: &Graph,
    state: &ChemicalState<()>,
    stereo_atom_ids: &[NativeAtomId],
    member_id: u64,
    member_seed: u64,
    preparation: &NativeConformerPreparation,
) -> Result<PreparedMolecule<NativeAtom>, Error> {
    let explicit_hydrogens = explicit_hydrogens_from_graph(graph, stereo_atom_ids)?;
    crate::native_ligand::prepared::adapt_parts(crate::native_ligand::prepared::LigandParts {
        molecule_id: &state.state_id,
        source_sha256: &state.provenance.source_sha256,
        source_tag: format!(
            "smiles-dg profile={PROFILE_ID} member_id={member_id} member_seed={member_seed}"
        ),
        schema_version: EMBEDDED_SMILES_SCHEMA,
        source_atom_ids: state.atoms.iter().map(|a| a.id).collect::<Vec<AtomId>>(),
        explicit_hydrogens,
        stereo: graph.stereo(),
        stereo_atom_ids,
        hydrogens: &preparation.hydrogens,
        charges: &preparation.charges,
        prepared: &preparation.prepared,
        options: NativeLigandOptions {
            profile: NativeProfile::Vina,
            hydrogen_addition: crate::native_ligand::HydrogenAddition::CompleteValence,
        },
        hydrogen_geometry_policy: PROFILE_ID,
        torsion_policy: crate::native_ligand::TORSION_POLICY,
    })
    .map_err(|e| Error::Chemistry(e.to_string()))
}

/// `PreparationProvenance::schema_version` of embedded SMILES members; distinct from the
/// SDF `native-sdf-graph-v1` so persisted `input_sha256` is unambiguously a raw SMILES digest.
pub const EMBEDDED_SMILES_SCHEMA: &str = "native-smiles-graph-v1";

/// One embedded SMILES member prepared for Vina, with the histories the retained
/// [`PreparedMolecule`] alone cannot carry.
///
/// `member_id` and `member_seed` are copied from the caller-supplied [`Conformer`]
/// or [`PreparedMember`]; they label the member but do not attest that the seed was
/// executed. `stereo_atom_ids[i]` names explicit-H atom `i`, the index space of the
/// authoritative `graph.stereo()`.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddedPreparedMember {
    chemical_graph_id: String,
    pub molecule: PreparedMolecule<NativeAtom>,
    pub hydrogens: Vec<HydrogenProvenance>,
    pub charges: ChargeProvenance,
    pub stereo_atom_ids: Vec<NativeAtomId>,
    pub member_id: u64,
    pub member_seed: u64,
}
impl EmbeddedPreparedMember {
    /// Coordinate-free identity (`fd-native-chemical-graph-v1`) of the underlying
    /// ordered explicit-H chemical graph shared across conformers.
    pub fn chemical_graph_id(&self) -> &str {
        &self.chemical_graph_id
    }

    /// Source declaration state ID (`molecule.provenance.molecule_id`).
    pub fn source_state_id(&self) -> &str {
        &self.molecule.provenance.molecule_id
    }
}

impl Conformer {
    /// Prepare this member once for [`NativeProfile::Vina`] and adapt it directly into
    /// [`PreparedMolecule<NativeAtom>`] without PDBQT. Only SMILES-sourced graphs are
    /// admitted; `input_sha256` is the raw SMILES digest (not a `.smi` row digest),
    /// `molecule_id` the source state ID and `schema_version`
    /// [`EMBEDDED_SMILES_SCHEMA`]. `graph` remains the owner of `stereo()`.
    pub fn prepared_molecule(
        &self,
        graph: &Graph,
        profile: NativeProfile,
    ) -> Result<EmbeddedPreparedMember, Error> {
        if profile != NativeProfile::Vina {
            return Err(Error::Input(
                "embedded PreparedMolecule adapter admits NativeProfile::Vina only",
            ));
        }
        let state = admitted_smiles_state(graph)?;
        let chemical_graph_id = graph.chemical_graph_id()?;
        let preparation = self.prepare(graph, profile)?;
        let stereo_atom_ids = explicit_atom_ids(graph);
        let molecule = adapt_smiles_preparation(
            graph,
            state,
            &stereo_atom_ids,
            self.member_id,
            self.member_seed,
            &preparation,
        )?;
        Ok(EmbeddedPreparedMember {
            chemical_graph_id,
            molecule,
            hydrogens: preparation.hydrogens,
            charges: preparation.charges,
            stereo_atom_ids,
            member_id: self.member_id,
            member_seed: self.member_seed,
        })
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rejections {
    pub metric: usize,
    pub geometry: usize,
    pub duplicate: usize,
}
impl Rejections {
    pub const fn total(self) -> usize {
        self.metric
            .saturating_add(self.geometry)
            .saturating_add(self.duplicate)
    }

    fn checked_total(self) -> Option<usize> {
        self.metric
            .checked_add(self.geometry)?
            .checked_add(self.duplicate)
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Ensemble {
    pub conformers: Vec<Conformer>,
    pub attempted: usize,
    pub rejected: Rejections,
    pub shortfall: usize,
}

/// Per-member preparation failure recorded separately from distance-geometry [`Rejections`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemberPreparationFailure {
    pub member_id: u64,
    pub member_seed: u64,
    pub error: Error,
}

/// Retained in-memory preparation receipt for one embedded conformer without
/// fixed-column PDBQT serialization.
#[derive(Clone, Debug)]
pub struct PreparedMember {
    source_state_id: String,
    chemical_graph_id: String,
    pub member_id: u64,
    pub member_seed: u64,
    /// Full explicit-H coordinates in [`Graph::atoms`] order before profile merging.
    pub coordinates: Vec<Vec3>,
    pub refinement_steps: usize,
    pub profile: NativeProfile,
    pub preparation: NativeConformerPreparation,
    /// `preparation.charges` model and iteration count as produced by
    /// [`Ensemble::prepare`]; the prepared system does not expose them for re-checking.
    charge_receipt: (PartialChargeModel, u32),
}
impl PreparedMember {
    pub fn source_state_id(&self) -> &str {
        &self.source_state_id
    }

    pub fn chemical_graph_id(&self) -> &str {
        &self.chemical_graph_id
    }

    /// Adapt an already prepared SMILES [`NativeProfile::Vina`] conformer receipt
    /// directly into [`EmbeddedPreparedMember`] without re-running native charge,
    /// hydrogen or torsion preparation or formatting PDBQT records. Verifies
    /// retained and merged hydrogen identities and parent edges against `graph`.
    pub fn prepared_molecule(&self, graph: &Graph) -> Result<EmbeddedPreparedMember, Error> {
        if self.profile != NativeProfile::Vina {
            return Err(Error::Input(
                "embedded PreparedMolecule adapter admits NativeProfile::Vina only",
            ));
        }
        let state = admitted_smiles_state(graph)?;
        if self.source_state_id != state.state_id {
            return Err(Error::Input("conformer and graph source identities differ"));
        }
        let chemical_graph_id = graph.chemical_graph_id()?;
        if self.chemical_graph_id != chemical_graph_id {
            return Err(Error::Input(
                "conformer and graph chemical identities differ",
            ));
        }
        validate_conformer_geometry(&self.coordinates, graph)?;
        let stereo_atom_ids = explicit_atom_ids(graph);
        let vec3_bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        let index_by_id: BTreeMap<NativeAtomId, usize> =
            stereo_atom_ids.iter().copied().zip(0..).collect();
        let coord_bits = |id| {
            index_by_id
                .get(&id)
                .map(|&i| vec3_bits(self.coordinates[i]))
        };
        let system = &self.preparation.prepared;
        if system.kinematics().reference_coords().len() != system.atoms().len()
            || system
                .atoms()
                .iter()
                .zip(system.kinematics().reference_coords())
                .any(|(atom, &ref_coord)| {
                    let bits = vec3_bits(atom.position_angstrom);
                    coord_bits(atom.id) != Some(bits) || vec3_bits(ref_coord) != bits
                })
            || self
                .preparation
                .hydrogens
                .iter()
                .any(|row| coord_bits(row.atom) != Some(vec3_bits(row.position_angstrom)))
        {
            return Err(Error::Chemistry(
                "prepared member coordinates disagree with its preparation".to_owned(),
            ));
        }
        let molecule = adapt_smiles_preparation(
            graph,
            state,
            &stereo_atom_ids,
            self.member_id,
            self.member_seed,
            &self.preparation,
        )?;
        // #226 graph identity: retained atoms carry the element, isotope and formal
        // charge of the graph atom at the same explicit-H identity.
        if system.atoms().iter().any(|atom| {
            !index_by_id
                .get(&atom.id)
                .and_then(|&i| graph.atoms().get(i))
                .is_some_and(|g| {
                    g.element == atom.element.symbol()
                        && g.formal_charge == atom.formal_charge
                        && g.isotope.map_or(Isotope::Default, Isotope::MassNumber) == atom.isotope
                })
        }) {
            return Err(Error::Chemistry(
                "prepared member atom identity disagrees with graph".to_owned(),
            ));
        }
        let charges = &self.preparation.charges;
        let formal_total_e: i32 = graph
            .atoms()
            .iter()
            .map(|a| i32::from(a.formal_charge))
            .sum();
        let partial_total_e: f64 = system.atoms().iter().map(|a| a.partial_charge_e).sum();
        if (charges.model, charges.iterations) != self.charge_receipt
            || charges.formal_total_e != formal_total_e
            || charges.partial_total_e.to_bits() != partial_total_e.to_bits()
            || !charges
                .unmerged_charges_e
                .iter()
                .map(|&(id, _)| id)
                .eq(stereo_atom_ids.iter().copied())
        {
            return Err(Error::Chemistry(
                "prepared member charge receipt disagrees with its preparation".to_owned(),
            ));
        }
        Ok(EmbeddedPreparedMember {
            chemical_graph_id,
            molecule,
            hydrogens: self.preparation.hydrogens.clone(),
            charges: self.preparation.charges.clone(),
            stereo_atom_ids,
            member_id: self.member_id,
            member_seed: self.member_seed,
        })
    }
}

/// Bounded in-memory preparation of an embedded [`Ensemble`] for one chemical state.
#[derive(Clone, Debug)]
pub struct PreparedEnsemble {
    source_state_id: String,
    chemical_graph_id: String,
    pub profile: NativeProfile,
    pub members: Vec<PreparedMember>,
    pub requested: usize,
    pub attempted: usize,
    pub rejected: Rejections,
    pub preparation_failures: Vec<MemberPreparationFailure>,
    pub shortfall: usize,
}
impl PreparedEnsemble {
    pub fn source_state_id(&self) -> &str {
        &self.source_state_id
    }

    pub fn chemical_graph_id(&self) -> &str {
        &self.chemical_graph_id
    }

    /// Accounted candidate attempts across embedding rejections, per-member
    /// preparation failures and retained prepared members.
    pub fn accounted_attempts(&self) -> usize {
        self.rejected
            .total()
            .saturating_add(self.preparation_failures.len())
            .saturating_add(self.members.len())
    }
}

impl Ensemble {
    /// Prepare every embedded conformer against `graph` under `profile`,
    /// preserving source-state and chemical-graph identities and logical
    /// `member_id` / `member_seed` without renumbering or PDBQT serialization.
    pub fn prepare(
        &self,
        graph: &Graph,
        profile: NativeProfile,
    ) -> Result<PreparedEnsemble, Error> {
        if self.conformers.is_empty() {
            return Err(Error::Input("embedded ensemble contains no conformers"));
        }
        let Some(requested) = self.conformers.len().checked_add(self.shortfall) else {
            return Err(Error::Input("invalid embedded ensemble accounting"));
        };
        if self.conformers.len() > MAX_DG_CANDIDATES
            || requested > MAX_DG_CANDIDATES
            || self.attempted > MAX_DG_CANDIDATES
        {
            return Err(Error::Input("embedded ensemble exceeds candidate budget"));
        }
        let Some(rejected_total) = self.rejected.checked_total() else {
            return Err(Error::Input("invalid embedded ensemble accounting"));
        };
        if rejected_total.checked_add(self.conformers.len()) != Some(self.attempted) {
            return Err(Error::Input("invalid embedded ensemble accounting"));
        }
        if self
            .conformers
            .windows(2)
            .any(|w| w[0].member_id >= w[1].member_id)
        {
            return Err(Error::Input(
                "embedded ensemble member IDs must be strictly ascending",
            ));
        }
        let state_id = graph.source().state_id();
        if self
            .conformers
            .iter()
            .any(|c| c.source_state_id != state_id)
        {
            return Err(Error::Input("conformer and graph source identities differ"));
        }
        let chemical_graph_id = graph.chemical_graph_id()?;
        let mut members = Vec::with_capacity(self.conformers.len());
        let mut preparation_failures = Vec::new();
        for conformer in &self.conformers {
            match conformer.prepare(graph, profile) {
                Ok(preparation) => members.push(PreparedMember {
                    source_state_id: conformer.source_state_id.clone(),
                    chemical_graph_id: chemical_graph_id.clone(),
                    member_id: conformer.member_id,
                    member_seed: conformer.member_seed,
                    coordinates: conformer.coordinates.clone(),
                    refinement_steps: conformer.refinement_steps,
                    profile,
                    charge_receipt: (preparation.charges.model, preparation.charges.iterations),
                    preparation,
                }),
                Err(error) => preparation_failures.push(MemberPreparationFailure {
                    member_id: conformer.member_id,
                    member_seed: conformer.member_seed,
                    error,
                }),
            }
        }
        if members.is_empty() {
            return Err(Error::NoPreparedConformers {
                attempted: self.attempted,
                rejected: self.rejected,
                preparation_failures,
            });
        }
        let shortfall = self.shortfall + preparation_failures.len();
        Ok(PreparedEnsemble {
            source_state_id: state_id.to_owned(),
            chemical_graph_id,
            profile,
            members,
            requested,
            attempted: self.attempted,
            rejected: self.rejected,
            preparation_failures,
            shortfall,
        })
    }
}

#[derive(Clone, Copy)]
struct Volume {
    atoms: [usize; 4],
    // 0 = planar, +/-1 = minimum signed tetrahedral determinant.
    sign: f64,
}

impl Volume {
    fn evaluate(self, p: &[Vec3]) -> (f64, [Vec3; 4]) {
        let [a, b, c, d] = self.atoms.map(|i| p[i]);
        let (a, b, c) = (a - d, b - d, c - d);
        let (ga, gb, gc) = (b.cross(c), c.cross(a), a.cross(b));
        (a.dot(ga), [ga, gb, gc, -(ga + gb + gc)])
    }
}

fn restraints(g: &Graph) -> Vec<Volume> {
    let mut terms = Vec::new();
    let mut plane = |atoms| terms.push(Volume { atoms, sign: 0.0 });
    for (i, edges) in g.adj.iter().enumerate() {
        if g.trigonal(i) {
            plane([edges[0].0, edges[1].0, edges[2].0, i]);
        }
    }
    for (edge, e) in g.bonds.iter().enumerate() {
        if !g.planar_link(edge) {
            continue;
        }
        for &(i, _) in &g.adj[e.a] {
            for &(j, _) in &g.adj[e.b] {
                if i != e.b && j != e.a && i != j {
                    plane([i, e.a, e.b, j]);
                }
            }
        }
    }
    // Each connected declared aromatic system shares one plane, including
    // fused rings. Local planes alone allow a long ring to warp gradually.
    let mut seen = vec![false; g.atoms.len()];
    for (i, atom) in g.atoms.iter().enumerate() {
        if !atom.aromatic || seen[i] {
            continue;
        }
        let neighbors: Vec<_> = g.adj[i]
            .iter()
            .filter(|e| e.1 == crate::gateway::DeclaredBondOrder::Aromatic)
            .map(|e| e.0)
            .collect();
        for (j, d) in g.hops(i, None, None, true).into_iter().enumerate() {
            if d == usize::MAX {
                continue;
            }
            seen[j] = true;
            if j != i && j != neighbors[0] && j != neighbors[1] {
                plane([j, neighbors[0], neighbors[1], i]);
            }
        }
    }
    for c in &g.stereo.tetrahedral_centers {
        let frame = &c.neighbors;
        terms.push(Volume {
            atoms: [frame[0], frame[1], frame[2], frame[3]],
            sign: if c.parity == ChiralParity::Ccw {
                1.0
            } else {
                -1.0
            },
        });
    }
    terms
}

fn objective(p: &[Vec3], b: &DistanceBounds, terms: &[Volume], grad: &mut [Vec3]) -> f64 {
    grad.fill(Vec3::ZERO);
    let mut sum = 0.0;
    for i in 0..b.n {
        for j in 0..i {
            let k = i * b.n + j;
            let delta = p[i] - p[j];
            let d = delta.norm_sq().sqrt();
            if !d.is_finite() || d < 1e-12 {
                return f64::INFINITY;
            }
            // Optimize slightly inside each interval so that the acceptance pass
            // can check the original bounds without loosening them.
            let inset = 0.008_f64.min(0.25 * (b.upper[k] - b.lower[k]));
            let err = d - d.clamp(b.lower[k] + inset, b.upper[k] - inset);
            sum += 0.5 * err * err;
            let v = delta * (err / d);
            grad[i] = grad[i] + v;
            grad[j] = grad[j] - v;
        }
    }
    for &term in terms {
        let (v, jac) = term.evaluate(p);
        let err = if term.sign == 0.0 {
            v
        } else {
            term.sign * (term.sign * v - 1.0).min(0.0)
        };
        let weight = 0.2;
        sum += 0.5 * weight * err * err;
        for (&i, j) in term.atoms.iter().zip(jac) {
            grad[i] = grad[i] + j * (weight * err);
        }
    }
    sum
}

fn valid(p: &[Vec3], g: &Graph, b: &DistanceBounds, terms: &[Volume]) -> bool {
    if p.iter().any(|v| !v.is_finite()) {
        return false;
    }
    for i in 0..p.len() {
        for j in 0..i {
            let d = (p[i] - p[j]).norm_sq().sqrt();
            let k = i * b.n + j;
            if d < b.lower[k] || d > b.upper[k] {
                return false;
            }
        }
    }
    for &term in terms {
        let [a, b, c, d] = term.atoms.map(|i| p[i]);
        let normal = (b - d).cross(c - d);
        let det = (a - d).dot(normal);
        if term.sign == 0.0 {
            if normal.norm_sq() < 1e-10 || det.abs() > 0.04 * normal.norm() {
                return false;
            }
        } else if term.sign * det < 0.5 {
            return false;
        }
    }
    g.stereo.double_bonds.iter().all(|s| {
        let axis = p[s.atom_b] - p[s.atom_a];
        let l = axis.cross(p[s.ref_a.unwrap()] - p[s.atom_a]);
        let r = axis.cross(p[s.ref_b.unwrap()] - p[s.atom_b]);
        let scale = l.norm() * r.norm();
        scale > 1e-10
            && l.dot(r)
                * (if s.stereo == BondStereo::Trans {
                    -1.0
                } else {
                    1.0
                })
                >= 0.97 * scale
    })
}

fn refine(p: &mut Vec<Vec3>, g: &Graph, b: &DistanceBounds, terms: &[Volume]) -> Option<usize> {
    let signs: i32 = terms
        .iter()
        .filter(|t| t.sign != 0.0)
        .map(|&t| {
            if t.sign * t.evaluate(p).0 < 0.0 {
                -1
            } else {
                1
            }
        })
        .sum();
    if signs < 0 {
        for v in p.iter_mut() {
            v.z = -v.z;
        }
    }
    let mut grad = vec![Vec3::ZERO; p.len()];
    let mut next_grad = grad.clone();
    let mut trial = p.clone();
    let mut score = objective(p, b, terms, &mut grad);
    let mut step = 0.2_f64;
    for iter in 0..=1200 {
        if iter % 4 == 0 && valid(p, g, b, terms) {
            return Some(iter);
        }
        if iter == 1200 || !score.is_finite() {
            break;
        }
        let g2 = grad.iter().map(|v| v.norm_sq()).sum::<f64>();
        if g2 < 1e-22 {
            break;
        }
        let mut accepted = None;
        for _ in 0..16 {
            for ((out, &x), &dx) in trial.iter_mut().zip(p.iter()).zip(&grad) {
                *out = x - dx * step;
            }
            let value = objective(&trial, b, terms, &mut next_grad);
            if value <= score - 0.0001 * step * g2 {
                accepted = Some(value);
                break;
            }
            step *= 0.5;
        }
        score = accepted?;
        let curvature: f64 = grad
            .iter()
            .zip(&next_grad)
            .map(|(&v, &w)| v.dot(v - w))
            .sum();
        if curvature > 0.0 {
            step = (step * g2 / curvature).clamp(1e-6, 5.0);
        } else {
            step = (2.0 * step).min(5.0);
        }
        std::mem::swap(p, &mut trial);
        std::mem::swap(&mut grad, &mut next_grad);
    }
    None
}

/// Generate at most [`MAX_DG_CANDIDATES`] logical candidates, retaining validated
/// members in ascending ID order. Heavy-atom RMSD uses fixed atom correspondence.
pub fn embed(g: &Graph, options: EmbedOptions) -> Result<Ensemble, Error> {
    if options.requested == 0
        || options.requested > MAX_DG_CANDIDATES
        || options.max_attempts > MAX_DG_CANDIDATES
        || !options.rmsd_cutoff.is_finite()
        || options.rmsd_cutoff <= 0.0
        || options
            .first_member
            .checked_add(options.max_attempts.saturating_sub(1) as u64)
            .is_none()
    {
        return Err(Error::Input(
            "invalid embedding budget, member range or RMSD cutoff",
        ));
    }
    let bounds = distance_bounds(g)?;
    let terms = restraints(g);
    let mut result = Ensemble {
        conformers: vec![],
        attempted: 0,
        rejected: Rejections::default(),
        shortfall: options.requested,
    };
    let mut retained: Vec<Vec<Vec3>> = Vec::new();
    for k in 0..options.max_attempts {
        let member_id = options.first_member + k as u64;
        let member_seed = derive_member_seed(options.seed, member_id);
        result.attempted += 1;
        let Ok(mut coords) = metric::initial(&bounds, member_seed) else {
            result.rejected.metric += 1;
            continue;
        };
        let Some(refinement_steps) = refine(&mut coords, g, &bounds, &terms) else {
            result.rejected.geometry += 1;
            continue;
        };
        let mut heavy: Vec<_> = coords
            .iter()
            .zip(&g.atoms)
            .filter(|(_, a)| a.element != "H")
            .map(|(&p, _)| p)
            .collect();
        if heavy.is_empty() {
            heavy.clone_from(&coords);
        }
        let mut duplicate = false;
        for prior in &retained {
            if aligned_rmsd(&heavy, prior)? < options.rmsd_cutoff {
                duplicate = true;
                break;
            }
        }
        if duplicate {
            result.rejected.duplicate += 1;
            continue;
        }
        retained.push(heavy);
        result.conformers.push(Conformer {
            source_state_id: g.source().state_id().to_owned(),
            member_id,
            member_seed,
            coordinates: coords,
            refinement_steps,
        });
        result.shortfall -= 1;
        if result.shortfall == 0 {
            break;
        }
    }
    if result.conformers.is_empty() {
        return Err(Error::NoConformers {
            attempted: result.attempted,
            rejected: result.rejected,
        });
    }
    Ok(result)
}

/// Embed a bounded distance-geometry ensemble with [`embed`] and prepare its
/// retained members in memory with [`Ensemble::prepare`].
pub fn embed_and_prepare(
    g: &Graph,
    options: EmbedOptions,
    profile: NativeProfile,
) -> Result<PreparedEnsemble, Error> {
    embed(g, options)?.prepare(g, profile)
}
