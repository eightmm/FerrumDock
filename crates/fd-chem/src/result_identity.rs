//! Canonical scientific identities and local result checks for prepared pairs.
//!
//! See WS28-A for the versioned encoding and the adapter coverage.

use crate::molecule::{prepare_molecule_bounded, PreparedSnapshot};
use crate::{sha256_hex, BondOrder, HydrogenPolicy, MoleculeRole, PrepareError, PreparedMolecule};
use fd_core::{ScoreDirection, ScoreUnit, Vec3};
use fd_scoring::SearchBox;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

mod terms;
pub use terms::{
    score_term_registry, ScoreTermDefinition, TermAvailability, SCORE_TERM_REGISTRY_VERSION,
};

#[derive(Debug)]
pub enum IdentityError {
    Invalid(&'static str),
    Preparation(PrepareError),
}

impl fmt::Display for IdentityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Preparation(error) => write!(f, "invalid prepared snapshot: {error}"),
        }
    }
}

impl std::error::Error for IdentityError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Preparation(error) => Some(error),
            Self::Invalid(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest(String);

impl Digest {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self(sha256_hex(bytes))
    }

    pub fn from_hex(hex: &str) -> Result<Self, IdentityError> {
        if hex.len() != 64
            || !hex
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(IdentityError::Invalid("expected lowercase SHA-256 hex"));
        }
        Ok(Self(hex.to_owned()))
    }

    pub fn as_hex(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TopologyId(Digest);

impl TopologyId {
    pub fn as_hex(&self) -> &str {
        self.0.as_hex()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConformerId(Digest);

impl ConformerId {
    pub fn as_hex(&self) -> &str {
        self.0.as_hex()
    }
}

struct Encoding(Vec<u8>);

impl Encoding {
    fn new(domain: &str) -> Self {
        let mut encoding = Self(Vec::new());
        encoding.text(domain);
        encoding
    }

    fn tag(&mut self, tag: u8) {
        self.0.push(tag);
    }

    fn number(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    fn count(&mut self, value: usize) {
        self.number(value as u64);
    }

    fn text(&mut self, value: &str) {
        self.count(value.len());
        self.0.extend_from_slice(value.as_bytes());
    }

    fn real(&mut self, value: f64) {
        self.number(value.to_bits());
    }

    fn xyz(&mut self, point: Vec3) {
        for value in [point.x, point.y, point.z] {
            self.real(value);
        }
    }

    fn optional<T>(&mut self, value: Option<T>, encode: impl FnOnce(&mut Self, T)) {
        self.tag(u8::from(value.is_some()));
        if let Some(value) = value {
            encode(self, value);
        }
    }

    fn indices(&mut self, indices: &[usize]) {
        self.count(indices.len());
        for &index in indices {
            self.count(index);
        }
    }

    fn digest(self) -> Digest {
        Digest::from_bytes(&self.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceIdentity {
    pub manifest_sha256: Digest,
    pub pdbqt_sha256: Digest,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    id: TopologyId,
    role: MoleculeRole,
    atoms: usize,
}

impl Topology {
    pub fn id(&self) -> &TopologyId {
        &self.id
    }
}

/// Exact source digests and ordered topology verified from one resolved artifact pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedIdentity {
    pub source: SourceIdentity,
    pub topology: Topology,
}

/// Bounds for revalidating an already-resolved in-memory source pair.
#[derive(Clone, Copy, Debug)]
pub struct SnapshotBudget {
    pub source_bytes: usize,
    pub bonded_exclusions: usize,
}

impl PreparedIdentity {
    pub fn from_snapshot(
        snapshot: &PreparedSnapshot,
        budget: SnapshotBudget,
    ) -> Result<Self, IdentityError> {
        if snapshot
            .manifest_bytes
            .len()
            .checked_add(snapshot.pdbqt_bytes.len())
            .is_none_or(|bytes| bytes > budget.source_bytes)
            || snapshot.molecule.bonded_exclusions.len() > budget.bonded_exclusions
        {
            return Err(IdentityError::Invalid(
                "prepared snapshot exceeds revalidation budget",
            ));
        }
        let text = |bytes| {
            std::str::from_utf8(bytes)
                .map_err(|_| IdentityError::Invalid("prepared snapshot must be UTF-8"))
        };
        let molecule = &snapshot.molecule;
        // The existing parser validates authoritative chemistry and mapping. An
        // altered public PreparedMolecule must agree with that validated source.
        let parsed = prepare_molecule_bounded(
            text(&snapshot.manifest_bytes)?,
            text(&snapshot.pdbqt_bytes)?,
            molecule.bonded_exclusions.len(),
        )
        .map_err(IdentityError::Preparation)?;
        if !same_snapshot(&parsed, molecule) {
            return Err(IdentityError::Invalid(
                "prepared molecule disagrees with its snapshot",
            ));
        }

        Ok(Self {
            source: SourceIdentity {
                manifest_sha256: Digest::from_bytes(&snapshot.manifest_bytes),
                pdbqt_sha256: Digest(parsed.provenance.input_sha256),
            },
            topology: Topology {
                id: topology_id(molecule),
                role: molecule.provenance.role,
                atoms: molecule.atoms.len(),
            },
        })
    }
}

fn same_snapshot(parsed: &PreparedMolecule, supplied: &PreparedMolecule) -> bool {
    parsed == supplied
        && parsed.vina_effective_torsions.to_bits() == supplied.vina_effective_torsions.to_bits()
        && parsed.atoms.iter().zip(&supplied.atoms).all(|(a, b)| {
            let bits = |point: Vec3| [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()];
            bits(a.raw.position_angstrom) == bits(b.raw.position_angstrom)
                && a.raw.partial_charge.to_bits() == b.raw.partial_charge.to_bits()
        })
}

fn topology_id(molecule: &PreparedMolecule) -> TopologyId {
    let provenance = &molecule.provenance;
    let mut encoding = Encoding::new("ferrumdock/result-identity/v1/topology");
    encoding.text(&provenance.schema_version);
    encoding.tag(match provenance.role {
        MoleculeRole::Receptor => 1,
        MoleculeRole::Ligand => 2,
    });
    encoding.text(&provenance.typing_policy);
    match provenance.hydrogen_policy {
        HydrogenPolicy::ExplicitAll => encoding.tag(1),
        HydrogenPolicy::UnitedNonpolarPolarRetained => encoding.tag(2),
        HydrogenPolicy::Unknown => unreachable!("fdmol-v1 preparation rejects unknown H state"),
    }
    // Successful fdmol-v1 preparation requires an authoritative graph.
    encoding.count(molecule.atoms.len());
    for atom in &molecule.atoms {
        encoding.text(atom.element.symbol());
        encoding.text(atom.raw.ad_type.code());
        encoding.optional(atom.xs_type, |out, kind| out.text(kind.code()));
        encoding.optional(atom.formal_charge, |out, value| {
            out.tag(value.to_le_bytes()[0])
        });
        encoding.real(atom.raw.partial_charge);
        encoding.optional(atom.isotope, |out, isotope| {
            out.0.extend_from_slice(&isotope.to_le_bytes());
        });
        encoding.optional(atom.retained_parent_serial, |out, serial| {
            out.count(molecule.serial_to_index[&serial]);
        });
    }

    let endpoints = |a: usize, b: usize| (a.min(b), a.max(b));
    let mut bonds: Vec<_> = molecule.bonds.iter().collect();
    bonds.sort_unstable_by_key(|bond| endpoints(bond.atom_a, bond.atom_b));
    encoding.count(bonds.len());
    for bond in bonds {
        let (a, b) = endpoints(bond.atom_a, bond.atom_b);
        encoding.count(a);
        encoding.count(b);
        encoding.tag(match bond.order {
            BondOrder::Single => 1,
            BondOrder::Double => 2,
            BondOrder::Triple => 3,
            BondOrder::Aromatic => 4,
        });
        encoding.tag(u8::from(bond.aromatic));
        encoding.tag(u8::from(bond.rotatable));
    }

    encoding.indices(&molecule.root_atom_indices);
    encoding.count(molecule.branches.len());
    for branch in &molecule.branches {
        encoding.count(branch.parent_atom_index);
        encoding.count(branch.child_atom_index);
        encoding.optional(branch.parent_branch, Encoding::count);
        encoding.indices(&branch.subtree_atom_indices);
    }
    encoding.optional(molecule.reported_torsdof, Encoding::count);
    TopologyId(encoding.digest())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conformer {
    id: ConformerId,
    topology: TopologyId,
    role: MoleculeRole,
    frame: String,
    atoms: usize,
}

impl Conformer {
    pub fn new(topology: &Topology, frame: &str, coords: &[Vec3]) -> Result<Self, IdentityError> {
        nonempty(frame, "missing coordinate frame")?;
        if coords.len() != topology.atoms
            || coords.len().checked_mul(3).is_none()
            || !coords.iter().all(|point| point.is_finite())
        {
            return Err(IdentityError::Invalid(
                "invalid conformer coordinate count or value",
            ));
        }

        let mut encoding = Encoding::new("ferrumdock/result-identity/v1/conformer");
        encoding.text(topology.id.as_hex());
        encoding.text(frame);
        encoding.count(coords.len());
        for &point in coords {
            encoding.xyz(point);
        }
        Ok(Self {
            id: ConformerId(encoding.digest()),
            topology: topology.id.clone(),
            role: topology.role,
            frame: frame.to_owned(),
            atoms: coords.len(),
        })
    }

    pub fn id(&self) -> &ConformerId {
        &self.id
    }
}

fn nonempty(text: &str, message: &'static str) -> Result<(), IdentityError> {
    if text.is_empty() {
        Err(IdentityError::Invalid(message))
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Dock,
    Screen,
    Score,
    Minimize,
}

#[derive(Clone, Copy, Debug)]
pub enum ScientificObjective {
    Direct,
    Grid { spacing_angstrom: f64 },
}

#[derive(Clone, Copy, Debug)]
pub enum RequestedEffort<'a> {
    Search {
        seeds: &'a [u64],
        starts_per_seed: u64,
        proposals_per_start: u64,
        local_max_evaluations: u64,
        requested_modes: u64,
    },
    Score,
    Minimize {
        local_max_evaluations: u64,
    },
}

/// Slots for versioned canonical scientific policy payloads supplied by the
/// caller. Each slot occurs at most once and is independent of input order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PolicyKind {
    Objective,
    Initialization,
    Search,
    Optimizer,
    Retention,
    Refinement,
    Restraints,
    Reporting,
}

impl PolicyKind {
    fn tag(self) -> u8 {
        match self {
            Self::Objective => 1,
            Self::Initialization => 2,
            Self::Search => 3,
            Self::Optimizer => 4,
            Self::Retention => 5,
            Self::Refinement => 6,
            Self::Restraints => 7,
            Self::Reporting => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScorerIdentity<'a> {
    pub profile: &'a str,
    pub version: &'a str,
    pub parameters: &'a Digest,
}

impl ScorerIdentity<'_> {
    fn validate(self) -> Result<(), IdentityError> {
        nonempty(self.profile, "missing scorer profile")?;
        nonempty(self.version, "missing scorer version")
    }
}

/// One resolved prepared receptor/ligand pair with order-sensitive logical
/// seeds. Policy payloads must identify every applicable result-changing
/// setting. Execution and publication settings belong to separate provenance.
#[derive(Debug)]
pub struct ScientificRequest<'a> {
    pub operation: Operation,
    pub receptor: &'a Conformer,
    pub ligand: &'a Conformer,
    pub scorer: ScorerIdentity<'a>,
    pub objective: ScientificObjective,
    pub search_box: Option<SearchBox>,
    pub effort: RequestedEffort<'a>,
    pub policies: &'a [(PolicyKind, Digest)],
}

impl ScientificRequest<'_> {
    pub fn digest(&self) -> Result<Digest, IdentityError> {
        self.scorer.validate()?;
        if self.receptor.role != MoleculeRole::Receptor || self.ligand.role != MoleculeRole::Ligand
        {
            return Err(IdentityError::Invalid(
                "incorrect scientific request molecule roles",
            ));
        }
        if let Some(search_box) = self.search_box {
            search_box
                .validate()
                .map_err(|_| IdentityError::Invalid("invalid request search box"))?;
        } else if self.operation != Operation::Score {
            return Err(IdentityError::Invalid("missing request search box"));
        }

        let mut encoding = Encoding::new("ferrumdock/result-identity/v1/request");
        encoding.tag(match self.operation {
            Operation::Dock => 1,
            Operation::Screen => 2,
            Operation::Score => 3,
            Operation::Minimize => 4,
        });
        encoding.text(self.receptor.id.as_hex());
        encoding.text(self.ligand.id.as_hex());
        encoding.text(self.scorer.profile);
        encoding.text(self.scorer.version);
        encoding.text(self.scorer.parameters.as_hex());
        match self.objective {
            ScientificObjective::Direct => encoding.tag(1),
            ScientificObjective::Grid { spacing_angstrom }
                if spacing_angstrom.is_finite() && spacing_angstrom > 0.0 =>
            {
                encoding.tag(2);
                encoding.real(spacing_angstrom);
            }
            ScientificObjective::Grid { .. } => {
                return Err(IdentityError::Invalid("invalid requested grid spacing"));
            }
        }
        encoding.optional(self.search_box, |out, search_box| {
            out.xyz(search_box.center);
            out.xyz(search_box.size);
            out.real(search_box.penalty_stiffness);
        });

        match (self.operation, self.effort) {
            (
                Operation::Dock | Operation::Screen,
                RequestedEffort::Search {
                    seeds,
                    starts_per_seed,
                    proposals_per_start,
                    local_max_evaluations,
                    requested_modes,
                },
            ) if !seeds.is_empty()
                && starts_per_seed > 0
                && local_max_evaluations > 0
                && requested_modes > 0 =>
            {
                encoding.count(seeds.len());
                for &seed in seeds {
                    encoding.number(seed);
                }
                for value in [
                    starts_per_seed,
                    proposals_per_start,
                    local_max_evaluations,
                    requested_modes,
                ] {
                    encoding.number(value);
                }
            }
            (Operation::Score, RequestedEffort::Score) => {}
            (
                Operation::Minimize,
                RequestedEffort::Minimize {
                    local_max_evaluations,
                },
            ) if local_max_evaluations > 0 => {
                encoding.number(local_max_evaluations);
            }
            _ => {
                return Err(IdentityError::Invalid(
                    "invalid effort for request operation",
                ))
            }
        }

        let policies: BTreeMap<_, _> = self
            .policies
            .iter()
            .map(|(kind, digest)| (kind.tag(), digest))
            .collect();
        if policies.len() != self.policies.len() {
            return Err(IdentityError::Invalid("duplicate scientific policy"));
        }
        let required: &[PolicyKind] = match self.operation {
            Operation::Dock | Operation::Screen => &[
                PolicyKind::Objective,
                PolicyKind::Initialization,
                PolicyKind::Search,
                PolicyKind::Optimizer,
                PolicyKind::Retention,
                PolicyKind::Reporting,
            ],
            Operation::Score => &[PolicyKind::Objective, PolicyKind::Reporting],
            Operation::Minimize => &[
                PolicyKind::Objective,
                PolicyKind::Optimizer,
                PolicyKind::Reporting,
            ],
        };
        if required
            .iter()
            .any(|kind| !policies.contains_key(&kind.tag()))
        {
            return Err(IdentityError::Invalid("missing required scientific policy"));
        }
        encoding.count(policies.len());
        for (tag, digest) in policies {
            encoding.tag(tag);
            encoding.text(digest.as_hex());
        }
        Ok(encoding.digest())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TaskKey<'a> {
    pub run: &'a str,
    pub ordinal: u64,
}

impl TaskKey<'_> {
    fn encode(self, out: &mut Encoding) {
        out.text(self.run);
        out.number(self.ordinal);
    }

    pub fn id(self) -> Result<Digest, IdentityError> {
        nonempty(self.run, "missing run instance ID")?;
        let mut out = Encoding::new("ferrumdock/result-identity/v1/task");
        self.encode(&mut out);
        Ok(out.digest())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct AttemptKey<'a> {
    pub task: TaskKey<'a>,
    pub retry: u64,
}

impl AttemptKey<'_> {
    fn encode(self, out: &mut Encoding) {
        self.task.encode(out);
        out.number(self.retry);
    }

    pub fn id(self) -> Result<Digest, IdentityError> {
        nonempty(self.task.run, "missing run instance ID")?;
        let mut out = Encoding::new("ferrumdock/result-identity/v1/attempt");
        self.encode(&mut out);
        Ok(out.digest())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CandidateKey {
    pub start: u64,
    pub ordinal: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GeometryStage {
    EvaluatedInput,
    Searched,
    /// Ordinal of a coordinate-changing refinement for this candidate.
    Refined(u64),
    Minimized,
}

impl GeometryStage {
    fn encode(self, out: &mut Encoding) {
        match self {
            Self::EvaluatedInput => out.tag(1),
            Self::Searched => out.tag(2),
            Self::Refined(ordinal) => {
                out.tag(3);
                out.number(ordinal);
            }
            Self::Minimized => out.tag(4),
        }
    }

    fn is_parent_of(self, stage: Self) -> bool {
        match (self, stage) {
            (Self::Searched, Self::Refined(_)) => true,
            (Self::Refined(parent), Self::Refined(child)) => parent < child,
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PoseKey<'a> {
    pub attempt: AttemptKey<'a>,
    pub candidate: CandidateKey,
    pub stage: GeometryStage,
}

impl PoseKey<'_> {
    pub fn id(self) -> Result<Digest, IdentityError> {
        nonempty(self.attempt.task.run, "missing run instance ID")?;
        let mut out = Encoding::new("ferrumdock/result-identity/v1/pose");
        self.attempt.encode(&mut out);
        out.number(self.candidate.start);
        out.number(self.candidate.ordinal);
        self.stage.encode(&mut out);
        Ok(out.digest())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parent<'a> {
    Persisted(PoseKey<'a>),
    LineageOnly(PoseKey<'a>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskStatus {
    Completed,
    Failed,
    PreparationRejected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttemptStatus {
    Completed,
    Failed,
    Cancelled,
}

#[derive(Clone, Copy, Debug)]
pub struct Task<'a> {
    pub key: TaskKey<'a>,
    pub operation: Operation,
    pub status: TaskStatus,
    pub receptor: Option<&'a ConformerId>,
    pub ligand: Option<&'a ConformerId>,
    pub attempts: &'a [(AttemptKey<'a>, AttemptStatus)],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Availability<T> {
    Known(T),
    Unknown,
    NotApplicable,
    NotEvaluated,
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Fp32,
    Fp64,
    Mixed,
}

/// Molecular evaluation mode. Imported AutoGrid maps have distinct provenance
/// from grids generated by FerrumDock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvaluationMode {
    Direct,
    Grid,
    ImportedAutoGrid,
}

impl From<fd_scoring::EvaluationMode> for EvaluationMode {
    fn from(mode: fd_scoring::EvaluationMode) -> Self {
        match mode {
            fd_scoring::EvaluationMode::Direct => Self::Direct,
            fd_scoring::EvaluationMode::Grid => Self::Grid,
        }
    }
}

impl From<fd_scoring::ad4_pose::Ad4EvaluationMode> for EvaluationMode {
    fn from(mode: fd_scoring::ad4_pose::Ad4EvaluationMode) -> Self {
        use fd_scoring::ad4_pose::Ad4EvaluationMode;
        match mode {
            Ad4EvaluationMode::Direct => Self::Direct,
            Ad4EvaluationMode::Grid => Self::Grid,
            Ad4EvaluationMode::ImportedAutoGrid => Self::ImportedAutoGrid,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvaluationKind<'a> {
    pub scorer: ScorerIdentity<'a>,
    pub mode: EvaluationMode,
    pub precision: Precision,
    /// Evaluation stage, which may change even when coordinates stay fixed.
    pub stage: &'a str,
    pub direction: ScoreDirection,
    pub unit: ScoreUnit,
    pub reference_policy: &'a str,
    pub reference: Availability<&'a str>,
}

impl EvaluationKind<'_> {
    fn validate(self) -> Result<(), IdentityError> {
        self.scorer.validate()?;
        terms::validate_scale(self.unit, self.direction)?;
        nonempty(self.stage, "missing score evaluation stage")?;
        nonempty(self.reference_policy, "missing score reference policy")?;
        if let Availability::Known(reference) = self.reference {
            nonempty(reference, "missing known score reference ID")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvaluatedGeometry<'a> {
    Known(&'a ConformerId),
    HistoricalUnavailable,
}

#[derive(Clone, Copy, Debug)]
pub struct ScoreComponent<'a> {
    pub name: &'a str,
    pub unit: ScoreUnit,
    pub value: Availability<f64>,
    pub reason: Option<&'a str>,
}

#[derive(Clone, Copy, Debug)]
pub struct Evaluation<'a> {
    pub kind: EvaluationKind<'a>,
    pub geometry: EvaluatedGeometry<'a>,
    pub components: &'a [ScoreComponent<'a>],
}

#[derive(Clone, Copy, Debug)]
pub struct ScoreProjection<'a> {
    pub evaluation: usize,
    pub component: &'a str,
    pub value: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct Pose<'a> {
    pub key: PoseKey<'a>,
    pub parent: Option<Parent<'a>>,
    pub actual_receptor: &'a ConformerId,
    pub geometry: &'a ConformerId,
    pub evaluations: &'a [Evaluation<'a>],
    pub projection: Option<ScoreProjection<'a>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ScopeKey<'a> {
    pub task: TaskKey<'a>,
    pub name: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeKind {
    Final,
    HistoricalStart(u64),
    Pooled,
}

/// Exact prepared-pair and score semantics shared by all members of a scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComparisonGroup<'a> {
    pub actual_receptor: &'a ConformerId,
    pub ligand_topology: &'a TopologyId,
    pub frame: &'a str,
    pub evaluation: EvaluationKind<'a>,
    pub score_component: &'a str,
}

impl ComparisonGroup<'_> {
    fn uses_intramolecular_reference(self) -> bool {
        matches!(self.evaluation.scorer.profile, "vina" | "vinardo")
            && self.score_component == "reported_score"
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TiePolicy {
    /// Ascending logical start, candidate ordinal and retry.
    CandidateOrder,
    /// Ascending ordinal supplied by the producer's tie comparator.
    ProducerOrder,
}

#[derive(Clone, Copy, Debug)]
pub struct RankScope<'a> {
    pub key: ScopeKey<'a>,
    pub kind: ScopeKind,
    pub geometry_stage: GeometryStage,
    pub comparison_group: ComparisonGroup<'a>,
    pub tie_policy: TiePolicy,
}

#[derive(Clone, Copy, Debug)]
pub struct Rank<'a> {
    pub scope: ScopeKey<'a>,
    pub pose: PoseKey<'a>,
    pub evaluation: usize,
    pub rank: u64,
    /// Required when the scope uses `TiePolicy::ProducerOrder`.
    pub producer_tie_ordinal: Option<u64>,
}

fn evaluation_component<'a>(evaluation: &Evaluation<'a>, name: &str) -> Option<ScoreComponent<'a>> {
    evaluation
        .components
        .iter()
        .copied()
        .find(|term| term.name == name)
}

fn validate_evaluations(
    pose: &Pose<'_>,
    geometry: &Conformer,
    conformers: &BTreeMap<&ConformerId, &Conformer>,
) -> Result<(), IdentityError> {
    for evaluation in pose.evaluations {
        evaluation.kind.validate()?;
        if let EvaluatedGeometry::Known(id) = evaluation.geometry {
            let evaluated = conformers
                .get(id)
                .ok_or(IdentityError::Invalid("missing evaluated geometry"))?;
            if evaluated.topology != geometry.topology || evaluated.frame != geometry.frame {
                return Err(IdentityError::Invalid("incompatible evaluated geometry"));
            }
        }
        let mut definitions: BTreeMap<_, _> =
            score_term_registry(evaluation.kind.scorer.profile, evaluation.kind.mode)?
                .map(|definition| (definition.id, definition))
                .collect();
        for term in evaluation.components {
            let definition = definitions.remove(term.name).ok_or(IdentityError::Invalid(
                "unregistered or duplicate score component",
            ))?;
            definition.validate(term)?;
        }
        if definitions.values().any(|definition| definition.required) {
            return Err(IdentityError::Invalid("missing required score component"));
        }
    }

    if let Some(projection) = pose.projection {
        let component = pose
            .evaluations
            .get(projection.evaluation)
            .and_then(|evaluation| evaluation_component(evaluation, projection.component))
            .ok_or(IdentityError::Invalid("missing projected score component"))?;
        let expected_bits = match component.value {
            Availability::Known(value) => Some(value.to_bits()),
            _ => None,
        };
        if projection.value.map(f64::to_bits) != expected_bits {
            return Err(IdentityError::Invalid(
                "flat score disagrees with typed score",
            ));
        }
    }
    Ok(())
}

/// Validate one complete chunk of prepared-pair results. All catalogs and
/// references are local, including any parent declared as persisted.
pub fn validate_chunk<'a>(
    topologies: &[Topology],
    conformers: &[Conformer],
    tasks: &[Task<'a>],
    poses: &[Pose<'a>],
    scopes: &[RankScope<'a>],
    ranks: &[Rank<'a>],
) -> Result<(), IdentityError> {
    let catalog: BTreeMap<_, _> = topologies
        .iter()
        .map(|topology| (&topology.id, topology))
        .collect();
    let geometries: BTreeMap<_, _> = conformers
        .iter()
        .map(|conformer| (&conformer.id, conformer))
        .collect();
    if catalog.len() != topologies.len() || geometries.len() != conformers.len() {
        return Err(IdentityError::Invalid("duplicate local catalog ID"));
    }
    for conformer in conformers {
        let topology = catalog
            .get(&conformer.topology)
            .ok_or(IdentityError::Invalid("missing conformer topology"))?;
        if conformer.role != topology.role || conformer.atoms != topology.atoms {
            return Err(IdentityError::Invalid("conformer topology disagreement"));
        }
    }

    let validate_input = |id, required, role| {
        if let Some(id) = id {
            if geometries
                .get(id)
                .is_none_or(|conformer| conformer.role != role)
            {
                return Err(IdentityError::Invalid("missing or incorrect task input"));
            }
        } else if required {
            return Err(IdentityError::Invalid("missing task input"));
        }
        Ok(())
    };

    let mut task_index = BTreeMap::new();
    let mut attempts = BTreeMap::new();
    for task in tasks {
        nonempty(task.key.run, "missing run instance ID")?;
        if task_index.insert(task.key, task).is_some() {
            return Err(IdentityError::Invalid("duplicate task ID"));
        }
        let requires_inputs = task.status != TaskStatus::PreparationRejected;
        validate_input(task.receptor, requires_inputs, MoleculeRole::Receptor)?;
        validate_input(task.ligand, requires_inputs, MoleculeRole::Ligand)?;
        for &(attempt, status) in task.attempts {
            if attempt.task != task.key || attempts.insert(attempt, status).is_some() {
                return Err(IdentityError::Invalid(
                    "attempt belongs to another task or repeats",
                ));
            }
        }
        let completed = task
            .attempts
            .iter()
            .any(|(_, status)| *status == AttemptStatus::Completed);
        if completed != (task.status == TaskStatus::Completed) {
            return Err(IdentityError::Invalid(
                "task and attempt completion disagree",
            ));
        }
    }

    let pose_index: BTreeMap<_, _> = poses.iter().map(|pose| (pose.key, pose)).collect();
    if pose_index.len() != poses.len() {
        return Err(IdentityError::Invalid("duplicate pose ID"));
    }
    for pose in poses {
        let task = task_index
            .get(&pose.key.attempt.task)
            .ok_or(IdentityError::Invalid("missing pose task"))?;
        if attempts.get(&pose.key.attempt) != Some(&AttemptStatus::Completed)
            || task.status != TaskStatus::Completed
        {
            return Err(IdentityError::Invalid("pose requires a completed attempt"));
        }
        let stage_matches = matches!(
            (task.operation, pose.key.stage),
            (
                Operation::Dock | Operation::Screen,
                GeometryStage::Searched | GeometryStage::Refined(_)
            ) | (Operation::Score, GeometryStage::EvaluatedInput)
                | (Operation::Minimize, GeometryStage::Minimized)
        );
        if !stage_matches {
            return Err(IdentityError::Invalid(
                "pose stage disagrees with task operation",
            ));
        }
        let geometry = geometries
            .get(pose.geometry)
            .ok_or(IdentityError::Invalid("missing pose geometry"))?;
        let receptor = geometries
            .get(pose.actual_receptor)
            .ok_or(IdentityError::Invalid("missing actual pose receptor"))?;
        let ligand = &geometries[task
            .ligand
            .ok_or(IdentityError::Invalid("missing pose task ligand"))?];
        if task.receptor != Some(pose.actual_receptor)
            || geometry.topology != ligand.topology
            || geometry.atoms != ligand.atoms
            || geometry.frame != receptor.frame
            || (task.operation == Operation::Score && task.ligand != Some(pose.geometry))
        {
            return Err(IdentityError::Invalid(
                "pose receptor, ligand or frame mismatch",
            ));
        }

        validate_parent(pose, &pose_index)?;
        validate_evaluations(pose, geometry, &geometries)?;
    }

    validate_ranks(&task_index, &pose_index, &geometries, scopes, ranks)
}

fn validate_parent(
    pose: &Pose<'_>,
    poses: &BTreeMap<PoseKey<'_>, &Pose<'_>>,
) -> Result<(), IdentityError> {
    let Some(parent) = pose.parent else {
        return if matches!(pose.key.stage, GeometryStage::Refined(_)) {
            Err(IdentityError::Invalid(
                "refined pose requires a parent candidate",
            ))
        } else {
            Ok(())
        };
    };
    let (key, persisted) = match parent {
        Parent::Persisted(key) => (key, true),
        Parent::LineageOnly(key) => (key, false),
    };
    if key.attempt != pose.key.attempt
        || key.candidate != pose.key.candidate
        || !key.stage.is_parent_of(pose.key.stage)
        || poses.contains_key(&key) != persisted
    {
        return Err(IdentityError::Invalid("invalid parent candidate lineage"));
    }
    if persisted && poses[&key].geometry == pose.geometry {
        return Err(IdentityError::Invalid(
            "coordinate-changing stage retained identical geometry",
        ));
    }
    Ok(())
}

fn validate_ranks<'a>(
    tasks: &BTreeMap<TaskKey<'a>, &Task<'a>>,
    poses: &BTreeMap<PoseKey<'a>, &Pose<'a>>,
    geometries: &BTreeMap<&ConformerId, &Conformer>,
    scopes: &[RankScope<'a>],
    ranks: &[Rank<'a>],
) -> Result<(), IdentityError> {
    let mut scope_index = BTreeMap::new();
    let mut final_scopes = BTreeSet::new();
    for scope in scopes {
        nonempty(scope.key.name, "missing rank scope ID")?;
        let group = scope.comparison_group;
        group.evaluation.validate()?;
        let term = score_term_registry(group.evaluation.scorer.profile, group.evaluation.mode)?
            .find(|term| term.id == group.score_component)
            .ok_or(IdentityError::Invalid("unregistered rank score component"))?;
        if term.unit != group.evaluation.unit
            || matches!(
                term.availability,
                TermAvailability::NotEvaluated | TermAvailability::Unsupported
            )
        {
            return Err(IdentityError::Invalid(
                "rank score component has no comparable values",
            ));
        }
        let task = tasks
            .get(&scope.key.task)
            .ok_or(IdentityError::Invalid("missing rank scope task"))?;
        let primary = !matches!(scope.kind, ScopeKind::HistoricalStart(_));
        if !matches!(task.operation, Operation::Dock | Operation::Screen)
            || task.status != TaskStatus::Completed
            || !matches!(
                scope.geometry_stage,
                GeometryStage::Searched | GeometryStage::Refined(_)
            )
            || !matches!(
                group.evaluation.reference,
                Availability::Known(_) | Availability::NotApplicable
            )
            || (group.uses_intramolecular_reference()
                && !matches!(group.evaluation.reference, Availability::Known(_)))
            || task.receptor != Some(group.actual_receptor)
            || geometries[group.actual_receptor].frame != group.frame
            || task
                .ligand
                .is_none_or(|id| geometries[id].topology != *group.ligand_topology)
            || scope_index.insert(scope.key, scope).is_some()
            || (primary && !final_scopes.insert(scope.key.task))
        {
            return Err(IdentityError::Invalid("invalid or duplicate rank scope"));
        }
    }

    let mut entries = BTreeMap::<_, BTreeMap<_, _>>::new();
    let mut unique_poses = BTreeSet::new();
    for rank in ranks {
        let scope = scope_index
            .get(&rank.scope)
            .ok_or(IdentityError::Invalid("missing rank scope"))?;
        let pose = poses
            .get(&rank.pose)
            .ok_or(IdentityError::Invalid("missing ranked pose"))?;
        if rank.scope.task != pose.key.attempt.task
            || pose.key.stage != scope.geometry_stage
            || matches!(scope.kind, ScopeKind::HistoricalStart(start) if start != pose.key.candidate.start)
            || rank.rank == 0
            || !unique_poses.insert((rank.scope, rank.pose))
        {
            return Err(IdentityError::Invalid("rank disagrees with pose or scope"));
        }
        let evaluation = pose
            .evaluations
            .get(rank.evaluation)
            .ok_or(IdentityError::Invalid("missing ranking evaluation"))?;
        let group = scope.comparison_group;
        let geometry = geometries[pose.geometry];
        let term = evaluation_component(evaluation, group.score_component)
            .ok_or(IdentityError::Invalid("missing rank score component"))?;
        let Availability::Known(value) = term.value else {
            return Err(IdentityError::Invalid("rank score is unavailable"));
        };
        if evaluation.kind != group.evaluation
            || term.unit != group.evaluation.unit
            || evaluation.geometry != EvaluatedGeometry::Known(pose.geometry)
            || pose.actual_receptor != group.actual_receptor
            || geometry.topology != *group.ligand_topology
            || geometry.frame != group.frame
        {
            return Err(IdentityError::Invalid("incomparable ranking evaluation"));
        }
        let reference = if group.uses_intramolecular_reference() {
            match evaluation_component(evaluation, "intramolecular_reference") {
                Some(ScoreComponent {
                    value: Availability::Known(reference),
                    ..
                }) => Some(reference.to_bits()),
                _ => {
                    return Err(IdentityError::Invalid(
                        "missing rank intramolecular reference",
                    ))
                }
            }
        } else {
            None
        };
        let tie_key = match (scope.tie_policy, rank.producer_tie_ordinal) {
            (TiePolicy::CandidateOrder, None) => (
                pose.key.candidate.start,
                pose.key.candidate.ordinal,
                pose.key.attempt.retry,
            ),
            (TiePolicy::ProducerOrder, Some(ordinal)) => (ordinal, 0, 0),
            _ => return Err(IdentityError::Invalid("rank disagrees with tie policy")),
        };
        if entries
            .entry(rank.scope)
            .or_default()
            .insert(rank.rank, (value, tie_key, reference))
            .is_some()
        {
            return Err(IdentityError::Invalid("duplicate rank within scope"));
        }
    }
    for (scope_key, by_rank) in entries {
        let scope = scope_index[&scope_key];
        if !matches!(scope.kind, ScopeKind::HistoricalStart(_))
            && !by_rank.keys().copied().eq(1..=by_rank.len() as u64)
        {
            return Err(IdentityError::Invalid("primary ranks must be contiguous"));
        }
        let mut previous = None;
        for (value, tie_key, reference) in by_rank.into_values() {
            if let Some((prev_value, prev_key, prev_reference)) = previous {
                if prev_reference != reference {
                    return Err(IdentityError::Invalid(
                        "rank intramolecular reference values differ",
                    ));
                }
                if prev_value > value {
                    return Err(IdentityError::Invalid(
                        "ranks disagree with score direction",
                    ));
                }
                if prev_value == value && prev_key >= tie_key {
                    return Err(IdentityError::Invalid("ranks disagree with tie order"));
                }
            }
            previous = Some((value, tie_key, reference));
        }
    }
    Ok(())
}
