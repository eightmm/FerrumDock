//! WS28-A: the frozen result schema registry, canonical scientific identities,
//! score stages and rank scopes (`fd-result-v1`).
//!
//! This module is the single auditable source of truth for the four logical
//! result tables (`molecules`, `conformers`, `tasks`, `poses`) of
//! `docs/workstreams/28a-result-schema-contract.md`. It has **no** Arrow or
//! Parquet dependency and writes no files: a later host-only codec (WS28-B)
//! consumes [`table`] and the validated records below.
//!
//! # Canonical encoding
//!
//! Identities hash a *typed, length-framed* byte stream so that no two
//! different field sequences share bytes:
//!
//! ```text
//! stream  = u64le(len(domain)) domain_utf8 item*
//! str     = 0x01 u64le(len) utf8        u64  = 0x02 u64le
//! i32     = 0x03 i32le                  bool = 0x04 (0|1)
//! f64     = 0x05 f64-bits-le            none = 0x06
//! some    = 0x07 item                   list = 0x08 u64le(count) item*
//! ```
//!
//! All integers are little-endian with the stated width. A `f64` must be
//! finite. **Signed zero:** `-0.0` is encoded as `+0.0`, so two geometries that
//! differ only in the sign of a zero coordinate share a content identity (the
//! sign has no scientific meaning); the stored coordinate bits are never
//! rewritten. Identity digests are SHA-256 (`sha256:<64 hex>`); FNV-1a 64
//! (`fnv64:<16 hex>`) over the same stream is provided for short,
//! non-cryptographic labels only. Strings are UTF-8 and compared bytewise: no
//! Unicode normalization is applied, so canonically equivalent but differently
//! encoded names are different identities.
//!
//! Request identity ([`request_digest`]) and observed execution identity
//! ([`execution_identity`]) use different domains and different types and can
//! never be confused.
use crate::ScoreDirection;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Schema name and version of this registry.
pub const SCHEMA_NAME: &str = "fd-result-v1";
pub const SCHEMA_MAJOR: u32 = 1;
pub const SCHEMA_MINOR: u32 = 0;
/// Unit convention recorded in every file.
pub const UNIT_CONVENTION: &str = "angstrom;radian;kcal/mol";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchemaError {
    /// A field or record violates its contract; the text names the rule.
    Invalid(String),
    /// A float that must be finite is not.
    NonFinite(&'static str),
    /// Unknown schema major, or an unreadable minor/fingerprint combination.
    Incompatible(String),
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(m) => write!(f, "invalid result record: {m}"),
            Self::NonFinite(w) => write!(f, "non-finite value in {w}"),
            Self::Incompatible(m) => write!(f, "incompatible result schema: {m}"),
        }
    }
}

impl std::error::Error for SchemaError {}

fn invalid<T>(message: impl Into<String>) -> Result<T, SchemaError> {
    Err(SchemaError::Invalid(message.into()))
}

// ------------------------------------------------------------------ SHA-256

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// SHA-256 of `data` (FIPS 180-4).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_be_bytes());
    for block in message.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [
                t1.wrapping_add(t2),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(t1),
                v[4],
                v[5],
                v[6],
            ];
        }
        for (slot, value) in h.iter_mut().zip(v) {
            *slot = slot.wrapping_add(value);
        }
    }
    let mut out = [0u8; 32];
    for (chunk, word) in out.chunks_exact_mut(4).zip(h) {
        chunk.copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(DIGITS[usize::from(b >> 4)]));
        out.push(char::from(DIGITS[usize::from(b & 15)]));
    }
    out
}

/// FNV-1a 64 of `data`. Non-cryptographic: short labels only.
pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in data {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

// ------------------------------------------------------- canonical encoding

/// Builder of one domain-separated canonical byte stream; see the module docs.
/// The first error (a non-finite float) is kept and reported by `finish_*`.
#[derive(Clone, Debug)]
pub struct CanonicalEncoder {
    bytes: Vec<u8>,
    error: Option<SchemaError>,
}

impl CanonicalEncoder {
    pub fn new(domain: &str) -> Self {
        let mut encoder = Self {
            bytes: Vec::new(),
            error: None,
        };
        encoder
            .bytes
            .extend_from_slice(&(domain.len() as u64).to_le_bytes());
        encoder.bytes.extend_from_slice(domain.as_bytes());
        encoder
    }

    pub fn str(&mut self, value: &str) -> &mut Self {
        self.bytes.push(0x01);
        self.bytes
            .extend_from_slice(&(value.len() as u64).to_le_bytes());
        self.bytes.extend_from_slice(value.as_bytes());
        self
    }

    pub fn u64(&mut self, value: u64) -> &mut Self {
        self.bytes.push(0x02);
        self.bytes.extend_from_slice(&value.to_le_bytes());
        self
    }

    pub fn i32(&mut self, value: i32) -> &mut Self {
        self.bytes.push(0x03);
        self.bytes.extend_from_slice(&value.to_le_bytes());
        self
    }

    pub fn bool(&mut self, value: bool) -> &mut Self {
        self.bytes.push(0x04);
        self.bytes.push(u8::from(value));
        self
    }

    /// A finite float; `-0.0` is encoded as `+0.0` (module docs).
    pub fn f64(&mut self, value: f64) -> &mut Self {
        if !value.is_finite() {
            self.error
                .get_or_insert(SchemaError::NonFinite("canonical identity"));
        }
        let value = if value == 0.0 { 0.0 } else { value };
        self.bytes.push(0x05);
        self.bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        self
    }

    pub fn none(&mut self) -> &mut Self {
        self.bytes.push(0x06);
        self
    }

    /// Start of `Some(item)`; the caller encodes the item next.
    pub fn some(&mut self) -> &mut Self {
        self.bytes.push(0x07);
        self
    }

    /// Start of a list of `count` items; the caller encodes the items next.
    pub fn list(&mut self, count: usize) -> &mut Self {
        self.bytes.push(0x08);
        self.bytes.extend_from_slice(&(count as u64).to_le_bytes());
        self
    }

    pub fn opt_str(&mut self, value: Option<&str>) -> &mut Self {
        match value {
            Some(v) => self.some().str(v),
            None => self.none(),
        }
    }

    pub fn opt_u64(&mut self, value: Option<u64>) -> &mut Self {
        match value {
            Some(v) => self.some().u64(v),
            None => self.none(),
        }
    }

    pub fn opt_i32(&mut self, value: Option<i32>) -> &mut Self {
        match value {
            Some(v) => self.some().i32(v),
            None => self.none(),
        }
    }

    pub fn opt_f64(&mut self, value: Option<f64>) -> &mut Self {
        match value {
            Some(v) => self.some().f64(v),
            None => self.none(),
        }
    }

    /// The framed bytes so far (for golden vectors).
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn finish_sha256(&self) -> Result<String, SchemaError> {
        match &self.error {
            Some(e) => Err(e.clone()),
            None => Ok(format!("sha256:{}", hex(&sha256(&self.bytes)))),
        }
    }

    pub fn finish_fnv64(&self) -> Result<String, SchemaError> {
        match &self.error {
            Some(e) => Err(e.clone()),
            None => Ok(format!("fnv64:{:016x}", fnv1a64(&self.bytes))),
        }
    }
}

// -------------------------------------------------------------- enum labels

macro_rules! label_enum {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident => $label:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        pub enum $name { $($(#[$vmeta])* $variant),+ }
        impl $name {
            pub const ALL: &'static [$name] = &[$($name::$variant),+];
            /// The persisted label. Never the discriminant.
            pub const fn as_str(self) -> &'static str {
                match self { $($name::$variant => $label),+ }
            }
            pub fn parse(label: &str) -> Result<Self, SchemaError> {
                match label {
                    $($label => Ok($name::$variant),)+
                    _ => invalid(format!("unknown {} label {label:?}", stringify!($name))),
                }
            }
        }
    };
}

label_enum!(
    /// Kind of one logical table.
    TableKind {
        Molecules => "molecules",
        Conformers => "conformers",
        Tasks => "tasks",
        Poses => "poses",
    }
);

label_enum!(
    Operation {
        Dock => "dock",
        Screen => "screen",
        ScoreOnly => "score_only",
        Minimize => "minimize",
    }
);

label_enum!(
    /// Terminal status of one logical task.
    TaskStatus {
        Completed => "completed",
        NoValidPose => "no_valid_pose",
        Rejected => "rejected",
        ExecutionFailed => "execution_failed",
        Cancelled => "cancelled",
    }
);

label_enum!(
    /// Status of one attempt of a task.
    AttemptStatus {
        Succeeded => "succeeded",
        Failed => "failed",
        Cancelled => "cancelled",
    }
);

label_enum!(
    /// Stage at which a pose geometry or a score was produced.
    ScoreStage {
        Input => "input",
        Search => "search",
        LocalMinimized => "local_minimized",
        DirectRescored => "direct_rescored",
        DirectMinimized => "direct_minimized",
        Final => "final",
    }
);

label_enum!(
    /// Whether the stage changed the coordinates, for pose identity.
    CoordinateStage {
        Input => "input",
        Search => "search",
        Refined => "refined",
        Final => "final",
    }
);

label_enum!(
    RankScopeKind {
        TaskFinal => "task_final",
        PerSeedHistorical => "per_seed_historical",
        PooledEnsemble => "pooled_ensemble",
    }
);

label_enum!(
    TiePolicy {
        /// Equal scores still get unique, contiguous ranks in stable order.
        StableOrdinal => "stable_ordinal",
        /// Equal scores share the smallest rank of their group (1,1,3).
        Competition => "competition",
    }
);

label_enum!(
    /// Availability of one named score component; only `Measured` has a value.
    Availability {
        Measured => "measured",
        Unsupported => "unsupported",
        NotEvaluated => "not_evaluated",
        Unknown => "unknown",
        NotApplicable => "not_applicable",
    }
);

label_enum!(
    /// What geometry an evaluation refers to.
    GeometryAssociation {
        SameStored => "same_stored",
        StoredParent => "stored_parent",
        HistoricalUnavailable => "historical_unavailable",
    }
);

label_enum!(
    EvaluationMode {
        Direct => "direct",
        Grid => "grid",
    }
);

label_enum!(
    Precision {
        Fp32 => "fp32",
        Fp64 => "fp64",
    }
);

fn direction_label(direction: ScoreDirection) -> &'static str {
    match direction {
        ScoreDirection::LowerIsBetter => "lower_is_better",
        ScoreDirection::HigherIsBetter => "higher_is_better",
    }
}

fn parse_direction(label: &str) -> Result<ScoreDirection, SchemaError> {
    match label {
        "lower_is_better" => Ok(ScoreDirection::LowerIsBetter),
        "higher_is_better" => Ok(ScoreDirection::HigherIsBetter),
        _ => invalid(format!("unknown score direction {label:?}")),
    }
}

/// Persisted label of a [`ScoreDirection`].
pub fn score_direction_label(direction: ScoreDirection) -> &'static str {
    direction_label(direction)
}

pub fn parse_score_direction(label: &str) -> Result<ScoreDirection, SchemaError> {
    parse_direction(label)
}

// ----------------------------------------------------------- schema registry

/// Logical column type. Parquet/Arrow mapping is the codec's concern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataType {
    Utf8,
    UInt64,
    Int32,
    Float64,
    Boolean,
    Binary,
    /// List whose item field carries its own nullability.
    List(&'static Field),
    Struct(&'static [Field]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field {
    pub name: &'static str,
    pub data_type: DataType,
    /// `false` means required (non-null) at this level; unknown values are
    /// nullable with a reason, never a zero/NaN/empty placeholder.
    pub nullable: bool,
    /// Physical unit, empty when dimensionless or non-numeric.
    pub unit: &'static str,
    /// Stable semantic identifier, independent of the column name.
    pub semantic: &'static str,
}

const fn field(
    name: &'static str,
    data_type: DataType,
    nullable: bool,
    unit: &'static str,
    semantic: &'static str,
) -> Field {
    Field {
        name,
        data_type,
        nullable,
        unit,
        semantic,
    }
}

const fn req(name: &'static str, data_type: DataType, semantic: &'static str) -> Field {
    field(name, data_type, false, "", semantic)
}

const fn opt(name: &'static str, data_type: DataType, semantic: &'static str) -> Field {
    field(name, data_type, true, "", semantic)
}

const fn item(data_type: DataType, semantic: &'static str) -> Field {
    field("item", data_type, false, "", semantic)
}

use DataType::{Binary, Boolean, Float64, Int32, List, Struct, UInt64, Utf8};

static ATOM_FIELDS: [Field; 9] = [
    req("atom_index", UInt64, "atom.index"),
    req("element", Utf8, "atom.element"),
    opt("atom_name", Utf8, "atom.name"),
    opt("serial", UInt64, "atom.source_serial"),
    // Null is unknown; 0 is a known neutral atom.
    opt("formal_charge", Int32, "atom.formal_charge"),
    opt("partial_charge", Float64, "atom.partial_charge"),
    req("raw_type", Utf8, "atom.raw_type"),
    opt("isotope", Int32, "atom.isotope"),
    req("h_state", Utf8, "atom.h_state"),
];
static ATOM_ITEM: Field = item(Struct(&ATOM_FIELDS), "molecule.atom");

static BOND_FIELDS: [Field; 4] = [
    req("atom_a", UInt64, "bond.atom_a"),
    req("atom_b", UInt64, "bond.atom_b"),
    req("order", Utf8, "bond.order"),
    opt("stereo", Utf8, "bond.stereo"),
];
static BOND_ITEM: Field = item(Struct(&BOND_FIELDS), "molecule.bond");

static TORSION_MOVING: Field = item(UInt64, "torsion.moving_atom");
static TORSION_FIELDS: [Field; 3] = [
    req("parent_atom", UInt64, "torsion.parent_atom"),
    req("child_atom", UInt64, "torsion.child_atom"),
    req(
        "moving_atoms",
        List(&TORSION_MOVING),
        "torsion.moving_atoms",
    ),
];
static TORSION_ITEM: Field = item(Struct(&TORSION_FIELDS), "molecule.torsion");

static COORDINATE_ITEM: Field = field("item", Float64, false, "angstrom", "coordinate.xyz");

static COMPONENT_FIELDS: [Field; 5] = [
    req("term_id", Utf8, "score.term_id"),
    // Null unless availability is `measured`; a measured zero is 0.0.
    opt("value", Float64, "score.term_value"),
    req("unit", Utf8, "score.term_unit"),
    req("availability", Utf8, "score.term_availability"),
    opt("reason", Utf8, "score.term_reason"),
];
static COMPONENT_ITEM: Field = item(Struct(&COMPONENT_FIELDS), "score.component");

static EVALUATION_FIELDS: [Field; 16] = [
    req("stage", Utf8, "score.stage"),
    opt("geometry_id", Utf8, "score.geometry_id"),
    req("geometry_association", Utf8, "score.geometry_association"),
    req("profile_id", Utf8, "score.profile_id"),
    req("profile_version", Utf8, "score.profile_version"),
    req("parameter_digest", Utf8, "score.parameter_digest"),
    req("evaluation_mode", Utf8, "score.evaluation_mode"),
    req("precision", Utf8, "score.precision"),
    req("direction", Utf8, "score.direction"),
    req("unit", Utf8, "score.unit"),
    req("reference_convention", Utf8, "score.reference_convention"),
    opt("reference_id", Utf8, "score.reference_id"),
    opt("rank_score", Float64, "score.rank_score"),
    opt("reported_score", Float64, "score.reported_score"),
    opt("search_objective", Float64, "score.search_objective"),
    req("components", List(&COMPONENT_ITEM), "score.components"),
];
static EVALUATION_ITEM: Field = item(Struct(&EVALUATION_FIELDS), "pose.evaluation");

static ATTEMPT_FIELDS: [Field; 5] = [
    req("attempt_id", Utf8, "attempt.id"),
    req("retry_ordinal", UInt64, "attempt.retry_ordinal"),
    req("status", Utf8, "attempt.status"),
    // Null is unknown effort; 0 is known zero work.
    opt("spent_evaluations", UInt64, "attempt.spent_evaluations"),
    opt("execution_identity_id", Utf8, "attempt.execution_identity"),
];
static ATTEMPT_ITEM: Field = item(Struct(&ATTEMPT_FIELDS), "task.attempt");

static SCOPE_FIELDS: [Field; 7] = [
    req("scope_id", Utf8, "rank_scope.id"),
    req("kind", Utf8, "rank_scope.kind"),
    req("comparison_group_id", Utf8, "rank_scope.comparison_group"),
    req("final_stage", Utf8, "rank_scope.final_stage"),
    req("direction", Utf8, "rank_scope.direction"),
    req("tie_policy", Utf8, "rank_scope.tie_policy"),
    req("primary", Boolean, "rank_scope.primary"),
];
static SCOPE_ITEM: Field = item(Struct(&SCOPE_FIELDS), "task.rank_scope");

static STRING_ITEM: Field = item(Utf8, "task.input_ref");

static MOLECULES: [Field; 15] = [
    req("chunk_id", Utf8, "chunk.id"),
    req("molecule_id", Utf8, "molecule.content_id"),
    req("role", Utf8, "molecule.role"),
    req("prepared_schema", Utf8, "molecule.prepared_schema"),
    req("chemical_state_id", Utf8, "molecule.chemical_state"),
    req("source_sha256", Utf8, "molecule.source_digest"),
    req("mapping_policy", Utf8, "molecule.mapping_policy"),
    req("atom_count", UInt64, "molecule.atom_count"),
    req("atoms", List(&ATOM_ITEM), "molecule.atoms"),
    // Null is an unknown graph; an empty list is an authoritative empty graph.
    opt("bonds", List(&BOND_ITEM), "molecule.bonds"),
    req("bond_source", Utf8, "molecule.bond_source"),
    opt("torsions", List(&TORSION_ITEM), "molecule.torsions"),
    req("hydrogen_policy", Utf8, "molecule.hydrogen_policy"),
    opt("stereo_authority", Utf8, "molecule.stereo_authority"),
    opt("net_charge", Int32, "molecule.net_charge"),
];

static CONFORMERS: [Field; 11] = [
    req("chunk_id", Utf8, "chunk.id"),
    req("conformer_id", Utf8, "conformer.content_id"),
    req("molecule_id", Utf8, "molecule.content_id"),
    req("frame_id", Utf8, "conformer.frame"),
    req("atom_count", UInt64, "conformer.atom_count"),
    field(
        "coordinates_xyz",
        List(&COORDINATE_ITEM),
        false,
        "angstrom",
        "conformer.coordinates_xyz",
    ),
    req("source_digest", Utf8, "conformer.source_digest"),
    opt("member_id", Utf8, "conformer.member_id"),
    opt("generator_id", Utf8, "conformer.generator_id"),
    opt("parent_conformer_id", Utf8, "conformer.parent"),
    opt("template_payload", Binary, "conformer.template_payload"),
];

static TASKS: [Field; 17] = [
    req("chunk_id", Utf8, "chunk.id"),
    req("run_id", Utf8, "run.id"),
    req("task_id", Utf8, "task.id"),
    req("logical_ordinal", UInt64, "task.logical_ordinal"),
    req("operation", Utf8, "task.operation"),
    req("request_digest", Utf8, "task.request_digest"),
    opt("execution_identity_id", Utf8, "task.execution_identity"),
    req("status", Utf8, "task.status"),
    opt("error_code", Utf8, "task.error_code"),
    opt("error_message", Utf8, "task.error_message"),
    req("requested_modes", UInt64, "task.requested_modes"),
    req("retained_count", UInt64, "task.retained_count"),
    // Null is unknown total effort.
    opt("work_evaluations", UInt64, "task.work_evaluations"),
    req("attempts", List(&ATTEMPT_ITEM), "task.attempts"),
    req("rank_scopes", List(&SCOPE_ITEM), "task.rank_scopes"),
    opt("input_ligand_ref", Utf8, "task.input_ligand_ref"),
    req(
        "input_receptor_refs",
        List(&STRING_ITEM),
        "task.input_receptor_refs",
    ),
];

static POSES: [Field; 28] = [
    req("chunk_id", Utf8, "chunk.id"),
    req("pose_id", Utf8, "pose.id"),
    req("task_id", Utf8, "task.id"),
    req("attempt_id", Utf8, "attempt.id"),
    req("candidate_id", UInt64, "pose.candidate"),
    opt("parent_pose_id", Utf8, "pose.parent"),
    // Null when there is no parent; false labels a lineage-only parent.
    opt("parent_persisted", Boolean, "pose.parent_persisted"),
    req("role", Utf8, "pose.role"),
    req("stage", Utf8, "pose.stage"),
    req("ligand_conformer_id", Utf8, "pose.initial_ligand_conformer"),
    req(
        "receptor_conformer_id",
        Utf8,
        "pose.actual_receptor_conformer",
    ),
    req("frame_id", Utf8, "pose.frame"),
    req("atom_count", UInt64, "pose.atom_count"),
    field(
        "coordinates_xyz",
        List(&COORDINATE_ITEM),
        false,
        "angstrom",
        "pose.coordinates_xyz",
    ),
    // Null is unranked; ranks start at 1 and 0 is never written.
    opt("rank", UInt64, "pose.rank"),
    opt("rank_scope_id", Utf8, "pose.rank_scope"),
    opt("source_rank", UInt64, "pose.source_rank"),
    req("evaluations", List(&EVALUATION_ITEM), "pose.evaluations"),
    opt(
        "designated_evaluation",
        UInt64,
        "pose.designated_evaluation",
    ),
    opt("rank_score", Float64, "pose.flat_rank_score"),
    opt("reported_score", Float64, "pose.flat_reported_score"),
    opt("search_objective", Float64, "pose.flat_search_objective"),
    opt("rank_direction", Utf8, "pose.flat_direction"),
    opt("score_unit", Utf8, "pose.flat_unit"),
    opt("profile_id", Utf8, "pose.flat_profile"),
    opt("comparison_group_id", Utf8, "pose.flat_comparison_group"),
    req("valid", Boolean, "pose.valid"),
    req("validity_status", Utf8, "pose.validity_status"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableSchema {
    pub kind: TableKind,
    /// Physical key columns.
    pub key: &'static [&'static str],
    pub fields: &'static [Field],
}

static TABLE_SCHEMAS: [TableSchema; 4] = [
    TableSchema {
        kind: TableKind::Molecules,
        key: &["chunk_id", "molecule_id"],
        fields: &MOLECULES,
    },
    TableSchema {
        kind: TableKind::Conformers,
        key: &["chunk_id", "conformer_id"],
        fields: &CONFORMERS,
    },
    TableSchema {
        kind: TableKind::Tasks,
        key: &["chunk_id", "task_id"],
        fields: &TASKS,
    },
    TableSchema {
        kind: TableKind::Poses,
        key: &["chunk_id", "pose_id"],
        fields: &POSES,
    },
];

/// The frozen v1 schema of one table.
pub fn table(kind: TableKind) -> &'static TableSchema {
    TABLE_SCHEMAS
        .iter()
        .find(|t| t.kind == kind)
        .expect("every table kind is registered")
}

fn encode_field(e: &mut CanonicalEncoder, f: &Field) {
    e.str(f.name);
    encode_type(e, &f.data_type);
    e.bool(f.nullable).str(f.unit).str(f.semantic);
}

fn encode_type(e: &mut CanonicalEncoder, t: &DataType) {
    match t {
        Utf8 => e.str("utf8"),
        UInt64 => e.str("uint64"),
        Int32 => e.str("int32"),
        Float64 => e.str("float64"),
        Boolean => e.str("boolean"),
        Binary => e.str("binary"),
        List(item) => {
            e.str("list");
            encode_field(e, item);
            e
        }
        Struct(fields) => {
            e.str("struct").list(fields.len());
            for f in *fields {
                encode_field(e, f);
            }
            e
        }
    };
}

/// SHA-256 over the ordered field names, nested types, nullability, units and
/// semantic ids of one table (not Rust `Debug` text, not a Parquet encoding).
pub fn schema_fingerprint(kind: TableKind) -> String {
    let t = table(kind);
    let mut e = CanonicalEncoder::new("fd-result-schema-fingerprint-v1");
    e.str(SCHEMA_NAME)
        .u64(u64::from(SCHEMA_MAJOR))
        .u64(u64::from(SCHEMA_MINOR));
    e.str(kind.as_str()).list(t.key.len());
    for k in t.key {
        e.str(k);
    }
    e.list(t.fields.len());
    for f in t.fields {
        encode_field(&mut e, f);
    }
    e.finish_sha256().expect("registry has no floats")
}

/// Fingerprint of the whole registry (all four tables in fixed order).
pub fn registry_fingerprint() -> String {
    let mut e = CanonicalEncoder::new("fd-result-registry-fingerprint-v1");
    e.list(TableKind::ALL.len());
    for kind in TableKind::ALL {
        e.str(&schema_fingerprint(*kind));
    }
    e.finish_sha256().expect("registry has no floats")
}

/// Metadata every result file carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileMetadata {
    pub table: TableKind,
    pub run_id: String,
    pub chunk_id: String,
    pub schema_major: u32,
    pub schema_minor: u32,
    pub schema_fingerprint: String,
    pub unit_convention: String,
}

impl FileMetadata {
    pub fn current(table: TableKind, run_id: &str, chunk_id: &str) -> Result<Self, SchemaError> {
        non_empty("run_id", run_id)?;
        non_empty("chunk_id", chunk_id)?;
        Ok(Self {
            table,
            run_id: run_id.to_owned(),
            chunk_id: chunk_id.to_owned(),
            schema_major: SCHEMA_MAJOR,
            schema_minor: SCHEMA_MINOR,
            schema_fingerprint: schema_fingerprint(table),
            unit_convention: UNIT_CONVENTION.to_owned(),
        })
    }

    /// Key/value pairs in the persisted order.
    pub fn to_pairs(&self) -> Vec<(&'static str, String)> {
        vec![
            ("fd.table_kind", self.table.as_str().to_owned()),
            ("fd.schema_name", SCHEMA_NAME.to_owned()),
            ("fd.schema_major", self.schema_major.to_string()),
            ("fd.schema_minor", self.schema_minor.to_string()),
            ("fd.schema_fingerprint", self.schema_fingerprint.clone()),
            ("fd.run_id", self.run_id.clone()),
            ("fd.chunk_id", self.chunk_id.clone()),
            ("fd.unit_convention", self.unit_convention.clone()),
        ]
    }

    /// Parse and check pairs read from a file. Unknown major, an unknown table
    /// kind, a different unit convention, or a same-minor fingerprint that
    /// differs from this registry are rejected; a newer minor is accepted as
    /// additive (the caller must preserve or reject unknown fields on rewrite).
    pub fn from_pairs(pairs: &[(String, String)]) -> Result<Self, SchemaError> {
        let get = |key: &str| {
            let mut found = pairs.iter().filter(|(k, _)| k == key);
            match (found.next(), found.next()) {
                (Some((_, v)), None) => Ok(v.clone()),
                (None, _) => Err(SchemaError::Incompatible(format!("missing metadata {key}"))),
                _ => Err(SchemaError::Incompatible(format!(
                    "duplicate metadata {key}"
                ))),
            }
        };
        let number = |key: &str| {
            get(key)?
                .parse::<u32>()
                .map_err(|_| SchemaError::Incompatible(format!("bad {key}")))
        };
        if get("fd.schema_name")? != SCHEMA_NAME {
            return Err(SchemaError::Incompatible("unknown schema name".into()));
        }
        let major = number("fd.schema_major")?;
        let minor = number("fd.schema_minor")?;
        if major != SCHEMA_MAJOR {
            return Err(SchemaError::Incompatible(format!(
                "unsupported major {major}"
            )));
        }
        let table = TableKind::parse(&get("fd.table_kind")?)
            .map_err(|e| SchemaError::Incompatible(e.to_string()))?;
        let fingerprint = get("fd.schema_fingerprint")?;
        if minor == SCHEMA_MINOR && fingerprint != schema_fingerprint(table) {
            return Err(SchemaError::Incompatible(
                "schema fingerprint differs at the same version".into(),
            ));
        }
        let units = get("fd.unit_convention")?;
        if units != UNIT_CONVENTION {
            return Err(SchemaError::Incompatible("unit convention differs".into()));
        }
        Ok(Self {
            table,
            run_id: get("fd.run_id")?,
            chunk_id: get("fd.chunk_id")?,
            schema_major: major,
            schema_minor: minor,
            schema_fingerprint: fingerprint,
            unit_convention: units,
        })
    }
}

fn non_empty(what: &str, value: &str) -> Result<(), SchemaError> {
    if value.is_empty() {
        invalid(format!("{what} must be non-empty"))
    } else {
        Ok(())
    }
}

label_enum!(
    /// Why a pose row exists.
    PoseRole {
        InputEvaluated => "input_evaluated",
        Candidate => "candidate",
        Final => "final",
    }
);

// ------------------------------------------------------- scientific identity

#[derive(Clone, Debug, PartialEq)]
pub struct AtomIdentity {
    pub element: String,
    pub atom_name: Option<String>,
    pub serial: Option<u64>,
    /// `None` is unknown; `Some(0)` is a known neutral atom.
    pub formal_charge: Option<i32>,
    pub partial_charge: Option<f64>,
    pub raw_type: String,
    pub isotope: Option<i32>,
    pub h_state: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BondIdentity {
    pub atom_a: u64,
    pub atom_b: u64,
    pub order: String,
    pub stereo: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TorsionIdentity {
    pub parent_atom: u64,
    pub child_atom: u64,
    pub moving_atoms: Vec<u64>,
}

/// Everything that makes two prepared molecules the same chemical state and
/// topology. A display name, source hash, path or chunk is deliberately not a
/// field: they are separate columns and never change this identity. Atom order
/// is significant; bond order in the list is not (bonds are sorted).
#[derive(Clone, Debug, PartialEq)]
pub struct MoleculeIdentity {
    pub role: String,
    pub prepared_schema: String,
    /// Protonation/tautomer/state label of the prepared chemistry.
    pub chemical_state_id: String,
    pub net_charge: Option<i32>,
    pub hydrogen_policy: String,
    pub bond_source: String,
    pub atoms: Vec<AtomIdentity>,
    /// `None` is an unknown graph; `Some(vec![])` is an authoritative empty one.
    pub bonds: Option<Vec<BondIdentity>>,
    pub torsions: Option<Vec<TorsionIdentity>>,
}

/// Content identity of a prepared molecule (topology and chemical state).
pub fn molecule_id(m: &MoleculeIdentity) -> Result<String, SchemaError> {
    for (what, v) in [
        ("role", &m.role),
        ("prepared_schema", &m.prepared_schema),
        ("chemical_state_id", &m.chemical_state_id),
        ("hydrogen_policy", &m.hydrogen_policy),
        ("bond_source", &m.bond_source),
    ] {
        non_empty(what, v)?;
    }
    if m.atoms.is_empty() {
        return invalid("a molecule needs at least one atom");
    }
    for a in &m.atoms {
        non_empty("atom element", &a.element)?;
        non_empty("atom raw_type", &a.raw_type)?;
        non_empty("atom h_state", &a.h_state)?;
        if a.partial_charge.is_some_and(|q| !q.is_finite()) {
            return Err(SchemaError::NonFinite("atom partial charge"));
        }
    }
    let n = m.atoms.len() as u64;
    let mut bonds: Option<Vec<(u64, u64, &BondIdentity)>> = None;
    if let Some(list) = &m.bonds {
        let mut seen = BTreeSet::new();
        let mut sorted = Vec::with_capacity(list.len());
        for b in list {
            if b.atom_a >= n || b.atom_b >= n || b.atom_a == b.atom_b {
                return invalid("bond index out of range or self-bond");
            }
            let key = (b.atom_a.min(b.atom_b), b.atom_a.max(b.atom_b));
            if !seen.insert(key) {
                return invalid("duplicate undirected bond");
            }
            non_empty("bond order", &b.order)?;
            sorted.push((key.0, key.1, b));
        }
        sorted.sort_by_key(|&(a, b, _)| (a, b));
        bonds = Some(sorted);
    }
    if let Some(torsions) = &m.torsions {
        for t in torsions {
            let in_range = |i: &u64| *i < n;
            if !in_range(&t.parent_atom)
                || !in_range(&t.child_atom)
                || t.parent_atom == t.child_atom
                || !t.moving_atoms.iter().all(in_range)
            {
                return invalid("torsion index out of range");
            }
        }
    }
    let mut e = CanonicalEncoder::new("fd-molecule-id-v1");
    e.str(&m.role)
        .str(&m.prepared_schema)
        .str(&m.chemical_state_id)
        .opt_i32(m.net_charge)
        .str(&m.hydrogen_policy)
        .str(&m.bond_source)
        .list(m.atoms.len());
    for a in &m.atoms {
        e.str(&a.element)
            .opt_str(a.atom_name.as_deref())
            .opt_u64(a.serial)
            .opt_i32(a.formal_charge)
            .opt_f64(a.partial_charge)
            .str(&a.raw_type)
            .opt_i32(a.isotope)
            .str(&a.h_state);
    }
    match &bonds {
        None => {
            e.none();
        }
        Some(list) => {
            e.some().list(list.len());
            for (a, b, bond) in list {
                e.u64(*a)
                    .u64(*b)
                    .str(&bond.order)
                    .opt_str(bond.stereo.as_deref());
            }
        }
    }
    match &m.torsions {
        None => {
            e.none();
        }
        Some(list) => {
            e.some().list(list.len());
            for t in list {
                e.u64(t.parent_atom)
                    .u64(t.child_atom)
                    .list(t.moving_atoms.len());
                for a in &t.moving_atoms {
                    e.u64(*a);
                }
            }
        }
    }
    e.finish_sha256()
}

/// Checked `3 * atom_count` for an interleaved xyz list.
pub fn coordinate_len(atom_count: u64) -> Result<usize, SchemaError> {
    atom_count
        .checked_mul(3)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| SchemaError::Invalid("coordinate count overflows".into()))
}

fn check_coordinates(atom_count: u64, coordinates: &[f64]) -> Result<(), SchemaError> {
    if atom_count == 0 {
        return invalid("atom_count must be positive");
    }
    if coordinates.len() != coordinate_len(atom_count)? {
        return invalid(format!(
            "coordinates_xyz has {} entries, expected 3 * {atom_count}",
            coordinates.len()
        ));
    }
    if coordinates.iter().any(|c| !c.is_finite()) {
        return Err(SchemaError::NonFinite("coordinates_xyz"));
    }
    Ok(())
}

/// Content identity of a geometry: the molecule it realizes, its frame and the
/// exact coordinates (`-0.0` and `+0.0` share an identity; the stored bits are
/// not rewritten).
pub fn conformer_id(
    molecule_id: &str,
    frame_id: &str,
    atom_count: u64,
    coordinates: &[f64],
) -> Result<String, SchemaError> {
    non_empty("molecule_id", molecule_id)?;
    non_empty("frame_id", frame_id)?;
    check_coordinates(atom_count, coordinates)?;
    let mut e = CanonicalEncoder::new("fd-conformer-id-v1");
    e.str(molecule_id)
        .str(frame_id)
        .u64(atom_count)
        .list(coordinates.len());
    for c in coordinates {
        e.f64(*c);
    }
    e.finish_sha256()
}

/// What a scorer is: profile, version, parameters, mode and requested precision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScorerIdentity {
    pub profile_id: String,
    pub profile_version: String,
    pub parameter_digest: String,
    pub evaluation_mode: EvaluationMode,
    pub requested_precision: Precision,
}

/// The scientific request: everything that changes a result, nothing about
/// where or how the result is stored or scheduled. There is no field for an
/// output path, row order, codec, shard size or device scheduling.
#[derive(Clone, Debug, PartialEq)]
pub struct RequestIdentity {
    pub operation: Operation,
    pub scorer: ScorerIdentity,
    pub seed: Option<u64>,
    pub input_ligand_id: String,
    /// Receptor ensemble members; order does not matter (sorted internally).
    pub input_receptor_ids: Vec<String>,
    /// Search budget and every other result-changing policy, as
    /// `name -> canonical value text`; ordered by name.
    pub policy: std::collections::BTreeMap<String, String>,
}

pub fn request_digest(r: &RequestIdentity) -> Result<String, SchemaError> {
    non_empty("input_ligand_id", &r.input_ligand_id)?;
    for k in r.policy.keys() {
        non_empty("policy key", k)?;
    }
    let mut receptors = r.input_receptor_ids.clone();
    receptors.sort();
    if receptors.windows(2).any(|w| w[0] == w[1]) || receptors.iter().any(|x| x.is_empty()) {
        return invalid("receptor ids must be non-empty and distinct");
    }
    let mut e = CanonicalEncoder::new("fd-request-digest-v1");
    e.str(r.operation.as_str())
        .str(&r.scorer.profile_id)
        .str(&r.scorer.profile_version)
        .str(&r.scorer.parameter_digest)
        .str(r.scorer.evaluation_mode.as_str())
        .str(r.scorer.requested_precision.as_str())
        .opt_u64(r.seed)
        .str(&r.input_ligand_id)
        .list(receptors.len());
    for id in &receptors {
        e.str(id);
    }
    e.list(r.policy.len());
    for (k, v) in &r.policy {
        e.str(k).str(v);
    }
    e.finish_sha256()
}

/// What actually ran. Unknown parts are `None`, never an empty string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObservedExecution {
    pub backend: String,
    pub device_name: Option<String>,
    pub driver_version: Option<String>,
    pub kernel_digest: Option<String>,
    pub binary_version: String,
    pub observed_precision: Precision,
    pub rng_policy: String,
}

/// Identity of the observed execution, in its own domain: it is stored beside
/// the request digest and is never equal to it for the same text.
pub fn execution_identity(x: &ObservedExecution) -> Result<String, SchemaError> {
    non_empty("backend", &x.backend)?;
    non_empty("binary_version", &x.binary_version)?;
    non_empty("rng_policy", &x.rng_policy)?;
    let mut e = CanonicalEncoder::new("fd-execution-identity-v1");
    e.str(&x.backend)
        .opt_str(x.device_name.as_deref())
        .opt_str(x.driver_version.as_deref())
        .opt_str(x.kernel_digest.as_deref())
        .str(&x.binary_version)
        .str(x.observed_precision.as_str())
        .str(&x.rng_policy);
    e.finish_sha256()
}

/// Attempt identity: carries the task and the retry ordinal. The seed and the
/// logical start are independent of routing and are not part of it.
pub fn attempt_id(task_id: &str, retry_ordinal: u64) -> String {
    format!("{task_id}#attempt-{retry_ordinal}")
}

/// Pose identity from run, task, attempt, logical candidate and the
/// coordinate-changing stage. Never from rank, chunk, row position or arrival.
pub fn pose_id(
    run_id: &str,
    task_id: &str,
    attempt_id: &str,
    candidate_id: u64,
    stage: CoordinateStage,
) -> Result<String, SchemaError> {
    non_empty("run_id", run_id)?;
    non_empty("task_id", task_id)?;
    non_empty("attempt_id", attempt_id)?;
    let mut e = CanonicalEncoder::new("fd-pose-id-v1");
    e.str(run_id)
        .str(task_id)
        .str(attempt_id)
        .u64(candidate_id)
        .str(stage.as_str());
    e.finish_sha256()
}

// ------------------------------------------------------------ scores & ranks

/// Authoritative term specification per empirical scoring profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisteredScoreTerm {
    pub term_id: &'static str,
    pub unit: &'static str,
}

const VINA_LIKE_TERMS: &[RegisteredScoreTerm] = &[
    RegisteredScoreTerm {
        term_id: "inter",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "intra",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "intra_reference",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "torsion",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "box_penalty",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "constraint_penalty",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "restraint_penalty",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "conformational_divisor",
        unit: "dimensionless",
    },
    RegisteredScoreTerm {
        term_id: "rotational_weight",
        unit: "dimensionless",
    },
    RegisteredScoreTerm {
        term_id: "vina_effective_torsions",
        unit: "count",
    },
    RegisteredScoreTerm {
        term_id: "active_torsion_count",
        unit: "count",
    },
    RegisteredScoreTerm {
        term_id: "reported_torsdof",
        unit: "count",
    },
    RegisteredScoreTerm {
        term_id: "receptor_strain",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "solvation",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "gauss1",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "gauss2",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "repulsion",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "hydrophobic",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "hydrogen",
        unit: "kcal/mol",
    },
];

const AD4_TERMS: &[RegisteredScoreTerm] = &[
    RegisteredScoreTerm {
        term_id: "inter",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "intra",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "intra_reference",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "torsion",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "box_penalty",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "constraint_penalty",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "restraint_penalty",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "conformational_divisor",
        unit: "dimensionless",
    },
    RegisteredScoreTerm {
        term_id: "rotational_weight",
        unit: "dimensionless",
    },
    RegisteredScoreTerm {
        term_id: "vina_effective_torsions",
        unit: "count",
    },
    RegisteredScoreTerm {
        term_id: "active_torsion_count",
        unit: "count",
    },
    RegisteredScoreTerm {
        term_id: "reported_torsdof",
        unit: "count",
    },
    RegisteredScoreTerm {
        term_id: "receptor_strain",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "vdw",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "constraint_penalty",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "torsion_count",
        unit: "count",
    },
    RegisteredScoreTerm {
        term_id: "torsional_weight",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "hbond",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "elec",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "desolv",
        unit: "kcal/mol",
    },
];

const FERRUM_TERMS: &[RegisteredScoreTerm] = &[
    RegisteredScoreTerm {
        term_id: "inter",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "intra",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "intra_reference",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "torsion",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "box_penalty",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "constraint_penalty",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "restraint_penalty",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "conformational_divisor",
        unit: "dimensionless",
    },
    RegisteredScoreTerm {
        term_id: "rotational_weight",
        unit: "dimensionless",
    },
    RegisteredScoreTerm {
        term_id: "vina_effective_torsions",
        unit: "count",
    },
    RegisteredScoreTerm {
        term_id: "active_torsion_count",
        unit: "count",
    },
    RegisteredScoreTerm {
        term_id: "reported_torsdof",
        unit: "count",
    },
    RegisteredScoreTerm {
        term_id: "receptor_strain",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "steric",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "constraint_penalty",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "lipophilic",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "hbond_polar",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "electrostatic",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "desolvation",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "inter_lj_repulsive",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "inter_lj_attractive",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "inter_steric_barrier",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "intra_lj_repulsive",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "intra_lj_attractive",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "hydrophobic",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "hydrogen_bond",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "screened_formal_charge",
        unit: "kcal/mol",
    },
    RegisteredScoreTerm {
        term_id: "interaction_total",
        unit: "kcal/mol",
    },
];

/// Returns the registered term/unit table for a known empirical scoring profile.
pub fn registered_profile_terms(profile_id: &str) -> Option<&'static [RegisteredScoreTerm]> {
    match profile_id {
        "vina" | "vinardo" => Some(VINA_LIKE_TERMS),
        "ad4" => Some(AD4_TERMS),
        "ferrum-s0" | "ferrum-s1" => Some(FERRUM_TERMS),
        _ => None,
    }
}

/// Returns the expected unit for `(profile_id, term_id)`, if registered.
pub fn expected_term_unit(profile_id: &str, term_id: &str) -> Option<&'static str> {
    registered_profile_terms(profile_id)?
        .iter()
        .find(|spec| spec.term_id == term_id)
        .map(|spec| spec.unit)
}

/// One named score component. Only `Measured` carries a number; `Unsupported`,
/// `NotEvaluated`, `Unknown` and `NotApplicable` are never zero.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreComponent {
    pub term_id: String,
    pub unit: String,
    pub availability: Availability,
    pub value: Option<f64>,
    pub reason: Option<String>,
}

impl ScoreComponent {
    pub fn measured(term_id: &str, unit: &str, value: f64) -> Result<Self, SchemaError> {
        Self {
            term_id: term_id.to_owned(),
            unit: unit.to_owned(),
            availability: Availability::Measured,
            value: Some(value),
            reason: None,
        }
        .checked()
    }

    /// A component that has no value. `availability` must not be `Measured`.
    pub fn unavailable(
        term_id: &str,
        unit: &str,
        availability: Availability,
        reason: Option<&str>,
    ) -> Result<Self, SchemaError> {
        Self {
            term_id: term_id.to_owned(),
            unit: unit.to_owned(),
            availability,
            value: None,
            reason: reason.map(str::to_owned),
        }
        .checked()
    }

    pub fn validate(&self) -> Result<(), SchemaError> {
        non_empty("term_id", &self.term_id)?;
        non_empty("term unit", &self.unit)?;
        match (self.availability, self.value) {
            (Availability::Measured, Some(v)) if v.is_finite() => {}
            (Availability::Measured, Some(_)) => {
                return Err(SchemaError::NonFinite("score component"))
            }
            (Availability::Measured, None) => return invalid("a measured term needs a value"),
            (_, Some(_)) => return invalid("an unavailable term must not carry a value"),
            (_, None) => {}
        }
        if self.reason.as_deref() == Some("") {
            return invalid("an empty reason is not a reason");
        }
        Ok(())
    }

    pub fn checked(self) -> Result<Self, SchemaError> {
        self.validate()?;
        Ok(self)
    }
}

/// One scoring of one geometry at one stage.
#[derive(Clone, Debug, PartialEq)]
pub struct EvaluationRecord {
    pub stage: ScoreStage,
    pub geometry_association: GeometryAssociation,
    /// The evaluated geometry; `None` only for `HistoricalUnavailable`.
    pub geometry_id: Option<String>,
    pub profile_id: String,
    pub profile_version: String,
    pub parameter_digest: String,
    pub evaluation_mode: EvaluationMode,
    pub precision: Precision,
    pub direction: ScoreDirection,
    pub unit: String,
    pub reference_convention: String,
    pub reference_id: Option<String>,
    /// Key used for the final ranking; `None` when this evaluation has none.
    pub rank_score: Option<f64>,
    pub reported_score: Option<f64>,
    pub search_objective: Option<f64>,
    pub components: Vec<ScoreComponent>,
}

impl EvaluationRecord {
    pub fn validate(&self) -> Result<(), SchemaError> {
        for (what, v) in [
            ("profile_id", &self.profile_id),
            ("profile_version", &self.profile_version),
            ("parameter_digest", &self.parameter_digest),
            ("unit", &self.unit),
            ("reference_convention", &self.reference_convention),
        ] {
            non_empty(what, v)?;
        }
        match (self.geometry_association, &self.geometry_id) {
            (GeometryAssociation::HistoricalUnavailable, None) => {}
            (GeometryAssociation::HistoricalUnavailable, Some(_)) => {
                return invalid("a historical geometry that is not retained has no id")
            }
            (_, Some(id)) => non_empty("geometry_id", id)?,
            (_, None) => return invalid("an associated geometry needs an id"),
        }
        for v in [self.rank_score, self.reported_score, self.search_objective]
            .into_iter()
            .flatten()
        {
            if !v.is_finite() {
                return Err(SchemaError::NonFinite("evaluation score"));
            }
        }
        let Some(_profile_terms) = registered_profile_terms(&self.profile_id) else {
            return invalid(format!(
                "unregistered scorer profile_id {:?}",
                self.profile_id
            ));
        };
        if self.unit != "kcal/mol" {
            return invalid(format!(
                "profile {} expects unit kcal/mol, got {:?}",
                self.profile_id, self.unit
            ));
        }
        let mut terms = BTreeSet::new();
        for c in &self.components {
            c.validate()?;
            let Some(expected_unit) = expected_term_unit(&self.profile_id, &c.term_id) else {
                return invalid(format!(
                    "unregistered score term {} for profile {}",
                    c.term_id, self.profile_id
                ));
            };
            if c.unit != expected_unit {
                return invalid(format!(
                    "score term {} expects unit {expected_unit}, got {:?}",
                    c.term_id, c.unit
                ));
            }
            if !terms.insert(&c.term_id) {
                return invalid(format!("duplicate score term {}", c.term_id));
            }
        }
        Ok(())
    }

    pub fn checked(self) -> Result<Self, SchemaError> {
        self.validate()?;
        Ok(self)
    }
}

/// Two evaluations may be ranked against each other only if scorer, version,
/// parameters, mode, direction, unit and reference convention all agree;
/// matching kcal/mol is not enough.
pub fn ensure_comparable(a: &EvaluationRecord, b: &EvaluationRecord) -> Result<(), SchemaError> {
    let same = a.profile_id == b.profile_id
        && a.profile_version == b.profile_version
        && a.parameter_digest == b.parameter_digest
        && a.evaluation_mode == b.evaluation_mode
        && a.direction == b.direction
        && a.unit == b.unit
        && a.reference_convention == b.reference_convention
        && a.reference_id == b.reference_id;
    if same {
        Ok(())
    } else {
        invalid("scores come from different scoring definitions and are not comparable")
    }
}

/// Stable id of the set of evaluations that may be compared: scorer and
/// parameters, direction, unit, reference policy and the chemical state and
/// frame the geometries share.
pub fn comparison_group_id(
    e: &EvaluationRecord,
    chemical_state_id: &str,
    frame_id: &str,
) -> Result<String, SchemaError> {
    non_empty("chemical_state_id", chemical_state_id)?;
    non_empty("frame_id", frame_id)?;
    let mut c = CanonicalEncoder::new("fd-comparison-group-v1");
    c.str(&e.profile_id)
        .str(&e.profile_version)
        .str(&e.parameter_digest)
        .str(e.evaluation_mode.as_str())
        .str(direction_label(e.direction))
        .str(&e.unit)
        .str(&e.reference_convention)
        .opt_str(e.reference_id.as_deref())
        .str(chemical_state_id)
        .str(frame_id);
    c.finish_sha256()
}

/// An explicit ranking scope.
#[derive(Clone, Debug, PartialEq)]
pub struct RankScope {
    pub scope_id: String,
    pub kind: RankScopeKind,
    pub comparison_group_id: String,
    pub final_stage: ScoreStage,
    pub direction: ScoreDirection,
    pub tie_policy: TiePolicy,
    /// The persisted final ranking of the task. Exactly one scope of a ranked
    /// dock/screen task is primary; a per-seed historical scope never is.
    pub primary: bool,
}

impl RankScope {
    pub fn validate(&self) -> Result<(), SchemaError> {
        non_empty("scope_id", &self.scope_id)?;
        non_empty("comparison_group_id", &self.comparison_group_id)?;
        if self.primary {
            if self.kind == RankScopeKind::PerSeedHistorical {
                return invalid("a per-seed historical scope cannot be the primary ranking");
            }
            if self.tie_policy != TiePolicy::StableOrdinal {
                return invalid("a primary scope needs unique ranks (stable_ordinal ties)");
            }
        }
        Ok(())
    }

    pub fn checked(self) -> Result<Self, SchemaError> {
        self.validate()?;
        Ok(self)
    }
}

/// One member of a scope for rank validation.
#[derive(Clone, Debug, PartialEq)]
pub struct ScopedRank {
    pub pose_id: String,
    /// `None` is unranked. `Some(0)` is invalid.
    pub rank: Option<u64>,
    pub score: Option<f64>,
}

/// Check the ranks of every member of `scope`. A primary scope needs all
/// members ranked with unique contiguous `1..N`, scores present and ordered by
/// the scope direction. A non-primary stable-ordinal scope needs the same ranks
/// where present; a competition scope needs `1 + (number of strictly better
/// scores)`. Score ties never require equal ranks under `stable_ordinal`.
pub fn validate_rank_scope(scope: &RankScope, members: &[ScopedRank]) -> Result<(), SchemaError> {
    scope.validate()?;
    let mut ids = BTreeSet::new();
    for m in members {
        if !ids.insert(&m.pose_id) {
            return invalid("a pose appears twice in a rank scope");
        }
        if m.rank == Some(0) {
            return invalid("rank 0 is invalid: an unranked pose has a null rank");
        }
        if m.score.is_some_and(|s| !s.is_finite()) {
            return Err(SchemaError::NonFinite("ranked score"));
        }
    }
    let ranked: Vec<&ScopedRank> = members.iter().filter(|m| m.rank.is_some()).collect();
    if scope.primary && ranked.len() != members.len() {
        return invalid("every member of a primary scope must be ranked");
    }
    if ranked.iter().any(|m| m.score.is_none()) {
        return invalid("a ranked pose needs a ranking score");
    }
    let better = |a: f64, b: f64| match scope.direction {
        ScoreDirection::LowerIsBetter => a < b,
        ScoreDirection::HigherIsBetter => a > b,
    };
    match scope.tie_policy {
        TiePolicy::StableOrdinal => {
            let mut by_rank: Vec<(u64, f64)> = ranked
                .iter()
                .map(|m| (m.rank.unwrap(), m.score.unwrap()))
                .collect();
            by_rank.sort_by_key(|&(r, _)| r);
            for (i, &(rank, _)) in by_rank.iter().enumerate() {
                if rank != i as u64 + 1 {
                    return invalid("ranks must be unique and contiguous from 1");
                }
            }
            for w in by_rank.windows(2) {
                if better(w[1].1, w[0].1) {
                    return invalid("a lower rank has a worse score than a higher rank");
                }
            }
        }
        TiePolicy::Competition => {
            for m in &ranked {
                let score = m.score.unwrap();
                let strictly_better = ranked
                    .iter()
                    .filter(|o| better(o.score.unwrap(), score))
                    .count() as u64;
                if m.rank != Some(strictly_better + 1) {
                    return invalid("competition rank must be 1 + the number of better scores");
                }
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------- records

/// Link to the pose a refinement started from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoseParent {
    pub pose_id: String,
    /// `false` labels a lineage-only parent that is not a row of the dataset.
    pub persisted: bool,
}

/// One persisted pose. Coordinates are stored exactly as given.
#[derive(Clone, Debug, PartialEq)]
pub struct PoseRecord {
    pub pose_id: String,
    pub task_id: String,
    pub attempt_id: String,
    pub candidate_id: u64,
    pub parent: Option<PoseParent>,
    pub role: PoseRole,
    pub stage: CoordinateStage,
    pub ligand_conformer_id: String,
    /// The receptor conformer the pose was actually evaluated against.
    pub receptor_conformer_id: String,
    pub frame_id: String,
    pub atom_count: u64,
    /// Interleaved x, y, z in angstroms, `3 * atom_count` finite values.
    pub coordinates_xyz: Vec<f64>,
    /// `None` is unranked; ranks start at 1.
    pub rank: Option<u64>,
    pub rank_scope_id: Option<String>,
    pub source_rank: Option<u64>,
    pub evaluations: Vec<EvaluationRecord>,
    /// Index of the evaluation the flat score columns project.
    pub designated_evaluation: Option<usize>,
    pub valid: bool,
    pub validity_status: String,
}

/// The flat score columns of a pose row.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatScore {
    pub rank_score: Option<f64>,
    pub reported_score: Option<f64>,
    pub search_objective: Option<f64>,
    pub direction: ScoreDirection,
    pub unit: String,
    pub profile_id: String,
}

impl PoseRecord {
    pub fn validate(&self) -> Result<(), SchemaError> {
        for (what, v) in [
            ("pose_id", &self.pose_id),
            ("task_id", &self.task_id),
            ("attempt_id", &self.attempt_id),
            ("ligand_conformer_id", &self.ligand_conformer_id),
            ("receptor_conformer_id", &self.receptor_conformer_id),
            ("frame_id", &self.frame_id),
            ("validity_status", &self.validity_status),
        ] {
            non_empty(what, v)?;
        }
        check_coordinates(self.atom_count, &self.coordinates_xyz)?;
        if self.rank == Some(0) || self.source_rank == Some(0) {
            return invalid("rank 0 is invalid: an unranked pose has a null rank");
        }
        match (self.rank, &self.rank_scope_id) {
            (Some(_), None) => return invalid("a rank needs its rank scope"),
            (None, Some(_)) => {
                return invalid("a scope without a rank: unranked poses have neither")
            }
            _ => {}
        }
        if let Some(parent) = &self.parent {
            non_empty("parent pose id", &parent.pose_id)?;
            if parent.pose_id == self.pose_id {
                return invalid("a pose cannot be its own parent");
            }
        }
        if self.stage == CoordinateStage::Refined && self.parent.is_none() {
            return invalid("a refined geometry must keep its parent candidate");
        }
        for e in &self.evaluations {
            e.validate()?;
            match e.geometry_association {
                GeometryAssociation::SameStored => {
                    if e.geometry_id.as_deref() != Some(self.pose_id.as_str()) {
                        return invalid("same_stored evaluation geometry_id must match pose_id");
                    }
                }
                GeometryAssociation::StoredParent => {
                    let Some(parent) = &self.parent else {
                        return invalid("stored_parent evaluation requires pose.parent");
                    };
                    if !parent.persisted {
                        return invalid(
                            "stored_parent evaluation requires persisted=true parent pose",
                        );
                    }
                    if e.geometry_id.as_deref() != Some(parent.pose_id.as_str()) {
                        return invalid(
                            "stored_parent evaluation geometry_id must match parent.pose_id",
                        );
                    }
                }
                GeometryAssociation::HistoricalUnavailable => {
                    if e.geometry_id.is_some() {
                        return invalid(
                            "historical_unavailable evaluation must have null geometry_id",
                        );
                    }
                }
            }
        }
        if let Some(i) = self.designated_evaluation {
            if i >= self.evaluations.len() {
                return invalid("designated evaluation index is out of range");
            }
        }
        if self.role == PoseRole::Final && !self.valid {
            return invalid("a final pose must be valid");
        }
        Ok(())
    }

    pub fn checked(self) -> Result<Self, SchemaError> {
        self.validate()?;
        Ok(self)
    }

    /// The flat projection of the designated typed evaluation, if any.
    pub fn flat_projection(&self) -> Option<FlatScore> {
        let e = self.evaluations.get(self.designated_evaluation?)?;
        Some(FlatScore {
            rank_score: e.rank_score,
            reported_score: e.reported_score,
            search_objective: e.search_objective,
            direction: e.direction,
            unit: e.unit.clone(),
            profile_id: e.profile_id.clone(),
        })
    }

    /// Reject flat columns that are not exactly the designated evaluation's
    /// values (bitwise for floats). No serializer recomputation.
    pub fn check_flat_projection(&self, flat: Option<&FlatScore>) -> Result<(), SchemaError> {
        let same = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (None, None) => true,
            (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
            _ => false,
        };
        match (self.flat_projection(), flat) {
            (None, None) => Ok(()),
            (Some(p), Some(f))
                if same(p.rank_score, f.rank_score)
                    && same(p.reported_score, f.reported_score)
                    && same(p.search_objective, f.search_objective)
                    && p.direction == f.direction
                    && p.unit == f.unit
                    && p.profile_id == f.profile_id =>
            {
                Ok(())
            }
            _ => invalid("flat score columns differ from the designated evaluation"),
        }
    }
}

/// Amount of search effort: known (possibly zero) or unknown.
pub type Effort = Option<u64>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttemptRecord {
    pub attempt_id: String,
    pub retry_ordinal: u64,
    pub status: AttemptStatus,
    pub spent_evaluations: Effort,
    pub execution_identity_id: Option<String>,
}

/// The terminal row of one logical task.
#[derive(Clone, Debug, PartialEq)]
pub struct TaskRecord {
    pub task_id: String,
    pub run_id: String,
    pub logical_ordinal: u64,
    pub operation: Operation,
    pub request_digest: String,
    pub execution_identity_id: Option<String>,
    pub status: TaskStatus,
    pub error_code: Option<String>,
    pub requested_modes: u64,
    pub retained_count: u64,
    pub work_evaluations: Effort,
    pub attempts: Vec<AttemptRecord>,
    pub rank_scopes: Vec<RankScope>,
}

impl TaskRecord {
    pub fn validate(&self) -> Result<(), SchemaError> {
        for (what, v) in [
            ("task_id", &self.task_id),
            ("run_id", &self.run_id),
            ("request_digest", &self.request_digest),
        ] {
            non_empty(what, v)?;
        }
        // Attempts: contiguous ordinals, ids derived from task and ordinal.
        for (i, a) in self.attempts.iter().enumerate() {
            if a.retry_ordinal != i as u64
                || a.attempt_id != attempt_id(&self.task_id, a.retry_ordinal)
            {
                return invalid("attempt ids and ordinals must follow the task, from 0");
            }
        }
        match (self.status, self.attempts.last()) {
            // A preparation rejection may have no attempt at all.
            (TaskStatus::Rejected, None) => {}
            (_, None) => return invalid("a task that ran needs at least one attempt"),
            (TaskStatus::Completed | TaskStatus::NoValidPose, Some(a))
                if a.status != AttemptStatus::Succeeded =>
            {
                return invalid("a completed task ends on a succeeded attempt")
            }
            (TaskStatus::ExecutionFailed, Some(a)) if a.status != AttemptStatus::Failed => {
                return invalid("a failed task ends on a failed attempt")
            }
            (TaskStatus::Cancelled, Some(a)) if a.status == AttemptStatus::Succeeded => {
                return invalid("a cancelled task cannot end on a succeeded attempt")
            }
            _ => {}
        }
        // Effort: a total is known only if every attempt's effort is known.
        let known: Option<u64> = self.attempts.iter().try_fold(0u64, |sum, a| {
            a.spent_evaluations.and_then(|n| sum.checked_add(n))
        });
        if !self.attempts.is_empty() && self.work_evaluations != known {
            return invalid("task work must be the sum of attempts, unknown if any is unknown");
        }
        if self.retained_count > self.requested_modes {
            return invalid("more poses retained than requested");
        }
        match self.status {
            TaskStatus::Completed if self.retained_count == 0 => {
                return invalid("a completed task retains at least one pose")
            }
            TaskStatus::Completed => {}
            _ if self.retained_count != 0 => {
                return invalid("a task without a completed result retains no pose")
            }
            _ => {}
        }
        let mut scopes = BTreeSet::new();
        let mut primary = 0;
        for s in &self.rank_scopes {
            s.validate()?;
            if !scopes.insert(&s.scope_id) {
                return invalid("duplicate rank scope id");
            }
            primary += usize::from(s.primary);
        }
        match self.operation {
            // Evaluated or minimized inputs are not a docking ranking.
            Operation::ScoreOnly | Operation::Minimize if !self.rank_scopes.is_empty() => {
                return invalid("score-only and minimize tasks have no dock rank scope")
            }
            Operation::Dock | Operation::Screen => {
                if primary > 1 || (primary == 0 && self.retained_count > 0) {
                    return invalid("a ranked task has exactly one primary rank scope");
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub fn checked(self) -> Result<Self, SchemaError> {
        self.validate()?;
        Ok(self)
    }
}

/// A task with all of its persisted poses: ownership, attempts, ranks.
pub fn validate_task_poses(task: &TaskRecord, poses: &[PoseRecord]) -> Result<(), SchemaError> {
    task.validate()?;
    let is_retained_pose = |p: &PoseRecord| -> bool {
        match task.operation {
            Operation::Dock | Operation::Screen => p.role == PoseRole::Final,
            Operation::ScoreOnly | Operation::Minimize => {
                matches!(p.role, PoseRole::InputEvaluated | PoseRole::Final)
            }
        }
    };
    let retained_count_actual = poses.iter().filter(|p| is_retained_pose(p)).count() as u64;
    if retained_count_actual != task.retained_count {
        return invalid("retained_count differs from the number of retained poses");
    }
    let mut ids = BTreeSet::new();
    for p in poses {
        p.validate()?;
        if p.task_id != task.task_id {
            return invalid("a pose belongs to another task");
        }
        let expected_pose_id = pose_id(
            &task.run_id,
            &task.task_id,
            &p.attempt_id,
            p.candidate_id,
            p.stage,
        )?;
        if p.pose_id != expected_pose_id {
            return invalid(
                "pose_id does not match canonical run/task/attempt/candidate/stage identity",
            );
        }
        if !ids.insert(&p.pose_id) {
            return invalid("duplicate pose id");
        }
        let Some(attempt) = task.attempts.iter().find(|a| a.attempt_id == p.attempt_id) else {
            return invalid("a pose references an unknown attempt");
        };
        if attempt.status != AttemptStatus::Succeeded {
            return invalid("a successful pose on a failed or cancelled attempt");
        }
        if task.status != TaskStatus::Completed && is_retained_pose(p) {
            return invalid("a non-completed task cannot persist a retained final pose");
        }
        if matches!(task.operation, Operation::ScoreOnly | Operation::Minimize)
            && (p.rank.is_some() || p.rank_scope_id.is_some())
        {
            return invalid("score-only and minimize poses never carry a dock rank");
        }
    }
    for scope in &task.rank_scopes {
        let mut baseline_eval: Option<(&EvaluationRecord, &str)> = None;
        let mut members: Vec<ScopedRank> = Vec::new();
        for p in poses
            .iter()
            .filter(|p| p.rank_scope_id.as_deref() == Some(scope.scope_id.as_str()))
        {
            if scope.primary && !is_retained_pose(p) {
                return invalid("a primary rank scope may contain only retained final poses");
            }
            let designated = p.designated_evaluation.and_then(|i| p.evaluations.get(i));
            if let Some(eval) = designated {
                if eval.stage != scope.final_stage {
                    return invalid(
                        "ranked pose evaluation stage does not match rank scope final_stage",
                    );
                }
                if eval.direction != scope.direction {
                    return invalid(
                        "ranked pose evaluation direction does not match rank scope direction",
                    );
                }
                match baseline_eval {
                    Some((first_eval, first_frame)) => {
                        ensure_comparable(first_eval, eval)?;
                        if first_frame != p.frame_id {
                            return invalid(
                                "poses within a rank scope must share one reference frame",
                            );
                        }
                    }
                    None => baseline_eval = Some((eval, &p.frame_id)),
                }
            } else if p.rank.is_some() {
                return invalid("a ranked pose requires a valid designated evaluation");
            }
            members.push(ScopedRank {
                pose_id: p.pose_id.clone(),
                rank: p.rank,
                score: designated.and_then(|e| e.rank_score),
            });
        }
        validate_rank_scope(scope, &members)?;
        if scope.primary && members.len() as u64 != task.retained_count {
            return invalid("every retained pose is ranked in the primary scope");
        }
    }
    if poses.iter().any(|p| {
        p.rank_scope_id
            .as_ref()
            .is_some_and(|id| !task.rank_scopes.iter().any(|s| &s.scope_id == id))
    }) {
        return invalid("a pose names a rank scope its task does not define");
    }
    Ok(())
}

/// A molecule row reduced to what references need.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoleculeRef {
    pub molecule_id: String,
    pub chemical_state_id: String,
    pub atom_count: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConformerRef {
    pub conformer_id: String,
    pub molecule_id: String,
    pub frame_id: String,
    pub atom_count: u64,
}

/// One chunk, closed under foreign keys. Joins are by `(chunk, id)`; this
/// function sees one chunk only.
#[derive(Clone, Debug, Default)]
pub struct ChunkRows {
    pub molecules: Vec<MoleculeRef>,
    pub conformers: Vec<ConformerRef>,
    pub tasks: Vec<TaskRecord>,
    pub poses: Vec<PoseRecord>,
}

fn unique<'a>(ids: impl Iterator<Item = &'a String>, what: &str) -> Result<(), SchemaError> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if !seen.insert(id) {
            return invalid(format!("duplicate {what} id {id}"));
        }
    }
    Ok(())
}

/// Local foreign-key and invariant check of one chunk.
pub fn validate_chunk(chunk: &ChunkRows) -> Result<(), SchemaError> {
    unique(chunk.molecules.iter().map(|m| &m.molecule_id), "molecule")?;
    for m in &chunk.molecules {
        non_empty("chemical_state_id", &m.chemical_state_id)?;
    }
    unique(
        chunk.conformers.iter().map(|c| &c.conformer_id),
        "conformer",
    )?;
    unique(chunk.tasks.iter().map(|t| &t.task_id), "task")?;
    unique(chunk.poses.iter().map(|p| &p.pose_id), "pose")?;
    for c in &chunk.conformers {
        let Some(m) = chunk
            .molecules
            .iter()
            .find(|m| m.molecule_id == c.molecule_id)
        else {
            return invalid("a conformer references a molecule missing from its chunk");
        };
        if m.atom_count != c.atom_count {
            return invalid("conformer and molecule atom counts differ");
        }
    }
    let conformer = |id: &str| chunk.conformers.iter().find(|c| c.conformer_id == id);
    let poses_by_id: BTreeMap<&str, &PoseRecord> = chunk
        .poses
        .iter()
        .map(|p| (p.pose_id.as_str(), p))
        .collect();
    for p in &chunk.poses {
        let (Some(lig), Some(rec)) = (
            conformer(&p.ligand_conformer_id),
            conformer(&p.receptor_conformer_id),
        ) else {
            return invalid("a pose references a conformer missing from its chunk");
        };
        if let Some(parent) = &p.parent {
            if parent.pose_id == p.pose_id {
                return invalid("a pose cannot reference itself as its parent");
            }
            if parent.persisted {
                let Some(&par) = poses_by_id.get(parent.pose_id.as_str()) else {
                    return invalid("a pose claims a persisted parent missing from its chunk");
                };
                if par.task_id != p.task_id {
                    return invalid("a pose's persisted parent belongs to a different task");
                }
                if par.frame_id != p.frame_id {
                    return invalid("a pose's persisted parent uses a different reference frame");
                }
                let par_lig = conformer(&par.ligand_conformer_id).map(|c| c.molecule_id.as_str());
                if par_lig != Some(lig.molecule_id.as_str()) {
                    return invalid("a pose's persisted parent belongs to a different ligand");
                }
                let mut seen = BTreeSet::from([p.pose_id.as_str()]);
                let mut cur = par;
                while let Some(next_p) = &cur.parent {
                    if !seen.insert(next_p.pose_id.as_str()) {
                        return invalid("pose parent lineage contains a cycle");
                    }
                    if !next_p.persisted {
                        break;
                    }
                    let Some(&next_pose) = poses_by_id.get(next_p.pose_id.as_str()) else {
                        break;
                    };
                    cur = next_pose;
                }
            }
        }
        if rec.frame_id != p.frame_id {
            return invalid("receptor conformer frame differs from the pose frame");
        }
        if lig.atom_count != p.atom_count {
            return invalid("pose and ligand conformer atom counts differ");
        }
        if !chunk.tasks.iter().any(|t| t.task_id == p.task_id) {
            return invalid("a pose references a task missing from its chunk");
        }
    }
    for t in &chunk.tasks {
        let poses: Vec<PoseRecord> = chunk
            .poses
            .iter()
            .filter(|p| p.task_id == t.task_id)
            .cloned()
            .collect();
        validate_task_poses(t, &poses)?;
        for scope in &t.rank_scopes {
            let mut scope_molecule: Option<&str> = None;
            for p in poses
                .iter()
                .filter(|p| p.rank_scope_id.as_deref() == Some(scope.scope_id.as_str()))
            {
                let lig_mol = conformer(&p.ligand_conformer_id)
                    .and_then(|c| {
                        chunk
                            .molecules
                            .iter()
                            .find(|m| m.molecule_id == c.molecule_id)
                    })
                    .ok_or_else(|| {
                        SchemaError::Invalid(
                            "ranked pose references a ligand molecule missing from chunk".into(),
                        )
                    })?;
                match scope_molecule {
                    Some(prev) if prev != lig_mol.molecule_id => {
                        return invalid(
                            "poses within a rank scope cannot compare distinct ligands",
                        );
                    }
                    None => scope_molecule = Some(lig_mol.molecule_id.as_str()),
                    _ => {}
                }
                if let Some(eval) = p.designated_evaluation.and_then(|i| p.evaluations.get(i)) {
                    let expected_group =
                        comparison_group_id(eval, &lig_mol.chemical_state_id, &p.frame_id)?;
                    if expected_group != scope.comparison_group_id {
                        return invalid(
                            "ranked pose chemical state/evaluation does not match rank scope comparison_group_id",
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
