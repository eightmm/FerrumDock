//! Bounded host-only distance geometry for a restricted, explicit chemical state.
//! All graph and coordinate indices are zero-based. Source atoms retain their
//! order and generated hydrogens follow in parent order. Coordinates are in Å.

mod bounds;
mod embed;
mod graph;
mod metric;
mod sdf;
mod smiles;
mod stereo_guard;

pub use bounds::{distance_bounds, DistanceBounds};
pub use embed::{
    derive_member_seed, embed, embed_and_prepare, rederive_member, Conformer, EmbedOptions,
    EmbeddedPreparedMember, Ensemble, MemberPreparationFailure, PreparedEnsemble, PreparedMember,
    Rejections, EMBEDDED_SMILES_SCHEMA,
};
pub use graph::{Atom, Edge, EmbeddingSource, Graph, Origin};
pub use metric::aligned_rmsd;
pub use sdf::parse_sdf_2d;
pub use smiles::parse_smiles;

/// Identifies the geometry constraints, sampling and retention rules in this foundation.
pub const PROFILE_ID: &str = "fd-dg-v1";

pub const MAX_DG_ATOMS: usize = 256;

/// Maximum candidate attempts and retained members in one bounded embedding batch.
pub const MAX_DG_CANDIDATES: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Input(&'static str),
    Sdf(crate::gateway::SdfError),
    Chemistry(String),
    AtomLimit,
    Bounds(&'static str),
    Geometry(&'static str),
    NoConformers {
        attempted: usize,
        rejected: Rejections,
    },
    NoPreparedConformers {
        attempted: usize,
        rejected: Rejections,
        preparation_failures: Vec<MemberPreparationFailure>,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(s) | Self::Bounds(s) | Self::Geometry(s) => f.write_str(s),
            Self::Sdf(e) => e.fmt(f),
            Self::Chemistry(reason) => f.write_str(reason),
            Self::AtomLimit => write!(f, "expanded graph exceeds {MAX_DG_ATOMS} atoms"),
            Self::NoConformers {
                attempted,
                rejected,
            } => write!(f, "zero conformers in {attempted} attempts ({rejected:?})"),
            Self::NoPreparedConformers {
                attempted,
                rejected,
                preparation_failures,
            } => write!(
                f,
                "zero prepared conformers in {attempted} attempts ({rejected:?}, {} preparation failures)",
                preparation_failures.len()
            ),
        }
    }
}
impl std::error::Error for Error {}

impl Error {
    fn chemistry(error: crate::native_ligand::NativeLigandError) -> Self {
        Self::Chemistry(error.to_string())
    }
}
