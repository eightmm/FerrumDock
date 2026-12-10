//! Fixed-backbone receptor pocket sampling over an authoritative covalent graph.
//! Coordinates are angstroms and dihedrals are radians.

mod input;
mod library;
mod packing;
mod topology;

use crate::gateway::ResidueKey;
use crate::sha256_hex;
use fd_core::{wrap_angle_pi, Vec3};
use std::fmt;

pub use input::{Receptor, ReceptorAtom, ReceptorBond};
pub use library::{BackboneAngles, RotamerBin, RotamerPrior, RotamerTable, StatisticalPenalty};
pub use packing::{
    pack, pack_with_chain_order, Member, PackedEnsemble, PackingConfig, PackingCounts, StericScore,
    STERIC_MODEL,
};
pub use topology::{
    ChiAxis, ExcludedResidue, Exclusion, MobileResidue, Pocket, PocketRegion, PocketSelection,
};

pub const GENERATOR_VERSION: &str = "fd-pocket-rotamers-v1";
pub const MAX_MOBILE_RESIDUES: usize = 16;
const MAX_ATOMS: usize = 100_000;
const MAX_SPAN: f64 = 100_000.0;
const MIN_GEOMETRY: f64 = 1e-8;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RotamerError {
    InvalidInput(&'static str),
    InvalidTable(&'static str),
    InvalidPolicy(&'static str),
    InputLimit(&'static str),
    InvalidGeometry,
    Gateway(crate::gateway::PdbError),
}

impl fmt::Display for RotamerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(reason) => write!(f, "invalid receptor: {reason}"),
            Self::InvalidTable(reason) => write!(f, "invalid rotamer table: {reason}"),
            Self::InvalidPolicy(reason) => write!(f, "invalid pocket packing policy: {reason}"),
            Self::InputLimit(reason) => write!(f, "pocket packing limit exceeded: {reason}"),
            Self::InvalidGeometry => f.write_str("chi transform failed structural validation"),
            Self::Gateway(error) => write!(f, "receptor atom records: {error}"),
        }
    }
}

impl std::error::Error for RotamerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gateway(error) => Some(error),
            _ => None,
        }
    }
}

fn label(text: &str, max: usize) -> bool {
    !text.is_empty() && text.len() <= max && text.bytes().all(|b| b.is_ascii_graphic())
}

fn bounded(point: Vec3) -> bool {
    [point.x, point.y, point.z]
        .into_iter()
        .all(|x| x.abs() <= MAX_SPAN)
}

fn wrap(angle: f64) -> f64 {
    let angle = wrap_angle_pi(angle).expect("internal angle must be finite");
    if angle == 0.0 {
        0.0
    } else {
        angle
    }
}

fn angular_distance_sq(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| wrap(a - b).powi(2))
        .sum()
}

struct Digest(Vec<u8>);

impl Digest {
    fn new(domain: &str) -> Self {
        let mut digest = Self(Vec::new());
        digest.text(domain);
        digest
    }

    fn text(&mut self, value: &str) {
        self.u64(value.len() as u64);
        self.0.extend_from_slice(value.as_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    fn float(&mut self, value: f64) {
        self.u64(value.to_bits());
    }

    fn point(&mut self, point: Vec3) {
        for value in [point.x, point.y, point.z] {
            self.float(value);
        }
    }

    fn residue(&mut self, key: ResidueKey) {
        self.u64(u64::from(key.model.is_some()));
        if let Some(model) = key.model {
            self.u64(model as u64);
        }
        self.u64(u64::from(key.chain));
        self.u64(i64::from(key.residue_seq) as u64);
        self.u64(key.insertion_code.map_or(0, |code| u64::from(code) + 1));
    }

    fn finish(self) -> String {
        sha256_hex(&self.0)
    }
}
