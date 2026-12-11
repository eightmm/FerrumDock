//! WS29-D native standard-protein receptor preparation with pure-Rust
//! Gasteiger-Marsili partial charges (zero external AmberTools/Meeko data).

mod charges;
pub mod export;
pub mod geometry;
mod source;
mod templates;

pub use source::ResidueKey;

use crate::gateway::PdbModelSelection;
use crate::native_ligand::NativeProfile;
use crate::{HydrogenPolicy, PreparedMolecule, XsAtomType};
use fd_scoring::ScoringProfileId;
use std::fmt;

pub const MAX_RECEPTOR_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_RECEPTOR_ATOMS: usize = 65_536;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AltlocPolicy {
    #[default]
    RejectAmbiguous,
    Select(char),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeteroPolicy {
    #[default]
    Reject,
    DropSelected,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HistidineState {
    #[default]
    Hie,
    Hid,
    Hip,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisulfidePolicy {
    #[default]
    DeclaredSsbond,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TerminiPolicy {
    #[default]
    Charged,
    NeutralN,
}

#[derive(Clone, Debug)]
pub struct NativeReceptorOptions {
    pub model: PdbModelSelection,
    pub chains: Option<Vec<char>>,
    pub altloc: AltlocPolicy,
    pub hetero: HeteroPolicy,
    pub his_default: HistidineState,
    pub disulfides: DisulfidePolicy,
    pub termini: TerminiPolicy,
    pub profile: NativeProfile,
    pub hydrogen_policy: HydrogenPolicy,
    pub molecule_id: Option<String>,
}

impl Default for NativeReceptorOptions {
    fn default() -> Self {
        Self {
            model: PdbModelSelection::NoModelRecords,
            chains: None,
            altloc: AltlocPolicy::RejectAmbiguous,
            hetero: HeteroPolicy::Reject,
            his_default: HistidineState::Hie,
            disulfides: DisulfidePolicy::DeclaredSsbond,
            termini: TerminiPolicy::Charged,
            profile: NativeProfile::Vina,
            hydrogen_policy: HydrogenPolicy::UnitedNonpolarPolarRetained,
            molecule_id: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PartialChargeProvenance {
    pub model: String,
    pub formal_total_e: i32,
    pub partial_total_e: f64,
    pub iterations: u32,
}

#[derive(Clone, Debug)]
pub struct PreparedReceptor {
    pub prepared: PreparedMolecule,
    pub pdbqt: String,
    pub fdmol: String,
    pub pdbqt_sha256: String,
    pub fdmol_sha256: String,
    pub source_sha256: String,
    pub charges: PartialChargeProvenance,
    pub xs_profile: ScoringProfileId,
    pub xs_types: Vec<Option<XsAtomType>>,
    pub residue_count: usize,
    pub disulfide_count: usize,
    pub peptide_bond_count: usize,
    pub chain_breaks: usize,
    pub dropped_hetero_count: usize,
    pub n_termini_count: usize,
    pub c_termini_count: usize,
    pub nonpolar_h_merged_count: usize,
    pub nonpolar_h_transferred_charge_e: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeReceptorError {
    Parse(String),
    Policy(String),
    Chemistry(String),
    Geometry(String),
    Charge(String),
    Limit(String),
    Export(String),
}

impl fmt::Display for NativeReceptorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(m)
            | Self::Policy(m)
            | Self::Chemistry(m)
            | Self::Geometry(m)
            | Self::Charge(m)
            | Self::Limit(m)
            | Self::Export(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for NativeReceptorError {}

pub fn prepare_pdb_receptor(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<PreparedReceptor, NativeReceptorError> {
    let graph = source::parse_and_build_pdb(bytes, options)?;
    finalize_receptor(graph, "pdb", options)
}

pub fn prepare_mmcif_receptor(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<PreparedReceptor, NativeReceptorError> {
    let graph = source::parse_and_build_mmcif(bytes, options)?;
    finalize_receptor(graph, "mmcif", options)
}

fn finalize_receptor(
    graph: source::ReceptorGraph,
    format_tag: &str,
    options: &NativeReceptorOptions,
) -> Result<PreparedReceptor, NativeReceptorError> {
    let typed = charges::assign_charges_and_types(graph, options.profile, options.hydrogen_policy)?;
    let short = &typed.graph.source_sha256[..12.min(typed.graph.source_sha256.len())];
    let molecule_id = options
        .molecule_id
        .clone()
        .unwrap_or_else(|| format!("native-receptor-{short}"));
    let chains_str = match &options.chains {
        None => "all".to_owned(),
        Some(cs) => cs.iter().collect(),
    };
    let scoring_str = match options.profile {
        NativeProfile::Vina => "vina",
        NativeProfile::Vinardo => "vinardo",
        NativeProfile::Ad4 => "ad4",
        NativeProfile::FerrumS0 => "ferrum-s0",
    };
    let his_str = match options.his_default {
        HistidineState::Hie => "hie",
        HistidineState::Hid => "hid",
        HistidineState::Hip => "hip",
    };
    let term_str = match options.termini {
        TerminiPolicy::Charged => "charged",
        TerminiPolicy::NeutralN => "neutral-n",
    };
    let prep_opts = format!(
        "native {format_tag} gasteiger12-v1 chains={chains_str} his={his_str} termini={term_str} scoring={scoring_str}"
    );
    export::serialize_and_validate(typed, &molecule_id, &prep_opts, options.hydrogen_policy)
}
