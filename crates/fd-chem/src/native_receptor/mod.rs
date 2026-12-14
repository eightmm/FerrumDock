//! WS29-D native standard-protein receptor preparation with pure-Rust
//! Gasteiger-Marsili partial charges (zero external AmberTools/Meeko data).

mod charges;
pub mod export;
mod source;
mod templates;
mod typed;

pub use source::ResidueKey;
pub use typed::{
    NativeReceptorAtomOrigin, NativeReceptorAtomRecord, NativeTypedReceptor, TYPED_RECEPTOR_POLICY,
};

/// Interaction-shell cutoff (A) from the docking box beyond which an
/// incomplete residue may be omitted by `omit_incomplete_outside_box`.
pub const OMIT_INCOMPLETE_MIN_DISTANCE_ANGSTROM: f64 = 8.0;

use crate::gateway::PdbModelSelection;
use crate::native_ligand::NativeProfile;
use crate::{Element, HydrogenPolicy, PreparedMolecule, XsAtomType};
use fd_scoring::{ScoringProfileId, SearchBox};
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
    Declared,
    /// Declared SSBOND records plus unbonded CYS SG pairs closer than 2.5 A
    /// where each SG has exactly one such contact; an SG with two or more
    /// contacts fails closed, as does a pair closer than 1.6 A.
    Infer,
}

impl DisulfidePolicy {
    /// Pre-`Infer` name of [`DisulfidePolicy::Declared`].
    #[allow(non_upper_case_globals)]
    pub const DeclaredSsbond: Self = Self::Declared;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TerminiPolicy {
    #[default]
    Charged,
    NeutralN,
}

/// Explicit opt-in for fixed, bond-free divalent ions kept from source PDB
/// `HETATM` records (`ZincPdbHetatm`: Zn only; `DivalentPdbHetatm`: Zn, Mg,
/// Ca, Mn). Every other `HETATM` still fails closed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FixedIonPolicy {
    #[default]
    None,
    ZincPdbHetatm,
    DivalentPdbHetatm,
}

impl FixedIonPolicy {
    pub const fn policy_id(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::ZincPdbHetatm => Some("zn-pdb-hetatm-v1"),
            Self::DivalentPdbHetatm => Some("divalent-pdb-hetatm-v1"),
        }
    }

    pub(crate) const fn option_token(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::ZincPdbHetatm => Some(export::FIXED_ION_OPTION_TOKEN),
            Self::DivalentPdbHetatm => Some(export::FIXED_DIVALENT_ION_OPTION_TOKEN),
        }
    }

    pub(crate) const fn description(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::ZincPdbHetatm => Some("fixed PDB zinc"),
            Self::DivalentPdbHetatm => Some("fixed PDB divalent ions"),
        }
    }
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
    /// Opt-in: omit standard residues missing heavy atoms only when every
    /// present atom is farther than 8 A from this box; otherwise fail closed.
    pub omit_incomplete_outside_box: Option<SearchBox>,
    pub fixed_ions: FixedIonPolicy,
}

impl Default for NativeReceptorOptions {
    fn default() -> Self {
        Self {
            model: PdbModelSelection::NoModelRecords,
            chains: None,
            altloc: AltlocPolicy::RejectAmbiguous,
            hetero: HeteroPolicy::Reject,
            his_default: HistidineState::Hie,
            disulfides: DisulfidePolicy::Declared,
            termini: TerminiPolicy::Charged,
            profile: NativeProfile::Vina,
            hydrogen_policy: HydrogenPolicy::UnitedNonpolarPolarRetained,
            molecule_id: None,
            omit_incomplete_outside_box: None,
            fixed_ions: FixedIonPolicy::None,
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

#[derive(Clone, Debug, PartialEq)]
pub struct OmittedResidue {
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub residue_name: String,
    pub missing_atoms: Vec<String>,
    pub min_distance_to_box_angstrom: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InferredDisulfide {
    pub first: ResidueKey,
    pub second: ResidueKey,
    pub sg_distance_angstrom: f64,
}

/// One admitted fixed ion: the source record identity and where it landed in
/// the prepared artifact (`output_serial` is the 1-based PDBQT/fdmol serial).
#[derive(Clone, Debug, PartialEq)]
pub struct FixedIonSite {
    pub source_serial: i64,
    pub source_line: usize,
    pub model: Option<i64>,
    pub chain: char,
    pub residue_name: String,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub atom_name: String,
    pub element: Element,
    pub formal_charge: i8,
    pub position_angstrom: fd_core::Vec3,
    pub output_serial: usize,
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
    pub inferred_disulfides: Vec<InferredDisulfide>,
    pub omitted_incomplete_residues: Vec<OmittedResidue>,
    pub peptide_bond_count: usize,
    pub chain_breaks: usize,
    pub dropped_hetero_count: usize,
    pub n_termini_count: usize,
    pub c_termini_count: usize,
    pub nonpolar_h_merged_count: usize,
    pub nonpolar_h_transferred_charge_e: f64,
    /// Empty unless an explicit [`FixedIonPolicy`] opt-in retained source ions.
    pub fixed_ions: Vec<FixedIonSite>,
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

fn check_fixed_ion_options(options: &NativeReceptorOptions) -> Result<(), NativeReceptorError> {
    let Some(label) = options.fixed_ions.description() else {
        return Ok(());
    };
    if options.hetero != HeteroPolicy::Reject {
        return Err(NativeReceptorError::Policy(format!(
            "{label} is incompatible with --drop-hetero"
        )));
    }
    if !matches!(
        options.profile,
        NativeProfile::Vina | NativeProfile::Vinardo
    ) {
        return Err(NativeReceptorError::Policy(format!(
            "{label} supports only the generic vina and vinardo scoring profiles"
        )));
    }
    Ok(())
}

pub fn prepare_pdb_receptor(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<PreparedReceptor, NativeReceptorError> {
    check_fixed_ion_options(options)?;
    let graph = source::parse_and_build_pdb(bytes, options, source::SourceLane::Export)?;
    finalize_receptor(graph, "pdb", options)
}

pub fn prepare_mmcif_receptor(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<PreparedReceptor, NativeReceptorError> {
    check_fixed_ion_options(options)?;
    if let Some(label) = options.fixed_ions.description() {
        return Err(NativeReceptorError::Policy(format!(
            "{label} requires a PDB source; mmCIF struct_conn is not handled"
        )));
    }
    let graph = source::parse_and_build_mmcif(bytes, options)?;
    finalize_receptor(graph, "mmcif", options)
}

/// Typed-graph receptor for ordinary standard-protein PDB with the generic
/// Vina profile: the same perception, charges and XS typing as
/// [`prepare_pdb_receptor`], returned as a `PreparedMolecule` with native atom
/// records and without PDBQT/fdmol text. mmCIF, fixed ions and every other
/// scoring profile fail closed; use the PDBQT-exporting entry points for
/// those. Unlike the export lane, `HeteroPolicy::Reject` rejects any selected
/// model/chain `HETATM` before alternate-location selection, and
/// `DropSelected` counts unselected-alternate `HETATM` records in
/// `dropped_hetero_count` and records ` hetero=drop-selected` in the
/// preparation options.
pub fn prepare_pdb_receptor_typed(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<NativeTypedReceptor, NativeReceptorError> {
    if options.profile != NativeProfile::Vina {
        return Err(NativeReceptorError::Policy(
            "typed receptor lane supports only the generic vina profile".to_owned(),
        ));
    }
    if options.fixed_ions != FixedIonPolicy::None {
        return Err(NativeReceptorError::Policy(
            "typed receptor lane does not admit fixed ions".to_owned(),
        ));
    }
    let graph = source::parse_and_build_pdb(bytes, options, source::SourceLane::Typed)?;
    let typed = charges::assign_charges_and_types(graph, options.profile, options.hydrogen_policy)?;
    let (molecule_id, mut prep_opts) = identity_and_options(&typed, "pdb", options);
    // Selection identity: the same raw bytes can yield different model/altloc
    // selections. Typed lane only; the legacy export identity is unchanged.
    prep_opts.push_str(&format!(
        " model={} altloc={}",
        match options.model {
            PdbModelSelection::NoModelRecords => "none".to_owned(),
            PdbModelSelection::Model(m) => m.to_string(),
        },
        match options.altloc {
            AltlocPolicy::RejectAmbiguous => "reject-ambiguous".to_owned(),
            AltlocPolicy::Select(c) => format!("select:{c}"),
        }
    ));
    if options.hetero == HeteroPolicy::DropSelected {
        prep_opts.push_str(" hetero=drop-selected");
    }
    typed::build_typed_receptor(typed, &molecule_id, &prep_opts, options.hydrogen_policy)
}

fn finalize_receptor(
    graph: source::ReceptorGraph,
    format_tag: &str,
    options: &NativeReceptorOptions,
) -> Result<PreparedReceptor, NativeReceptorError> {
    let typed = charges::assign_charges_and_types(graph, options.profile, options.hydrogen_policy)?;
    let (molecule_id, prep_opts) = identity_and_options(&typed, format_tag, options);
    export::serialize_and_validate(typed, &molecule_id, &prep_opts, options.hydrogen_policy)
}

fn identity_and_options(
    typed: &charges::TypedReceptorGraph,
    format_tag: &str,
    options: &NativeReceptorOptions,
) -> (String, String) {
    let has_fixed_ions = typed.graph.atoms.iter().any(|a| a.ion_source.is_some());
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
    let mut prep_opts = format!(
        "native {format_tag} gasteiger12-v1 chains={chains_str} his={his_str} termini={term_str} scoring={scoring_str}"
    );
    if options.disulfides == DisulfidePolicy::Infer {
        prep_opts.push_str(" disulfides=infer");
    }
    if let Some(b) = &options.omit_incomplete_outside_box {
        prep_opts.push_str(&format!(
            " omit-incomplete-outside-box=center:{:?},{:?},{:?};size:{:?},{:?},{:?};min-distance:{:?}",
            b.center.x, b.center.y, b.center.z, b.size.x, b.size.y, b.size.z,
            OMIT_INCOMPLETE_MIN_DISTANCE_ANGSTROM
        ));
    }
    if let (Some(token), true) = (options.fixed_ions.option_token(), has_fixed_ions) {
        prep_opts.push(' ');
        prep_opts.push_str(token);
    }
    (molecule_id, prep_opts)
}
