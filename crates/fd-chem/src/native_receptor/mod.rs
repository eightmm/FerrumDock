//! WS29-D native standard-protein receptor preparation with pure-Rust
//! Gasteiger-Marsili partial charges (zero external AmberTools/Meeko data).

mod charges;
pub mod cleanup;
pub mod export;
pub mod geometry;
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

/// Query domain over which an EDO/GOL omission leaves every score unchanged.
/// Outside it (ligand coordinates beyond the box hull, direct evaluation at
/// out-of-box sites, grid nodes beyond `grid_spacing_angstrom`) the receptor
/// is not equivalent to the one with the omitted atoms.
#[derive(Clone, Debug, PartialEq)]
pub struct SolventOmissionScope {
    pub search_box: SearchBox,
    /// `vina` or `vinardo`; the cutoff below belongs to this profile.
    pub profile: &'static str,
    pub cutoff_angstrom: f64,
    /// Largest lattice spacing of any downstream grid. A lattice built as
    /// `ceil(size / spacing) + 1` nodes overshoots the box by less than one
    /// spacing on each axis, so a corner node lies up to `sqrt(3) * spacing`
    /// (the 3-axis diagonal) outside the box and sees atoms within the cutoff.
    pub grid_spacing_angstrom: f64,
    /// `cutoff + sqrt(3) * grid spacing`: every omitted atom lies strictly
    /// farther than this (Euclidean) from the box hull.
    pub required_clearance_angstrom: f64,
    /// Score queries (ligand sites) must lie inside the search box hull.
    pub query_domain: &'static str,
}

/// One complete neutral EDO/GOL source group omitted from a receptor because
/// every atom lies strictly farther than the scope's
/// `required_clearance_angstrom` from the search box hull (source identity and
/// records).
#[derive(Clone, Debug, PartialEq)]
pub struct OmittedSolventGroup {
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub residue_name: String,
    pub model: Option<i64>,
    /// Source atom names, serials and 1-based line numbers, in file order.
    pub atom_names: Vec<String>,
    pub source_serials: Vec<i64>,
    pub source_lines: Vec<usize>,
    pub min_distance_to_box_angstrom: f64,
}

/// One complete neutral EDO/GOL source group retained as a fixed receptor
/// component. Output serials are 1-based PDBQT/fdmol serials after hydrogen
/// merging; heavy atoms keep their source record identity.
#[derive(Clone, Debug, PartialEq)]
pub struct RetainedSolventGroup {
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub residue_name: String,
    pub model: Option<i64>,
    /// Heavy-atom names, source serials and 1-based line numbers follow the
    /// canonical CCD/output atom order, not source-file order; generated
    /// hydrogens have no source record and appear only in `output_serials`.
    pub atom_names: Vec<String>,
    pub source_serials: Vec<i64>,
    pub source_lines: Vec<usize>,
    /// Output serials of every retained atom of the group (heavy and H).
    pub output_serials: Vec<usize>,
    /// Empty when hydrogens were generated; otherwise one receipt per observed
    /// source hydrogen of the complete CCD set, in CCD order. Such hydrogens
    /// are never regenerated and never reported as generated.
    pub source_hydrogens: Vec<RetainedSolventSourceHydrogen>,
}

/// Fate of one observed EDO/GOL source hydrogen in the prepared artifact.
#[derive(Clone, Debug, PartialEq)]
pub enum SolventSourceHydrogenDisposition {
    /// Kept as an explicit atom (polar H, or any H under `ExplicitAll`) at its
    /// source coordinates; `output_serial` is the 1-based PDBQT/fdmol serial.
    Retained { output_serial: usize },
    /// Merged into its parent carbon by the united-atom policy: no output
    /// atom, its Gasteiger charge was added to `parent_output_serial`.
    MergedIntoParent {
        parent_output_serial: usize,
        /// Gasteiger charge this hydrogen carried into its parent carbon.
        transferred_charge_e: f64,
    },
}

/// Source identity and output disposition of one observed EDO/GOL hydrogen.
#[derive(Clone, Debug, PartialEq)]
pub struct RetainedSolventSourceHydrogen {
    /// CCD name, equal to the literal source atom name.
    pub atom_name: String,
    /// CCD parent heavy-atom name.
    pub parent_atom_name: String,
    pub source_serial: i64,
    /// 1-based source line.
    pub source_line: usize,
    /// 1-based atom-record ordinal in the source file.
    pub source_ordinal: usize,
    /// Declared source formal charge (columns 79-80); `None` when blank.
    pub source_formal_charge: Option<i8>,
    pub disposition: SolventSourceHydrogenDisposition,
}

/// Versioned policy id of the modelled GOL hydroxyl hydrogen.
pub const MODELED_GOL_OH_POLICY: &str = "gol-missing-oh-modeled-v1";

/// One GOL hydroxyl hydrogen that has no source record: the group's other
/// seven CCD hydrogens are observed (receipted in
/// [`RetainedSolventGroup::source_hydrogens`]) and this one was placed by the
/// deterministic normal-hydrogen geometry. Its direction is modelled, not a
/// crystal hydrogen and not affinity evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct ModeledSolventHydrogen {
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub residue_name: String,
    /// CCD name of the modelled atom (`HO1`, `HO2` or `HO3`).
    pub atom_name: String,
    /// CCD parent oxygen name.
    pub parent_atom_name: String,
    /// 1-based PDBQT/fdmol serials of the modelled H and its parent O.
    pub output_serial: usize,
    pub parent_output_serial: usize,
    pub position_angstrom: fd_core::Vec3,
    /// [`MODELED_GOL_OH_POLICY`].
    pub policy: &'static str,
}

/// Result of [`prepare_pdb_receptor_retaining_solvent_modeling_gol_oh`]: the
/// ordinary [`PreparedReceptor`] (unchanged shape; its `retained_solvent_groups`
/// keep the true observed/merged hydrogen receipts) plus the modelled hydrogens.
#[derive(Clone, Debug)]
pub struct ModeledGolOhReceptor {
    pub receptor: PreparedReceptor,
    /// One entry per modelled hydroxyl hydrogen; empty when no GOL needed one.
    pub modeled_hydrogens: Vec<ModeledSolventHydrogen>,
}

/// Result of [`prepare_pdb_receptor_retaining_peg`]: the ordinary
/// [`PreparedReceptor`] (unchanged shape) plus the receipts of the retained PEG
/// groups (same type and semantics as `retained_dms_groups`: heavy atoms keep
/// source identity; `source_hydrogens` is empty when the ten CCD hydrogens were
/// modelled and lists every observed hydrogen with its retain/merge disposition
/// otherwise).
#[derive(Clone, Debug)]
pub struct PegReceptor {
    pub receptor: PreparedReceptor,
    pub retained_peg_groups: Vec<RetainedSolventGroup>,
}

/// Versioned policy id of the fixed-sulfate retention (CCD `SO4`).
pub const RETAINED_SULFATE_POLICY: &str = "so4-ccd-v1";

/// One standalone sulfate dianion retained as a fixed receptor component.
/// Atom vectors follow the canonical CCD order `S, O1, O2, O3, O4`. Charges are
/// an approximate native domain: formal charges follow the CCD (O3/O4 -1, total
/// -2) and partial charges come from the 12-iteration Gasteiger-Marsili loop
/// seeded with the -2 spread evenly over the four oxygens (so the oxygens are
/// symmetric), using the carboxylate oxygen and sp3 sulfur parameter rows.
/// They are not reference sulfate charges and no AD4 or electrostatic claim is
/// made; the scorers that consume the artifact (Vina, Vinardo) ignore them.
#[derive(Clone, Debug, PartialEq)]
pub struct RetainedSulfateGroup {
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub residue_name: String,
    pub model: Option<i64>,
    /// [`RETAINED_SULFATE_POLICY`].
    pub policy: &'static str,
    /// [`export::SULFATE_CHARGE_DOMAIN`].
    pub charge_domain: &'static str,
    pub atom_names: Vec<String>,
    pub source_serials: Vec<i64>,
    pub source_lines: Vec<usize>,
    /// 1-based atom-record ordinals in the source file.
    pub source_ordinals: Vec<usize>,
    /// Source columns 79-80 as declared (`None` when blank); every `Some` equals
    /// the CCD charge or the group is rejected.
    pub source_formal_charges: Vec<Option<i8>>,
    /// Formal charges written to the artifact (CCD).
    pub formal_charges: Vec<i8>,
    /// Native FP64 Gasteiger partial charges before PDBQT rounding.
    pub partial_charges_e: Vec<f64>,
    pub formal_total_e: i32,
    pub partial_total_e: f64,
    /// 1-based PDBQT/fdmol serials.
    pub output_serials: Vec<usize>,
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
    /// Empty unless [`prepare_pdb_receptor_omitting_solvent`] omitted groups.
    pub omitted_solvent_groups: Vec<OmittedSolventGroup>,
    /// Set whenever the omission API ran (even with no group omitted); the
    /// receptor is valid only inside this scope.
    pub solvent_omission_scope: Option<SolventOmissionScope>,
    /// Empty unless [`prepare_pdb_receptor_retaining_solvent`] ran.
    pub retained_solvent_groups: Vec<RetainedSolventGroup>,
    /// Empty unless a sulfate-retaining API ran and admitted SO4 groups.
    pub retained_sulfate_groups: Vec<RetainedSulfateGroup>,
    /// Empty unless [`prepare_pdb_receptor_retaining_dms`] admitted DMS groups
    /// (same receipt type as EDO/GOL: heavy atoms keep source identity;
    /// `source_hydrogens` is empty when the six methyl H were modeled and lists
    /// every observed H with its retain/merge disposition otherwise).
    pub retained_dms_groups: Vec<RetainedSolventGroup>,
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
    let graph = source::parse_and_build_pdb(
        bytes,
        options,
        source::SolventMode::Off,
        false,
        false,
        false,
        source::SourceLane::Export,
    )?;
    finalize_receptor(graph, "pdb", options, None)
}

/// Ordinary PDB receptor (Vina/Vinardo only) that additionally omits complete
/// neutral, unlinked EDO and GOL `HETATM` groups lying wholly farther than
/// `cutoff + sqrt(3) * grid_spacing_angstrom` from `solvent_box`, reported in
/// `omitted_solvent_groups`, with the guarantee recorded in
/// `solvent_omission_scope`. The result is valid only for ligand score queries
/// inside the box hull and lattices of at most that spacing; it is not a
/// generic receptor. Anything else about those groups (partial, altloc,
/// charged, external or one-way CONECT, LINK/SLTBRG, inside the clearance) and
/// every other `HETATM` fails closed; fixed ions compose independently.
/// Incompatible with `--drop-hetero`, with a different
/// `omit_incomplete_outside_box`, mmCIF and the typed lane.
pub fn prepare_pdb_receptor_omitting_solvent(
    bytes: &[u8],
    options: &NativeReceptorOptions,
    solvent_box: &SearchBox,
    grid_spacing_angstrom: f64,
) -> Result<PreparedReceptor, NativeReceptorError> {
    check_fixed_ion_options(options)?;
    if options.hetero != HeteroPolicy::Reject {
        return Err(NativeReceptorError::Policy(
            "EDO/GOL omission is incompatible with --drop-hetero".to_owned(),
        ));
    }
    let profile = match options.profile {
        NativeProfile::Vina => "vina",
        NativeProfile::Vinardo => "vinardo",
        _ => {
            return Err(NativeReceptorError::Policy(
                "EDO/GOL omission supports only the generic vina and vinardo scoring profiles"
                    .to_owned(),
            ))
        }
    };
    if !grid_spacing_angstrom.is_finite() || grid_spacing_angstrom <= 0.0 {
        return Err(NativeReceptorError::Policy(
            "EDO/GOL omission needs a finite positive grid spacing".to_owned(),
        ));
    }
    solvent_box.validate().map_err(|e| {
        NativeReceptorError::Policy(format!("invalid omit-solvent search box: {e}"))
    })?;
    if let Some(other) = &options.omit_incomplete_outside_box {
        if other.center != solvent_box.center || other.size != solvent_box.size {
            return Err(NativeReceptorError::Policy(
                "omit-incomplete and omit-solvent search boxes must be identical".to_owned(),
            ));
        }
    }
    let required_clearance_angstrom =
        OMIT_INCOMPLETE_MIN_DISTANCE_ANGSTROM + 3.0_f64.sqrt() * grid_spacing_angstrom;
    if !required_clearance_angstrom.is_finite() {
        return Err(NativeReceptorError::Policy(
            "EDO/GOL omission grid spacing is out of range".to_owned(),
        ));
    }
    let scope = SolventOmissionScope {
        search_box: *solvent_box,
        profile,
        cutoff_angstrom: OMIT_INCOMPLETE_MIN_DISTANCE_ANGSTROM,
        grid_spacing_angstrom,
        required_clearance_angstrom,
        query_domain: "ligand-sites-inside-search-box",
    };
    let graph = source::parse_and_build_pdb(
        bytes,
        options,
        source::SolventMode::Omit(&scope),
        false,
        false,
        false,
        source::SourceLane::Export,
    )?;
    let mut receptor = finalize_receptor(graph, "pdb", options, Some(&scope))?;
    receptor.solvent_omission_scope = Some(scope);
    Ok(receptor)
}

/// Ordinary PDB receptor (Vina/Vinardo only) that additionally retains every
/// complete, neutral, unlinked standard `EDO`/`GOL` `HETATM` group, at any
/// position including inside the pocket, as a fixed component: actual source
/// heavy-atom coordinates, the exact PDB-CCD C/O single-bond graph, and
/// hydrogens/charges/types from the shared receptor processing. Source and
/// output identity are listed in `retained_solvent_groups`. A group may also
/// carry its complete observed CCD hydrogen set (EDO 6, GOL 8, literal names,
/// declared element H, plausible geometry at the named parents); those source
/// coordinates are used as is, never regenerated, and merged C-H are recorded
/// in `source_hydrogens`. Anything partial (including a partial hydrogen set),
/// altloc, charged, shared with another residue, bonded by CONECT/LINK/SLTBRG
/// beyond the CCD heavy (or heavy plus parent-H) bond set, or any other
/// `HETATM` (HEM, ions as substituents, ...) fails closed; fixed ions compose
/// independently. Incompatible with `--drop-hetero`, mmCIF and the typed lane.
pub fn prepare_pdb_receptor_retaining_solvent(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<PreparedReceptor, NativeReceptorError> {
    check_fixed_ion_options(options)?;
    if options.hetero != HeteroPolicy::Reject {
        return Err(NativeReceptorError::Policy(
            "EDO/GOL retention is incompatible with --drop-hetero".to_owned(),
        ));
    }
    if !matches!(
        options.profile,
        NativeProfile::Vina | NativeProfile::Vinardo
    ) {
        return Err(NativeReceptorError::Policy(
            "EDO/GOL retention supports only the generic vina and vinardo scoring profiles"
                .to_owned(),
        ));
    }
    let graph = source::parse_and_build_pdb(
        bytes,
        options,
        source::SolventMode::Retain,
        false,
        false,
        false,
        source::SourceLane::Export,
    )?;
    finalize_receptor(graph, "pdb", options, None)
}

/// [`prepare_pdb_receptor_retaining_solvent`] that additionally admits a
/// standalone, standard `GOL` group carrying every CCD heavy atom and exactly
/// seven of its eight CCD hydrogens, the absent one being a hydroxyl hydrogen
/// (`HO1`/`HO2`/`HO3`). Every observed atom keeps its source coordinates; the
/// missing hydroxyl H is placed by the deterministic normal-hydrogen geometry
/// (the same position the heavy-only lane generates), carries no source record
/// and is listed in [`ModeledGolOhReceptor::modeled_hydrogens`] while the seven observed
/// hydrogens keep their receipts. The group is refused with a missing C-bound
/// or more than one missing H, heavy/occupancy/altloc/charge/geometry faults,
/// LINK/SLTBRG, any CONECT other than (1) absent, (2) exactly the five CCD
/// heavy bonds each listed from both atoms, or (3) those plus exactly the seven
/// observed parent-H bonds each listed from both atoms (one-way, partial,
/// H-only, dangling or external edges are refused), a covalent-range neighbour, a metal or
/// undeclared-element `HETATM` near the modelled hydroxyl O, or a generated H
/// clashing with any receptor atom. Every other group (EDO, complete GOL,
/// heavy-only) behaves exactly as in the base API, so a receptor without such
/// a GOL is byte-identical to it. The artifact carries
/// `solvent-hydrogens=observed-with-modeled-gol-oh-v1` only when a hydrogen
/// was modelled; AD4 and FerrumScore refuse it. Vina/Vinardo PDB only; fixed
/// ions compose through `options`; no sulfate/DMS/omission composition.
pub fn prepare_pdb_receptor_retaining_solvent_modeling_gol_oh(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<ModeledGolOhReceptor, NativeReceptorError> {
    check_fixed_ion_options(options)?;
    if options.hetero != HeteroPolicy::Reject {
        return Err(NativeReceptorError::Policy(
            "EDO/GOL retention is incompatible with --drop-hetero".to_owned(),
        ));
    }
    if !matches!(
        options.profile,
        NativeProfile::Vina | NativeProfile::Vinardo
    ) {
        return Err(NativeReceptorError::Policy(
            "modelled GOL hydroxyl hydrogen supports only the generic vina and vinardo scoring profiles"
                .to_owned(),
        ));
    }
    let graph = source::parse_and_build_pdb(
        bytes,
        options,
        source::SolventMode::RetainModelGolOh,
        false,
        false,
        false,
        source::SourceLane::Export,
    )?;
    finalize_receptor_with_modeled(graph, options)
}

fn check_sulfate_options(options: &NativeReceptorOptions) -> Result<(), NativeReceptorError> {
    check_fixed_ion_options(options)?;
    if options.hetero != HeteroPolicy::Reject {
        return Err(NativeReceptorError::Policy(
            "sulfate retention is incompatible with --drop-hetero".to_owned(),
        ));
    }
    if !matches!(
        options.profile,
        NativeProfile::Vina | NativeProfile::Vinardo
    ) {
        return Err(NativeReceptorError::Policy(
            "sulfate retention supports only the generic vina and vinardo scoring profiles"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Ordinary PDB receptor (Vina/Vinardo only) that additionally retains every
/// standalone sulfate dianion (`SO4` `HETATM` group) as a fixed component:
/// source heavy-atom coordinates, the RCSB CCD `SO4` graph (S=O1, S=O2, S-O3,
/// S-O4; formal charges O3/O4 -1, total -2), the existing `S`/`OA` AD labels
/// (generic XS `S_P` + 4 `O_A`, no new parameters), and the approximate
/// Gasteiger-seeded charges described on [`RetainedSulfateGroup`]. Each group
/// must be exactly the five CCD atoms with declared S/O elements, no source
/// hydrogen, altloc or partial occupancy, charges blank or CCD-equal, sulfate
/// geometry, no LINK/SLTBRG, CONECT absent or exactly the four S-O bonds from
/// both ends, no covalent-range neighbour and no metal or undeclared-element
/// `HETATM` within coordination distance; anything else fails closed, as does
/// every other `HETATM` (EDO/GOL included; see
/// [`prepare_pdb_receptor_retaining_solvent_and_sulfate`]). Fixed ions compose
/// independently. The artifact carries `retain-sulfate=so4-ccd-v1` and the
/// `native-gasteiger12-sulfate-approx-v1` charge domain, which AD4 and
/// FerrumScore refuse. Without SO4 the output is byte-identical to
/// [`prepare_pdb_receptor`]. Incompatible with `--drop-hetero`, mmCIF and the
/// typed lane; no CLI surface. The EDO/GOL omission API does not compose.
pub fn prepare_pdb_receptor_retaining_sulfate(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<PreparedReceptor, NativeReceptorError> {
    check_sulfate_options(options)?;
    let graph = source::parse_and_build_pdb(
        bytes,
        options,
        source::SolventMode::Off,
        true,
        false,
        false,
        source::SourceLane::Export,
    )?;
    finalize_receptor(graph, "pdb", options, None)
}

/// [`prepare_pdb_receptor_retaining_sulfate`] together with the EDO/GOL
/// retention of [`prepare_pdb_receptor_retaining_solvent`]; each group family
/// keeps its own admission, receipts and provenance token.
pub fn prepare_pdb_receptor_retaining_solvent_and_sulfate(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<PreparedReceptor, NativeReceptorError> {
    check_sulfate_options(options)?;
    let graph = source::parse_and_build_pdb(
        bytes,
        options,
        source::SolventMode::Retain,
        true,
        false,
        false,
        source::SourceLane::Export,
    )?;
    finalize_receptor(graph, "pdb", options, None)
}

/// Versioned policy id of the fixed-DMS retention (CCD `DMS`).
pub const RETAINED_DMS_POLICY: &str = "dms-ccd-v1";

/// Other native retention families composed with DMS retention; each keeps
/// its own admission, receipts and provenance token.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmsComposition {
    /// Also retain complete EDO/GOL groups.
    pub solvent: bool,
    /// Also retain standalone SO4 groups.
    pub sulfate: bool,
}

/// Ordinary PDB receptor (Vina/Vinardo only) that additionally retains every
/// standalone neutral dimethyl sulfoxide (`DMS` `HETATM` group) as a fixed
/// component: actual source heavy-atom coordinates, the RCSB CCD `DMS` graph
/// (S=O, S-C1, S-C2), and the existing `OA`/`S`/`C` AD labels (generic XS
/// types, no new parameters). A group is exactly the four CCD heavy atoms,
/// either alone (the six methyl H are modeled from heavy-atom geometry, never
/// reported as source) or with the complete six observed CCD hydrogens
/// (`H11-H13`, `H21-H23`, used as given and receipted with their actual
/// retain/merge disposition and transferred Gasteiger charge in
/// `retained_dms_groups`). Declared element, neutral-or-blank charge,
/// occupancy 1.00, no altloc, no LINK/SLTBRG, CONECT absent or exactly the CCD
/// bonds from both atoms, sulfoxide bond and angle windows, no covalent-range
/// overlap and no metal or undeclared-element `HETATM` within coordination
/// distance of either O or S; anything else, and every other `HETATM`, fails
/// closed. Charges are the approximate generic Gasteiger set (double-bonded O
/// and sp3 S rows) and make no electrostatic or calibrated-DMS claim: the
/// artifact carries `retain-dms=dms-ccd-v1` and the
/// `native-gasteiger12-dms-approx-v1` charge domain, which AD4 and
/// FerrumScore refuse. Without DMS the output is byte-identical to the
/// corresponding existing entry point. Fixed ions compose independently;
/// `composition` adds EDO/GOL and/or SO4 retention. Incompatible with
/// `--drop-hetero`, mmCIF and the typed lane; no CLI surface.
pub fn prepare_pdb_receptor_retaining_dms(
    bytes: &[u8],
    options: &NativeReceptorOptions,
    composition: DmsComposition,
) -> Result<PreparedReceptor, NativeReceptorError> {
    check_fixed_ion_options(options)?;
    if options.hetero != HeteroPolicy::Reject {
        return Err(NativeReceptorError::Policy(
            "DMS retention is incompatible with --drop-hetero".to_owned(),
        ));
    }
    if !matches!(
        options.profile,
        NativeProfile::Vina | NativeProfile::Vinardo
    ) {
        return Err(NativeReceptorError::Policy(
            "DMS retention supports only the generic vina and vinardo scoring profiles".to_owned(),
        ));
    }
    let solvent = if composition.solvent {
        source::SolventMode::Retain
    } else {
        source::SolventMode::Off
    };
    let graph = source::parse_and_build_pdb(
        bytes,
        options,
        solvent,
        composition.sulfate,
        true,
        false,
        source::SourceLane::Export,
    )?;
    finalize_receptor(graph, "pdb", options, None)
}

/// Versioned policy id of the fixed-PEG retention (CCD `PEG`).
pub const RETAINED_PEG_POLICY: &str = "peg-ccd-v1";

/// Ordinary PDB receptor (Vina/Vinardo only) that retains every complete
/// standalone neutral `PEG` (di(hydroxyethyl)ether, C4H10O3) `HETATM` group as
/// a fixed component, together with the ordinary EDO/GOL retention of
/// [`prepare_pdb_receptor_retaining_solvent`]. A group is exactly the seven CCD
/// heavy atoms (`O1 C1 C2 O2 C3 C4 O4`, single-bond chain), either alone (the
/// ten CCD hydrogens are modelled from heavy-atom geometry and never reported
/// as source) or with the complete ten observed CCD hydrogens (used as given and
/// receipted in [`PegReceptor::retained_peg_groups`]; the modelled ones claim no experimental
/// position). Declared element, neutral-or-blank charge, occupancy 1.00, no
/// altloc, no LINK/SLTBRG, CONECT absent or exactly the CCD bonds (heavy-only,
/// or heavy plus every parent-H bond) listed from both atoms, no
/// covalent-range other-residue atom and no metal or undeclared-element
/// `HETATM` within coordination distance of an oxygen; anything else, and every
/// other `HETATM`, fails closed. Charges are the generic Gasteiger set. The
/// artifact carries `retain-peg=peg-ccd-v1` only when a PEG group is present,
/// which AD4 and FerrumScore refuse. Without PEG the output is byte-identical
/// to [`prepare_pdb_receptor_retaining_solvent`]. Fixed ions compose through
/// `options`; no sulfate/DMS/omission composition. Incompatible with
/// `--drop-hetero`, mmCIF and the typed lane; no CLI surface.
pub fn prepare_pdb_receptor_retaining_peg(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<PegReceptor, NativeReceptorError> {
    check_fixed_ion_options(options)?;
    if options.hetero != HeteroPolicy::Reject {
        return Err(NativeReceptorError::Policy(
            "PEG retention is incompatible with --drop-hetero".to_owned(),
        ));
    }
    if !matches!(
        options.profile,
        NativeProfile::Vina | NativeProfile::Vinardo
    ) {
        return Err(NativeReceptorError::Policy(
            "PEG retention supports only the generic vina and vinardo scoring profiles".to_owned(),
        ));
    }
    let graph = source::parse_and_build_pdb(
        bytes,
        options,
        source::SolventMode::Retain,
        false,
        false,
        true,
        source::SourceLane::Export,
    )?;
    let typed = charges::assign_charges_and_types(graph, options.profile, options.hydrogen_policy)?;
    let (molecule_id, prep_opts) = identity_and_options(&typed, "pdb", options, None);
    let (receptor, _, retained_peg_groups) = export::serialize_and_validate_all(
        typed,
        &molecule_id,
        &prep_opts,
        options.hydrogen_policy,
    )?;
    Ok(PegReceptor {
        receptor,
        retained_peg_groups,
    })
}

/// Opt-in receptor components retained by [`prepare_pdb_receptor_composed`].
/// All `false` (the default) is exactly [`prepare_pdb_receptor`]. Each family
/// keeps its own admission, receipts and provenance token; fixed ions and
/// `omit_incomplete_outside_box` compose through [`NativeReceptorOptions`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReceptorComposition {
    /// Retain complete EDO/GOL groups
    /// ([`prepare_pdb_receptor_retaining_solvent`] semantics).
    pub solvent: bool,
    /// Also admit a standard GOL missing exactly one hydroxyl hydrogen and
    /// model it ([`prepare_pdb_receptor_retaining_solvent_modeling_gol_oh`]).
    /// Implies `solvent`: EDO/GOL retention is on whether or not `solvent` is set.
    pub model_gol_oh: bool,
    /// Retain qualified PEG groups ([`prepare_pdb_receptor_retaining_peg`]).
    /// Independent of `solvent`: EDO/GOL stay rejected unless requested.
    pub peg: bool,
    /// Retain standalone SO4 groups.
    pub sulfate: bool,
    /// Retain standalone DMS groups.
    pub dms: bool,
}

impl ReceptorComposition {
    fn label(self) -> Option<String> {
        let mut parts = Vec::new();
        if self.solvent || self.model_gol_oh {
            parts.push("EDO/GOL");
        }
        if self.peg {
            parts.push("PEG");
        }
        if self.sulfate {
            parts.push("sulfate");
        }
        if self.dms {
            parts.push("DMS");
        }
        (!parts.is_empty()).then(|| format!("{} retention", parts.join("+")))
    }
}

/// Result of [`prepare_pdb_receptor_composed`]: the ordinary
/// [`PreparedReceptor`] (unchanged shape) plus the typed receipts of the
/// modelled GOL hydroxyl hydrogens and the retained PEG groups. Both are empty
/// when the corresponding component is disabled or absent from the source.
#[derive(Clone, Debug)]
pub struct ComposedReceptor {
    pub receptor: PreparedReceptor,
    /// One entry per modelled hydroxyl hydrogen ([`ModeledGolOhReceptor`]).
    pub modeled_gol_oh_hydrogens: Vec<ModeledSolventHydrogen>,
    /// Retained PEG receipts ([`PegReceptor::retained_peg_groups`]).
    pub retained_peg_groups: Vec<RetainedSolventGroup>,
}

/// One source parse and build for the PDB retention families selected by
/// `composition`, with the Vina/Vinardo-only, no `--drop-hetero`, PDB-only
/// constraints of those families whenever any component is enabled. Without
/// the components a source does not contain, and with the corresponding flags
/// off, the artifacts equal those of the dedicated entry points
/// ([`prepare_pdb_receptor`], `..._retaining_solvent`, `..._modeling_gol_oh`,
/// `..._retaining_sulfate`, `..._solvent_and_sulfate`, `..._retaining_dms`,
/// `..._retaining_peg` with `solvent` set). The omission API does not compose.
pub fn prepare_pdb_receptor_composed(
    bytes: &[u8],
    options: &NativeReceptorOptions,
    composition: ReceptorComposition,
) -> Result<ComposedReceptor, NativeReceptorError> {
    check_fixed_ion_options(options)?;
    if let Some(label) = composition.label() {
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
    }
    let solvent = if composition.model_gol_oh {
        source::SolventMode::RetainModelGolOh
    } else if composition.solvent {
        source::SolventMode::Retain
    } else {
        source::SolventMode::Off
    };
    let graph = source::parse_and_build_pdb(
        bytes,
        options,
        solvent,
        composition.sulfate,
        composition.dms,
        composition.peg,
        source::SourceLane::Export,
    )?;
    let typed = charges::assign_charges_and_types(graph, options.profile, options.hydrogen_policy)?;
    let (molecule_id, prep_opts) = identity_and_options(&typed, "pdb", options, None);
    let (receptor, modeled_gol_oh_hydrogens, retained_peg_groups) =
        export::serialize_and_validate_all(
            typed,
            &molecule_id,
            &prep_opts,
            options.hydrogen_policy,
        )?;
    Ok(ComposedReceptor {
        receptor,
        modeled_gol_oh_hydrogens,
        retained_peg_groups,
    })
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
    finalize_receptor(graph, "mmcif", options, None)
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
    let graph = source::parse_and_build_pdb(
        bytes,
        options,
        source::SolventMode::Off,
        false,
        false,
        false,
        source::SourceLane::Typed,
    )?;
    let typed = charges::assign_charges_and_types(graph, options.profile, options.hydrogen_policy)?;
    let (molecule_id, mut prep_opts) = identity_and_options(&typed, "pdb", options, None);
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
    solvent: Option<&SolventOmissionScope>,
) -> Result<PreparedReceptor, NativeReceptorError> {
    let typed = charges::assign_charges_and_types(graph, options.profile, options.hydrogen_policy)?;
    let (molecule_id, prep_opts) = identity_and_options(&typed, format_tag, options, solvent);
    export::serialize_and_validate(typed, &molecule_id, &prep_opts, options.hydrogen_policy)
}

fn finalize_receptor_with_modeled(
    graph: source::ReceptorGraph,
    options: &NativeReceptorOptions,
) -> Result<ModeledGolOhReceptor, NativeReceptorError> {
    let typed = charges::assign_charges_and_types(graph, options.profile, options.hydrogen_policy)?;
    let (molecule_id, prep_opts) = identity_and_options(&typed, "pdb", options, None);
    let (receptor, modeled_hydrogens) = export::serialize_and_validate_with_modeled(
        typed,
        &molecule_id,
        &prep_opts,
        options.hydrogen_policy,
    )?;
    Ok(ModeledGolOhReceptor {
        receptor,
        modeled_hydrogens,
    })
}

fn identity_and_options(
    typed: &charges::TypedReceptorGraph,
    format_tag: &str,
    options: &NativeReceptorOptions,
    solvent: Option<&SolventOmissionScope>,
) -> (String, String) {
    let has_fixed_ions = typed.graph.atoms.iter().any(|a| a.ion_source.is_some());
    let has_retained_solvent = typed.graph.atoms.iter().any(|a| a.retained_solvent);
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
    if let Some(scope) = solvent {
        let b = &scope.search_box;
        prep_opts.push_str(&format!(
            " omit-solvent-outside-box=EDO,GOL;center:{:?},{:?},{:?};size:{:?},{:?},{:?};profile:{};cutoff:{:?};grid-spacing:{:?};min-distance:{:?};query:{}",
            b.center.x, b.center.y, b.center.z, b.size.x, b.size.y, b.size.z,
            scope.profile, scope.cutoff_angstrom, scope.grid_spacing_angstrom,
            scope.required_clearance_angstrom, scope.query_domain
        ));
    }
    if has_retained_solvent {
        prep_opts.push_str(" retain-solvent=edo-gol-ccd-v1");
        if !typed.graph.modeled_solvent_hydrogens.is_empty() {
            prep_opts.push(' ');
            prep_opts.push_str(export::MODELED_GOL_OH_OPTION_TOKEN);
        } else if !typed.graph.solvent_source_hydrogens.is_empty() {
            prep_opts.push_str(" solvent-hydrogens=observed-complete-v1");
        }
    }
    if typed.graph.atoms.iter().any(|a| a.retained_sulfate) {
        prep_opts.push(' ');
        prep_opts.push_str(export::SULFATE_OPTION_TOKEN);
    }
    if typed.graph.atoms.iter().any(|a| a.retained_dms) {
        prep_opts.push(' ');
        prep_opts.push_str(export::DMS_OPTION_TOKEN);
        if !typed.graph.dms_source_hydrogens.is_empty() {
            prep_opts.push_str(" dms-hydrogens=observed-complete-v1");
        }
    }
    if typed.graph.atoms.iter().any(|a| a.retained_peg) {
        prep_opts.push(' ');
        prep_opts.push_str(export::PEG_OPTION_TOKEN);
        if !typed.graph.peg_source_hydrogens.is_empty() {
            prep_opts.push_str(" peg-hydrogens=observed-complete-v1");
        }
    }
    if let (Some(token), true) = (options.fixed_ions.option_token(), has_fixed_ions) {
        prep_opts.push(' ');
        prep_opts.push_str(token);
    }
    (molecule_id, prep_opts)
}
