//! Typed adaptation of the standard native receptor graph: the same
//! perception, Gasteiger charges and XS typing as the PDBQT export, handed
//! over as a `PreparedMolecule` without PDBQT/fdmol text or files.

use super::charges::TypedReceptorGraph;
use super::export::TYPING_POLICY;
use super::source::AtomSource;
use super::{
    InferredDisulfide, NativeReceptorError as Error, OmittedResidue, PartialChargeProvenance,
};
use crate::gateway::{Declared, PdbAtomInfo};
use crate::molecule::{
    bonded_exclusions, check_torsion_tree, effective_torsions, ordered, rigid_fragments,
    PreparedAtomCoordinates,
};
use crate::{
    AdAtomType, Bond, BondOrder, BondSource, Element, HydrogenPolicy, MoleculeRole,
    PreparationProvenance, PreparedAtom, PreparedMolecule,
};
use fd_core::Vec3;
use fd_scoring::ScoringProfileId;
use std::collections::BTreeMap;

/// Schema/policy id of the typed lane. Distinct from `fdmol-v1` (PDBQT
/// manifest) and from the single-glycine prototype policy.
pub const TYPED_RECEPTOR_POLICY: &str = "fd-native-receptor-pdb-vina-v1";

/// Origin of one prepared receptor atom. Serials inside this enum are
/// 1-based prepared serials (the `serial_to_index` key space); the original
/// PDB serial is in `info.serial`.
#[derive(Clone, Debug, PartialEq)]
pub enum NativeReceptorAtomOrigin {
    /// Heavy atom taken from a source `ATOM` record.
    Source {
        info: PdbAtomInfo,
        line: usize,
        /// 1-based ATOM/HETATM ordinal in the raw file.
        ordinal: usize,
        /// Columns 79-80 as declared; `Unknown` (blank) is not zero.
        declared_formal_charge: Declared<i8>,
    },
    /// Hydrogen whose source coordinates were reused.
    SourceHydrogen {
        info: PdbAtomInfo,
        line: usize,
        ordinal: usize,
        declared_formal_charge: Declared<i8>,
        parent_serial: u32,
    },
    /// Hydrogen constructed from heavy-atom geometry.
    GeneratedHydrogen { parent_serial: u32 },
}

/// Native atom record. Coordinates and charge are the unrounded FP64 values
/// (the PDBQT export rounds both to three decimals).
#[derive(Clone, Debug, PartialEq)]
pub struct NativeReceptorAtomRecord {
    /// 1-based prepared serial; equals the PDBQT/fdmol serial of the export.
    pub serial: u32,
    pub atom_name: String,
    /// Histidines keep the source residue name (a source `HIS` stays `HIS`
    /// under any protonation template); other polymer residues carry the
    /// template name (a disulfide-bonded source `CYS` becomes `CYX`). The
    /// source record is in `origin` for source-backed atoms.
    pub residue_name: String,
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub position_angstrom: Vec3,
    /// Gasteiger-Marsili charge after any united-atom hydrogen merge.
    pub partial_charge_e: f64,
    pub ad_type: AdAtomType,
    pub origin: NativeReceptorAtomOrigin,
}

impl PreparedAtomCoordinates for NativeReceptorAtomRecord {
    fn position_angstrom(&self) -> Vec3 {
        self.position_angstrom
    }
}

#[derive(Clone, Debug)]
pub struct NativeTypedReceptor {
    pub prepared: PreparedMolecule<NativeReceptorAtomRecord>,
    pub source_sha256: String,
    pub charges: PartialChargeProvenance,
    pub xs_profile: ScoringProfileId,
    pub residue_count: usize,
    pub disulfide_count: usize,
    pub inferred_disulfides: Vec<InferredDisulfide>,
    pub omitted_incomplete_residues: Vec<OmittedResidue>,
    pub peptide_bond_count: usize,
    pub chain_breaks: usize,
    /// `DropSelected` only: every selected-model/chain `HETATM` excluded,
    /// including records skipped as unselected alternate locations (the
    /// export lane's count omits those).
    pub dropped_hetero_count: usize,
    pub n_termini_count: usize,
    pub c_termini_count: usize,
    pub nonpolar_h_merged_count: usize,
    pub nonpolar_h_transferred_charge_e: f64,
    /// Retained hydrogens that reuse a source record / were constructed.
    pub source_hydrogen_count: usize,
    pub generated_hydrogen_count: usize,
}

fn invalid(message: String) -> Error {
    Error::Export(message)
}

pub(super) fn build_typed_receptor(
    typed: TypedReceptorGraph,
    molecule_id: &str,
    preparation_options: &str,
    hydrogen_policy: HydrogenPolicy,
) -> Result<NativeTypedReceptor, Error> {
    if molecule_id.is_empty()
        || molecule_id
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(Error::Policy(
            "molecule_id must be non-empty ASCII without whitespace".to_owned(),
        ));
    }
    let graph = &typed.graph;
    let count = graph.atoms.len();
    let mut adjacency = vec![Vec::new(); count];
    let mut bonds = Vec::with_capacity(graph.bonds.len());
    let mut bond_by_pair = BTreeMap::new();
    for bond in &graph.bonds {
        let (a, b) = ordered(bond.atom_a, bond.atom_b);
        if a == b || b >= count {
            return Err(invalid(format!("invalid bond {a}-{b}")));
        }
        if bond_by_pair.insert((a, b), false).is_some() {
            return Err(invalid(format!("duplicate bond {}-{}", a + 1, b + 1)));
        }
        if (bond.order == BondOrder::Aromatic && !bond.aromatic) || bond.rotatable {
            return Err(invalid(format!("inconsistent bond {}-{}", a + 1, b + 1)));
        }
        adjacency[a].push(b);
        adjacency[b].push(a);
        bonds.push(Bond {
            atom_a: a,
            atom_b: b,
            ..*bond
        });
    }
    let serial = |index: usize| index as u32 + 1;
    check_torsion_tree(
        serial,
        &adjacency,
        &bonds,
        &bond_by_pair,
        &[],
        MoleculeRole::Receptor,
    )
    .map_err(|e| invalid(format!("receptor graph validation failed: {e}")))?;

    let mut parents: Vec<Option<usize>> = vec![None; count];
    for (index, atom) in graph.atoms.iter().enumerate() {
        if atom.ion_source.is_some() {
            return Err(Error::Policy(
                "fixed ions are not admitted on the typed receptor lane".to_owned(),
            ));
        }
        let position = atom.position_angstrom;
        for value in [position.x, position.y, position.z] {
            // Typed lane keeps full FP64; the PDBQT 8.3-column range check
            // belongs to the export only.
            if !value.is_finite() {
                return Err(invalid(format!(
                    "atom {}: non-finite coordinate",
                    index + 1
                )));
            }
        }
        if !atom.partial_charge_e.is_finite() {
            return Err(invalid(format!("atom {}: non-finite charge", index + 1)));
        }
        if atom.element == Element::H {
            let &[(parent, _)] = graph.adj[index].as_slice() else {
                return Err(invalid(format!(
                    "hydrogen serial {} does not have exactly one parent bond",
                    index + 1
                )));
            };
            if graph.atoms[parent].element == Element::H {
                return Err(invalid(format!(
                    "hydrogen serial {} is bonded to hydrogen",
                    index + 1
                )));
            }
            if hydrogen_policy == HydrogenPolicy::UnitedNonpolarPolarRetained
                && graph.atoms[parent].element == Element::C
            {
                return Err(invalid(format!(
                    "hydrogen serial {} violates the united-atom hydrogen policy",
                    index + 1
                )));
            }
            parents[index] = Some(parent);
        }
    }

    let fragments = rigid_fragments(&adjacency, &bond_by_pair);
    let mut source_hydrogen_count = 0;
    let mut generated_hydrogen_count = 0;
    let atoms: Vec<PreparedAtom<NativeReceptorAtomRecord>> = graph
        .atoms
        .iter()
        .enumerate()
        .map(|(index, atom)| {
            let parent_serial = parents[index].map(serial);
            let origin = match (&atom.source, parent_serial) {
                (
                    AtomSource::Record {
                        info,
                        line,
                        ordinal,
                        declared_formal_charge,
                    },
                    None,
                ) => NativeReceptorAtomOrigin::Source {
                    info: info.clone(),
                    line: *line,
                    ordinal: *ordinal,
                    declared_formal_charge: *declared_formal_charge,
                },
                (
                    AtomSource::Record {
                        info,
                        line,
                        ordinal,
                        declared_formal_charge,
                    },
                    Some(parent_serial),
                ) => {
                    source_hydrogen_count += 1;
                    NativeReceptorAtomOrigin::SourceHydrogen {
                        info: info.clone(),
                        line: *line,
                        ordinal: *ordinal,
                        declared_formal_charge: *declared_formal_charge,
                        parent_serial,
                    }
                }
                (AtomSource::Generated, Some(parent_serial)) => {
                    generated_hydrogen_count += 1;
                    NativeReceptorAtomOrigin::GeneratedHydrogen { parent_serial }
                }
                (AtomSource::Generated, None) => {
                    unreachable!("only hydrogens are generated")
                }
            };
            PreparedAtom {
                raw: NativeReceptorAtomRecord {
                    serial: serial(index),
                    atom_name: atom.atom_name.clone(),
                    residue_name: atom.residue_name.clone(),
                    chain: atom.chain,
                    residue_seq: atom.residue_seq,
                    insertion_code: atom.insertion_code,
                    position_angstrom: atom.position_angstrom,
                    partial_charge_e: atom.partial_charge_e,
                    ad_type: typed.ad_types[index],
                    origin,
                },
                element: atom.element,
                formal_charge: Some(atom.formal_charge),
                isotope: None,
                retained_parent_serial: parent_serial,
                xs_type: typed.xs_types[index],
                rigid_fragment: fragments[index],
            }
        })
        .collect();
    let serial_to_index = (0..count).map(|index| (serial(index), index)).collect();
    let bonded_exclusions = bonded_exclusions(&adjacency, None)
        .map_err(|e| invalid(format!("bonded exclusion derivation failed: {e}")))?;
    let vina_effective_torsions = effective_torsions(
        |index| graph.atoms[index].element != Element::H,
        &adjacency,
        &bond_by_pair,
    );
    let prepared = PreparedMolecule {
        provenance: PreparationProvenance {
            schema_version: TYPED_RECEPTOR_POLICY.to_owned(),
            molecule_id: molecule_id.to_owned(),
            role: MoleculeRole::Receptor,
            coordinate_unit: "angstrom".to_owned(),
            charge_unit: "elementary_charge".to_owned(),
            preparation_tool: super::export::PREPARATION_TOOL.to_owned(),
            preparation_version: format!("fd-chem-{}", env!("CARGO_PKG_VERSION")),
            preparation_options: preparation_options.to_owned(),
            typing_policy: TYPING_POLICY.to_owned(),
            hydrogen_policy,
            bond_source: BondSource::AuthoritativeGraph,
            input_sha256: graph.source_sha256.clone(),
        },
        atoms,
        serial_to_index,
        remarks: Vec::new(),
        bonds,
        branches: Vec::new(),
        root_atom_indices: Vec::new(),
        active_torsion_count: 0,
        reported_torsdof: None,
        vina_effective_torsions,
        bonded_exclusions,
    };

    Ok(NativeTypedReceptor {
        prepared,
        source_sha256: typed.graph.source_sha256,
        charges: typed.charges,
        xs_profile: typed.xs_profile,
        residue_count: typed.graph.residue_count,
        disulfide_count: typed.graph.disulfide_count,
        inferred_disulfides: typed.graph.inferred_disulfides,
        omitted_incomplete_residues: typed.graph.omitted_incomplete_residues,
        peptide_bond_count: typed.graph.peptide_bond_count,
        chain_breaks: typed.graph.chain_breaks,
        dropped_hetero_count: typed.graph.dropped_hetero_count,
        n_termini_count: typed.graph.n_termini_count,
        c_termini_count: typed.graph.c_termini_count,
        nonpolar_h_merged_count: typed.nonpolar_h_merged_count,
        nonpolar_h_transferred_charge_e: typed.nonpolar_h_transferred_charge_e,
        source_hydrogen_count,
        generated_hydrogen_count,
    })
}
