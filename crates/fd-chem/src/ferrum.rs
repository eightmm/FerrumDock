//! Bridge validated prepared chemistry to the independent FerrumScore reference.
use crate::{BondSource, Element, MoleculeRole, PreparedMolecule};
use fd_core::EvalError;
use fd_scoring::ferrum::{FerrumAtom, IntraPair, IntraScale, PhysicalEvaluation, S1Evaluation};
use fd_scoring::ferrum_interactions::InteractionFeatures;

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedFerrum {
    pub receptor: Vec<FerrumAtom>,
    pub ligand: Vec<FerrumAtom>,
    /// Map from the receptor heavy-atom array back to prepared atom indices.
    pub receptor_atom_indices: Vec<usize>,
    /// Map from heavy-atom arrays back to prepared atom indices.
    pub ligand_atom_indices: Vec<usize>,
    pub intra_pairs: Vec<IntraPair>,
}

fn heavy(m: &PreparedMolecule) -> Result<(Vec<FerrumAtom>, Vec<usize>), EvalError> {
    let mut atoms = Vec::new();
    let mut indices = Vec::new();
    for (i, a) in m.atoms.iter().enumerate() {
        let atomic_number = match a.element {
            Element::H => continue,
            Element::C => 6,
            Element::N => 7,
            Element::O => 8,
            Element::F => 9,
            Element::Si => 14,
            Element::P => 15,
            Element::S => 16,
            Element::Cl => 17,
            Element::Br => 35,
            Element::I => 53,
            _ => {
                return Err(EvalError::InvalidInput(
                    "FerrumScore S0 unsupported prepared element or metal",
                ))
            }
        };
        atoms.push(FerrumAtom {
            atomic_number,
            position: a.raw.position_angstrom,
        });
        indices.push(i);
    }
    Ok((atoms, indices))
}

impl PreparedFerrum {
    pub fn new(receptor: &PreparedMolecule, ligand: &PreparedMolecule) -> Result<Self, EvalError> {
        if receptor.provenance.role != MoleculeRole::Receptor
            || ligand.provenance.role != MoleculeRole::Ligand
            || ligand.provenance.bond_source != BondSource::AuthoritativeGraph
        {
            return Err(EvalError::InvalidInput(
                "FerrumScore requires receptor/ligand roles and authoritative ligand graph",
            ));
        }
        let (receptor, receptor_indices) = heavy(receptor)?;
        let (ligand_atoms, indices) = heavy(ligand)?;
        let mut intra_pairs = Vec::new();
        for (a, &i) in indices.iter().enumerate() {
            for (b, &j) in indices.iter().enumerate().skip(a + 1) {
                if ligand.is_fixed_distance_pair(i, j) {
                    continue;
                }
                let scale = match ligand.bonded_exclusions.get(&(i, j)) {
                    Some(1 | 2) => continue,
                    Some(3) => IntraScale::OneFour,
                    None => IntraScale::Nonbonded,
                    Some(_) => return Err(EvalError::InvalidInput("invalid bonded path distance")),
                };
                intra_pairs.push(IntraPair { a, b, scale });
            }
        }
        Ok(Self {
            receptor,
            receptor_atom_indices: receptor_indices,
            ligand: ligand_atoms,
            ligand_atom_indices: indices,
            intra_pairs,
        })
    }

    /// Fixed-parameter S1 with caller-declared interaction features in
    /// heavy-atom indices. Nothing is perceived from the prepared molecules.
    pub fn evaluate_s1(
        &self,
        receptor_features: &InteractionFeatures,
        ligand_features: &InteractionFeatures,
    ) -> Result<S1Evaluation, EvalError> {
        fd_scoring::ferrum::evaluate_s1(
            &self.receptor,
            &self.ligand,
            &self.intra_pairs,
            receptor_features,
            ligand_features,
        )
    }

    pub fn evaluate(&self) -> Result<PhysicalEvaluation, EvalError> {
        fd_scoring::ferrum::evaluate_s0(&self.receptor, &self.ligand, &self.intra_pairs)
    }
}
