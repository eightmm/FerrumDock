//! Bridge validated prepared chemistry to the CPU AutoDock 4.2 pose evaluators
//! of [`fd_scoring::ad4_pose`] (WS22 A01).
//!
//! Every prepared atom (hydrogens included, in prepared order) becomes an AD4
//! site with its declared AD4 type and partial charge; an unknown type or a
//! non-finite charge or coordinate is an error, never a zero substitution.
//! Ligand intramolecular pairs are the variable-distance pairs left after
//! [`PreparedMolecule::is_excluded_intra_pair`]: 1-2, 1-3 and 1-4 pairs, pairs
//! in one rigid fragment and fixed-distance pairs are excluded. (AutoDock 4 has
//! an `include_1_4_interactions` option that is off by default; this port has no
//! 1-4 switch, and that default has not been checked against upstream.)
use crate::{sha256_hex, MoleculeRole, PreparedMolecule};
use fd_core::EvalError;
use fd_scoring::ad4::{Ad4AtomType, Ad4Profile, Ad4Site};
use fd_scoring::ad4_pose::{Ad4DirectPoseEvaluator, Ad4GridPoseEvaluator, Ad4LigandModel};
use fd_scoring::{Ad4ReceptorGrid, SearchBox};

/// SHA-256 over the whole prepared molecule (its derived `Debug` rendering):
/// provenance, atoms with types, charges and coordinates, the graph, torsion
/// branches and exclusions. For equality within a build, not a file format.
fn identity(molecule: &PreparedMolecule) -> String {
    sha256_hex(format!("ad4-molecule-identity-v1\n{molecule:#?}").as_bytes())
}

fn sites(molecule: &PreparedMolecule) -> Result<Vec<Ad4Site>, EvalError> {
    if molecule.atoms.is_empty() {
        return Err(EvalError::InvalidInput("AD4 molecule has no atoms"));
    }
    molecule
        .atoms
        .iter()
        .map(|atom| {
            let atom_type = atom.raw.raw_ad_type.parse::<Ad4AtomType>()?;
            if !atom.raw.partial_charge.is_finite() {
                return Err(EvalError::NonFinite("AD4 partial charge"));
            }
            if !atom.raw.position_angstrom.is_finite() {
                return Err(EvalError::NonFinite("AD4 atom coordinates"));
            }
            Ok(Ad4Site {
                position: atom.raw.position_angstrom,
                atom_type,
                charge: atom.raw.partial_charge,
            })
        })
        .collect()
}

/// Immutable AD4 preparation of one receptor and one ligand.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedAd4 {
    pub receptor_sites: Vec<Ad4Site>,
    /// Prepared atom order.
    pub ligand_sites: Vec<Ad4Site>,
    /// Variable-distance ligand pairs `(a, b)` with `a < b`.
    pub intra_pairs: Vec<(usize, usize)>,
    /// `reported_torsdof`, else the active torsion count.
    pub torsion_count: usize,
    receptor_digest: String,
    ligand_digest: String,
}

impl PreparedAd4 {
    pub fn new(receptor: &PreparedMolecule, ligand: &PreparedMolecule) -> Result<Self, EvalError> {
        if receptor.provenance.role != MoleculeRole::Receptor
            || ligand.provenance.role != MoleculeRole::Ligand
        {
            return Err(EvalError::InvalidInput(
                "AD4 requires a receptor and a ligand",
            ));
        }
        let receptor_sites = sites(receptor)?;
        let ligand_sites = sites(ligand)?;
        let mut intra_pairs = Vec::new();
        for a in 0..ligand.atoms.len() {
            for b in a + 1..ligand.atoms.len() {
                if !ligand.is_excluded_intra_pair(a, b) {
                    intra_pairs.push((a, b));
                }
            }
        }
        Ok(Self {
            receptor_sites,
            ligand_sites,
            intra_pairs,
            torsion_count: ligand
                .reported_torsdof
                .unwrap_or(ligand.active_torsion_count),
            receptor_digest: identity(receptor),
            ligand_digest: identity(ligand),
        })
    }

    /// Digest of the receptor state the sites came from.
    pub fn receptor_identity(&self) -> &str {
        &self.receptor_digest
    }

    /// Digest of the ligand state the sites, pairs and torsion count came from.
    pub fn ligand_identity(&self) -> &str {
        &self.ligand_digest
    }

    /// The ligand passed here must be the prepared one: its kinematics, bonds
    /// and charges are checked through the complete-state digest.
    pub fn ligand_model(
        &self,
        ligand: &PreparedMolecule,
        profile: Ad4Profile,
        search_box: SearchBox,
    ) -> Result<Ad4LigandModel, EvalError> {
        if identity(ligand) != self.ligand_digest {
            return Err(EvalError::InvalidInput(
                "AD4 ligand differs from the prepared ligand state",
            ));
        }
        let kinematics = ligand
            .to_kinematics()
            .map_err(|_| EvalError::InvalidInput("AD4 ligand kinematics unavailable"))?;
        Ad4LigandModel::new(
            kinematics,
            self.ligand_sites.clone(),
            self.intra_pairs.clone(),
            self.torsion_count,
            profile,
            search_box,
        )
    }

    pub fn direct_evaluator(
        &self,
        ligand: &PreparedMolecule,
        profile: Ad4Profile,
        search_box: SearchBox,
    ) -> Result<Ad4DirectPoseEvaluator, EvalError> {
        Ad4DirectPoseEvaluator::new(
            self.ligand_model(ligand, profile, search_box)?,
            self.receptor_sites.clone(),
        )
    }

    /// The grid fixes the profile; it must have been built from these
    /// receptor sites for the ligand's types over `search_box`.
    pub fn grid_evaluator(
        &self,
        ligand: &PreparedMolecule,
        grid: Ad4ReceptorGrid,
        search_box: SearchBox,
    ) -> Result<Ad4GridPoseEvaluator, EvalError> {
        let profile = *grid.profile();
        Ad4GridPoseEvaluator::new(self.ligand_model(ligand, profile, search_box)?, grid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prepare_molecule;
    use fd_core::{Pose, Vec3};
    use fd_scoring::ad4_pose::Ad4Scratch;

    const LIGAND: (&str, &str) = (
        include_str!("../../../fixtures/two_torsion_ligand.fdmol"),
        include_str!("../../../fixtures/two_torsion_ligand.pdbqt"),
    );
    const RECEPTOR: (&str, &str) = (
        include_str!("../../../fixtures/mini_receptor.fdmol"),
        include_str!("../../../fixtures/mini_receptor.pdbqt"),
    );

    fn unhashed(manifest: &str) -> String {
        manifest
            .lines()
            .filter(|l| !l.starts_with("input_sha256 "))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    }

    fn ligand() -> PreparedMolecule {
        prepare_molecule(LIGAND.0, LIGAND.1).unwrap()
    }

    fn receptor() -> PreparedMolecule {
        prepare_molecule(RECEPTOR.0, RECEPTOR.1).unwrap()
    }

    fn search_box() -> SearchBox {
        SearchBox::new(Vec3::new(1.5, 1.0, 3.6), Vec3::new(14.0, 14.0, 14.0)).unwrap()
    }

    #[test]
    fn sites_and_exclusions_follow_the_prepared_graph() {
        let prepared = PreparedAd4::new(&receptor(), &ligand()).unwrap();
        assert_eq!(prepared.receptor_sites.len(), 12);
        assert_eq!(prepared.ligand_sites.len(), 5);
        // C1-C2-C3-O1-HO1: 1-2, 1-3 and 1-4 pairs and the two rigid-fragment
        // pairs are excluded; only C1..HO1 (four bonds apart) remains.
        assert_eq!(prepared.intra_pairs, vec![(0, 4)]);
        assert_eq!(prepared.torsion_count, 1);
        assert_eq!(prepared.ligand_sites[4].atom_type, Ad4AtomType::HD);
    }

    #[test]
    fn unknown_types_and_wrong_roles_are_rejected() {
        let lig = ligand();
        let rec = receptor();
        assert!(PreparedAd4::new(&lig, &rec).is_err(), "swapped roles");
        // A label outside the AD4 table is rejected by the PDBQT layer; a
        // covalent-map pseudoatom, if that layer accepts it, has no pair parameters here.
        let rejected = |label: &str| {
            prepare_molecule(
                &unhashed(LIGAND.0),
                &LIGAND.1.replace("-0.390 OA", &format!("-0.390 {label}")),
            )
        };
        assert!(rejected("Se").is_err());
        if let Ok(pseudo) = rejected("G0") {
            assert_eq!(
                PreparedAd4::new(&rec, &pseudo).unwrap_err(),
                EvalError::InvalidInput("unsupported AD4 atom type")
            );
        }
    }

    #[test]
    fn evaluators_require_the_prepared_ligand_state() {
        let (rec, lig) = (receptor(), ligand());
        let prepared = PreparedAd4::new(&rec, &lig).unwrap();
        let profile = Ad4Profile::default();
        prepared
            .direct_evaluator(&lig, profile, search_box())
            .unwrap();
        // The same atoms with the torsions frozen are a different ligand.
        let mut lines: Vec<&str> = LIGAND
            .1
            .lines()
            .filter(|l| {
                !l.starts_with("BRANCH") && !l.starts_with("ENDBRANCH") && !l.starts_with("ENDROOT")
            })
            .collect();
        let last = lines.len() - 1;
        lines[last] = "ENDROOT\nTORSDOF 0";
        let frozen = prepare_molecule(
            &unhashed(LIGAND.0).replace("rotatable=true", "rotatable=false"),
            &(lines.join("\n") + "\n"),
        )
        .unwrap();
        assert!(prepared
            .direct_evaluator(&frozen, profile, search_box())
            .is_err());
        assert!(PreparedAd4::new(&rec, &frozen).unwrap().intra_pairs != prepared.intra_pairs);
    }

    #[test]
    fn prepared_evaluators_agree_between_direct_and_grid_modes() {
        let (rec, lig) = (receptor(), ligand());
        let prepared = PreparedAd4::new(&rec, &lig).unwrap();
        let profile = Ad4Profile::default();
        let direct = prepared
            .direct_evaluator(&lig, profile, search_box())
            .unwrap();
        let mut types: Vec<Ad4AtomType> = Vec::new();
        for site in &prepared.ligand_sites {
            if !types.contains(&site.atom_type) {
                types.push(site.atom_type);
            }
        }
        let grid = Ad4ReceptorGrid::new(
            &prepared.receptor_sites,
            &search_box(),
            0.25,
            &profile,
            &types,
        )
        .unwrap();
        let on_grid = prepared.grid_evaluator(&lig, grid, search_box()).unwrap();
        let mut pose = Pose::identity(2);
        pose.translation = Vec3::new(0.3, -0.2, 5.2);
        let mut scratch = Ad4Scratch::new();
        let d = direct.evaluate(&pose, &mut scratch).unwrap();
        let g = on_grid.evaluate(&pose, &mut scratch).unwrap();
        assert_eq!(d.intra, g.intra);
        assert!(d.inter_terms.is_some() && g.inter_terms.is_none());
        assert!(
            (d.inter - g.inter).abs() < 0.05 * (1.0 + d.inter.abs()),
            "{d:?} {g:?}"
        );
        assert_eq!(d.torsional_penalty, 0.2983);
    }
}
