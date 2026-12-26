//! Validate and refine explicitly declared mobile groups on prepared receptors.
mod library;
mod residues;

use crate::ensemble;
use crate::{MoleculeRole, PreparedMolecule};
use fd_core::Vec3;
pub use library::{rotamer_modes, ATTRIBUTION, LIBRARY_ID, LIBRARY_LICENSE, LIBRARY_SHA256SUMS};
use residues::Residue;
use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};
/// Prepare Vina/Vinardo sidechain strain pairs for the supplied XS receptor sites.
/// Mobile and returned pair offsets use site order. Each site's atom_index maps
/// it to the original prepared atom and its full-graph covalent exclusions.
pub fn sidechain_strain_pairs(
    receptor: &PreparedMolecule,
    sites: &[fd_scoring::profiles::TypedSite],
    mobile_sites: &[usize],
) -> Result<Vec<(usize, usize)>, fd_core::EvalError> {
    use fd_core::EvalError;
    if receptor.provenance.role != MoleculeRole::Receptor
        || receptor.provenance.bond_source != crate::BondSource::AuthoritativeGraph
    {
        return Err(EvalError::InvalidInput(
            "sidechain strain requires a prepared receptor bond graph",
        ));
    }
    let mut mapped = BTreeSet::new();
    for site in sites {
        let xs = receptor
            .atoms
            .get(site.atom_index)
            .and_then(|atom| atom.xs_type);
        if xs.map(|ty| ty.scorer_site_type()) != Some(site.site_type)
            || !mapped.insert(site.atom_index)
        {
            return Err(EvalError::InvalidInput("invalid sidechain XS site mapping"));
        }
    }
    let mut mobile = vec![false; sites.len()];
    for &index in mobile_sites {
        let flag = mobile.get_mut(index).ok_or(EvalError::InvalidInput(
            "mobile sidechain site out of bounds",
        ))?;
        if *flag {
            return Err(EvalError::InvalidInput("duplicate mobile sidechain site"));
        }
        *flag = true;
    }
    let mut pairs = Vec::new();
    for &i in mobile_sites {
        let a = sites[i].atom_index;
        for (j, site) in sites.iter().enumerate() {
            let b = site.atom_index;
            if !mobile[j]
                && !receptor
                    .bonded_exclusions
                    .contains_key(&(a.min(b), a.max(b)))
            {
                pairs.push((i, j));
            }
        }
    }
    Ok(pairs)
}

/// Single-chi residues joint refinement can move.
const JOINT_RESIDUES: [&str; 4] = ["SER", "CYS", "THR", "VAL"];

/// An exact mobile CYS/SER/THR/VAL side chain. Motion is the shared SC-0
/// CA-CB rotation applied to the complete prepared graph, hydrogens included.
pub struct SingleChiGroup {
    residue: Residue,
    label: String,
    /// Prepared atom count and topology digest the indices belong to.
    atoms: usize,
    topology: String,
}
impl SingleChiGroup {
    /// Raw PDB residue label (name, chain, number, insertion code).
    pub fn label(&self) -> &str {
        &self.label
    }
    pub fn residue_name(&self) -> &str {
        &self.residue.name
    }
    /// Prepared indices of the N, CA, CB and gamma atoms defining chi.
    pub fn chi_atoms(&self) -> [usize; 4] {
        self.residue.chis[0].quad
    }
    /// Every atom the CA-CB rotation moves (heavy and hydrogen), ascending.
    pub fn moving_atoms(&self) -> &[usize] {
        &self.residue.chis[0].moving
    }
    fn check_coordinates(&self, xyz: &[Vec3]) -> Result<(), String> {
        if xyz.len() != self.atoms {
            return Err(format!(
                "coordinates have {} atoms but this group is bound to {}",
                xyz.len(),
                self.atoms
            ));
        }
        if xyz.iter().any(|p| !p.is_finite()) {
            return Err("coordinates are not finite".into());
        }
        Ok(())
    }
    pub fn chi(&self, xyz: &[Vec3]) -> Result<f64, String> {
        self.check_coordinates(xyz)?;
        self.residue.chis[0].value(xyz)
    }
    /// Rotate the moving atoms of `xyz` so chi equals `target` radians.
    pub fn rotate(&self, xyz: &mut [Vec3], target: f64) -> Result<(), String> {
        self.check_coordinates(xyz)?;
        self.residue.chis[0].rotate(xyz, target)
    }
    /// Metal-contact and covalent bond/angle checks for the rotated `xyz`.
    pub fn verify(&self, mol: &PreparedMolecule, xyz: &[Vec3]) -> Result<(), String> {
        residues::validate_graph(mol)?;
        if mol.atoms.len() != self.atoms || residues::topology_digest(mol) != self.topology {
            return Err("molecule does not match the receptor this group was built from".into());
        }
        self.check_coordinates(xyz)?;
        residues::verify(mol, xyz, &self.residue)
    }
}

/// Eligible groups for explicitly declared mobile atoms (prepared indices), in
/// chain/number/insertion order. The declaration must equal the atoms moved by
/// each residue's CA-CB cut; ambiguous, incomplete, cross-linked, metal-near or
/// unsupported residues are rejected.
pub fn single_chi_groups(
    mol: &PreparedMolecule,
    declared: &BTreeSet<usize>,
) -> Result<Vec<SingleChiGroup>, String> {
    if let Some(&index) = declared.iter().find(|&&i| i >= mol.atoms.len()) {
        return Err(format!(
            "declared atom index {index} is outside the {} prepared atoms",
            mol.atoms.len()
        ));
    }
    residues::validate_graph(mol)?;
    let xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
    let topology = residues::topology_digest(mol);
    Ok(residues::declared(mol, &xyz, declared, &JOINT_RESIDUES)?
        .into_iter()
        .map(|residue| SingleChiGroup {
            label: ensemble::residue_label(&mol.atoms[residue.members[0]].raw.raw_record)
                .to_owned(),
            residue,
            atoms: mol.atoms.len(),
            topology: topology.clone(),
        })
        .collect())
}

fn wrap(angle: f64) -> f64 {
    (angle + PI).rem_euclid(TAU) - PI
}

#[cfg(test)]
mod joint_tests {
    use super::*;

    const MINI: &str = include_str!("../../../fixtures/mini_receptor.pdbqt");
    const MANIFEST: &str = include_str!("../../../fixtures/mini_receptor.fdmol");

    fn mini(pdbqt: &str) -> PreparedMolecule {
        let manifest: Vec<_> = MANIFEST
            .lines()
            .filter(|l| !l.starts_with("input_sha256 "))
            .collect();
        crate::prepare_molecule(&(manifest.join("\n") + "\n"), pdbqt).unwrap()
    }

    #[test]
    fn single_chi_groups_rejects_out_of_range_declared_indices() {
        let mol = mini(MINI);
        let declared: BTreeSet<usize> = [mol.atoms.len()].into();
        let error = single_chi_groups(&mol, &declared).err().unwrap();
        assert!(error.contains("outside"), "{error}");
    }

    #[test]
    fn group_calls_reject_short_slices_and_non_finite_targets_without_mutation() {
        let mol = mini(MINI);
        let declared: BTreeSet<usize> = [107, 108].map(|s| mol.serial_to_index[&s]).into();
        let group = &single_chi_groups(&mol, &declared).unwrap()[0];
        let xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
        let last_moving = *group.moving_atoms().last().unwrap();
        let short = &xyz[..last_moving];
        assert!(group.chi_atoms().iter().all(|&i| i < short.len()));
        assert!(group.chi(&xyz[..1]).is_err());
        let mut copy = short.to_vec();
        assert!(group.rotate(&mut copy, 0.5).is_err());
        assert_eq!(copy, short);
        assert!(group.verify(&mol, short).is_err());
        let mut full = xyz.clone();
        for target in [f64::NAN, f64::INFINITY] {
            assert!(group.rotate(&mut full, target).is_err());
            assert_eq!(full, xyz);
        }
        group.verify(&mol, &xyz).unwrap();
    }

    #[test]
    fn malformed_receptors_are_rejected_without_panicking() {
        let mol = mini(MINI);
        let declared: BTreeSet<usize> = [107, 108].map(|s| mol.serial_to_index[&s]).into();
        let group = &single_chi_groups(&mol, &declared).unwrap()[0];
        let xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
        group.verify(&mol, &xyz).unwrap();
        let zn = mol.serial_to_index[&200];

        // Non-finite coordinates, a NaN metal included, never pass.
        let mut bad = xyz.clone();
        bad[zn] = Vec3::new(f64::NAN, 0.0, 0.0);
        assert!(group.verify(&mol, &bad).is_err());
        assert!(group.chi(&bad).is_err());
        let mut copy = bad.clone();
        assert!(group.rotate(&mut copy, 0.1).is_err());
        let mut nan_metal = mol.clone();
        nan_metal.atoms[zn].raw.position_angstrom = Vec3::new(f64::NAN, 0.0, 0.0);
        assert!(single_chi_groups(&nan_metal, &declared).is_err());

        // Overflowed squared distances do not decide contact; huge but finite
        // coordinates far from the moving atoms are not a contact.
        let og = mol.serial_to_index[&107];
        let mut far = xyz.clone();
        far[zn] = Vec3::new(1e200, 0.0, 0.0);
        let reason = group.verify(&mol, &far);
        assert!(reason.is_ok(), "{reason:?}");

        // A metal element without the metal XS type would skip the check.
        let mut untyped = mol.clone();
        untyped.atoms[zn].xs_type = None;
        assert!(single_chi_groups(&untyped, &declared)
            .err()
            .unwrap()
            .contains("lacks the metal XS type"));
        assert!(group.verify(&untyped, &xyz).is_err());

        // Public graph fields: endpoints, serial map and fixed-column records.
        let mut endpoint = mol.clone();
        endpoint.bonds[0].atom_b = endpoint.atoms.len();
        assert!(single_chi_groups(&endpoint, &declared).is_err());
        assert!(group.verify(&endpoint, &xyz).is_err());
        let mut serial = mol.clone();
        serial.serial_to_index.insert(107, og + 1);
        assert!(single_chi_groups(&serial, &declared).is_err());
        assert!(group.verify(&serial, &xyz).is_err());
        let mut short = mol.clone();
        short.atoms[og].raw.raw_record.truncate(20);
        assert!(single_chi_groups(&short, &declared).is_err());
        assert!(group.verify(&short, &xyz).is_err());
        let mut wide = mol.clone();
        wide.atoms[og].raw.raw_record.replace_range(19..20, "é");
        assert!(single_chi_groups(&wide, &declared).is_err());

        // Only role, graph source or mobility changed on the working fixture.
        let mut ligand = mol.clone();
        ligand.provenance.role = crate::MoleculeRole::Ligand;
        assert!(single_chi_groups(&ligand, &declared)
            .err()
            .unwrap()
            .contains("requires a receptor"));
        assert!(group.verify(&ligand, &xyz).is_err());
        let mut unknown = mol.clone();
        unknown.provenance.bond_source = crate::BondSource::Unknown;
        assert!(single_chi_groups(&unknown, &declared)
            .err()
            .unwrap()
            .contains("authoritative"));
        assert!(group.verify(&unknown, &xyz).is_err());
        let mut rotatable = mol.clone();
        rotatable.bonds[0].rotatable = true;
        assert!(single_chi_groups(&rotatable, &declared)
            .err()
            .unwrap()
            .contains("rigid"));
        assert!(group.verify(&rotatable, &xyz).is_err());
        let mut torsions = mol.clone();
        torsions.active_torsion_count = 1;
        assert!(single_chi_groups(&torsions, &declared).is_err());
        assert!(group.verify(&torsions, &xyz).is_err());
        let mut torsdof = mol.clone();
        torsdof.reported_torsdof = Some(2);
        assert!(single_chi_groups(&torsdof, &declared).is_err());
        let mut branched = mol.clone();
        branched.branches.push(crate::PdbqtBranch {
            parent_serial: 101,
            child_serial: 102,
            parent_atom_index: 0,
            child_atom_index: 1,
            parent_branch: None,
            subtree_atom_indices: vec![1],
        });
        assert!(single_chi_groups(&branched, &declared).is_err());
        assert!(group.verify(&branched, &xyz).is_err());

        // Same atom count, different topology: another member cannot reuse the group.
        let mut other = mol.clone();
        other.atoms[og].raw.raw_record.replace_range(12..16, " XX ");
        assert_eq!(other.atoms.len(), mol.atoms.len());
        assert!(group
            .verify(&other, &xyz)
            .unwrap_err()
            .contains("does not match"));
        // The same topology with other coordinates is the same rigid member.
        let mut moved = mol.clone();
        moved.atoms[og].raw.position_angstrom = xyz[og] + Vec3::new(0.0, 0.0, 0.01);
        let moved_xyz: Vec<_> = moved
            .atoms
            .iter()
            .map(|a| a.raw.position_angstrom)
            .collect();
        group.verify(&moved, &moved_xyz).unwrap();
    }

    #[test]
    fn verify_rejects_a_rotation_that_reaches_a_metal() {
        let mol = mini(MINI);
        let declared: BTreeSet<usize> = [107, 108].map(|s| mol.serial_to_index[&s]).into();
        let group = &single_chi_groups(&mol, &declared).unwrap()[0];
        let mut xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
        let (og, zn) = (mol.serial_to_index[&107], mol.serial_to_index[&200]);
        assert_eq!(group.moving_atoms(), [og, og + 1]);
        let before = xyz[og];
        group.verify(&mol, &xyz).unwrap();
        // Put a zinc just beyond where the half-turned OG lands: farther than
        // 3 Å from the input OG (eligible) but within 3 Å of the rotated OG.
        let chi = group.chi(&xyz).unwrap();
        group.rotate(&mut xyz, chi + PI).unwrap();
        let landed = xyz[og];
        let outward = (landed - before).try_normalize(1e-9).unwrap();
        let metal = landed + outward * 0.4;
        assert!((metal - before).norm() > 3.0 && (metal - landed).norm() < 3.0);
        let old = format!("{:8.3}{:8.3}{:8.3}", 9.9, 1.5, 0.0);
        let moved = MINI.replace(
            &old,
            &format!("{:8.3}{:8.3}{:8.3}", metal.x, metal.y, metal.z),
        );
        assert_ne!(moved, MINI);
        let mol = mini(&moved);
        let group = &single_chi_groups(&mol, &declared).unwrap()[0];
        let mut xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
        assert_eq!(zn, mol.serial_to_index[&200]);
        group.verify(&mol, &xyz).unwrap();
        group.rotate(&mut xyz, chi + PI).unwrap();
        let reason = group.verify(&mol, &xyz).unwrap_err();
        assert!(
            reason.starts_with("metal-proximity atom=107 metal=200"),
            "{reason}"
        );
    }
}
