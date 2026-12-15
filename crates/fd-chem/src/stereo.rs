//! Optional, backward-compatible stereochemistry and chemical provenance metadata.
//!
//! These types extend prepared-molecule metadata without altering existing
//! `fdmol-v1` parsing or serialization contracts. Unknown or omitted values
//! remain explicit (`Unspecified` / `None` / empty collections) and are never
//! inferred from coordinates.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Declared tetrahedral stereocenter handedness relative to its ordered neighbor list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ChiralParity {
    Cw,
    Ccw,
    #[default]
    Unspecified,
}

impl ChiralParity {
    /// Returns the opposite handedness, preserving [`Self::Unspecified`].
    pub const fn flipped(self) -> Self {
        match self {
            Self::Cw => Self::Ccw,
            Self::Ccw => Self::Cw,
            Self::Unspecified => Self::Unspecified,
        }
    }
}

/// Declared double-bond stereochemistry relative to reference substituents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BondStereo {
    E,
    Z,
    Cis,
    Trans,
    None,
    #[default]
    Unspecified,
}

impl BondStereo {
    /// Returns the inverted stereodescriptor when one side of the double bond flips.
    pub const fn flipped(self) -> Self {
        match self {
            Self::E => Self::Z,
            Self::Z => Self::E,
            Self::Cis => Self::Trans,
            Self::Trans => Self::Cis,
            Self::None => Self::None,
            Self::Unspecified => Self::Unspecified,
        }
    }

    pub const fn is_directional(self) -> bool {
        matches!(self, Self::E | Self::Z | Self::Cis | Self::Trans)
    }
}

/// A tetrahedral stereocenter with an ordered neighbor reference frame.
///
/// When `implicit_hydrogen` is `false`, `neighbors` must contain 4 distinct atom
/// indices; when `true`, `neighbors` must contain 3 distinct heavy-atom indices
/// and the omitted implicit hydrogen occupies the fixed 4th reference slot.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TetrahedralCenter {
    pub center_atom: usize,
    pub neighbors: Vec<usize>,
    pub parity: ChiralParity,
    pub implicit_hydrogen: bool,
}

/// A double-bond stereocenter between `atom_a` and `atom_b`.
///
/// When `ref_a` and `ref_b` are both `Some`, they name the reference
/// substituent attached to `atom_a` and `atom_b` respectively for which
/// `stereo` (`E`/`Z`/`Cis`/`Trans`) is defined.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DoubleBondStereo {
    pub atom_a: usize,
    pub atom_b: usize,
    pub ref_a: Option<usize>,
    pub ref_b: Option<usize>,
    pub stereo: BondStereo,
}

/// A declared chemical equivalence class of atom indices that may permute under
/// valid symmetry mappings (subject to graph and stereo constraints).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChemicalEquivalenceClass {
    pub class_id: u32,
    pub atom_indices: Vec<usize>,
}

/// Provenance mapping for hydrogens removed from a parent heavy atom during
/// preparation (e.g., united-atom nonpolar hydrogen merging).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RemovedHydrogenMapping {
    pub parent_atom: usize,
    pub removed_count: usize,
    pub original_serials: Vec<u32>,
}

/// Optional stereochemistry, isotope/charge/aromaticity and preparation identity
/// metadata for a prepared molecule.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct StereoMetadata {
    pub atom_count: usize,
    /// Per-atom isotope mass numbers (when populated, length equals `atom_count`).
    pub isotopes: Vec<Option<u16>>,
    /// Per-atom formal charges (when populated, length equals `atom_count`).
    pub formal_charges: Vec<Option<i8>>,
    /// Per-atom aromaticity flags (when populated, length equals `atom_count`).
    pub aromatic_atoms: Vec<bool>,
    pub protonation_state_tag: Option<String>,
    pub tautomer_id: Option<String>,
    pub conformer_id: Option<String>,
    pub removed_hydrogens: Vec<RemovedHydrogenMapping>,
    pub tetrahedral_centers: Vec<TetrahedralCenter>,
    pub double_bonds: Vec<DoubleBondStereo>,
    pub equivalence_classes: Vec<ChemicalEquivalenceClass>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StereoError {
    InvalidMetadata(&'static str),
    InvalidPermutation(&'static str),
}

impl fmt::Display for StereoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMetadata(msg) | Self::InvalidPermutation(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for StereoError {}

impl StereoMetadata {
    /// Validate internal consistency and atom index bounds of this metadata.
    pub fn validate(&self) -> Result<(), StereoError> {
        let n = self.atom_count;
        if !self.isotopes.is_empty() && self.isotopes.len() != n {
            return Err(StereoError::InvalidMetadata(
                "isotopes length must be 0 or match atom_count",
            ));
        }
        if !self.formal_charges.is_empty() && self.formal_charges.len() != n {
            return Err(StereoError::InvalidMetadata(
                "formal_charges length must be 0 or match atom_count",
            ));
        }
        if !self.aromatic_atoms.is_empty() && self.aromatic_atoms.len() != n {
            return Err(StereoError::InvalidMetadata(
                "aromatic_atoms length must be 0 or match atom_count",
            ));
        }

        let mut seen_removed_parents = BTreeSet::new();
        for entry in &self.removed_hydrogens {
            if entry.parent_atom >= n {
                return Err(StereoError::InvalidMetadata(
                    "removed_hydrogens parent_atom out of range",
                ));
            }
            if !seen_removed_parents.insert(entry.parent_atom) {
                return Err(StereoError::InvalidMetadata(
                    "duplicate parent_atom in removed_hydrogens",
                ));
            }
            if !entry.original_serials.is_empty()
                && entry.original_serials.len() != entry.removed_count
            {
                return Err(StereoError::InvalidMetadata(
                    "removed_hydrogens original_serials length must match removed_count when non-empty",
                ));
            }
        }

        let mut seen_centers = BTreeSet::new();
        for center in &self.tetrahedral_centers {
            if center.center_atom >= n {
                return Err(StereoError::InvalidMetadata(
                    "tetrahedral center_atom out of range",
                ));
            }
            if !seen_centers.insert(center.center_atom) {
                return Err(StereoError::InvalidMetadata(
                    "duplicate tetrahedral center_atom",
                ));
            }
            let expected_deg = if center.implicit_hydrogen { 3 } else { 4 };
            if center.neighbors.len() != expected_deg {
                return Err(StereoError::InvalidMetadata(
                    "tetrahedral center neighbor count mismatch",
                ));
            }
            let mut uniq = BTreeSet::new();
            for &nb in &center.neighbors {
                if nb >= n || nb == center.center_atom || !uniq.insert(nb) {
                    return Err(StereoError::InvalidMetadata(
                        "invalid or duplicate tetrahedral neighbor",
                    ));
                }
            }
        }

        let mut seen_bonds = BTreeSet::new();
        for bond in &self.double_bonds {
            if bond.atom_a >= n || bond.atom_b >= n || bond.atom_a == bond.atom_b {
                return Err(StereoError::InvalidMetadata(
                    "double bond endpoint out of range or self-loop",
                ));
            }
            let pair = (bond.atom_a.min(bond.atom_b), bond.atom_a.max(bond.atom_b));
            if !seen_bonds.insert(pair) {
                return Err(StereoError::InvalidMetadata("duplicate double bond entry"));
            }
            if let Some(ra) = bond.ref_a {
                if ra >= n || ra == bond.atom_a || ra == bond.atom_b {
                    return Err(StereoError::InvalidMetadata(
                        "double bond ref_a out of range or equals bond endpoint",
                    ));
                }
            }
            if let Some(rb) = bond.ref_b {
                if rb >= n || rb == bond.atom_a || rb == bond.atom_b {
                    return Err(StereoError::InvalidMetadata(
                        "double bond ref_b out of range or equals bond endpoint",
                    ));
                }
            }
            if let (Some(ra), Some(rb)) = (bond.ref_a, bond.ref_b) {
                if ra == rb {
                    return Err(StereoError::InvalidMetadata(
                        "double bond ref_a and ref_b must be distinct",
                    ));
                }
            }
        }

        let mut seen_classes = BTreeSet::new();
        let mut seen_eq_atoms = BTreeSet::new();
        for eq_class in &self.equivalence_classes {
            if !seen_classes.insert(eq_class.class_id) {
                return Err(StereoError::InvalidMetadata(
                    "duplicate equivalence class_id",
                ));
            }
            if eq_class.atom_indices.is_empty() {
                return Err(StereoError::InvalidMetadata(
                    "equivalence class atom_indices must not be empty",
                ));
            }
            for &atom in &eq_class.atom_indices {
                if atom >= n {
                    return Err(StereoError::InvalidMetadata(
                        "equivalence class atom index out of range",
                    ));
                }
                if !seen_eq_atoms.insert(atom) {
                    return Err(StereoError::InvalidMetadata(
                        "atom appears in multiple equivalence classes or twice in one class",
                    ));
                }
            }
        }

        Ok(())
    }

    /// Convenience wrapper around [`preserves_stereo`].
    pub fn preserves_permutation(&self, perm: &[usize]) -> Result<bool, StereoError> {
        preserves_stereo(perm, self)
    }
}

/// Deterministic stereo-graph permutation validation.
///
/// Returns `Ok(true)` if `perm` is a valid bijection on `0..stereo.atom_count`
/// that preserves declared per-atom attributes (isotopes, formal charges,
/// aromaticity flags, removed-H counts), chemical equivalence class membership,
/// tetrahedral center parity, and double-bond E/Z stereochemistry.
pub fn preserves_stereo(perm: &[usize], stereo: &StereoMetadata) -> Result<bool, StereoError> {
    stereo.validate()?;
    let n = stereo.atom_count;
    if perm.len() != n {
        return Err(StereoError::InvalidPermutation(
            "permutation length does not match atom_count",
        ));
    }
    let mut seen = vec![false; n];
    for &mapped in perm {
        if mapped >= n || seen[mapped] {
            return Err(StereoError::InvalidPermutation(
                "permutation is not a valid bijection",
            ));
        }
        seen[mapped] = true;
    }

    if !stereo.isotopes.is_empty() {
        for (i, &mapped) in perm.iter().enumerate() {
            if stereo.isotopes[i] != stereo.isotopes[mapped] {
                return Ok(false);
            }
        }
    }
    if !stereo.formal_charges.is_empty() {
        for (i, &mapped) in perm.iter().enumerate() {
            if stereo.formal_charges[i] != stereo.formal_charges[mapped] {
                return Ok(false);
            }
        }
    }
    if !stereo.aromatic_atoms.is_empty() {
        for (i, &mapped) in perm.iter().enumerate() {
            if stereo.aromatic_atoms[i] != stereo.aromatic_atoms[mapped] {
                return Ok(false);
            }
        }
    }
    if !stereo.removed_hydrogens.is_empty() {
        let mut h_counts = vec![0usize; n];
        for entry in &stereo.removed_hydrogens {
            h_counts[entry.parent_atom] = entry.removed_count;
        }
        for (i, &mapped) in perm.iter().enumerate() {
            if h_counts[i] != h_counts[mapped] {
                return Ok(false);
            }
        }
    }

    if !stereo.equivalence_classes.is_empty() {
        let mut atom_class: Vec<Option<u32>> = vec![None; n];
        for eq_class in &stereo.equivalence_classes {
            for &atom in &eq_class.atom_indices {
                atom_class[atom] = Some(eq_class.class_id);
            }
        }
        for (i, &mapped) in perm.iter().enumerate() {
            if atom_class[i] != atom_class[mapped] {
                return Ok(false);
            }
        }
    }

    if !stereo.tetrahedral_centers.is_empty() {
        let center_map: BTreeMap<usize, &TetrahedralCenter> = stereo
            .tetrahedral_centers
            .iter()
            .map(|c| (c.center_atom, c))
            .collect();
        for src in &stereo.tetrahedral_centers {
            let dst_atom = perm[src.center_atom];
            let Some(&dst) = center_map.get(&dst_atom) else {
                return Ok(false);
            };
            if src.implicit_hydrogen != dst.implicit_hydrogen
                || src.neighbors.len() != dst.neighbors.len()
            {
                return Ok(false);
            }
            let mapped_neighbors: Vec<usize> = src.neighbors.iter().map(|&nb| perm[nb]).collect();
            let Some(sign) = induced_permutation_sign(&mapped_neighbors, &dst.neighbors) else {
                return Ok(false);
            };
            let ok = match (src.parity, dst.parity) {
                (ChiralParity::Unspecified, ChiralParity::Unspecified) => true,
                (ChiralParity::Unspecified, _) | (_, ChiralParity::Unspecified) => false,
                (a, b) if a == b => sign == 1,
                _ => sign == -1,
            };
            if !ok {
                return Ok(false);
            }
        }
    }

    if !stereo.double_bonds.is_empty() {
        let bond_map: BTreeMap<(usize, usize), &DoubleBondStereo> = stereo
            .double_bonds
            .iter()
            .map(|b| ((b.atom_a.min(b.atom_b), b.atom_a.max(b.atom_b)), b))
            .collect();
        for src in &stereo.double_bonds {
            let a_prime = perm[src.atom_a];
            let b_prime = perm[src.atom_b];
            let key = (a_prime.min(b_prime), a_prime.max(b_prime));
            let Some(&dst) = bond_map.get(&key) else {
                return Ok(false);
            };
            if !src.stereo.is_directional() {
                if dst.stereo != src.stereo {
                    return Ok(false);
                }
                continue;
            }
            let (target_ref_a, target_ref_b) = if a_prime == dst.atom_a && b_prime == dst.atom_b {
                (dst.ref_a, dst.ref_b)
            } else {
                (dst.ref_b, dst.ref_a)
            };
            let expected = match (src.ref_a, src.ref_b, target_ref_a, target_ref_b) {
                (Some(sra), Some(srb), Some(dra), Some(drb)) => {
                    let flip_a = perm[sra] != dra;
                    let flip_b = perm[srb] != drb;
                    if flip_a ^ flip_b {
                        src.stereo.flipped()
                    } else {
                        src.stereo
                    }
                }
                (None, None, None, None) => src.stereo,
                _ => return Ok(false),
            };
            if dst.stereo != expected {
                return Ok(false);
            }
        }
    }

    Ok(true)
}

/// Returns `+1` for an even bijection from `mapped` onto `target`, `-1` for odd,
/// or `None` if `mapped` is not a permutation of `target`.
pub(crate) fn induced_permutation_sign(mapped: &[usize], target: &[usize]) -> Option<i8> {
    let k = mapped.len();
    if k != target.len() || k > 4 {
        return None;
    }
    let mut pos = [0usize; 4];
    let mut used = [false; 4];
    for (i, &val) in mapped.iter().enumerate() {
        let j = target.iter().position(|&t| t == val)?;
        if used[j] {
            return None;
        }
        used[j] = true;
        pos[i] = j;
    }
    let mut inversions = 0usize;
    for i in 0..k {
        for j in (i + 1)..k {
            if pos[i] > pos[j] {
                inversions += 1;
            }
        }
    }
    Some(if inversions.is_multiple_of(2) { 1 } else { -1 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chiral_center_rejects_odd_neighbor_swap_and_preserves_even_and_phenyl_symmetry() {
        // Center 0 with neighbors [1, 2, 3, 4], plus phenyl ortho/meta pair (5,6).
        let stereo = StereoMetadata {
            atom_count: 7,
            tetrahedral_centers: vec![TetrahedralCenter {
                center_atom: 0,
                neighbors: vec![1, 2, 3, 4],
                parity: ChiralParity::Cw,
                implicit_hydrogen: false,
            }],
            equivalence_classes: vec![ChemicalEquivalenceClass {
                class_id: 1,
                atom_indices: vec![5, 6],
            }],
            ..StereoMetadata::default()
        };

        // Swapping phenyl ortho atoms 5 <-> 6 keeps chiral center fixed -> allowed.
        assert!(preserves_stereo(&[0, 1, 2, 3, 4, 6, 5], &stereo).unwrap());
        // Even 3-cycle on neighbors (1 -> 2 -> 3 -> 1) preserves Cw -> allowed.
        assert!(preserves_stereo(&[0, 2, 3, 1, 4, 5, 6], &stereo).unwrap());
        // Odd transposition (1 <-> 2) inverts Cw to Ccw -> rejected.
        assert!(!preserves_stereo(&[0, 2, 1, 3, 4, 5, 6], &stereo).unwrap());
        // Mapping across equivalence class boundary (4 <-> 5) -> rejected.
        assert!(!preserves_stereo(&[0, 1, 2, 3, 5, 4, 6], &stereo).unwrap());
    }

    #[test]
    fn double_bond_stereo_rejects_single_end_flip_and_accepts_c2_and_double_flip() {
        let stereo = StereoMetadata {
            atom_count: 6,
            double_bonds: vec![DoubleBondStereo {
                atom_a: 0,
                atom_b: 1,
                ref_a: Some(2),
                ref_b: Some(4),
                stereo: BondStereo::E,
            }],
            ..StereoMetadata::default()
        };
        // C2 end-to-end swap: 0<->1, 2<->4, 3<->5 preserves E.
        assert!(preserves_stereo(&[1, 0, 4, 5, 2, 3], &stereo).unwrap());
        // Double flip (both ends flip): 2<->3 and 4<->5 preserves E.
        assert!(preserves_stereo(&[0, 1, 3, 2, 5, 4], &stereo).unwrap());
        // Single-end flip (2<->3 only) converts E to Z -> rejected.
        assert!(!preserves_stereo(&[0, 1, 3, 2, 4, 5], &stereo).unwrap());
    }

    #[test]
    fn atom_metadata_tags_isotopes_charges_aromaticity_and_removed_h_break_false_symmetry() {
        let base = StereoMetadata {
            atom_count: 3,
            isotopes: vec![Some(12), Some(13), Some(12)],
            formal_charges: vec![Some(0), Some(0), Some(0)],
            aromatic_atoms: vec![false, true, true],
            protonation_state_tag: Some("neutral-v1".to_owned()),
            tautomer_id: Some("taut-0".to_owned()),
            conformer_id: Some("conf-0".to_owned()),
            removed_hydrogens: vec![RemovedHydrogenMapping {
                parent_atom: 0,
                removed_count: 2,
                original_serials: vec![10, 11],
            }],
            ..StereoMetadata::default()
        };
        assert!(preserves_stereo(&[0, 1, 2], &base).unwrap());
        // Swapping 1 <-> 2 fails isotope 13 vs 12.
        assert!(!preserves_stereo(&[0, 2, 1], &base).unwrap());
        // Swapping 0 <-> 2 fails aromatic_atoms and removed_hydrogens count.
        assert!(!preserves_stereo(&[2, 1, 0], &base).unwrap());
    }
}
