//! Receptor spatial binning for grid construction and its cache fingerprint.
//!
//! A uniform cell list with cell edge `>= cutoff` returns exactly the receptor
//! sites with center distance `r < cutoff`, the Vina/Vinardo convention (a pair
//! at `r >= cutoff` contributes zero). Candidates are filtered with the same
//! strict comparison on the exact `f64` distance as brute force, so binning only
//! prunes and never changes which pairs are evaluated.

#![forbid(unsafe_code)]

use crate::molecular::XsSiteTemplate;
use crate::profiles::ScorerProfileId;
use fd_core::{EvalError, Vec3};
use std::collections::HashMap;

/// Upper bound on occupied cells; a degenerate extent/cutoff ratio is rejected
/// instead of allocating without bound.
const MAX_CELLS: usize = 1 << 24;

#[derive(Clone, Debug)]
pub struct ReceptorCellList {
    positions: Vec<Vec3>,
    cutoff: f64,
    origin: Vec3,
    dims: [i64; 3],
    cells: HashMap<[i64; 3], Vec<u32>>,
}

impl ReceptorCellList {
    /// Selected heap payload for admission; excludes hash-table control bytes.
    pub(crate) fn payload_bytes(&self) -> Option<u64> {
        let positions = self.positions.capacity().checked_mul(size_of::<Vec3>())?;
        let table = self
            .cells
            .capacity()
            .checked_mul(size_of::<([i64; 3], Vec<u32>)>())?;
        let bytes = self
            .cells
            .values()
            .try_fold(positions.checked_add(table)?, |total, cell| {
                total.checked_add(cell.capacity().checked_mul(size_of::<u32>())?)
            })?;
        u64::try_from(bytes).ok()
    }

    pub fn new(positions: &[Vec3], cutoff_angstrom: f64) -> Result<Self, EvalError> {
        if !(cutoff_angstrom.is_finite() && cutoff_angstrom > 0.0) {
            return Err(EvalError::NonFinite("binning cutoff"));
        }
        if u32::try_from(positions.len()).is_err() || positions.iter().any(|p| !p.is_finite()) {
            return Err(EvalError::NonFinite("receptor coordinates"));
        }
        let mut origin = positions.first().copied().unwrap_or(Vec3::ZERO);
        for p in positions {
            origin = Vec3::new(origin.x.min(p.x), origin.y.min(p.y), origin.z.min(p.z));
        }
        let mut list = Self {
            positions: positions.to_vec(),
            cutoff: cutoff_angstrom,
            origin,
            dims: [0; 3],
            cells: HashMap::new(),
        };
        for (i, p) in positions.iter().enumerate() {
            let c = list.cell_of(*p)?;
            for (d, v) in list.dims.iter_mut().zip(c) {
                *d = (*d).max(v + 1);
            }
            list.cells.entry(c).or_default().push(i as u32);
        }
        let total = list
            .dims
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d as usize));
        if total.is_none_or(|t| t > MAX_CELLS) {
            return Err(EvalError::NonFinite(
                "binning extent/cutoff ratio too large",
            ));
        }
        Ok(list)
    }

    pub(crate) fn cell_of(&self, p: Vec3) -> Result<[i64; 3], EvalError> {
        let f = |v: f64, o: f64| {
            let c = ((v - o) / self.cutoff).floor();
            if c.is_finite() && c.abs() < (1u64 << 40) as f64 {
                Ok(c as i64)
            } else {
                Err(EvalError::NonFinite("binning cell index"))
            }
        };
        Ok([
            f(p.x, self.origin.x)?,
            f(p.y, self.origin.y)?,
            f(p.z, self.origin.z)?,
        ])
    }

    /// Indices (ascending) of sites with `|site - probe| < cutoff`.
    pub fn neighbors(&self, probe: Vec3) -> Result<Vec<u32>, EvalError> {
        let mut out = Vec::new();
        self.neighbors_into(probe, &mut out)?;
        Ok(out)
    }

    /// [`Self::neighbors`] into a reusable buffer, which is cleared first.
    pub fn neighbors_into(&self, probe: Vec3, out: &mut Vec<u32>) -> Result<(), EvalError> {
        out.clear();
        if !probe.is_finite() {
            return Err(EvalError::NonFinite("probe coordinates"));
        }
        let c = self.cell_of(probe)?;
        let cutoff_sq = self.cutoff * self.cutoff;
        self.visit_candidates(c, |i| {
            if dist_sq(self.positions[i as usize], probe) < cutoff_sq {
                out.push(i);
            }
        });
        out.sort_unstable();
        Ok(())
    }

    /// Sorted superset for consecutive x nodes in one cell on a grid row.
    /// The two fixed coordinates can exclude sites for the entire run.
    pub(crate) fn grid_row_candidates(&self, cell: [i64; 3], point: Vec3, out: &mut Vec<u32>) {
        out.clear();
        let cutoff_sq = self.cutoff * self.cutoff;
        self.visit_candidates(cell, |i| {
            let p = self.positions[i as usize];
            let dy = p.y - point.y;
            let dz = p.z - point.z;
            if dy * dy + dz * dz <= cutoff_sq {
                out.push(i);
            }
        });
        out.sort_unstable();
    }

    fn visit_candidates(&self, c: [i64; 3], mut visit: impl FnMut(u32)) {
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = [c[0] + dx, c[1] + dy, c[2] + dz];
                    if let Some(indices) = self.cells.get(&key) {
                        indices.iter().copied().for_each(&mut visit);
                    }
                }
            }
        }
    }
}

/// First ligand/receptor heavy-atom pair that violates a contact check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContactPair {
    pub ligand: usize,
    pub receptor: usize,
}

/// Cell-list cutoff that makes [`ReceptorCellList::first_contact`] sound for
/// the given radii: `conservative_cutoff(ratio * (max ligand radius + max
/// receptor radius))`. Radii must be non-empty, finite and positive, the ratio
/// finite and positive, and the cutoff representable (neither overflowing nor
/// underflowing when squared).
pub fn contact_cutoff(
    min_distance_ratio: f64,
    ligand_radii: &[f64],
    receptor_radii: &[f64],
) -> Result<f64, EvalError> {
    if !min_distance_ratio.is_finite() || min_distance_ratio <= 0.0 {
        return Err(EvalError::NonFinite("contact distance ratio"));
    }
    let max_sum =
        validate_radii(ligand_radii, "ligand")? + validate_radii(receptor_radii, "receptor")?;
    let required = conservative_cutoff(min_distance_ratio * max_sum);
    if !max_sum.is_finite() || !(required * required).is_finite() {
        return Err(EvalError::NonFinite("contact cutoff"));
    }
    if required * required < f64::MIN_POSITIVE {
        return Err(EvalError::InvalidInput("contact cutoff underflows"));
    }
    Ok(required)
}

fn validate_radii(radii: &[f64], side: &'static str) -> Result<f64, EvalError> {
    let (non_finite, non_positive, empty) = match side {
        "ligand" => (
            "ligand atomic radius",
            "ligand atomic radius must be positive",
            "ligand atom count must be in 1..=u32::MAX",
        ),
        _ => (
            "receptor atomic radius",
            "receptor atomic radius must be positive",
            "receptor atom count must be in 1..=u32::MAX",
        ),
    };
    if radii.is_empty() || u32::try_from(radii.len()).is_err() {
        return Err(EvalError::InvalidInput(empty));
    }
    if radii.iter().any(|r| !r.is_finite()) {
        return Err(EvalError::NonFinite(non_finite));
    }
    if radii.iter().any(|&r| r <= 0.0) {
        return Err(EvalError::InvalidInput(non_positive));
    }
    Ok(radii.iter().copied().fold(0.0, f64::max))
}

impl ReceptorCellList {
    /// First pair, in ascending ligand then receptor order, with
    /// `|ligand - receptor| / (ligand_radius + receptor_radius) < min_distance_ratio`
    /// (strict: equality passes). `receptor_radii` is indexed like the
    /// positions this list was built from. The list cutoff must be at least
    /// [`contact_cutoff`]; a smaller one is an error rather than a silent miss.
    ///
    /// Validation is complete before the search: every ligand coordinate must
    /// be finite and binnable, so an unrepresentable probe is an error even
    /// when an earlier atom would have produced a hit. Cell indices come from
    /// rounded `(x - origin) / cutoff`, so two sites closer than the cutoff can
    /// land more than one cell apart; the search therefore visits +-2 cells,
    /// which stays sound while indices are below `2^40` (rounding error is then
    /// far below one cell). `scratch` is the one candidate buffer reused for
    /// every ligand atom.
    pub fn first_contact(
        &self,
        ligand_positions: &[Vec3],
        ligand_radii: &[f64],
        receptor_radii: &[f64],
        min_distance_ratio: f64,
        scratch: &mut Vec<u32>,
    ) -> Result<Option<ContactPair>, EvalError> {
        scratch.clear();
        for (positions, radii) in [
            (ligand_positions.len(), ligand_radii.len()),
            (self.positions.len(), receptor_radii.len()),
        ] {
            if positions != radii {
                return Err(EvalError::Dimension {
                    expected: positions,
                    actual: radii,
                });
            }
        }
        let required = contact_cutoff(min_distance_ratio, ligand_radii, receptor_radii)?;
        if self.cutoff < required {
            return Err(EvalError::InvalidInput(
                "cell list cutoff does not cover the contact cutoff",
            ));
        }
        for p in ligand_positions {
            if !p.is_finite() {
                return Err(EvalError::NonFinite("ligand coordinates"));
            }
            self.cell_of(*p)?;
        }
        let cutoff_sq = self.cutoff * self.cutoff;
        for (ligand, (&probe, &radius)) in ligand_positions.iter().zip(ligand_radii).enumerate() {
            let c = self.cell_of(probe)?;
            scratch.clear();
            for dx in -2..=2 {
                for dy in -2..=2 {
                    for dz in -2..=2 {
                        if let Some(indices) = self.cells.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) {
                            scratch.extend(indices.iter().copied().filter(|&i| {
                                dist_sq(self.positions[i as usize], probe) < cutoff_sq
                            }));
                        }
                    }
                }
            }
            scratch.sort_unstable();
            for &receptor in scratch.iter() {
                let receptor = receptor as usize;
                let distance = (probe - self.positions[receptor]).norm();
                if !distance.is_finite() {
                    return Err(EvalError::NonFinite("contact distance"));
                }
                if distance / (radius + receptor_radii[receptor]) < min_distance_ratio {
                    scratch.clear();
                    return Ok(Some(ContactPair { ligand, receptor }));
                }
            }
        }
        scratch.clear();
        Ok(None)
    }
}

/// Cutoff for building a cell list that must contain every site the exact
/// `norm() < cutoff` test accepts. `dist_sq < cutoff^2` can differ from
/// `sqrt(dist_sq) < cutoff` by an ULP at the boundary, so the list is widened
/// by a relative `1e-12` and callers re-apply their exact test.
pub(crate) fn conservative_cutoff(cutoff: f64) -> f64 {
    cutoff * (1.0 + 1e-12)
}

fn dist_sq(a: Vec3, b: Vec3) -> f64 {
    let (dx, dy, dz) = (a.x - b.x, a.y - b.y, a.z - b.z);
    dx * dx + dy * dy + dz * dz
}

/// Exact reference: every site with `r < cutoff`, ascending.
pub fn brute_force_neighbors(positions: &[Vec3], probe: Vec3, cutoff: f64) -> Vec<u32> {
    let cutoff_sq = cutoff * cutoff;
    (0..positions.len() as u32)
        .filter(|&i| dist_sq(positions[i as usize], probe) < cutoff_sq)
        .collect()
}

fn canonical_bits(value: f64) -> u64 {
    (value + 0.0).to_bits()
}

/// Order-sensitive FNV-1a fingerprint of the typed receptor sites bound to the
/// scoring profile and cutoff that shape every node value. Site coordinates
/// use the same canonical bits as `GridCacheKey` (`-0.0 == 0.0`); the profile
/// and cutoff are added so a Vina grid is never reused as a Vinardo grid.
/// Detects accidental differences, not adversarial collisions.
pub fn grid_cache_fingerprint(
    sites: &[(Vec3, XsSiteTemplate)],
    profile: ScorerProfileId,
    cutoff_angstrom: f64,
) -> u64 {
    let profile_tag: u64 = match profile {
        ScorerProfileId::Vina => 1,
        ScorerProfileId::Vinardo => 2,
    };
    let header = [
        profile_tag,
        canonical_bits(cutoff_angstrom),
        sites.len() as u64,
    ];
    let body = sites.iter().flat_map(|(p, s)| {
        [
            canonical_bits(p.x),
            canonical_bits(p.y),
            canonical_bits(p.z),
            u64::from(s.xs_type_id),
        ]
    });
    header
        .into_iter()
        .chain(body)
        .flat_map(u64::to_le_bytes)
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift, no dependency.
    fn lcg(state: &mut u64) -> f64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn cell_list_equals_brute_force_including_boundary_pairs() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut pts: Vec<Vec3> = (0..400)
            .map(|_| {
                Vec3::new(
                    lcg(&mut s) * 40.0 - 20.0,
                    lcg(&mut s) * 40.0 - 20.0,
                    lcg(&mut s) * 40.0 - 20.0,
                )
            })
            .collect();
        // Exactly-at-cutoff pair (must be excluded) and a just-inside pair.
        pts.push(Vec3::new(0.0, 0.0, 0.0));
        pts.push(Vec3::new(8.0, 0.0, 0.0));
        pts.push(Vec3::new(0.0, 7.999_999, 0.0));
        for cutoff in [8.0, 5.5] {
            let list = ReceptorCellList::new(&pts, cutoff).unwrap();
            for _ in 0..200 {
                let probe = Vec3::new(
                    lcg(&mut s) * 48.0 - 24.0,
                    lcg(&mut s) * 48.0 - 24.0,
                    lcg(&mut s) * 48.0 - 24.0,
                );
                assert_eq!(
                    list.neighbors(probe).unwrap(),
                    brute_force_neighbors(&pts, probe, cutoff)
                );
            }
            let origin = Vec3::ZERO;
            let got = list.neighbors(origin).unwrap();
            assert!(
                !got.contains(&(pts.len() as u32 - 2)),
                "r == cutoff excluded"
            );
            assert!(got.contains(&(pts.len() as u32 - 1)) == (cutoff > 7.999_999));
        }
    }

    #[test]
    fn neighbors_into_reuses_buffer_and_matches_brute_force_at_boundaries() {
        let cutoff = 8.0;
        let positions = [
            Vec3::new(-20.0, -3.0, 4.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(8.0, 0.0, 0.0), // exactly r == cutoff from the origin
            Vec3::new(7.999999999, 0.0, 0.0),
            Vec3::new(-5.5, -5.5, -5.5),
            Vec3::new(0.0, 0.0, 0.0), // duplicate site, r == 0
        ];
        let list = ReceptorCellList::new(&positions, cutoff).unwrap();
        let mut out = vec![99, 98];
        for probe in positions
            .iter()
            .copied()
            .chain([Vec3::new(-1.0, -2.0, -3.0), Vec3::new(40.0, 0.0, 0.0)])
        {
            list.neighbors_into(probe, &mut out).unwrap();
            assert_eq!(out, brute_force_neighbors(&positions, probe, cutoff));
            assert_eq!(out, list.neighbors(probe).unwrap());
        }
        list.neighbors_into(Vec3::ZERO, &mut out).unwrap();
        assert_eq!(out, [1, 3, 5]);
        assert!(list
            .neighbors_into(Vec3::new(f64::NAN, 0.0, 0.0), &mut out)
            .is_err());
    }

    #[test]
    fn rejects_nonfinite_input_and_unbounded_extent() {
        assert!(ReceptorCellList::new(&[Vec3::new(f64::NAN, 0.0, 0.0)], 8.0).is_err());
        assert!(ReceptorCellList::new(&[Vec3::ZERO], 0.0).is_err());
        let far = [Vec3::ZERO, Vec3::new(1e9, 1e9, 1e9)];
        assert!(ReceptorCellList::new(&far, 8.0).is_err());
    }

    #[test]
    fn fingerprint_is_canonical_and_profile_cutoff_sensitive() {
        let t = |id| XsSiteTemplate::from_type_id(0, id).expect("xs type");
        let a = [(Vec3::new(0.0, 1.0, 2.0), t(0))];
        let neg_zero = [(Vec3::new(-0.0, 1.0, 2.0), t(0))];
        let base = grid_cache_fingerprint(&a, ScorerProfileId::Vina, 8.0);
        assert_eq!(
            base,
            grid_cache_fingerprint(&neg_zero, ScorerProfileId::Vina, 8.0)
        );
        assert_ne!(
            base,
            grid_cache_fingerprint(&a, ScorerProfileId::Vinardo, 8.0)
        );
        assert_ne!(base, grid_cache_fingerprint(&a, ScorerProfileId::Vina, 6.0));
        let b = [(Vec3::new(0.0, 1.0, 2.0), t(1))];
        assert_ne!(base, grid_cache_fingerprint(&b, ScorerProfileId::Vina, 8.0));
    }

    /// Independent oracle: explicit all-pairs scan in ligand-then-receptor order.
    fn all_pairs_first_contact(
        lig: &[Vec3],
        lig_r: &[f64],
        rec: &[Vec3],
        rec_r: &[f64],
        ratio: f64,
    ) -> Option<ContactPair> {
        for (l, (lp, lr)) in lig.iter().zip(lig_r).enumerate() {
            for (r, (rp, rr)) in rec.iter().zip(rec_r).enumerate() {
                let d =
                    ((lp.x - rp.x).powi(2) + (lp.y - rp.y).powi(2) + (lp.z - rp.z).powi(2)).sqrt();
                if d / (lr + rr) < ratio {
                    return Some(ContactPair {
                        ligand: l,
                        receptor: r,
                    });
                }
            }
        }
        None
    }

    fn contact_list(rec: &[Vec3], rec_r: &[f64], lig_r: &[f64], ratio: f64) -> ReceptorCellList {
        ReceptorCellList::new(rec, contact_cutoff(ratio, lig_r, rec_r).unwrap()).unwrap()
    }

    #[test]
    fn first_contact_survives_cell_index_rounding_at_large_coordinates() {
        // Owner counterexample: rounding in (x - origin) / cutoff puts the
        // ligand in cell 8388607 and the relevant receptor in cell 8388609.
        let rec = [
            Vec3::new(-8388608.0, 0.0, 0.0),
            Vec3::new(0.9999999991, 0.0, 0.0),
        ];
        let (rec_r, lig_r) = ([0.49999999999; 2], [0.49999999999]);
        let lig = [Vec3::new(-6e-10, 0.0, 0.0)];
        let list = ReceptorCellList::new(&rec, 1.0).unwrap();
        let (a, b) = (list.cell_of(lig[0]).unwrap(), list.cell_of(rec[1]).unwrap());
        assert_eq!(b[0] - a[0], 2, "premise: cells are two apart");
        assert!(
            !list.neighbors(lig[0]).unwrap().contains(&1),
            "premise: +-1 path misses"
        );
        let mut scratch = Vec::new();
        assert_eq!(
            list.first_contact(&lig, &lig_r, &rec_r, 1.0, &mut scratch),
            Ok(Some(ContactPair {
                ligand: 0,
                receptor: 1
            }))
        );
        assert_eq!(
            all_pairs_first_contact(&lig, &lig_r, &rec, &rec_r, 1.0),
            Some(ContactPair {
                ligand: 0,
                receptor: 1
            })
        );
    }

    #[test]
    fn first_contact_reports_unbinnable_probe_even_after_earlier_hit() {
        let rec = [Vec3::ZERO];
        let list = ReceptorCellList::new(&rec, 3.0).unwrap();
        let lig = [Vec3::new(0.1, 0.0, 0.0), Vec3::new(1e300, 0.0, 0.0)];
        let mut scratch = Vec::new();
        assert!(list
            .first_contact(&lig, &[1.0, 1.0], &[1.0], 0.5, &mut scratch)
            .is_err());
    }

    #[test]
    fn contact_cutoff_is_public_and_validates() {
        assert!(contact_cutoff(0.5, &[1.0], &[1.0]).unwrap() >= 1.0);
        assert!(contact_cutoff(0.5, &[], &[1.0]).is_err());
        assert!(contact_cutoff(0.0, &[1.0], &[1.0]).is_err());
        assert!(contact_cutoff(1.0, &[f64::MAX], &[f64::MAX]).is_err());
    }

    #[test]
    fn first_contact_is_strict_at_equality_and_fails_one_ulp_inside() {
        let rec = [Vec3::new(2.4, 0.0, 0.0)];
        let (rec_r, lig_r) = ([1.5], [1.5]);
        let lig = [Vec3::ZERO];
        let boundary = 2.4_f64 / 3.0;
        let above = f64::from_bits(boundary.to_bits() + 1);
        let mut scratch = vec![7, 8];
        let list = contact_list(&rec, &rec_r, &lig_r, above);
        assert_eq!(
            list.first_contact(&lig, &lig_r, &rec_r, boundary, &mut scratch),
            Ok(None),
            "distance/radius-sum == ratio is allowed"
        );
        assert_eq!(
            list.first_contact(&lig, &lig_r, &rec_r, above, &mut scratch),
            Ok(Some(ContactPair {
                ligand: 0,
                receptor: 0
            }))
        );
    }

    #[test]
    fn first_contact_indexes_nonuniform_radii_and_reports_stable_first_pair() {
        let rec = [
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(0.0, 3.0, 0.0),
            Vec3::new(0.0, 0.0, 3.0),
        ];
        let rec_r = [1.0, 2.5, 2.5];
        let lig = [Vec3::new(50.0, 0.0, 0.0), Vec3::ZERO, Vec3::ZERO];
        let lig_r = [1.0, 0.5, 2.0];
        let ratio = 1.0;
        let list = contact_list(&rec, &rec_r, &lig_r, ratio);
        let mut scratch = Vec::new();
        // Ligand 1 (r=0.5): receptor 0 sum 1.5 -> clear, receptor 1 sum 3.0 -> 3/3 equal
        // clear; ligand 2 (r=2.0) hits receptor 0 first (3/3.0 equal, clear), receptor 1
        // sum 4.5 -> offending. Swapped indexing would flag ligand 1 or receptor 0.
        assert_eq!(
            list.first_contact(&lig, &lig_r, &rec_r, ratio, &mut scratch),
            Ok(Some(ContactPair {
                ligand: 2,
                receptor: 1
            }))
        );
        assert!(scratch.is_empty());
    }

    #[test]
    fn first_contact_matches_all_pairs_oracle_and_validates_inputs() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        for case in 0..60 {
            let rec: Vec<Vec3> = (0..40)
                .map(|_| Vec3::new(lcg(&mut s) * 30.0, lcg(&mut s) * 30.0, lcg(&mut s) * 30.0))
                .collect();
            let rec_r: Vec<f64> = (0..rec.len()).map(|_| 1.0 + lcg(&mut s)).collect();
            let lig: Vec<Vec3> = (0..6)
                .map(|_| {
                    Vec3::new(
                        lcg(&mut s) * 36.0 - 3.0,
                        lcg(&mut s) * 36.0 - 3.0,
                        lcg(&mut s) * 36.0 - 3.0,
                    )
                })
                .collect();
            let lig_r: Vec<f64> = (0..lig.len()).map(|_| 0.8 + lcg(&mut s)).collect();
            let ratio = 0.5 + 0.4 * (case as f64 / 60.0);
            let list = contact_list(&rec, &rec_r, &lig_r, ratio);
            let mut scratch = Vec::new();
            assert_eq!(
                list.first_contact(&lig, &lig_r, &rec_r, ratio, &mut scratch)
                    .unwrap(),
                all_pairs_first_contact(&lig, &lig_r, &rec, &rec_r, ratio),
                "case {case}"
            );
        }

        let rec = [Vec3::ZERO];
        let list = ReceptorCellList::new(&rec, 3.0).unwrap();
        let lig = [Vec3::new(1.0, 0.0, 0.0)];
        let mut scratch = Vec::new();
        let mut call = |lig: &[Vec3], lr: &[f64], rr: &[f64], ratio: f64| {
            list.first_contact(lig, lr, rr, ratio, &mut scratch)
        };
        assert_eq!(call(&lig, &[1.0], &[1.0], 0.5), Ok(None));
        assert!(call(&lig, &[1.0, 1.0], &[1.0], 0.5).is_err());
        assert!(call(&lig, &[1.0], &[], 0.5).is_err());
        assert!(call(&lig, &[0.0], &[1.0], 0.5).is_err());
        assert!(call(&lig, &[1.0], &[-1.0], 0.5).is_err());
        assert!(call(&lig, &[f64::NAN], &[1.0], 0.5).is_err());
        assert!(call(&lig, &[1.0], &[f64::INFINITY], 0.5).is_err());
        assert!(call(&[], &[], &[1.0], 0.5).is_err());
        assert!(call(&[Vec3::new(f64::NAN, 0.0, 0.0)], &[1.0], &[1.0], 0.5).is_err());
        assert!(call(&lig, &[1.0], &[1.0], 0.0).is_err());
        assert!(call(&lig, &[1.0], &[1.0], f64::NAN).is_err());
        // Required cutoff 0.5 * 4.0 * (1 + 1e-12) is covered; 2.0 * 4.0 > 3.0 is not.
        assert!(call(&lig, &[2.0], &[2.0], 2.0).is_err());
        assert!(call(&lig, &[1e200], &[1e200], 1e200).is_err());
        // A finite probe beyond the binning index range is an explicit error.
        assert!(call(&[Vec3::new(1e300, 0.0, 0.0)], &[1.0], &[1.0], 0.5).is_err());
    }
}
