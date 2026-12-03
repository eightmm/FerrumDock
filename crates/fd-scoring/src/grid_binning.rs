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
}
