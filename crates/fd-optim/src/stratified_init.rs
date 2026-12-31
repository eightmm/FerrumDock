//! Opt-in deterministic low-discrepancy pose initialization (Halton sequence).
//!
//! Dimensions `0..3` map to the translation inside the search box, `3..6` to a
//! Haar-uniform orientation through Shoemake's `(u1, u2, u3)` quaternion map,
//! and `6..` to one torsion each in `[-pi, pi)`. Nothing here is used by the
//! default `mc_search`, `lga` or `csa` initialization, which keep their PCG64
//! draws; callers pick starts explicitly.
use crate::mc_search::{SearchBoxBounds, SearchError, SplitMix64};
use fd_core::{Pose, UnitQuaternion, Vec3};
use std::f64::consts::{PI, TAU};

/// One prime base per dimension, so at most this many dimensions (6 + torsions).
const PRIMES: [u64; 64] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307,
    311,
];

/// Largest number of dimensions (`6 + active torsions`) the sampler supports.
pub const MAX_DIMENSIONS: usize = PRIMES.len();

/// Van der Corput radical inverse of `index` in `base`, in `[0, 1)`. When
/// `digits` is given, digit `d >= 1` is replaced by `digits[d]` (digit 0 stays
/// 0, so the expansion remains finite).
pub fn radical_inverse(mut index: u64, base: u64, digits: Option<&[u16]>) -> f64 {
    let inv_base = 1.0 / base as f64;
    let mut scale = inv_base;
    let mut value = 0.0;
    while index > 0 {
        let digit = (index % base) as usize;
        let mapped = digits.map_or(digit as f64, |p| f64::from(p[digit]));
        value += mapped * scale;
        index /= base;
        scale *= inv_base;
    }
    // Rounding at extreme indices must not reach 1.0.
    value.min(f64::from_bits(1.0_f64.to_bits() - 1))
}

/// Deterministic Halton pose generator. Pose `i` depends only on the box, the
/// torsion count, the optional scramble seed and `i`.
#[derive(Clone, Debug, PartialEq)]
pub struct HaltonPoseSampler {
    bounds: SearchBoxBounds,
    torsions: usize,
    /// Per-dimension digit permutations; `None` for the plain sequence.
    permutations: Option<Vec<Vec<u16>>>,
}

impl HaltonPoseSampler {
    /// Plain Halton sequence. High bases correlate for small point counts; use
    /// [`Self::scrambled`] for ligands with many torsions.
    pub fn new(bounds: SearchBoxBounds, torsions: usize) -> Result<Self, SearchError> {
        bounds.validate()?;
        if torsions > MAX_DIMENSIONS - 6 {
            return Err(SearchError::InvalidConfig(
                "low-discrepancy sampler supports at most 58 active torsions",
            ));
        }
        Ok(Self {
            bounds,
            torsions,
            permutations: None,
        })
    }

    /// Halton sequence with a seeded digit permutation per base (a
    /// deterministic randomized variant that breaks high-base correlation).
    pub fn scrambled(
        bounds: SearchBoxBounds,
        torsions: usize,
        seed: u64,
    ) -> Result<Self, SearchError> {
        let mut sampler = Self::new(bounds, torsions)?;
        let mut mixer = SplitMix64::new(seed);
        let permutations = PRIMES[..6 + torsions]
            .iter()
            .map(|&base| {
                let mut digits: Vec<u16> = (0..base as u16).collect();
                for i in (2..digits.len()).rev() {
                    // Fisher-Yates over digits 1..base; digit 0 stays fixed.
                    let j = 1 + (mixer.next_u64() % i as u64) as usize;
                    digits.swap(i, j);
                }
                digits
            })
            .collect();
        sampler.permutations = Some(permutations);
        Ok(sampler)
    }

    pub fn dimensions(&self) -> usize {
        6 + self.torsions
    }

    #[inline(always)]
    fn coordinate(&self, index: u64, d: usize) -> f64 {
        let digits = self.permutations.as_ref().map(|p| p[d].as_slice());
        radical_inverse(index, PRIMES[d], digits)
    }

    /// Unit-cube point `index` (`index >= 1` avoids the all-zero corner).
    pub fn unit_point(&self, index: u64) -> Vec<f64> {
        (0..self.dimensions())
            .map(|d| self.coordinate(index, d))
            .collect()
    }

    /// Pose number `index` of the sequence. Translations lie inside the box,
    /// orientations are unit quaternions and torsions lie in `[-pi, pi)`.
    pub fn pose(&self, index: u64) -> Result<Pose, SearchError> {
        // Keep the rigid coordinates on the stack and write angles directly
        // into the pose. No intermediate unit-cube allocation per chain.
        let u: [f64; 6] = std::array::from_fn(|d| self.coordinate(index, d));
        let (lo, hi) = (self.bounds.min_corner(), self.bounds.max_corner());
        let clamp = |v: f64, a: f64, b: f64| (a + (b - a) * v).clamp(a, b);
        let translation = Vec3::new(
            clamp(u[0], lo.x, hi.x),
            clamp(u[1], lo.y, hi.y),
            clamp(u[2], lo.z, hi.z),
        );
        let (s1, s2, s3) = (u[3], TAU * u[4], TAU * u[5]);
        let (r1, r2) = ((1.0 - s1).sqrt(), s1.sqrt());
        let orientation = UnitQuaternion::new_normalized(
            r2 * s3.cos(),
            r1 * s2.sin(),
            r1 * s2.cos(),
            r2 * s3.sin(),
        )?;
        let torsions = (6..self.dimensions())
            .map(|d| -PI + TAU * self.coordinate(index, d))
            .collect();
        Ok(Pose {
            translation,
            orientation,
            torsions,
        })
    }

    /// Poses `first_index .. first_index + count` (`first_index >= 1`
    /// recommended); disjoint index ranges give disjoint start batches.
    pub fn poses(&self, first_index: u64, count: usize) -> Result<Vec<Pose>, SearchError> {
        let Some(extra) = (count as u64).checked_sub(1) else {
            return Ok(Vec::new());
        };
        let last = first_index
            .checked_add(extra)
            .ok_or(SearchError::InvalidConfig("pose index range overflows u64"))?;
        (first_index..=last).map(|index| self.pose(index)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mc_search::Pcg64;

    fn bounds() -> SearchBoxBounds {
        SearchBoxBounds::new(Vec3::new(3.0, -2.0, 5.0), Vec3::new(20.0, 12.0, 16.0)).unwrap()
    }

    /// Warnock's closed form for the squared L2 star discrepancy.
    fn l2_star_discrepancy_sq(points: &[Vec<f64>]) -> f64 {
        let n = points.len() as f64;
        let d = points[0].len() as i32;
        let single: f64 = points
            .iter()
            .map(|p| p.iter().map(|x| (1.0 - x * x) / 2.0).product::<f64>())
            .sum();
        let mut pair = 0.0;
        for p in points {
            for q in points {
                pair += p
                    .iter()
                    .zip(q)
                    .map(|(a, b)| 1.0 - a.max(*b))
                    .product::<f64>();
            }
        }
        3f64.powi(-d) - 2.0 / n * single + pair / (n * n)
    }

    fn min_pairwise(points: &[Vec<f64>]) -> f64 {
        let mut best = f64::INFINITY;
        for (i, p) in points.iter().enumerate() {
            for q in &points[..i] {
                let d: f64 = p.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
                best = best.min(d.sqrt());
            }
        }
        best
    }

    fn random_points(seed: u64, n: usize, dims: usize) -> Vec<Vec<f64>> {
        let mut rng = Pcg64::from_splitmix(seed, 99);
        (0..n)
            .map(|_| (0..dims).map(|_| rng.next_f64_unit()).collect())
            .collect()
    }

    #[test]
    fn radical_inverse_matches_known_values() {
        assert_eq!(radical_inverse(1, 2, None), 0.5);
        assert_eq!(radical_inverse(2, 2, None), 0.25);
        assert_eq!(radical_inverse(3, 2, None), 0.75);
        assert!((radical_inverse(5, 3, None) - (2.0 / 3.0 + 1.0 / 9.0)).abs() < 1e-15);
        assert_eq!(radical_inverse(0, 7, None), 0.0);
    }

    #[test]
    fn sequences_are_reproducible_and_seeds_differ() {
        let a = HaltonPoseSampler::new(bounds(), 4).unwrap();
        let b = HaltonPoseSampler::new(bounds(), 4).unwrap();
        assert_eq!(a.poses(1, 32).unwrap(), b.poses(1, 32).unwrap());
        let s1 = HaltonPoseSampler::scrambled(bounds(), 4, 7).unwrap();
        let s2 = HaltonPoseSampler::scrambled(bounds(), 4, 7).unwrap();
        let s3 = HaltonPoseSampler::scrambled(bounds(), 4, 8).unwrap();
        assert_eq!(s1.poses(1, 32).unwrap(), s2.poses(1, 32).unwrap());
        assert_ne!(s1.poses(1, 32).unwrap(), s3.poses(1, 32).unwrap());
        // An index offset continues the same sequence.
        let all = a.poses(1, 20).unwrap();
        assert_eq!(a.poses(11, 10).unwrap(), all[10..]);
    }

    #[test]
    fn pose_matches_unit_cube_at_dimension_and_index_boundaries() {
        for n in [0, 1, 8, MAX_DIMENSIONS - 6] {
            for sampler in [
                HaltonPoseSampler::new(bounds(), n).unwrap(),
                HaltonPoseSampler::scrambled(bounds(), n, 42).unwrap(),
            ] {
                for i in [0, 1, 31, 1024, u64::MAX] {
                    let u = sampler.unit_point(i);
                    let p = sampler.pose(i).unwrap();
                    let lo = sampler.bounds.min_corner();
                    let hi = sampler.bounds.max_corner();
                    for (x, a, b, v) in [
                        (p.translation.x, lo.x, hi.x, u[0]),
                        (p.translation.y, lo.y, hi.y, u[1]),
                        (p.translation.z, lo.z, hi.z, u[2]),
                    ] {
                        assert_eq!(x.to_bits(), (a + (b - a) * v).clamp(a, b).to_bits());
                    }
                    let (r, s) = ((1. - u[3]).sqrt(), u[3].sqrt());
                    let (a, b) = (TAU * u[4], TAU * u[5]);
                    assert_eq!(
                        p.orientation,
                        UnitQuaternion::new_normalized(
                            s * b.cos(),
                            r * a.sin(),
                            r * a.cos(),
                            s * b.sin()
                        )
                        .unwrap()
                    );
                    assert_eq!(p.torsions.len(), n);
                    for (&v, &angle) in u[6..].iter().zip(&p.torsions) {
                        assert_eq!(angle.to_bits(), (-PI + TAU * v).to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn poses_are_valid_inside_the_box() {
        let (lo, hi) = (bounds().min_corner(), bounds().max_corner());
        for sampler in [
            HaltonPoseSampler::new(bounds(), 12).unwrap(),
            HaltonPoseSampler::scrambled(bounds(), 12, 3).unwrap(),
        ] {
            for pose in sampler.poses(1, 500).unwrap() {
                pose.validate().unwrap();
                let t = pose.translation;
                assert!(t.x >= lo.x && t.x <= hi.x);
                assert!(t.y >= lo.y && t.y <= hi.y);
                assert!(t.z >= lo.z && t.z <= hi.z);
                let q = pose.orientation.as_array();
                let norm = q.iter().map(|c| c * c).sum::<f64>().sqrt();
                assert!((norm - 1.0).abs() < 1e-12);
                assert!(pose.torsions.len() == 12);
                assert!(pose.torsions.iter().all(|&a| (-PI..PI).contains(&a)));
            }
        }
    }

    #[test]
    fn orientations_cover_so3_evenly() {
        // Haar measure: the rotation angle satisfies E[cos(theta)] = -1/2
        // (the trace of a Haar rotation has mean zero).
        let sampler = HaltonPoseSampler::new(bounds(), 0).unwrap();
        let poses = sampler.poses(1, 4096).unwrap();
        let n = poses.len() as f64;
        let cos_theta: f64 = poses
            .iter()
            .map(|p| 2.0 * p.orientation.w() * p.orientation.w() - 1.0)
            .sum::<f64>()
            / n;
        assert!((cos_theta + 0.5).abs() < 0.02, "{cos_theta}");
    }

    #[test]
    fn coverage_beats_pseudorandom_draws() {
        for dims in [3usize, 6] {
            for n in [8usize, 16, 32, 64] {
                for scrambled in [false, true] {
                    let sampler = if scrambled {
                        HaltonPoseSampler::scrambled(bounds(), dims - 3, 5).unwrap()
                    } else {
                        HaltonPoseSampler::new(bounds(), dims - 3).unwrap()
                    };
                    let halton: Vec<Vec<f64>> = (1..=n as u64)
                        .map(|i| sampler.unit_point(i)[..dims].to_vec())
                        .collect();
                    let seeds = 40;
                    let (mut disc, mut gap) = (0.0, 0.0);
                    for seed in 0..seeds {
                        let random = random_points(seed, n, dims);
                        disc += l2_star_discrepancy_sq(&random);
                        gap += min_pairwise(&random);
                    }
                    let (disc, gap) = (disc / seeds as f64, gap / seeds as f64);
                    let (hd, hg) = (l2_star_discrepancy_sq(&halton), min_pairwise(&halton));
                    println!("dims={dims} n={n} scrambled={scrambled} D2 halton={hd:.3e} random={disc:.3e} min-gap halton={hg:.3} random={gap:.3}");
                    // Plain Halton only wins in 6D once n is large; the
                    // scrambled variant wins at every size tested.
                    if dims == 3 || scrambled || n >= 64 {
                        assert!(hd < disc, "dims={dims} n={n} scrambled={scrambled}");
                    }
                }
            }
        }
    }

    #[test]
    fn scrambled_sampler_supports_every_prime_base() {
        // Bases above 255 need digit permutations wider than u8.
        let sampler = HaltonPoseSampler::scrambled(bounds(), 58, 1).unwrap();
        let poses = sampler.poses(1, 8).unwrap();
        assert_eq!(poses.len(), 8);
        for pose in &poses {
            pose.validate().unwrap();
            assert_eq!(pose.torsions.len(), 58);
        }
        for torsions in [49, 50, 58] {
            let sampler = HaltonPoseSampler::scrambled(bounds(), torsions, 9).unwrap();
            assert!(sampler.unit_point(1).iter().all(|v| (0.0..1.0).contains(v)));
        }
    }

    #[test]
    fn extreme_indices_stay_inside_the_half_open_ranges() {
        let sampler = HaltonPoseSampler::new(bounds(), 3).unwrap();
        for index in [(1u64 << 54) - 1, (1 << 53) - 1, u64::MAX] {
            assert!(sampler
                .unit_point(index)
                .iter()
                .all(|v| (0.0..1.0).contains(v)));
            let pose = sampler.pose(index).unwrap();
            assert!(pose.torsions.iter().all(|&a| (-PI..PI).contains(&a)));
        }
        assert!(radical_inverse(u64::MAX, 2, None) < 1.0);
        assert!(sampler.poses(u64::MAX, 2).is_err());
        assert!(sampler.poses(u64::MAX - 1, 2).is_ok());
    }

    #[test]
    fn rejects_unsupported_sizes() {
        assert!(HaltonPoseSampler::new(bounds(), usize::MAX).is_err());
        assert!(HaltonPoseSampler::scrambled(bounds(), usize::MAX, 1).is_err());
        assert!(HaltonPoseSampler::new(bounds(), 58).is_ok());
        assert!(HaltonPoseSampler::new(bounds(), 59).is_err());
        assert!(HaltonPoseSampler::scrambled(bounds(), 59, 1).is_err());
    }
}
