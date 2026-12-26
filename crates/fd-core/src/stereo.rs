//! Geometry and parity shared by preparation and stereo-aware RMSD.

use crate::Vec3;

/// Sign of the bijection from `mapped` onto `target` for up to four distinct
/// neighbors. Returns `None` for a non-permutation or unsupported arity.
pub fn induced_permutation_sign(mapped: &[usize], target: &[usize]) -> Option<i8> {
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

/// Scalar triple product (six times signed volume, Å³). Use the center as
/// origin for three ordered neighbors or the first neighbor for four.
/// A missing coordinate or inconsistent neighbor count is not a planar center.
pub fn signed_tetra_volume(
    coords: &[Vec3],
    center: usize,
    neighbors: &[usize],
    implicit_h: bool,
) -> Option<f64> {
    let (origin, a, b, c) = match (implicit_h, neighbors) {
        (true, &[a, b, c]) => (center, a, b, c),
        (false, &[first, a, b, c]) => (first, a, b, c),
        _ => return None,
    };
    let p = *coords.get(origin)?;
    let v0 = *coords.get(a)? - p;
    let v1 = *coords.get(b)? - p;
    let v2 = *coords.get(c)? - p;
    Some(v0.dot(v1.cross(v2)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbor_order_controls_both_parity_and_signed_volume() {
        let coords = [
            Vec3::ZERO,
            Vec3::new(1., 0., 0.),
            Vec3::new(0., 2., 0.),
            Vec3::new(0., 0., 3.),
        ];
        for (order, sign) in [([1, 2, 3], 1), ([3, 1, 2], 1), ([2, 1, 3], -1)] {
            assert_eq!(induced_permutation_sign(&order, &[1, 2, 3]), Some(sign));
            let volume = Some(f64::from(sign) * 6.0);
            assert_eq!(signed_tetra_volume(&coords, 0, &order, true), volume);
            let [a, b, c] = order;
            assert_eq!(
                signed_tetra_volume(&coords, 3, &[0, a, b, c], false),
                volume
            );
        }
        assert_eq!(signed_tetra_volume(&coords, 0, &[1, 2, 3], false), None);
        assert_eq!(signed_tetra_volume(&coords, 0, &[1, 2, 4], true), None);
        assert_eq!(induced_permutation_sign(&[1, 1, 2], &[1, 2, 3]), None);
        assert_eq!(induced_permutation_sign(&[1; 5], &[1; 5]), None);
    }
}
