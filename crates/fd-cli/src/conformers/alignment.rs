//! Least-squares alignment for isolated conformers. Maximizing over unit
//! quaternions restricts the alignment to proper rotations (Horn's method).
use fd_core::Vec3;

/// Both inputs are finite, nonempty heavy-atom coordinates in the same
/// preparation, and `perm` is a checked automorphism from the docking runtime.
pub(super) fn proper_rmsd(a: &[Vec3], b: &[Vec3], perm: &[usize]) -> f64 {
    let n = a.len() as f64;
    let centroid = |p: &[Vec3]| p.iter().copied().fold(Vec3::ZERO, |s, v| s + v) * (1.0 / n);
    let ca = centroid(a);
    let cb = centroid(b);
    let mut cross = [[0.0; 3]; 3];
    let mut norm = 0.0;
    for (&pa, &j) in a.iter().zip(perm) {
        let x = pa - ca;
        let y = b[j] - cb;
        norm += x.norm_sq() + y.norm_sq();
        for (row, vx) in cross.iter_mut().zip([x.x, x.y, x.z]) {
            for (cell, vy) in row.iter_mut().zip([y.x, y.y, y.z]) {
                *cell += vx * vy;
            }
        }
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = cross;
    let matrix = [
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, xz + zx],
        [zx - xz, xy + yx, yy - xx - zz, yz + zy],
        [xy - yx, xz + zx, yz + zy, zz - xx - yy],
    ];
    ((norm - 2.0 * max_eigenvalue(matrix)).max(0.0) / n).sqrt()
}

fn max_eigenvalue(mut m: [[f64; 4]; 4]) -> f64 {
    // Cyclic Jacobi diagonalization also handles planar, collinear and
    // repeated coordinates. Power iteration can select a negative eigenvalue
    // of larger magnitude or fail for the wrong starting eigenvector.
    for _ in 0..16 {
        let mut changed = false;
        for p in 0..3 {
            for q in p + 1..4 {
                let off = m[p][q];
                if off.abs() <= f64::EPSILON * (m[p][p].abs() + m[q][q].abs()) {
                    continue;
                }
                let tau = (m[q][q] - m[p][p]) / (2.0 * off);
                let t = tau.signum() / (tau.abs() + tau.hypot(1.0));
                let cosine = 1.0 / t.hypot(1.0);
                let sine = t * cosine;
                for k in 0..4 {
                    if k == p || k == q {
                        continue;
                    }
                    let a = m[k][p];
                    let b = m[k][q];
                    m[k][p] = cosine * a - sine * b;
                    m[p][k] = m[k][p];
                    m[k][q] = sine * a + cosine * b;
                    m[q][k] = m[k][q];
                }
                m[p][p] -= t * off;
                m[q][q] += t * off;
                m[p][q] = 0.0;
                m[q][p] = 0.0;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (0..4).map(|k| m[k][k]).fold(f64::NEG_INFINITY, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_translation_reflection_permutation_and_degeneracy() {
        let p = [
            Vec3::new(1., 1., 1.),
            Vec3::new(1., -1., -1.),
            Vec3::new(-1., 1., -1.),
            Vec3::new(-1., -1., 1.),
        ];
        let identity = [0, 1, 2, 3];
        let moved: Vec<_> = p
            .iter()
            .map(|v| Vec3::new(5. - v.y, 2. + v.x, -4. + v.z))
            .collect();
        assert!(proper_rmsd(&p, &moved, &identity) < 1e-7);
        let mirror: Vec<_> = p.iter().map(|v| Vec3::new(-v.x, v.y, v.z)).collect();
        assert!((proper_rmsd(&p, &mirror, &identity) - 2.).abs() < 1e-12);
        assert!(proper_rmsd(&p, &mirror, &[1, 0, 2, 3]) < 1e-7);
        let line = [Vec3::ZERO, Vec3::new(2., 0., 0.)];
        let longer = [Vec3::new(1., -1., 1.), Vec3::new(1., 3., 1.)];
        assert!((proper_rmsd(&line, &longer, &[0, 1]) - 1.).abs() < 1e-12);
        assert_eq!(proper_rmsd(&p[..1], &mirror[..1], &[0]), 0.);
    }
}
