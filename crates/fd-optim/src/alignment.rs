//! Proper-rotation alignment for prepared ensemble coordinates.
use crate::rmsd::{automorphism_rmsd, RmsdError};
use fd_core::Vec3;
/// Optimal superposition of `b` onto `a` by a proper rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alignment {
    pub rmsd: f64,
    /// Row-major rotation `R` with `det R = +1`: `R (b_i - centroid_b) +
    /// centroid_a` approximates `a_i`.
    pub rotation: [[f64; 3]; 3],
}

fn centroid(points: &[Vec3]) -> Vec3 {
    let mut sum = Vec3::ZERO;
    for p in points {
        sum = sum + *p;
    }
    sum * (1.0 / points.len() as f64)
}

/// Eigen-decomposition of a symmetric 4x4 matrix by cyclic Jacobi sweeps;
/// returns the eigenvector of the largest eigenvalue and that eigenvalue.
#[allow(clippy::needless_range_loop)] // Jacobi rotations update symmetric matrix entries by index.
fn largest_eigenpair(mut m: [[f64; 4]; 4]) -> ([f64; 4], f64) {
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..64 {
        let mut off = 0.0;
        for i in 0..4 {
            for j in i + 1..4 {
                off += m[i][j] * m[i][j];
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..3 {
            for q in p + 1..4 {
                if m[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let (mkp, mkq) = (m[k][p], m[k][q]);
                    m[k][p] = c * mkp - s * mkq;
                    m[k][q] = s * mkp + c * mkq;
                }
                for k in 0..4 {
                    let (mpk, mqk) = (m[p][k], m[q][k]);
                    m[p][k] = c * mpk - s * mqk;
                    m[q][k] = s * mpk + c * mqk;
                }
                for row in v.iter_mut() {
                    let (vp, vq) = (row[p], row[q]);
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
    }
    let mut best = 0;
    for i in 1..4 {
        if m[i][i] > m[best][best] {
            best = i;
        }
    }
    (
        [v[0][best], v[1][best], v[2][best], v[3][best]],
        m[best][best],
    )
}

/// Kabsch/Horn superposition of `b` onto `a`. The rotation comes from a unit
/// quaternion, so it is always proper (`det = +1`): a mirror image is **not**
/// superposed onto its enantiomer, and a chiral pair has a non-zero RMSD.
pub fn kabsch_align(a: &[Vec3], b: &[Vec3]) -> Result<Alignment, RmsdError> {
    if a.is_empty() {
        return Err(RmsdError::EmptyCoordinates);
    }
    if a.len() != b.len() {
        return Err(RmsdError::LengthMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    if !a.iter().chain(b).all(|p| p.is_finite()) {
        return Err(RmsdError::NonFiniteCoordinates);
    }
    let (ca, cb) = (centroid(a), centroid(b));
    // Cross-covariance S = sum (b - cb)(a - ca)^T and the squared norms.
    let mut s = [[0.0; 3]; 3];
    for (pa, pb) in a.iter().zip(b) {
        let (x, y) = (*pb - cb, *pa - ca);
        let (xv, yv) = ([x.x, x.y, x.z], [y.x, y.y, y.z]);
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += xv[i] * yv[j];
            }
        }
    }
    let n = [
        [
            s[0][0] + s[1][1] + s[2][2],
            s[1][2] - s[2][1],
            s[2][0] - s[0][2],
            s[0][1] - s[1][0],
        ],
        [
            s[1][2] - s[2][1],
            s[0][0] - s[1][1] - s[2][2],
            s[0][1] + s[1][0],
            s[2][0] + s[0][2],
        ],
        [
            s[2][0] - s[0][2],
            s[0][1] + s[1][0],
            -s[0][0] + s[1][1] - s[2][2],
            s[1][2] + s[2][1],
        ],
        [
            s[0][1] - s[1][0],
            s[2][0] + s[0][2],
            s[1][2] + s[2][1],
            -s[0][0] - s[1][1] + s[2][2],
        ],
    ];
    let (q, _) = largest_eigenpair(n);
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let (w, x, y, z) = (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm);
    let rotation = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    // The Horn bound can undershoot zero by roundoff; the geometric value is
    // recomputed from the rotation for a numerically honest RMSD.
    let mut sum_sq = 0.0;
    for (pa, pb) in a.iter().zip(b) {
        let v = *pb - cb;
        let r = Vec3::new(
            rotation[0][0] * v.x + rotation[0][1] * v.y + rotation[0][2] * v.z,
            rotation[1][0] * v.x + rotation[1][1] * v.y + rotation[1][2] * v.z,
            rotation[2][0] * v.x + rotation[2][1] * v.y + rotation[2][2] * v.z,
        );
        sum_sq += (*pa - ca - r).norm_sq();
    }
    let rmsd = (sum_sq / a.len() as f64).sqrt();
    if !rmsd.is_finite() {
        return Err(RmsdError::NonFiniteCoordinates);
    }
    Ok(Alignment { rmsd, rotation })
}

/// Aligned RMSD by a proper rotation, atom `i` of `a` against atom `i` of `b`.
pub fn aligned_rmsd(a: &[Vec3], b: &[Vec3]) -> Result<f64, RmsdError> {
    Ok(kabsch_align(a, b)?.rmsd)
}

/// Minimum over `permutations` (graph automorphisms: `b[perm[i]]` pairs with
/// `a[i]`) of the proper-rotation aligned RMSD. Each permutation is validated as
/// a bijection.
pub fn symmetry_aligned_rmsd(
    a: &[Vec3],
    b: &[Vec3],
    permutations: &[Vec<usize>],
) -> Result<f64, RmsdError> {
    if permutations.is_empty() {
        return Err(RmsdError::EmptyAutomorphisms);
    }
    // Reuse the receptor-frame routine's permutation validation (it checks
    // lengths, bijections and finiteness) before aligning.
    automorphism_rmsd(a, b, permutations)?;
    let mut best = f64::INFINITY;
    for perm in permutations {
        let permuted: Vec<Vec3> = perm.iter().map(|&j| b[j]).collect();
        best = best.min(kabsch_align(a, &permuted)?.rmsd);
    }
    Ok(best)
}
