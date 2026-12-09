use super::{DistanceBounds, Error};
use fd_core::Vec3;

pub(super) fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn random(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    (mix(*state) >> 11) as f64 / ((1u64 << 53) as f64)
}

// Cyclic symmetric Jacobi rotations. V stores eigenvectors in columns.
// The sweep limit bounds work even if rounding prevents convergence.
fn jacobi(mut a: Vec<f64>, n: usize) -> Result<(Vec<f64>, Vec<f64>), Error> {
    if a.iter().any(|v| !v.is_finite()) {
        return Err(Error::Geometry("nonfinite metric matrix"));
    }
    let scale = a.iter().map(|v| v.abs()).fold(0.0, f64::max);
    if scale > 0.0 {
        for v in &mut a {
            *v /= scale;
        }
    }
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..40 {
        let mut converged = true;
        for p in 0..n {
            for q in p + 1..n {
                let off = a[p * n + q];
                if off.abs() < 1e-13 {
                    continue;
                }
                converged = false;
                let tau = (a[q * n + q] - a[p * n + p]) / (2.0 * off);
                let t = tau.signum() / (tau.abs() + tau.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                a[p * n + p] -= t * off;
                a[q * n + q] += t * off;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for k in 0..n {
                    if k != p && k != q {
                        let (x, y) = (a[k * n + p], a[k * n + q]);
                        a[k * n + p] = c * x - s * y;
                        a[p * n + k] = a[k * n + p];
                        a[k * n + q] = s * x + c * y;
                        a[q * n + k] = a[k * n + q];
                    }
                    let (x, y) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * x - s * y;
                    v[k * n + q] = s * x + c * y;
                }
            }
        }
        if converged {
            let values: Vec<_> = (0..n).map(|i| a[i * n + i] * scale).collect();
            if values.iter().all(|x| x.is_finite()) {
                return Ok((values, v));
            }
            break;
        }
    }
    Err(Error::Geometry("Jacobi metric decomposition failed"))
}

pub(super) fn initial(b: &DistanceBounds, mut seed: u64) -> Result<Vec<Vec3>, Error> {
    let n = b.n;
    let mut gram = vec![0.0; n * n];
    let mut row = vec![0.0; n];
    for i in 0..n {
        for j in 0..i {
            let k = i * n + j;
            let d = b.lower[k] + random(&mut seed) * (b.upper[k] - b.lower[k]);
            gram[k] = d * d;
            gram[j * n + i] = gram[k];
            row[i] += gram[k];
            row[j] += gram[k];
        }
    }
    for r in &mut row {
        *r /= n as f64;
    }
    let mean = row.iter().sum::<f64>() / n as f64;
    for i in 0..n {
        for j in 0..n {
            gram[i * n + j] = -0.5 * (gram[i * n + j] - row[i] - row[j] + mean);
        }
    }
    let (values, v) = jacobi(gram, n)?;
    let mut indices: Vec<_> = (0..n).collect();
    indices.sort_by(|&i, &j| values[j].total_cmp(&values[i]));
    if values[indices[0]] <= 1e-12 {
        return Err(Error::Geometry("zero positive metric dimensions"));
    }
    Ok((0..n)
        .map(|i| {
            let mut axis = [0.0; 3];
            for (out, &k) in axis.iter_mut().zip(&indices) {
                if values[k] > 1e-12 {
                    *out = v[i * n + k] * values[k].sqrt();
                }
            }
            Vec3::new(axis[0], axis[1], axis[2])
        })
        .collect())
}

/// Minimum atom-order RMSD under translation and proper rotation (Horn unit
/// quaternion). A reflected chiral structure remains distinguishable.
pub fn aligned_rmsd(a: &[Vec3], b: &[Vec3]) -> Result<f64, Error> {
    if a.is_empty() || a.len() != b.len() || a.len() > super::MAX_DG_ATOMS {
        return Err(Error::Geometry("invalid alignment coordinate counts"));
    }
    let center =
        |p: &[Vec3]| p.iter().copied().fold(Vec3::ZERO, |s, x| s + x) * (1.0 / p.len() as f64);
    let (ca, cb) = (center(a), center(b));
    let mut h = [[0.0; 3]; 3];
    for (&x, &y) in a.iter().zip(b) {
        let (u, v) = (x - ca, y - cb);
        for (row, s) in h.iter_mut().zip([u.x, u.y, u.z]) {
            for (entry, t) in row.iter_mut().zip([v.x, v.y, v.z]) {
                *entry += s * t;
            }
        }
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = h;
    let k = vec![
        xx + yy + zz,
        yz - zy,
        zx - xz,
        xy - yx,
        yz - zy,
        xx - yy - zz,
        xy + yx,
        xz + zx,
        zx - xz,
        xy + yx,
        yy - xx - zz,
        yz + zy,
        xy - yx,
        xz + zx,
        yz + zy,
        zz - xx - yy,
    ];
    let (values, v) = jacobi(k, 4)?;
    let best = (0..4)
        .max_by(|&i, &j| values[i].total_cmp(&values[j]))
        .unwrap();
    let w = v[best];
    let axis = Vec3::new(v[4 + best], v[8 + best], v[12 + best]);
    let mut ss = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        let u = x - ca;
        let rotated = u + (axis.cross(u) * w + axis.cross(axis.cross(u))) * 2.0;
        ss += (rotated - (y - cb)).norm_sq();
    }
    if !ss.is_finite() {
        return Err(Error::Geometry("nonfinite alignment"));
    }
    Ok((ss / a.len() as f64).sqrt())
}
