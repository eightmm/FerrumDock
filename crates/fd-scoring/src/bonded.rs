//! Generic parameter-supplied harmonic bond-stretch and angle-bend analytics.
//!
//! FP64 energies and exact Cartesian gradients `dE/dx` (kcal/mol per angstrom)
//! for `E = k/2 (r - r0)^2` and `E = k/2 (theta - theta0)^2`. Every parameter
//! is the caller's: this module has no atom typing, parameter table or
//! topology, and is **not** UFF or MMFF. Singular geometry (coincident atoms,
//! a linear angle) is an error, never a clamp.

use fd_core::{EvalError, Vec3};

/// Distances below this (angstrom) are coincident atoms.
pub const SINGULAR_DISTANCE: f64 = 1e-8;
/// `sin(theta)` below this is a linear angle whose gradient is singular.
pub const LINEAR_SIN: f64 = 1e-6;

/// Energy and gradient with respect to atom `a`; atom `b` has `-grad_a`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondEvaluation {
    pub energy: f64,
    pub grad_a: Vec3,
}

/// Energy and gradients with respect to the end atoms `a` and `c`; the vertex
/// has `-(grad_a + grad_c)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleEvaluation {
    pub energy: f64,
    pub grad_a: Vec3,
    pub grad_c: Vec3,
}

impl AngleEvaluation {
    pub fn grad_vertex(&self) -> Vec3 {
        -(self.grad_a + self.grad_c)
    }
}

fn positive(value: f64, what: &'static str) -> Result<(), EvalError> {
    if !value.is_finite() {
        Err(EvalError::NonFinite(what))
    } else if value <= 0.0 {
        Err(EvalError::InvalidInput(what))
    } else {
        Ok(())
    }
}

/// Harmonic stretch between `a` and `b`: `r0` in angstrom (finite, positive),
/// `k` in kcal/(mol angstrom^2) (finite, positive).
pub fn bond_stretch(a: Vec3, b: Vec3, r0: f64, k: f64) -> Result<BondEvaluation, EvalError> {
    positive(r0, "bond r0")?;
    positive(k, "bond k")?;
    if !(a.is_finite() && b.is_finite()) {
        return Err(EvalError::NonFinite("bond coordinates"));
    }
    let d = a - b;
    let r = d.norm();
    if !r.is_finite() {
        return Err(EvalError::NonFinite("bond distance"));
    }
    if r < SINGULAR_DISTANCE {
        return Err(EvalError::SingularGeometry("coincident bonded atoms"));
    }
    let out = BondEvaluation {
        energy: 0.5 * k * (r - r0) * (r - r0),
        grad_a: d * (k * (r - r0) / r),
    };
    // Finite inputs can still overflow the energy or gradient.
    if !(out.energy.is_finite() && out.grad_a.is_finite()) {
        return Err(EvalError::NonFinite("bond result"));
    }
    Ok(out)
}

/// Harmonic bend at vertex `b` of `a-b-c`: `theta0` in radians within
/// `(0, pi)`, `k` in kcal/(mol rad^2) (finite, positive).
pub fn angle_bend(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    theta0: f64,
    k: f64,
) -> Result<AngleEvaluation, EvalError> {
    positive(k, "angle k")?;
    if !theta0.is_finite() {
        return Err(EvalError::NonFinite("angle theta0"));
    }
    if !(theta0 > 0.0 && theta0 < std::f64::consts::PI) {
        return Err(EvalError::InvalidInput("angle theta0 must be in (0, pi)"));
    }
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return Err(EvalError::NonFinite("angle coordinates"));
    }
    let (u, w) = (a - b, c - b);
    let (nu, nw) = (u.norm(), w.norm());
    if !(nu.is_finite() && nw.is_finite()) {
        return Err(EvalError::NonFinite("angle arm length"));
    }
    if nu < SINGULAR_DISTANCE || nw < SINGULAR_DISTANCE {
        return Err(EvalError::SingularGeometry("coincident angle atoms"));
    }
    // An overflowed dot, norm product or squared norm would otherwise turn
    // into inf/inf = NaN, or into a finite but wrong cosine (x / inf = 0).
    let (dot, nunw) = (u.dot(w), nu * nw);
    if !(dot.is_finite() && nunw.is_finite() && (nu * nu).is_finite() && (nw * nw).is_finite()) {
        return Err(EvalError::NonFinite("angle arithmetic"));
    }
    let cos = (dot / nunw).clamp(-1.0, 1.0);
    let sin = (1.0 - cos * cos).sqrt();
    if sin < LINEAR_SIN {
        return Err(EvalError::SingularGeometry("linear angle"));
    }
    let theta = cos.acos();
    let dcos_du = w * (1.0 / (nu * nw)) - u * (cos / (nu * nu));
    let dcos_dw = u * (1.0 / (nu * nw)) - w * (cos / (nw * nw));
    let scale = -k * (theta - theta0) / sin;
    let out = AngleEvaluation {
        energy: 0.5 * k * (theta - theta0) * (theta - theta0),
        grad_a: dcos_du * scale,
        grad_c: dcos_dw * scale,
    };
    if !(out.energy.is_finite()
        && out.grad_a.is_finite()
        && out.grad_c.is_finite()
        && out.grad_vertex().is_finite())
    {
        return Err(EvalError::NonFinite("angle result"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Vec3 {
        Vec3::new(x, y, z)
    }

    fn rot(p: Vec3) -> Vec3 {
        // 90 degrees about z, then a translation.
        v(-p.y + 1.5, p.x - 2.0, p.z + 0.25)
    }

    #[test]
    fn bond_analytic_value_and_gradient() {
        let e = bond_stretch(v(1.5, 0.0, 0.0), v(0.0, 0.0, 0.0), 1.0, 10.0).unwrap();
        assert!((e.energy - 1.25).abs() < 1e-14);
        assert!((e.grad_a.x - 5.0).abs() < 1e-14 && e.grad_a.y == 0.0);
    }

    #[test]
    fn angle_analytic_value_at_right_angle() {
        let theta0 = 1.0;
        let e = angle_bend(
            v(1.0, 0.0, 0.0),
            v(0.0, 0.0, 0.0),
            v(0.0, 1.0, 0.0),
            theta0,
            4.0,
        )
        .unwrap();
        let d = std::f64::consts::FRAC_PI_2 - theta0;
        assert!((e.energy - 2.0 * d * d).abs() < 1e-14);
        // dtheta/dy_a = -1/|u|, so dE/dy_a = -k (theta - theta0).
        assert!((e.grad_a.y + 4.0 * d).abs() < 1e-12 && e.grad_a.x.abs() < 1e-12);
    }

    #[test]
    fn bond_gradient_matches_finite_difference_and_is_rigid_invariant() {
        let (a, b) = (v(0.3, -0.2, 0.9), v(1.4, 0.5, -0.1));
        let e = bond_stretch(a, b, 1.2, 7.0).unwrap();
        let h = 1e-6;
        let step = |p: Vec3, i: usize, s: f64| {
            let mut q = [p.x, p.y, p.z];
            q[i] += s;
            v(q[0], q[1], q[2])
        };
        let g = [e.grad_a.x, e.grad_a.y, e.grad_a.z];
        for (i, gi) in g.iter().enumerate() {
            let fp = bond_stretch(step(a, i, h), b, 1.2, 7.0).unwrap().energy;
            let fm = bond_stretch(step(a, i, -h), b, 1.2, 7.0).unwrap().energy;
            assert!(((fp - fm) / (2.0 * h) - gi).abs() < 1e-7);
        }
        let r = bond_stretch(rot(a), rot(b), 1.2, 7.0).unwrap();
        assert!((r.energy - e.energy).abs() < 1e-12);
        // Gradient rotates with the frame (no translation part).
        assert!((r.grad_a.x + e.grad_a.y).abs() < 1e-12);
        assert!((r.grad_a.y - e.grad_a.x).abs() < 1e-12);
    }

    #[test]
    fn angle_gradient_matches_finite_difference_and_net_force_vanishes() {
        let pts = [v(1.1, 0.2, -0.3), v(0.0, 0.1, 0.0), v(-0.4, 1.3, 0.5)];
        let (t0, k) = (1.9, 3.0);
        let e = angle_bend(pts[0], pts[1], pts[2], t0, k).unwrap();
        let grads = [e.grad_a, e.grad_vertex(), e.grad_c];
        let net = grads[0] + grads[1] + grads[2];
        assert!(net.norm() < 1e-12);
        let h = 1e-6;
        for atom in 0..3 {
            for i in 0..3 {
                let eval = |s: f64| {
                    let mut p = pts;
                    let mut q = [p[atom].x, p[atom].y, p[atom].z];
                    q[i] += s;
                    p[atom] = v(q[0], q[1], q[2]);
                    angle_bend(p[0], p[1], p[2], t0, k).unwrap().energy
                };
                let g = [grads[atom].x, grads[atom].y, grads[atom].z][i];
                assert!(((eval(h) - eval(-h)) / (2.0 * h) - g).abs() < 1e-7);
            }
        }
        let r = angle_bend(rot(pts[0]), rot(pts[1]), rot(pts[2]), t0, k).unwrap();
        assert!((r.energy - e.energy).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_values_and_singular_geometry() {
        let (o, x) = (v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0));
        assert!(bond_stretch(o, x, 0.0, 1.0).is_err());
        assert_eq!(
            bond_stretch(o, x, 1.0, 0.0),
            Err(EvalError::InvalidInput("bond k"))
        );
        assert_eq!(
            bond_stretch(o, x, 1.0, f64::NAN),
            Err(EvalError::NonFinite("bond k"))
        );
        assert!(bond_stretch(o, v(f64::INFINITY, 0.0, 0.0), 1.0, 1.0).is_err());
        assert!(matches!(
            bond_stretch(o, o, 1.0, 1.0),
            Err(EvalError::SingularGeometry(_))
        ));
        let y = v(0.0, 1.0, 0.0);
        assert!(angle_bend(x, o, y, 0.0, 1.0).is_err());
        assert!(angle_bend(x, o, y, std::f64::consts::PI, 1.0).is_err());
        assert!(angle_bend(x, o, y, 1.0, -1.0).is_err());
        assert!(angle_bend(x, o, y, f64::NAN, 1.0).is_err());
        assert!(matches!(
            angle_bend(x, o, v(2.0, 0.0, 0.0), 1.0, 1.0),
            Err(EvalError::SingularGeometry("linear angle"))
        ));
        assert!(matches!(
            angle_bend(o, o, y, 1.0, 1.0),
            Err(EvalError::SingularGeometry(_))
        ));
    }

    #[test]
    fn finite_inputs_that_overflow_are_rejected() {
        let (o, x) = (v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0));
        let big = v(1e200, 0.0, 0.0);
        let big_y = v(0.0, 1e200, 0.0);
        let nonfinite = |r: Result<_, EvalError>, name: &str| match r {
            Err(EvalError::NonFinite(_)) => {}
            Ok(_) => panic!("{name}: accepted"),
            Err(e) => panic!("{name}: {e:?}"),
        };
        // Squared norms and dot products overflow (inf/inf) at 1e200 scale.
        nonfinite(
            angle_bend(big, o, v(1e200, 1e200, 0.0), 1.0, 1.0).map(|_| ()),
            "angle arms",
        );
        nonfinite(
            angle_bend(big, o, big_y, 1.0, 1.0).map(|_| ()),
            "angle perp",
        );
        // Difference of finite coordinates overflows.
        nonfinite(
            bond_stretch(v(1e308, 0.0, 0.0), v(-1e308, 0.0, 0.0), 1.0, 1.0).map(|_| ()),
            "bond distance",
        );
        nonfinite(bond_stretch(big, o, 1.0, 1e300).map(|_| ()), "bond energy");
        nonfinite(
            bond_stretch(v(3.0, 0.0, 0.0), o, 1.0, f64::MAX).map(|_| ()),
            "bond k overflow",
        );
        nonfinite(
            angle_bend(x, o, v(0.0, 1.0, 0.0), 0.01, f64::MAX).map(|_| ()),
            "angle energy",
        );
        // Endpoint gradients (~-1e308) and energy (5e299) are finite, while
        // `-(grad_a + grad_c)` overflows to +inf on x.
        assert_eq!(
            angle_bend(
                v(1e-8, 1e-8, 0.0),
                Vec3::ZERO,
                v(1e-8, -1e-8, 0.0),
                std::f64::consts::FRAC_PI_2 - 0.5,
                4e300,
            ),
            Err(EvalError::NonFinite("angle result"))
        );
    }
}
