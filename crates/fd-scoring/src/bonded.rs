//! Generic caller-parameter-supplied FP64 Cartesian bonded analytics.
//!
//! Energies (kcal/mol) and exact Cartesian gradients `dE/dx`
//! (kcal/(mol angstrom)) for harmonic bond stretch `E = k/2 (r - r0)^2`,
//! harmonic angle bend `E = k/2 (theta - theta0)^2`, periodic proper torsion
//! `E = v/2 (1 + cos(n phi - phase))`, and harmonic out-of-plane height
//! `E = k/2 h^2`. Every parameter is the caller's: this module has no atom
//! typing, parameter table or topology, and is **not** UFF or MMFF. Singular
//! geometry (coincident atoms, a linear angle, collinear dihedral atoms, a
//! degenerate plane) and non-finite arithmetic are errors, never clamps.

use fd_core::{EvalError, Vec3};

/// Distances below this (angstrom) are coincident atoms or a degenerate dihedral axis.
pub const SINGULAR_DISTANCE: f64 = 1e-8;
/// `sin(theta)` below this is a linear angle whose gradient is singular.
pub const LINEAR_SIN: f64 = 1e-6;
/// Plane area-normal magnitude `|(b - a) x (c - a)|` below this (angstrom^2) is degenerate.
pub const SINGULAR_PLANE_NORMAL: f64 = 1e-8;
/// Highest supported proper-torsion periodicity `n`.
pub const MAX_TORSION_PERIODICITY: u32 = 12;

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

/// Energy (kcal/mol), IUPAC dihedral `phi` (radians), and Cartesian gradients
/// `dE/dx` (kcal/(mol angstrom)) ordered `[a, b, c, d]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorsionEvaluation {
    pub energy: f64,
    pub dihedral: f64,
    pub grads: [Vec3; 4],
}

/// Energy (kcal/mol), signed height `h` (angstrom) of `center` from the
/// oriented plane `(a, b, c)` with normal `(b - a) x (c - a)`, and Cartesian
/// gradients `dE/dx` (kcal/(mol angstrom)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneHeightEvaluation {
    pub energy: f64,
    pub height: f64,
    pub grad_center: Vec3,
    pub grad_a: Vec3,
    pub grad_b: Vec3,
    pub grad_c: Vec3,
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

/// Signed IUPAC dihedral angle `phi` (radians, `atan2` principal value in
/// `[-pi, pi]`) of `a-b-c-d`: positive for a clockwise rotation from `b->a` to
/// `c->d` when viewed along `b->c`.
pub fn dihedral(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Result<f64, EvalError> {
    dihedral_with_gradient(a, b, c, d).map(|(phi, _)| phi)
}

/// Signed IUPAC dihedral `phi` (radians) of `a-b-c-d` and its Cartesian
/// gradients `[dphi/da, dphi/db, dphi/dc, dphi/dd]` in rad/angstrom
/// (Blondel and Karplus, J. Comput. Chem. 17, 1132 (1996)).
pub fn dihedral_with_gradient(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
) -> Result<(f64, [Vec3; 4]), EvalError> {
    if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
        return Err(EvalError::NonFinite("dihedral coordinates"));
    }
    let (f, g, h) = (a - b, b - c, d - c);
    if !(f.is_finite() && g.is_finite() && h.is_finite()) {
        return Err(EvalError::NonFinite("dihedral displacement"));
    }
    let (va, vb) = (f.cross(g), h.cross(g));
    let (a2, b2, gn) = (va.norm_sq(), vb.norm_sq(), g.norm());
    if !(va.is_finite() && vb.is_finite() && a2.is_finite() && b2.is_finite() && gn.is_finite()) {
        return Err(EvalError::NonFinite("dihedral arithmetic"));
    }
    if gn < SINGULAR_DISTANCE
        || a2 < SINGULAR_DISTANCE * SINGULAR_DISTANCE
        || b2 < SINGULAR_DISTANCE * SINGULAR_DISTANCE
    {
        return Err(EvalError::SingularGeometry("collinear dihedral atoms"));
    }
    let cross_ab = va.cross(vb);
    let (y, x) = (-cross_ab.dot(g) / gn, va.dot(vb));
    let (fg, hg) = (f.dot(g), h.dot(g));
    let (a2_gn, b2_gn) = (a2 * gn, b2 * gn);
    if !(cross_ab.is_finite()
        && y.is_finite()
        && x.is_finite()
        && fg.is_finite()
        && hg.is_finite()
        && a2_gn.is_finite()
        && b2_gn.is_finite())
    {
        return Err(EvalError::NonFinite("dihedral arithmetic"));
    }
    let phi = y.atan2(x);
    let da = va * (-gn / a2);
    let dd = vb * (gn / b2);
    let db = va * (gn / a2 + fg / a2_gn) - vb * (hg / b2_gn);
    let dc = -(da + dd + db);
    if !(phi.is_finite() && da.is_finite() && db.is_finite() && dc.is_finite() && dd.is_finite()) {
        return Err(EvalError::NonFinite("dihedral result"));
    }
    Ok((phi, [da, db, dc, dd]))
}

/// Periodic proper torsion `E = v/2 (1 + cos(n phi - phase))` over `a-b-c-d`:
/// `periodicity` `n` in `1..=12`, `phase` in radians (finite), and `v` in
/// kcal/mol (finite; zero and signed Fourier amplitudes are permitted).
pub fn periodic_torsion(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
    periodicity: u32,
    phase: f64,
    v: f64,
) -> Result<TorsionEvaluation, EvalError> {
    if periodicity == 0 || periodicity > MAX_TORSION_PERIODICITY {
        return Err(EvalError::InvalidInput(
            "torsion periodicity must be in 1..=12",
        ));
    }
    if !phase.is_finite() {
        return Err(EvalError::NonFinite("torsion phase"));
    }
    if !v.is_finite() {
        return Err(EvalError::NonFinite("torsion v"));
    }
    let (phi, grads) = dihedral_with_gradient(a, b, c, d)?;
    let n = f64::from(periodicity);
    let half_n_phi = 0.5 * n * phi;
    let half_phase = 0.5 * phase;
    if !(half_n_phi.is_finite() && half_phase.is_finite()) {
        return Err(EvalError::NonFinite("torsion argument"));
    }
    // Evaluate half-angles for `n * phi` and `phase` separately and combine via
    // subtraction identities: this preserves `phi` sensitivity and `+-pi` seam
    // continuity at arbitrarily large finite `phase`, and avoids `1 + cos`
    // cancellation jitter near torsion extrema (`0 <= 2 c^2 / (c^2 + s^2) <= 2`).
    let (sin_a, cos_a) = half_n_phi.sin_cos();
    let (sin_b, cos_b) = half_phase.sin_cos();
    let sin_half = sin_a * cos_b - cos_a * sin_b;
    let cos_half = cos_a * cos_b + sin_a * sin_b;
    let norm_sq = cos_half * cos_half + sin_half * sin_half;
    if !(norm_sq.is_finite() && norm_sq > 0.0) {
        return Err(EvalError::NonFinite("torsion argument"));
    }
    let one_plus_cos = 2.0 * cos_half * cos_half / norm_sq;
    let sin_arg = 2.0 * sin_half * cos_half / norm_sq;
    let energy = 0.5 * v * one_plus_cos;
    let de_dphi = -0.5 * v * n * sin_arg;
    let out = TorsionEvaluation {
        energy,
        dihedral: phi,
        grads: grads.map(|gp| gp * de_dphi),
    };
    if !(out.energy.is_finite() && de_dphi.is_finite() && out.grads.iter().all(|g| g.is_finite())) {
        return Err(EvalError::NonFinite("torsion result"));
    }
    Ok(out)
}

/// Harmonic out-of-plane height `E = k/2 h^2` for the signed distance `h`
/// (angstrom) of `center` from the plane through `a`, `b`, `c`: `k` in
/// kcal/(mol angstrom^2) (finite, positive).
pub fn plane_height(
    center: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    k: f64,
) -> Result<PlaneHeightEvaluation, EvalError> {
    positive(k, "planarity k")?;
    if !(center.is_finite() && a.is_finite() && b.is_finite() && c.is_finite()) {
        return Err(EvalError::NonFinite("planarity coordinates"));
    }
    let (u, w, s) = (b - a, c - a, center - a);
    if !(u.is_finite() && w.is_finite() && s.is_finite()) {
        return Err(EvalError::NonFinite("planarity displacement"));
    }
    let nrm = u.cross(w);
    let len = nrm.norm();
    if !(nrm.is_finite() && len.is_finite()) {
        return Err(EvalError::NonFinite("planarity normal"));
    }
    if len < SINGULAR_PLANE_NORMAL {
        return Err(EvalError::SingularGeometry("degenerate planarity plane"));
    }
    let dot_ns = nrm.dot(s);
    if !dot_ns.is_finite() {
        return Err(EvalError::NonFinite("planarity height"));
    }
    let h = dot_ns / len;
    let dh_dn = (s - nrm * (h / len)) * (1.0 / len);
    let dh_ds = nrm * (1.0 / len);
    let dh_du = w.cross(dh_dn);
    let dh_dw = dh_dn.cross(u);
    let scale = k * h;
    if !(h.is_finite()
        && dh_dn.is_finite()
        && dh_ds.is_finite()
        && dh_du.is_finite()
        && dh_dw.is_finite()
        && scale.is_finite())
    {
        return Err(EvalError::NonFinite("planarity arithmetic"));
    }
    let out = PlaneHeightEvaluation {
        energy: 0.5 * k * h * h,
        height: h,
        grad_center: dh_ds * scale,
        grad_a: -((dh_du + dh_dw + dh_ds) * scale),
        grad_b: dh_du * scale,
        grad_c: dh_dw * scale,
    };
    if !(out.energy.is_finite()
        && out.height.is_finite()
        && out.grad_center.is_finite()
        && out.grad_a.is_finite()
        && out.grad_b.is_finite()
        && out.grad_c.is_finite())
    {
        return Err(EvalError::NonFinite("planarity result"));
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

    fn rot3_vec(p: Vec3) -> Vec3 {
        // Exact proper 3D rotation matrix (det = +1): columns (3,6,2)/7, (-6,2,3)/7, (2,-3,6)/7.
        v(
            (3.0 * p.x - 6.0 * p.y + 2.0 * p.z) / 7.0,
            (6.0 * p.x + 2.0 * p.y - 3.0 * p.z) / 7.0,
            (2.0 * p.x + 3.0 * p.y + 6.0 * p.z) / 7.0,
        )
    }

    fn rot3(p: Vec3) -> Vec3 {
        rot3_vec(p) + v(1.75, -2.5, 0.6)
    }

    fn step_point(mut pts: [Vec3; 4], atom: usize, axis: usize, delta: f64) -> [Vec3; 4] {
        let mut q = [pts[atom].x, pts[atom].y, pts[atom].z];
        q[axis] += delta;
        pts[atom] = v(q[0], q[1], q[2]);
        pts
    }

    fn assert_zero_gauge(pts: &[Vec3; 4], grads: &[Vec3; 4]) {
        let mut force = Vec3::ZERO;
        let mut torque = Vec3::ZERO;
        for (p, g) in pts.iter().zip(grads) {
            force = force + *g;
            torque = torque + p.cross(*g);
        }
        assert!(force.norm() < 1e-11, "net force: {force:?}");
        assert!(torque.norm() < 1e-11, "net torque: {torque:?}");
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
    fn dihedral_analytic_sign_symmetry_fd_and_rigid_invariance() {
        let (a, b, c) = (v(1.0, 0.0, 0.0), v(0.0, 0.0, 0.0), v(0.0, 0.0, 1.0));
        let cis = dihedral(a, b, c, v(1.0, 0.0, 1.0)).unwrap();
        let trans = dihedral(a, b, c, v(-1.0, 0.0, 1.0)).unwrap();
        let quarter = dihedral(a, b, c, v(0.0, 1.0, 1.0)).unwrap();
        let minus_quarter = dihedral(a, b, c, v(0.0, -1.0, 1.0)).unwrap();
        assert!(cis.abs() < 1e-14);
        assert!((trans.abs() - std::f64::consts::PI).abs() < 1e-14);
        assert!((quarter - std::f64::consts::FRAC_PI_2).abs() < 1e-14);
        assert!((quarter + minus_quarter).abs() < 1e-14);

        let pts = [
            v(1.2, 0.3, -0.1),
            v(0.0, 0.1, 0.0),
            v(0.3, 1.4, 0.2),
            v(1.5, 2.0, 0.9),
        ];
        let (phi, grads) = dihedral_with_gradient(pts[0], pts[1], pts[2], pts[3]).unwrap();
        assert_eq!(dihedral(pts[0], pts[1], pts[2], pts[3]).unwrap(), phi);
        assert_zero_gauge(&pts, &grads);

        // Chain reversal preserves the IUPAC dihedral angle and reverses atom gradients.
        let (phi_rev, grads_rev) = dihedral_with_gradient(pts[3], pts[2], pts[1], pts[0]).unwrap();
        assert!((phi_rev - phi).abs() < 1e-12);
        for i in 0..4 {
            assert!((grads_rev[i] - grads[3 - i]).norm() < 1e-12);
        }

        // Central finite differences across all 12 Cartesian coordinates.
        let h = 1e-6;
        for (atom, grad) in grads.iter().enumerate() {
            let g = [grad.x, grad.y, grad.z];
            for (axis, gi) in g.iter().enumerate() {
                let p_plus = step_point(pts, atom, axis, h);
                let p_minus = step_point(pts, atom, axis, -h);
                let fp = dihedral(p_plus[0], p_plus[1], p_plus[2], p_plus[3]).unwrap();
                let fm = dihedral(p_minus[0], p_minus[1], p_minus[2], p_minus[3]).unwrap();
                assert!(((fp - fm) / (2.0 * h) - gi).abs() < 1e-7);
            }
        }

        // Proper SE(3) invariance and improper reflection sign flip.
        let moved = pts.map(rot3);
        let (phi_rot, grads_rot) =
            dihedral_with_gradient(moved[0], moved[1], moved[2], moved[3]).unwrap();
        assert!((phi_rot - phi).abs() < 1e-12);
        for i in 0..4 {
            assert!((grads_rot[i] - rot3_vec(grads[i])).norm() < 1e-12);
        }
        let reflected = pts.map(|p| -p);
        let phi_ref = dihedral(reflected[0], reflected[1], reflected[2], reflected[3]).unwrap();
        assert!((phi_ref + phi).abs() < 1e-12);
    }

    #[test]
    fn periodic_torsion_analytic_fd_gauge_and_rigid_invariance() {
        // Right-angle dihedral (+pi/2) with unit orthogonal arms: dphi/dy_a = -1, dphi/dx_d = -1.
        let (a, b, c, d) = (
            v(1.0, 0.0, 0.0),
            v(0.0, 0.0, 0.0),
            v(0.0, 0.0, 1.0),
            v(0.0, 1.0, 1.0),
        );
        for n in [1_u32, 2, 3, 6, 12] {
            for amp in [2.6, 0.0, -1.8] {
                let phase = 0.4;
                let e = periodic_torsion(a, b, c, d, n, phase, amp).unwrap();
                let arg = f64::from(n) * std::f64::consts::FRAC_PI_2 - phase;
                let expected = 0.5 * amp * (1.0 + arg.cos());
                let de_dphi = -0.5 * amp * f64::from(n) * arg.sin();
                assert!((e.dihedral - std::f64::consts::FRAC_PI_2).abs() < 1e-14);
                assert!((e.energy - expected).abs() < 1e-13);
                assert!((e.grads[0].y + de_dphi).abs() < 1e-12);
                assert!((e.grads[3].x + de_dphi).abs() < 1e-12);
                if amp == 0.0 {
                    assert_eq!(e.energy, 0.0);
                    assert!(e.grads.iter().all(|g| *g == Vec3::ZERO));
                }
            }
        }

        let pts = [
            v(1.2, 0.3, -0.1),
            v(0.0, 0.0, 0.0),
            v(0.3, 1.4, 0.2),
            v(1.5, 2.0, 0.9),
        ];
        let h = 1e-6;
        for (n, phase, amp) in [
            (1_u32, -0.5, 2.4),
            (2, std::f64::consts::PI, 3.1),
            (3, 0.7, 2.2),
            (6, 1.1, -1.5),
            (12, -2.3, 0.9),
        ] {
            let e = periodic_torsion(pts[0], pts[1], pts[2], pts[3], n, phase, amp).unwrap();
            assert_zero_gauge(&pts, &e.grads);
            let rev = periodic_torsion(pts[3], pts[2], pts[1], pts[0], n, phase, amp).unwrap();
            assert!((rev.energy - e.energy).abs() < 1e-12);
            for i in 0..4 {
                assert!((rev.grads[i] - e.grads[3 - i]).norm() < 1e-12);
            }
            for (atom, grad) in e.grads.iter().enumerate() {
                let g = [grad.x, grad.y, grad.z];
                for (axis, gi) in g.iter().enumerate() {
                    let p_plus = step_point(pts, atom, axis, h);
                    let p_minus = step_point(pts, atom, axis, -h);
                    let fp =
                        periodic_torsion(p_plus[0], p_plus[1], p_plus[2], p_plus[3], n, phase, amp)
                            .unwrap()
                            .energy;
                    let fm = periodic_torsion(
                        p_minus[0], p_minus[1], p_minus[2], p_minus[3], n, phase, amp,
                    )
                    .unwrap()
                    .energy;
                    assert!(
                        ((fp - fm) / (2.0 * h) - gi).abs() < 1e-7,
                        "n={n} atom={atom} axis={axis}"
                    );
                }
            }
            let moved = pts.map(rot3);
            let r =
                periodic_torsion(moved[0], moved[1], moved[2], moved[3], n, phase, amp).unwrap();
            assert!((r.energy - e.energy).abs() < 1e-12);
            for i in 0..4 {
                assert!((r.grads[i] - rot3_vec(e.grads[i])).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn periodic_torsion_is_smooth_across_pi_periodic_seam() {
        // Skewed coplanar trans configuration: +/-z displacements of atom d
        // cross the atan2(-pi, +pi] branch cut with non-zero dE/dphi when phase != 0.
        let trans_pts = [
            v(1.1, 0.35, 0.0),
            v(0.0, 0.0, 0.0),
            v(0.0, 1.45, 0.0),
            v(-1.15, 1.85, 0.0),
        ];
        let plus_eps = step_point(trans_pts, 3, 2, 1e-9);
        let minus_eps = step_point(trans_pts, 3, 2, -1e-9);
        let phi_plus = dihedral(plus_eps[0], plus_eps[1], plus_eps[2], plus_eps[3]).unwrap();
        let phi_minus = dihedral(minus_eps[0], minus_eps[1], minus_eps[2], minus_eps[3]).unwrap();
        assert!(
            phi_plus * phi_minus < 0.0
                && (phi_plus - phi_minus).abs() > std::f64::consts::TAU - 1e-4,
            "must straddle +/-pi seam: {phi_plus} vs {phi_minus}"
        );

        let h = 1e-6;
        // Test both exact trans and an asymmetric offset that still straddles the seam in +/-h.
        for base in [trans_pts, step_point(trans_pts, 3, 2, 3e-7)] {
            for (n, phase, amp) in [
                (1_u32, 0.7, 2.5),
                (2, -0.9, 1.8),
                (3, 0.55, -2.1),
                (12, 0.4, 0.8),
            ] {
                let e =
                    periodic_torsion(base[0], base[1], base[2], base[3], n, phase, amp).unwrap();
                assert_zero_gauge(&base, &e.grads);
                // Non-zero slope across the seam confirms the test is not sitting at an extremum.
                assert!(e.grads[3].z.abs() > 1e-2);

                let ep = periodic_torsion(
                    plus_eps[0],
                    plus_eps[1],
                    plus_eps[2],
                    plus_eps[3],
                    n,
                    phase,
                    amp,
                )
                .unwrap();
                let em = periodic_torsion(
                    minus_eps[0],
                    minus_eps[1],
                    minus_eps[2],
                    minus_eps[3],
                    n,
                    phase,
                    amp,
                )
                .unwrap();
                assert!((ep.energy - em.energy).abs() < 1e-7);
                for i in 0..4 {
                    assert!((ep.grads[i] - em.grads[i]).norm() < 1e-6);
                }

                for (atom, grad) in e.grads.iter().enumerate() {
                    let g = [grad.x, grad.y, grad.z];
                    for (axis, gi) in g.iter().enumerate() {
                        let p_plus = step_point(base, atom, axis, h);
                        let p_minus = step_point(base, atom, axis, -h);
                        let fp = periodic_torsion(
                            p_plus[0], p_plus[1], p_plus[2], p_plus[3], n, phase, amp,
                        )
                        .unwrap()
                        .energy;
                        let fm = periodic_torsion(
                            p_minus[0], p_minus[1], p_minus[2], p_minus[3], n, phase, amp,
                        )
                        .unwrap()
                        .energy;
                        assert!(
                            ((fp - fm) / (2.0 * h) - gi).abs() < 1e-7,
                            "seam FD n={n} atom={atom} axis={axis}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn periodic_torsion_large_finite_phase_preserves_seam_continuity_and_fd_gradients() {
        // At |phase| >= 1e16, ulp(phase) >= 2 rad, so direct subtraction
        // `n * phi - phase` loses `n * phi` resolution, jumps across the +/-pi
        // seam (e.g. ~0.590 kcal/mol at phase = 1e16, v = 1), and leaves energy
        // locally constant under 1e-6 A Cartesian steps while returning a
        // non-zero analytic gradient.
        let trans_pts = [
            v(1.1, 0.35, 0.0),
            v(0.0, 0.0, 0.0),
            v(0.0, 1.45, 0.0),
            v(-1.15, 1.85, 0.0),
        ];
        let plus_eps = step_point(trans_pts, 3, 2, 1e-9);
        let minus_eps = step_point(trans_pts, 3, 2, -1e-9);
        let general_pts = [
            v(1.2, 0.3, -0.1),
            v(0.0, 0.0, 0.0),
            v(0.3, 1.4, 0.2),
            v(1.5, 2.0, 0.9),
        ];
        let h = 1e-6;

        for (n, phase, amp) in [
            (1_u32, 1e16, 1.0),
            (1, -1e16, 2.5),
            (2, 1e20, -1.8),
            (3, -1e100, 2.1),
            (6, 1e300, -1.3),
            (12, -f64::MAX, 0.9),
            (4, f64::MAX, -2.2),
        ] {
            // Exact Payne-Hanek principal phase in [-pi, pi] as an independent
            // O(1)-argument reference away from the seam (catches both `n*phi - phase`
            // precision loss and any approximate `phase % TAU` reduction).
            let (sp, cp) = phase.sin_cos();
            let reduced_phase = sp.atan2(cp);
            let e_gen = periodic_torsion(
                general_pts[0],
                general_pts[1],
                general_pts[2],
                general_pts[3],
                n,
                phase,
                amp,
            )
            .unwrap();
            let arg_ref = f64::from(n) * e_gen.dihedral - reduced_phase;
            let expected_energy = 0.5 * amp * (1.0 + arg_ref.cos());
            assert!(
                (e_gen.energy - expected_energy).abs() < 1e-12,
                "large-phase analytic value n={n} phase={phase:e}: {} vs {expected_energy}",
                e_gen.energy
            );

            let ep = periodic_torsion(
                plus_eps[0],
                plus_eps[1],
                plus_eps[2],
                plus_eps[3],
                n,
                phase,
                amp,
            )
            .unwrap();
            let em = periodic_torsion(
                minus_eps[0],
                minus_eps[1],
                minus_eps[2],
                minus_eps[3],
                n,
                phase,
                amp,
            )
            .unwrap();
            assert!(
                (ep.energy - em.energy).abs() < 1e-7,
                "large-phase seam jump n={n} phase={phase:e}: {} vs {}",
                ep.energy,
                em.energy
            );
            for i in 0..4 {
                assert!(
                    (ep.grads[i] - em.grads[i]).norm() < 1e-6,
                    "large-phase seam gradient jump n={n} phase={phase:e} atom={i}"
                );
            }

            for base in [trans_pts, step_point(trans_pts, 3, 2, 3e-7), general_pts] {
                let e =
                    periodic_torsion(base[0], base[1], base[2], base[3], n, phase, amp).unwrap();
                assert_zero_gauge(&base, &e.grads);
                assert!(
                    e.grads.iter().any(|g| g.norm() > 1e-3),
                    "expected non-trivial gradient at n={n} phase={phase:e}"
                );
                let rev =
                    periodic_torsion(base[3], base[2], base[1], base[0], n, phase, amp).unwrap();
                assert!((rev.energy - e.energy).abs() < 1e-12);
                for i in 0..4 {
                    assert!((rev.grads[i] - e.grads[3 - i]).norm() < 1e-12);
                }
                let moved = base.map(rot3);
                let r = periodic_torsion(moved[0], moved[1], moved[2], moved[3], n, phase, amp)
                    .unwrap();
                assert!((r.energy - e.energy).abs() < 1e-12);
                for i in 0..4 {
                    assert!((r.grads[i] - rot3_vec(e.grads[i])).norm() < 1e-12);
                }
                for (atom, grad) in e.grads.iter().enumerate() {
                    let g = [grad.x, grad.y, grad.z];
                    for (axis, gi) in g.iter().enumerate() {
                        let p_plus = step_point(base, atom, axis, h);
                        let p_minus = step_point(base, atom, axis, -h);
                        let fp = periodic_torsion(
                            p_plus[0], p_plus[1], p_plus[2], p_plus[3], n, phase, amp,
                        )
                        .unwrap()
                        .energy;
                        let fm = periodic_torsion(
                            p_minus[0], p_minus[1], p_minus[2], p_minus[3], n, phase, amp,
                        )
                        .unwrap()
                        .energy;
                        let numeric = (fp - fm) / (2.0 * h);
                        assert!(
                            (numeric - gi).abs() < 1e-7,
                            "large-phase FD n={n} phase={phase:e} atom={atom} axis={axis}: analytic={gi} numeric={numeric}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn plane_height_analytic_fd_gauge_and_rigid_invariance() {
        let (a, b, c) = (v(0.0, 0.0, 0.0), v(2.0, 0.0, 0.0), v(0.0, 3.0, 0.0));
        let center = v(0.5, 0.7, -0.4);
        let k = 5.0;
        let e = plane_height(center, a, b, c, k).unwrap();
        assert!((e.height + 0.4).abs() < 1e-14);
        assert!((e.energy - 0.4).abs() < 1e-14);
        assert!((e.grad_center - v(0.0, 0.0, -2.0)).norm() < 1e-13);

        // In-plane center has zero height, zero energy, and zero gradient.
        let flat = plane_height(v(0.5, 0.7, 0.0), a, b, c, k).unwrap();
        assert_eq!(flat.height, 0.0);
        assert_eq!(flat.energy, 0.0);
        assert_eq!(
            [flat.grad_center, flat.grad_a, flat.grad_b, flat.grad_c],
            [Vec3::ZERO; 4]
        );

        // Cyclic plane permutation preserves signed height; odd permutation flips height only.
        let cyc = plane_height(center, b, c, a, k).unwrap();
        assert!((cyc.height - e.height).abs() < 1e-14);
        assert!((cyc.energy - e.energy).abs() < 1e-14);
        let odd = plane_height(center, a, c, b, k).unwrap();
        assert!((odd.height + e.height).abs() < 1e-14);
        assert!((odd.energy - e.energy).abs() < 1e-14);
        assert!((odd.grad_center - e.grad_center).norm() < 1e-13);
        assert!((odd.grad_a - e.grad_a).norm() < 1e-13);
        assert!((odd.grad_b - e.grad_c).norm() < 1e-13);
        assert!((odd.grad_c - e.grad_b).norm() < 1e-13);

        // General tilted configuration: central finite differences, gauge, and SE(3) invariance.
        let pts = [
            v(0.15, -0.25, 0.55),
            v(1.2, 0.3, -0.1),
            v(0.3, 1.4, 0.2),
            v(-1.1, -0.4, 0.5),
        ];
        let e = plane_height(pts[0], pts[1], pts[2], pts[3], 4.2).unwrap();
        let grads = [e.grad_center, e.grad_a, e.grad_b, e.grad_c];
        assert_zero_gauge(&pts, &grads);
        let h = 1e-6;
        for (atom, grad) in grads.iter().enumerate() {
            let g = [grad.x, grad.y, grad.z];
            for (axis, gi) in g.iter().enumerate() {
                let p_plus = step_point(pts, atom, axis, h);
                let p_minus = step_point(pts, atom, axis, -h);
                let fp = plane_height(p_plus[0], p_plus[1], p_plus[2], p_plus[3], 4.2)
                    .unwrap()
                    .energy;
                let fm = plane_height(p_minus[0], p_minus[1], p_minus[2], p_minus[3], 4.2)
                    .unwrap()
                    .energy;
                assert!(
                    ((fp - fm) / (2.0 * h) - gi).abs() < 1e-7,
                    "atom={atom} axis={axis}"
                );
            }
        }
        let moved = pts.map(rot3);
        let r = plane_height(moved[0], moved[1], moved[2], moved[3], 4.2).unwrap();
        assert!((r.height - e.height).abs() < 1e-12);
        assert!((r.energy - e.energy).abs() < 1e-12);
        let grads_rot = [r.grad_center, r.grad_a, r.grad_b, r.grad_c];
        for i in 0..4 {
            assert!((grads_rot[i] - rot3_vec(grads[i])).norm() < 1e-12);
        }
        let reflected = pts.map(|p| -p);
        let m = plane_height(reflected[0], reflected[1], reflected[2], reflected[3], 4.2).unwrap();
        assert!((m.height + e.height).abs() < 1e-12);
        assert!((m.energy - e.energy).abs() < 1e-12);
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

        let z = v(0.0, 0.0, 1.0);
        let d = v(0.0, 1.0, 1.0);
        assert_eq!(
            periodic_torsion(x, o, z, d, 0, 0.0, 1.0),
            Err(EvalError::InvalidInput(
                "torsion periodicity must be in 1..=12"
            ))
        );
        assert_eq!(
            periodic_torsion(x, o, z, d, 13, 0.0, 1.0),
            Err(EvalError::InvalidInput(
                "torsion periodicity must be in 1..=12"
            ))
        );
        assert_eq!(
            periodic_torsion(x, o, z, d, u32::MAX, 0.0, 1.0),
            Err(EvalError::InvalidInput(
                "torsion periodicity must be in 1..=12"
            ))
        );
        assert_eq!(
            periodic_torsion(x, o, z, d, 2, f64::NAN, 1.0),
            Err(EvalError::NonFinite("torsion phase"))
        );
        assert_eq!(
            periodic_torsion(x, o, z, d, 2, 0.0, f64::INFINITY),
            Err(EvalError::NonFinite("torsion v"))
        );
        assert!(matches!(
            dihedral(v(f64::NAN, 0.0, 0.0), o, z, d),
            Err(EvalError::NonFinite("dihedral coordinates"))
        ));
        assert!(matches!(
            dihedral_with_gradient(x, o, z, v(0.0, f64::NEG_INFINITY, 1.0)),
            Err(EvalError::NonFinite("dihedral coordinates"))
        ));
        for singular in [
            [x, o, o, d],
            [o, o, z, d],
            [x, o, z, z],
            [v(0.0, 0.0, -1.0), o, z, d],
            [x, o, z, v(0.0, 0.0, 2.0)],
        ] {
            assert_eq!(
                dihedral(singular[0], singular[1], singular[2], singular[3]),
                Err(EvalError::SingularGeometry("collinear dihedral atoms"))
            );
            assert_eq!(
                periodic_torsion(
                    singular[0],
                    singular[1],
                    singular[2],
                    singular[3],
                    2,
                    0.0,
                    1.0
                ),
                Err(EvalError::SingularGeometry("collinear dihedral atoms"))
            );
        }

        assert_eq!(
            plane_height(z, o, x, y, 0.0),
            Err(EvalError::InvalidInput("planarity k"))
        );
        assert_eq!(
            plane_height(z, o, x, y, -1.0),
            Err(EvalError::InvalidInput("planarity k"))
        );
        assert_eq!(
            plane_height(z, o, x, y, f64::NAN),
            Err(EvalError::NonFinite("planarity k"))
        );
        assert_eq!(
            plane_height(v(0.0, 0.0, f64::INFINITY), o, x, y, 1.0),
            Err(EvalError::NonFinite("planarity coordinates"))
        );
        for degenerate in [[o, o, y], [o, x, o], [x, x, y], [o, x, v(2.0, 0.0, 0.0)]] {
            assert_eq!(
                plane_height(z, degenerate[0], degenerate[1], degenerate[2], 1.0),
                Err(EvalError::SingularGeometry("degenerate planarity plane"))
            );
        }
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

        let z = v(0.0, 0.0, 1.0);
        let d = v(0.0, 1.0, 1.0);
        nonfinite(
            dihedral(v(1e308, 0.0, 0.0), v(-1e308, 0.0, 0.0), z, d).map(|_| ()),
            "dihedral displacement",
        );
        nonfinite(
            dihedral(big, o, v(0.0, 0.0, 1e200), v(0.0, 1e200, 1e200)).map(|_| ()),
            "dihedral cross norm_sq",
        );
        // At 1e70 scale, va/vb (~1e140) and a2/b2 (~1e280) are finite, while
        // (-va x vb).g and a2 * gn (~1e350) overflow.
        nonfinite(
            dihedral(v(1e70, 0.0, 0.0), o, v(0.0, 0.0, 1e70), v(0.0, 1e70, 1e70)).map(|_| ()),
            "dihedral 1e70 product",
        );
        // Separate `sin_cos` on `n * phi` and `phase` keeps extreme finite
        // phases finite and smooth; short-arm dphi/da (~1e7) * finite de_dphi
        // (~5e304) overflows grad_a while energy and de_dphi are finite.
        assert!(periodic_torsion(x, o, z, d, 2, -f64::MAX, 1.0).is_ok());
        assert!(periodic_torsion(x, o, z, d, 2, f64::MAX, 1.0).is_ok());
        assert_eq!(
            periodic_torsion(v(1e-7, 0.0, 0.0), o, z, d, 1, 0.0, 1e305),
            Err(EvalError::NonFinite("torsion result"))
        );
        nonfinite(
            periodic_torsion(x, o, z, v(1.0, 0.0, 1.0), 6, 0.0, f64::MAX).map(|_| ()),
            "torsion zero-sin de_dphi overflow",
        );
        nonfinite(
            periodic_torsion(x, o, z, d, 6, 0.3, f64::MAX).map(|_| ()),
            "torsion gradient overflow",
        );

        nonfinite(
            plane_height(z, v(-1e308, 0.0, 0.0), v(1e308, 0.0, 0.0), big_y, 1.0).map(|_| ()),
            "planarity displacement",
        );
        nonfinite(
            plane_height(z, o, big, big_y, 1.0).map(|_| ()),
            "planarity normal",
        );
        nonfinite(
            plane_height(
                v(0.0, 0.0, 1e150),
                o,
                v(1e100, 0.0, 0.0),
                v(0.0, 1e100, 0.0),
                1.0,
            )
            .map(|_| ()),
            "planarity height dot",
        );
        // Valid area (len = 1e-7) and h = 0, while tangential dh_dn overflows.
        nonfinite(
            plane_height(
                v(1e305, 0.0, 0.0),
                o,
                v(1e-3, 0.0, 0.0),
                v(0.0, 1e-4, 0.0),
                1.0,
            )
            .map(|_| ()),
            "planarity tangential dh_dn",
        );
        nonfinite(
            plane_height(v(0.0, 0.0, 2.0), o, x, v(0.0, 1.0, 0.0), f64::MAX).map(|_| ()),
            "planarity energy",
        );
        // Energy (5e299) and grad_center/grad_b/grad_c (<= 1e308) are finite,
        // while `grad_a` overflows to -inf on z.
        assert_eq!(
            plane_height(
                v(-2.0, -2.0, 1e-4),
                o,
                v(2e-4, 0.0, 0.0),
                v(0.0, 2e-4, 0.0),
                1e308,
            ),
            Err(EvalError::NonFinite("planarity result"))
        );
    }
}
