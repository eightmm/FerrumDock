//! Pose retraction and Cartesian gradient projection. Rotation increments are
//! world-frame (right-trivialized): Exp(delta) multiplies the pose on the left.
use crate::{EvalError, Vec3};
use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};

pub fn wrap_angle_pi(angle: f64) -> Result<f64, EvalError> {
    if !angle.is_finite() {
        return Err(EvalError::NonFinite("angle"));
    }
    let a = angle % TAU;
    Ok(if a <= -PI {
        a + TAU
    } else if a > PI {
        a - TAU
    } else {
        a
    })
}

/// A canonical unit quaternion `(w, x, y, z)` with Hamilton multiplication.
///
/// The fields are private: every constructor yields a finite quaternion of unit
/// norm (up to roundoff) whose first nonzero component is positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnitQuaternion {
    w: f64,
    x: f64,
    y: f64,
    z: f64,
}
impl UnitQuaternion {
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const fn w(&self) -> f64 {
        self.w
    }
    pub const fn x(&self) -> f64 {
        self.x
    }
    pub const fn y(&self) -> f64 {
        self.y
    }
    pub const fn z(&self) -> f64 {
        self.z
    }
    /// `[w, x, y, z]`.
    pub const fn as_array(&self) -> [f64; 4] {
        [self.w, self.x, self.y, self.z]
    }
    /// Choose the sign that makes the first nonzero component positive.
    pub fn canonicalize(self) -> Self {
        let a = [self.w + 0.0, self.x + 0.0, self.y + 0.0, self.z + 0.0];
        let sign = if a.iter().find(|&&v| v != 0.0).is_some_and(|v| *v < 0.0) {
            -1.0
        } else {
            1.0
        };
        Self {
            w: a[0] * sign + 0.0,
            x: a[1] * sign + 0.0,
            y: a[2] * sign + 0.0,
            z: a[3] * sign + 0.0,
        }
    }
    pub fn new_normalized(w: f64, x: f64, y: f64, z: f64) -> Result<Self, EvalError> {
        if ![w, x, y, z].iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("quaternion"));
        }
        let scale = w.abs().max(x.abs()).max(y.abs()).max(z.abs());
        if scale == 0.0 {
            return Err(EvalError::SingularGeometry("zero quaternion"));
        }
        Ok(Self::unit_from([
            w / scale,
            x / scale,
            y / scale,
            z / scale,
        ]))
    }
    /// Normalize and canonicalize finite components whose squared norm neither
    /// overflows nor underflows.
    fn unit_from([w, x, y, z]: [f64; 4]) -> Self {
        let n = (w * w + x * x + y * y + z * z).sqrt();
        Self {
            w: w / n,
            x: x / n,
            y: y / n,
            z: z / n,
        }
        .canonicalize()
    }
    pub fn from_rotation_vector(omega: Vec3) -> Result<Self, EvalError> {
        if !omega.is_finite() {
            return Err(EvalError::NonFinite("rotation"));
        }
        let phi = omega.norm();
        if !phi.is_finite() {
            return Err(EvalError::NonFinite("rotation norm"));
        }
        let (w, s) = if phi < 1e-8 {
            let p = phi * phi;
            (
                1.0 - p / 8.0 + p * p / 384.0,
                0.5 - p / 48.0 + p * p / 3840.0,
            )
        } else {
            ((phi / 2.0).cos(), (phi / 2.0).sin() / phi)
        };
        Self::new_normalized(w, omega.x * s, omega.y * s, omega.z * s)
    }
    /// The rotation vector of norm at most `pi`. `q` and `-q` give the same
    /// vector, also for half turns where `w == 0`.
    pub fn to_rotation_vector(&self) -> Vec3 {
        let q = self.canonicalize();
        let v = Vec3::new(q.x, q.y, q.z);
        let n = v.norm();
        if n < 1e-12 {
            v * 2.0
        } else {
            v * (2.0 * n.atan2(q.w) / n)
        }
    }
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        // Both factors are unit quaternions, so the product has norm one up to
        // roundoff and can be renormalized without a failure path.
        Self::unit_from([
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        ])
    }
    pub fn conjugate(self) -> Self {
        Self {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
        .canonicalize()
    }
    pub fn rotate_vec(self, v: Vec3) -> Vec3 {
        let q = Vec3::new(self.x, self.y, self.z);
        let t = q.cross(v) * 2.0;
        v + t * self.w + q.cross(t)
    }
    fn valid(self) -> bool {
        let n = self.w.hypot(self.x).hypot(self.y).hypot(self.z);
        n.is_finite() && (n - 1.0).abs() <= 1e-12
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub translation: Vec3,
    pub orientation: UnitQuaternion,
    pub torsions: Vec<f64>,
}
impl Pose {
    pub fn dof(&self) -> usize {
        6 + self.torsions.len()
    }
    pub fn identity(n: usize) -> Self {
        Self {
            translation: Vec3::ZERO,
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.0; n],
        }
    }
    pub fn validate(&self) -> Result<(), EvalError> {
        if !self.translation.is_finite() || !self.torsions.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("pose"));
        }
        if !self.orientation.valid() {
            return Err(EvalError::InvalidInput(
                "orientation must be a finite unit quaternion",
            ));
        }
        Ok(())
    }
    /// Apply the tangent increment `[dt (angstrom), domega (radian, world
    /// frame), dtheta (radian)]` of length [`Self::dof`]: translation and
    /// torsions add, orientation becomes `Exp(domega) * Q`, and torsions are
    /// wrapped into `(-pi, pi]`.
    ///
    /// A gradient from [`MolecularKinematics::project_gradient`] is the
    /// derivative with respect to this increment at zero, and is valid only for
    /// coordinates satisfying `current_coords == apply_pose(self)`.
    pub fn retract(&self, delta: &[f64]) -> Result<Self, EvalError> {
        self.validate()?;
        dimension(self.dof(), delta.len())?;
        if !delta.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("pose increment"));
        }
        let translation = self.translation + Vec3::new(delta[0], delta[1], delta[2]);
        let orientation =
            UnitQuaternion::from_rotation_vector(Vec3::new(delta[3], delta[4], delta[5]))?
                .mul(self.orientation);
        let torsions = self
            .torsions
            .iter()
            .zip(&delta[6..])
            .map(|(a, b)| wrap_angle_pi(a + b))
            .collect::<Result<_, _>>()?;
        let result = Self {
            translation,
            orientation,
            torsions,
        };
        result.validate()?;
        Ok(result)
    }
    pub fn tangent_displacement(from: &Self, to: &Self) -> Result<Vec<f64>, EvalError> {
        from.validate()?;
        to.validate()?;
        dimension(from.dof(), to.dof())?;
        let t = to.translation - from.translation;
        let r = to
            .orientation
            .mul(from.orientation.conjugate())
            .to_rotation_vector();
        let mut d = vec![t.x, t.y, t.z, r.x, r.y, r.z];
        for (a, b) in from.torsions.iter().zip(&to.torsions) {
            d.push(wrap_angle_pi(b - a)?);
        }
        if !d.iter().all(|x| x.is_finite()) {
            return Err(EvalError::NonFinite("pose displacement"));
        }
        Ok(d)
    }
}
/// When a quasi-Newton optimizer working in world-frame tangent coordinates
/// should discard its history. No molecular optimizer here uses it yet: a
/// [`LocalChart`] solve keeps one fixed coordinate system and needs no transport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HistoryTransportPolicy {
    /// Reset when the rotational step is longer than `threshold_rad`.
    ResetOnLargeRotation {
        threshold_rad: f64,
    },
    AlwaysReset,
    /// Keep history for every finite step.
    EuclideanTangent,
}
/// Whether history should be discarded after a rotational step `delta_rot`
/// (radians). A non-finite step, or a negative or non-finite threshold, always
/// resets.
pub fn should_reset_history(delta_rot: Vec3, policy: HistoryTransportPolicy) -> bool {
    if !delta_rot.is_finite() {
        return true;
    }
    match policy {
        HistoryTransportPolicy::AlwaysReset => true,
        HistoryTransportPolicy::EuclideanTangent => false,
        HistoryTransportPolicy::ResetOnLargeRotation { threshold_rad } => {
            !threshold_rad.is_finite() || threshold_rad < 0.0 || delta_rot.norm() > threshold_rad
        }
    }
}
/// World-frame tangent coordinates share the same axes at every pose, so a
/// rotational gradient is transported unchanged under every policy. Resetting
/// for a large step is an optional optimizer policy.
pub fn transport_tangent_gradient(
    _delta_rot: Vec3,
    grad_rot: Vec3,
    _policy: HistoryTransportPolicy,
) -> Vec3 {
    grad_rot
}

/// Below this rotation angle (radians) the Jacobian coefficients use Taylor
/// series; the closed forms lose relative accuracy like `epsilon / r^2`.
const JACOBIAN_SERIES_RADIUS: f64 = 1e-2;

/// `a = (1 - cos r) / r^2` and `b = (r - sin r) / r^3`.
fn left_jacobian_coefficients(r: f64) -> (f64, f64) {
    if r < JACOBIAN_SERIES_RADIUS {
        let p = r * r;
        (
            0.5 - p / 24.0 + p * p / 720.0,
            1.0 / 6.0 - p / 120.0 + p * p / 5040.0,
        )
    } else {
        // 1 - cos r = 2 sin^2(r/2), without cancellation.
        let half = (0.5 * r).sin() / r;
        (2.0 * half * half, (r - r.sin()) / (r * r * r))
    }
}

/// `J_left(phi) v = v + a (phi x v) + b phi x (phi x v)`.
fn left_jacobian_mul(phi: Vec3, v: Vec3) -> Vec3 {
    let (a, b) = left_jacobian_coefficients(phi.norm());
    let kv = phi.cross(v);
    v + kv * a + phi.cross(kv) * b
}

/// Rows of the SO(3) left Jacobian
/// `I + ((1 - cos r)/r^2) K + ((r - sin r)/r^3) K^2`, where `K v = phi x v` and
/// `r = ||phi||`. It satisfies
/// `Exp(phi + e d) = Exp(e J_left(phi) d) Exp(phi) + O(e^2)`.
///
/// Non-finite input gives non-finite output.
pub fn left_jacobian_so3(phi: Vec3) -> [Vec3; 3] {
    // Row i of J is J^T e_i.
    [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ]
    .map(|axis| left_jacobian_transpose_mul(phi, axis))
}

/// `J_left(phi)^T v`, which equals `J_left(-phi) v` because `K` is skew. It
/// pulls a derivative with respect to a world-frame tangent rotation back to a
/// derivative with respect to the rotation vector `phi`.
pub fn left_jacobian_transpose_mul(phi: Vec3, v: Vec3) -> Vec3 {
    left_jacobian_mul(-phi, v)
}

/// Fixed Euclidean coordinates around a base pose `(t0, Q0, theta0)`.
///
/// Coordinates are `z = [delta_t (angstrom), phi (radian), eta (radian)]` with
/// `t = t0 + delta_t`, `Q = Exp(phi) * Q0` and `theta = theta0 + eta`. They are
/// never wrapped, so differences of two chart points are meaningful optimizer
/// steps; only the torsions of the resulting [`Pose`] are wrapped. The chart is
/// restricted to `||phi|| < pi`. Here `t` is [`Pose::translation`], the offset
/// of the pivot from its reference position.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalChart {
    base: Pose,
}
impl LocalChart {
    /// Exclusive bound on `||phi||` in radians.
    pub const ROTATION_RADIUS: f64 = PI;

    pub fn new(base: Pose) -> Result<Self, EvalError> {
        base.validate()?;
        Ok(Self { base })
    }
    pub fn base(&self) -> &Pose {
        &self.base
    }
    pub fn dimension(&self) -> usize {
        self.base.dof()
    }
    /// The rotation part of `z`, after checking length, finiteness and radius.
    fn rotation(&self, z: &[f64]) -> Result<Vec3, EvalError> {
        dimension(self.dimension(), z.len())?;
        if !z.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("chart coordinates"));
        }
        let phi = Vec3::new(z[3], z[4], z[5]);
        if phi.norm() >= Self::ROTATION_RADIUS {
            return Err(EvalError::OutOfDomain(
                "chart rotation must have norm below pi",
            ));
        }
        Ok(phi)
    }
    /// The pose at `z`. [`EvalError::OutOfDomain`] for `||phi|| >= pi`.
    pub fn pose_at(&self, z: &[f64]) -> Result<Pose, EvalError> {
        let phi = self.rotation(z)?;
        let torsions = self
            .base
            .torsions
            .iter()
            .zip(&z[6..])
            .map(|(base, eta)| wrap_angle_pi(base + eta))
            .collect::<Result<_, _>>()?;
        let pose = Pose {
            translation: self.base.translation + Vec3::new(z[0], z[1], z[2]),
            orientation: UnitQuaternion::from_rotation_vector(phi)?.mul(self.base.orientation),
            torsions,
        };
        pose.validate()?;
        Ok(pose)
    }
    /// Convert the derivative with respect to a [`Pose::retract`] increment at
    /// `pose_at(z)` into the derivative with respect to `z`:
    /// `g_delta_t = g_t`, `g_phi = J_left(phi)^T g_omega`, `g_eta = g_theta`.
    /// `out` is left unchanged on error.
    pub fn pullback_gradient(
        &self,
        z: &[f64],
        tangent_gradient: &[f64],
        out: &mut [f64],
    ) -> Result<(), EvalError> {
        let phi = self.rotation(z)?;
        dimension(self.dimension(), tangent_gradient.len())?;
        dimension(self.dimension(), out.len())?;
        if !tangent_gradient.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("tangent gradient"));
        }
        let rotational = left_jacobian_transpose_mul(
            phi,
            Vec3::new(
                tangent_gradient[3],
                tangent_gradient[4],
                tangent_gradient[5],
            ),
        );
        if !rotational.is_finite() {
            return Err(EvalError::NonFinite("chart gradient"));
        }
        out.copy_from_slice(tangent_gradient);
        out[3..6].copy_from_slice(&[rotational.x, rotational.y, rotational.z]);
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TorsionJoint {
    pub parent_atom: usize,
    pub child_atom: usize,
    pub moving_atoms: Vec<usize>,
}
/// Reference geometry and torsion tree of one molecule. The fields are private
/// so that the invariants checked by [`Self::new`] (index bounds, distinct and
/// separated axis atoms, parent-before-child laminar subtrees) always hold.
#[derive(Clone, Debug, PartialEq)]
pub struct MolecularKinematics {
    reference_coords: Vec<Vec3>,
    pivot_ref: Vec3,
    joints: Vec<TorsionJoint>,
}
fn dimension(expected: usize, actual: usize) -> Result<(), EvalError> {
    if expected != actual {
        Err(EvalError::Dimension { expected, actual })
    } else {
        Ok(())
    }
}
impl MolecularKinematics {
    pub fn new(
        reference_coords: Vec<Vec3>,
        pivot_ref: Vec3,
        joints: Vec<TorsionJoint>,
    ) -> Result<Self, EvalError> {
        if reference_coords.is_empty() {
            return Err(EvalError::InvalidInput("empty molecule"));
        }
        if !pivot_ref.is_finite() || !reference_coords.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("reference geometry"));
        }
        let mut sets = Vec::new();
        for j in &joints {
            if j.parent_atom >= reference_coords.len()
                || j.child_atom >= reference_coords.len()
                || j.moving_atoms.iter().any(|&a| a >= reference_coords.len())
            {
                return Err(EvalError::InvalidInput("joint index out of bounds"));
            }
            if j.parent_atom == j.child_atom {
                return Err(EvalError::InvalidInput("joint endpoints coincide"));
            }
            (reference_coords[j.child_atom] - reference_coords[j.parent_atom])
                .try_normalize(1e-6)?;
            let set: BTreeSet<_> = j.moving_atoms.iter().copied().collect();
            if set.len() != j.moving_atoms.len() || set.contains(&j.parent_atom) {
                return Err(EvalError::InvalidInput("invalid moving subtree"));
            }
            let mut subtree = set;
            subtree.insert(j.child_atom);
            sets.push(subtree);
        }
        for i in 0..joints.len() {
            for j in i + 1..joints.len() {
                let a = &sets[i];
                let b = &sets[j];
                let nested =
                    a.contains(&joints[j].parent_atom) || a.contains(&joints[j].child_atom);
                let reverse =
                    b.contains(&joints[i].parent_atom) || b.contains(&joints[i].child_atom);
                if reverse
                    || (nested
                        && (!a.contains(&joints[j].parent_atom)
                            || !a.contains(&joints[j].child_atom)
                            || !b.is_subset(a)
                            || a == b))
                    || (!nested && !a.is_disjoint(b))
                {
                    return Err(EvalError::InvalidInput(
                        "non-laminar or unordered torsion tree",
                    ));
                }
            }
        }
        Ok(Self {
            reference_coords,
            pivot_ref,
            joints,
        })
    }
    /// Reference positions in prepared atom order.
    pub fn reference_coords(&self) -> &[Vec3] {
        &self.reference_coords
    }
    /// The fixed rotation anchor `c0`.
    pub fn pivot_ref(&self) -> Vec3 {
        self.pivot_ref
    }
    /// Joints in parent-before-child order.
    pub fn joints(&self) -> &[TorsionJoint] {
        &self.joints
    }
    pub fn apply_pose(&self, pose: &Pose, out_coords: &mut [Vec3]) -> Result<(), EvalError> {
        pose.validate()?;
        dimension(self.joints.len(), pose.torsions.len())?;
        dimension(self.reference_coords.len(), out_coords.len())?;
        out_coords.copy_from_slice(&self.reference_coords);
        for (j, &angle) in self.joints.iter().zip(&pose.torsions) {
            if angle != 0.0 {
                let u =
                    (out_coords[j.child_atom] - out_coords[j.parent_atom]).try_normalize(1e-6)?;
                let o = out_coords[j.child_atom];
                let (s, c) = angle.sin_cos();
                for &a in &j.moving_atoms {
                    let v = out_coords[a] - o;
                    out_coords[a] = o + v * c + u.cross(v) * s + u * (u.dot(v) * (1.0 - c));
                }
            }
        }
        if pose.orientation != UnitQuaternion::IDENTITY || pose.translation != Vec3::ZERO {
            for x in out_coords.iter_mut() {
                *x = pose.orientation.rotate_vec(*x - self.pivot_ref)
                    + self.pivot_ref
                    + pose.translation;
            }
        }
        if !out_coords.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("transformed coordinates"));
        }
        Ok(())
    }
    /// Convert Cartesian derivatives (not forces) into the derivative with
    /// respect to a [`Pose::retract`] increment at zero, laid out as
    /// `[translation (per angstrom), world rotation (per radian), torsions
    /// (per radian)]`.
    ///
    /// Precondition: `current_coords == apply_pose(pose)`. Only lengths and
    /// finiteness are checked; coordinates from another pose give a wrong
    /// gradient without an error.
    pub fn project_gradient(
        &self,
        pose: &Pose,
        current_coords: &[Vec3],
        atom_gradients: &[Vec3],
        out_param_grad: &mut [f64],
    ) -> Result<(), EvalError> {
        pose.validate()?;
        dimension(self.joints.len(), pose.torsions.len())?;
        dimension(self.reference_coords.len(), current_coords.len())?;
        dimension(self.reference_coords.len(), atom_gradients.len())?;
        dimension(pose.dof(), out_param_grad.len())?;
        if !current_coords
            .iter()
            .chain(atom_gradients)
            .all(|v| v.is_finite())
        {
            return Err(EvalError::NonFinite("coordinates or gradients"));
        }
        let c = self.pivot_ref + pose.translation;
        let mut t = Vec3::ZERO;
        let mut r = Vec3::ZERO;
        for (&x, &g) in current_coords.iter().zip(atom_gradients) {
            t = t + g;
            r = r + (x - c).cross(g);
        }
        out_param_grad[..6].copy_from_slice(&[t.x, t.y, t.z, r.x, r.y, r.z]);
        for (k, j) in self.joints.iter().enumerate() {
            let u = (current_coords[j.child_atom] - current_coords[j.parent_atom])
                .try_normalize(1e-6)?;
            let o = current_coords[j.child_atom];
            let torque = j.moving_atoms.iter().fold(Vec3::ZERO, |v, &a| {
                v + (current_coords[a] - o).cross(atom_gradients[a])
            });
            out_param_grad[6 + k] = u.dot(torque);
        }
        if !out_param_grad.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("projected gradient"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn geometry(n: usize) -> MolecularKinematics {
        let x = vec![
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(2.0, 2.0, 3.0),
            Vec3::new(2.0, 3.0, 3.0),
            Vec3::new(3.0, 3.0, 4.0),
            Vec3::new(4.0, 3.5, 4.0),
        ];
        let mut j = vec![];
        if n > 0 {
            j.push(TorsionJoint {
                parent_atom: 0,
                child_atom: 1,
                moving_atoms: vec![1, 2, 3, 4],
            });
        }
        if n > 1 {
            j.push(TorsionJoint {
                parent_atom: 2,
                child_atom: 3,
                moving_atoms: vec![3, 4],
            });
        }
        MolecularKinematics::new(x, Vec3::new(1.5, 2.0, 3.0), j).unwrap()
    }
    fn energy(x: &[Vec3]) -> f64 {
        x.iter()
            .enumerate()
            .map(|(i, v)| {
                let target = Vec3::new(i as f64 * 0.3, -0.4, 0.7);
                (*v - target).norm_sq() * 0.5
            })
            .sum()
    }
    fn check_gradient(k: &MolecularKinematics, p: &Pose) {
        let mut x = vec![Vec3::ZERO; k.reference_coords.len()];
        k.apply_pose(p, &mut x).unwrap();
        let g: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, v)| *v - Vec3::new(i as f64 * 0.3, -0.4, 0.7))
            .collect();
        let mut projected = vec![0.0; p.dof()];
        k.project_gradient(p, &x, &g, &mut projected).unwrap();
        let h = 1e-6;
        for i in 0..p.dof() {
            let mut d = vec![0.0; p.dof()];
            d[i] = h;
            let plus = p.retract(&d).unwrap();
            d[i] = -h;
            let minus = p.retract(&d).unwrap();
            let mut a = x.clone();
            let mut b = x.clone();
            k.apply_pose(&plus, &mut a).unwrap();
            k.apply_pose(&minus, &mut b).unwrap();
            let numerical = (energy(&a) - energy(&b)) / (2.0 * h);
            assert!(
                (numerical - projected[i]).abs() < 1e-7,
                "{i}: {numerical} != {}",
                projected[i]
            );
        }
    }
    #[test]
    fn finite_differences_and_distance_invariants() {
        for n in 0..=2 {
            let k = geometry(n);
            let mut identity = vec![Vec3::ZERO; 5];
            k.apply_pose(&Pose::identity(n), &mut identity).unwrap();
            assert_eq!(identity, k.reference_coords);
            for q in [
                UnitQuaternion::from_rotation_vector(Vec3::new(1e-10, 0.0, 0.0)).unwrap(),
                UnitQuaternion::new_normalized(0.0, 1.0, 0.0, 0.0).unwrap(),
                UnitQuaternion::from_rotation_vector(Vec3::new(2.0, -1.2, 0.7)).unwrap(),
            ] {
                let p = Pose {
                    translation: Vec3::new(0.2, -0.7, 0.3),
                    orientation: q,
                    torsions: (0..n)
                        .map(|i| if i == 0 { PI - 1e-8 } else { -0.9 })
                        .collect(),
                };
                check_gradient(&k, &p);
            }
        }
        let k = geometry(0);
        let p = Pose {
            translation: Vec3::new(2.0, -1.0, 3.0),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(1.2, -0.8, 0.4)).unwrap(),
            torsions: vec![],
        };
        let mut out = vec![Vec3::ZERO; 5];
        k.apply_pose(&p, &mut out).unwrap();
        for i in 0..5 {
            for j in 0..i {
                assert!(
                    ((out[i] - out[j]).norm()
                        - (k.reference_coords[i] - k.reference_coords[j]).norm())
                    .abs()
                        < 1e-12
                );
            }
        }
        let k = geometry(1);
        let mut out = vec![Vec3::ZERO; 5];
        let mut p = Pose::identity(1);
        p.torsions[0] = 1.1;
        k.apply_pose(&p, &mut out).unwrap();
        assert_eq!(out[0], k.reference_coords[0]);
        for i in 1..5 {
            for j in 1..i {
                assert!(
                    ((out[i] - out[j]).norm()
                        - (k.reference_coords[i] - k.reference_coords[j]).norm())
                    .abs()
                        < 1e-12
                );
            }
        }
    }
    #[test]
    fn displacement_and_invalid_inputs() {
        let mut a = Pose::identity(1);
        a.torsions[0] = PI - 0.01;
        let mut b = a.clone();
        b.torsions[0] = -PI + 0.01;
        // Constructed directly to bypass canonicalization.
        b.orientation = UnitQuaternion {
            w: -1.0,
            x: -0.0,
            y: -0.0,
            z: -0.0,
        };
        let d = Pose::tangent_displacement(&a, &b).unwrap();
        assert!(d[3..6].iter().all(|x| x.abs() < 1e-12));
        assert!((d[6] - 0.02).abs() < 1e-12);
        assert_eq!(wrap_angle_pi(-PI).unwrap(), PI);
        assert!(wrap_angle_pi(f64::NAN).is_err());
        assert!(Vec3::ZERO.try_normalize(0.0).is_err());
        assert!(UnitQuaternion::new_normalized(0.0, 0.0, 0.0, 0.0).is_err());
        assert!(a.retract(&[0.0]).is_err());
        let k = geometry(2);
        let mut bad = k.joints.clone();
        bad.reverse();
        assert!(MolecularKinematics::new(k.reference_coords.clone(), k.pivot_ref, bad).is_err());
        let mut bad = k.joints.clone();
        bad[1].moving_atoms = vec![0, 4];
        assert!(MolecularKinematics::new(k.reference_coords.clone(), k.pivot_ref, bad).is_err());
        let mut coords = k.reference_coords.clone();
        coords[1] = coords[0];
        assert!(MolecularKinematics::new(coords, k.pivot_ref, k.joints.clone()).is_err());
        assert!(MolecularKinematics::new(
            k.reference_coords,
            Vec3::new(f64::NAN, 0.0, 0.0),
            k.joints
        )
        .is_err());
    }

    #[test]
    fn antipodal_half_turns_have_one_rotation_vector() {
        for axis in [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -0.6, 0.8],
        ] {
            let [x, y, z] = axis;
            let q = UnitQuaternion { w: 0.0, x, y, z };
            let negated = UnitQuaternion {
                w: -0.0,
                x: -x,
                y: -y,
                z: -z,
            };
            let a = q.to_rotation_vector();
            assert_eq!(a, negated.to_rotation_vector(), "{axis:?}");
            assert!((a.norm() - PI).abs() < 1e-12);
            // Through the public constructor, up to renormalization roundoff.
            let public = UnitQuaternion::new_normalized(0.0, -x, -y, -z).unwrap();
            assert!((public.to_rotation_vector() - a).norm() < 1e-14);
        }
    }

    #[test]
    fn products_stay_unit_and_accessors_agree() {
        let step = UnitQuaternion::from_rotation_vector(Vec3::new(0.7, -1.9, 0.4)).unwrap();
        let mut q = UnitQuaternion::IDENTITY;
        for _ in 0..10_000 {
            q = step.mul(q);
            assert!(q.valid());
        }
        assert_eq!(q.as_array(), [q.w(), q.x(), q.y(), q.z()]);
    }

    #[test]
    fn history_policies_reset_safely() {
        use HistoryTransportPolicy::{AlwaysReset, EuclideanTangent, ResetOnLargeRotation};
        let small = Vec3::new(0.1, 0.0, 0.0);
        let large = Vec3::new(0.0, 0.6, 0.0);
        let limited = ResetOnLargeRotation { threshold_rad: 0.5 };
        assert!(should_reset_history(small, AlwaysReset));
        assert!(!should_reset_history(large, EuclideanTangent));
        assert!(!should_reset_history(small, limited));
        assert!(should_reset_history(large, limited));
        assert!(!should_reset_history(Vec3::new(0.5, 0.0, 0.0), limited));
        for bad in [f64::NAN, f64::INFINITY] {
            for policy in [AlwaysReset, EuclideanTangent, limited] {
                assert!(should_reset_history(Vec3::new(0.0, bad, 0.0), policy));
            }
        }
        for threshold_rad in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(should_reset_history(
                small,
                ResetOnLargeRotation { threshold_rad }
            ));
        }
        let gradient = Vec3::new(1.5, -2.0, 0.25);
        for policy in [AlwaysReset, EuclideanTangent, limited] {
            assert_eq!(
                transport_tangent_gradient(large, gradient, policy),
                gradient
            );
        }
    }

    fn matrix_mul(rows: [Vec3; 3], v: Vec3) -> Vec3 {
        Vec3::new(rows[0].dot(v), rows[1].dot(v), rows[2].dot(v))
    }

    /// `Exp(phi + h d) Exp(phi)^-1 = Exp(h J d) + O(h^2)`, and the transpose
    /// helper is the adjoint of the same matrix.
    #[test]
    fn left_jacobian_matches_the_exponential_map() {
        let direction = Vec3::new(-0.3, 0.8, 0.5);
        let other = Vec3::new(1.1, 0.2, -0.7);
        for r in [0.0, 1e-9, 9.99e-3, 1.001e-2, 0.7, 2.4, 3.1] {
            let phi = Vec3::new(2.0, -1.0, 2.0) * (r / 3.0);
            let rows = left_jacobian_so3(phi);
            let h = 1e-6;
            let at = |s: f64| UnitQuaternion::from_rotation_vector(phi + direction * s).unwrap();
            let base = at(0.0).conjugate();
            let numerical = (at(h).mul(base).to_rotation_vector()
                - at(-h).mul(base).to_rotation_vector())
                * (0.5 / h);
            let analytic = matrix_mul(rows, direction);
            assert!(
                (numerical - analytic).norm() < 1e-8,
                "{r}: {numerical:?} {analytic:?}"
            );
            let transposed = left_jacobian_transpose_mul(phi, other);
            assert!((transposed.dot(direction) - other.dot(analytic)).abs() < 1e-14);
        }
        assert_eq!(left_jacobian_transpose_mul(Vec3::ZERO, other), other);
    }

    /// Series and closed forms must meet at the switching radius.
    #[test]
    fn left_jacobian_coefficients_are_continuous() {
        let below = left_jacobian_coefficients(JACOBIAN_SERIES_RADIUS * (1.0 - 1e-12));
        let above = left_jacobian_coefficients(JACOBIAN_SERIES_RADIUS);
        assert!((below.0 - above.0).abs() < 1e-13);
        // The closed form of b carries about 6 epsilon / r^2 of roundoff.
        assert!((below.1 - above.1).abs() < 1e-11);
        assert_eq!(left_jacobian_coefficients(0.0), (0.5, 1.0 / 6.0));
    }

    #[test]
    fn local_chart_gradient_matches_finite_differences() {
        let k = geometry(2);
        let base = Pose {
            translation: Vec3::new(0.4, -0.3, 0.2),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(1.0, 0.5, -0.8)).unwrap(),
            torsions: vec![PI - 0.05, -1.2],
        };
        let chart = LocalChart::new(base.clone()).unwrap();
        assert_eq!(chart.dimension(), 8);
        assert_eq!(chart.pose_at(&[0.0; 8]).unwrap(), base);
        // ||phi|| = 0.7, and the first torsion crosses the wrap.
        let z = [0.3, -0.2, 0.5, 0.2, -0.3, 0.6, 0.15, -0.4];
        let value = |z: &[f64]| {
            let mut x = vec![Vec3::ZERO; 5];
            k.apply_pose(&chart.pose_at(z).unwrap(), &mut x).unwrap();
            energy(&x)
        };
        let pose = chart.pose_at(&z).unwrap();
        let mut x = vec![Vec3::ZERO; 5];
        k.apply_pose(&pose, &mut x).unwrap();
        let cartesian: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, v)| *v - Vec3::new(i as f64 * 0.3, -0.4, 0.7))
            .collect();
        let mut tangent = [0.0; 8];
        k.project_gradient(&pose, &x, &cartesian, &mut tangent)
            .unwrap();
        let mut gradient = [0.0; 8];
        chart
            .pullback_gradient(&z, &tangent, &mut gradient)
            .unwrap();
        let h = 1e-6;
        for i in 0..8 {
            let (mut plus, mut minus) = (z, z);
            plus[i] += h;
            minus[i] -= h;
            let numerical = (value(&plus) - value(&minus)) / (2.0 * h);
            assert!(
                (numerical - gradient[i]).abs() < 1e-7,
                "{i}: {numerical} != {}",
                gradient[i]
            );
        }
        // The check discriminates against skipping the Jacobian.
        assert!((3..6).any(|i| (tangent[i] - gradient[i]).abs() > 1e-2));
    }

    #[test]
    fn local_chart_rejects_points_outside_its_domain() {
        let chart = LocalChart::new(Pose::identity(1)).unwrap();
        let mut out = [7.0; 7];
        for phi in [PI, PI + 0.1, 100.0] {
            let z = [0.0, 0.0, 0.0, 0.0, phi, 0.0, 0.0];
            assert!(matches!(chart.pose_at(&z), Err(EvalError::OutOfDomain(_))));
            assert!(matches!(
                chart.pullback_gradient(&z, &[0.0; 7], &mut out),
                Err(EvalError::OutOfDomain(_))
            ));
        }
        assert!(chart
            .pose_at(&[0.0, 0.0, 0.0, PI - 1e-9, 0.0, 0.0, 0.0])
            .is_ok());
        for index in 0..7 {
            let mut z = [0.0; 7];
            z[index] = f64::NAN;
            assert!(matches!(chart.pose_at(&z), Err(EvalError::NonFinite(_))));
        }
        let mut bad = [0.0; 7];
        bad[6] = f64::INFINITY;
        assert!(chart.pullback_gradient(&[0.0; 7], &bad, &mut out).is_err());
        assert_eq!(out, [7.0; 7]);
        assert!(chart.pose_at(&[0.0; 6]).is_err());
        let mut invalid = Pose::identity(0);
        invalid.translation.x = f64::NAN;
        assert!(LocalChart::new(invalid).is_err());
    }
}
