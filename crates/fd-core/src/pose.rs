//! Pose retraction and Cartesian gradient projection. Rotation increments are
//! world-frame (right-trivialized): Exp(delta) multiplies the pose on the left.
use crate::{EvalError, Vec3};
use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};

#[inline]
pub fn wrap_angle_pi(angle: f64) -> Result<f64, EvalError> {
    if angle > -PI && angle <= PI {
        return Ok(angle);
    }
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
    /// Preserve the rounding of an already unit-length external rotation.
    pub fn from_unit_components([w, x, y, z]: [f64; 4]) -> Result<Self, EvalError> {
        let q = Self { w, x, y, z };
        if !q.valid() {
            return Err(EvalError::InvalidInput("expected unit quaternion"));
        }
        Ok(q.canonicalize())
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
        let mut result = Self::identity(0);
        self.retract_into(delta, &mut result)?;
        Ok(result)
    }
    /// As `retract`, reusing trial torsion storage. Discard the output on error.
    pub fn retract_into(&self, delta: &[f64], result: &mut Self) -> Result<(), EvalError> {
        self.validate()?;
        dimension(self.dof(), delta.len())?;
        if !delta.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("pose increment"));
        }
        let translation = self.translation + Vec3::new(delta[0], delta[1], delta[2]);
        let orientation =
            UnitQuaternion::from_rotation_vector(Vec3::new(delta[3], delta[4], delta[5]))?
                .mul(self.orientation);
        result.translation = translation;
        result.orientation = orientation;
        result.torsions.clear();
        result.torsions.reserve(self.torsions.len());
        for (a, b) in self.torsions.iter().zip(&delta[6..]) {
            result.torsions.push(wrap_angle_pi(a + b)?);
        }
        result.validate()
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
    /// Derived rigid-fragment ownership; `None` selects the reference path.
    tree: Option<FragmentTree>,
}

/// Largest torsion count handled by the allocation-free fragment-tree passes.
const TREE_MAX_JOINTS: usize = 64;

/// Immutable ownership derived from the validated laminar joints. Fragment
/// `k < T` is the rigid body moved by joint `k` and everything nested in it;
/// fragment `T` is the root body.
#[derive(Clone, Debug, PartialEq)]
struct FragmentTree {
    /// Nearest enclosing joint of each joint (`joints.len()` for the root body).
    enclosing: Vec<u32>,
    /// Deepest joint whose moving set contains each atom (`joints.len()` = root).
    owner: Vec<u32>,
    /// Precomputed reference-frame `(unit_axis, child_origin)` per joint.
    local_axes: Vec<(Vec3, Vec3)>,
}

impl FragmentTree {
    /// Build the tree, or return `None` when the moving sets are not strictly
    /// nested the way a bond tree is (the reference path stays exact).
    fn build(reference_coords: &[Vec3], joints: &[TorsionJoint]) -> Option<Self> {
        let atoms = reference_coords.len();
        if joints.len() > TREE_MAX_JOINTS {
            return None;
        }
        let mut local_axes = Vec::with_capacity(joints.len());
        for j in joints {
            let o = reference_coords[j.child_atom];
            let u = (o - reference_coords[j.parent_atom])
                .try_normalize(1e-6)
                .ok()?;
            local_axes.push((u, o));
        }
        let moving: Vec<BTreeSet<usize>> = joints
            .iter()
            .map(|j| j.moving_atoms.iter().copied().collect())
            .collect();
        let root = joints.len() as u32;
        let mut enclosing = vec![root; joints.len()];
        for (k, j) in joints.iter().enumerate() {
            for i in (0..k).rev() {
                let ji = &joints[i];
                let in_i = |a: usize| a == ji.child_atom || moving[i].contains(&a);
                if in_i(j.parent_atom) && in_i(j.child_atom) {
                    if !moving[k].is_subset(&moving[i]) {
                        return None;
                    }
                    enclosing[k] = i as u32;
                    break;
                }
            }
        }
        let mut owner = vec![root; atoms];
        for (k, set) in moving.iter().enumerate() {
            for &a in set {
                owner[a] = k as u32;
            }
        }
        // Every atom must be moved by exactly the chain of its owner's ancestors.
        for (k, set) in moving.iter().enumerate() {
            for &a in set {
                let mut o = owner[a];
                while o != root && o as usize != k {
                    o = enclosing[o as usize];
                }
                if o == root {
                    return None;
                }
            }
        }
        Some(Self {
            enclosing,
            owner,
            local_axes,
        })
    }
}

/// `x -> m x + t`; `identity` marks the exact identity so untouched fragments
/// are copied bit-for-bit (matches baseline `apply_pose` FP64 order exactly).
#[derive(Clone, Copy)]
struct ExactAffine {
    m: [[f64; 3]; 3],
    t: Vec3,
    identity: bool,
}

impl ExactAffine {
    const IDENTITY: Self = Self {
        m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        t: Vec3::ZERO,
        identity: true,
    };

    fn apply(&self, x: Vec3) -> Vec3 {
        if self.identity {
            return x;
        }
        mat_vec(&self.m, x) + self.t
    }

    /// `p -> o + r (self(p) - o)`: rotate the image about the point `o`.
    fn rotated_about(&self, r: &[[f64; 3]; 3], o: Vec3) -> Self {
        let mut m = [[0.0; 3]; 3];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = r[i][0] * self.m[0][j] + r[i][1] * self.m[1][j] + r[i][2] * self.m[2][j];
            }
        }
        Self {
            m,
            t: o + mat_vec(r, self.t - o),
            identity: false,
        }
    }
}

/// `x -> m x + t` without an identity flag for `apply_pose_fast`.
#[derive(Clone, Copy)]
struct Affine {
    m: [[f64; 3]; 3],
    t: Vec3,
}

impl Affine {
    const IDENTITY: Self = Self {
        m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        t: Vec3::ZERO,
    };

    #[inline(always)]
    fn apply(&self, x: Vec3) -> Vec3 {
        mat_vec(&self.m, x) + self.t
    }

    /// Compose on the right with a local rotation `R` about reference point `o`:
    /// `p -> self(o + R (p - o)) = (self.m * R) p + (self(o) - (self.m * R) o)`.
    #[inline]
    fn mul_local_rot(&self, r: &[[f64; 3]; 3], o: Vec3) -> Self {
        let mut m = [[0.0; 3]; 3];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = self.m[i][0] * r[0][j] + self.m[i][1] * r[1][j] + self.m[i][2] * r[2][j];
            }
        }
        Self {
            m,
            t: self.apply(o) - mat_vec(&m, o),
        }
    }
}

#[inline(always)]
fn mat_vec(m: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

/// Rodrigues rotation matrix about the unit axis `u`.
fn axis_angle_matrix(u: Vec3, sin: f64, cos: f64) -> [[f64; 3]; 3] {
    let k = 1.0 - cos;
    [
        [
            cos + u.x * u.x * k,
            u.x * u.y * k - u.z * sin,
            u.x * u.z * k + u.y * sin,
        ],
        [
            u.y * u.x * k + u.z * sin,
            cos + u.y * u.y * k,
            u.y * u.z * k - u.x * sin,
        ],
        [
            u.z * u.x * k - u.y * sin,
            u.z * u.y * k + u.x * sin,
            cos + u.z * u.z * k,
        ],
    ]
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
        let tree = FragmentTree::build(&reference_coords, &joints);
        Ok(Self {
            reference_coords,
            pivot_ref,
            joints,
            tree,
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
    /// Convert a world-frame pose (`translation` = absolute root anchor position)
    /// into the kinematics frame (`translation` = offset from `pivot_ref()`).
    pub fn world_pose_to_kinematics(&self, world_pose: &Pose) -> Pose {
        Pose {
            translation: world_pose.translation - self.pivot_ref,
            orientation: world_pose.orientation,
            torsions: world_pose.torsions.clone(),
        }
    }
    /// As [`Self::world_pose_to_kinematics`], reusing `out`'s torsion buffer.
    pub fn world_pose_to_kinematics_into(&self, world_pose: &Pose, out: &mut Pose) {
        out.translation = world_pose.translation - self.pivot_ref;
        out.orientation = world_pose.orientation;
        out.torsions.clear();
        out.torsions.extend_from_slice(&world_pose.torsions);
    }
    /// Convert a kinematics-frame pose (`translation` = offset from `pivot_ref()`)
    /// into the world frame (`translation` = absolute root anchor position).
    pub fn kinematics_pose_to_world(&self, kinematics_pose: &Pose) -> Pose {
        Pose {
            translation: kinematics_pose.translation + self.pivot_ref,
            orientation: kinematics_pose.orientation,
            torsions: kinematics_pose.torsions.clone(),
        }
    }
    /// Joints in parent-before-child order.
    pub fn joints(&self) -> &[TorsionJoint] {
        &self.joints
    }
    /// Enclosing fragment per joint and owning fragment per atom, in prepared
    /// order. The root fragment index equals the joint count. A caller that
    /// only supports fragment transforms must reject `None` at admission.
    pub fn fragment_tree_indices(&self) -> Option<(&[u32], &[u32])> {
        self.tree
            .as_ref()
            .map(|t| (t.enclosing.as_slice(), t.owner.as_slice()))
    }
    /// Sequential per-joint reference implementation: every joint rotates its
    /// whole moving list. Kept as the independent oracle for [`Self::apply_pose`].
    pub fn apply_pose_reference(
        &self,
        pose: &Pose,
        out_coords: &mut [Vec3],
    ) -> Result<(), EvalError> {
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
    /// Per-joint reference implementation of [`Self::project_gradient`]: the
    /// torque of every joint is summed over its whole moving list.
    pub fn project_gradient_reference(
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
        let args = (pose, current_coords, atom_gradients, &mut *out_param_grad);
        let result = match &self.tree {
            None => {
                return self.project_gradient_reference(
                    pose,
                    current_coords,
                    atom_gradients,
                    args.3,
                )
            }
            Some(t) if self.joints.len() < 8 => self.project_gradient_tree::<9>(t, args),
            Some(t) if self.joints.len() < 24 => self.project_gradient_tree::<25>(t, args),
            Some(t) => self.project_gradient_tree::<{ TREE_MAX_JOINTS + 1 }>(t, args),
        };
        // Moment sums can overflow where the per-joint sums do not; the
        // reference path then decides, so both agree on every finite input.
        match result {
            Err(EvalError::NonFinite(_)) => self.project_gradient_reference(
                pose,
                current_coords,
                atom_gradients,
                out_param_grad,
            ),
            other => other,
        }
    }

    /// Tree pass with stack slots for `SLOTS - 1` joints plus the root body,
    /// sized to the molecule so small ligands do not pay for the maximum.
    fn project_gradient_tree<const SLOTS: usize>(
        &self,
        tree: &FragmentTree,
        (pose, current_coords, atom_gradients, out_param_grad): (
            &Pose,
            &[Vec3],
            &[Vec3],
            &mut [f64],
        ),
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
        let n = self.joints.len();
        // Fragment sums of g and (x - c) x g; slot `n` is the root body.
        let c = self.pivot_ref + pose.translation;
        let mut force = [Vec3::ZERO; SLOTS];
        let mut moment = [Vec3::ZERO; SLOTS];
        for ((&owner, &x), &g) in tree.owner.iter().zip(current_coords).zip(atom_gradients) {
            let slot = owner as usize;
            force[slot] = force[slot] + g;
            moment[slot] = moment[slot] + (x - c).cross(g);
        }
        // Children have larger indices than their enclosing joint, so a
        // reverse sweep completes each subtree before it is read or merged.
        for (k, j) in self.joints.iter().enumerate().rev() {
            let o = current_coords[j.child_atom];
            let u = (o - current_coords[j.parent_atom]).try_normalize(1e-6)?;
            out_param_grad[6 + k] = u.dot(moment[k] - (o - c).cross(force[k]));
            let slot = tree.enclosing[k] as usize;
            force[slot] = force[slot] + force[k];
            moment[slot] = moment[slot] + moment[k];
        }
        let (t, r) = (force[n], moment[n]);
        out_param_grad[..6].copy_from_slice(&[t.x, t.y, t.z, r.x, r.y, r.z]);
        if !out_param_grad.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("projected gradient"));
        }
        Ok(())
    }

    /// Reference coordinates moved by `pose`. Each rigid fragment's rotation
    /// is composed once with its enclosing fragment and every atom is
    /// transformed once, so the cost is `O(atoms + joints)` instead of the sum
    /// of all moving-subtree sizes. Agrees with [`Self::apply_pose_reference`]
    /// to roundoff and copies the reference exactly for the identity pose.
    pub fn apply_pose(&self, pose: &Pose, out_coords: &mut [Vec3]) -> Result<(), EvalError> {
        let result = match &self.tree {
            None => return self.apply_pose_reference(pose, out_coords),
            Some(t) if self.joints.len() < 8 => {
                self.apply_pose_tree::<9, false>(t, pose, out_coords)
            }
            Some(t) if self.joints.len() < 24 => {
                self.apply_pose_tree::<25, false>(t, pose, out_coords)
            }
            Some(t) => self.apply_pose_tree::<{ TREE_MAX_JOINTS + 1 }, false>(t, pose, out_coords),
        };
        // Composed transforms can overflow for coordinates near `f64::MAX`
        // where the sequential rotations stay finite; the reference path then
        // decides, so both agree on every finite input.
        match result {
            Err(EvalError::NonFinite(_)) => self.apply_pose_reference(pose, out_coords),
            other => other,
        }
    }

    /// Faster root-first variant of [`Self::apply_pose`] using precomputed
    /// reference-frame torsion axes and single-pass composition (`G * R_local`).
    /// Intended for high-volume candidate selection; agrees with
    /// [`Self::apply_pose`] and [`Self::apply_pose_reference`] to FP64 roundoff,
    /// copies the reference bit-for-bit on the identity pose, and falls back to
    /// [`Self::apply_pose_reference`] on non-finite intermediates.
    pub fn apply_pose_fast(&self, pose: &Pose, out_coords: &mut [Vec3]) -> Result<(), EvalError> {
        let result = match &self.tree {
            None => return self.apply_pose_reference(pose, out_coords),
            Some(t) if self.joints.len() < 8 => self.apply_pose_tree_fast::<9>(t, pose, out_coords),
            Some(t) if self.joints.len() < 16 => {
                self.apply_pose_tree_fast::<17>(t, pose, out_coords)
            }
            Some(t) if self.joints.len() < 24 => {
                self.apply_pose_tree_fast::<25>(t, pose, out_coords)
            }
            Some(t) => self.apply_pose_tree_fast::<{ TREE_MAX_JOINTS + 1 }>(t, pose, out_coords),
        };
        match result {
            Err(EvalError::NonFinite(_)) => self.apply_pose_reference(pose, out_coords),
            other => other,
        }
    }

    // Axis reuse remains a test-only comparison: faster geometry did not
    // translate to faster 1k screening (see docs/resident-throughput.md).
    fn apply_pose_tree<const SLOTS: usize, const CACHE_AXES: bool>(
        &self,
        tree: &FragmentTree,
        pose: &Pose,
        out_coords: &mut [Vec3],
    ) -> Result<(), EvalError> {
        pose.validate()?;
        dimension(self.joints.len(), pose.torsions.len())?;
        dimension(self.reference_coords.len(), out_coords.len())?;
        let n = self.joints.len();
        // Frame of an axis atom just before joint `k` acts: an atom owned
        // by `k` itself still sits in the enclosing fragment's frame.
        let before = |k: usize, a: usize| {
            let owner = match tree.owner[a] {
                o if o as usize == k => tree.enclosing[k],
                o => o,
            };
            owner as usize
        };
        // `cum[k]` is the torsion-only transform of fragment `k`; `cum[n]` is
        // the root body and stays the identity.
        let mut cum = [ExactAffine::IDENTITY; SLOTS];
        for (k, (j, &angle)) in self.joints.iter().zip(&pose.torsions).enumerate() {
            let base = cum[tree.enclosing[k] as usize];
            cum[k] = if angle == 0.0 {
                base
            } else {
                let child = &cum[before(k, j.child_atom)];
                let parent = &cum[before(k, j.parent_atom)];
                let (u, o) = if CACHE_AXES && child.identity && parent.identity {
                    // Identity returns reference coordinates bit-for-bit. The
                    // cached axis uses the same normalization as the branch below.
                    tree.local_axes[k]
                } else {
                    let o = child.apply(self.reference_coords[j.child_atom]);
                    let p = parent.apply(self.reference_coords[j.parent_atom]);
                    ((o - p).try_normalize(1e-6)?, o)
                };
                let (s, c) = angle.sin_cos();
                base.rotated_about(&axis_angle_matrix(u, s, c), o)
            };
        }
        if pose.orientation != UnitQuaternion::IDENTITY || pose.translation != Vec3::ZERO {
            let cols = [
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ]
            .map(|e| pose.orientation.rotate_vec(e));
            let g = [
                [cols[0].x, cols[1].x, cols[2].x],
                [cols[0].y, cols[1].y, cols[2].y],
                [cols[0].z, cols[1].z, cols[2].z],
            ];
            for f in cum.iter_mut().take(n + 1) {
                let mut q = f.rotated_about(&g, self.pivot_ref);
                q.t = q.t + pose.translation;
                *f = q;
            }
        }
        for ((out, &x), &owner) in out_coords
            .iter_mut()
            .zip(&self.reference_coords)
            .zip(&tree.owner)
        {
            *out = cum[owner as usize].apply(x);
        }
        if !out_coords.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("transformed coordinates"));
        }
        Ok(())
    }

    fn apply_pose_tree_fast<const SLOTS: usize>(
        &self,
        tree: &FragmentTree,
        pose: &Pose,
        out_coords: &mut [Vec3],
    ) -> Result<(), EvalError> {
        pose.validate()?;
        dimension(self.joints.len(), pose.torsions.len())?;
        dimension(self.reference_coords.len(), out_coords.len())?;
        if pose.orientation == UnitQuaternion::IDENTITY
            && pose.translation == Vec3::ZERO
            && pose.torsions.iter().all(|&a| a == 0.0)
        {
            out_coords.copy_from_slice(&self.reference_coords);
            return Ok(());
        }
        let n = self.joints.len();
        // Start with the rigid-body transform at the root fragment `cum[n]`
        // and right-multiply each joint's precomputed reference-frame rotation:
        // `G * R_local(u_ref, o_ref, angle) == R(G.m*u_ref, G(o_ref), angle) * G`.
        let mut cum = [Affine::IDENTITY; SLOTS];
        if pose.orientation != UnitQuaternion::IDENTITY || pose.translation != Vec3::ZERO {
            let (w, x, y, z) = (
                pose.orientation.w(),
                pose.orientation.x(),
                pose.orientation.y(),
                pose.orientation.z(),
            );
            let (xx, yy, zz) = (x * x, y * y, z * z);
            let (xy, xz, yz) = (x * y, x * z, y * z);
            let (wx, wy, wz) = (w * x, w * y, w * z);
            let g = [
                [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
                [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
                [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
            ];
            cum[n] = Affine {
                m: g,
                t: (self.pivot_ref + pose.translation) - mat_vec(&g, self.pivot_ref),
            };
        }
        for k in 0..n {
            let base = cum[tree.enclosing[k] as usize];
            let angle = pose.torsions[k];
            cum[k] = if angle == 0.0 {
                base
            } else {
                let (u, o) = tree.local_axes[k];
                let (s, c) = angle.sin_cos();
                base.mul_local_rot(&axis_angle_matrix(u, s, c), o)
            };
        }
        for ((out, &x), &owner) in out_coords
            .iter_mut()
            .zip(&self.reference_coords)
            .zip(&tree.owner)
        {
            *out = cum[owner as usize].apply(x);
        }
        let mut all_finite = true;
        for v in out_coords.iter() {
            all_finite &= v.x.is_finite() & v.y.is_finite() & v.z.is_finite();
        }
        if !all_finite {
            return Err(EvalError::NonFinite("transformed coordinates"));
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
    #[test]
    fn fragment_tree_indices_cover_ordinary_and_over_cap_molecules() {
        let k = geometry(2);
        let expected: (&[u32], &[u32]) = (&[2, 0], &[2, 0, 0, 1, 1]);
        assert_eq!(k.fragment_tree_indices(), Some(expected));
        let coords = (0..130).map(|i| Vec3::new(i as f64, 0.0, 0.0)).collect();
        let joints = (0..65)
            .map(|j| TorsionJoint {
                parent_atom: 2 * j,
                child_atom: 2 * j + 1,
                moving_atoms: vec![2 * j + 1],
            })
            .collect();
        let wide = MolecularKinematics::new(coords, Vec3::ZERO, joints).unwrap();
        assert!(wide.fragment_tree_indices().is_none());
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

#[cfg(test)]
mod fragment_tree_tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.unit()
        }
        fn index(&mut self, n: usize) -> usize {
            ((self.unit() * n as f64) as usize).min(n - 1)
        }
        fn vec(&mut self, s: f64) -> Vec3 {
            Vec3::new(self.range(-s, s), self.range(-s, s), self.range(-s, s))
        }
    }

    /// Random bond tree; every `torsion_stride`-th bond is rotatable. `deep`
    /// chains each atom to its predecessor so that torsions nest maximally.
    fn random_molecule(
        rng: &mut Lcg,
        atoms: usize,
        torsion_chance: f64,
        deep: bool,
    ) -> MolecularKinematics {
        let mut parent = vec![0usize; atoms];
        let mut coords = vec![Vec3::ZERO; atoms];
        for i in 1..atoms {
            parent[i] = if deep { i - 1 } else { rng.index(i) };
            let d = rng.vec(1.0);
            coords[i] = coords[parent[i]] + d * (1.5 / d.norm().max(0.3));
        }
        let mut joints = Vec::new();
        for i in 1..atoms {
            if rng.unit() >= torsion_chance {
                continue;
            }
            let mut moving = vec![i];
            let mut set = vec![false; atoms];
            set[i] = true;
            for a in i + 1..atoms {
                if set[parent[a]] {
                    set[a] = true;
                    moving.push(a);
                }
            }
            // Omit the axis atom now and then: both conventions are valid.
            if rng.unit() < 0.3 {
                moving.remove(0);
            }
            joints.push(TorsionJoint {
                parent_atom: parent[i],
                child_atom: i,
                moving_atoms: moving,
            });
        }
        let pivot = rng.vec(1.0);
        MolecularKinematics::new(coords, pivot, joints).unwrap()
    }

    fn random_pose(rng: &mut Lcg, k: &MolecularKinematics, zero_every: usize) -> Pose {
        let torsions = (0..k.joints.len())
            .map(|i| {
                if zero_every != 0 && i % zero_every == 0 {
                    0.0
                } else {
                    rng.range(-PI, PI)
                }
            })
            .collect();
        Pose {
            translation: rng.vec(40.0),
            orientation: UnitQuaternion::from_rotation_vector(rng.vec(3.0)).unwrap(),
            torsions,
        }
    }

    fn close(a: Vec3, b: Vec3, tol: f64) -> bool {
        (a - b).norm() <= tol
    }

    fn compare(k: &MolecularKinematics, pose: &Pose, rng: &mut Lcg) {
        let n = k.reference_coords.len();
        let mut fast = vec![Vec3::ZERO; n];
        let mut slow = vec![Vec3::ZERO; n];
        k.apply_pose(pose, &mut fast).unwrap();
        k.apply_pose_reference(pose, &mut slow).unwrap();
        for (a, b) in fast.iter().zip(&slow) {
            assert!(close(*a, *b, 1e-12), "{a:?} vs {b:?}");
        }
        let grads: Vec<_> = (0..n).map(|_| rng.vec(2.0)).collect();
        let mut g_fast = vec![0.0; pose.dof()];
        let mut g_slow = vec![0.0; pose.dof()];
        k.project_gradient(pose, &slow, &grads, &mut g_fast)
            .unwrap();
        k.project_gradient_reference(pose, &slow, &grads, &mut g_slow)
            .unwrap();
        for (i, (a, b)) in g_fast.iter().zip(&g_slow).enumerate() {
            assert!(
                (a - b).abs() <= 1e-11 * (1.0 + b.abs()),
                "dof {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn cached_axis_matches_recomputed_tree_bits() {
        // The sequential reference agrees only to roundoff. Compare against
        // the exact same tree composition with axis reuse compiled out.
        let mut rng = Lcg(0x51de);
        for n in [1, 7, 8, 23, 24, 64] {
            for deep in [false, true] {
                let original = random_molecule(&mut rng, n + 1, 1.0, deep);
                let mut coords = original.reference_coords;
                coords[0].x = -0.0;
                let k =
                    MolecularKinematics::new(coords, original.pivot_ref, original.joints).unwrap();
                let tree = k.tree.as_ref().unwrap();
                let mut actual = vec![Vec3::ZERO; n + 1];
                let mut expected = actual.clone();
                for parent in [-0.0, 1e-300, -PI, PI, 0.73] {
                    for rigid in [false, true] {
                        let mut pose = if rigid {
                            random_pose(&mut rng, &k, 0)
                        } else {
                            Pose::identity(n)
                        };
                        pose.torsions.fill(0.37);
                        for a in pose.torsions.iter_mut().step_by(2) {
                            *a = parent;
                        }
                        k.apply_pose(&pose, &mut expected).unwrap();
                        k.apply_pose_tree::<{ TREE_MAX_JOINTS + 1 }, true>(
                            tree,
                            &pose,
                            &mut actual,
                        )
                        .unwrap();
                        let bits = |v: &Vec3| [v.x, v.y, v.z].map(f64::to_bits);
                        for (a, b) in actual.iter().zip(&expected) {
                            assert_eq!(
                                bits(a),
                                bits(b),
                                "n={n} deep={deep} parent={parent} rigid={rigid}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fragment_tree_matches_reference_on_random_trees() {
        let mut rng = Lcg(0x5eed);
        for case in 0..300 {
            let atoms = 2 + rng.index(40);
            let chance = rng.range(0.0, 1.0);
            let k = random_molecule(&mut rng, atoms, chance, case % 3 == 0);
            assert!(k.joints.len() > 64 || k.tree.is_some());
            for zero_every in [0, 2] {
                let pose = random_pose(&mut rng, &k, zero_every);
                compare(&k, &pose, &mut rng);
            }
        }
    }

    #[test]
    fn deep_chain_with_extreme_poses_matches_reference() {
        let mut rng = Lcg(7);
        let k = random_molecule(&mut rng, 60, 1.0, true);
        assert_eq!(k.joints.len(), 59);
        for angle in [PI, -PI + 1e-12, 1e-12, 3.0] {
            let mut pose = random_pose(&mut rng, &k, 0);
            pose.torsions.iter_mut().for_each(|t| *t = angle);
            pose.translation = Vec3::new(500.0, -300.0, 900.0);
            compare(&k, &pose, &mut rng);
        }
    }

    #[test]
    fn identity_pose_copies_reference_exactly() {
        let mut rng = Lcg(11);
        let k = random_molecule(&mut rng, 25, 0.8, false);
        let mut out = vec![Vec3::ZERO; 25];
        k.apply_pose(&Pose::identity(k.joints.len()), &mut out)
            .unwrap();
        assert_eq!(out, k.reference_coords);
        out.fill(Vec3::ZERO);
        k.apply_pose_fast(&Pose::identity(k.joints.len()), &mut out)
            .unwrap();
        assert_eq!(out, k.reference_coords);
    }

    #[test]
    fn apply_pose_fast_matches_apply_pose_on_random_trees() {
        let mut rng = Lcg(0xfeed);
        for case in 0..100 {
            let atoms = 2 + rng.index(40);
            let chance = rng.range(0.0, 1.0);
            let k = random_molecule(&mut rng, atoms, chance, case % 3 == 0);
            let pose = random_pose(&mut rng, &k, case % 2 * 2);
            let mut exact = vec![Vec3::ZERO; atoms];
            let mut fast = vec![Vec3::ZERO; atoms];
            k.apply_pose(&pose, &mut exact).unwrap();
            k.apply_pose_fast(&pose, &mut fast).unwrap();
            for (a, b) in exact.iter().zip(&fast) {
                let scale = 1.0 + a.norm();
                assert!((*a - *b).norm() <= 1e-11 * scale);
            }
        }
    }

    #[test]
    fn world_and_kinematics_pose_conversions_round_trip_and_restore_reference() {
        let k = MolecularKinematics::new(
            vec![
                Vec3::new(11.0, 7.5, 26.0),
                Vec3::new(12.2, 7.8, 26.4),
                Vec3::new(12.6, 8.9, 27.1),
                Vec3::new(13.8, 9.2, 27.9),
            ],
            Vec3::new(11.6, 7.8, 26.4),
            vec![TorsionJoint {
                parent_atom: 1,
                child_atom: 2,
                moving_atoms: vec![3],
            }],
        )
        .unwrap();

        let crystal_world = Pose {
            translation: k.pivot_ref(),
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.0],
        };
        let crystal_kin = k.world_pose_to_kinematics(&crystal_world);
        assert_eq!(crystal_kin.translation, Vec3::ZERO);
        let mut coords = vec![Vec3::ZERO; 4];
        k.apply_pose(&crystal_kin, &mut coords).unwrap();
        assert_eq!(coords, k.reference_coords());

        let world = Pose {
            translation: Vec3::new(14.25, 5.5, 29.75),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.4, -0.7, 0.3)).unwrap(),
            torsions: vec![-1.25],
        };
        let kin = k.world_pose_to_kinematics(&world);
        let mut kin_into = Pose::identity(0);
        k.world_pose_to_kinematics_into(&world, &mut kin_into);
        assert_eq!(kin, kin_into);

        let restored = k.kinematics_pose_to_world(&kin);
        assert!((restored.translation - world.translation).norm() < 1e-14);
        assert_eq!(restored.orientation, world.orientation);
        assert_eq!(restored.torsions, world.torsions);
    }

    #[test]
    fn rigid_single_fragment_and_zero_joint_molecules_work() {
        let mut rng = Lcg(3);
        for atoms in [1, 2, 5] {
            let k = random_molecule(&mut rng, atoms, 0.0, false);
            assert!(k.joints.is_empty() && k.tree.is_some());
            let pose = random_pose(&mut rng, &k, 0);
            compare(&k, &pose, &mut rng);
        }
    }

    #[test]
    fn more_than_sixty_four_joints_use_the_reference_path() {
        let mut rng = Lcg(5);
        let k = random_molecule(&mut rng, 90, 1.0, true);
        assert!(k.joints.len() > TREE_MAX_JOINTS && k.tree.is_none());
        let pose = random_pose(&mut rng, &k, 0);
        compare(&k, &pose, &mut rng);
    }

    #[test]
    fn moving_set_outside_its_enclosing_joint_is_rejected_by_validation() {
        // Joint 1 would move atom 1, the axis atom of joint 0. Validation
        // already rejects this, so a built tree always has strictly nested
        // moving sets and `tree == None` only happens above the joint cap.
        let coords = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(3.0, 1.0, 1.0),
        ];
        let joints = vec![
            TorsionJoint {
                parent_atom: 0,
                child_atom: 1,
                moving_atoms: vec![2, 3],
            },
            TorsionJoint {
                parent_atom: 2,
                child_atom: 3,
                moving_atoms: vec![1],
            },
        ];
        assert!(MolecularKinematics::new(coords, Vec3::ZERO, joints).is_err());
    }

    #[test]
    fn ancestor_rotation_can_collapse_a_valid_descendant_axis() {
        // At 2^56 the two unit-separated endpoints round to the same point
        // after rotation about the distant z axis, in both implementations.
        let far = 2.0_f64.powi(56);
        let k = MolecularKinematics::new(
            vec![
                Vec3::new(far, 0.0, -1.0),
                Vec3::new(far, 0.0, 0.0),
                Vec3::ZERO,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            Vec3::ZERO,
            vec![
                TorsionJoint {
                    parent_atom: 0,
                    child_atom: 1,
                    moving_atoms: vec![2, 3, 4],
                },
                TorsionJoint {
                    parent_atom: 2,
                    child_atom: 3,
                    moving_atoms: vec![4],
                },
            ],
        )
        .unwrap();
        assert!(k.tree.is_some());
        let mut pose = Pose {
            translation: Vec3::ZERO,
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![PI / 2.0, 0.0],
        };
        let mut out = [Vec3::ZERO; 5];
        k.apply_pose(&pose, &mut out).unwrap();
        assert_eq!(out[2], out[3]);
        pose.torsions[1] = 0.5;
        assert!(matches!(
            k.apply_pose(&pose, &mut out),
            Err(EvalError::SingularGeometry(_))
        ));
        assert!(matches!(
            k.apply_pose_reference(&pose, &mut out),
            Err(EvalError::SingularGeometry(_))
        ));
    }

    #[test]
    fn nonfinite_torsion_and_singular_projection_match_the_reference_path() {
        let mut rng = Lcg(9);
        let k = random_molecule(&mut rng, 12, 1.0, true);
        let pose = random_pose(&mut rng, &k, 0);
        let n = k.reference_coords.len();
        let mut out = vec![Vec3::ZERO; n];
        let mut bad = pose.clone();
        bad.torsions[0] = f64::NAN;
        assert!(k.apply_pose(&bad, &mut out).is_err());
        assert!(k.apply_pose_reference(&bad, &mut out).is_err());
        let zero_grad = vec![Vec3::ZERO; n];
        let mut slow = vec![Vec3::ZERO; n];
        k.apply_pose_reference(&pose, &mut slow).unwrap();
        slow[k.joints[3].child_atom] = slow[k.joints[3].parent_atom];
        let mut grad = vec![0.0; pose.dof()];
        assert!(k
            .project_gradient(&pose, &slow, &zero_grad, &mut grad)
            .is_err());
        assert!(k
            .project_gradient_reference(&pose, &slow, &zero_grad, &mut grad)
            .is_err());
    }

    #[test]
    fn extreme_coordinates_fall_back_to_the_reference_path() {
        let big = 1e308;
        let coords = vec![Vec3::new(big, big, 0.0), Vec3::new(big, big, 1.0)];
        let joints = vec![TorsionJoint {
            parent_atom: 0,
            child_atom: 1,
            moving_atoms: vec![],
        }];
        let k = MolecularKinematics::new(coords, Vec3::new(big, big, 0.0), joints).unwrap();
        assert!(k.tree.is_some());
        let pose = Pose {
            translation: Vec3::ZERO,
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.0, 0.0, PI / 2.0))
                .unwrap(),
            torsions: vec![0.0],
        };
        let mut fast = vec![Vec3::ZERO; 2];
        let mut slow = vec![Vec3::ZERO; 2];
        k.apply_pose(&pose, &mut fast).unwrap();
        k.apply_pose_reference(&pose, &mut slow).unwrap();
        assert!(fast.iter().all(|v| v.is_finite()));
        assert_eq!(fast, slow);
        // Gradients with huge moments take the same fallback and agree too.
        let grads = vec![Vec3::new(1.0, 2.0, 3.0); 2];
        let (mut g_fast, mut g_slow) = (vec![0.0; 7], vec![0.0; 7]);
        let a = k.project_gradient(&pose, &slow, &grads, &mut g_fast);
        let b = k.project_gradient_reference(&pose, &slow, &grads, &mut g_slow);
        assert_eq!(a.is_ok(), b.is_ok());
        if a.is_ok() {
            assert_eq!(g_fast, g_slow);
        }
    }
}
