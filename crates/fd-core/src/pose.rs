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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnitQuaternion {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}
impl UnitQuaternion {
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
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
        let (w, x, y, z) = (w / scale, x / scale, y / scale, z / scale);
        let n = (w * w + x * x + y * y + z * z).sqrt();
        Ok(Self {
            w: w / n,
            x: x / n,
            y: y / n,
            z: z / n,
        }
        .canonicalize())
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
    pub fn to_rotation_vector(&self) -> Vec3 {
        let q = if self.w < 0.0 {
            Self {
                w: -self.w,
                x: -self.x,
                y: -self.y,
                z: -self.z,
            }
        } else {
            *self
        };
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
        Self::new_normalized(
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        )
        .expect("unit quaternions must be valid")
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HistoryTransportPolicy {
    ResetOnLargeRotation { threshold_rad: f64 },
    AlwaysReset,
    EuclideanTangent,
}
pub fn should_reset_history(delta_rot: Vec3, policy: HistoryTransportPolicy) -> bool {
    match policy {
        HistoryTransportPolicy::AlwaysReset => true,
        HistoryTransportPolicy::EuclideanTangent => false,
        HistoryTransportPolicy::ResetOnLargeRotation { threshold_rad } => {
            !delta_rot.is_finite()
                || !threshold_rad.is_finite()
                || threshold_rad < 0.0
                || delta_rot.norm() > threshold_rad
        }
    }
}
/// World-frame tangent coordinates share the same axes at every pose; no body-frame rotation is required. Resetting for a large step is an optional optimizer policy.
pub fn transport_tangent_gradient(
    _delta_rot: Vec3,
    grad_rot: Vec3,
    _policy: HistoryTransportPolicy,
) -> Vec3 {
    grad_rot
}

#[derive(Clone, Debug, PartialEq)]
pub struct TorsionJoint {
    pub parent_atom: usize,
    pub child_atom: usize,
    pub moving_atoms: Vec<usize>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MolecularKinematics {
    pub reference_coords: Vec<Vec3>,
    pub pivot_ref: Vec3,
    pub joints: Vec<TorsionJoint>,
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
}
