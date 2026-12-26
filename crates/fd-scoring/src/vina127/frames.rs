//! Numerical audit of Vina 1.2.7 tree.h / quaternion.cpp. The immobile
//! endpoint belongs to the enclosing frame. Origins and axes are transformed
//! by the parent, not recovered by subtracting world-space coordinates.
use fd_core::{EvalError, MolecularKinematics, Pose, Vec3};
use std::f64::consts::{PI, TAU};

type Q = [f64; 4];
/// Upstream reduces the increment *before* adding it to a torsion. In
/// particular `% TAU` uses different rounding for large wall-penalty steps.
pub fn angle(mut x: f64) -> f64 {
    while x.abs() > 3. * PI && x.is_finite() {
        x -= (TAU * ((x.abs() - PI) / TAU).ceil()).copysign(x);
    }
    if x > PI {
        x - TAU
    } else if x < -PI {
        x + TAU
    } else {
        x
    }
}
pub fn rotate(q: Q, axis: Vec3, radians: f64) -> Q {
    let (s, a) = (0.5 * angle(radians)).sin_cos();
    let (b, c, d) = (axis.x * s, axis.y * s, axis.z * s);
    let [u, v, w, z] = q;
    let mut r = [
        a * u - b * v - c * w - d * z,
        a * v + b * u + c * z - d * w,
        a * w - b * z + c * u + d * v,
        a * z + b * w - c * v + d * u,
    ];
    let n = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
    if (n - 1.).abs() >= 1e-6 {
        let t = 1. / n.sqrt();
        for x in &mut r {
            *x *= t;
        }
    }
    r
}
#[derive(Clone, Copy, Default, Debug)]
struct Frame {
    origin: Vec3,
    axis: Vec3,
    q: Q,
    m: [Vec3; 3],
}
impl Frame {
    fn new(origin: Vec3, axis: Vec3, q: Q) -> Self {
        let [a, b, c, d] = q;
        let m = [
            Vec3::new(
                a * a + b * b - c * c - d * d,
                2. * (-a * d + b * c),
                2. * (a * c + b * d),
            ),
            Vec3::new(
                2. * (a * d + b * c),
                a * a - b * b + c * c - d * d,
                2. * (-a * b + c * d),
            ),
            Vec3::new(
                2. * (-a * c + b * d),
                2. * (a * b + c * d),
                a * a - b * b - c * c + d * d,
            ),
        ];
        Self { origin, axis, q, m }
    }
    fn direction(&self, x: Vec3) -> Vec3 {
        Vec3::new(self.m[0].dot(x), self.m[1].dot(x), self.m[2].dot(x))
    }
}
#[derive(Default)]
struct Body {
    offset: Vec3,
    axis: Vec3,
    parent: usize,
    children: Vec<usize>,
    atoms: Vec<(usize, Vec3)>,
}
pub(super) struct Plan {
    bodies: Vec<Body>,
    pivot: Vec3,
}
impl Plan {
    pub(super) fn new(k: &MolecularKinematics) -> Result<Self, EvalError> {
        let xyz = k.reference_coords();
        let pivot = k.pivot_ref();
        let mut origins = vec![pivot];
        let mut bodies = vec![Body::default()];
        let mut owner = vec![0; xyz.len()];
        for j in k.joints() {
            let parent = owner[j.parent_atom];
            let id = bodies.len();
            if j.moving_atoms.iter().any(|&a| owner[a] != parent)
                || !j.moving_atoms.contains(&j.child_atom)
            {
                return Err(EvalError::InvalidInput(
                    "Vina frame requires a nested branch",
                ));
            }
            let origin = xyz[j.child_atom];
            let axis = origin - xyz[j.parent_atom];
            let axis = axis * (1. / axis.norm_sq().sqrt());
            if !axis.is_finite() {
                return Err(EvalError::SingularGeometry("invalid Vina branch"));
            }
            bodies[parent].children.push(id);
            bodies.push(Body {
                offset: origin - origins[parent],
                axis,
                parent,
                ..Body::default()
            });
            origins.push(origin);
            for &a in &j.moving_atoms {
                owner[a] = id;
            }
        }
        // A segment's own axis endpoint has zero lever arm in its frame.
        // Insert it immediately after its parent as parse_pdbqt.cpp does.
        for (i, p) in xyz.iter().enumerate() {
            let body = owner[i];
            if body == 0 || k.joints()[body - 1].child_atom != i {
                bodies[body].atoms.push((i, *p - origins[body]));
            }
            for j in k.joints().iter().filter(|j| j.parent_atom == i) {
                let n = j.child_atom;
                bodies[body].atoms.push((n, xyz[n] - origins[body]));
            }
        }
        Ok(Self { bodies, pivot })
    }
    // parse_pdbqt.cpp emits the enclosing frame's atoms (including
    // immobile branch endpoints) before descending into its children.
    pub(super) fn atom_ranks(&self, count: usize) -> Result<Vec<usize>, EvalError> {
        let mut ranks = vec![usize::MAX; count];
        for (rank, &(atom, _)) in self.bodies.iter().flat_map(|b| &b.atoms).enumerate() {
            if ranks[atom] != usize::MAX {
                return Err(EvalError::InvalidInput("duplicate Vina frame atom"));
            }
            ranks[atom] = rank;
        }
        if ranks.contains(&usize::MAX) {
            return Err(EvalError::InvalidInput("missing Vina frame atom"));
        }
        Ok(ranks)
    }
    pub(super) fn apply(
        &self,
        p: &Pose,
        absolute: bool,
        coords: &mut [Vec3],
        scratch: &mut Scratch,
    ) -> Result<(), EvalError> {
        p.validate()?;
        if self.bodies.len() != p.torsions.len() + 1 {
            return Err(EvalError::InvalidInput("Vina frame shape"));
        }
        scratch.frames.resize(self.bodies.len(), Frame::default());
        for (i, b) in self.bodies.iter().enumerate() {
            let f = if i == 0 {
                Frame::new(
                    if absolute {
                        p.translation
                    } else {
                        self.pivot + p.translation
                    },
                    Vec3::ZERO,
                    p.orientation.as_array(),
                )
            } else {
                let parent = &scratch.frames[b.parent];
                let axis = parent.direction(b.axis);
                Frame::new(
                    parent.origin + parent.direction(b.offset),
                    axis,
                    rotate(parent.q, axis, p.torsions[i - 1]),
                )
            };
            for &(a, x) in &b.atoms {
                coords[a] = f.origin + f.direction(x);
            }
            scratch.frames[i] = f;
        }
        if !coords.iter().all(|x| x.is_finite()) {
            return Err(EvalError::NonFinite("Vina frame"));
        }
        Ok(())
    }
    pub(super) fn project(
        &self,
        coords: &[Vec3],
        forces: &[Vec3],
        out: &mut [f64],
        scratch: &mut Scratch,
    ) {
        scratch
            .moments
            .resize(self.bodies.len(), (Vec3::ZERO, Vec3::ZERO));
        for (i, b) in self.bodies.iter().enumerate().rev() {
            let frame = &scratch.frames[i];
            let mut f = Vec3::ZERO;
            let mut t = Vec3::ZERO;
            for &(a, _) in &b.atoms {
                f = f + forces[a];
                t = t + (coords[a] - frame.origin).cross(forces[a]);
            }
            for &j in &b.children {
                let (g, r) = scratch.moments[j];
                f = f + g;
                t = t + ((scratch.frames[j].origin - frame.origin).cross(g) + r);
            }
            scratch.moments[i] = (f, t);
            if i == 0 {
                out[..6].copy_from_slice(&[f.x, f.y, f.z, t.x, t.y, t.z]);
            } else {
                out[5 + i] = t.dot(frame.axis);
            }
        }
    }
}
#[derive(Default, Debug, Clone)]
pub(super) struct Scratch {
    frames: Vec<Frame>,
    moments: Vec<(Vec3, Vec3)>,
}
