//! FP64 accepted-pose replay in the prepared ligand's original atom order.

use crate::ferrum_mc_control::math::{cos, hypot, sin};

type Vector = [f64; 3];
type Matrix = [Vector; 3];
const BASIS: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub(crate) struct FragmentGeometry<'a> {
    pub(crate) reference: &'a [Vector],
    pub(crate) pivot: Vector,
    /// Parent and child axis atoms in validated joint order.
    pub(crate) axes: &'a [[u32; 2]],
    /// Both topology slices come from MolecularKinematics::fragment_tree_indices.
    pub(crate) enclosing: &'a [u32],
    pub(crate) owners: &'a [u32],
}

#[derive(Clone, Copy)]
pub(crate) struct FragmentTransform {
    matrix: Matrix,
    offset: Vector,
    identity: bool,
}

impl FragmentTransform {
    pub(crate) const IDENTITY: Self = Self {
        matrix: BASIS,
        offset: [0.0; 3],
        identity: true,
    };

    fn apply(self, p: Vector) -> Vector {
        if self.identity {
            return p;
        }
        add(mat_vec(self.matrix, p), self.offset)
    }

    fn rotated_about(self, rotation: Matrix, pivot: Vector) -> Self {
        let matrix = rotation.map(|r| {
            core::array::from_fn(|j| {
                r[0] * self.matrix[0][j] + r[1] * self.matrix[1][j] + r[2] * self.matrix[2][j]
            })
        });
        Self {
            matrix,
            offset: add(pivot, mat_vec(rotation, sub(self.offset, pivot))),
            identity: false,
        }
    }
}

fn add(a: Vector, b: Vector) -> Vector {
    core::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: Vector, b: Vector) -> Vector {
    core::array::from_fn(|i| a[i] - b[i])
}
fn mat_vec(matrix: Matrix, v: Vector) -> Vector {
    matrix.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2])
}
fn cross([x, y, z]: Vector, [a, b, c]: Vector) -> Vector {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}

fn joint_rotation(axis: Vector, angle: f64) -> Option<Matrix> {
    let scale = axis[0].abs().max(axis[1].abs()).max(axis[2].abs());
    if scale == 0.0 || !axis.iter().all(|v| v.is_finite()) {
        return None;
    }
    let scaled = axis.map(|v| v / scale);
    let length = hypot(hypot(scaled[0], scaled[1]), scaled[2]);
    if scale * length <= 1e-6 {
        return None;
    }
    let [x, y, z] = scaled.map(|v| v / length);
    let (s, c) = (sin(angle), cos(angle));
    let k = 1.0 - c;
    Some([
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
        [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
        [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
    ])
}

fn quaternion_matrix([w, x, y, z]: [f64; 4]) -> Matrix {
    let q = [x, y, z];
    let columns = BASIS.map(|e| {
        let t = cross(q, e).map(|v| v * 2.0);
        add(add(e, t.map(|v| v * w)), cross(q, t))
    });
    core::array::from_fn(|i| columns.map(|c| c[i]))
}

/// Replay the same fragment composition as fd_core's apply_pose_tree. Translation
/// is the displacement from the reference pivot and rotation is a unit [w,x,y,z].
/// Each chain supplies one frame per joint plus the root. Discard all outputs
/// on false, including when FP64 composition overflows and requires host fallback.
pub(crate) fn materialize(
    geometry: FragmentGeometry<'_>,
    translation: Vector,
    rotation: [f64; 4],
    torsions: &[f64],
    frames: &mut [FragmentTransform],
    coords: &mut [Vector],
) -> bool {
    let FragmentGeometry {
        reference,
        pivot,
        axes,
        enclosing,
        owners,
    } = geometry;
    let n = axes.len();
    if frames.len().checked_sub(1) != Some(n)
        || enclosing.len() != n
        || torsions.len() != n
        || coords.is_empty()
        || coords.len() != reference.len()
        || owners.len() != coords.len()
        || !pivot.iter().chain(&translation).all(|v| v.is_finite())
    {
        return false;
    }
    let [w, x, y, z] = rotation;
    let norm = hypot(hypot(hypot(w, x), y), z);
    if !norm.is_finite() || (norm - 1.0).abs() > 1e-12 {
        return false;
    }
    frames.fill(FragmentTransform::IDENTITY);
    for (k, (&[parent, child], &angle)) in axes.iter().zip(torsions).enumerate() {
        let parent_frame = enclosing[k] as usize;
        if (parent_frame >= k && parent_frame != n)
            || !angle.is_finite()
            || parent == child
            || parent as usize >= owners.len()
            || child as usize >= owners.len()
        {
            return false;
        }
        let base = frames[parent_frame];
        frames[k] = if angle == 0.0 {
            base
        } else {
            let before = |atom: u32| {
                let atom = atom as usize;
                let owner = owners[atom] as usize;
                let index = if owner == k { parent_frame } else { owner };
                frames.get(index).map(|frame| frame.apply(reference[atom]))
            };
            let (Some(origin), Some(start)) = (before(child), before(parent)) else {
                return false;
            };
            let Some(r) = joint_rotation(sub(origin, start), angle) else {
                return false;
            };
            base.rotated_about(r, origin)
        };
    }
    if rotation != [1.0, 0.0, 0.0, 0.0] || translation != [0.0; 3] {
        let global = quaternion_matrix(rotation);
        for frame in frames.iter_mut() {
            *frame = frame.rotated_about(global, pivot);
            frame.offset = add(frame.offset, translation);
        }
    }
    for ((coord, &p), &owner) in coords.iter_mut().zip(reference).zip(owners) {
        let Some(frame) = frames.get(owner as usize) else {
            return false;
        };
        *coord = frame.apply(p);
        if !coord.iter().all(|v| v.is_finite()) {
            return false;
        }
    }
    true
}
