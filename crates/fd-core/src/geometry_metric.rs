//! Geometry-aware diagonal metric for experimental CPU optimization.
//!
//! Computes diag(J^T W J / sum(W)) + damping in a fixed LocalChart,
//! including the SO(3) left Jacobian away from the chart origin. This is
//! a kinematic metric, not the energy Hessian or a promoted optimizer.

use crate::{
    left_jacobian_so3, validate_buffers, EvalError, LocalChart, MolecularKinematics, Objective,
    Vec3,
};

#[derive(Clone, Debug, PartialEq)]
pub struct GeometryDiagonal {
    diagonal: Vec<f64>,
}

impl GeometryDiagonal {
    pub fn values(&self) -> &[f64] {
        &self.diagonal
    }

    /// Constant coordinate scaling for a solve: z = S y,
    /// S_ii = 1 / sqrt(G_ii). Freeze the scale during quasi-Newton history.
    pub fn scaling(&self) -> Vec<f64> {
        self.diagonal.iter().map(|v| 1.0 / v.sqrt()).collect()
    }

    pub fn direction(&self, gradient: &[f64]) -> Result<Vec<f64>, EvalError> {
        if gradient.len() != self.diagonal.len() {
            return Err(EvalError::Dimension {
                expected: self.diagonal.len(),
                actual: gradient.len(),
            });
        }
        let direction: Vec<f64> = gradient
            .iter()
            .zip(&self.diagonal)
            .map(|(g, d)| -g / d)
            .collect();
        if !direction.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("geometry-preconditioned direction"));
        }
        Ok(direction)
    }
}

/// `weights` selects the coordinate sites used by the metric (e.g. unit
/// weight for heavy atoms and zero for retained H). Damping is strictly
/// positive, giving a finite diagonal even for geometrically redundant DOFs.
/// Rotation and torsion columns have units Å/rad, translation Å/Å.
pub fn geometry_diagonal(
    kinematics: &MolecularKinematics,
    chart: &LocalChart,
    z: &[f64],
    weights: &[f64],
    damping: f64,
) -> Result<GeometryDiagonal, EvalError> {
    if !damping.is_finite() || damping <= 0.0 {
        return Err(EvalError::InvalidInput("metric damping must be positive"));
    }
    let n = kinematics.reference_coords().len();
    if weights.len() != n {
        return Err(EvalError::Dimension {
            expected: n,
            actual: weights.len(),
        });
    }
    if !weights.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return Err(EvalError::InvalidInput("invalid metric weights"));
    }
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(EvalError::InvalidInput(
            "metric weight sum must be positive",
        ));
    }
    let pose = chart.pose_at(z)?;
    let mut coords = vec![Vec3::ZERO; n];
    kinematics.apply_pose(&pose, &mut coords)?;
    let center = kinematics.pivot_ref() + pose.translation;
    let rows = left_jacobian_so3(Vec3::new(z[3], z[4], z[5]));
    let axes = [
        Vec3::new(rows[0].x, rows[1].x, rows[2].x),
        Vec3::new(rows[0].y, rows[1].y, rows[2].y),
        Vec3::new(rows[0].z, rows[1].z, rows[2].z),
    ];
    let mut diagonal = vec![damping; pose.dof()];
    for value in &mut diagonal[..3] {
        *value += 1.0;
    }
    for (&position, &weight) in coords.iter().zip(weights) {
        for (axis, value) in axes.iter().zip(&mut diagonal[3..6]) {
            *value += (weight / total) * axis.cross(position - center).norm_sq();
        }
    }
    for (j, joint) in kinematics.joints().iter().enumerate() {
        let origin = coords[joint.child_atom];
        let axis = (origin - coords[joint.parent_atom]).try_normalize(1e-6)?;
        for &i in &joint.moving_atoms {
            diagonal[6 + j] += (weights[i] / total) * axis.cross(coords[i] - origin).norm_sq();
        }
    }
    if !diagonal.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(EvalError::NonFinite("geometry metric"));
    }
    Ok(GeometryDiagonal { diagonal })
}

/// Experimental constant diagonal reparameterization of a fixed objective.
/// No extra objective evaluations occur; allocation/gradient overhead should
/// be measured before using this CPU reference in a production hot loop.
pub struct ScaledObjective<'a, O: Objective + ?Sized> {
    objective: &'a O,
    scale: Vec<f64>,
}

impl<'a, O: Objective + ?Sized> ScaledObjective<'a, O> {
    pub fn new(objective: &'a O, metric: &GeometryDiagonal) -> Result<Self, EvalError> {
        if objective.dimension() != metric.values().len() {
            return Err(EvalError::Dimension {
                expected: objective.dimension(),
                actual: metric.values().len(),
            });
        }
        let scale = metric.scaling();
        if !scale.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(EvalError::InvalidInput("invalid metric scaling"));
        }
        Ok(Self { objective, scale })
    }

    pub fn to_chart(&self, scaled: &[f64]) -> Result<Vec<f64>, EvalError> {
        let dim = self.scale.len();
        if scaled.len() != dim {
            return Err(EvalError::Dimension {
                expected: dim,
                actual: scaled.len(),
            });
        }
        let z: Vec<f64> = scaled
            .iter()
            .zip(&self.scale)
            .map(|(v, scale)| v * scale)
            .collect();
        if !z.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("scaled chart"));
        }
        Ok(z)
    }
}

impl<O: Objective + ?Sized> Objective for ScaledObjective<'_, O> {
    fn dimension(&self) -> usize {
        self.scale.len()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        validate_buffers(point, gradient, self.dimension())?;
        let chart = self.to_chart(point)?;
        let mut chart_grad = vec![0.0; self.dimension()];
        let energy = self.objective.evaluate(&chart, &mut chart_grad)?;
        let scaled_grad: Vec<f64> = chart_grad
            .iter()
            .zip(&self.scale)
            .map(|(g, s)| g * s)
            .collect();
        if !energy.is_finite() || !scaled_grad.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("scaled objective"));
        }
        gradient.copy_from_slice(&scaled_grad);
        Ok(energy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Pose, TorsionJoint};

    #[test]
    fn metric_matches_cartesian_finite_differences_in_nonzero_chart() {
        let kin = MolecularKinematics::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(2.0, 1.0, 1.0),
                Vec3::new(3.0, 1.0, 1.5),
            ],
            Vec3::new(1.0, 0.5, 0.5),
            vec![
                TorsionJoint {
                    parent_atom: 0,
                    child_atom: 1,
                    moving_atoms: vec![1, 2, 3, 4],
                },
                TorsionJoint {
                    parent_atom: 2,
                    child_atom: 3,
                    moving_atoms: vec![3, 4],
                },
            ],
        )
        .unwrap();
        let chart = LocalChart::new(Pose::identity(2)).unwrap();
        let z = [0.3, -0.2, 0.4, 0.6, -0.3, 0.2, 0.7, -0.8];
        let weights = [1.0, 1.0, 1.0, 1.0, 0.0];
        let damping = 0.05;
        let metric = geometry_diagonal(&kin, &chart, &z, &weights, damping).unwrap();
        let eps = 1e-5;
        for (k, &actual) in metric.values().iter().enumerate() {
            let mut plus = z;
            let mut minus = z;
            plus[k] += eps;
            minus[k] -= eps;
            let mut a = vec![Vec3::ZERO; weights.len()];
            let mut b = a.clone();
            kin.apply_pose(&chart.pose_at(&plus).unwrap(), &mut a)
                .unwrap();
            kin.apply_pose(&chart.pose_at(&minus).unwrap(), &mut b)
                .unwrap();
            let expected = damping
                + a.iter()
                    .zip(&b)
                    .zip(&weights)
                    .map(|((&a, &b), &w)| ((a - b) * (0.5 / eps)).norm_sq() * w / 4.0)
                    .sum::<f64>();
            assert!(
                (actual - expected).abs() < 1e-8,
                "{k}: {actual} vs {expected}"
            );
        }
        assert!(geometry_diagonal(&kin, &chart, &z, &[0.0; 5], damping).is_err());
        assert!(geometry_diagonal(&kin, &chart, &z, &weights, 0.0).is_err());
        let gradient = [1.0; 8];
        let p = metric.direction(&gradient).unwrap();
        assert!(p.iter().sum::<f64>() < 0.0);
    }

    struct Quadratic;
    impl Objective for Quadratic {
        fn dimension(&self) -> usize {
            2
        }
        fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
            validate_buffers(point, gradient, 2)?;
            gradient.copy_from_slice(point);
            Ok(0.5 * point.iter().map(|v| v * v).sum::<f64>())
        }
    }

    #[test]
    fn scaled_objective_chain_rule() {
        let metric = GeometryDiagonal {
            diagonal: vec![4.0, 0.25],
        };
        let objective = ScaledObjective::new(&Quadratic, &metric).unwrap();
        let mut grad = [0.0; 2];
        let energy = objective.evaluate(&[2.0, 1.0], &mut grad).unwrap();
        assert_eq!(objective.to_chart(&[2.0, 1.0]).unwrap(), vec![1.0, 2.0]);
        assert_eq!(energy, 2.5);
        assert_eq!(grad, [0.5, 4.0]);
    }
}
