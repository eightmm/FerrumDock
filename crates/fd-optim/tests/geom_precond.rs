use fd_core::geometry_metric::geometry_diagonal;
use fd_core::{
    validate_buffers, EvalError, LocalChart, MolecularKinematics, Objective, Pose, TorsionJoint,
    Vec3,
};
use fd_optim::geom_precond::{
    minimize_preconditioned_bfgs, minimize_preconditioned_lbfgs, DiagonalMetric,
};
use fd_optim::{minimize, minimize_lbfgs, BfgsOptions, LbfgsOptions, OptimizeError};

/// 0.5 * sum_i w_i |x_i(z) - x_i(z*)|^2 with a central-difference gradient.
struct Kinematic {
    kin: MolecularKinematics,
    chart: LocalChart,
    target: Vec<Vec3>,
}

impl Kinematic {
    fn energy(&self, z: &[f64]) -> Result<f64, EvalError> {
        let mut x = vec![Vec3::ZERO; self.target.len()];
        self.kin.apply_pose(&self.chart.pose_at(z)?, &mut x)?;
        Ok(0.5
            * x.iter()
                .zip(&self.target)
                .map(|(a, b)| (*a - *b).norm_sq())
                .sum::<f64>())
    }
}

impl Objective for Kinematic {
    fn dimension(&self) -> usize {
        8
    }
    fn evaluate(&self, z: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
        validate_buffers(z, g, 8)?;
        let h = 1e-6;
        for k in 0..8 {
            let (mut p, mut m) = (z.to_vec(), z.to_vec());
            p[k] += h;
            m[k] -= h;
            g[k] = (self.energy(&p)? - self.energy(&m)?) / (2.0 * h);
        }
        self.energy(z)
    }
}

fn fixture() -> (Kinematic, Vec<f64>, Vec<f64>) {
    // Long lever arms (~10 A) make rotation/torsion columns ~10x the
    // translation columns in the metric.
    let kin = MolecularKinematics::new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(10.0, 2.0, 0.0),
            Vec3::new(14.0, 4.0, 3.0),
            Vec3::new(18.0, 4.0, 5.0),
        ],
        Vec3::new(8.0, 1.0, 1.0),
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
    let truth = [0.2, -0.1, 0.15, 0.08, -0.05, 0.06, 0.1, -0.12];
    let mut target = vec![Vec3::ZERO; 5];
    kin.apply_pose(&chart.pose_at(&truth).unwrap(), &mut target)
        .unwrap();
    let metric = geometry_diagonal(&kin, &chart, &[0.0; 8], &[1.0; 5], 1e-3).unwrap();
    (
        Kinematic { kin, chart, target },
        metric.values().to_vec(),
        truth.to_vec(),
    )
}

#[test]
fn identity_metric_reproduces_unpreconditioned_lbfgs() {
    let (obj, _, _) = fixture();
    let opts = LbfgsOptions {
        gradient_tolerance: 1e-5,
        ..LbfgsOptions::default()
    };
    let start = [0.0; 8];
    let plain = minimize_lbfgs(&obj, &start, &opts).unwrap();
    let pre =
        minimize_preconditioned_lbfgs(&obj, &DiagonalMetric::identity(8).unwrap(), &start, &opts)
            .unwrap();
    assert_eq!(plain.evaluations, pre.evaluations);
    assert_eq!(plain.termination, pre.termination);
    for (a, b) in plain.point.iter().zip(&pre.point) {
        assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
    }
}

#[test]
fn invalid_metric_entries_are_rejected() {
    for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
        assert!(DiagonalMetric::new(&[1.0, bad]).is_err(), "{bad}");
    }
    assert!(DiagonalMetric::new(&[]).is_err());
    let (obj, _, _) = fixture();
    let short = DiagonalMetric::identity(3).unwrap();
    assert!(
        minimize_preconditioned_lbfgs(&obj, &short, &[0.0; 8], &LbfgsOptions::default()).is_err()
    );
}

#[test]
fn geometry_metric_scaling_reaches_same_minimum_in_fewer_evaluations() {
    let (obj, diag, _) = fixture();
    let (lo, hi) = diag
        .iter()
        .fold((f64::MAX, 0.0f64), |(l, h), v| (l.min(*v), h.max(*v)));
    assert!(hi / lo > 10.0, "fixture must be ill-conditioned: {diag:?}");
    let opts = LbfgsOptions {
        gradient_tolerance: 1e-5,
        ..LbfgsOptions::default()
    };
    let start = [0.0; 8];
    let plain = minimize_lbfgs(&obj, &start, &opts).unwrap();
    let metric = DiagonalMetric::new(&diag).unwrap();
    let pre = minimize_preconditioned_lbfgs(&obj, &metric, &start, &opts).unwrap();
    assert!(pre.converged(), "{:?}", pre.termination);
    assert!(pre.energy < 1e-8, "{}", pre.energy);
    assert!(pre.gradient_norm.is_finite());
    // Evaluations count every trial; this is one conditioned case, not a benchmark.
    assert!(
        pre.evaluations < plain.evaluations,
        "preconditioned {} vs identity {} (converged: {})",
        pre.evaluations,
        plain.evaluations,
        plain.converged()
    );
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn identity_metric_is_bit_for_bit_the_plain_solvers() {
    let (obj, _, _) = fixture();
    let start = [0.0; 8];
    let identity = DiagonalMetric::identity(8).unwrap();
    let l = LbfgsOptions {
        gradient_tolerance: 1e-5,
        ..LbfgsOptions::default()
    };
    let plain = minimize_lbfgs(&obj, &start, &l).unwrap();
    let pre = minimize_preconditioned_lbfgs(&obj, &identity, &start, &l).unwrap();
    assert_eq!(bits(&plain.point), bits(&pre.point));
    assert_eq!(bits(&plain.gradient), bits(&pre.gradient));
    assert_eq!(plain.energy.to_bits(), pre.energy.to_bits());
    assert_eq!(plain.evaluations, pre.evaluations);
    let b = BfgsOptions {
        gradient_tolerance: 1e-5,
        ..BfgsOptions::default()
    };
    let plain = minimize(&obj, &start, &b).unwrap();
    let pre = minimize_preconditioned_bfgs(&obj, &identity, &start, &b).unwrap();
    assert_eq!(bits(&plain.point), bits(&pre.point));
    assert_eq!(bits(&plain.gradient), bits(&pre.gradient));
    assert_eq!(plain.energy.to_bits(), pre.energy.to_bits());
    assert_eq!(plain.gradient_norm.to_bits(), pre.gradient_norm.to_bits());
    assert_eq!(
        (plain.evaluations, plain.termination),
        (pre.evaluations, pre.termination)
    );
}

#[test]
fn preconditioned_bfgs_converges_in_chart_coordinates() {
    let (obj, diag, _) = fixture();
    let metric = DiagonalMetric::new(&diag).unwrap();
    let opts = BfgsOptions {
        gradient_tolerance: 1e-5,
        ..BfgsOptions::default()
    };
    let pre = minimize_preconditioned_bfgs(&obj, &metric, &[0.0; 8], &opts).unwrap();
    assert!(pre.converged(), "{:?}", pre.termination);
    assert!(pre.energy < 1e-8, "{}", pre.energy);
    // Reported point and gradient are chart coordinates, not scaled ones.
    let mut g = vec![0.0; 8];
    let e = obj.evaluate(&pre.point, &mut g).unwrap();
    assert_eq!(e, pre.energy);
    assert!(g
        .iter()
        .zip(&pre.gradient)
        .all(|(a, b)| (a - b).abs() < 1e-6));
}

#[test]
fn preconditioned_bfgs_validates_like_lbfgs() {
    let (obj, _, _) = fixture();
    let short = DiagonalMetric::identity(3).unwrap();
    assert!(
        minimize_preconditioned_bfgs(&obj, &short, &[0.0; 8], &BfgsOptions::default()).is_err()
    );
    let metric = DiagonalMetric::identity(8).unwrap();
    assert!(
        minimize_preconditioned_bfgs(&obj, &metric, &[0.0; 7], &BfgsOptions::default()).is_err()
    );
    let bad = BfgsOptions {
        gradient_tolerance: f64::NAN,
        ..BfgsOptions::default()
    };
    assert!(minimize_preconditioned_bfgs(&obj, &metric, &[0.0; 8], &bad).is_err());
}

#[test]
fn unscaling_overflow_is_reported_not_returned() {
    let (obj, _, _) = fixture();
    // scale = 1e-150, so a chart coordinate of 1e200 needs y = 1e350.
    let mut diagonal = vec![1.0; 8];
    diagonal[0] = 1e300;
    let metric = DiagonalMetric::new(&diagonal).unwrap();
    let mut start = [0.0; 8];
    start[0] = 1e200;
    for result in [
        minimize_preconditioned_lbfgs(&obj, &metric, &start, &LbfgsOptions::default()),
        minimize_preconditioned_bfgs(&obj, &metric, &start, &BfgsOptions::default()),
    ] {
        assert!(matches!(
            result,
            Err(OptimizeError::Evaluation(EvalError::NonFinite(_)))
        ));
    }
}

/// `E(z) = scale * z[0]`: a constant gradient whose square overflows.
struct Linear(f64);
impl Objective for Linear {
    fn dimension(&self) -> usize {
        1
    }
    fn evaluate(&self, z: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
        validate_buffers(z, g, 1)?;
        g[0] = self.0;
        Ok(self.0 * z[0])
    }
}

#[test]
fn gradient_norm_uses_the_overflow_safe_norm() {
    let identity = DiagonalMetric::identity(1).unwrap();
    for scale in [1e200, 1e-200] {
        let obj = Linear(scale);
        let b = BfgsOptions {
            max_iterations: 0,
            ..BfgsOptions::default()
        };
        let l = LbfgsOptions {
            max_iterations: 0,
            ..LbfgsOptions::default()
        };
        let plain = minimize(&obj, &[0.0], &b).unwrap();
        let pre = minimize_preconditioned_bfgs(&obj, &identity, &[0.0], &b).unwrap();
        assert_eq!(plain.gradient_norm.to_bits(), pre.gradient_norm.to_bits());
        assert_eq!(pre.gradient_norm, scale);
        let plain = minimize_lbfgs(&obj, &[0.0], &l).unwrap();
        let pre = minimize_preconditioned_lbfgs(&obj, &identity, &[0.0], &l).unwrap();
        assert_eq!(plain.gradient_norm.to_bits(), pre.gradient_norm.to_bits());
        assert_eq!(pre.gradient_norm, scale);
    }
}
