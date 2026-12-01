//! `FixedChartObjective` on prepared molecules: finite differences at a finite
//! chart rotation and bounded CPU minimization. This crate is used because it
//! depends on both the importer and the optimizer. A lower search objective is
//! not a docking result.

#![forbid(unsafe_code)]

use fd_chem::{build_molecular_system, load_prepared_molecule};
use fd_core::{EvalError, Objective, Pose, UnitQuaternion, Vec3};
use fd_optim::{minimize, BfgsOptions, OptimizationResult};
use fd_scoring::{FixedChartObjective, MolecularSystem, ReceptorGrid, SearchBox, VinaPairScorer};
use std::cell::Cell;
use std::fs;
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn load_system(receptor: &str, ligand: &str, search_box: SearchBox) -> MolecularSystem {
    let load = |name: &str| load_prepared_molecule(&fixtures().join(name)).expect(name);
    build_molecular_system(
        &load(receptor),
        &load(ligand),
        search_box,
        VinaPairScorer::default(),
    )
    .expect("molecular system")
}

fn mini_system() -> MolecularSystem {
    load_system(
        "mini_receptor.fdmol",
        "one_torsion_ligand.fdmol",
        SearchBox::new(Vec3::ZERO, Vec3::new(24.0, 24.0, 24.0)).unwrap(),
    )
}

/// The identity pose of these synthetic fixtures has a coincident atom pair, so
/// charts are centered on a displaced, rotated pose.
fn mini_base() -> Pose {
    let mut base = Pose::identity(1);
    base.translation = Vec3::new(0.713, -3.137, 2.291);
    base.orientation = UnitQuaternion::from_rotation_vector(Vec3::new(0.31, -0.22, 0.47)).unwrap();
    base.torsions[0] = 0.61;
    base
}

/// The three numbers of `"key": [a, b, c]` in a committed `box.json`.
fn triple(json: &str, key: &str) -> Vec3 {
    let list = json
        .split_once(&format!("\"{key}\""))
        .and_then(|(_, tail)| tail.split_once('['))
        .and_then(|(_, tail)| tail.split_once(']'))
        .expect(key)
        .0;
    let v: Vec<f64> = list.split(',').map(|n| n.trim().parse().unwrap()).collect();
    assert_eq!(v.len(), 3);
    Vec3::new(v[0], v[1], v[2])
}

fn trypsin_system() -> MolecularSystem {
    let json = fs::read_to_string(fixtures().join("pdb_complexes/3ptb/box.json")).unwrap();
    load_system(
        "pdb_complexes/3ptb/receptor.fdmol",
        "pdb_complexes/3ptb/ligand.fdmol",
        SearchBox::new(triple(&json, "center"), triple(&json, "size")).unwrap(),
    )
}

fn value(objective: &impl Objective, z: &[f64]) -> f64 {
    objective
        .evaluate(z, &mut vec![0.0; objective.dimension()])
        .unwrap()
}

fn check_chart_gradient(
    system: &MolecularSystem,
    grid: Option<&ReceptorGrid>,
    base: Pose,
    eta: &[f64],
) {
    let objective = match grid {
        Some(grid) => FixedChartObjective::grid(system, grid, base),
        None => FixedChartObjective::direct(system, base),
    }
    .unwrap();
    // phi = 0.7 * (2, -3, 6) / 7, so ||phi|| = 0.7 rad.
    let mut z = vec![0.11, -0.07, 0.13, 0.2, -0.3, 0.6];
    z.extend_from_slice(eta);
    assert!((Vec3::new(z[3], z[4], z[5]).norm() - 0.7).abs() < 1e-15);
    let mut gradient = vec![0.0; objective.dimension()];
    objective.evaluate(&z, &mut gradient).unwrap();
    for i in 0..z.len() {
        let h = 1e-6;
        let (mut plus, mut minus) = (z.clone(), z.clone());
        plus[i] += h;
        minus[i] -= h;
        let numerical = (value(&objective, &plus) - value(&objective, &minus)) / (2.0 * h);
        assert!(
            (numerical - gradient[i]).abs() < 1e-6 * numerical.abs().max(1.0),
            "grid={} component {i}: analytic {} numerical {numerical}",
            grid.is_some(),
            gradient[i]
        );
    }
    // The uncorrected world-frame gradient must be distinguishably wrong here.
    let pose = objective.chart().pose_at(&z).unwrap();
    let tangent = match grid {
        Some(grid) => system.evaluate_grid(grid, &pose),
        None => system.evaluate_direct(&pose),
    }
    .unwrap()
    .param_gradient;
    let difference = (3..6)
        .map(|i| (tangent[i] - gradient[i]).abs())
        .fold(0.0, f64::max);
    assert!(difference > 1e-3, "naive gradient differs by {difference}");
}

#[test]
fn chart_gradient_matches_finite_differences_at_a_finite_rotation() {
    let mini = mini_system();
    let grid = ReceptorGrid::build(&mini, "hash", "policy", 0.5).unwrap();
    check_chart_gradient(&mini, None, mini_base(), &[0.25]);
    check_chart_gradient(&mini, Some(&grid), mini_base(), &[0.25]);
    check_chart_gradient(&trypsin_system(), None, Pose::identity(1), &[0.25]);
}

/// Minimize from the chart origin and check the returned state independently.
fn check_minimization(
    name: &str,
    system: &MolecularSystem,
    grid: Option<&ReceptorGrid>,
    base: Pose,
    options: &BfgsOptions,
) -> OptimizationResult {
    let objective = match grid {
        Some(grid) => FixedChartObjective::grid(system, grid, base),
        None => FixedChartObjective::direct(system, base),
    }
    .unwrap();
    let origin = vec![0.0; objective.dimension()];
    let start = value(&objective, &origin);
    let result = minimize(&objective, &origin, options).unwrap();
    println!(
        "{name}: {start:.6} -> {:.6} kcal/mol, |g| {:.3e}, {} iterations, {} evaluations, {}",
        result.energy,
        result.gradient_norm,
        result.iterations,
        result.evaluations,
        result.termination
    );
    assert!(result.energy < start, "{result:?}");
    assert!(result.evaluations <= options.max_evaluations);
    assert!(result
        .point
        .iter()
        .chain(&result.gradient)
        .all(|v| v.is_finite()));
    assert!(
        Vec3::new(result.point[3], result.point[4], result.point[5]).norm() < std::f64::consts::PI
    );
    let pose = objective.chart().pose_at(&result.point).unwrap();
    let breakdown = match grid {
        Some(grid) => system.evaluate_grid(grid, &pose),
        None => system.evaluate_direct(&pose),
    }
    .unwrap()
    .breakdown;
    assert_eq!(breakdown.search_objective, result.energy);
    result
}

#[test]
fn cpu_minimization_lowers_the_synthetic_fixture_objective() {
    let mini = mini_system();
    let grid = ReceptorGrid::build(&mini, "hash", "policy", 0.375).unwrap();
    let options = BfgsOptions::default();
    check_minimization("mini direct", &mini, None, mini_base(), &options);
    check_minimization("mini grid", &mini, Some(&grid), mini_base(), &options);
}

#[test]
fn cpu_minimization_lowers_the_3ptb_crystal_pose_objective() {
    check_minimization(
        "3ptb direct",
        &trypsin_system(),
        None,
        Pose::identity(1),
        &BfgsOptions::default(),
    );
}

/// Counts the out-of-domain trials an optimizer sends to the chart.
struct CountingDomain<'a> {
    inner: FixedChartObjective<'a>,
    rejected: Cell<usize>,
}

impl Objective for CountingDomain<'_> {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        let result = self.inner.evaluate(point, gradient);
        if matches!(result, Err(EvalError::OutOfDomain(_))) {
            self.rejected.set(self.rejected.get() + 1);
        }
        result
    }
}

#[test]
fn line_search_backs_off_from_the_chart_boundary() {
    let system = mini_system();
    let objective = CountingDomain {
        inner: FixedChartObjective::direct(&system, mini_base()).unwrap(),
        rejected: Cell::new(0),
    };
    let origin = [0.0; 7];
    let mut gradient = [0.0; 7];
    let start = objective.evaluate(&origin, &mut gradient).unwrap();
    // Make the first steepest-descent trial rotate by about 20 rad.
    let rotation = Vec3::new(gradient[3], gradient[4], gradient[5]).norm();
    assert!(rotation > 0.0);
    let options = BfgsOptions {
        initial_step: 20.0 / rotation,
        max_line_search_steps: 80,
        ..BfgsOptions::default()
    };
    let result = minimize(&objective, &origin, &options).unwrap();
    assert!(objective.rejected.get() > 0);
    assert!(result.iterations > 0 && result.energy < start, "{result:?}");
}

#[test]
fn chart_construction_rejects_mismatched_inputs() {
    let system = mini_system();
    assert!(FixedChartObjective::direct(&system, Pose::identity(2)).is_err());
    let grid = ReceptorGrid::build(&system, "hash", "policy", 1.0).unwrap();
    let mut other = system.clone();
    other.search_box.penalty_stiffness = 1.0;
    assert!(FixedChartObjective::grid(&other, &grid, mini_base()).is_err());
    let objective = FixedChartObjective::direct(&system, mini_base()).unwrap();
    assert!(objective.evaluate(&[0.0; 6], &mut [0.0; 6]).is_err());
    assert!(matches!(
        objective.evaluate(&[0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0], &mut [0.0; 7]),
        Err(EvalError::OutOfDomain(_))
    ));
}
