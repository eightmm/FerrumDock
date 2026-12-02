use fd_core::{EvalError, Vec3};
use fd_scoring::ad4::{Ad4AtomType as T, Ad4Profile, Ad4Site};
use fd_scoring::{Ad4ReceptorGrid, SearchBox};

fn site(x: f64, y: f64, z: f64, atom_type: T, charge: f64) -> Ad4Site {
    Ad4Site {
        position: Vec3::new(x, y, z),
        atom_type,
        charge,
    }
}

/// Receptor atoms kept off every lattice node used below and outside the box.
fn receptor() -> Vec<Ad4Site> {
    vec![
        site(3.13, 0.17, -0.41, T::C, 0.12),
        site(-3.07, 1.11, 0.73, T::HD, 0.30),
        site(0.21, -3.19, 1.07, T::OA, -0.42),
        site(1.09, 3.23, -1.13, T::NA, -0.25),
        site(-1.17, 0.37, 3.09, T::SA, -0.08),
        site(0.53, -0.61, -3.11, T::Zn, 0.80),
    ]
}

fn ligand_types() -> Vec<T> {
    vec![T::C, T::HD, T::OA, T::NA, T::SA, T::Zn]
}

fn direct(profile: &Ad4Profile, probe: &Ad4Site, receptor: &[Ad4Site]) -> f64 {
    receptor
        .iter()
        .map(|r| profile.evaluate(probe, r).unwrap().energy)
        .sum()
}

fn build(spacing: f64, size: f64, profile: &Ad4Profile) -> Ad4ReceptorGrid {
    let search_box = SearchBox::new(Vec3::ZERO, Vec3::new(size, size, size)).unwrap();
    Ad4ReceptorGrid::new(&receptor(), &search_box, spacing, profile, &ligand_types()).unwrap()
}

fn wide_profile() -> Ad4Profile {
    Ad4Profile::new(Default::default(), 100.0).unwrap()
}

#[test]
fn nodes_match_direct_profile_for_all_types_and_charge_signs() {
    let profile = Ad4Profile::default();
    let grid = build(0.5, 2.0, &profile);
    let (min, _) = grid.bounds();
    let [nx, ny, nz] = grid.nodes();
    let rec = receptor();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let position = min + Vec3::new(i as f64, j as f64, k as f64) * 0.5;
                for (n, &atom_type) in ligand_types().iter().enumerate() {
                    for charge in [-0.4, 0.0, 0.35] {
                        let probe = Ad4Site {
                            position,
                            atom_type,
                            charge: charge + 0.01 * n as f64,
                        };
                        let expected = direct(&profile, &probe, &rec);
                        let got = grid.evaluate_site(&probe).unwrap().energy;
                        assert!(
                            (got - expected).abs() <= 1e-9 * (1.0 + expected.abs()),
                            "{atom_type:?} q={charge} node ({i},{j},{k}): {got} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn gradient_matches_central_difference_inside_a_cell() {
    let grid = build(0.5, 3.0, &Ad4Profile::default());
    let probe = site(0.13, -0.27, 0.41, T::OA, -0.33);
    let analytic = grid.evaluate_site(&probe).unwrap().gradient;
    let h = 1e-4; // well inside one 0.5 A cell
    let energy_at = |delta: Vec3| {
        let moved = Ad4Site {
            position: probe.position + delta,
            ..probe
        };
        grid.evaluate_site(&moved).unwrap().energy
    };
    let numeric = Vec3::new(
        (energy_at(Vec3::new(h, 0.0, 0.0)) - energy_at(Vec3::new(-h, 0.0, 0.0))) / (2.0 * h),
        (energy_at(Vec3::new(0.0, h, 0.0)) - energy_at(Vec3::new(0.0, -h, 0.0))) / (2.0 * h),
        (energy_at(Vec3::new(0.0, 0.0, h)) - energy_at(Vec3::new(0.0, 0.0, -h))) / (2.0 * h),
    );
    for (a, n) in [
        (analytic.x, numeric.x),
        (analytic.y, numeric.y),
        (analytic.z, numeric.z),
    ] {
        assert!((a - n).abs() <= 1e-6 * (1.0 + n.abs()), "{a} vs {n}");
    }
    assert!(analytic.norm() > 1e-6);

    let (total, gradients) = grid.evaluate_sites(&[probe, probe]).unwrap();
    assert!((total - 2.0 * grid.evaluate_site(&probe).unwrap().energy).abs() < 1e-12);
    assert_eq!(gradients, vec![analytic, analytic]);
}

#[test]
fn off_node_error_shrinks_at_second_order_under_refinement() {
    // Cutoff beyond every distance so the truncation step does not enter.
    let profile = wide_profile();
    // Receptor pushed out to ~6 A so the smooth, asymptotic regime applies.
    let far: Vec<Ad4Site> = receptor()
        .into_iter()
        .map(|r| Ad4Site {
            position: r.position * 2.0,
            ..r
        })
        .collect();
    let probes: Vec<Ad4Site> = [
        (0.137, -0.213, 0.291),
        (-0.311, 0.173, -0.097),
        (0.263, 0.331, -0.307),
        (-0.191, -0.349, 0.213),
        (0.071, 0.113, 0.389),
    ]
    .into_iter()
    .map(|(x, y, z)| site(x, y, z, T::C, 0.2))
    .collect();
    let expected: Vec<f64> = probes.iter().map(|p| direct(&profile, p, &far)).collect();
    let search_box = SearchBox::new(Vec3::ZERO, Vec3::new(1.5, 1.5, 1.5)).unwrap();
    // RMS over several points avoids sign cancellation at a single point.
    let errors: Vec<f64> = [0.5, 0.25, 0.125]
        .into_iter()
        .map(|spacing| {
            let grid = Ad4ReceptorGrid::new(&far, &search_box, spacing, &profile, &[T::C]).unwrap();
            let sum: f64 = probes
                .iter()
                .zip(&expected)
                .map(|(p, e)| (grid.evaluate_site(p).unwrap().energy - e).powi(2))
                .sum();
            (sum / probes.len() as f64).sqrt()
        })
        .collect();
    // Second order: ~4x per halving, ~16x over two halvings. The coarse step
    // is still slightly pre-asymptotic, hence the loose per-step bound.
    for pair in errors.windows(2) {
        assert!(pair[0] / pair[1] > 2.5, "errors {errors:?}");
    }
    let overall = errors[0] / errors[2];
    assert!((10.0..25.0).contains(&overall), "errors {errors:?}");
}

#[test]
fn rejects_invalid_construction_and_queries() {
    let profile = Ad4Profile::default();
    let search_box = SearchBox::new(Vec3::ZERO, Vec3::new(2.0, 2.0, 2.0)).unwrap();
    let rec = receptor();
    let new = |rec: &[Ad4Site], spacing: f64, types: &[T]| {
        Ad4ReceptorGrid::new(rec, &search_box, spacing, &profile, types)
    };
    for spacing in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        assert!(new(&rec, spacing, &[T::C]).is_err(), "spacing {spacing}");
    }
    assert!(new(&rec, 0.5, &[]).is_err());
    assert!(new(&rec, 0.5, &[T::C, T::C]).is_err());
    assert!(matches!(
        new(&rec, 1e-6, &[T::C]),
        Err(EvalError::InvalidInput(_))
    ));
    let mut bad = rec.clone();
    bad[0].charge = f64::NAN;
    assert!(new(&bad, 0.5, &[T::C]).is_err());
    let mut bad = rec.clone();
    bad[0].position = Vec3::new(f64::INFINITY, 0.0, 0.0);
    assert!(new(&bad, 0.5, &[T::C]).is_err());
    // Receptor atom exactly on lattice node (-1, -1, -1).
    let on_node = [site(-1.0, -1.0, -1.0, T::C, 0.0)];
    assert!(matches!(
        new(&on_node, 0.5, &[T::C]),
        Err(EvalError::SingularGeometry(_))
    ));
    assert!(SearchBox::new(Vec3::new(f64::NAN, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0)).is_err());

    let grid = new(&rec, 0.5, &[T::C]).unwrap();
    assert!(grid.evaluate_site(&site(0.0, 0.0, 0.0, T::C, 0.0)).is_ok());
    for bad in [
        site(0.0, 0.0, 0.0, T::C, f64::NAN),
        site(f64::NAN, 0.0, 0.0, T::C, 0.0),
        site(0.0, 0.0, 0.0, T::OA, 0.0),
        site(1.01, 0.0, 0.0, T::C, 0.0),
        site(0.0, -1.01, 0.0, T::C, 0.0),
    ] {
        assert!(grid.evaluate_site(&bad).is_err());
    }

    // Sparse receptor exceeding binning cell volume falls back to linear scan cleanly.
    let sparse = [
        site(0.75, 0.75, 0.75, T::C, 0.25),
        site(2056.25, 2056.25, 2056.25, T::C, -0.25),
    ];
    let sparse_grid = new(&sparse, 0.5, &[T::C]).unwrap();
    let probe = site(0.0, 0.0, 0.0, T::C, -0.3);
    let eval = sparse_grid.evaluate_site(&probe).unwrap();
    let direct = profile.evaluate(&probe, &sparse[0]).unwrap().energy;
    assert!((eval.energy - direct).abs() < 1e-12);
}
