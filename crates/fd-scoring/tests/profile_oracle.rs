//! Expected values are written from the published formulas with literal
//! constants, independently of the code under test. Agreement is analytic only:
//! no upstream binary was run.

use fd_core::{EvalError, Vec3};
use fd_scoring::molecular::XS_PROBE_PARAMETERS;
use fd_scoring::profiles::*;
use fd_scoring::{AtomSite, PairTerms, VinaPairScorer};

use ScorerProfileId::{Vina, Vinardo};
use ScorerSiteType as T;

const BOTH: [ScorerProfileId; 2] = [Vina, Vinardo];

/// `(code, vina radius, vinardo radius, hydrophobic, donor, acceptor)`.
#[rustfmt::skip]
const TABLE: [(&str, f64, f64, bool, bool, bool); 19] = [
    ("C_H",   1.9, 2.0, true,  false, false),
    ("C_P",   1.9, 2.0, false, false, false),
    ("N_P",   1.8, 1.7, false, false, false),
    ("N_D",   1.8, 1.7, false, true,  false),
    ("N_A",   1.8, 1.7, false, false, true),
    ("N_DA",  1.8, 1.7, false, true,  true),
    ("O_P",   1.7, 1.6, false, false, false),
    ("O_D",   1.7, 1.6, false, true,  false),
    ("O_A",   1.7, 1.6, false, false, true),
    ("O_DA",  1.7, 1.6, false, true,  true),
    ("S_P",   2.0, 2.0, false, false, false),
    ("P_P",   2.1, 2.1, false, false, false),
    ("F_H",   1.5, 1.5, true,  false, false),
    ("Cl_H",  1.8, 1.8, true,  false, false),
    ("Br_H",  2.0, 2.0, true,  false, false),
    ("I_H",   2.2, 2.2, true,  false, false),
    ("Si",    2.2, 2.2, false, false, false),
    ("At",    2.3, 2.3, false, false, false),
    ("Met_D", 1.2, 1.2, false, true,  false),
];

fn site(atom_index: usize, site_type: T, x: f64, y: f64, z: f64) -> TypedSite {
    TypedSite {
        atom_index,
        site_type,
        position: Vec3::new(x, y, z),
    }
}

fn close(actual: f64, expected: f64, context: &str) {
    assert!(
        (actual - expected).abs() < 1e-13,
        "{context}: {actual} != {expected}"
    );
}

fn terms_array(t: PairTerms) -> [f64; 5] {
    [
        t.gauss1,
        t.gauss2,
        t.repulsion,
        t.hydrophobic,
        t.hydrogen_bond,
    ]
}

#[test]
fn registry_radii_flags_and_codes_match_literals() {
    assert_eq!(T::ALL.len(), TABLE.len());
    for (index, (kind, row)) in T::ALL.into_iter().zip(TABLE).enumerate() {
        let (code, vina, vinardo, hydrophobic, donor, acceptor) = row;
        assert_eq!(kind.code(), code);
        assert_eq!(code.parse::<T>().unwrap(), kind);
        assert_eq!(profile_for(Vina).radius_angstrom(kind), vina, "{code}");
        assert_eq!(
            profile_for(Vinardo).radius_angstrom(kind),
            vinardo,
            "{code}"
        );
        assert_eq!(
            (kind.hydrophobic(), kind.donor(), kind.acceptor()),
            (hydrophobic, donor, acceptor),
            "{code}"
        );
        assert_eq!(
            XS_PROBE_PARAMETERS[index],
            (vina, hydrophobic, donor, acceptor),
            "{code}"
        );
    }
    for code in [
        "C_H_CG0", "C_P_CG3", "G0", "G3", "W", "c_h", "A", "C", "SA", "HD", "",
    ] {
        assert!(code.parse::<T>().is_err(), "{code}");
    }
}

#[test]
fn profile_metadata_matches_literals() {
    let vina = profile_for(Vina);
    let vinardo = profile_for(Vinardo);
    assert_eq!((vina.id(), vinardo.id()), (Vina, Vinardo));
    assert_eq!(vina.tag(), "vina-vina-bb64e5e2");
    assert_eq!(vinardo.tag(), "vinardo-vina-bb64e5e2");
    let w = vinardo.weights();
    assert_eq!(
        [
            w.gauss1,
            w.gauss2,
            w.repulsion,
            w.hydrophobic,
            w.hydrogen_bond
        ],
        [-0.045, 0.0, 0.8, -0.035, -0.6]
    );
    let w = vina.weights();
    let old = VinaPairScorer::default().weights;
    assert_eq!(
        [
            w.gauss1,
            w.gauss2,
            w.repulsion,
            w.hydrophobic,
            w.hydrogen_bond
        ],
        [
            old.gauss1,
            old.gauss2,
            old.repulsion,
            old.hydrophobic,
            old.hydrogen_bond
        ]
    );
    let shape = |offset, width| GaussianShape { offset, width };
    let ramp = |full, zero| RampShape { full, zero };
    assert_eq!(
        vina.shapes(),
        TermShapes {
            gauss1: shape(0.0, 0.5),
            gauss2: Some(shape(3.0, 2.0)),
            repulsion_offset: 0.0,
            hydrophobic: ramp(0.5, 1.5),
            hydrogen_bond: ramp(-0.7, 0.0),
        }
    );
    assert_eq!(
        vinardo.shapes(),
        TermShapes {
            gauss1: shape(0.0, 0.8),
            gauss2: None,
            repulsion_offset: 0.0,
            hydrophobic: ramp(0.0, 2.5),
            hydrogen_bond: ramp(-0.6, 0.0),
        }
    );
    for profile in [vina, vinardo] {
        assert_eq!(profile.cutoff_angstrom(), 8.0);
        assert_eq!(profile.rotor_weight(), 0.05846);
        let provenance = profile.provenance();
        assert_eq!(
            provenance.commit,
            "bb64e5e26b520569a86360d69248069b5e665b3f"
        );
        for file in [
            "scoring_function.h",
            "potentials.h",
            "vina.h",
            "atom_constants.h",
        ] {
            assert!(provenance.files.iter().any(|f| f.ends_with(file)));
        }
        assert!(!provenance.paper_tables_verified);
        assert!(profile
            .limitations()
            .iter()
            .any(|l| l.code() == "no-upstream-binary-parity"));
    }
    assert_eq!(
        vinardo.provenance().paper_doi,
        Some("10.1371/journal.pone.0155183")
    );
    for code in ["paper-tables-unverified", "smina-variant-not-claimed"] {
        assert!(vinardo.limitations().iter().any(|l| l.code() == code));
    }
}

/// `(d, repulsion, hydrophobic, dhydrophobic, hbond, dhbond)`, hand computed.
type Row = (f64, f64, f64, f64, f64, f64);

#[rustfmt::skip]
const VINA_ROWS: &[Row] = &[
    (-1.0,   1.0,      1.0,   0.0,  1.0,           0.0),
    (-0.701, 0.491401, 1.0,   0.0,  1.0,           0.0),
    (-0.7,   0.49,     1.0,   0.0,  1.0,           0.0),
    (-0.699, 0.488601, 1.0,   0.0,  0.699 / 0.7,   -1.0 / 0.7),
    (-0.35,  0.1225,   1.0,   0.0,  0.5,           -1.0 / 0.7),
    (-0.001, 1e-6,     1.0,   0.0,  0.001 / 0.7,   -1.0 / 0.7),
    (0.0,    0.0,      1.0,   0.0,  0.0,           0.0),
    (0.4,    0.0,      1.0,   0.0,  0.0,           0.0),
    (0.5,    0.0,      1.0,   0.0,  0.0,           0.0),
    (0.501,  0.0,      0.999, -1.0, 0.0,           0.0),
    (0.8,    0.0,      0.7,   -1.0, 0.0,           0.0),
    (1.499,  0.0,      0.001, -1.0, 0.0,           0.0),
    (1.5,    0.0,      0.0,   0.0,  0.0,           0.0),
    (3.0,    0.0,      0.0,   0.0,  0.0,           0.0),
];

#[rustfmt::skip]
const VINARDO_ROWS: &[Row] = &[
    (-1.0,   1.0,      1.0,    0.0,  1.0,         0.0),
    (-0.601, 0.361201, 1.0,    0.0,  1.0,         0.0),
    (-0.6,   0.36,     1.0,    0.0,  1.0,         0.0),
    (-0.599, 0.358801, 1.0,    0.0,  0.599 / 0.6, -1.0 / 0.6),
    (-0.3,   0.09,     1.0,    0.0,  0.5,         -1.0 / 0.6),
    (-0.001, 1e-6,     1.0,    0.0,  0.001 / 0.6, -1.0 / 0.6),
    (0.0,    0.0,      1.0,    0.0,  0.0,         0.0),
    (0.001,  0.0,      0.9996, -0.4, 0.0,         0.0),
    (0.8,    0.0,      0.68,   -0.4, 0.0,         0.0),
    (1.5,    0.0,      0.4,    -0.4, 0.0,         0.0),
    (2.499,  0.0,      0.0004, -0.4, 0.0,         0.0),
    (2.5,    0.0,      0.0,    0.0,  0.0,         0.0),
    (3.0,    0.0,      0.0,    0.0,  0.0,         0.0),
];

#[test]
fn surface_terms_match_hand_values_on_every_branch_and_knot() {
    for (id, rows) in [(Vina, VINA_ROWS), (Vinardo, VINARDO_ROWS)] {
        for &(d, repulsion, hydrophobic, dhydrophobic, hbond, dhbond) in rows {
            let (g1, dg1, g2, dg2, weights) = match id {
                Vina => {
                    let g1 = (-(d * d) / 0.25_f64).exp();
                    let g2 = (-((d - 3.0) * (d - 3.0)) / 4.0_f64).exp();
                    (
                        g1,
                        -8.0 * d * g1,
                        g2,
                        -0.5 * (d - 3.0) * g2,
                        [-0.035579, -0.005156, 0.840245, -0.035069, -0.587439],
                    )
                }
                Vinardo => {
                    let g1 = (-(d * d) / 0.64_f64).exp();
                    (
                        g1,
                        -3.125 * d * g1,
                        0.0,
                        0.0,
                        [-0.045, 0.0, 0.8, -0.035, -0.6],
                    )
                }
            };
            let drepulsion = if d < 0.0 { 2.0 * d } else { 0.0 };
            // C_H/C_H: hydrophobic only. N_D/O_A: H bond only, both orders.
            // C_P/C_P: neither.
            for (left, right, hy, hb) in [
                (T::CH, T::CH, true, false),
                (T::ND, T::OA, false, true),
                (T::OA, T::ND, false, true),
                (T::CP, T::CP, false, false),
            ] {
                let on = |flag: bool, value: f64| if flag { value } else { 0.0 };
                let raw = [g1, g2, repulsion, on(hy, hydrophobic), on(hb, hbond)];
                let slope = [dg1, dg2, drepulsion, on(hy, dhydrophobic), on(hb, dhbond)];
                let value = profile_for(id)
                    .evaluate_surface_distance(d, left, right)
                    .unwrap();
                let context = format!("{id:?} d={d} {}/{}", left.code(), right.code());
                for i in 0..5 {
                    close(terms_array(value.terms)[i], raw[i], &context);
                    close(
                        terms_array(value.weighted_terms)[i],
                        weights[i] * raw[i],
                        &context,
                    );
                }
                close(
                    value.energy,
                    (0..5).map(|i| weights[i] * raw[i]).sum(),
                    &context,
                );
                close(
                    value.d_energy_dd,
                    (0..5).map(|i| weights[i] * slope[i]).sum(),
                    &context,
                );
            }
        }
        for d in [f64::NAN, f64::INFINITY] {
            assert!(profile_for(id)
                .evaluate_surface_distance(d, T::CH, T::CH)
                .is_err());
        }
    }
}

#[test]
fn pair_energy_uses_profile_radii_and_cutoff_is_on_center_distance() {
    // C_H pair at r = 5.0: d = 1.2 under Vina, 1.0 under Vinardo.
    let left = site(7, T::CH, 0.0, 0.0, 0.0);
    let right = site(3, T::CH, 3.0, 4.0, 0.0);
    let value = DifferentialOracle
        .compare_pair_profiles(&left, &right)
        .unwrap();
    let vina = -0.035579 * (-5.76_f64).exp() - 0.005156 * (-0.81_f64).exp() - 0.035069 * 0.3;
    let vinardo = -0.045 * (-1.5625_f64).exp() - 0.035 * 0.6;
    close(value.vina.surface_distance, 1.2, "vina d");
    close(value.vinardo.surface_distance, 1.0, "vinardo d");
    close(value.vina.energy, vina, "vina");
    close(value.vinardo.energy, vinardo, "vinardo");
    close(value.difference.energy, vinardo - vina, "difference");
    assert_eq!((value.left_atom_index, value.right_atom_index), (7, 3));
    let slope = -0.045 * -3.125 * (-1.5625_f64).exp() - 0.035 * -0.4;
    close(value.vinardo.d_energy_dr, slope, "slope");
    // Gradient of the energy for the left atom points along left - right.
    close(value.vinardo.gradient_left.x, -0.6 * slope, "gx");
    close(value.vinardo.gradient_left.y, -0.8 * slope, "gy");
    assert_eq!(
        value.difference.gradient_left,
        value.vinardo.gradient_left - value.vina.gradient_left
    );
    close(
        value.difference.d_energy_dr,
        value.vinardo.d_energy_dr - value.vina.d_energy_dr,
        "slope difference",
    );
    assert_eq!(
        value.difference.weighted_terms.gauss2,
        -value.vina.weighted_terms.gauss2
    );

    // I_H pair, radii 2.2: d = r - 4.4 in both profiles.
    for id in BOTH {
        let profile = profile_for(id);
        let origin = site(0, T::IH, 0.0, 0.0, 0.0);
        let inside = profile
            .evaluate_pair(&origin, &site(1, T::IH, 7.999, 0.0, 0.0))
            .unwrap();
        let d: f64 = 7.999 - 4.4;
        let expected = match id {
            Vina => {
                -0.035579 * (-(d * d) / 0.25).exp()
                    - 0.005156 * (-((d - 3.0) * (d - 3.0)) / 4.0).exp()
            }
            Vinardo => -0.045 * (-(d * d) / 0.64).exp(),
        };
        assert!(inside.within_cutoff && inside.energy != 0.0);
        close(inside.energy, expected, "inside cutoff");
        for r in [8.0, 8.001, 50.0] {
            let outside = profile
                .evaluate_pair(&origin, &site(1, T::IH, r, 0.0, 0.0))
                .unwrap();
            assert!(!outside.within_cutoff);
            assert_eq!(outside.energy, 0.0);
            assert_eq!(outside.d_energy_dr, 0.0);
            assert_eq!(outside.gradient_left, Vec3::ZERO);
            assert_eq!(outside.terms, PairTerms::default());
            assert_eq!(outside.weighted_terms, PairTerms::default());
        }
    }
}

#[test]
fn vina_profile_equals_existing_scorer_for_all_type_pairs() {
    let old = VinaPairScorer::default();
    let profile = profile_for(Vina);
    let mut distances: Vec<f64> = (1..=900).step_by(7).map(|i| f64::from(i) * 0.01).collect();
    distances.extend([2.7, 3.4, 3.9, 4.9, 7.999, 8.0, 8.001]);
    for (i, left) in T::ALL.into_iter().enumerate() {
        for (j, right) in T::ALL.into_iter().enumerate() {
            let reference = |index: usize, position| {
                let (radius_angstrom, hydrophobic, donor, acceptor) = XS_PROBE_PARAMETERS[index];
                AtomSite {
                    position,
                    radius_angstrom,
                    hydrophobic,
                    donor,
                    acceptor,
                }
            };
            // Also hit the Vina knots as nearly as positions allow.
            let radii = XS_PROBE_PARAMETERS[i].0 + XS_PROBE_PARAMETERS[j].0;
            let knots = [-0.7, 0.0, 0.5, 1.5].map(|d| d + radii);
            for &r in distances.iter().chain(&knots) {
                let a = site(0, left, 0.3, -0.2, 0.1);
                let b = site(1, right, 0.3 + 0.48 * r, -0.2 + 0.6 * r, 0.1 + 0.64 * r);
                let new = profile.evaluate_pair(&a, &b).unwrap();
                let expected = old
                    .evaluate(&reference(i, a.position), &reference(j, b.position))
                    .unwrap();
                assert_eq!(new.terms, expected.terms);
                assert_eq!(new.energy, expected.energy);
                assert_eq!(new.d_energy_dr, expected.d_energy_dr);
                assert_eq!(new.gradient_left, expected.gradient_left);
                assert_eq!(new.gradient_right, expected.gradient_right);
            }
        }
    }
}

#[test]
fn finite_differences_cover_every_smooth_interval_of_both_profiles() {
    for id in BOTH {
        let profile = profile_for(id);
        // Interval midpoints, including each ramp interior.
        let points: &[f64] = match id {
            Vina => &[-1.1, -0.35, 0.25, 1.0, 2.2],
            Vinardo => &[-1.1, -0.3, 0.4, 1.25, 2.2, 3.1],
        };
        for (left, right) in [(T::CH, T::CH), (T::ND, T::OA), (T::CP, T::SP)] {
            for &d in points {
                let r = d + profile.radius_angstrom(left) + profile.radius_angstrom(right);
                let sites = [
                    site(10, left, 0.2, -0.4, 0.7),
                    site(4, right, 0.2 + 0.48 * r, -0.4 + 0.6 * r, 0.7 + 0.64 * r),
                ];
                let report =
                    verify_gradient_finite_difference(id, &sites, &[(10, 4)], 1e-6).unwrap();
                assert_eq!(report.profile_tag, profile.tag());
                assert_eq!(report.checked_count(), 6, "{id:?} {d}");
                assert_eq!(
                    report.verdict(1e-8),
                    FiniteDifferenceVerdict::Passed,
                    "{id:?} {d} {:?}",
                    report.max_abs_error()
                );
                assert_eq!(report.verdict(f64::NAN), FiniteDifferenceVerdict::Failed);
            }
        }
    }
}

#[test]
fn finite_difference_reports_every_boundary_instead_of_passing() {
    use NonsmoothBoundary as B;
    let rep = B::Repulsion { d: 0.0 };
    let hy = |d| B::HydrophobicRamp { d };
    let hb = |d| B::HydrogenBondRamp { d };
    // I_H/I_H radii sum to 4.4; N_D/O_A to 3.5 (Vina) and 3.3 (Vinardo).
    let cases: Vec<(ScorerProfileId, T, T, f64, Vec<B>)> = vec![
        (Vina, T::IH, T::IH, 4.4, vec![rep]),
        (Vina, T::IH, T::IH, 4.9, vec![hy(0.5)]),
        (Vina, T::IH, T::IH, 5.9, vec![hy(1.5)]),
        (Vina, T::ND, T::OA, 2.8, vec![hb(-0.7)]),
        (Vina, T::ND, T::OA, 3.5, vec![rep, hb(0.0)]),
        (Vinardo, T::IH, T::IH, 4.4, vec![rep, hy(0.0)]),
        (Vinardo, T::IH, T::IH, 6.9, vec![hy(2.5)]),
        (Vinardo, T::ND, T::OA, 2.7, vec![hb(-0.6)]),
        (Vinardo, T::ND, T::OA, 3.3, vec![rep, hb(0.0)]),
        (Vina, T::IH, T::IH, 8.0, vec![B::Cutoff { r: 8.0 }]),
        (Vinardo, T::IH, T::IH, 8.0, vec![B::Cutoff { r: 8.0 }]),
        (Vina, T::IH, T::IH, 8.0 - 5e-7, vec![B::Cutoff { r: 8.0 }]),
    ];
    for (id, left, right, r, expected) in cases {
        for offset in [0.0, 4e-7, -4e-7] {
            if r < 8.0 && r > 7.9 && offset > 0.0 {
                continue;
            }
            let sites = [
                site(0, left, 0.0, 0.0, 0.0),
                site(1, right, r + offset, 0.0, 0.0),
            ];
            let report = verify_gradient_finite_difference(id, &sites, &[(0, 1)], 1e-6).unwrap();
            assert_eq!(report.checked_count(), 0, "{id:?} {r}");
            assert_eq!(report.max_abs_error(), None);
            assert_eq!(
                report.verdict(1.0),
                FiniteDifferenceVerdict::Incomplete { skipped: 6 }
            );
            for component in &report.components {
                let FiniteDifferenceOutcome::Skipped { hits } = &component.outcome else {
                    panic!("expected skip");
                };
                let found: Vec<B> = hits.iter().map(|hit| hit.boundary).collect();
                assert_eq!(found, expected, "{id:?} {r}");
                assert!(hits.iter().all(|hit| hit.pair == (0, 1)));
            }
        }
    }
    // Inactive ramps impose no boundary; far beyond the cutoff neither does d.
    for (id, r) in [(Vina, 4.3), (Vinardo, 6.5), (Vina, 9.0)] {
        let sites = [site(0, T::CP, 0.0, 0.0, 0.0), site(1, T::CP, r, 0.0, 0.0)];
        let report = verify_gradient_finite_difference(id, &sites, &[(0, 1)], 1e-6).unwrap();
        assert_eq!(report.verdict(1e-8), FiniteDifferenceVerdict::Passed);
    }
    let close_pair = [
        site(0, T::CP, 0.0, 0.0, 0.0),
        site(1, T::CP, 1e-7, 0.0, 0.0),
    ];
    let report = verify_gradient_finite_difference(Vina, &close_pair, &[(0, 1)], 1e-6).unwrap();
    assert_eq!(report.checked_count(), 0);
    for step in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
        assert!(verify_gradient_finite_difference(Vina, &close_pair, &[(0, 1)], step).is_err());
    }
}

fn system() -> (Vec<TypedSite>, Vec<(usize, usize)>) {
    let sites = vec![
        site(20, T::CH, 0.0, 0.0, 0.0),
        site(5, T::ND, 4.1, 0.3, -0.2),
        site(11, T::OA, 4.4, 3.2, 0.9),
        site(2, T::ClH, -0.7, 4.3, 1.8),
        site(9, T::CP, 30.0, 0.0, 0.0),
        site(1, T::MetD, 2.0, 2.0, 2.0), // unpaired
    ];
    let pairs = vec![(20, 5), (11, 5), (20, 2), (2, 11), (20, 9)];
    (sites, pairs)
}

#[test]
fn system_sums_gradients_and_identity() {
    let (sites, pairs) = system();
    let value = DifferentialOracle
        .compare_system_profiles(&sites, &pairs)
        .unwrap();
    assert_eq!(value.pairs.len(), pairs.len());
    for (comparison, &(a, b)) in value.pairs.iter().zip(&pairs) {
        assert_eq!(
            (comparison.left_atom_index, comparison.right_atom_index),
            (a, b)
        );
    }
    assert!(!value.pairs[4].vina.within_cutoff);
    for (id, sum) in [(Vina, &value.vina), (Vinardo, &value.vinardo)] {
        assert_eq!(sum.profile_tag, profile_for(id).tag());
        let expected: f64 = pairs
            .iter()
            .map(|&(a, b)| {
                let find = |index| sites.iter().find(|s| s.atom_index == index).unwrap();
                profile_for(id)
                    .evaluate_pair(find(a), find(b))
                    .unwrap()
                    .energy
            })
            .sum();
        close(sum.pair_sum_energy, expected, "sum");
        close(
            terms_array(sum.weighted_terms).iter().sum(),
            expected,
            "term sum",
        );
        let w = profile_for(id).weights();
        close(
            sum.terms.gauss1 * w.gauss1,
            sum.weighted_terms.gauss1,
            "raw",
        );
        // Independent finite difference of the whole system energy.
        for (slot, entry) in sum.gradients.iter().enumerate() {
            assert_eq!(entry.atom_index, sites[slot].atom_index);
            for (axis, analytic) in [entry.gradient.x, entry.gradient.y, entry.gradient.z]
                .into_iter()
                .enumerate()
            {
                let energy = |shift: f64| {
                    let mut moved = sites.clone();
                    let p = &mut moved[slot].position;
                    match axis {
                        0 => p.x += shift,
                        1 => p.y += shift,
                        _ => p.z += shift,
                    }
                    let result = DifferentialOracle
                        .compare_system_profiles(&moved, &pairs)
                        .unwrap();
                    match id {
                        Vina => result.vina.pair_sum_energy,
                        Vinardo => result.vinardo.pair_sum_energy,
                    }
                };
                let numerical = (energy(1e-6) - energy(-1e-6)) / 2e-6;
                assert!((numerical - analytic).abs() < 1e-8, "{id:?} {slot} {axis}");
            }
        }
        assert_eq!(sum.gradients[5].gradient, Vec3::ZERO);
        let report = verify_gradient_finite_difference(id, &sites, &pairs, 1e-6).unwrap();
        // Five paired atoms; the unpaired atom is not counted.
        assert_eq!(report.components.len(), 15);
        assert_eq!(report.verdict(1e-8), FiniteDifferenceVerdict::Passed);
    }
    close(
        value.difference.pair_sum_energy,
        value.vinardo.pair_sum_energy - value.vina.pair_sum_energy,
        "difference",
    );
    for i in 0..sites.len() {
        assert_eq!(
            value.difference.gradients[i].gradient,
            value.vinardo.gradients[i].gradient - value.vina.gradients[i].gradient
        );
    }
}

#[test]
fn partial_finite_difference_skip_is_incomplete() {
    let sites = [
        site(0, T::CP, 0.0, 0.0, 0.0),
        site(1, T::CP, 8.0, 0.0, 0.0),
        site(2, T::CP, 0.0, 4.3, 0.0),
        site(3, T::CP, 0.0, 8.6, 0.3),
    ];
    let report = verify_gradient_finite_difference(Vina, &sites, &[(0, 1), (2, 3)], 1e-6).unwrap();
    assert_eq!((report.checked_count(), report.skipped_count()), (6, 6));
    assert_eq!(
        report.verdict(1e-8),
        FiniteDifferenceVerdict::Incomplete { skipped: 6 }
    );
    let mut wrong = report.clone();
    wrong.components[6].outcome = FiniteDifferenceOutcome::Checked {
        analytic: 1.0,
        numerical: 0.0,
    };
    assert_eq!(wrong.verdict(1e-8), FiniteDifferenceVerdict::Failed);
}

#[test]
fn swapping_atoms_exchanges_antisymmetric_gradients() {
    for left in T::ALL {
        for right in T::ALL {
            let a = site(0, left, 0.1, 0.2, 0.3);
            let b = site(1, right, 2.0, 2.5, 2.1);
            let forward = DifferentialOracle.compare_pair_profiles(&a, &b).unwrap();
            let backward = DifferentialOracle.compare_pair_profiles(&b, &a).unwrap();
            for (f, s) in [
                (forward.vina, backward.vina),
                (forward.vinardo, backward.vinardo),
            ] {
                // Within one evaluation antisymmetry is exact. Across a swap
                // the radii are subtracted in the other order, so values agree
                // only to rounding.
                assert_eq!(f.gradient_left, -f.gradient_right);
                close(f.energy, s.energy, "swapped energy");
                for (x, y) in terms_array(f.terms).into_iter().zip(terms_array(s.terms)) {
                    close(x, y, "swapped term");
                }
                assert!((f.gradient_left - s.gradient_right).norm() < 1e-13);
                assert!((f.gradient_right - s.gradient_left).norm() < 1e-13);
            }
        }
    }
}

#[test]
fn invalid_inputs_fail_the_whole_call() {
    let (sites, pairs) = system();
    let fails = |sites: &[TypedSite], pairs: &[(usize, usize)]| {
        let compared = DifferentialOracle.compare_system_profiles(sites, pairs);
        let verified = verify_gradient_finite_difference(Vina, sites, pairs, 1e-6);
        assert_eq!(compared.as_ref().err(), verified.as_ref().err());
        compared.unwrap_err()
    };
    for bad in [
        vec![],
        vec![(20, 20)],
        vec![(20, 5), (20, 5)],
        vec![(20, 5), (5, 20)],
        vec![(20, 99)],
        vec![(0, 1)], // slice positions are not atom indices
    ] {
        assert!(matches!(fails(&sites, &bad), EvalError::InvalidInput(_)));
    }
    let mut bad = sites.clone();
    bad[1].atom_index = 20;
    assert!(matches!(fails(&bad, &pairs), EvalError::InvalidInput(_)));
    // Non-finite coordinates fail even on an unpaired site.
    for value in [f64::NAN, f64::INFINITY] {
        let mut bad = sites.clone();
        bad[5].position.y = value;
        assert!(matches!(fails(&bad, &pairs), EvalError::NonFinite(_)));
    }
    let mut bad = sites.clone();
    bad[1].position = bad[0].position;
    assert!(matches!(
        fails(&bad, &pairs),
        EvalError::SingularGeometry(_)
    ));
    let mut bad = sites.clone();
    bad[0].position.x = f64::MAX;
    bad[1].position.x = -f64::MAX;
    assert!(matches!(fails(&bad, &pairs), EvalError::NonFinite(_)));

    let a = sites[0];
    let mut b = sites[1];
    b.atom_index = a.atom_index;
    assert!(DifferentialOracle.compare_pair_profiles(&a, &b).is_err());
    b.atom_index = 100;
    b.position = a.position;
    assert!(matches!(
        DifferentialOracle.compare_pair_profiles(&a, &b),
        Err(EvalError::SingularGeometry(_))
    ));
    b.position.z = f64::NAN;
    assert!(matches!(
        DifferentialOracle.compare_pair_profiles(&a, &b),
        Err(EvalError::NonFinite(_))
    ));
}

#[test]
fn individual_templates_match_the_full_probe_table_for_every_byte() {
    use fd_scoring::{probe_parameters_for_profile, ScoringProfileId, XsSiteTemplate};
    for id in [ScoringProfileId::Vina, ScoringProfileId::Vinardo] {
        let table = probe_parameters_for_profile(id);
        for code in 0..=u8::MAX {
            let actual = XsSiteTemplate::from_type_id_with_profile(917, code, id);
            if let Some(&(radius, hydrophobic, donor, acceptor)) = table.get(usize::from(code)) {
                let site = actual.unwrap();
                assert_eq!((site.atom_index, site.xs_type_id), (917, code));
                assert_eq!(site.radius_angstrom.to_bits(), radius.to_bits());
                assert_eq!(
                    (site.hydrophobic, site.donor, site.acceptor),
                    (hydrophobic, donor, acceptor)
                );
            } else {
                assert_eq!(
                    actual,
                    Err(fd_core::EvalError::InvalidInput("unknown XS type ID"))
                );
            }
        }
    }
}

#[test]
fn vinardo_profile_equals_profile_routed_scorer_for_all_type_pairs() {
    use fd_scoring::{probe_parameters_for_profile, ScoringProfileId};
    let id = ScoringProfileId::Vinardo;
    let scorer = VinaPairScorer::for_profile(id);
    let profile = profile_for(id);
    let table = probe_parameters_for_profile(id);
    let mut distances: Vec<f64> = (1..=900).step_by(11).map(|i| f64::from(i) * 0.01).collect();
    distances.extend([2.7, 3.3, 4.9, 6.9, 7.999, 8.0, 8.001]);
    for (i, left) in T::ALL.into_iter().enumerate() {
        for (j, right) in T::ALL.into_iter().enumerate() {
            let reference = |index: usize, position| {
                let (radius_angstrom, hydrophobic, donor, acceptor) = table[index];
                AtomSite {
                    position,
                    radius_angstrom,
                    hydrophobic,
                    donor,
                    acceptor,
                }
            };
            for &r in &distances {
                let a = site(0, left, 0.3, -0.2, 0.1);
                let b = site(1, right, 0.3 + 0.48 * r, -0.2 + 0.6 * r, 0.1 + 0.64 * r);
                let new = profile.evaluate_pair(&a, &b).unwrap();
                let routed = scorer
                    .evaluate_profile_pair(id, &reference(i, a.position), &reference(j, b.position))
                    .unwrap();
                assert_eq!(new.terms, routed.terms);
                assert_eq!(new.energy, routed.energy);
                assert_eq!(new.gradient_left, routed.gradient_left);
                assert_eq!(new.gradient_right, routed.gradient_right);
            }
        }
    }
}

#[test]
fn finite_difference_skips_a_knot_within_rounding_of_the_step() {
    // I_H/I_H radii sum to 4.4 under Vinardo, so the hydrophobic knot d = 2.5
    // sits at r = 6.9. The stencil misses it by a few ulp, which rounding of
    // `d` cannot resolve; it must be skipped rather than checked.
    let step = 1e-6;
    let sites = [
        site(0, T::IH, 0.0, 0.0, 0.0),
        site(1, T::IH, 6.9 + step + 3e-15, 0.0, 0.0),
    ];
    let report = verify_gradient_finite_difference(Vinardo, &sites, &[(0, 1)], step).unwrap();
    assert_eq!(report.checked_count(), 0);
}
