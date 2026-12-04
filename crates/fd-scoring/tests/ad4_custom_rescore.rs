use fd_core::{EvalError, Vec3};
use fd_scoring::ad4::{Ad4AtomType, Ad4PairEvaluation, Ad4Profile, Ad4Site, Ad4Weights};
use fd_scoring::custom::{CustomProfile, CustomSite, CustomTerm};
use fd_scoring::profiles::ScorerSiteType;

const STEP: f64 = 1e-6;
const AXES: [Vec3; 3] = [
    Vec3::new(1.0, 0.0, 0.0),
    Vec3::new(0.0, 1.0, 0.0),
    Vec3::new(0.0, 0.0, 1.0),
];

fn close(actual: f64, expected: f64, tolerance: f64) {
    let scale = actual.abs().max(expected.abs()).max(1.0);
    assert!(
        (actual - expected).abs() <= tolerance * scale,
        "{actual} differs from {expected} (scaled tolerance {tolerance})"
    );
}

fn ad4_site(atom_type: Ad4AtomType, charge: f64, position: Vec3) -> Ad4Site {
    Ad4Site {
        atom_type,
        charge,
        position,
    }
}

fn ad4_pair(profile: &Ad4Profile, sites: &[Ad4Site; 2]) -> Ad4PairEvaluation {
    profile.evaluate(&sites[0], &sites[1]).unwrap()
}

#[test]
fn ad4_parameters_radial_wells_and_torsional_reporting() {
    use Ad4AtomType::{Cl, C, F, H, HD, NA, OA, SA};

    let profile = Ad4Profile::default();
    let weights = profile.weights();
    assert_eq!(
        [
            weights.vdw,
            weights.hbond,
            weights.elec,
            weights.desolv,
            weights.tors
        ],
        [0.1662, 0.1209, 0.1406, 0.1322, 0.2983]
    );
    assert_eq!("CL".parse::<Ad4AtomType>().unwrap(), Cl);
    assert!("C_H".parse::<Ad4AtomType>().is_err());
    assert!("G".parse::<Ad4AtomType>().is_err());

    // C/F at the arithmetic-mean well from the 4.2.6 parameter table.
    let pair = ad4_pair(
        &profile,
        &[
            ad4_site(C, 0.4, Vec3::ZERO),
            ad4_site(F, -0.3, Vec3::new(3.545, 0.0, 0.0)),
        ],
    );
    close(pair.terms.vdw, -0.109_544_511_501_033_23, 1e-13);
    assert_eq!(pair.terms.hbond, 0.0);
    close(pair.terms.elec, -0.703_535_728_965_470_8, 1e-13);
    close(pair.terms.desolv, 0.071_318_811_035_687_26, 1e-13);
    close(pair.term_gradients[0].vdw.norm(), 0.0, 1e-13);
    close(
        pair.energy,
        0.1662 * pair.terms.vdw + 0.1406 * pair.terms.elec + 0.1322 * pair.terms.desolv,
        1e-13,
    );
    for (acceptor, minimum, depth) in [(NA, 1.9, 5.0), (OA, 1.9, 5.0), (SA, 2.5, 1.0)] {
        let hydrogen = ad4_site(HD, 0.0, Vec3::ZERO);
        let acceptor = ad4_site(acceptor, 0.0, Vec3::new(minimum, 0.0, 0.0));
        let compatible = ad4_pair(&profile, &[hydrogen, acceptor]);
        assert_eq!(compatible.terms.vdw, 0.0);
        close(compatible.terms.hbond, -depth, 1e-13);
        assert_eq!(compatible.term_gradients[0].hbond, Vec3::ZERO);
        assert_eq!(
            ad4_pair(&profile, &[acceptor, hydrogen]).terms,
            compatible.terms
        );
        let non_donor = Ad4Site {
            atom_type: H,
            ..hydrogen
        };
        assert_eq!(ad4_pair(&profile, &[non_donor, acceptor]).terms.hbond, 0.0);
    }

    let report = profile.report_score(pair.energy, 3).unwrap();
    assert_eq!(report.pair_energy, pair.energy);
    assert_eq!(report.n_torsions, 3);
    close(report.torsional_penalty, 0.8949, 1e-13);
    close(report.reported_score, pair.energy + 0.8949, 1e-13);
    let tors_only = Ad4Weights {
        tors: 1.5,
        ..weights
    };
    assert_eq!(
        Ad4Profile::new(tors_only, 7.0)
            .unwrap()
            .report_score(-5.0, 2)
            .unwrap()
            .reported_score,
        -2.0
    );
}

#[test]
fn ad4_cartesian_finite_differences_for_total_and_each_term() {
    use Ad4AtomType::{Br, Zn, A, C, HD, OA, SA};

    let profile = Ad4Profile::default();
    let origin = Vec3::new(0.2, -0.4, 1.7);
    let direction = Vec3::new(2.0 / 7.0, -3.0 / 7.0, 6.0 / 7.0);
    let cases = [
        (C, A, 0.32, -0.6),
        (Zn, Br, 1.0, 0.47),
        (HD, OA, 0.33, -0.51),
        (SA, HD, -0.4, 0.0),
    ];
    for (left, right, q_left, q_right) in cases {
        for distance in [1.65, 1.92, 2.45, 3.15, 4.21, 6.02, 7.9] {
            let sites = [
                ad4_site(left, q_left, origin),
                ad4_site(right, q_right, origin + direction * distance),
            ];
            let analytic = ad4_pair(&profile, &sites);
            assert_eq!(analytic.gradient_left, -analytic.gradient_right);
            assert_eq!(
                ad4_pair(&profile, &[sites[1], sites[0]]).terms,
                analytic.terms
            );
            for atom in 0..sites.len() {
                let total = [analytic.gradient_left, analytic.gradient_right][atom];
                let terms = analytic.term_gradients[atom];
                for axis in AXES {
                    let mut plus = sites;
                    let mut minus = sites;
                    plus[atom].position = plus[atom].position + axis * STEP;
                    minus[atom].position = minus[atom].position - axis * STEP;
                    let pos = ad4_pair(&profile, &plus);
                    let neg = ad4_pair(&profile, &minus);
                    for (derivative, above, below) in [
                        (total, pos.energy, neg.energy),
                        (terms.vdw, pos.terms.vdw, neg.terms.vdw),
                        (terms.hbond, pos.terms.hbond, neg.terms.hbond),
                        (terms.elec, pos.terms.elec, neg.terms.elec),
                        (terms.desolv, pos.terms.desolv, neg.terms.desolv),
                    ] {
                        close(derivative.dot(axis), (above - below) / (2.0 * STEP), 3e-7);
                    }
                }
            }
        }
    }
}

#[test]
fn ad4_cutoff_and_invalid_numeric_inputs() {
    let weights = Ad4Weights::default();
    for cutoff in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(Ad4Profile::new(weights, cutoff).is_err());
    }
    assert!(Ad4Profile::new(
        Ad4Weights {
            elec: f64::NAN,
            ..weights
        },
        8.0
    )
    .is_err());
    assert!(Ad4Profile::new(
        Ad4Weights {
            tors: -1.0,
            ..weights
        },
        8.0
    )
    .is_err());
    let profile = Ad4Profile::new(weights, 3.0).unwrap();
    let origin = ad4_site(Ad4AtomType::C, 0.3, Vec3::ZERO);
    assert!(matches!(
        profile.evaluate(&origin, &origin),
        Err(EvalError::SingularGeometry(_))
    ));
    for distance in [3.0, 4.0] {
        let far = Ad4Site {
            position: Vec3::new(distance, 0.0, 0.0),
            ..origin
        };
        assert_eq!(
            profile.evaluate(&origin, &far).unwrap(),
            Ad4PairEvaluation::default()
        );
        let bad_charge = Ad4Site {
            charge: f64::INFINITY,
            ..far
        };
        assert!(matches!(
            profile.evaluate(&origin, &bad_charge),
            Err(EvalError::NonFinite(_))
        ));
    }
    let bad_coord = Ad4Site {
        position: Vec3::new(f64::NAN, 0.0, 0.0),
        ..origin
    };
    assert!(matches!(
        profile.evaluate(&origin, &bad_coord),
        Err(EvalError::NonFinite(_))
    ));
    let tiny = Ad4Site {
        position: Vec3::new(1e-100, 0.0, 0.0),
        ..origin
    };
    assert!(matches!(
        profile.evaluate(&origin, &tiny),
        Err(EvalError::NonFinite(_))
    ));
    assert!(profile.report_score(f64::NEG_INFINITY, 1).is_err());
}

fn custom_site(
    position: Vec3,
    xs_type: ScorerSiteType,
    ad4_type: Ad4AtomType,
    charge: f64,
) -> CustomSite {
    CustomSite {
        position,
        xs_type: Some(xs_type),
        ad4_type: Some(ad4_type),
        charge: Some(charge),
    }
}

#[test]
fn custom_surface_terms_match_hand_values_and_type_gates() {
    use CustomTerm::{Gauss, HBond, Hydrophobic, Repulsion};
    use ScorerSiteType::{CH, CP, ND, OA};

    let gaussian = (-1.0_f64).exp();
    let hydrophobic = Hydrophobic {
        full: 0.0,
        zero: 1.0,
    };
    let hbond = HBond {
        full: -0.7,
        zero: 0.0,
    };
    let cases = [
        (
            Gauss {
                offset: 0.0,
                width: 0.5,
            },
            CH,
            CH,
            3.3,
            gaussian,
            -4.0 * gaussian,
        ),
        (Repulsion { offset: 0.0 }, CH, CH, 3.3, 0.25, 1.0),
        (hydrophobic, CH, CH, 4.3, 0.5, 1.0),
        (hydrophobic, CH, CH, 3.8, 1.0, 0.0),
        (hydrophobic, CH, CH, 4.8, 0.0, 0.0),
        (hydrophobic, CH, CP, 4.3, 0.0, 0.0),
        (hbond, ND, OA, 3.15, 0.5, 1.0 / 0.7),
        (hbond, ND, ND, 3.15, 0.0, 0.0),
    ];
    for (term, left, right, distance, energy, gradient_x) in cases {
        let atoms = [
            CustomSite {
                position: Vec3::ZERO,
                xs_type: Some(left),
                ad4_type: None,
                charge: None,
            },
            CustomSite {
                position: AXES[0] * distance,
                xs_type: Some(right),
                ad4_type: None,
                charge: None,
            },
        ];
        let result = CustomProfile::new(vec![(term, 1.0)], 8.0)
            .unwrap()
            .evaluate(&atoms, &[(0, 1)])
            .unwrap();
        close(result.energy, energy, 1e-13);
        close(result.gradients[0].x, gradient_x, 1e-13);
        assert_eq!(result.gradients[0], -result.gradients[1]);
    }
}

#[test]
fn custom_composition_matches_weighted_terms_and_cartesian_finite_differences() {
    use CustomTerm::*;
    let terms = vec![
        (
            Gauss {
                offset: 0.12,
                width: 0.6,
            },
            -0.15,
        ),
        (
            Gauss {
                offset: 1.4,
                width: 1.8,
            },
            0.24,
        ),
        (Repulsion { offset: 0.25 }, 0.9),
        (
            Hydrophobic {
                full: 0.5,
                zero: 1.5,
            },
            -0.18,
        ),
        (
            HBond {
                full: -0.7,
                zero: 0.0,
            },
            -0.7,
        ),
        (Lj12_6, 0.17),
        (Electrostatic, -0.13),
        (Desolvation, 0.17),
    ];
    let atoms = [
        custom_site(Vec3::ZERO, ScorerSiteType::CH, Ad4AtomType::C, 0.1),
        custom_site(
            Vec3::new(4.6, 0.5, -0.3),
            ScorerSiteType::CH,
            Ad4AtomType::A,
            -0.4,
        ),
        custom_site(
            Vec3::new(1.0, 4.0, 1.1),
            ScorerSiteType::ND,
            Ad4AtomType::HD,
            0.3,
        ),
        custom_site(
            Vec3::new(-0.65, 6.45, 0.4),
            ScorerSiteType::OA,
            Ad4AtomType::OA,
            -0.6,
        ),
        custom_site(
            Vec3::new(0.3, 0.3, -0.3),
            ScorerSiteType::OP,
            Ad4AtomType::OS,
            0.0,
        ),
    ];
    let pairs = [(0, 1), (2, 3), (0, 2), (1, 3)];
    let profile = CustomProfile::new(terms.clone(), 8.0).unwrap();
    let analytic = profile.evaluate(&atoms, &pairs).unwrap();
    let mut expected_energy = 0.0;
    let mut expected_gradients = [Vec3::ZERO; 5];
    for (term, weight) in terms {
        let contribution = CustomProfile::new(vec![(term, 1.0)], 8.0)
            .unwrap()
            .evaluate(&atoms, &pairs)
            .unwrap();
        assert_ne!(contribution.energy, 0.0, "{term:?} must be active");
        expected_energy += weight * contribution.energy;
        for (expected, gradient) in expected_gradients.iter_mut().zip(contribution.gradients) {
            *expected = *expected + gradient * weight;
        }
    }
    close(analytic.energy, expected_energy, 1e-13);
    assert_eq!(analytic.gradients[4], Vec3::ZERO);
    for (atom, expected) in expected_gradients.into_iter().enumerate() {
        for axis in AXES {
            let mut plus = atoms;
            let mut minus = atoms;
            plus[atom].position = plus[atom].position + axis * STEP;
            minus[atom].position = minus[atom].position - axis * STEP;
            let above = profile.evaluate(&plus, &pairs).unwrap().energy;
            let below = profile.evaluate(&minus, &pairs).unwrap().energy;
            let actual = analytic.gradients[atom].dot(axis);
            close(actual, expected.dot(axis), 1e-13);
            close(actual, (above - below) / (2.0 * STEP), 3e-7);
        }
    }
    let outside = [atoms[1], atoms[3]];
    let at_cutoff = (outside[0].position - outside[1].position).norm();
    let at_cutoff_profile = CustomProfile::new(vec![(Electrostatic, 1.0)], at_cutoff).unwrap();
    let result = at_cutoff_profile.evaluate(&outside, &[(0, 1)]).unwrap();
    assert_eq!(result.energy, 0.0);
    assert_eq!(result.gradients, [Vec3::ZERO; 2]);
}

#[test]
fn custom_validates_shapes_weights_pair_membership_and_required_data() {
    use CustomTerm::*;
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(CustomProfile::new(vec![(Electrostatic, invalid)], 8.0).is_err());
        assert!(CustomProfile::new(vec![], invalid).is_err());
    }
    for term in [
        Gauss {
            offset: 0.0,
            width: 0.0,
        },
        Gauss {
            offset: f64::NAN,
            width: 1.0,
        },
        Repulsion {
            offset: f64::INFINITY,
        },
        Hydrophobic {
            full: 1.0,
            zero: 0.0,
        },
        HBond {
            full: 0.0,
            zero: 0.0,
        },
    ] {
        assert!(CustomProfile::new(vec![(term, 1.0)], 8.0).is_err());
    }
    let profile = CustomProfile::new(vec![(Electrostatic, 1.0), (Lj12_6, 0.0)], 8.0).unwrap();
    let left = CustomSite {
        position: Vec3::ZERO,
        xs_type: None,
        ad4_type: None,
        charge: Some(0.2),
    };
    let right = CustomSite {
        position: Vec3::new(1.0, 2.0, 3.0),
        ..left
    };
    let atoms = [left, right];
    assert!(profile.evaluate(&atoms, &[(0, 1)]).is_ok());
    assert!(profile.evaluate(&atoms, &[(0, 2)]).is_err());
    assert!(profile.evaluate(&atoms, &[(0, 1), (1, 0)]).is_err());
    assert!(matches!(
        profile.evaluate(&atoms, &[(1, 1)]),
        Err(EvalError::SingularGeometry(_))
    ));
    for charge in [None, Some(f64::NAN)] {
        assert!(profile
            .evaluate(&[left, CustomSite { charge, ..right }], &[(0, 1)])
            .is_err());
    }
    assert!(profile
        .evaluate(
            &[CustomSite {
                position: Vec3::new(0.0, f64::INFINITY, 0.0),
                ..left
            }],
            &[]
        )
        .is_err());
    for term in [
        Gauss {
            offset: 0.0,
            width: 1.0,
        },
        Lj12_6,
        Desolvation,
    ] {
        assert!(CustomProfile::new(vec![(term, 1.0)], 8.0)
            .unwrap()
            .evaluate(&atoms, &[(0, 1)])
            .is_err());
    }

    let repulsion = CustomProfile::new(vec![(Repulsion { offset: 0.0 }, f64::MAX)], 8.0).unwrap();
    let a = custom_site(Vec3::ZERO, ScorerSiteType::CH, Ad4AtomType::C, 0.0);
    let b = CustomSite {
        position: AXES[0],
        ..a
    };
    assert!(matches!(
        repulsion.evaluate(&[a, b], &[(0, 1)]),
        Err(EvalError::NonFinite(_))
    ));
}
