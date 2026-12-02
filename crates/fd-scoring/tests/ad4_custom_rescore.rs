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

mod rescoring {
    use super::Vec3;
    use fd_scoring::rescore::{RescoreError, RescorePose, RescoreRequest, SCHEMA_VERSION};

    fn request() -> RescoreRequest {
        RescoreRequest::new(
            "model\"\\\n🧪",
            "target\u{1}",
            vec![
                RescorePose {
                    pose_id: "p\"-🧪".into(),
                    atom_ids: vec![u64::MAX, 7],
                    coords: vec![Vec3::new(1.25, -2.0, 0.0), Vec3::new(0.0, 2.0, -3.0)],
                    element_labels: Some(vec!["C".into(), "O".into()]),
                    xs_labels: Some(vec!["C_H".into(), "O_A".into()]),
                    ad4_labels: Some(vec!["C".into(), "OA".into()]),
                    empirical_reported_score: -17.5,
                },
                RescorePose {
                    pose_id: "p2".into(),
                    atom_ids: vec![5],
                    coords: vec![Vec3::new(2.0, 4.0, 8.0)],
                    element_labels: None,
                    xs_labels: None,
                    ad4_labels: None,
                    empirical_reported_score: 24.0,
                },
            ],
        )
    }

    #[test]
    fn request_rejects_invalid_identity_shape_or_numerics() {
        let good = request();
        assert_eq!(good.schema_version, SCHEMA_VERSION);
        let mut invalid = good.clone();
        invalid.poses.push(invalid.poses[0].clone());
        assert!(matches!(
            invalid.to_json(),
            Err(RescoreError::InvalidRequest(_))
        ));
        for pose in [
            RescorePose {
                atom_ids: vec![7, 7],
                ..good.poses[0].clone()
            },
            RescorePose {
                atom_ids: vec![7],
                ..good.poses[0].clone()
            },
            RescorePose {
                xs_labels: Some(vec!["C_H".into()]),
                ..good.poses[0].clone()
            },
            RescorePose {
                coords: vec![Vec3::new(f64::NAN, 0.0, 0.0)],
                ..good.poses[1].clone()
            },
            RescorePose {
                empirical_reported_score: f64::INFINITY,
                ..good.poses[0].clone()
            },
        ] {
            let invalid = RescoreRequest::new("model", "target", vec![pose]);
            assert!(matches!(
                invalid.to_json(),
                Err(RescoreError::InvalidRequest(_))
            ));
        }
        let invalid = RescoreRequest {
            schema_version: "fd-rescore-batch-v2".into(),
            ..good
        };
        assert!(matches!(
            invalid.to_json(),
            Err(RescoreError::InvalidRequest(_))
        ));
    }

    #[cfg(unix)]
    mod subprocess {
        use super::*;
        use fd_scoring::rescore::{ExternalRescorer, RescoredBatch, ScoreDirection};
        use std::fs;
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};

        const EXPECTED_REQUEST: &str = concat!(
            r#"{"schema_version":"fd-rescore-batch-v1","model_name":"model\"\\\n🧪","target_id":"target\u0001","poses":["#,
            r#"{"pose_id":"p\"-🧪","atom_ids":[18446744073709551615,7],"coords":[[1.25,-2,0],[0,2,-3]],"#,
            r#""element_labels":["C","O"],"xs_labels":["C_H","O_A"],"ad4_labels":["C","OA"],"empirical_reported_score":-17.5},"#,
            r#"{"pose_id":"p2","atom_ids":[5],"coords":[[2,4,8]],"empirical_reported_score":24}]}"#,
        );
        const FIRST: &str = r#"{"pose_id":"p\"-\uD83E\uDDEA","raw_score":2.5e+0,"confidence":0.7,"atom_ids":[18446744073709551615,7]}"#;
        const SECOND: &str = r#"{"pose_id":"p2","raw_score":-4,"confidence":null}"#;
        static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

        struct AdapterFixture {
            dir: PathBuf,
        }

        impl AdapterFixture {
            fn new() -> Self {
                let instant = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
                let dir = std::env::temp_dir().join(format!(
                    "fd-rescore-{}-{instant}-{sequence}",
                    std::process::id()
                ));
                fs::create_dir(&dir).unwrap();
                let fixture = Self { dir };
                fs::write(
                    fixture.dir.join("adapter.sh"),
                    concat!(
                        "request=$(cat)\n",
                        "if [ \"$request\" != \"$1\" ]; then\n",
                        "  printf '%s\\n' 'request mismatch' >&2\n",
                        "  exit 7\n",
                        "fi\n",
                        "printf '%s\\n' \"$2\"\n",
                    ),
                )
                .unwrap();
                fixture
            }

            fn adapter(&self) -> ExternalRescorer {
                ExternalRescorer::new("/bin/sh").with_args([self.dir.join("adapter.sh")])
            }

            fn run(&self, response: &str) -> Result<RescoredBatch, RescoreError> {
                self.adapter()
                    .with_args([EXPECTED_REQUEST, response])
                    .run(&request())
            }
        }

        impl Drop for AdapterFixture {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.dir);
            }
        }

        fn response(direction: &str, predictions: &[&str]) -> String {
            format!(
                r#"{{"schema_version":"{SCHEMA_VERSION}","score_direction":"{direction}","unit":"model-scale","predictions":[{}]}}"#,
                predictions.join(",")
            )
        }

        fn invalid_response(fixture: &AdapterFixture, text: &str, diagnostic: &str) {
            match fixture.run(text) {
                Err(RescoreError::InvalidResponse(message)) => {
                    assert!(
                        message.contains(diagnostic),
                        "{message:?} should contain {diagnostic:?}"
                    );
                }
                other => panic!("expected invalid response, got {other:?}"),
            }
        }

        #[test]
        fn subprocess_joins_shuffled_predictions_and_ranks_by_direction() {
            let fixture = AdapterFixture::new();
            for (direction, name, expected_keys) in [
                (ScoreDirection::LowerIsBetter, "LowerIsBetter", [2.5, -4.0]),
                (
                    ScoreDirection::HigherIsBetter,
                    "HigherIsBetter",
                    [-2.5, 4.0],
                ),
            ] {
                let batch = fixture.run(&response(name, &[SECOND, FIRST])).unwrap();
                assert_eq!(batch.score_direction, direction);
                assert_eq!(batch.unit, "model-scale");
                assert_eq!(batch.poses.len(), 2);
                for (index, pose) in batch.poses.iter().enumerate() {
                    assert_eq!(pose.pose_id, ["p\"-🧪", "p2"][index]);
                    assert_eq!(pose.empirical_score, [-17.5, 24.0][index]);
                    assert_eq!(pose.external_score, [2.5, -4.0][index]);
                    assert_eq!(pose.confidence, [Some(0.7), None][index]);
                    assert_eq!(pose.rank_key, expected_keys[index]);
                }
            }
        }

        #[test]
        fn subprocess_rejects_duplicate_missing_and_unexpected_pose_ids() {
            let fixture = AdapterFixture::new();
            for (predictions, reason) in [
                (&[FIRST, SECOND, SECOND][..], "duplicate pose_id"),
                (&[FIRST], "missing pose_id"),
                (
                    &[FIRST, SECOND, r#"{"pose_id":"extra","raw_score":0}"#],
                    "unexpected pose_id",
                ),
                (&[FIRST, r#"{"raw_score":-4}"#], "missing field \"pose_id\""),
            ] {
                invalid_response(&fixture, &response("LowerIsBetter", predictions), reason);
            }
        }

        #[test]
        fn subprocess_rejects_invalid_atom_echoes_and_schema() {
            let fixture = AdapterFixture::new();
            for echo in [
                "[7,18446744073709551615]",
                "[18446744073709551615]",
                "[18446744073709551614,7]",
                "[]",
            ] {
                let bad = FIRST.replace("[18446744073709551615,7]", echo);
                invalid_response(
                    &fixture,
                    &response("LowerIsBetter", &[&bad, SECOND]),
                    "atom_ids mismatch",
                );
            }
            let valid = response("LowerIsBetter", &[FIRST, SECOND]);
            invalid_response(
                &fixture,
                &valid.replace(SCHEMA_VERSION, "fd-rescore-batch-v2"),
                "unsupported schema_version",
            );
            invalid_response(
                &fixture,
                &valid.replace("LowerIsBetter", "lower"),
                "invalid score_direction",
            );
            invalid_response(
                &fixture,
                &valid.replace("model-scale", " "),
                "unit must be non-empty",
            );
        }

        #[test]
        fn subprocess_rejects_nonfinite_scores_and_malformed_json() {
            let fixture = AdapterFixture::new();
            for number in ["NaN", "Infinity", "-Infinity", r#""NaN""#] {
                let bad = SECOND.replace("-4", number);
                invalid_response(
                    &fixture,
                    &response("HigherIsBetter", &[FIRST, &bad]),
                    "JSON number",
                );
            }
            for number in ["1e999", "-1e999"] {
                let bad = SECOND.replace("-4", number);
                invalid_response(
                    &fixture,
                    &response("HigherIsBetter", &[FIRST, &bad]),
                    "non-finite",
                );
            }
            let bad_confidence = FIRST.replace("0.7", "1e999");
            invalid_response(
                &fixture,
                &response("HigherIsBetter", &[&bad_confidence, SECOND]),
                "non-finite",
            );
            let duplicate_field =
                SECOND.replace("\"raw_score\":-4", "\"raw_score\":-4,\"raw_score\":7");
            invalid_response(
                &fixture,
                &response("LowerIsBetter", &[FIRST, &duplicate_field]),
                "duplicate field \"raw_score\"",
            );
            let valid = response("LowerIsBetter", &[FIRST, SECOND]);
            invalid_response(
                &fixture,
                &format!("{valid}{{}}"),
                "unexpected content after response",
            );
        }

        #[test]
        fn subprocess_is_bounded_by_timeout_and_stdout_size() {
            use std::time::{Duration, Instant};
            let fixture = AdapterFixture::new();
            fs::write(fixture.dir.join("hang.sh"), "sleep 30\n").unwrap();
            let started = Instant::now();
            let result = ExternalRescorer::new("/bin/sh")
                .with_args([fixture.dir.join("hang.sh")])
                .with_timeout(Duration::from_millis(200))
                .run(&request());
            assert!(
                matches!(result, Err(RescoreError::Timeout { .. })),
                "{result:?}"
            );
            assert!(started.elapsed() < Duration::from_secs(10));

            fs::write(
                fixture.dir.join("flood.sh"),
                "yes | head -c 5000000\nsleep 30\n",
            )
            .unwrap();
            let started = Instant::now();
            let result = ExternalRescorer::new("/bin/sh")
                .with_args([fixture.dir.join("flood.sh")])
                .with_max_output_bytes(1024)
                .run(&request());
            match &result {
                Err(
                    err @ RescoreError::OutputTooLarge {
                        stream: "stdout",
                        limit: 1024,
                        killed: true,
                        ..
                    },
                ) => {
                    let text = err.to_string();
                    assert!(
                        text.contains("adapter killed: stdout exceeded 1024"),
                        "{text}"
                    );
                }
                other => panic!("{other:?}"),
            }
            assert!(started.elapsed() < Duration::from_secs(10));
        }

        #[test]
        fn output_too_large_display_covers_all_stream_kill_combinations() {
            for (stream, killed, expected) in [
                ("stdout", true, "adapter killed: stdout exceeded 7 bytes: x"),
                ("stderr", true, "adapter killed: stderr exceeded 7 bytes: x"),
                (
                    "stdout",
                    false,
                    "adapter output rejected: stdout exceeded 7 bytes: x",
                ),
                (
                    "stderr",
                    false,
                    "adapter output rejected: stderr exceeded 7 bytes: x",
                ),
            ] {
                let err = RescoreError::OutputTooLarge {
                    stream,
                    limit: 7,
                    killed,
                    stderr: "x".into(),
                };
                assert_eq!(err.to_string(), expected);
            }
        }

        #[test]
        fn stderr_flood_is_rejected_with_accurate_killed_flag() {
            let fixture = AdapterFixture::new();
            fs::write(
                fixture.dir.join("stderr_flood.sh"),
                "head -c 5000000 /dev/zero | tr '\\0' 'e' >&2\nexit 0\n",
            )
            .unwrap();
            let result = ExternalRescorer::new("/bin/sh")
                .with_args([fixture.dir.join("stderr_flood.sh")])
                .run(&request());
            match &result {
                Err(
                    err @ RescoreError::OutputTooLarge {
                        stream: "stderr",
                        limit: 4_194_304,
                        killed,
                        ..
                    },
                ) => {
                    let text = err.to_string();
                    let expected = if *killed {
                        "adapter killed: stderr exceeded 4194304"
                    } else {
                        "adapter output rejected: stderr exceeded 4194304"
                    };
                    assert!(text.contains(expected), "{text}");
                    assert!(!text.contains("stdout"), "{text}");
                }
                other => panic!("{other:?}"),
            }
        }

        #[test]
        fn both_streams_over_limit_report_stdout_deterministically() {
            let fixture = AdapterFixture::new();
            fs::write(
                fixture.dir.join("both_flood.sh"),
                "head -c 5000 /dev/zero | tr '\\0' 'o'\nhead -c 5000000 /dev/zero | tr '\\0' 'e' >&2\nexit 0\n",
            )
            .unwrap();
            let result = ExternalRescorer::new("/bin/sh")
                .with_args([fixture.dir.join("both_flood.sh")])
                .with_max_output_bytes(1024)
                .run(&request());
            assert!(
                matches!(
                    &result,
                    Err(RescoreError::OutputTooLarge {
                        stream: "stdout",
                        limit: 1024,
                        ..
                    })
                ),
                "{result:?}"
            );
        }

        #[test]
        fn stderr_flood_with_nonzero_exit_reports_output_too_large() {
            let fixture = AdapterFixture::new();
            fs::write(
                fixture.dir.join("stderr_flood_fail.sh"),
                "head -c 5000000 /dev/zero | tr '\\0' 'e' >&2\nexit 1\n",
            )
            .unwrap();
            let result = ExternalRescorer::new("/bin/sh")
                .with_args([fixture.dir.join("stderr_flood_fail.sh")])
                .run(&request());
            assert!(
                matches!(
                    &result,
                    Err(RescoreError::OutputTooLarge {
                        stream: "stderr",
                        limit: 4_194_304,
                        ..
                    })
                ),
                "{result:?}"
            );
        }

        #[test]
        fn background_grandchild_holding_stdio_cannot_stall_the_host() {
            use std::time::{Duration, Instant};
            let fixture = AdapterFixture::new();
            // The background `sleep` inherits stdout/stderr and outlives the adapter.
            fs::write(
                fixture.dir.join("grandchild.sh"),
                "sleep 8 &\necho nope >&2\nexit 5\n",
            )
            .unwrap();
            let started = Instant::now();
            let result = ExternalRescorer::new("/bin/sh")
                .with_args([fixture.dir.join("grandchild.sh")])
                .run(&request());
            assert!(
                matches!(&result, Err(RescoreError::AdapterFailed { stderr, .. })
                    if stderr.trim() == "nope"),
                "{result:?}"
            );
            assert!(started.elapsed() < Duration::from_secs(4));

            fs::write(
                fixture.dir.join("grandchild-hang.sh"),
                "sleep 8 &\nsleep 30\n",
            )
            .unwrap();
            let started = Instant::now();
            let result = ExternalRescorer::new("/bin/sh")
                .with_args([fixture.dir.join("grandchild-hang.sh")])
                .with_timeout(Duration::from_millis(300))
                .run(&request());
            assert!(
                matches!(result, Err(RescoreError::Timeout { .. })),
                "{result:?}"
            );
            assert!(started.elapsed() < Duration::from_secs(4));
        }

        #[test]
        fn adapter_that_never_reads_stdin_cannot_stall_the_host() {
            use std::time::{Duration, Instant};
            let fixture = AdapterFixture::new();
            fs::write(fixture.dir.join("ignore.sh"), "exit 0\n").unwrap();
            let started = Instant::now();
            let result = ExternalRescorer::new("/bin/sh")
                .with_args([fixture.dir.join("ignore.sh")])
                .run(&request());
            assert!(
                matches!(result, Err(RescoreError::InvalidResponse(_))),
                "{result:?}"
            );
            assert!(started.elapsed() < Duration::from_secs(5));
        }

        #[test]
        fn subprocess_surfaces_launch_and_exit_failures() {
            let fixture = AdapterFixture::new();
            let missing = fixture.dir.join("missing");
            assert!(matches!(
                ExternalRescorer::new(&missing).run(&request()),
                Err(RescoreError::MissingExecutable(path)) if path == missing
            ));
            let result = fixture
                .adapter()
                .with_args(["different request", ""])
                .run(&request());
            assert!(matches!(
                result,
                Err(RescoreError::AdapterFailed { status, stderr })
                    if status.code() == Some(7) && stderr.trim() == "request mismatch"
            ));
        }
    }
}
