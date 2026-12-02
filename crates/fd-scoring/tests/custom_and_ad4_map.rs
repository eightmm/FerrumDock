use fd_core::{EvalError, Vec3};
use fd_scoring::ad4::Ad4AtomType as T;
use fd_scoring::ad4_map::{Ad4GridMap, Ad4MapSet};
use fd_scoring::custom::{
    element_vdw_radius, ElementFeatureProfile, ElementFeatureSite, ElementFeatures,
    ElementRadialProfile, ElementSite, QuinticSwitch, ELEMENT_VDW_TABLE_VERSION,
};

fn close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs())),
        "{a} vs {b}"
    );
}

fn radial() -> ElementRadialProfile {
    ElementRadialProfile::new(2.0, 1.5, 0.4, 0.8, QuinticSwitch::new(5.0, 7.0).unwrap()).unwrap()
}

fn sites(r: f64) -> [ElementSite; 2] {
    [
        ElementSite {
            position: Vec3::new(0.1, -0.2, 0.3),
            atomic_number: 6,
        },
        ElementSite {
            position: Vec3::new(0.1 + 0.6 * r, -0.2 + 0.64 * r, 0.3 + 0.48 * r),
            atomic_number: 8,
        },
    ]
}

#[test]
fn radial_gradient_matches_finite_difference_in_all_regions() {
    let p = radial();
    // gap <0 (r<3.22), switch interior, outside r_off.
    for r in [2.5, 3.5, 4.9, 5.5, 6.3, 6.9, 7.5] {
        let s = sites(r);
        let e = p.evaluate(&s, &[(0, 1)]).unwrap();
        let h = 1e-6;
        for axis in 0..3 {
            let shift = |sign: f64| {
                let mut t = s;
                let v = &mut t[1].position;
                match axis {
                    0 => v.x += sign * h,
                    1 => v.y += sign * h,
                    _ => v.z += sign * h,
                }
                p.evaluate(&t, &[(0, 1)]).unwrap().energy
            };
            let fd = (shift(1.0) - shift(-1.0)) / (2.0 * h);
            let g = e.gradients[1];
            close([g.x, g.y, g.z][axis], fd, 1e-6);
        }
        assert_eq!(e.gradients[0], Vec3::ZERO - e.gradients[1]);
    }
    assert_eq!(p.evaluate(&sites(7.5), &[(0, 1)]).unwrap().energy, 0.0);
    assert!(element_vdw_radius(6).is_ok());
    assert!(!ELEMENT_VDW_TABLE_VERSION.is_empty());
}

#[test]
fn radial_rejections() {
    assert!(QuinticSwitch::new(3.0, 3.0).is_err());
    assert!(QuinticSwitch::new(-1.0, 3.0).is_err());
    let sw = QuinticSwitch::new(1.0, 2.0).unwrap();
    assert!(ElementRadialProfile::new(-1.0, 0.0, 0.0, 1.0, sw).is_err());
    assert!(ElementRadialProfile::new(1.0, 0.0, 0.0, 0.0, sw).is_err());
    let p = radial();
    let z = [
        ElementSite {
            position: Vec3::ZERO,
            atomic_number: 6,
        },
        ElementSite {
            position: Vec3::ZERO,
            atomic_number: 6,
        },
    ];
    assert!(matches!(
        p.evaluate(&z, &[(0, 1)]),
        Err(EvalError::SingularGeometry(_))
    ));
    let s = sites(3.0);
    assert!(p.evaluate(&s, &[(0, 1), (1, 0)]).is_err());
    assert!(p.evaluate(&s, &[(0, 2)]).is_err());
    let mut bad = s;
    bad[1].atomic_number = 92;
    assert!(matches!(
        p.evaluate(&bad, &[(0, 1)]),
        Err(EvalError::InvalidInput(_))
    ));
}

#[test]
fn feature_gradient_and_rejections() {
    let f0 = ElementRadialProfile::new(2.5, 0.8, 0.1, 0.6, QuinticSwitch::new(4.0, 6.0).unwrap())
        .unwrap();
    let p = ElementFeatureProfile::new(f0.clone(), (-1.0, 0.3, 0.9), (-2.0, 0.1, 0.5)).unwrap();
    let f = |h, d, a| {
        Some(ElementFeatures {
            hydrophobic: h,
            donor: d,
            acceptor: a,
        })
    };
    let mk = |r: f64, fa, fb| {
        [
            ElementFeatureSite {
                position: Vec3::new(0.0, 0.1, 0.2),
                atomic_number: 6,
                features: fa,
            },
            ElementFeatureSite {
                position: Vec3::new(0.6 * r, 0.1 + 0.8 * r, 0.2),
                atomic_number: 7,
                features: fb,
            },
        ]
    };
    for r in [2.0, 3.8, 4.5, 5.5, 6.5] {
        let s = mk(r, f(true, true, false), f(true, false, true));
        let e = p.evaluate(&s, &[(0, 1)]).unwrap();
        let h = 1e-6;
        let shift = |sign: f64| {
            let mut t = s;
            t[1].position.y += sign * h;
            p.evaluate(&t, &[(0, 1)]).unwrap().energy
        };
        close(
            e.gradients[1].y,
            (shift(1.0) - shift(-1.0)) / (2.0 * h),
            1e-6,
        );
        if r < 6.0 {
            assert!(e.energy != 0.0);
        } else {
            assert_eq!(e.energy, 0.0);
        }
    }
    // missing features rejected even outside r_off
    assert!(p
        .evaluate(&mk(50.0, None, f(true, false, false)), &[(0, 1)])
        .is_err());
    // no matching feature flags still includes F0 steric/radial contribution
    let unflagged = mk(2.4, f(false, false, false), f(true, false, false));
    let f0_sites = [
        ElementSite {
            position: unflagged[0].position,
            atomic_number: unflagged[0].atomic_number,
        },
        ElementSite {
            position: unflagged[1].position,
            atomic_number: unflagged[1].atomic_number,
        },
    ];
    let got_unflagged = p.evaluate(&unflagged, &[(0, 1)]).unwrap();
    let expected_f0 = f0.evaluate(&f0_sites, &[(0, 1)]).unwrap();
    close(got_unflagged.energy, expected_f0.energy, 1e-12);
    close(
        got_unflagged.gradients[1].y,
        expected_f0.gradients[1].y,
        1e-12,
    );
    assert!(got_unflagged.energy > 0.0);
    let mut bad = mk(3.0, f(true, false, false), f(true, false, false));
    bad[0].atomic_number = 200;
    assert!(p.evaluate(&bad, &[(0, 1)]).is_err());
}

fn map_text(offset: f64, mac: &str, f: impl Fn(usize, usize, usize) -> f64) -> String {
    let mut s = format!(
        "GRID_PARAMETER_FILE a.gpf\nGRID_DATA_FILE a.maps.fld\nMACROMOLECULE {mac}\nSPACING 0.5\nNELEMENTS 2 4 2\nCENTER {offset} 0 0\n"
    );
    for k in 0..3 {
        for j in 0..5 {
            for i in 0..3 {
                s += &format!("{}\n", f(i, j, k));
            }
        }
    }
    s
}

fn poly(i: usize, j: usize, k: usize) -> f64 {
    (i as f64 * 1.3)
        + (j as f64 * -0.7)
        + (k as f64 * 0.9)
        + (i * j) as f64 * 0.2
        + (j * k) as f64 * 0.1
        + (i * j * k) as f64 * 0.05
}

#[test]
fn map_parse_sample_and_gradient() {
    let text = map_text(0.0, "rec.pdbqt", poly);
    let m = Ad4GridMap::parse_ascii(&text).unwrap();
    assert_eq!(m.min_corner(), Vec3::new(-0.5, -1.0, -0.5));
    assert_eq!(m.max_corner(), Vec3::new(0.5, 1.0, 0.5));
    assert_eq!(m.digest(), Ad4GridMap::parse_ascii(&text).unwrap().digest());
    let node = m.sample(Vec3::new(0.0, -0.5, 0.5)).unwrap();
    close(node.energy, poly(1, 1, 2), 1e-12);
    let p = Vec3::new(-0.13, 0.31, -0.22);
    let e = m.sample(p).unwrap();
    let h = 1e-6;
    let fd = |d: Vec3| {
        (m.sample(p + d * h).unwrap().energy - m.sample(p - d * h).unwrap().energy) / (2.0 * h)
    };
    close(e.gradient.x, fd(Vec3::new(1.0, 0.0, 0.0)), 1e-6);
    close(e.gradient.y, fd(Vec3::new(0.0, 1.0, 0.0)), 1e-6);
    close(e.gradient.z, fd(Vec3::new(0.0, 0.0, 1.0)), 1e-6);
    assert!(matches!(
        m.sample(Vec3::new(0.51, 0.0, 0.0)),
        Err(EvalError::OutOfDomain(_))
    ));
    assert!(m.sample(Vec3::new(0.5, 1.0, 0.5)).is_ok());

    // Exact closed-box max_corner must succeed even when (max - min) / spacing rounds slightly > n.
    let mut non_exact = String::from(
        "GRID_PARAMETER_FILE a.gpf\nGRID_DATA_FILE a.maps.fld\nMACROMOLECULE rec.pdbqt\nSPACING 0.375\nNELEMENTS 2 2 2\nCENTER 0.628 0.628 0.628\n",
    );
    for idx in 0..27 {
        non_exact += &format!("{}\n", idx as f64);
    }
    let mr = Ad4GridMap::parse_ascii(&non_exact).unwrap();
    let max_c = mr.max_corner();
    let mr_max = mr.sample(max_c).unwrap();
    close(mr_max.energy, 26.0, 1e-12);

    // Interior cell face uses upper cell (matching ad4_grid), returning right-hand derivative +1.0.
    let mut v_face = String::from(
        "GRID_PARAMETER_FILE a.gpf\nGRID_DATA_FILE a.maps.fld\nMACROMOLECULE rec.pdbqt\nSPACING 1.0\nNELEMENTS 2 2 2\nCENTER 0 0 0\n",
    );
    for _k in 0..3 {
        for _j in 0..3 {
            v_face += "1.0\n0.0\n1.0\n";
        }
    }
    let mf = Ad4GridMap::parse_ascii(&v_face).unwrap();
    let face_eval = mf.sample(Vec3::ZERO).unwrap();
    close(face_eval.energy, 0.0, 1e-12);
    close(face_eval.gradient.x, 1.0, 1e-12);

    // Decimal spacing/center where `(center - min) / spacing` rounds slightly below 1.0.
    let mut dec_face = String::from(
        "GRID_PARAMETER_FILE a.gpf\nGRID_DATA_FILE a.maps.fld\nMACROMOLECULE rec.pdbqt\nSPACING 0.1\nNELEMENTS 2 2 2\nCENTER 0.628 0.628 0.628\n",
    );
    for _k in 0..3 {
        for _j in 0..3 {
            dec_face += "1.0\n0.0\n1.0\n";
        }
    }
    let m_dec = Ad4GridMap::parse_ascii(&dec_face).unwrap();
    let dec_eval = m_dec.sample(Vec3::new(0.628, 0.628, 0.628)).unwrap();
    close(dec_eval.energy, 0.0, 1e-12);
    close(dec_eval.gradient.x, 10.0, 1e-12);

    // Off-center decimal interior face (`NELEMENTS 4`, `k=1` at `0.628 - 0.05 = 0.578`) uses upper cell.
    let mut off_center = String::from(
        "GRID_PARAMETER_FILE a.gpf\nGRID_DATA_FILE a.maps.fld\nMACROMOLECULE rec.pdbqt\nSPACING 0.05\nNELEMENTS 4 4 4\nCENTER 0.628 0.628 0.628\n",
    );
    for _k in 0..5 {
        for _j in 0..5 {
            off_center += "1.0\n0.0\n1.0\n2.0\n3.0\n";
        }
    }
    let m_off = Ad4GridMap::parse_ascii(&off_center).unwrap();
    let off_eval = m_off.sample(Vec3::new(0.578, 0.628, 0.628)).unwrap();
    close(off_eval.energy, 0.0, 1e-12);
    close(off_eval.gradient.x, 20.0, 1e-12);
}

#[test]
fn map_rejections() {
    let good = map_text(0.0, "r", poly);
    assert!(Ad4GridMap::parse_ascii(&good.replace("NELEMENTS 2 4 2", "NELEMENTS 2 3 2")).is_err());
    assert!(Ad4GridMap::parse_ascii(&good.replace("NELEMENTS 2 4 2", "NELEMENTS 0 4 2")).is_err());
    assert!(Ad4GridMap::parse_ascii(&good.replace("SPACING 0.5", "SPACING 0")).is_err());
    assert!(Ad4GridMap::parse_ascii(&good.replace("SPACING", "SPACINGS")).is_err());
    assert!(
        Ad4GridMap::parse_ascii(&good.replace("NELEMENTS 2 4 2", "NELEMENTS 2000 2000 2000"))
            .is_err()
    );
    assert!(Ad4GridMap::parse_ascii(&format!("{good}1.0\n")).is_err());
    assert!(Ad4GridMap::parse_ascii(&good[..good.len() - 4]).is_err());
    let nan = map_text(0.0, "r", |i, j, k| {
        if (i, j, k) == (1, 1, 1) {
            f64::NAN
        } else {
            1.0
        }
    });
    assert!(Ad4GridMap::parse_ascii(&nan).is_err());
}

#[test]
fn map_set_combines_and_checks_metadata() {
    let a = Ad4GridMap::parse_ascii(&map_text(0.0, "r", poly)).unwrap();
    let e = Ad4GridMap::parse_ascii(&map_text(0.0, "r", |i, _, _| i as f64)).unwrap();
    let d = Ad4GridMap::parse_ascii(&map_text(0.0, "r", |_, j, _| j as f64 * 0.5)).unwrap();
    let set = Ad4MapSet::new(vec![(T::C, a.clone())], e.clone(), d.clone()).unwrap();
    let p = Vec3::new(0.12, -0.31, 0.2);
    let q = -0.4;
    let got = set.evaluate(T::C, q, p).unwrap();
    let (sa, se, sd) = (
        a.sample(p).unwrap(),
        e.sample(p).unwrap(),
        d.sample(p).unwrap(),
    );
    close(
        got.energy,
        sa.energy + q * se.energy + q.abs() * sd.energy,
        1e-12,
    );
    close(
        got.gradient.y,
        sa.gradient.y + q * se.gradient.y + q.abs() * sd.gradient.y,
        1e-12,
    );
    assert!(set.evaluate(T::N, q, p).is_err());
    let shifted = Ad4GridMap::parse_ascii(&map_text(0.5, "r", poly)).unwrap();
    assert!(Ad4MapSet::new(vec![(T::C, shifted)], e.clone(), d.clone()).is_err());
    assert!(Ad4MapSet::new(vec![(T::C, a.clone()), (T::C, a)], e, d).is_err());
}
