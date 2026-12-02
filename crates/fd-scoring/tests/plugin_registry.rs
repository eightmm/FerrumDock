use fd_core::Vec3;
use fd_scoring::custom::{CustomSite, CustomTerm};
use fd_scoring::plugin_registry::{
    Calibration, CustomProfileSpec, ExternalTerm, ProfileEntry, ProfileRegistry,
};
use fd_scoring::profiles::ScorerSiteType;

fn spec(id: &str, terms: Vec<(CustomTerm, f64)>) -> CustomProfileSpec {
    CustomProfileSpec {
        id: id.into(),
        terms,
        cutoff: 8.0,
        external: vec![],
    }
}

const GAUSS: CustomTerm = CustomTerm::Gauss {
    offset: 0.0,
    width: 0.5,
};
const REP: CustomTerm = CustomTerm::Repulsion { offset: 0.0 };

#[test]
fn rejects_nonfinite_duplicate_unknown_and_uncalibrated() {
    let mut r = ProfileRegistry::new();
    assert!(r.register(spec("a", vec![(GAUSS, f64::NAN)])).is_err());
    assert!(r.register(spec("a", vec![(GAUSS, f64::INFINITY)])).is_err());
    let mut bad_cut = spec("a", vec![(GAUSS, 1.0)]);
    bad_cut.cutoff = f64::NAN;
    assert!(r.register(bad_cut).is_err());
    for id in ["", "Vina", "has space"] {
        assert!(r.register(spec(id, vec![])).is_err(), "{id}");
    }
    assert!(
        r.register(spec("vina", vec![])).is_err(),
        "builtin shadowed"
    );
    r.register(spec("a", vec![(GAUSS, 1.0)])).unwrap();
    assert!(r.register(spec("a", vec![])).is_err());
    assert!(r.lookup("missing").is_err());

    let ext = |calibration| {
        let mut s = spec("m", vec![(GAUSS, 1.0)]);
        s.external = vec![ExternalTerm {
            source: "ml".into(),
            weight: 1.0,
            calibration,
        }];
        s
    };
    assert!(r.register(ext(None)).is_err());
    for (scale, offset) in [(0.0, 0.0), (f64::NAN, 0.0), (1.0, f64::INFINITY)] {
        assert!(r
            .register(ext(Some(Calibration { scale, offset })))
            .is_err());
    }
    r.register(ext(Some(Calibration {
        scale: 0.5,
        offset: 0.0,
    })))
    .unwrap();
}

#[test]
fn lookup_and_names_are_deterministic() {
    let mut r1 = ProfileRegistry::new();
    let mut r2 = ProfileRegistry::new();
    for id in ["zeta", "alpha"] {
        r1.register(spec(id, vec![(GAUSS, 1.0)])).unwrap();
    }
    for id in ["alpha", "zeta"] {
        r2.register(spec(id, vec![(GAUSS, 1.0)])).unwrap();
    }
    assert_eq!(r1.names(), r2.names());
    assert_eq!(r1.names(), ["vina", "vinardo", "ad4", "alpha", "zeta"]);
    assert!(matches!(
        r1.lookup("vinardo"),
        Ok(ProfileEntry::Builtin("vinardo"))
    ));
}

#[test]
fn registered_term_weights_are_additive_and_external_excluded() {
    let site = |x| CustomSite {
        position: Vec3::new(x, 0.0, 0.0),
        xs_type: Some(ScorerSiteType::CH),
        ad4_type: None,
        charge: None,
    };
    let atoms = [site(0.0), site(1.3)];
    let pairs = [(0usize, 1usize)];
    let (wa, wb) = (0.7, -0.2);
    let mut r = ProfileRegistry::new();
    r.register(spec("ga", vec![(GAUSS, 1.0)])).unwrap();
    r.register(spec("re", vec![(REP, 1.0)])).unwrap();
    let mut both = spec("both", vec![(GAUSS, wa), (REP, wb)]);
    both.external = vec![ExternalTerm {
        source: "ml".into(),
        weight: 100.0,
        calibration: Some(Calibration {
            scale: 1.0,
            offset: 0.0,
        }),
    }];
    r.register(both).unwrap();
    let eval = |id: &str| match r.lookup(id).unwrap() {
        ProfileEntry::Custom(c) => c.evaluate(&atoms, &pairs).unwrap(),
        _ => unreachable!(),
    };
    let (a, b, ab) = (eval("ga"), eval("re"), eval("both"));
    assert!(a.energy != 0.0 && b.energy != 0.0);
    let expect = wa * a.energy + wb * b.energy;
    assert!((ab.energy - expect).abs() <= 1e-12 * expect.abs().max(1.0));
    for i in 0..2 {
        let g = wa * a.gradients[i].x + wb * b.gradients[i].x;
        assert!((ab.gradients[i].x - g).abs() <= 1e-12 * g.abs().max(1.0));
    }
    // Newton's third law: pair gradients cancel.
    assert!((ab.gradients[0].x + ab.gradients[1].x).abs() < 1e-12);
}
