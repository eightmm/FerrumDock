#![forbid(unsafe_code)]

use fd_core::{EvalError, UnitQuaternion, Vec3};
use fd_scoring::profiles::TypedSite;
use fd_scoring::sidechain::{RotamerMode, SidechainInput, SidechainOracle, SidechainTerms};
use fd_scoring::{profile_for, ScorerSiteType, ScoringProfileId};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const KT: f64 = 0.596;
const EPS: f64 = 1e-6;
const PROFILES: [&str; 2] = ["vina", "vinardo"];
const RESIDUES: [&str; 5] = ["SER", "VAL", "ASP", "GLU", "LYS"];

fn site(id: usize, site_type: ScorerSiteType, x: f64, y: f64, z: f64) -> TypedSite {
    TypedSite {
        atom_index: id,
        site_type,
        position: Vec3::new(x, y, z),
    }
}

struct Fixture {
    receptor: Vec<TypedSite>,
    mobile: Vec<usize>,
    environment: Vec<TypedSite>,
    bonds: Vec<(usize, usize)>,
    strain_pairs: Vec<(usize, usize)>,
    path: Vec<usize>,
    modes: Vec<RotamerMode>,
}

impl Fixture {
    fn input(&self) -> SidechainInput<'_> {
        SidechainInput {
            receptor: &self.receptor,
            mobile_atoms: &self.mobile,
            environment: &self.environment,
            bonds: &self.bonds,
            strain_pairs: &self.strain_pairs,
            chi_path: &self.path,
        }
    }

    fn oracle(&self, profile: &str) -> Result<SidechainOracle<'_>, EvalError> {
        SidechainOracle::new(profile, self.input(), &self.modes, KT)
    }
}

// Synthetic heavy-atom geometry, including side branches and backbone C/O.
// The means and relative frequencies are read from the pinned Richardson Lab
// tables (CC BY 4.0, attribution and provenance in THIRD_PARTY_NOTICES).
fn fixture(residue: &str) -> Fixture {
    use ScorerSiteType::*;
    macro_rules! table {
        ($name:literal) => {
            include_str!(concat!(
                "../../fd-chem/data/rotamers/richardson-top8000-7b0c33dd/",
                $name,
                ".csv"
            ))
        };
    }
    let (count, terminal, table) = match residue {
        "SER" => (1, ODA, table!("SER")),
        "VAL" => (1, CH, table!("VAL")),
        "ASP" => (2, OA, table!("ASP")),
        "GLU" => (3, OA, table!("GLU")),
        "LYS" => (4, ND, table!("LYS")),
        _ => unreachable!(),
    };
    let modes = table
        .lines()
        .skip(1)
        .map(|row| {
            let fields: Vec<_> = row.split(',').collect();
            assert_eq!(fields[0], residue);
            RotamerMode {
                frequency: fields[3].parse().unwrap(),
                center_radians: (0..count)
                    .map(|k| fields[4 + 2 * k].parse::<f64>().unwrap().to_radians())
                    .collect(),
            }
        })
        .collect();
    let mut receptor = vec![
        site(0, ND, -0.6, 1.3, 0.1), // N
        site(1, CP, 0.0, 0.0, 0.0),  // CA
        site(2, CH, 1.53, 0.0, 0.0), // CB
        site(3, CH, 2.04, 0.52, 1.32),
        site(4, CH, 3.52, 0.88, 1.33),
        site(5, CH, 3.97, 2.19, 1.98),
        site(6, ND, 5.23, 2.21, 2.71),
    ];
    receptor.truncate(3 + count);
    receptor.last_mut().unwrap().site_type = terminal;
    if matches!(residue, "SER" | "ASP" | "GLU" | "LYS") {
        receptor[count + 1].site_type = CP;
    }
    let path: Vec<_> = (0..receptor.len()).collect();
    let mut bonds: Vec<_> = path.windows(2).map(|a| (a[0], a[1])).collect();
    let mut attach = |parent, ty, x, y, z| {
        let i = receptor.len();
        receptor.push(site(i, ty, x, y, z));
        bonds.push((parent, i));
        i
    };
    match residue {
        "VAL" => {
            attach(2, CH, 2.11, -1.23, -0.62);
        }
        "ASP" => {
            attach(3, OA, 1.29, 0.83, 2.25);
        }
        "GLU" => {
            attach(4, OA, 4.31, 0.01, 0.90);
        }
        _ => {}
    }
    let c = attach(1, CP, -0.59, -1.28, -0.55);
    attach(c, OA, -1.76, -1.50, -0.81);
    // Distances from CB for this synthetic fixture; the fixed sites are
    // N, CA, CB, backbone C and O. All mobile/fixed paths pass through CB.
    let depths: &[usize] = match residue {
        "SER" => &[1],
        "VAL" => &[1, 1],
        "ASP" => &[1, 2, 2],
        "GLU" => &[1, 2, 3, 3],
        "LYS" => &[1, 2, 3, 4],
        _ => unreachable!(),
    };
    let mut strain_pairs = Vec::new();
    for (i, depth) in (3..c).zip(depths) {
        for (j, fixed_depth) in [(0, 2), (1, 1), (2, 0), (c, 2), (c + 1, 3)] {
            if depth + fixed_depth > 3 {
                strain_pairs.push((i, j));
            }
        }
    }
    Fixture {
        receptor,
        mobile: (3..c).collect(),
        strain_pairs,
        path,
        bonds,
        modes,
        environment: vec![
            site(100, ND, 2.71, 2.52, 2.66),
            site(101, CH, 1.15, -1.12, 3.32),
        ],
    }
}

fn terms(t: SidechainTerms) -> [f64; 4] {
    assert_eq!(t.total, t.interaction + t.strain + t.rotamer_prior);
    [t.interaction, t.strain, t.rotamer_prior, t.total]
}

fn close(a: f64, b: f64, tol: f64, context: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{context}: {a} versus {b}, tolerance {tol}"
    );
}

#[test]
fn every_term_matches_central_differences_for_all_chis_and_profiles() {
    for residue in RESIDUES {
        let f = fixture(residue);
        for profile in PROFILES {
            let oracle = f.oracle(profile).unwrap();
            for angles in [[1.19, -1.17, 1.72, 2.63], [-0.91, 1.04, -2.37, 0.79]] {
                let mut chis = angles[..f.path.len() - 3].to_vec();
                let result = oracle.evaluate(&chis).unwrap();
                assert_eq!(result.d_energy_d_chi.len(), chis.len());
                for (k, gradient) in result.d_energy_d_chi.iter().enumerate() {
                    let old = chis[k];
                    chis[k] = old + EPS;
                    let plus = terms(oracle.evaluate(&chis).unwrap().energy);
                    chis[k] = old - EPS;
                    let minus = terms(oracle.evaluate(&chis).unwrap().energy);
                    chis[k] = old;
                    for (i, g) in terms(*gradient).into_iter().enumerate() {
                        let context = format!("{residue} {profile}, chi {k}, term {i}");
                        assert!(g.abs() > 1e-10, "insensitive fixture: {context}");
                        close(g, (plus[i] - minus[i]) / (2. * EPS), 3e-8, &context);
                    }
                }
            }
        }
    }
}

#[test]
fn rigid_frame_and_full_turns_preserve_each_energy_and_gradient() {
    let rotation = UnitQuaternion::from_rotation_vector(Vec3::new(0.71, -0.82, 0.17)).unwrap();
    for residue in RESIDUES {
        let f = fixture(residue);
        let mut moved = fixture(residue);
        for s in moved.receptor.iter_mut().chain(&mut moved.environment) {
            s.position = rotation.rotate_vec(s.position) + Vec3::new(-4.2, 3.3, 5.7);
        }
        let angles = &[PI, -1.73, 0.71, -0.83][..f.path.len() - 3];
        let shifted: Vec<_> = angles.iter().map(|a| a - TAU).collect();
        for profile in PROFILES {
            let oracle = f.oracle(profile).unwrap();
            let expected = oracle.evaluate(angles).unwrap();
            for actual in [
                moved.oracle(profile).unwrap().evaluate(angles).unwrap(),
                oracle.evaluate(&shifted).unwrap(),
            ] {
                for (a, b) in std::iter::once(actual.energy)
                    .chain(actual.d_energy_d_chi)
                    .zip(
                        std::iter::once(expected.energy)
                            .chain(expected.d_energy_d_chi.iter().copied()),
                    )
                {
                    for (x, y) in terms(a).into_iter().zip(terms(b)) {
                        close(x, y, 8e-13, residue);
                    }
                }
            }
        }
    }
}

#[test]
fn absolute_chi_pair_membership_and_statistical_energy_have_independent_references() {
    use ScorerSiteType::*;
    // +x axis, +y is chi zero. The two distal atoms start at +z and
    // reach -y at chi=pi; their mutual distance is internal to a rigid branch.
    let receptor = [
        site(0, ND, -0.5, 1., 0.),
        site(1, CP, 0., 0., 0.),
        site(2, CP, 1.5, 0., 0.),
        site(3, CH, 2., 0., 1.),
        site(4, CH, 3., 0., 1.),
    ];
    let ligand = [site(9, CH, 2., -2.7, 0.7)];
    let modes = [
        RotamerMode {
            frequency: 2.,
            center_radians: vec![PI],
        },
        RotamerMode {
            frequency: 5.,
            center_radians: vec![FRAC_PI_2],
        },
    ];
    for (name, id) in PROFILES
        .into_iter()
        .zip([ScoringProfileId::Vina, ScoringProfileId::Vinardo])
    {
        let input = SidechainInput {
            receptor: &receptor,
            mobile_atoms: &[3, 4],
            strain_pairs: &[(4, 0)],
            environment: &ligand,
            bonds: &[(0, 1), (1, 2), (2, 3), (3, 4)],
            chi_path: &[0, 1, 2, 3],
        };
        let oracle = SidechainOracle::new(name, input, &modes, KT).unwrap();
        let result = oracle.evaluate(&[PI]).unwrap();
        let mut interaction = 0.;
        let mut strain = 0.;
        for mut mobile in receptor[3..].iter().copied() {
            mobile.position.y = -mobile.position.z;
            mobile.position.z = 0.;
            let profile = profile_for(id);
            interaction += profile.evaluate_pair(&mobile, &ligand[0]).unwrap().energy;
            // Only the 1–5 pair survives chemistry's exclusions.
            if mobile.atom_index == 4 {
                strain += profile.evaluate_pair(&mobile, &receptor[0]).unwrap().energy;
            }
        }
        close(result.energy.interaction, interaction, 5e-14, name);
        close(result.energy.strain, strain, 5e-14, name);
        let p = (2. + 5. * (-8f64).exp()) / 7.;
        close(result.energy.rotamer_prior, -KT * p.ln(), 2e-15, name);
        close(
            result.d_energy_d_chi[0].rotamer_prior,
            KT * 8. * 5. * (-8f64).exp() / (7. * p),
            2e-15,
            name,
        );
        let prior = |chi| oracle.evaluate(&[chi]).unwrap().energy.rotamer_prior;
        close(
            (prior(PI + EPS) - prior(PI - EPS)) / (2. * EPS),
            result.d_energy_d_chi[0].rotamer_prior,
            1e-9,
            name,
        );
    }
}

#[test]
fn invalid_inputs_fail_closed() {
    let f = fixture("SER");
    let oracle = f.oracle("vina").unwrap();
    for chi in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(matches!(
            oracle.evaluate(&[chi]),
            Err(EvalError::NonFinite(_))
        ));
    }
    for wrong in [&[][..], &[0., 1.]] {
        assert!(matches!(
            oracle.evaluate(wrong),
            Err(EvalError::Dimension { .. })
        ));
    }
    assert!(matches!(f.oracle("ad4"), Err(EvalError::InvalidInput(_))));
    assert!(matches!(
        "Xx".parse::<ScorerSiteType>(),
        Err(EvalError::InvalidInput(_))
    ));
    for kt in [-0.1, f64::INFINITY, f64::NAN] {
        assert!(SidechainOracle::new("vina", f.input(), &f.modes, kt).is_err());
    }
    for bad in [
        vec![],
        vec![RotamerMode {
            frequency: 1.,
            center_radians: vec![],
        }],
        vec![RotamerMode {
            frequency: f64::INFINITY,
            center_radians: vec![1.],
        }],
        vec![RotamerMode {
            frequency: 1.,
            center_radians: vec![f64::NAN],
        }],
    ] {
        assert!(SidechainOracle::new("vina", f.input(), &bad, KT).is_err());
    }
    let mut f = fixture("SER");
    f.receptor[2].position = f.receptor[1].position;
    assert!(matches!(
        f.oracle("vina"),
        Err(EvalError::SingularGeometry(_))
    ));
    let mut f = fixture("SER");
    f.environment[0].position.x = f64::NAN;
    assert!(matches!(f.oracle("vina"), Err(EvalError::NonFinite(_))));
    let mut f = fixture("SER");
    f.receptor[0].position.z = f64::INFINITY;
    assert!(matches!(f.oracle("vina"), Err(EvalError::NonFinite(_))));
    let mut f = fixture("SER");
    f.environment[0].atom_index = f.receptor[1].atom_index;
    assert!(f.oracle("vina").is_err());
    let mut f = fixture("LYS");
    f.bonds.push((0, 6));
    assert!(f.oracle("vina").is_err());
    // An unlisted fixed site tethered to the distal branch is still fixed,
    // even when cutting the first chi bond would give an acyclic subtree.
    let mut f = fixture("SER");
    let anchor = f.receptor.len();
    f.receptor.push(site(80, ScorerSiteType::SP, 2.8, 1.2, 2.5));
    f.bonds.push((3, anchor));
    assert!(f.oracle("vina").is_err());
    for pairs in [
        vec![(0, 3)],
        vec![(3, 3)],
        vec![(3, usize::MAX)],
        vec![(usize::MAX, 0)],
        vec![(3, 0), (3, 0)],
    ] {
        let mut f = fixture("SER");
        f.strain_pairs = pairs;
        assert!(f.oracle("vina").is_err());
    }
    for bad_bond in [(1, 0), (2, 2), (3, usize::MAX)] {
        let mut f = fixture("VAL");
        f.bonds.push(bad_bond);
        assert!(f.oracle("vina").is_err());
    }
}
