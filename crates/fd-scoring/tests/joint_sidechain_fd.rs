#![forbid(unsafe_code)]

use fd_core::{
    EvalError, MolecularKinematics, Objective, Pose, TorsionJoint, UnitQuaternion, Vec3,
};
use fd_scoring::molecular::SearchBox;
use fd_scoring::profiles::TypedSite;
use fd_scoring::sidechain::{
    JointLigandSite, JointSidechainChart, JointSidechainInput, JointSidechainOracle, RotamerMode,
    SidechainInput, SidechainOracle,
};
use fd_scoring::ScorerSiteType;

const KT: f64 = 0.596;
const EPS: f64 = 1e-6;
const PROFILES: [&str; 2] = ["vina", "vinardo"];

fn site(id: usize, site_type: ScorerSiteType, x: f64, y: f64, z: f64) -> TypedSite {
    TypedSite {
        atom_index: id,
        site_type,
        position: Vec3::new(x, y, z),
    }
}

struct ResidueFixture {
    receptor: Vec<TypedSite>,
    mobile: Vec<usize>,
    bonds: Vec<(usize, usize)>,
    strain_pairs: Vec<(usize, usize)>,
    path: Vec<usize>,
    modes: Vec<RotamerMode>,
}

fn residue_fixture(residue: &str) -> ResidueFixture {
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
        "ASP" => (2, OA, table!("ASP")),
        "LYS" => (4, ND, table!("LYS")),
        _ => unreachable!(),
    };
    let modes = table
        .lines()
        .skip(1)
        .map(|row| {
            let fields: Vec<_> = row.split(',').collect();
            RotamerMode {
                frequency: fields[3].parse().unwrap(),
                center_radians: (0..count)
                    .map(|k| fields[4 + 2 * k].parse::<f64>().unwrap().to_radians())
                    .collect(),
            }
        })
        .collect();
    let mut receptor = vec![
        site(0, ND, -0.6, 1.3, 0.1),
        site(1, CP, 0.0, 0.0, 0.0),
        site(2, CH, 1.53, 0.0, 0.0),
        site(3, CH, 2.04, 0.52, 1.32),
        site(4, CH, 3.52, 0.88, 1.33),
        site(5, CH, 3.97, 2.19, 1.98),
        site(6, ND, 5.23, 2.21, 2.71),
    ];
    receptor.truncate(3 + count);
    receptor.last_mut().unwrap().site_type = terminal;
    receptor[count + 1].site_type = CP;
    let path: Vec<_> = (0..receptor.len()).collect();
    let mut bonds: Vec<_> = path.windows(2).map(|w| (w[0], w[1])).collect();
    let mut attach = |parent, ty, x, y, z| {
        let idx = receptor.len();
        receptor.push(site(idx, ty, x, y, z));
        bonds.push((parent, idx));
        idx
    };
    if residue == "ASP" {
        attach(3, OA, 1.29, 0.83, 2.25);
    }
    let c = attach(1, CP, -0.59, -1.28, -0.55);
    attach(c, OA, -1.76, -1.50, -0.81);
    let depths: &[usize] = match residue {
        "SER" => &[1],
        "ASP" => &[1, 2, 2],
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
    ResidueFixture {
        receptor,
        mobile: (3..c).collect(),
        bonds,
        strain_pairs,
        path,
        modes,
    }
}

fn ligand_fixture() -> (
    MolecularKinematics,
    Vec<JointLigandSite>,
    Vec<(usize, usize)>,
    SearchBox,
) {
    // Five-atom two-torsion ligand with 1-5 intramolecular pair (0, 4).
    let ref_coords = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::new(2.2, 1.2, 0.0),
        Vec3::new(3.7, 1.2, 0.0),
        Vec3::new(4.4, 0.1, 0.8),
    ];
    let joints = vec![
        TorsionJoint {
            parent_atom: 1,
            child_atom: 2,
            moving_atoms: vec![3, 4],
        },
        TorsionJoint {
            parent_atom: 2,
            child_atom: 3,
            moving_atoms: vec![4],
        },
    ];
    let kin = MolecularKinematics::new(ref_coords, Vec3::ZERO, joints).unwrap();
    let sites = vec![
        JointLigandSite {
            atom_index: 0,
            site_type: ScorerSiteType::OA,
        },
        JointLigandSite {
            atom_index: 1,
            site_type: ScorerSiteType::CP,
        },
        JointLigandSite {
            atom_index: 2,
            site_type: ScorerSiteType::CH,
        },
        JointLigandSite {
            atom_index: 3,
            site_type: ScorerSiteType::CH,
        },
        JointLigandSite {
            atom_index: 4,
            site_type: ScorerSiteType::ND,
        },
    ];
    let intra = vec![(0, 4)];
    // Deliberately tight enough that at least one displaced atom exercises the box penalty.
    let search_box = SearchBox::new(Vec3::new(2.0, 1.0, 1.5), Vec3::new(3.0, 3.0, 3.0)).unwrap();
    (kin, sites, intra, search_box)
}

#[test]
fn joint_sidechain_rejects_multiple_valid_chis() {
    let (lig_kin, lig_sites, lig_intra, _) = ligand_fixture();
    for residue in ["ASP", "LYS"] {
        let res = residue_fixture(residue);
        let sidechain = SidechainOracle::new(
            "vina",
            SidechainInput {
                receptor: &res.receptor,
                mobile_atoms: &res.mobile,
                strain_pairs: &res.strain_pairs,
                bonds: &res.bonds,
                chi_path: &res.path,
                environment: &[],
            },
            &res.modes,
            KT,
        )
        .unwrap();
        assert_eq!(
            sidechain
                .evaluate(&res.modes[0].center_radians)
                .unwrap()
                .d_energy_d_chi
                .len(),
            res.path.len() - 3
        );
        assert_eq!(
            JointSidechainOracle::new(
                "vina",
                JointSidechainInput {
                    receptor: &res.receptor,
                    mobile_atoms: &res.mobile,
                    strain_pairs: &res.strain_pairs,
                    receptor_bonds: &res.bonds,
                    chi_path: &res.path,
                    ligand_kinematics: &lig_kin,
                    ligand_sites: &lig_sites,
                    ligand_intra_pairs: &lig_intra,
                    search_box: None,
                },
                &res.modes,
                KT,
            )
            .err(),
            Some(EvalError::InvalidInput(
                "joint sidechain optimization supports at most one chi"
            )),
            "{residue}"
        );
    }
}

#[test]
fn joint_ligand_intra_pairs_follow_reordered_site_indices() {
    let (lig_kin, lig_sites, lig_intra, _) = ligand_fixture();
    let mut reordered_sites = lig_sites.clone();
    reordered_sites.swap(1, 4);
    let res = residue_fixture("SER");
    let evaluate = |sites, pairs| {
        let oracle = JointSidechainOracle::new(
            "vina",
            JointSidechainInput {
                receptor: &res.receptor,
                mobile_atoms: &res.mobile,
                strain_pairs: &res.strain_pairs,
                receptor_bonds: &res.bonds,
                chi_path: &res.path,
                ligand_kinematics: &lig_kin,
                ligand_sites: sites,
                ligand_intra_pairs: pairs,
                search_box: None,
            },
            &res.modes,
            KT,
        )
        .unwrap();
        let mut pose = Pose::identity(2);
        pose.translation = Vec3::new(1.8, 1.6, 2.3);
        pose.torsions = vec![0.4, -0.65];
        oracle.evaluate(&pose, oracle.reference_chis()).unwrap()
    };
    let identity = evaluate(&lig_sites, &lig_intra);
    let reordered = evaluate(&reordered_sites, &[(0, 1)]);
    assert!(identity.energy.ligand_intra.abs() > 1e-6);
    assert!((identity.energy.ligand_intra - reordered.energy.ligand_intra).abs() <= 1e-12);
    for (expected, actual) in identity
        .d_energy_d_ligand_pose
        .iter()
        .zip(reordered.d_energy_d_ligand_pose)
    {
        assert!((expected - actual).abs() <= 1e-12);
    }
}

#[test]
fn joint_sidechain_chart_gradients_match_central_finite_differences_and_sidechain_parity() {
    let (lig_kin, lig_sites, lig_intra, search_box) = ligand_fixture();
    let res = residue_fixture("SER");
    for profile in PROFILES {
        let input = JointSidechainInput {
            receptor: &res.receptor,
            mobile_atoms: &res.mobile,
            strain_pairs: &res.strain_pairs,
            receptor_bonds: &res.bonds,
            chi_path: &res.path,
            ligand_kinematics: &lig_kin,
            ligand_sites: &lig_sites,
            ligand_intra_pairs: &lig_intra,
            search_box: Some(search_box),
        };
        let oracle = JointSidechainOracle::new(profile, input, &res.modes, KT).unwrap();
        let base_pose = Pose {
            translation: Vec3::new(1.8, 1.6, 2.3),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.42, -0.31, 0.55))
                .unwrap(),
            torsions: vec![0.4, -0.65],
        };
        let base_chis: Vec<f64> = oracle
            .reference_chis()
            .iter()
            .enumerate()
            .map(|(k, &c)| c + 0.15 * (k as f64 + 1.0))
            .collect();
        let chart =
            JointSidechainChart::new(&oracle, base_pose.clone(), base_chis.clone()).unwrap();
        // Evaluate strictly away from the chart origin (nonzero phi, eta, chi).
        let mut point = vec![0.0; chart.dimension()];
        point[0] = 0.08;
        point[1] = -0.05;
        point[2] = 0.06;
        point[3] = 0.35;
        point[4] = -0.25;
        point[5] = 0.18;
        point[6] = -0.12;
        point[7] = 0.09;
        for k in 0..oracle.chi_count() {
            point[8 + k] = 0.07 * ((k % 2) as f64 * 2.0 - 1.0);
        }

        let mut analytic = vec![0.0; chart.dimension()];
        let _val = chart.evaluate(&point, &mut analytic).unwrap();

        let mut scratch = vec![0.0; chart.dimension()];
        for i in 0..chart.dimension() {
            let mut plus = point.clone();
            plus[i] += EPS;
            let mut minus = point.clone();
            minus[i] -= EPS;
            let ep = chart.evaluate(&plus, &mut scratch).unwrap();
            let em = chart.evaluate(&minus, &mut scratch).unwrap();
            let fd = (ep - em) / (2.0 * EPS);
            let diff = (analytic[i] - fd).abs();
            assert!(
                diff <= 1e-5,
                "SER/{profile} dof={i}: analytic={} fd={fd} diff={diff}",
                analytic[i]
            );
        }

        // Parity check vs standalone SidechainOracle at the decoded state.
        let (decoded_pose, decoded_chis) = chart.decode(&point).unwrap();
        let joint_eval = oracle.evaluate(&decoded_pose, &decoded_chis).unwrap();
        let env: Vec<TypedSite> = lig_sites
            .iter()
            .map(|s| {
                site(
                    10_000 + s.atom_index,
                    s.site_type,
                    joint_eval.ligand_coords[s.atom_index].x,
                    joint_eval.ligand_coords[s.atom_index].y,
                    joint_eval.ligand_coords[s.atom_index].z,
                )
            })
            .collect();
        let sc_only = SidechainOracle::new(
            profile,
            SidechainInput {
                receptor: &res.receptor,
                mobile_atoms: &res.mobile,
                strain_pairs: &res.strain_pairs,
                bonds: &res.bonds,
                chi_path: &res.path,
                environment: &env,
            },
            &res.modes,
            KT,
        )
        .unwrap();
        let sc_eval = sc_only.evaluate(&decoded_chis).unwrap();
        assert!(
            (joint_eval.energy.ligand_mobile_inter - sc_eval.energy.interaction).abs() <= 1e-12
        );
        assert!((joint_eval.energy.sidechain_strain - sc_eval.energy.strain).abs() <= 1e-12);
        assert!(
            (joint_eval.energy.sidechain_rotamer_prior - sc_eval.energy.rotamer_prior).abs()
                <= 1e-12
        );
    }
}

#[test]
fn joint_sidechain_validation_rejects_invalid_indices_pairs_and_dimensions() {
    let res = residue_fixture("SER");
    let (lig_kin, lig_sites, lig_intra, _) = ligand_fixture();

    let mut bad_site = lig_sites.clone();
    bad_site[0].atom_index = 99;
    assert_eq!(
        JointSidechainOracle::new(
            "vina",
            JointSidechainInput {
                receptor: &res.receptor,
                mobile_atoms: &res.mobile,
                strain_pairs: &res.strain_pairs,
                receptor_bonds: &res.bonds,
                chi_path: &res.path,
                ligand_kinematics: &lig_kin,
                ligand_sites: &bad_site,
                ligand_intra_pairs: &lig_intra,
                search_box: None,
            },
            &res.modes,
            KT,
        )
        .err()
        .unwrap(),
        EvalError::InvalidInput("joint sidechain ligand site index out of range")
    );

    assert_eq!(
        JointSidechainOracle::new(
            "vina",
            JointSidechainInput {
                receptor: &res.receptor,
                mobile_atoms: &res.mobile,
                strain_pairs: &res.strain_pairs,
                receptor_bonds: &res.bonds,
                chi_path: &res.path,
                ligand_kinematics: &lig_kin,
                ligand_sites: &lig_sites,
                ligand_intra_pairs: &[(0, 0)],
                search_box: None,
            },
            &res.modes,
            KT,
        )
        .err()
        .unwrap(),
        EvalError::InvalidInput("invalid or duplicate joint sidechain ligand intra pair")
    );

    let oracle = JointSidechainOracle::new(
        "vina",
        JointSidechainInput {
            receptor: &res.receptor,
            mobile_atoms: &res.mobile,
            strain_pairs: &res.strain_pairs,
            receptor_bonds: &res.bonds,
            chi_path: &res.path,
            ligand_kinematics: &lig_kin,
            ligand_sites: &lig_sites,
            ligand_intra_pairs: &lig_intra,
            search_box: None,
        },
        &res.modes,
        KT,
    )
    .unwrap();
    assert!(oracle.evaluate(&Pose::identity(0), &[0.0]).is_err());
    assert!(oracle.evaluate(&Pose::identity(2), &[0.0, 0.0]).is_err());
}
