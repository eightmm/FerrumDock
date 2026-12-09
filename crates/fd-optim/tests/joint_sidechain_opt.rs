#![forbid(unsafe_code)]

use fd_core::{MolecularKinematics, Objective, Pose, TorsionJoint, UnitQuaternion, Vec3};
use fd_optim::{minimize, minimize_lbfgs, BfgsOptions, LbfgsOptions};
use fd_scoring::molecular::SearchBox;
use fd_scoring::profiles::TypedSite;
use fd_scoring::sidechain::{
    JointLigandSite, JointSidechainChart, JointSidechainInput, JointSidechainOracle, RotamerMode,
};
use fd_scoring::ScorerSiteType;

const KT: f64 = 0.596;

struct LigandOnlySlice<'a>(&'a JointSidechainChart<'a>);

impl Objective for LigandOnlySlice<'_> {
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, fd_core::EvalError> {
        let val = self.0.evaluate(point, gradient)?;
        // Freeze the final coordinate, the SER chi.
        gradient[self.0.dimension() - 1] = 0.0;
        Ok(val)
    }
}

struct SerFixture {
    receptor: Vec<TypedSite>,
    mobile: Vec<usize>,
    bonds: Vec<(usize, usize)>,
    strain_pairs: Vec<(usize, usize)>,
    path: Vec<usize>,
    modes: Vec<RotamerMode>,
}

fn ser_fixture() -> SerFixture {
    use ScorerSiteType::*;
    let table = include_str!("../../fd-chem/data/rotamers/richardson-top8000-7b0c33dd/SER.csv");
    let modes = table
        .lines()
        .skip(1)
        .map(|row| {
            let fields: Vec<_> = row.split(',').collect();
            RotamerMode {
                frequency: fields[3].parse().unwrap(),
                center_radians: vec![fields[4].parse::<f64>().unwrap().to_radians()],
            }
        })
        .collect();
    let receptor = vec![
        TypedSite {
            atom_index: 0,
            site_type: ND,
            position: Vec3::new(-0.6, 1.3, 0.1),
        },
        TypedSite {
            atom_index: 1,
            site_type: CP,
            position: Vec3::new(0.0, 0.0, 0.0),
        },
        TypedSite {
            atom_index: 2,
            site_type: CH,
            position: Vec3::new(1.53, 0.0, 0.0),
        },
        TypedSite {
            atom_index: 3,
            site_type: ODA,
            position: Vec3::new(2.04, 0.52, 1.32),
        },
        TypedSite {
            atom_index: 4,
            site_type: CP,
            position: Vec3::new(-0.59, -1.28, -0.55),
        },
        TypedSite {
            atom_index: 5,
            site_type: OA,
            position: Vec3::new(-1.76, -1.50, -0.81),
        },
    ];
    let path = vec![0, 1, 2, 3];
    let bonds = vec![(0, 1), (1, 2), (2, 3), (1, 4), (4, 5)];
    let mobile = vec![3];
    let strain_pairs = vec![(3, 5)];
    SerFixture {
        receptor,
        mobile,
        bonds,
        strain_pairs,
        path,
        modes,
    }
}

#[test]
fn joint_bfgs_and_lbfgs_outperform_fixed_sidechain_and_preserve_geometry() {
    let SerFixture {
        receptor,
        mobile,
        bonds,
        strain_pairs,
        path,
        modes,
    } = ser_fixture();
    let lig_ref = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::new(2.3, 1.1, 0.0),
        Vec3::new(3.8, 1.1, 0.0),
    ];
    let lig_kin = MolecularKinematics::new(
        lig_ref,
        Vec3::ZERO,
        vec![TorsionJoint {
            parent_atom: 1,
            child_atom: 2,
            moving_atoms: vec![3],
        }],
    )
    .unwrap();
    let lig_sites = vec![
        JointLigandSite {
            atom_index: 0,
            site_type: ScorerSiteType::CP,
        },
        JointLigandSite {
            atom_index: 1,
            site_type: ScorerSiteType::CH,
        },
        JointLigandSite {
            atom_index: 2,
            site_type: ScorerSiteType::CH,
        },
        JointLigandSite {
            atom_index: 3,
            site_type: ScorerSiteType::ND,
        },
    ];
    let search_box = SearchBox::new(Vec3::new(3.0, 0.8, 1.2), Vec3::new(8.0, 8.0, 8.0)).unwrap();
    let oracle = JointSidechainOracle::new(
        "vina",
        JointSidechainInput {
            receptor: &receptor,
            mobile_atoms: &mobile,
            strain_pairs: &strain_pairs,
            receptor_bonds: &bonds,
            chi_path: &path,
            ligand_kinematics: &lig_kin,
            ligand_sites: &lig_sites,
            ligand_intra_pairs: &[],
            search_box: Some(search_box),
        },
        &modes,
        KT,
    )
    .unwrap();

    // Start in an unfavorable sidechain clash near the serine hydroxyl.
    let start_pose = Pose {
        translation: Vec3::new(1.9, 0.9, 1.35),
        orientation: UnitQuaternion::IDENTITY,
        torsions: vec![0.1],
    };
    // Start between the pinned SER rotamer centers so both joint optimizers
    // have a meaningful receptor coordinate to relax.
    let start_chis = vec![0.3];
    let chart = JointSidechainChart::new(&oracle, start_pose.clone(), start_chis.clone()).unwrap();
    let start_eval = oracle.evaluate(&start_pose, &start_chis).unwrap();
    let x0 = vec![0.0; chart.dimension()];

    let bfgs_opts = BfgsOptions {
        max_evaluations: 128,
        max_iterations: 128,
        ..Default::default()
    };
    let fixed_only = LigandOnlySlice(&chart);
    let fixed_res = minimize(&fixed_only, &x0, &bfgs_opts).unwrap();
    let joint_res = minimize(&chart, &x0, &bfgs_opts).unwrap();
    let lbfgs_res = minimize_lbfgs(
        &chart,
        &x0,
        &LbfgsOptions {
            max_evaluations: 128,
            max_iterations: 128,
            ..Default::default()
        },
    )
    .unwrap();

    let chi_coordinate = chart.dimension() - 1;
    assert_eq!(fixed_res.point[chi_coordinate], 0.0);
    assert!(joint_res.point[chi_coordinate].abs() > 1e-4);
    assert!(lbfgs_res.point[chi_coordinate].abs() > 1e-4);
    assert!(joint_res.energy < start_eval.energy.total);
    assert!(
        joint_res.energy < fixed_res.energy - 1e-4,
        "joint {} fixed {}",
        joint_res.energy,
        fixed_res.energy
    );
    assert!(
        lbfgs_res.energy < fixed_res.energy - 1e-4,
        "L-BFGS {} fixed {}",
        lbfgs_res.energy,
        fixed_res.energy
    );

    // Fixed receptor atoms (0, 1, 2, 4, 5) must stay stationary and bond lengths must hold.
    let (opt_pose, opt_chis) = chart.decode(&joint_res.point).unwrap();
    let opt_eval = oracle.evaluate(&opt_pose, &opt_chis).unwrap();
    for fixed_idx in [0usize, 1, 2, 4, 5] {
        assert!(
            (opt_eval.receptor_coords[fixed_idx] - receptor[fixed_idx].position).norm() <= 1e-12
        );
    }
    for &(a, b) in &bonds {
        let d0 = (receptor[a].position - receptor[b].position).norm();
        let d_opt = (opt_eval.receptor_coords[a] - opt_eval.receptor_coords[b]).norm();
        assert!((d0 - d_opt).abs() <= 1e-12);
    }
    assert!((opt_eval.energy.total - joint_res.energy).abs() <= 1e-12);

    // Bad perturbed step rejects cleanly without corrupting initial state.
    assert!(chart.decode(&vec![f64::NAN; chart.dimension()]).is_err());
}
