//! Opt-in classical inter-energy oracle with external pinned map bytes.
#[path = "../../fd-chem/tests/support/imported_autogrid.rs"]
mod fixture;

use fd_core::{MolecularKinematics, Pose, Vec3};
use fd_cuda::{ad4, CudaSession};
use fd_scoring::{
    ad4::{Ad4Profile, Ad4Site},
    SearchBox,
};

#[test]
#[ignore = "requires live CUDA and FD_AD4_1IEP_SOLUTION"]
fn live_imported_ad4_matches_classical_autodock426() {
    let session = CudaSession::new(0).unwrap();
    let (raw, maps) = fixture::load();
    let grid = ad4::import_autogrid(&maps, &Ad4Profile::default()).unwrap();
    assert!(
        matches!(grid.source(),ad4::GridSource::ImportedAutoGrid{channel_digests} if channel_digests.len()==8)
    );
    let ligand: Vec<_> = raw
        .atoms
        .iter()
        .map(|atom| Ad4Site {
            position: atom.position_angstrom,
            atom_type: atom.raw_ad_type.parse().unwrap(),
            charge: atom.partial_charge,
        })
        .collect();
    let kin = MolecularKinematics::new(
        ligand.iter().map(|a| a.position).collect(),
        ligand[0].position,
        vec![],
    )
    .unwrap();
    let bbox = SearchBox::new(maps.metadata().center, Vec3::new(19., 19., 19.)).unwrap();
    for (offset, expected) in fixture::epdb_references() {
        let pose = Pose {
            translation: offset,
            ..Pose::identity(0)
        };
        let req = ad4::GridOptRequest {
            grid: &grid,
            ligand: &ligand,
            kinematics: &kin,
            pose: &pose,
            pairs: &[],
            search_box: &bbox,
            torsion_count: 0,
            options: fd_cuda::LocalOptOptions {
                max_evaluations: 1,
                ..Default::default()
            },
        };
        let value = ad4::evaluate_grid_pose(&session, &req, false).unwrap();
        let joint = ad4::evaluate_grid_pose(&session, &req, true).unwrap();
        let fixed = ad4::minimize_grid_opt00(&session, &req).unwrap();
        eprintln!(
            "offset={offset:?} CUDA={} AutoDock4={expected:.4}",
            value.inter
        );
        assert!((value.inter - expected).abs() < 1e-4);
        assert_eq!(value.inter, joint.inter);
        assert!((f64::from(fixed.summary.inter_energy) - expected).abs() < 1e-4);
        assert_eq!(fixed.summary.evaluations, 1);
        for (g, site) in joint.atom_gradients.unwrap().into_iter().zip(&ligand) {
            let p = site.position + offset;
            let gradient = |point| {
                maps.evaluate(site.atom_type, site.charge, point)
                    .unwrap()
                    .gradient
            };
            let expected = gradient(p);
            let origin = maps.bounds().0;
            let local = (p - origin) * (1. / maps.metadata().spacing);
            // At an exact face either adjacent cell supplies a one-sided slope
            // after FP32 packing. Tangential derivatives remain continuous.
            for (axis, f, got, reference) in [
                (Vec3::new(1., 0., 0.), local.x, g.x, expected.x),
                (Vec3::new(0., 1., 0.), local.y, g.y, expected.y),
                (Vec3::new(0., 0., 1.), local.z, g.z, expected.z),
            ] {
                let mut error = (got - reference).abs();
                if (f - f.round()).abs() < 1e-12 {
                    for sign in [-1., 1.] {
                        let slope = gradient(p + axis * (sign * 1e-7)).dot(axis);
                        error = error.min((got - slope).abs());
                    }
                }
                assert!(error < 1e-4, "{p:?}, {axis:?}, {got} vs {reference}");
            }
        }
    }
}
