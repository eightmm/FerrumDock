#![deny(unsafe_code)]

#[allow(dead_code)]
#[path = "../../../device/fd-cuda-kernels/src/ferrum_mc_control.rs"]
mod ferrum_mc_control;
#[path = "../../../device/fd-cuda-kernels/src/ferrum_mc_geometry.rs"]
mod ferrum_mc_geometry;
#[allow(dead_code)]
#[path = "../../../device/fd-cuda-kernels/src/population_rng.rs"]
mod population_rng;

use fd_core::{MolecularKinematics, Pose, TorsionJoint, UnitQuaternion, Vec3};
use ferrum_mc_geometry::{materialize, FragmentGeometry, FragmentTransform};

fn xyz(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

#[test]
fn replay_identity_nested_and_rigid_poses_against_host_tree_and_sequential_oracle() {
    let points = [
        [-0.0, 1.3, -13.25],
        [2.1, 3.2, -10.2],
        [2.3, 4.1, -12.2],
        [3.8, 1.44, -9.3],
        [3.2, 1.8, -8.9],
        [3.1, 1.1, -9.8],
        [1.5, 4.4, -12.0],
    ];
    let coords = points.map(|[x, y, z]| Vec3::new(x, y, z));
    let pivot = Vec3::new(8.8, -1.3, 2.4);
    let joints = [
        TorsionJoint {
            parent_atom: 0,
            child_atom: 1,
            moving_atoms: vec![1, 2, 3, 4, 5],
        },
        TorsionJoint {
            parent_atom: 2,
            child_atom: 3,
            moving_atoms: vec![4, 5],
        },
    ];
    for count in [0, 1, 2] {
        let kin =
            MolecularKinematics::new(coords.to_vec(), pivot, joints[..count].to_vec()).unwrap();
        let axes: Vec<_> = kin
            .joints()
            .iter()
            .map(|j| [j.parent_atom as u32, j.child_atom as u32])
            .collect();
        let (enclosing, owners) = kin.fragment_tree_indices().unwrap();
        for (i, angles) in [[0.0, 0.0], [0.0, 0.53], [-1.4, 0.0], [0.9, -1.1]]
            .iter()
            .enumerate()
        {
            let mut pose = Pose::identity(count);
            if i != 0 {
                pose.translation = Vec3::new(-17.2, 13.5, 0.98);
                pose.orientation = UnitQuaternion::new_normalized(-1.1, 0.3, 1.4, -0.6).unwrap();
                pose.torsions.copy_from_slice(&angles[..count]);
            }
            let mut frames = vec![FragmentTransform::IDENTITY; count + 1];
            let mut result = [[f64::NAN; 3]; 7];
            assert!(materialize(
                FragmentGeometry {
                    reference: &points,
                    pivot: xyz(pivot),
                    axes: &axes,
                    enclosing,
                    owners
                },
                xyz(pose.translation),
                pose.orientation.as_array(),
                &pose.torsions,
                &mut frames,
                &mut result
            ));
            let mut tree = [Vec3::ZERO; 7];
            let mut sequential = tree;
            kin.apply_pose(&pose, &mut tree).unwrap();
            kin.apply_pose_reference(&pose, &mut sequential).unwrap();
            for atom in 0..points.len() {
                for axis in 0..3 {
                    let got = result[atom][axis];
                    if i == 0 {
                        assert_eq!(got.to_bits(), points[atom][axis].to_bits());
                    }
                    assert!((got - xyz(tree[atom])[axis]).abs() < 1e-13);
                    assert!((got - xyz(sequential[atom])[axis]).abs() < 1e-13);
                }
            }
        }
    }
}

#[test]
fn rejects_invalid_rows_without_publishing_success() {
    let points = [[0.0; 3], [1.0; 3]];
    let run = |owners: &[u32], axes: &[[u32; 2]], enclosing: &[u32], angle: f64, quaternion| {
        materialize(
            FragmentGeometry {
                reference: &points,
                pivot: [0.0; 3],
                axes,
                enclosing,
                owners,
            },
            [0.0; 3],
            quaternion,
            &[angle],
            &mut [FragmentTransform::IDENTITY; 2],
            &mut [[0.0; 3]; 2],
        )
    };
    let unit = [1.0, 0.0, 0.0, 0.0];
    assert!(run(&[1, 0], &[[0, 1]], &[1], 1.0, unit));
    assert!(!run(&[2, 0], &[[0, 1]], &[1], 1.0, unit));
    assert!(!run(&[1, 0], &[[0, 2]], &[1], 0.0, unit));
    assert!(!run(&[1, 0], &[[0, 1]], &[0], 0.0, unit));
    assert!(!run(&[1, 0], &[], &[], 0.0, unit));
    assert!(!run(&[1, 0], &[[0, 1]], &[1], f64::NAN, unit));
    assert!(!run(&[1, 0], &[[0, 1]], &[1], 0.0, [0.0; 4]));
}

#[test]
fn reference_only_kinematics_cannot_supply_fragment_indices() {
    let joints = (0..65)
        .map(|j| TorsionJoint {
            parent_atom: 2 * j,
            child_atom: 2 * j + 1,
            moving_atoms: vec![2 * j + 1],
        })
        .collect();
    let coords = (0..130).map(|a| Vec3::new(a as f64, 0.0, 0.0)).collect();
    let kin = MolecularKinematics::new(coords, Vec3::ZERO, joints).unwrap();
    assert!(kin.fragment_tree_indices().is_none());
}
