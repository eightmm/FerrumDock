#![deny(unsafe_code)]

#[path = "../../../device/fd-cuda-kernels/src/ferrum_mc_control.rs"]
mod ferrum_mc_control;
#[path = "../../../device/fd-cuda-kernels/src/population_rng.rs"]
mod population_rng;

use std::f64::consts::PI;

use fd_core::{wrap_angle_pi, Pose, UnitQuaternion, Vec3};
use fd_optim::mc_search::{derive_stream_rng, Pcg64, RngPhase};
use ferrum_mc_control::{initial_pose, metropolis, propose, McIdentity, McMoves, McPose};

const IDENTITY: McIdentity = McIdentity {
    seed: 42,
    ligand_identity_hash: 0xa67b_905c_1234_def8,
    chain: 96,
};

fn host_rng(id: McIdentity, phase: RngPhase, step: usize, retry: usize) -> Pcg64 {
    derive_stream_rng(
        id.seed,
        id.ligand_identity_hash,
        id.chain as usize,
        phase,
        step,
        retry,
    )
}

fn assert_pose(actual: McPose, actual_angles: &[f64], expected: &Pose) {
    let [x, y, z] = actual.translation;
    assert!((Vec3::new(x, y, z) - expected.translation).norm() < 1e-12);
    for (a, b) in actual
        .rotation
        .into_iter()
        .zip(expected.orientation.as_array())
    {
        assert!((a - b).abs() < 1e-14, "quaternion components {a} and {b}");
    }
    let first_nonzero = actual.rotation.into_iter().find(|&v| v != 0.0).unwrap();
    assert!(first_nonzero.is_sign_positive());
    assert_eq!(actual_angles, expected.torsions);
    assert!(actual_angles.iter().all(|&v| v > -PI && v <= PI));
}

#[test]
fn initialization_matches_host_domains_across_retries() {
    let min = [930.0, -30.0, -7.0];
    let max = [941.0, -9.0, 15.0];
    let id2 = McIdentity {
        seed: u64::MAX,
        chain: 127,
        ..IDENTITY
    };
    for id in [IDENTITY, id2] {
        for retry in 0..=4 {
            let mut host = host_rng(id, RngPhase::Initialization, 0, retry);
            let [x, y, z] = std::array::from_fn(|i| host.uniform_range(min[i], max[i]));
            let expected = Pose {
                translation: Vec3::new(x, y, z),
                orientation: host.uniform_rotation().unwrap(),
                torsions: (0..11).map(|_| host.uniform_range(-PI, PI)).collect(),
            };
            let mut angles = [0.0; 11];
            let actual = initial_pose(id, retry as u64, min, max, &mut angles);
            assert_pose(actual, &angles, &expected);
        }
    }
}

#[test]
fn proposals_match_host_move_selection_and_values() {
    let mut moves = McMoves {
        translation_step: 2.0,
        rotation_step: 1e-10,
        torsion_step: PI,
        probabilities: [0.2, 0.3, 0.5],
    };
    for n in [0, 3] {
        for rotation_step in [1e-10, 1.0] {
            moves.rotation_step = rotation_step;
            let weights = if n == 0 {
                [0.2, 0.3, 0.0]
            } else {
                moves.probabilities
            };
            let mut seen = [false; 3];
            for step in 1..=64 {
                let p = Pose {
                    translation: Vec3::new(0.25, -3.0, 0.0),
                    orientation: UnitQuaternion::new_normalized(0.01, -0.8, 0.2, 0.3).unwrap(),
                    torsions: [PI, -PI + 1e-8, 0.0][..n].to_vec(),
                };
                let mut expected = p.clone();
                let mut angles = p.torsions;
                let mut selection = host_rng(IDENTITY, RngPhase::MoveSelection, step, 0);
                let choice = selection.next_f64_unit() * (weights[0] + weights[1] + weights[2]);
                let mut values = host_rng(IDENTITY, RngPhase::MoveValue, step, 0);
                if choice < weights[0] {
                    seen[0] = true;
                    expected.translation =
                        p.translation + values.uniform_ball(moves.translation_step);
                } else if choice < weights[0] + weights[1] {
                    seen[1] = true;
                    let axis = values.uniform_unit_sphere();
                    let angle = values.uniform_range(-rotation_step, rotation_step);
                    expected.orientation = UnitQuaternion::from_rotation_vector(axis * angle)
                        .unwrap()
                        .mul(p.orientation)
                        .canonicalize();
                } else {
                    seen[2] = true;
                    let i = (values.next_u64() as usize) % n;
                    let delta = values.uniform_range(-moves.torsion_step, moves.torsion_step);
                    expected.torsions[i] = wrap_angle_pi(expected.torsions[i] + delta).unwrap();
                }
                let actual = propose(
                    IDENTITY,
                    step as u64,
                    McPose {
                        translation: [p.translation.x, p.translation.y, p.translation.z],
                        rotation: p.orientation.as_array(),
                    },
                    &mut angles,
                    moves,
                );
                assert_pose(actual, &angles, &expected);
            }
            assert_eq!(seen, [true, true, n != 0]);
        }
    }
}

#[test]
fn metropolis_matches_strict_log_threshold_and_zero_temperature() {
    for step in 1..=64 {
        let mut host = host_rng(IDENTITY, RngPhase::Acceptance, step, 0);
        let cutoff = -host.next_f64_open01().ln();
        for (delta, accepted) in [
            (cutoff * 0.999, true),
            (cutoff, false),
            (cutoff * 1.001, false),
        ] {
            assert_eq!(metropolis(IDENTITY, step as u64, delta, 1.0), accepted);
        }
    }
    assert!(metropolis(IDENTITY, 1, -1.0, 0.0));
    assert!(metropolis(IDENTITY, 1, 0.0, 0.0));
    assert!(!metropolis(IDENTITY, 1, 1.0, 0.0));
}
