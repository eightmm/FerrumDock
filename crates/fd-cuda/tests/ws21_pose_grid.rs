use fd_cuda::{
    evaluate_pose_grid_energies_gpu, evaluate_poses_grid_gpu, CudaScoringProfile, CudaSession,
    FdGridHeaderF32, FdIntraPairU32, FdLigandAtomTemplateF32, FdVec3F32, GridKernelMapping,
};

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_pose_grid_energies_preserve_order_and_match_joint_kernel() {
    let session = CudaSession::new(0).unwrap();
    let header = FdGridHeaderF32 {
        nx: 5,
        ny: 5,
        nz: 5,
        num_types: 19,
        spacing: 1.0,
        box_max_x: 4.0,
        box_max_y: 4.0,
        box_max_z: 4.0,
        penalty_stiffness: 1000.0,
        ..FdGridHeaderF32::default()
    };
    let coords = [0.5, 1.5, 5.0, 2.0].map(|x| FdVec3F32 {
        x,
        y: 0.5,
        z: 0.5,
        _pad: 0.0,
    });
    let before = coords;
    let pairs = [FdIntraPairU32 {
        atom_a: 0,
        atom_b: 1,
    }];

    for profile in [CudaScoringProfile::Vina, CudaScoringProfile::Vinardo] {
        let receptor = profile.xs_site(0, [3.0, 3.0, 3.0]).unwrap();
        let weights = profile.default_weights();
        let (grid, _) = session
            .build_grid_on_device(header, &[receptor], weights, profile)
            .unwrap();
        let atoms = [FdLigandAtomTemplateF32 {
            type_id: 0,
            radius: profile.xs_radius(0).unwrap(),
            flags: 1,
            _pad: 0,
        }; 2];
        for mapping in [
            GridKernelMapping::ThreadPerPose,
            GridKernelMapping::WarpPerPose,
            GridKernelMapping::BlockPerPose,
        ] {
            let score = evaluate_pose_grid_energies_gpu(&grid, &atoms, &pairs, &coords, 2, mapping)
                .unwrap();
            assert_eq!(score.outputs.len(), 2);
            assert!(score.outputs.iter().all(|output| output.status == 0));
            assert_eq!(score.outputs[0].box_penalty, 0.0);
            assert_eq!(score.outputs[1].box_penalty, 500.0);
            assert_eq!(score.timing.ptx_source, "rust-bundled");
            let joint =
                evaluate_poses_grid_gpu(&grid, &atoms, &pairs, weights, &coords, 2, mapping)
                    .unwrap();
            assert_eq!(score.outputs, joint.outputs);
            let d = 1.0_f64 - 2.0 * f64::from(atoms[0].radius);
            let expected = match profile {
                CudaScoringProfile::Vinardo => {
                    -0.045 * (-1.5625 * d * d).exp() + 0.8 * d * d - 0.035
                }
                CudaScoringProfile::Vina => {
                    -0.035579 * (-4.0 * d * d).exp() - 0.005156 * (-0.25 * (d - 3.0).powi(2)).exp()
                        + 0.840245 * d * d
                        - 0.035069
                }
            };
            assert!((f64::from(score.outputs[0].intra_energy) - expected).abs() < 2e-5);
        }
    }
    assert_eq!(coords, before);
}
