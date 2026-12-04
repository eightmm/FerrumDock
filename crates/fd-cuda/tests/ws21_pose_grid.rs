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
        let intra = if profile == CudaScoringProfile::Vina {
            &pairs[..]
        } else {
            &[]
        };
        for mapping in [
            GridKernelMapping::ThreadPerPose,
            GridKernelMapping::WarpPerPose,
        ] {
            let score =
                evaluate_pose_grid_energies_gpu(&grid, &atoms, intra, &coords, 2, mapping).unwrap();
            assert_eq!(score.outputs.len(), 2);
            assert!(score.outputs.iter().all(|output| output.status == 0));
            assert_eq!(score.outputs[0].box_penalty, 0.0);
            assert_eq!(score.outputs[1].box_penalty, 500.0);
            assert_eq!(score.timing.ptx_source, "rust-bundled");
            if profile == CudaScoringProfile::Vina {
                let joint =
                    evaluate_poses_grid_gpu(&grid, &atoms, intra, weights, &coords, 2, mapping)
                        .unwrap();
                assert_eq!(score.outputs, joint.outputs);
                assert_ne!(score.outputs[0].intra_energy, 0.0);
            } else {
                assert!(evaluate_pose_grid_energies_gpu(
                    &grid, &atoms, &pairs, &coords, 2, mapping
                )
                .is_err());
                assert_eq!(score.outputs[0].intra_energy, 0.0);
            }
        }
    }
    assert_eq!(coords, before);
}
