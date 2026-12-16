use super::*;
use fd_core::{MolecularKinematics, Pose, TorsionJoint, Vec3};
use fd_scoring::{
    GridEvalScratch, MolecularSystem, PreparedGridEvaluator, PreparedStericGridEvaluator,
    ReceptorGrid, RepulsionGrid, ScoringProfileId, SearchBox, VinaPairScorer, XsSiteTemplate,
};

fn header() -> FdGridHeaderF32 {
    FdGridHeaderF32 {
        origin_x: -4.0,
        origin_y: -4.0,
        origin_z: -4.0,
        spacing: 0.5,
        nx: 17,
        ny: 17,
        nz: 17,
        num_types: 19,
        box_min_x: -4.0,
        box_min_y: -4.0,
        box_min_z: -4.0,
        box_max_x: 4.0,
        box_max_y: 4.0,
        box_max_z: 4.0,
        penalty_stiffness: 2.0,
    }
}

fn template(type_id: u32) -> FdLigandAtomTemplateF32 {
    FdLigandAtomTemplateF32 {
        type_id,
        radius: CudaScoringProfile::Vina.xs_radius(type_id).unwrap(),
        flags: CudaScoringProfile::xs_flags(type_id).unwrap(),
        _pad: 0,
    }
}

#[test]
fn paired_grid_payload_and_unsupported_inputs() {
    let h = header();
    assert_eq!(
        GpuStericGrid::resident_bytes(h).unwrap(),
        2 * (size_of::<FdGridHeaderF32>() + 19 * 17usize.pow(3) * 4)
    );
    for n in [0, 1, u32::MAX] {
        assert!(GpuStericGrid::resident_bytes(FdGridHeaderF32 { nx: n, ..h }).is_err());
    }
    assert!(GridKernelMapping::WarpPerPose.entry(true).is_err());
    assert!(GridKernelMapping::BlockPerPose.entry(true).is_err());
    let atom = template(0);
    let origin = FdVec3F32::default();
    for projection in [GridProjection::Lattice, GridProjection::SearchBox] {
        for scale in [0.0, 0.5, 1.1, f32::NAN, f32::INFINITY] {
            assert!(validate_steric_batch(h, projection, &[atom], &[origin], &[scale]).is_err());
        }
        for bad in [
            FdLigandAtomTemplateF32 {
                radius: 1.0,
                ..atom
            },
            FdLigandAtomTemplateF32 {
                flags: atom.flags ^ 1,
                ..atom
            },
        ] {
            assert!(validate_steric_batch(h, projection, &[bad], &[origin], &[0.8]).is_err());
        }
    }
    let partial = FdGridHeaderF32 {
        box_min_x: -3.8,
        box_max_y: 3.9,
        ..h
    };
    for c in [
        FdVec3F32 { x: -3.9, ..origin },
        FdVec3F32 { y: 4.2, ..origin },
    ] {
        assert!(
            validate_steric_batch(partial, GridProjection::Lattice, &[atom], &[c], &[0.6]).is_err()
        );
        validate_steric_batch(partial, GridProjection::SearchBox, &[atom], &[c], &[0.6]).unwrap();
        validate_steric_batch(h, GridProjection::Lattice, &[atom], &[c], &[0.6]).unwrap();
    }
    validate_steric_batch(partial, GridProjection::Lattice, &[atom], &[origin], &[0.6]).unwrap();
}

pub(in crate::grid) fn check_device_against_reference() {
    check_lattice(header());
    check_lattice(FdGridHeaderF32 {
        box_max_x: 3.75,
        ..header()
    });
}

fn check_lattice(h: FdGridHeaderF32) {
    let site = |i, t| XsSiteTemplate::from_type_id(i, t).unwrap();
    let system = MolecularSystem {
        receptor_sites: vec![
            (Vec3::new(0.25, -0.125, 0.5), site(0, 0)),
            (Vec3::new(-1.25, 1.0, 0.875), site(1, 8)),
        ],
        ligand_sites: vec![site(0, 0), site(1, 8), site(2, 0), site(3, 3)],
        intra_pairs: vec![(0, 3)],
        kinematics: MolecularKinematics::new(
            vec![
                Vec3::ZERO,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(2.0, 1.0, 0.0),
                Vec3::new(2.5, 1.125, 1.0),
            ],
            Vec3::ZERO,
            vec![TorsionJoint {
                parent_atom: 1,
                child_atom: 2,
                moving_atoms: vec![3],
            }],
        )
        .unwrap(),
        scorer: VinaPairScorer::default(),
        search_box: SearchBox {
            penalty_stiffness: f64::from(h.penalty_stiffness),
            ..SearchBox::new(
                Vec3::new((f64::from(h.box_max_x) - 4.) * 0.5, 0., 0.),
                Vec3::new(f64::from(h.box_max_x) + 4., 8., 8.),
            )
            .unwrap()
        },
    };
    let grid = ReceptorGrid::build_for_ligand_types(
        &system,
        "steric",
        "xs",
        0.5,
        ScoringProfileId::Vina,
        1,
    )
    .unwrap();
    let repulsion = RepulsionGrid::build(&system, &grid, 1).unwrap();
    let cpu = PreparedStericGridEvaluator::new(
        PreparedGridEvaluator::new(&system, &grid).unwrap(),
        &repulsion,
    )
    .unwrap();
    let session = crate::CudaSession::new(0).unwrap();
    let sites: Vec<_> = system
        .receptor_sites
        .iter()
        .map(|(p, t)| FdAtomSiteF32 {
            x: p.x as f32,
            y: p.y as f32,
            z: p.z as f32,
            radius: t.radius_angstrom as f32,
            flags: template(t.xs_type_id.into()).flags,
            _pad: 0,
        })
        .collect();
    let (device, _) = GpuStericGrid::build(&session, h, &sites).unwrap();
    assert_ne!(device.reference().grid_id(), device.repulsion_grid_id());
    let atoms: Vec<_> = system
        .ligand_sites
        .iter()
        .map(|t| template(t.xs_type_id.into()))
        .collect();
    let pairs = [FdIntraPairU32 {
        atom_a: 0,
        atom_b: 3,
    }];
    let mut coords = Vec::new();
    let mut lambdas = Vec::new();
    let mut reference = Vec::new();
    let mut scratch = GridEvalScratch::new();
    // Include the exact boundary, a clamped axis, strong overlaps and a partial block.
    for i in 0..129 {
        let lambda = [1.0, 0.8, 0.6, 0.4][i % 4];
        let mut pose = Pose::identity(1);
        let t = f64::from(i as u32);
        pose.translation = match i / 4 {
            0 => Vec3::new(-4.0, 0.0, 0.0),
            1 => Vec3::new(-4.75, 0.375, 0.25),
            2 => Vec3::new(0.25, -0.125, 0.5),
            3 if h.box_max_x < 4. => Vec3::new(3.875, -0.125, 0.25),
            4 if h.box_max_x < 4. => Vec3::new(3.75, -0.125, 0.25),
            _ => Vec3::new(
                2.7 * t.sin(),
                1.54 * (t * 0.33).cos(),
                2.13 * (t * 0.57).sin(),
            ),
        };
        pose.torsions[0] = if i < 12 { 0.0 } else { t.sin() * 2.5 };
        let view = cpu
            .evaluate_pose_with_scratch(&pose, lambda, &mut scratch)
            .unwrap();
        coords.extend(view.atom_coords.iter().map(|p| FdVec3F32 {
            x: p.x as f32,
            y: p.y as f32,
            z: p.z as f32,
            _pad: 0.0,
        }));
        lambdas.push(lambda as f32);
        reference.push((view.breakdown, view.atom_gradients.to_vec()));
    }
    let mixed = device.evaluate(&atoms, &pairs, &coords, &lambdas).unwrap();
    let hard = device
        .evaluate(&atoms, &pairs, &coords, &[1.0; 129])
        .unwrap();
    let original = evaluate_poses_grid_gpu(
        device.reference(),
        &atoms,
        &pairs,
        CudaScoringProfile::Vina.default_weights(),
        &coords,
        129,
        GridKernelMapping::ThreadPerPose,
    )
    .unwrap();
    assert_eq!(hard.outputs, original.outputs);
    assert_eq!(hard.atom_grads, original.atom_grads);
    let mut max_error = 0.0_f64;
    for (i, (expected, grads)) in reference.iter().enumerate() {
        let obs = mixed.outputs[i];
        let baseline = hard.outputs[i];
        let range = i * atoms.len()..(i + 1) * atoms.len();
        assert_eq!(obs.status, 0);
        assert_eq!(obs.intra_energy.to_bits(), baseline.intra_energy.to_bits());
        assert_eq!(obs.box_penalty.to_bits(), baseline.box_penalty.to_bits());
        if lambdas[i] == 1.0 {
            assert_eq!(obs, baseline);
            assert_eq!(
                mixed.atom_grads[range.clone()],
                hard.atom_grads[range.clone()]
            );
        }
        let mut compare = |value: f32, target: f64| {
            let error = (f64::from(value) - target).abs();
            max_error = max_error.max(error);
            assert!(
                error < 1e-4,
                "pose {i}, lambda {}: {value} vs {target}",
                lambdas[i]
            );
        };
        compare(obs.inter_energy, expected.intermolecular);
        compare(obs.intra_energy, expected.intramolecular);
        compare(obs.box_penalty, expected.box_penalty);
        compare(obs.total_energy, expected.search_objective);
        for (g, r) in mixed.atom_grads[range].iter().zip(grads) {
            compare(g.x, r.x);
            compare(g.y, r.y);
            compare(g.z, r.z);
        }
    }
    assert!(mixed.outputs[4].box_penalty > 0.0);
    assert!(mixed.outputs[11].inter_energy < mixed.outputs[8].inter_energy);
    eprintln!(
        "steric grid, 129 poses, max FP64 error {max_error:.3e}, {:?}",
        mixed.timing
    );
    check_differences(&device, &atoms[0..1], 0.1875);
    if h.box_max_x < 4. {
        // Both probes are outside the physical box but inside its last
        // interpolation cell. Only the penalty contributes to dE/dx.
        check_differences(&device, &atoms[0..1], 3.875);
        let (control, _) = session.build_box_clamped_vina_grid(h, &sites).unwrap();
        assert_eq!(control.grid_header(), h);
        assert_eq!(device.reference().grid_header(), h);
        let paired = evaluate_poses_grid_gpu(
            &control,
            &atoms,
            &pairs,
            CudaScoringProfile::Vina.default_weights(),
            &coords,
            129,
            GridKernelMapping::ThreadPerPose,
        )
        .unwrap();
        assert_eq!(hard.outputs, paired.outputs);
        assert_eq!(hard.atom_grads, paired.atom_grads);
    }
}

fn check_differences(device: &GpuStericGrid, atoms: &[FdLigandAtomTemplateF32], x: f32) {
    let point = FdVec3F32 {
        x,
        y: 0.25,
        z: -0.125,
        _pad: 0.0,
    };
    // Each stencil stays on one side of the physical face. Symmetric
    // differences are exact here even for the quadratic penalty.
    let step = 0.0625;
    let mut coords = vec![point; 7];
    coords[1].x += step;
    coords[2].x -= step;
    coords[3].y += step;
    coords[4].y -= step;
    coords[5].z += step;
    coords[6].z -= step;
    for scale in [1.0, 0.8, 0.6, 0.4] {
        let out = device.evaluate(atoms, &[], &coords, &[scale; 7]).unwrap();
        let g = out.atom_grads[0];
        if x == 3.875 {
            assert_eq!(g.x, 0.25);
        }
        for (axis, actual) in [g.x, g.y, g.z].into_iter().enumerate() {
            let energy = |i: usize| out.outputs[i].total_energy;
            let slope = (energy(2 * axis + 1) - energy(2 * axis + 2)) / (2.0 * step);
            assert!(
                (actual - slope).abs() < 1e-4,
                "scale {scale}, axis {axis}: {actual} vs {slope}"
            );
        }
    }
    for lambdas in [&[][..], &[0.8, 0.8], &[f32::NAN], &[f32::INFINITY]] {
        assert!(device.evaluate(atoms, &[], &[point], lambdas).is_err());
    }
    assert!(device
        .evaluate(
            atoms,
            &[],
            &[FdVec3F32 {
                z: f32::NAN,
                ..point
            }],
            &[1.0]
        )
        .is_err());
}
