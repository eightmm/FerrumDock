use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule, PreparedMolecule};
use fd_core::{MolecularKinematics, Pose, UnitQuaternion, Vec3};
use fd_cuda::{
    CudaScoringProfile, CudaSession, FdGridHeaderF32, FdIntraPairU32, FdLocalOptAtomF32,
    GpuReceptorGrid, LocalOptLigandDesc, LocalOptPoseF32, TorsionJointDesc, FD_NO_XS_TYPE,
};
use fd_scoring::{
    EnergyBreakdown, MolecularSystem, ReceptorGrid, ScoringProfileId, SearchBox, VinaPairScorer,
    XS_TYPE_COUNT,
};
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn parse_box_json(json: &str) -> ([f64; 3], [f64; 3]) {
    let parse_triple = |key: &str| {
        let after = json
            .split_once(&format!("\"{key}\":"))
            .unwrap_or_else(|| panic!("missing {key}"))
            .1;
        let inner = after
            .split_once('[')
            .expect(key)
            .1
            .split_once(']')
            .expect(key)
            .0;
        let v: Vec<f64> = inner
            .split(',')
            .map(|s| s.trim().parse().expect("box float"))
            .collect();
        [v[0], v[1], v[2]]
    };
    (parse_triple("center"), parse_triple("size"))
}

fn xyz(position: Vec3) -> [f32; 3] {
    [position.x as f32, position.y as f32, position.z as f32]
}

fn build_ligand_desc(
    ligand: &PreparedMolecule,
    system: &MolecularSystem,
    profile: CudaScoringProfile,
) -> LocalOptLigandDesc {
    let mut atoms = Vec::with_capacity(ligand.atoms.len());
    for atom in &ligand.atoms {
        let pos = atom.raw.position_angstrom;
        let entry = match atom.xs_type {
            Some(xs) => {
                let type_id = xs as u32;
                let site = profile.xs_site(type_id, xyz(pos)).expect("valid XS type");
                FdLocalOptAtomF32 {
                    ref_x: pos.x as f32,
                    ref_y: pos.y as f32,
                    ref_z: pos.z as f32,
                    radius: site.radius,
                    type_id,
                    flags: site.flags,
                    _pad0: 0,
                    _pad1: 0,
                }
            }
            None => FdLocalOptAtomF32 {
                ref_x: pos.x as f32,
                ref_y: pos.y as f32,
                ref_z: pos.z as f32,
                radius: 0.0,
                type_id: FD_NO_XS_TYPE,
                flags: 0,
                _pad0: 0,
                _pad1: 0,
            },
        };
        atoms.push(entry);
    }
    let p = system.kinematics.pivot_ref();
    let joints = system
        .kinematics
        .joints()
        .iter()
        .map(|j| TorsionJointDesc {
            parent_atom: j.parent_atom as u32,
            child_atom: j.child_atom as u32,
            moving_atoms: j.moving_atoms.iter().map(|&m| m as u32).collect(),
        })
        .collect();
    let intra_pairs = system
        .intra_pairs
        .iter()
        .map(|&(a, b)| FdIntraPairU32 {
            atom_a: system.ligand_sites[a].atom_index as u32,
            atom_b: system.ligand_sites[b].atom_index as u32,
        })
        .collect();
    let desc = LocalOptLigandDesc {
        atoms,
        pivot_ref: [p.x as f32, p.y as f32, p.z as f32],
        joints,
        intra_pairs,
    };
    desc.validate().expect("valid ligand desc");
    desc
}

pub struct ComplexFixture {
    pub name: &'static str,
    pub system: MolecularSystem,
    pub lig_desc: LocalOptLigandDesc,
    pub gpu_grid: GpuReceptorGrid,
}

pub fn load_complex(
    session: &CudaSession,
    name: &'static str,
    profile: CudaScoringProfile,
) -> ComplexFixture {
    let cpu_profile = match profile {
        CudaScoringProfile::Vina => ScoringProfileId::Vina,
        CudaScoringProfile::Vinardo => ScoringProfileId::Vinardo,
    };
    let dir = repo_root().join("fixtures/pdb_complexes").join(name);
    let receptor = load_prepared_molecule(&dir.join("receptor.fdmol")).expect("receptor");
    let ligand = load_prepared_molecule(&dir.join("ligand.fdmol")).expect("ligand");
    let (center, size) = parse_box_json(&fs::read_to_string(dir.join("box.json")).expect("box"));
    let search_box = SearchBox {
        center: Vec3::new(center[0], center[1], center[2]),
        size: Vec3::new(size[0], size[1], size[2]),
        penalty_stiffness: 1000.0,
    };
    let system = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        search_box,
        VinaPairScorer::for_profile(cpu_profile),
        cpu_profile,
    )
    .expect("system");

    let spacing = 0.5_f64;
    let min_corner = search_box.min_corner();
    let max_corner = search_box.max_corner();
    let header = FdGridHeaderF32 {
        origin_x: min_corner.x as f32,
        origin_y: min_corner.y as f32,
        origin_z: min_corner.z as f32,
        spacing: spacing as f32,
        nx: ((size[0] / spacing).round() as u32) + 1,
        ny: ((size[1] / spacing).round() as u32) + 1,
        nz: ((size[2] / spacing).round() as u32) + 1,
        num_types: XS_TYPE_COUNT as u32,
        box_min_x: min_corner.x as f32,
        box_min_y: min_corner.y as f32,
        box_min_z: min_corner.z as f32,
        box_max_x: max_corner.x as f32,
        box_max_y: max_corner.y as f32,
        box_max_z: max_corner.z as f32,
        penalty_stiffness: search_box.penalty_stiffness as f32,
    };
    let gpu_sites: Vec<_> = system
        .receptor_sites
        .iter()
        .map(|(pos, site)| {
            profile
                .xs_site(u32::from(site.xs_type_id), xyz(*pos))
                .unwrap()
        })
        .collect();
    let (gpu_grid, timing) = session
        .build_grid_on_device(header, &gpu_sites, profile.default_weights(), profile)
        .expect("build grid");
    assert_eq!(timing.ptx_source, "rust-bundled");
    assert_eq!(gpu_grid.ptx_source(), "rust-bundled");
    let lig_desc = build_ligand_desc(&ligand, &system, profile);
    ComplexFixture {
        name,
        system,
        lig_desc,
        gpu_grid,
    }
}

pub fn to_core_pose(pose: &LocalOptPoseF32) -> Pose {
    let [x, y, z] = pose.translation.map(f64::from);
    let q = pose.orientation.map(f64::from);
    let norm = q.iter().map(|&v| v * v).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "CUDA quaternion norm {norm}");
    let [w, qx, qy, qz] = q;
    Pose {
        translation: Vec3::new(x, y, z),
        orientation: UnitQuaternion::new_normalized(w, qx, qy, qz).expect("unit quaternion"),
        torsions: pose.torsions.iter().copied().map(f64::from).collect(),
    }
}

pub fn cpu_grid_for(fixture: &ComplexFixture) -> (MolecularSystem, ReceptorGrid) {
    let header = fixture.gpu_grid.grid_header();
    let widen = |[x, y, z]: [f32; 3]| Vec3::new(f64::from(x), f64::from(y), f64::from(z));
    let origin = widen([header.origin_x, header.origin_y, header.origin_z]);
    let size = fixture.system.search_box.size;
    let geometry = &fixture.system.kinematics;
    // Evaluate FP64 on the same rounded coordinates and lattice origin passed to CUDA.
    // Comparing unrounded receptor coordinates can shift a node across the hard 8 Å cutoff.
    let mut system = fixture.system.clone();
    system.search_box.center = origin + size * 0.5;
    for (position, _) in &mut system.receptor_sites {
        *position = widen(xyz(*position));
    }
    system.kinematics = MolecularKinematics::new(
        geometry
            .reference_coords()
            .iter()
            .map(|&p| widen(xyz(p)))
            .collect(),
        widen(fixture.lig_desc.pivot_ref),
        geometry.joints().to_vec(),
    )
    .expect("rounded fixture kinematics");
    let grid = ReceptorGrid::build_for_ligand_types(
        &system,
        fixture.name,
        "fdmol-v1",
        f64::from(header.spacing),
        system.scoring_profile(),
        4,
    )
    .expect("independent CPU receptor grid");
    assert_eq!(
        grid.node_counts(),
        [header.nx as usize, header.ny as usize, header.nz as usize]
    );
    (system, grid)
}

pub fn assert_pose_energy(actual: [f32; 4], expected: EnergyBreakdown, label: &str) {
    for ((actual, expected), component) in actual
        .into_iter()
        .zip([
            expected.intermolecular,
            expected.intramolecular,
            expected.box_penalty,
            expected.search_objective,
        ])
        .zip(["intermolecular", "intramolecular", "box penalty", "total"])
    {
        // Match the existing returned-pose FP64 check in fd-cuda's local optimizer.
        // A pair near 8 Å can straddle the hard cutoff after FP32 kinematics.
        assert!(
            (f64::from(actual) - expected).abs() <= 1e-2,
            "{label}: {component} CUDA {actual}, CPU {expected}"
        );
    }
}
