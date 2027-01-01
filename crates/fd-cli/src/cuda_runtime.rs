//! Shared, thread-owned CUDA preparation and fixed-chart local solver boundary.

use fd_chem::PreparedMolecule;
use fd_core::{wrap_angle_pi, Pose, UnitQuaternion, Vec3};
use fd_cuda::{
    CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession, FdGridHeaderF32, FdIntraPairU32,
    FdLocalOptAtomF32, GpuReceptorGrid, LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32,
    LocalOptTermination, LocalOptVariantParams, PairBatchTiming, TorsionJointDesc, FD_NO_XS_TYPE,
};
use fd_optim::mc_search::{
    LocalOptConfig, LocalOptOutcome, LocalTermination, OptimizerVariant, PoseEnergy, SearchError,
};
use fd_scoring::{
    MolecularSystem, ReceptorGrid, ScoringProfileId, SearchBox, XsSiteTemplate, XS_TYPE_COUNT,
};

type InputResult<T> = Result<T, (u8, String)>;

pub fn scoring_profile(profile: ScoringProfileId) -> CudaScoringProfile {
    match profile {
        ScoringProfileId::Vina => CudaScoringProfile::Vina,
        ScoringProfileId::Vinardo => CudaScoringProfile::Vinardo,
    }
}

pub fn build_cuda_grid(
    session: &CudaSession,
    system: &MolecularSystem,
    spacing: f64,
    profile: ScoringProfileId,
) -> InputResult<(GpuReceptorGrid, [usize; 3], PairBatchTiming)> {
    build_cuda_grid_checked(session, system, spacing, profile).map_err(GridBuildError::into_cli)
}

/// Keep device errors typed until the screening owner decides whether to retry.
#[derive(Debug)]
pub enum GridBuildError {
    Cli((u8, String)),
    Device(fd_cuda::CudaError),
}

impl From<(u8, String)> for GridBuildError {
    fn from(value: (u8, String)) -> Self {
        Self::Cli(value)
    }
}

impl GridBuildError {
    pub fn into_cli(self) -> (u8, String) {
        match self {
            Self::Cli(error) => error,
            Self::Device(error) => exec_err(format!("CUDA grid build failed: {error}")),
        }
    }
}

pub fn build_cuda_grid_checked(
    session: &CudaSession,
    system: &MolecularSystem,
    spacing: f64,
    profile: ScoringProfileId,
) -> Result<(GpuReceptorGrid, [usize; 3], PairBatchTiming), GridBuildError> {
    let profile = scoring_profile(profile);
    let (header, nodes) = cuda_grid_header(system, spacing)?;
    let sites = receptor_sites(system, profile)?;
    let (grid, timing) = session
        .build_grid_on_device(header, &sites, profile.default_weights(), profile)
        .map_err(GridBuildError::Device)?;
    Ok((grid, nodes, timing))
}

/// Hard control for CUDA steric diagnostics. Keep the physical bounds
/// distinct from the final lattice nodes in partially filled cells.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub fn build_box_clamped_vina_grid(
    session: &CudaSession,
    system: &MolecularSystem,
    spacing: f64,
) -> InputResult<(GpuReceptorGrid, [usize; 3], PairBatchTiming)> {
    let (header, nodes) = cuda_grid_header(system, spacing)?;
    let sites = receptor_sites(system, CudaScoringProfile::Vina)?;
    let (grid, timing) = session
        .build_box_clamped_vina_grid(header, &sites)
        .map_err(|e| exec_err(format!("CUDA box-clamped Vina grid build failed: {e}")))?;
    Ok((grid, nodes, timing))
}

/// Construct both cooperative grids with a single lattice and the
/// receptor site conversion used by ordinary molecular CUDA docking.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub fn build_cuda_steric_grid(
    session: &CudaSession,
    system: &MolecularSystem,
    spacing: f64,
) -> InputResult<(fd_cuda::GpuStericGrid, [usize; 3], [PairBatchTiming; 2])> {
    let (header, nodes) = cuda_grid_header(system, spacing)?;
    let sites = receptor_sites(system, CudaScoringProfile::Vina)?;
    let (pair, times) = fd_cuda::GpuStericGrid::build(session, header, &sites)
        .map_err(|e| exec_err(format!("CUDA steric grid build failed: {e}")))?;
    Ok((pair, nodes, times))
}

fn receptor_sites(
    system: &MolecularSystem,
    profile: CudaScoringProfile,
) -> InputResult<Vec<fd_cuda::FdAtomSiteF32>> {
    let mut sites = Vec::with_capacity(system.receptor_sites.len());
    for (pos, template) in &system.receptor_sites {
        let site = profile
            .xs_site(
                u32::from(template.xs_type_id),
                [pos.x as f32, pos.y as f32, pos.z as f32],
            )
            .ok_or_else(|| exec_err("receptor XS type outside the CUDA table"))?;
        sites.push(site);
    }
    Ok(sites)
}

fn usage_err(message: impl Into<String>) -> (u8, String) {
    (2, message.into())
}

fn exec_err(error: impl std::fmt::Display) -> (u8, String) {
    (1, error.to_string())
}

pub fn cuda_variant(variant: OptimizerVariant) -> CudaLocalOptimizerVariant {
    match variant {
        OptimizerVariant::Opt00Bfgs => CudaLocalOptimizerVariant::Opt00Bfgs,
        OptimizerVariant::Opt01Lbfgs => CudaLocalOptimizerVariant::Opt01Lbfgs,
        OptimizerVariant::Opt02CautiousLbfgs => CudaLocalOptimizerVariant::Opt02CautiousLbfgs,
        OptimizerVariant::Opt03Adadelta => CudaLocalOptimizerVariant::Opt03Adadelta,
    }
}

pub fn cuda_variant_params(config: &LocalOptConfig) -> LocalOptVariantParams {
    LocalOptVariantParams {
        lbfgs_history: u32::try_from(config.lbfgs_history)
            .unwrap_or(u32::MAX)
            .min(fd_cuda::FD_LBFGS_MAX_HISTORY),
        cautious_eps: config.cautious_eps as f32,
        curvature_c2: config.curvature_c2 as f32,
        max_step: LocalOptVariantParams::default().max_step,
        adadelta_rho: config.adadelta_rho as f32,
        adadelta_eps: config.adadelta_eps as f32,
        adadelta_max_step_norm: config.adadelta_max_step_norm as f32,
    }
}

pub fn cuda_opt_options(
    config: &LocalOptConfig,
    budget: usize,
) -> Result<LocalOptOptions, SearchError> {
    let max_iterations = u32::try_from(config.max_iterations)
        .map_err(|_| SearchError::InvalidConfig("max_iterations exceeds u32"))?;
    let max_evaluations = u32::try_from(budget)
        .map_err(|_| SearchError::InvalidConfig("max_evaluations exceeds u32"))?;
    let max_line_search_steps = u32::try_from(config.max_line_search_steps)
        .map_err(|_| SearchError::InvalidConfig("max_line_search_steps exceeds u32"))?;

    let initial_step = (config.initial_step as f32).max(1e-6);
    let min_step = (config.min_step as f32).max(1e-10).min(initial_step);
    let gpu_opts = LocalOptOptions {
        max_iterations,
        max_evaluations,
        max_line_search_steps,
        gradient_tolerance: (config.gradient_tolerance as f32).max(1e-7),
        initial_step,
        min_step,
        armijo_c1: config.armijo_c1 as f32,
        backtrack_factor: config.backtrack_factor as f32,
        max_chart_rotation_rad: (config.rotation_chart_radius as f32).min(3.13),
    };
    gpu_opts
        .validate()
        .map_err(|_| SearchError::InvalidConfig("CUDA local optimizer options invalid"))?;
    Ok(gpu_opts)
}

pub fn cuda_opt_start(
    start: &Pose,
    system: &MolecularSystem,
) -> Result<LocalOptPoseF32, SearchError> {
    let pivot = system.kinematics.pivot_ref();
    start.validate()?;
    if start.torsions.len() != system.kinematics.joints().len() {
        return Err(SearchError::EvaluatorMismatch(
            "start pose torsion count disagrees with evaluator",
        ));
    }
    let offset = start.translation - pivot;
    let q = start.orientation.canonicalize();
    Ok(LocalOptPoseF32 {
        translation: [offset.x as f32, offset.y as f32, offset.z as f32],
        orientation: [q.w() as f32, q.x() as f32, q.y() as f32, q.z() as f32],
        torsions: start.torsions.iter().map(|&t| t as f32).collect(),
    })
}

/// Convert a device pivot offset to a world pose and its prepared-order coordinates.
pub fn cuda_pose_geometry(
    raw: &LocalOptPoseF32,
    system: &MolecularSystem,
) -> Result<(Pose, Vec<Vec3>), SearchError> {
    let pivot = system.kinematics.pivot_ref();
    let num_atoms = system.kinematics.reference_coords().len();
    let offset = Vec3::new(
        f64::from(raw.translation[0]),
        f64::from(raw.translation[1]),
        f64::from(raw.translation[2]),
    );
    let orientation = UnitQuaternion::new_normalized(
        f64::from(raw.orientation[0]),
        f64::from(raw.orientation[1]),
        f64::from(raw.orientation[2]),
        f64::from(raw.orientation[3]),
    )?
    .canonicalize();
    let mut torsions = Vec::with_capacity(raw.torsions.len());
    for &t in &raw.torsions {
        torsions.push(wrap_angle_pi(f64::from(t))?);
    }

    let mut pose = Pose {
        translation: offset,
        orientation,
        torsions,
    };
    let mut atom_coords = vec![Vec3::ZERO; num_atoms];
    system.kinematics.apply_pose(&pose, &mut atom_coords)?;
    pose.translation = offset + pivot;
    Ok((pose, atom_coords))
}

pub fn cuda_opt_outcome(
    gpu_out: fd_cuda::LocalOptPoseResult,
    system: &MolecularSystem,
) -> Result<LocalOptOutcome, SearchError> {
    let (world_pose, atom_coords) = cuda_pose_geometry(&gpu_out.pose, system)?;
    let termination = match gpu_out.termination {
        LocalOptTermination::GradientConverged => LocalTermination::GradientConverged,
        LocalOptTermination::BestStateNotConverged => LocalTermination::BestStateNotConverged,
        LocalOptTermination::MaximumIterations => LocalTermination::MaximumIterations,
        LocalOptTermination::MaximumEvaluations => LocalTermination::MaximumEvaluations,
        LocalOptTermination::LineSearchFailed | LocalOptTermination::NumericalFailure => {
            LocalTermination::LineSearchFailed
        }
    };
    Ok(LocalOptOutcome {
        pose: world_pose,
        energy: PoseEnergy {
            intermolecular: f64::from(gpu_out.inter_energy),
            intramolecular: f64::from(gpu_out.intra_energy),
            box_penalty: f64::from(gpu_out.box_penalty),
            constraint_penalty: 0.0,
            search_objective: f64::from(gpu_out.total_energy),
        },
        atom_coords,
        gradient_norm: f64::from(gpu_out.gradient_norm),
        iterations: gpu_out.iterations as usize,
        evaluations: gpu_out.evaluations as usize,
        termination,
    })
}

/// Grid node counts along each axis, matching `ReceptorGrid`'s lattice.
pub fn grid_node_counts(search_box: &SearchBox, spacing: f64) -> Result<[usize; 3], (u8, String)> {
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(usage_err("grid spacing must be finite and positive"));
    }
    let size = search_box.size;
    let mut nodes = [0_usize; 3];
    for (slot, extent) in nodes.iter_mut().zip([size.x, size.y, size.z]) {
        let cells = (extent / spacing).ceil().max(1.0);
        if cells >= ReceptorGrid::MAX_VALUES as f64 {
            return Err(exec_err(
                "grid exceeds value limit; increase spacing or reduce search box",
            ));
        }
        *slot = cells as usize + 1;
    }
    nodes
        .iter()
        .try_fold(XS_TYPE_COUNT, |total, &n| total.checked_mul(n))
        .filter(|&t| t <= ReceptorGrid::MAX_VALUES)
        .ok_or_else(|| {
            exec_err("grid exceeds value limit; increase spacing or reduce search box")
        })?;
    Ok(nodes)
}

/// Device grid header matching the CPU [`ReceptorGrid`] lattice: origin at the
/// box minimum corner, `ceil(size / spacing) + 1` nodes per axis, and a box
/// maximum snapped to the last node when it exceeds it by f32 rounding only.
pub fn cuda_grid_header(
    system: &MolecularSystem,
    spacing: f64,
) -> Result<(FdGridHeaderF32, [usize; 3]), (u8, String)> {
    system
        .validate()
        .map_err(|e| usage_err(format!("invalid molecular system: {e}")))?;
    let nodes = grid_node_counts(&system.search_box, spacing)?;
    let origin = system.search_box.min_corner();
    let max_corner = system.search_box.max_corner();
    let origin_f32 = [origin.x as f32, origin.y as f32, origin.z as f32];
    let spacing_f32 = spacing as f32;
    let clamp_max = |max_val: f64, orig_f32: f32, n: usize| -> f32 {
        let end = spacing_f32.mul_add((n - 1) as f32, orig_f32);
        let raw = max_val as f32;
        if raw > end && (raw - end) <= 8.0 * f32::EPSILON * end.abs().max(1.0) {
            end
        } else {
            raw
        }
    };
    let header = FdGridHeaderF32 {
        origin_x: origin_f32[0],
        origin_y: origin_f32[1],
        origin_z: origin_f32[2],
        spacing: spacing_f32,
        nx: nodes[0] as u32,
        ny: nodes[1] as u32,
        nz: nodes[2] as u32,
        num_types: XS_TYPE_COUNT as u32,
        box_min_x: origin_f32[0],
        box_min_y: origin_f32[1],
        box_min_z: origin_f32[2],
        box_max_x: clamp_max(max_corner.x, origin_f32[0], nodes[0]),
        box_max_y: clamp_max(max_corner.y, origin_f32[1], nodes[1]),
        box_max_z: clamp_max(max_corner.z, origin_f32[2], nodes[2]),
        penalty_stiffness: system.search_box.penalty_stiffness as f32,
    };
    Ok((header, nodes))
}

pub fn build_cuda_ligand_desc(
    ligand: &PreparedMolecule,
    system: &MolecularSystem,
    profile: ScoringProfileId,
) -> Result<LocalOptLigandDesc, (u8, String)> {
    let mut atoms = Vec::with_capacity(ligand.atoms.len());
    for (idx, atom) in ligand.atoms.iter().enumerate() {
        let pos = atom.raw.position_angstrom;
        let entry = match atom.xs_type {
            Some(xs) => {
                let type_id = xs as u8;
                let tmpl = XsSiteTemplate::from_type_id_with_profile(idx, type_id, profile)
                    .map_err(exec_err)?;
                let flags = u32::from(tmpl.hydrophobic)
                    | (u32::from(tmpl.donor) << 1)
                    | (u32::from(tmpl.acceptor) << 2);
                FdLocalOptAtomF32 {
                    ref_x: pos.x as f32,
                    ref_y: pos.y as f32,
                    ref_z: pos.z as f32,
                    radius: tmpl.radius_angstrom as f32,
                    type_id: u32::from(type_id),
                    flags,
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

    // `system.intra_pairs` indices refer to `system.ligand_sites`; convert back
    // to full `ligand.atoms` indices expected by `LocalOptLigandDesc`.
    // Validate the narrowing once per site, not twice per pair.
    if system
        .ligand_sites
        .iter()
        .any(|s| u32::try_from(s.atom_index).is_err())
    {
        return Err(usage_err(
            "invalid CUDA ligand descriptor: atom index exceeds u32",
        ));
    }
    let sites = &system.ligand_sites;
    let mut intra_pairs = Vec::with_capacity(system.intra_pairs.len());
    for &(a, b) in &system.intra_pairs {
        if a >= sites.len() || b >= sites.len() {
            return Err(usage_err(
                "invalid CUDA ligand descriptor: intra pair index out of range",
            ));
        }
        intra_pairs.push(FdIntraPairU32 {
            atom_a: sites[a].atom_index as u32,
            atom_b: sites[b].atom_index as u32,
        });
    }

    let desc = LocalOptLigandDesc {
        atoms,
        pivot_ref: [p.x as f32, p.y as f32, p.z as f32],
        joints,
        intra_pairs,
    };
    desc.validate()
        .map_err(|e| usage_err(format!("invalid CUDA ligand descriptor: {e}")))?;
    Ok(desc)
}

/// Score fixed kinematics-frame poses against the grid built for this prepared
/// system. Atom coordinates are packed in ligand scoring-site order.
pub fn score_grid_poses(
    system: &MolecularSystem,
    grid: &GpuReceptorGrid,
    poses: &[Pose],
) -> InputResult<fd_cuda::PoseGridEnergyBatchResult> {
    use fd_cuda::{evaluate_pose_grid_energies_gpu, GridKernelMapping};

    system.validate().map_err(exec_err)?;
    let profile = system.scoring_profile();
    if scoring_profile(profile) != grid.profile()
        || system.scorer.weights != fd_scoring::VinaPairScorer::for_profile(profile).weights
    {
        return Err(usage_err(
            "system and CUDA grid scoring profiles must match",
        ));
    }

    let PackedCoordinates {
        atoms,
        pairs,
        coords,
    } = pack_coordinates(system, poses)?;
    evaluate_pose_grid_energies_gpu(
        grid,
        &atoms,
        &pairs,
        &coords,
        poses.len(),
        GridKernelMapping::ThreadPerPose,
    )
    .map_err(exec_err)
}

struct PackedCoordinates {
    atoms: Vec<fd_cuda::FdLigandAtomTemplateF32>,
    pairs: Vec<FdIntraPairU32>,
    coords: Vec<fd_cuda::FdVec3F32>,
}

fn pack_coordinates(system: &MolecularSystem, poses: &[Pose]) -> InputResult<PackedCoordinates> {
    use fd_cuda::{FdLigandAtomTemplateF32, FdVec3F32};
    let atoms = system
        .ligand_sites
        .iter()
        .map(|site| FdLigandAtomTemplateF32 {
            type_id: u32::from(site.xs_type_id),
            radius: site.radius_angstrom as f32,
            flags: u32::from(site.hydrophobic)
                | (u32::from(site.donor) << 1)
                | (u32::from(site.acceptor) << 2),
            _pad: 0,
        })
        .collect::<Vec<_>>();
    let mut pairs = Vec::with_capacity(system.intra_pairs.len());
    for &(a, b) in &system.intra_pairs {
        pairs.push(FdIntraPairU32 {
            atom_a: u32::try_from(a).map_err(exec_err)?,
            atom_b: u32::try_from(b).map_err(exec_err)?,
        });
    }
    let count = atoms
        .len()
        .checked_mul(poses.len())
        .filter(|&n| u32::try_from(n).is_ok())
        .ok_or_else(|| usage_err("CUDA pose batch exceeds coordinate span"))?;
    let mut coords = Vec::new();
    coords.try_reserve_exact(count).map_err(exec_err)?;
    if !poses.is_empty() {
        let mut scratch = vec![Vec3::ZERO; system.kinematics.reference_coords().len()];
        for pose in poses {
            system
                .kinematics
                .apply_pose(pose, &mut scratch)
                .map_err(exec_err)?;
            coords.extend(system.ligand_sites.iter().map(|site| {
                let p = scratch[site.atom_index];
                FdVec3F32 {
                    x: p.x as f32,
                    y: p.y as f32,
                    z: p.z as f32,
                    _pad: 0.0,
                }
            }));
        }
    }
    Ok(PackedCoordinates {
        atoms,
        pairs,
        coords,
    })
}

/// Evaluate prepared Vina or Vinardo fixed poses directly against the receptor.
pub fn score_direct_poses(
    session: &CudaSession,
    system: &MolecularSystem,
    poses: &[Pose],
) -> InputResult<Vec<fd_cuda::FdPoseEnergyGradOutF32>> {
    system.validate().map_err(exec_err)?;
    let profile = system.scoring_profile();
    if system.scorer.weights != fd_scoring::VinaPairScorer::for_profile(profile).weights {
        return Err(usage_err(
            "CUDA direct scoring requires the declared profile weights",
        ));
    }
    let profile = scoring_profile(profile);
    let receptor = receptor_sites(system, profile)?;
    let packed = pack_coordinates(system, poses)?;
    let xyz = |p: Vec3| [p.x as f32, p.y as f32, p.z as f32];
    fd_cuda::direct::score_direct_poses(
        session,
        &fd_cuda::direct::DirectPoseBatch {
            profile,
            receptor: &receptor,
            atoms: &packed.atoms,
            pairs: &packed.pairs,
            coords: &packed.coords,
            poses: poses.len(),
            box_min: xyz(system.search_box.min_corner()),
            box_max: xyz(system.search_box.max_corner()),
            penalty_stiffness: system.search_box.penalty_stiffness as f32,
        },
    )
    .map_err(exec_err)
}

/// Launch one same-budget batch through the shared fixed-chart CUDA solver.
pub fn solve_cuda_batch(
    workspace: &mut fd_cuda::GpuLocalOptWorkspace,
    grid: &GpuReceptorGrid,
    system: &MolecularSystem,
    mapping: fd_cuda::GridKernelMapping,
    starts: &[Pose],
    config: &LocalOptConfig,
    budget: usize,
) -> Result<fd_cuda::LocalOptBatchResult, String> {
    let mut cuda_starts = Vec::with_capacity(starts.len());
    for start in starts {
        cuda_starts.push(cuda_opt_start(start, system).map_err(|error| error.to_string())?);
    }
    workspace
        .minimize_batch_with_variant_and_mapping(
            grid,
            cuda_variant(config.variant),
            mapping,
            &cuda_starts,
            cuda_opt_options(config, budget).map_err(|error| error.to_string())?,
            cuda_variant_params(config),
        )
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule};
    use std::path::PathBuf;

    fn fixture_path(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(rel)
    }

    fn load_1hsg_system(profile: ScoringProfileId) -> (PreparedMolecule, MolecularSystem) {
        let receptor =
            load_prepared_molecule(&fixture_path("pdb_complexes/1hsg/receptor.fdmol")).unwrap();
        let ligand =
            load_prepared_molecule(&fixture_path("pdb_complexes/1hsg/ligand.fdmol")).unwrap();
        let search_box =
            SearchBox::new(Vec3::new(16.0, 25.0, 4.0), Vec3::new(22.0, 22.0, 22.0)).unwrap();
        let system = build_molecular_system_with_profile(
            &receptor,
            &ligand,
            search_box,
            fd_scoring::VinaPairScorer::for_profile(profile),
            profile,
        )
        .unwrap();
        (ligand, system)
    }

    #[test]
    fn build_cuda_ligand_desc_exact_parity_and_capacity() {
        for profile in [ScoringProfileId::Vina, ScoringProfileId::Vinardo] {
            let (ligand, system) = load_1hsg_system(profile);
            let desc = build_cuda_ligand_desc(&ligand, &system, profile).unwrap();

            assert_eq!(desc.atoms.len(), ligand.atoms.len());
            assert_eq!(desc.atoms.capacity(), ligand.atoms.len());
            assert_eq!(desc.joints.len(), system.kinematics.joints().len());
            assert_eq!(desc.intra_pairs.len(), system.intra_pairs.len());
            assert_eq!(desc.intra_pairs.capacity(), system.intra_pairs.len());

            let pivot = system.kinematics.pivot_ref();
            assert_eq!(
                desc.pivot_ref,
                [pivot.x as f32, pivot.y as f32, pivot.z as f32]
            );

            for (idx, (got, atom)) in desc.atoms.iter().zip(&ligand.atoms).enumerate() {
                let pos = atom.raw.position_angstrom;
                assert_eq!(got.ref_x, pos.x as f32);
                assert_eq!(got.ref_y, pos.y as f32);
                assert_eq!(got.ref_z, pos.z as f32);
                assert_eq!(got._pad0, 0);
                assert_eq!(got._pad1, 0);
                match atom.xs_type {
                    Some(xs) => {
                        let tmpl =
                            XsSiteTemplate::from_type_id_with_profile(idx, xs as u8, profile)
                                .unwrap();
                        let expected_flags = u32::from(tmpl.hydrophobic)
                            | (u32::from(tmpl.donor) << 1)
                            | (u32::from(tmpl.acceptor) << 2);
                        assert_eq!(got.type_id, u32::from(xs as u8));
                        assert_eq!(got.radius, tmpl.radius_angstrom as f32);
                        assert_eq!(got.flags, expected_flags);
                    }
                    None => {
                        assert_eq!(got.type_id, FD_NO_XS_TYPE);
                        assert_eq!(got.radius, 0.0);
                        assert_eq!(got.flags, 0);
                    }
                }
            }

            for (got, &(a, b)) in desc.intra_pairs.iter().zip(&system.intra_pairs) {
                assert_eq!(got.atom_a, system.ligand_sites[a].atom_index as u32);
                assert_eq!(got.atom_b, system.ligand_sites[b].atom_index as u32);
            }
        }
    }

    #[test]
    fn build_cuda_ligand_desc_rejects_invalid_inputs() {
        let (ligand, mut system) = load_1hsg_system(ScoringProfileId::Vina);
        let oob = system.ligand_sites.len();
        system.intra_pairs.push((0, oob));
        let err = build_cuda_ligand_desc(&ligand, &system, ScoringProfileId::Vina).unwrap_err();
        assert_eq!(err.0, 2);
        assert!(err.1.contains("intra pair index out of range"));

        #[cfg(target_pointer_width = "64")]
        {
            // A narrowing cast alone would silently map this back to a valid atom.
            system.intra_pairs.pop();
            let idx = system.intra_pairs[0].0;
            system.ligand_sites[idx].atom_index += 1usize << 32;
            let err = build_cuda_ligand_desc(&ligand, &system, ScoringProfileId::Vina).unwrap_err();
            assert_eq!(err.0, 2);
            assert!(err.1.contains("atom index exceeds u32"));
        }

        let (mut bad_ligand, valid_system) = load_1hsg_system(ScoringProfileId::Vina);
        bad_ligand.atoms[0].raw.position_angstrom.x = f64::NAN;
        let err =
            build_cuda_ligand_desc(&bad_ligand, &valid_system, ScoringProfileId::Vina).unwrap_err();
        assert_eq!(err.0, 2);
    }

    #[test]
    fn cuda_pose_geometry_exact_parity_and_no_extra_torsion_capacity() {
        let (_ligand, system) = load_1hsg_system(ScoringProfileId::Vina);
        let n_torsions = system.kinematics.joints().len();
        assert!(n_torsions > 4, "1hsg fixture should have many torsions");

        let raw = LocalOptPoseF32 {
            translation: [1.25, -2.5, 0.75],
            orientation: [-0.5, 0.5, -0.5, 0.5],
            torsions: (0..n_torsions).map(|i| (i as f32) * 0.9 - 4.0).collect(),
        };

        let (pose, coords) = cuda_pose_geometry(&raw, &system).unwrap();
        assert_eq!(pose.torsions.len(), n_torsions);
        assert_eq!(pose.torsions.capacity(), n_torsions);

        // Reference calculation matching the pre-optimization contract.
        let offset = Vec3::new(
            f64::from(raw.translation[0]),
            f64::from(raw.translation[1]),
            f64::from(raw.translation[2]),
        );
        let expected_q = UnitQuaternion::new_normalized(
            f64::from(raw.orientation[0]),
            f64::from(raw.orientation[1]),
            f64::from(raw.orientation[2]),
            f64::from(raw.orientation[3]),
        )
        .unwrap()
        .canonicalize();
        let expected_torsions: Vec<f64> = raw
            .torsions
            .iter()
            .map(|&t| wrap_angle_pi(f64::from(t)).unwrap())
            .collect();
        let expected_kin = Pose {
            translation: offset,
            orientation: expected_q,
            torsions: expected_torsions.clone(),
        };
        let mut expected_coords = vec![Vec3::ZERO; system.kinematics.reference_coords().len()];
        system
            .kinematics
            .apply_pose(&expected_kin, &mut expected_coords)
            .unwrap();

        assert_eq!(pose.translation, offset + system.kinematics.pivot_ref());
        assert_eq!(pose.orientation, expected_q);
        assert_eq!(pose.torsions, expected_torsions);
        assert_eq!(coords, expected_coords);
    }

    #[test]
    fn cuda_pose_geometry_rejects_invalid_inputs() {
        let (_ligand, system) = load_1hsg_system(ScoringProfileId::Vina);
        let n_torsions = system.kinematics.joints().len();

        let bad_q = LocalOptPoseF32 {
            translation: [0.0, 0.0, 0.0],
            orientation: [0.0, 0.0, 0.0, 0.0],
            torsions: vec![0.0; n_torsions],
        };
        assert!(cuda_pose_geometry(&bad_q, &system).is_err());

        let mut bad_torsion = LocalOptPoseF32 {
            translation: [0.0, 0.0, 0.0],
            orientation: [1.0, 0.0, 0.0, 0.0],
            torsions: vec![0.0; n_torsions],
        };
        bad_torsion.torsions[0] = f32::NAN;
        assert!(cuda_pose_geometry(&bad_torsion, &system).is_err());

        let wrong_len = LocalOptPoseF32 {
            translation: [0.0, 0.0, 0.0],
            orientation: [1.0, 0.0, 0.0, 0.0],
            torsions: vec![0.0; n_torsions - 1],
        };
        assert!(cuda_pose_geometry(&wrong_len, &system).is_err());
    }

    #[test]
    fn receptor_sites_exact_parity_capacity_and_invalid_type() {
        let (_ligand, mut system) = load_1hsg_system(ScoringProfileId::Vina);
        assert!(system.receptor_sites.len() > 100);

        for profile in [CudaScoringProfile::Vina, CudaScoringProfile::Vinardo] {
            let sites = receptor_sites(&system, profile).unwrap();
            assert_eq!(sites.len(), system.receptor_sites.len());
            assert_eq!(sites.capacity(), system.receptor_sites.len());
            for (got, (pos, tmpl)) in sites.iter().zip(&system.receptor_sites) {
                let expected = profile
                    .xs_site(
                        u32::from(tmpl.xs_type_id),
                        [pos.x as f32, pos.y as f32, pos.z as f32],
                    )
                    .unwrap();
                assert_eq!(got.x, expected.x);
                assert_eq!(got.y, expected.y);
                assert_eq!(got.z, expected.z);
                assert_eq!(got.radius, expected.radius);
                assert_eq!(got.flags, expected.flags);
                assert_eq!(got._pad, expected._pad);
            }
        }

        system.receptor_sites[0].1.xs_type_id = 255;
        let err = receptor_sites(&system, CudaScoringProfile::Vina).unwrap_err();
        assert_eq!(err.0, 1);
    }

    #[test]
    fn pack_coordinates_exact_parity_empty_and_invalid_pose() {
        let (_ligand, system) = load_1hsg_system(ScoringProfileId::Vina);
        let n_torsions = system.kinematics.joints().len();

        let empty = pack_coordinates(&system, &[]).unwrap();
        assert_eq!(empty.atoms.len(), system.ligand_sites.len());
        assert_eq!(empty.pairs.len(), system.intra_pairs.len());
        assert_eq!(empty.pairs.capacity(), system.intra_pairs.len());
        assert!(empty.coords.is_empty());

        let pose = Pose {
            translation: Vec3::new(0.5, -0.25, 0.125),
            orientation: UnitQuaternion::IDENTITY,
            torsions: (0..n_torsions).map(|i| (i as f64) * 0.1).collect(),
        };
        let packed = pack_coordinates(&system, std::slice::from_ref(&pose)).unwrap();
        assert_eq!(packed.pairs.capacity(), system.intra_pairs.len());
        assert_eq!(packed.coords.len(), system.ligand_sites.len());

        let mut expected_xyz = vec![Vec3::ZERO; system.kinematics.reference_coords().len()];
        system
            .kinematics
            .apply_pose(&pose, &mut expected_xyz)
            .unwrap();
        for (got, site) in packed.coords.iter().zip(&system.ligand_sites) {
            let p = expected_xyz[site.atom_index];
            assert_eq!(got.x, p.x as f32);
            assert_eq!(got.y, p.y as f32);
            assert_eq!(got.z, p.z as f32);
            assert_eq!(got._pad, 0.0);
        }

        let bad_pose = Pose {
            translation: Vec3::ZERO,
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.0; n_torsions - 1],
        };
        let Err(err) = pack_coordinates(&system, &[bad_pose]) else {
            panic!("expected torsion count mismatch error");
        };
        assert_eq!(err.0, 1);
    }
}
