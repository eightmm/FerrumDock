//! Experimental pose-major receptor-grid evaluation and device grid build.
//! Grid samples are type-major [XS type][z][y][x]; coordinates and box bounds
//! are in angstroms.
use crate::{CudaError, FdAtomSiteF32, FdVinaWeightsF32, PairBatchTiming};

/// Analytic scoring profile used on the device (`profile_id` in the C ABI).
///
/// Constants mirror `fd_scoring::profiles` (AutoDock Vina commit
/// `bb64e5e2`); agreement is analytic only, not upstream binary parity.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaScoringProfile {
    Vina = 0,
    Vinardo = 1,
}

/// XS probe radii in angstroms for type IDs `0..19` (C_H .. Met_D).
const XS_RADIUS: [[f32; 19]; 2] = [
    [
        1.9, 1.9, 1.8, 1.8, 1.8, 1.8, 1.7, 1.7, 1.7, 1.7, 2.0, 2.1, 1.5, 1.8, 2.0, 2.2, 2.2, 2.3,
        1.2,
    ],
    [
        2.0, 2.0, 1.7, 1.7, 1.7, 1.7, 1.6, 1.6, 1.6, 1.6, 2.0, 2.1, 1.5, 1.8, 2.0, 2.2, 2.2, 2.3,
        1.2,
    ],
];
/// Bit 0 hydrophobic, bit 1 donor, bit 2 acceptor; identical for both profiles.
const XS_FLAGS: [u32; 19] = [1, 0, 0, 2, 4, 6, 0, 2, 4, 6, 0, 0, 1, 1, 1, 1, 0, 0, 2];

impl CudaScoringProfile {
    /// Pinned term weights with an 8 angstrom center-distance cutoff.
    pub const fn default_weights(self) -> FdVinaWeightsF32 {
        match self {
            Self::Vina => FdVinaWeightsF32 {
                gauss1: -0.035579,
                gauss2: -0.005156,
                repulsion: 0.840245,
                hydrophobic: -0.035069,
                hydrogen_bond: -0.587439,
                cutoff: 8.0,
            },
            Self::Vinardo => FdVinaWeightsF32 {
                gauss1: -0.045,
                gauss2: 0.0,
                repulsion: 0.8,
                hydrophobic: -0.035,
                hydrogen_bond: -0.600,
                cutoff: 8.0,
            },
        }
    }

    /// Profile radius of an XS type ID, or `None` outside `0..19`.
    pub fn xs_radius(self, type_id: u32) -> Option<f32> {
        XS_RADIUS[self as usize].get(type_id as usize).copied()
    }

    /// Feature flags of an XS type ID, or `None` outside `0..19`.
    pub fn xs_flags(type_id: u32) -> Option<u32> {
        XS_FLAGS.get(type_id as usize).copied()
    }

    /// Receptor site record for an XS type at a position, using profile radii.
    pub fn xs_site(self, type_id: u32, position: [f32; 3]) -> Option<FdAtomSiteF32> {
        Some(FdAtomSiteF32 {
            x: position[0],
            y: position[1],
            z: position[2],
            radius: self.xs_radius(type_id)?,
            flags: Self::xs_flags(type_id)?,
            _pad: 0,
        })
    }
}

/// Maximum stored values over all probe types, matching CPU `ReceptorGrid::MAX_VALUES`.
pub const MAX_GRID_VALUES: usize = 1 << 26;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdGridHeaderF32 {
    pub origin_x: f32,
    pub origin_y: f32,
    pub origin_z: f32,
    pub spacing: f32,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub num_types: u32,
    pub box_min_x: f32,
    pub box_min_y: f32,
    pub box_min_z: f32,
    pub box_max_x: f32,
    pub box_max_y: f32,
    pub box_max_z: f32,
    pub penalty_stiffness: f32,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdLigandAtomTemplateF32 {
    pub type_id: u32,
    pub radius: f32,
    pub flags: u32,
    pub _pad: u32,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdIntraPairU32 {
    pub atom_a: u32,
    pub atom_b: u32,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdVec3F32 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub _pad: f32,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdPoseEnergyGradOutF32 {
    pub inter_energy: f32,
    pub intra_energy: f32,
    pub box_penalty: f32,
    pub total_energy: f32,
    pub status: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridKernelMapping {
    ThreadPerPose,
    WarpPerPose,
}
#[derive(Debug, Clone)]
pub struct PoseGridBatchResult {
    pub outputs: Vec<FdPoseEnergyGradOutF32>,
    pub atom_grads: Vec<FdVec3F32>,
    pub timing: PairBatchTiming,
}

#[cfg(all(
    any(all(target_os = "linux", target_pointer_width = "64"), test),
    fd_cuda_nvcc_ptx
))]
pub(crate) const GRID_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/vina_grid_eval.ptx"));
#[cfg(all(
    any(all(target_os = "linux", target_pointer_width = "64"), test),
    not(fd_cuda_nvcc_ptx)
))]
pub(crate) const GRID_PTX: &str = include_str!("../../../kernels/vina_grid_eval.ptx");

fn validate_grid(ordinal: i32, h: FdGridHeaderF32, values: &[f32]) -> Result<(), CudaError> {
    let len = validate_header(ordinal, h)?;
    if len != values.len() || values.iter().any(|v| !v.is_finite()) {
        return Err(CudaError::InvalidInput("invalid receptor grid"));
    }
    Ok(())
}

/// Validate a grid header and return its total value count.
fn validate_header(ordinal: i32, h: FdGridHeaderF32) -> Result<usize, CudaError> {
    let bad = || CudaError::InvalidInput("invalid receptor grid");
    if ordinal < 0
        || h.num_types != 19
        || [h.nx, h.ny, h.nz].iter().any(|&n| n < 2)
        || ![
            h.origin_x,
            h.origin_y,
            h.origin_z,
            h.spacing,
            h.box_min_x,
            h.box_min_y,
            h.box_min_z,
            h.box_max_x,
            h.box_max_y,
            h.box_max_z,
            h.penalty_stiffness,
        ]
        .iter()
        .all(|x| x.is_finite())
        || h.spacing <= 0.0
        || !h.spacing.recip().is_finite()
        || h.penalty_stiffness < 0.0
    {
        return Err(bad());
    }
    let len = [h.nx, h.ny, h.nz, h.num_types]
        .iter()
        .try_fold(1usize, |n, &v| n.checked_mul(v as usize))
        .ok_or_else(bad)?;
    if len.checked_mul(std::mem::size_of::<f32>()).is_none() {
        return Err(bad());
    }
    for (origin, n, min, max) in [
        (h.origin_x, h.nx, h.box_min_x, h.box_max_x),
        (h.origin_y, h.ny, h.box_min_y, h.box_max_y),
        (h.origin_z, h.nz, h.box_min_z, h.box_max_z),
    ] {
        // Use the same rounded FP32 endpoint as the kernel for face ownership.
        let end = h.spacing.mul_add((n - 1) as f32, origin);
        if !end.is_finite() || end <= origin || min < origin || min > max || max > end {
            return Err(bad());
        }
    }
    Ok(len)
}

fn validate_weights(weights: FdVinaWeightsF32) -> Result<(), CudaError> {
    if ![
        weights.gauss1,
        weights.gauss2,
        weights.repulsion,
        weights.hydrophobic,
        weights.hydrogen_bond,
        weights.cutoff,
    ]
    .iter()
    .all(|v| v.is_finite())
        || weights.cutoff <= 0.0
    {
        return Err(CudaError::InvalidInput(
            "weights must be finite and cutoff positive",
        ));
    }
    Ok(())
}

/// Validate inputs of [`crate::CudaSession::build_grid_on_device`] and return the value count.
fn validate_grid_build(
    ordinal: i32,
    h: FdGridHeaderF32,
    receptor_sites: &[FdAtomSiteF32],
    weights: FdVinaWeightsF32,
) -> Result<usize, CudaError> {
    let len = validate_header(ordinal, h)?;
    if len > MAX_GRID_VALUES {
        return Err(CudaError::InvalidInput(
            "grid exceeds the value limit; increase spacing or reduce the search box",
        ));
    }
    if u32::try_from(receptor_sites.len()).is_err()
        || receptor_sites.iter().any(|a| {
            ![a.x, a.y, a.z, a.radius].iter().all(|v| v.is_finite())
                || a.radius <= 0.0
                || a.flags & !7 != 0
                || a._pad != 0
        })
    {
        return Err(CudaError::InvalidInput(
            "receptor sites need finite coordinates, positive radii, flag bits 0..2 and zero padding",
        ));
    }
    validate_weights(weights)?;
    Ok(len)
}

fn validate_batch(
    atoms: &[FdLigandAtomTemplateF32],
    pairs: &[FdIntraPairU32],
    weights: FdVinaWeightsF32,
    coords: &[FdVec3F32],
    num_poses: usize,
) -> Result<(), CudaError> {
    let bad = || CudaError::InvalidInput("invalid grid pose batch");
    let count = atoms.len().checked_mul(num_poses).ok_or_else(bad)?;
    if atoms.is_empty()
        || num_poses == 0
        || u32::try_from(atoms.len()).is_err()
        || u32::try_from(pairs.len()).is_err()
        || u32::try_from(num_poses).is_err()
        || u32::try_from(count).is_err()
        || count != coords.len()
        || count
            .checked_mul(std::mem::size_of::<FdVec3F32>())
            .is_none()
        || atoms.iter().any(|a| {
            a.type_id >= 19
                || !a.radius.is_finite()
                || a.radius <= 0.0
                || a.flags & !7 != 0
                || a._pad != 0
        })
        || pairs.iter().any(|p| {
            p.atom_a == p.atom_b
                || p.atom_a as usize >= atoms.len()
                || p.atom_b as usize >= atoms.len()
        })
        || coords
            .iter()
            .any(|v| v._pad != 0.0 || ![v.x, v.y, v.z].iter().all(|x| x.is_finite()))
        || validate_weights(weights).is_err()
    {
        return Err(bad());
    }
    let mut unique_pairs = std::collections::HashSet::with_capacity(pairs.len());
    for pair in pairs {
        let ordered = (pair.atom_a.min(pair.atom_b), pair.atom_a.max(pair.atom_b));
        if !unique_pairs.insert(ordered) {
            return Err(CudaError::InvalidInput("duplicate intramolecular pair"));
        }
    }
    Ok(())
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub struct GpuReceptorGrid {
    context: std::sync::Arc<crate::CudaContext>,
    module: std::sync::Arc<crate::CudaModule>,
    values: crate::CudaBuffer<f32>,
    header: crate::CudaBuffer<FdGridHeaderF32>,
    host_header: FdGridHeaderF32,
    profile: CudaScoringProfile,
    build_weights: Option<FdVinaWeightsF32>,
    info: crate::CudaDeviceInfo,
}
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl GpuReceptorGrid {
    /// Scoring profile of the grid values. Uploaded grids declare it; device
    /// builds compute with it.
    pub fn profile(&self) -> CudaScoringProfile {
        self.profile
    }
    /// Validated header of the device grid.
    pub fn grid_header(&self) -> FdGridHeaderF32 {
        self.host_header
    }
    /// Weights used by [`crate::CudaSession::build_grid_on_device`]; `None` for uploads.
    pub fn build_weights(&self) -> Option<FdVinaWeightsF32> {
        self.build_weights
    }
    /// Copy the type-major grid values back to the host (synchronous).
    pub fn read_values(&self) -> Result<Vec<f32>, CudaError> {
        let mut values = vec![0.0; self.values.len()];
        self.values.copy_to_slice(&mut values)?;
        Ok(values)
    }
    pub(crate) fn context(&self) -> &std::sync::Arc<crate::CudaContext> {
        &self.context
    }
    pub(crate) fn values(&self) -> &crate::CudaBuffer<f32> {
        &self.values
    }
    pub(crate) fn header(&self) -> &crate::CudaBuffer<FdGridHeaderF32> {
        &self.header
    }
    pub(crate) fn info(&self) -> &crate::CudaDeviceInfo {
        &self.info
    }
}
#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
pub struct GpuReceptorGrid {
    _private: (),
}
#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
impl GpuReceptorGrid {
    pub fn profile(&self) -> CudaScoringProfile {
        CudaScoringProfile::Vina
    }
}
impl GpuReceptorGrid {
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn upload(
        device_ordinal: i32,
        header: FdGridHeaderF32,
        values: &[f32],
    ) -> Result<Self, CudaError> {
        validate_grid(device_ordinal, header, values)?;
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            let session = crate::CudaSession::new(device_ordinal)?;
            session.upload_grid(header, values)
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            Err(CudaError::DriverLibraryUnavailable)
        }
    }
}
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl crate::CudaSession {
    /// Upload a persistent Vina grid sharing this session's context and module.
    pub fn upload_grid(
        &self,
        header: FdGridHeaderF32,
        values: &[f32],
    ) -> Result<GpuReceptorGrid, CudaError> {
        self.upload_grid_with_profile(header, values, CudaScoringProfile::Vina)
    }
    /// Upload a persistent grid whose values were computed with `profile`.
    /// The profile is declared by the caller and cannot be checked here.
    pub fn upload_grid_with_profile(
        &self,
        header: FdGridHeaderF32,
        values: &[f32],
        profile: CudaScoringProfile,
    ) -> Result<GpuReceptorGrid, CudaError> {
        use std::sync::Arc;
        validate_grid(self.info.ordinal, header, values)?;
        let device_values = crate::CudaBuffer::alloc(Arc::clone(&self.context), values.len())?;
        let device_header = crate::CudaBuffer::alloc(Arc::clone(&self.context), 1)?;
        device_values.copy_from_slice(values)?;
        device_header.copy_from_slice(&[header])?;
        Ok(GpuReceptorGrid {
            context: Arc::clone(&self.context),
            module: Arc::clone(&self.grid_module),
            values: device_values,
            header: device_header,
            host_header: header,
            profile,
            build_weights: None,
            info: self.info.clone(),
        })
    }

    /// Build all 19 probe-type grids in device memory with `fd_vina_build_grid_f32`.
    ///
    /// Node `(i, j, k)` lies at `origin + (i, j, k) * spacing`. Each node sums
    /// the profile pair energy over receptor sites with center distance
    /// `< weights.cutoff`, in FP64, and stores the sum once as FP32. A site at
    /// a node contributes its finite `r = 0` energy. Receptor radii and flags
    /// must come from `profile` (see [`CudaScoringProfile::xs_site`]); they are
    /// validated for range, not chemistry. Zero sites give an all-zero grid.
    /// The values are read back once to reject nonfinite output; `dtoh_ms`
    /// reports that check.
    pub fn build_grid_on_device(
        &self,
        header: FdGridHeaderF32,
        receptor_sites: &[FdAtomSiteF32],
        weights: FdVinaWeightsF32,
        profile: CudaScoringProfile,
    ) -> Result<(GpuReceptorGrid, PairBatchTiming), CudaError> {
        use std::{sync::Arc, time::Instant};
        let len = validate_grid_build(self.info.ordinal, header, receptor_sites, weights)?;
        let start = Instant::now();
        let c = &self.context;
        let stream = crate::CudaStream::create(Arc::clone(c))?;
        let function = self.grid_module.function("fd_vina_build_grid_f32")?;
        let sites = crate::CudaBuffer::alloc(Arc::clone(c), receptor_sites.len().max(1))?;
        let values = crate::CudaBuffer::alloc(Arc::clone(c), len)?;
        let device_header = crate::CudaBuffer::alloc(Arc::clone(c), 1)?;
        let transfer = Instant::now();
        if !receptor_sites.is_empty() {
            sites.copy_from_slice(receptor_sites)?;
        }
        device_header.copy_from_slice(&[header])?;
        stream.synchronize()?;
        let htod_ms = transfer.elapsed().as_secs_f64() * 1000.0;
        let begin = crate::CudaEvent::create(Arc::clone(c))?;
        let end = crate::CudaEvent::create(Arc::clone(c))?;
        begin.record(&stream)?;
        function.launch_grid_build(
            &stream,
            &sites,
            receptor_sites.len() as u32,
            header,
            weights,
            profile as u32,
            &values,
        )?;
        if let Err(e) = end.record(&stream).and_then(|()| end.synchronize()) {
            let _ = stream.synchronize();
            return Err(e);
        }
        let kernel_ms = f64::from(begin.elapsed_ms(&end)?);
        let transfer = Instant::now();
        let mut host = vec![0.0f32; len];
        values.copy_to_slice(&mut host)?;
        let dtoh_ms = transfer.elapsed().as_secs_f64() * 1000.0;
        if host.iter().any(|v| !v.is_finite()) {
            return Err(CudaError::InvalidInput("nonfinite device grid value"));
        }
        let grid = GpuReceptorGrid {
            context: Arc::clone(c),
            module: Arc::clone(&self.grid_module),
            values,
            header: device_header,
            host_header: header,
            profile,
            build_weights: Some(weights),
            info: self.info.clone(),
        };
        let timing = PairBatchTiming {
            htod_ms,
            kernel_ms,
            dtoh_ms,
            total_ms: start.elapsed().as_secs_f64() * 1000.0,
            device_name: self.info.name.clone(),
            driver_version: self.info.driver_version,
            compute_capability: (self.info.compute_major, self.info.compute_minor),
            ptx_source: if cfg!(fd_cuda_nvcc_ptx) {
                "nvcc"
            } else {
                "bundled"
            },
        };
        Ok((grid, timing))
    }
}
/// Evaluates pose-major coordinates; gradients are derivatives, not forces.
/// Grid coordinates clamp per axis outside the sample domain, with zero derivative
/// on that axis; endpoints use the interior one-sided slope. The separate box
/// penalty is 0.5 * stiffness * squared excess. Coincident intra pairs are
/// skipped and set status 1 while retaining other contributions. Intra pairs
/// use Vina equations only, so a non-Vina grid is rejected.
pub fn evaluate_poses_grid_gpu(
    grid: &GpuReceptorGrid,
    atoms: &[FdLigandAtomTemplateF32],
    intra_pairs: &[FdIntraPairU32],
    weights: FdVinaWeightsF32,
    pose_coords: &[FdVec3F32],
    num_poses: usize,
    mapping: GridKernelMapping,
) -> Result<PoseGridBatchResult, CudaError> {
    validate_batch(atoms, intra_pairs, weights, pose_coords, num_poses)?;
    if grid.profile() != CudaScoringProfile::Vina {
        return Err(CudaError::InvalidInput(
            "pose grid evaluation supports only Vina intramolecular terms",
        ));
    }
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        evaluate(
            grid,
            atoms,
            intra_pairs,
            weights,
            pose_coords,
            num_poses,
            mapping,
        )
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (grid, mapping);
        Err(CudaError::DriverLibraryUnavailable)
    }
}
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn evaluate(
    grid: &GpuReceptorGrid,
    atoms: &[FdLigandAtomTemplateF32],
    pairs: &[FdIntraPairU32],
    weights: FdVinaWeightsF32,
    coords: &[FdVec3F32],
    num_poses: usize,
    mapping: GridKernelMapping,
) -> Result<PoseGridBatchResult, CudaError> {
    use std::{sync::Arc, time::Instant};
    let start = Instant::now();
    let c = &grid.context;
    let stream = crate::CudaStream::create(Arc::clone(c))?;
    let function = grid.module.function(match mapping {
        GridKernelMapping::ThreadPerPose => "fd_vina_grid_pose_thread_f32",
        GridKernelMapping::WarpPerPose => "fd_vina_grid_pose_warp_f32",
    })?;
    let a = crate::CudaBuffer::alloc(Arc::clone(c), atoms.len())?;
    let p = crate::CudaBuffer::alloc(Arc::clone(c), pairs.len().max(1))?;
    let w = crate::CudaBuffer::alloc(Arc::clone(c), 1)?;
    let x = crate::CudaBuffer::alloc(Arc::clone(c), coords.len())?;
    let out = crate::CudaBuffer::alloc(Arc::clone(c), num_poses)?;
    let grad = crate::CudaBuffer::alloc(Arc::clone(c), coords.len())?;
    let transfer = Instant::now();
    a.copy_from_slice(atoms)?;
    if !pairs.is_empty() {
        p.copy_from_slice(pairs)?;
    }
    w.copy_from_slice(&[weights])?;
    x.copy_from_slice(coords)?;
    stream.synchronize()?;
    let htod_ms = transfer.elapsed().as_secs_f64() * 1000.0;
    let begin = crate::CudaEvent::create(Arc::clone(c))?;
    let end = crate::CudaEvent::create(Arc::clone(c))?;
    begin.record(&stream)?;
    function.launch_grid(
        &stream,
        &grid.values,
        &grid.header,
        &a,
        &p,
        &w,
        &x,
        &out,
        &grad,
        atoms.len() as u32,
        pairs.len() as u32,
        num_poses as u32,
        mapping,
    )?;
    if let Err(e) = end.record(&stream).and_then(|()| end.synchronize()) {
        let _ = stream.synchronize();
        return Err(e);
    }
    let kernel_ms = f64::from(begin.elapsed_ms(&end)?);
    let mut outputs = vec![FdPoseEnergyGradOutF32::default(); num_poses];
    let mut atom_grads = vec![FdVec3F32::default(); coords.len()];
    let transfer = Instant::now();
    out.copy_to_slice(&mut outputs)?;
    grad.copy_to_slice(&mut atom_grads)?;
    let dtoh_ms = transfer.elapsed().as_secs_f64() * 1000.0;
    if outputs.iter().any(|o| {
        o.status > 1
            || ![
                o.inter_energy,
                o.intra_energy,
                o.box_penalty,
                o.total_energy,
            ]
            .iter()
            .all(|v| v.is_finite())
    }) || atom_grads
        .iter()
        .any(|v| ![v.x, v.y, v.z, v._pad].iter().all(|x| x.is_finite()))
    {
        return Err(CudaError::InvalidInput("nonfinite grid output"));
    }
    Ok(PoseGridBatchResult {
        outputs,
        atom_grads,
        timing: PairBatchTiming {
            htod_ms,
            kernel_ms,
            dtoh_ms,
            total_ms: start.elapsed().as_secs_f64() * 1000.0,
            device_name: grid.info.name.clone(),
            driver_version: grid.info.driver_version,
            compute_capability: (grid.info.compute_major, grid.info.compute_minor),
            ptx_source: if cfg!(fd_cuda_nvcc_ptx) {
                "nvcc"
            } else {
                "bundled"
            },
        },
    })
}

/// FP64 test reference for one Vina/Vinardo pair at surface distance `d`.
/// Returns `(energy, d energy / d d)`; mirrors `fd_scoring::pair_terms` and the
/// kernel `pair_energy_f64`. No cutoff is applied here.
#[cfg(test)]
pub(crate) fn cpu_pair_energy_deriv_f64(
    profile: CudaScoringProfile,
    d: f64,
    fa: u32,
    fb: u32,
    w: &FdVinaWeightsF32,
) -> (f64, f64) {
    let hydrophobic = fa & fb & 1 != 0;
    let hbond = (fa & 2 != 0 && fb & 4 != 0) || (fb & 2 != 0 && fa & 4 != 0);
    let (g1_width, hyd, hb) = match profile {
        CudaScoringProfile::Vina => (0.5, (0.5, 1.5), (-0.7, 0.0)),
        CudaScoringProfile::Vinardo => (0.8, (0.0, 2.5), (-0.6, 0.0)),
    };
    let ramp = |x: f64, (full, zero): (f64, f64)| -> (f64, f64) {
        if x <= full {
            (1.0, 0.0)
        } else if x >= zero {
            (0.0, 0.0)
        } else {
            ((zero - x) / (zero - full), -1.0 / (zero - full))
        }
    };
    let x1 = d / g1_width;
    let g1 = (-x1 * x1).exp();
    let mut e = f64::from(w.gauss1) * g1;
    let mut de = f64::from(w.gauss1) * g1 * (-2.0 * d / (g1_width * g1_width));
    if profile == CudaScoringProfile::Vina {
        let x2 = (d - 3.0) / 2.0;
        let g2 = (-x2 * x2).exp();
        e += f64::from(w.gauss2) * g2;
        de += f64::from(w.gauss2) * g2 * (-0.5 * (d - 3.0));
    }
    if d < 0.0 {
        e += f64::from(w.repulsion) * d * d;
        de += f64::from(w.repulsion) * 2.0 * d;
    }
    if hydrophobic {
        let (v, dv) = ramp(d, hyd);
        e += f64::from(w.hydrophobic) * v;
        de += f64::from(w.hydrophobic) * dv;
    }
    if hbond {
        let (v, dv) = ramp(d, hb);
        e += f64::from(w.hydrogen_bond) * v;
        de += f64::from(w.hydrogen_bond) * dv;
    }
    (e, de)
}

/// FP64 test reference for `fd_vina_build_grid_f32`, structured like
/// `fd_scoring::ReceptorGrid::build`: node `origin + i * spacing`, receptor
/// sites with `r < cutoff`, probe radii from the CPU XS table in exact decimal.
#[cfg(test)]
pub(crate) fn cpu_build_grid_f64(
    profile: CudaScoringProfile,
    h: &FdGridHeaderF32,
    sites: &[FdAtomSiteF32],
    w: &FdVinaWeightsF32,
) -> Vec<f64> {
    const RADIUS_F64: [[f64; 19]; 2] = [
        [
            1.9, 1.9, 1.8, 1.8, 1.8, 1.8, 1.7, 1.7, 1.7, 1.7, 2.0, 2.1, 1.5, 1.8, 2.0, 2.2, 2.2,
            2.3, 1.2,
        ],
        [
            2.0, 2.0, 1.7, 1.7, 1.7, 1.7, 1.6, 1.6, 1.6, 1.6, 2.0, 2.1, 1.5, 1.8, 2.0, 2.2, 2.2,
            2.3, 1.2,
        ],
    ];
    let (nx, ny, nz) = (h.nx as usize, h.ny as usize, h.nz as usize);
    let nodes = nx * ny * nz;
    let spacing = f64::from(h.spacing);
    let cutoff = f64::from(w.cutoff);
    let mut out = vec![0.0f64; h.num_types as usize * nodes];
    for k in 0..nz {
        let pz = f64::from(h.origin_z) + k as f64 * spacing;
        for j in 0..ny {
            let py = f64::from(h.origin_y) + j as f64 * spacing;
            for i in 0..nx {
                let px = f64::from(h.origin_x) + i as f64 * spacing;
                let node = (k * ny + j) * nx + i;
                for site in sites {
                    let (dx, dy, dz) = (
                        px - f64::from(site.x),
                        py - f64::from(site.y),
                        pz - f64::from(site.z),
                    );
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    if r >= cutoff {
                        continue;
                    }
                    for t in 0..h.num_types as usize {
                        let d = r - RADIUS_F64[profile as usize][t] - f64::from(site.radius);
                        out[t * nodes + node] +=
                            cpu_pair_energy_deriv_f64(profile, d, XS_FLAGS[t], site.flags, w).0;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};
    fn header() -> FdGridHeaderF32 {
        FdGridHeaderF32 {
            origin_x: 0.0,
            origin_y: 0.0,
            origin_z: 0.0,
            spacing: 1.0,
            nx: 2,
            ny: 2,
            nz: 2,
            num_types: 19,
            box_min_x: 0.0,
            box_min_y: 0.0,
            box_min_z: 0.0,
            box_max_x: 1.0,
            box_max_y: 1.0,
            box_max_z: 1.0,
            penalty_stiffness: 1.0,
        }
    }
    #[test]
    fn abi_layouts() {
        assert_eq!(
            (size_of::<FdGridHeaderF32>(), align_of::<FdGridHeaderF32>()),
            (60, 4)
        );
        assert_eq!(
            [
                offset_of!(FdGridHeaderF32, origin_x),
                offset_of!(FdGridHeaderF32, origin_y),
                offset_of!(FdGridHeaderF32, origin_z),
                offset_of!(FdGridHeaderF32, spacing),
                offset_of!(FdGridHeaderF32, nx),
                offset_of!(FdGridHeaderF32, ny),
                offset_of!(FdGridHeaderF32, nz),
                offset_of!(FdGridHeaderF32, num_types),
                offset_of!(FdGridHeaderF32, box_min_x),
                offset_of!(FdGridHeaderF32, box_min_y),
                offset_of!(FdGridHeaderF32, box_min_z),
                offset_of!(FdGridHeaderF32, box_max_x),
                offset_of!(FdGridHeaderF32, box_max_y),
                offset_of!(FdGridHeaderF32, box_max_z),
                offset_of!(FdGridHeaderF32, penalty_stiffness)
            ],
            [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56]
        );
        assert_eq!(
            (
                size_of::<FdLigandAtomTemplateF32>(),
                align_of::<FdLigandAtomTemplateF32>()
            ),
            (16, 4)
        );
        assert_eq!(
            [
                offset_of!(FdLigandAtomTemplateF32, type_id),
                offset_of!(FdLigandAtomTemplateF32, radius),
                offset_of!(FdLigandAtomTemplateF32, flags),
                offset_of!(FdLigandAtomTemplateF32, _pad)
            ],
            [0, 4, 8, 12]
        );
        assert_eq!(
            (size_of::<FdIntraPairU32>(), align_of::<FdIntraPairU32>()),
            (8, 4)
        );
        assert_eq!(
            [
                offset_of!(FdIntraPairU32, atom_a),
                offset_of!(FdIntraPairU32, atom_b)
            ],
            [0, 4]
        );
        assert_eq!((size_of::<FdVec3F32>(), align_of::<FdVec3F32>()), (16, 4));
        assert_eq!(
            [
                offset_of!(FdVec3F32, x),
                offset_of!(FdVec3F32, y),
                offset_of!(FdVec3F32, z),
                offset_of!(FdVec3F32, _pad)
            ],
            [0, 4, 8, 12]
        );
        assert_eq!(
            (
                size_of::<FdPoseEnergyGradOutF32>(),
                align_of::<FdPoseEnergyGradOutF32>()
            ),
            (20, 4)
        );
        assert_eq!(
            [
                offset_of!(FdPoseEnergyGradOutF32, inter_energy),
                offset_of!(FdPoseEnergyGradOutF32, intra_energy),
                offset_of!(FdPoseEnergyGradOutF32, box_penalty),
                offset_of!(FdPoseEnergyGradOutF32, total_energy),
                offset_of!(FdPoseEnergyGradOutF32, status)
            ],
            [0, 4, 8, 12, 16]
        );
    }
    #[test]
    fn invalid_inputs_are_rejected_before_driver() {
        let values = vec![0.0; 19 * 8];
        let h = header();
        assert!(validate_grid(0, h, &values).is_ok());
        let rounded_face = FdGridHeaderF32 {
            nx: 4,
            spacing: 0.1,
            box_max_x: 0.3,
            box_max_y: 0.1,
            box_max_z: 0.1,
            ..h
        };
        assert!(validate_grid(0, rounded_face, &[0.0; 19 * 16]).is_ok());
        for bad in [
            FdGridHeaderF32 { spacing: 0.0, ..h },
            FdGridHeaderF32 { nx: 1, ..h },
            FdGridHeaderF32 { num_types: 18, ..h },
            FdGridHeaderF32 {
                box_max_x: 2.0,
                ..h
            },
            FdGridHeaderF32 {
                penalty_stiffness: -1.0,
                ..h
            },
        ] {
            assert!(matches!(
                GpuReceptorGrid::upload(0, bad, &values),
                Err(CudaError::InvalidInput(_))
            ));
        }
        assert!(matches!(
            GpuReceptorGrid::upload(-1, h, &values),
            Err(CudaError::InvalidInput(_))
        ));
        assert!(validate_grid(0, h, &values[..1]).is_err());
        let atom = FdLigandAtomTemplateF32 {
            type_id: 0,
            radius: 1.0,
            flags: 0,
            _pad: 0,
        };
        let w = FdVinaWeightsF32 {
            cutoff: 8.0,
            ..Default::default()
        };
        let coords = [FdVec3F32::default()];
        assert!(validate_batch(&[atom], &[], w, &coords, 1).is_ok());
        assert!(validate_batch(
            &[FdLigandAtomTemplateF32 {
                type_id: 19,
                ..atom
            }],
            &[],
            w,
            &coords,
            1
        )
        .is_err());
        assert!(validate_batch(
            &[FdLigandAtomTemplateF32 { flags: 8, ..atom }],
            &[],
            w,
            &coords,
            1
        )
        .is_err());
        assert!(validate_batch(
            &[atom],
            &[FdIntraPairU32 {
                atom_a: 0,
                atom_b: 0
            }],
            w,
            &coords,
            1
        )
        .is_err());
        assert!(validate_batch(&[atom], &[], w, &coords, 2).is_err());
        assert!(validate_batch(
            &[atom, atom],
            &[
                FdIntraPairU32 {
                    atom_a: 0,
                    atom_b: 1
                },
                FdIntraPairU32 {
                    atom_a: 1,
                    atom_b: 0
                },
            ],
            w,
            &[coords[0]; 2],
            1,
        )
        .is_err());
        assert!(validate_batch(
            &[atom],
            &[],
            w,
            &[FdVec3F32 {
                x: f32::NAN,
                ..coords[0]
            }],
            1
        )
        .is_err());
    }
    #[test]
    fn ptx_has_both_entries() {
        assert!(GRID_PTX.contains(".entry fd_vina_grid_pose_thread_f32"));
        assert!(GRID_PTX.contains(".entry fd_vina_grid_pose_warp_f32"));
        assert!(GRID_PTX.contains(".entry fd_vina_build_grid_f32("));
        assert!(GRID_PTX.contains(".target sm_75"));
    }

    #[test]
    fn profile_tables_and_weights_match_brief_and_cpu() {
        let vina = CudaScoringProfile::Vina.default_weights();
        assert_eq!(
            [
                vina.gauss1,
                vina.gauss2,
                vina.repulsion,
                vina.hydrophobic,
                vina.hydrogen_bond,
                vina.cutoff
            ],
            [-0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 8.0]
        );
        let vinardo = CudaScoringProfile::Vinardo.default_weights();
        assert_eq!(
            [
                vinardo.gauss1,
                vinardo.gauss2,
                vinardo.repulsion,
                vinardo.hydrophobic,
                vinardo.hydrogen_bond,
                vinardo.cutoff
            ],
            [-0.045, 0.0, 0.8, -0.035, -0.600, 8.0]
        );
        let hydrophobic: Vec<u32> = (0..19).filter(|&t| XS_FLAGS[t as usize] & 1 != 0).collect();
        let donor: Vec<u32> = (0..19).filter(|&t| XS_FLAGS[t as usize] & 2 != 0).collect();
        let acceptor: Vec<u32> = (0..19).filter(|&t| XS_FLAGS[t as usize] & 4 != 0).collect();
        assert_eq!(hydrophobic, [0, 12, 13, 14, 15]);
        assert_eq!(donor, [3, 5, 7, 9, 18]);
        assert_eq!(acceptor, [4, 5, 8, 9]);
        // fd-scoring XS_PROBE_PARAMETERS / ScorerProfile::radius_angstrom: Si 2.2, At 2.3.
        for p in [CudaScoringProfile::Vina, CudaScoringProfile::Vinardo] {
            assert_eq!(p.xs_radius(16), Some(2.2));
            assert_eq!(p.xs_radius(17), Some(2.3));
            assert_eq!(p.xs_radius(19), None);
        }
        assert_eq!(CudaScoringProfile::Vina.xs_radius(0), Some(1.9));
        assert_eq!(CudaScoringProfile::Vinardo.xs_radius(0), Some(2.0));
        assert_eq!(CudaScoringProfile::Vinardo.xs_radius(6), Some(1.6));
        let site = CudaScoringProfile::Vinardo
            .xs_site(9, [1.0, 2.0, 3.0])
            .unwrap();
        assert_eq!((site.radius, site.flags, site._pad), (1.6, 6, 0));
        assert!(CudaScoringProfile::Vina.xs_site(19, [0.0; 3]).is_none());
    }

    #[test]
    fn cpu_pair_reference_derivative_matches_finite_differences() {
        for profile in [CudaScoringProfile::Vina, CudaScoringProfile::Vinardo] {
            let w = profile.default_weights();
            for (fa, fb) in [(1, 1), (2, 4), (6, 6), (0, 0)] {
                for i in 0..200 {
                    let d = -2.0 + 0.0371 * f64::from(i);
                    let h = 1e-7;
                    let near_knot = [-0.7, -0.6, 0.0, 0.5, 1.5, 2.5]
                        .iter()
                        .any(|k| (d - k).abs() < 2.0 * h);
                    if near_knot {
                        continue;
                    }
                    let (_, de) = cpu_pair_energy_deriv_f64(profile, d, fa, fb, &w);
                    let fd = (cpu_pair_energy_deriv_f64(profile, d + h, fa, fb, &w).0
                        - cpu_pair_energy_deriv_f64(profile, d - h, fa, fb, &w).0)
                        / (2.0 * h);
                    assert!((fd - de).abs() < 1e-6, "{profile:?} d {d}: {de} vs {fd}");
                }
            }
            // Ramp end points of each profile.
            let hyd = |d| {
                cpu_pair_energy_deriv_f64(profile, d, 1, 1, &w).0
                    - cpu_pair_energy_deriv_f64(profile, d, 0, 0, &w).0
            };
            let (full, zero) = match profile {
                CudaScoringProfile::Vina => (0.5, 1.5),
                CudaScoringProfile::Vinardo => (0.0, 2.5),
            };
            assert!((hyd(full) - f64::from(w.hydrophobic)).abs() < 1e-12);
            assert_eq!(hyd(zero), 0.0);
        }
    }

    #[test]
    fn grid_build_inputs_are_validated() {
        let w = CudaScoringProfile::Vina.default_weights();
        let site = CudaScoringProfile::Vina.xs_site(0, [0.5; 3]).unwrap();
        assert_eq!(
            validate_grid_build(0, header(), &[site], w).unwrap(),
            19 * 8
        );
        assert_eq!(validate_grid_build(0, header(), &[], w).unwrap(), 19 * 8);
        for bad in [
            FdAtomSiteF32 {
                x: f32::NAN,
                ..site
            },
            FdAtomSiteF32 {
                radius: 0.0,
                ..site
            },
            FdAtomSiteF32 {
                radius: -1.0,
                ..site
            },
            FdAtomSiteF32 { flags: 8, ..site },
            FdAtomSiteF32 { _pad: 1, ..site },
        ] {
            assert!(validate_grid_build(0, header(), &[bad], w).is_err());
        }
        let huge = FdGridHeaderF32 {
            nx: 1024,
            ny: 1024,
            nz: 4,
            box_max_x: 1023.0,
            box_max_y: 1023.0,
            box_max_z: 3.0,
            ..header()
        };
        assert!(validate_grid_build(0, huge, &[site], w).is_err());
        let nan_header = FdGridHeaderF32 {
            origin_x: f32::NAN,
            ..header()
        };
        assert!(validate_grid_build(0, nan_header, &[site], w).is_err());
        let bad_weights = FdVinaWeightsF32 { cutoff: 0.0, ..w };
        assert!(validate_grid_build(0, header(), &[site], bad_weights).is_err());
    }

    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_grid_build_matches_cpu_fp64_vina_and_vinardo() {
        use std::time::Instant;
        let session = crate::CudaSession::new(0).unwrap();
        let info = &session.info;
        eprintln!(
            "device {} cc {}.{} driver {}",
            info.name, info.compute_major, info.compute_minor, info.driver_version
        );
        // Tolerance: |GPU FP32 - CPU FP64| <= 1e-4 kcal/mol, widened only by
        // half an FP32 ulp of the node value (single final rounding).
        let check = |name: &str,
                     h: FdGridHeaderF32,
                     sites: &[FdAtomSiteF32],
                     profile: CudaScoringProfile| {
            let w = profile.default_weights();
            let (grid, timing) = session.build_grid_on_device(h, sites, w, profile).unwrap();
            assert_eq!(grid.profile(), profile);
            assert_eq!(grid.build_weights(), Some(w));
            let gpu = grid.read_values().unwrap();
            let start = Instant::now();
            let cpu = cpu_build_grid_f64(profile, &h, sites, &w);
            let cpu_ms = start.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(gpu.len(), cpu.len());
            let (mut max_abs, mut max_excess, mut max_value) = (0.0f64, 0.0f64, 0.0f64);
            for (g, c) in gpu.iter().zip(&cpu) {
                let err = (f64::from(*g) - c).abs();
                let half_ulp = 0.5 * f64::from(f32::EPSILON) * c.abs();
                max_abs = max_abs.max(err);
                max_excess = max_excess.max(err - half_ulp);
                max_value = max_value.max(c.abs());
            }
            eprintln!(
                "{name}/{profile:?}: {} sites, {} values, max|GPU-CPU| {max_abs:.3e} \
                 (minus half-ulp {max_excess:.3e}), max|E| {max_value:.3e}; GPU build kernel \
                 {:.3} ms (HtoD {:.3} ms, total {:.3} ms) vs unoptimized test CPU FP64 \
                 {cpu_ms:.1} ms",
                sites.len(),
                gpu.len(),
                timing.kernel_ms,
                timing.htod_ms,
                timing.total_ms
            );
            assert!(max_excess <= 1e-4, "{name}/{profile:?}: {max_excess}");
            grid
        };

        // Synthetic: every XS type, one site exactly on a node (r = 0), one at
        // 7.999 A from a node and sites beyond the box.
        let h = FdGridHeaderF32 {
            origin_x: -5.0,
            origin_y: -4.5,
            origin_z: -4.0,
            spacing: 0.375,
            nx: 27,
            ny: 25,
            nz: 23,
            box_min_x: -5.0,
            box_min_y: -4.5,
            box_min_z: -4.0,
            box_max_x: 4.75,
            box_max_y: 4.5,
            box_max_z: 4.25,
            ..header()
        };
        for profile in [CudaScoringProfile::Vina, CudaScoringProfile::Vinardo] {
            let mut sites: Vec<FdAtomSiteF32> = (0..57u32)
                .map(|i| {
                    let s = i as f32;
                    let pos = [
                        6.5 * (s * 0.71).sin(),
                        6.0 * (s * 1.13).cos(),
                        5.5 * (s * 0.37).sin(),
                    ];
                    profile.xs_site(i % 19, pos).unwrap()
                })
                .collect();
            sites.push(
                profile
                    .xs_site(5, [-5.0 + 0.375 * 3.0, -4.5, -4.0])
                    .unwrap(),
            );
            sites.push(profile.xs_site(0, [-5.0 + 7.999, -4.5, -4.0]).unwrap());
            check("synthetic", h, &sites, profile);
            let empty = check("synthetic-empty", h, &[], profile);
            assert!(empty.read_values().unwrap().iter().all(|v| *v == 0.0));
        }
        // Vina grids still drive the pose kernels; Vinardo grids are rejected there.
        let vinardo = session
            .build_grid_on_device(
                h,
                &[CudaScoringProfile::Vinardo.xs_site(0, [0.0; 3]).unwrap()],
                CudaScoringProfile::Vinardo.default_weights(),
                CudaScoringProfile::Vinardo,
            )
            .unwrap()
            .0;
        let atom = FdLigandAtomTemplateF32 {
            type_id: 0,
            radius: 1.9,
            flags: 1,
            _pad: 0,
        };
        let coords = [FdVec3F32 {
            x: 0.1,
            y: 0.2,
            z: 0.3,
            _pad: 0.0,
        }];
        assert!(evaluate_poses_grid_gpu(
            &vinardo,
            &[atom],
            &[],
            CudaScoringProfile::Vinardo.default_weights(),
            &coords,
            1,
            GridKernelMapping::ThreadPerPose,
        )
        .is_err());

        // Real receptors (3PTB 20 A box; 10GS 20.3 x 20 x 20 A box), spacing 0.5 A.
        let fixtures = [
            (
                "3ptb",
                [
                    include_str!("../../../fixtures/pdb_complexes/3ptb/receptor.fdmol"),
                    include_str!("../../../fixtures/pdb_complexes/3ptb/receptor.pdbqt"),
                    include_str!("../../../fixtures/pdb_complexes/3ptb/ligand.fdmol"),
                    include_str!("../../../fixtures/pdb_complexes/3ptb/ligand.pdbqt"),
                ],
                [-1.8555, 14.366, 16.748],
                [20.0, 20.0, 20.0],
            ),
            (
                "10gs",
                [
                    include_str!("../../../fixtures/pdb_complexes/10gs/receptor.fdmol"),
                    include_str!("../../../fixtures/pdb_complexes/10gs/receptor.pdbqt"),
                    include_str!("../../../fixtures/pdb_complexes/10gs/ligand.fdmol"),
                    include_str!("../../../fixtures/pdb_complexes/10gs/ligand.pdbqt"),
                ],
                [10.414, 6.174, 27.5935],
                [20.328, 20.0, 20.0],
            ),
        ];
        for (name, files, center, size) in fixtures {
            for profile in [CudaScoringProfile::Vina, CudaScoringProfile::Vinardo] {
                let c = crate::local_opt::tests::load_fixture_complex(
                    profile, files[0], files[1], files[2], files[3], center, size, 0.5,
                );
                check(name, c.header, &c.receptor_sites, profile);
            }
        }
    }
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_grid_mappings_match_fp64_reference() {
        let h = FdGridHeaderF32 {
            spacing: 0.5,
            nx: 3,
            nz: 4,
            box_max_x: 1.0,
            box_max_y: 0.5,
            box_max_z: 1.5,
            ..header()
        };
        let mut values = Vec::new();
        for t in 0..h.num_types {
            for z in 0..h.nz {
                for y in 0..h.ny {
                    for x in 0..h.nx {
                        values.push(
                            t as f32 * 0.1
                                + (x * x) as f32 * 0.2
                                + y as f32 * 0.3
                                + z as f32 * 0.4
                                + (x * y * z) as f32 * 0.5,
                        );
                    }
                }
            }
        }
        let grid = GpuReceptorGrid::upload(0, h, &values).unwrap();
        let atoms: Vec<_> = (0..6)
            .map(|i| FdLigandAtomTemplateF32 {
                type_id: i * 3,
                radius: 1.0,
                flags: if i < 2 { 1 } else { 0 },
                _pad: 0,
            })
            .collect();
        let pairs = [
            FdIntraPairU32 {
                atom_a: 0,
                atom_b: 1,
            },
            FdIntraPairU32 {
                atom_a: 1,
                atom_b: 2,
            },
        ];
        let weights = FdVinaWeightsF32 {
            gauss1: -0.035579,
            gauss2: -0.005156,
            repulsion: 0.840245,
            hydrophobic: -0.035069,
            hydrogen_bond: -0.587439,
            cutoff: 8.0,
        };
        let mut coords = Vec::new();
        for pose in 0..129 {
            for atom in 0..6 {
                let x = match pose % 4 {
                    0 => 1.25,
                    1 => 0.0,
                    2 => 2.0,
                    _ => 2.25,
                };
                coords.push(FdVec3F32 {
                    x: x * h.spacing,
                    y: if pose % 4 == 0 && atom < 2 {
                        0.25
                    } else {
                        atom as f32 * 0.05
                    },
                    z: 0.7,
                    _pad: 0.0,
                });
            }
        }
        for mapping in [
            GridKernelMapping::ThreadPerPose,
            GridKernelMapping::WarpPerPose,
        ] {
            evaluate_poses_grid_gpu(&grid, &atoms, &pairs, weights, &coords, 129, mapping).unwrap();
            let result =
                evaluate_poses_grid_gpu(&grid, &atoms, &pairs, weights, &coords, 129, mapping)
                    .unwrap();
            let mut max_error = 0.0f64;
            for pose in 0..129 {
                let mut inter = 0.0f64;
                let mut penalty = 0.0f64;
                let mut intra = 0.0f64;
                let mut status = 0;
                let mut pair_grad = [[0.0f64; 3]; 6];
                for pair in pairs {
                    let site = |i: usize| {
                        let c = coords[pose * 6 + i];
                        crate::FdAtomSiteF32 {
                            x: c.x,
                            y: c.y,
                            z: c.z,
                            radius: atoms[i].radius,
                            flags: atoms[i].flags,
                            _pad: 0,
                        }
                    };
                    let a = pair.atom_a as usize;
                    let b = pair.atom_b as usize;
                    let (e, g, pair_status) =
                        crate::batch_tests::reference(site(a), site(b), weights);
                    intra += e;
                    status |= pair_status;
                    for (k, value) in g.into_iter().enumerate() {
                        pair_grad[a][k] += value;
                        pair_grad[b][k] -= value;
                    }
                }
                for atom in 0..6 {
                    let c = coords[pose * 6 + atom];
                    let xyz = [f64::from(c.x), f64::from(c.y), f64::from(c.z)];
                    let spacing = f64::from(h.spacing);
                    let dims = [h.nx as usize, h.ny as usize, h.nz as usize];
                    let u: [f64; 3] = std::array::from_fn(|axis| {
                        (xyz[axis] / spacing).clamp(0.0, (dims[axis] - 1) as f64)
                    });
                    let cell = std::array::from_fn::<_, 3, _>(|axis| {
                        (u[axis].floor() as usize).min(dims[axis] - 2)
                    });
                    let t = std::array::from_fn::<_, 3, _>(|axis| u[axis] - cell[axis] as f64);
                    let excess =
                        std::array::from_fn::<_, 3, _>(|axis| xyz[axis] - spacing * u[axis]);
                    penalty += 0.5 * excess.iter().map(|e| e * e).sum::<f64>();
                    // Use the stored FP32 corners as inputs to an FP64 interpolant.
                    let mut e = 0.0;
                    let mut dg = [0.0; 3];
                    for z in 0..2 {
                        for y in 0..2 {
                            for x in 0..2 {
                                let bits = [x, y, z];
                                let type_id = atoms[atom].type_id as usize;
                                let grid_z = type_id * dims[2] + cell[2] + z;
                                let grid_y = grid_z * dims[1] + cell[1] + y;
                                let corner = f64::from(values[grid_y * dims[0] + cell[0] + x]);
                                let b = [
                                    if x == 0 { 1.0 - t[0] } else { t[0] },
                                    if y == 0 { 1.0 - t[1] } else { t[1] },
                                    if z == 0 { 1.0 - t[2] } else { t[2] },
                                ];
                                e += corner * b[0] * b[1] * b[2];
                                for axis in 0..3 {
                                    if (0.0..=spacing * (dims[axis] - 1) as f64)
                                        .contains(&xyz[axis])
                                    {
                                        dg[axis] += corner
                                            * if bits[axis] == 0 { -1.0 } else { 1.0 }
                                            * b[(axis + 1) % 3]
                                            * b[(axis + 2) % 3];
                                    }
                                }
                            }
                        }
                    }
                    inter += e;
                    let g = result.atom_grads[pose * 6 + atom];
                    for axis in 0..3 {
                        let expected = dg[axis] / spacing + excess[axis] + pair_grad[atom][axis];
                        let error = (f64::from([g.x, g.y, g.z][axis]) - expected).abs();
                        max_error = max_error.max(error);
                        assert!(
                            error < 1e-4,
                            "{mapping:?} pose {pose}, atom {atom}, axis {axis}: error {error}"
                        );
                    }
                }
                let out = result.outputs[pose];
                assert_eq!(out.status, status);
                for (actual, expected) in [
                    (out.inter_energy, inter),
                    (out.intra_energy, intra),
                    (out.box_penalty, penalty),
                    (out.total_energy, inter + intra + penalty),
                ] {
                    let error = (f64::from(actual) - expected).abs();
                    max_error = max_error.max(error);
                    assert!(
                        error < 1e-4,
                        "{mapping:?} pose {pose}: {actual} vs {expected}"
                    );
                }
            }
            eprintln!(
                "{mapping:?}: max FP64 error {max_error:.3e}, {:?}",
                result.timing
            );
        }
    }
}
