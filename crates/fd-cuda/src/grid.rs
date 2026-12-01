//! Experimental pose-major receptor-grid evaluation. Grid samples are type-major
//! [XS type][z][y][x]; coordinates and box bounds are in angstroms.
use crate::{CudaError, FdVinaWeightsF32, PairBatchTiming};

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
    if len.checked_mul(std::mem::size_of::<f32>()).is_none()
        || len != values.len()
        || values.iter().any(|v| !v.is_finite())
    {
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
    Ok(())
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
        || ![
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
    info: crate::CudaDeviceInfo,
}
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl GpuReceptorGrid {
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
    /// Upload a persistent grid sharing this session's context and module.
    pub fn upload_grid(
        &self,
        header: FdGridHeaderF32,
        values: &[f32],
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
            info: self.info.clone(),
        })
    }
}
/// Evaluates pose-major coordinates; gradients are derivatives, not forces.
/// Grid coordinates clamp per axis outside the sample domain, with zero derivative
/// on that axis; endpoints use the interior one-sided slope. The separate box
/// penalty is 0.5 * stiffness * squared excess. Coincident intra pairs are
/// skipped and set status 1 while retaining other contributions.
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
