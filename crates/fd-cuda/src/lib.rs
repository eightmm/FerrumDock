//! Experimental CUDA backend boundary and host wrappers.
//!
//! Provides dynamically loaded CUDA Driver API access (`libcuda.so.1` on
//! 64-bit Linux) for pair evaluation, device receptor-grid construction (Vina
//! and Vinardo), pose grid evaluation, and batched `opt00`..`opt03` local
//! optimization. [`status`] and [`require_backend`] report build-time backend
//! capability without probing hardware; runtime device access is explicit via
//! [`probe_cuda_devices`] or [`CudaSession::new`] and never silently falls back
//! to CPU.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod driver;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub mod vina127;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[path = "../../../device/fd-cuda-kernels/src/vina127_abi.rs"]
mod vina127_abi;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use driver::CudaContext;
pub use driver::{probe_cuda_devices, CudaDeviceInfo, CudaError, CudaLaunchLimits, CudaMemoryInfo};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) use driver::{
    CudaBuffer, CudaDriver, CudaEvent, CudaFunction, CudaHostPinned, CudaStream,
};

/// Minimum compute capability targeted by the bundled PTX.
pub const BUNDLED_MIN_CC: (i32, i32) = (7, 5);
pub const BUNDLED_PTX_VERSION: &str = "7.0";

pub(crate) const RUST_BUNDLED_PTX: &str =
    include_str!("../../../kernels/rust-ptx/fd_cuda_kernels.ptx");
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const RUST_PTX_SOURCE: &str = "rust-bundled";

use std::error::Error;
use std::fmt;

/// Build capability, independent of whether the machine has a CUDA device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendStatus {
    pub implemented: bool,
    pub hardware_probed: bool,
    pub reason: &'static str,
}

/// Report build-time CUDA backend capability without probing hardware.
///
/// On 64-bit Linux, experimental pair evaluation, device receptor-grid build,
/// pose grid evaluation, and batched `opt00`..`opt03` local optimization
/// kernels are compiled in with bundled Rust `sm_75` PTX. Execution requires
/// a CUDA driver and GPU and never silently falls back to CPU.
pub const fn status() -> BackendStatus {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        BackendStatus {
            implemented: true,
            hardware_probed: false,
            reason: "experimental CUDA grid build and batched opt00..opt03 local optimization compiled (requires CUDA driver/GPU at runtime; never falls back to CPU)",
        }
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        BackendStatus {
            implemented: false,
            hardware_probed: false,
            reason:
                "CUDA driver loading is only supported on 64-bit Linux; never falls back to CPU",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendUnavailable;

impl fmt::Display for BackendUnavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(status().reason)
    }
}

impl Error for BackendUnavailable {}

/// Verify build-time CUDA backend support without probing hardware.
///
/// Succeeds when the experimental CUDA backend is compiled for this target;
/// runtime driver loading and device checks happen explicitly in
/// [`probe_cuda_devices`] and [`CudaSession::new`] with no CPU fallback.
pub fn require_backend() -> Result<(), BackendUnavailable> {
    if status().implemented {
        Ok(())
    } else {
        Err(BackendUnavailable)
    }
}

/// A prepared atom site. Coordinates and radius are in angstroms.
/// Flags: bit 0 hydrophobic, bit 1 donor, bit 2 acceptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdAtomSiteF32 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub radius: f32,
    pub flags: u32,
    pub _pad: u32,
}

/// Vina pair coefficients and cutoff in angstroms.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdVinaWeightsF32 {
    pub gauss1: f32,
    pub gauss2: f32,
    pub repulsion: f32,
    pub hydrophobic: f32,
    pub hydrogen_bond: f32,
    pub cutoff: f32,
}

/// Energy in kcal/mol and derivatives with respect to the left site in
/// kcal/(mol angstrom). Status 1 denotes coincident centers.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdPairEvalOutF32 {
    pub energy: f32,
    pub grad_x: f32,
    pub grad_y: f32,
    pub grad_z: f32,
    pub status: u32,
    pub _pad: u32,
}

#[derive(Debug, Clone)]
pub struct PairBatchTiming {
    pub htod_ms: f64,
    pub kernel_ms: f64,
    pub dtoh_ms: f64,
    pub total_ms: f64,
    pub device_name: String,
    pub driver_version: i32,
    pub compute_capability: (i32, i32),
    pub ptx_source: &'static str,
}
#[derive(Debug, Clone)]
pub struct PairBatchGpuResult {
    pub outputs: Vec<FdPairEvalOutF32>,
    pub timing: PairBatchTiming,
}

/// Evaluate independent prepared atom pairs on a CUDA device.
pub fn evaluate_pair_batch_gpu(
    device_ordinal: i32,
    left: &[FdAtomSiteF32],
    right: &[FdAtomSiteF32],
    weights: FdVinaWeightsF32,
) -> Result<PairBatchGpuResult, CudaError> {
    validate_pair_inputs(device_ordinal, left, right, weights)?;
    evaluate_validated(device_ordinal, left, right, weights)
}

/// Alias for [`evaluate_pair_batch_gpu`].
pub fn evaluate_pair_batch_rust_gpu(
    device_ordinal: i32,
    left: &[FdAtomSiteF32],
    right: &[FdAtomSiteF32],
    weights: FdVinaWeightsF32,
) -> Result<PairBatchGpuResult, CudaError> {
    evaluate_pair_batch_gpu(device_ordinal, left, right, weights)
}

fn validate_pair_inputs(
    device_ordinal: i32,
    left: &[FdAtomSiteF32],
    right: &[FdAtomSiteF32],
    weights: FdVinaWeightsF32,
) -> Result<(), CudaError> {
    if device_ordinal < 0
        || left.is_empty()
        || left.len() != right.len()
        || u32::try_from(left.len()).is_err()
    {
        return Err(CudaError::InvalidInput("invalid ordinal or pair lengths"));
    }
    if left.iter().chain(right).any(|a| {
        ![a.x, a.y, a.z, a.radius].iter().all(|v| v.is_finite())
            || a.radius <= 0.0
            || a.flags & !7 != 0
            || a._pad != 0
    }) {
        return Err(CudaError::InvalidInput(
            "coordinates must be finite and radii finite and positive",
        ));
    }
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

/// Thread-affine reusable context with a single lazily loaded PTX module.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub struct CudaSession {
    context: std::sync::Arc<CudaContext>,
    info: CudaDeviceInfo,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn evaluate_validated(
    ordinal: i32,
    left: &[FdAtomSiteF32],
    right: &[FdAtomSiteF32],
    weights: FdVinaWeightsF32,
) -> Result<PairBatchGpuResult, CudaError> {
    let start = std::time::Instant::now();
    let session = CudaSession::new(ordinal)?;
    session.evaluate_pair_batch_validated(left, right, weights, start)
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[allow(clippy::arc_with_non_send_sync)]
impl CudaSession {
    pub fn new(ordinal: i32) -> Result<Self, CudaError> {
        use std::sync::Arc;
        let driver = Arc::new(CudaDriver::load()?);
        let info = driver.selected_device(ordinal)?;
        let context = CudaContext::create(driver, &info)?;
        Ok(Self { context, info })
    }
    /// Borrow the thread-owned CUDA context to query its live memory.
    pub fn context(&self) -> &CudaContext {
        &self.context
    }
    /// Hardware properties of the CUDA device bound to this session.
    pub fn device_info(&self) -> &CudaDeviceInfo {
        &self.info
    }
    /// A session is created only after the selected device's limits were validated.
    pub fn launch_profile(&self) -> coop_dispatch::DeviceLaunchProfile {
        self.info.launch_profile.expect("validated CUDA session")
    }
    /// Create a reusable GPU local-optimization workspace bound to this session and `grid`.
    pub fn create_local_opt_workspace(
        &self,
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        max_batch_size: usize,
    ) -> Result<GpuLocalOptWorkspace, CudaError> {
        if !std::sync::Arc::ptr_eq(&self.context, grid.context()) {
            return Err(CudaError::InvalidInput(
                "grid belongs to a different CUDA session/context",
            ));
        }
        GpuLocalOptWorkspace::new(grid, ligand, weights, max_batch_size)
    }
    /// Minimize a batch of starting poses against `grid` using this session's module.
    pub fn minimize_poses_grid(
        &self,
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        poses: &[LocalOptPoseF32],
        weights: FdVinaWeightsF32,
        options: LocalOptOptions,
    ) -> Result<LocalOptBatchResult, CudaError> {
        options.validate()?;
        if poses.is_empty() {
            return Err(CudaError::InvalidInput("pose batch must be non-empty"));
        }
        let mut ws = self.create_local_opt_workspace(grid, ligand, weights, poses.len())?;
        ws.minimize_batch(grid, poses, options)
    }
    /// Reuse this session's context and lazily loaded module for a pair batch.
    pub fn evaluate_pair_batch(
        &self,
        left: &[FdAtomSiteF32],
        right: &[FdAtomSiteF32],
        weights: FdVinaWeightsF32,
    ) -> Result<PairBatchGpuResult, CudaError> {
        validate_pair_inputs(self.info.ordinal, left, right, weights)?;
        self.evaluate_pair_batch_validated(left, right, weights, std::time::Instant::now())
    }
    fn evaluate_pair_batch_validated(
        &self,
        left: &[FdAtomSiteF32],
        right: &[FdAtomSiteF32],
        weights: FdVinaWeightsF32,
        start: std::time::Instant,
    ) -> Result<PairBatchGpuResult, CudaError> {
        use std::{sync::Arc, time::Instant};
        let context = Arc::clone(&self.context);
        let info = &self.info;
        let stream = CudaStream::create(Arc::clone(&context))?;
        let function = context.function("fd_vina_pair_batch_f32")?;
        let a = CudaBuffer::alloc(Arc::clone(&context), left.len())?;
        let b = CudaBuffer::alloc(Arc::clone(&context), right.len())?;
        let w = CudaBuffer::alloc(Arc::clone(&context), 1)?;
        let out = CudaBuffer::alloc(Arc::clone(&context), left.len())?;
        let transfer = Instant::now();
        a.copy_from_slice(left)?;
        b.copy_from_slice(right)?;
        w.copy_from_slice(&[weights])?;
        stream.synchronize()?;
        let htod_ms = transfer.elapsed().as_secs_f64() * 1000.0;
        let begin = CudaEvent::create(Arc::clone(&context))?;
        let end = CudaEvent::create(context)?;
        begin.record(&stream)?;
        function.launch_pair_batch(&stream, &a, &b, &w, &out, left.len() as u32)?;
        if let Err(error) = end.record(&stream).and_then(|()| end.synchronize()) {
            stream.drain();
            return Err(error);
        }
        let kernel_ms = f64::from(begin.elapsed_ms(&end)?);
        let mut outputs = vec![FdPairEvalOutF32::default(); left.len()];
        let transfer = Instant::now();
        out.copy_to_slice(&mut outputs)?;
        let dtoh_ms = transfer.elapsed().as_secs_f64() * 1000.0;
        if outputs.iter().any(|o| {
            o.status > 1
                || ![o.energy, o.grad_x, o.grad_y, o.grad_z]
                    .iter()
                    .all(|v| v.is_finite())
        }) {
            return Err(CudaError::InvalidInput("nonfinite pair output"));
        }
        Ok(PairBatchGpuResult {
            outputs,
            timing: PairBatchTiming {
                htod_ms,
                kernel_ms,
                dtoh_ms,
                total_ms: start.elapsed().as_secs_f64() * 1000.0,
                device_name: info.name.clone(),
                driver_version: info.driver_version,
                compute_capability: (info.compute_major, info.compute_minor),
                ptx_source: RUST_PTX_SOURCE,
            },
        })
    }
}
#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
fn evaluate_validated(
    _: i32,
    _: &[FdAtomSiteF32],
    _: &[FdAtomSiteF32],
    _: FdVinaWeightsF32,
) -> Result<PairBatchGpuResult, CudaError> {
    Err(CudaError::DriverLibraryUnavailable)
}

#[cfg(test)]
mod abi_tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn layouts_match_device_abi() {
        assert_eq!(
            (size_of::<FdAtomSiteF32>(), align_of::<FdAtomSiteF32>()),
            (24, 4)
        );
        assert_eq!(
            (
                size_of::<FdVinaWeightsF32>(),
                align_of::<FdVinaWeightsF32>()
            ),
            (24, 4)
        );
        assert_eq!(
            (
                size_of::<FdPairEvalOutF32>(),
                align_of::<FdPairEvalOutF32>()
            ),
            (24, 4)
        );
        assert_eq!(
            [
                offset_of!(FdAtomSiteF32, x),
                offset_of!(FdAtomSiteF32, y),
                offset_of!(FdAtomSiteF32, z),
                offset_of!(FdAtomSiteF32, radius),
                offset_of!(FdAtomSiteF32, flags),
                offset_of!(FdAtomSiteF32, _pad)
            ],
            [0, 4, 8, 12, 16, 20]
        );
        assert_eq!(
            [
                offset_of!(FdVinaWeightsF32, gauss1),
                offset_of!(FdVinaWeightsF32, gauss2),
                offset_of!(FdVinaWeightsF32, repulsion),
                offset_of!(FdVinaWeightsF32, hydrophobic),
                offset_of!(FdVinaWeightsF32, hydrogen_bond),
                offset_of!(FdVinaWeightsF32, cutoff)
            ],
            [0, 4, 8, 12, 16, 20]
        );
        assert_eq!(
            [
                offset_of!(FdPairEvalOutF32, energy),
                offset_of!(FdPairEvalOutF32, grad_x),
                offset_of!(FdPairEvalOutF32, grad_y),
                offset_of!(FdPairEvalOutF32, grad_z),
                offset_of!(FdPairEvalOutF32, status),
                offset_of!(FdPairEvalOutF32, _pad)
            ],
            [0, 4, 8, 12, 16, 20]
        );
    }
    #[test]
    fn backend_status_reflects_build_capability_without_probing_hardware() {
        let s = status();
        assert!(!s.hardware_probed);
        assert!(!s.reason.is_empty());
        assert_eq!(BackendUnavailable.to_string(), s.reason);
        if cfg!(all(target_os = "linux", target_pointer_width = "64")) {
            assert!(s.implemented);
            assert_eq!(require_backend(), Ok(()));
        } else {
            assert!(!s.implemented);
            assert_eq!(require_backend(), Err(BackendUnavailable));
        }
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;

    fn atom(x: f32, y: f32, z: f32, flags: u32) -> FdAtomSiteF32 {
        FdAtomSiteF32 {
            x,
            y,
            z,
            radius: 1.5,
            flags,
            _pad: 0,
        }
    }
    fn weights() -> FdVinaWeightsF32 {
        FdVinaWeightsF32 {
            gauss1: -0.035579,
            gauss2: -0.005156,
            repulsion: 0.840245,
            hydrophobic: -0.035069,
            hydrogen_bond: -0.587439,
            cutoff: 8.0,
        }
    }
    #[test]
    fn invalid_batches_fail_before_driver_loading() {
        let a = atom(0.0, 0.0, 0.0, 0);
        let invalid = |left: &[FdAtomSiteF32], right: &[FdAtomSiteF32], w| {
            assert!(matches!(
                evaluate_pair_batch_gpu(0, left, right, w),
                Err(CudaError::InvalidInput(_))
            ));
        };
        invalid(&[], &[], weights());
        invalid(&[a], &[], weights());
        invalid(&[FdAtomSiteF32 { x: f32::NAN, ..a }], &[a], weights());
        invalid(&[FdAtomSiteF32 { radius: 0.0, ..a }], &[a], weights());
        invalid(&[FdAtomSiteF32 { flags: 8, ..a }], &[a], weights());
        invalid(&[a], &[FdAtomSiteF32 { _pad: 1, ..a }], weights());
        invalid(
            &[a],
            &[a],
            FdVinaWeightsF32 {
                gauss1: f32::INFINITY,
                ..weights()
            },
        );
        invalid(
            &[a],
            &[a],
            FdVinaWeightsF32 {
                cutoff: 0.0,
                ..weights()
            },
        );
        assert!(matches!(
            evaluate_pair_batch_gpu(-1, &[a], &[a], weights()),
            Err(CudaError::InvalidInput(_))
        ));
    }
    #[test]
    fn ptx_has_expected_entry() {
        assert!(RUST_BUNDLED_PTX.contains(".entry fd_vina_pair_batch_f32("));
        let (major, minor) = BUNDLED_MIN_CC;
        assert!(RUST_BUNDLED_PTX.contains(&format!(".target sm_{major}{minor}")));
        assert!(RUST_BUNDLED_PTX.contains(&format!(".version {BUNDLED_PTX_VERSION}")));
    }

    #[test]
    fn grid_ptx_sha256_matches_bundle_manifest() {
        let manifest = include_str!("../../../kernels/rust-ptx/manifest.json");
        assert!(manifest.contains(&format!("\"ptx_sha256\": \"{}\"", grid_ptx_sha256())));
    }

    pub(super) fn reference(
        a: FdAtomSiteF32,
        b: FdAtomSiteF32,
        w: FdVinaWeightsF32,
    ) -> (f64, [f64; 3], u32) {
        let delta = [
            f64::from(a.x) - f64::from(b.x),
            f64::from(a.y) - f64::from(b.y),
            f64::from(a.z) - f64::from(b.z),
        ];
        let r = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
        if r == 0.0 {
            return (0.0, [0.0; 3], 1);
        }
        if r >= f64::from(w.cutoff) {
            return (0.0, [0.0; 3], 0);
        }
        let d = r - f64::from(a.radius) - f64::from(b.radius);
        let q = d - 3.0;
        let g1 = (-4.0 * d * d).exp();
        let g2 = (-0.25 * q * q).exp();
        let mut e = f64::from(w.gauss1) * g1 + f64::from(w.gauss2) * g2;
        let mut deriv =
            f64::from(w.gauss1) * (-8.0 * d * g1) + f64::from(w.gauss2) * (-0.5 * q * g2);
        if d < 0.0 {
            e += f64::from(w.repulsion) * d * d;
            deriv += f64::from(w.repulsion) * 2.0 * d;
        }
        if a.flags & b.flags & 1 != 0 {
            if d <= 0.5 {
                e += f64::from(w.hydrophobic);
            } else if d < 1.5 {
                e += f64::from(w.hydrophobic) * (1.5 - d);
                deriv -= f64::from(w.hydrophobic);
            }
        }
        if (a.flags & 2 != 0 && b.flags & 4 != 0) || (a.flags & 4 != 0 && b.flags & 2 != 0) {
            if d <= -0.7 {
                e += f64::from(w.hydrogen_bond);
            } else if d < 0.0 {
                e += f64::from(w.hydrogen_bond) * (-d / 0.7);
                deriv -= f64::from(w.hydrogen_bond) / 0.7;
            }
        }
        (e, delta.map(|v| v / r * deriv), 0)
    }
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_rejects_overflow() {
        let a = atom(f32::MAX, 0.0, 0.0, 0);
        let b = atom(-f32::MAX, 0.0, 0.0, 0);
        assert!(matches!(
            evaluate_pair_batch_gpu(0, &[a], &[b], weights()),
            Err(CudaError::InvalidInput(_))
        ));
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    #[allow(clippy::arc_with_non_send_sync)]
    fn live_rust_pair_kernel_reports_fd_pair_nonfinite_on_overflow() {
        use std::sync::Arc;
        let driver = Arc::new(CudaDriver::load().expect("load libcuda.so.1"));
        let info = driver.selected_device(0).expect("query CUDA device");
        let context = CudaContext::create(driver, &info).expect("create CUDA context");
        let stream = CudaStream::create(Arc::clone(&context)).expect("create stream");
        let d_left = CudaBuffer::alloc(Arc::clone(&context), 1).expect("left");
        let d_right = CudaBuffer::alloc(Arc::clone(&context), 1).expect("right");
        let d_weights = CudaBuffer::alloc(Arc::clone(&context), 1).expect("weights");
        let d_out = CudaBuffer::alloc(Arc::clone(&context), 1).expect("out");
        d_left
            .copy_from_slice(&[atom(f32::MAX, 0.0, 0.0, 0)])
            .expect("copy left");
        d_right
            .copy_from_slice(&[atom(-f32::MAX, 0.0, 0.0, 0)])
            .expect("copy right");
        d_weights.copy_from_slice(&[weights()]).expect("copy w");
        context
            .function("fd_vina_pair_batch_f32")
            .expect("pair function")
            .launch_pair_batch(&stream, &d_left, &d_right, &d_weights, &d_out, 1)
            .expect("launch rust pair");
        stream.synchronize().expect("sync");
        let mut out = [FdPairEvalOutF32::default()];
        d_out.copy_to_slice(&mut out).expect("dtoh");
        assert_eq!(out[0].status, 2);
        assert_eq!(out[0].energy, 0.0);
        assert_eq!([out[0].grad_x, out[0].grad_y, out[0].grad_z], [0.0; 3]);
    }
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_pair_batch_matches_fp64_reference() {
        let mut left = Vec::new();
        let mut right = Vec::new();
        for i in 0..259 {
            let distance = if i == 0 {
                0.0
            } else if i == 1 {
                8.0
            } else {
                0.2 + (i % 380) as f32 * 0.02 + 0.003
            };
            let flags = match i % 5 {
                0 => (1, 1),
                1 => (2, 4),
                2 => (4, 2),
                3 => (3, 5),
                _ => (2, 2),
            };
            let (x, y, z) = if i % 3 == 0 {
                (distance * 0.6, distance * 0.8, 0.0)
            } else if i % 3 == 1 {
                (distance, 0.0, 0.0)
            } else {
                (0.0, distance * 0.6, -distance * 0.8)
            };
            left.push(atom(x, y, z, flags.0));
            right.push(atom(0.0, 0.0, 0.0, flags.1));
        }
        let _warmup = evaluate_pair_batch_gpu(0, &left, &right, weights()).unwrap();
        let result = evaluate_pair_batch_gpu(0, &left, &right, weights()).unwrap();
        assert_eq!(result.timing.ptx_source, "rust-bundled");
        println!("{:?}", result.timing);
        for ((a, b), actual) in left.iter().zip(&right).zip(&result.outputs) {
            let (energy, gradient, status) = reference(*a, *b, weights());
            assert_eq!(actual.status, status);
            assert!(
                (f64::from(actual.energy) - energy).abs() < 1e-4,
                "{a:?}: {actual:?} vs {energy}"
            );
            for (actual, expected) in [actual.grad_x, actual.grad_y, actual.grad_z]
                .into_iter()
                .zip(gradient)
            {
                assert!(
                    (f64::from(actual) - expected).abs() < 1e-4,
                    "{a:?}: {actual} vs {expected}"
                );
            }
        }
    }
}

pub mod async_exec;
pub mod cross_ligand;
pub mod multi_gpu;
pub mod resource_mgr;

pub mod ad4;
mod atom_rows;
pub mod direct;
mod grid;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use grid::{steric::GpuStericGrid, GridSiteBatch};
#[path = "../../../device/fd-cuda-kernels/src/neighbor_abi.rs"]
mod neighbor_abi;
pub use grid::{
    evaluate_pose_grid_energies_gpu, evaluate_poses_grid_gpu, evaluate_poses_grid_rust,
    CudaScoringProfile, FdGridHeaderF32, FdIntraPairU32, FdLigandAtomTemplateF32,
    FdPoseEnergyGradOutF32, FdVec3F32, GpuReceptorGrid, GridKernelMapping, PoseGridBatchResult,
    PoseGridEnergyBatchResult, MAX_GRID_VALUES,
};

mod local_opt;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod shortlist;
pub use local_opt::{
    minimize_poses_grid_gpu, CudaLocalOptimizerVariant, FdLocalOptAtomF32, FdLocalOptConfigF32,
    FdLocalOptSummaryF32, FdTorsionJointU32, FdVec4F32, FirstOrder, GpuLocalOptWorkspace,
    LocalOptBatchResult, LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32, LocalOptPoseResult,
    LocalOptTermination, LocalOptVariantParams, Opt01Trial, TorsionJointDesc, FD_LBFGS_MAX_HISTORY,
    FD_NO_XS_TYPE,
};

pub mod coop_dispatch;
pub mod heterogeneous;
pub mod resident_mc;

mod mc;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use mc::steric::{
    exchange::StericExchange,
    observation::{StericInterval, StericObservation},
    restart::{StericCheckpointTraffic, StericHardMinimum, StericRestart},
    GpuStericEpoch,
};
pub use mc::{
    derive_chain_rng_seed, ChainInitSpec, FdMcChainStateF32, FdMcConfigF32, GpuMcWorkspace,
    McChainSnapshot, McChunkBufferTraffic, McChunkOptions, McChunkResult, McDeviceMemory,
    McFinishProfile, McLocalSolveCounts, McPinnedHostMemory, McWorkspaceMemory, PendingMcChunk,
};

/// SHA-256 of the bundled Rust PTX module containing the grid kernels.
pub fn grid_ptx_sha256() -> String {
    static DIGEST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    DIGEST
        .get_or_init(|| fd_core::sha256::sha256_hex(RUST_BUNDLED_PTX.as_bytes()))
        .clone()
}

/// Domain and version tag of [`PtxLaunchInterface::signature_sha256`].
pub const PTX_LAUNCH_INTERFACE_SCHEMA: &str = "fd-ptx-entry-signature-v1";

/// Exported launch parameters of the bundled PTX. It does not describe pointee
/// layouts, `.func` declarations or which entries a run launches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxLaunchInterface {
    pub target: String,
    pub ptx_version: String,
    pub entry_count: usize,
    pub signature_sha256: String,
}

/// Launch interface of the bundled PTX, or why its declarations are unsupported.
pub fn bundled_ptx_launch_interface() -> Result<&'static PtxLaunchInterface, &'static str> {
    static INTERFACE: std::sync::OnceLock<Result<PtxLaunchInterface, String>> =
        std::sync::OnceLock::new();
    INTERFACE
        .get_or_init(|| parse_ptx_launch_interface(RUST_BUNDLED_PTX).map(|(found, _)| found))
        .as_ref()
        .map_err(String::as_str)
}

/// Reads only the header and `.entry` declarations of the generated LLVM NVPTX
/// dialect. Any other shape is an error so the identity is never partial.
/// Returns the interface and the entry names in PTX order.
fn parse_ptx_launch_interface(ptx: &str) -> Result<(PtxLaunchInterface, Vec<&str>), String> {
    fn code(line: &str) -> &str {
        line.split_once("//").map_or(line, |(code, _)| code).trim()
    }
    fn header<'a>(ptx: &'a str, directive: &str, expected: &str) -> Result<&'a str, String> {
        let mut values = ptx
            .lines()
            .filter_map(|line| code(line).strip_prefix(directive)?.strip_prefix(' '));
        match (values.next(), values.next()) {
            (Some(value), None) if value == expected => Ok(value),
            _ => Err(format!("PTX must declare one `{directive} {expected}`")),
        }
    }

    let (major, minor) = BUNDLED_MIN_CC;
    let target = header(ptx, ".target", &format!("sm_{major}{minor}"))?;
    let ptx_version = header(ptx, ".version", BUNDLED_PTX_VERSION)?;
    header(ptx, ".address_size", "64")?;

    let mut names: Vec<&str> = Vec::new();
    let mut canonical = format!("{PTX_LAUNCH_INTERFACE_SCHEMA}\n");
    let mut push = |line: &str| {
        for (index, token) in line.split_whitespace().enumerate() {
            if index > 0 {
                canonical.push(' ');
            }
            canonical.push_str(token);
        }
        canonical.push('\n');
    };
    let mut lines = ptx.lines().map(code);
    while let Some(line) = lines.next() {
        if !line.contains(".entry") {
            continue;
        }
        let name = line
            .strip_prefix(".visible .entry ")
            .and_then(|rest| rest.strip_suffix('('))
            .filter(|name| {
                !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            })
            .ok_or_else(|| format!("unsupported PTX entry line `{line}`"))?;
        if names.contains(&name) {
            return Err(format!("duplicate PTX entry `{name}`"));
        }
        let unsupported = |what: &str| format!("unsupported PTX declaration of `{name}`: {what}");
        push(line);

        let mut index = 0_usize;
        let mut more = true;
        loop {
            let line = lines.next().ok_or_else(|| unsupported("truncated"))?;
            if line == ")" && !more {
                push(line);
                break;
            }
            if !more {
                return Err(unsupported(line));
            }
            more = line.ends_with(',');
            let declaration = line.strip_suffix(',').unwrap_or(line);
            let tokens: Vec<&str> = declaration.split_whitespace().collect();
            let parameter = match tokens.as_slice() {
                [".param", ".u64", ".ptr", ".align", "1", parameter]
                | [".param", ".u32" | ".u64" | ".f64", parameter] => Some(*parameter),
                [".param", ".align", "4", ".b8", array] => array
                    .strip_suffix(']')
                    .and_then(|array| array.split_once('['))
                    .filter(|(_, size)| size.parse::<u32>().is_ok_and(|size| size > 0))
                    .map(|(parameter, _)| parameter),
                _ => None,
            };
            if parameter != Some(format!("{name}_param_{index}").as_str()) {
                return Err(unsupported(line));
            }
            push(line);
            index += 1;
        }

        let mut line = lines.next().ok_or_else(|| unsupported("truncated"))?;
        if let Some(sizes) = line.strip_prefix(".maxntid ") {
            let sizes: Vec<&str> = sizes.split(", ").collect();
            if sizes.len() != 3 || sizes.iter().any(|size| size.parse::<u32>().is_err()) {
                return Err(unsupported(line));
            }
            push(line);
            line = lines.next().ok_or_else(|| unsupported("truncated"))?;
            if let Some(count) = line.strip_prefix(".minnctapersm ") {
                // Plain positive decimal: no sign, and no leading (octal) zero.
                if count.starts_with(['0', '+']) || count.parse::<u32>().is_err() {
                    return Err(unsupported(line));
                }
                push(line);
                line = lines.next().ok_or_else(|| unsupported("truncated"))?;
            }
        }
        if line != "{" {
            return Err(unsupported(line));
        }
        names.push(name);
    }
    if names.is_empty() {
        return Err("PTX exports no entry".to_owned());
    }
    let interface = PtxLaunchInterface {
        target: target.to_owned(),
        ptx_version: ptx_version.to_owned(),
        entry_count: names.len(),
        signature_sha256: fd_core::sha256::sha256_hex(canonical.as_bytes()),
    };
    Ok((interface, names))
}

#[cfg(test)]
mod ptx_launch_interface_tests {
    use super::*;

    const HEADER: &str = ".version 7.0\n.target sm_75\n.address_size 64\n";
    const ENTRY: &str = ".visible .entry k(\n\t.param .u64 .ptr .align 1 k_param_0,\n\
                         \t.param .u32 k_param_1,\n\t.param .align 4 .b8 k_param_2[16]\n\
                         )  // @k\n.maxntid 256, 1, 1\n{\n\tret;\n}\n";

    fn digest(ptx: &str) -> String {
        parse_ptx_launch_interface(ptx).unwrap().0.signature_sha256
    }

    #[test]
    fn bundle_entries_match_the_bundle_manifest() {
        let (interface, mut names) = parse_ptx_launch_interface(RUST_BUNDLED_PTX).unwrap();
        assert_eq!(bundled_ptx_launch_interface(), Ok(&interface));
        let manifest = include_str!("../../../kernels/rust-ptx/manifest.json");
        let (_, rest) = manifest.split_once("\"entry_points\": [").unwrap();
        let (list, _) = rest.split_once(']').unwrap();
        let mut listed: Vec<&str> = list
            .split(',')
            .map(|name| name.trim().trim_matches('"'))
            .collect();
        assert!(manifest.contains(&format!("\"target\": \"{}\"", interface.target)));
        assert!(manifest.contains(&format!("\"ptx_version\": \"{}\"", interface.ptx_version)));

        let widened = RUST_BUNDLED_PTX.replacen(
            "\t.param .u32 fd_ad4_analytic_grid_f32_param_4",
            "\t.param .u64 fd_ad4_analytic_grid_f32_param_4",
            1,
        );
        assert_ne!(widened, RUST_BUNDLED_PTX);
        let (changed, changed_names) = parse_ptx_launch_interface(&widened).unwrap();
        assert_eq!(changed_names, names);
        assert_eq!(changed.entry_count, interface.entry_count);
        assert_ne!(changed.signature_sha256, interface.signature_sha256);

        names.sort_unstable();
        listed.sort_unstable();
        assert_eq!(names, listed);
        assert_eq!(interface.entry_count, 43);
    }

    #[test]
    fn digest_covers_signatures_and_not_bodies() {
        let base = format!("{HEADER}{ENTRY}");
        let canonical = b"fd-ptx-entry-signature-v1\n.visible .entry k(\n\
            .param .u64 .ptr .align 1 k_param_0,\n.param .u32 k_param_1,\n\
            .param .align 4 .b8 k_param_2[16]\n)\n.maxntid 256, 1, 1\n";
        assert_eq!(digest(&base), fd_core::sha256::sha256_hex(canonical));
        assert_eq!(digest(&base), digest(&base.replace("ret;", "trap;")));
        for (from, to) in [
            (".u32 k_param_1", ".u64 k_param_1"),
            ("k_param_2[16]", "k_param_2[20]"),
            ("256, 1, 1", "128, 1, 1"),
        ] {
            assert_ne!(digest(&base), digest(&base.replace(from, to)), "{to}");
        }
        let other = ENTRY.replace("k(", "j(").replace("k_param", "j_param");
        assert_ne!(
            digest(&format!("{base}{other}")),
            digest(&format!("{HEADER}{other}{ENTRY}"))
        );
    }

    #[test]
    fn optional_minnctapersm_is_strict_and_fingerprinted() {
        let base = format!("{HEADER}{ENTRY}");
        let with = |lines: &str| base.replace("256, 1, 1\n", &format!("256, 1, 1\n{lines}\n"));
        let canonical = b"fd-ptx-entry-signature-v1\n.visible .entry k(\n\
            .param .u64 .ptr .align 1 k_param_0,\n.param .u32 k_param_1,\n\
            .param .align 4 .b8 k_param_2[16]\n)\n.maxntid 256, 1, 1\n.minnctapersm 4\n";
        assert_eq!(
            digest(&with(".minnctapersm 4")),
            fd_core::sha256::sha256_hex(canonical)
        );
        assert_ne!(digest(&with(".minnctapersm 4")), digest(&base));
        assert_ne!(
            digest(&with(".minnctapersm 4")),
            digest(&with(".minnctapersm 8"))
        );

        for lines in [
            ".minnctapersm",
            ".minnctapersm 0",
            ".minnctapersm 04",
            ".minnctapersm -1",
            ".minnctapersm +4",
            ".minnctapersm four",
            ".minnctapersm 4, 1",
            ".minnctapersm 4294967296",
            ".minnctapersm 4\n.minnctapersm 4",
            ".minnctapersm 4\n.maxntid 256, 1, 1",
        ] {
            assert!(parse_ptx_launch_interface(&with(lines)).is_err(), "{lines}");
        }
        for to in [".minnctapersm 4\n.maxntid 256, 1, 1", ".minnctapersm 4"] {
            let broken = base.replace(".maxntid 256, 1, 1", to);
            assert!(parse_ptx_launch_interface(&broken).is_err(), "{to}");
        }
    }

    #[test]
    fn malformed_or_unsupported_declarations_are_rejected() {
        let base = format!("{HEADER}{ENTRY}");
        for (from, to) in [
            (".target sm_75", ".target sm_80"),
            (".version 7.0", ".version 8.0"),
            (".address_size 64", ".address_size 32"),
            (".visible .entry", ".weak .entry"),
            (".u32 k_param_1", ".f32 k_param_1"),
            (".u32 k_param_1", ".u32 k_param_7"),
            ("k_param_0,", "k_param_0"),
            ("k_param_2[16]", "k_param_2[16],"),
            ("k_param_2[16]", "k_param_2[]"),
            (".maxntid", ".reqntid"),
            (")  // @k", ""),
            ("{\n\tret;\n}\n", ""),
            (ENTRY, ""),
        ] {
            let broken = base.replace(from, to);
            assert_ne!(broken, base, "{from}");
            assert!(parse_ptx_launch_interface(&broken).is_err(), "{to}");
        }
        assert!(parse_ptx_launch_interface(&format!("{base}{ENTRY}")).is_err());
    }
}

pub mod population;
