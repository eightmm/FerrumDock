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
pub use driver::CudaContext;
pub use driver::{probe_cuda_devices, CudaDeviceInfo, CudaError, CudaMemoryInfo};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) use driver::{
    CudaBuffer, CudaDriver, CudaEvent, CudaFunction, CudaHostPinned, CudaModule, CudaStream,
};

pub(crate) const RUST_BUNDLED_PTX: &str =
    include_str!("../../../kernels/rust-ptx/fd_cuda_kernels.ptx");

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
/// kernels are compiled in with bundled `sm_75` PTX (or `nvcc` output when
/// `FD_CUDA_COMPILE_NVCC=1`), while runtime driver/GPU presence is checked
/// separately on execution and never silently falls back to CPU.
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

#[cfg(fd_cuda_nvcc_ptx)]
const PAIR_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/vina_pair_batch.ptx"));
#[cfg(not(fd_cuda_nvcc_ptx))]
const PAIR_PTX: &str = include_str!("../../../kernels/vina_pair_batch.ptx");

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
    evaluate_validated(device_ordinal, left, right, weights, false)
}

/// Evaluate independent prepared atom pairs using the bundled `cuda-oxide` Rust PTX kernel.
pub fn evaluate_pair_batch_rust_gpu(
    device_ordinal: i32,
    left: &[FdAtomSiteF32],
    right: &[FdAtomSiteF32],
    weights: FdVinaWeightsF32,
) -> Result<PairBatchGpuResult, CudaError> {
    validate_pair_inputs(device_ordinal, left, right, weights)?;
    evaluate_validated(device_ordinal, left, right, weights, true)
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

/// Thread-affine reusable context and compiled pair/grid/local-opt modules.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub struct CudaSession {
    context: std::sync::Arc<CudaContext>,
    pair_module: std::sync::Arc<CudaModule>,
    grid_module: std::sync::Arc<CudaModule>,
    local_opt_module: std::sync::Arc<CudaModule>,
    // Grids share this holder so they can use Rust kernels after the session is dropped.
    rust_module: std::rc::Rc<std::cell::OnceCell<std::sync::Arc<CudaModule>>>,
    info: CudaDeviceInfo,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[allow(clippy::arc_with_non_send_sync)] // Driver and context are retained by child resources.
fn evaluate_validated(
    ordinal: i32,
    left: &[FdAtomSiteF32],
    right: &[FdAtomSiteF32],
    weights: FdVinaWeightsF32,
    use_rust_ptx: bool,
) -> Result<PairBatchGpuResult, CudaError> {
    let start = std::time::Instant::now();
    let session = CudaSession::new(ordinal)?;
    if use_rust_ptx {
        let rust_module =
            CudaModule::load(std::sync::Arc::clone(&session.context), RUST_BUNDLED_PTX)?;
        session.evaluate_pair_batch_with_module(
            &rust_module,
            "rust-bundled",
            left,
            right,
            weights,
            start,
        )
    } else {
        let ptx_source = if cfg!(fd_cuda_nvcc_ptx) {
            "nvcc"
        } else {
            "bundled"
        };
        session.evaluate_pair_batch_with_module(
            &session.pair_module,
            ptx_source,
            left,
            right,
            weights,
            start,
        )
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[allow(clippy::arc_with_non_send_sync)]
impl CudaSession {
    pub fn new(ordinal: i32) -> Result<Self, CudaError> {
        use std::sync::Arc;
        let driver = Arc::new(CudaDriver::load()?);
        let info = driver
            .devices()?
            .into_iter()
            .find(|d| d.ordinal == ordinal)
            .ok_or(CudaError::InvalidInput("device ordinal out of range"))?;
        let context = CudaContext::create(driver, ordinal)?;
        let pair_module = CudaModule::load(Arc::clone(&context), PAIR_PTX)?;
        let grid_module = CudaModule::load(Arc::clone(&context), grid::GRID_PTX)?;
        let local_opt_module = CudaModule::load(Arc::clone(&context), local_opt::LOCAL_OPT_PTX)?;
        Ok(Self {
            context,
            pair_module,
            grid_module,
            local_opt_module,
            rust_module: Default::default(),
            info,
        })
    }
    /// Borrow the thread-owned CUDA context to query its live memory.
    pub fn context(&self) -> &CudaContext {
        &self.context
    }
    /// Hardware properties of the CUDA device bound to this session.
    pub fn device_info(&self) -> &CudaDeviceInfo {
        &self.info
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
        GpuLocalOptWorkspace::with_module(
            grid,
            std::sync::Arc::clone(&self.local_opt_module),
            ligand,
            weights,
            max_batch_size,
        )
    }
    /// Minimize a batch of starting poses against `grid` reusing this session's local-opt module.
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
    /// Reuse this session's context and JIT-compiled modules for a pair batch.
    pub fn evaluate_pair_batch(
        &self,
        left: &[FdAtomSiteF32],
        right: &[FdAtomSiteF32],
        weights: FdVinaWeightsF32,
    ) -> Result<PairBatchGpuResult, CudaError> {
        validate_pair_inputs(self.info.ordinal, left, right, weights)?;
        let ptx_source = if cfg!(fd_cuda_nvcc_ptx) {
            "nvcc"
        } else {
            "bundled"
        };
        self.evaluate_pair_batch_with_module(
            &self.pair_module,
            ptx_source,
            left,
            right,
            weights,
            std::time::Instant::now(),
        )
    }
    fn evaluate_pair_batch_with_module(
        &self,
        module: &std::sync::Arc<CudaModule>,
        ptx_source: &'static str,
        left: &[FdAtomSiteF32],
        right: &[FdAtomSiteF32],
        weights: FdVinaWeightsF32,
        start: std::time::Instant,
    ) -> Result<PairBatchGpuResult, CudaError> {
        use std::{sync::Arc, time::Instant};
        let context = Arc::clone(&self.context);
        let info = &self.info;
        let stream = CudaStream::create(Arc::clone(&context))?;
        let function = module.function("fd_vina_pair_batch_f32")?;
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
                ptx_source,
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
    _: bool,
) -> Result<PairBatchGpuResult, CudaError> {
    Err(CudaError::DriverLibraryUnavailable)
}

#[cfg(test)]
mod abi_tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn layouts_match_c_header() {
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
        assert!(PAIR_PTX.contains(".entry fd_vina_pair_batch_f32"));
        let source = include_str!("../../../kernels/vina_pair_batch.cu");
        let bundled = include_str!("../../../kernels/vina_pair_batch.ptx");
        assert!(source.contains("FD_PAIR_NONFINITE"));
        assert!(bundled.contains("FD_PAIR_NONFINITE = 2"));
        assert!(bundled.contains("testp.finite.f32"));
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
    fn live_rust_module_cache_is_per_context_owner() {
        use std::sync::Arc;

        // Separate sessions on the same device retain their own modules.
        let a = CudaSession::new(0).unwrap();
        let b = CudaSession::new(0).unwrap();
        let a_module = a.context.retain_rust_module(&a.rust_module).unwrap();
        let b_module = b.context.retain_rust_module(&b.rust_module).unwrap();
        assert!(!Arc::ptr_eq(&a_module, &b_module));

        let weak_module = Arc::downgrade(&a_module);
        drop(a_module);
        drop(a);
        assert!(weak_module.upgrade().is_none());
        let reused = b.context.retain_rust_module(&b.rust_module).unwrap();
        assert!(Arc::ptr_eq(&reused, &b_module));
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    #[allow(clippy::arc_with_non_send_sync)]
    fn live_rust_pair_kernel_reports_fd_pair_nonfinite_on_overflow() {
        use std::sync::Arc;
        let driver = Arc::new(CudaDriver::load().expect("load libcuda.so.1"));
        let context = CudaContext::create(driver, 0).expect("create CUDA context");
        let module =
            CudaModule::load(Arc::clone(&context), RUST_BUNDLED_PTX).expect("load rust ptx");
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
        module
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

mod grid;
pub use grid::{
    evaluate_poses_grid_gpu, evaluate_poses_grid_rust, CudaScoringProfile, FdGridHeaderF32,
    FdIntraPairU32, FdLigandAtomTemplateF32, FdPoseEnergyGradOutF32, FdVec3F32, GpuReceptorGrid,
    GridKernelMapping, PoseGridBatchResult, MAX_GRID_VALUES,
};

mod local_opt;
pub use local_opt::{
    minimize_poses_grid_gpu, CudaLocalOptimizerVariant, FdLocalOptAtomF32, FdLocalOptConfigF32,
    FdLocalOptSummaryF32, FdTorsionJointU32, FdVec4F32, GpuLocalOptWorkspace, LocalOptBatchResult,
    LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32, LocalOptPoseResult, LocalOptTermination,
    LocalOptVariantParams, TorsionJointDesc, FD_LBFGS_MAX_HISTORY, FD_NO_XS_TYPE,
};

pub mod coop_dispatch;
pub mod hetero_dispatch;
pub mod heterogeneous;
pub mod resident_mc;

mod mc;
pub use mc::{
    derive_chain_rng_seed, ChainInitSpec, FdMcChainStateF32, FdMcConfigF32, GpuMcWorkspace,
    McChainSnapshot, McChunkOptions, McChunkResult, PendingMcChunk,
};

mod ptx_digest {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    /// Lowercase hexadecimal SHA-256 digest of exactly `data`.
    pub fn sha256_hex(data: &[u8]) -> String {
        let mut state: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut blocks = data.chunks_exact(64);
        for block in &mut blocks {
            compress(&mut state, block);
        }
        // Final padding: 0x80, zeros, then the 64-bit big-endian bit length.
        let remainder = blocks.remainder();
        let mut tail = [0_u8; 128];
        tail[..remainder.len()].copy_from_slice(remainder);
        tail[remainder.len()] = 0x80;
        let tail_length = if remainder.len() < 56 { 64 } else { 128 };
        let bit_length = (data.len() as u64).wrapping_mul(8);
        tail[tail_length - 8..tail_length].copy_from_slice(&bit_length.to_be_bytes());
        for block in tail[..tail_length].chunks_exact(64) {
            compress(&mut state, block);
        }
        let mut digest = String::with_capacity(64);
        for byte in state.iter().flat_map(|word| word.to_be_bytes()) {
            for nibble in [byte >> 4, byte & 0x0f] {
                digest.extend(char::from_digit(u32::from(nibble), 16));
            }
        }
        digest
    }

    fn compress(state: &mut [u32; 8], block: &[u8]) {
        let mut schedule = [0_u32; 64];
        for (word, bytes) in schedule.iter_mut().zip(block.chunks_exact(4)) {
            *word = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        for i in 16..64 {
            let x = schedule[i - 15];
            let y = schedule[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            schedule[i] = schedule[i - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (constant, word) in K.iter().zip(schedule) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let first = h
                .wrapping_add(s1)
                .wrapping_add(choice)
                .wrapping_add(*constant)
                .wrapping_add(word);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let second = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(first);
            d = c;
            c = b;
            b = a;
            a = first.wrapping_add(second);
        }
        for (value, added) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *value = value.wrapping_add(added);
        }
    }
}

/// SHA-256 of the bundled grid kernel PTX.
pub fn grid_ptx_sha256(use_rust_kernels: bool) -> String {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    let cpp_ptx = grid::GRID_PTX;
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    let cpp_ptx = include_str!("../../../kernels/vina_grid_eval.ptx");
    ptx_digest::sha256_hex(
        if use_rust_kernels {
            RUST_BUNDLED_PTX
        } else {
            cpp_ptx
        }
        .as_bytes(),
    )
}
