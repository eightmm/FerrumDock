//! Availability boundary for the planned CUDA backend.
//!
//! CUDA hardware probing is explicit and dynamically loads the driver. Full
//! docking remains unavailable and never falls back to a CPU demonstration.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod driver;
#[cfg(target_os = "linux")]
pub use driver::CudaDriver;
pub use driver::{probe_cuda_devices, CudaDeviceInfo, CudaError};

use std::error::Error;
use std::fmt;

/// Build capability, independent of whether the machine has a CUDA device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendStatus {
    pub implemented: bool,
    pub hardware_probed: bool,
    pub reason: &'static str,
}

pub const fn status() -> BackendStatus {
    BackendStatus {
        implemented: false,
        hardware_probed: false,
        reason: "CUDA docking is not implemented; see docs/implementation-plan.md",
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

/// Reject execution until real kernels and a validated runtime exist.
pub fn require_backend() -> Result<(), BackendUnavailable> {
    Err(BackendUnavailable)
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
    fn full_backend_remains_unavailable() {
        assert!(!status().implemented);
        assert!(!status().hardware_probed);
        assert_eq!(require_backend(), Err(BackendUnavailable));
    }
}
