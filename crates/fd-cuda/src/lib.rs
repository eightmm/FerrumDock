//! Availability boundary for the planned CUDA backend.
//!
//! This crate neither loads CUDA nor probes hardware. No CUDA implementation is
//! linked in the bootstrap. An unavailable backend must never silently fall back
//! to a CPU demonstration or claim to have performed molecular docking.

#![forbid(unsafe_code)]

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
