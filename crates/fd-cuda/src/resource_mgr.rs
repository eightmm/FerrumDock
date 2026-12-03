//! Strict VRAM and pinned-host budget accounting with admission control.
//!
//! A request is admitted only if it fits in the remaining budget of *both*
//! pools; otherwise it is rejected before any launch or allocation. Leases
//! release exactly once on drop. Budgets are nominal bookkeeping, not measured
//! free memory; callers derive them with [`ResourceBudget::from_device_free`].

use std::error::Error;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceBudget {
    pub vram_bytes: u64,
    pub pinned_bytes: u64,
}

impl ResourceBudget {
    /// Budget from a measured free-VRAM figure, keeping `reserve_bytes` for the
    /// driver, context and other processes.
    pub fn from_device_free(free_vram: u64, reserve_bytes: u64, pinned_bytes: u64) -> Self {
        Self {
            vram_bytes: free_vram.saturating_sub(reserve_bytes),
            pinned_bytes,
        }
    }

    /// Sample the live device budget and retain a reserve for other allocations.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub fn from_live_context(
        context: &crate::CudaContext,
        reserve_bytes: u64,
        pinned_bytes: u64,
    ) -> Result<Self, crate::CudaError> {
        let info = context.memory_info()?;
        Ok(Self::from_device_free(
            info.free_bytes,
            reserve_bytes,
            pinned_bytes,
        ))
    }
}

/// Read the current process's Linux `VmRSS` in bytes.
/// Returns `None` when procfs, the field, or its value is unavailable.
pub fn read_process_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read("/proc/self/status").ok()?;
        parse_process_rss_bytes(&status)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_process_rss_bytes(status: &[u8]) -> Option<u64> {
    let mut matches = status
        .split(|&byte| byte == b'\n')
        .filter_map(|line| line.strip_prefix(b"VmRSS:"));
    let mut fields = std::str::from_utf8(matches.next()?)
        .ok()?
        .split_ascii_whitespace();
    let kib = fields.next()?;
    if !kib.bytes().all(|byte| byte.is_ascii_digit())
        || fields.next() != Some("kB")
        || fields.next().is_some()
        || matches.next().is_some()
    {
        return None;
    }
    kib.parse::<u64>().ok()?.checked_mul(1024)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceRequest {
    pub vram_bytes: u64,
    pub pinned_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pool {
    Vram,
    Pinned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionError {
    EmptyRequest,
    /// The request can never fit, even with every lease released.
    ExceedsBudget {
        pool: Pool,
        requested: u64,
        budget: u64,
    },
    /// Does not fit now; may be admitted after leases are released.
    Insufficient {
        pool: Pool,
        requested: u64,
        available: u64,
    },
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRequest => f.write_str("empty resource request"),
            Self::ExceedsBudget {
                pool,
                requested,
                budget,
            } => {
                write!(
                    f,
                    "{pool:?} request {requested} B exceeds total budget {budget} B"
                )
            }
            Self::Insufficient {
                pool,
                requested,
                available,
            } => {
                write!(
                    f,
                    "{pool:?} request {requested} B exceeds available {available} B"
                )
            }
        }
    }
}
impl Error for AdmissionError {}

#[derive(Debug)]
struct State {
    budget: ResourceBudget,
    used_vram: u64,
    used_pinned: u64,
}

#[derive(Debug, Clone)]
pub struct ResourceManager {
    state: Arc<Mutex<State>>,
}

impl ResourceManager {
    pub fn new(budget: ResourceBudget) -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                budget,
                used_vram: 0,
                used_pinned: 0,
            })),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // Counters are updated atomically under the lock, so a poisoned guard
        // still holds consistent values.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Admit or reject atomically; never partially reserves one pool.
    pub fn try_reserve(&self, request: ResourceRequest) -> Result<ResourceLease, AdmissionError> {
        if request.vram_bytes == 0 && request.pinned_bytes == 0 {
            return Err(AdmissionError::EmptyRequest);
        }
        let mut s = self.lock();
        for (pool, requested, used, budget) in [
            (
                Pool::Vram,
                request.vram_bytes,
                s.used_vram,
                s.budget.vram_bytes,
            ),
            (
                Pool::Pinned,
                request.pinned_bytes,
                s.used_pinned,
                s.budget.pinned_bytes,
            ),
        ] {
            if requested > budget {
                return Err(AdmissionError::ExceedsBudget {
                    pool,
                    requested,
                    budget,
                });
            }
            let available = budget - used;
            if requested > available {
                return Err(AdmissionError::Insufficient {
                    pool,
                    requested,
                    available,
                });
            }
        }
        s.used_vram += request.vram_bytes;
        s.used_pinned += request.pinned_bytes;
        Ok(ResourceLease {
            state: Arc::clone(&self.state),
            request,
        })
    }

    /// `(vram, pinned)` bytes currently leased.
    pub fn in_use(&self) -> (u64, u64) {
        let s = self.lock();
        (s.used_vram, s.used_pinned)
    }
}

/// Holds reserved bytes until dropped. Keep it alive through the last device
/// consumer of the buffers it covers.
#[derive(Debug)]
pub struct ResourceLease {
    state: Arc<Mutex<State>>,
    request: ResourceRequest,
}

impl ResourceLease {
    pub fn request(&self) -> ResourceRequest {
        self.request
    }
}

impl Drop for ResourceLease {
    fn drop(&mut self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.used_vram -= self.request.vram_bytes;
        s.used_pinned -= self.request.pinned_bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::parse_process_rss_bytes;

    #[test]
    fn rss_parser_checks_field_units_duplicates_and_overflow() {
        assert_eq!(
            parse_process_rss_bytes(b"Name:\t\xff\nVmHWM: 42 kB\nVmRSS:\t2048 kB\n"),
            Some(2_097_152)
        );
        assert_eq!(parse_process_rss_bytes(b"VmRSS: 0 kB"), Some(0));
        for status in [
            b"VmHWM: 100 kB".as_slice(),
            b" VmRSS: 10 kB",
            b"VmRSS: 1 MB",
            b"VmRSS: 10 kB extra",
            b"VmRSS: -1 kB",
            b"VmRSS: +1 kB",
            b"VmRSS: 10 kB\nVmRSS: 20 kB",
            b"VmRSS: 18014398509481984 kB",
            b"VmRSS: 18446744073709551616 kB",
        ] {
            assert_eq!(parse_process_rss_bytes(status), None, "{status:?}");
        }
    }
}
