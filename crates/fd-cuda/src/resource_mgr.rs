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
