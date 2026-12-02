//! FD-011 multi-GPU device pool: per-ordinal state, VRAM-bounded grid caches,
//! deterministic partitioning and per-device failure isolation.
//!
//! Each configured ordinal owns its own worker thread, executor (for CUDA a
//! [`CudaDeviceWorker`] holding a thread-affine `CudaSession`) and grid cache.
//! No CUDA handle or mutable state crosses ordinals. A device that fails to
//! initialize or reports a device-fatal error is retired: every task it still
//! owned gets an explicit failure record, and no task is ever re-run on a CPU
//! or fabricated as successful. Healthy devices keep completing their tasks.
//!
//! The scheduler is generic over [`DeviceExecutor`], so 2- and 4-device
//! behavior (caching, eviction, mid-run failure) is tested on CPU CI with
//! simulated executors. The scheduler itself performs no CUDA calls.

use crate::CudaError;
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Errors from pool configuration, device validation and cache accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MultiGpuError {
    NoDevices,
    NegativeOrdinal(i32),
    DuplicateOrdinal(i32),
    OrdinalOutOfRange { ordinal: i32, available: Vec<i32> },
    ZeroCacheBudget,
    GridExceedsBudget { needed: u64, capacity: u64 },
    GridSizeOverflow,
    Cuda(CudaError),
}

impl fmt::Display for MultiGpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDevices => f.write_str("multi-GPU pool needs at least one device ordinal"),
            Self::NegativeOrdinal(o) => write!(f, "negative device ordinal {o}"),
            Self::DuplicateOrdinal(o) => write!(f, "duplicate device ordinal {o}"),
            Self::OrdinalOutOfRange { ordinal, available } => {
                write!(f, "device ordinal {ordinal} not in available {available:?}")
            }
            Self::ZeroCacheBudget => f.write_str("max_grid_cache_bytes must be positive"),
            Self::GridExceedsBudget { needed, capacity } => write!(
                f,
                "grid needs {needed} bytes but the per-device cache budget is {capacity}"
            ),
            Self::GridSizeOverflow => f.write_str("grid byte size overflows u64"),
            Self::Cuda(e) => write!(f, "{e}"),
        }
    }
}

impl Error for MultiGpuError {}

impl From<CudaError> for MultiGpuError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}

/// How tasks are assigned to devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PartitionMode {
    /// Task `i` is owned by configured device `i % N`. Fully deterministic;
    /// a retired device's remaining tasks fail rather than migrate.
    #[default]
    Static,
    /// Healthy devices pull the next unclaimed task. Assignment depends on
    /// timing, but results are always indexed by task, and a retired device
    /// stops pulling so healthy devices absorb the remaining work.
    WorkQueue,
}

/// Per-device grid-cache budget: LRU eviction keeps resident bytes within it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridCachePolicy {
    pub max_grid_cache_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiGpuConfig {
    /// Device ordinals in scheduling order; unique and non-negative.
    pub devices: Vec<i32>,
    pub cache: GridCachePolicy,
    pub partition: PartitionMode,
}

impl MultiGpuConfig {
    pub fn new(devices: Vec<i32>, max_grid_cache_bytes: u64) -> Self {
        Self {
            devices,
            cache: GridCachePolicy {
                max_grid_cache_bytes,
            },
            partition: PartitionMode::Static,
        }
    }

    /// Structural validation that needs no driver.
    pub fn validate(&self) -> Result<(), MultiGpuError> {
        if self.devices.is_empty() {
            return Err(MultiGpuError::NoDevices);
        }
        if self.cache.max_grid_cache_bytes == 0 {
            return Err(MultiGpuError::ZeroCacheBudget);
        }
        let mut seen = BTreeSet::new();
        for &o in &self.devices {
            if o < 0 {
                return Err(MultiGpuError::NegativeOrdinal(o));
            }
            if !seen.insert(o) {
                return Err(MultiGpuError::DuplicateOrdinal(o));
            }
        }
        Ok(())
    }
}

/// One configured device: its position in the scheduling order and ordinal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceSlot {
    pub index: usize,
    pub ordinal: i32,
    pub cache: GridCachePolicy,
}

/// Identity of a cached receptor grid (receptor/box identity plus profile).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GridKey {
    pub receptor_id: String,
    /// `CudaScoringProfile as u32`.
    pub profile: u32,
}

impl GridKey {
    pub fn new(receptor_id: impl Into<String>, profile: crate::CudaScoringProfile) -> Self {
        Self {
            receptor_id: receptor_id.into(),
            profile: profile as u32,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub resident_bytes: u64,
    pub peak_resident_bytes: u64,
}

struct CacheEntry<G> {
    key: GridKey,
    bytes: u64,
    value: G,
}

/// Byte-bounded LRU cache. Space is made *before* the build closure runs, so
/// resident grids plus the grid under construction never exceed the budget.
pub struct GridCache<G> {
    capacity: u64,
    /// Least recently used first.
    entries: Vec<CacheEntry<G>>,
    stats: CacheStats,
}

impl<G> GridCache<G> {
    pub fn new(policy: GridCachePolicy) -> Self {
        Self {
            capacity: policy.max_grid_cache_bytes,
            entries: Vec::new(),
            stats: CacheStats::default(),
        }
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    /// Keys from least to most recently used.
    pub fn keys(&self) -> Vec<GridKey> {
        self.entries.iter().map(|e| e.key.clone()).collect()
    }

    /// Return the cached grid for `key` (marking it most recent) or evict LRU
    /// entries to fit `bytes` and build it. A failed build inserts nothing.
    pub fn get_or_build<E: From<MultiGpuError>>(
        &mut self,
        key: &GridKey,
        bytes: u64,
        build: impl FnOnce() -> Result<G, E>,
    ) -> Result<&G, E> {
        if let Some(pos) = self.entries.iter().position(|e| &e.key == key) {
            self.stats.hits += 1;
            let entry = self.entries.remove(pos);
            self.entries.push(entry);
        } else {
            if bytes > self.capacity {
                return Err(MultiGpuError::GridExceedsBudget {
                    needed: bytes,
                    capacity: self.capacity,
                }
                .into());
            }
            self.stats.misses += 1;
            while self.stats.resident_bytes + bytes > self.capacity {
                let victim = self.entries.remove(0);
                self.stats.resident_bytes -= victim.bytes;
                self.stats.evictions += 1;
            }
            let value = build()?;
            self.stats.resident_bytes += bytes;
            self.stats.peak_resident_bytes = self
                .stats
                .peak_resident_bytes
                .max(self.stats.resident_bytes);
            self.entries.push(CacheEntry {
                key: key.clone(),
                bytes,
                value,
            });
        }
        Ok(&self.entries.last().expect("entry just touched").value)
    }
}

/// A task failure reported by an executor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskError {
    pub message: String,
    /// The device can no longer be trusted (context lost, driver fault):
    /// retire it and fail its remaining tasks.
    pub device_fatal: bool,
}

impl TaskError {
    pub fn task(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            device_fatal: false,
        }
    }
    pub fn fatal(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            device_fatal: true,
        }
    }
}

/// Per-device task runner, created and used on that device's worker thread.
pub trait DeviceExecutor<T, O> {
    fn execute(&mut self, task_index: usize, task: &T) -> Result<O, TaskError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureKind {
    /// The owning device failed to initialize.
    DeviceInitFailed,
    /// The task itself failed; the device stayed healthy.
    TaskFailed,
    /// The task failed with a device-fatal error and retired the device.
    DeviceFault,
    /// The owning device was retired before reaching this task.
    DeviceRetired,
    /// The worker panicked while owning or running this task.
    WorkerPanicked,
    /// No healthy device remained to claim this task.
    NoHealthyDevice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskFailure {
    pub kind: FailureKind,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskRecord<O> {
    pub task_index: usize,
    /// Ordinal that ran or owned the task; `None` if none ever claimed it.
    pub device: Option<i32>,
    pub result: Result<O, TaskFailure>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceStatus {
    Healthy,
    InitFailed(String),
    Retired(String),
    Panicked,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceWorkerOutcome {
    pub ordinal: i32,
    pub status: DeviceStatus,
    pub completed: usize,
    pub failed: usize,
}

#[derive(Debug)]
pub struct PoolReport<O> {
    /// One record per task, in task order.
    pub records: Vec<TaskRecord<O>>,
    /// One outcome per configured device, in configuration order.
    pub devices: Vec<DeviceWorkerOutcome>,
}

impl<O> PoolReport<O> {
    pub fn all_succeeded(&self) -> bool {
        self.records.iter().all(|r| r.result.is_ok())
    }
}

/// Validated set of devices. Holds no CUDA handles; executors own those.
#[derive(Debug, Clone)]
pub struct MultiGpuPool {
    config: MultiGpuConfig,
}

impl MultiGpuPool {
    /// Validate `config` and check every ordinal against the live driver.
    pub fn new(config: MultiGpuConfig) -> Result<Self, MultiGpuError> {
        config.validate()?;
        let available: Vec<i32> = crate::probe_cuda_devices()?
            .into_iter()
            .map(|d| d.ordinal)
            .collect();
        Self::with_available_ordinals(config, &available)
    }

    /// As [`Self::new`] against a caller-supplied ordinal list (simulation).
    pub fn with_available_ordinals(
        config: MultiGpuConfig,
        available: &[i32],
    ) -> Result<Self, MultiGpuError> {
        config.validate()?;
        for &ordinal in &config.devices {
            if !available.contains(&ordinal) {
                return Err(MultiGpuError::OrdinalOutOfRange {
                    ordinal,
                    available: available.to_vec(),
                });
            }
        }
        Ok(Self { config })
    }

    pub fn config(&self) -> &MultiGpuConfig {
        &self.config
    }

    pub fn slots(&self) -> Vec<DeviceSlot> {
        self.config
            .devices
            .iter()
            .enumerate()
            .map(|(index, &ordinal)| DeviceSlot {
                index,
                ordinal,
                cache: self.config.cache,
            })
            .collect()
    }

    /// Run `tasks` across the devices. `make_executor` runs on each device's
    /// own worker thread, so thread-affine CUDA state never moves threads.
    pub fn run<T, O, E, F>(&self, tasks: &[T], make_executor: F) -> PoolReport<O>
    where
        T: Sync,
        O: Send,
        E: DeviceExecutor<T, O>,
        F: Fn(&DeviceSlot) -> Result<E, String> + Sync,
    {
        let slots = self.slots();
        let n = slots.len();
        let records: Mutex<Vec<Option<TaskRecord<O>>>> =
            Mutex::new((0..tasks.len()).map(|_| None).collect());
        let cursor = AtomicUsize::new(0);
        let mode = self.config.partition;
        let put = |rec: TaskRecord<O>| {
            let idx = rec.task_index;
            records.lock().unwrap_or_else(|e| e.into_inner())[idx] = Some(rec);
        };

        let statuses: Vec<DeviceStatus> = std::thread::scope(|scope| {
            let handles: Vec<_> = slots
                .iter()
                .map(|slot| {
                    let (put, make, cursor) = (&put, &make_executor, &cursor);
                    scope.spawn(move || {
                        let fail = |i: usize, kind, message: &str| {
                            put(TaskRecord {
                                task_index: i,
                                device: Some(slot.ordinal),
                                result: Err(TaskFailure {
                                    kind,
                                    message: message.to_string(),
                                }),
                            })
                        };
                        let owned = |i: usize| i % n == slot.index;
                        let mut executor = match make(slot) {
                            Ok(e) => e,
                            Err(msg) => {
                                if mode == PartitionMode::Static {
                                    for i in (0..tasks.len()).filter(|&i| owned(i)) {
                                        fail(i, FailureKind::DeviceInitFailed, &msg);
                                    }
                                }
                                return DeviceStatus::InitFailed(msg);
                            }
                        };
                        let mut retired: Option<String> = None;
                        let mut static_iter = (0..tasks.len()).filter(|&i| owned(i));
                        loop {
                            let next = match mode {
                                PartitionMode::Static => static_iter.next(),
                                PartitionMode::WorkQueue if retired.is_some() => None,
                                PartitionMode::WorkQueue => {
                                    let i = cursor.fetch_add(1, Ordering::SeqCst);
                                    (i < tasks.len()).then_some(i)
                                }
                            };
                            let Some(i) = next else { break };
                            if let Some(reason) = &retired {
                                fail(i, FailureKind::DeviceRetired, reason);
                                continue;
                            }
                            match executor.execute(i, &tasks[i]) {
                                Ok(out) => put(TaskRecord {
                                    task_index: i,
                                    device: Some(slot.ordinal),
                                    result: Ok(out),
                                }),
                                Err(e) if e.device_fatal => {
                                    fail(i, FailureKind::DeviceFault, &e.message);
                                    retired = Some(e.message);
                                }
                                Err(e) => fail(i, FailureKind::TaskFailed, &e.message),
                            }
                        }
                        match retired {
                            Some(msg) => DeviceStatus::Retired(msg),
                            None => DeviceStatus::Healthy,
                        }
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(DeviceStatus::Panicked))
                .collect()
        });

        let mut slots_of = vec![None; tasks.len()];
        for (i, s) in slots_of.iter_mut().enumerate() {
            if mode == PartitionMode::Static {
                *s = Some(slots[i % n].ordinal);
            }
        }
        let records: Vec<TaskRecord<O>> = records
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                r.unwrap_or_else(|| {
                    let any_panic = statuses.contains(&DeviceStatus::Panicked);
                    TaskRecord {
                        task_index: i,
                        device: slots_of[i],
                        result: Err(TaskFailure {
                            kind: if any_panic {
                                FailureKind::WorkerPanicked
                            } else {
                                FailureKind::NoHealthyDevice
                            },
                            message: if any_panic {
                                "a device worker panicked before recording this task".into()
                            } else {
                                "no healthy device claimed this task".into()
                            },
                        }),
                    }
                })
            })
            .collect();

        let devices = slots
            .iter()
            .zip(statuses)
            .map(|(slot, status)| {
                let mine = records.iter().filter(|r| r.device == Some(slot.ordinal));
                let (mut completed, mut failed) = (0, 0);
                for r in mine {
                    if r.result.is_ok() {
                        completed += 1;
                    } else {
                        failed += 1;
                    }
                }
                DeviceWorkerOutcome {
                    ordinal: slot.ordinal,
                    status,
                    completed,
                    failed,
                }
            })
            .collect();
        PoolReport { records, devices }
    }
}

/// Live per-ordinal worker state: one `CudaSession` and one grid cache.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub struct CudaDeviceWorker {
    slot: DeviceSlot,
    session: crate::CudaSession,
    cache: GridCache<crate::GpuReceptorGrid>,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl CudaDeviceWorker {
    pub fn new(slot: &DeviceSlot) -> Result<Self, MultiGpuError> {
        Ok(Self {
            slot: *slot,
            session: crate::CudaSession::new(slot.ordinal)?,
            cache: GridCache::new(slot.cache),
        })
    }

    pub fn slot(&self) -> &DeviceSlot {
        &self.slot
    }

    pub fn session(&self) -> &crate::CudaSession {
        &self.session
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    pub fn cached_keys(&self) -> Vec<GridKey> {
        self.cache.keys()
    }

    /// Exact device bytes of a grid with `header` (values plus header).
    pub fn grid_bytes(header: &crate::FdGridHeaderF32) -> Result<u64, MultiGpuError> {
        [header.nx, header.ny, header.nz, header.num_types]
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(u64::from(d)))
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(std::mem::size_of::<crate::FdGridHeaderF32>() as u64))
            .ok_or(MultiGpuError::GridSizeOverflow)
    }

    /// Run `f` with this ordinal's session and the cached grid for `key`,
    /// building the grid on this ordinal on a miss.
    pub fn with_grid<R>(
        &mut self,
        key: &GridKey,
        header: crate::FdGridHeaderF32,
        receptor_sites: &[crate::FdAtomSiteF32],
        weights: crate::FdVinaWeightsF32,
        profile: crate::CudaScoringProfile,
        f: impl FnOnce(&crate::CudaSession, &crate::GpuReceptorGrid) -> R,
    ) -> Result<R, MultiGpuError> {
        let bytes = Self::grid_bytes(&header)?;
        let session = &self.session;
        let grid = self.cache.get_or_build(key, bytes, || {
            session
                .build_grid_on_device(header, receptor_sites, weights, profile)
                .map(|(g, _)| g)
                .map_err(MultiGpuError::from)
        })?;
        Ok(f(session, grid))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn pool(devices: &[i32], mode: PartitionMode) -> MultiGpuPool {
        let mut cfg = MultiGpuConfig::new(devices.to_vec(), 100);
        cfg.partition = mode;
        MultiGpuPool::with_available_ordinals(cfg, &[0, 1, 2, 3, 4, 5]).unwrap()
    }

    #[test]
    fn config_rejects_bad_ordinals() {
        let v = |d: Vec<i32>, b| MultiGpuConfig::new(d, b).validate();
        assert_eq!(v(vec![], 1), Err(MultiGpuError::NoDevices));
        assert_eq!(v(vec![0, 1, 0], 1), Err(MultiGpuError::DuplicateOrdinal(0)));
        assert_eq!(v(vec![0, -1], 1), Err(MultiGpuError::NegativeOrdinal(-1)));
        assert_eq!(v(vec![0], 0), Err(MultiGpuError::ZeroCacheBudget));
        let err = MultiGpuPool::with_available_ordinals(MultiGpuConfig::new(vec![0, 7], 1), &[0]);
        assert!(matches!(
            err.unwrap_err(),
            MultiGpuError::OrdinalOutOfRange { ordinal: 7, .. }
        ));
    }

    #[test]
    fn lru_cache_evicts_within_budget() {
        let mut c: GridCache<u32> = GridCache::new(GridCachePolicy {
            max_grid_cache_bytes: 100,
        });
        let k = |s: &str| GridKey::new(s, crate::CudaScoringProfile::Vina);
        let b = |c: &mut GridCache<u32>, name: &str, bytes| {
            c.get_or_build::<MultiGpuError>(&k(name), bytes, || Ok(1))
                .map(|_| ())
        };
        b(&mut c, "a", 40).unwrap();
        b(&mut c, "b", 40).unwrap();
        b(&mut c, "a", 40).unwrap(); // hit; b becomes LRU
        b(&mut c, "c", 40).unwrap(); // evicts b
        assert_eq!(c.keys(), vec![k("a"), k("c")]);
        let s = c.stats();
        assert_eq!((s.hits, s.misses, s.evictions), (1, 3, 1));
        assert_eq!((s.resident_bytes, s.peak_resident_bytes), (80, 80));
        assert_eq!(
            b(&mut c, "huge", 101),
            Err(MultiGpuError::GridExceedsBudget {
                needed: 101,
                capacity: 100
            })
        );
        // Failed build inserts nothing and leaves accounting consistent.
        let r = c.get_or_build::<MultiGpuError>(&k("x"), 90, || Err(MultiGpuError::NoDevices));
        assert!(r.is_err());
        assert_eq!(c.stats().resident_bytes, 0);
        assert!(c.keys().is_empty());
    }

    struct Sim {
        ordinal: i32,
        fail_on: Option<(usize, bool)>,
    }
    impl DeviceExecutor<u32, (i32, u32)> for Sim {
        fn execute(&mut self, i: usize, t: &u32) -> Result<(i32, u32), TaskError> {
            match self.fail_on {
                Some((at, fatal)) if at == i => Err(if fatal {
                    TaskError::fatal("xid 79")
                } else {
                    TaskError::task("bad input")
                }),
                _ => Ok((self.ordinal, t * 10)),
            }
        }
    }

    #[test]
    fn static_partition_is_deterministic_on_two_and_four_devices() {
        let tasks: Vec<u32> = (0..9).collect();
        for devs in [vec![0, 1], vec![3, 1, 2, 0]] {
            let p = pool(&devs, PartitionMode::Static);
            let r1 = p.run(&tasks, |s| {
                Ok(Sim {
                    ordinal: s.ordinal,
                    fail_on: None,
                })
            });
            assert!(r1.all_succeeded());
            for rec in &r1.records {
                let (ord, v) = *rec.result.as_ref().unwrap();
                assert_eq!(ord, devs[rec.task_index % devs.len()]);
                assert_eq!(v, tasks[rec.task_index] * 10);
                assert_eq!(rec.device, Some(ord));
            }
            assert_eq!(r1.devices.iter().map(|d| d.completed).sum::<usize>(), 9);
        }
    }

    #[test]
    fn mid_run_fatal_failure_is_isolated_in_static_mode() {
        let tasks: Vec<u32> = (0..8).collect();
        let p = pool(&[0, 1], PartitionMode::Static);
        // Device 1 owns tasks 1,3,5,7 and dies on task 3.
        let r = p.run(&tasks, |s| {
            Ok(Sim {
                ordinal: s.ordinal,
                fail_on: (s.ordinal == 1).then_some((3, true)),
            })
        });
        let kind = |i: usize| r.records[i].result.as_ref().err().map(|f| f.kind);
        assert!([0, 2, 4, 6].iter().all(|&i| r.records[i].result.is_ok()));
        assert!(r.records[1].result.is_ok());
        assert_eq!(kind(3), Some(FailureKind::DeviceFault));
        assert_eq!(kind(5), Some(FailureKind::DeviceRetired));
        assert_eq!(kind(7), Some(FailureKind::DeviceRetired));
        assert_eq!(r.devices[0].status, DeviceStatus::Healthy);
        assert_eq!(r.devices[0].completed, 4);
        assert_eq!(r.devices[1].status, DeviceStatus::Retired("xid 79".into()));
        assert_eq!((r.devices[1].completed, r.devices[1].failed), (1, 3));
    }

    #[test]
    fn non_fatal_task_error_keeps_device_healthy() {
        let tasks: Vec<u32> = (0..4).collect();
        let p = pool(&[0, 1], PartitionMode::Static);
        let r = p.run(&tasks, |s| {
            Ok(Sim {
                ordinal: s.ordinal,
                fail_on: (s.ordinal == 0).then_some((0, false)),
            })
        });
        assert_eq!(
            r.records[0].result.as_ref().unwrap_err().kind,
            FailureKind::TaskFailed
        );
        assert!(r.records[2].result.is_ok());
        assert_eq!(r.devices[0].status, DeviceStatus::Healthy);
    }

    #[test]
    fn init_failure_fails_owned_tasks_without_fallback() {
        let tasks: Vec<u32> = (0..8).collect();
        let p = pool(&[0, 1, 2, 3], PartitionMode::Static);
        let r = p.run(&tasks, |s| {
            if s.ordinal == 2 {
                Err("cuCtxCreate failed".to_string())
            } else {
                Ok(Sim {
                    ordinal: s.ordinal,
                    fail_on: None,
                })
            }
        });
        for rec in &r.records {
            if rec.task_index % 4 == 2 {
                let f = rec.result.as_ref().unwrap_err();
                assert_eq!(f.kind, FailureKind::DeviceInitFailed);
                assert_eq!(rec.device, Some(2));
            } else {
                assert!(rec.result.is_ok());
            }
        }
        assert!(matches!(r.devices[2].status, DeviceStatus::InitFailed(_)));
    }

    #[test]
    fn work_queue_runs_every_task_once_and_reports_total_outage() {
        let tasks: Vec<u32> = (0..40).collect();
        let p = pool(&[0, 1, 2, 3], PartitionMode::WorkQueue);
        let ran = AtomicUsize::new(0);
        let r = p.run(&tasks, |s| {
            ran.fetch_add(1, Ordering::SeqCst);
            Ok(Sim {
                ordinal: s.ordinal,
                fail_on: None,
            })
        });
        assert!(r.all_succeeded());
        assert_eq!(ran.load(Ordering::SeqCst), 4);

        // All devices dead: every task gets an explicit failure.
        let r = p.run(&tasks, |_| -> Result<Sim, String> { Err("down".into()) });
        assert!(r
            .records
            .iter()
            .all(|rec| rec.result.as_ref().unwrap_err().kind == FailureKind::NoHealthyDevice));
    }

    struct Dies;
    impl DeviceExecutor<u32, u32> for Dies {
        fn execute(&mut self, _: usize, _: &u32) -> Result<u32, TaskError> {
            Err(TaskError::fatal("lost"))
        }
    }

    #[test]
    fn work_queue_fatal_device_stops_pulling() {
        struct Mixed(i32);
        impl DeviceExecutor<u32, u32> for Mixed {
            fn execute(&mut self, i: usize, t: &u32) -> Result<u32, TaskError> {
                if self.0 == 1 {
                    Dies.execute(i, t)
                } else {
                    Ok(*t)
                }
            }
        }
        let tasks: Vec<u32> = (0..30).collect();
        let p = pool(&[0, 1], PartitionMode::WorkQueue);
        let r = p.run(&tasks, |s| Ok(Mixed(s.ordinal)));
        let failed: Vec<_> = r.records.iter().filter(|x| x.result.is_err()).collect();
        // Device 1 claims at most one task, which fails; nothing else fails.
        assert!(failed.len() <= 1);
        assert!(failed
            .iter()
            .all(|x| x.result.as_ref().unwrap_err().kind == FailureKind::DeviceFault));
        assert_eq!(r.records.len(), 30);
    }

    #[test]
    fn worker_panic_is_reported_not_propagated() {
        struct Boom;
        impl DeviceExecutor<u32, u32> for Boom {
            fn execute(&mut self, i: usize, t: &u32) -> Result<u32, TaskError> {
                if i == 1 {
                    panic!("simulated");
                }
                Ok(*t)
            }
        }
        let tasks: Vec<u32> = (0..4).collect();
        let p = pool(&[0, 1], PartitionMode::Static);
        let r = p.run(&tasks, |_| Ok(Boom));
        assert!(r.records[0].result.is_ok() && r.records[2].result.is_ok());
        assert_eq!(
            r.records[1].result.as_ref().unwrap_err().kind,
            FailureKind::WorkerPanicked
        );
        assert_eq!(r.devices[1].status, DeviceStatus::Panicked);
    }

    /// Simulated per-device caching: each device caches independently.
    #[test]
    fn per_device_caches_are_independent() {
        struct CachingSim {
            cache: GridCache<()>,
        }
        impl DeviceExecutor<(&'static str, u64), (u64, u64)> for CachingSim {
            fn execute(
                &mut self,
                _: usize,
                (name, bytes): &(&'static str, u64),
            ) -> Result<(u64, u64), TaskError> {
                let key = GridKey::new(*name, crate::CudaScoringProfile::Vina);
                self.cache
                    .get_or_build::<MultiGpuError>(&key, *bytes, || Ok(()))
                    .map_err(|e| TaskError::task(e.to_string()))?;
                let s = self.cache.stats();
                Ok((s.misses, s.evictions))
            }
        }
        // Budget 100, grids of 60: the second distinct grid on a device evicts.
        let tasks = [
            ("a", 60),
            ("a", 60),
            ("b", 60),
            ("b", 60),
            ("a", 60),
            ("b", 60),
        ];
        let p = pool(&[0, 1], PartitionMode::Static);
        let r = p.run(&tasks, |s| {
            Ok(CachingSim {
                cache: GridCache::new(s.cache),
            })
        });
        // Device 0 sees tasks 0,2,4 = a,b,a; device 1 sees 1,3,5 = a,b,b.
        let out: Vec<_> = r
            .records
            .iter()
            .map(|x| *x.result.as_ref().unwrap())
            .collect();
        assert_eq!((out[0], out[2], out[4]), ((1, 0), (2, 1), (3, 2)));
        assert_eq!((out[1], out[3], out[5]), ((1, 0), (2, 1), (2, 1)));
    }
}
