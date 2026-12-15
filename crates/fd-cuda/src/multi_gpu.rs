//! FD-011 multi-GPU device pool: per-ordinal state, VRAM-bounded grid caches,
//! manifest-order reporting and per-device failure isolation.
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
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::num::NonZeroUsize;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};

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
    InvalidDeviceBudget(i32),
    InvalidGridDemand(GridKey),
    WorkerEventsClosed,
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
            Self::InvalidDeviceBudget(ordinal) => {
                write!(
                    f,
                    "expected one positive memory budget for selected device {ordinal}"
                )
            }
            Self::InvalidGridDemand(key) => {
                write!(f, "zero or inconsistent byte demand for grid {key:?}")
            }
            Self::WorkerEventsClosed => f.write_str("device workers closed their event stream"),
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

/// Identity of a cached receptor grid. The caller supplies a canonical
/// receptor identity covering the prepared content, box, spacing, boundary,
/// scorer parameters, typing, precision and grid implementation version.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GridKey {
    pub receptor_id: String,
    /// `CudaScoringProfile as u32`.
    pub profile: u32,
    pub kernel_impl: String,
    pub ptx_sha256: String,
}

impl GridKey {
    pub fn new(receptor_id: impl Into<String>, profile: crate::CudaScoringProfile) -> Self {
        Self::with_kernel(receptor_id, profile, "rust", crate::grid_ptx_sha256())
    }

    pub fn with_kernel(
        receptor_id: impl Into<String>,
        profile: crate::CudaScoringProfile,
        kernel_impl: impl Into<String>,
        ptx_sha256: impl Into<String>,
    ) -> Self {
        Self {
            receptor_id: receptor_id.into(),
            profile: profile as u32,
            kernel_impl: kernel_impl.into(),
            ptx_sha256: ptx_sha256.into(),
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
            while self.stats.resident_bytes > self.capacity - bytes {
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

impl From<MultiGpuError> for TaskError {
    fn from(error: MultiGpuError) -> Self {
        Self::task(error.to_string())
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
    /// No healthy device can accommodate the grid and required workspace.
    CapacityExceeded,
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
        // Each worker's latest claim, read after join to attribute a panic.
        let claims: Vec<AtomicUsize> = slots.iter().map(|_| AtomicUsize::new(usize::MAX)).collect();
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
                    let claim = &claims[slot.index];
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
                            claim.store(i, Ordering::Relaxed);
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
        // Join synchronizes with the workers, so their last claims are visible.
        for ((slot, claim), status) in slots.iter().zip(&claims).zip(&statuses) {
            if *status == DeviceStatus::Panicked {
                if let Some(owner) = slots_of.get_mut(claim.load(Ordering::Relaxed)) {
                    *owner = Some(slot.ordinal);
                }
            }
        }
        let records: Vec<TaskRecord<O>> = records
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                r.unwrap_or_else(|| {
                    // An unrecorded task has an owner only if that worker panicked.
                    let panicked = slots_of[i].is_some();
                    TaskRecord {
                        task_index: i,
                        device: slots_of[i],
                        result: Err(TaskFailure {
                            kind: if panicked {
                                FailureKind::WorkerPanicked
                            } else {
                                FailureKind::NoHealthyDevice
                            },
                            message: if panicked {
                                "a device worker panicked before recording this task".into()
                            } else {
                                "no healthy device claimed this task".into()
                            },
                        }),
                    }
                })
            })
            .collect();

        pool_report(&slots, statuses, records)
    }

    /// Run an event-driven controller with one command mailbox per ordinal.
    /// The controller sends at most one command between Ready/Finished events
    /// and moves only host data. Returning drops the mailboxes and joins the
    /// workers, including any active command.
    pub fn with_workers<C, A, E, F, R>(
        &self,
        make: F,
        drive: impl FnOnce(
            &mut dyn FnMut(i32, WorkerCommand<C>) -> Result<(), WorkerCommand<C>>,
            &mpsc::Receiver<WorkerEvent<A>>,
        ) -> R,
    ) -> R
    where
        C: Send,
        A: Send,
        E: CommandExecutor<C, A>,
        F: Fn(&DeviceSlot) -> Result<E, String> + Sync,
    {
        let slots = self.slots();
        std::thread::scope(|scope| {
            let (events_tx, events_rx) = mpsc::channel();
            let mut mailboxes = BTreeMap::new();
            for slot in &slots {
                let (tx, rx) = mpsc::sync_channel::<WorkerCommand<C>>(1);
                mailboxes.insert(slot.ordinal, tx);
                let events = events_tx.clone();
                let make = &make;
                scope.spawn(move || {
                    let mut active = None;
                    let run = catch_unwind(AssertUnwindSafe(|| {
                        let mut executor = match make(slot) {
                            Ok(executor) => executor,
                            Err(message) => return DeviceStatus::InitFailed(message),
                        };
                        if events.send(WorkerEvent::Ready(slot.ordinal)).is_err() {
                            return DeviceStatus::Healthy;
                        }
                        while let Ok(command) = rx.recv() {
                            let id = command.command_id;
                            active = Some(id);
                            let result = executor.execute(command.payload);
                            if let Err(error) = &result {
                                if error.device_fatal {
                                    return DeviceStatus::Retired(error.message.clone());
                                }
                            }
                            active = None;
                            if events
                                .send(WorkerEvent::Finished(slot.ordinal, id, result))
                                .is_err()
                            {
                                break;
                            }
                        }
                        DeviceStatus::Healthy
                    }));
                    let status = run.unwrap_or(DeviceStatus::Panicked);
                    let _ = events.send(WorkerEvent::Stopped(slot.ordinal, active, status));
                });
            }
            drop(events_tx);
            drive(
                &mut |ordinal, command| match mailboxes.get(&ordinal) {
                    Some(sender) => sender.try_send(command).map_err(|error| match error {
                        mpsc::TrySendError::Full(command)
                        | mpsc::TrySendError::Disconnected(command) => command,
                    }),
                    None => Err(command),
                },
                &events_rx,
            )
        })
    }

    /// Pull prepared jobs dynamically across selected ordinals. Input slice
    /// order defines task identity and publication order; placement can depend
    /// on completion timing. This entry point opts into affinity independent
    /// of the Static/WorkQueue setting used by `run`.
    pub fn run_affinity<T, O, E, F>(
        &self,
        tasks: &[AffinityTask<T>],
        budgets: &[DeviceMemoryBudget],
        policy: AffinityPolicy,
        make: F,
    ) -> Result<PoolReport<O>, MultiGpuError>
    where
        T: Sync,
        O: Send,
        E: AffinityExecutor<T, O>,
        F: Fn(&DeviceSlot) -> Result<E, String> + Sync,
    {
        let slots = self.slots();
        let mut limits = BTreeMap::new();
        for &budget in budgets {
            if budget.bytes == 0
                || !self.config.devices.contains(&budget.ordinal)
                || limits.insert(budget.ordinal, budget.bytes).is_some()
            {
                return Err(MultiGpuError::InvalidDeviceBudget(budget.ordinal));
            }
        }
        let mut routes = BTreeMap::new();
        for slot in &slots {
            let budget = limits
                .get(&slot.ordinal)
                .copied()
                .ok_or(MultiGpuError::InvalidDeviceBudget(slot.ordinal))?;
            routes.insert(slot.ordinal, Route::new(*slot, budget));
        }
        let mut sizes = BTreeMap::new();
        for task in tasks {
            let demand = &task.demand;
            let size = (demand.grid_bytes, demand.build_workspace_bytes);
            if demand.grid_bytes == 0
                || sizes
                    .insert(&demand.key, size)
                    .is_some_and(|old| old != size)
            {
                return Err(MultiGpuError::InvalidGridDemand(demand.key.clone()));
            }
        }

        self.with_workers(
            |slot| {
                Ok(CachedExecutor {
                    executor: make(slot)?,
                    cache: GridCache::new(slot.cache),
                })
            },
            |send, events| drive_affinity(tasks, &slots, routes, policy, send, events),
        )
    }
}

fn pool_report<O>(
    slots: &[DeviceSlot],
    statuses: Vec<DeviceStatus>,
    records: Vec<TaskRecord<O>>,
) -> PoolReport<O> {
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

/// How far a cache hit can bypass older feasible work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffinityPolicy {
    pub lookahead: NonZeroUsize,
    pub max_wait_ticks: u64,
}

impl Default for AffinityPolicy {
    fn default() -> Self {
        Self {
            lookahead: NonZeroUsize::new(8).unwrap(),
            max_wait_ticks: 8,
        }
    }
}

/// One feasible placement. Lower ticks and indices denote earlier readiness.
#[derive(Debug)]
pub struct Offer<P> {
    pub plan: P,
    pub ordinal: i32,
    pub ready_at: u64,
    pub task_index: usize,
    pub resident: bool,
    pub eviction_bytes: u64,
}

impl<P> Offer<P> {
    fn locality(&self) -> (bool, u64, i32) {
        (!self.resident, self.eviction_bytes, self.ordinal)
    }
}

/// Choose among the oldest feasible tasks. Aged work takes precedence over
/// cache preference. Retain only the best placement for each shortlisted task.
pub fn choose_affinity<P>(
    now: u64,
    policy: AffinityPolicy,
    offers: impl IntoIterator<Item = Offer<P>>,
) -> Option<P> {
    let mut shortlist = BTreeMap::<_, Offer<P>>::new();
    for offer in offers {
        let age_key = (offer.ready_at, offer.task_index);
        match shortlist.entry(age_key) {
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                if offer.locality() < entry.get().locality() {
                    entry.insert(offer);
                }
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(offer);
                if shortlist.len() > policy.lookahead.get() {
                    shortlist.pop_last();
                }
            }
        }
    }
    if shortlist
        .first_key_value()
        .is_some_and(|(&(ready_at, _), _)| now.saturating_sub(ready_at) >= policy.max_wait_ticks)
    {
        return shortlist.pop_first().map(|(_, offer)| offer.plan);
    }
    shortlist
        .into_values()
        .min_by_key(|offer| {
            (
                !offer.resident,
                offer.eviction_bytes,
                offer.ready_at,
                offer.task_index,
                offer.ordinal,
            )
        })
        .map(|offer| offer.plan)
}

/// A command and the controller's identifier for its completion.
pub struct WorkerCommand<C> {
    pub command_id: u64,
    pub payload: C,
}

pub enum WorkerEvent<A> {
    Ready(i32),
    Finished(i32, u64, Result<A, TaskError>),
    /// Emitted after device-local state has been dropped. The optional ID
    /// identifies the command abandoned by retirement or a panic.
    Stopped(i32, Option<u64>, DeviceStatus),
}

/// The worker owns all device resources. A returned result means the
/// command's device operations are complete. A fatal error retires the worker.
pub trait CommandExecutor<C, A> {
    fn execute(&mut self, command: C) -> Result<A, TaskError>;
}

/// Total allocatable bytes for one selected ordinal. This budget is separate
/// from, and includes, the bytes charged to its grid cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMemoryBudget {
    pub ordinal: i32,
    pub bytes: u64,
}

/// The exact resident grid bytes and peak temporary allocation for each of
/// two disjoint phases. Include build/upload and execution workspace, even
/// if the caller retains it in several separate CUDA buffers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GridDemand {
    pub key: GridKey,
    pub grid_bytes: u64,
    pub build_workspace_bytes: u64,
    pub execution_workspace_bytes: u64,
}

impl GridDemand {
    fn extra_bytes(&self, resident: bool) -> u64 {
        if resident {
            self.execution_workspace_bytes
        } else {
            self.build_workspace_bytes
                .max(self.execution_workspace_bytes)
        }
    }
}

#[derive(Debug)]
pub struct AffinityTask<T> {
    pub demand: GridDemand,
    pub payload: T,
}

/// Prepared-work adapter for affinity dispatch. The pool owns the cache;
/// builders and executors must keep allocations within the declared demand.
/// The build returns a grid with no remaining temporary allocations.
/// Execution must finish all consumers before returning.
pub trait AffinityExecutor<T, O> {
    type Grid;

    fn build_grid(&mut self, task: &AffinityTask<T>) -> Result<Self::Grid, TaskError>;

    fn execute(
        &mut self,
        task_index: usize,
        task: &AffinityTask<T>,
        grid: &Self::Grid,
    ) -> Result<O, TaskError>;
}

#[derive(Clone)]
struct ResidentGrid {
    key: GridKey,
    bytes: u64,
}

struct Reservation {
    resident: bool,
    evictions: Vec<usize>,
    eviction_bytes: u64,
}

/// Space for the requested grid and temporary allocations is reserved before
/// eviction or launch. The one active command owns the entire device slot.
fn reserve_grid(
    entries: &[ResidentGrid],
    demand: &GridDemand,
    cache_limit: u64,
    device_limit: u64,
) -> Option<Reservation> {
    let hit = entries.iter().position(|entry| entry.key == demand.key);
    let resident = hit.is_some();
    let capacity = device_limit
        .checked_sub(demand.extra_bytes(resident))?
        .min(cache_limit);
    let room_for_others = capacity.checked_sub(demand.grid_bytes)?;
    let mut others = entries
        .iter()
        .enumerate()
        .filter(|(index, _)| Some(*index) != hit)
        .try_fold(0u64, |total, (_, entry)| total.checked_add(entry.bytes))?;
    let mut evictions = Vec::new();
    let mut eviction_bytes = 0;
    for (index, entry) in entries.iter().enumerate() {
        if others <= room_for_others {
            break;
        }
        if Some(index) != hit {
            evictions.push(index);
            eviction_bytes += entry.bytes;
            others -= entry.bytes;
        }
    }
    Some(Reservation {
        resident,
        evictions,
        eviction_bytes,
    })
}

struct AffinityCommand<'a, T> {
    task_index: usize,
    task: &'a AffinityTask<T>,
    reservation: Reservation,
}

struct AffinityReply<O> {
    result: Result<O, TaskError>,
    residents: Vec<ResidentGrid>,
}

struct CachedExecutor<E, G> {
    // Drop device allocations while the owning executor is still alive.
    cache: GridCache<G>,
    executor: E,
}

impl<T, O, E: AffinityExecutor<T, O>> CommandExecutor<AffinityCommand<'_, T>, AffinityReply<O>>
    for CachedExecutor<E, E::Grid>
{
    fn execute(&mut self, cmd: AffinityCommand<'_, T>) -> Result<AffinityReply<O>, TaskError> {
        for index in cmd.reservation.evictions.into_iter().rev() {
            let victim = self.cache.entries.remove(index);
            self.cache.stats.resident_bytes -= victim.bytes;
            self.cache.stats.evictions += 1;
        }
        let demand = &cmd.task.demand;
        let result = self
            .cache
            .get_or_build(&demand.key, demand.grid_bytes, || {
                self.executor.build_grid(cmd.task)
            })
            .and_then(|grid| self.executor.execute(cmd.task_index, cmd.task, grid));
        if let Err(error) = &result {
            if error.device_fatal {
                return Err(error.clone());
            }
        }
        let residents = self
            .cache
            .entries
            .iter()
            .map(|entry| ResidentGrid {
                key: entry.key.clone(),
                bytes: entry.bytes,
            })
            .collect();
        Ok(AffinityReply { result, residents })
    }
}

enum RouteState {
    Starting,
    Idle,
    Active(usize),
    Stopping,
    Stopped(DeviceStatus),
}

struct Route {
    slot: DeviceSlot,
    budget: u64,
    state: RouteState,
    residents: Vec<ResidentGrid>,
}

impl Route {
    fn new(slot: DeviceSlot, budget: u64) -> Self {
        Self {
            slot,
            budget,
            state: RouteState::Starting,
            residents: Vec::new(),
        }
    }

    fn reserve(&self, residents: &[ResidentGrid], demand: &GridDemand) -> Option<Reservation> {
        reserve_grid(
            residents,
            demand,
            self.slot.cache.max_grid_cache_bytes,
            self.budget,
        )
    }
}

fn task_failure<O>(
    task_index: usize,
    device: Option<i32>,
    kind: FailureKind,
    message: String,
) -> TaskRecord<O> {
    TaskRecord {
        task_index,
        device,
        result: Err(TaskFailure { kind, message }),
    }
}

type CommandSender<'a, C> = dyn FnMut(i32, WorkerCommand<C>) -> Result<(), WorkerCommand<C>> + 'a;

fn drive_affinity<'a, T, O>(
    tasks: &'a [AffinityTask<T>],
    slots: &[DeviceSlot],
    mut routes: BTreeMap<i32, Route>,
    policy: AffinityPolicy,
    send: &mut CommandSender<'_, AffinityCommand<'a, T>>,
    events: &mpsc::Receiver<WorkerEvent<AffinityReply<O>>>,
) -> Result<PoolReport<O>, MultiGpuError> {
    let mut records: Vec<Option<TaskRecord<O>>> = (0..tasks.len()).map(|_| None).collect();
    let mut pending = BTreeSet::new();
    for (index, task) in tasks.iter().enumerate() {
        // Caches start empty, and equal keys have equal build demands. A
        // task that cannot fit even on a bare capable device cannot become
        // feasible by waiting for a cached copy on that device.
        if routes
            .values()
            .any(|route| route.reserve(&[], &task.demand).is_some())
        {
            pending.insert(index);
        } else {
            records[index] = Some(task_failure(
                index,
                None,
                FailureKind::CapacityExceeded,
                "no selected device fits the grid and workspace".to_owned(),
            ));
        }
    }
    let mut tick = 0u64;
    loop {
        // Start from all known initialization outcomes so the first offers
        // are based on the configured pool rather than thread startup order.
        let starting = routes
            .values()
            .any(|route| matches!(route.state, RouteState::Starting));
        if !starting {
            let offers = pending
                .iter()
                .filter_map(|&index| {
                    let offers: Vec<_> = routes
                        .values()
                        .filter(|route| matches!(route.state, RouteState::Idle))
                        .filter_map(|route| {
                            let reservation =
                                route.reserve(&route.residents, &tasks[index].demand)?;
                            Some(Offer {
                                ordinal: route.slot.ordinal,
                                ready_at: 0,
                                task_index: index,
                                resident: reservation.resident,
                                eviction_bytes: reservation.eviction_bytes,
                                plan: (route.slot.ordinal, index, reservation),
                            })
                        })
                        .collect();
                    (!offers.is_empty()).then_some(offers)
                })
                .take(policy.lookahead.get())
                .flatten();
            if let Some((ordinal, index, reservation)) = choose_affinity(tick, policy, offers) {
                let command = WorkerCommand {
                    command_id: index as u64,
                    payload: AffinityCommand {
                        task_index: index,
                        task: &tasks[index],
                        reservation,
                    },
                };
                routes.get_mut(&ordinal).unwrap().state = if send(ordinal, command).is_ok() {
                    pending.remove(&index);
                    tick = tick.saturating_add(1);
                    RouteState::Active(index)
                } else {
                    // The work remains claimable. Wait for the worker's
                    // teardown acknowledgement before reporting retirement.
                    RouteState::Stopping
                };
                continue;
            }
        }
        if !starting
            && !routes
                .values()
                .any(|route| matches!(route.state, RouteState::Active(_) | RouteState::Stopping))
        {
            break;
        }

        match events
            .recv()
            .map_err(|_| MultiGpuError::WorkerEventsClosed)?
        {
            WorkerEvent::Ready(ordinal) => {
                routes.get_mut(&ordinal).unwrap().state = RouteState::Idle
            }
            WorkerEvent::Finished(ordinal, command_id, reply) => {
                let route = routes.get_mut(&ordinal).unwrap();
                let RouteState::Active(index) = route.state else {
                    continue;
                };
                if command_id != index as u64 {
                    continue;
                }
                route.state = RouteState::Idle;
                let result = reply.and_then(|reply| {
                    route.residents = reply.residents;
                    reply.result
                });
                records[index] = Some(TaskRecord {
                    task_index: index,
                    device: Some(ordinal),
                    result: result.map_err(|error| TaskFailure {
                        kind: FailureKind::TaskFailed,
                        message: error.message,
                    }),
                });
            }
            WorkerEvent::Stopped(ordinal, command_id, status) => {
                let route = routes.get_mut(&ordinal).unwrap();
                if let RouteState::Active(index) = route.state {
                    debug_assert_eq!(command_id, Some(index as u64));
                    let (kind, reason) = match &status {
                        DeviceStatus::Retired(message) => {
                            (FailureKind::DeviceFault, message.as_str())
                        }
                        _ => (
                            FailureKind::WorkerPanicked,
                            "device worker stopped while executing",
                        ),
                    };
                    records[index] =
                        Some(task_failure(index, Some(ordinal), kind, reason.to_owned()));
                }
                route.residents.clear();
                route.state = RouteState::Stopped(status);
            }
        }
    }
    let healthy = routes
        .values()
        .any(|route| matches!(route.state, RouteState::Idle));
    let (kind, reason) = if healthy {
        (
            FailureKind::CapacityExceeded,
            "no healthy device fits the grid and workspace",
        )
    } else {
        (
            FailureKind::NoHealthyDevice,
            "no healthy device available to claim the task",
        )
    };
    for index in pending {
        records[index] = Some(task_failure(index, None, kind, reason.to_owned()));
    }
    let statuses = slots
        .iter()
        .map(|slot| match &routes[&slot.ordinal].state {
            RouteState::Stopped(status) => status.clone(),
            _ => DeviceStatus::Healthy,
        })
        .collect();
    Ok(pool_report(
        slots,
        statuses,
        records
            .into_iter()
            .map(|row| row.expect("terminal task"))
            .collect(),
    ))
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
    fn default_grid_key_uses_bundled_rust_provenance() {
        let profile = crate::CudaScoringProfile::Vina;
        let hash = crate::grid_ptx_sha256();
        let key = GridKey::new("receptor", profile);
        assert_eq!(
            key,
            GridKey::with_kernel("receptor", profile, "rust", &hash)
        );
        let historical = GridKey::with_kernel("receptor", profile, "cpp", &hash);
        assert_ne!(key, historical);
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

    /// Echoes the task, panicking on every index from the given one on.
    struct PanicsFrom(usize);
    impl DeviceExecutor<u32, u32> for PanicsFrom {
        fn execute(&mut self, i: usize, t: &u32) -> Result<u32, TaskError> {
            assert!(i < self.0, "simulated");
            Ok(*t)
        }
    }

    fn outcomes(r: &PoolReport<u32>) -> Vec<(Option<i32>, Option<FailureKind>)> {
        r.records
            .iter()
            .map(|x| (x.device, x.result.as_ref().err().map(|f| f.kind)))
            .collect()
    }

    fn counts(r: &PoolReport<u32>) -> Vec<(usize, usize)> {
        r.devices.iter().map(|d| (d.completed, d.failed)).collect()
    }

    #[test]
    fn work_queue_panic_keeps_owner_and_leaves_tail_unclaimed() {
        let p = pool(&[3], PartitionMode::WorkQueue);
        let r = p.run(&[10, 11, 12, 13], |_| Ok(PanicsFrom(1)));
        let tail = (None, Some(FailureKind::NoHealthyDevice));
        assert_eq!(
            outcomes(&r),
            [
                (Some(3), None),
                (Some(3), Some(FailureKind::WorkerPanicked)),
                tail,
                tail
            ]
        );
        assert_eq!(r.records[0].result, Ok(10));
        assert_eq!(r.devices[0].status, DeviceStatus::Panicked);
        assert_eq!(counts(&r), [(1, 1)]);

        // A teardown panic follows the last record, so it must not replace it.
        struct PanicsOnDrop;
        impl DeviceExecutor<u32, u32> for PanicsOnDrop {
            fn execute(&mut self, _: usize, t: &u32) -> Result<u32, TaskError> {
                Ok(*t)
            }
        }
        impl Drop for PanicsOnDrop {
            fn drop(&mut self) {
                // Never panic again while already unwinding.
                assert!(std::thread::panicking(), "simulated teardown");
            }
        }
        let tasks = [10, 11, 12];
        let r = p.run(&tasks, |_| Ok(PanicsOnDrop));
        assert_eq!(outcomes(&r), [(Some(3), None); 3]);
        assert!(r.records.iter().zip(tasks).all(|(x, t)| x.result == Ok(t)));
        assert_eq!(r.devices[0].status, DeviceStatus::Panicked);
        assert_eq!(counts(&r), [(tasks.len(), 0)]);
    }

    #[test]
    fn work_queue_init_panic_claims_nothing() {
        let p = pool(&[0, 1], PartitionMode::WorkQueue);
        let r = p.run(&[10, 11], |_| -> Result<PanicsFrom, String> {
            panic!("simulated")
        });
        assert_eq!(
            outcomes(&r),
            [(None, Some(FailureKind::NoHealthyDevice)); 2]
        );
        assert!(r.devices.iter().all(|d| d.status == DeviceStatus::Panicked));
        assert_eq!(counts(&r), [(0, 0), (0, 0)]);
    }

    #[test]
    fn work_queue_attributes_each_of_several_panics() {
        let p = pool(&[0, 1], PartitionMode::WorkQueue);
        // Each worker dies on its first claim, so both claim exactly one task.
        let r = p.run(&[10, 11, 12, 13], |_| Ok(PanicsFrom(0)));
        let got = outcomes(&r);
        let mut owners = [got[0].0, got[1].0];
        owners.sort();
        assert_eq!(owners, [Some(0), Some(1)]);
        assert!(got[..2]
            .iter()
            .all(|x| x.1 == Some(FailureKind::WorkerPanicked)));
        assert_eq!(got[2..], [(None, Some(FailureKind::NoHealthyDevice)); 2]);
        assert_eq!(counts(&r), [(0, 1), (0, 1)]);
    }

    #[test]
    fn work_queue_survivor_completes_everything_but_the_panicked_task() {
        struct PanicsOnZero<'a>(&'a [AtomicUsize]);
        impl DeviceExecutor<u32, u32> for PanicsOnZero<'_> {
            fn execute(&mut self, i: usize, t: &u32) -> Result<u32, TaskError> {
                self.0[i].fetch_add(1, Ordering::SeqCst);
                assert_ne!(i, 0, "simulated");
                Ok(*t)
            }
        }
        let tasks: Vec<u32> = (10..18).collect();
        let runs: Vec<AtomicUsize> = tasks.iter().map(|_| AtomicUsize::new(0)).collect();
        let p = pool(&[3, 5], PartitionMode::WorkQueue);
        let r = p.run(&tasks, |_| Ok(PanicsOnZero(&runs)));
        // Either device may claim task 0. It is that worker's first claim, so
        // the other one always runs the whole tail.
        let (dead, alive) = match r.records[0].device {
            Some(3) => (0, 1),
            Some(5) => (1, 0),
            other => panic!("task 0 has no valid owner: {other:?}"),
        };
        assert_eq!([r.devices[0].ordinal, r.devices[1].ordinal], [3, 5]);
        assert_eq!(r.devices[dead].status, DeviceStatus::Panicked);
        assert_eq!(r.devices[alive].status, DeviceStatus::Healthy);
        let mut expected = vec![(Some(r.devices[alive].ordinal), None); tasks.len()];
        expected[0] = (
            Some(r.devices[dead].ordinal),
            Some(FailureKind::WorkerPanicked),
        );
        assert_eq!(outcomes(&r), expected);
        assert!((1..tasks.len()).all(|i| r.records[i].result == Ok(tasks[i])));
        assert!(runs.iter().all(|c| c.load(Ordering::SeqCst) == 1));
        assert_eq!(counts(&r)[dead], (0, 1));
        assert_eq!(counts(&r)[alive], (tasks.len() - 1, 0));
    }

    #[test]
    fn static_panic_keeps_earlier_success_and_ownership() {
        let p = pool(&[0, 1], PartitionMode::Static);
        // Device 1 owns tasks 1,3,5 and panics on task 3.
        let r = p.run(&[10, 11, 12, 13, 14, 15], |s| {
            Ok(PanicsFrom(if s.ordinal == 1 { 3 } else { usize::MAX }))
        });
        let lost = (Some(1), Some(FailureKind::WorkerPanicked));
        assert_eq!(
            outcomes(&r),
            [
                (Some(0), None),
                (Some(1), None),
                (Some(0), None),
                lost,
                (Some(0), None),
                lost
            ]
        );
        assert_eq!(counts(&r), [(3, 0), (1, 2)]);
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
