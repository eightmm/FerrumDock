//! Deterministic host scheduling for a finite, indexed manifest.
//!
//! Workers exchange tickets and safe completion acknowledgements with one
//! event loop. The runtime tracks ownership and in-memory accounting. Workers
//! own the prepared payloads, device context, and provisional output artifacts.
//! Deliver commands to each device owner in issue order. Each command releases
//! its listed idle grids before allocating or using the newly reserved space.

use std::collections::{btree_map::Entry, BTreeMap};
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AttemptId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BatchId(pub u64);

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BatchCompatibilityKey {
    pub scorer_id: String,
    /// Canonical identity of the entire immutable receptor grid.
    pub grid_key: String,
    pub precision: String,
    pub atom_typing_policy: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ShapeClass {
    pub atoms: u32,
    pub torsions: u32,
    pub chains: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScientificBudget {
    pub chains: u32,
    pub search_steps: u64,
    pub max_evaluations: u64,
    pub retained_candidates: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkEstimate {
    pub host_bytes: u64,
    pub staging_bytes: u64,
    pub device_bytes: u64,
    pub output_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskSpec {
    pub id: TaskId,
    pub key: BatchCompatibilityKey,
    pub shape: ShapeClass,
    pub budget: ScientificBudget,
    pub work: WorkEstimate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineConfig {
    pub target_batch: usize,
    pub max_wait: u64,
    pub host_items: usize,
    pub host_bytes: u64,
    pub staging_bytes: u64,
    pub output_items: usize,
    pub output_bytes: u64,
    pub alignment: u64,
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceCapacity {
    pub ordinal: u32,
    pub slots: usize,
    pub bytes: u64,
    pub grid_entries: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceUsage {
    pub host_items: usize,
    /// Includes the currently leased staging bytes.
    pub host_bytes: u64,
    pub staging_bytes: u64,
    pub output_items: usize,
    pub output_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    Capacity,
    Toolkit,
    Chemistry,
    Receptor,
    Device,
    Writer,
    Unadmitted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalStatus {
    Completed,
    Failed(Failure),
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineError {
    DuplicateTask(TaskId),
    UnknownTask(TaskId),
    UnknownDevice(u32),
    Backpressure,
    Oversize,
    Overflow,
    InvalidState,
    Stale,
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateTask(id) => write!(f, "duplicate task {}", id.0),
            Self::UnknownTask(id) => write!(f, "unknown task {}", id.0),
            Self::UnknownDevice(ordinal) => write!(f, "unknown device {ordinal}"),
            Self::Backpressure => f.write_str("pipeline capacity temporarily unavailable"),
            Self::Oversize => f.write_str("request exceeds configured pipeline capacity"),
            Self::Overflow => f.write_str("pipeline size or identifier overflow"),
            Self::InvalidState => f.write_str("event is invalid in the current pipeline state"),
            Self::Stale => f.write_str("acknowledgement does not match an outstanding operation"),
        }
    }
}

impl std::error::Error for PipelineError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchTicket {
    pub id: BatchId,
    pub device: u32,
    /// Workspace credits held for these tasks, excluding all grid allocations.
    pub reserved_device_bytes: u64,
    /// Cache key pinned on the selected device for the life of this batch.
    pub grid_key: String,
    /// Device allocations to release before using this reservation.
    pub evicted_grids: Vec<String>,
    pub tasks: Vec<TaskAttempt>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskAttempt {
    pub id: TaskId,
    pub attempt: AttemptId,
    pub rng_key: u64,
    pub budget: ScientificBudget,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchOutcome {
    Finished(Vec<(TaskId, AttemptId, Result<(), Failure>)>),
    /// The worker confirms that execution never began and its resources are safe.
    PrelaunchOom,
}

#[derive(Debug, Default)]
struct LedgerRow {
    terminal: Option<TerminalStatus>,
    attempts: Vec<AttemptId>,
}

/// One in-memory row per indexed task, with dispatch attempts in creation order.
#[derive(Debug)]
pub struct TaskLedger {
    rows: BTreeMap<TaskId, LedgerRow>,
    unfinished: usize,
}

impl TaskLedger {
    /// Includes failures and cancellations, but excludes outstanding writes.
    pub fn terminal_count(&self) -> usize {
        self.rows.len() - self.unfinished
    }

    pub fn terminal(&self, id: TaskId) -> Option<TerminalStatus> {
        self.rows.get(&id).and_then(|row| row.terminal)
    }

    pub fn attempts(&self, id: TaskId) -> &[AttemptId] {
        self.rows.get(&id).map_or(&[], |row| &row.attempts)
    }

    fn settle(&mut self, id: TaskId, status: TerminalStatus) {
        let row = self.rows.get_mut(&id).expect("indexed task");
        assert!(row.terminal.is_none(), "terminal task rows are immutable");
        row.terminal = Some(status);
        self.unfinished -= 1;
    }
}

#[derive(Debug)]
struct HostLease(u64);

#[derive(Debug)]
struct StagingLease(u64);

/// Capacity for one task's maximum result payload, handed to the writer on success.
#[derive(Debug)]
pub struct ReservedOutputSlot(u64);

/// Host and output credit accounting. Leases are released on safe acknowledgements.
#[derive(Debug)]
pub struct CreditBudget {
    usage: ResourceUsage,
}

impl CreditBudget {
    fn try_reserve(
        &mut self,
        bytes: u64,
        staging_headroom: u64,
        config: PipelineConfig,
    ) -> Result<HostLease, PipelineError> {
        let usage = self.usage;
        let available = config.host_bytes - usage.host_bytes;
        let available_after_drain = config.host_bytes - (usage.host_bytes - usage.staging_bytes);
        if usage.host_items == config.host_items
            || bytes > available
            || staging_headroom > available_after_drain - bytes
        {
            return Err(PipelineError::Backpressure);
        }
        self.usage.host_items += 1;
        self.usage.host_bytes += bytes;
        Ok(HostLease(bytes))
    }

    fn release(&mut self, lease: HostLease) {
        self.usage.host_items -= 1;
        self.usage.host_bytes -= lease.0;
    }

    fn reserve_staging(&mut self, bytes: u64) -> StagingLease {
        self.usage.staging_bytes += bytes;
        self.usage.host_bytes += bytes;
        StagingLease(bytes)
    }

    fn release_staging(&mut self, lease: StagingLease) {
        self.usage.staging_bytes -= lease.0;
        self.usage.host_bytes -= lease.0;
    }

    fn reserve_output(&mut self, bytes: u64) -> ReservedOutputSlot {
        self.usage.output_items += 1;
        self.usage.output_bytes += bytes;
        ReservedOutputSlot(bytes)
    }

    fn release_output(&mut self, slot: ReservedOutputSlot) {
        self.usage.output_items -= 1;
        self.usage.output_bytes -= slot.0;
    }
}

/// A worker's acknowledgement token for a single grid allocation generation.
/// A copied token can acknowledge that generation at most once.
#[derive(Clone, Debug)]
#[must_use]
pub struct GridLoad {
    device: u32,
    key: String,
    generation: Arc<u64>,
    evicted_grids: Vec<String>,
}

impl GridLoad {
    /// Device allocations to release before starting this load.
    pub fn evicted_grids(&self) -> &[String] {
        &self.evicted_grids
    }
}

/// Held by an active batch until its device worker acknowledges safe release.
#[derive(Debug)]
pub struct PinLease {
    key: String,
    generation: u64,
}

#[derive(Debug)]
enum GridState {
    Unloaded,
    Loading(Arc<u64>),
    Ready { generation: u64, pins: usize },
    Failed,
}

#[derive(Debug)]
struct GridEntry {
    bytes: u64,
    state: GridState,
}

/// Device-local immutable grids. Pending loads and ready grids share capacity.
#[derive(Debug, Default)]
pub struct ReceptorGridCache {
    entries: BTreeMap<String, GridEntry>,
    bytes: u64,
    resident: usize,
    pending: usize,
    pins: usize,
}

impl ReceptorGridCache {
    fn ready(&self, key: &str) -> bool {
        self.entries
            .get(key)
            .is_some_and(|entry| matches!(entry.state, GridState::Ready { .. }))
    }

    fn evictions(
        &self,
        mut bytes_needed: u64,
        entry_needed: bool,
        protected: Option<&str>,
    ) -> Result<Vec<String>, PipelineError> {
        if bytes_needed == 0 && !entry_needed {
            return Ok(Vec::new());
        }

        // Evict oldest unpinned allocations first. Plan all evictions before
        // touching the cache so an unsuccessful reservation preserves every entry.
        let mut candidates: Vec<_> = self.evictable(protected).collect();
        candidates.sort_unstable();
        let mut keys = Vec::new();
        for (_, key, reclaimed) in candidates {
            bytes_needed = bytes_needed.saturating_sub(reclaimed);
            keys.push(key.to_owned());
            if bytes_needed == 0 {
                return Ok(keys);
            }
        }
        Err(PipelineError::Backpressure)
    }

    fn evictable<'a>(
        &'a self,
        protected: Option<&'a str>,
    ) -> impl Iterator<Item = (u64, &'a str, u64)> + 'a {
        self.entries.iter().filter_map(move |(key, entry)| {
            if Some(key.as_str()) == protected {
                return None;
            }
            match entry.state {
                GridState::Ready {
                    generation,
                    pins: 0,
                } => Some((generation, key.as_str(), entry.bytes)),
                _ => None,
            }
        })
    }

    fn unload(&mut self, key: &str) {
        let entry = self.entries.get_mut(key).expect("resident grid");
        match entry.state {
            GridState::Ready { pins: 0, .. } => {
                self.bytes -= entry.bytes;
                self.resident -= 1;
                entry.state = GridState::Unloaded;
            }
            _ => unreachable!("only idle ready grids can be unloaded"),
        }
    }

    fn pin(&mut self, key: &str) -> PinLease {
        let entry = self.entries.get_mut(key).expect("ready grid");
        let GridState::Ready { generation, pins } = &mut entry.state else {
            unreachable!("dispatch checked grid readiness");
        };
        *pins += 1;
        self.pins += 1;
        PinLease {
            key: key.to_owned(),
            generation: *generation,
        }
    }

    fn unpin(&mut self, pin: PinLease) {
        let entry = self.entries.get_mut(&pin.key).expect("pinned grid");
        let GridState::Ready { generation, pins } = &mut entry.state else {
            unreachable!("pinned grid remains ready");
        };
        assert_eq!(*generation, pin.generation);
        *pins -= 1;
        self.pins -= 1;
    }

    fn retire(&mut self) {
        debug_assert_eq!(self.pins, 0);
        self.bytes = 0;
        self.resident = 0;
        self.pending = 0;
        for entry in self.entries.values_mut() {
            entry.state = GridState::Unloaded;
        }
    }
}

#[derive(Debug)]
struct DeviceLease {
    ordinal: u32,
    bytes: u64,
    pin: PinLease,
}

#[derive(Debug)]
struct Device {
    capacity: DeviceCapacity,
    live: bool,
    work_bytes: u64,
    occupied_slots: usize,
    cache: ReceptorGridCache,
}

impl Device {
    fn free_bytes(&self) -> u64 {
        self.capacity.bytes - self.work_bytes - self.cache.bytes
    }

    fn can_serve(&self, key: &str, work: u64) -> bool {
        // Until this device's allocation size is declared, work alone can
        // rule it out. A footprint observed on another device is no proof.
        let grid_bytes = self.cache.entries.get(key).map_or(0, |entry| entry.bytes);
        self.capacity.slots > 0
            && self.capacity.grid_entries > 0
            && grid_bytes <= self.capacity.bytes
            && work <= self.capacity.bytes - grid_bytes
    }

    fn reserve(&mut self, grid: &str, bytes: u64) -> DeviceLease {
        self.occupied_slots += 1;
        self.work_bytes += bytes;
        DeviceLease {
            ordinal: self.capacity.ordinal,
            bytes,
            pin: self.cache.pin(grid),
        }
    }

    fn release(&mut self, lease: DeviceLease) {
        self.cache.unpin(lease.pin);
        self.work_bytes -= lease.bytes;
        self.occupied_slots -= 1;
    }
}

/// Owns the selected devices and their per-device slot, memory, and grid state.
#[derive(Debug)]
pub struct DevicePoolRouter {
    devices: BTreeMap<u32, Device>,
}

#[derive(Clone, Copy, Debug)]
enum Dependency {
    Waiting,
    Ready,
    Failed(Failure),
}

impl DevicePoolRouter {
    fn dependency(&self, key: &str, work: u64) -> Dependency {
        let mut failure = Failure::Capacity;
        let mut waiting = false;
        for device in self.devices.values() {
            if !device.can_serve(key, work) {
                continue;
            }
            if !device.live {
                if failure == Failure::Capacity {
                    failure = Failure::Device;
                }
                continue;
            }
            match device.cache.entries.get(key).map(|entry| &entry.state) {
                Some(GridState::Ready { .. }) => return Dependency::Ready,
                Some(GridState::Failed) => failure = Failure::Receptor,
                _ => waiting = true,
            }
        }
        if waiting {
            Dependency::Waiting
        } else {
            Dependency::Failed(failure)
        }
    }
}

#[derive(Debug)]
enum TaskState {
    Preparing,
    WaitingForGrid,
    Ready,
    Executing,
    Writing {
        attempt: AttemptId,
        output: ReservedOutputSlot,
    },
}

impl TaskState {
    fn queued(&self) -> bool {
        matches!(self, Self::WaitingForGrid | Self::Ready)
    }
}

#[derive(Debug)]
struct LiveTask {
    spec: TaskSpec,
    host: HostLease,
    state: TaskState,
    prepared_order: usize,
    ready_since: Option<(u64, usize)>,
    ready_wall: Option<Instant>,
    retry_width: usize,
}

#[derive(Debug)]
struct RunningTask {
    attempt: TaskAttempt,
    output: ReservedOutputSlot,
}

#[derive(Debug)]
struct RunningBatch {
    device: DeviceLease,
    staging: StagingLease,
    tasks: Vec<RunningTask>,
}

#[derive(Debug)]
struct BatchPlan {
    device: u32,
    tasks: Vec<TaskId>,
    staging_bytes: u64,
    device_bytes: u64,
}

/// Groups prepared tasks by their complete compatibility and shape keys.
#[derive(Debug)]
pub struct MicrobatchAssembler<'a> {
    groups: BTreeMap<(&'a BatchCompatibilityKey, Option<ShapeClass>), Vec<&'a LiveTask>>,
}

impl<'a> MicrobatchAssembler<'a> {
    fn new(tasks: &'a BTreeMap<TaskId, LiveTask>, mixed_shapes: bool) -> Self {
        let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for task in tasks.values() {
            if matches!(task.state, TaskState::Ready) {
                groups
                    .entry((&task.spec.key, (!mixed_shapes).then_some(task.spec.shape)))
                    .or_default()
                    .push(task);
            }
        }
        for tasks in groups.values_mut() {
            tasks.sort_unstable_by_key(|task| task.ready_since);
        }
        Self { groups }
    }

    fn plan(&self, pipeline: &StreamingPipeline, now: u64) -> Option<BatchPlan> {
        let config = pipeline.config;
        let usage = pipeline.credits.usage;
        let staging =
            (config.host_bytes - usage.host_bytes).min(config.staging_bytes - usage.staging_bytes);
        let output_items = config.output_items - usage.output_items;
        let output_bytes = config.output_bytes - usage.output_bytes;
        let mut best = None;
        let mut best_rank = None;

        for ((key, _), tasks) in &self.groups {
            let width = tasks
                .iter()
                .map(|task| task.retry_width)
                .min()
                .expect("nonempty group");
            let must_flush = pipeline.closed
                || tasks.len() >= width
                || now - tasks[0].ready_since.expect("ready task").0 >= config.max_wait;
            if !must_flush {
                continue;
            }

            for (&ordinal, device) in &pipeline.router.devices {
                if !device.live
                    || device.occupied_slots == device.capacity.slots
                    || !device.cache.ready(&key.grid_key)
                {
                    continue;
                }
                let reclaimable: u64 = device
                    .cache
                    .evictable(Some(&key.grid_key))
                    .map(|(_, _, bytes)| bytes)
                    .sum();
                let mut free_device = device.free_bytes() + reclaimable;
                let mut free_staging = staging;
                let mut free_output = output_bytes;
                let mut plan = BatchPlan {
                    device: ordinal,
                    tasks: Vec::new(),
                    staging_bytes: 0,
                    device_bytes: 0,
                };
                for task in tasks {
                    if plan.tasks.len() == width.min(output_items) {
                        break;
                    }
                    let work = task.spec.work;
                    if work.device_bytes > free_device
                        || work.staging_bytes > free_staging
                        || work.output_bytes > free_output
                    {
                        continue;
                    }
                    free_device -= work.device_bytes;
                    free_staging -= work.staging_bytes;
                    free_output -= work.output_bytes;
                    plan.tasks.push(task.spec.id);
                    plan.staging_bytes += work.staging_bytes;
                    plan.device_bytes += work.device_bytes;
                }
                if let Some(first) = plan.tasks.first() {
                    let first = &pipeline.tasks[first];
                    let rank = (
                        first.ready_since,
                        std::cmp::Reverse(plan.tasks.len()),
                        ordinal,
                    );
                    if best_rank.is_none_or(|current| rank < current) {
                        best_rank = Some(rank);
                        best = Some(plan);
                    }
                }
            }
        }
        best
    }
}

/// Independently counted scheduler state. One running batch normally owns
/// both a device slot and a grid pin: the counters are not additive. Idle
/// cached grids are not pins. This does not measure CUDA driver allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerUsage {
    pub unfinished: usize,
    pub running_batches: usize,
    pub occupied_slots: usize,
    pub grid_pins: usize,
    pub pending_loads: usize,
    pub work_bytes: u128,
}

/// Single-owner runtime driven by events supplied by the caller.
#[derive(Debug)]
pub struct StreamingPipeline {
    config: PipelineConfig,
    ledger: TaskLedger,
    credits: CreditBudget,
    router: DevicePoolRouter,
    tasks: BTreeMap<TaskId, LiveTask>,
    batches: BTreeMap<BatchId, RunningBatch>,
    closed: bool,
    cancelled: bool,
    now: u64,
    prepared_count: usize,
    ready_count: usize,
    ready_wait: Option<(u64, Duration)>,
    last_load: u64,
    last_batch: u64,
    last_attempt: u64,
}

impl StreamingPipeline {
    /// Indexes the entire finite ID manifest before admitting any task.
    pub fn new(
        config: PipelineConfig,
        devices: Vec<DeviceCapacity>,
        manifest: impl IntoIterator<Item = TaskId>,
    ) -> Result<Self, PipelineError> {
        if config.target_batch == 0 || config.alignment == 0 || devices.is_empty() {
            return Err(PipelineError::InvalidState);
        }

        let mut selected = BTreeMap::new();
        for capacity in devices {
            let Entry::Vacant(slot) = selected.entry(capacity.ordinal) else {
                return Err(PipelineError::InvalidState);
            };
            slot.insert(Device {
                capacity,
                live: true,
                work_bytes: 0,
                occupied_slots: 0,
                cache: ReceptorGridCache::default(),
            });
        }

        let mut rows = BTreeMap::new();
        for id in manifest {
            let Entry::Vacant(row) = rows.entry(id) else {
                return Err(PipelineError::DuplicateTask(id));
            };
            row.insert(LedgerRow::default());
        }
        Ok(Self {
            config,
            ledger: TaskLedger {
                unfinished: rows.len(),
                rows,
            },
            credits: CreditBudget {
                usage: ResourceUsage::default(),
            },
            router: DevicePoolRouter { devices: selected },
            tasks: BTreeMap::new(),
            batches: BTreeMap::new(),
            closed: false,
            cancelled: false,
            now: 0,
            prepared_count: 0,
            ready_count: 0,
            ready_wait: None,
            last_load: 0,
            last_batch: 0,
            last_attempt: 0,
        })
    }

    /// On success the preparation worker owns a host lease until it acknowledges
    /// failure or transfers the prepared payload to the pipeline.
    pub fn admit(&mut self, spec: TaskSpec) -> Result<(), PipelineError> {
        self.admit_pending(&mut Some(spec))
    }

    /// Take the pending task only on success. On error the caller keeps the
    /// original unaligned estimate and owned keys; only backpressure is retryable.
    pub fn admit_pending(&mut self, pending: &mut Option<TaskSpec>) -> Result<(), PipelineError> {
        let spec = pending.as_ref().ok_or(PipelineError::InvalidState)?;
        if self.closed {
            return Err(PipelineError::InvalidState);
        }
        let id = spec.id;
        let row = self
            .ledger
            .rows
            .get(&id)
            .ok_or(PipelineError::UnknownTask(id))?;
        if row.terminal.is_some() || self.tasks.contains_key(&id) {
            return Err(PipelineError::DuplicateTask(id));
        }

        let mut work = spec.work;
        if let Err(error) = self.check_work(&mut work) {
            self.ledger
                .settle(id, TerminalStatus::Failed(Failure::Capacity));
            return Err(error);
        }
        let dependency = self
            .router
            .dependency(&spec.key.grid_key, work.device_bytes);
        if let Dependency::Failed(failure) = dependency {
            self.ledger.settle(id, TerminalStatus::Failed(failure));
            return Err(match failure {
                Failure::Capacity => PipelineError::Oversize,
                _ => PipelineError::InvalidState,
            });
        }

        // Without staging headroom, admitted prepared inputs could consume all
        // host bytes while waiting for a launch that cannot free any of them.
        let staging_headroom = self
            .tasks
            .values()
            .filter(|task| !matches!(task.state, TaskState::Writing { .. }))
            .map(|task| task.spec.work.staging_bytes)
            .max()
            .unwrap_or(0)
            .max(work.staging_bytes);
        let usage = self.credits.usage;
        if usage.output_items == self.config.output_items
            || work.output_bytes > self.config.output_bytes - usage.output_bytes
        {
            return Err(PipelineError::Backpressure);
        }

        let host = self
            .credits
            .try_reserve(work.host_bytes, staging_headroom, self.config)?;
        let mut spec = pending.take().expect("checked pending task");
        spec.work = work;
        self.tasks.insert(
            id,
            LiveTask {
                spec,
                host,
                state: TaskState::Preparing,
                prepared_order: 0,
                ready_since: None,
                ready_wall: None,
                retry_width: self.config.target_batch,
            },
        );
        Ok(())
    }

    fn check_work(&self, work: &mut WorkEstimate) -> Result<(), PipelineError> {
        work.staging_bytes = align_up(work.staging_bytes, self.config.alignment)?;
        work.device_bytes = align_up(work.device_bytes, self.config.alignment)?;
        let host_peak = work
            .host_bytes
            .checked_add(work.staging_bytes)
            .ok_or(PipelineError::Overflow)?;
        if self.config.host_items == 0
            || self.config.output_items == 0
            || host_peak > self.config.host_bytes
            || work.staging_bytes > self.config.staging_bytes
            || work.output_bytes > self.config.output_bytes
        {
            return Err(PipelineError::Oversize);
        }
        Ok(())
    }

    /// Acknowledges that preparation can safely release or transfer its payload.
    /// Event ticks must be nondecreasing across all methods that accept them.
    pub fn finish_preparation(
        &mut self,
        id: TaskId,
        outcome: Result<(), Failure>,
        now: u64,
    ) -> Result<(), PipelineError> {
        let task = self.tasks.get(&id).ok_or(PipelineError::Stale)?;
        if !matches!(task.state, TaskState::Preparing) {
            return Err(PipelineError::Stale);
        }
        self.check_time(now)?;
        self.now = now;
        if self.cancelled {
            self.finish_task(id, TerminalStatus::Cancelled);
        } else if let Err(failure) = outcome {
            self.finish_task(id, TerminalStatus::Failed(failure));
        } else {
            let task = self.tasks.get_mut(&id).expect("preparing task");
            task.state = TaskState::WaitingForGrid;
            task.prepared_order = self.prepared_count;
            // A task can only acknowledge preparation once.
            self.prepared_count += 1;
            self.refresh_queue();
        }
        Ok(())
    }

    /// Reserves a grid entry and its exact immutable allocation on the given
    /// device, evicting idle grids if needed. The worker can begin loading
    /// after receiving the token. An oversize declaration records the footprint
    /// so tasks can stop waiting when no selected device can accommodate them.
    pub fn start_grid_load(
        &mut self,
        device: u32,
        grid_key: &str,
        bytes: u64,
    ) -> Result<GridLoad, PipelineError> {
        if self.cancelled || (self.closed && self.ledger.unfinished == 0) {
            return Err(PipelineError::InvalidState);
        }
        let worker = self
            .router
            .devices
            .get_mut(&device)
            .ok_or(PipelineError::UnknownDevice(device))?;
        if !worker.live
            || worker
                .cache
                .entries
                .get(grid_key)
                .is_some_and(|entry| !matches!(entry.state, GridState::Unloaded))
        {
            return Err(PipelineError::InvalidState);
        }
        if bytes > worker.capacity.bytes || worker.capacity.grid_entries == 0 {
            worker.cache.entries.insert(
                grid_key.to_owned(),
                GridEntry {
                    bytes,
                    state: GridState::Unloaded,
                },
            );
            self.refresh_queue();
            return Err(PipelineError::Oversize);
        }

        let generation = self
            .last_load
            .checked_add(1)
            .ok_or(PipelineError::Overflow)?;
        let evictions = worker.cache.evictions(
            bytes.saturating_sub(worker.free_bytes()),
            worker.cache.resident == worker.capacity.grid_entries,
            None,
        )?;
        for key in &evictions {
            worker.cache.unload(key);
        }
        let generation_token = Arc::new(generation);
        worker.cache.entries.insert(
            grid_key.to_owned(),
            GridEntry {
                bytes,
                state: GridState::Loading(Arc::clone(&generation_token)),
            },
        );
        worker.cache.bytes += bytes;
        worker.cache.resident += 1;
        worker.cache.pending += 1;
        self.last_load = generation;
        self.refresh_queue();

        Ok(GridLoad {
            device,
            key: grid_key.to_owned(),
            generation: generation_token,
            evicted_grids: evictions,
        })
    }

    /// Acknowledges that the grid is ready for use or that a failed allocation
    /// is safe to release. A valid token belongs to one device and runtime.
    pub fn finish_grid_load(
        &mut self,
        load: GridLoad,
        result: Result<(), Failure>,
        now: u64,
    ) -> Result<(), PipelineError> {
        let cache = &mut self
            .router
            .devices
            .get_mut(&load.device)
            .ok_or(PipelineError::Stale)?
            .cache;
        let entry = cache
            .entries
            .get_mut(&load.key)
            .ok_or(PipelineError::Stale)?;
        match &entry.state {
            GridState::Loading(token) if Arc::ptr_eq(token, &load.generation) => {}
            _ => return Err(PipelineError::Stale),
        }
        if now < self.now {
            return Err(PipelineError::InvalidState);
        }

        cache.pending -= 1;
        if result.is_ok() && !self.cancelled {
            entry.state = GridState::Ready {
                generation: *load.generation,
                pins: 0,
            };
        } else {
            cache.bytes -= entry.bytes;
            cache.resident -= 1;
            entry.state = GridState::Failed;
        }
        self.now = now;
        self.refresh_queue();
        Ok(())
    }

    /// Invalidates an idle grid or clears a failed declaration for explicit reload.
    pub fn invalidate_grid(&mut self, device: u32, key: &str) -> Result<(), PipelineError> {
        let worker = self
            .router
            .devices
            .get_mut(&device)
            .ok_or(PipelineError::UnknownDevice(device))?;
        match worker.cache.entries.get(key).map(|entry| &entry.state) {
            Some(GridState::Loading(_) | GridState::Ready { pins: 1.., .. }) => {
                return Err(PipelineError::InvalidState);
            }
            Some(GridState::Ready { .. }) => worker.cache.unload(key),
            _ => {}
        }
        worker.cache.entries.remove(key);
        self.refresh_queue();
        Ok(())
    }

    /// Returns a fully reserved batch or waits for another event or deadline.
    /// The oldest reservable task in an eligible group takes priority. A
    /// reservation may evict idle grids outside that batch's receptor key.
    pub fn dispatch(&mut self, now: u64) -> Result<Option<BatchTicket>, PipelineError> {
        self.dispatch_with_shapes(now, false)
    }

    /// Reserve work for a kernel accepting different ligand shapes under the
    /// same full compatibility key. Per-task resource and scientific budgets
    /// are charged exactly as in homogeneous dispatch.
    pub fn dispatch_mixed_shapes(
        &mut self,
        now: u64,
    ) -> Result<Option<BatchTicket>, PipelineError> {
        self.dispatch_with_shapes(now, true)
    }

    fn dispatch_with_shapes(
        &mut self,
        now: u64,
        mixed_shapes: bool,
    ) -> Result<Option<BatchTicket>, PipelineError> {
        self.check_time(now)?;
        let Some(plan) = MicrobatchAssembler::new(&self.tasks, mixed_shapes).plan(self, now) else {
            self.now = now;
            return Ok(None);
        };

        let batch_id = self
            .last_batch
            .checked_add(1)
            .ok_or(PipelineError::Overflow)?;
        let attempt_count = u64::try_from(plan.tasks.len()).map_err(|_| PipelineError::Overflow)?;
        let last_attempt = self
            .last_attempt
            .checked_add(attempt_count)
            .ok_or(PipelineError::Overflow)?;

        // Planning validated all the counters and selected a ready, pinnable
        // grid. There are no fallible admissions between reservation and ticket.
        let id = BatchId(batch_id);
        let grid_key = self.tasks[&plan.tasks[0]].spec.key.grid_key.clone();
        let worker = self
            .router
            .devices
            .get_mut(&plan.device)
            .expect("selected device");
        let evictions = worker.cache.evictions(
            plan.device_bytes.saturating_sub(worker.free_bytes()),
            false,
            Some(&grid_key),
        )?;
        for key in &evictions {
            worker.cache.unload(key);
        }
        let device = worker.reserve(&grid_key, plan.device_bytes);
        let staging = self.credits.reserve_staging(plan.staging_bytes);
        let mut running = Vec::with_capacity(plan.tasks.len());
        let mut tasks = Vec::with_capacity(plan.tasks.len());
        let dispatched = self.ready_wait.is_some().then(Instant::now);
        for (id, number) in plan
            .tasks
            .into_iter()
            .zip(self.last_attempt + 1..=last_attempt)
        {
            let task = self.tasks.get_mut(&id).expect("selected task");
            let attempt = AttemptId(number);
            let message = TaskAttempt {
                id,
                attempt,
                rng_key: task_rng_key(self.config.seed, id),
                budget: task.spec.budget,
            };
            if let (Some((count, max)), Some(end)) = (&mut self.ready_wait, dispatched) {
                // Bounded by the checked last_attempt above.
                *count += 1;
                *max =
                    (*max).max(end.duration_since(task.ready_wall.expect("profiled ready task")));
            }
            task.state = TaskState::Executing;
            self.ledger
                .rows
                .get_mut(&id)
                .expect("indexed task")
                .attempts
                .push(attempt);
            running.push(RunningTask {
                attempt: message,
                output: self.credits.reserve_output(task.spec.work.output_bytes),
            });
            tasks.push(message);
        }
        self.last_attempt = last_attempt;
        self.last_batch = batch_id;
        self.now = now;
        self.batches.insert(
            id,
            RunningBatch {
                device,
                staging,
                tasks: running,
            },
        );
        if !evictions.is_empty() {
            self.refresh_queue();
        }
        Ok(Some(BatchTicket {
            id,
            device: plan.device,
            reserved_device_bytes: plan.device_bytes,
            grid_key,
            evicted_grids: evictions,
            tasks,
        }))
    }

    /// Acknowledges that the worker no longer uses the batch's device or staging
    /// resources. A finished payload can arrive in any order and must identify
    /// every attempt exactly once. Successful writes are returned in ticket order.
    pub fn complete_batch(
        &mut self,
        batch: BatchId,
        outcome: BatchOutcome,
    ) -> Result<Vec<TaskAttempt>, PipelineError> {
        let running = self.batches.get(&batch).ok_or(PipelineError::Stale)?;
        let outcomes =
            match outcome {
                BatchOutcome::Finished(results) => {
                    if results.len() != running.tasks.len() {
                        return Err(PipelineError::Stale);
                    }
                    let mut by_attempt = BTreeMap::new();
                    for (id, attempt, result) in results {
                        if by_attempt.insert((id, attempt), result).is_some() {
                            return Err(PipelineError::Stale);
                        }
                    }
                    if running.tasks.iter().any(|task| {
                        !by_attempt.contains_key(&(task.attempt.id, task.attempt.attempt))
                    }) {
                        return Err(PipelineError::Stale);
                    }
                    Some(by_attempt)
                }
                BatchOutcome::PrelaunchOom => None,
            };

        let running = self.release_batch(batch);
        let retry_width = running.len() / 2;
        let mut writes = Vec::new();
        for task in running {
            let id = task.attempt.id;
            if self.cancelled {
                self.credits.release_output(task.output);
                self.finish_task(id, TerminalStatus::Cancelled);
                continue;
            }

            match &outcomes {
                Some(results) => match results[&(id, task.attempt.attempt)] {
                    Ok(()) => {
                        self.tasks.get_mut(&id).expect("executing task").state =
                            TaskState::Writing {
                                attempt: task.attempt.attempt,
                                output: task.output,
                            };
                        writes.push(task.attempt);
                    }
                    Err(failure) => {
                        self.credits.release_output(task.output);
                        self.finish_task(id, TerminalStatus::Failed(failure));
                    }
                },
                None => {
                    self.credits.release_output(task.output);
                    if retry_width == 0 {
                        self.finish_task(id, TerminalStatus::Failed(Failure::Capacity));
                    } else {
                        let live = self.tasks.get_mut(&id).expect("executing task");
                        live.state = TaskState::WaitingForGrid;
                        live.retry_width = live.retry_width.min(retry_width);
                    }
                }
            }
        }
        self.refresh_queue();
        Ok(writes)
    }

    /// Acknowledges a writer that has finished using its payload. Output stays
    /// provisional until the ledger marks it Completed. A cancelled writer must
    /// keep its output quarantined even if its local work succeeded.
    pub fn finish_write(
        &mut self,
        id: TaskId,
        attempt: AttemptId,
        outcome: Result<(), Failure>,
    ) -> Result<(), PipelineError> {
        let task = self.tasks.get(&id).ok_or(PipelineError::Stale)?;
        if !matches!(task.state, TaskState::Writing { attempt: active, .. } if active == attempt) {
            return Err(PipelineError::Stale);
        }
        let status = if self.cancelled {
            TerminalStatus::Cancelled
        } else {
            match outcome {
                Ok(()) => TerminalStatus::Completed,
                Err(failure) => TerminalStatus::Failed(failure),
            }
        };
        self.finish_task(id, status);
        Ok(())
    }

    /// Confirms that the selected worker/context was safely drained or destroyed.
    /// Pending grid loads and executing batches on that device are retired here.
    pub fn fail_device(&mut self, ordinal: u32) -> Result<(), PipelineError> {
        let device = self
            .router
            .devices
            .get_mut(&ordinal)
            .ok_or(PipelineError::UnknownDevice(ordinal))?;
        if !device.live {
            return Err(PipelineError::InvalidState);
        }
        device.live = false;

        let batches: Vec<_> = self
            .batches
            .iter()
            .filter_map(|(&id, batch)| (batch.device.ordinal == ordinal).then_some(id))
            .collect();
        let status = if self.cancelled {
            TerminalStatus::Cancelled
        } else {
            TerminalStatus::Failed(Failure::Device)
        };
        for batch in batches {
            for task in self.release_batch(batch) {
                self.credits.release_output(task.output);
                self.finish_task(task.attempt.id, status);
            }
        }
        self.router
            .devices
            .get_mut(&ordinal)
            .expect("selected device")
            .cache
            .retire();
        self.refresh_queue();
        Ok(())
    }

    /// Marks producer EOF and flushes eligible tails while workers drain.
    pub fn close(&mut self) {
        if !self.closed {
            self.closed = true;
            self.settle_indexed(TerminalStatus::Failed(Failure::Unadmitted));
        }
    }

    /// Stops admission and new launches. Worker-owned leases remain until their
    /// safe acknowledgement or explicit confirmation of device teardown.
    pub fn cancel(&mut self) {
        if self.cancelled {
            return;
        }
        self.cancelled = true;
        if !self.closed {
            self.closed = true;
            self.settle_indexed(TerminalStatus::Cancelled);
        }
        let queued: Vec<_> = self
            .tasks
            .iter()
            .filter_map(|(&id, task)| task.state.queued().then_some(id))
            .collect();
        for id in queued {
            self.finish_task(id, TerminalStatus::Cancelled);
        }
    }

    pub fn is_drained(&self) -> bool {
        self.closed
            && self.ledger.unfinished == 0
            && self
                .router
                .devices
                .values()
                .all(|device| device.cache.pending == 0)
    }

    pub fn ledger(&self) -> &TaskLedger {
        &self.ledger
    }

    pub fn resources(&self) -> ResourceUsage {
        self.credits.usage
    }

    /// Independent drain check from the actual leases, not just the live counters.
    pub fn scheduler_usage(&self) -> SchedulerUsage {
        let mut usage = self.wave_usage().0;
        usage.grid_pins = 0;
        usage.pending_loads = 0;
        for device in self.router.devices.values() {
            for entry in device.cache.entries.values() {
                match &entry.state {
                    GridState::Ready { pins, .. } => usage.grid_pins += pins,
                    GridState::Loading(_) => usage.pending_loads += 1,
                    GridState::Failed | GridState::Unloaded => {}
                }
            }
        }
        debug_assert_eq!(usage, self.wave_usage().0);
        usage
    }

    /// Owner-local counts, ready queue depth and charged grid bytes (including
    /// pending reservations). No ledger scan or driver synchronization.
    pub fn wave_usage(&self) -> (SchedulerUsage, usize, u128) {
        let mut grid_bytes = 0;
        let mut usage = SchedulerUsage {
            unfinished: self.ledger.unfinished,
            running_batches: self.batches.len(),
            ..Default::default()
        };
        for device in self.router.devices.values() {
            usage.occupied_slots += device.occupied_slots;
            usage.work_bytes += u128::from(device.work_bytes);
            usage.grid_pins += device.cache.pins;
            usage.pending_loads += device.cache.pending;
            grid_bytes += u128::from(device.cache.bytes);
        }
        // ready_count assigns cumulative ordering tickets, not queue depth.
        // Only admitted, nonterminal tasks are present in this bounded map.
        let ready = self
            .tasks
            .values()
            .filter(|task| matches!(task.state, TaskState::Ready))
            .count();
        (usage, ready, grid_bytes)
    }

    /// Enable monotonic wall timing before any work becomes eligible. This
    /// never changes the logical clock used to select or retry a batch.
    pub fn enable_ready_wait(&mut self) -> Result<(), PipelineError> {
        if self.ready_count != 0 {
            return Err(PipelineError::InvalidState);
        }
        self.ready_wait = Some((0, Duration::ZERO));
        Ok(())
    }

    /// Dispatched attempts and maximum time from first grid eligibility to
    /// dispatch, including retries. None means instrumentation was disabled.
    pub fn ready_wait(&self) -> Option<(u64, Duration)> {
        self.ready_wait
    }

    fn check_time(&self, now: u64) -> Result<(), PipelineError> {
        if now < self.now {
            return Err(PipelineError::InvalidState);
        }
        Ok(())
    }

    fn refresh_queue(&mut self) {
        let mut failed = Vec::new();
        let mut newly_ready = Vec::new();
        for (&id, task) in &mut self.tasks {
            if !task.state.queued() {
                continue;
            }
            match self
                .router
                .dependency(&task.spec.key.grid_key, task.spec.work.device_bytes)
            {
                Dependency::Failed(failure) => failed.push((id, failure)),
                Dependency::Ready => {
                    // Preserve the original eligibility age through OOM retries
                    // and through any eviction after a task first became ready.
                    if task.ready_since.is_none() {
                        newly_ready.push((task.prepared_order, id));
                    }
                    task.state = TaskState::Ready;
                }
                Dependency::Waiting => task.state = TaskState::WaitingForGrid,
            }
        }
        for (id, failure) in failed {
            self.finish_task(id, TerminalStatus::Failed(failure));
        }
        newly_ready.sort_unstable();
        let eligible = (self.ready_wait.is_some() && !newly_ready.is_empty()).then(Instant::now);
        for (_, id) in newly_ready {
            let task = self.tasks.get_mut(&id).expect("ready task");
            task.ready_since = Some((self.now, self.ready_count));
            task.ready_wall = eligible;
            // Each indexed task receives a ready order at most once.
            self.ready_count += 1;
        }
    }

    fn settle_indexed(&mut self, status: TerminalStatus) {
        for (id, row) in &mut self.ledger.rows {
            if row.terminal.is_none() && !self.tasks.contains_key(id) {
                row.terminal = Some(status);
                self.ledger.unfinished -= 1;
            }
        }
    }

    fn finish_task(&mut self, id: TaskId, status: TerminalStatus) {
        let task = self.tasks.remove(&id).expect("admitted task");
        if let TaskState::Writing { output, .. } = task.state {
            self.credits.release_output(output);
        }
        self.credits.release(task.host);
        self.ledger.settle(id, status);
    }

    fn release_batch(&mut self, id: BatchId) -> Vec<RunningTask> {
        let batch = self.batches.remove(&id).expect("active batch");
        self.router
            .devices
            .get_mut(&batch.device.ordinal)
            .expect("selected device")
            .release(batch.device);
        self.credits.release_staging(batch.staging);
        batch.tasks
    }
}

fn align_up(bytes: u64, alignment: u64) -> Result<u64, PipelineError> {
    let remainder = bytes % alignment;
    if remainder == 0 {
        return Ok(bytes);
    }
    bytes
        .checked_add(alignment - remainder)
        .ok_or(PipelineError::Overflow)
}

// Seed policy v1: SplitMix64's add and finalizer, with the run seed and logical
// task ID combined by wrapping addition. Attempts and routing never enter it.
fn task_rng_key(seed: u64, id: TaskId) -> u64 {
    let value = seed.wrapping_add(id.0).wrapping_add(0x9e37_79b9_7f4a_7c15);
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}
