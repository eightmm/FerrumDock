//! Receptor-grouped batch screening scheduler and deterministic multi-device
//! work-queue partitioning (FD-010 / FD-011).

use fd_core::Vec3;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::hash::{Hash, Hasher};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchedulerError {
    EmptyJobs,
    EmptyDevicePool,
    DuplicateJobId(String),
    DuplicateDeviceOrdinal(i32),
    InvalidDeviceOrdinal(i32),
    InvalidConfig(&'static str),
    MemoryBudgetExceeded {
        job_id: String,
        required_bytes: u64,
        limit_bytes: u64,
    },
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyJobs => f.write_str("screening job list must not be empty"),
            Self::EmptyDevicePool => f.write_str("device pool must contain at least one ordinal"),
            Self::DuplicateJobId(id) => write!(f, "duplicate screening job ID: {id:?}"),
            Self::DuplicateDeviceOrdinal(ord) => {
                write!(f, "duplicate GPU device ordinal: {ord}")
            }
            Self::InvalidDeviceOrdinal(ord) => {
                write!(f, "invalid negative GPU device ordinal: {ord}")
            }
            Self::InvalidConfig(msg) => f.write_str(msg),
            Self::MemoryBudgetExceeded {
                job_id,
                required_bytes,
                limit_bytes,
            } => write!(
                f,
                "job {job_id:?} requires {required_bytes} bytes, exceeding device limit {limit_bytes}"
            ),
        }
    }
}

impl std::error::Error for SchedulerError {}

fn canonical_f64_bits(v: f64) -> u64 {
    (v + 0.0).to_bits()
}

/// Complete scientific identity of a precomputed receptor grid.
///
/// Cross-receptor grid reuse is forbidden unless every field matches.
#[derive(Clone, Debug)]
pub struct ReceptorKey {
    pub receptor_id: String,
    pub receptor_sha256: String,
    pub receptor_site_fingerprint: u64,
    pub typing_policy: String,
    pub scorer_name: String,
    pub box_center: Vec3,
    pub box_size: Vec3,
    pub box_penalty_stiffness: f64,
    pub spacing_angstrom: f64,
    pub precision: String,
}

impl ReceptorKey {
    pub fn validate(&self) -> Result<(), SchedulerError> {
        if self.receptor_id.is_empty()
            || self.receptor_sha256.is_empty()
            || self.typing_policy.is_empty()
            || self.scorer_name.is_empty()
            || self.precision.is_empty()
        {
            return Err(SchedulerError::InvalidConfig(
                "receptor key strings must be non-empty",
            ));
        }
        if !self.box_center.is_finite()
            || !self.box_size.is_finite()
            || self.box_size.x <= 0.0
            || self.box_size.y <= 0.0
            || self.box_size.z <= 0.0
        {
            return Err(SchedulerError::InvalidConfig(
                "receptor key search box must be finite and positive",
            ));
        }
        if !self.box_penalty_stiffness.is_finite()
            || self.box_penalty_stiffness < 0.0
            || !self.spacing_angstrom.is_finite()
            || self.spacing_angstrom <= 0.0
        {
            return Err(SchedulerError::InvalidConfig(
                "receptor key stiffness and spacing must be finite and valid",
            ));
        }
        Ok(())
    }

    fn float_bits(&self) -> [u64; 8] {
        [
            self.box_center.x,
            self.box_center.y,
            self.box_center.z,
            self.box_size.x,
            self.box_size.y,
            self.box_size.z,
            self.box_penalty_stiffness,
            self.spacing_angstrom,
        ]
        .map(canonical_f64_bits)
    }
}

impl PartialEq for ReceptorKey {
    fn eq(&self, other: &Self) -> bool {
        self.receptor_id == other.receptor_id
            && self.receptor_sha256 == other.receptor_sha256
            && self.receptor_site_fingerprint == other.receptor_site_fingerprint
            && self.typing_policy == other.typing_policy
            && self.scorer_name == other.scorer_name
            && self.precision == other.precision
            && self.float_bits() == other.float_bits()
    }
}

impl Eq for ReceptorKey {}

impl PartialOrd for ReceptorKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ReceptorKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.receptor_id
            .cmp(&other.receptor_id)
            .then_with(|| self.receptor_sha256.cmp(&other.receptor_sha256))
            .then_with(|| {
                self.receptor_site_fingerprint
                    .cmp(&other.receptor_site_fingerprint)
            })
            .then_with(|| self.typing_policy.cmp(&other.typing_policy))
            .then_with(|| self.scorer_name.cmp(&other.scorer_name))
            .then_with(|| self.precision.cmp(&other.precision))
            .then_with(|| self.float_bits().cmp(&other.float_bits()))
    }
}

impl Hash for ReceptorKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.receptor_id.hash(state);
        self.receptor_sha256.hash(state);
        self.receptor_site_fingerprint.hash(state);
        self.typing_policy.hash(state);
        self.scorer_name.hash(state);
        self.precision.hash(state);
        self.float_bits().hash(state);
    }
}

/// One ligand-receptor screening job submitted to the batch scheduler.
#[derive(Clone, Debug, PartialEq)]
pub struct ScreeningJob {
    pub job_id: String,
    pub ligand_id: String,
    pub ligand_sha256: String,
    pub receptor: ReceptorKey,
    pub ligand_heavy_atoms: usize,
    pub active_torsions: usize,
    pub num_chains: usize,
    pub estimated_evaluations: u64,
    pub estimated_grid_bytes: u64,
    pub estimated_ligand_bytes: u64,
}

impl ScreeningJob {
    pub fn validate(&self) -> Result<(), SchedulerError> {
        if self.job_id.is_empty() || self.ligand_id.is_empty() {
            return Err(SchedulerError::InvalidConfig(
                "job_id and ligand_id must be non-empty",
            ));
        }
        self.receptor.validate()?;
        if self.ligand_heavy_atoms == 0
            || self.num_chains == 0
            || self.estimated_evaluations == 0
            || self.estimated_grid_bytes == 0
        {
            return Err(SchedulerError::InvalidConfig(
                "heavy atoms, chains, evaluations, and grid bytes must be positive",
            ));
        }
        Ok(())
    }

    pub fn estimated_work_units(&self) -> u64 {
        self.estimated_evaluations
            .saturating_mul(self.ligand_heavy_atoms as u64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReceptorPartitionPolicy {
    /// Keep every ligand sharing a receptor key on a single device.
    KeepGroupTogether,
    /// Shard a receptor group across devices when there are fewer distinct
    /// receptor groups than devices.
    ShardWhenUnderutilized,
    /// Always shard large receptor groups across all available devices.
    AlwaysShardAcrossDevices,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DevicePoolConfig {
    pub device_ordinals: Vec<i32>,
    pub max_batch_poses: usize,
    pub max_device_memory_bytes: Option<u64>,
    pub bucket_by_torsions: bool,
    pub partition_policy: ReceptorPartitionPolicy,
}

impl DevicePoolConfig {
    pub fn single_device(ordinal: i32) -> Result<Self, SchedulerError> {
        Self::multi_device(vec![ordinal])
    }

    pub fn multi_device(device_ordinals: Vec<i32>) -> Result<Self, SchedulerError> {
        let cfg = Self {
            device_ordinals,
            max_batch_poses: 256,
            max_device_memory_bytes: None,
            bucket_by_torsions: true,
            partition_policy: ReceptorPartitionPolicy::ShardWhenUnderutilized,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), SchedulerError> {
        if self.device_ordinals.is_empty() {
            return Err(SchedulerError::EmptyDevicePool);
        }
        let mut seen = BTreeSet::new();
        for &ord in &self.device_ordinals {
            if ord < 0 {
                return Err(SchedulerError::InvalidDeviceOrdinal(ord));
            }
            if !seen.insert(ord) {
                return Err(SchedulerError::DuplicateDeviceOrdinal(ord));
            }
        }
        if self.max_batch_poses == 0 {
            return Err(SchedulerError::InvalidConfig(
                "max_batch_poses must be positive",
            ));
        }
        if let Some(bytes) = self.max_device_memory_bytes {
            if bytes == 0 {
                return Err(SchedulerError::InvalidConfig(
                    "max_device_memory_bytes must be positive",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReceptorBatchGroup {
    pub group_id: usize,
    pub receptor: ReceptorKey,
    pub device_ordinal: i32,
    pub jobs: Vec<ScreeningJob>,
    pub receptor_grid_builds: usize,
    pub receptor_grid_reuses: usize,
    pub total_estimated_work: u64,
    pub estimated_peak_bytes: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeviceQueuePlan {
    pub device_ordinal: i32,
    pub groups: Vec<ReceptorBatchGroup>,
    pub total_jobs: usize,
    pub total_grid_builds: usize,
    pub total_grid_reuses: usize,
    pub grid_evictions: usize,
    pub total_estimated_work: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SchedulePlan {
    pub device_queues: Vec<DeviceQueuePlan>,
    pub total_jobs: usize,
    pub total_groups: usize,
    pub total_grid_builds: usize,
    pub total_grid_reuses: usize,
    pub total_grid_evictions: usize,
}

impl SchedulePlan {
    /// Fraction of jobs satisfied by reusing an already-resident receptor grid.
    pub fn reuse_ratio(&self) -> f64 {
        if self.total_jobs == 0 {
            0.0
        } else {
            self.total_grid_reuses as f64 / self.total_jobs as f64
        }
    }

    /// Deterministically group jobs by `ReceptorKey` and partition across 1..N GPU
    /// devices while accounting for grid builds, reuses, and memory-bounded evictions.
    pub fn plan(jobs: &[ScreeningJob], pool: &DevicePoolConfig) -> Result<Self, SchedulerError> {
        if jobs.is_empty() {
            return Err(SchedulerError::EmptyJobs);
        }
        pool.validate()?;

        let mut seen_ids = BTreeSet::new();
        let mut grouped: BTreeMap<ReceptorKey, Vec<ScreeningJob>> = BTreeMap::new();
        for job in jobs {
            job.validate()?;
            if !seen_ids.insert(job.job_id.clone()) {
                return Err(SchedulerError::DuplicateJobId(job.job_id.clone()));
            }
            if let Some(limit) = pool.max_device_memory_bytes {
                let req = job
                    .estimated_grid_bytes
                    .saturating_add(job.estimated_ligand_bytes);
                if req > limit {
                    return Err(SchedulerError::MemoryBudgetExceeded {
                        job_id: job.job_id.clone(),
                        required_bytes: req,
                        limit_bytes: limit,
                    });
                }
            }
            grouped
                .entry(job.receptor.clone())
                .or_default()
                .push(job.clone());
        }

        let mut sorted_devices = pool.device_ordinals.clone();
        sorted_devices.sort_unstable();
        let num_devices = sorted_devices.len();
        let num_receptors = grouped.len();

        let should_shard = match pool.partition_policy {
            ReceptorPartitionPolicy::KeepGroupTogether => false,
            ReceptorPartitionPolicy::ShardWhenUnderutilized => num_receptors < num_devices,
            ReceptorPartitionPolicy::AlwaysShardAcrossDevices => num_devices > 1,
        };

        // Build pre-partition slices (either whole receptor groups or deterministic shards).
        let mut units: Vec<(ReceptorKey, Vec<ScreeningJob>)> = Vec::new();
        for (receptor, mut group_jobs) in grouped {
            if pool.bucket_by_torsions {
                group_jobs.sort_by(|a, b| {
                    a.active_torsions
                        .cmp(&b.active_torsions)
                        .then_with(|| a.ligand_heavy_atoms.cmp(&b.ligand_heavy_atoms))
                        .then_with(|| a.job_id.cmp(&b.job_id))
                });
            }
            if should_shard && group_jobs.len() > 1 {
                let target_shards = num_devices.min(group_jobs.len());
                let mut shards: Vec<Vec<ScreeningJob>> = vec![Vec::new(); target_shards];
                let mut shard_loads: Vec<u64> = vec![0; target_shards];
                // LPT within the receptor group so shards balance work deterministically.
                let mut by_work = group_jobs;
                by_work.sort_by(|a, b| {
                    b.estimated_work_units()
                        .cmp(&a.estimated_work_units())
                        .then_with(|| a.job_id.cmp(&b.job_id))
                });
                for job in by_work {
                    let target = (0..target_shards)
                        .min_by_key(|&idx| (shard_loads[idx], idx))
                        .unwrap_or(0);
                    shard_loads[target] =
                        shard_loads[target].saturating_add(job.estimated_work_units());
                    shards[target].push(job);
                }
                for mut shard in shards {
                    if pool.bucket_by_torsions {
                        shard.sort_by(|a, b| {
                            a.active_torsions
                                .cmp(&b.active_torsions)
                                .then_with(|| a.ligand_heavy_atoms.cmp(&b.ligand_heavy_atoms))
                                .then_with(|| a.job_id.cmp(&b.job_id))
                        });
                    }
                    if !shard.is_empty() {
                        units.push((receptor.clone(), shard));
                    }
                }
            } else {
                units.push((receptor, group_jobs));
            }
        }

        // Longest-processing-time-first assignment onto sorted devices, tie-breaking by
        // device slot index, then ReceptorKey, then first job_id.
        units.sort_by(|(ra, ja), (rb, jb)| {
            let wa: u64 = ja.iter().map(ScreeningJob::estimated_work_units).sum();
            let wb: u64 = jb.iter().map(ScreeningJob::estimated_work_units).sum();
            wb.cmp(&wa)
                .then_with(|| ra.cmp(rb))
                .then_with(|| ja[0].job_id.cmp(&jb[0].job_id))
        });

        let mut device_loads = vec![0_u64; num_devices];
        let mut device_units: Vec<Vec<(ReceptorKey, Vec<ScreeningJob>)>> =
            vec![Vec::new(); num_devices];
        for unit in units {
            let work: u64 = unit.1.iter().map(ScreeningJob::estimated_work_units).sum();
            let slot = (0..num_devices)
                .min_by_key(|&idx| (device_loads[idx], idx))
                .unwrap_or(0);
            device_loads[slot] = device_loads[slot].saturating_add(work);
            device_units[slot].push(unit);
        }

        // Assemble per-device queues and simulate resident grid reuse / LRU eviction.
        let mut device_queues = Vec::with_capacity(num_devices);
        let mut next_group_id = 0usize;
        let mut total_jobs = 0usize;
        let mut total_groups = 0usize;
        let mut total_grid_builds = 0usize;
        let mut total_grid_reuses = 0usize;
        let mut total_grid_evictions = 0usize;

        for (slot, &device_ordinal) in sorted_devices.iter().enumerate() {
            // Order groups on this device deterministically by ReceptorKey so identical
            // receptors (if sharded/repeated) stay adjacent and maximize cache hits.
            let mut raw_groups = std::mem::take(&mut device_units[slot]);
            raw_groups.sort_by(|(ra, ja), (rb, jb)| {
                ra.cmp(rb).then_with(|| ja[0].job_id.cmp(&jb[0].job_id))
            });

            let mut resident: VecDeque<(ReceptorKey, u64)> = VecDeque::new();
            let mut resident_bytes = 0_u64;
            let mut groups = Vec::with_capacity(raw_groups.len());
            let mut dev_jobs = 0usize;
            let mut dev_builds = 0usize;
            let mut dev_reuses = 0usize;
            let mut dev_evictions = 0usize;
            let mut dev_work = 0_u64;

            for (receptor, group_jobs) in raw_groups {
                let grid_bytes = group_jobs[0].estimated_grid_bytes;
                let max_ligand_bytes = group_jobs
                    .iter()
                    .map(|j| j.estimated_ligand_bytes)
                    .max()
                    .unwrap_or(0);
                let peak_bytes = grid_bytes.saturating_add(max_ligand_bytes);
                let work: u64 = group_jobs
                    .iter()
                    .map(ScreeningJob::estimated_work_units)
                    .sum();

                let already_resident = resident.iter().any(|(k, _)| k == &receptor);
                let (builds, reuses) = if already_resident {
                    // Refresh LRU position.
                    if let Some(pos) = resident.iter().position(|(k, _)| k == &receptor) {
                        if let Some(entry) = resident.remove(pos) {
                            resident.push_back(entry);
                        }
                    }
                    (0usize, group_jobs.len())
                } else {
                    if let Some(limit) = pool.max_device_memory_bytes {
                        let available_for_grids = limit.saturating_sub(max_ligand_bytes);
                        while resident_bytes.saturating_add(grid_bytes) > available_for_grids {
                            if let Some((_, evicted_bytes)) = resident.pop_front() {
                                resident_bytes = resident_bytes.saturating_sub(evicted_bytes);
                                dev_evictions += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    resident.push_back((receptor.clone(), grid_bytes));
                    resident_bytes = resident_bytes.saturating_add(grid_bytes);
                    (1usize, group_jobs.len().saturating_sub(1))
                };

                dev_jobs += group_jobs.len();
                dev_builds += builds;
                dev_reuses += reuses;
                dev_work = dev_work.saturating_add(work);

                groups.push(ReceptorBatchGroup {
                    group_id: next_group_id,
                    receptor,
                    device_ordinal,
                    jobs: group_jobs,
                    receptor_grid_builds: builds,
                    receptor_grid_reuses: reuses,
                    total_estimated_work: work,
                    estimated_peak_bytes: peak_bytes,
                });
                next_group_id += 1;
            }

            total_jobs += dev_jobs;
            total_groups += groups.len();
            total_grid_builds += dev_builds;
            total_grid_reuses += dev_reuses;
            total_grid_evictions += dev_evictions;

            device_queues.push(DeviceQueuePlan {
                device_ordinal,
                groups,
                total_jobs: dev_jobs,
                total_grid_builds: dev_builds,
                total_grid_reuses: dev_reuses,
                grid_evictions: dev_evictions,
                total_estimated_work: dev_work,
            });
        }

        Ok(Self {
            device_queues,
            total_jobs,
            total_groups,
            total_grid_builds,
            total_grid_reuses,
            total_grid_evictions,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobExecutionStatus {
    Pending,
    Completed,
    Failed { reason: String },
    Cancelled,
}

/// Per-job outcome & device error-isolation tracker for scheduled batches.
#[derive(Clone, Debug)]
pub struct BatchExecutionTracker {
    job_device: BTreeMap<String, i32>,
    statuses: BTreeMap<String, JobExecutionStatus>,
}

impl BatchExecutionTracker {
    pub fn from_plan(plan: &SchedulePlan) -> Self {
        let mut job_device = BTreeMap::new();
        let mut statuses = BTreeMap::new();
        for dq in &plan.device_queues {
            for group in &dq.groups {
                for job in &group.jobs {
                    job_device.insert(job.job_id.clone(), dq.device_ordinal);
                    statuses.insert(job.job_id.clone(), JobExecutionStatus::Pending);
                }
            }
        }
        Self {
            job_device,
            statuses,
        }
    }

    /// The first terminal status is final. Repeating it (same failure reason)
    /// is a no-op; any different later transition is an error.
    pub fn mark_completed(&mut self, job_id: &str) -> Result<(), SchedulerError> {
        self.settle(job_id, JobExecutionStatus::Completed)
    }

    /// Same settlement rule as [`Self::mark_completed`].
    pub fn mark_failed(
        &mut self,
        job_id: &str,
        reason: impl Into<String>,
    ) -> Result<(), SchedulerError> {
        self.settle(
            job_id,
            JobExecutionStatus::Failed {
                reason: reason.into(),
            },
        )
    }

    fn settle(&mut self, job_id: &str, next: JobExecutionStatus) -> Result<(), SchedulerError> {
        let status = self
            .statuses
            .get_mut(job_id)
            .ok_or(SchedulerError::InvalidConfig("unknown job_id"))?;
        if *status == JobExecutionStatus::Pending {
            *status = next;
        } else if *status != next {
            return Err(SchedulerError::InvalidConfig(
                "conflicting terminal job status",
            ));
        }
        Ok(())
    }

    /// Isolate a device failure to pending jobs assigned to `device_ordinal`
    /// without marking other devices' jobs as failed or completed.
    pub fn mark_device_failed(&mut self, device_ordinal: i32, reason: &str) {
        for (job_id, &ord) in &self.job_device {
            if ord == device_ordinal {
                if let Some(status) = self.statuses.get_mut(job_id) {
                    if *status == JobExecutionStatus::Pending {
                        *status = JobExecutionStatus::Failed {
                            reason: reason.to_owned(),
                        };
                    }
                }
            }
        }
    }

    pub fn cancel_pending(&mut self) {
        for status in self.statuses.values_mut() {
            if *status == JobExecutionStatus::Pending {
                *status = JobExecutionStatus::Cancelled;
            }
        }
    }

    pub fn status(&self, job_id: &str) -> Option<&JobExecutionStatus> {
        self.statuses.get(job_id)
    }

    pub fn summary_counts(&self) -> (usize, usize, usize, usize) {
        let mut pending = 0;
        let mut completed = 0;
        let mut failed = 0;
        let mut cancelled = 0;
        for s in self.statuses.values() {
            match s {
                JobExecutionStatus::Pending => pending += 1,
                JobExecutionStatus::Completed => completed += 1,
                JobExecutionStatus::Failed { .. } => failed += 1,
                JobExecutionStatus::Cancelled => cancelled += 1,
            }
        }
        (pending, completed, failed, cancelled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receptor(name: &str, spacing: f64) -> ReceptorKey {
        ReceptorKey {
            receptor_id: name.to_owned(),
            receptor_sha256: format!("sha256_{name}"),
            receptor_site_fingerprint: 42,
            typing_policy: "vina-xs-bb64e5e-v1".to_owned(),
            scorer_name: "vina-pair-reference".to_owned(),
            box_center: Vec3::ZERO,
            box_size: Vec3::new(20.0, 20.0, 20.0),
            box_penalty_stiffness: 1000.0,
            spacing_angstrom: spacing,
            precision: "f32".to_owned(),
        }
    }

    fn job(id: &str, rec: ReceptorKey, heavy: usize, torsions: usize, evals: u64) -> ScreeningJob {
        ScreeningJob {
            job_id: id.to_owned(),
            ligand_id: format!("lig_{id}"),
            ligand_sha256: format!("lsha_{id}"),
            receptor: rec,
            ligand_heavy_atoms: heavy,
            active_torsions: torsions,
            num_chains: 8,
            estimated_evaluations: evals,
            estimated_grid_bytes: 16 * 1024 * 1024,
            estimated_ligand_bytes: 1024 * 1024,
        }
    }

    #[test]
    fn multi_ligand_single_receptor_reuses_grid_once_per_device() {
        let rec = receptor("3ptb", 0.375);
        let jobs = vec![
            job("j1", rec.clone(), 12, 4, 1000),
            job("j2", rec.clone(), 10, 1, 1000),
            job("j3", rec.clone(), 15, 2, 1000),
            job("j4", rec, 14, 0, 1000),
        ];
        let pool = DevicePoolConfig::single_device(0).unwrap();
        let plan = SchedulePlan::plan(&jobs, &pool).unwrap();
        assert_eq!(plan.total_jobs, 4);
        assert_eq!(plan.total_groups, 1);
        assert_eq!(plan.total_grid_builds, 1);
        assert_eq!(plan.total_grid_reuses, 3);
        assert!((plan.reuse_ratio() - 0.75).abs() < 1e-12);
        // Torsion bucketing orders 0, 1, 2, 4 without dropping jobs.
        let ordered_torsions: Vec<usize> = plan.device_queues[0].groups[0]
            .jobs
            .iter()
            .map(|j| j.active_torsions)
            .collect();
        assert_eq!(ordered_torsions, vec![0, 1, 2, 4]);
    }

    #[test]
    fn heterogeneous_multi_receptor_groups_never_mix_keys() {
        let rec_a = receptor("3ptb", 0.375);
        let rec_b = receptor("10gs", 0.375);
        // Same receptor ID with different spacing must NOT share a grid group!
        let rec_a_fine = receptor("3ptb", 0.25);

        let jobs = vec![
            job("a1", rec_a.clone(), 10, 2, 500),
            job("b1", rec_b.clone(), 20, 5, 800),
            job("a2", rec_a, 12, 3, 500),
            job("af1", rec_a_fine, 10, 2, 500),
            job("b2", rec_b, 18, 4, 800),
        ];
        let mut pool = DevicePoolConfig::single_device(0).unwrap();
        // Memory limit holds only 2 grids at once (32 MiB + 1 MiB ligand -> 2 grids = 32 MiB),
        // so 3 distinct receptors must trigger 1 grid eviction.
        pool.max_device_memory_bytes = Some(34 * 1024 * 1024);
        let plan = SchedulePlan::plan(&jobs, &pool).unwrap();
        assert_eq!(plan.total_groups, 3);
        assert_eq!(plan.total_grid_builds, 3);
        assert_eq!(plan.total_grid_reuses, 2);
        assert_eq!(plan.total_grid_evictions, 1);
    }

    #[test]
    fn multi_device_partition_is_deterministic_and_isolates_failures() {
        let rec_a = receptor("recA", 0.375);
        let rec_b = receptor("recB", 0.375);
        let rec_c = receptor("recC", 0.375);
        let rec_d = receptor("recD", 0.375);

        let jobs = vec![
            job("j1", rec_a.clone(), 12, 2, 1000),
            job("j2", rec_a, 14, 3, 1000),
            job("j3", rec_b, 25, 6, 1200),
            job("j4", rec_c.clone(), 10, 1, 800),
            job("j5", rec_c, 10, 1, 800),
            job("j6", rec_d, 15, 2, 900),
        ];

        // Shuffled device ordinal list must produce the exact same plan.
        let pool1 = DevicePoolConfig::multi_device(vec![2, 0, 1]).unwrap();
        let pool2 = DevicePoolConfig::multi_device(vec![0, 1, 2]).unwrap();
        let plan1 = SchedulePlan::plan(&jobs, &pool1).unwrap();
        let plan2 = SchedulePlan::plan(&jobs, &pool2).unwrap();
        assert_eq!(plan1, plan2);
        assert_eq!(plan1.total_jobs, 6);
        assert_eq!(plan1.device_queues.len(), 3);
        assert!(plan1.device_queues.iter().all(|dq| dq.total_jobs > 0));

        // Single-receptor multi-GPU run shards across all devices when underutilized.
        let single_rec = receptor("single", 0.375);
        let many_jobs: Vec<ScreeningJob> = (0..6)
            .map(|i| job(&format!("s{i}"), single_rec.clone(), 10 + i, i % 3, 1000))
            .collect();
        let sharded = SchedulePlan::plan(&many_jobs, &pool2).unwrap();
        assert_eq!(sharded.total_jobs, 6);
        assert_eq!(sharded.total_grid_builds, 3);
        assert_eq!(sharded.total_grid_reuses, 3);
        assert!(sharded.device_queues.iter().all(|dq| dq.total_jobs == 2));

        // Failure on device 1 does not alter jobs on devices 0 or 2.
        let mut tracker = BatchExecutionTracker::from_plan(&sharded);
        for j in &sharded.device_queues[0].groups[0].jobs {
            tracker.mark_completed(&j.job_id).unwrap();
        }
        tracker.mark_device_failed(1, "cuda error");
        let (pending, completed, failed, cancelled) = tracker.summary_counts();
        assert_eq!((pending, completed, failed, cancelled), (2, 2, 2, 0));
    }

    #[test]
    fn late_transitions_preserve_the_first_terminal_result() {
        let rec = receptor("single", 0.375);
        let jobs: Vec<ScreeningJob> = (0..6)
            .map(|i| job(&format!("s{i}"), rec.clone(), 10, 1, 1000))
            .collect();
        let pool = DevicePoolConfig::multi_device(vec![0, 1, 2]).unwrap();
        let plan = SchedulePlan::plan(&jobs, &pool).unwrap();
        let ids = |slot: usize| {
            let jobs = &plan.device_queues[slot].groups[0].jobs;
            (jobs[0].job_id.as_str(), jobs[1].job_id.as_str())
        };
        let ((done, broken), (lost, _), (waiting, _)) = (ids(0), ids(1), ids(2));
        let conflict = Err(SchedulerError::InvalidConfig(
            "conflicting terminal job status",
        ));
        let failed = |reason: &str| JobExecutionStatus::Failed {
            reason: reason.to_owned(),
        };
        let mut tracker = BatchExecutionTracker::from_plan(&plan);

        tracker.mark_completed(done).unwrap();
        tracker.mark_failed(broken, "bad pose").unwrap();
        tracker.mark_device_failed(1, "cuda error");
        assert_eq!(tracker.mark_completed(done), Ok(()));
        assert_eq!(tracker.mark_failed(broken, "bad pose"), Ok(()));
        assert_eq!(tracker.mark_failed(lost, "cuda error"), Ok(()));
        assert_eq!(tracker.mark_failed(done, "late"), conflict);
        assert_eq!(tracker.mark_completed(broken), conflict);
        assert_eq!(tracker.mark_completed(lost), conflict);
        assert_eq!(tracker.mark_failed(lost, "late"), conflict);
        assert_eq!(tracker.status(waiting), Some(&JobExecutionStatus::Pending));
        assert_eq!(tracker.summary_counts(), (2, 1, 3, 0));

        tracker.cancel_pending();
        assert_eq!(tracker.mark_completed(waiting), conflict);
        assert_eq!(tracker.mark_failed(waiting, "late"), conflict);
        let unknown = Err(SchedulerError::InvalidConfig("unknown job_id"));
        assert_eq!(tracker.mark_completed("nope"), unknown);
        assert_eq!(tracker.mark_failed("nope", "late"), unknown);
        assert_eq!(tracker.status("nope"), None);

        assert_eq!(tracker.status(done), Some(&JobExecutionStatus::Completed));
        assert_eq!(tracker.status(broken), Some(&failed("bad pose")));
        assert_eq!(tracker.status(lost), Some(&failed("cuda error")));
        assert_eq!(
            tracker.status(waiting),
            Some(&JobExecutionStatus::Cancelled)
        );
        assert_eq!(tracker.summary_counts(), (0, 1, 3, 2));
    }
}
