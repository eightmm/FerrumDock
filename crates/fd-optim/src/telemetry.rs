//! Structured stage telemetry and profile aggregation (P1 #19).
//!
//! Each task reports integer nanoseconds per [`Stage`], its wall time, its
//! bucket (for example a receptor/box group) and the evaluations it used.
//! [`TelemetryAggregator`] turns those records into per-stage totals and
//! nearest-rank p50/p95/max, and into per-bucket throughput.
//!
//! * Times are `u64` nanoseconds and totals are `u128`, so aggregation cannot
//!   overflow or lose precision; floats appear only in derived rates/shares.
//! * Percentiles use the nearest-rank rule `ceil(p*n/100)` on sorted samples:
//!   the result is always an observed value, with no interpolation. A task
//!   that did not run a stage counts as `0` for it, so the stage statistics
//!   describe all tasks of the group.
//! * Stages of one task may overlap (prefetch, async writers), so stage times
//!   are not required to add up to the task's wall time and `idle` is whatever
//!   the caller measured, not derived here.
//! * The aggregate does not depend on record order, and the JSON text is a
//!   pure function of the aggregate: fixed key order, buckets sorted by name,
//!   floats printed with six fixed decimals.
//! * Throughput needs a bucket wall-clock span measured by the caller (first
//!   task start to last task end); summing task times would count concurrent
//!   work twice. Without one, the rates are `null`, never guessed.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};
use std::time::Instant;

pub const TELEMETRY_SCHEMA: &str = "fd-telemetry/1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stage {
    Prepare,
    GridBuild,
    McSearch,
    LocalOpt,
    DirectRefine,
    Write,
    Idle,
}

impl Stage {
    pub const ALL: [Stage; 7] = [
        Stage::Prepare,
        Stage::GridBuild,
        Stage::McSearch,
        Stage::LocalOpt,
        Stage::DirectRefine,
        Stage::Write,
        Stage::Idle,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::GridBuild => "grid_build",
            Self::McSearch => "mc_search",
            Self::LocalOpt => "local_opt",
            Self::DirectRefine => "direct_refine",
            Self::Write => "write",
            Self::Idle => "idle",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TelemetryError {
    EmptyTaskId,
    EmptyBucket,
    DuplicateTask(String),
    TooManyTasks {
        limit: usize,
    },
    InvalidLimit,
    /// A single task's stage time overflowed `u64` nanoseconds.
    StageOverflow(Stage),
    ZeroBucketWall(String),
    /// A bucket wall was set for a bucket with no recorded task.
    UnknownBucket(String),
    /// A derived value was not finite (defensive; unreachable for valid input).
    NonFinite(&'static str),
}

impl fmt::Display for TelemetryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "telemetry error: {self:?}")
    }
}

impl std::error::Error for TelemetryError {}

/// One task's measurements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskTelemetry {
    pub task_id: String,
    pub bucket: String,
    pub stage_ns: [u64; 7],
    pub wall_ns: u64,
    pub evaluations: u64,
}

/// Builds a [`TaskTelemetry`], summing repeated measurements of a stage.
#[derive(Clone, Debug)]
pub struct TaskRecorder {
    task: TaskTelemetry,
}

impl TaskRecorder {
    pub fn new(task_id: impl Into<String>, bucket: impl Into<String>) -> Self {
        Self {
            task: TaskTelemetry {
                task_id: task_id.into(),
                bucket: bucket.into(),
                stage_ns: [0; 7],
                wall_ns: 0,
                evaluations: 0,
            },
        }
    }

    pub fn add_ns(&mut self, stage: Stage, ns: u64) -> Result<(), TelemetryError> {
        let slot = &mut self.task.stage_ns[stage.index()];
        *slot = slot
            .checked_add(ns)
            .ok_or(TelemetryError::StageOverflow(stage))?;
        Ok(())
    }

    /// Run `f`, charging its monotonic elapsed time to `stage`.
    pub fn time<T>(&mut self, stage: Stage, f: impl FnOnce() -> T) -> Result<T, TelemetryError> {
        let start = Instant::now();
        let out = f();
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.add_ns(stage, ns)?;
        Ok(out)
    }

    pub fn set_wall_ns(&mut self, ns: u64) {
        self.task.wall_ns = ns;
    }

    pub fn add_evaluations(&mut self, n: u64) {
        self.task.evaluations = self.task.evaluations.saturating_add(n);
    }

    pub fn finish(self) -> TaskTelemetry {
        self.task
    }
}

/// Distribution of one quantity over the tasks of a group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dist {
    pub total: u128,
    pub p50: u64,
    pub p95: u64,
    pub max: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageStats {
    pub stage: Stage,
    pub dist: Dist,
    /// This stage's share of all stage time in the group, `None` if the group
    /// recorded no stage time at all.
    pub share: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GroupSummary {
    pub tasks: usize,
    pub evaluations: u128,
    pub wall: Dist,
    pub stages: Vec<StageStats>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BucketSummary {
    pub name: String,
    pub group: GroupSummary,
    pub wall_ns: Option<u64>,
    pub tasks_per_s: Option<f64>,
    pub evals_per_s: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    pub overall: GroupSummary,
    pub buckets: Vec<BucketSummary>,
}

/// Nearest-rank percentile of an ascending, non-empty sample.
fn nearest_rank(sorted: &[u64], percent: usize) -> u64 {
    debug_assert!(!sorted.is_empty());
    let rank = (percent * sorted.len()).div_ceil(100).max(1);
    sorted[rank - 1]
}

fn dist(mut samples: Vec<u64>) -> Dist {
    samples.sort_unstable();
    Dist {
        total: samples.iter().map(|&v| u128::from(v)).sum(),
        p50: nearest_rank(&samples, 50),
        p95: nearest_rank(&samples, 95),
        max: *samples.last().expect("non-empty group"),
    }
}

fn group_summary(tasks: &[&TaskTelemetry]) -> Result<GroupSummary, TelemetryError> {
    let wall = dist(tasks.iter().map(|t| t.wall_ns).collect());
    let mut stats: Vec<(Stage, Dist)> = Stage::ALL
        .iter()
        .map(|&s| {
            (
                s,
                dist(tasks.iter().map(|t| t.stage_ns[s.index()]).collect()),
            )
        })
        .collect();
    let grand: u128 = stats.iter().map(|(_, d)| d.total).sum();
    let stages = stats
        .drain(..)
        .map(|(stage, d)| {
            let share = if grand == 0 {
                None
            } else {
                let v = d.total as f64 / grand as f64;
                if !v.is_finite() {
                    return Err(TelemetryError::NonFinite("stage share"));
                }
                Some(v)
            };
            Ok(StageStats {
                stage,
                dist: d,
                share,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(GroupSummary {
        tasks: tasks.len(),
        evaluations: tasks.iter().map(|t| u128::from(t.evaluations)).sum(),
        wall,
        stages,
    })
}

#[derive(Clone, Debug)]
pub struct TelemetryAggregator {
    max_tasks: usize,
    ids: BTreeSet<String>,
    tasks: Vec<TaskTelemetry>,
    bucket_wall_ns: BTreeMap<String, u64>,
}

impl TelemetryAggregator {
    /// `max_tasks` bounds memory: every task is kept until summarized.
    pub fn new(max_tasks: usize) -> Result<Self, TelemetryError> {
        if max_tasks == 0 {
            return Err(TelemetryError::InvalidLimit);
        }
        Ok(Self {
            max_tasks,
            ids: BTreeSet::new(),
            tasks: Vec::new(),
            bucket_wall_ns: BTreeMap::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    /// Rejected records change nothing.
    pub fn record(&mut self, task: TaskTelemetry) -> Result<(), TelemetryError> {
        if task.task_id.is_empty() {
            return Err(TelemetryError::EmptyTaskId);
        }
        if task.bucket.is_empty() {
            return Err(TelemetryError::EmptyBucket);
        }
        if self.ids.contains(&task.task_id) {
            return Err(TelemetryError::DuplicateTask(task.task_id));
        }
        if self.tasks.len() >= self.max_tasks {
            return Err(TelemetryError::TooManyTasks {
                limit: self.max_tasks,
            });
        }
        self.ids.insert(task.task_id.clone());
        self.tasks.push(task);
        Ok(())
    }

    /// The caller-measured wall-clock span of a bucket, in nanoseconds.
    pub fn set_bucket_wall_ns(
        &mut self,
        bucket: impl Into<String>,
        wall_ns: u64,
    ) -> Result<(), TelemetryError> {
        let bucket = bucket.into();
        if wall_ns == 0 {
            return Err(TelemetryError::ZeroBucketWall(bucket));
        }
        self.bucket_wall_ns.insert(bucket, wall_ns);
        Ok(())
    }

    pub fn summary(&self) -> Result<Summary, TelemetryError> {
        let mut by_bucket: BTreeMap<&str, Vec<&TaskTelemetry>> = BTreeMap::new();
        for t in &self.tasks {
            by_bucket.entry(&t.bucket).or_default().push(t);
        }
        if let Some(unknown) = self
            .bucket_wall_ns
            .keys()
            .find(|b| !by_bucket.contains_key(b.as_str()))
        {
            return Err(TelemetryError::UnknownBucket(unknown.clone()));
        }
        let all: Vec<&TaskTelemetry> = self.tasks.iter().collect();
        if all.is_empty() {
            return Ok(Summary {
                overall: GroupSummary {
                    tasks: 0,
                    evaluations: 0,
                    wall: Dist {
                        total: 0,
                        p50: 0,
                        p95: 0,
                        max: 0,
                    },
                    stages: Stage::ALL
                        .iter()
                        .map(|&stage| StageStats {
                            stage,
                            dist: Dist {
                                total: 0,
                                p50: 0,
                                p95: 0,
                                max: 0,
                            },
                            share: None,
                        })
                        .collect(),
                },
                buckets: Vec::new(),
            });
        }
        let overall = group_summary(&all)?;
        let mut buckets = Vec::new();
        for (name, tasks) in by_bucket {
            let group = group_summary(&tasks)?;
            let wall_ns = self.bucket_wall_ns.get(name).copied();
            let rate = |count: f64, what: &'static str| -> Result<Option<f64>, TelemetryError> {
                match wall_ns {
                    None => Ok(None),
                    Some(w) => {
                        let v = count / (w as f64 / 1e9);
                        if v.is_finite() {
                            Ok(Some(v))
                        } else {
                            Err(TelemetryError::NonFinite(what))
                        }
                    }
                }
            };
            buckets.push(BucketSummary {
                name: name.to_string(),
                tasks_per_s: rate(group.tasks as f64, "tasks_per_s")?,
                evals_per_s: rate(group.evaluations as f64, "evals_per_s")?,
                wall_ns,
                group,
            });
        }
        Ok(Summary { overall, buckets })
    }
}

// ---------------------------------------------------------------- JSON

fn json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn json_opt_f64(out: &mut String, v: Option<f64>) {
    match v {
        Some(x) => {
            let _ = write!(out, "{x:.6}");
        }
        None => out.push_str("null"),
    }
}

fn json_dist(out: &mut String, d: &Dist) {
    let _ = write!(
        out,
        "{{\"total\":{},\"p50\":{},\"p95\":{},\"max\":{}}}",
        d.total, d.p50, d.p95, d.max
    );
}

fn json_group(out: &mut String, g: &GroupSummary) {
    let _ = write!(
        out,
        "\"tasks\":{},\"evaluations\":{},\"wall_ns\":",
        g.tasks, g.evaluations
    );
    json_dist(out, &g.wall);
    out.push_str(",\"stages\":{");
    for (i, s) in g.stages.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "\"{}\":{{\"total_ns\":{},\"p50_ns\":{},\"p95_ns\":{},\"max_ns\":{},\"share\":",
            s.stage.name(),
            s.dist.total,
            s.dist.p50,
            s.dist.p95,
            s.dist.max
        );
        json_opt_f64(out, s.share);
        out.push('}');
    }
    out.push('}');
}

impl Summary {
    /// Compact JSON with a fixed key order; equal summaries give equal text.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        let _ = write!(out, "{{\"schema\":\"{TELEMETRY_SCHEMA}\",\"overall\":{{");
        json_group(&mut out, &self.overall);
        out.push_str("},\"buckets\":{");
        for (i, b) in self.buckets.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            json_str(&mut out, &b.name);
            out.push_str(":{");
            json_group(&mut out, &b.group);
            out.push_str(",\"bucket_wall_ns\":");
            match b.wall_ns {
                Some(w) => {
                    let _ = write!(out, "{w}");
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"tasks_per_s\":");
            json_opt_f64(&mut out, b.tasks_per_s);
            out.push_str(",\"evals_per_s\":");
            json_opt_f64(&mut out, b.evals_per_s);
            out.push('}');
        }
        out.push_str("}}");
        out
    }
}
