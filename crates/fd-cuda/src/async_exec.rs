//! Async CUDA execution plan: `H2D grid/ligand -> kernel batch -> D2H readout`.
//!
//! The plan is pure data: each stage names its stream and the stages whose
//! completion events it must wait on. [`execute_plan`] issues stages in order
//! through a [`StageExecutor`], which records dependency completion on its streams.
//! A failed stage is never
//! retried or replaced by a CPU path: its transitive dependents are skipped
//! and the first error is returned with the full per-stage report.

use crate::{resource_mgr::ResourceLease, CudaError};
use std::error::Error;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StageId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamRole {
    CopyIn,
    Compute,
    CopyOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageKind {
    H2dGrid,
    H2dLigand { batch: usize },
    Kernel { batch: usize },
    D2hReadout { batch: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage {
    pub id: StageId,
    pub kind: StageKind,
    pub stream: StreamRole,
    /// Events (one per stage) that must complete before this stage starts.
    pub waits_on: Vec<StageId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionPlan {
    stages: Vec<Stage>,
}

impl ExecutionPlan {
    /// One grid upload shared by `batches` microbatches. A kernel waits on the
    /// grid and its own ligand upload; a readout waits only on its own kernel,
    /// so batch `i+1` uploads overlap batch `i` compute and readout.
    pub fn pipeline(batches: usize) -> Result<Self, PlanError> {
        if batches == 0 {
            return Err(PlanError::NoBatches);
        }
        let mut stages = vec![Stage {
            id: StageId(0),
            kind: StageKind::H2dGrid,
            stream: StreamRole::CopyIn,
            waits_on: vec![],
        }];
        for batch in 0..batches {
            let base = stages.len();
            let (up, k, down) = (StageId(base), StageId(base + 1), StageId(base + 2));
            stages.push(Stage {
                id: up,
                kind: StageKind::H2dLigand { batch },
                stream: StreamRole::CopyIn,
                waits_on: vec![],
            });
            stages.push(Stage {
                id: k,
                kind: StageKind::Kernel { batch },
                stream: StreamRole::Compute,
                waits_on: vec![StageId(0), up],
            });
            stages.push(Stage {
                id: down,
                kind: StageKind::D2hReadout { batch },
                stream: StreamRole::CopyOut,
                waits_on: vec![k],
            });
        }
        let plan = Self { stages };
        plan.validate()?;
        Ok(plan)
    }

    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    /// Every dependency must be an earlier stage, so issue order is a valid
    /// topological order and event waits can never deadlock.
    pub fn validate(&self) -> Result<(), PlanError> {
        for (i, s) in self.stages.iter().enumerate() {
            if s.id.0 != i {
                return Err(PlanError::BadStageId(s.id));
            }
            if let Some(&d) = s.waits_on.iter().find(|d| d.0 >= i) {
                return Err(PlanError::ForwardDependency {
                    stage: s.id,
                    dep: d,
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanError {
    NoBatches,
    BadStageId(StageId),
    ForwardDependency { stage: StageId, dep: StageId },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid execution plan: {self:?}")
    }
}
impl Error for PlanError {}

/// Issues one stage on its stream after waiting on its dependency events and
/// verifies completion explicitly before a stage is reported completed.
pub trait StageExecutor {
    /// Submit `stage` onto its stream after waiting on `stage.waits_on`.
    /// Returning `Ok(())` indicates stream submission only, never completion.
    fn issue(&mut self, stage: &Stage) -> Result<(), CudaError>;

    /// Prove completion of the stage and its stream dependencies. Called even
    /// when `issue` fails, since submission can fail after work is enqueued.
    /// Use a stream drain if no completion event was recorded. Return an error
    /// while completion is unverified and reject new work on suspect resources.
    fn synchronize(&mut self, stage: &Stage) -> Result<(), CudaError>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageOutcome {
    /// Submitted to a stream; device completion is not yet verified.
    Issued,
    /// Device completion verified via [`StageExecutor::synchronize`].
    Completed,
    /// The operation failed, and its work has been drained.
    Failed(CudaError),
    /// The operation failed and its resources may still be in use.
    Undrained {
        error: CudaError,
        drain_error: CudaError,
    },
    /// Not issued because a dependency failed or was skipped.
    Skipped { caused_by: StageId },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionReport {
    pub outcomes: Vec<StageOutcome>,
}

impl ExecutionReport {
    pub fn first_error(&self) -> Option<(StageId, &CudaError)> {
        self.outcomes.iter().enumerate().find_map(|(i, o)| match o {
            StageOutcome::Failed(e) | StageOutcome::Undrained { error: e, .. } => {
                Some((StageId(i), e))
            }
            _ => None,
        })
    }

    /// Readout of `batch` is valid only if its D2H stage completed.
    pub fn batch_readable(&self, plan: &ExecutionPlan, batch: usize) -> bool {
        plan.stages().iter().any(|s| {
            s.kind == StageKind::D2hReadout { batch }
                && self.outcomes[s.id.0] == StageOutcome::Completed
        })
    }

    /// True when every attempted stage has a completion proof, including failures.
    pub fn all_synchronized(&self) -> bool {
        !self
            .outcomes
            .iter()
            .any(|o| matches!(o, StageOutcome::Issued | StageOutcome::Undrained { .. }))
    }
}

/// Run the plan, continuing independent stages on usable streams.
///
/// Async stream submission yields [`StageOutcome::Issued`]. Only after
/// [`StageExecutor::synchronize`] verifies device completion of a
/// [`StageKind::D2hReadout`] stage are that readout and its issued
/// dependencies marked [`StageOutcome::Completed`]. Failed submissions are
/// drained before further work is issued on their stream. An unsuccessful wait
/// leaves the stage undrained. The caller must retain its executor, buffers and
/// credits until a later successful drain, or use [`execute_plan_with_lease`].
pub fn execute_plan<E: StageExecutor>(
    plan: &ExecutionPlan,
    executor: &mut E,
) -> Result<ExecutionReport, PlanError> {
    plan.validate()?;
    let mut outcomes: Vec<StageOutcome> = Vec::with_capacity(plan.stages.len());
    let mut undrained_streams = Vec::new();
    for stage in &plan.stages {
        let blocked = stage
            .waits_on
            .iter()
            .copied()
            .find(|d| {
                matches!(
                    outcomes[d.0],
                    StageOutcome::Failed(_)
                        | StageOutcome::Undrained { .. }
                        | StageOutcome::Skipped { .. }
                )
            })
            .or_else(|| {
                undrained_streams
                    .iter()
                    .find_map(|&(stream, id)| (stream == stage.stream).then_some(id))
            });
        let outcome = match blocked {
            Some(dep) => {
                let root = match outcomes[dep.0] {
                    StageOutcome::Skipped { caused_by } => caused_by,
                    _ => dep,
                };
                StageOutcome::Skipped { caused_by: root }
            }
            None => match executor.issue(stage) {
                Ok(()) => StageOutcome::Issued,
                // Issue can fail after an upload or kernel was submitted.
                Err(error) => match executor.synchronize(stage) {
                    Ok(()) => StageOutcome::Failed(error),
                    Err(drain_error) => {
                        undrained_streams.push((stage.stream, stage.id));
                        StageOutcome::Undrained { error, drain_error }
                    }
                },
            },
        };
        outcomes.push(outcome);
    }

    // Verify completion at each issued D2H readout boundary; only after
    // synchronize succeeds do readout and its transitive dependencies transition
    // from Issued -> Completed.
    let mut synced_deps: Vec<usize> = Vec::new();
    for stage in &plan.stages {
        if !matches!(stage.kind, StageKind::D2hReadout { .. }) {
            continue;
        }
        if outcomes[stage.id.0] != StageOutcome::Issued {
            continue;
        }
        match executor.synchronize(stage) {
            Ok(()) => {
                outcomes[stage.id.0] = StageOutcome::Completed;
                let mut stack: Vec<usize> = stage.waits_on.iter().map(|d| d.0).collect();
                while let Some(id) = stack.pop() {
                    if outcomes[id] == StageOutcome::Issued {
                        synced_deps.push(id);
                        stack.extend(plan.stages[id].waits_on.iter().map(|d| d.0));
                    }
                }
                for id in synced_deps.drain(..) {
                    outcomes[id] = StageOutcome::Completed;
                }
            }
            Err(error) => {
                outcomes[stage.id.0] = StageOutcome::Undrained {
                    drain_error: error.clone(),
                    error,
                };
            }
        }
    }

    // If a readout failed, its earlier stages may still need their own waits.
    for stage in &plan.stages {
        let outcome = &mut outcomes[stage.id.0];
        if *outcome == StageOutcome::Issued {
            *outcome = match executor.synchronize(stage) {
                Ok(()) => StageOutcome::Completed,
                Err(error) => StageOutcome::Undrained {
                    drain_error: error.clone(),
                    error,
                },
            };
        }
    }

    Ok(ExecutionReport { outcomes })
}

/// An execution that owns its executor (and thus its buffers) and its
/// reservation. Dropping an undrained execution retains both permanently.
#[must_use = "inspect the report and drain any outstanding stages"]
pub struct ExecutionLease<E> {
    owned: Option<(E, ResourceLease)>,
    report: Option<ExecutionReport>,
    pending: Vec<Stage>,
}

/// Execute a plan while retaining its resources and reservation until drained.
/// The executor must own any resources whose lifetime is tied to the lease.
pub fn execute_plan_with_lease<E: StageExecutor + 'static>(
    plan: &ExecutionPlan,
    executor: E,
    reservation: ResourceLease,
) -> Result<ExecutionLease<E>, PlanError> {
    plan.validate()?;
    let mut lease = ExecutionLease {
        owned: Some((executor, reservation)),
        report: None,
        pending: Vec::new(),
    };
    let report = execute_plan(plan, &mut lease.owned.as_mut().unwrap().0)?;
    lease.pending.extend(
        plan.stages()
            .iter()
            .filter(|stage| matches!(report.outcomes[stage.id.0], StageOutcome::Undrained { .. }))
            .cloned(),
    );
    lease.report = Some(report);
    Ok(lease)
}

impl<E: StageExecutor> ExecutionLease<E> {
    pub fn report(&self) -> &ExecutionReport {
        self.report.as_ref().expect("execution returned its report")
    }

    /// Retry only the outstanding waits. A drained failure stays unreadable.
    pub fn drain(&mut self) -> Result<(), CudaError> {
        let report = self.report.as_mut().expect("execution returned its report");
        let (executor, _) = self.owned.as_mut().expect("execution owns its lease");
        let mut first_error = None;
        self.pending.retain(|stage| {
            let outcome = &mut report.outcomes[stage.id.0];
            match executor.synchronize(stage) {
                Ok(()) => {
                    if let StageOutcome::Undrained { error, .. } = outcome {
                        *outcome = StageOutcome::Failed(error.clone());
                    }
                    false
                }
                Err(err) => {
                    if let StageOutcome::Undrained { drain_error, .. } = outcome {
                        *drain_error = err.clone();
                    }
                    first_error.get_or_insert(err);
                    true
                }
            }
        });
        first_error.map_or(Ok(()), Err)
    }

    /// Recover the executor and reservation after completion is established.
    /// The reservation can remain held through result publication.
    pub fn into_drained_parts(mut self) -> Result<(E, ResourceLease), Self> {
        if self.pending.is_empty() {
            Ok(self.owned.take().expect("execution owns its lease"))
        } else {
            Err(self)
        }
    }
}

impl<E> Drop for ExecutionLease<E> {
    fn drop(&mut self) {
        if self.report.is_none() || !self.pending.is_empty() {
            // This also covers an executor that panics after partial submission.
            std::mem::forget(self.owned.take());
        }
    }
}
