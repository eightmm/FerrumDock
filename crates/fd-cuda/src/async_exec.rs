//! Async CUDA execution plan: `H2D grid/ligand -> kernel batch -> D2H readout`.
//!
//! The plan is pure data: each stage names its stream and the stages whose
//! completion events it must wait on. [`execute_plan`] issues stages in order
//! through a [`StageExecutor`] (the driver-backed implementation records one
//! event per stage and waits on dependency events). A failed stage is never
//! retried or replaced by a CPU path: its transitive dependents are skipped
//! and the first error is returned with the full per-stage report.

use crate::CudaError;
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

/// Issues one stage on its stream after waiting on its dependency events.
pub trait StageExecutor {
    fn issue(&mut self, stage: &Stage) -> Result<(), CudaError>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageOutcome {
    Completed,
    Failed(CudaError),
    /// Not issued because a dependency failed or was skipped.
    Skipped {
        caused_by: StageId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionReport {
    pub outcomes: Vec<StageOutcome>,
}

impl ExecutionReport {
    pub fn first_error(&self) -> Option<(StageId, &CudaError)> {
        self.outcomes.iter().enumerate().find_map(|(i, o)| match o {
            StageOutcome::Failed(e) => Some((StageId(i), e)),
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
}

/// Run the plan; failures never abort unrelated batches and never fall back.
pub fn execute_plan<E: StageExecutor>(
    plan: &ExecutionPlan,
    executor: &mut E,
) -> Result<ExecutionReport, PlanError> {
    plan.validate()?;
    let mut outcomes: Vec<StageOutcome> = Vec::with_capacity(plan.stages.len());
    for stage in &plan.stages {
        let blocked = stage
            .waits_on
            .iter()
            .find(|d| !matches!(outcomes[d.0], StageOutcome::Completed));
        let outcome = match blocked {
            Some(&dep) => {
                let root = match outcomes[dep.0] {
                    StageOutcome::Skipped { caused_by } => caused_by,
                    _ => dep,
                };
                StageOutcome::Skipped { caused_by: root }
            }
            None => match executor.issue(stage) {
                Ok(()) => StageOutcome::Completed,
                Err(e) => StageOutcome::Failed(e),
            },
        };
        outcomes.push(outcome);
    }
    Ok(ExecutionReport { outcomes })
}
