//! Per-task evaluation accounting for resident population search.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum EvaluationKind {
    Local,
    Value,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EvaluationWork {
    pub(crate) joint_evaluations: u64,
    pub(crate) energy_only_evaluations: u64,
    pub(crate) other_evaluations: u64,
}

impl EvaluationWork {
    fn checked_total(self) -> Option<u64> {
        self.joint_evaluations
            .checked_add(self.energy_only_evaluations)?
            .checked_add(self.other_evaluations)
    }

    /// Keep each category's best representable lower bound and report whether
    /// all counters and their total are representable.
    fn add_lower_bound(&mut self, work: Self) -> bool {
        let joint = self.joint_evaluations.checked_add(work.joint_evaluations);
        let value = self
            .energy_only_evaluations
            .checked_add(work.energy_only_evaluations);
        let other = self.other_evaluations.checked_add(work.other_evaluations);
        self.joint_evaluations = joint.unwrap_or(u64::MAX);
        self.energy_only_evaluations = value.unwrap_or(u64::MAX);
        self.other_evaluations = other.unwrap_or(u64::MAX);
        joint.is_some() && value.is_some() && other.is_some() && self.checked_total().is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WorkOwner {
    pub(crate) task_id: u64,
    pub(crate) attempt_id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WorkRoute {
    pub(crate) owner: WorkOwner,
    pub(crate) batch_id: u64,
    pub(crate) slot_index: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkReceipt {
    /// Verified terminal work includes calls that failed. Zero can represent
    /// cancellation before the first evaluation when that is known.
    Complete(EvaluationKind, EvaluationWork),
    /// Completion is indeterminate and the counters are verified lower bounds.
    Indeterminate(EvaluationKind, EvaluationWork),
}

#[derive(Debug)]
pub(crate) struct WorkSlot {
    route: WorkRoute,
    kind: EvaluationKind,
    budget: u64,
}

impl WorkSlot {
    pub(crate) const EMPTY: Self = Self {
        route: WorkRoute {
            owner: WorkOwner {
                task_id: 0,
                attempt_id: 0,
            },
            batch_id: 0,
            slot_index: 0,
        },
        kind: EvaluationKind::Local,
        budget: 0,
    };

    pub(crate) fn route(&self) -> WorkRoute {
        self.route
    }

    pub(crate) fn kind(&self) -> EvaluationKind {
        self.kind
    }

    pub(crate) fn budget(&self) -> u64 {
        self.budget
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkError {
    InvalidBatch,
    BatchInFlight,
    AdmissionClosed,
    WrongOwner,
    WrongBatch,
    SlotNotReserved,
    WrongEvaluationKind,
    CounterOverflow,
    OverBudget,
    IndeterminateWork,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WorkSnapshot {
    pub(crate) known: EvaluationWork,
    pub(crate) remaining: u64,
    pub(crate) unresolved: u64,
    pub(crate) indeterminate: bool,
}

/// One device owner serializes reservation and settlement. The owner's slot
/// buffer is reused across batches and retained in logical order until finish.
pub(crate) struct PopulationWork {
    owner: WorkOwner,
    total_cap: u64,
    known: EvaluationWork,
    unresolved: u64,
    batch_id: u64,
    active: bool,
    indeterminate: bool,
    fault: Option<WorkError>,
}

impl PopulationWork {
    /// Match the completed round before generating the next cohort.
    pub(crate) fn check_admission(
        &self,
        owner: WorkOwner,
        previous_batch_id: u64,
    ) -> Result<(), WorkError> {
        if owner != self.owner {
            return Err(WorkError::WrongOwner);
        }
        if previous_batch_id != self.batch_id {
            return Err(WorkError::WrongBatch);
        }
        if self.active {
            return Err(WorkError::BatchInFlight);
        }
        if self.indeterminate || self.fault.is_some() || self.unresolved != 0 {
            return Err(WorkError::AdmissionClosed);
        }
        Ok(())
    }

    /// An uncapped task uses `u64::MAX` as its representable limit.
    pub(crate) fn new(owner: WorkOwner, total_cap: u64) -> Self {
        Self {
            owner,
            total_cap,
            known: EvaluationWork::default(),
            unresolved: 0,
            batch_id: 0,
            active: false,
            indeterminate: false,
            fault: None,
        }
    }

    fn remaining(&self) -> u64 {
        self.total_cap
            .saturating_sub(self.known.checked_total().unwrap_or(u64::MAX))
            .saturating_sub(self.unresolved)
    }

    pub(crate) fn snapshot(&self) -> WorkSnapshot {
        WorkSnapshot {
            known: self.known,
            remaining: self.remaining(),
            unresolved: self.unresolved,
            indeterminate: self.indeterminate || self.unresolved != 0,
        }
    }

    /// Reserve the entire logical round before dispatch, including value-only
    /// LGA slots. Physical launches may split this plan using each slot's
    /// original cap. A zero budget excludes that slot for the whole round.
    /// Refunds become available for new reservations after the round finishes.
    pub(crate) fn reserve_batch(
        &mut self,
        local_cap: u64,
        kinds: &[EvaluationKind],
        slots: &mut [WorkSlot],
    ) -> Result<u64, WorkError> {
        if self.indeterminate || self.fault.is_some() {
            return Err(WorkError::AdmissionClosed);
        }
        if self.active {
            return Err(WorkError::BatchInFlight);
        }
        if kinds.len() != slots.len() || local_cap == 0 {
            return Err(WorkError::InvalidBatch);
        }
        let batch_id = self
            .batch_id
            .checked_add(1)
            .ok_or(WorkError::CounterOverflow)?;
        let available = self.remaining();
        let mut remaining = available;
        for (slot_index, (&kind, slot)) in kinds.iter().zip(slots).enumerate() {
            let cap = match kind {
                EvaluationKind::Local => local_cap,
                EvaluationKind::Value => 1,
            };
            let budget = cap.min(remaining);
            *slot = WorkSlot {
                route: WorkRoute {
                    owner: self.owner,
                    batch_id,
                    slot_index,
                },
                kind,
                budget,
            };
            remaining -= budget;
        }
        self.unresolved = available - remaining;
        self.batch_id = batch_id;
        self.active = true;
        Ok(batch_id)
    }

    /// Settle the receipt tagged with its launch route. Pass the same
    /// task-owned slot slice used to reserve the logical round.
    pub(crate) fn settle(
        &mut self,
        route: WorkRoute,
        slots: &mut [WorkSlot],
        receipt: WorkReceipt,
    ) -> Result<(), WorkError> {
        if route.owner != self.owner {
            return Err(WorkError::WrongOwner);
        }
        self.check_batch(route.batch_id)?;
        let slot = slots
            .get_mut(route.slot_index)
            .ok_or(WorkError::SlotNotReserved)?;
        let budget = slot.budget;
        if slot.route != route || budget == 0 || budget > self.unresolved {
            return Err(WorkError::SlotNotReserved);
        }

        let (kind, work, indeterminate) = match receipt {
            WorkReceipt::Complete(kind, work) => (kind, work, false),
            WorkReceipt::Indeterminate(kind, work) => (kind, work, true),
        };
        slot.budget = 0;
        if kind != slot.kind
            || (kind == EvaluationKind::Value
                && (work.joint_evaluations != 0 || work.other_evaluations != 0))
        {
            self.record_fault(WorkError::WrongEvaluationKind);
            return Err(WorkError::WrongEvaluationKind);
        }
        self.indeterminate |= indeterminate;
        let representable = self.known.add_lower_bound(work);
        let spent = work.checked_total();
        if let Some(spent) = spent {
            let released = if indeterminate {
                spent.min(budget)
            } else {
                budget
            };
            self.unresolved -= released;
        }
        if !representable {
            self.record_fault(WorkError::CounterOverflow);
            self.indeterminate = true;
            return Err(WorkError::CounterOverflow);
        }
        if spent.is_some_and(|spent| spent > budget) {
            self.record_fault(WorkError::OverBudget);
            return Err(WorkError::OverBudget);
        }
        Ok(())
    }

    /// End receipt collection. Missing receipts keep their reservations and
    /// close admission permanently, as does any indeterminate receipt.
    pub(crate) fn finish_batch(&mut self, batch_id: u64) -> Result<(), WorkError> {
        self.check_batch(batch_id)?;
        self.active = false;
        self.indeterminate |= self.unresolved != 0;
        if let Some(fault) = self.fault {
            return Err(fault);
        }
        if self.indeterminate {
            return Err(WorkError::IndeterminateWork);
        }
        Ok(())
    }

    fn record_fault(&mut self, error: WorkError) {
        if self.fault.is_none() {
            self.fault = Some(error);
        }
    }

    fn check_batch(&self, batch_id: u64) -> Result<(), WorkError> {
        if self.active && batch_id == self.batch_id {
            Ok(())
        } else {
            Err(WorkError::WrongBatch)
        }
    }
}
