//! Exact OPT-00 accounting before accepted-pose replay.

use crate::abi::{
    self, FD_OPT_BEST_STATE_NOT_CONVERGED, FD_OPT_CONVERGED, FD_OPT_LINE_SEARCH_FAILED,
    FD_OPT_MAX_EVALUATIONS, FD_OPT_MAX_ITERATIONS, FD_OPT_NUMERICAL_FAILURE,
};
use crate::population_work::{
    EvaluationKind, EvaluationWork, PopulationWork, WorkError, WorkOwner, WorkReceipt, WorkSlot,
};

#[cfg(not(test))]
use crate::population_prepare::CsaPrepareReceipt;
#[cfg(not(test))]
use cuda_device::{kernel, thread};

pub const FD_CSA_SETTLE_PREPARE_FAULT: u32 = 1;
pub const FD_CSA_SETTLE_INVALID_ROUTE: u32 = 2;
pub const FD_CSA_SETTLE_INVALID_SUMMARY: u32 = 3;
pub const FD_CSA_SETTLE_OVER_BUDGET: u32 = 4;
pub const FD_CSA_SETTLE_COUNTER_OVERFLOW: u32 = 5;
pub const FD_CSA_SETTLE_INDETERMINATE: u32 = 6;

const NO_SUMMARY: u32 = u32::MAX;

/// Persistent cumulative accounting and the current round's completion gate.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsaSettleReceipt {
    pub task_id: u64,
    pub attempt_id: u64,
    pub batch_id: u64,
    pub joint_evaluations: u64,
    pub energy_only_evaluations: u64,
    pub other_evaluations: u64,
    pub remaining: u64,
    pub unresolved: u64,
    pub status: u32,
    pub ready: u32,
    pub admitted: u32,
    pub verified: u32,
    pub local_failures: u32,
    pub indeterminate: u32,
}

const _: () = {
    assert!(core::mem::size_of::<CsaSettleReceipt>() == 88);
    assert!(core::mem::align_of::<CsaSettleReceipt>() == 8);
    assert!(core::mem::offset_of!(CsaSettleReceipt, status) == 64);
};

#[derive(Clone, Copy)]
pub(crate) struct SettleRound {
    pub(crate) owner: WorkOwner,
    pub(crate) batch_id: u64,
    pub(crate) planned: u32,
    pub(crate) admitted: u32,
    pub(crate) prepare_status: u32,
    pub(crate) rows: u32,
}

impl CsaSettleReceipt {
    pub(crate) fn fault(&mut self, status: u32) {
        if self.status == 0 {
            self.status = status;
        }
    }

    pub(crate) fn record_error(&mut self, error: WorkError) {
        match error {
            WorkError::OverBudget => self.fault(FD_CSA_SETTLE_OVER_BUDGET),
            WorkError::CounterOverflow => self.fault(FD_CSA_SETTLE_COUNTER_OVERFLOW),
            WorkError::IndeterminateWork => self.fault(FD_CSA_SETTLE_INDETERMINATE),
            _ => {
                self.indeterminate = 1;
                self.fault(FD_CSA_SETTLE_INVALID_ROUTE);
            }
        }
    }
}

pub(crate) fn is_terminal(status: u32) -> bool {
    matches!(
        status,
        FD_OPT_CONVERGED
            | FD_OPT_MAX_ITERATIONS
            | FD_OPT_MAX_EVALUATIONS
            | FD_OPT_LINE_SEARCH_FAILED
            | FD_OPT_NUMERICAL_FAILURE
            | FD_OPT_BEST_STATE_NOT_CONVERGED
    )
}

pub(crate) fn valid_work(summary: abi::FdLocalOptSummaryF32, cap: u32) -> bool {
    match summary.status {
        FD_OPT_MAX_EVALUATIONS => summary.evaluations == cap,
        FD_OPT_LINE_SEARCH_FAILED => summary.evaluations > 0 && summary.evaluations < cap,
        FD_OPT_NUMERICAL_FAILURE => true,
        _ => summary.evaluations > 0,
    }
}

pub(crate) fn settle_round(
    work: &mut PopulationWork,
    slots: &mut [WorkSlot],
    previous: CsaSettleReceipt,
    round: SettleRound,
    read_row: impl Fn(u32) -> (u32, abi::FdLocalOptSummaryF32),
) -> CsaSettleReceipt {
    if previous.status != 0 {
        return CsaSettleReceipt {
            ready: 0,
            ..previous
        };
    }
    let mut result = CsaSettleReceipt {
        task_id: round.owner.task_id,
        attempt_id: round.owner.attempt_id,
        batch_id: if round.batch_id == 0 {
            previous.batch_id
        } else {
            round.batch_id
        },
        admitted: round.admitted,
        ..CsaSettleReceipt::default()
    };
    if round.prepare_status != 0 {
        result.fault(FD_CSA_SETTLE_PREPARE_FAULT);
    }
    let replayed = previous.ready != 0
        && (previous.task_id != result.task_id
            || previous.attempt_id != result.attempt_id
            || (round.batch_id != 0 && previous.batch_id >= round.batch_id));
    if replayed
        || round.planned > round.rows
        || round.planned as usize != slots.len()
        || round.admitted > round.planned
        || (round.batch_id == 0 && round.admitted != 0)
    {
        result.indeterminate = 1;
        result.fault(FD_CSA_SETTLE_INVALID_ROUTE);
    } else {
        for row in 0..round.rows {
            let (cap, summary) = read_row(row);
            let slot = slots.get(row as usize);
            let budget = slot.map_or(0, WorkSlot::budget);
            let routed = slot.is_none_or(|slot| {
                let route = slot.route();
                route.owner == round.owner
                    && route.batch_id == round.batch_id
                    && route.slot_index == row as usize
            });
            if !routed || u64::from(cap) != budget || (cap > 0) != (row < round.admitted) {
                result.indeterminate = 1;
                result.fault(FD_CSA_SETTLE_INVALID_ROUTE);
                continue;
            }
            if cap == 0 {
                if summary.status != NO_SUMMARY || summary.evaluations != 0 {
                    result.indeterminate = 1;
                    result.fault(FD_CSA_SETTLE_INVALID_SUMMARY);
                }
                continue;
            }

            let work_count = EvaluationWork {
                joint_evaluations: u64::from(summary.evaluations),
                ..EvaluationWork::default()
            };
            let terminal = is_terminal(summary.status);
            let overspent = summary.evaluations > cap;
            let receipt = if terminal && (overspent || valid_work(summary, cap)) {
                WorkReceipt::Complete(EvaluationKind::Local, work_count)
            } else {
                result.indeterminate = 1;
                result.fault(FD_CSA_SETTLE_INVALID_SUMMARY);
                WorkReceipt::Indeterminate(EvaluationKind::Local, EvaluationWork::default())
            };
            let Some(slot) = slot else {
                // A positive cap can only match a slot's reservation.
                result.indeterminate = 1;
                result.fault(FD_CSA_SETTLE_INVALID_ROUTE);
                continue;
            };
            match work.settle(slot.route(), slots, receipt) {
                Ok(()) if matches!(receipt, WorkReceipt::Complete(..)) => {
                    result.verified += 1;
                    result.local_failures += u32::from(matches!(
                        summary.status,
                        FD_OPT_LINE_SEARCH_FAILED | FD_OPT_NUMERICAL_FAILURE
                    ));
                }
                Ok(()) => {}
                Err(error) => result.record_error(error),
            }
        }
        if round.batch_id != 0 {
            if let Err(error) = work.finish_batch(round.batch_id) {
                result.record_error(error);
            }
        }
    }

    let snapshot = work.snapshot();
    result.joint_evaluations = snapshot.known.joint_evaluations;
    result.energy_only_evaluations = snapshot.known.energy_only_evaluations;
    result.other_evaluations = snapshot.known.other_evaluations;
    result.remaining = snapshot.remaining;
    result.unresolved = snapshot.unresolved;
    result.indeterminate |= u32::from(snapshot.indeterminate);
    if result.indeterminate != 0 {
        result.fault(FD_CSA_SETTLE_INDETERMINATE);
    }
    result.ready = u32::from(result.status == 0);
    result
}

/// Settle every admitted row on one owner thread after its solver completes.
///
/// # Safety
/// Launch one block with one thread on the owner context. Order preparation,
/// solver, settlement and subsequent replay with one stream or explicit
/// events. Prepare poisons every summary with status `u32::MAX` and a zero
/// count. The solver writes exact final summaries in-place only for admitted
/// rows. Keep caps and summary rows immutable through settlement.
/// The prepared receipt is valid for this logical round and `round_rows`
/// covers both input arrays. Work storage holds one initialized
/// `PopulationWork`. Slot storage has prepare's same capacity and type,
/// with at least `round_rows` slots and the reported planned prefix
/// initialized for a nonzero batch. Initialize the persistent settlement
/// receipt to zero for a fresh task. Mutable buffers must be aligned,
/// live through completion and disjoint from all other pointers. Consumers
/// require `status == 0 && ready == 1` before processing accepted results.
#[cfg(not(test))]
#[kernel]
pub unsafe fn fd_population_csa_settle_opt00(
    work_storage: *mut u64,
    slots_storage: *mut u64,
    prepared: *const CsaPrepareReceipt,
    evaluation_caps: *const u32,
    summaries: *const abi::FdLocalOptSummaryF32,
    receipt: *mut CsaSettleReceipt,
    round_rows: u32,
    task_id: u64,
    attempt_id: u64,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let previous = unsafe { *receipt };
    let prepared = unsafe { &*prepared };
    let work = unsafe { &mut *work_storage.cast::<PopulationWork>() };
    let slots = if prepared.batch_id != 0 && prepared.planned <= round_rows {
        unsafe {
            core::slice::from_raw_parts_mut(
                slots_storage.cast::<WorkSlot>(),
                prepared.planned as usize,
            )
        }
    } else {
        &mut []
    };
    let round = SettleRound {
        owner: WorkOwner {
            task_id,
            attempt_id,
        },
        batch_id: prepared.batch_id,
        planned: if prepared.batch_id == 0 && prepared.status != 0 {
            0
        } else {
            prepared.planned
        },
        admitted: prepared.admitted,
        prepare_status: prepared.status,
        rows: round_rows,
    };
    let result = settle_round(work, slots, previous, round, |row| unsafe {
        let index = row as usize;
        (*evaluation_caps.add(index), *summaries.add(index))
    });
    unsafe { receipt.write(result) };
}
