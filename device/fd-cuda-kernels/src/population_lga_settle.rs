//! Settle mixed local and value-only LGA work before population updates.

use crate::abi::{
    FD_OPT_LINE_SEARCH_FAILED, FD_OPT_NUMERICAL_FAILURE, FD_PAIR_NONFINITE, FD_PAIR_OK,
    FD_PAIR_SINGULAR, FdLocalOptSummaryF32,
};
use crate::population_lga_prepare::FD_LGA_UNWRITTEN_SUMMARY;
use crate::population_lga_value::{
    FD_LGA_LOCAL_KIND, FD_LGA_VALUE_INVALID_ADMISSION, FD_LGA_VALUE_INVALID_INPUT,
    FD_LGA_VALUE_KIND, FD_LGA_VALUE_PREOBJECTIVE_REFUSAL, LgaValueReceiptF32,
};
use crate::population_settle::{
    CsaSettleReceipt, FD_CSA_SETTLE_INDETERMINATE, FD_CSA_SETTLE_INVALID_ROUTE,
    FD_CSA_SETTLE_INVALID_SUMMARY, FD_CSA_SETTLE_PREPARE_FAULT, SettleRound, is_terminal,
    valid_work,
};
use crate::population_work::{
    EvaluationKind, EvaluationWork, PopulationWork, WorkReceipt, WorkSlot,
};

#[cfg(not(test))]
use crate::{population_lga_prepare::LgaPrepareReceipt, population_work::WorkOwner};
#[cfg(not(test))]
use cuda_device::{kernel, thread};

#[derive(Clone, Copy)]
pub(crate) struct LgaSettleRow {
    pub(crate) cap: u32,
    pub(crate) kind: u8,
    pub(crate) local: FdLocalOptSummaryF32,
    pub(crate) value: LgaValueReceiptF32,
}

impl LgaSettleRow {
    fn local_unwritten(&self) -> bool {
        self.local.status == FD_LGA_UNWRITTEN_SUMMARY && self.local.evaluations == 0
    }

    fn value_unwritten(&self) -> bool {
        self.value.status == FD_LGA_UNWRITTEN_SUMMARY && self.value.evaluations == 0
    }

    fn checked_work(&self, kind: EvaluationKind) -> Option<EvaluationWork> {
        match kind {
            EvaluationKind::Local
                if self.value_unwritten()
                    && is_terminal(self.local.status)
                    && (self.local.evaluations > self.cap || valid_work(self.local, self.cap)) =>
            {
                Some(EvaluationWork {
                    joint_evaluations: u64::from(self.local.evaluations),
                    ..EvaluationWork::default()
                })
            }
            EvaluationKind::Value if self.local_unwritten() => {
                match (self.value.status, self.value.evaluations) {
                    (
                        FD_PAIR_OK
                        | FD_PAIR_SINGULAR
                        | FD_PAIR_NONFINITE
                        | FD_LGA_VALUE_INVALID_INPUT,
                        1,
                    ) => Some(EvaluationWork {
                        energy_only_evaluations: 1,
                        ..EvaluationWork::default()
                    }),
                    (FD_LGA_VALUE_INVALID_ADMISSION | FD_LGA_VALUE_PREOBJECTIVE_REFUSAL, 0) => {
                        Some(EvaluationWork::default())
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

pub(crate) fn settle_lga_round(
    work: Option<&mut PopulationWork>,
    slots: &mut [WorkSlot],
    previous: CsaSettleReceipt,
    round: SettleRound,
    read_row: impl Fn(u32) -> LgaSettleRow,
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
    if round.batch_id == 0 && round.prepare_status != 0 {
        // Prepare can refuse a fresh cohort before initializing the ledger.
        // The last settled receipt is the only accounting state in this path.
        let unverified = replayed
            || round.planned != 0
            || round.admitted != 0
            || !slots.is_empty()
            || (0..round.rows).any(|index| {
                let row = read_row(index);
                row.cap != 0 || !row.local_unwritten() || !row.value_unwritten()
            });
        return CsaSettleReceipt {
            task_id: round.owner.task_id,
            attempt_id: round.owner.attempt_id,
            status: FD_CSA_SETTLE_PREPARE_FAULT,
            ready: 0,
            admitted: 0,
            verified: 0,
            local_failures: 0,
            indeterminate: previous.indeterminate | u32::from(unverified),
            ..previous
        };
    }
    let Some(work) = work else {
        result.fault(FD_CSA_SETTLE_INVALID_ROUTE);
        return CsaSettleReceipt {
            ready: 0,
            indeterminate: 1,
            status: result.status,
            ..previous
        };
    };
    if replayed
        || round.planned > round.rows
        || round.planned as usize != slots.len()
        || round.admitted > round.planned
        || (round.batch_id == 0 && round.admitted != 0)
    {
        result.indeterminate = 1;
        result.fault(FD_CSA_SETTLE_INVALID_ROUTE);
    } else {
        for index in 0..round.rows {
            let row = read_row(index);
            let slot = slots.get(index as usize);
            let budget = slot.map_or(0, WorkSlot::budget);
            let routed = slot.is_none_or(|slot| {
                let route = slot.route();
                let wire_kind = match slot.kind() {
                    EvaluationKind::Local => FD_LGA_LOCAL_KIND,
                    EvaluationKind::Value => FD_LGA_VALUE_KIND,
                };
                route.owner == round.owner
                    && route.batch_id == round.batch_id
                    && route.slot_index == index as usize
                    && wire_kind == row.kind
            });
            if !routed || u64::from(row.cap) != budget || (row.cap > 0) != (index < round.admitted)
            {
                result.indeterminate = 1;
                result.fault(FD_CSA_SETTLE_INVALID_ROUTE);
                continue;
            }
            let Some(slot) = slot.filter(|_| row.cap > 0) else {
                if !row.local_unwritten() || !row.value_unwritten() {
                    result.indeterminate = 1;
                    result.fault(FD_CSA_SETTLE_INVALID_SUMMARY);
                }
                continue;
            };

            let kind = slot.kind();
            let receipt = match row.checked_work(kind) {
                Some(counted) => WorkReceipt::Complete(kind, counted),
                None => {
                    result.indeterminate = 1;
                    result.fault(FD_CSA_SETTLE_INVALID_SUMMARY);
                    WorkReceipt::Indeterminate(kind, EvaluationWork::default())
                }
            };
            match work.settle(slot.route(), slots, receipt) {
                Ok(()) if matches!(receipt, WorkReceipt::Complete(..)) => {
                    result.verified += 1;
                    result.local_failures += u32::from(
                        kind == EvaluationKind::Local
                            && matches!(
                                row.local.status,
                                FD_OPT_LINE_SEARCH_FAILED | FD_OPT_NUMERICAL_FAILURE
                            ),
                    );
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

/// Settle a prepared LGA round after the local and value producers complete.
///
/// # Safety
/// Launch one block with one thread on the owner context. The prepared
/// receipt, caps, kinds and both summary arrays belong to this logical
/// round and stay immutable through settlement. Caps are the combined
/// reservations, while the local solver uses its own masked caps. The four
/// row arrays each cover `round_rows` entries. Preparation poisons both
/// summaries on every row, and each producer writes only its admitted kind.
/// Unless preparation failed before reservation, work storage holds one
/// initialized task-owned ledger. Slot storage is
/// prepare's same typed allocation with at least `round_rows` slots and
/// the reported planned prefix initialized when a batch was reserved.
/// Initialize the persistent settlement receipt to zero for a fresh task.
/// Mutable buffers must be aligned, live and disjoint from all other
/// pointers. Use one stream or explicit events to order these operations.
/// A consumer may publish results only after checking the round route and
/// `status == 0 && ready == 1`. Each row still requires its own scoring and
/// geometry acceptance checks.
#[cfg(not(test))]
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_population_lga_settle_opt00(
    work_storage: *mut u64,
    slots_storage: *mut u64,
    prepared: *const LgaPrepareReceipt,
    combined_caps: *const u32,
    kinds: *const u8,
    local_summaries: *const FdLocalOptSummaryF32,
    value_receipts: *const LgaValueReceiptF32,
    receipt: *mut CsaSettleReceipt,
    round_rows: u32,
    task_id: u64,
    attempt_id: u64,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let previous = unsafe { *receipt };
    if previous.status != 0 {
        unsafe {
            receipt.write(CsaSettleReceipt {
                ready: 0,
                ..previous
            });
        }
        return;
    }
    let prepared = unsafe { &*prepared };
    let work = if prepared.status != 0 && prepared.batch_id == 0 {
        None
    } else {
        Some(unsafe { &mut *work_storage.cast::<PopulationWork>() })
    };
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
    let result = settle_lga_round(work, slots, previous, round, |row| unsafe {
        let index = row as usize;
        LgaSettleRow {
            cap: *combined_caps.add(index),
            kind: *kinds.add(index),
            local: *local_summaries.add(index),
            value: *value_receipts.add(index),
        }
    });
    unsafe { receipt.write(result) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{FD_OPT_CONVERGED, FD_OPT_MAX_EVALUATIONS};
    use crate::population_settle::FD_CSA_SETTLE_OVER_BUDGET;
    use crate::population_work::{EvaluationKind::*, WorkError, WorkOwner};

    const OWNER: WorkOwner = WorkOwner {
        task_id: 27,
        attempt_id: 5,
    };

    fn local(status: u32, evaluations: u32) -> FdLocalOptSummaryF32 {
        FdLocalOptSummaryF32 {
            status,
            evaluations,
            ..Default::default()
        }
    }

    fn value(status: u32, evaluations: u32) -> LgaValueReceiptF32 {
        LgaValueReceiptF32 {
            status,
            evaluations,
            ..Default::default()
        }
    }

    fn row(cap: u32, kind: u8) -> LgaSettleRow {
        LgaSettleRow {
            cap,
            kind,
            local: local(FD_LGA_UNWRITTEN_SUMMARY, 0),
            value: value(FD_LGA_UNWRITTEN_SUMMARY, 0),
        }
    }

    fn reserve(
        work: &mut PopulationWork,
        slots: &mut [WorkSlot],
        kinds: &[EvaluationKind],
        rows: u32,
    ) -> SettleRound {
        let batch_id = work.reserve_batch(3, kinds, slots).unwrap();
        SettleRound {
            owner: OWNER,
            batch_id,
            planned: kinds.len() as u32,
            admitted: slots.iter().filter(|slot| slot.budget() > 0).count() as u32,
            prepare_status: 0,
            rows,
        }
    }

    #[test]
    fn mixed_reservations_preserve_categories_and_refund_exact_unused_caps() {
        let mut work = PopulationWork::new(OWNER, 8);
        let mut slots = [const { WorkSlot::EMPTY }; 6];
        let round = reserve(
            &mut work,
            &mut slots,
            &[Value, Local, Value, Local, Local, Value],
            7,
        );
        assert_eq!(slots.each_ref().map(WorkSlot::budget), [1, 3, 1, 3, 0, 0]);
        let rows = [
            LgaSettleRow {
                value: value(FD_PAIR_OK, 1),
                ..row(1, FD_LGA_VALUE_KIND)
            },
            LgaSettleRow {
                local: local(FD_OPT_LINE_SEARCH_FAILED, 2),
                ..row(3, FD_LGA_LOCAL_KIND)
            },
            LgaSettleRow {
                value: value(FD_PAIR_NONFINITE, 1),
                ..row(1, FD_LGA_VALUE_KIND)
            },
            LgaSettleRow {
                local: local(FD_OPT_NUMERICAL_FAILURE, 0),
                ..row(3, FD_LGA_LOCAL_KIND)
            },
            row(0, FD_LGA_LOCAL_KIND),
            row(0, FD_LGA_VALUE_KIND),
            row(0, u8::MAX),
        ];
        let got = settle_lga_round(
            Some(&mut work),
            &mut slots,
            Default::default(),
            round,
            |index| rows[index as usize],
        );
        assert_eq!(
            (
                got.status,
                got.ready,
                got.admitted,
                got.verified,
                got.local_failures
            ),
            (0, 1, 4, 4, 2)
        );
        assert_eq!(
            (
                got.joint_evaluations,
                got.energy_only_evaluations,
                got.other_evaluations
            ),
            (2, 2, 0)
        );
        assert_eq!(
            (got.remaining, got.unresolved, got.indeterminate),
            (4, 0, 0)
        );
        let next = reserve(&mut work, &mut slots[..2], &[Local, Value], 2);
        assert_eq!(next.batch_id, round.batch_id + 1);
        assert_eq!(slots[..2].iter().map(WorkSlot::budget).sum::<u64>(), 4);
    }

    #[test]
    fn only_verified_preobjective_refusals_can_refund_a_value_slot() {
        let mut work = PopulationWork::new(OWNER, 4);
        let mut slots = [const { WorkSlot::EMPTY }; 4];
        let round = reserve(&mut work, &mut slots, &[Value; 4], 4);
        let outcomes = [
            value(FD_LGA_VALUE_INVALID_ADMISSION, 0),
            value(FD_LGA_VALUE_PREOBJECTIVE_REFUSAL, 0),
            value(FD_LGA_VALUE_INVALID_INPUT, 1),
            value(FD_PAIR_SINGULAR, 1),
        ];
        let got = settle_lga_round(
            Some(&mut work),
            &mut slots,
            Default::default(),
            round,
            |index| LgaSettleRow {
                value: outcomes[index as usize],
                ..row(1, FD_LGA_VALUE_KIND)
            },
        );
        assert_eq!(
            (got.status, got.ready, got.verified, got.local_failures),
            (0, 1, 4, 0)
        );
        assert_eq!(
            (got.energy_only_evaluations, got.remaining, got.unresolved),
            (2, 2, 0)
        );
    }

    #[test]
    fn unknown_value_work_withholds_capacity_and_preserves_other_terminal_work() {
        for value_result in [
            value(FD_LGA_UNWRITTEN_SUMMARY, 0),
            value(FD_PAIR_OK, 0),
            value(FD_PAIR_OK, 2),
            value(FD_PAIR_NONFINITE, 0),
            value(FD_LGA_VALUE_INVALID_INPUT, 0),
            value(FD_LGA_VALUE_PREOBJECTIVE_REFUSAL, 1),
            value(u32::MAX - 1, 1),
        ] {
            let mut work = PopulationWork::new(OWNER, 6);
            let mut slots = [const { WorkSlot::EMPTY }; 3];
            let round = reserve(&mut work, &mut slots, &[Local, Value, Value], 3);
            let rows = [
                LgaSettleRow {
                    local: local(FD_OPT_CONVERGED, 2),
                    ..row(3, FD_LGA_LOCAL_KIND)
                },
                LgaSettleRow {
                    value: value_result,
                    ..row(1, FD_LGA_VALUE_KIND)
                },
                LgaSettleRow {
                    value: value(FD_PAIR_OK, 1),
                    ..row(1, FD_LGA_VALUE_KIND)
                },
            ];
            let got = settle_lga_round(
                Some(&mut work),
                &mut slots,
                Default::default(),
                round,
                |index| rows[index as usize],
            );
            assert_eq!(
                (got.status, got.ready, got.verified, got.indeterminate),
                (FD_CSA_SETTLE_INVALID_SUMMARY, 0, 2, 1)
            );
            assert_eq!(
                (
                    got.joint_evaluations,
                    got.energy_only_evaluations,
                    got.remaining,
                    got.unresolved
                ),
                (2, 1, 2, 1)
            );
            assert_eq!(
                work.reserve_batch(3, &[Value], &mut slots[..1]),
                Err(WorkError::AdmissionClosed)
            );
            assert_eq!(
                settle_lga_round(Some(&mut work), &mut slots, got, round, |_| {
                    panic!("terminal fault must not inspect later receipts")
                }),
                got
            );
        }
    }

    #[test]
    fn wrong_kind_cap_or_extra_receipt_cannot_complete_the_routed_slot() {
        for (bad, expected) in [
            (row(1, FD_LGA_LOCAL_KIND), FD_CSA_SETTLE_INVALID_ROUTE),
            (row(2, FD_LGA_VALUE_KIND), FD_CSA_SETTLE_INVALID_ROUTE),
            (
                LgaSettleRow {
                    local: local(FD_OPT_CONVERGED, 1),
                    value: value(FD_PAIR_OK, 1),
                    ..row(1, FD_LGA_VALUE_KIND)
                },
                FD_CSA_SETTLE_INVALID_SUMMARY,
            ),
        ] {
            let mut work = PopulationWork::new(OWNER, 1);
            let mut slots = [WorkSlot::EMPTY];
            let round = reserve(&mut work, &mut slots, &[Value], 1);
            let got = settle_lga_round(
                Some(&mut work),
                &mut slots,
                Default::default(),
                round,
                |_| bad,
            );
            assert_eq!(
                (got.status, got.ready, got.verified, got.unresolved),
                (expected, 0, 0, 1)
            );
        }

        let mut work = PopulationWork::new(OWNER, 1);
        let mut slots = [const { WorkSlot::EMPTY }; 2];
        let round = reserve(&mut work, &mut slots, &[Value, Local], 2);
        let rows = [
            LgaSettleRow {
                value: value(FD_PAIR_OK, 1),
                ..row(1, FD_LGA_VALUE_KIND)
            },
            LgaSettleRow {
                local: local(FD_OPT_CONVERGED, 1),
                ..row(0, FD_LGA_LOCAL_KIND)
            },
        ];
        let got = settle_lga_round(
            Some(&mut work),
            &mut slots,
            Default::default(),
            round,
            |index| rows[index as usize],
        );
        assert_eq!(
            (got.status, got.ready, got.verified, got.indeterminate),
            (FD_CSA_SETTLE_INVALID_SUMMARY, 0, 1, 1)
        );
        assert_eq!((got.energy_only_evaluations, got.joint_evaluations), (1, 0));
    }

    #[test]
    fn exact_local_overspend_remains_counted_but_disables_publication() {
        let mut work = PopulationWork::new(OWNER, 7);
        let mut slots = [const { WorkSlot::EMPTY }; 2];
        let round = reserve(&mut work, &mut slots, &[Local, Value], 2);
        let rows = [
            LgaSettleRow {
                local: local(FD_OPT_MAX_EVALUATIONS, 4),
                ..row(3, FD_LGA_LOCAL_KIND)
            },
            LgaSettleRow {
                value: value(FD_PAIR_OK, 1),
                ..row(1, FD_LGA_VALUE_KIND)
            },
        ];
        let got = settle_lga_round(
            Some(&mut work),
            &mut slots,
            Default::default(),
            round,
            |index| rows[index as usize],
        );
        assert_eq!(
            (got.status, got.ready, got.indeterminate),
            (FD_CSA_SETTLE_OVER_BUDGET, 0, 0)
        );
        assert_eq!(
            (
                got.joint_evaluations,
                got.energy_only_evaluations,
                got.remaining,
                got.unresolved
            ),
            (4, 1, 2, 0)
        );
    }

    #[test]
    fn stale_round_and_foreign_attempt_do_not_claim_work() {
        let mut work = PopulationWork::new(OWNER, 3);
        let mut slots = [WorkSlot::EMPTY];
        let round = reserve(&mut work, &mut slots, &[Value], 1);
        let row = LgaSettleRow {
            value: value(FD_PAIR_OK, 1),
            ..row(1, FD_LGA_VALUE_KIND)
        };
        let previous = settle_lga_round(
            Some(&mut work),
            &mut slots,
            Default::default(),
            round,
            |_| row,
        );
        let replayed = settle_lga_round(Some(&mut work), &mut slots, previous, round, |_| {
            panic!("stale round must not inspect summaries")
        });
        assert_eq!(
            (
                replayed.status,
                replayed.ready,
                replayed.energy_only_evaluations
            ),
            (FD_CSA_SETTLE_INVALID_ROUTE, 0, 1)
        );

        let mut work = PopulationWork::new(OWNER, 3);
        let mut round = reserve(&mut work, &mut slots, &[Value], 1);
        round.owner.attempt_id += 1;
        let foreign = settle_lga_round(
            Some(&mut work),
            &mut slots,
            Default::default(),
            round,
            |_| row,
        );
        assert_eq!(
            (
                foreign.status,
                foreign.ready,
                foreign.energy_only_evaluations,
                foreign.unresolved
            ),
            (FD_CSA_SETTLE_INVALID_ROUTE, 0, 0, 1)
        );
    }

    #[test]
    fn failed_preparation_without_reservation_preserves_exact_prior_work() {
        let mut work = PopulationWork::new(OWNER, 3);
        let mut slots = [WorkSlot::EMPTY];
        let round = reserve(&mut work, &mut slots, &[Value], 1);
        let previous = settle_lga_round(
            Some(&mut work),
            &mut slots,
            Default::default(),
            round,
            |_| LgaSettleRow {
                value: value(FD_PAIR_OK, 1),
                ..row(1, FD_LGA_VALUE_KIND)
            },
        );
        let no_batch = SettleRound {
            batch_id: 0,
            planned: 0,
            admitted: 0,
            prepare_status: 1,
            ..round
        };
        let got = settle_lga_round(None, &mut [], previous, no_batch, |_| row(0, u8::MAX));
        assert_eq!(
            (got.status, got.ready, got.batch_id, got.indeterminate),
            (FD_CSA_SETTLE_PREPARE_FAULT, 0, round.batch_id, 0)
        );
        assert_eq!(
            (got.energy_only_evaluations, got.remaining, got.unresolved),
            (1, 2, 0)
        );
    }
}
