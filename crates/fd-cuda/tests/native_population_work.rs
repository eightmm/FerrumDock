#![deny(unsafe_code)]

#[path = "../../../device/fd-cuda-kernels/src/population_work.rs"]
mod population_work;

use fd_optim::mc_search::{CountedLocalOptResult, LocalOptWork, SearchError};
use population_work::{
    EvaluationKind::{Local, Value},
    EvaluationWork, PopulationWork, WorkError, WorkOwner, WorkReceipt, WorkRoute, WorkSlot,
    WorkSnapshot,
};

const OWNER: WorkOwner = WorkOwner {
    task_id: 42,
    attempt_id: 7,
};

fn evaluations(joint: u64, value: u64, other: u64) -> EvaluationWork {
    EvaluationWork {
        joint_evaluations: joint,
        energy_only_evaluations: value,
        other_evaluations: other,
    }
}

fn counters(cpu: LocalOptWork) -> EvaluationWork {
    evaluations(
        cpu.joint_evaluations as u64,
        cpu.energy_only_evaluations as u64,
        cpu.other_evaluations as u64,
    )
}

#[test]
fn reserves_mixed_candidates_in_logical_order_before_dispatch() {
    let kinds = [Local, Value, Local, Value, Local];
    for total_cap in [0, 1, 4, 5, 7, 9, 12, 20, u64::MAX - 1, u64::MAX] {
        for local_cap in [1, 4, u64::MAX] {
            let requested = [local_cap, 1, local_cap, 1, local_cap];
            let mut cpu_prefix = 0_u128;
            let mut expected = [0; 5];
            for (index, cap) in requested.into_iter().enumerate() {
                let before = cpu_prefix.min(u128::from(total_cap));
                cpu_prefix += u128::from(cap);
                let after = cpu_prefix.min(u128::from(total_cap));
                expected[index] = (after - before) as u64;
            }
            let reserved = cpu_prefix.min(u128::from(total_cap)) as u64;

            let mut work = PopulationWork::new(OWNER, total_cap);
            assert_eq!(work.check_admission(OWNER, 0), Ok(()));
            let mut slots = [const { WorkSlot::EMPTY }; 5];
            let batch = work.reserve_batch(local_cap, &kinds, &mut slots).unwrap();
            assert_eq!(
                work.check_admission(OWNER, batch),
                Err(WorkError::BatchInFlight)
            );
            assert_eq!(slots.each_ref().map(WorkSlot::budget), expected);
            assert_eq!(
                work.snapshot(),
                WorkSnapshot {
                    known: EvaluationWork::default(),
                    remaining: total_cap - reserved,
                    unresolved: reserved,
                    indeterminate: reserved != 0,
                }
            );
            for (index, budget) in expected.into_iter().enumerate() {
                if budget != 0 {
                    assert_eq!(slots[index].kind(), kinds[index]);
                    work.settle(
                        slots[index].route(),
                        &mut slots,
                        WorkReceipt::Complete(kinds[index], EvaluationWork::default()),
                    )
                    .unwrap();
                }
            }
            work.finish_batch(batch).unwrap();
            assert_eq!(work.check_admission(OWNER, batch), Ok(()));
            assert_eq!(
                work.check_admission(OWNER, batch - 1),
                Err(WorkError::WrongBatch)
            );
            assert_eq!(work.snapshot().remaining, total_cap);
        }
    }
}

#[test]
fn settles_definite_failure_and_verified_cancel_against_cpu_counts() {
    let cpu = [
        LocalOptWork {
            joint_evaluations: 2,
            energy_only_evaluations: 1,
            other_evaluations: 1,
        },
        LocalOptWork {
            energy_only_evaluations: 1,
            ..LocalOptWork::default()
        },
        LocalOptWork::default(),
        LocalOptWork::joint(1),
    ];
    let mut work = PopulationWork::new(OWNER, 10);
    let mut slots = [const { WorkSlot::EMPTY }; 4];
    let kinds = [Local, Value, Local, Local];
    let batch = work.reserve_batch(4, &kinds, &mut slots).unwrap();
    assert_eq!(slots.each_ref().map(WorkSlot::budget), [4, 1, 4, 1]);
    for index in [2, 0, 3, 1] {
        let interrupted = SearchError::EvaluatorMismatch("test evaluation interrupted");
        let counted = CountedLocalOptResult::complete(Err(interrupted), cpu[index]);
        assert!(!counted.is_indeterminate());
        work.settle(
            slots[index].route(),
            &mut slots,
            WorkReceipt::Complete(kinds[index], counters(counted.work)),
        )
        .unwrap();
    }
    work.finish_batch(batch).unwrap();
    assert_eq!(
        work.snapshot(),
        WorkSnapshot {
            known: evaluations(3, 2, 1),
            remaining: 4,
            unresolved: 0,
            indeterminate: false,
        }
    );
    work.reserve_batch(4, &[Local, Local, Local, Local], &mut slots)
        .unwrap();
    assert_eq!(slots.each_ref().map(WorkSlot::budget), [4, 0, 0, 0]);
}

#[test]
fn partial_batch_retains_missing_and_indeterminate_credits() {
    let mut work = PopulationWork::new(OWNER, 10);
    let mut slots = [const { WorkSlot::EMPTY }; 3];
    let batch = work.reserve_batch(4, &[Local; 3], &mut slots).unwrap();
    let counted = CountedLocalOptResult::indeterminate(
        SearchError::EvaluatorMismatch("test missing terminal receipt"),
        LocalOptWork {
            joint_evaluations: 1,
            energy_only_evaluations: 1,
            other_evaluations: 1,
        },
    );
    assert!(counted.is_indeterminate());
    let partial = WorkReceipt::Indeterminate(Local, counters(counted.work));
    work.settle(slots[1].route(), &mut slots, partial).unwrap();
    assert_eq!(
        work.settle(slots[1].route(), &mut slots, partial),
        Err(WorkError::SlotNotReserved)
    );
    work.settle(
        slots[2].route(),
        &mut slots,
        WorkReceipt::Complete(Local, evaluations(1, 0, 0)),
    )
    .unwrap();
    assert_eq!(work.finish_batch(batch), Err(WorkError::IndeterminateWork));
    assert_eq!(
        work.snapshot(),
        WorkSnapshot {
            known: evaluations(2, 1, 1),
            remaining: 1,
            unresolved: 5,
            indeterminate: true,
        }
    );
    assert_eq!(
        work.reserve_batch(4, &[Local; 3], &mut slots),
        Err(WorkError::AdmissionClosed)
    );
}

#[test]
fn a_full_indeterminate_receipt_still_closes_admission() {
    let mut work = PopulationWork::new(OWNER, 10);
    let mut slots = [WorkSlot::EMPTY];
    let batch = work.reserve_batch(4, &[Local], &mut slots).unwrap();
    work.settle(
        slots[0].route(),
        &mut slots,
        WorkReceipt::Indeterminate(Local, evaluations(4, 0, 0)),
    )
    .unwrap();
    assert_eq!(work.finish_batch(batch), Err(WorkError::IndeterminateWork));
    assert_eq!(
        work.snapshot(),
        WorkSnapshot {
            known: evaluations(4, 0, 0),
            remaining: 6,
            unresolved: 0,
            indeterminate: true,
        }
    );
    assert_eq!(
        work.reserve_batch(4, &[Local], &mut slots),
        Err(WorkError::AdmissionClosed)
    );
}

#[test]
fn rejects_duplicate_and_stale_settlement_without_charging() {
    let mut work = PopulationWork::new(OWNER, 5);
    let mut slots = [WorkSlot::EMPTY];
    assert_eq!(
        work.reserve_batch(4, &[Local, Value], &mut slots),
        Err(WorkError::InvalidBatch)
    );
    let first = work.reserve_batch(4, &[Local], &mut slots).unwrap();
    let first_route = slots[0].route();
    let receipt = WorkReceipt::Complete(Local, evaluations(2, 0, 0));
    assert_eq!(
        work.reserve_batch(4, &[Value], &mut slots),
        Err(WorkError::BatchInFlight)
    );
    let wrong_index = WorkRoute {
        slot_index: 1,
        ..first_route
    };
    assert_eq!(
        work.settle(wrong_index, &mut slots, receipt),
        Err(WorkError::SlotNotReserved)
    );
    work.settle(first_route, &mut slots, receipt).unwrap();
    assert_eq!(
        work.settle(first_route, &mut slots, receipt),
        Err(WorkError::SlotNotReserved)
    );
    work.finish_batch(first).unwrap();

    let second = work.reserve_batch(4, &[Local], &mut slots).unwrap();
    assert_eq!(slots[0].budget(), 3);
    assert_eq!(
        work.settle(first_route, &mut slots, receipt),
        Err(WorkError::WrongBatch)
    );
    assert_eq!(work.finish_batch(first), Err(WorkError::WrongBatch));
    work.settle(slots[0].route(), &mut slots, receipt).unwrap();
    work.finish_batch(second).unwrap();
    assert_eq!(work.snapshot().known, evaluations(4, 0, 0));
    assert_eq!(work.snapshot().remaining, 1);
}

#[test]
fn overspend_reports_actual_work_and_allows_other_receipts_to_settle() {
    let mut work = PopulationWork::new(OWNER, 10);
    let mut slots = [const { WorkSlot::EMPTY }; 2];
    let batch = work.reserve_batch(4, &[Local; 2], &mut slots).unwrap();
    let overspent = WorkReceipt::Complete(Local, evaluations(3, 1, 1));
    assert_eq!(
        work.settle(slots[0].route(), &mut slots, overspent),
        Err(WorkError::OverBudget)
    );
    assert_eq!(
        work.settle(slots[0].route(), &mut slots, overspent),
        Err(WorkError::SlotNotReserved)
    );
    work.settle(
        slots[1].route(),
        &mut slots,
        WorkReceipt::Complete(Local, evaluations(2, 0, 0)),
    )
    .unwrap();
    assert_eq!(work.finish_batch(batch), Err(WorkError::OverBudget));
    assert_eq!(
        work.snapshot(),
        WorkSnapshot {
            known: evaluations(5, 1, 1),
            remaining: 3,
            unresolved: 0,
            indeterminate: false,
        }
    );
    assert_eq!(
        work.reserve_batch(4, &[Local; 2], &mut slots),
        Err(WorkError::AdmissionClosed)
    );
}

#[test]
fn counter_overflow_retains_verified_lower_bounds_by_category() {
    for (first, second, expected, unresolved) in [
        // The receipt total overflows, but each of its categories fits.
        (
            evaluations(0, 0, 0),
            evaluations(u64::MAX, 1, 1),
            evaluations(u64::MAX, 1, 1),
            1,
        ),
        // The task total overflows with representable individual categories.
        (
            evaluations(u64::MAX - 1, 0, 0),
            evaluations(0, 1, 1),
            evaluations(u64::MAX - 1, 1, 1),
            0,
        ),
        // One category overflows across receipts. The others still count.
        (
            evaluations(u64::MAX - 1, 0, 0),
            evaluations(2, 3, 4),
            evaluations(u64::MAX, 3, 4),
            0,
        ),
        // Category overflow also faults when the saturated total fits.
        (
            evaluations(u64::MAX - 1, 0, 0),
            evaluations(2, 0, 0),
            evaluations(u64::MAX, 0, 0),
            0,
        ),
    ] {
        let mut work = PopulationWork::new(OWNER, u64::MAX);
        let mut slots = [const { WorkSlot::EMPTY }; 2];
        let batch = work
            .reserve_batch(u64::MAX - 1, &[Local; 2], &mut slots)
            .unwrap();
        work.settle(
            slots[0].route(),
            &mut slots,
            WorkReceipt::Complete(Local, first),
        )
        .unwrap();
        assert_eq!(
            work.settle(
                slots[1].route(),
                &mut slots,
                WorkReceipt::Complete(Local, second),
            ),
            Err(WorkError::CounterOverflow)
        );
        assert_eq!(work.finish_batch(batch), Err(WorkError::CounterOverflow));
        assert_eq!(
            work.snapshot(),
            WorkSnapshot {
                known: expected,
                remaining: 0,
                unresolved,
                indeterminate: true,
            }
        );
        assert_eq!(
            work.reserve_batch(1, &[Local; 2], &mut slots),
            Err(WorkError::AdmissionClosed)
        );
    }
}

#[test]
fn rejects_foreign_task_attempt_and_slot_with_the_same_batch_id() {
    let mut work = PopulationWork::new(OWNER, 8);
    let mut slots = [const { WorkSlot::EMPTY }; 2];
    let batch = work.reserve_batch(4, &[Local; 2], &mut slots).unwrap();
    let own_route = slots[0].route();
    let receipt = WorkReceipt::Complete(Local, evaluations(1, 0, 0));
    let before = work.snapshot();

    for foreign_owner in [
        WorkOwner {
            task_id: 2,
            ..OWNER
        },
        WorkOwner {
            attempt_id: 3,
            ..OWNER
        },
    ] {
        let mut foreign = PopulationWork::new(foreign_owner, 8);
        let mut foreign_slots = [const { WorkSlot::EMPTY }; 2];
        let foreign_batch = foreign
            .reserve_batch(4, &[Local; 2], &mut foreign_slots)
            .unwrap();
        let foreign_route = foreign_slots[0].route();
        assert_eq!(foreign_batch, batch);
        assert_eq!(
            work.settle(foreign_route, &mut slots, receipt),
            Err(WorkError::WrongOwner)
        );
        assert_eq!(
            work.settle(own_route, &mut foreign_slots, receipt),
            Err(WorkError::SlotNotReserved)
        );
        assert_eq!(foreign_slots[0].budget(), 4);
    }

    assert_eq!(
        work.settle(own_route, &mut slots[1..], receipt),
        Err(WorkError::SlotNotReserved)
    );
    assert_eq!(work.snapshot(), before);
    work.settle(own_route, &mut slots, receipt).unwrap();
    work.settle(slots[1].route(), &mut slots, receipt).unwrap();
    work.finish_batch(batch).unwrap();
    assert_eq!(work.snapshot().known, evaluations(2, 0, 0));
}

#[test]
fn receipt_kind_mismatch_quarantines_the_slot_and_closes_admission() {
    for (kind, bad_receipt) in [
        (Value, WorkReceipt::Complete(Local, evaluations(1, 0, 0))),
        (Value, WorkReceipt::Complete(Value, evaluations(1, 0, 0))),
        (Value, WorkReceipt::Complete(Value, evaluations(0, 0, 1))),
        (Local, WorkReceipt::Complete(Value, evaluations(0, 1, 0))),
    ] {
        let mut work = PopulationWork::new(OWNER, 7);
        let mut slots = [const { WorkSlot::EMPTY }; 2];
        let batch = work.reserve_batch(3, &[kind, Local], &mut slots).unwrap();
        let withheld = slots[0].budget();
        let bad_route = slots[0].route();

        assert_eq!(
            work.settle(bad_route, &mut slots, bad_receipt),
            Err(WorkError::WrongEvaluationKind)
        );
        assert_eq!(
            work.settle(bad_route, &mut slots, bad_receipt),
            Err(WorkError::SlotNotReserved)
        );
        work.settle(
            slots[1].route(),
            &mut slots,
            WorkReceipt::Complete(Local, evaluations(1, 0, 0)),
        )
        .unwrap();
        assert_eq!(
            work.finish_batch(batch),
            Err(WorkError::WrongEvaluationKind)
        );
        assert_eq!(
            work.snapshot(),
            WorkSnapshot {
                known: evaluations(1, 0, 0),
                remaining: 6 - withheld,
                unresolved: withheld,
                indeterminate: true,
            }
        );
        assert_eq!(
            work.reserve_batch(3, &[Local; 2], &mut slots),
            Err(WorkError::AdmissionClosed)
        );
    }
}

#[test]
fn splitting_a_round_retains_planned_caps_after_an_early_refund() {
    let mut work = PopulationWork::new(OWNER, 5);
    let mut slots = [const { WorkSlot::EMPTY }; 3];
    let batch = work.reserve_batch(4, &[Local; 3], &mut slots).unwrap();
    assert_eq!(slots.each_ref().map(WorkSlot::budget), [4, 1, 0]);

    let first_launch = WorkReceipt::Complete(Local, evaluations(1, 0, 0));
    work.settle(slots[0].route(), &mut slots, first_launch)
        .unwrap();
    assert_eq!(work.snapshot().remaining, 3);
    assert_eq!(slots.each_ref().map(WorkSlot::budget), [0, 1, 0]);
    assert_eq!(
        work.reserve_batch(4, &[Local; 3], &mut slots),
        Err(WorkError::BatchInFlight)
    );

    let second_launch = WorkReceipt::Complete(Local, evaluations(1, 0, 0));
    work.settle(slots[1].route(), &mut slots, second_launch)
        .unwrap();
    assert_eq!(
        work.settle(slots[2].route(), &mut slots, second_launch),
        Err(WorkError::SlotNotReserved)
    );
    work.finish_batch(batch).unwrap();
    work.reserve_batch(4, &[Local; 3], &mut slots).unwrap();
    assert_eq!(slots.each_ref().map(WorkSlot::budget), [3, 0, 0]);
}
