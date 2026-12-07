#![deny(unsafe_code)]

#[allow(dead_code)]
#[path = "../../../device/fd-cuda-kernels/src/abi.rs"]
mod abi;
#[path = "../../../device/fd-cuda-kernels/src/population_settle.rs"]
mod population_settle;
#[allow(dead_code)]
#[path = "../../../device/fd-cuda-kernels/src/population_work.rs"]
mod population_work;

use abi::{
    FdLocalOptSummaryF32, FD_OPT_CONVERGED, FD_OPT_LINE_SEARCH_FAILED, FD_OPT_MAX_EVALUATIONS,
    FD_OPT_MAX_ITERATIONS, FD_OPT_NUMERICAL_FAILURE,
};
use fd_optim::mc_search::{CountedLocalOptResult, LocalOptWork, SearchError};
use population_settle::{
    settle_round, CsaSettleReceipt, SettleRound, FD_CSA_SETTLE_INVALID_ROUTE,
    FD_CSA_SETTLE_INVALID_SUMMARY, FD_CSA_SETTLE_OVER_BUDGET, FD_CSA_SETTLE_PREPARE_FAULT,
};
use population_work::{EvaluationKind::Local, PopulationWork, WorkOwner, WorkSlot};

const OWNER: WorkOwner = WorkOwner {
    task_id: 9,
    attempt_id: 2,
};

fn summary(status: u32, evaluations: u32) -> FdLocalOptSummaryF32 {
    FdLocalOptSummaryF32 {
        status,
        evaluations,
        ..FdLocalOptSummaryF32::default()
    }
}

fn reserve(work: &mut PopulationWork, slots: &mut [WorkSlot], cap: u64, rows: u32) -> SettleRound {
    let batch_id = work
        .reserve_batch(cap, &vec![Local; slots.len()], slots)
        .unwrap();
    SettleRound {
        owner: OWNER,
        batch_id,
        planned: slots.len() as u32,
        admitted: slots.iter().filter(|slot| slot.budget() > 0).count() as u32,
        prepare_status: 0,
        rows,
    }
}

#[test]
fn counts_failed_calls_and_refunds_unused_cap_after_all_rows_settle() {
    let mut work = PopulationWork::new(OWNER, 14);
    let mut slots = [const { WorkSlot::EMPTY }; 6];
    let round = reserve(&mut work, &mut slots, 3, 6);
    let rows = [
        (3, summary(FD_OPT_CONVERGED, 2)),
        (3, summary(FD_OPT_LINE_SEARCH_FAILED, 2)),
        (3, summary(FD_OPT_NUMERICAL_FAILURE, 0)),
        (3, summary(FD_OPT_NUMERICAL_FAILURE, 1)),
        (2, summary(FD_OPT_MAX_EVALUATIONS, 2)),
        (0, summary(u32::MAX, 0)),
    ];
    let accounted_failures = [2, 0, 1].map(|n| {
        CountedLocalOptResult::complete(
            Err(SearchError::EvaluatorMismatch("test solver terminated")),
            LocalOptWork::joint(n),
        )
    });
    let joint = 2
        + 2
        + accounted_failures
            .iter()
            .map(|failure| failure.work.joint_evaluations as u64)
            .sum::<u64>();
    let receipt = settle_round(
        &mut work,
        &mut slots,
        CsaSettleReceipt::default(),
        round,
        |row| rows[row as usize],
    );
    assert_eq!(
        (receipt.status, receipt.ready, receipt.indeterminate),
        (0, 1, 0)
    );
    assert_eq!(
        (receipt.admitted, receipt.verified, receipt.local_failures),
        (5, 5, 3)
    );
    assert_eq!(
        (
            receipt.joint_evaluations,
            receipt.energy_only_evaluations,
            receipt.other_evaluations
        ),
        (joint, 0, 0)
    );
    assert_eq!((receipt.remaining, receipt.unresolved), (14 - joint, 0));

    let next = reserve(&mut work, &mut slots, 3, 6);
    assert_eq!(slots.each_ref().map(WorkSlot::budget), [3, 3, 1, 0, 0, 0]);
    assert_eq!(next.batch_id, receipt.batch_id + 1);
}

#[test]
fn malformed_receipts_withhold_only_unverified_reservations() {
    for (cap, bad, fault) in [
        (3, summary(u32::MAX, 0), FD_CSA_SETTLE_INVALID_SUMMARY),
        (
            3,
            summary(FD_OPT_MAX_EVALUATIONS, 2),
            FD_CSA_SETTLE_INVALID_SUMMARY,
        ),
        (
            3,
            summary(FD_OPT_LINE_SEARCH_FAILED, 3),
            FD_CSA_SETTLE_INVALID_SUMMARY,
        ),
        (
            3,
            summary(FD_OPT_MAX_ITERATIONS, 0),
            FD_CSA_SETTLE_INVALID_SUMMARY,
        ),
        (2, summary(FD_OPT_CONVERGED, 2), FD_CSA_SETTLE_INVALID_ROUTE),
    ] {
        let mut work = PopulationWork::new(OWNER, 6);
        let mut slots = [const { WorkSlot::EMPTY }; 2];
        let round = reserve(&mut work, &mut slots, 3, 2);
        let rows = [(cap, bad), (3, summary(FD_OPT_NUMERICAL_FAILURE, 1))];
        let receipt = settle_round(
            &mut work,
            &mut slots,
            CsaSettleReceipt::default(),
            round,
            |row| rows[row as usize],
        );
        assert_eq!(
            (receipt.status, receipt.ready, receipt.indeterminate),
            (fault, 0, 1)
        );
        assert_eq!(
            (
                receipt.joint_evaluations,
                receipt.unresolved,
                receipt.remaining
            ),
            (1, 3, 2)
        );
        assert_eq!((receipt.verified, receipt.local_failures), (1, 1));
        let repeated = settle_round(&mut work, &mut slots, receipt, round, |_| {
            panic!("sticky fault must not inspect solver rows again")
        });
        assert_eq!(repeated, receipt);
    }
}

#[test]
fn definite_overspend_keeps_actual_work_and_other_receipts() {
    let mut work = PopulationWork::new(OWNER, 8);
    let mut slots = [const { WorkSlot::EMPTY }; 2];
    let round = reserve(&mut work, &mut slots, 3, 2);
    let rows = [
        (3, summary(FD_OPT_NUMERICAL_FAILURE, 4)),
        (3, summary(FD_OPT_MAX_EVALUATIONS, 3)),
    ];
    let receipt = settle_round(
        &mut work,
        &mut slots,
        CsaSettleReceipt::default(),
        round,
        |row| rows[row as usize],
    );
    assert_eq!(
        (receipt.status, receipt.ready, receipt.indeterminate),
        (FD_CSA_SETTLE_OVER_BUDGET, 0, 0)
    );
    assert_eq!(
        (
            receipt.joint_evaluations,
            receipt.unresolved,
            receipt.remaining
        ),
        (7, 0, 1)
    );
}

#[test]
fn denies_replay_foreign_attempt_and_work_on_a_skipped_row() {
    let mut work = PopulationWork::new(OWNER, 3);
    let mut slots = [const { WorkSlot::EMPTY }; 2];
    let round = reserve(&mut work, &mut slots, 3, 2);
    let rows = [
        (3, summary(FD_OPT_MAX_EVALUATIONS, 3)),
        (0, summary(u32::MAX, 0)),
    ];
    let receipt = settle_round(
        &mut work,
        &mut slots,
        CsaSettleReceipt::default(),
        round,
        |row| rows[row as usize],
    );
    let replay = settle_round(&mut work, &mut slots, receipt, round, |_| {
        panic!("replayed reservation must not inspect summaries")
    });
    assert_eq!(
        (replay.status, replay.ready, replay.joint_evaluations),
        (FD_CSA_SETTLE_INVALID_ROUTE, 0, 3)
    );

    let mut work = PopulationWork::new(OWNER, 3);
    let mut slots = [const { WorkSlot::EMPTY }; 2];
    let mut round = reserve(&mut work, &mut slots, 3, 2);
    round.owner.attempt_id += 1;
    let foreign = settle_round(
        &mut work,
        &mut slots,
        CsaSettleReceipt::default(),
        round,
        |row| rows[row as usize],
    );
    assert_eq!(
        (
            foreign.status,
            foreign.joint_evaluations,
            foreign.unresolved
        ),
        (FD_CSA_SETTLE_INVALID_ROUTE, 0, 3)
    );

    let mut work = PopulationWork::new(OWNER, 3);
    let mut slots = [const { WorkSlot::EMPTY }; 2];
    let round = reserve(&mut work, &mut slots, 3, 2);
    let extra = settle_round(
        &mut work,
        &mut slots,
        CsaSettleReceipt::default(),
        round,
        |row| {
            if row == 0 {
                rows[0]
            } else {
                (0, summary(FD_OPT_CONVERGED, 1))
            }
        },
    );
    assert_eq!(
        (extra.status, extra.joint_evaluations, extra.indeterminate),
        (FD_CSA_SETTLE_INVALID_SUMMARY, 3, 1)
    );
}

#[test]
fn no_op_preserves_exact_cumulative_work_and_prelaunch_failure_spends_zero() {
    let mut work = PopulationWork::new(OWNER, 3);
    let mut slots = [const { WorkSlot::EMPTY }; 1];
    let round = reserve(&mut work, &mut slots, 3, 1);
    let previous = settle_round(
        &mut work,
        &mut slots,
        CsaSettleReceipt::default(),
        round,
        |_| (3, summary(FD_OPT_MAX_EVALUATIONS, 3)),
    );
    let mut empty = SettleRound {
        batch_id: 0,
        planned: 0,
        admitted: 0,
        ..round
    };
    let no_op = settle_round(&mut work, &mut [], previous, empty, |_| {
        (0, summary(u32::MAX, 0))
    });
    assert_eq!(
        (no_op.ready, no_op.batch_id, no_op.joint_evaluations),
        (1, round.batch_id, 3)
    );
    empty.prepare_status = 1;
    let failure = settle_round(&mut work, &mut [], no_op, empty, |_| {
        (0, summary(u32::MAX, 0))
    });
    assert_eq!(
        (
            failure.status,
            failure.ready,
            failure.joint_evaluations,
            failure.indeterminate
        ),
        (FD_CSA_SETTLE_PREPARE_FAULT, 0, 3, 0)
    );
}
