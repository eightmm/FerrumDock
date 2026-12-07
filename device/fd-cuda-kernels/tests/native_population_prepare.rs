#![cfg(target_pointer_width = "64")]
#![deny(unsafe_code)]

extern crate self as cuda_device;

#[allow(dead_code)]
#[path = "../src/abi.rs"]
mod abi;
#[allow(dead_code)]
#[path = "../src/population_csa.rs"]
mod population_csa;
#[path = "../src/population_csa_moves.rs"]
mod population_csa_moves;
#[allow(unsafe_code, reason = "Compile the raw device ABI in the host harness")]
#[path = "../src/population_prepare.rs"]
mod population_prepare;
#[allow(dead_code)]
#[path = "../src/population_rng.rs"]
mod population_rng;
#[allow(unsafe_code, reason = "Compile the raw device ABI in the host harness")]
#[path = "../src/population_settle.rs"]
mod population_settle;
#[allow(dead_code)]
#[path = "../src/population_work.rs"]
mod population_work;

use abi::{FD_OPT_CONVERGED, FdLocalOptSummaryF32, FdVec3F32, FdVec4F32};
use population_accepted::CsaAcceptedReceipt;
use population_bank_device::{CsaBankState, CsaBankUpdateReceipt};
use population_csa::CsaRank;
use population_prepare::{
    CsaPrepareReceipt, CsaRoundConfigF64, FD_CSA_PREPARE_ADMISSION_FAILED,
    FD_CSA_PREPARE_INVALID_PROPOSAL, FD_CSA_PREPARE_LOWEST_ENERGY_UNUSED,
    FD_CSA_UNWRITTEN_SOLVER_SUMMARY, fd_population_csa_prepare_round_f32,
};
use population_settle::{CsaSettleReceipt, SettleRound, settle_round};
use population_work::{PopulationWork, WorkOwner, WorkSlot};

// Execute the single owner lane of prepare without a CUDA runtime. Only
// status fields of the two later-stage receipts participate in these tests.
mod thread {
    pub(crate) struct Lane;
    impl Lane {
        pub(crate) fn get(self) -> usize {
            0
        }
    }
    pub(crate) fn index_1d() -> Lane {
        Lane
    }
}

mod float {
    pub(crate) fn sqrt_rn_f64(x: f64) -> f64 {
        x.sqrt()
    }
    pub(crate) fn div_rn_f64(a: f64, b: f64) -> f64 {
        a / b
    }
}

mod local_opt {
    use super::FdVec4F32;

    pub(crate) fn quat_exp(_: f32, _: f32, _: f32) -> Option<FdVec4F32> {
        unreachable!("the fixture forces crossover")
    }
    pub(crate) fn quat_mul(_: FdVec4F32, _: FdVec4F32) -> FdVec4F32 {
        unreachable!("the fixture forces crossover")
    }
    pub(crate) fn quat_normalize(_: &mut FdVec4F32) -> bool {
        unreachable!("the fixture forces crossover")
    }
    pub(crate) fn wrap_angle_pi_f32(_: f32) -> f32 {
        unreachable!("the fixture forces crossover")
    }
}

mod population_accepted {
    #[derive(Default)]
    pub(crate) struct CsaAcceptedReceipt {
        pub(crate) status: u32,
    }
}

mod population_bank_device {
    #[derive(Clone, Copy, Default)]
    pub(crate) struct CsaBankState {
        pub(crate) bank_len: u32,
        pub(crate) best_valid: u32,
        pub(crate) best_feasible: u32,
    }
    #[derive(Default)]
    pub(crate) struct CsaBankUpdateReceipt {
        pub(crate) status: u32,
    }
}

const OWNER: WorkOwner = WorkOwner {
    task_id: 11,
    attempt_id: 17,
};
const ROWS: usize = 4;
const BANK: usize = 2;

struct Fixture {
    config: CsaRoundConfigF64,
    bank: CsaBankState,
    used: [u8; BANK],
    ledger: [u64; 9],
    slots: [u64; 6 * ROWS],
    kinds: [u8; ROWS],
    parents: [u64; BANK],
    settled: CsaSettleReceipt,
    accepted: CsaAcceptedReceipt,
    bank_update: CsaBankUpdateReceipt,
    input_trans: [FdVec3F32; ROWS],
    input_quat: [FdVec4F32; ROWS],
    input_torsions: [f32; ROWS],
    caps: [u32; ROWS],
    chain_ids: [u32; ROWS],
    summaries: [FdLocalOptSummaryF32; ROWS],
    receipt: CsaPrepareReceipt,
}

impl Fixture {
    fn new() -> Self {
        let input_trans = [3.0, 5.0, 0.0, 0.0].map(|x| FdVec3F32 {
            x,
            ..FdVec3F32::default()
        });
        Self {
            config: CsaRoundConfigF64 {
                seed: 13,
                ligand_identity_hash: 21,
                mutation_weight: 0.0,
                crossover_weight: 1.0,
                translation_probability: 1.0,
                rotation_probability: 0.0,
                torsion_probability: 0.0,
                translation_step_angstrom: 1.0,
                rotation_step_rad: 1.0,
                torsion_step_rad: 1.0,
                seeds_per_round: BANK as u32,
                children_per_seed: 2,
                parent_selection: FD_CSA_PREPARE_LOWEST_ENERGY_UNUSED,
                local_cap: 3,
                task_id: OWNER.task_id,
                attempt_id: OWNER.attempt_id,
                total_cap: 9,
            },
            bank: CsaBankState::default(),
            used: [0; BANK],
            ledger: [0; 9],
            slots: [0; 6 * ROWS],
            kinds: [0; ROWS],
            parents: [0; BANK],
            settled: CsaSettleReceipt::default(),
            accepted: CsaAcceptedReceipt::default(),
            bank_update: CsaBankUpdateReceipt::default(),
            input_trans,
            input_quat: [FdVec4F32 {
                w: 1.0,
                ..FdVec4F32::default()
            }; ROWS],
            input_torsions: [0.25, 1.25, 0.0, 0.0],
            caps: [u32::MAX; ROWS],
            chain_ids: [u32::MAX; ROWS],
            summaries: [FdLocalOptSummaryF32::default(); ROWS],
            receipt: CsaPrepareReceipt::default(),
        }
    }

    #[allow(
        unsafe_code,
        reason = "Exercise the prepare ABI with fixture-owned buffers"
    )]
    fn prepare(&mut self, round: u64) {
        let bank_trans = [3.0, 5.0, 0.0].map(|x| FdVec3F32 {
            x,
            ..FdVec3F32::default()
        });
        let bank_quat = [FdVec4F32 {
            w: 1.0,
            ..FdVec4F32::default()
        }; BANK + 1];
        let bank_torsions = [0.25, 1.25, 0.0];
        let bank_ranks = [0, 1, 2].map(|chain_id| CsaRank {
            search_objective: 0.0,
            chain_id,
            proposal_index: 0,
            candidate_id: chain_id + 1,
        });
        // Each pointer covers its full fixture-owned span for one torsion.
        // Round zero initializes the opaque ledger before settlement.
        unsafe {
            fd_population_csa_prepare_round_f32(
                bank_trans.as_ptr(),
                bank_quat.as_ptr(),
                bank_torsions.as_ptr(),
                bank_ranks.as_ptr(),
                self.used.as_mut_ptr(),
                &self.bank,
                &self.config,
                self.ledger.as_mut_ptr(),
                self.slots.as_mut_ptr(),
                self.kinds.as_mut_ptr(),
                self.parents.as_mut_ptr(),
                &self.settled,
                &self.accepted,
                &self.bank_update,
                self.input_trans.as_mut_ptr(),
                self.input_quat.as_mut_ptr(),
                self.input_torsions.as_mut_ptr(),
                self.caps.as_mut_ptr(),
                self.chain_ids.as_mut_ptr(),
                self.summaries.as_mut_ptr(),
                &mut self.receipt,
                ROWS as u32,
                BANK as u32,
                1,
                round,
            )
        };
        assert!(self.summaries.iter().all(|summary| {
            summary.status == FD_CSA_UNWRITTEN_SOLVER_SUMMARY && summary.evaluations == 0
        }));
    }

    #[allow(
        unsafe_code,
        reason = "Read the initialized ledger and slot prefix through their device ABI types"
    )]
    fn settle(&mut self, evaluations: [u32; ROWS]) {
        for (summary, count) in self.summaries.iter_mut().zip(evaluations) {
            if count != 0 {
                summary.status = FD_OPT_CONVERGED;
                summary.evaluations = count;
            }
        }
        // Prepare created work state once and initialized the reserved slot prefix.
        let work = unsafe { &mut *self.ledger.as_mut_ptr().cast::<PopulationWork>() };
        let prepared = self.receipt;
        let planned = if prepared.batch_id == 0 {
            0
        } else {
            prepared.planned
        };
        let slots = unsafe {
            std::slice::from_raw_parts_mut(
                self.slots.as_mut_ptr().cast::<WorkSlot>(),
                planned as usize,
            )
        };
        self.settled = settle_round(
            work,
            slots,
            self.settled,
            SettleRound {
                owner: OWNER,
                batch_id: prepared.batch_id,
                planned,
                admitted: prepared.admitted,
                prepare_status: prepared.status,
                rows: ROWS as u32,
            },
            |row| (self.caps[row as usize], self.summaries[row as usize]),
        );
    }
}

#[test]
fn explicit_seeds_and_crossover_keep_order_and_one_round_reservation() {
    let mut task = Fixture::new();
    let uploaded = (task.input_trans, task.input_quat, task.input_torsions);
    task.prepare(0);
    assert_eq!((task.receipt.status, task.receipt.batch_id), (0, 1));
    assert_eq!((task.receipt.planned, task.receipt.admitted), (2, 2));
    assert_eq!(task.chain_ids[..2], [0, 1]);
    assert_eq!(task.caps, [3, 3, 0, 0]);
    assert_eq!(
        (task.input_trans, task.input_quat, task.input_torsions),
        uploaded
    );
    task.settle([1, 1, 0, 0]);
    assert_eq!((task.settled.remaining, task.settled.unresolved), (7, 0));

    task.bank = CsaBankState {
        bank_len: 2,
        best_valid: 1,
        best_feasible: 1,
    };
    task.prepare(1);
    assert_eq!((task.receipt.status, task.receipt.batch_id), (0, 2));
    assert_eq!((task.receipt.planned, task.receipt.admitted), (4, 3));
    assert_eq!(task.chain_ids, [0, 0, 1, 1]);
    assert_eq!(task.caps, [3, 3, 1, 0]);
    assert_eq!(task.input_trans.map(|trans| trans.x), [3.0, 3.0, 5.0, 5.0]);
    assert_eq!(task.input_torsions, [1.25, 1.25, 0.25, 0.25]);
    task.settle([3, 3, 1, 0]);
    assert_eq!((task.settled.status, task.settled.ready), (0, 1));
    assert_eq!(
        (task.settled.joint_evaluations, task.settled.remaining),
        (9, 0)
    );

    task.prepare(2);
    assert_eq!((task.receipt.status, task.receipt.batch_id), (0, 0));
    assert_eq!((task.receipt.planned, task.receipt.admitted), (0, 0));
    assert_eq!(task.caps, [0; ROWS]);
    task.settle([0; ROWS]);
    assert_eq!((task.settled.status, task.settled.ready), (0, 1));
    assert_eq!(
        (task.settled.batch_id, task.settled.joint_evaluations),
        (2, 9)
    );
}

#[test]
fn malformed_seed_fails_the_whole_cohort_before_reservation() {
    let mut task = Fixture::new();
    task.config.total_cap = 1;
    task.input_torsions[1] = f32::NAN;
    task.prepare(0);
    assert_eq!(task.receipt.status, FD_CSA_PREPARE_INVALID_PROPOSAL);
    assert_eq!((task.receipt.failed_row, task.receipt.batch_id), (1, 0));
    assert_eq!(task.caps, [0; ROWS]);
    task.settle([0; ROWS]);
    assert_eq!(task.settled.ready, 0);
    assert_eq!(
        (task.settled.joint_evaluations, task.settled.remaining),
        (0, 1)
    );
}

#[test]
fn previous_bank_failure_closes_next_round() {
    let mut task = Fixture::new();
    task.prepare(0);
    task.settle([1, 1, 0, 0]);
    task.bank_update.status = 1;
    task.prepare(1);
    assert_eq!(task.receipt.status, FD_CSA_PREPARE_ADMISSION_FAILED);
    assert_eq!(task.receipt.batch_id, 0);
    assert_eq!(task.caps, [0; ROWS]);
    assert_eq!(task.input_torsions, [0.25, 1.25, 0.0, 0.0]);
}

#[test]
fn previous_acceptance_failure_closes_next_round() {
    let mut task = Fixture::new();
    task.prepare(0);
    task.settle([1, 1, 0, 0]);
    task.accepted.status = 1;
    task.prepare(1);
    assert_eq!(task.receipt.status, FD_CSA_PREPARE_ADMISSION_FAILED);
    assert_eq!(task.receipt.batch_id, 0);
    assert_eq!(task.caps, [0; ROWS]);
    assert_eq!(task.input_torsions, [0.25, 1.25, 0.0, 0.0]);
}
