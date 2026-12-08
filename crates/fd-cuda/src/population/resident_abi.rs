//! Host records and buffer arguments for the resident CSA kernels.

use crate::{
    CudaBuffer, FdLocalOptAtomF32, FdLocalOptSummaryF32, FdTorsionJointU32, FdVec3F32, FdVec4F32,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CsaRank {
    pub(crate) search_objective: f64,
    pub(crate) chain_id: u64,
    pub(crate) proposal_index: u64,
    pub(crate) candidate_id: u64,
}

/// Initialize once for a fresh bank and retain across launches.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CsaBankState {
    pub(crate) bank_len: u32,
    pub(crate) best_valid: u32,
    pub(crate) best_feasible: u32,
}

/// A nonzero status leaves only the rows before `processed` committed.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CsaBankUpdateReceipt {
    pub(crate) status: u32,
    pub(crate) processed: u32,
    pub(crate) eligible: u32,
    pub(crate) infeasible: u32,
    pub(crate) accepted: u32,
    pub(crate) rejected: u32,
}

pub(crate) struct CsaBankPoseBuffers<'a> {
    pub(crate) trans: &'a CudaBuffer<FdVec3F32>,
    pub(crate) quat: &'a CudaBuffer<FdVec4F32>,
    pub(crate) torsions: &'a CudaBuffer<f32>,
    pub(crate) summary: &'a CudaBuffer<FdLocalOptSummaryF32>,
    pub(crate) rank: &'a CudaBuffer<CsaRank>,
    pub(crate) violation: &'a CudaBuffer<f64>,
}

pub(crate) struct CsaBankUpdateBuffers<'a> {
    pub(crate) round: CsaBankPoseBuffers<'a>,
    pub(crate) dispositions: &'a CudaBuffer<u32>,
    pub(crate) accepted: &'a CudaBuffer<CsaAcceptedReceipt>,
    pub(crate) resident: CsaBankPoseBuffers<'a>,
    pub(crate) xyz: &'a CudaBuffer<f64>,
    pub(crate) used: &'a CudaBuffer<u8>,
    pub(crate) distances: &'a CudaBuffer<f64>,
    pub(crate) state: &'a CudaBuffer<CsaBankState>,
    pub(crate) receipt: &'a CudaBuffer<CsaBankUpdateReceipt>,
}

#[derive(Clone, Copy)]
pub(crate) struct CsaBankUpdatePlan {
    pub(crate) round_rows: u32,
    pub(crate) capacity: u32,
    pub(crate) heavy_atoms: u32,
    pub(crate) torsions: u32,
    pub(crate) cutoff: f64,
}

/// Original receptor-frame search-box bounds and feasibility tolerance in angstroms.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CsaAcceptedBoxF64 {
    pub(crate) min: [f64; 3],
    pub(crate) max: [f64; 3],
    pub(crate) tolerance: f64,
}

/// Preparation counts for the committed prefix, independent of the solver's work ledger.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CsaAcceptedReceipt {
    pub(crate) status: u32,
    pub(crate) processed: u32,
    pub(crate) eligible: u32,
    pub(crate) local_failures: u32,
    pub(crate) truncated: u32,
}

/// Cumulative work receipt and readiness for the current solved batch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CsaSettleReceipt {
    pub(crate) task_id: u64,
    pub(crate) attempt_id: u64,
    pub(crate) batch_id: u64,
    pub(crate) joint_evaluations: u64,
    pub(crate) energy_only_evaluations: u64,
    pub(crate) other_evaluations: u64,
    pub(crate) remaining: u64,
    pub(crate) unresolved: u64,
    pub(crate) status: u32,
    pub(crate) ready: u32,
    pub(crate) admitted: u32,
    pub(crate) verified: u32,
    pub(crate) local_failures: u32,
    pub(crate) indeterminate: u32,
}

pub(crate) struct CsaAcceptedBuffers<'a> {
    pub(crate) atoms: &'a CudaBuffer<FdLocalOptAtomF32>,
    pub(crate) joints: &'a CudaBuffer<FdTorsionJointU32>,
    pub(crate) moving_atoms: &'a CudaBuffer<u32>,
    pub(crate) heavy_indices: &'a CudaBuffer<u32>,
    pub(crate) pivot: &'a CudaBuffer<FdVec3F32>,
    pub(crate) search_box: &'a CudaBuffer<CsaAcceptedBoxF64>,
    pub(crate) evaluation_caps: &'a CudaBuffer<u32>,
    pub(crate) chain_ids: &'a CudaBuffer<u32>,
    pub(crate) settled: &'a CudaBuffer<CsaSettleReceipt>,
    pub(crate) round: CsaBankPoseBuffers<'a>,
    pub(crate) coords: &'a CudaBuffer<FdVec3F32>,
    /// Whole bank-plus-round allocation, with the round coordinates after the bank prefix.
    pub(crate) xyz: &'a CudaBuffer<f64>,
    pub(crate) dispositions: &'a CudaBuffer<u32>,
    pub(crate) next_candidate_id: &'a CudaBuffer<u64>,
    pub(crate) receipt: &'a CudaBuffer<CsaAcceptedReceipt>,
}

#[derive(Clone, Copy)]
pub(crate) struct CsaAcceptedPlan {
    pub(crate) num_atoms: u32,
    pub(crate) num_torsions: u32,
    pub(crate) num_moving_atoms: u32,
    pub(crate) num_heavy_atoms: u32,
    pub(crate) round_rows: u32,
    pub(crate) proposal_index: u64,
    pub(crate) bank_capacity: u32,
}

/// Storage widths for the device-only work record and its reservation slots.
pub(crate) const CSA_WORK_WORDS: u32 = 9;
pub(crate) const CSA_WORK_SLOT_WORDS: u32 = 6;

/// Immutable task identity and FP64 proposal policy.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CsaRoundConfigF64 {
    pub(crate) seed: u64,
    pub(crate) ligand_identity_hash: u64,
    pub(crate) mutation_weight: f64,
    pub(crate) crossover_weight: f64,
    pub(crate) translation_probability: f64,
    pub(crate) rotation_probability: f64,
    pub(crate) torsion_probability: f64,
    pub(crate) translation_step_angstrom: f64,
    pub(crate) rotation_step_rad: f64,
    pub(crate) torsion_step_rad: f64,
    pub(crate) seeds_per_round: u32,
    pub(crate) children_per_seed: u32,
    pub(crate) parent_selection: u32,
    pub(crate) local_cap: u32,
    pub(crate) task_id: u64,
    pub(crate) attempt_id: u64,
    pub(crate) total_cap: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CsaPrepareReceipt {
    pub(crate) status: u32,
    pub(crate) planned: u32,
    pub(crate) admitted: u32,
    pub(crate) failed_row: u32,
    pub(crate) batch_id: u64,
}

pub(crate) struct CsaPrepareBuffers<'a> {
    pub(crate) resident: CsaBankPoseBuffers<'a>,
    pub(crate) used: &'a CudaBuffer<u8>,
    pub(crate) state: &'a CudaBuffer<CsaBankState>,
    pub(crate) config: &'a CudaBuffer<CsaRoundConfigF64>,
    pub(crate) work_storage: &'a CudaBuffer<u64>,
    pub(crate) slots_storage: &'a CudaBuffer<u64>,
    pub(crate) kinds_storage: &'a CudaBuffer<u8>,
    pub(crate) parents: &'a CudaBuffer<u64>,
    pub(crate) settled: &'a CudaBuffer<CsaSettleReceipt>,
    pub(crate) accepted: &'a CudaBuffer<CsaAcceptedReceipt>,
    pub(crate) bank_update: &'a CudaBuffer<CsaBankUpdateReceipt>,
    pub(crate) in_trans: &'a CudaBuffer<FdVec3F32>,
    pub(crate) in_quat: &'a CudaBuffer<FdVec4F32>,
    pub(crate) in_torsions: &'a CudaBuffer<f32>,
    pub(crate) evaluation_caps: &'a CudaBuffer<u32>,
    pub(crate) chain_ids: &'a CudaBuffer<u32>,
    pub(crate) solver_summary: &'a CudaBuffer<FdLocalOptSummaryF32>,
    pub(crate) receipt: &'a CudaBuffer<CsaPrepareReceipt>,
}

#[derive(Clone, Copy)]
pub(crate) struct CsaPreparePlan {
    pub(crate) round_rows: u32,
    pub(crate) capacity: u32,
    pub(crate) torsions: u32,
    pub(crate) round: u64,
}

pub(crate) struct CsaSettleBuffers<'a> {
    pub(crate) work_storage: &'a CudaBuffer<u64>,
    pub(crate) slots_storage: &'a CudaBuffer<u64>,
    pub(crate) prepared: &'a CudaBuffer<CsaPrepareReceipt>,
    pub(crate) evaluation_caps: &'a CudaBuffer<u32>,
    pub(crate) summaries: &'a CudaBuffer<FdLocalOptSummaryF32>,
    pub(crate) receipt: &'a CudaBuffer<CsaSettleReceipt>,
}

#[derive(Clone, Copy)]
pub(crate) struct CsaSettlePlan {
    pub(crate) round_rows: u32,
    pub(crate) task_id: u64,
    pub(crate) attempt_id: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct ProtocolBuffers<'a> {
    pub(crate) stream: &'a crate::CudaStream,
    pub(crate) atoms: &'a CudaBuffer<crate::FdLocalOptAtomF32>,
    pub(crate) joints: &'a CudaBuffer<crate::FdTorsionJointU32>,
    pub(crate) moving_atoms: &'a CudaBuffer<u32>,
    pub(crate) in_trans: &'a CudaBuffer<FdVec3F32>,
    pub(crate) in_quat: &'a CudaBuffer<FdVec4F32>,
    pub(crate) in_torsions: &'a CudaBuffer<f32>,
    pub(crate) out_trans: &'a CudaBuffer<FdVec3F32>,
    pub(crate) out_quat: &'a CudaBuffer<FdVec4F32>,
    pub(crate) out_torsions: &'a CudaBuffer<f32>,
    pub(crate) out_summary: &'a CudaBuffer<FdLocalOptSummaryF32>,
    pub(crate) work_coords: &'a CudaBuffer<FdVec3F32>,
}
macro_rules! protocol_buffers {
    ($resources:ty) => {
        impl<'a> From<&'a $resources> for ProtocolBuffers<'a> {
            fn from(cuda: &'a $resources) -> Self {
                Self {
                    stream: &cuda.stream,
                    atoms: &cuda.atoms,
                    joints: &cuda.joints,
                    moving_atoms: &cuda.moving_atoms,
                    in_trans: &cuda.in_trans,
                    in_quat: &cuda.in_quat,
                    in_torsions: &cuda.in_torsions,
                    out_trans: &cuda.out_trans,
                    out_quat: &cuda.out_quat,
                    out_torsions: &cuda.out_torsions,
                    out_summary: &cuda.out_summary,
                    work_coords: &cuda.work_coords,
                }
            }
        }
    };
}
protocol_buffers!(crate::local_opt::LocalOptCudaResources);
protocol_buffers!(crate::driver::S0PopulationWorkspace);

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn resident_bank_records_match_device_layout() {
        assert_eq!((size_of::<CsaRank>(), align_of::<CsaRank>()), (32, 8));
        assert_eq!(
            [
                offset_of!(CsaRank, search_objective),
                offset_of!(CsaRank, chain_id),
                offset_of!(CsaRank, proposal_index),
                offset_of!(CsaRank, candidate_id),
            ],
            [0, 8, 16, 24]
        );
        assert_eq!(
            (size_of::<CsaBankState>(), align_of::<CsaBankState>()),
            (12, 4)
        );
        assert_eq!(
            [
                offset_of!(CsaBankState, bank_len),
                offset_of!(CsaBankState, best_valid),
                offset_of!(CsaBankState, best_feasible),
            ],
            [0, 4, 8]
        );
        assert_eq!(
            (
                size_of::<CsaBankUpdateReceipt>(),
                align_of::<CsaBankUpdateReceipt>()
            ),
            (24, 4)
        );
        assert_eq!(
            [
                offset_of!(CsaBankUpdateReceipt, status),
                offset_of!(CsaBankUpdateReceipt, processed),
                offset_of!(CsaBankUpdateReceipt, eligible),
                offset_of!(CsaBankUpdateReceipt, infeasible),
                offset_of!(CsaBankUpdateReceipt, accepted),
                offset_of!(CsaBankUpdateReceipt, rejected),
            ],
            [0, 4, 8, 12, 16, 20]
        );
    }

    #[test]
    fn accepted_pose_records_match_device_layout() {
        assert_eq!(
            (
                size_of::<CsaAcceptedBoxF64>(),
                align_of::<CsaAcceptedBoxF64>()
            ),
            (56, 8)
        );
        assert_eq!(
            [
                offset_of!(CsaAcceptedBoxF64, min),
                offset_of!(CsaAcceptedBoxF64, max),
                offset_of!(CsaAcceptedBoxF64, tolerance),
            ],
            [0, 24, 48]
        );
        assert_eq!(
            (
                size_of::<CsaAcceptedReceipt>(),
                align_of::<CsaAcceptedReceipt>()
            ),
            (20, 4)
        );
        assert_eq!(
            [
                offset_of!(CsaAcceptedReceipt, status),
                offset_of!(CsaAcceptedReceipt, processed),
                offset_of!(CsaAcceptedReceipt, eligible),
                offset_of!(CsaAcceptedReceipt, local_failures),
                offset_of!(CsaAcceptedReceipt, truncated),
            ],
            [0, 4, 8, 12, 16]
        );
    }

    #[test]
    fn settle_receipt_matches_device_layout() {
        assert_eq!(
            (
                size_of::<CsaSettleReceipt>(),
                align_of::<CsaSettleReceipt>()
            ),
            (88, 8)
        );
        assert_eq!(
            [
                offset_of!(CsaSettleReceipt, task_id),
                offset_of!(CsaSettleReceipt, attempt_id),
                offset_of!(CsaSettleReceipt, batch_id),
                offset_of!(CsaSettleReceipt, joint_evaluations),
                offset_of!(CsaSettleReceipt, energy_only_evaluations),
                offset_of!(CsaSettleReceipt, other_evaluations),
                offset_of!(CsaSettleReceipt, remaining),
                offset_of!(CsaSettleReceipt, unresolved),
                offset_of!(CsaSettleReceipt, status),
                offset_of!(CsaSettleReceipt, ready),
                offset_of!(CsaSettleReceipt, admitted),
                offset_of!(CsaSettleReceipt, verified),
                offset_of!(CsaSettleReceipt, local_failures),
                offset_of!(CsaSettleReceipt, indeterminate),
            ],
            [0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76, 80, 84]
        );
    }

    #[test]
    fn prepare_round_records_match_device_layout() {
        assert_eq!(
            (
                size_of::<CsaRoundConfigF64>(),
                align_of::<CsaRoundConfigF64>()
            ),
            (120, 8)
        );
        assert_eq!(
            [
                offset_of!(CsaRoundConfigF64, seed),
                offset_of!(CsaRoundConfigF64, ligand_identity_hash),
                offset_of!(CsaRoundConfigF64, mutation_weight),
                offset_of!(CsaRoundConfigF64, crossover_weight),
                offset_of!(CsaRoundConfigF64, translation_probability),
                offset_of!(CsaRoundConfigF64, rotation_probability),
                offset_of!(CsaRoundConfigF64, torsion_probability),
                offset_of!(CsaRoundConfigF64, translation_step_angstrom),
                offset_of!(CsaRoundConfigF64, rotation_step_rad),
                offset_of!(CsaRoundConfigF64, torsion_step_rad),
                offset_of!(CsaRoundConfigF64, seeds_per_round),
                offset_of!(CsaRoundConfigF64, children_per_seed),
                offset_of!(CsaRoundConfigF64, parent_selection),
                offset_of!(CsaRoundConfigF64, local_cap),
                offset_of!(CsaRoundConfigF64, task_id),
                offset_of!(CsaRoundConfigF64, attempt_id),
                offset_of!(CsaRoundConfigF64, total_cap),
            ],
            [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 84, 88, 92, 96, 104, 112]
        );
        assert_eq!(
            (
                size_of::<CsaPrepareReceipt>(),
                align_of::<CsaPrepareReceipt>()
            ),
            (24, 8)
        );
        assert_eq!(
            [
                offset_of!(CsaPrepareReceipt, status),
                offset_of!(CsaPrepareReceipt, planned),
                offset_of!(CsaPrepareReceipt, admitted),
                offset_of!(CsaPrepareReceipt, failed_row),
                offset_of!(CsaPrepareReceipt, batch_id),
            ],
            [0, 4, 8, 12, 16]
        );
    }
}
