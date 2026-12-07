use core::{mem, slice};

use cuda_device::{kernel, thread};

use crate::abi::{
    FD_OPT_BEST_STATE_NOT_CONVERGED, FD_OPT_CONVERGED, FD_OPT_MAX_EVALUATIONS,
    FD_OPT_MAX_ITERATIONS, FdLocalOptSummaryF32, FdVec3F32, FdVec4F32,
};
use crate::population::direct_rmsd_f64;
use crate::population_accepted::CsaAcceptedReceipt;
use crate::population_csa::{CsaRank, bank_offer};

pub const FD_CSA_ROW_SKIP: u32 = 0;
pub const FD_CSA_ROW_FEASIBLE: u32 = 1;
pub const FD_CSA_ROW_INFEASIBLE: u32 = 2;

pub const FD_CSA_BANK_OK: u32 = 0;
pub const FD_CSA_BANK_INVALID_SHAPE: u32 = 1;
pub const FD_CSA_BANK_INVALID_CUTOFF: u32 = 2;
pub const FD_CSA_BANK_INVALID_STATE: u32 = 3;
pub const FD_CSA_BANK_INVALID_ROW: u32 = 4;
pub const FD_CSA_BANK_INVALID_DISTANCE: u32 = 5;
pub const FD_CSA_BANK_UNPREPARED: u32 = 6;

/// Initialize to zero before the first use. The bank occupies a dense prefix
/// of the resident slots and the best pose owns the extra slot at capacity.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsaBankState {
    pub bank_len: u32,
    pub best_valid: u32,
    pub best_feasible: u32,
}

/// Invocation-local counts for the committed prefix. `processed` includes
/// skipped rows. `eligible == infeasible + accepted + rejected`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsaBankUpdateReceipt {
    pub status: u32,
    pub processed: u32,
    pub eligible: u32,
    pub infeasible: u32,
    pub accepted: u32,
    pub rejected: u32,
}

const _: () = {
    assert!(mem::size_of::<CsaBankState>() == 12 && mem::align_of::<CsaBankState>() == 4);
    assert!(
        mem::size_of::<CsaBankUpdateReceipt>() == 24
            && mem::align_of::<CsaBankUpdateReceipt>() == 4
    );
};

/// Apply one ordered set of already classified candidate rows to a resident
/// direct-RMSD bank. All eligible rows participate in best-pose selection.
/// Distances and replacements consider only the feasible rows. The best pose
/// and any accepted bank member own their pose, rank, and report metadata.
///
/// # Safety
/// Launch a 1D grid of one block and one thread for one task. All buffers
/// belong to the same device context and ligand state. Keep the inputs immutable,
/// the writable buffers disjoint from one another and from the inputs, and all
/// pointers aligned and allocated through device completion. Order producers,
/// this launch, and every consumer on the owning stream or with explicit events.
///
/// `round_trans`, `round_quat`, `round_summary`, `round_rank`, `round_violation`
/// and `dispositions` have `round_rows` entries. `round_torsions` has
/// `round_rows * torsions` entries. Readable rows other than `dispositions`
/// need initialization only when eligible. Eligible rows carry the solver's
/// accepted translation, normalized rotation, and wrapped torsions, assigned
/// nonzero candidate ID and rank, and the FP64 maximum search-box violation.
///
/// The corresponding resident arrays have `capacity + 1` rows. `used` has
/// `capacity` binary bytes, initialized for active slots only. `xyz` has
/// `(capacity + round_rows) * heavy_atoms * 3` FP64 scalars. The first capacity
/// rows are bank coordinates; the following rows align with round inputs.
/// Active bank and feasible round rows contain accepted receptor-frame points in
/// one identical heavy-atom order, as interleaved XYZ in angstroms. `distances`
/// has `capacity` FP64 scratch entries. Validate all required buffer spans and
/// byte offsets before launch. Both torsion arrays may be empty for rigid poses.
///
/// `accepted` covers one complete, successful accepted-pose receipt for this
/// round. `state` and `receipt` each cover one record. Initialize state once before
/// a fresh bank. Thereafter keep the state and live resident rows as committed
/// by the kernel; the parent selector may update the bank's binary used flags.
/// The kernel writes a receipt after processing the batch or detecting a fault.
/// On a nonzero status, only rows before `receipt.processed` were committed.
/// Stop that task on error; do not replay the batch or consume it as a success.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_population_csa_bank_update_f64(
    round_trans: *const FdVec3F32,
    round_quat: *const FdVec4F32,
    round_torsions: *const f32,
    round_summary: *const FdLocalOptSummaryF32,
    round_rank: *const CsaRank,
    round_violation: *const f64,
    dispositions: *const u32,
    accepted: *const CsaAcceptedReceipt,
    resident_trans: *mut FdVec3F32,
    resident_quat: *mut FdVec4F32,
    resident_torsions: *mut f32,
    resident_summary: *mut FdLocalOptSummaryF32,
    resident_rank: *mut CsaRank,
    resident_violation: *mut f64,
    xyz: *mut f64,
    used: *mut u8,
    distances: *mut f64,
    state: *mut CsaBankState,
    receipt: *mut CsaBankUpdateReceipt,
    round_rows: u32,
    capacity: u32,
    heavy_atoms: u32,
    torsions: u32,
    cutoff: f64,
) {
    if thread::index_1d().get() != 0 {
        return;
    }

    let mut result = CsaBankUpdateReceipt::default();
    let prepared = unsafe { accepted.read() };
    if prepared.status != 0 || prepared.processed != round_rows {
        result.status = FD_CSA_BANK_UNPREPARED;
        unsafe { receipt.write(result) };
        return;
    }
    let Some(xyz_stride) = heavy_atoms.checked_mul(3) else {
        result.status = FD_CSA_BANK_INVALID_SHAPE;
        unsafe { receipt.write(result) };
        return;
    };
    if capacity == 0
        || xyz_stride == 0
        || capacity
            .checked_add(round_rows)
            .and_then(|rows| rows.checked_mul(xyz_stride))
            .is_none()
        || capacity
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(torsions))
            .is_none()
        || round_rows.checked_mul(torsions).is_none()
    {
        result.status = FD_CSA_BANK_INVALID_SHAPE;
        unsafe { receipt.write(result) };
        return;
    }
    if !cutoff.is_finite() || cutoff <= 0.0 {
        result.status = FD_CSA_BANK_INVALID_CUTOFF;
        unsafe { receipt.write(result) };
        return;
    }

    let mut bank = unsafe { state.read() };
    if bank.bank_len > capacity
        || bank.best_valid > 1
        || bank.best_feasible > bank.best_valid
        || (bank.bank_len != 0 && bank.best_valid == 0)
        || (bank.best_feasible == 1 && bank.bank_len == 0)
    {
        result.status = FD_CSA_BANK_INVALID_STATE;
        unsafe { receipt.write(result) };
        return;
    }

    let capacity = capacity as usize;
    let xyz_stride = xyz_stride as usize;
    let torsions = torsions as usize;
    let mut best = None;
    if bank.best_valid == 1 {
        let rank = unsafe { *resident_rank.add(capacity) };
        if !valid_rank(rank) {
            result.status = FD_CSA_BANK_INVALID_STATE;
            unsafe { receipt.write(result) };
            return;
        }
        best = Some(rank);
    }
    for slot in 0..bank.bank_len as usize {
        if !valid_rank(unsafe { *resident_rank.add(slot) }) || unsafe { *used.add(slot) } > 1 {
            result.status = FD_CSA_BANK_INVALID_STATE;
            unsafe { receipt.write(result) };
            return;
        }
    }

    for row in 0..round_rows as usize {
        let feasible = match unsafe { *dispositions.add(row) } {
            FD_CSA_ROW_SKIP => {
                result.processed += 1;
                continue;
            }
            FD_CSA_ROW_FEASIBLE => true,
            FD_CSA_ROW_INFEASIBLE => false,
            _ => {
                result.status = FD_CSA_BANK_INVALID_ROW;
                break;
            }
        };
        let rank = unsafe { *round_rank.add(row) };
        let trans = unsafe { *round_trans.add(row) };
        let quat = unsafe { *round_quat.add(row) };
        let summary = unsafe { *round_summary.add(row) };
        let violation = unsafe { *round_violation.add(row) };
        let torsion_offset = row * torsions;
        if !valid_rank(rank)
            || !violation.is_finite()
            || violation < 0.0
            || !valid_pose(trans, quat, summary)
            || (0..torsions)
                .any(|i| !unsafe { *round_torsions.add(torsion_offset + i) }.is_finite())
        {
            result.status = FD_CSA_BANK_INVALID_ROW;
            break;
        }

        let mut bank_slot = None;
        let xyz_offset = (capacity + row) * xyz_stride;
        if feasible {
            let child = unsafe { xyz.add(xyz_offset) };
            if (0..xyz_stride).any(|i| !unsafe { *child.add(i) }.is_finite()) {
                result.status = FD_CSA_BANK_INVALID_ROW;
                break;
            }
            let len = bank.bank_len as usize;
            for slot in 0..len {
                unsafe {
                    *distances.add(slot) =
                        direct_rmsd_f64(child, xyz.add(slot * xyz_stride), heavy_atoms);
                }
            }
            let ranks = unsafe { slice::from_raw_parts(resident_rank, len) };
            let distances = unsafe { slice::from_raw_parts(distances, len) };
            let Ok(offer) = bank_offer(ranks, capacity, rank, distances, cutoff) else {
                // Shape, cutoff and ranks were checked before measuring RMSD.
                result.status = FD_CSA_BANK_INVALID_DISTANCE;
                break;
            };
            bank_slot = offer.slot();
        }

        let improves_best = best.is_none_or(|current| rank.compare_finite(current).is_lt());
        let best_slot = improves_best.then_some(capacity);
        for slot in [bank_slot, best_slot].into_iter().flatten() {
            unsafe {
                resident_trans.add(slot).write(trans);
                resident_quat.add(slot).write(quat);
                resident_summary.add(slot).write(summary);
                resident_rank.add(slot).write(rank);
                resident_violation.add(slot).write(violation);
                for i in 0..torsions {
                    *resident_torsions.add(slot * torsions + i) =
                        *round_torsions.add(torsion_offset + i);
                }
            }
        }
        if improves_best {
            best = Some(rank);
            bank.best_valid = 1;
            bank.best_feasible = u32::from(feasible);
        }
        if let Some(slot) = bank_slot {
            unsafe {
                for i in 0..xyz_stride {
                    *xyz.add(slot * xyz_stride + i) = *xyz.add(xyz_offset + i);
                }
                *used.add(slot) = 0;
            }
            bank.bank_len += u32::from(slot == bank.bank_len as usize);
            result.accepted += 1;
        } else if feasible {
            result.rejected += 1;
        } else {
            result.infeasible += 1;
        }
        result.eligible += 1;
        result.processed += 1;
    }

    unsafe {
        state.write(bank);
        receipt.write(result);
    }
}

fn valid_rank(rank: CsaRank) -> bool {
    rank.candidate_id != 0 && rank.search_objective.is_finite()
}

fn valid_pose(trans: FdVec3F32, quat: FdVec4F32, summary: FdLocalOptSummaryF32) -> bool {
    matches!(
        summary.status,
        FD_OPT_CONVERGED
            | FD_OPT_MAX_ITERATIONS
            | FD_OPT_MAX_EVALUATIONS
            | FD_OPT_BEST_STATE_NOT_CONVERGED
    ) && [
        trans.x,
        trans.y,
        trans.z,
        quat.w,
        quat.x,
        quat.y,
        quat.z,
        summary.inter_energy,
        summary.intra_energy,
        summary.box_penalty,
        summary.total_energy,
        summary.gradient_norm,
        summary.max_box_violation,
    ]
    .into_iter()
    .all(f32::is_finite)
}
