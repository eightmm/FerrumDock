use core::mem;

use cuda_device::{float, kernel, thread};

use crate::abi::{
    FD_OPT_BEST_STATE_NOT_CONVERGED, FD_OPT_CONVERGED, FD_OPT_LINE_SEARCH_FAILED,
    FD_OPT_MAX_EVALUATIONS, FD_OPT_MAX_ITERATIONS, FD_OPT_NUMERICAL_FAILURE, FdLocalOptAtomF32,
    FdLocalOptSummaryF32, FdTorsionJointU32, FdVec3F32, FdVec4F32,
};
use crate::local_opt::accepted_pose_coords;
use crate::population_bank_device::{FD_CSA_ROW_FEASIBLE, FD_CSA_ROW_INFEASIBLE, FD_CSA_ROW_SKIP};
use crate::population_csa::CsaRank;
use crate::population_settle::CsaSettleReceipt;

pub const FD_CSA_ACCEPTED_OK: u32 = 0;
pub const FD_CSA_ACCEPTED_INVALID_SHAPE: u32 = 1;
pub const FD_CSA_ACCEPTED_INVALID_BOX: u32 = 2;
pub const FD_CSA_ACCEPTED_INVALID_GEOMETRY: u32 = 3;
pub const FD_CSA_ACCEPTED_INVALID_SUMMARY: u32 = 4;
pub const FD_CSA_ACCEPTED_INVALID_ID: u32 = 5;
pub const FD_CSA_ACCEPTED_INVALID_VIOLATION: u32 = 6;
pub const FD_CSA_ACCEPTED_UNSETTLED: u32 = 7;

/// Original search-box bounds in the receptor frame, in angstroms.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CsaAcceptedBoxF64 {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub tolerance: f64,
}

/// The accepted-result preparation status and counts in the committed row
/// prefix. Admitted rows are `eligible + local_failures`. The other processed
/// rows had zero caps. `truncated` counts only eligible truncated results.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsaAcceptedReceipt {
    pub status: u32,
    pub processed: u32,
    pub eligible: u32,
    pub local_failures: u32,
    pub truncated: u32,
}

const _: () = {
    assert!(mem::size_of::<CsaAcceptedBoxF64>() == 56 && mem::align_of::<CsaAcceptedBoxF64>() == 8);
    assert!(mem::offset_of!(CsaAcceptedBoxF64, tolerance) == 48);
    assert!(
        mem::size_of::<CsaAcceptedReceipt>() == 20 && mem::align_of::<CsaAcceptedReceipt>() == 4
    );
};

/// Materialize accepted heavy coordinates, assign eligible candidate IDs in
/// solver-input order, and classify feasibility for the resident CSA bank.
/// Geometry uses the accepted pose and performs no scoring evaluations.
///
/// # Safety
/// Launch one 1D block with one thread for one task. Keep every buffer in the
/// same device context and ligand state. Validate all buffer spans, alignment
/// and byte offsets before launch. Writable spans must be disjoint from each
/// other and from readable spans. Keep all allocations live through device
/// completion. Order the solver, this stage and its consumers on the same
/// stream or with explicit events.
///
/// `atoms[num_atoms]`, `joints[num_torsions]` and
/// `moving_atoms[num_moving_atoms]` share the solver's validated topology and
/// atom order. Joints are packed in parent-before-child order.
/// `heavy_indices[num_heavy_atoms]` identifies the distinct heavy atoms in
/// the bank's canonical order. The pivot and original search box are one
/// initialized record each. The pivot is the same as in the solver config.
///
/// `evaluation_caps`, `chain_ids`, `out_trans`, `out_quat`, `out_summary`,
/// `round_rank`, `round_violation` and `dispositions` each cover `round_rows`
/// entries. `out_torsions` covers `round_rows * num_torsions` entries and may
/// be empty. Admit only caps allowed by the solver configuration. Every
/// admitted row has an initialized summary. The `settled` receipt attests
/// completion of this round before its summaries may be consumed. Successful rows carry their
/// chain ID and accepted translation, normalized quaternion and wrapped
/// torsions. `proposal_index` is common to the batch, zero for seeds.
///
/// `coords[num_atoms]` is disposable coordinate scratch. `round_xyz` points
/// to the round-row suffix of the bank's coordinate allocation and covers
/// `round_rows * num_heavy_atoms * 3` FP64 scalars in interleaved XYZ order.
/// A committed skip initializes only its disposition. Any other committed
/// row also initializes its XYZ, violation and rank entries.
///
/// `next_candidate_id` is one persistent u64 initialized to 1 before the
/// fresh task. `receipt` covers one writable record. On a nonzero status the
/// IDs and row outputs cover only the committed prefix; stop the task and
/// do not pass the batch to the bank as a success. The solver's work ledger
/// settles evaluations independently of this receipt.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_population_csa_prepare_accepted_f64(
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving_atoms: *const u32,
    heavy_indices: *const u32,
    pivot: *const FdVec3F32,
    search_box: *const CsaAcceptedBoxF64,
    evaluation_caps: *const u32,
    chain_ids: *const u32,
    settled: *const CsaSettleReceipt,
    out_trans: *const FdVec3F32,
    out_quat: *const FdVec4F32,
    out_torsions: *const f32,
    out_summary: *const FdLocalOptSummaryF32,
    coords: *mut FdVec3F32,
    round_xyz: *mut f64,
    round_rank: *mut CsaRank,
    round_violation: *mut f64,
    dispositions: *mut u32,
    next_candidate_id: *mut u64,
    receipt: *mut CsaAcceptedReceipt,
    num_atoms: u32,
    num_torsions: u32,
    num_moving_atoms: u32,
    num_heavy_atoms: u32,
    round_rows: u32,
    proposal_index: u64,
) {
    if thread::index_1d().get() != 0 {
        return;
    }

    let mut result = CsaAcceptedReceipt {
        status: FD_CSA_ACCEPTED_OK,
        ..CsaAcceptedReceipt::default()
    };
    let work = unsafe { settled.read() };
    if work.status != 0 || work.ready != 1 {
        result.status = FD_CSA_ACCEPTED_UNSETTLED;
        unsafe { receipt.write(result) };
        return;
    }
    let Some(xyz_stride) = num_heavy_atoms.checked_mul(3) else {
        result.status = FD_CSA_ACCEPTED_INVALID_SHAPE;
        unsafe { receipt.write(result) };
        return;
    };
    if num_heavy_atoms == 0
        || num_heavy_atoms > num_atoms
        || round_rows.checked_mul(xyz_stride).is_none()
        || round_rows.checked_mul(num_torsions).is_none()
    {
        result.status = FD_CSA_ACCEPTED_INVALID_SHAPE;
        unsafe { receipt.write(result) };
        return;
    }

    let bounds = unsafe { *search_box };
    if !bounds.tolerance.is_finite()
        || bounds.tolerance < 0.0
        || bounds
            .min
            .into_iter()
            .zip(bounds.max)
            .any(|(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo > hi)
    {
        result.status = FD_CSA_ACCEPTED_INVALID_BOX;
        unsafe { receipt.write(result) };
        return;
    }

    let pivot = unsafe { *pivot };
    let valid_geometry = [pivot.x, pivot.y, pivot.z].into_iter().all(f32::is_finite)
        && (0..num_heavy_atoms as usize).all(|i| unsafe { *heavy_indices.add(i) } < num_atoms)
        && (0..num_torsions as usize).all(|i| {
            let joint = unsafe { *joints.add(i) };
            joint.parent_atom < num_atoms
                && joint.child_atom < num_atoms
                && joint.parent_atom != joint.child_atom
                && joint
                    .moving_offset
                    .checked_add(joint.moving_len)
                    .is_some_and(|end| end <= num_moving_atoms)
        })
        && (0..num_moving_atoms as usize).all(|i| unsafe { *moving_atoms.add(i) } < num_atoms);
    if !valid_geometry {
        result.status = FD_CSA_ACCEPTED_INVALID_GEOMETRY;
        unsafe { receipt.write(result) };
        return;
    }

    let mut next_id = unsafe { *next_candidate_id };
    if next_id == 0 {
        result.status = FD_CSA_ACCEPTED_INVALID_ID;
        unsafe { receipt.write(result) };
        return;
    }

    for row in 0..round_rows as usize {
        let cap = unsafe { *evaluation_caps.add(row) };
        if cap == 0 {
            unsafe { dispositions.add(row).write(FD_CSA_ROW_SKIP) };
            result.processed += 1;
            continue;
        }
        let summary = unsafe { *out_summary.add(row) };
        let eligible_termination = match summary.status {
            FD_OPT_CONVERGED
            | FD_OPT_BEST_STATE_NOT_CONVERGED
            | FD_OPT_MAX_ITERATIONS
            | FD_OPT_MAX_EVALUATIONS => true,
            FD_OPT_LINE_SEARCH_FAILED | FD_OPT_NUMERICAL_FAILURE => false,
            _ => {
                result.status = FD_CSA_ACCEPTED_INVALID_SUMMARY;
                break;
            }
        };
        if summary.evaluations > cap || (eligible_termination && summary.evaluations == 0) {
            result.status = FD_CSA_ACCEPTED_INVALID_SUMMARY;
            break;
        }

        let reconstructed = eligible_termination
            && valid_summary(summary)
            && unsafe {
                let translation = *out_trans.add(row);
                let rotation = *out_quat.add(row);
                let torsions = if num_torsions == 0 {
                    out_torsions
                } else {
                    out_torsions.add(row * num_torsions as usize)
                };
                valid_pose(translation, rotation)
                    && accepted_pose_coords(
                        atoms,
                        joints,
                        moving_atoms,
                        num_atoms,
                        num_torsions,
                        pivot,
                        translation,
                        rotation,
                        torsions,
                        coords,
                    )
                    .is_some()
            };
        if !reconstructed {
            unsafe { dispositions.add(row).write(FD_CSA_ROW_SKIP) };
            result.local_failures += 1;
            result.processed += 1;
            continue;
        }

        let mut violation = 0.0_f64;
        for i in 0..num_heavy_atoms as usize {
            let index = unsafe { *heavy_indices.add(i) } as usize;
            let [x, y, z] = widen(unsafe { *coords.add(index) });
            let dx = x - x.max(bounds.min[0]).min(bounds.max[0]);
            let dy = y - y.max(bounds.min[1]).min(bounds.max[1]);
            let dz = z - z.max(bounds.min[2]).min(bounds.max[2]);
            violation = violation.max(hypot_f64(hypot_f64(dx, dy), dz));
        }
        if !violation.is_finite() {
            result.status = FD_CSA_ACCEPTED_INVALID_VIOLATION;
            break;
        }

        let Some(following_id) = next_id.checked_add(1) else {
            result.status = FD_CSA_ACCEPTED_INVALID_ID;
            break;
        };
        let rank = CsaRank {
            search_objective: f64::from(summary.total_energy),
            chain_id: u64::from(unsafe { *chain_ids.add(row) }),
            proposal_index,
            candidate_id: next_id,
        };
        next_id = following_id;

        let row_offset = row * xyz_stride as usize;
        for i in 0..num_heavy_atoms as usize {
            let index = unsafe { *heavy_indices.add(i) } as usize;
            let [x, y, z] = widen(unsafe { *coords.add(index) });
            unsafe {
                let dest = round_xyz.add(row_offset + i * 3);
                dest.write(x);
                dest.add(1).write(y);
                dest.add(2).write(z);
            }
        }
        let disposition = if violation <= bounds.tolerance {
            FD_CSA_ROW_FEASIBLE
        } else {
            FD_CSA_ROW_INFEASIBLE
        };
        unsafe {
            round_rank.add(row).write(rank);
            round_violation.add(row).write(violation);
            dispositions.add(row).write(disposition);
        }
        result.eligible += 1;
        result.truncated += u32::from(matches!(
            summary.status,
            FD_OPT_MAX_EVALUATIONS | FD_OPT_MAX_ITERATIONS
        ));
        result.processed += 1;
    }

    unsafe {
        next_candidate_id.write(next_id);
        receipt.write(result);
    }
}

pub(crate) fn valid_summary(summary: FdLocalOptSummaryF32) -> bool {
    [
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

pub(crate) fn valid_pose(translation: FdVec3F32, rotation: FdVec4F32) -> bool {
    let q = [rotation.w, rotation.x, rotation.y, rotation.z];
    [translation.x, translation.y, translation.z]
        .into_iter()
        .chain(q)
        .all(f32::is_finite)
        && q.into_iter().any(|value| value != 0.0)
}

fn widen(coord: FdVec3F32) -> [f64; 3] {
    [f64::from(coord.x), f64::from(coord.y), f64::from(coord.z)]
}

// Preserve the reference's pairwise Euclidean grouping without squaring
// unscaled distances to the original box.
pub(crate) fn hypot_f64(a: f64, b: f64) -> f64 {
    let hi = a.abs().max(b.abs());
    let lo = a.abs().min(b.abs());
    if lo == 0.0 || !hi.is_finite() {
        return hi;
    }
    let ratio = float::div_rn_f64(lo, hi);
    let norm = float::sqrt_rn_f64(float::add_rn_f64(1.0, float::mul_rn_f64(ratio, ratio)));
    float::mul_rn_f64(hi, norm)
}
