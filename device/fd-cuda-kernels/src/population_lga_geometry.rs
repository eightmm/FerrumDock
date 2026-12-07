//! Receptor-frame geometry shared by value scoring and LGA publication.

use cuda_device::{kernel, thread};

use crate::abi::{
    FD_OPT_BEST_STATE_NOT_CONVERGED, FD_OPT_CONVERGED, FD_OPT_MAX_EVALUATIONS,
    FD_OPT_MAX_ITERATIONS, FD_PAIR_OK, FdLocalOptAtomF32, FdLocalOptSummaryF32, FdTorsionJointU32,
    FdVec3F32, FdVec4F32,
};
use crate::local_opt::{accepted_pose_coords, quat_normalize};
use crate::population_accepted::{CsaAcceptedBoxF64, hypot_f64, valid_pose, valid_summary};
use crate::population_lga_update_device::{
    LgaAcceptedDetails, LgaUpdateAttestation, LgaUpdateChild,
};
use crate::population_lga_value::{FD_LGA_LOCAL_KIND, FD_LGA_VALUE_KIND, LgaValueReceiptF32};
use crate::population_settle::CsaSettleReceipt;

const REPLAY_UNSETTLED: u32 = 1;
const REPLAY_INVALID_SHAPE: u32 = 2;
const REPLAY_INVALID_POSE: u32 = 3;

/// Materialize each admitted value-only pose using the solver topology.
///
/// # Safety
/// Use a 1D grid. The host validates atom order, joint indices and moving
/// spans. The pivot is one record. Shapes are `atoms` by `num_atoms`,
/// `joints` by `num_torsions`, and row vectors by `round_rows`;
/// torsions and coordinates are contiguous row-major arrays. Keep writable
/// quaternions, coordinates and readiness disjoint from other allocations.
/// Order prepare, materialize and scoring on the owner stream or by event.
/// Only a value row with cap one is written. Readiness one attests the
/// complete normalized pose and coordinate row. Zero means the attempted
/// geometry was unscorable. Any other value indicates invalid shape.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_population_lga_materialize_value_f32(
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving_atoms: *const u32,
    pivot: *const FdVec3F32,
    kinds: *const u8,
    caps: *const u32,
    translations: *const FdVec3F32,
    quaternions: *mut FdVec4F32,
    torsions: *const f32,
    coordinates: *mut FdVec3F32,
    ready: *mut u32,
    num_atoms: u32,
    num_torsions: u32,
    round_rows: u32,
) {
    let row = thread::index_1d().get();
    if row >= round_rows as usize
        || unsafe { caps.add(row).read() } != 1
        || unsafe { kinds.add(row).read() } != FD_LGA_VALUE_KIND
    {
        return;
    }
    if !valid_shape(num_atoms, num_torsions, round_rows) {
        unsafe { ready.add(row).write(u32::MAX) };
        return;
    }
    let translation = unsafe { translations.add(row).read() };
    let mut rotation = unsafe { quaternions.add(row).read() };
    let built = valid_pose(translation, rotation)
        && quat_normalize(&mut rotation)
        && unsafe {
            accepted_pose_coords(
                atoms,
                joints,
                moving_atoms,
                num_atoms,
                num_torsions,
                pivot.read(),
                translation,
                rotation,
                torsions.wrapping_add(row * num_torsions as usize),
                coordinates.add(row * num_atoms as usize),
            )
            .is_some()
        };
    if built {
        unsafe { quaternions.add(row).write(rotation) };
    }
    unsafe { ready.add(row).write(u32::from(built)) };
}

/// Classify settled offspring and publish the exact poses they scored.
///
/// # Safety
/// Launch one 1D block with one thread for one task. Apply the materialize
/// shape/stream contract. Also validate distinct `heavy_indices[num_heavy]`
/// in canonical ligand order before launch; original bounds and settled
/// are one record each. All other rank/output vectors have `round_rows`
/// entries, with row-major torsions and heavy coordinates. Successful
/// value rows already own their scored coordinates. Local rows are replayed
/// from the returned optimized pose. Writable spans must be disjoint from
/// each other and from readable spans, except that each coordinate buffer
/// slot is replay scratch for local rows and scored input for value rows.
/// The update stage must consume payloads only for eligible rows of a
/// matching successful attestation. Replay spends no objective work.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_population_lga_replay_accepted_f32(
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving_atoms: *const u32,
    heavy_indices: *const u32,
    pivot: *const FdVec3F32,
    bounds: *const CsaAcceptedBoxF64,
    kinds: *const u8,
    caps: *const u32,
    chain_ids: *const u32,
    settled: *const CsaSettleReceipt,
    input_translations: *const FdVec3F32,
    input_quaternions: *const FdVec4F32,
    input_torsions: *const f32,
    accepted_translations: *mut FdVec3F32,
    accepted_quaternions: *mut FdVec4F32,
    accepted_torsions: *mut f32,
    local_summaries: *const FdLocalOptSummaryF32,
    value_receipts: *const LgaValueReceiptF32,
    coordinates: *mut FdVec3F32,
    heavy: *mut FdVec3F32,
    details: *mut LgaAcceptedDetails,
    ranked: *mut LgaUpdateChild,
    attestation: *mut LgaUpdateAttestation,
    num_atoms: u32,
    num_torsions: u32,
    num_heavy: u32,
    round_rows: u32,
    generation: u64,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let work = unsafe { settled.read() };
    let mut result = LgaUpdateAttestation {
        task_id: work.task_id,
        attempt_id: work.attempt_id,
        batch_id: work.batch_id,
        generation,
        admitted: work.admitted,
        status: REPLAY_UNSETTLED,
        ready: 0,
        reserved: 0,
    };
    if work.status != 0 || work.ready != 1 || work.admitted != work.verified {
        unsafe { attestation.write(result) };
        return;
    }
    let bounds = unsafe { bounds.read() };
    if !valid_shape(num_atoms, num_torsions, round_rows)
        || work.admitted > round_rows
        || num_heavy == 0
        || num_heavy > num_atoms
        || round_rows.checked_mul(num_heavy).is_none()
        || !valid_bounds(bounds)
        || (0..num_heavy as usize).any(|i| unsafe { heavy_indices.add(i).read() } >= num_atoms)
    {
        result.status = REPLAY_INVALID_SHAPE;
        unsafe { attestation.write(result) };
        return;
    }
    result.status = 0;
    for row in 0..work.admitted as usize {
        let cap = unsafe { caps.add(row).read() };
        let kind = unsafe { kinds.add(row).read() };
        if cap == 0 || !matches!(kind, FD_LGA_LOCAL_KIND | FD_LGA_VALUE_KIND) {
            result.status = REPLAY_UNSETTLED;
            break;
        }
        let chain_id = unsafe { chain_ids.add(row).read() };
        let mut candidate = LgaUpdateChild {
            objective: 0.0,
            payload_row: row as u32,
            chain_id,
            kind: u32::from(kind),
            eligible: 0,
        };
        let torsion_start = row * num_torsions as usize;
        let coords = unsafe { coordinates.add(row * num_atoms as usize) };
        let summary = if kind == FD_LGA_LOCAL_KIND {
            let summary = unsafe { local_summaries.add(row).read() };
            if matches!(
                summary.status,
                FD_OPT_CONVERGED
                    | FD_OPT_BEST_STATE_NOT_CONVERGED
                    | FD_OPT_MAX_EVALUATIONS
                    | FD_OPT_MAX_ITERATIONS
            ) {
                let translation = unsafe { accepted_translations.add(row).read() };
                let rotation = unsafe { accepted_quaternions.add(row).read() };
                if !valid_summary(summary)
                    || !valid_pose(translation, rotation)
                    || unsafe {
                        accepted_pose_coords(
                            atoms,
                            joints,
                            moving_atoms,
                            num_atoms,
                            num_torsions,
                            pivot.read(),
                            translation,
                            rotation,
                            accepted_torsions.wrapping_add(torsion_start),
                            coords,
                        )
                    }
                    .is_none()
                {
                    result.status = REPLAY_INVALID_POSE;
                    break;
                }
                Some(summary)
            } else {
                None
            }
        } else {
            let value = unsafe { value_receipts.add(row).read() };
            if value.status == FD_PAIR_OK {
                unsafe {
                    accepted_translations
                        .add(row)
                        .write(input_translations.add(row).read());
                    accepted_quaternions
                        .add(row)
                        .write(input_quaternions.add(row).read());
                    for index in torsion_start..torsion_start + num_torsions as usize {
                        accepted_torsions
                            .add(index)
                            .write(input_torsions.add(index).read());
                    }
                }
                Some(FdLocalOptSummaryF32 {
                    inter_energy: value.inter_energy,
                    intra_energy: value.intra_energy,
                    box_penalty: value.box_penalty,
                    total_energy: value.total_energy,
                    evaluations: 1,
                    ..FdLocalOptSummaryF32::default()
                })
            } else {
                None
            }
        };
        if let Some(summary) = summary {
            let mut violation = 0.0_f64;
            for i in 0..num_heavy as usize {
                let coord = unsafe { coords.add(heavy_indices.add(i).read() as usize).read() };
                let xyz = [f64::from(coord.x), f64::from(coord.y), f64::from(coord.z)];
                let delta: [f64; 3] = core::array::from_fn(|axis| {
                    let value = xyz[axis];
                    value - value.max(bounds.min[axis]).min(bounds.max[axis])
                });
                violation = violation.max(hypot_f64(hypot_f64(delta[0], delta[1]), delta[2]));
                unsafe { heavy.add(row * num_heavy as usize + i).write(coord) };
            }
            if !violation.is_finite() || !summary.total_energy.is_finite() {
                result.status = REPLAY_INVALID_POSE;
                break;
            }
            candidate.objective = f64::from(summary.total_energy);
            candidate.eligible = if violation <= bounds.tolerance { 1 } else { 2 };
            unsafe {
                details.add(row).write(LgaAcceptedDetails {
                    summary,
                    box_violation: violation,
                    kind: u32::from(kind),
                    reserved: 0,
                })
            };
        }
        unsafe { ranked.add(row).write(candidate) };
    }
    result.ready = u32::from(result.status == 0);
    unsafe { attestation.write(result) };
}

fn valid_shape(num_atoms: u32, num_torsions: u32, round_rows: u32) -> bool {
    num_atoms != 0
        && round_rows.checked_mul(num_atoms).is_some()
        && round_rows.checked_mul(num_torsions).is_some()
}

fn valid_bounds(bounds: CsaAcceptedBoxF64) -> bool {
    bounds.tolerance.is_finite()
        && bounds.tolerance >= 0.0
        && bounds
            .min
            .into_iter()
            .zip(bounds.max)
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo <= hi)
}
