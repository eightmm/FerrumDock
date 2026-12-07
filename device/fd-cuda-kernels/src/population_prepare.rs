use core::{mem, slice};

#[cfg(not(test))]
use cuda_device::kernel;
use cuda_device::{float, thread};

use crate::abi::{FdLocalOptSummaryF32, FdVec3F32, FdVec4F32};
use crate::local_opt::{quat_exp, quat_mul, quat_normalize, wrap_angle_pi_f32};
use crate::population_accepted::CsaAcceptedReceipt;
use crate::population_bank_device::{CsaBankState, CsaBankUpdateReceipt};
use crate::population_csa::CsaRank;
use crate::population_csa_moves::{CsaChildMove, CsaMoveConfig, CsaSphereSample, CsaStreams};
use crate::population_settle::CsaSettleReceipt;
use crate::population_work::{EvaluationKind, PopulationWork, WorkOwner, WorkSlot};

pub const FD_CSA_PREPARE_INVALID_SHAPE: u32 = 1;
pub const FD_CSA_PREPARE_INVALID_CONFIG: u32 = 2;
pub const FD_CSA_PREPARE_INVALID_BANK: u32 = 3;
pub const FD_CSA_PREPARE_INVALID_PROPOSAL: u32 = 4;
pub const FD_CSA_PREPARE_ADMISSION_FAILED: u32 = 5;
pub const FD_CSA_PREPARE_LOWEST_ENERGY_UNUSED: u32 = 0;
pub const FD_CSA_PREPARE_RANDOM_UNUSED: u32 = 1;
pub const FD_CSA_UNWRITTEN_SOLVER_SUMMARY: u32 = u32::MAX;

/// FP64 proposal policy and immutable task and stream identity.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CsaRoundConfigF64 {
    pub seed: u64,
    pub ligand_identity_hash: u64,
    pub mutation_weight: f64,
    pub crossover_weight: f64,
    pub translation_probability: f64,
    pub rotation_probability: f64,
    pub torsion_probability: f64,
    pub translation_step_angstrom: f64,
    pub rotation_step_rad: f64,
    pub torsion_step_rad: f64,
    pub seeds_per_round: u32,
    pub children_per_seed: u32,
    pub parent_selection: u32,
    pub local_cap: u32,
    pub task_id: u64,
    pub attempt_id: u64,
    pub total_cap: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsaPrepareReceipt {
    pub status: u32,
    pub planned: u32,
    pub admitted: u32,
    /// Row producing an invalid proposal. `u32::MAX` if no row is implicated.
    pub failed_row: u32,
    /// Zero when no batch was reserved.
    pub batch_id: u64,
}

const _: () = {
    assert!(mem::size_of::<CsaRoundConfigF64>() == 120);
    assert!(mem::offset_of!(CsaRoundConfigF64, mutation_weight) == 16);
    assert!(mem::offset_of!(CsaRoundConfigF64, seeds_per_round) == 80);
    assert!(mem::offset_of!(CsaRoundConfigF64, task_id) == 96);
    assert!(mem::size_of::<CsaPrepareReceipt>() == 24);
    assert!(mem::offset_of!(CsaPrepareReceipt, batch_id) == 16);
    assert!(mem::size_of::<bool>() == 1 && mem::align_of::<bool>() == 1);
    assert!(mem::size_of::<usize>() == 8 && mem::align_of::<usize>() == 8);
    assert!(mem::size_of::<PopulationWork>() == 72 && mem::align_of::<PopulationWork>() == 8);
    assert!(mem::size_of::<WorkSlot>() == 48 && mem::align_of::<WorkSlot>() == 8);
    assert!(mem::size_of::<EvaluationKind>() == 1 && mem::align_of::<EvaluationKind>() == 1);
};

/// Admit an explicit seed cohort in round zero, then generate CSA children
/// against one pre-round bank per invocation. Publish solver caps after
/// the proposals are representable and the ordered reservation succeeds.
/// All unadmitted rows have zero caps.
///
/// # Safety
/// Launch one 1D block with one thread on the bank's owner stream. Order this
/// stage after prior settlement and bank update and before the local solver.
/// Check buffer spans, byte offsets, alignment, disjoint writable spans and
/// device lifetime at the launch boundary. All spans belong to one task.
///
/// `resident_trans`, `resident_quat`, and `resident_rank` each cover
/// `capacity + 1` rows. `resident_torsions` covers
/// `(capacity + 1) * torsions` elements. The best row is outside the bank.
/// `used[capacity]` has initialized binary bytes for all active slots.
/// `state` and `config` point to one initialized record each. `local_cap`
/// matches the solver config. Launch round zero exactly once on a fresh,
/// empty task, then use consecutive 1-based rounds.
///
/// `in_trans`, `in_quat`, `evaluation_caps`, `chain_ids`, and
/// `solver_summary` each cover `round_rows` entries. `in_torsions` covers
/// `round_rows * torsions` elements. Empty torsion spans are allowed.
/// `parents` has `min(capacity, seeds_per_round)` 8-byte scratch slots.
/// For round zero, the caller uploads all `capacity` explicit input poses
/// in order into the solver inputs and uses at least that many rows. Round
/// zero leaves these poses unchanged.
///
/// `work_storage` is a 72-byte PopulationWork record, initialized by round zero.
/// `slots_storage` holds `round_rows` 48-byte WorkSlot scratch records,
/// and `kinds_storage` holds `round_rows` scratch bytes. These are opaque
/// device allocations shared with settlement. `settled`, `accepted`, and
/// `bank_update` hold the last stage receipts. Initialize all three to
/// zero for a fresh task, then preserve their recorded status.
///
/// `receipt` points to one writable record. On a nonzero status stop the
/// task. Caps are zero, and scratch and used flags may have been written.
/// With a nonzero batch ID, settle the planned prefix using its original
/// ordered slots. Storage must outlive settlement.
#[cfg_attr(not(test), kernel)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_population_csa_prepare_round_f32(
    resident_trans: *const FdVec3F32,
    resident_quat: *const FdVec4F32,
    resident_torsions: *const f32,
    resident_rank: *const CsaRank,
    used: *mut u8,
    state: *const CsaBankState,
    config: *const CsaRoundConfigF64,
    work_storage: *mut u64,
    slots_storage: *mut u64,
    kinds_storage: *mut u8,
    parents: *mut u64,
    settled: *const CsaSettleReceipt,
    accepted: *const CsaAcceptedReceipt,
    bank_update: *const CsaBankUpdateReceipt,
    in_trans: *mut FdVec3F32,
    in_quat: *mut FdVec4F32,
    in_torsions: *mut f32,
    evaluation_caps: *mut u32,
    chain_ids: *mut u32,
    solver_summary: *mut FdLocalOptSummaryF32,
    receipt: *mut CsaPrepareReceipt,
    round_rows: u32,
    capacity: u32,
    torsions: u32,
    round: u64,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let mut result = CsaPrepareReceipt {
        failed_row: u32::MAX,
        ..CsaPrepareReceipt::default()
    };
    for row in 0..round_rows as usize {
        unsafe {
            evaluation_caps.add(row).write(0);
            solver_summary.add(row).write(FdLocalOptSummaryF32 {
                status: FD_CSA_UNWRITTEN_SOLVER_SUMMARY,
                ..FdLocalOptSummaryF32::default()
            });
        }
    }
    let config = unsafe { config.read() };
    let previous = unsafe { settled.read() };
    let work = work_storage.cast::<PopulationWork>();
    let owner = WorkOwner {
        task_id: config.task_id,
        attempt_id: config.attempt_id,
    };
    if round == 0 && previous.status == 0 && previous.ready == 0 {
        unsafe { work.write(PopulationWork::new(owner, config.total_cap)) };
    }
    if previous.status != 0
        || unsafe { (*accepted).status != 0 || (*bank_update).status != 0 }
        || (round == 0 && previous.ready != 0)
        || (round != 0
            && (previous.ready != 1
                || previous.task_id != owner.task_id
                || previous.attempt_id != owner.attempt_id))
    {
        result.status = FD_CSA_PREPARE_ADMISSION_FAILED;
        unsafe { receipt.write(result) };
        return;
    }
    if capacity == 0
        || capacity
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(torsions))
            .is_none()
        || round_rows.checked_mul(torsions).is_none()
    {
        result.status = FD_CSA_PREPARE_INVALID_SHAPE;
        unsafe { receipt.write(result) };
        return;
    }
    let Some(moves) = move_config(config) else {
        result.status = FD_CSA_PREPARE_INVALID_CONFIG;
        unsafe { receipt.write(result) };
        return;
    };
    let bank = unsafe { state.read() };
    if bank.bank_len > capacity
        || bank.best_valid > 1
        || bank.best_feasible > bank.best_valid
        || (bank.bank_len != 0 && bank.best_valid == 0)
        || (bank.best_feasible == 1 && bank.bank_len == 0)
        || (round == 0 && (bank.bank_len != 0 || bank.best_valid != 0))
    {
        result.status = FD_CSA_PREPARE_INVALID_BANK;
        unsafe { receipt.write(result) };
        return;
    }
    let work = unsafe { &mut *work };
    if round == 0 {
        unsafe {
            if capacity > round_rows {
                result.status = FD_CSA_PREPARE_INVALID_SHAPE;
            } else {
                for row in 0..capacity as usize {
                    let trans = in_trans.add(row).read();
                    let quat = in_quat.add(row).read();
                    if !valid_pose(trans, quat)
                        || (0..torsions as usize).any(|slot| {
                            !in_torsions
                                .add(row * torsions as usize + slot)
                                .read()
                                .is_finite()
                        })
                    {
                        result.status = FD_CSA_PREPARE_INVALID_PROPOSAL;
                        result.failed_row = row as u32;
                        break;
                    }
                    chain_ids.add(row).write(row as u32);
                }
                if result.status == 0 && work.snapshot().remaining != 0 {
                    result.planned = capacity;
                    reserve_rows(
                        work,
                        config.local_cap,
                        slots_storage,
                        kinds_storage,
                        evaluation_caps,
                        &mut result,
                    );
                }
            }
            receipt.write(result);
        }
        return;
    }
    let parent_count = bank.bank_len.min(config.seeds_per_round);
    let Some(planned) = parent_count.checked_mul(config.children_per_seed) else {
        result.status = FD_CSA_PREPARE_INVALID_SHAPE;
        unsafe { receipt.write(result) };
        return;
    };
    if planned > round_rows {
        result.status = FD_CSA_PREPARE_INVALID_SHAPE;
        unsafe { receipt.write(result) };
        return;
    }
    let snapshot = work.snapshot();
    if snapshot.indeterminate {
        result.status = FD_CSA_PREPARE_ADMISSION_FAILED;
        unsafe { receipt.write(result) };
        return;
    }
    if planned == 0 || snapshot.remaining == 0 {
        unsafe { receipt.write(result) };
        return;
    }
    result.planned = planned;

    let len = bank.bank_len as usize;
    let ranks = unsafe { slice::from_raw_parts(resident_rank, len) };
    if ranks.iter().any(|rank| rank.candidate_id == 0)
        || (0..len).any(|slot| unsafe { used.add(slot).read() } > 1)
    {
        result.status = FD_CSA_PREPARE_INVALID_BANK;
        unsafe { receipt.write(result) };
        return;
    }
    // Rust bool uses the validated binary byte values stored by bank update.
    let flags = unsafe { slice::from_raw_parts_mut(used.cast::<bool>(), len) };
    let parents = parents.cast::<usize>();
    for i in 0..parent_count as usize {
        unsafe { parents.add(i).write(0) };
    }
    let selected = unsafe { slice::from_raw_parts_mut(parents, parent_count as usize) };
    let streams = CsaStreams::new(config.seed, config.ligand_identity_hash);
    if streams
        .plan_parents(
            round,
            ranks,
            flags,
            config.parent_selection == FD_CSA_PREPARE_RANDOM_UNUSED,
            selected,
        )
        .ok()
        != Some(parent_count as usize)
    {
        result.status = FD_CSA_PREPARE_INVALID_BANK;
        unsafe { receipt.write(result) };
        return;
    }

    let torsions = torsions as usize;
    let mut row = 0;
    for &parent in selected.iter() {
        let translation = unsafe { resident_trans.add(parent).read() };
        let rotation = unsafe { resident_quat.add(parent).read() };
        for ordinal in 1..=config.children_per_seed {
            let prepared = streams
                .plan_child(round, parent, u64::from(ordinal), len, torsions, &moves)
                .and_then(|child_move| apply_move(child_move, parent, translation, rotation));
            let Some(prepared) = prepared else {
                result.status = FD_CSA_PREPARE_INVALID_PROPOSAL;
                result.failed_row = row as u32;
                unsafe { receipt.write(result) };
                return;
            };
            for slot in 0..torsions {
                let bank_value = unsafe {
                    resident_torsions
                        .add(prepared.torsion_source * torsions + slot)
                        .read()
                };
                let Some(torsion) = prepared.torsion(slot, bank_value) else {
                    result.status = FD_CSA_PREPARE_INVALID_PROPOSAL;
                    result.failed_row = row as u32;
                    unsafe { receipt.write(result) };
                    return;
                };
                unsafe { in_torsions.add(row * torsions + slot).write(torsion) };
            }
            unsafe {
                in_trans.add(row).write(prepared.translation);
                in_quat.add(row).write(prepared.rotation);
                chain_ids.add(row).write(parent as u32);
            }
            row += 1;
        }
    }

    unsafe {
        reserve_rows(
            work,
            config.local_cap,
            slots_storage,
            kinds_storage,
            evaluation_caps,
            &mut result,
        );
        receipt.write(result);
    }
}

unsafe fn reserve_rows(
    work: &mut PopulationWork,
    local_cap: u32,
    slots_storage: *mut u64,
    kinds_storage: *mut u8,
    evaluation_caps: *mut u32,
    result: &mut CsaPrepareReceipt,
) {
    let planned = result.planned as usize;
    let slots = slots_storage.cast::<WorkSlot>();
    let kinds = kinds_storage.cast::<EvaluationKind>();
    for row in 0..planned {
        unsafe {
            slots.add(row).write(WorkSlot::EMPTY);
            kinds.add(row).write(EvaluationKind::Local);
        }
    }
    let slots = unsafe { slice::from_raw_parts_mut(slots, planned) };
    let kinds = unsafe { slice::from_raw_parts(kinds, planned) };
    let Ok(batch_id) = work.reserve_batch(u64::from(local_cap), kinds, slots) else {
        result.status = FD_CSA_PREPARE_ADMISSION_FAILED;
        return;
    };
    result.batch_id = batch_id;
    for (row, slot) in slots.iter().enumerate() {
        let cap = slot.budget() as u32;
        unsafe { evaluation_caps.add(row).write(cap) };
        result.admitted += u32::from(cap != 0);
    }
}

fn move_config(config: CsaRoundConfigF64) -> Option<CsaMoveConfig> {
    let weights = config.mutation_weight + config.crossover_weight;
    let rigid = config.translation_probability + config.rotation_probability;
    let total = rigid + config.torsion_probability;
    if config.seeds_per_round == 0
        || config.children_per_seed == 0
        || config.local_cap == 0
        || !matches!(
            config.parent_selection,
            FD_CSA_PREPARE_LOWEST_ENERGY_UNUSED | FD_CSA_PREPARE_RANDOM_UNUSED
        )
        || ![weights, rigid, total].into_iter().all(f64::is_finite)
        || weights <= 0.0
        || rigid <= 0.0
        || [
            config.mutation_weight,
            config.crossover_weight,
            config.translation_probability,
            config.rotation_probability,
            config.torsion_probability,
        ]
        .into_iter()
        .any(|p| !p.is_finite() || p < 0.0)
        || [
            config.translation_step_angstrom,
            config.rotation_step_rad,
            config.torsion_step_rad,
        ]
        .into_iter()
        .any(|step| !step.is_finite() || step <= 0.0 || !(step as f32).is_finite())
    {
        return None;
    }
    Some(CsaMoveConfig {
        mutation_weight: config.mutation_weight,
        crossover_weight: config.crossover_weight,
        translation_probability: config.translation_probability,
        rotation_probability: config.rotation_probability,
        torsion_probability: config.torsion_probability,
        translation_step_angstrom: config.translation_step_angstrom,
        rotation_step_rad: config.rotation_step_rad,
        torsion_step_rad: config.torsion_step_rad,
    })
}

struct Proposal {
    translation: FdVec3F32,
    rotation: FdVec4F32,
    torsion_source: usize,
    torsion_change: Option<(usize, f64)>,
}

impl Proposal {
    fn torsion(&self, slot: usize, value: f32) -> Option<f32> {
        let pi = core::f32::consts::PI;
        if !value.is_finite() || value < -pi || value > pi {
            return None;
        }
        let delta = match self.torsion_change {
            Some((changed, delta)) if slot == changed => delta,
            _ => return Some(value),
        };
        // Reduce against the CPU's TAU before narrowing, then apply the
        // solver's canonical FP32 convention at the negative cut.
        let reduced = reduce_angle(f64::from(value) + delta)?;
        Some(wrap_angle_pi_f32(reduced as f32))
    }
}

fn apply_move(
    child_move: CsaChildMove,
    parent: usize,
    translation: FdVec3F32,
    rotation: FdVec4F32,
) -> Option<Proposal> {
    let mut proposal = Proposal {
        translation,
        rotation,
        torsion_source: parent,
        torsion_change: None,
    };
    if !valid_pose(translation, rotation) {
        return None;
    }
    match child_move {
        CsaChildMove::Crossover { partner_slot } => {
            proposal.torsion_source = partner_slot;
        }
        CsaChildMove::Translation {
            direction,
            max_distance_angstrom,
            radial_unit,
        } => {
            let [x, y, z] = sphere_axis(direction);
            let radius = max_distance_angstrom * unit_cbrt(radial_unit);
            proposal.translation = FdVec3F32 {
                x: (f64::from(translation.x) + x * radius) as f32,
                y: (f64::from(translation.y) + y * radius) as f32,
                z: (f64::from(translation.z) + z * radius) as f32,
                _pad: 0.0,
            };
        }
        CsaChildMove::Rotation { axis, angle_rad } => {
            let [x, y, z] = sphere_axis(axis);
            let angle = reduce_angle(angle_rad)?;
            let delta = quat_exp((x * angle) as f32, (y * angle) as f32, (z * angle) as f32)?;
            proposal.rotation = quat_mul(delta, rotation);
            if !quat_normalize(&mut proposal.rotation) {
                return None;
            }
        }
        CsaChildMove::Torsion {
            torsion_slot,
            delta_rad,
        } => {
            proposal.torsion_change = Some((torsion_slot, delta_rad));
        }
    }
    valid_translation(proposal.translation).then_some(proposal)
}

fn valid_pose(t: FdVec3F32, q: FdVec4F32) -> bool {
    let w = f64::from(q.w);
    let x = f64::from(q.x);
    let y = f64::from(q.y);
    let z = f64::from(q.z);
    let norm_squared = w * w + x * x + y * y + z * z;
    valid_translation(t) && (0.999_f64 * 0.999..=1.001_f64 * 1.001).contains(&norm_squared)
}

fn valid_translation(t: FdVec3F32) -> bool {
    t.x.is_finite() && t.y.is_finite() && t.z.is_finite()
}

#[inline(always)]
fn sphere_axis(sample: CsaSphereSample) -> [f64; 3] {
    let factor = 2.0 * float::sqrt_rn_f64(1.0 - sample.s);
    [sample.x * factor, sample.y * factor, 1.0 - 2.0 * sample.s]
}

/// The positive 53-bit unit draws are normal FP64 values. Reduce by an
/// exact power of eight, refine on [1, 8) and restore a power-of-two scale.
#[inline(always)]
fn unit_cbrt(x: f64) -> f64 {
    if x == 0.0 {
        return x;
    }
    let bits = x.to_bits();
    let exponent = (bits >> 52) as i32 - 1023;
    let scale = exponent.div_euclid(3);
    let exponent_bits = (exponent - 3 * scale + 1023) as u64;
    let scaled = f64::from_bits((bits & ((1u64 << 52) - 1)) | (exponent_bits << 52));
    let mut root = 1.0 + (scaled - 1.0) * (1.0 / 7.0);
    for _ in 0..6 {
        root = (2.0 * root + float::div_rn_f64(scaled, root * root)) * (1.0 / 3.0);
    }
    root * f64::from_bits(((scale + 1023) as u64) << 52)
}

/// Reduce with a binary quotient against the CPU convention's binary64 TAU.
/// Scaling and subtraction preserve the residual for large finite FP32 steps.
fn reduce_angle(angle: f64) -> Option<f64> {
    const TAU: f64 = core::f64::consts::TAU;
    const PI: f64 = core::f64::consts::PI;
    if !angle.is_finite() {
        return None;
    }
    let mut magnitude = angle.abs();
    if magnitude >= TAU {
        let exponent = (magnitude.to_bits() >> 52) as u32;
        let shift = u64::from(exponent - 1025) << 52;
        let mut divisor = f64::from_bits(TAU.to_bits() + shift);
        while divisor >= TAU {
            if magnitude >= divisor {
                magnitude -= divisor;
            }
            divisor *= 0.5;
        }
    }
    let mut remainder = if angle.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    };
    if remainder <= -PI {
        remainder += TAU;
    } else if remainder > PI {
        remainder -= TAU;
    }
    Some(remainder)
}
