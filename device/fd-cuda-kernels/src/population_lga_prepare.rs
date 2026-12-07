//! Ordered cohort planning for resident LGA. This stage generates poses and
//! reserves their evaluation budgets. Geometry evaluation follows admission.

use core::{cmp, mem, ptr, slice};

#[cfg(not(test))]
use cuda_device::{float, kernel, thread};

use crate::abi::{FdLocalOptSummaryF32, FdVec3F32, FdVec4F32};
use crate::population_lga::ScoreBranch;
use crate::population_lga_moves::{
    LgaDraws, LgaGene, LgaMath, LgaMoveConfig, LgaPoseRef, LgaRootPose, LgaUnitDraw,
    plan_seed_score, plan_trial,
};
use crate::population_lga_update::{LgaCandidate, order_population};
use crate::population_lga_value::{FD_LGA_LOCAL_KIND, FD_LGA_VALUE_KIND, LgaValueReceiptF32};
use crate::population_rng::{
    PHASE_ACCEPTANCE, PHASE_INITIALIZATION, PHASE_MOVE_SELECTION, PHASE_MOVE_VALUE, PopulationRng,
};
use crate::population_settle::CsaSettleReceipt;
use crate::population_work::{EvaluationKind, PopulationWork, WorkOwner, WorkSlot};

// Keep in sync with the CPU LGA stream domain.
const LGA_STREAM_DOMAIN: u64 = 0x16a0_0000_0000_0001;

pub const FD_LGA_PREPARE_INVALID_SHAPE: u32 = 1;
pub const FD_LGA_PREPARE_INVALID_CONFIG: u32 = 2;
pub const FD_LGA_PREPARE_INVALID_POPULATION: u32 = 3;
pub const FD_LGA_PREPARE_INVALID_PROPOSAL: u32 = 4;
pub const FD_LGA_PREPARE_ADMISSION_FAILED: u32 = 5;
pub const FD_LGA_UNWRITTEN_SUMMARY: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LgaPrepareConfigF64 {
    pub seed: u64,
    /// Unmixed ligand hash. The prepare stage applies the LGA domain.
    pub ligand_identity_hash: u64,
    pub task_id: u64,
    pub attempt_id: u64,
    pub total_cap: u64,
    pub crossover_rate: f64,
    pub mutation_rate: f64,
    pub local_search_rate: f64,
    pub translation_sigma_angstrom: f64,
    pub rotation_sigma_rad: f64,
    pub torsion_sigma_rad: f64,
    pub population_size: u32,
    pub elite_count: u32,
    pub tournament_size: u32,
    pub local_cap: u32,
}

/// Publication gate from the previous population update. Initialize to zero
/// before preparing explicit seeds, then publish once per completed update.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LgaPreparePopulation {
    pub population_len: u32,
    pub status: u32,
    pub generation: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LgaPrepareReceipt {
    pub status: u32,
    pub planned: u32,
    pub admitted: u32,
    /// Logical cohort row, or u32::MAX when no row is implicated.
    pub failed_row: u32,
    /// Zero when the invocation reserved no batch.
    pub batch_id: u64,
}

const _: () = {
    assert!(mem::size_of::<LgaPrepareConfigF64>() == 104);
    assert!(mem::align_of::<LgaPrepareConfigF64>() == 8);
    assert!(mem::offset_of!(LgaPrepareConfigF64, crossover_rate) == 40);
    assert!(mem::offset_of!(LgaPrepareConfigF64, population_size) == 88);
    assert!(mem::size_of::<LgaPreparePopulation>() == 16);
    assert!(mem::offset_of!(LgaPreparePopulation, generation) == 8);
    assert!(mem::size_of::<LgaPrepareReceipt>() == 24);
    assert!(mem::offset_of!(LgaPrepareReceipt, batch_id) == 16);
    assert!(mem::size_of::<PopulationWork>() == 72 && mem::align_of::<PopulationWork>() == 8);
    assert!(mem::size_of::<WorkSlot>() == 48 && mem::align_of::<WorkSlot>() == 8);
    assert!(mem::size_of::<EvaluationKind>() == 1 && mem::align_of::<EvaluationKind>() == 1);
    assert!(EvaluationKind::Local as u8 == FD_LGA_LOCAL_KIND);
    assert!(EvaluationKind::Value as u8 == FD_LGA_VALUE_KIND);
    assert!(mem::size_of::<LgaCandidate>() == 40 && mem::align_of::<LgaCandidate>() == 8);
    assert!(mem::size_of::<LgaRootPose>() == 56 && mem::align_of::<LgaRootPose>() == 8);
};

impl LgaPrepareConfigF64 {
    fn moves(self) -> Option<LgaMoveConfig> {
        let rates = [
            self.crossover_rate,
            self.mutation_rate,
            self.local_search_rate,
        ];
        let scales = [
            self.translation_sigma_angstrom,
            self.rotation_sigma_rad,
            self.torsion_sigma_rad,
        ];
        if self.population_size == 0
            || self.elite_count >= self.population_size
            || !(1..=self.population_size).contains(&self.tournament_size)
            || self.local_cap == 0
            || rates.into_iter().any(|rate| !(0.0..=1.0).contains(&rate))
            || scales
                .into_iter()
                .any(|scale| !scale.is_finite() || scale < 0.0)
        {
            return None;
        }
        Some(LgaMoveConfig {
            tournament_size: self.tournament_size as usize,
            crossover_rate: self.crossover_rate,
            mutation_rate: self.mutation_rate,
            local_search_rate: self.local_search_rate,
            translation_sigma_angstrom: self.translation_sigma_angstrom,
            rotation_sigma_rad: self.rotation_sigma_rad,
            torsion_sigma_rad: self.torsion_sigma_rad,
        })
    }
}

struct Draws {
    selection: PopulationRng,
    values: PopulationRng,
    score: PopulationRng,
}

impl Draws {
    fn new(config: LgaPrepareConfigF64, slot: u32, generation: u64) -> Self {
        let stream = |phase, proposal| {
            PopulationRng::derive(
                config.seed,
                config.ligand_identity_hash ^ LGA_STREAM_DOMAIN,
                u64::from(slot),
                phase,
                proposal,
                0,
            )
        };
        Self {
            selection: stream(PHASE_MOVE_SELECTION, generation),
            values: stream(PHASE_MOVE_VALUE, generation),
            score: if generation == 0 {
                // The fresh explicit initialization has retry=0 and bank length=0.
                stream(PHASE_INITIALIZATION, 0)
            } else {
                stream(PHASE_ACCEPTANCE, generation)
            },
        }
    }
}

impl LgaDraws for Draws {
    fn tournament_word(&mut self, _: usize, _: usize) -> u64 {
        self.selection.next_u64()
    }

    fn unit(&mut self, intent: LgaUnitDraw) -> f64 {
        match intent {
            LgaUnitDraw::CrossoverGate => self.selection.next_f64_unit(),
            LgaUnitDraw::SeedLocalSearch | LgaUnitDraw::ChildLocalSearch => {
                self.score.next_f64_unit()
            }
            _ => self.values.next_f64_unit(),
        }
    }

    fn gaussian_radius(&mut self, _: LgaGene, _: usize) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        (((self.values.next_u64() >> 11) as f64) + 0.5) * SCALE
    }
}

struct DeviceMath;

// CUDA's FP64 transcendental entry points are linked by the cuda-oxide
// builder. Host source tests use their platform's full-precision equivalents.
#[cfg(not(test))]
unsafe extern "C" {
    fn __nv_hypot(x: f64, y: f64) -> f64;
    fn __nv_log(x: f64) -> f64;
    fn __nv_cos(x: f64) -> f64;
    fn __nv_sin(x: f64) -> f64;
}

#[cfg(not(test))]
impl LgaMath for DeviceMath {
    #[inline(always)]
    fn sqrt(&self, x: f64) -> f64 {
        float::sqrt_rn_f64(x)
    }
    #[inline(always)]
    fn hypot(&self, x: f64, y: f64) -> f64 {
        unsafe { __nv_hypot(x, y) }
    }
    #[inline(always)]
    fn ln(&self, x: f64) -> f64 {
        unsafe { __nv_log(x) }
    }
    #[inline(always)]
    fn cos(&self, x: f64) -> f64 {
        unsafe { __nv_cos(x) }
    }
    #[inline(always)]
    fn sin(&self, x: f64) -> f64 {
        unsafe { __nv_sin(x) }
    }
}

#[cfg(test)]
impl LgaMath for DeviceMath {
    fn sqrt(&self, x: f64) -> f64 {
        x.sqrt()
    }
    fn hypot(&self, x: f64, y: f64) -> f64 {
        x.hypot(y)
    }
    fn ln(&self, x: f64) -> f64 {
        x.ln()
    }
    fn cos(&self, x: f64) -> f64 {
        x.cos()
    }
    fn sin(&self, x: f64) -> f64 {
        x.sin()
    }
}

fn root_pose(t: FdVec3F32, q: FdVec4F32) -> Option<LgaRootPose> {
    let translation = [t.x, t.y, t.z].map(f64::from);
    let orientation = [q.w, q.x, q.y, q.z].map(f64::from);
    let norm_squared: f64 = orientation.iter().map(|v| v * v).sum();
    if !translation.into_iter().all(f64::is_finite)
        || !(0.999_f64 * 0.999..=1.001_f64 * 1.001).contains(&norm_squared)
    {
        return None;
    }
    Some(LgaRootPose {
        translation,
        orientation,
    })
}

fn narrow_root(root: LgaRootPose) -> Option<(FdVec3F32, FdVec4F32)> {
    let [x, y, z] = root.translation.map(|v| v as f32);
    let [w, qx, qy, qz] = root.orientation.map(|v| v as f32);
    let t = FdVec3F32 { x, y, z, _pad: 0.0 };
    let q = FdVec4F32 {
        w,
        x: qx,
        y: qy,
        z: qz,
    };
    root_pose(t, q).map(|_| (t, q))
}

fn evaluation_kind(branch: ScoreBranch) -> EvaluationKind {
    match branch {
        ScoreBranch::LocalSearch => EvaluationKind::Local,
        ScoreBranch::ValueOnly => EvaluationKind::Value,
    }
}

struct Inputs {
    translations: *mut FdVec3F32,
    quaternions: *mut FdVec4F32,
    torsions: *mut f32,
    chain_ids: *mut u32,
    kinds: *mut EvaluationKind,
    torsion_count: usize,
}

impl Inputs {
    /// Validate the entire explicit cohort before making any branch draws.
    unsafe fn explicit(self, config: LgaPrepareConfigF64) -> Result<(), u32> {
        for row in 0..config.population_size as usize {
            let t = unsafe { self.translations.add(row).read() };
            let q = unsafe { self.quaternions.add(row).read() };
            if root_pose(t, q).is_none()
                || (0..self.torsion_count).any(|joint| {
                    !unsafe { self.torsions.add(row * self.torsion_count + joint).read() }
                        .is_finite()
                })
            {
                return Err(row as u32);
            }
        }
        if config.total_cap != 0 {
            for slot in 0..config.population_size {
                let mut draws = Draws::new(config, slot, 0);
                let kind = plan_seed_score(config.local_search_rate, &mut draws)
                    .map(evaluation_kind)
                    .map_err(|_| slot)?;
                unsafe {
                    self.chain_ids.add(slot as usize).write(slot);
                    self.kinds.add(slot as usize).write(kind);
                }
            }
        }
        Ok(())
    }

    unsafe fn child(
        &self,
        row: usize,
        slot: u32,
        generation: u64,
        config: LgaPrepareConfigF64,
        moves: LgaMoveConfig,
        parents: &ParentSnapshot,
        trial_torsions: &mut [f64],
    ) -> Result<(), u32> {
        let mut draws = Draws::new(config, slot, generation);
        let trial = plan_trial(
            parents.ranks.len(),
            moves,
            &mut draws,
            &DeviceMath,
            |left, right| parents.ranks[left].fitness_order(parents.ranks[right]),
            |parent| LgaPoseRef {
                root: parents.roots[parent],
                torsions: &parents.torsions
                    [parent * self.torsion_count..(parent + 1) * self.torsion_count],
            },
            trial_torsions,
        )
        .map_err(|_| row as u32)?;
        let (t, q) = narrow_root(trial.root).ok_or(row as u32)?;
        for (joint, &value) in trial_torsions.iter().enumerate() {
            let angle = value as f32;
            if !angle.is_finite() {
                return Err(row as u32);
            }
            unsafe {
                self.torsions
                    .add(row * self.torsion_count + joint)
                    .write(angle)
            };
        }
        unsafe {
            self.translations.add(row).write(t);
            self.quaternions.add(row).write(q);
            self.chain_ids.add(row).write(slot);
            self.kinds.add(row).write(evaluation_kind(trial.score));
        }
        Ok(())
    }
}

struct ParentSnapshot<'a> {
    ranks: &'a [LgaCandidate],
    roots: &'a [LgaRootPose],
    torsions: &'a [f64],
}

/// Prepare the entire logical cohort on one owner lane. Seed poses are
/// preloaded in solver order. Each later cohort uses the same immutable,
/// fitness-ordered snapshot before publication of any evaluation cap.
///
/// # Safety
/// Launch one 1D block with one thread on the task's owner stream. Wait for
/// prior settlement and population update before launching this stage, and
/// order geometry, local/value evaluation and settlement after it. Validate
/// all spans, CPU-compatible ABI layouts, alignment, context, and lifetimes
/// before enqueue. Writable buffers must be disjoint from each other and all
/// inputs. A resident pose buffer may share the corresponding input pose
/// buffer after its last other consumer. Prepare copies all live parent poses
/// before it can overwrite any input pose row.
///
/// `state`, `config`, `previous`, and `receipt` each hold one record. Initialize
/// `state` and `previous` to zero, then launch generation zero exactly once.
/// Inputs for generation zero contain exactly `config.population_size` ordered
/// explicit seeds. The first valid call initializes opaque 72-byte,
/// 8-aligned `work_storage`. A fresh failure leaves that storage uninitialized.
/// For a later generation, `state.generation` is the previous completed index
/// and `state.population_len` live entries of `population` index checked
/// `resident_rows`-row pose buffers. See `LgaCandidate` for row ownership.
///
/// Solver translation, quaternion, cap, chain-ID and receipt arrays hold
/// `round_rows` records. The strided FP32 torsion spans cover their respective
/// pose rows times `torsions`. `slots_storage` holds `round_rows` 48-byte,
/// 8-aligned slots. The same canonical `combined_caps`, `kinds` and slots
/// reach settlement. Pass `local_caps` to the local solver, and pass
/// `combined_caps` and `kinds` to the value scorer. Neither route may evaluate
/// when its assigned cap is zero. Output slot IDs are absolute CPU slots.
///
/// Snapshot ranks and roots hold up to `config.population_size` entries.
/// Snapshot torsions hold `config.population_size * torsions` FP64 values and
/// trial torsions hold a single FP64 row of `torsions` values. Empty torsion
/// spans are allowed. All scratch buffers remain live through their consumers.
/// On failure both cap arrays stay zero, receipts stay poisoned, and there
/// is no reservation. A failed invocation can write a prefix of proposal
/// scratch. A success with no batch does not admit any computation.
#[cfg_attr(not(test), kernel)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_population_lga_prepare_generation_f32(
    population: *const LgaCandidate,
    resident_trans: *const FdVec3F32,
    resident_quat: *const FdVec4F32,
    resident_torsions: *const f32,
    state: *const LgaPreparePopulation,
    config: *const LgaPrepareConfigF64,
    previous: *const CsaSettleReceipt,
    work_storage: *mut u64,
    slots_storage: *mut u64,
    kinds: *mut u8,
    snapshot_ranks: *mut LgaCandidate,
    snapshot_roots: *mut LgaRootPose,
    snapshot_torsions: *mut f64,
    trial_torsions: *mut f64,
    in_trans: *mut FdVec3F32,
    in_quat: *mut FdVec4F32,
    in_torsions: *mut f32,
    combined_caps: *mut u32,
    local_caps: *mut u32,
    chain_ids: *mut u32,
    solver_summary: *mut FdLocalOptSummaryF32,
    value_receipts: *mut LgaValueReceiptF32,
    receipt: *mut LgaPrepareReceipt,
    round_rows: u32,
    resident_rows: u32,
    torsions: u32,
    generation: u64,
) {
    #[cfg(not(test))]
    if thread::index_1d().get() != 0 {
        return;
    }

    let mut result = LgaPrepareReceipt {
        failed_row: u32::MAX,
        ..LgaPrepareReceipt::default()
    };
    unsafe {
        for row in 0..round_rows as usize {
            combined_caps.add(row).write(0);
            local_caps.add(row).write(0);
            solver_summary.add(row).write(FdLocalOptSummaryF32 {
                status: FD_LGA_UNWRITTEN_SUMMARY,
                ..FdLocalOptSummaryF32::default()
            });
            value_receipts.add(row).write(LgaValueReceiptF32 {
                status: FD_LGA_UNWRITTEN_SUMMARY,
                ..LgaValueReceiptF32::default()
            });
        }
    }

    let config = unsafe { config.read() };
    let state = unsafe { state.read() };
    let previous = unsafe { previous.read() };
    let owner = WorkOwner {
        task_id: config.task_id,
        attempt_id: config.attempt_id,
    };
    let work = work_storage.cast::<PopulationWork>();

    let gate_ok = if generation == 0 {
        state == LgaPreparePopulation::default() && previous == CsaSettleReceipt::default()
    } else {
        state.status == 0
            && state.generation.checked_add(1) == Some(generation)
            && previous.status == 0
            && previous.ready == 1
            && previous.indeterminate == 0
            && previous.unresolved == 0
            && previous.task_id == owner.task_id
            && previous.attempt_id == owner.attempt_id
            && unsafe { (*work).check_admission(owner, previous.batch_id) }.is_ok()
    };
    if !gate_ok {
        result.status = FD_LGA_PREPARE_ADMISSION_FAILED;
        unsafe { receipt.write(result) };
        return;
    }

    let Some(moves) = config.moves() else {
        result.status = FD_LGA_PREPARE_INVALID_CONFIG;
        unsafe { receipt.write(result) };
        return;
    };
    let elites = cmp::min(config.elite_count, state.population_len);
    let planned = config.population_size - elites;
    if state.population_len > config.population_size
        || planned > round_rows
        || round_rows.checked_mul(torsions).is_none()
        || resident_rows.checked_mul(torsions).is_none()
        || config.population_size.checked_mul(torsions).is_none()
    {
        result.status = FD_LGA_PREPARE_INVALID_SHAPE;
        unsafe { receipt.write(result) };
        return;
    }

    let kinds = kinds.cast::<EvaluationKind>();
    let inputs = Inputs {
        translations: in_trans,
        quaternions: in_quat,
        torsions: in_torsions,
        chain_ids,
        kinds,
        torsion_count: torsions as usize,
    };

    if generation == 0 {
        if let Err(row) = unsafe { inputs.explicit(config) } {
            result.status = FD_LGA_PREPARE_INVALID_PROPOSAL;
            result.failed_row = row;
            unsafe { receipt.write(result) };
            return;
        }
        unsafe { work.write(PopulationWork::new(owner, config.total_cap)) };
    } else {
        if state.population_len == 0 || unsafe { (*work).snapshot().remaining == 0 } {
            unsafe { receipt.write(result) };
            return;
        }

        let len = state.population_len as usize;
        let joints = torsions as usize;
        unsafe { ptr::copy_nonoverlapping(population, snapshot_ranks, len) };
        let ranks = unsafe { slice::from_raw_parts_mut(snapshot_ranks, len) };
        if ranks.iter().any(|rank| {
            !rank.scored.feasible
                || rank.scored.row >= resident_rows
                || rank.slot >= config.population_size as usize
                || rank.generation as u64 >= generation
        }) || order_population(ranks).is_err()
        {
            result.status = FD_LGA_PREPARE_INVALID_POPULATION;
            unsafe { receipt.write(result) };
            return;
        }

        for (index, rank) in ranks.iter().enumerate() {
            let source = rank.scored.row as usize;
            let t = unsafe { resident_trans.add(source).read() };
            let q = unsafe { resident_quat.add(source).read() };
            let Some(root) = root_pose(t, q) else {
                result.status = FD_LGA_PREPARE_INVALID_POPULATION;
                unsafe { receipt.write(result) };
                return;
            };
            unsafe { snapshot_roots.add(index).write(root) };
            for joint in 0..joints {
                let value = unsafe { resident_torsions.add(source * joints + joint).read() };
                if !value.is_finite() {
                    result.status = FD_LGA_PREPARE_INVALID_POPULATION;
                    unsafe { receipt.write(result) };
                    return;
                }
                unsafe {
                    snapshot_torsions
                        .add(index * joints + joint)
                        .write(f64::from(value))
                };
            }
        }

        let parents = ParentSnapshot {
            ranks,
            roots: unsafe { slice::from_raw_parts(snapshot_roots, len) },
            torsions: if joints == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(snapshot_torsions, len * joints) }
            },
        };
        let trial_torsions = if joints == 0 {
            &mut []
        } else {
            for joint in 0..joints {
                unsafe { trial_torsions.add(joint).write(0.0) };
            }
            unsafe { slice::from_raw_parts_mut(trial_torsions, joints) }
        };
        for row in 0..planned as usize {
            let slot = elites + row as u32;
            if let Err(row) = unsafe {
                inputs.child(
                    row,
                    slot,
                    generation,
                    config,
                    moves,
                    &parents,
                    trial_torsions,
                )
            } {
                result.status = FD_LGA_PREPARE_INVALID_PROPOSAL;
                result.failed_row = row;
                unsafe { receipt.write(result) };
                return;
            }
        }
    }

    let work = unsafe { &mut *work };
    if work.snapshot().remaining == 0 {
        unsafe { receipt.write(result) };
        return;
    }
    let slots = slots_storage.cast::<WorkSlot>();
    for row in 0..planned as usize {
        unsafe { slots.add(row).write(WorkSlot::EMPTY) };
    }
    let slots = unsafe { slice::from_raw_parts_mut(slots, planned as usize) };
    let kinds = unsafe { slice::from_raw_parts(kinds, planned as usize) };
    let Ok(batch_id) = work.reserve_batch(u64::from(config.local_cap), kinds, slots) else {
        result.status = FD_LGA_PREPARE_ADMISSION_FAILED;
        unsafe { receipt.write(result) };
        return;
    };

    result.planned = planned;
    result.batch_id = batch_id;
    for (row, (slot, &kind)) in slots.iter().zip(kinds).enumerate() {
        let cap = slot.budget() as u32;
        unsafe {
            combined_caps.add(row).write(cap);
            if kind == EvaluationKind::Local {
                local_caps.add(row).write(cap);
            }
        }
        result.admitted += u32::from(cap != 0);
    }
    unsafe { receipt.write(result) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::population_lga_update::LgaScoredRow;
    use crate::population_work::{EvaluationWork, WorkReceipt};
    use std::vec::Vec;

    const ROWS: usize = 4;
    const OWNER: WorkOwner = WorkOwner {
        task_id: 41,
        attempt_id: 6,
    };
    const IDENTITY: FdVec4F32 = FdVec4F32 {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    const SCRATCH_ROOT: LgaRootPose = LgaRootPose {
        translation: [99.0; 3],
        orientation: [99.0; 4],
    };

    fn position(value: f32) -> FdVec3F32 {
        FdVec3F32 {
            x: value,
            y: 0.0,
            z: 0.0,
            _pad: 0.0,
        }
    }

    struct Cohort {
        config: LgaPrepareConfigF64,
        work: PopulationWork,
        state: LgaPreparePopulation,
        previous: CsaSettleReceipt,
        slots: [WorkSlot; ROWS],
        population: [LgaCandidate; ROWS],
        ranks: [LgaCandidate; ROWS],
        roots: [LgaRootPose; ROWS],
        snapshot_torsions: [f64; ROWS],
        trial_torsions: [f64; 1],
        trans: [FdVec3F32; ROWS],
        quats: [FdVec4F32; ROWS],
        torsions: [f32; ROWS],
        kinds: [u8; ROWS],
        combined: [u32; ROWS],
        local: [u32; ROWS],
        ids: [u32; ROWS],
        local_receipts: [FdLocalOptSummaryF32; ROWS],
        value_receipts: [LgaValueReceiptF32; ROWS],
        receipt: LgaPrepareReceipt,
    }

    impl Cohort {
        fn new() -> Self {
            Self {
                config: LgaPrepareConfigF64 {
                    seed: 1,
                    ligand_identity_hash: 43,
                    task_id: OWNER.task_id,
                    attempt_id: OWNER.attempt_id,
                    total_cap: 4,
                    crossover_rate: 0.0,
                    mutation_rate: 0.0,
                    local_search_rate: 0.25,
                    translation_sigma_angstrom: 1.0,
                    rotation_sigma_rad: 0.5,
                    torsion_sigma_rad: 0.8,
                    population_size: ROWS as u32,
                    elite_count: 1,
                    tournament_size: 3,
                    local_cap: 3,
                },
                work: PopulationWork::new(OWNER, 99),
                state: LgaPreparePopulation::default(),
                previous: CsaSettleReceipt::default(),
                slots: core::array::from_fn(|_| WorkSlot::EMPTY),
                population: [LgaCandidate::default(); ROWS],
                ranks: [LgaCandidate::default(); ROWS],
                roots: [SCRATCH_ROOT; ROWS],
                snapshot_torsions: [99.0; ROWS],
                trial_torsions: [99.0; 1],
                trans: [position(0.0), position(1.0), position(2.0), position(3.0)],
                quats: [IDENTITY; ROWS],
                torsions: [0.0, 1.0, 2.0, 3.0],
                kinds: [u8::MAX; ROWS],
                combined: [83; ROWS],
                local: [83; ROWS],
                ids: [u32::MAX; ROWS],
                local_receipts: [FdLocalOptSummaryF32 {
                    status: 11,
                    evaluations: 20,
                    ..FdLocalOptSummaryF32::default()
                }; ROWS],
                value_receipts: [LgaValueReceiptF32 {
                    status: 11,
                    evaluations: 20,
                    ..LgaValueReceiptF32::default()
                }; ROWS],
                receipt: LgaPrepareReceipt::default(),
            }
        }

        fn start_generation(&mut self) {
            self.work = PopulationWork::new(OWNER, self.config.total_cap);
            // Simulate exact settlement for an initial value-only attempt.
            let batch_id = self
                .work
                .reserve_batch(3, &[EvaluationKind::Value], &mut self.slots[..1])
                .unwrap();
            self.work
                .settle(
                    self.slots[0].route(),
                    &mut self.slots[..1],
                    WorkReceipt::Complete(
                        EvaluationKind::Value,
                        EvaluationWork {
                            energy_only_evaluations: 1,
                            ..EvaluationWork::default()
                        },
                    ),
                )
                .unwrap();
            self.work.finish_batch(batch_id).unwrap();
            self.previous = CsaSettleReceipt {
                task_id: OWNER.task_id,
                attempt_id: OWNER.attempt_id,
                batch_id,
                energy_only_evaluations: 1,
                remaining: self.config.total_cap - 1,
                ready: 1,
                ..CsaSettleReceipt::default()
            };
            self.state.population_len = 3;
            for (row, (slot, objective)) in [(2, 3.0), (1, -4.0), (0, 3.0)].into_iter().enumerate()
            {
                self.population[row] = LgaCandidate {
                    scored: LgaScoredRow {
                        row: row as u32,
                        objective,
                        feasible: true,
                    },
                    slot,
                    generation: 0,
                    id: row as u64 + 1,
                };
            }
        }

        fn prepare(&mut self, generation: u64) {
            // Deliberately alias in/out pose storage to exercise the snapshot.
            let trans = self.trans.as_mut_ptr();
            let quats = self.quats.as_mut_ptr();
            let torsions = self.torsions.as_mut_ptr();
            unsafe {
                fd_population_lga_prepare_generation_f32(
                    self.population.as_ptr(),
                    trans,
                    quats,
                    torsions,
                    &self.state,
                    &self.config,
                    &self.previous,
                    ptr::addr_of_mut!(self.work).cast(),
                    self.slots.as_mut_ptr().cast(),
                    self.kinds.as_mut_ptr(),
                    self.ranks.as_mut_ptr(),
                    self.roots.as_mut_ptr(),
                    self.snapshot_torsions.as_mut_ptr(),
                    self.trial_torsions.as_mut_ptr(),
                    trans,
                    quats,
                    torsions,
                    self.combined.as_mut_ptr(),
                    self.local.as_mut_ptr(),
                    self.ids.as_mut_ptr(),
                    self.local_receipts.as_mut_ptr(),
                    self.value_receipts.as_mut_ptr(),
                    &mut self.receipt,
                    ROWS as u32,
                    ROWS as u32,
                    1,
                    generation,
                )
            };
        }

        fn assert_poisoned(&self) {
            assert!(
                self.local_receipts
                    .iter()
                    .all(|row| { row.status == FD_LGA_UNWRITTEN_SUMMARY && row.evaluations == 0 })
            );
            assert!(
                self.value_receipts
                    .iter()
                    .all(|row| { row.status == FD_LGA_UNWRITTEN_SUMMARY && row.evaluations == 0 })
            );
        }

        fn assert_no_admission(&self, status: u32) {
            assert_eq!(self.receipt.status, status);
            assert_eq!(
                (
                    self.receipt.planned,
                    self.receipt.admitted,
                    self.receipt.batch_id
                ),
                (0, 0, 0)
            );
            assert_eq!(self.combined, [0; ROWS]);
            assert_eq!(self.local, [0; ROWS]);
            self.assert_poisoned();
        }

        fn assert_routing(
            &self,
            num_rows: usize,
            generation: u64,
            first_slot: u32,
            available: u64,
        ) {
            let mut remaining = available as u32;
            for row in 0..num_rows {
                let slot = first_slot + row as u32;
                let phase = if generation == 0 {
                    PHASE_INITIALIZATION
                } else {
                    PHASE_ACCEPTANCE
                };
                let draw = PopulationRng::derive(
                    self.config.seed,
                    self.config.ligand_identity_hash ^ LGA_STREAM_DOMAIN,
                    u64::from(slot),
                    phase,
                    generation,
                    0,
                )
                .next_f64_unit();
                let local = draw < self.config.local_search_rate;
                let budget = remaining.min(if local { self.config.local_cap } else { 1 });
                remaining -= budget;
                assert_eq!(self.ids[row], slot);
                assert_eq!(
                    self.kinds[row],
                    if local {
                        FD_LGA_LOCAL_KIND
                    } else {
                        FD_LGA_VALUE_KIND
                    }
                );
                assert_eq!(self.combined[row], budget);
                assert_eq!(self.local[row], if local { budget } else { 0 });
                assert_eq!(self.slots[row].budget(), u64::from(budget));
                let route = self.slots[row].route();
                assert_eq!(
                    (route.owner, route.slot_index, route.batch_id),
                    (OWNER, row, self.receipt.batch_id)
                );
            }
            assert_eq!(
                self.receipt.admitted as usize,
                self.combined.iter().filter(|&&budget| budget != 0).count()
            );
            self.assert_poisoned();
        }
    }

    #[test]
    fn explicit_seeds_preserve_poses_and_admit_mixed_prefix() {
        let mut cohort = Cohort::new();
        // Choose a mix deterministic under the initialization stream.
        cohort.config.seed = (1..1000)
            .find(|&seed| {
                (0..ROWS)
                    .map(|slot| {
                        PopulationRng::derive(
                            seed,
                            cohort.config.ligand_identity_hash ^ LGA_STREAM_DOMAIN,
                            slot as u64,
                            PHASE_INITIALIZATION,
                            0,
                            0,
                        )
                        .next_f64_unit()
                            < 0.25
                    })
                    .eq([false, true, false, true])
            })
            .unwrap();
        let old = (cohort.trans, cohort.quats, cohort.torsions);
        cohort.prepare(0);
        assert_eq!(cohort.receipt.status, 0);
        assert_eq!(
            (cohort.receipt.planned, cohort.receipt.batch_id),
            (ROWS as u32, 1)
        );
        assert!(cohort.local.iter().any(|&cap| cap != 0));
        assert!(
            cohort
                .combined
                .iter()
                .zip(cohort.local)
                .any(|(&all, local)| all > local)
        );
        assert!(cohort.receipt.admitted < ROWS as u32);
        assert_eq!((cohort.trans, cohort.quats, cohort.torsions), old);
        cohort.assert_routing(ROWS, 0, 0, cohort.config.total_cap);
    }

    #[test]
    fn invalid_late_explicit_seed_keeps_ledger_and_logical_slots_untouched() {
        let mut cohort = Cohort::new();
        cohort.torsions[ROWS - 1] = f32::NAN;
        let before = cohort.work.snapshot();
        cohort.prepare(0);
        cohort.assert_no_admission(FD_LGA_PREPARE_INVALID_PROPOSAL);
        assert_eq!(cohort.receipt.failed_row, ROWS as u32 - 1);
        assert_eq!(cohort.work.snapshot(), before);
        assert_eq!(cohort.ids, [u32::MAX; ROWS]);
        assert_eq!(cohort.kinds, [u8::MAX; ROWS]);
    }

    #[test]
    fn generation_draws_use_sorted_immutable_parents_and_absolute_child_slots() {
        let mut cohort = Cohort::new();
        cohort.start_generation();
        let old_trans = cohort.trans;
        let old_torsions = cohort.torsions;
        cohort.prepare(1);
        assert_eq!(
            (
                cohort.receipt.status,
                cohort.receipt.planned,
                cohort.receipt.batch_id
            ),
            (0, 3, 2)
        );
        assert_eq!(
            cohort.ranks[..3]
                .iter()
                .map(|rank| rank.scored.row)
                .collect::<Vec<_>>(),
            [1, 2, 0]
        );
        assert_eq!(cohort.snapshot_torsions[..3], [1.0, 2.0, 0.0]);
        for (row, slot) in (1..4).enumerate() {
            let mut selection = PopulationRng::derive(
                cohort.config.seed,
                cohort.config.ligand_identity_hash ^ LGA_STREAM_DOMAIN,
                slot,
                PHASE_MOVE_SELECTION,
                1,
                0,
            );
            let winner = (0..3)
                .map(|_| (selection.next_u64() % 3) as usize)
                .min()
                .unwrap();
            let parent = [1, 2, 0][winner];
            assert_eq!(cohort.trans[row], old_trans[parent]);
            assert_eq!(cohort.torsions[row], old_torsions[parent]);
        }
        assert_eq!(cohort.ids[3], u32::MAX);
        assert_eq!(cohort.combined[3], 0);
        cohort.assert_routing(3, 1, 1, cohort.config.total_cap - 1);
    }

    #[test]
    fn inherited_f32_torsion_on_the_periodic_cut_keeps_its_bits() {
        let mut cohort = Cohort::new();
        cohort.start_generation();
        cohort.torsions = [-core::f32::consts::PI; ROWS];
        cohort.prepare(1);
        assert_eq!(cohort.receipt.status, 0);
        assert!(
            cohort.torsions[..3]
                .iter()
                .all(|value| { value.to_bits() == (-core::f32::consts::PI).to_bits() })
        );
    }

    #[test]
    fn poison_and_inflight_ledger_reject_before_any_parent_snapshot() {
        for case in 0..3 {
            let mut cohort = Cohort::new();
            cohort.start_generation();
            match case {
                0 => cohort.previous.status = 15,
                1 => cohort.previous.batch_id = 7,
                _ => {
                    let batch = cohort
                        .work
                        .reserve_batch(3, &[EvaluationKind::Value], &mut cohort.slots[..1])
                        .unwrap();
                    cohort
                        .work
                        .settle(
                            cohort.slots[0].route(),
                            &mut cohort.slots[..1],
                            WorkReceipt::Complete(EvaluationKind::Value, EvaluationWork::default()),
                        )
                        .unwrap();
                    // Even after all receipts arrive the live batch must be finished.
                    assert!(!cohort.work.snapshot().indeterminate);
                    cohort.previous.batch_id = batch;
                }
            }
            let before = cohort.work.snapshot();
            let positions = cohort.trans;
            cohort.prepare(1);
            cohort.assert_no_admission(FD_LGA_PREPARE_ADMISSION_FAILED);
            assert_eq!(cohort.work.snapshot(), before);
            assert_eq!(cohort.trans, positions);
            assert_eq!(cohort.ids, [u32::MAX; ROWS]);
            assert_eq!(cohort.snapshot_torsions, [99.0; ROWS]);
            assert!(
                cohort
                    .roots
                    .iter()
                    .all(|root| root.translation == SCRATCH_ROOT.translation)
            );
            assert_eq!(cohort.ranks, [LgaCandidate::default(); ROWS]);
        }
    }

    #[test]
    fn zero_effort_seed_still_validates_and_initializes_the_ledger() {
        let mut cohort = Cohort::new();
        cohort.config.total_cap = 0;
        cohort.prepare(0);
        cohort.assert_no_admission(0);
        assert_eq!(cohort.work.snapshot().remaining, 0);
        assert_eq!(cohort.ids, [u32::MAX; ROWS]);
    }
}
