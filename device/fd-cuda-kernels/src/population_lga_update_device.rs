//! Device publication of an attested, geometry-classified LGA cohort.

use core::{mem, ptr, slice};

#[cfg(not(test))]
use cuda_device::{float, kernel, thread};

use crate::abi::{FdLocalOptSummaryF32, FdVec3F32, FdVec4F32};
#[cfg(not(test))]
use crate::population_lga_prepare::{LgaPrepareConfigF64, LgaPreparePopulation, LgaPrepareReceipt};
#[cfg(not(test))]
use crate::population_settle::CsaSettleReceipt;

use crate::population_lga_update::replace_generation;
use crate::population_lga_update::{
    LgaArchivePolicy, LgaCandidate, LgaGeneration, LgaScoredRow, LgaSearchRecords, LgaUpdateError,
};

pub const FD_LGA_UPDATE_INVALID_SHAPE: u32 = 1;
pub const FD_LGA_UPDATE_INVALID_ROUTE: u32 = 2;
pub const FD_LGA_UPDATE_UNSETTLED_WORK: u32 = 3;
pub const FD_LGA_UPDATE_INVALID_ROW: u32 = 4;
pub const FD_LGA_UPDATE_ID_OVERFLOW: u32 = 5;
pub const FD_LGA_UPDATE_INVALID_DISTANCE: u32 = 6;
pub const FD_LGA_UPDATE_INVALID_RANK: u32 = 7;

/// The same row indexes both retained pose and retained heavy coordinates.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LgaPayloadRef(pub u32);

/// Host-readable metadata. Candidate ID zero encodes an absent best.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LgaCandidateRef {
    pub candidate_id: u64,
    pub generation: u64,
    pub objective: f64,
    pub payload: LgaPayloadRef,
    pub chain_id: u32,
    pub feasible: u32,
    pub reserved: u32,
}

impl LgaCandidateRef {
    fn from_rank(rank: LgaCandidate) -> Self {
        Self {
            candidate_id: rank.id,
            generation: rank.generation as u64,
            objective: rank.scored.objective,
            payload: LgaPayloadRef(rank.scored.row),
            chain_id: rank.slot as u32,
            feasible: u32::from(rank.scored.feasible),
            reserved: 0,
        }
    }

    fn rank(self) -> Option<LgaCandidate> {
        if self.candidate_id == 0 || self.feasible > 1 || self.reserved != 0 {
            return None;
        }
        Some(LgaCandidate {
            scored: LgaScoredRow {
                row: self.payload.0,
                objective: self.objective,
                feasible: self.feasible != 0,
            },
            slot: self.chain_id as usize,
            generation: self.generation.try_into().ok()?,
            id: self.candidate_id,
        })
    }
}

/// Completion gate for the exact classified batch and logical generation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LgaUpdateAttestation {
    pub task_id: u64,
    pub attempt_id: u64,
    pub batch_id: u64,
    pub generation: u64,
    pub admitted: u32,
    pub status: u32,
    pub ready: u32,
    pub reserved: u32,
}

impl LgaUpdateAttestation {
    fn attests(self, cohort: Cohort) -> bool {
        self.status == 0
            && self.ready == 1
            && self.reserved == 0
            && self.task_id == cohort.task_id
            && self.attempt_id == cohort.attempt_id
            && self.batch_id == cohort.batch_id
            && self.generation == cohort.generation
            && self.admitted == cohort.admitted
    }
}

/// Classified replay row. Eligibility 0 is rejected, 1 is feasible, and 2 is
/// an eligible score outside the feasible box. Eligible rows supply a finite
/// objective and the complete corresponding replay payload.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LgaUpdateChild {
    pub objective: f64,
    pub payload_row: u32,
    pub chain_id: u32,
    pub kind: u32,
    pub eligible: u32,
}

impl LgaUpdateChild {
    fn classification(self, source: u32, chain: u32) -> Result<Option<bool>, u32> {
        if self.payload_row != source || self.chain_id != chain || self.kind > 1 {
            return Err(FD_LGA_UPDATE_INVALID_ROW);
        }
        match self.eligible {
            0 => Ok(None),
            1 | 2 if self.objective.is_finite() => Ok(Some(self.eligible == 1)),
            _ => Err(FD_LGA_UPDATE_INVALID_ROW),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LgaUpdateConfig {
    pub archive_capacity: u32,
    pub payload_capacity: u32,
    pub heavy_atom_count: u32,
    pub torsion_count: u32,
    pub energy_window_enabled: u32,
    pub reserved: u32,
    pub rmsd_cutoff: f64,
    pub energy_window: f64,
}

impl LgaUpdateConfig {
    fn policy(self) -> Result<LgaArchivePolicy, u32> {
        if self.reserved != 0 {
            return Err(FD_LGA_UPDATE_INVALID_SHAPE);
        }
        let energy_window = match self.energy_window_enabled {
            0 => None,
            1 => Some(self.energy_window),
            _ => return Err(FD_LGA_UPDATE_INVALID_SHAPE),
        };
        Ok(LgaArchivePolicy {
            rmsd_cutoff: self.rmsd_cutoff,
            energy_window,
        })
    }
}

/// Scoring and geometry provenance that follows a retained payload.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LgaAcceptedDetails {
    pub summary: FdLocalOptSummaryF32,
    pub box_violation: f64,
    pub kind: u32,
    pub reserved: u32,
}

impl LgaAcceptedDetails {
    fn matches(self, child: LgaUpdateChild) -> bool {
        self.kind == child.kind
            && self.reserved == 0
            && self.box_violation.is_finite()
            && self.box_violation >= 0.0
            && f64::from(self.summary.total_energy) == child.objective
            && [
                self.summary.inter_energy,
                self.summary.intra_energy,
                self.summary.box_penalty,
            ]
            .iter()
            .all(|term| term.is_finite())
    }
}

/// Persistent update receipt. Initialize to zero for a fresh explicit cohort.
/// On error, status is sticky and the previously published ranks, best and
/// counts keep their meaning. Evaluation work remains in settlement's ledger.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LgaUpdateReceipt {
    pub task_id: u64,
    pub attempt_id: u64,
    pub batch_id: u64,
    pub generation: u64,
    pub next_candidate_id: u64,
    pub best: LgaCandidateRef,
    pub population_len: u32,
    pub archive_len: u32,
    /// The cohort prefix admitted to evaluation, including failures.
    pub admitted: u32,
    /// Eligible scores in the cohort, including infeasible outcomes.
    pub scored: u32,
    pub feasible: u32,
    pub status: u32,
    pub ready: u32,
    pub reserved: u32,
}

const _: () = {
    assert!(mem::size_of::<LgaPayloadRef>() == 4);
    assert!(mem::size_of::<LgaCandidateRef>() == 40);
    assert!(mem::align_of::<LgaCandidateRef>() == 8);
    assert!(mem::offset_of!(LgaCandidateRef, payload) == 24);
    assert!(mem::size_of::<LgaUpdateChild>() == 24);
    assert!(mem::align_of::<LgaUpdateChild>() == 8);
    assert!(mem::size_of::<LgaUpdateAttestation>() == 48);
    assert!(mem::offset_of!(LgaUpdateAttestation, admitted) == 32);
    assert!(mem::size_of::<LgaUpdateConfig>() == 40);
    assert!(mem::offset_of!(LgaUpdateConfig, rmsd_cutoff) == 24);
    assert!(mem::size_of::<LgaAcceptedDetails>() == 56);
    assert!(mem::align_of::<LgaAcceptedDetails>() == 8);
    assert!(mem::offset_of!(LgaAcceptedDetails, box_violation) == 40);
    assert!(mem::offset_of!(LgaAcceptedDetails, kind) == 48);
    assert!(mem::size_of::<LgaUpdateReceipt>() == 112);
    assert!(mem::offset_of!(LgaUpdateReceipt, best) == 40);
    assert!(mem::offset_of!(LgaUpdateReceipt, status) == 100);
};

const WORDS_PER_RANK: usize = 5;
const _: () = {
    assert!(mem::size_of::<LgaCandidate>() == WORDS_PER_RANK * mem::size_of::<u64>());
    assert!(mem::align_of::<LgaCandidate>() == mem::align_of::<u64>());
    assert!(mem::size_of::<Option<LgaScoredRow>>() <= mem::size_of::<LgaCandidate>());
    assert!(mem::align_of::<Option<LgaScoredRow>>() <= mem::align_of::<u64>());
};

#[derive(Clone, Copy, Debug)]
struct ScratchLayout {
    next: usize,
    archive: usize,
    prune: usize,
    live: usize,
    words: usize,
}

impl ScratchLayout {
    fn new(
        population_capacity: usize,
        archive_capacity: usize,
        payload_capacity: usize,
    ) -> Option<Self> {
        let next = population_capacity.checked_mul(WORDS_PER_RANK)?;
        let archive = next.checked_mul(2)?;
        let prune = archive.checked_add(archive_capacity.checked_mul(WORDS_PER_RANK)?)?;
        let live = prune.checked_add(
            archive_capacity
                .checked_add(1)?
                .checked_mul(WORDS_PER_RANK)?,
        )?;
        let words = live.checked_add(payload_capacity.div_ceil(mem::size_of::<u64>()))?;
        (words <= isize::MAX as usize / mem::size_of::<u64>()).then_some(Self {
            next,
            archive,
            prune,
            live,
            words,
        })
    }
}

/// Number of aligned u64 scratch words for one generation.
pub fn lga_update_scratch_words(
    population_capacity: u32,
    archive_capacity: u32,
    payload_capacity: u32,
) -> Option<usize> {
    ScratchLayout::new(
        population_capacity as usize,
        archive_capacity as usize,
        payload_capacity as usize,
    )
    .map(|x| x.words)
}

struct UpdateScratch<'a> {
    children: &'a mut [Option<LgaScoredRow>],
    next: &'a mut [LgaCandidate],
    archive: &'a mut [LgaCandidate],
    prune: &'a mut [LgaCandidate],
}

impl<'a> UpdateScratch<'a> {
    /// Caller owns disjoint aligned scratch through the kernel.
    unsafe fn new(
        words: *mut u64,
        layout: ScratchLayout,
        population_capacity: usize,
        archive_capacity: usize,
        payload_capacity: usize,
    ) -> (Self, &'a mut [u8]) {
        unsafe fn initialize<'a, T: Copy>(ptr: *mut T, n: usize, value: T) -> &'a mut [T] {
            for i in 0..n {
                unsafe { ptr.add(i).write(value) };
            }
            unsafe { slice::from_raw_parts_mut(ptr, n) }
        }
        let empty = LgaCandidate::default();
        let scratch = Self {
            children: unsafe { initialize(words.cast(), population_capacity, None) },
            next: unsafe { initialize(words.add(layout.next).cast(), population_capacity, empty) },
            archive: unsafe {
                initialize(words.add(layout.archive).cast(), archive_capacity, empty)
            },
            prune: unsafe {
                initialize(words.add(layout.prune).cast(), archive_capacity + 1, empty)
            },
        };
        let live = unsafe { initialize(words.add(layout.live).cast(), payload_capacity, 0) };
        (scratch, live)
    }
}

#[derive(Clone, Copy)]
struct Cohort {
    task_id: u64,
    attempt_id: u64,
    batch_id: u64,
    generation: u64,
    admitted: u32,
    population_capacity: u32,
    elite_count: u32,
}

#[derive(Clone, Copy)]
struct ClassifiedRow {
    chain_id: u32,
    score: Option<LgaScoredRow>,
}

fn rank_error(e: LgaUpdateError) -> u32 {
    match e {
        LgaUpdateError::CandidateIdOverflow => FD_LGA_UPDATE_ID_OVERFLOW,
        LgaUpdateError::Distance => FD_LGA_UPDATE_INVALID_DISTANCE,
        _ => FD_LGA_UPDATE_INVALID_RANK,
    }
}

fn candidate_context(
    rank: LgaCandidate,
    config: LgaUpdateConfig,
    population_capacity: u32,
    generation: u64,
    next_id: u64,
) -> bool {
    rank.id > 0
        && rank.id < next_id
        && (rank.generation as u64) < generation
        && rank.slot < population_capacity as usize
        && rank.scored.objective.is_finite()
        && rank.scored.row < config.payload_capacity
}

#[allow(
    clippy::too_many_arguments,
    reason = "separate cohort metadata, scratch and device-access callbacks"
)]
fn apply_cohort(
    config: LgaUpdateConfig,
    cohort: Cohort,
    parents: &[LgaCandidate],
    archive: &[LgaCandidateRef],
    previous: LgaUpdateReceipt,
    scratch: &mut UpdateScratch<'_>,
    mut read_row: impl FnMut(usize) -> Result<ClassifiedRow, u32>,
    mut direct_rmsd: impl FnMut(u32, u32) -> Option<f64>,
) -> Result<LgaUpdateReceipt, u32> {
    let generation = usize::try_from(cohort.generation).map_err(|_| FD_LGA_UPDATE_INVALID_ROUTE)?;
    let seed = generation == 0;
    let next_id = if seed { 1 } else { previous.next_candidate_id };
    let best = if previous.best.candidate_id == 0 {
        if previous.best != LgaCandidateRef::default() {
            return Err(FD_LGA_UPDATE_INVALID_RANK);
        }
        None
    } else {
        Some(previous.best.rank().ok_or(FD_LGA_UPDATE_INVALID_RANK)?)
    };
    if seed {
        if previous.batch_id != 0 || !parents.is_empty() || !archive.is_empty() || best.is_some() {
            return Err(FD_LGA_UPDATE_INVALID_ROUTE);
        }
    } else if previous.ready != 1
        || previous.task_id != cohort.task_id
        || previous.attempt_id != cohort.attempt_id
        || previous.batch_id >= cohort.batch_id
        || previous.generation.checked_add(1) != Some(cohort.generation)
        || previous.population_len as usize != parents.len()
        || previous.archive_len as usize != archive.len()
        || parents.is_empty()
        || best.is_none()
        || !parents.iter().all(|&rank| {
            candidate_context(
                rank,
                config,
                cohort.population_capacity,
                cohort.generation,
                next_id,
            )
        })
        || best.is_some_and(|rank| {
            !candidate_context(
                rank,
                config,
                cohort.population_capacity,
                cohort.generation,
                next_id,
            )
        })
    {
        return Err(FD_LGA_UPDATE_INVALID_ROUTE);
    }
    if archive.len() > scratch.archive.len()
        || parents.len() > cohort.population_capacity as usize
        || cohort.elite_count >= cohort.population_capacity
        || cohort.admitted == 0
    {
        return Err(FD_LGA_UPDATE_INVALID_SHAPE);
    }
    let elites = (cohort.elite_count as usize).min(parents.len());
    if cohort.admitted as usize > cohort.population_capacity as usize - elites
        || cohort.admitted as usize > scratch.children.len()
    {
        return Err(FD_LGA_UPDATE_INVALID_SHAPE);
    }

    for (dst, entry) in scratch.archive.iter_mut().zip(archive) {
        let rank = entry.rank().ok_or(FD_LGA_UPDATE_INVALID_RANK)?;
        if !candidate_context(
            rank,
            config,
            cohort.population_capacity,
            cohort.generation,
            next_id,
        ) {
            return Err(FD_LGA_UPDATE_INVALID_RANK);
        }
        *dst = rank;
    }
    let mut scored_count = 0;
    let mut feasible_count = 0;
    let (children, _) = scratch.children.split_at_mut(cohort.admitted as usize);
    for k in 0..children.len() {
        let child = read_row(k)?;
        if child.chain_id as usize != elites + k {
            return Err(FD_LGA_UPDATE_INVALID_ROW);
        }
        if let Some(row) = child.score {
            if !row.objective.is_finite()
                || row.row >= config.payload_capacity
                || parents.iter().any(|p| p.scored.row == row.row)
                || archive.iter().any(|a| a.payload.0 == row.row)
                || best.is_some_and(|b| b.scored.row == row.row)
                || children[..k].iter().flatten().any(|c| c.row == row.row)
            {
                return Err(FD_LGA_UPDATE_INVALID_ROW);
            }
            scored_count += 1;
            feasible_count += u32::from(row.feasible);
        }
        children[k] = child.score;
    }

    let mut records = LgaSearchRecords::new(
        scratch.archive,
        scratch.prune,
        archive.len(),
        best,
        config.policy()?,
    )
    .map_err(rank_error)?;
    let mut certified_through = 0;
    let mut observe =
        |child| records.observe_with_certificate(child, &mut certified_through, &mut direct_rmsd);
    let (population_len, next_candidate_id) = if seed {
        let end_id = next_id
            .checked_add(u64::from(scored_count))
            .ok_or(FD_LGA_UPDATE_ID_OVERFLOW)?;
        let mut id = next_id;
        let mut population_len = 0;
        for (slot, &row) in children.iter().enumerate() {
            if let Some(scored) = row {
                let candidate = LgaCandidate {
                    scored,
                    slot,
                    generation,
                    id,
                };
                id += 1;
                observe(candidate).map_err(rank_error)?;
                if scored.feasible {
                    scratch.next[population_len] = candidate;
                    population_len += 1;
                }
            }
        }
        (population_len, end_id)
    } else {
        let result = replace_generation(
            LgaGeneration {
                index: generation,
                elite_count: cohort.elite_count as usize,
                next_candidate_id: next_id,
            },
            parents,
            children,
            scratch.next,
            observe,
        )
        .map_err(rank_error)?;
        (result.population_len, result.next_candidate_id)
    };

    Ok(LgaUpdateReceipt {
        task_id: cohort.task_id,
        attempt_id: cohort.attempt_id,
        batch_id: cohort.batch_id,
        generation: cohort.generation,
        next_candidate_id,
        best: records
            .best()
            .map_or_else(LgaCandidateRef::default, LgaCandidateRef::from_rank),
        population_len: population_len as u32,
        archive_len: records.archive().len() as u32,
        admitted: cohort.admitted,
        scored: scored_count,
        feasible: feasible_count,
        ready: 1,
        ..LgaUpdateReceipt::default()
    })
}

#[cfg(test)]
mod float {
    pub fn add_rn_f64(a: f64, b: f64) -> f64 {
        a + b
    }
    pub fn mul_rn_f64(a: f64, b: f64) -> f64 {
        a * b
    }
    pub fn div_rn_f64(a: f64, b: f64) -> f64 {
        a / b
    }
    pub fn sqrt_rn_f64(x: f64) -> f64 {
        x.sqrt()
    }
}

struct ReplayPayloads {
    trans: *const FdVec3F32,
    quat: *const FdVec4F32,
    torsions: *const f32,
    heavy: *const FdVec3F32,
    details: *const LgaAcceptedDetails,
}

struct ResidentPayloads {
    trans: *mut FdVec3F32,
    quat: *mut FdVec4F32,
    torsions: *mut f32,
    heavy: *mut FdVec3F32,
    details: *mut LgaAcceptedDetails,
}

impl ResidentPayloads {
    /// Both arrays are disjoint. The destination is outside all live references.
    unsafe fn materialize(
        &self,
        replay: &ReplayPayloads,
        source: usize,
        dest: usize,
        config: LgaUpdateConfig,
        details: LgaAcceptedDetails,
    ) {
        let torsions = config.torsion_count as usize;
        let heavy = config.heavy_atom_count as usize;
        unsafe {
            ptr::copy_nonoverlapping(replay.trans.add(source), self.trans.add(dest), 1);
            ptr::copy_nonoverlapping(replay.quat.add(source), self.quat.add(dest), 1);
            if torsions != 0 {
                ptr::copy_nonoverlapping(
                    replay.torsions.add(source * torsions),
                    self.torsions.add(dest * torsions),
                    torsions,
                );
            }
            ptr::copy_nonoverlapping(
                replay.heavy.add(source * heavy),
                self.heavy.add(dest * heavy),
                heavy,
            );
            self.details.add(dest).write(details);
        }
    }

    /// Same atom and arithmetic order as the exact direct-RMSD kernel.
    unsafe fn direct_rmsd(&self, left: u32, right: u32, heavy: usize) -> Option<f64> {
        let a = unsafe { self.heavy.add(left as usize * heavy) };
        let b = unsafe { self.heavy.add(right as usize * heavy) };
        let mut sum = 0.0;
        for i in 0..heavy {
            let a = unsafe { a.add(i).read() };
            let b = unsafe { b.add(i).read() };
            let x = f64::from(a.x) - f64::from(b.x);
            let y = f64::from(a.y) - f64::from(b.y);
            let z = f64::from(a.z) - f64::from(b.z);
            let xy = float::add_rn_f64(float::mul_rn_f64(x, x), float::mul_rn_f64(y, y));
            sum = float::add_rn_f64(sum, float::add_rn_f64(xy, float::mul_rn_f64(z, z)));
        }
        let rmsd = float::sqrt_rn_f64(float::div_rn_f64(sum, heavy as f64));
        rmsd.is_finite().then_some(rmsd)
    }
}

struct PayloadPool<'a> {
    live: &'a mut [u8],
    next: usize,
}

impl<'a> PayloadPool<'a> {
    fn new(
        live: &'a mut [u8],
        parents: &[LgaCandidate],
        archive: &[LgaCandidateRef],
        best: LgaCandidateRef,
    ) -> Result<Self, u32> {
        let parent_rows = parents.iter().map(|parent| parent.scored.row);
        let archive_rows = archive.iter().map(|item| item.payload.0);
        let best_row = (best.candidate_id != 0).then_some(best.payload.0);
        for row in parent_rows.chain(archive_rows).chain(best_row) {
            *live
                .get_mut(row as usize)
                .ok_or(FD_LGA_UPDATE_INVALID_RANK)? = 1;
        }
        Ok(Self { live, next: 0 })
    }

    fn claim(&mut self) -> Result<u32, u32> {
        while let Some(live) = self.live.get_mut(self.next) {
            let row = self.next;
            self.next += 1;
            if *live == 0 {
                *live = 1;
                return Ok(row as u32);
            }
        }
        Err(FD_LGA_UPDATE_INVALID_SHAPE)
    }

    /// The prior live rows remain immutable. Newly written free rows become
    /// visible only when the update commits their candidate references.
    unsafe fn receive(
        &mut self,
        source: u32,
        expected_chain: u32,
        child: LgaUpdateChild,
        replay: &ReplayPayloads,
        resident: &ResidentPayloads,
        config: LgaUpdateConfig,
    ) -> Result<ClassifiedRow, u32> {
        let Some(feasible) = child.classification(source, expected_chain)? else {
            return Ok(ClassifiedRow {
                chain_id: child.chain_id,
                score: None,
            });
        };
        let details = unsafe { replay.details.add(source as usize).read() };
        if !details.matches(child) {
            return Err(FD_LGA_UPDATE_INVALID_ROW);
        }
        let row = self.claim()?;
        unsafe { resident.materialize(replay, source as usize, row as usize, config, details) };
        Ok(ClassifiedRow {
            chain_id: child.chain_id,
            score: Some(LgaScoredRow {
                row,
                objective: child.objective,
                feasible,
            }),
        })
    }
}

impl LgaUpdateReceipt {
    fn sticky_failure(self, status: u32) -> Self {
        Self {
            status: if self.status == 0 {
                status
            } else {
                self.status
            },
            ready: 0,
            ..self
        }
    }

    fn advance_without_batch(self, cohort: Cohort) -> Self {
        Self {
            task_id: cohort.task_id,
            attempt_id: cohort.attempt_id,
            generation: cohort.generation,
            next_candidate_id: self.next_candidate_id.max(1),
            admitted: 0,
            scored: 0,
            feasible: 0,
            ready: 1,
            ..self
        }
    }
}

#[cfg(not(test))]
fn accounted(settled: CsaSettleReceipt, total: u64) -> bool {
    settled.status == 0
        && settled.ready == 1
        && settled.indeterminate == 0
        && settled.unresolved == 0
        && settled.verified == settled.admitted
        && settled.local_failures <= settled.admitted
        && settled
            .joint_evaluations
            .checked_add(settled.energy_only_evaluations)
            .and_then(|work| work.checked_add(settled.other_evaluations))
            .and_then(|work| work.checked_add(settled.remaining))
            == Some(total)
}

#[cfg(not(test))]
fn checked_span<T>(rows: usize, width: usize) -> bool {
    rows.checked_mul(width)
        .is_some_and(|count| count <= isize::MAX as usize / mem::size_of::<T>())
}

/// Publish explicitly scored seeds at generation zero, or the next complete
/// logical proposal cohort after its accounting and replay gates succeed.
///
/// # Safety
/// Launch one thread on the task's owner context after prepare, settlement
/// and classified replay complete. Use one stream or explicit events.
/// Headers are initialized single records. Rows and the replay arrays cover
/// the admitted round prefix. Torsions and heavy coordinates are row-major
/// with widths from config. The sorted parent allocation is prepare's
/// immutable private snapshot of the current population, with 40-byte,
/// 8-aligned Rust ranks. Seed launches do not read its pointer.
/// Resident ranks hold population_size records of the same layout and
/// archive holds archive_capacity typed records. Both output allocations
/// must survive beyond completion of the current generation.
/// The five mutable payload arrays hold payload_capacity rows and use the
/// same torsion and heavy coordinate widths. Replay and resident payloads
/// are disjoint. The next invocation can recycle payloads no longer owned
/// by the current population, archive or best. With zero torsions neither
/// torsion pointer is read. Scratch holds at least the checked number of
/// aligned u64 words. Mutable buffers are disjoint from one another and
/// from every read-only argument. A fresh task initializes population and
/// receipt to zero. Use a matching successful receipt to publish outputs.
#[cfg(not(test))]
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_population_lga_update_opt00(
    prepare_config: *const LgaPrepareConfigF64,
    config: *const LgaUpdateConfig,
    prepared: *const LgaPrepareReceipt,
    settled: *const CsaSettleReceipt,
    replayed: *const LgaUpdateAttestation,
    rows: *const LgaUpdateChild,
    replay_trans: *const FdVec3F32,
    replay_quat: *const FdVec4F32,
    replay_torsions: *const f32,
    replay_heavy: *const FdVec3F32,
    replay_details: *const LgaAcceptedDetails,
    resident_trans: *mut FdVec3F32,
    resident_quat: *mut FdVec4F32,
    resident_torsions: *mut f32,
    resident_heavy: *mut FdVec3F32,
    resident_details: *mut LgaAcceptedDetails,
    sorted_parents: *const u64,
    resident_ranks: *mut u64,
    archive: *mut LgaCandidateRef,
    scratch: *mut u64,
    population: *mut LgaPreparePopulation,
    receipt: *mut LgaUpdateReceipt,
    scratch_words: u64,
    generation: u64,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let previous = unsafe { receipt.read() };
    let current = unsafe { population.read() };
    let fail = |status| unsafe {
        let failed = previous.sticky_failure(status);
        receipt.write(failed);
        population.write(LgaPreparePopulation {
            status: failed.status,
            ..current
        });
    };
    if previous.status != 0 || current.status != 0 {
        fail(current.status);
        return;
    }

    let prepare = unsafe { prepare_config.read() };
    let config = unsafe { config.read() };
    let prepared = unsafe { prepared.read() };
    let settled = unsafe { settled.read() };
    let cohort = Cohort {
        task_id: prepare.task_id,
        attempt_id: prepare.attempt_id,
        batch_id: prepared.batch_id,
        generation,
        admitted: prepared.admitted,
        population_capacity: prepare.population_size,
        elite_count: prepare.elite_count,
    };
    if prepared.status != 0 || !accounted(settled, prepare.total_cap) {
        fail(FD_LGA_UPDATE_UNSETTLED_WORK);
        return;
    }
    let previous_generation = if generation == 0 {
        current == LgaPreparePopulation::default() && previous == LgaUpdateReceipt::default()
    } else {
        current.generation.checked_add(1) == Some(generation)
            && previous.generation == current.generation
            && current.population_len == previous.population_len
            && previous.ready == 1
            && previous.task_id == cohort.task_id
            && previous.attempt_id == cohort.attempt_id
    };
    if !previous_generation
        || settled.task_id != cohort.task_id
        || settled.attempt_id != cohort.attempt_id
        || settled.admitted != cohort.admitted
    {
        fail(FD_LGA_UPDATE_INVALID_ROUTE);
        return;
    }
    if cohort.batch_id == 0 {
        if prepared.planned != 0
            || cohort.admitted != 0
            || settled.batch_id != previous.batch_id
            || (settled.remaining != 0 && (generation == 0 || current.population_len != 0))
        {
            fail(FD_LGA_UPDATE_INVALID_ROUTE);
            return;
        }
        unsafe {
            receipt.write(previous.advance_without_batch(cohort));
            population.write(LgaPreparePopulation {
                generation,
                ..current
            });
        }
        return;
    }
    if settled.batch_id != cohort.batch_id || !unsafe { replayed.read() }.attests(cohort) {
        fail(FD_LGA_UPDATE_INVALID_ROUTE);
        return;
    }

    let population_capacity = prepare.population_size as usize;
    let archive_capacity = config.archive_capacity as usize;
    let payload_capacity = config.payload_capacity as usize;
    let heavy = config.heavy_atom_count as usize;
    let torsions = config.torsion_count as usize;
    let elites = current.population_len.min(prepare.elite_count);
    let min_payload_capacity = population_capacity
        .checked_mul(2)
        .and_then(|n| n.checked_add(archive_capacity))
        .and_then(|n| n.checked_add(1));
    let Some(layout) = ScratchLayout::new(population_capacity, archive_capacity, payload_capacity)
    else {
        fail(FD_LGA_UPDATE_INVALID_SHAPE);
        return;
    };
    if prepare.elite_count >= prepare.population_size
        || current.population_len > prepare.population_size
        || previous.archive_len > config.archive_capacity
        || prepared.planned != prepare.population_size - elites
        || prepared.admitted == 0
        || prepared.admitted > prepared.planned
        || archive_capacity == 0
        || heavy == 0
        || min_payload_capacity.is_none_or(|n| payload_capacity < n)
        || (layout.words as u64) > scratch_words
        || !checked_span::<FdVec3F32>(payload_capacity, heavy)
        || !checked_span::<f32>(payload_capacity, torsions)
    {
        fail(FD_LGA_UPDATE_INVALID_SHAPE);
        return;
    }

    let parents = if current.population_len == 0 {
        &[]
    } else {
        unsafe {
            slice::from_raw_parts(
                sorted_parents.cast::<LgaCandidate>(),
                current.population_len as usize,
            )
        }
    };
    let old_archive = if previous.archive_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(archive, previous.archive_len as usize) }
    };
    let replay = ReplayPayloads {
        trans: replay_trans,
        quat: replay_quat,
        torsions: replay_torsions,
        heavy: replay_heavy,
        details: replay_details,
    };
    let resident = ResidentPayloads {
        trans: resident_trans,
        quat: resident_quat,
        torsions: resident_torsions,
        heavy: resident_heavy,
        details: resident_details,
    };
    let (mut scratch, live) = unsafe {
        UpdateScratch::new(
            scratch,
            layout,
            population_capacity,
            archive_capacity,
            payload_capacity,
        )
    };
    let mut pool = match PayloadPool::new(live, parents, old_archive, previous.best) {
        Ok(pool) => pool,
        Err(error) => {
            fail(error);
            return;
        }
    };
    let outcome = apply_cohort(
        config,
        cohort,
        parents,
        old_archive,
        previous,
        &mut scratch,
        |i| unsafe {
            let child = rows.add(i).read();
            pool.receive(
                i as u32,
                elites + i as u32,
                child,
                &replay,
                &resident,
                config,
            )
        },
        |a, b| unsafe { resident.direct_rmsd(a, b, heavy) },
    );
    let next = match outcome {
        Ok(next) => next,
        Err(error) => {
            fail(error);
            return;
        }
    };

    unsafe {
        ptr::copy_nonoverlapping(
            scratch.next.as_ptr(),
            resident_ranks.cast::<LgaCandidate>(),
            next.population_len as usize,
        );
        for i in 0..next.archive_len as usize {
            archive
                .add(i)
                .write(LgaCandidateRef::from_rank(scratch.archive[i]));
        }
        receipt.write(next);
        population.write(LgaPreparePopulation {
            population_len: next.population_len,
            status: 0,
            generation,
        });
    }
}

#[cfg(test)]
#[path = "population_lga_update_device/tests.rs"]
mod tests;
