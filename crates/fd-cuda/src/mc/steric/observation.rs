//! Bounded, opt-in compact records for a resident exploration interval.
//! A failed solve is work, but cannot provide coordinates or a bank donor.

use super::*;
use crate::{CudaBuffer, FdVec4F32, LocalOptTermination};
use std::{mem::size_of, sync::Arc, time::Instant};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FdStericSolveF32 {
    pub summary: FdLocalOptSummaryF32,
    pub translation: FdVec3F32,
    pub orientation: FdVec4F32,
    pub proposal: u32,
    pub kind: u32,
    pub eligible: u32,
    pub accepted: u32,
}

const _: () = {
    assert!(core::mem::size_of::<FdStericSolveF32>() == 88);
    assert!(core::mem::align_of::<FdStericSolveF32>() == 4);
    assert!(core::mem::offset_of!(FdStericSolveF32, translation) == 40);
    assert!(core::mem::offset_of!(FdStericSolveF32, orientation) == 56);
    assert!(core::mem::offset_of!(FdStericSolveF32, proposal) == 72);
    assert!(core::mem::offset_of!(FdStericSolveF32, accepted) == 84);
};

const MAX_STEPS: u32 = 64;
const BAD_LOG: CudaError = CudaError::InvalidInput("inconsistent steric interval observations");

pub(crate) fn shape(
    steps: u32,
    attempts: u32,
    torsions: usize,
) -> Result<(usize, usize), CudaError> {
    if steps > MAX_STEPS || !(1..=MAX_ATTEMPTS).contains(&attempts) {
        return Err(CudaError::InvalidInput(
            "invalid observed steric chunk length",
        ));
    }
    let n = (steps + attempts) as usize * SLOTS;
    let angles = n.checked_mul(torsions).ok_or(BAD_LOG)?;
    bytes(n, angles.max(1))?;
    Ok((n, angles))
}

fn bytes(n: usize, angles: usize) -> Result<usize, CudaError> {
    let rows = n
        .checked_mul(size_of::<FdStericSolveF32>())
        .ok_or(BAD_LOG)?;
    angles
        .checked_mul(size_of::<f32>())
        .and_then(|v| v.checked_add(rows))
        .ok_or(BAD_LOG)
}

struct HostStaging {
    entries: Vec<FdStericSolveF32>,
    angles: Vec<f32>,
    max_entries: usize,
    max_angles: usize,
    torsions: usize,
}

impl HostStaging {
    fn new(max_entries: usize, torsions: usize) -> Result<Self, CudaError> {
        if max_entries == 0 || !max_entries.is_multiple_of(SLOTS) {
            return Err(BAD_LOG);
        }
        let max_angles = max_entries.checked_mul(torsions).ok_or(BAD_LOG)?;
        bytes(max_entries, max_angles.max(1))?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(max_entries)
            .map_err(|_| CudaError::InvalidInput("cannot reserve steric observation staging"))?;
        let mut angles = Vec::new();
        angles
            .try_reserve_exact(max_angles)
            .map_err(|_| CudaError::InvalidInput("cannot reserve steric observation staging"))?;
        Ok(Self {
            entries,
            angles,
            max_entries,
            max_angles,
            torsions,
        })
    }

    fn prepare(
        &mut self,
        entries: usize,
        angles: usize,
    ) -> Result<(&mut [FdStericSolveF32], &mut [f32]), CudaError> {
        if entries == 0
            || !entries.is_multiple_of(SLOTS)
            || entries > self.max_entries
            || angles > self.max_angles
            || entries.checked_mul(self.torsions) != Some(angles)
        {
            return Err(BAD_LOG);
        }
        self.entries.resize(entries, FdStericSolveF32::default());
        self.angles.resize(angles, 0.0);
        Ok((&mut self.entries, &mut self.angles))
    }
}

pub(crate) struct ObservationBuffers {
    pub(crate) entries: CudaBuffer<FdStericSolveF32>,
    pub(crate) angles: CudaBuffer<f32>,
    host: HostStaging,
    pub(crate) enabled: bool,
}

/// One initialized or attempted local solve. The Hamiltonian is determined
/// by the slot. A Metropolis rejection can still supply an eligible pose.
#[derive(Debug, Clone, PartialEq)]
pub struct StericObservation {
    pub slot: usize,
    /// One-based proposal number, or zero during initialization.
    pub proposal: u32,
    /// Zero-based initialization attempt, absent on mutations.
    pub initialization: Option<u32>,
    pub accepted: bool,
    pub summary: FdLocalOptSummaryF32,
    pub pose: Option<LocalOptPoseF32>,
}

impl StericObservation {
    /// A failed solve has work but no pose. A valid Metropolis rejection
    /// still has a pose and may be archived by its own Hamiltonian.
    pub fn into_local_result(self) -> Result<Option<crate::LocalOptPoseResult>, CudaError> {
        match (
            LocalOptTermination::from_status(self.summary.status)?,
            self.pose,
        ) {
            (
                LocalOptTermination::LineSearchFailed | LocalOptTermination::NumericalFailure,
                None,
            ) if !self.accepted => Ok(None),
            (
                LocalOptTermination::GradientConverged
                | LocalOptTermination::MaximumEvaluations
                | LocalOptTermination::MaximumIterations,
                Some(pose),
            ) => self.summary.with_pose(pose).map(Some),
            _ => Err(BAD_LOG),
        }
    }
}

/// Ordered by initialization retry then by proposal round, slots ascending
/// within a round. Transfer figures cover only the incremental observation
/// buffers, separate from `snapshot.successful_buffer_traffic()`.
#[derive(Debug)]
pub struct StericInterval {
    pub snapshot: McChunkResult,
    pub observations: Vec<StericObservation>,
    pub observation_bytes: usize,
    pub observation_copies: u32,
    pub observation_read_ms: f64,
}

impl GpuStericEpoch<'_> {
    /// Peak log allocation for the selected initialization limit, including
    /// the nonempty CUDA buffer required by rigid ligands.
    pub fn observation_bytes_with_attempts(
        torsions: usize,
        attempts: u32,
    ) -> Result<usize, CudaError> {
        let (n, angles) = shape(MAX_STEPS, attempts, torsions)?;
        bytes(n, angles.max(1))
    }

    /// Execute at most 64 proposals per slot and return all local outcomes at
    /// the interval boundary. No per-proposal host transfer or device allocation.
    pub fn advance_observed(&mut self, steps: u32) -> Result<StericInterval, CudaError> {
        let nt = self.workspace.num_torsions as usize;
        let attempts = self.options.max_init_attempts;
        let (n, angles) = shape(steps, attempts, nt)?;
        if self.workspace.poisoned || self.workspace.in_flight {
            return Err(CudaError::InvalidInput(
                "steric interval workspace unavailable",
            ));
        }
        let cuda = self
            .workspace
            .cuda
            .as_mut()
            .ok_or(CudaError::DriverLibraryUnavailable)?;
        if cuda.observations.is_none() {
            let (rows, torsions) = shape(MAX_STEPS, attempts, nt)?;
            let host = HostStaging::new(rows, nt)?;
            let ctx = &self.workspace.context;
            cuda.observations = Some(ObservationBuffers {
                entries: CudaBuffer::alloc(Arc::clone(ctx), rows)?,
                angles: CudaBuffer::alloc(Arc::clone(ctx), torsions.max(1))?,
                host,
                enabled: false,
            });
        }
        let before = self.last_states;
        cuda.observations.as_mut().ok_or(BAD_LOG)?.enabled = true;
        let result = self.advance(steps);
        let buffers = self
            .workspace
            .cuda
            .as_mut()
            .and_then(|c| c.observations.as_mut());
        if let Some(log) = buffers {
            log.enabled = false;
        }
        let snapshot = result?;
        // A failed readback after submission must not be replayed as a fresh
        // interval. Acknowledge the advanced device state even on decode errors.
        self.workspace.poisoned = true;
        let log = self
            .workspace
            .cuda
            .as_mut()
            .and_then(|c| c.observations.as_mut())
            .ok_or(BAD_LOG)?;
        let (entries, torsions) = log.host.prepare(n, angles)?;
        let start = Instant::now();
        log.entries.copy_to_slice(entries)?;
        if !torsions.is_empty() {
            log.angles.copy_to_slice(torsions)?;
        }
        let observation_read_ms = start.elapsed().as_secs_f64() * 1000.;
        let observations = decode(
            entries,
            torsions,
            nt,
            &before,
            &self.last_states,
            self.options,
        )?;
        self.workspace.poisoned = false;
        Ok(StericInterval {
            snapshot,
            observations,
            observation_bytes: bytes(n, angles)?,
            observation_copies: 1 + u32::from(angles != 0),
            observation_read_ms,
        })
    }
}

fn decode(
    entries: &[FdStericSolveF32],
    torsions: &[f32],
    nt: usize,
    before: &[FdMcChainStateF32; SLOTS],
    after: &[FdMcChainStateF32; SLOTS],
    options: McChunkOptions,
) -> Result<Vec<StericObservation>, CudaError> {
    let rows = entries.len() / SLOTS;
    let steps = rows
        .checked_sub(options.max_init_attempts as usize)
        .ok_or(BAD_LOG)?;
    if shape(
        u32::try_from(steps).map_err(|_| BAD_LOG)?,
        options.max_init_attempts,
        nt,
    )? != (entries.len(), torsions.len())
    {
        return Err(BAD_LOG);
    }
    let mut expected = *before;
    let mut attempts = [0usize; SLOTS];
    let mut records = Vec::with_capacity(entries.len());
    for (i, raw) in entries.iter().enumerate() {
        let slot = i % SLOTS;
        let row = i / SLOTS;
        let angles = &torsions[i * nt..(i + 1) * nt];
        if raw.eligible == 0
            && (raw.translation != FdVec3F32::default()
                || raw.orientation != FdVec4F32::default()
                || angles.iter().any(|v| *v != 0.0))
        {
            return Err(BAD_LOG);
        }
        if raw.kind == 0 {
            if *raw != FdStericSolveF32::default() {
                return Err(BAD_LOG);
            }
            continue;
        }
        let init = row < options.max_init_attempts as usize;
        let state = &mut expected[slot];
        if raw.kind != if init { 1 } else { 2 } || raw.accepted > 1 || raw.eligible > 1 {
            return Err(BAD_LOG);
        }
        let s = raw.summary;
        let terminal = LocalOptTermination::from_status(s.status)?;
        let valid = matches!(
            terminal,
            LocalOptTermination::GradientConverged
                | LocalOptTermination::MaximumEvaluations
                | LocalOptTermination::MaximumIterations
        );
        // The v1 kernel runs opt00. BestStateNotConverged belongs to
        // AdaDelta only and cannot be a valid opt00 observation.
        if terminal == LocalOptTermination::BestStateNotConverged
            || (valid && s.evaluations == 0)
            || (raw.eligible == 1) != valid
            || raw.accepted > raw.eligible
            || s.evaluations > options.local_opt.max_evaluations
            || s.iterations > options.local_opt.max_iterations
        {
            return Err(BAD_LOG);
        }
        if init {
            if state.initialized != 0
                || raw.proposal != 0
                || raw.accepted != raw.eligible
                || attempts[slot] != row
            {
                return Err(BAD_LOG);
            }
            attempts[slot] += 1;
            state.initialized = raw.eligible;
        } else {
            if state.initialized != 1
                || state.proposal_index.checked_add(1) != Some(raw.proposal)
                || (raw.proposal - before[slot].proposal_index) as usize
                    != row - options.max_init_attempts as usize + 1
            {
                return Err(BAD_LOG);
            }
            state.proposal_index = raw.proposal;
            state.proposals_attempted = state.proposals_attempted.checked_add(1).ok_or(BAD_LOG)?;
            if raw.accepted == 1 {
                state.proposals_accepted_mc =
                    state.proposals_accepted_mc.checked_add(1).ok_or(BAD_LOG)?;
            } else if valid {
                state.proposals_rejected_mc =
                    state.proposals_rejected_mc.checked_add(1).ok_or(BAD_LOG)?;
            }
        }
        state.total_evaluations = state
            .total_evaluations
            .checked_add(s.evaluations)
            .ok_or(BAD_LOG)?;
        state.total_iterations = state
            .total_iterations
            .checked_add(s.iterations)
            .ok_or(BAD_LOG)?;
        let pose = if valid {
            s.validate_bfgs(options.local_opt)?;
            let t = raw.translation;
            let q = raw.orientation;
            let pose = LocalOptPoseF32 {
                translation: [t.x, t.y, t.z],
                orientation: [q.w, q.x, q.y, q.z],
                torsions: angles.to_vec(),
            };
            validate_poses(std::slice::from_ref(&pose), nt, 1)?;
            Some(pose)
        } else {
            state.proposals_rejected_local = state
                .proposals_rejected_local
                .checked_add(1)
                .ok_or(BAD_LOG)?;
            None
        };
        records.push(StericObservation {
            slot,
            proposal: raw.proposal,
            initialization: init.then_some(row as u32),
            accepted: raw.accepted == 1,
            summary: s,
            pose,
        });
    }
    for (x, y) in expected.iter().zip(after) {
        if x.total_evaluations != y.total_evaluations
            || x.total_iterations != y.total_iterations
            || x.proposal_index != y.proposal_index
            || x.proposals_attempted != y.proposals_attempted
            || x.proposals_accepted_mc != y.proposals_accepted_mc
            || x.proposals_rejected_mc != y.proposals_rejected_mc
            || x.proposals_rejected_local != y.proposals_rejected_local
            || !matches!(y.initialized, 1 | 2)
            || (x.initialized == 1) != (y.initialized == 1)
        {
            return Err(BAD_LOG);
        }
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observation_limits_and_empty_intervals() {
        assert_eq!(shape(64, 4, 8).unwrap(), (1088, 8704));
        assert_eq!(
            GpuStericEpoch::observation_bytes_with_attempts(0, 4).unwrap(),
            1088 * 88 + 4
        );
        assert!(shape(65, 4, 0).is_err());
        assert!(shape(0, 0, 0).is_err());
        assert_eq!(shape(64, 5, 8).unwrap(), (1104, 8832));
        assert_eq!(
            GpuStericEpoch::observation_bytes_with_attempts(8, 5).unwrap(),
            1104 * (88 + 8 * 4)
        );
        assert!(shape(1, 6, 0).is_err());
        assert!(McChunkOptions {
            max_init_attempts: 5,
            ..McChunkOptions::default()
        }
        .validate()
        .is_err());
        assert!(shape(1, 1, usize::MAX).is_err());
        assert!(bytes(usize::MAX, 0).is_err());
        let empty = [FdMcChainStateF32::default(); SLOTS];
        let mut after = empty;
        for s in &mut after {
            s.initialized = 2;
        }
        let opts = McChunkOptions::default();
        let mut rows = vec![FdStericSolveF32::default(); SLOTS * 4];
        let read = |a: &[_]| decode(a, &[], 0, &empty, &after, opts);
        assert!(read(&rows).unwrap().is_empty());
        assert!(read(&rows[1..]).is_err());
        assert!(read(&[]).is_err());
        rows[0].summary.evaluations = 1;
        assert!(read(&rows).is_err());
    }

    #[test]
    fn rejection_retains_trial_and_failed_retry_only_contributes_work() {
        let opts = McChunkOptions {
            max_init_attempts: 2,
            ..McChunkOptions::default()
        };
        let before = [FdMcChainStateF32::default(); SLOTS];
        let mut after = before;
        for state in &mut after {
            state.initialized = 2;
        }
        let slot = 5;
        after[slot] = FdMcChainStateF32 {
            initialized: 1,
            total_evaluations: 9,
            total_iterations: 2,
            proposals_rejected_local: 1,
            proposals_rejected_mc: 1,
            proposals_attempted: 1,
            proposal_index: 1,
            ..Default::default()
        };
        let mut rows = vec![FdStericSolveF32::default(); 3 * SLOTS];
        let mut angles = vec![0.; rows.len()];
        let init = slot + SLOTS;
        let trial = init + SLOTS;
        rows[slot] = FdStericSolveF32 {
            kind: 1,
            summary: FdLocalOptSummaryF32 {
                status: 3,
                evaluations: 3,
                ..Default::default()
            },
            ..Default::default()
        };
        rows[init] = FdStericSolveF32 {
            kind: 1,
            eligible: 1,
            accepted: 1,
            orientation: FdVec4F32 {
                w: 1.,
                ..Default::default()
            },
            summary: FdLocalOptSummaryF32 {
                iterations: 1,
                evaluations: 3,
                ..Default::default()
            },
            ..Default::default()
        };
        rows[trial] = FdStericSolveF32 {
            kind: 2,
            proposal: 1,
            accepted: 0,
            ..rows[init]
        };
        angles[trial] = 0.75;
        let decode_rows =
            |entries: &[_], values: &[_]| decode(entries, values, 1, &before, &after, opts);
        let x = decode_rows(&rows, &angles).unwrap();
        assert_eq!(x.len(), 3);
        assert_eq!(
            (x[0].initialization, x[0].accepted, x[0].pose.as_ref()),
            (Some(0), false, None)
        );
        assert_eq!(
            (x[1].initialization, x[1].slot, x[1].accepted),
            (Some(1), slot, true)
        );
        assert_eq!(
            (x[2].initialization, x[2].proposal, x[2].accepted),
            (None, 1, false)
        );
        assert_eq!(x[2].pose.as_ref().unwrap().torsions, [0.75]);
        assert_eq!(x[0].summary.evaluations, 3);
        assert!(x[0].clone().into_local_result().unwrap().is_none());
        let rejected = x[2].clone().into_local_result().unwrap().unwrap();
        assert_eq!(rejected.pose.torsions, [0.75]);
        assert_eq!(rejected.termination, LocalOptTermination::GradientConverged);
        let mut missing = x[1].clone();
        missing.pose = None;
        assert!(missing.into_local_result().is_err());
        for corrupt in [
            FdStericSolveF32 {
                proposal: 2,
                ..rows[trial]
            },
            FdStericSolveF32 {
                accepted: 1,
                ..rows[trial]
            },
            FdStericSolveF32 {
                eligible: 0,
                ..rows[trial]
            },
            FdStericSolveF32 {
                summary: FdLocalOptSummaryF32 {
                    total_energy: f32::NAN,
                    ..rows[trial].summary
                },
                ..rows[trial]
            },
            FdStericSolveF32 {
                summary: FdLocalOptSummaryF32 {
                    evaluations: 4,
                    ..rows[trial].summary
                },
                ..rows[trial]
            },
        ] {
            let mut invalid = rows.clone();
            invalid[trial] = corrupt;
            assert!(decode_rows(&invalid, &angles).is_err());
        }
        assert!(decode_rows(&rows, &angles[1..]).is_err());
        angles[slot] = 0.2;
        assert!(decode_rows(&rows, &angles).is_err());
        angles[slot] = 0.;
        angles[trial] = f32::INFINITY;
        assert!(decode_rows(&rows, &angles).is_err());
    }

    #[test]
    fn host_staging_reuses_shrinks_and_rejects_wrong_lengths() {
        assert!(HostStaging::new(0, 0).is_err());
        assert!(HostStaging::new(SLOTS - 1, 0).is_err());
        assert!(HostStaging::new(SLOTS, usize::MAX).is_err());

        let (max_entries, max_angles) = shape(MAX_STEPS, 4, 8).unwrap();
        let mut staging = HostStaging::new(max_entries, 8).unwrap();
        let entry_cap = staging.entries.capacity();
        let angle_cap = staging.angles.capacity();
        assert_eq!((entry_cap, angle_cap), (max_entries, max_angles));

        // Initial small prefix establishes stable backing allocations.
        let (n_small, a_small) = shape(2, 4, 8).unwrap();
        let (entries_ptr, angles_ptr) = {
            let (entries, angles) = staging.prepare(n_small, a_small).unwrap();
            assert_eq!((entries.len(), angles.len()), (n_small, a_small));
            entries[0].proposal = 7;
            angles[0] = 1.25;
            (entries.as_ptr(), angles.as_ptr())
        };

        // Growing to the configured bound reuses the same backing buffers.
        {
            let (entries, angles) = staging.prepare(max_entries, max_angles).unwrap();
            assert_eq!((entries.len(), angles.len()), (max_entries, max_angles));
            assert_eq!(entries.as_ptr(), entries_ptr);
            assert_eq!(angles.as_ptr(), angles_ptr);
            entries[max_entries - 1].proposal = 99;
            angles[max_angles - 1] = -2.5;
        }
        assert_eq!(
            (staging.entries.capacity(), staging.angles.capacity()),
            (entry_cap, angle_cap)
        );

        // Shrinking returns exact shorter prefixes without reallocating.
        let (n_tiny, a_tiny) = shape(0, 4, 8).unwrap();
        {
            let (entries, angles) = staging.prepare(n_tiny, a_tiny).unwrap();
            assert_eq!((entries.len(), angles.len()), (n_tiny, a_tiny));
            assert_eq!(entries.as_ptr(), entries_ptr);
            assert_eq!(angles.as_ptr(), angles_ptr);
        }
        assert_eq!(
            (staging.entries.len(), staging.angles.len()),
            (n_tiny, a_tiny)
        );
        assert_eq!(
            (staging.entries.capacity(), staging.angles.capacity()),
            (entry_cap, angle_cap)
        );

        // Wrong lengths fail closed without mutating length, pointer, or capacity.
        for (bad_entries, bad_angles) in [
            (0, 0),
            (SLOTS - 1, (SLOTS - 1) * 8),
            (max_entries + SLOTS, (max_entries + SLOTS) * 8),
            (n_tiny, a_tiny - 1),
            (n_tiny, a_tiny + 1),
            (n_tiny, 0),
        ] {
            assert!(staging.prepare(bad_entries, bad_angles).is_err());
        }
        assert_eq!(
            (staging.entries.len(), staging.angles.len()),
            (n_tiny, a_tiny)
        );
        assert_eq!(staging.entries.as_ptr(), entries_ptr);
        assert_eq!(staging.angles.as_ptr(), angles_ptr);
        assert_eq!(
            (staging.entries.capacity(), staging.angles.capacity()),
            (entry_cap, angle_cap)
        );

        // Re-expanding after shrink reuses backing storage and clears the tail.
        {
            let (entries, angles) = staging.prepare(max_entries, max_angles).unwrap();
            assert_eq!(entries.as_ptr(), entries_ptr);
            assert_eq!(angles.as_ptr(), angles_ptr);
            assert_eq!(entries[max_entries - 1], FdStericSolveF32::default());
            assert_eq!(angles[max_angles - 1], 0.0);
        }

        // Rigid ligands keep zero torsion staging capacity and reject non-empty angles.
        let (rigid_max, rigid_angles) = shape(MAX_STEPS, 4, 0).unwrap();
        assert_eq!(rigid_angles, 0);
        let mut rigid = HostStaging::new(rigid_max, 0).unwrap();
        assert_eq!(rigid.angles.capacity(), 0);
        let rigid_ptr = {
            let (entries, angles) = rigid.prepare(n_small, 0).unwrap();
            assert_eq!((entries.len(), angles.len()), (n_small, 0));
            entries.as_ptr()
        };
        assert!(rigid.prepare(n_small, 1).is_err());
        assert!(rigid.prepare(rigid_max + SLOTS, 0).is_err());
        {
            let (entries, angles) = rigid.prepare(n_tiny, 0).unwrap();
            assert_eq!((entries.len(), angles.len()), (n_tiny, 0));
            assert_eq!(entries.as_ptr(), rigid_ptr);
        }
        assert_eq!(rigid.entries.capacity(), rigid_max);
        assert_eq!(rigid.angles.capacity(), 0);
    }
}
