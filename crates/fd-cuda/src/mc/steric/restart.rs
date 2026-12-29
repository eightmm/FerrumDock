//! One sparse transfer at the cooperative checkpoint. Slot positions are
//! fixed by the v1 schedule; the host is the source of hard restart decisions.

use super::*;
use std::mem::{size_of, size_of_val};

const INVALID: CudaError = CudaError::InvalidInput("invalid steric checkpoint");
const HARD_SLOTS: [usize; 4] = [0, 4, 8, 12];

/// A validated hard-objective minimum. Local work is already included in
/// the checkpoint receipts; installing it must not count the solve again.
#[derive(Clone, Debug, PartialEq)]
pub struct StericHardMinimum {
    pub pose: LocalOptPoseF32,
    pub inter_energy: f32,
    pub intra_energy: f32,
    pub box_penalty: f32,
    /// Unmodified device total, computed as (inter + intra) + penalty
    /// in FP32. Sums recomputed in another precision can differ.
    pub total_energy: f32,
    pub max_box_violation: f32,
    pub gradient_norm: f32,
}

/// A fresh attempt advances the proposal number once, even if it fails.
/// Only slots 8 and 12 accept a bank donation without a new proposal.
/// A donation requires a hard minimum. Slots 0 and 4 are fresh restarts.
/// Slots 8 and 12 can instead receive fresh restarts when the bank is short.
/// The device proposals_attempted counter covers device work only. The
/// controller counts a host fresh attempt once in its combined receipt.
#[derive(Clone, Debug, PartialEq)]
pub struct StericRestart {
    pub slot: usize,
    pub proposal_index: u32,
    pub minimum: Option<StericHardMinimum>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StericCheckpointTraffic {
    pub bytes: usize,
    pub copies: u32,
    /// Host elapsed time through the final synchronized copy.
    pub upload_ms: f64,
}

fn prepare(
    mut states: [FdMcChainStateF32; SLOTS],
    quotas: [u32; SLOTS],
    updates: &[StericRestart],
    nt: usize,
    tolerance: f32,
    require_restarts: bool,
) -> Result<([FdMcChainStateF32; SLOTS], [u32; SLOTS]), CudaError> {
    if updates.len() > HARD_SLOTS.len() {
        return Err(INVALID);
    }
    let mut caps = [0; SLOTS];
    for (i, s) in states.iter_mut().enumerate() {
        // A failed chain is permanently inactive. Its unused prefix cannot
        // be carried to the suffix or redistributed to another walker.
        match s.initialized {
            1 if s.remaining_evals == 0 => {}
            2 if quotas[i] == 0 => {}
            _ => return Err(INVALID),
        }
        caps[i] = s
            .total_evaluations
            .checked_add(quotas[i])
            .filter(|&n| n < u32::MAX)
            .ok_or(INVALID)?;
        s.remaining_evals = quotas[i];
        s.budget_exhausted = u32::from(quotas[i] == 0);
    }
    let mut touched = [false; SLOTS];
    for update in updates {
        let i = update.slot;
        if !HARD_SLOTS.contains(&i) || touched[i] || states[i].initialized != 1 {
            return Err(INVALID);
        }
        touched[i] = true;
        let s = &mut states[i];
        match update.proposal_index.checked_sub(s.proposal_index) {
            Some(0) if i >= 8 && update.minimum.is_some() => {}
            Some(1) => {}
            _ => return Err(INVALID),
        };
        update
            .proposal_index
            .checked_add(quotas[i])
            .ok_or(INVALID)?;
        s.proposal_index = update.proposal_index;
        if let Some(m) = &update.minimum {
            validate_poses(std::slice::from_ref(&m.pose), nt, 1)?;
            let finite = [
                m.inter_energy,
                m.intra_energy,
                m.box_penalty,
                m.total_energy,
                m.max_box_violation,
                m.gradient_norm,
            ]
            .iter()
            .all(|v| v.is_finite());
            if !finite
                || m.inter_energy + m.intra_energy + m.box_penalty != m.total_energy
                || m.box_penalty < 0.0
                || m.max_box_violation < 0.0
                || m.max_box_violation > tolerance
                || m.gradient_norm < 0.0
            {
                return Err(INVALID);
            }
            s.cur_inter_energy = m.inter_energy;
            s.cur_intra_energy = m.intra_energy;
            s.cur_box_penalty = m.box_penalty;
            s.cur_total_energy = m.total_energy;
            s.cur_max_box_violation = m.max_box_violation;
            s.cur_grad_norm = m.gradient_norm;
        }
    }
    if require_restarts && HARD_SLOTS.iter().any(|&i| quotas[i] != 0 && !touched[i]) {
        return Err(INVALID);
    }
    Ok((states, caps))
}

impl GpuStericEpoch<'_> {
    /// Resume once after every live slot has exhausted its prefix quota.
    /// Slots that failed initialization must receive zero suffix evaluations.
    /// Quotas exclude promotion and fresh-restart work.
    /// Only changed hard slots receive new coordinates.
    /// Best poses, RNG streams and previous device work are retained. Any upload
    /// failure poisons the workspace before it can be used again.
    pub fn begin_suffix(
        &mut self,
        quotas: [u32; SLOTS],
        updates: &[StericRestart],
    ) -> Result<StericCheckpointTraffic, CudaError> {
        if self.suffix || self.workspace.in_flight || self.workspace.poisoned {
            return Err(INVALID);
        }
        self.upload_checkpoint(quotas, updates, true)
    }

    /// Research only: retain a drained suffix, including soft walkers, across
    /// further quota boundaries. No simulated host proposals: only a previously
    /// charged hard minimum can change a walker, and only in donation slots.
    #[cfg(test)]
    pub(super) fn extend_population(
        &mut self,
        quotas: [u32; SLOTS],
        updates: &[StericRestart],
        ceilings: &[u32; SLOTS],
    ) -> Result<StericCheckpointTraffic, CudaError> {
        if !self.suffix
            || self.workspace.in_flight
            || self.workspace.poisoned
            || quotas == [0; SLOTS]
            || updates.iter().any(|u| {
                !matches!(u.slot, 8 | 12)
                    || u.minimum.is_none()
                    || quotas[u.slot] == 0
                    || self.last_states[u.slot].proposal_index != u.proposal_index
            })
        {
            return Err(INVALID);
        }
        for (i, s) in self.last_states.iter().enumerate() {
            if s.total_evaluations
                .checked_add(quotas[i])
                .is_none_or(|n| n > ceilings[i])
                || s.proposal_index.checked_add(quotas[i]).is_none()
                || s.total_iterations.checked_add(quotas[i]).is_none()
            {
                return Err(INVALID);
            }
        }
        self.upload_checkpoint(quotas, updates, false)
    }

    fn upload_checkpoint(
        &mut self,
        quotas: [u32; SLOTS],
        updates: &[StericRestart],
        require_restarts: bool,
    ) -> Result<StericCheckpointTraffic, CudaError> {
        let nt = self.workspace.num_torsions as usize;
        let (states, caps) = prepare(
            self.last_states,
            quotas,
            updates,
            nt,
            self.options.feasibility_tolerance,
            require_restarts,
        )?;
        let cuda = self.workspace.cuda.as_ref().ok_or(INVALID)?;
        self.workspace.context.ensure_submissions()?;
        self.workspace.poisoned = true;
        let start = std::time::Instant::now();
        cuda.chain_states.copy_from_slice(&states)?;
        let mut bytes = std::mem::size_of_val(&states);
        let mut copies = 1;
        for u in updates {
            let Some(m) = &u.minimum else {
                continue;
            };
            let [x, y, z] = m.pose.translation;
            cuda.cur_trans
                .copy_from_slice_at(u.slot, &[FdVec3F32 { x, y, z, _pad: 0.0 }])?;
            let [w, x, y, z] = m.pose.orientation;
            cuda.cur_quat
                .copy_from_slice_at(u.slot, &[FdVec4F32 { w, x, y, z }])?;
            bytes += size_of::<FdVec3F32>()
                + size_of::<FdVec4F32>()
                + size_of_val(m.pose.torsions.as_slice());
            copies += 2;
            if nt != 0 {
                cuda.cur_torsions
                    .copy_from_slice_at(u.slot.checked_mul(nt).ok_or(INVALID)?, &m.pose.torsions)?;
                copies += 1;
            }
        }
        cuda.stream.synchronize()?;
        let upload_ms = start.elapsed().as_secs_f64() * 1000.0;
        self.quotas = caps;
        self.last_states = states;
        self.suffix = true;
        self.workspace.poisoned = false;
        Ok(StericCheckpointTraffic {
            bytes,
            copies,
            upload_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_inconsistent_restart_before_any_device_copy() {
        let mut states = [FdMcChainStateF32 {
            initialized: 1,
            total_evaluations: 9,
            proposal_index: 2,
            ..Default::default()
        }; SLOTS];
        states[15].initialized = 2;
        states[15].remaining_evals = 3;
        let mut quotas = [8; SLOTS];
        quotas[15] = 0;
        let donor = StericHardMinimum {
            pose: LocalOptPoseF32 {
                translation: [0.; 3],
                orientation: [1., 0., 0., 0.],
                torsions: vec![0.5],
            },
            inter_energy: -2.,
            intra_energy: 1.,
            box_penalty: 0.,
            total_energy: -1.,
            max_box_violation: 0.,
            gradient_norm: 0.25,
        };
        let valid = HARD_SLOTS.map(|slot| StericRestart {
            slot,
            proposal_index: 2 + u32::from(slot < 8),
            minimum: (slot != 0).then(|| donor.clone()),
        });
        let check = |s, q, changes: &[_]| prepare(s, q, changes, 1, 0.001, true);
        let (got, caps) = check(states, quotas, &valid).unwrap();
        assert_eq!(caps[15], 9);
        assert_eq!(got[15].remaining_evals, 0);
        assert_eq!(got[0].proposal_index, 3);
        assert_eq!(got[0].cur_total_energy, states[0].cur_total_energy);
        assert_eq!(got[8].cur_total_energy, -1.);
        assert_eq!(got[8].cur_grad_norm, 0.25);
        assert_eq!(got[8].proposal_index, 2);
        assert_eq!(got[8].total_evaluations, 9);
        assert_eq!(caps[8], 17);
        assert!(check(states, quotas, &valid[..3]).is_err());
        for slot in [1, 4, 15, SLOTS, usize::MAX] {
            let mut invalid = valid.clone();
            invalid[3].slot = slot;
            assert!(check(states, quotas, &invalid).is_err());
        }
        let mut invalid = valid.clone();
        invalid[2].minimum = None;
        assert!(check(states, quotas, &invalid).is_err());
        let mut bad = valid.clone();
        bad[1].proposal_index = 2;
        assert!(check(states, quotas, &bad).is_err());
        for modify in [
            (|m: &mut StericHardMinimum| m.gradient_norm = f32::NAN) as fn(&mut StericHardMinimum),
            |m| m.box_penalty = -1.,
            |m| m.total_energy = 0.,
            |m| m.max_box_violation = 0.01,
            |m| m.pose.torsions.clear(),
            |m| m.pose.orientation = [0.; 4],
        ] {
            let mut invalid = valid.clone();
            modify(invalid[3].minimum.as_mut().unwrap());
            assert!(check(states, quotas, &invalid).is_err());
        }
        for (slot, n) in [(15, 1), (1, u32::MAX), (0, u32::MAX - 9)] {
            let mut q = quotas;
            q[slot] = n;
            assert!(check(states, q, &valid).is_err());
        }
        states[1].remaining_evals = 1;
        assert!(check(states, quotas, &valid).is_err());
    }
}
