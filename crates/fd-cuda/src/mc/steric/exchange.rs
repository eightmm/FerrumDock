//! Bounded research primitive, not an implicit part of a v1 interval.
use super::*;
use crate::CudaBuffer;
use std::sync::Arc;

pub(crate) struct Buffers {
    pub thresholds: CudaBuffer<f64>,
    pub outcomes: CudaBuffer<u32>,
}

/// The snapshot counts both destination evaluations even for invalid pairs.
/// In addition to the ordinary snapshot, each launch uploads 128 B of thresholds
/// and reads 64 B of receipts; these synchronous transfers are outside kernel_ms.
pub struct StericExchange {
    pub snapshot: McChunkResult,
    pub attempted_pairs: u32,
    pub accepted_pairs: u32,
    pub invalid_destinations: u32,
}

impl GpuStericEpoch<'_> {
    /// Exchange even or odd disjoint neighbours after a settled interval. The
    /// controller supplies independent open-unit draws indexed by left slot;
    /// neither the slot's MC stream nor its best state moves with the walker.
    pub fn exchange(
        &mut self,
        odd: bool,
        draws: [f64; SLOTS],
    ) -> Result<StericExchange, CudaError> {
        const BAD: CudaError = CudaError::InvalidInput("invalid steric exchange receipt");
        let w = &mut self.workspace;
        if w.in_flight
            || w.poisoned
            || w.launch_generation == 0
            || draws.iter().any(|&u| !(0. < u && u < 1.))
        {
            return Err(CudaError::InvalidInput(
                "steric exchange needs a settled interval and open-unit draws",
            ));
        }
        let buffers = Buffers {
            thresholds: CudaBuffer::alloc(Arc::clone(&w.context), SLOTS)?,
            outcomes: CudaBuffer::alloc(Arc::clone(&w.context), SLOTS)?,
        };
        buffers
            .thresholds
            .copy_from_slice(&draws.map(|u| u.ln() * f64::from(self.options.temperature_energy)))?;
        let before = self.last_states;
        w.cuda.as_mut().ok_or(BAD)?.exchange = Some(buffers);
        let result = self.advance(u32::from(odd));
        let w = &mut self.workspace;
        let buffers = w.cuda.as_mut().and_then(|c| c.exchange.take()).ok_or(BAD)?;
        let snapshot = result?;
        w.poisoned = true;
        let mut codes = [0; SLOTS];
        buffers.outcomes.copy_to_slice(&mut codes)?;
        let mut accepted = 0;
        let mut attempted = 0;
        for (i, mut expected) in before.into_iter().enumerate() {
            let j = i ^ if odd { 3 } else { 1 };
            let active = (!odd || matches!(i % 4, 1 | 2))
                && [i, j]
                    .iter()
                    .all(|&k| before[k].initialized == 1 && before[k].remaining_evals > 1);
            if active != (codes[i] != 0) || codes[i] > 3 || (codes[i] == 3) != (codes[j] == 3) {
                return Err(BAD);
            }
            let after = self.last_states[i];
            if active {
                attempted += 1;
                expected.remaining_evals -= 1;
                expected.total_evaluations += 1;
            }
            if codes[i] == 3 {
                accepted += 1;
                expected.cur_total_energy = after.cur_total_energy;
                expected.cur_inter_energy = after.cur_inter_energy;
                expected.cur_intra_energy = after.cur_intra_energy;
                expected.cur_box_penalty = after.cur_box_penalty;
                expected.cur_max_box_violation = after.cur_max_box_violation;
                expected.cur_grad_norm = after.cur_grad_norm;
                if !after.cur_total_energy.is_finite()
                    || after.cur_max_box_violation > self.options.feasibility_tolerance
                {
                    return Err(BAD);
                }
            }
            if expected != after {
                return Err(BAD);
            }
        }
        w.poisoned = false;
        Ok(StericExchange {
            snapshot,
            attempted_pairs: attempted / 2,
            accepted_pairs: accepted / 2,
            invalid_destinations: codes.iter().filter(|&&x| x == 1).count() as u32,
        })
    }
}
