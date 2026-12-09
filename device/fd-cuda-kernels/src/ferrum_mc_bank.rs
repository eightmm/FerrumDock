//! Ordered candidate retention for direct S0 Monte Carlo.

use core::cmp::Ordering;

#[derive(Clone, Copy, Debug, Default)]
pub struct Emission {
    pub objective: f64,
    /// A solve was dispatched for this logical slot, even if it failed.
    pub attempted: bool,
    /// A local solve emitted a rankable result. Nonfinite rows remain ineligible.
    pub eligible: bool,
    pub feasible: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CandidateRef {
    pub receipt_index: usize,
    pub candidate_id: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct BankConfig {
    pub chains: usize,
    pub init_attempts: usize,
    pub proposals_per_chain: usize,
    pub heavy_atoms: usize,
    pub modes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankSpans {
    pub receipts: usize,
    /// Number of [x, y, z] groups in the flattened coordinates.
    pub coordinates: usize,
    pub pool: usize,
    pub ranked: usize,
    pub output: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankError {
    Shape,
    Overflow,
    DuplicateInitialization,
    ProposalWithoutInitialization,
    NonfiniteDistance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankResult {
    pub next_candidate_id: u64,
    pub output_len: usize,
    pub best: Option<CandidateRef>,
}

impl BankConfig {
    pub fn spans(self) -> Result<BankSpans, BankError> {
        if self.chains == 0 || self.init_attempts == 0 || self.heavy_atoms == 0 || self.modes == 0 {
            return Err(BankError::Shape);
        }
        let rounds = self
            .init_attempts
            .checked_add(self.proposals_per_chain)
            .ok_or(BankError::Overflow)?;
        let receipts = rounds.checked_mul(self.chains).ok_or(BankError::Overflow)?;
        let coordinates = receipts
            .checked_mul(self.heavy_atoms)
            .ok_or(BankError::Overflow)?;
        let capacity = self.modes.max(64);
        // Initialization can fill one slot per chain before the first prune.
        let pool = capacity
            .checked_mul(4)
            .and_then(|threshold| threshold.max(self.chains).checked_add(self.chains))
            .ok_or(BankError::Overflow)?
            .min(receipts);
        let max_bytes = isize::MAX as usize;
        if receipts > max_bytes / core::mem::size_of::<Emission>()
            || receipts > max_bytes / core::mem::size_of::<u64>()
            || coordinates > max_bytes / core::mem::size_of::<[f64; 3]>()
            || pool > max_bytes / core::mem::size_of::<CandidateRef>()
        {
            return Err(BankError::Overflow);
        }
        Ok(BankSpans {
            receipts,
            coordinates,
            pool,
            ranked: pool.min(capacity),
            output: pool.min(self.modes),
        })
    }
}

/// Replay immutable receipts in initialization retry order, then proposal order,
/// with ascending logical chain IDs inside each round. An unattempted slot must
/// be ineligible. Each receipt owns one consecutive heavy-coordinate group
/// sequence, including skipped and infeasible rows.
///
/// IDs map one-to-one to receipt rows, with zero marking ineligible rows.
/// Only the first `output_len` output entries are live. On error discard all
/// scratch and output contents.
pub fn replay_bank(
    config: BankConfig,
    receipts: &[Emission],
    heavy_coords: &[[f64; 3]],
    ids: &mut [u64],
    pool: &mut [CandidateRef],
    ranked: &mut [CandidateRef],
    output: &mut [CandidateRef],
) -> Result<BankResult, BankError> {
    let spans = config.spans()?;
    if receipts.len() != spans.receipts
        || heavy_coords.len() != spans.coordinates
        || ids.len() < spans.receipts
        || pool.len() < spans.pool
        || ranked.len() < spans.ranked
        || output.len() < spans.output
    {
        return Err(BankError::Shape);
    }
    let archive_capacity = config.modes.max(64);
    let prune_threshold = 4 * archive_capacity;
    let init_rows = config.init_attempts * config.chains;
    let mut result = BankResult {
        next_candidate_id: 1,
        output_len: 0,
        best: None,
    };
    let mut pool_len = 0;
    for (round, emissions) in receipts.chunks_exact(config.chains).enumerate() {
        let mut touched = false;
        for (chain, emission) in emissions.iter().enumerate() {
            let receipt_index = round * config.chains + chain;
            ids[receipt_index] = 0;
            if !emission.attempted {
                if emission.eligible {
                    return Err(BankError::Shape);
                }
                continue;
            }
            touched = true;
            let coords = coords_at(heavy_coords, config.heavy_atoms, receipt_index);
            if !emission.eligible
                || !emission.objective.is_finite()
                || !coords.iter().flatten().all(|v| v.is_finite())
            {
                continue;
            }
            let last_init_row = (round * config.chains).min(init_rows);
            let was_initialized = (chain..last_init_row)
                .step_by(config.chains)
                .any(|index| ids[index] != 0);
            match (was_initialized, round < config.init_attempts) {
                (true, true) => return Err(BankError::DuplicateInitialization),
                (false, false) => return Err(BankError::ProposalWithoutInitialization),
                _ => {}
            }

            let candidate = CandidateRef {
                receipt_index,
                candidate_id: result.next_candidate_id,
            };
            result.next_candidate_id = result
                .next_candidate_id
                .checked_add(1)
                .ok_or(BankError::Overflow)?;
            ids[receipt_index] = candidate.candidate_id;
            if result
                .best
                .is_none_or(|old| order(config, receipts, candidate, old).is_lt())
            {
                result.best = Some(candidate);
            }
            // Host MC records all feasible minima before deciding whether the
            // walker accepts the proposal.
            if emission.feasible {
                pool[pool_len] = candidate;
                pool_len += 1;
            }
        }
        if round >= config.init_attempts && touched && pool_len > prune_threshold {
            pool_len = select(
                config,
                receipts,
                heavy_coords,
                &mut pool[..pool_len],
                &mut ranked[..spans.ranked],
            )?;
            for (slot, &candidate) in pool[..pool_len].iter_mut().zip(&ranked[..pool_len]) {
                *slot = candidate;
            }
        }
    }

    result.output_len = select(
        config,
        receipts,
        heavy_coords,
        &mut pool[..pool_len],
        &mut output[..spans.output],
    )?;
    Ok(result)
}

fn coords_at(coords: &[[f64; 3]], atoms: usize, row: usize) -> &[[f64; 3]] {
    &coords[row * atoms..(row + 1) * atoms]
}

fn order(config: BankConfig, receipts: &[Emission], a: CandidateRef, b: CandidateRef) -> Ordering {
    let key = |row: CandidateRef| {
        let round = row.receipt_index / config.chains;
        let proposal = (round + 1).saturating_sub(config.init_attempts);
        (
            row.receipt_index % config.chains,
            proposal,
            row.candidate_id,
        )
    };
    (receipts[a.receipt_index].objective + 0.0)
        .total_cmp(&(receipts[b.receipt_index].objective + 0.0))
        .then_with(|| key(a).cmp(&key(b)))
}

fn sift_down(
    config: BankConfig,
    receipts: &[Emission],
    pool: &mut [CandidateRef],
    mut root: usize,
    end: usize,
) {
    while root < end / 2 {
        let left = 2 * root + 1;
        let right = left + 1;
        let child = if right < end && order(config, receipts, pool[left], pool[right]).is_lt() {
            right
        } else {
            left
        };
        if !order(config, receipts, pool[root], pool[child]).is_lt() {
            break;
        }
        pool.swap(root, child);
        root = child;
    }
}

fn select(
    config: BankConfig,
    receipts: &[Emission],
    heavy_coords: &[[f64; 3]],
    pool: &mut [CandidateRef],
    ranked: &mut [CandidateRef],
) -> Result<usize, BankError> {
    // Keep the device sort allocation-free and free of indirect calls.
    let len = pool.len();
    for root in (0..len / 2).rev() {
        sift_down(config, receipts, pool, root, len);
    }
    for end in (1..len).rev() {
        pool.swap(0, end);
        sift_down(config, receipts, pool, 0, end);
    }
    let mut kept = 0;
    for &candidate in pool.iter() {
        if kept == ranked.len() {
            break;
        }
        let mut distinct = true;
        for previous in &ranked[..kept] {
            if rmsd(
                coords_at(heavy_coords, config.heavy_atoms, candidate.receipt_index),
                coords_at(heavy_coords, config.heavy_atoms, previous.receipt_index),
            )? < 2.0
            {
                distinct = false;
                break;
            }
        }
        if distinct {
            ranked[kept] = candidate;
            kept += 1;
        }
    }
    Ok(kept)
}

fn rmsd(a: &[[f64; 3]], b: &[[f64; 3]]) -> Result<f64, BankError> {
    // Match fd-optim direct RMSD's atom order and round-before-cutoff rule.
    let mut sum = 0.0;
    for (a, b) in a.iter().zip(b) {
        let x = a[0] - b[0];
        let y = a[1] - b[1];
        let z = a[2] - b[2];
        #[cfg(test)]
        {
            sum += (x * x + y * y) + z * z;
        }
        #[cfg(not(test))]
        {
            use cuda_device::float::{add_rn_f64, mul_rn_f64};
            let xy = add_rn_f64(mul_rn_f64(x, x), mul_rn_f64(y, y));
            sum = add_rn_f64(sum, add_rn_f64(xy, mul_rn_f64(z, z)));
        }
    }
    #[cfg(test)]
    let distance = (sum / a.len() as f64).sqrt();
    #[cfg(not(test))]
    let distance =
        cuda_device::float::sqrt_rn_f64(cuda_device::float::div_rn_f64(sum, a.len() as f64));
    if distance.is_finite() {
        Ok(distance)
    } else {
        Err(BankError::NonfiniteDistance)
    }
}
