//! Allocation-free CSA bank decisions in incumbent slot order.

use core::cmp::Ordering;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CsaRank {
    pub search_objective: f64,
    pub chain_id: u64,
    pub proposal_index: u64,
    pub candidate_id: u64,
}

const _: () = {
    use core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<CsaRank>() == 32 && align_of::<CsaRank>() == 8);
    assert!(offset_of!(CsaRank, candidate_id) == 24);
};

impl CsaRank {
    /// Matches the CPU order for finite objectives, including equal signed zeros.
    pub fn compare_finite(self, other: Self) -> Ordering {
        if self.search_objective < other.search_objective {
            Ordering::Less
        } else if self.search_objective > other.search_objective {
            Ordering::Greater
        } else {
            (self.chain_id, self.proposal_index, self.candidate_id).cmp(&(
                other.chain_id,
                other.proposal_index,
                other.candidate_id,
            ))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsaBankError {
    InvalidShape,
    InvalidCutoff,
    NonFiniteObjective,
    InvalidDistance,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CsaOffer {
    Inserted(usize),
    ReplacedNearest { slot: usize, rmsd_angstrom: f64 },
    ReplacedWorst(usize),
    Rejected,
}

impl CsaOffer {
    /// A successful offer writes this slot and clears its parent-used flag.
    pub const fn slot(self) -> Option<usize> {
        match self {
            Self::Inserted(slot)
            | Self::ReplacedNearest { slot, .. }
            | Self::ReplacedWorst(slot) => Some(slot),
            Self::Rejected => None,
        }
    }
}

/// Decide one offer using exact FP64 distances in incumbent slot order.
/// The caller supplies eligible candidates and commits each update before
/// measuring the next offer's distances.
pub fn bank_offer(
    incumbents: &[CsaRank],
    capacity: usize,
    candidate: CsaRank,
    distances: &[f64],
    cutoff: f64,
) -> Result<CsaOffer, CsaBankError> {
    if capacity == 0 || incumbents.len() > capacity || distances.len() != incumbents.len() {
        return Err(CsaBankError::InvalidShape);
    }
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(CsaBankError::InvalidCutoff);
    }
    if !candidate.search_objective.is_finite() {
        return Err(CsaBankError::NonFiniteObjective);
    }

    let mut nearest = 0;
    let mut best_distance = f64::INFINITY;
    let mut worst = 0;
    for (slot, (rank, &distance)) in incumbents.iter().zip(distances).enumerate() {
        if !distance.is_finite() || distance < 0.0 {
            return Err(CsaBankError::InvalidDistance);
        }
        if !rank.search_objective.is_finite() {
            return Err(CsaBankError::NonFiniteObjective);
        }
        // Strict comparison keeps the first nearest. The last equal rank is worst.
        if distance < best_distance {
            nearest = slot;
            best_distance = distance;
        }
        if !rank.compare_finite(incumbents[worst]).is_lt() {
            worst = slot;
        }
    }

    if best_distance < cutoff {
        return Ok(if candidate.compare_finite(incumbents[nearest]).is_lt() {
            CsaOffer::ReplacedNearest {
                slot: nearest,
                rmsd_angstrom: best_distance,
            }
        } else {
            CsaOffer::Rejected
        });
    }
    if incumbents.len() < capacity {
        return Ok(CsaOffer::Inserted(incumbents.len()));
    }
    Ok(if candidate.compare_finite(incumbents[worst]).is_lt() {
        CsaOffer::ReplacedWorst(worst)
    } else {
        CsaOffer::Rejected
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsaParentSelection {
    LowestEnergyUnused,
    RandomUnused(u64),
}

/// Pick and mark one parent. `chosen_this_round` contains the distinct slots
/// picked by earlier calls in this round. Call with a fresh random word only
/// for each requested random pick up to the number of bank members.
pub fn select_parent(
    incumbents: &[CsaRank],
    used: &mut [bool],
    chosen_this_round: &[usize],
    mode: CsaParentSelection,
) -> Result<Option<usize>, CsaBankError> {
    if incumbents.len() != used.len()
        || chosen_this_round.len() > used.len()
        || chosen_this_round
            .iter()
            .any(|&slot| used.get(slot) != Some(&true))
    {
        return Err(CsaBankError::InvalidShape);
    }
    if chosen_this_round.len() == used.len() {
        return Ok(None);
    }
    if incumbents.iter().any(|r| !r.search_objective.is_finite()) {
        return Err(CsaBankError::NonFiniteObjective);
    }

    if used.iter().all(|&flag| flag) {
        used.fill(false);
        for &slot in chosen_this_round {
            used[slot] = true;
        }
    }
    let pick = match mode {
        CsaParentSelection::LowestEnergyUnused => (0..used.len())
            .filter(|&slot| !used[slot])
            .min_by(|&a, &b| incumbents[a].compare_finite(incumbents[b])),
        CsaParentSelection::RandomUnused(word) => {
            let mut count = 0;
            for &flag in used.iter() {
                count += usize::from(!flag);
            }
            if count == 0 {
                return Ok(None);
            }
            // Match the reference's slot order and reduction of the draw.
            let mut rank = (word as usize) % count;
            let mut selected = None;
            for (slot, &flag) in used.iter().enumerate() {
                if !flag {
                    if rank == 0 {
                        selected = Some(slot);
                        break;
                    }
                    rank -= 1;
                }
            }
            selected
        }
    };
    if let Some(slot) = pick {
        used[slot] = true;
    }
    Ok(pick)
}
