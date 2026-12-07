//! Allocation-free LGA population and feasible archive updates.
//!
//! Rows refer to caller-owned pose and coordinate buffers. Keep those rows
//! valid through every parent, best-state and archive consumer.

use core::cmp::Ordering;

use crate::population_lga::compare_fitness;

/// A completed, eligible score receipt. A failed receipt has no scored row.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LgaScoredRow {
    pub row: u32,
    pub objective: f64,
    pub feasible: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LgaCandidate {
    pub scored: LgaScoredRow,
    pub slot: usize,
    pub generation: usize,
    pub id: u64,
}

impl LgaCandidate {
    fn objective_order(self, other: Self) -> Ordering {
        (self.scored.objective + 0.0)
            .total_cmp(&(other.scored.objective + 0.0))
            .then_with(|| {
                (self.slot, self.generation, self.id).cmp(&(other.slot, other.generation, other.id))
            })
    }

    pub(crate) fn fitness_order(self, other: Self) -> Ordering {
        compare_fitness(self.scored.feasible, other.scored.feasible, || {
            self.objective_order(other)
        })
    }

    fn valid(self) -> bool {
        self.scored.objective.is_finite() && self.id != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LgaUpdateError {
    Population,
    InvalidCandidate,
    CandidateIdOverflow,
    Archive,
    Distance,
}

fn stable_order(
    rows: &mut [LgaCandidate],
    compare: impl Fn(LgaCandidate, LgaCandidate) -> Ordering,
) {
    // Population and archive sizes bound the number of resident entries.
    // Insertion sort preserves exact ties with no additional stack or heap.
    for i in 1..rows.len() {
        let item = rows[i];
        let mut j = i;
        while j > 0 && compare(item, rows[j - 1]).is_lt() {
            rows[j] = rows[j - 1];
            j -= 1;
        }
        rows[j] = item;
    }
}

/// Order the population before tournaments and elite selection. Initialization
/// admits only feasible rows, but the comparator also orders mixed input.
pub fn order_population(rows: &mut [LgaCandidate]) -> Result<(), LgaUpdateError> {
    if !rows.iter().all(|row| row.valid()) {
        return Err(LgaUpdateError::InvalidCandidate);
    }
    stable_order(rows, LgaCandidate::fitness_order);
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LgaGeneration {
    pub index: usize,
    pub elite_count: usize,
    pub next_candidate_id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LgaGenerationUpdate {
    pub population_len: usize,
    pub next_candidate_id: u64,
}

/// Fill a next-population buffer whose length is the configured target size.
/// The immutable parents are in the order returned by [`order_population`].
/// Children cover the attempted prefix after effective elites. A missing
/// result in that prefix is a failed attempt, and a missing suffix never ran.
/// Reassemble split batches by logical slot before applying this update.
/// The observer receives all completed scores with their canonical IDs in
/// logical slot order, including infeasible children. Commit the population
/// prefix only on success. An observer error can leave a prefix of decisions
/// and observations and terminates this update.
pub fn replace_generation(
    generation: LgaGeneration,
    parents: &[LgaCandidate],
    children: &[Option<LgaScoredRow>],
    next: &mut [LgaCandidate],
    mut observe: impl FnMut(LgaCandidate) -> Result<(), LgaUpdateError>,
) -> Result<LgaGenerationUpdate, LgaUpdateError> {
    let size = next.len();
    let elites = generation.elite_count.min(parents.len());
    if parents.is_empty()
        || parents.len() > size
        || generation.elite_count >= size
        || generation.index == 0
        || generation.next_candidate_id == 0
        || children.len() > size - elites
    {
        return Err(LgaUpdateError::Population);
    }
    if parents.iter().any(|parent| {
        !parent.valid()
            || !parent.scored.feasible
            || parent.generation >= generation.index
            || parent.id >= generation.next_candidate_id
    }) || children
        .iter()
        .flatten()
        .any(|row| !row.objective.is_finite())
    {
        return Err(LgaUpdateError::InvalidCandidate);
    }
    if parents
        .windows(2)
        .any(|pair| pair[0].fitness_order(pair[1]).is_gt())
    {
        return Err(LgaUpdateError::Population);
    }
    let end_id = generation
        .next_candidate_id
        .checked_add(children.iter().flatten().count() as u64)
        .ok_or(LgaUpdateError::CandidateIdOverflow)?;

    next[..elites].copy_from_slice(&parents[..elites]);
    let mut id = generation.next_candidate_id;
    let mut used = elites;
    for slot in elites..size {
        let ordinal = slot - elites;
        let fallback = || {
            parents
                .get(slot)
                .unwrap_or_else(|| &parents[ordinal % parents.len()])
        };
        let retained = match children.get(ordinal) {
            Some(Some(scored)) => {
                let child = LgaCandidate {
                    scored: *scored,
                    slot,
                    generation: generation.index,
                    id,
                };
                id += 1;
                observe(child)?;
                if child.scored.feasible {
                    next[used] = child;
                    used += 1;
                    continue;
                }
                fallback()
            }
            Some(None) => fallback(),
            None => match parents.get(slot) {
                Some(parent) => parent,
                None => break,
            },
        };
        next[used] = LgaCandidate { slot, ..*retained };
        used += 1;
    }
    Ok(LgaGenerationUpdate {
        population_len: used,
        next_candidate_id: end_id,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct LgaArchivePolicy {
    pub rmsd_cutoff: f64,
    pub energy_window: Option<f64>,
}

impl LgaArchivePolicy {
    fn valid(self) -> bool {
        self.rmsd_cutoff.is_finite()
            && self.rmsd_cutoff >= 0.0
            && self
                .energy_window
                .is_none_or(|window| window.is_finite() && window >= 0.0)
    }
}

/// Sort feasible candidates by objective and stable IDs, then select greedy
/// receptor-frame direct-RMSD representatives into the front of the buffer.
/// Candidates exactly at the cutoff or energy-window limit are eligible.
/// The caller supplies validated rows in one retained-heavy-atom layout. Its
/// distance operation must follow the exact direct-RMSD reference and signal
/// invalid coordinate arithmetic. Treat the buffer as scratch on error.
pub fn select_feasible_archive(
    rows: &mut [LgaCandidate],
    max_modes: usize,
    policy: LgaArchivePolicy,
    direct_rmsd: impl FnMut(u32, u32) -> Option<f64>,
) -> Result<usize, LgaUpdateError> {
    select_with_certificate(rows, max_modes, policy, 0, direct_rmsd)
}

fn select_with_certificate(
    rows: &mut [LgaCandidate],
    max_modes: usize,
    policy: LgaArchivePolicy,
    certified_through: u64,
    mut direct_rmsd: impl FnMut(u32, u32) -> Option<f64>,
) -> Result<usize, LgaUpdateError> {
    if max_modes == 0 || !policy.valid() {
        return Err(LgaUpdateError::Archive);
    }
    if rows.iter().any(|row| !row.valid() || !row.scored.feasible) {
        return Err(LgaUpdateError::InvalidCandidate);
    }
    stable_order(rows, LgaCandidate::objective_order);
    let limit = rows
        .first()
        .zip(policy.energy_window)
        .map(|(row, window)| row.scored.objective + window);

    let mut retained = 0;
    for cursor in 0..rows.len() {
        let offer = rows[cursor];
        if limit.is_some_and(|limit| offer.scored.objective > limit) {
            break;
        }
        let mut distinct = true;
        for incumbent in &rows[..retained] {
            if offer.id <= certified_through && incumbent.id <= certified_through {
                continue;
            }
            let distance = direct_rmsd(offer.scored.row, incumbent.scored.row)
                .filter(|distance| distance.is_finite() && *distance >= 0.0)
                .ok_or(LgaUpdateError::Distance)?;
            if distance < policy.rmsd_cutoff {
                distinct = false;
                break;
            }
        }
        if distinct {
            rows[retained] = offer;
            retained += 1;
            if retained == max_modes {
                break;
            }
        }
    }
    Ok(retained)
}

/// Per-task best and archive metadata over fixed caller-owned storage.
/// Archive entries remain in offer order until a capacity prune is needed.
pub struct LgaSearchRecords<'a> {
    archive: &'a mut [LgaCandidate],
    scratch: &'a mut [LgaCandidate],
    len: usize,
    best: Option<LgaCandidate>,
    policy: LgaArchivePolicy,
}

impl<'a> LgaSearchRecords<'a> {
    /// Restore the state before a generation or start with an empty prefix
    /// and no best candidate. Scratch requires one spare slot above capacity.
    pub fn new(
        archive: &'a mut [LgaCandidate],
        scratch: &'a mut [LgaCandidate],
        len: usize,
        best: Option<LgaCandidate>,
        policy: LgaArchivePolicy,
    ) -> Result<Self, LgaUpdateError> {
        if archive.is_empty()
            || len > archive.len()
            || scratch.len() <= archive.len()
            || !policy.valid()
        {
            return Err(LgaUpdateError::Archive);
        }
        if best.is_some_and(|row| !row.valid())
            || archive[..len].iter().any(|row| {
                !row.valid()
                    || !row.scored.feasible
                    || best.is_none_or(|incumbent| row.objective_order(incumbent).is_lt())
            })
        {
            return Err(LgaUpdateError::InvalidCandidate);
        }
        Ok(Self {
            archive,
            scratch,
            len,
            best,
            policy,
        })
    }

    /// Best is ranked independently of box feasibility and RMSD.
    pub fn best(&self) -> Option<LgaCandidate> {
        self.best
    }

    pub fn archive(&self) -> &[LgaCandidate] {
        &self.archive[..self.len]
    }

    /// Record a scored seed or child. Each feasible insertion that would
    /// exceed capacity prunes immediately. A distance error leaves the
    /// previously committed archive and best intact.
    pub fn observe(
        &mut self,
        candidate: LgaCandidate,
        direct_rmsd: impl FnMut(u32, u32) -> Option<f64>,
    ) -> Result<(), LgaUpdateError> {
        self.observe_with_certificate(candidate, &mut 0, direct_rmsd)
    }

    /// With immutable payloads and increasing offer IDs above every restored
    /// ID, a successful prune certifies all surviving pairs as distinct.
    /// Start at zero on restore and retain the certificate only for this cohort.
    pub(crate) fn observe_with_certificate(
        &mut self,
        candidate: LgaCandidate,
        certified_through: &mut u64,
        direct_rmsd: impl FnMut(u32, u32) -> Option<f64>,
    ) -> Result<(), LgaUpdateError> {
        if !candidate.valid() {
            return Err(LgaUpdateError::InvalidCandidate);
        }
        if candidate.scored.feasible {
            let capacity = self.archive.len();
            if self.len < capacity {
                self.archive[self.len] = candidate;
                self.len += 1;
            } else {
                let offered = &mut self.scratch[..=capacity];
                offered[..capacity].copy_from_slice(self.archive);
                offered[capacity] = candidate;
                let len = select_with_certificate(
                    offered,
                    capacity,
                    self.policy,
                    *certified_through,
                    direct_rmsd,
                )?;
                *certified_through = candidate.id;
                self.archive[..len].copy_from_slice(&offered[..len]);
                self.len = len;
            }
        }
        if self
            .best
            .is_none_or(|best| candidate.objective_order(best).is_lt())
        {
            self.best = Some(candidate);
        }
        Ok(())
    }
}
