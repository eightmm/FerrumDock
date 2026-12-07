//! CSA parent and child planning against the ordered pre-round bank.

use crate::population_csa::{self, CsaBankError, CsaParentSelection, CsaRank};
use crate::population_rng::PopulationRng;
use crate::population_rng::{PHASE_MOVE_SELECTION, PHASE_MOVE_VALUE};

const CSA_STREAM_DOMAIN: u64 = 0xc5a0_0000_0000_0001;
const MAX_SPHERE_PAIRS: usize = 64;

pub(crate) struct CsaStreams {
    seed: u64,
    domain_hash: u64,
}

pub(crate) struct CsaMoveConfig {
    pub(crate) mutation_weight: f64,
    pub(crate) crossover_weight: f64,
    pub(crate) translation_probability: f64,
    pub(crate) rotation_probability: f64,
    pub(crate) torsion_probability: f64,
    pub(crate) translation_step_angstrom: f64,
    pub(crate) rotation_step_rad: f64,
    pub(crate) torsion_step_rad: f64,
}

/// Accepted Marsaglia sample. To recover the unit axis, use
/// `[x * factor, y * factor, 1 - 2 * s]` with `factor = 2 * sqrt(1 - s)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CsaSphereSample {
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum CsaChildMove {
    /// Keep the parent root frame and take every torsion from this partner.
    Crossover { partner_slot: usize },
    /// Add the unit direction scaled by `max_distance_angstrom * cbrt(radial_unit)`.
    Translation {
        direction: CsaSphereSample,
        max_distance_angstrom: f64,
        radial_unit: f64,
    },
    /// Left-multiply the parent rotation by the world-frame axis-angle move.
    Rotation {
        axis: CsaSphereSample,
        angle_rad: f64,
    },
    /// Add the delta at this torsion and wrap it into `(-pi, pi]`.
    Torsion { torsion_slot: usize, delta_rad: f64 },
}

impl CsaStreams {
    pub(crate) const fn new(seed: u64, ligand_identity_hash: u64) -> Self {
        Self {
            seed,
            domain_hash: ligand_identity_hash ^ CSA_STREAM_DOMAIN,
        }
    }

    /// Write the selected pre-round bank slots into the output prefix. The
    /// output length is the requested count. `used` persists between rounds.
    /// Rounds are 1-based, and random selection consumes one word per selected
    /// parent from the stream reserved for this round.
    pub(crate) fn plan_parents(
        &self,
        round: u64,
        ranks: &[CsaRank],
        used: &mut [bool],
        random_unused: bool,
        parents: &mut [usize],
    ) -> Result<usize, CsaBankError> {
        if used.len() != ranks.len() {
            return Err(CsaBankError::InvalidShape);
        }
        let count = ranks.len().min(parents.len());
        let mut random = random_unused.then(|| self.derive(0, PHASE_MOVE_SELECTION, round, 0));
        for pick in 0..count {
            let mode = match &mut random {
                Some(rng) => CsaParentSelection::RandomUnused(rng.next_u64()),
                None => CsaParentSelection::LowestEnergyUnused,
            };
            parents[pick] = population_csa::select_parent(ranks, used, &parents[..pick], mode)?
                .ok_or(CsaBankError::InvalidShape)?;
        }
        Ok(count)
    }

    /// Plan one child from validated CSA settings. Round and child ordinal are
    /// 1-based. The parent's pre-round slot selects the child streams so
    /// dispatch may split a round without changing its proposals.
    ///
    /// Return `None` for invalid coordinates or a rigid-pose roulette that
    /// falls past both rigid moves due to floating-point endpoint rounding.
    /// Also fail if no sphere sample is accepted within the bounded draw loop.
    #[inline(always)]
    pub(crate) fn plan_child(
        &self,
        round: u64,
        parent_slot: usize,
        child_ordinal: u64,
        bank_len: usize,
        torsions: usize,
        config: &CsaMoveConfig,
    ) -> Option<CsaChildMove> {
        if round == 0 || child_ordinal == 0 || parent_slot >= bank_len {
            return None;
        }
        let mut selection = self.derive(parent_slot, PHASE_MOVE_SELECTION, round, child_ordinal);
        let mut values = self.derive(parent_slot, PHASE_MOVE_VALUE, round, child_ordinal);
        // Only eligible children consume an operator draw before mutation roulette.
        if torsions > 0
            && bank_len > 1
            && selection.next_f64_unit() * (config.mutation_weight + config.crossover_weight)
                >= config.mutation_weight
        {
            let offset = 1 + (values.next_u64() as usize) % (bank_len - 1);
            let until_wrap = bank_len - parent_slot;
            let partner_slot = if offset < until_wrap {
                parent_slot + offset
            } else {
                offset - until_wrap
            };
            return Some(CsaChildMove::Crossover { partner_slot });
        }

        let rigid_probability = config.translation_probability + config.rotation_probability;
        let torsion_probability = if torsions == 0 {
            0.0
        } else {
            config.torsion_probability
        };
        let choice = selection.next_f64_unit() * (rigid_probability + torsion_probability);
        if choice < config.translation_probability {
            Some(CsaChildMove::Translation {
                direction: sphere_sample(&mut values)?,
                max_distance_angstrom: config.translation_step_angstrom,
                radial_unit: values.next_f64_unit(),
            })
        } else if choice < rigid_probability {
            Some(CsaChildMove::Rotation {
                axis: sphere_sample(&mut values)?,
                angle_rad: signed_delta(&mut values, config.rotation_step_rad),
            })
        } else if torsions > 0 {
            Some(CsaChildMove::Torsion {
                torsion_slot: (values.next_u64() as usize) % torsions,
                delta_rad: signed_delta(&mut values, config.torsion_step_rad),
            })
        } else {
            None
        }
    }

    #[inline(always)]
    fn derive(&self, slot: usize, phase: u64, round: u64, child_ordinal: u64) -> PopulationRng {
        PopulationRng::derive(
            self.seed,
            self.domain_hash,
            slot as u64,
            phase,
            round,
            child_ordinal,
        )
    }
}

#[inline(always)]
fn sphere_sample(values: &mut PopulationRng) -> Option<CsaSphereSample> {
    for _ in 0..MAX_SPHERE_PAIRS {
        let x = 2.0 * values.next_f64_unit() - 1.0;
        let y = 2.0 * values.next_f64_unit() - 1.0;
        let s = x * x + y * y;
        if s > 0.0 && s < 1.0 {
            return Some(CsaSphereSample { x, y, s });
        }
    }
    None
}

#[inline(always)]
fn signed_delta(values: &mut PopulationRng, step: f64) -> f64 {
    let low = -step;
    low + (step - low) * values.next_f64_unit()
}
