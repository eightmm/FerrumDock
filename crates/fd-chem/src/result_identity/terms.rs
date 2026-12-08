//! The prepared-pair molecular evaluation term vocabulary.

use super::{Availability, EvaluationMode, IdentityError, ScoreComponent};
use fd_core::{ScoreDirection, ScoreUnit};

pub const SCORE_TERM_REGISTRY_VERSION: &str = "fd-score-terms-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermAvailability {
    /// A finite value or an explicitly unknown historical value.
    Measured,
    /// The producer may explicitly omit a calculation or reporting step.
    MayBeNotEvaluated,
    /// The quantity is optional in the underlying scientific inputs.
    MayBeNotApplicable,
    NotEvaluated,
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScoreTermDefinition {
    pub id: &'static str,
    pub unit: ScoreUnit,
    pub required: bool,
    pub availability: TermAvailability,
}

const fn energy(id: &'static str) -> ScoreTermDefinition {
    ScoreTermDefinition {
        id,
        unit: ScoreUnit::KcalPerMol,
        required: true,
        availability: TermAvailability::Measured,
    }
}

const fn dimensionless(id: &'static str) -> ScoreTermDefinition {
    ScoreTermDefinition {
        unit: ScoreUnit::Dimensionless,
        ..energy(id)
    }
}

impl ScoreTermDefinition {
    const fn availability(self, availability: TermAvailability) -> Self {
        Self {
            availability,
            ..self
        }
    }

    const fn optional(self) -> Self {
        Self {
            required: false,
            ..self
        }
    }

    pub(super) fn validate(self, component: &ScoreComponent<'_>) -> Result<(), IdentityError> {
        if component.unit != self.unit {
            return Err(IdentityError::Invalid(
                "score component unit disagrees with registry",
            ));
        }
        if component
            .reason
            .is_some_and(|reason| reason.trim().is_empty())
        {
            return Err(IdentityError::Invalid("blank score component reason"));
        }
        let valid = match (self.availability, component.value) {
            (TermAvailability::NotEvaluated, Availability::NotEvaluated)
            | (TermAvailability::Unsupported, Availability::Unsupported)
            | (TermAvailability::MayBeNotEvaluated, Availability::NotEvaluated)
            | (TermAvailability::MayBeNotApplicable, Availability::NotApplicable) => true,
            (
                TermAvailability::Measured
                | TermAvailability::MayBeNotEvaluated
                | TermAvailability::MayBeNotApplicable,
                Availability::Known(value),
            ) => value.is_finite() && component.reason.is_none(),
            (
                TermAvailability::Measured
                | TermAvailability::MayBeNotEvaluated
                | TermAvailability::MayBeNotApplicable,
                Availability::Unknown,
            ) => true,
            _ => false,
        };
        if !valid {
            return Err(IdentityError::Invalid(
                "invalid score component value or availability",
            ));
        }
        Ok(())
    }
}

use TermAvailability::{MayBeNotApplicable, MayBeNotEvaluated, NotEvaluated, Unsupported};

const VINA: &[ScoreTermDefinition] = &[
    energy("intermolecular"),
    energy("intramolecular"),
    energy("box_penalty"),
    energy("constraint_penalty"),
    energy("search_objective"),
    energy("intramolecular_reference").availability(MayBeNotEvaluated),
    dimensionless("vina_effective_torsions").availability(MayBeNotEvaluated),
    dimensionless("active_torsion_count").availability(MayBeNotEvaluated),
    dimensionless("reported_torsdof").availability(MayBeNotApplicable),
    dimensionless("rotational_weight").availability(MayBeNotEvaluated),
    dimensionless("conformational_divisor").availability(MayBeNotEvaluated),
    energy("reported_score").availability(MayBeNotEvaluated),
    energy("rank_energy").optional(),
];

const AD4: &[ScoreTermDefinition] = &[
    energy("intermolecular"),
    energy("intramolecular").availability(MayBeNotEvaluated),
    energy("intra_vdw").availability(MayBeNotEvaluated),
    energy("intra_hbond").availability(MayBeNotEvaluated),
    energy("intra_elec").availability(MayBeNotEvaluated),
    energy("intra_desolv").availability(MayBeNotEvaluated),
    energy("box_penalty").availability(MayBeNotEvaluated),
    energy("search_objective").availability(MayBeNotEvaluated),
    energy("torsional_penalty"),
    dimensionless("torsdof_used"),
    energy("reported_score"),
];

const AD4_INTER: &[ScoreTermDefinition] = &[
    energy("vdw"),
    energy("hbond"),
    energy("elec"),
    energy("desolv"),
    energy("unweighted_vdw").optional(),
    energy("unweighted_hbond").optional(),
    energy("unweighted_elec").optional(),
    energy("unweighted_desolv").optional(),
];

const FERRUM_PHYSICAL: &[ScoreTermDefinition] = &[
    energy("inter_lj_repulsive"),
    energy("inter_lj_attractive"),
    energy("inter_steric_barrier"),
    energy("intra_lj_repulsive"),
    energy("intra_lj_attractive"),
    energy("ferrum_physical_score").optional(),
    energy("box_penalty").availability(MayBeNotEvaluated),
    energy("search_objective").availability(MayBeNotEvaluated),
    energy("reported_score"),
];

const FERRUM_S1_COMMON: &[ScoreTermDefinition] = &[
    energy("interaction_hydrophobic"),
    energy("interaction_hydrogen_bond"),
    energy("interaction_screened_formal_charge"),
    energy("ferrum_interaction_score").optional(),
];

const FERRUM_S1_UNSUPPORTED: &[ScoreTermDefinition] = &[
    energy("pi_stacking").availability(Unsupported),
    energy("cation_pi").availability(Unsupported),
    energy("halogen_bond").availability(Unsupported),
    energy("metal_coordination").availability(Unsupported),
    energy("torsion_strain").availability(Unsupported),
];

const FERRUM_S2_EXTRA: &[ScoreTermDefinition] = &[
    energy("pi_stacking"),
    energy("cation_pi"),
    energy("halogen_bond"),
    energy("metal_coordination").availability(Unsupported),
    energy("torsion_strain").availability(Unsupported),
];

/// Terms for the given molecular scorer and mode in [`SCORE_TERM_REGISTRY_VERSION`].
/// The scorer's own version and parameters are independent provenance.
pub fn score_term_registry(
    profile: &str,
    mode: EvaluationMode,
) -> Result<impl Iterator<Item = ScoreTermDefinition>, IdentityError> {
    use EvaluationMode::{Direct, Grid, ImportedAutoGrid};
    let (base, extra, ferrum) = match (profile, mode) {
        ("vina" | "vinardo", Direct | Grid) => (VINA, &[][..], &[][..]),
        ("ad4", Direct | Grid | ImportedAutoGrid) => (AD4, AD4_INTER, &[][..]),
        ("ferrum-s0", Direct) => (FERRUM_PHYSICAL, &[][..], &[][..]),
        ("ferrum-s1", Direct) => (FERRUM_PHYSICAL, FERRUM_S1_COMMON, FERRUM_S1_UNSUPPORTED),
        ("ferrum-s2", Direct) => (FERRUM_PHYSICAL, FERRUM_S1_COMMON, FERRUM_S2_EXTRA),
        _ => {
            return Err(IdentityError::Invalid(
                "unregistered score profile or evaluation mode",
            ))
        }
    };
    let ad4_maps = profile == "ad4" && mode != Direct;
    let base = base.iter().copied().map(move |term| {
        if mode == ImportedAutoGrid && term.availability == MayBeNotEvaluated {
            // The imported-map pose evaluator always computes analytic ligand
            // pairs, the box penalty and the search objective.
            term.availability(TermAvailability::Measured)
        } else {
            term
        }
    });
    let extra = extra.iter().copied().map(move |term| {
        if ad4_maps {
            term.availability(NotEvaluated)
        } else {
            term
        }
    });
    Ok(base.chain(extra).chain(ferrum.iter().copied()))
}

pub(super) fn validate_scale(
    unit: ScoreUnit,
    direction: ScoreDirection,
) -> Result<(), IdentityError> {
    if unit != ScoreUnit::KcalPerMol || direction != ScoreDirection::LowerIsBetter {
        return Err(IdentityError::Invalid(
            "score unit or direction disagrees with registry",
        ));
    }
    Ok(())
}
