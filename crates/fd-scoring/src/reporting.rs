//! Vina-form reported-score transformation:
//!
//! `reported = (E_inter + E_intra - E_intra_ref) / (1 + w_rot * N_eff)`.
//!
//! The form, the default `w_rot` and the mode-dependent reference follow the
//! repository specification (`docs/chemistry-and-scoring.md` section 6), which
//! pins AutoDock Vina commit `bb64e5e26b520569a86360d69248069b5e665b3f`.
//!
//! Unsupported differences: pair energies are analytic rather than interpolated
//! from upstream's precomputed spline tables; no comparison with an upstream
//! binary has been run; flexible receptor residues are not supported. The value
//! is therefore not an established Vina affinity. Box and constraint penalties
//! are carried for inspection and never enter the reported score.

use crate::{EnergyBreakdown, EvaluationMode};
use fd_core::{EvalError, ScoreDirection};

pub const VINA_ROTATIONAL_WEIGHT: f64 = 0.05846;

/// Which intramolecular energy is subtracted as the reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReportingMode {
    /// The scored pose's own intramolecular energy.
    ScoreOnly,
    /// The intramolecular energy of the selected best docking pose, computed
    /// under the same scorer and evaluation settings.
    Docking { best_pose_intra_energy: f64 },
}

/// Three distinct torsion quantities; only `vina_effective_torsions` enters the
/// transformation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorsionAccounting {
    pub vina_effective_torsions: f64,
    pub active_torsion_count: usize,
    pub reported_torsdof: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReportedScore {
    pub intermolecular: f64,
    pub intramolecular: f64,
    pub intramolecular_reference: f64,
    pub box_penalty: f64,
    pub constraint_penalty: f64,
    pub search_objective: f64,
    pub vina_effective_torsions: f64,
    pub active_torsion_count: usize,
    pub reported_torsdof: Option<usize>,
    pub rotational_weight: f64,
    pub conformational_divisor: f64,
    pub reported_score: f64,
    pub direction: ScoreDirection,
    pub evaluation_mode: EvaluationMode,
}

/// Transform a breakdown. Pass [`VINA_ROTATIONAL_WEIGHT`] for the default.
pub fn report_score(
    breakdown: &EnergyBreakdown,
    mode: ReportingMode,
    torsions: TorsionAccounting,
    rotational_weight: f64,
) -> Result<ReportedScore, EvalError> {
    let intramolecular_reference = match mode {
        ReportingMode::ScoreOnly => breakdown.intramolecular,
        ReportingMode::Docking {
            best_pose_intra_energy,
        } => best_pose_intra_energy,
    };
    if ![
        breakdown.intermolecular,
        breakdown.intramolecular,
        breakdown.box_penalty,
        breakdown.constraint_penalty,
        breakdown.search_objective,
        intramolecular_reference,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(EvalError::NonFinite("reported-score input"));
    }
    let effective = torsions.vina_effective_torsions;
    if ![effective, rotational_weight]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.0)
    {
        return Err(EvalError::InvalidInput(
            "effective torsions and rotational weight must be finite and non-negative",
        ));
    }
    let conformational_divisor = 1.0 + rotational_weight * effective;
    let reported_score = (breakdown.intermolecular + breakdown.intramolecular
        - intramolecular_reference)
        / conformational_divisor;
    if !conformational_divisor.is_finite() || !reported_score.is_finite() {
        return Err(EvalError::NonFinite("reported score"));
    }
    Ok(ReportedScore {
        intermolecular: breakdown.intermolecular,
        intramolecular: breakdown.intramolecular,
        intramolecular_reference,
        box_penalty: breakdown.box_penalty,
        constraint_penalty: breakdown.constraint_penalty,
        search_objective: breakdown.search_objective,
        vina_effective_torsions: effective,
        active_torsion_count: torsions.active_torsion_count,
        reported_torsdof: torsions.reported_torsdof,
        rotational_weight,
        conformational_divisor,
        reported_score,
        direction: ScoreDirection::LowerIsBetter,
        evaluation_mode: breakdown.evaluation_mode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BREAKDOWN: EnergyBreakdown = EnergyBreakdown {
        intermolecular: -6.0,
        intramolecular: -0.5,
        box_penalty: 100.0,
        constraint_penalty: 7.0,
        search_objective: 100.5,
        evaluation_mode: EvaluationMode::Grid,
    };
    const TORSIONS: TorsionAccounting = TorsionAccounting {
        vina_effective_torsions: 1.5,
        active_torsion_count: 2,
        reported_torsdof: Some(1),
    };

    #[test]
    fn mode_selects_the_reference_and_penalties_never_leak() {
        let divisor = 1.0 + 0.05846 * 1.5;
        let score = report_score(
            &BREAKDOWN,
            ReportingMode::ScoreOnly,
            TORSIONS,
            VINA_ROTATIONAL_WEIGHT,
        )
        .unwrap();
        assert_eq!(score.intramolecular_reference, -0.5);
        assert!((score.conformational_divisor - divisor).abs() < 1e-15);
        assert!((score.reported_score - -6.0 / divisor).abs() < 1e-14);
        assert_eq!((score.box_penalty, score.constraint_penalty), (100.0, 7.0));
        assert_eq!(score.search_objective, 100.5);
        assert_eq!(score.direction, ScoreDirection::LowerIsBetter);
        assert_eq!(score.evaluation_mode, EvaluationMode::Grid);

        let docking = report_score(
            &BREAKDOWN,
            ReportingMode::Docking {
                best_pose_intra_energy: -1.25,
            },
            TORSIONS,
            VINA_ROTATIONAL_WEIGHT,
        )
        .unwrap();
        assert!((docking.reported_score - (-6.0 - 0.5 + 1.25) / divisor).abs() < 1e-14);

        let mut unpenalized = BREAKDOWN;
        unpenalized.box_penalty = 0.0;
        unpenalized.constraint_penalty = 0.0;
        assert_eq!(
            report_score(
                &unpenalized,
                ReportingMode::ScoreOnly,
                TORSIONS,
                VINA_ROTATIONAL_WEIGHT
            )
            .unwrap()
            .reported_score,
            score.reported_score
        );
    }

    #[test]
    fn invalid_reporting_inputs_are_rejected() {
        let docking = ReportingMode::Docking {
            best_pose_intra_energy: f64::NAN,
        };
        assert!(report_score(&BREAKDOWN, docking, TORSIONS, VINA_ROTATIONAL_WEIGHT).is_err());
        for weight in [-0.1, f64::NAN, f64::INFINITY] {
            assert!(report_score(&BREAKDOWN, ReportingMode::ScoreOnly, TORSIONS, weight).is_err());
        }
        let mut torsions = TORSIONS;
        torsions.vina_effective_torsions = -1.0;
        assert!(report_score(
            &BREAKDOWN,
            ReportingMode::ScoreOnly,
            torsions,
            VINA_ROTATIONAL_WEIGHT
        )
        .is_err());
    }
}
