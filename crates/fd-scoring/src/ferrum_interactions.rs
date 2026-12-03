//! EFF-Interaction-inspired S1 building blocks. Feature membership is explicit,
//! not inferred from XS labels. Only hydrophobic saturation and screened
//! formal-charge groups are enabled here; directional chemistry is separate.
use crate::custom::QuinticSwitch;
use crate::ferrum::FerrumAtom;
use fd_core::{EvalError, Vec3};
use std::collections::BTreeSet;

pub const INTERACTION_ID: &str = "ferrum-interactions-eff-v1.6-partial-v1";
const OCCUPANCY_FACTOR: f64 = 1.0 - 1e-7;

#[derive(Clone, Debug, PartialEq)]
pub struct ChargeGroup {
    /// Disjoint member indices and normalized, positive center weights.
    pub members: Vec<(usize, f64)>,
    /// Only explicit signed unit formal-charge groups are supported here.
    pub charge: i8,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct InteractionFeatures {
    pub hydrophobes: Vec<usize>,
    pub charge_groups: Vec<ChargeGroup>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InteractionEvaluation {
    pub hydrophobic: f64,
    pub screened_formal_charge: f64,
    pub ligand_gradients: Vec<Vec3>,
}

fn validate_features(
    atoms: &[FerrumAtom],
    features: &InteractionFeatures,
) -> Result<Vec<Vec3>, EvalError> {
    if atoms.is_empty() || atoms.iter().any(|a| !a.position.is_finite()) {
        return Err(EvalError::InvalidInput("invalid interaction coordinates"));
    }
    let mut seen = BTreeSet::new();
    for &i in &features.hydrophobes {
        if i >= atoms.len() || !seen.insert(i) {
            return Err(EvalError::InvalidInput("invalid or duplicate hydrophobe"));
        }
    }
    let mut seen = BTreeSet::new();
    let mut centers = Vec::new();
    for group in &features.charge_groups {
        if !matches!(group.charge, -1 | 1) || group.members.is_empty() {
            return Err(EvalError::InvalidInput("invalid formal charge group"));
        }
        let mut center = Vec3::ZERO;
        let mut sum = 0.0;
        for &(i, w) in &group.members {
            if i >= atoms.len() || !seen.insert(i) || !w.is_finite() || w <= 0.0 {
                return Err(EvalError::InvalidInput("invalid charge group member"));
            }
            sum += w;
            center = center + atoms[i].position * w;
        }
        if (sum - 1.0).abs() > 1e-12 || !center.is_finite() {
            return Err(EvalError::InvalidInput(
                "charge group weights must sum to one",
            ));
        }
        centers.push(center);
    }
    Ok(centers)
}

/// Stable soft-OR per ligand hydrophobe and screened formal-charge group energy.
/// Empty feature lists are an explicit caller assertion of absence; this is
/// not a complete feature extractor or the full EFF interaction scorer.
pub fn evaluate(
    receptor: &[FerrumAtom],
    ligand: &[FerrumAtom],
    rec_features: &InteractionFeatures,
    lig_features: &InteractionFeatures,
) -> Result<InteractionEvaluation, EvalError> {
    let rec_centers = validate_features(receptor, rec_features)?;
    let lig_centers = validate_features(ligand, lig_features)?;
    let hydro_switch = QuinticSwitch::new(3.5, 4.5)?;
    // EFF uses a switch on squared distance for group electrostatics.
    let charge_switch = QuinticSwitch::new(64.0, 100.0)?;
    let mut hydrophobic = 0.0;
    let mut screened_formal_charge = 0.0;
    let mut gradients = vec![Vec3::ZERO; ligand.len()];
    for &i in &lig_features.hydrophobes {
        let mut log_unoccupied = 0.0;
        let mut log_gradient = Vec3::ZERO;
        for &j in &rec_features.hydrophobes {
            let delta = ligand[i].position - receptor[j].position;
            let r = delta.norm();
            if !r.is_finite() {
                return Err(EvalError::NonFinite("hydrophobe distance"));
            }
            let (q, dq) = hydro_switch.value_and_derivative(r);
            let scaled = OCCUPANCY_FACTOR * q.clamp(0.0, 1.0);
            log_unoccupied += (-scaled).ln_1p();
            if dq != 0.0 {
                log_gradient =
                    log_gradient + delta * (-OCCUPANCY_FACTOR * dq / (r * (1.0 - scaled)));
            }
        }
        hydrophobic += 0.25 * log_unoccupied.exp_m1();
        gradients[i] = gradients[i] + log_gradient * (0.25 * log_unoccupied.exp());
    }
    for (i, group) in lig_features.charge_groups.iter().enumerate() {
        let mut group_gradient = Vec3::ZERO;
        for (j, rec_group) in rec_features.charge_groups.iter().enumerate() {
            let delta = lig_centers[i] - rec_centers[j];
            let r2 = delta.norm_sq();
            if !r2.is_finite() {
                return Err(EvalError::NonFinite("charge group distance"));
            }
            if r2 >= 100.0 {
                continue;
            }
            let rho = (r2 + 0.75_f64.powi(2)).sqrt();
            let amplitude = (332.06371 / 78.5) * f64::from(group.charge * rec_group.charge);
            let raw = amplitude * (-0.127 * rho).exp() / rho;
            let (s, ds) = charge_switch.value_and_derivative(r2);
            screened_formal_charge += s * raw;
            group_gradient =
                group_gradient + delta * (2.0 * ds * raw - s * raw * (0.127 + 1.0 / rho) / rho);
        }
        for &(atom, weight) in &group.members {
            gradients[atom] = gradients[atom] + group_gradient * weight;
        }
    }
    if !hydrophobic.is_finite()
        || !screened_formal_charge.is_finite()
        || gradients.iter().any(|g| !g.is_finite())
    {
        return Err(EvalError::NonFinite("FerrumScore interaction evaluation"));
    }
    Ok(InteractionEvaluation {
        hydrophobic,
        screened_formal_charge,
        ligand_gradients: gradients,
    })
}
