//! EFF-Interaction-inspired S1 building blocks. Feature membership is explicit,
//! not inferred from XS labels. Enabled here: hydrophobic saturation, screened
//! formal-charge groups and heavy-atom hydrogen-bond cones. Aromatic stacking,
//! cation-pi and halogen are evaluated separately by `ferrum_s2`. Constants are the
//! EFF-Interaction 1.6.0 defaults (pinned in `docs/ferrumscore-effdock.md`).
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

/// A hydrogen-bond donor or acceptor heavy atom with the heavy neighbors that
/// define its missing-valence cone axis. The axis is the quality-weighted sum
/// of unit vectors from each neighbor to the site; there is no hydrogen or
/// lone-pair coordinate.
#[derive(Clone, Debug, PartialEq)]
pub struct HbondSite {
    pub atom: usize,
    /// Distinct heavy neighbors, never the site itself. A site without a
    /// canonical direction must be omitted by the feature producer, not listed.
    pub neighbors: Vec<usize>,
    /// Cosine of the idealized cone axis angle: linear degree 1: 1; trigonal
    /// degree 1/2: 0.5/1; tetrahedral degree 1/2/3: 1/3, 1/sqrt(3), 1.
    pub target_cosine: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct HbondFeatures {
    pub donors: Vec<HbondSite>,
    pub acceptors: Vec<HbondSite>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct InteractionFeatures {
    pub hydrophobes: Vec<usize>,
    pub charge_groups: Vec<ChargeGroup>,
    pub hbond: HbondFeatures,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InteractionEvaluation {
    pub hydrophobic: f64,
    pub hydrogen_bond: f64,
    pub screened_formal_charge: f64,
    pub ligand_gradients: Vec<Vec3>,
}

/// Structure and weights of one side's features. Coordinates are not read.
fn validate_structure(atom_count: usize, features: &InteractionFeatures) -> Result<(), EvalError> {
    if atom_count == 0 {
        return Err(EvalError::InvalidInput("invalid interaction coordinates"));
    }
    validate_hbond(atom_count, &features.hbond)?;
    let mut seen = BTreeSet::new();
    for &i in &features.hydrophobes {
        if i >= atom_count || !seen.insert(i) {
            return Err(EvalError::InvalidInput("invalid or duplicate hydrophobe"));
        }
    }
    let mut seen = BTreeSet::new();
    for group in &features.charge_groups {
        if !matches!(group.charge, -1 | 1) || group.members.is_empty() {
            return Err(EvalError::InvalidInput("invalid formal charge group"));
        }
        let mut sum = 0.0;
        for &(i, w) in &group.members {
            if i >= atom_count || !seen.insert(i) || !w.is_finite() || w <= 0.0 {
                return Err(EvalError::InvalidInput("invalid charge group member"));
            }
            sum += w;
        }
        if (sum - 1.0).abs() > 1e-12 {
            return Err(EvalError::InvalidInput(
                "charge group weights must sum to one",
            ));
        }
    }
    Ok(())
}

/// Weighted charge-group centers at the given coordinates.
fn group_centers(
    positions: &[Vec3],
    groups: &[ChargeGroup],
    out: &mut Vec<Vec3>,
) -> Result<(), EvalError> {
    out.clear();
    for group in groups {
        let mut center = Vec3::ZERO;
        for &(i, w) in &group.members {
            center = center + positions[i] * w;
        }
        if !center.is_finite() {
            return Err(EvalError::InvalidInput(
                "charge group weights must sum to one",
            ));
        }
        out.push(center);
    }
    Ok(())
}

/// Energy components of one interaction evaluation, kcal/mol.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InteractionTerms {
    pub hydrophobic: f64,
    pub hydrogen_bond: f64,
    pub screened_formal_charge: f64,
}

/// Immutable interaction plan. The rigid receptor side (hydrophobes, charge
/// group centers and H-bond site frames) is resolved once; the ligand side
/// keeps only its validated feature membership. Every ligand axis, center,
/// quality and neighbor vector is recomputed from the coordinates passed to
/// [`Self::evaluate_into`], never cached from an earlier conformer.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedInteractions {
    ligand_len: usize,
    receptor_positions: Vec<Vec3>,
    receptor_hydrophobes: Vec<usize>,
    receptor_groups: Vec<(i8, Vec3)>,
    receptor_donors: Vec<ReceptorSite>,
    receptor_acceptors: Vec<ReceptorSite>,
    ligand: InteractionFeatures,
}

impl PreparedInteractions {
    fn hydrogen_bond_energy(&self, ligand: &[Vec3], gradients: &mut [Vec3]) -> f64 {
        hydrogen_bond_energy_impl(self, ligand, gradients)
    }

    pub fn new(
        receptor: &[FerrumAtom],
        ligand_len: usize,
        rec_features: &InteractionFeatures,
        lig_features: &InteractionFeatures,
    ) -> Result<Self, EvalError> {
        if receptor.iter().any(|a| !a.position.is_finite()) {
            return Err(EvalError::InvalidInput("invalid interaction coordinates"));
        }
        validate_structure(receptor.len(), rec_features)?;
        validate_structure(ligand_len, lig_features)?;
        let receptor_positions: Vec<Vec3> = receptor.iter().map(|a| a.position).collect();
        let mut centers = Vec::new();
        group_centers(
            &receptor_positions,
            &rec_features.charge_groups,
            &mut centers,
        )?;
        Ok(Self {
            ligand_len,
            receptor_groups: rec_features
                .charge_groups
                .iter()
                .zip(centers)
                .map(|(g, c)| (g.charge, c))
                .collect(),
            receptor_donors: receptor_sites(&receptor_positions, &rec_features.hbond.donors),
            receptor_acceptors: receptor_sites(&receptor_positions, &rec_features.hbond.acceptors),
            receptor_hydrophobes: rec_features.hydrophobes.clone(),
            receptor_positions,
            ligand: lig_features.clone(),
        })
    }

    pub fn ligand_len(&self) -> usize {
        self.ligand_len
    }

    /// Stable soft-OR per ligand hydrophobe, screened formal-charge group and
    /// saturated H-bond energies at `ligand` heavy-atom coordinates, with
    /// `dE/dx` written to `gradients` (overwritten, `ligand_len()` entries).
    pub fn evaluate_into(
        &self,
        ligand: &[Vec3],
        gradients: &mut [Vec3],
    ) -> Result<InteractionTerms, EvalError> {
        if ligand.len() != self.ligand_len || gradients.len() != ligand.len() {
            return Err(EvalError::Dimension {
                expected: self.ligand_len,
                actual: ligand.len().min(gradients.len()),
            });
        }
        if ligand.iter().any(|p| !p.is_finite()) {
            return Err(EvalError::InvalidInput("invalid interaction coordinates"));
        }
        let mut lig_centers = Vec::new();
        group_centers(ligand, &self.ligand.charge_groups, &mut lig_centers)?;
        let hydro_switch = QuinticSwitch::new(3.5, 4.5)?;
        // EFF uses a switch on squared distance for group electrostatics.
        let charge_switch = QuinticSwitch::new(64.0, 100.0)?;
        let mut hydrophobic = 0.0;
        let mut screened_formal_charge = 0.0;
        gradients.fill(Vec3::ZERO);
        for &i in &self.ligand.hydrophobes {
            let mut log_unoccupied = 0.0;
            let mut log_gradient = Vec3::ZERO;
            for &j in &self.receptor_hydrophobes {
                let delta = ligand[i] - self.receptor_positions[j];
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
        for (i, group) in self.ligand.charge_groups.iter().enumerate() {
            let mut group_gradient = Vec3::ZERO;
            for &(rec_charge, rec_center) in &self.receptor_groups {
                let delta = lig_centers[i] - rec_center;
                let r2 = delta.norm_sq();
                if !r2.is_finite() {
                    return Err(EvalError::NonFinite("charge group distance"));
                }
                if r2 >= 100.0 {
                    continue;
                }
                let rho = (r2 + 0.75_f64.powi(2)).sqrt();
                let amplitude = (332.06371 / 78.5) * f64::from(group.charge * rec_charge);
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
        let hydrogen_bond = self.hydrogen_bond_energy(ligand, gradients);
        if !hydrophobic.is_finite()
            || !hydrogen_bond.is_finite()
            || !screened_formal_charge.is_finite()
            || gradients.iter().any(|g| !g.is_finite())
        {
            return Err(EvalError::NonFinite("FerrumScore interaction evaluation"));
        }
        Ok(InteractionTerms {
            hydrophobic,
            hydrogen_bond,
            screened_formal_charge,
        })
    }
}

/// One-shot wrapper over [`PreparedInteractions`]. Empty feature lists are an
/// explicit caller assertion of absence; this is not a complete feature
/// extractor or the full EFF interaction scorer.
pub fn evaluate(
    receptor: &[FerrumAtom],
    ligand: &[FerrumAtom],
    rec_features: &InteractionFeatures,
    lig_features: &InteractionFeatures,
) -> Result<InteractionEvaluation, EvalError> {
    let plan = PreparedInteractions::new(receptor, ligand.len(), rec_features, lig_features)?;
    let positions: Vec<Vec3> = ligand.iter().map(|a| a.position).collect();
    let mut ligand_gradients = vec![Vec3::ZERO; ligand.len()];
    let terms = plan.evaluate_into(&positions, &mut ligand_gradients)?;
    Ok(InteractionEvaluation {
        hydrophobic: terms.hydrophobic,
        hydrogen_bond: terms.hydrogen_bond,
        screened_formal_charge: terms.screened_formal_charge,
        ligand_gradients,
    })
}

// ------------------------------------------------------------------ H-bond

const HB_EPSILON: f64 = 1.0;
const HB_OPTIMAL_DISTANCE: f64 = 2.9;
const HB_DISTANCE_SIGMA: f64 = 0.35;
const HB_SWITCH_DISTANCE: f64 = 3.5;
const HB_CUTOFF: f64 = 4.1;
const HB_DONOR_HALF_WIDTH_DEG: f64 = 60.0;
const HB_ACCEPTOR_HALF_WIDTH_DEG: f64 = 45.0;
const DIRECTION_EPSILON: f64 = 1e-8;
const DIRECTION_QUALITY_ZERO_BELOW: f64 = 0.1;
const DIRECTION_QUALITY_FULL_ABOVE: f64 = 0.4;
const BOND_QUALITY_ZERO_BELOW: f64 = 0.1;
const BOND_QUALITY_FULL_ABOVE: f64 = 0.5;
/// Machine epsilon of the pinned FP64 reference, guarding the cone-gate ratios.
const GATE_EPSILON: f64 = f64::EPSILON;

fn validate_hbond(atom_count: usize, features: &HbondFeatures) -> Result<(), EvalError> {
    for sites in [&features.donors, &features.acceptors] {
        let mut seen = BTreeSet::new();
        for site in sites {
            if site.atom >= atom_count || !seen.insert(site.atom) {
                return Err(EvalError::InvalidInput("invalid or duplicate H-bond site"));
            }
            if !site.target_cosine.is_finite() || !(-1.0..=1.0).contains(&site.target_cosine) {
                return Err(EvalError::InvalidInput("invalid H-bond cone target cosine"));
            }
            if site.neighbors.is_empty() {
                return Err(EvalError::InvalidInput(
                    "H-bond site needs a heavy neighbor to define its direction",
                ));
            }
            let mut neighbors = BTreeSet::new();
            for &n in &site.neighbors {
                if n >= atom_count || n == site.atom || !neighbors.insert(n) {
                    return Err(EvalError::InvalidInput("invalid H-bond site neighbor"));
                }
            }
        }
    }
    Ok(())
}

/// `Q5(x)` and its derivative: the clamped quintic rise 10x^3 - 15x^4 + 6x^5.
pub(crate) fn q5(x: f64) -> (f64, f64) {
    if x <= 0.0 {
        (0.0, 0.0)
    } else if x >= 1.0 {
        (1.0, 0.0)
    } else {
        (
            x * x * x * (10.0 - 15.0 * x + 6.0 * x * x),
            30.0 * x * x * (1.0 - x) * (1.0 - x),
        )
    }
}

/// C2 gate around an idealized missing-valence cone: 1 at the target cosine,
/// compactly zero outside the angular half-width. Returns `(gate, d gate/d cos)`.
pub(crate) fn cone_gate(cosine: f64, target: f64, half_width_deg: f64) -> (f64, f64) {
    let c = cosine.clamp(-1.0, 1.0);
    let clamped = (-1.0..=1.0).contains(&cosine);
    let target = target.clamp(-1.0, 1.0);
    let angle = target.acos();
    let half = half_width_deg.to_radians();
    // Unwrap the cone window past the poles instead of clamping its edges: a
    // clamped edge coincides with the target at `target = +-1` and makes the
    // gate jump from 1 to 0 next to the target. Windows that stay inside
    // `[0, pi]` are unchanged; a gate whose window crosses a pole stays C2.
    let lo_angle = angle + half;
    let lower = if lo_angle <= std::f64::consts::PI {
        lo_angle.cos()
    } else {
        -2.0 - lo_angle.cos()
    };
    let hi_angle = angle - half;
    let upper = if hi_angle >= 0.0 {
        hi_angle.cos()
    } else {
        2.0 - hi_angle.cos()
    };
    let (gate, slope) = if c <= target {
        let denominator = (target - lower).max(GATE_EPSILON);
        let (v, d) = q5((c - lower) / denominator);
        (v, d / denominator)
    } else {
        let denominator = (upper - target).max(GATE_EPSILON);
        let (v, d) = q5((upper - c) / denominator);
        (v, -d / denominator)
    };
    (gate, if clamped { slope } else { 0.0 })
}

/// Cone axis and quality of one site, with what the gradient needs.
pub(crate) struct SiteFrame {
    pub(crate) direction: Vec3,
    pub(crate) quality: f64,
    valid: bool,
    /// Per neighbor: `(atom, bond unit vector u, length, q, dq/dlength)`.
    bonds: Vec<(usize, Vec3, f64, f64, f64)>,
    norm: f64,
}

pub(crate) fn site_frame(positions: &[Vec3], site: &HbondSite) -> SiteFrame {
    let p = positions[site.atom];
    let mut sum = Vec3::ZERO;
    let mut bonds = Vec::with_capacity(site.neighbors.len());
    let mut bond_quality = 1.0;
    for &n in &site.neighbors {
        let b = p - positions[n];
        let length = b.norm();
        let (q, dq) = q5((length - BOND_QUALITY_ZERO_BELOW)
            / (BOND_QUALITY_FULL_ABOVE - BOND_QUALITY_ZERO_BELOW));
        let dq = dq / (BOND_QUALITY_FULL_ABOVE - BOND_QUALITY_ZERO_BELOW);
        let u = if length > 0.0 {
            b * (1.0 / length)
        } else {
            Vec3::ZERO
        };
        sum = sum + u * q;
        bond_quality *= q;
        bonds.push((n, u, length, q, dq));
    }
    let norm = sum.norm();
    let valid = norm > DIRECTION_EPSILON;
    let (area, _) = q5((norm - DIRECTION_QUALITY_ZERO_BELOW)
        / (DIRECTION_QUALITY_FULL_ABOVE - DIRECTION_QUALITY_ZERO_BELOW));
    SiteFrame {
        direction: if valid {
            sum * (1.0 / norm)
        } else {
            Vec3::ZERO
        },
        quality: area * bond_quality,
        valid,
        bonds,
        norm,
    }
}

/// Back-propagate `d E / d direction` and `d E / d quality` through the frame
/// onto the site and its neighbors.
pub(crate) fn frame_backprop(
    site: usize,
    frame: &SiteFrame,
    g_direction: Vec3,
    g_quality: f64,
    gradients: &mut [Vec3],
) {
    if !frame.valid {
        return;
    }
    let width = DIRECTION_QUALITY_FULL_ABOVE - DIRECTION_QUALITY_ZERO_BELOW;
    let (area, d_area) = q5((frame.norm - DIRECTION_QUALITY_ZERO_BELOW) / width);
    let d_area = d_area / width;
    // direction = v / |v|
    let mut g_v =
        (g_direction - frame.direction * frame.direction.dot(g_direction)) * (1.0 / frame.norm);
    let bond_quality: f64 = frame.bonds.iter().map(|b| b.3).product();
    g_v = g_v + frame.direction * (g_quality * d_area * bond_quality);
    for (k, &(neighbor, u, length, q, dq)) in frame.bonds.iter().enumerate() {
        let others: f64 = frame
            .bonds
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != k)
            .map(|(_, b)| b.3)
            .product();
        let d_total_q = g_v.dot(u) + g_quality * area * others;
        let mut g_b = u * (d_total_q * dq);
        if length > 0.0 {
            let transverse = g_v - u * u.dot(g_v);
            g_b = g_b + transverse * (q / length);
        }
        gradients[site] = gradients[site] + g_b;
        gradients[neighbor] = gradients[neighbor] - g_b;
    }
}

#[derive(Clone, Debug, PartialEq)]
struct ReceptorSite {
    position: Vec3,
    direction: Vec3,
    quality: f64,
    target_cosine: f64,
}

fn receptor_sites(positions: &[Vec3], sites: &[HbondSite]) -> Vec<ReceptorSite> {
    sites
        .iter()
        .filter_map(|site| {
            let frame = site_frame(positions, site);
            frame.valid.then(|| ReceptorSite {
                position: positions[site.atom],
                direction: frame.direction,
                quality: frame.quality,
                target_cosine: site.target_cosine,
            })
        })
        .collect()
}

/// Partials of one pair weight with respect to the ligand site's position
/// (direct term), direction and quality.
struct PairWeight {
    weight: f64,
    d_position: Vec3,
    d_direction: Vec3,
    d_quality: f64,
}

/// `w = radial(D) * gate_L(c_L) * gate_R(c_R) * Q_L * Q_R` for a ligand site at
/// `position` and a receptor site; `c_L = dir_L . t`, `c_R = -dir_R . t` with
/// `t` the unit vector from the ligand site to the receptor site. The
/// donor/acceptor asymmetry only changes the two cone half-widths.
fn pair_weight(
    position: Vec3,
    frame: &SiteFrame,
    ligand_target: f64,
    ligand_is_donor: bool,
    receptor: &ReceptorSite,
) -> Option<PairWeight> {
    let delta = receptor.position - position;
    let distance = delta.norm();
    if distance <= DIRECTION_EPSILON || distance >= HB_CUTOFF {
        return None;
    }
    let t = delta * (1.0 / distance);
    let c_l = frame.direction.dot(t);
    let c_r = -receptor.direction.dot(t);
    let (hw_l, hw_r) = if ligand_is_donor {
        (HB_DONOR_HALF_WIDTH_DEG, HB_ACCEPTOR_HALF_WIDTH_DEG)
    } else {
        (HB_ACCEPTOR_HALF_WIDTH_DEG, HB_DONOR_HALF_WIDTH_DEG)
    };
    let (gate_l, d_gate_l) = cone_gate(c_l, ligand_target, hw_l);
    let (gate_r, d_gate_r) = cone_gate(c_r, receptor.target_cosine, hw_r);
    let z = (distance - HB_OPTIMAL_DISTANCE) / HB_DISTANCE_SIGMA;
    let gaussian = (-0.5 * z * z).exp();
    let (switch, d_switch) = q5((HB_CUTOFF - distance) / (HB_CUTOFF - HB_SWITCH_DISTANCE));
    let d_switch = -d_switch / (HB_CUTOFF - HB_SWITCH_DISTANCE);
    let radial = gaussian * switch;
    let d_radial = -gaussian * z / HB_DISTANCE_SIGMA * switch + gaussian * d_switch;
    let qq = frame.quality * receptor.quality;
    let weight = radial * gate_l * gate_r * qq;
    if weight == 0.0 && d_radial == 0.0 {
        return None;
    }
    // c_L = dir . t: d/dp = -(dir - c_L t) / D; c_R = -dir_R . t: d/dp = (dir_R + c_R t) / D.
    let dc_l_dp = (frame.direction - t * c_l) * (-1.0 / distance);
    let dc_r_dp = (receptor.direction + t * c_r) * (1.0 / distance);
    let d_position = dc_l_dp * (radial * d_gate_l * gate_r * qq)
        + dc_r_dp * (radial * gate_l * d_gate_r * qq)
        + t * (-(d_radial * gate_l * gate_r * qq));
    Some(PairWeight {
        weight,
        d_position,
        d_direction: t * (radial * d_gate_l * gate_r * qq),
        d_quality: radial * gate_l * gate_r * receptor.quality,
    })
}

#[derive(Clone, Copy)]
struct SiteAccumulator {
    g_direction: Vec3,
    g_quality: f64,
}

/// `-epsilon * sum_rows softOR_columns(w)`: the EFF saturated H-bond energy.
/// Returns the per-pair `dE/dw` coefficients of one row.
fn row_coefficients(weights: &[f64]) -> (f64, Vec<f64>) {
    const DELTA: f64 = 1e-7;
    let mut log_unoccupied = 0.0;
    for &w in weights {
        log_unoccupied += (-(1.0 - DELTA) * w.clamp(0.0, 1.0)).ln_1p();
    }
    let occupancy = -log_unoccupied.exp_m1();
    let unoccupied = log_unoccupied.exp();
    let coefficients = weights
        .iter()
        .map(|&w| {
            let scaled = (1.0 - DELTA) * w.clamp(0.0, 1.0);
            -HB_EPSILON * (1.0 - DELTA) * unoccupied / (1.0 - scaled)
        })
        .collect();
    (-HB_EPSILON * occupancy, coefficients)
}

/// Ligand donors saturate over receptor acceptors; receptor donors saturate
/// over ligand acceptors. Both directions follow the pinned reference.
fn hydrogen_bond_energy_impl(
    plan: &PreparedInteractions,
    ligand: &[Vec3],
    gradients: &mut [Vec3],
) -> f64 {
    let rec_donors = &plan.receptor_donors;
    let rec_acceptors = &plan.receptor_acceptors;
    let lig = &plan.ligand;
    let mut energy = 0.0;

    let lig_donors: Vec<(&HbondSite, SiteFrame)> = lig
        .hbond
        .donors
        .iter()
        .map(|s| (s, site_frame(ligand, s)))
        .filter(|(_, f)| f.valid)
        .collect();
    for (site, frame) in &lig_donors {
        let position = ligand[site.atom];
        let pairs: Vec<PairWeight> = rec_acceptors
            .iter()
            .filter_map(|r| pair_weight(position, frame, site.target_cosine, true, r))
            .collect();
        let weights: Vec<f64> = pairs.iter().map(|p| p.weight).collect();
        let (row_energy, coefficients) = row_coefficients(&weights);
        energy += row_energy;
        let mut acc = SiteAccumulator {
            g_direction: Vec3::ZERO,
            g_quality: 0.0,
        };
        for (pair, c) in pairs.iter().zip(&coefficients) {
            gradients[site.atom] = gradients[site.atom] + pair.d_position * *c;
            acc.g_direction = acc.g_direction + pair.d_direction * *c;
            acc.g_quality += pair.d_quality * c;
        }
        frame_backprop(site.atom, frame, acc.g_direction, acc.g_quality, gradients);
    }

    // Receptor donor rows over ligand acceptor columns.
    let lig_acceptors: Vec<(&HbondSite, SiteFrame)> = lig
        .hbond
        .acceptors
        .iter()
        .map(|s| (s, site_frame(ligand, s)))
        .filter(|(_, f)| f.valid)
        .collect();
    let mut accumulators = vec![
        SiteAccumulator {
            g_direction: Vec3::ZERO,
            g_quality: 0.0
        };
        lig_acceptors.len()
    ];
    for donor in rec_donors {
        // Pair weights of this receptor donor with every ligand acceptor.
        let pairs: Vec<(usize, PairWeight)> = lig_acceptors
            .iter()
            .enumerate()
            .filter_map(|(i, (site, frame))| {
                pair_weight(ligand[site.atom], frame, site.target_cosine, false, donor)
                    .map(|p| (i, p))
            })
            .collect();
        let weights: Vec<f64> = pairs.iter().map(|(_, p)| p.weight).collect();
        let (row_energy, coefficients) = row_coefficients(&weights);
        energy += row_energy;
        for ((i, pair), c) in pairs.iter().zip(&coefficients) {
            let atom = lig_acceptors[*i].0.atom;
            gradients[atom] = gradients[atom] + pair.d_position * *c;
            accumulators[*i].g_direction = accumulators[*i].g_direction + pair.d_direction * *c;
            accumulators[*i].g_quality += pair.d_quality * c;
        }
    }
    for ((site, frame), acc) in lig_acceptors.iter().zip(&accumulators) {
        frame_backprop(site.atom, frame, acc.g_direction, acc.g_quality, gradients);
    }
    energy
}
