//! Rank-only metal sensitivity experiment. No oxidation states, missing waters,
//! crystal directions or gradients are inferred. The eight outputs correspond
//! to angular compatibility, shared-ligator budget and receptor competition.
use super::descriptors::{MetalKind, ReceptorChemCache, StaticChemTopology};
use super::terms::smooth_window;
use crate::custom::QuinticSwitch;
use crate::EvalError;
use fd_core::Vec3;

#[derive(Clone, Copy)]
struct Contact {
    atom: usize,
    axis: Vec3,
    strength: f64,
    occupancy: f64,
}

fn angular(kind: MetalKind, cosine: f64, count: f64) -> f64 {
    // Broad 25-degree width: a heuristic, not a coordination-state assignment.
    let theta = cosine.clamp(-1., 1.).acos().to_degrees();
    let oct = (theta - 90.).abs().min(180. - theta);
    let error = match kind {
        MetalKind::TransitionDivalent { is_zinc: true } if count <= 4.5 => (theta - 109.471).abs(),
        MetalKind::Ca | MetalKind::Mo => return 1.,
        _ => oct,
    };
    (-0.5 * (error / 25.).powi(2)).exp()
}

fn shared_budget(sum: f64, strongest: f64) -> f64 {
    if sum > 0. {
        strongest / sum
    } else {
        1.
    }
}

fn competition(cosine: f64, occupancy: f64) -> f64 {
    // Same direction as an occupied receptor site: do not count it as open.
    // No attenuation beyond 60 degrees, full exclusion inside 30 degrees.
    1. - occupancy * ((cosine - 0.5) / (3f64.sqrt() / 2. - 0.5)).clamp(0., 1.)
}

/// Evaluate 2^3 variants, index = angle + 2*shared + 4*competition.
/// Coordinates are in prepared atom order. Hydrogens are never inspected.
pub fn metal_keys(
    rec: &ReceptorChemCache,
    lig: &StaticChemTopology,
    coords: &[Vec3],
) -> Result<[f64; 8], EvalError> {
    if coords.len() != lig.atoms.len() {
        return Err(EvalError::Dimension {
            expected: lig.atoms.len(),
            actual: coords.len(),
        });
    }
    let mut keys = [0.; 8];
    if rec.metals.is_empty() || lig.metal_ligators.is_empty() {
        return Ok(keys);
    }
    let mut budget = vec![(0.0_f64, 0.0_f64); coords.len()];
    let mut shells = Vec::new();
    for m in &rec.metals {
        if m.vacancy <= 0. || !m.kind.is_coordinating() {
            continue;
        }
        let center = rec.frame.coords[m.atom_index];
        let mut shell = Vec::new();
        for site in &lig.metal_ligators {
            let Some((start, lo, hi, end, weight)) = m.kind.window_for_element(site.element) else {
                continue;
            };
            let atom = site.atom_index;
            let delta = coords[atom] - center;
            let r = delta.norm();
            if !r.is_finite() {
                return Err(EvalError::NonFinite("ligator distance"));
            }
            if r <= start || r >= end {
                continue;
            }
            let occupancy = smooth_window(r, start, lo, hi, end).0;
            let strength = site.weight * weight * occupancy;
            if strength <= 0. {
                continue;
            }
            budget[atom].0 += strength;
            budget[atom].1 = budget[atom].1.max(strength);
            shell.push(Contact {
                atom,
                axis: delta * (1. / r),
                strength,
                occupancy,
            });
        }
        if !shell.is_empty() {
            shells.push((m, center, shell));
        }
    }
    for (m, center, shell) in shells {
        let mut occupied = Vec::new();
        for &atom in &rec.heavy_indices {
            let Some((start, _, hi, end, _)) =
                m.kind.window_for_element(rec.topology.atoms[atom].element)
            else {
                continue;
            };
            let delta = rec.frame.coords[atom] - center;
            let r = delta.norm();
            if r < start || r >= end {
                continue;
            }
            let occ = QuinticSwitch::new(hi, end)?.value_and_derivative(r).0;
            occupied.push((delta * (1. / r), occ));
        }
        let count = m.cn_prot + shell.iter().map(|s| s.occupancy).sum::<f64>();
        let mut sums = [0.; 8];
        for site in &shell {
            let mut angular_sum = 0.;
            let mut total = 0.;
            let mut free = 1.0_f64;
            for &(axis, occ) in &occupied {
                let c = site.axis.dot(axis);
                free = free.min(competition(c, occ));
                angular_sum += occ * angular(m.kind, c, count);
                total += occ;
            }
            for other in &shell {
                if other.atom != site.atom {
                    angular_sum +=
                        other.occupancy * angular(m.kind, site.axis.dot(other.axis), count);
                    total += other.occupancy;
                }
            }
            let angle = if total > 0. { angular_sum / total } else { 1. };
            let (sum, max) = budget[site.atom];
            for (i, s) in sums.iter_mut().enumerate() {
                let mut value = site.strength;
                if i & 1 != 0 {
                    value *= angle;
                }
                if i & 2 != 0 {
                    value *= shared_budget(sum, max);
                }
                if i & 4 != 0 {
                    value *= free;
                }
                *s += value;
            }
        }
        for (key, s) in keys.iter_mut().zip(sums) {
            *key -= m.vacancy * (1. - (-s / m.vacancy).exp());
        }
    }
    if !keys.iter().all(|s| s.is_finite()) {
        return Err(EvalError::NonFinite("metal geometry key"));
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn directional_and_shared_limits() {
        let zn = MetalKind::TransitionDivalent { is_zinc: true };
        assert!(angular(zn, -1. / 3., 4.) > angular(zn, 0., 4.));
        assert_eq!(angular(MetalKind::Mg, -1., 6.), 1.);
        assert_eq!(angular(MetalKind::Mg, 0., 6.), 1.);
        assert!(angular(MetalKind::Mg, 1., 6.) < 0.01);
        assert_eq!(competition(1., 1.), 0.);
        assert_eq!(competition(0., 1.), 1.);
        assert_eq!(shared_budget(1.5, 1.), 2. / 3.);
        assert_eq!(shared_budget(1., 1.), 1.);
    }
}
