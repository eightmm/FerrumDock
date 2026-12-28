//! Experimental additive correction to direct Vina inter only. No grid analogue.
//! For each nonmetal XS site with radial contacts h_i, replace sum h_i by
//! 1 - product(1-h_i), averaging the two endpoint accounting conventions.
//! This is a site-level proxy, not hydrogen valence or angular perception.
use crate::{MolecularSystem, ScorerSiteType, ScoringProfileId, VinaPairScorer};
use fd_core::{EvalError, Vec3};

#[derive(Debug)]
pub struct Competition {
    pub contacts: usize,
    pub pair_sum: f64,
    pub excess: f64,
    /// Add once to the intermolecular energy, before torsion reporting.
    pub correction: f64,
    /// Derivative of correction only, in ligand atom order.
    pub gradient: Vec<Vec3>,
}

struct Contact {
    atom: usize,
    sites: [usize; 2],
    h: f64,
    dh: Vec3,
}

fn reduce(contacts: &[Contact], sites: usize, atoms: usize, weight: f64) -> Competition {
    let mut occupied = vec![0.; sites];
    let mut prefixes = Vec::with_capacity(contacts.len());
    let mut pair_sum = 0.;
    let mut excess = 0.;
    for c in contacts {
        pair_sum += c.h;
        prefixes.push(c.sites.map(|i| 1. - occupied[i]));
        for i in c.sites {
            // Incremental excess avoids subtracting two similar large sums.
            excess += 0.5 * occupied[i] * c.h;
            occupied[i] += (1. - occupied[i]) * c.h;
        }
    }
    // Exclude the current edge without dividing by 1-h (which may be zero).
    let mut suffix = vec![1.; sites];
    let mut gradient = vec![Vec3::ZERO; atoms];
    for (c, prefix) in contacts.iter().zip(prefixes).rev() {
        for (i, p) in c.sites.into_iter().zip(prefix) {
            let scale = -0.5 * weight * (1. - p * suffix[i]);
            gradient[c.atom] = gradient[c.atom] + c.dh * scale;
            suffix[i] *= 1. - c.h;
        }
    }
    Competition {
        contacts: contacts.len(),
        pair_sum,
        excess,
        correction: -weight * excess,
        gradient,
    }
}

/// CPU FP64 reference. Preserves the base ramp's derivative convention at kinks.
/// Metal contacts retain the unmodified Vina score and do not consume occupancy.
pub fn evaluate(system: &MolecularSystem, coords: &[Vec3]) -> Result<Competition, EvalError> {
    system.validate()?;
    let expected = system.kinematics.reference_coords().len();
    if coords.len() != expected {
        return Err(EvalError::Dimension {
            expected,
            actual: coords.len(),
        });
    }
    if coords.iter().any(|v| !v.is_finite()) {
        return Err(EvalError::NonFinite("competition coordinates"));
    }
    if system.scoring_profile() != ScoringProfileId::Vina {
        return Err(EvalError::InvalidInput("competition requires Vina"));
    }
    // Project the existing analytic pair scorer onto its raw H-bond term.
    let mut probe = VinaPairScorer::vina();
    probe.weights = crate::VinaWeights {
        gauss1: 0.,
        gauss2: 0.,
        repulsion: 0.,
        hydrophobic: 0.,
        hydrogen_bond: 1.,
    };
    let metal = |id: u8| ScorerSiteType::ALL[id as usize] == ScorerSiteType::MetD;
    let mut contacts = Vec::new();
    let n = system.ligand_sites.len();
    for (i, l) in system.ligand_sites.iter().enumerate() {
        if metal(l.xs_type_id) || !(l.donor || l.acceptor) {
            continue;
        }
        let left = l.site_at(coords[l.atom_index]);
        for (j, (pos, r)) in system.receptor_sites.iter().enumerate() {
            if metal(r.xs_type_id) || !l.pair_features(r.xs_type_id as usize).1 {
                continue;
            }
            let pair = probe.evaluate(&left, &r.site_at(*pos))?;
            if pair.energy > 0. {
                contacts.push(Contact {
                    atom: l.atom_index,
                    sites: [i, n + j],
                    h: pair.energy,
                    dh: pair.gradient_left,
                });
            }
        }
    }
    Ok(reduce(
        &contacts,
        n + system.receptor_sites.len(),
        expected,
        system.scorer.weights.hydrogen_bond,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn isolated_and_shared_sites_including_full_occupancy() {
        let edge = |atom, site, h| Contact {
            atom,
            sites: [atom, site],
            h,
            dh: Vec3::new(1., 0., 0.),
        };
        let mut edges = vec![edge(0, 2, 1.), edge(1, 3, 0.5)];
        let isolated = reduce(&edges, 4, 2, -1.);
        assert_eq!(isolated.excess, 0.);
        assert_eq!(isolated.gradient, vec![Vec3::ZERO; 2]);
        edges.push(edge(1, 2, 0.25));
        let both = reduce(&edges, 4, 2, -1.);
        assert_eq!(both.correction, 0.1875);
        assert_eq!(both.gradient[0].x, 0.125);
        assert_eq!(both.gradient[1].x, 0.875);
        edges.reverse();
        let reverse = reduce(&edges, 4, 2, -1.);
        assert_eq!(reverse.gradient, both.gradient);
        assert_eq!(reverse.correction, both.correction);
    }
}
