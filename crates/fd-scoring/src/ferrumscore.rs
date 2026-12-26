//! FerrumScore research feature schema v1, for offline frozen-pose reranking.
//!
//! Project validated prepared graphs into the types below in prepared atom order
//! (including retained H). fd-chem depends on fd-scoring, so the projection is
//! performed by the caller using XS types, declared bonds and explicit HD
//! records. No perception or reconstruction from coordinates is performed.
//! Use coordinates from the same candidate and receptor frame as the supplied
//! direct score. Preserve candidate, preparation and base profile identities
//! alongside each feature row. The geometric features are dimensionless,
//! favorable when larger, and have no calibrated conversion to energy.
//! The radial windows and angular powers are fixed exploratory choices.
//! Each H or localized cation contributes at most one, and each cross-ring
//! pair contributes at most one to each ring feature. These are extensive
//! contact counts, intended for comparing poses of the same prepared pair.
//! Cartesian coordinates must lie within 1e6 angstroms of the frame origin.

use crate::{custom::QuinticSwitch, EnergyBreakdown, EvaluationMode, ScorerSiteType};
use fd_core::{EvalError, Vec3};
use std::collections::BTreeMap;

pub const FEATURE_SCHEMA: &str = "ferrumscore-features-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomKind {
    Heavy(ScorerSiteType),
    PolarHydrogen,
    OtherHydrogen,
}

#[derive(Clone, Copy, Debug)]
pub struct GraphBond {
    pub atoms: [usize; 2],
    pub aromatic: bool,
}

/// Borrowed projection of an authoritative prepared graph. Rings are optional
/// complete, chemically validated lists of ordered simple aromatic cycles.
/// Localized cations are optional complete lists of validated positive atomic
/// charge centers as (atom index, declared formal charge), excluding delocalized
/// groups unless a localized center is validated.
/// Unknown ring/charge coverage is represented by None, including for PDBQT
/// preparations without the requisite chemistry metadata.
pub struct PreparedSites<'a> {
    pub coords: &'a [Vec3],
    pub kinds: &'a [AtomKind],
    pub bonds: &'a [GraphBond],
    pub aromatic_rings: Option<&'a [Vec<usize>]>,
    pub localized_cations: Option<&'a [(usize, i8)]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Features {
    pub base_intermolecular: f64,
    /// Raw base intramolecular energy, a separate strain proxy without an
    /// unbound conformer reference.
    pub base_intramolecular: f64,
    /// Sum of best acceptor contact per explicit donor H, in both directions.
    pub directional_hbond: f64,
    pub explicit_donor_count: usize,
    pub ring_contact: Option<f64>,
    pub parallel_ring_contact: Option<f64>,
    pub cation_pi: Option<f64>,
    /// Reserved for a separately validated solvation model.
    pub desolvation: Option<f64>,
}

struct Sites {
    donors: Vec<(usize, usize)>,
    acceptors: Vec<usize>,
    rings: Option<Vec<(Vec3, Vec3)>>,
}

fn checked_sites(input: &PreparedSites<'_>) -> Result<Sites, EvalError> {
    let n = input.coords.len();
    if n == 0 || n != input.kinds.len() {
        return Err(EvalError::InvalidInput("FerrumScore atom dimensions"));
    }
    if input
        .coords
        .iter()
        .any(|p| !p.is_finite() || p.norm() > 1e6)
    {
        return Err(EvalError::InvalidInput("FerrumScore coordinate domain"));
    }
    let mut edges = BTreeMap::new();
    let mut parents = vec![Vec::new(); n];
    for bond in input.bonds {
        let [a, b] = bond.atoms;
        if a >= n || b >= n || a == b || edges.insert((a.min(b), a.max(b)), bond.aromatic).is_some()
        {
            return Err(EvalError::InvalidInput("FerrumScore invalid graph bond"));
        }
        parents[a].push(b);
        parents[b].push(a);
    }
    let mut donors = Vec::new();
    let mut acceptors = Vec::new();
    for (i, kind) in input.kinds.iter().enumerate() {
        match kind {
            AtomKind::Heavy(t) => {
                if *t == ScorerSiteType::MetD {
                    return Err(EvalError::InvalidInput(
                        "FerrumScore metal site unsupported",
                    ));
                }
                if t.acceptor() {
                    acceptors.push(i);
                }
                if t.donor()
                    && !parents[i]
                        .iter()
                        .any(|&j| input.kinds[j] == AtomKind::PolarHydrogen)
                {
                    return Err(EvalError::InvalidInput(
                        "FerrumScore donor missing explicit HD",
                    ));
                }
            }
            AtomKind::PolarHydrogen | AtomKind::OtherHydrogen => {
                let [parent] = parents[i].as_slice() else {
                    return Err(EvalError::InvalidInput("FerrumScore hydrogen connectivity"));
                };
                let AtomKind::Heavy(t) = input.kinds[*parent] else {
                    return Err(EvalError::InvalidInput("FerrumScore hydrogen parent"));
                };
                if *kind == AtomKind::PolarHydrogen {
                    let length = (input.coords[i] - input.coords[*parent]).norm();
                    if !t.donor() || !(0.6..=1.4).contains(&length) {
                        return Err(EvalError::InvalidInput(
                            "FerrumScore invalid donor geometry",
                        ));
                    }
                    donors.push((*parent, i));
                }
            }
        }
    }
    let rings = input
        .aromatic_rings
        .map(|rings| {
            let mut seen = std::collections::BTreeSet::new();
            rings
                .iter()
                .map(|ring| {
                    let mut key = ring.clone();
                    key.sort_unstable();
                    if !(5..=6).contains(&ring.len())
                        || key.windows(2).any(|w| w[0] == w[1])
                        || !seen.insert(key)
                        || ring
                            .iter()
                            .any(|&i| i >= n || !matches!(input.kinds[i], AtomKind::Heavy(_)))
                    {
                        return Err(EvalError::InvalidInput("FerrumScore ring identity"));
                    }
                    let origin = input.coords[ring[0]];
                    let mut center = Vec3::ZERO;
                    let mut area = Vec3::ZERO;
                    for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                        let length = (input.coords[a] - input.coords[b]).norm();
                        if edges.get(&(a.min(b), a.max(b))) != Some(&true)
                            || !(1.0..=1.8).contains(&length)
                        {
                            return Err(EvalError::InvalidInput("FerrumScore aromatic cycle"));
                        }
                        center = center + (input.coords[a] - origin);
                        area = area + (input.coords[a] - origin).cross(input.coords[b] - origin);
                    }
                    center = origin + center * (1.0 / ring.len() as f64);
                    let normal = area.try_normalize(1.0)?;
                    if ring
                        .iter()
                        .any(|&i| (input.coords[i] - center).dot(normal).abs() > 0.15)
                    {
                        return Err(EvalError::InvalidInput("FerrumScore nonplanar ring"));
                    }
                    Ok((center, normal))
                })
                .collect::<Result<Vec<_>, EvalError>>()
        })
        .transpose()?;
    if let Some(cations) = input.localized_cations {
        let mut seen = std::collections::BTreeSet::new();
        for &(i, charge) in cations {
            if charge <= 0
                || i >= n
                || !matches!(input.kinds[i], AtomKind::Heavy(_))
                || !seen.insert(i)
            {
                return Err(EvalError::InvalidInput("FerrumScore cation identity"));
            }
        }
    }
    Ok(Sites {
        donors,
        acceptors,
        rings,
    })
}

/// Smooth compact radial window with a flat maximum between lo and hi.
fn window(r: f64, start: f64, lo: f64, hi: f64, end: f64) -> f64 {
    let rising = QuinticSwitch::new(start, lo)
        .unwrap()
        .value_and_derivative(r)
        .0;
    let falling = QuinticSwitch::new(hi, end)
        .unwrap()
        .value_and_derivative(r)
        .0;
    ((1.0 - rising) * falling).clamp(0.0, 1.0)
}

fn hbonds(d: &PreparedSites<'_>, ds: &Sites, a: &PreparedSites<'_>, ac: &Sites) -> f64 {
    ds.donors
        .iter()
        .map(|&(parent, h)| {
            let direction = d.coords[h] - d.coords[parent];
            ac.acceptors
                .iter()
                .map(|&i| {
                    let delta = a.coords[i] - d.coords[h];
                    let r = delta.norm();
                    let radial = window(r, 1.2, 1.8, 2.2, 3.0);
                    if radial == 0.0 {
                        return 0.0;
                    }
                    let cosine = (direction.dot(delta) / (direction.norm() * r)).clamp(0.0, 1.0);
                    radial * cosine.powi(4)
                })
                .fold(0.0, f64::max)
        })
        .sum()
}

fn cation_contacts(coords: &[Vec3], ids: &[(usize, i8)], rings: &[(Vec3, Vec3)]) -> f64 {
    ids.iter()
        .map(|&(i, _)| {
            rings
                .iter()
                .map(|&(center, normal)| {
                    let delta = coords[i] - center;
                    let r = delta.norm();
                    let radial = window(r, 2.0, 3.0, 4.0, 6.0);
                    if radial == 0.0 {
                        return 0.0;
                    }
                    radial * (delta.dot(normal) / r).clamp(-1.0, 1.0).powi(2)
                })
                .fold(0.0, f64::max)
        })
        .sum()
}

/// Extract a single candidate row. The caller may rank a frozen pool using
/// explicitly chosen bounded feature weights or lexicographic feature order;
/// this API has no composite score, optimizer, affinity or default weights.
/// Missing optional features remain None; compare only like coverage across
/// candidates. Bond/charge identity and coordinate correspondence must originate
/// from the validated preparation, with charge centers explicitly selected.
pub fn evaluate(
    receptor: &PreparedSites<'_>,
    ligand: &PreparedSites<'_>,
    base: EnergyBreakdown,
) -> Result<Features, EvalError> {
    if base.evaluation_mode != EvaluationMode::Direct
        || !base.intermolecular.is_finite()
        || !base.intramolecular.is_finite()
    {
        return Err(EvalError::InvalidInput(
            "FerrumScore requires finite direct base terms",
        ));
    }
    let rs = checked_sites(receptor)?;
    let ls = checked_sites(ligand)?;
    let ring_features = rs.rings.as_ref().zip(ls.rings.as_ref()).map(|(rr, lr)| {
        let mut contact = 0.0;
        let mut parallel = 0.0;
        for &(a, na) in rr {
            for &(b, nb) in lr {
                let delta = b - a;
                let r = delta.norm();
                let radial = window(r, 2.5, 3.5, 4.5, 6.0);
                contact += radial;
                if radial > 0.0 {
                    parallel += radial
                        * na.dot(nb).clamp(-1.0, 1.0).powi(2)
                        * (na.dot(delta) / r).clamp(-1.0, 1.0).powi(2)
                        * (nb.dot(delta) / r).clamp(-1.0, 1.0).powi(2);
                }
            }
        }
        (contact, parallel)
    });
    let cation_pi = match (
        &rs.rings,
        &ls.rings,
        receptor.localized_cations,
        ligand.localized_cations,
    ) {
        (Some(rr), Some(lr), Some(rc), Some(lc)) => {
            Some(cation_contacts(receptor.coords, rc, lr) + cation_contacts(ligand.coords, lc, rr))
        }
        _ => None,
    };
    Ok(Features {
        base_intermolecular: base.intermolecular,
        base_intramolecular: base.intramolecular,
        directional_hbond: hbonds(receptor, &rs, ligand, &ls) + hbonds(ligand, &ls, receptor, &rs),
        explicit_donor_count: rs.donors.len() + ls.donors.len(),
        ring_contact: ring_features.map(|f| f.0),
        parallel_ring_contact: ring_features.map(|f| f.1),
        cation_pi,
        desolvation: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> EnergyBreakdown {
        EnergyBreakdown {
            intermolecular: -3.0,
            intramolecular: 2.0,
            box_penalty: 0.0,
            constraint_penalty: 0.0,
            search_objective: -1.0,
            evaluation_mode: EvaluationMode::Direct,
        }
    }

    #[test]
    fn explicit_direction_and_missing_features() {
        let donor = PreparedSites {
            coords: &[Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0)],
            kinds: &[AtomKind::Heavy(ScorerSiteType::ND), AtomKind::PolarHydrogen],
            bonds: &[GraphBond {
                atoms: [0, 1],
                aromatic: false,
            }],
            aromatic_rings: None,
            localized_cations: None,
        };
        let mut acceptor = PreparedSites {
            coords: &[Vec3::new(3.0, 0.0, 0.0)],
            kinds: &[AtomKind::Heavy(ScorerSiteType::OA)],
            bonds: &[],
            aromatic_rings: None,
            localized_cations: None,
        };
        let f = evaluate(&donor, &acceptor, base()).unwrap();
        assert_eq!(f.directional_hbond, 1.0);
        assert_eq!(f, evaluate(&acceptor, &donor, base()).unwrap());
        assert_eq!(f.base_intramolecular, 2.0);
        assert_eq!(f.ring_contact, None);
        assert_eq!(f.cation_pi, None);
        assert_eq!(f.desolvation, None);
        let sideways = [Vec3::new(1.0, 2.0, 0.0)];
        acceptor.coords = &sideways;
        assert_eq!(
            evaluate(&donor, &acceptor, base())
                .unwrap()
                .directional_hbond,
            0.0
        );
        let distant = [Vec3::new(4.0, 0.0, 0.0)];
        acceptor.coords = &distant;
        assert_eq!(
            evaluate(&donor, &acceptor, base())
                .unwrap()
                .directional_hbond,
            0.0
        );
        let missing = PreparedSites {
            bonds: &[],
            ..donor
        };
        assert!(evaluate(&missing, &acceptor, base()).is_err());
        let invalid = [Vec3::new(f64::NAN, 0.0, 0.0)];
        acceptor.coords = &invalid;
        assert!(evaluate(&acceptor, &acceptor, base()).is_err());
    }
    #[test]
    fn ring_orientation_and_cation_identity() {
        let ring = std::array::from_fn::<_, 6, _>(|i| {
            let angle = i as f64 * std::f64::consts::TAU / 6.0;
            Vec3::new(1.4 * angle.cos(), 1.4 * angle.sin(), 0.0)
        });
        let raised = ring.map(|p| p + Vec3::new(0.0, 0.0, 4.0));
        let bonds = std::array::from_fn::<_, 6, _>(|i| GraphBond {
            atoms: [i, (i + 1) % 6],
            aromatic: true,
        });
        let rings = [vec![0, 1, 2, 3, 4, 5]];
        let a = PreparedSites {
            coords: &ring,
            kinds: &[AtomKind::Heavy(ScorerSiteType::CH); 6],
            bonds: &bonds,
            aromatic_rings: Some(&rings),
            localized_cations: Some(&[]),
        };
        let b = PreparedSites {
            coords: &raised,
            ..a
        };
        let f = evaluate(&a, &b, base()).unwrap();
        assert_eq!(f.ring_contact, Some(1.0));
        assert!((f.parallel_ring_contact.unwrap() - 1.0).abs() < 1e-12);
        let edge_on = ring.map(|p| Vec3::new(p.x, 0.0, p.y + 4.0));
        let b = PreparedSites {
            coords: &edge_on,
            ..a
        };
        assert!(
            evaluate(&a, &b, base())
                .unwrap()
                .parallel_ring_contact
                .unwrap()
                < 1e-12
        );
        let c = PreparedSites {
            coords: &[Vec3::new(0.0, 0.0, 4.0)],
            kinds: &[AtomKind::Heavy(ScorerSiteType::NP)],
            bonds: &[],
            aromatic_rings: Some(&[]),
            localized_cations: Some(&[(0, 1)]),
        };
        assert!((evaluate(&a, &c, base()).unwrap().cation_pi.unwrap() - 1.0).abs() < 1e-12);
        assert!(evaluate(
            &a,
            &PreparedSites {
                localized_cations: Some(&[(0, 0)]),
                ..c
            },
            base()
        )
        .is_err());
        assert!(evaluate(&a, &PreparedSites { bonds: &[], ..b }, base()).is_err());
    }
}
