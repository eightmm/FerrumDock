//! Research-only pose ranking features in units of satisfied polar sites.

use super::descriptors::{
    away_from_neighbors, ChemElement, Hybridization, ReceptorChemCache, StaticChemTopology,
};
use super::terms::{smooth_fall, smooth_rise, smooth_window};
use crate::EvalError;
use fd_core::Vec3;

const TARGET: f64 = 2.9;
const CONE_COS: f64 = 1.0 / 3.0;

#[derive(Clone, Copy)]
enum Direction {
    Fixed(Vec3),
    Cone(Vec3),
}

impl Direction {
    fn alignment(self, toward: Vec3, donor: bool) -> f64 {
        match self {
            Self::Cone(axis) => smooth_fall((axis.dot(toward) - CONE_COS).abs(), 0.10, 0.45).0,
            Self::Fixed(axis) if donor => smooth_rise(axis.dot(toward), 0.65, 0.95).0,
            Self::Fixed(axis) => smooth_rise(axis.dot(toward), 0.0, 0.65).0,
        }
    }

    // Nearest point on the ideal cone ring, with azimuth set by the probe.
    fn project(self, toward: Vec3) -> Option<Vec3> {
        match self {
            Self::Fixed(axis) => Some(axis),
            Self::Cone(axis) => {
                let radial = toward - axis * axis.dot(toward);
                let unit = radial.try_normalize(1e-8).ok()?;
                Some(axis * CONE_COS + unit * (1.0 - CONE_COS * CONE_COS).sqrt())
            }
        }
    }
}

#[derive(Default)]
struct Site {
    can_donate: bool,
    can_accept: bool,
    donor: Option<Direction>,
    acceptor: Option<Direction>,
}

fn sites(topo: &StaticChemTopology, coords: &[Vec3]) -> Result<Vec<Site>, EvalError> {
    if coords.len() != topo.atoms.len() {
        return Err(EvalError::Dimension {
            expected: topo.atoms.len(),
            actual: coords.len(),
        });
    }
    for (atom, point) in topo.atoms.iter().zip(coords) {
        if atom.element != ChemElement::H && !point.is_finite() {
            return Err(EvalError::NonFinite("polar heavy atom coordinates"));
        }
    }

    let mut sites = Vec::with_capacity(coords.len());
    sites.resize_with(coords.len(), Site::default);
    let heavy = |i: usize| {
        topo.atoms
            .get(i)
            .filter(|a| a.element != ChemElement::H)
            .ok_or(EvalError::InvalidInput("invalid polar heavy atom index"))
    };
    let axis = |i: usize, neighbors: &[Option<usize>; 3], count: u8| {
        heavy(i)?;
        let Some(bonds) = neighbors.get(..usize::from(count)) else {
            return Err(EvalError::InvalidInput("invalid polar neighbor count"));
        };
        for &bond in bonds {
            let j = bond.ok_or(EvalError::InvalidInput("missing polar neighbor"))?;
            heavy(j)?;
            if i == j || (coords[i] - coords[j]).norm() <= 1e-6 {
                return Ok(None);
            }
        }
        let (axis, valid) = away_from_neighbors(coords[i], neighbors, count, coords);
        Ok(valid.then_some(axis))
    };

    for d in &topo.donors {
        let i = d.heavy_atom;
        let atom = heavy(i)?;
        sites[i].can_donate = true;
        let Some(axis) = axis(i, &d.heavy_neighbors, d.heavy_neighbor_count)? else {
            continue;
        };
        // Explicit HD records repeat a heavy site. A single bond alone cannot
        // determine a fixed H direction, especially for planar terminal NH2.
        if d.heavy_neighbor_count == 1 {
            let Some(parent) = d.heavy_neighbors[0] else {
                continue;
            };
            let parent = heavy(parent)?;
            if d.is_rotatable_donor
                && matches!(atom.element, ChemElement::O | ChemElement::N)
                && atom.hybridization == Hybridization::Sp3
                && !atom.is_aromatic
                && !atom.is_amide
                && !atom.is_conjugated
                && parent.element == ChemElement::C
                && parent.hybridization == Hybridization::Sp3
            {
                sites[i].donor = Some(Direction::Cone(axis));
            }
        } else {
            sites[i].donor = Some(Direction::Fixed(axis));
        }
    }
    for a in &topo.acceptors {
        let i = a.heavy_atom;
        let direction = axis(i, &a.heavy_neighbors, a.heavy_neighbor_count)?;
        sites[i].can_accept = true;
        sites[i].acceptor = direction.map(Direction::Fixed);
    }
    Ok(sites)
}

fn anchor(rec: &ReceptorChemCache, i: usize, direction: Direction, delta: Vec3, unit: Vec3) -> f64 {
    let Some(offset) = direction.project(unit).map(|v| v * TARGET) else {
        return 0.0;
    };
    let fit = smooth_fall((delta - offset).norm(), 0.3, 1.4).0;
    if fit == 0.0 {
        return 0.0;
    }
    let target = rec.frame.coords[i] + offset;
    // Receptor-only clearance for a polar probe. Include bonded neighbors
    // and exclude only the source atom.
    let mut clearance = 1.0_f64;
    for &j in &rec.heavy_indices {
        if j != i {
            let r = (target - rec.frame.coords[j]).norm();
            clearance = clearance.min(smooth_rise(r, 2.5, 3.1).0);
            if clearance == 0.0 {
                break;
            }
        }
    }
    fit * clearance
}

/// Return [directional_hbond, receptor_anchor] for a pose, lower is better.
/// Coordinates follow prepared atom order. Hydrogen slots are ignored entirely.
/// Directional reward is the negative sum of best radial × angular matches per
/// ligand atom. Anchor reward is the negative sum of best accessible projection
/// matches per receptor atom, independent of the ligand's local orientation.
pub fn polar_features(
    rec: &ReceptorChemCache,
    lig: &StaticChemTopology,
    coords: &[Vec3],
) -> Result<[f64; 2], crate::EvalError> {
    let ligand: Vec<_> = sites(lig, coords)?
        .into_iter()
        .enumerate()
        .filter(|(_, site)| site.can_donate || site.can_accept)
        .collect();
    let receptor = sites(&rec.topology, &rec.frame.coords)?;
    let mut best_lig = vec![0.0_f64; ligand.len()];
    let mut anchors = 0.0;
    for (i, r) in receptor.iter().enumerate() {
        if r.donor.is_none() && r.acceptor.is_none() {
            continue;
        }
        let mut best_anchor = 0.0_f64;
        for (best, (j, l)) in best_lig.iter_mut().zip(&ligand) {
            let delta = coords[*j] - rec.frame.coords[i];
            let distance = delta.norm();
            if !distance.is_finite() {
                return Err(EvalError::NonFinite("polar pair distance"));
            }
            if distance <= 1e-8 || distance >= TARGET + 1.4 {
                continue;
            }
            let radial = smooth_window(distance, 2.3, 2.7, 3.1, 3.6).0;
            let unit = delta * (1.0 / distance);
            for (rec_dir, compatible, lig_dir, rec_donates) in [
                (r.donor, l.can_accept, l.acceptor, true),
                (r.acceptor, l.can_donate, l.donor, false),
            ] {
                let Some(rd) = rec_dir.filter(|_| compatible) else {
                    continue;
                };
                if let Some(ld) = lig_dir {
                    let score = radial
                        * rd.alignment(unit, rec_donates)
                        * ld.alignment(-unit, !rec_donates);
                    *best = best.max(score);
                }
                if best_anchor < 1.0 {
                    best_anchor = best_anchor.max(anchor(rec, i, rd, delta, unit));
                }
            }
        }
        anchors += best_anchor;
    }
    Ok([-best_lig.iter().sum::<f64>(), -anchors])
}

#[cfg(test)]
mod tests {
    use super::super::descriptors::{
        AcceptorSite, ChemAtomDescriptor, DonorSite, HydrogenGeometryMode, ResidueRole,
    };
    use super::*;

    const X: Vec3 = Vec3::new(1.0, 0.0, 0.0);
    const MODE: HydrogenGeometryMode = HydrogenGeometryMode::Explicit;

    fn molecule(elements: &[ChemElement]) -> StaticChemTopology {
        let mut topo = StaticChemTopology::empty(MODE);
        for (i, &element) in elements.iter().enumerate() {
            topo.atoms.push(ChemAtomDescriptor {
                atom_index: i,
                serial: i as u32 + 1,
                element,
                xs_type: None,
                formal_charge: None,
                partial_charge: 0.0,
                hybridization: Hybridization::Sp3,
                is_aromatic: false,
                ring_size_min: None,
                is_hbond_donor: false,
                is_hbond_acceptor: false,
                is_hydrophobic: false,
                is_amide: false,
                is_conjugated: false,
                is_halogen_donor: false,
                residue_role: ResidueRole::Other,
                heavy_neighbors: [None; 4],
                heavy_neighbor_count: 0,
                metal_kind: None,
                pb_vdw_radius: 1.6,
                pb_cov_radius: 0.7,
            });
            if element != ChemElement::H {
                topo.heavy_atom_count += 1;
            }
        }
        topo
    }

    fn acceptor() -> StaticChemTopology {
        let mut topo = molecule(&[ChemElement::O, ChemElement::C]);
        topo.atoms[0].hybridization = Hybridization::Sp2;
        topo.atoms[0].is_hbond_acceptor = true;
        topo.acceptors.push(AcceptorSite {
            heavy_atom: 0,
            heavy_neighbors: [Some(1), None, None],
            heavy_neighbor_count: 1,
            is_charged: false,
            residue_role: ResidueRole::Other,
        });
        topo
    }

    fn donor(el: ChemElement, terminal: bool) -> StaticChemTopology {
        let last = if terminal {
            ChemElement::H
        } else {
            ChemElement::C
        };
        let mut topo = molecule(&[el, ChemElement::C, ChemElement::H, last]);
        topo.atoms[0].is_hbond_donor = true;
        topo.donors.push(DonorSite {
            heavy_atom: 0,
            hydrogen_atom: Some(2),
            heavy_neighbors: [Some(1), (!terminal).then_some(3), None],
            heavy_neighbor_count: if terminal { 1 } else { 2 },
            is_charged: false,
            residue_role: ResidueRole::Other,
            ideal_cone_cos: 0.3333,
            virtual_is_cone: false,
            is_rotatable_donor: terminal,
        });
        if terminal && el == ChemElement::N {
            topo.donors.push(DonorSite {
                hydrogen_atom: Some(3),
                ..topo.donors[0]
            });
        }
        topo
    }

    fn cache(topo: StaticChemTopology, coords: &[Vec3]) -> ReceptorChemCache {
        ReceptorChemCache::build(topo, coords, MODE, 5.0).unwrap()
    }

    #[test]
    fn fixed_bisector_and_receptor_projection_are_distinct() {
        let rec = cache(acceptor(), &[Vec3::ZERO, -X]);
        let lig = donor(ChemElement::N, false);
        let mut pose = [
            X * TARGET,
            Vec3::new(3.6, 1.2, 0.0),
            X,
            Vec3::new(3.6, -1.2, 0.0),
        ];
        assert_eq!(polar_features(&rec, &lig, &pose).unwrap(), [-1.0, -1.0]);
        pose[1].x = 2.2;
        pose[3].x = 2.2;
        assert_eq!(polar_features(&rec, &lig, &pose).unwrap(), [0.0, -1.0]);
        pose[0] = -X * TARGET;
        assert_eq!(polar_features(&rec, &lig, &pose).unwrap(), [0.0; 2]);
        assert_eq!(
            polar_features(&rec, &acceptor(), &[X * TARGET, X * 4.0]).unwrap(),
            [0.0; 2]
        );
    }

    #[test]
    fn cone_requires_supported_graph_and_ignores_all_hydrogen_slots() {
        let rec = cache(acceptor(), &[Vec3::ZERO, -X]);
        let center = X * TARGET;
        let mut pose = [center, center + Vec3::new(CONE_COS, 0.0, 0.943), X, -X];
        for el in [ChemElement::O, ChemElement::N] {
            let mut lig = donor(el, true);
            let expected = polar_features(&rec, &lig, &pose).unwrap();
            assert_eq!(expected, [-1.0, -1.0]);
            pose[2] = Vec3::new(f64::NAN, f64::INFINITY, 1e100);
            pose[3] = Vec3::ZERO;
            assert_eq!(polar_features(&rec, &lig, &pose).unwrap(), expected);
            lig.atoms[0].is_amide = true;
            assert_eq!(polar_features(&rec, &lig, &pose).unwrap(), [0.0, -1.0]);
        }
        pose[1] = center + X;
        assert_eq!(
            polar_features(&rec, &donor(ChemElement::O, true), &pose).unwrap(),
            [0.0, -1.0]
        );
        pose[1] = center + Vec3::new(CONE_COS, 0.0, 0.943);
        assert_eq!(
            polar_features(&rec, &donor(ChemElement::S, true), &pose).unwrap(),
            [0.0, -1.0]
        );
    }

    #[test]
    fn receptor_cone_saturates_and_respects_heavy_occlusion() {
        let mut topo = donor(ChemElement::N, true);
        let mut points = [Vec3::ZERO, -X, X, -X];
        let target = Vec3::new(CONE_COS, (1.0 - CONE_COS * CONE_COS).sqrt(), 0.0) * TARGET;
        let rec = cache(topo.clone(), &points);
        let lig = acceptor();
        let pose = [target, target * 1.4];
        assert_eq!(polar_features(&rec, &lig, &pose).unwrap(), [-1.0, -1.0]);
        points[2] = target;
        assert_eq!(
            polar_features(&cache(topo.clone(), &points), &lig, &pose).unwrap(),
            [-1.0, -1.0]
        );
        topo.atoms[3].element = ChemElement::C;
        topo.heavy_atom_count += 1;
        topo.donors.pop();
        points[3] = target + X * 2.0;
        assert_eq!(
            polar_features(&cache(topo, &points), &lig, &pose).unwrap(),
            [-1.0, 0.0]
        );
    }

    #[test]
    fn competing_ligand_atoms_share_one_receptor_anchor() {
        let rec = cache(
            donor(ChemElement::N, false),
            &[
                Vec3::ZERO,
                Vec3::new(-0.7, 1.2, 0.0),
                X,
                Vec3::new(-0.7, -1.2, 0.0),
            ],
        );
        let mut lig = acceptor();
        lig.atoms.push(ChemAtomDescriptor {
            atom_index: 2,
            serial: 3,
            ..lig.atoms[0]
        });
        lig.heavy_atom_count += 1;
        lig.acceptors.push(AcceptorSite {
            heavy_atom: 2,
            ..lig.acceptors[0]
        });
        let pose = [
            Vec3::new(TARGET, 0.2, 0.0),
            X * 4.1,
            Vec3::new(TARGET, -0.2, 0.0),
        ];
        assert_eq!(polar_features(&rec, &lig, &pose).unwrap(), [-2.0, -1.0]);
    }

    #[test]
    fn invalid_heavy_coordinates_and_degenerate_geometry() {
        let rec = cache(acceptor(), &[Vec3::ZERO, -X]);
        let lig = donor(ChemElement::O, true);
        assert!(matches!(
            polar_features(&rec, &lig, &[]),
            Err(EvalError::Dimension { .. })
        ));
        let mut pose = [Vec3::ZERO; 4];
        assert_eq!(polar_features(&rec, &lig, &pose).unwrap(), [0.0; 2]);
        pose[0] = X * 20.0;
        assert_eq!(polar_features(&rec, &lig, &pose).unwrap(), [0.0; 2]);
        pose[1].y = f64::NAN;
        assert!(matches!(
            polar_features(&rec, &lig, &pose),
            Err(EvalError::NonFinite(_))
        ));
    }
}
