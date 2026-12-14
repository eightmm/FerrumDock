use super::graph::{adjacency, is_sulfonyl, source_id, Graph, Hybrid};
use super::{
    ChargeProvenance, HydrogenProvenance, NativeAtom, NativeAtomId, NativeLigandError as Error,
    NativeProfile, PartialChargeModel, SourceBondPerception,
};
use crate::gateway::Isotope;
use crate::{Bond, BondOrder, Element, HydrogenPolicy};
use fd_core::Vec3;

pub(super) fn complete(graph: &mut Graph, supplied_h: Option<&[Vec3]>) -> Result<(), Error> {
    let mut supplied = supplied_h.map(|h| h.iter().copied());
    let source_atoms = graph.atoms.len();
    for i in 0..source_atoms {
        let missing = graph.missing_hydrogens[i];
        if missing == 0 {
            continue;
        }
        let atom = &graph.atoms[i];
        let parent = source_id(atom);
        let positions = match &mut supplied {
            Some(h) => {
                let positions: Vec<_> = h.take(usize::from(missing)).collect();
                if positions.len() != usize::from(missing) {
                    return Err(Error::Atom(parent, "missing embedded hydrogen coordinates"));
                }
                positions
            }
            None => local_hydrogen_positions(graph, i, missing).ok_or(Error::Atom(
                parent,
                "cannot construct a nondegenerate local hydrogen geometry",
            ))?,
        };
        for (ordinal, position_angstrom) in (1..=missing).zip(positions) {
            let j = graph.atoms.len();
            graph.atoms.push(NativeAtom {
                id: NativeAtomId::GeneratedHydrogen { parent, ordinal },
                element: Element::H,
                position_angstrom,
                formal_charge: 0,
                isotope: Isotope::Default,
                partial_charge_e: f64::NAN,
                rigid_fragment: 0,
            });
            graph.bonds.push(Bond {
                atom_a: i,
                atom_b: j,
                order: BondOrder::Single,
                aromatic: false,
                rotatable: false,
            });
            graph.hybrid.push(Hybrid::Tetrahedral);
            graph.delocalized_nitrogen.push(false);
            graph.aromatic_donor.push(false);
        }
    }
    if supplied.is_some_and(|mut h| h.next().is_some()) {
        return Err(Error::Limit(
            "unexpected extra embedded hydrogen coordinates",
        ));
    }
    for (i, atom) in graph.atoms.iter().enumerate() {
        if !atom.position_angstrom.is_finite()
            || graph.atoms[..i].iter().any(|other| {
                (atom.position_angstrom - other.position_angstrom).norm_sq() < 0.35_f64.powi(2)
            })
        {
            return Err(Error::Atom(
                source_id(atom),
                "overlapping atoms or invalid generated coordinates",
            ));
        }
    }
    graph.adj = adjacency(&graph.atoms, &graph.bonds);
    Ok(())
}

fn unit(v: Vec3) -> Option<Vec3> {
    v.try_normalize(1e-6).ok()
}

fn orthogonal(v: Vec3) -> Option<Vec3> {
    let axis = [
        Vec3::new(1., 0., 0.),
        Vec3::new(0., 1., 0.),
        Vec3::new(0., 0., 1.),
    ]
    .into_iter()
    .min_by(|a, b| v.dot(*a).abs().total_cmp(&v.dot(*b).abs()))?;
    unit(axis - v * axis.dot(v))
}

fn local_hydrogen_positions(graph: &Graph, i: usize, missing: u8) -> Option<Vec<Vec3>> {
    let atom = &graph.atoms[i];
    let center = atom.position_angstrom;
    let mut neighbors: Vec<_> = graph.adj[i]
        .iter()
        .map(|&(j, _)| unit(graph.atoms[j].position_angstrom - center).map(|dir| (j, dir)))
        .collect::<Option<_>>()?;
    // Existing geometry, rather than source row order, resolves otherwise
    // free azimuths. These H positions are local proposals for docking.
    neighbors.sort_by(|a, b| spatial_order(a.1, b.1));
    let directions: Vec<_> = neighbors.iter().map(|&(_, dir)| dir).collect();
    let h = graph.hybrid[i];
    let generated = match (h, directions.as_slice(), missing) {
        (Hybrid::Linear, [a], 1) => vec![-*a],
        (Hybrid::Planar, [a, b], 1) => vec![unit(-(*a + *b))?],
        (Hybrid::Tetrahedral, [a, b, c], 1) => vec![unit(-(*a + *b + *c))?],
        (Hybrid::Tetrahedral, [a, b], 1 | 2) => {
            let anti = unit(-(*a + *b))? * (1_f64 / 3.).sqrt();
            let normal = unit(a.cross(*b))? * (2_f64 / 3.).sqrt();
            [anti + normal, anti - normal][..usize::from(missing)].to_vec()
        }
        (Hybrid::Planar | Hybrid::Tetrahedral, [a], 1..=3) => {
            let neighbor = neighbors[0].0;
            let other = graph.adj[neighbor]
                .iter()
                .filter(|&&(j, _)| j != i)
                .filter_map(|&(j, _)| {
                    let v =
                        graph.atoms[j].position_angstrom - graph.atoms[neighbor].position_angstrom;
                    unit(v - *a * v.dot(*a))
                })
                .min_by(|&a, &b| spatial_order(a, b));
            let side = match other {
                Some(v) => v,
                None => orthogonal(*a)?,
            };
            let normal = a.cross(side);
            let (cosine, increment) = match h {
                Hybrid::Planar => (-0.5_f64, std::f64::consts::PI),
                _ => (-1_f64 / 3., std::f64::consts::TAU / 3.),
            };
            (0..missing)
                .map(|k| {
                    let (sin, cos) = (f64::from(k) * increment).sin_cos();
                    *a * cosine + (side * cos + normal * sin) * (1. - cosine * cosine).sqrt()
                })
                .collect()
        }
        _ => return None,
    };
    let length = match (atom.element, h) {
        (Element::C, Hybrid::Tetrahedral) => 1.09,
        (Element::C, Hybrid::Planar) => 1.08,
        (Element::C, Hybrid::Linear) => 1.06,
        (Element::N, _) => 1.01,
        (Element::O, _) => 0.96,
        (Element::S, _) => 1.34,
        (Element::P, _) => 1.41,
        _ => return None,
    };
    Some(
        generated
            .into_iter()
            .map(|direction| center + direction * length)
            .collect(),
    )
}

fn spatial_order(a: Vec3, b: Vec3) -> std::cmp::Ordering {
    a.x.total_cmp(&b.x)
        .then_with(|| a.y.total_cmp(&b.y))
        .then_with(|| a.z.total_cmp(&b.z))
}

/// Orbital parameters for the supported elements in RDKit Release_2026_09_3,
/// Code/GraphMol/PartialCharges/GasteigerParams.cpp (sources in WS29-A).
fn coefficients(graph: &Graph, i: usize, delocalized_oxygen: bool) -> Result<[f64; 3], Error> {
    let atom = &graph.atoms[i];
    Ok(match (atom.element, graph.hybrid[i]) {
        (Element::H, _) => [7.17, 6.24, -0.56],
        (Element::C, Hybrid::Tetrahedral) => [7.98, 9.18, 1.88],
        (Element::C, Hybrid::Planar) => [8.79, 9.32, 1.51],
        (Element::C, Hybrid::Linear) => [10.39, 9.45, 0.73],
        (Element::N, Hybrid::Tetrahedral) => [11.54, 10.82, 1.36],
        (Element::N, Hybrid::Planar) => [12.87, 11.15, 0.85],
        (Element::N, Hybrid::Linear) => [15.68, 11.70, -0.27],
        (Element::O, _) if delocalized_oxygen => [17.07, 13.79, 0.47],
        (Element::O, Hybrid::Tetrahedral) => [14.18, 12.92, 1.39],
        (Element::O, Hybrid::Planar) => [17.07, 13.79, 0.47],
        (Element::F, _) => [14.66, 13.85, 2.31],
        (Element::Cl, _) => [11.00, 9.69, 1.35],
        (Element::Br, _) => [10.08, 8.47, 1.16],
        (Element::I, _) => [9.90, 7.96, 0.96],
        // Phosphorus is outside the compared RDKit environments; charges
        // stay on the approximate model (see `charge_model`).
        (Element::P, _) => [8.90, 8.24, 0.96],
        (Element::S, Hybrid::Tetrahedral) => [10.14, 9.13, 1.38],
        (Element::S, Hybrid::Planar) => [10.88, 9.49, 1.33],
        _ => {
            return Err(Error::Atom(
                source_id(atom),
                "no native partial charge parameter",
            ))
        }
    })
}

fn charge_model(graph: &Graph, perception: &[SourceBondPerception]) -> PartialChargeModel {
    if graph.atoms.iter().any(|atom| atom.element == Element::P) {
        return PartialChargeModel::ApproximateSigmaV1;
    }
    let neutral = graph.atoms.iter().all(|atom| atom.formal_charge == 0);
    if neutral && perception.iter().all(|b| !b.ring && !b.conjugated_single) {
        return PartialChargeModel::RdkitGasteiger12V1;
    }
    if perception.iter().any(|b| b.ring && !b.aromatic) {
        return PartialChargeModel::ApproximateSigmaV1;
    }
    // Neutral aromatic C/N systems and attached primary arylamines have
    // independently checked planar orbital assignments. Other conjugated
    // environments need a separate hybridization and resonance comparison.
    let aromatic_cn = neutral
        && graph.atoms.iter().enumerate().all(|(i, atom)| {
            let neighbors = &graph.adj[i];
            atom.element == Element::H
                || (matches!(atom.element, Element::C | Element::N)
                    && neighbors.iter().any(|&(_, e)| graph.bonds[e].aromatic))
                || (graph.delocalized_nitrogen[i]
                    && neighbors
                        .iter()
                        .filter(|&&(j, _)| graph.atoms[j].element == Element::H)
                        .count()
                        == 2
                    && neighbors.iter().any(|&(j, _)| {
                        graph.atoms[j].element == Element::C
                            && graph.adj[j].iter().any(|&(_, e)| graph.bonds[e].aromatic)
                    }))
        });
    if aromatic_cn || (0..graph.atoms.len()).all(|i| verified_environment(graph, perception, i)) {
        PartialChargeModel::RdkitGasteiger12V1
    } else {
        PartialChargeModel::ApproximateSigmaV1
    }
}

/// Atom environments whose hybridization, resonance seeding and final charge
/// were compared atom-by-atom with RDKit ComputeGasteigerCharges
/// (max |dq| <= 1e-5 e; WS29-A conformance audit, 2026-12-10). Anything else
/// in a conjugated or charged molecule stays on the approximate model.
fn verified_environment(graph: &Graph, perception: &[SourceBondPerception], i: usize) -> bool {
    let atom = &graph.atoms[i];
    let edges = &graph.adj[i];
    let order = |e: usize| graph.bonds[e].order;
    let aromatic = edges.iter().any(|&(_, e)| graph.bonds[e].aromatic);
    let conjugated = edges
        .iter()
        .any(|&(_, e)| perception.get(e).is_some_and(|p| p.conjugated_single));
    let only = |elements: &[Element]| {
        edges
            .iter()
            .all(|&(j, _)| elements.contains(&graph.atoms[j].element))
    };
    match (atom.element, atom.formal_charge) {
        (Element::H | Element::F | Element::Cl | Element::Br | Element::I, 0) => true,
        (Element::C, 0) => {
            // Non-aromatic C=C/C=N conjugation was not compared with RDKit.
            let alkene_like = edges.iter().any(|&(j, e)| {
                order(e) == BondOrder::Double && graph.atoms[j].element != Element::O
            });
            aromatic || !alkene_like || !conjugated
        }
        (Element::N, 0) => {
            aromatic
                || (graph.delocalized_nitrogen[i]
                    && edges
                        .iter()
                        .any(|&(_, e)| perception.get(e).is_some_and(|p| p.amide)))
                || (!conjugated && graph.hybrid[i] != Hybrid::Planar)
        }
        (Element::N, 1) => {
            edges.len() == 4
                && edges.iter().all(|&(j, e)| {
                    order(e) == BondOrder::Single
                        && matches!(graph.atoms[j].element, Element::C | Element::H)
                        && graph.hybrid[j] == Hybrid::Tetrahedral
                })
        }
        (Element::O, 0) => !aromatic && only(&[Element::C, Element::H, Element::S]),
        (Element::O, -1) => {
            // Carboxylate: terminal O- on a carbon that also carries a C=O.
            matches!(edges.as_slice(), &[(c, _)] if graph.atoms[c].element == Element::C
                && graph.adj[c].iter().filter(|&&(j, e)| {
                    graph.atoms[j].element == Element::O
                        && graph.adj[j].len() == 1
                        && order(e) == BondOrder::Double
                }).count() == 1)
        }
        (Element::S, 0) => {
            is_sulfonyl(
                &graph.adj,
                &graph.bonds,
                |j| (graph.atoms[j].element, graph.atoms[j].formal_charge),
                i,
            ) || (!conjugated && !aromatic)
        }
        _ => false,
    }
}

pub(super) fn assign_charges(
    graph: &mut Graph,
    perception: &[SourceBondPerception],
) -> Result<ChargeProvenance, Error> {
    let mut q: Vec<_> = graph
        .atoms
        .iter()
        .map(|a| f64::from(a.formal_charge))
        .collect();
    let formal_total_e = graph
        .atoms
        .iter()
        .map(|atom| i32::from(atom.formal_charge))
        .sum();
    let mut delocalized = vec![false; q.len()];
    // Seed resonance-equivalent carboxylate O atoms equally. Formal charges
    // and declared bond orders remain exactly as encoded in the source.
    for (i, atom) in graph.atoms.iter().enumerate() {
        if atom.element != Element::C {
            continue;
        }
        let oxygens: Vec<_> = graph.adj[i]
            .iter()
            .copied()
            .filter(|&(j, _)| graph.atoms[j].element == Element::O && graph.adj[j].len() == 1)
            .collect();
        if let [(a, ea), (b, eb)] = oxygens.as_slice() {
            let orders = (graph.bonds[*ea].order, graph.bonds[*eb].order);
            if matches!(
                orders,
                (BondOrder::Double, BondOrder::Single) | (BondOrder::Single, BondOrder::Double)
            ) && q[*a] + q[*b] == -1.
            {
                q[*a] = -0.5;
                q[*b] = -0.5;
                delocalized[*a] = true;
                delocalized[*b] = true;
            }
        }
    }
    let params: Vec<_> = delocalized
        .into_iter()
        .enumerate()
        .map(|(i, delocalized)| coefficients(graph, i, delocalized))
        .collect::<Result<_, _>>()?;
    let ionized: Vec<_> = graph
        .atoms
        .iter()
        .zip(&params)
        .map(|(atom, p)| {
            if atom.element == Element::H {
                20.02
            } else {
                p.iter().sum()
            }
        })
        .collect();
    let mut delta = vec![0.; q.len()];
    let mut electronegativity = vec![0.; q.len()];
    // RDKit/Meeko use twelve synchronous steps, starting at 1/2 and halving.
    // A small step under damping is not an electronegativity convergence test.
    const ITERATIONS: i32 = 12;
    for iteration in 1..=ITERATIONS {
        for ((chi, &[a, b, c]), &charge) in electronegativity.iter_mut().zip(&params).zip(&q) {
            *chi = a + charge * (b + c * charge);
        }
        delta.fill(0.);
        for bond in &graph.bonds {
            let (a, b) = (bond.atom_a, bond.atom_b);
            let difference = electronegativity[b] - electronegativity[a];
            let donor = if difference >= 0. { a } else { b };
            let transfer = difference / ionized[donor];
            delta[a] += transfer;
            delta[b] -= transfer;
        }
        let damping = 0.5_f64.powi(iteration);
        for (charge, step) in q.iter_mut().zip(&delta) {
            *charge += damping * step;
            if !charge.is_finite() || charge.abs() > 2. {
                return Err(Error::InvalidPartialCharges);
            }
        }
    }
    let partial_total_e = q.iter().sum::<f64>();
    if (partial_total_e - f64::from(formal_total_e)).abs() > 1e-10 {
        return Err(Error::InvalidPartialCharges);
    }
    for (atom, charge) in graph.atoms.iter_mut().zip(q) {
        atom.partial_charge_e = charge;
    }
    Ok(ChargeProvenance {
        model: charge_model(graph, perception),
        formal_total_e,
        partial_total_e,
        iterations: ITERATIONS as u32,
        unmerged_charges_e: graph
            .atoms
            .iter()
            .map(|a| (a.id, a.partial_charge_e))
            .collect(),
    })
}

pub(super) fn apply_profile(
    graph: &mut Graph,
    profile: NativeProfile,
    charges: &mut ChargeProvenance,
) -> Result<Vec<HydrogenProvenance>, Error> {
    let mut kept = vec![true; graph.atoms.len()];
    let mut hydrogens = Vec::new();
    for (i, keep) in kept.iter_mut().enumerate() {
        let atom = &graph.atoms[i];
        if atom.element != Element::H {
            continue;
        }
        let [(parent, _)] = graph.adj[i].as_slice() else {
            return Err(Error::Atom(
                source_id(atom),
                "hydrogen must have exactly one parent",
            ));
        };
        let parent = *parent;
        let merged = profile.hydrogen_policy() == HydrogenPolicy::UnitedNonpolarPolarRetained
            && graph.atoms[parent].element == Element::C;
        let transfer = if merged { atom.partial_charge_e } else { 0. };
        hydrogens.push((
            i,
            HydrogenProvenance {
                atom: atom.id,
                parent: source_id(&graph.atoms[parent]),
                position_angstrom: atom.position_angstrom,
                isotope: atom.isotope,
                prepared_index: None,
                transferred_charge_e: transfer,
            },
        ));
        graph.atoms[parent].partial_charge_e += transfer;
        *keep = !merged;
    }
    let mut map = vec![None; kept.len()];
    let mut next = 0;
    for (i, &keep) in kept.iter().enumerate() {
        if keep {
            map[i] = Some(next);
            next += 1;
        }
    }
    for (i, row) in &mut hydrogens {
        row.prepared_index = map[*i];
    }
    graph.bonds.retain_mut(|bond| {
        let (Some(a), Some(b)) = (map[bond.atom_a], map[bond.atom_b]) else {
            return false;
        };
        bond.atom_a = a;
        bond.atom_b = b;
        true
    });
    retain_rows(&mut graph.atoms, &kept);
    retain_rows(&mut graph.missing_hydrogens, &kept);
    retain_rows(&mut graph.hybrid, &kept);
    retain_rows(&mut graph.delocalized_nitrogen, &kept);
    retain_rows(&mut graph.aromatic_donor, &kept);
    graph.adj = adjacency(&graph.atoms, &graph.bonds);
    charges.partial_total_e = graph.atoms.iter().map(|a| a.partial_charge_e).sum();
    if (charges.partial_total_e - f64::from(charges.formal_total_e)).abs() > 1e-10 {
        return Err(Error::InvalidPartialCharges);
    }
    Ok(hydrogens.into_iter().map(|(_, row)| row).collect())
}

fn retain_rows<T>(rows: &mut Vec<T>, kept: &[bool]) {
    let mut selection = kept.iter().copied();
    rows.retain(|_| selection.next().expect("row map aligns with atoms"));
}
