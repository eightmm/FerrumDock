use super::graph::{source_id, Graph, Hybrid};
use super::{NativeAtomId, NativeLigandError as Error};
use crate::gateway::{BondStereo as SdfBondStereo, Isotope, SdfRecord, SdfVersion};
use crate::stereo::{
    induced_permutation_sign, BondStereo, ChiralParity, DoubleBondStereo, StereoMetadata,
    TetrahedralCenter,
};
use crate::{BondOrder, Element};
use fd_core::Vec3;

pub(super) fn validate(
    graph: &Graph,
    source: &SdfRecord,
    version: SdfVersion,
) -> Result<StereoMetadata, Error> {
    for bond in &source.bonds {
        if bond.stereo != SdfBondStereo::None {
            return Err(Error::Bond(
                crate::gateway::AtomId(bond.first),
                crate::gateway::AtomId(bond.second),
                "ambiguous or unsupported wedge/axial stereo annotation",
            ));
        }
    }
    let labels = refine_labels(graph);
    let mut stereo = StereoMetadata {
        atom_count: graph.atoms.len(),
        formal_charges: graph.atoms.iter().map(|a| Some(a.formal_charge)).collect(),
        isotopes: graph
            .atoms
            .iter()
            .map(|a| match a.isotope {
                Isotope::MassNumber(mass) => Some(mass),
                _ => None,
            })
            .collect(),
        aromatic_atoms: graph
            .adj
            .iter()
            .map(|edges| edges.iter().any(|&(_, e)| graph.bonds[e].aromatic))
            .collect(),
        ..StereoMetadata::default()
    };
    if graph.atoms.len() < source.atoms.len()
        || graph.atoms[..source.atoms.len()]
            .iter()
            .zip(&source.atoms)
            .any(|(g, s)| {
                !matches!(g.id, NativeAtomId::Source(_)) || g.position_angstrom != s.position
            })
    {
        return Err(Error::Limit("source and prepared atom ordering differ"));
    }
    for (i, atom) in source.atoms.iter().enumerate() {
        let error = |why| Error::Atom(source_id(&graph.atoms[i]), why);
        let ordinary_center = graph.hybrid[i] == Hybrid::Tetrahedral
            && matches!(
                (graph.atoms[i].element, atom.formal_charge),
                (Element::C, 0) | (Element::N, 1)
            )
            && graph.adj[i].len() == 4;
        let mut neighbors: Vec<_> = graph.adj[i].iter().map(|&(j, _)| j).collect();
        let chiral = ordinary_center
            && distinct_substituents(graph, &neighbors, &labels)
                .ok_or(error("unresolved stereogenic substituent equivalence"))?;
        if !chiral && atom.stereo_parity == 0 {
            continue;
        }
        if !chiral || !source.chiral_flag || !matches!(atom.stereo_parity, 1 | 2) {
            return Err(error(
                "tetrahedral center requires consistent absolute CTfile parity",
            ));
        }
        let parity = if atom.stereo_parity == 1 {
            ChiralParity::Cw
        } else {
            ChiralParity::Ccw
        };
        // V2000 uses atom order, with the unique H in the last reference
        // slot. V3000 atom CFG is accepted when bond and atom orders agree
        // in that reference frame. The generated H is the implicit slot.
        let mut reference = neighbors.clone();
        reference
            .sort_unstable_by_key(|&j| (graph.atoms[j].element == Element::H, graph.atoms[j].id));
        if version == SdfVersion::V3000 {
            let mut bond_order = graph.adj[i].clone();
            bond_order
                .sort_unstable_by_key(|&(j, edge)| (graph.atoms[j].element == Element::H, edge));
            if !reference
                .iter()
                .copied()
                .eq(bond_order.iter().map(|&(j, _)| j))
            {
                return Err(error("unsupported V3000 CFG neighbor ordering"));
            }
        }
        if tetrahedral_parity(graph, i, &reference) != Some(parity) {
            return Err(error("tetrahedral parity disagrees with the 3D conformer"));
        }
        neighbors.sort_unstable();
        let sign = induced_permutation_sign(&reference, &neighbors).expect("same neighbor set");
        stereo.tetrahedral_centers.push(TetrahedralCenter {
            center_atom: i,
            neighbors,
            parity: if sign < 0 { parity.flipped() } else { parity },
            implicit_hydrogen: false,
        });
    }
    for bond in &graph.bonds {
        if bond.aromatic || bond.order != BondOrder::Double {
            continue;
        }
        let (a, b) = (bond.atom_a, bond.atom_b);
        let error = |why| Error::Bond(source_id(&graph.atoms[a]), source_id(&graph.atoms[b]), why);
        let elements = (graph.atoms[a].element, graph.atoms[b].element);
        match elements {
            (Element::C, Element::O | Element::S) | (Element::O | Element::S, Element::C) => {
                continue
            }
            (Element::C, Element::C) => {}
            _ => return Err(error("unsupported non-carbon double bond stereo")),
        }
        let substituents = |i: usize, opposite| {
            graph.adj[i]
                .iter()
                .filter_map(|&(j, _)| (j != opposite).then_some(j))
                .collect::<Vec<_>>()
        };
        let sides = [substituents(a, b), substituents(b, a)];
        let [left, right] = sides.each_ref().map(Vec::as_slice);
        let ([l1, l2], [r1, r2]) = (left, right) else {
            return Err(error("unsupported alkene coordination"));
        };
        let left_distinct = distinct_substituents(graph, left, &labels);
        let right_distinct = distinct_substituents(graph, right, &labels);
        if left_distinct == Some(false) || right_distinct == Some(false) {
            continue;
        }
        if left_distinct.is_none() || right_distinct.is_none() {
            return Err(error("unresolved alkene substituent equivalence"));
        }
        let (left, cip_a) = preferred(graph, &labels, *l1, *l2);
        let (right, cip_b) = preferred(graph, &labels, *r1, *r2);
        if [left[0], right[0]]
            .iter()
            .any(|&i| matches!(graph.atoms[i].id, NativeAtomId::GeneratedHydrogen { .. }))
        {
            return Err(error(
                "alkene configuration requires source 3D reference substituents",
            ));
        }
        let same_side = alkene_side(graph, a, b, left, right).ok_or(error(
            "alkene 3D geometry does not uniquely encode cis or trans",
        ))?;
        stereo.double_bonds.push(DoubleBondStereo {
            atom_a: a,
            atom_b: b,
            ref_a: Some(left[0]),
            ref_b: Some(right[0]),
            stereo: match (same_side, cip_a && cip_b) {
                (true, true) => BondStereo::Z,
                (false, true) => BondStereo::E,
                (true, false) => BondStereo::Cis,
                (false, false) => BondStereo::Trans,
            },
        });
    }
    stereo.validate().map_err(Error::Stereo)?;
    Ok(stereo)
}

fn tetrahedral_parity(graph: &Graph, i: usize, neighbors: &[usize]) -> Option<ChiralParity> {
    let mut directions = [Vec3::ZERO; 4];
    for (direction, &j) in directions.iter_mut().zip(neighbors) {
        *direction = (graph.atoms[j].position_angstrom - graph.atoms[i].position_angstrom)
            .try_normalize(1e-6)
            .ok()?;
    }
    let [a, b, c, d] = directions;
    let signed = (a - d).cross(b - d).dot(c - d);
    if signed.abs() < 0.1 {
        return None;
    }
    Some(if signed < 0. {
        ChiralParity::Cw
    } else {
        ChiralParity::Ccw
    })
}

fn alkene_side(
    graph: &Graph,
    a: usize,
    b: usize,
    left: [usize; 2],
    right: [usize; 2],
) -> Option<bool> {
    let position = |i: usize| graph.atoms[i].position_angstrom;
    let axis = (position(b) - position(a)).try_normalize(1e-6).ok()?;
    let projected = |i, j| {
        let offset: Vec3 = position(j) - position(i);
        let transverse = offset - axis * offset.dot(axis);
        transverse.try_normalize(0.1).ok()
    };
    let l = projected(a, left[0])?;
    let r = projected(b, right[0])?;
    if l.dot(projected(a, left[1])?) > -0.85 || r.dot(projected(b, right[1])?) > -0.85 {
        return None;
    }
    let alignment = l.dot(r);
    (alignment.abs() >= 0.85).then_some(alignment > 0.)
}

fn preferred(graph: &Graph, labels: &[usize], a: usize, b: usize) -> ([usize; 2], bool) {
    let priority = |i: usize| {
        let atom = &graph.atoms[i];
        (
            super::scoring::atomic_number(atom.element),
            isotope_key(atom.element, atom.isotope),
        )
    };
    let (pa, pb) = (priority(a), priority(b));
    let ordered = if (pa, labels[a]) > (pb, labels[b]) {
        [a, b]
    } else {
        [b, a]
    };
    (ordered, pa != pb)
}

fn distinct_substituents(graph: &Graph, refs: &[usize], labels: &[usize]) -> Option<bool> {
    let mut uncertain = false;
    for (i, &a) in refs.iter().enumerate() {
        for &b in &refs[..i] {
            if labels[a] != labels[b] {
                continue;
            }
            // Only certify equal constitution locally for terminal atoms or
            // branches consisting entirely of equivalent terminal neighbors.
            let terminal = |j: usize| {
                graph.atoms[j].element == Element::C
                    && graph.adj[j]
                        .iter()
                        .filter(|&&(n, _)| graph.adj[n].len() == 1)
                        .count()
                        + 1
                        == graph.adj[j].len()
            };
            if graph.adj[a].len() == 1 || (terminal(a) && terminal(b)) {
                return Some(false);
            }
            uncertain = true;
        }
    }
    if uncertain {
        None
    } else {
        Some(true)
    }
}

fn isotope_key(element: Element, isotope: Isotope) -> i32 {
    let ordinary_mass = match element {
        Element::H => 1,
        Element::C => 12,
        Element::N => 14,
        Element::O => 16,
        Element::F => 19,
        Element::S => 32,
        Element::Cl => 35,
        Element::Br => 79,
        Element::I => 127,
        _ => unreachable!("native graph element"),
    };
    match isotope {
        Isotope::Default => ordinary_mass,
        Isotope::MassNumber(mass) => i32::from(mass),
        Isotope::MassDifference(diff) => ordinary_mass + i32::from(diff),
    }
}

fn refine_labels(graph: &Graph) -> Vec<usize> {
    fn ranks<T: Ord>(rows: &[T]) -> Vec<usize> {
        let mut keys: Vec<_> = rows.iter().collect();
        keys.sort_unstable();
        keys.dedup();
        rows.iter()
            .map(|row| keys.binary_search(&row).expect("rank for every row"))
            .collect()
    }
    let atoms: Vec<_> = graph
        .atoms
        .iter()
        .map(|a| {
            (
                super::scoring::atomic_number(a.element),
                isotope_key(a.element, a.isotope),
                a.formal_charge,
            )
        })
        .collect();
    let mut current = ranks(&atoms);
    loop {
        let rows: Vec<_> = graph
            .adj
            .iter()
            .enumerate()
            .map(|(i, edges)| {
                let mut neighbors: Vec<_> = edges
                    .iter()
                    .map(|&(j, e)| {
                        let b = graph.bonds[e];
                        (if b.aromatic { 4 } else { b.order as u8 }, current[j])
                    })
                    .collect();
                neighbors.sort_unstable();
                (current[i], neighbors)
            })
            .collect();
        let next = ranks(&rows);
        if next == current {
            return current;
        }
        current = next;
    }
}
