use super::graph::{source_id, Graph, Hybrid};
use super::{NativeAtomId, NativeLigandError as Error, NativeStereoPolicy};
use crate::gateway::{
    BondStereo as SdfBondStereo, DeclaredBondOrder, Isotope, SdfRecord, SdfVersion,
};
use crate::stereo::{
    BondStereo, ChiralParity, DoubleBondStereo, StereoMetadata, TetrahedralCenter,
};
use crate::{BondOrder, Element};
use fd_core::Vec3;

const MAX_MONOCYCLE_RING_SIZE: usize = 8;
const MAX_EXOCYCLIC_SUBTREE_ATOMS: usize = 16;

pub(super) fn validate(
    graph: &Graph,
    source: &SdfRecord,
    version: SdfVersion,
    policy: NativeStereoPolicy,
) -> Result<(StereoMetadata, Vec<usize>), Error> {
    for bond in &source.bonds {
        // 3D coordinates alone define parity; wedges are redundant there.
        if !matches!(
            bond.stereo,
            SdfBondStereo::None | SdfBondStereo::Up | SdfBondStereo::Down
        ) {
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
                g.id != NativeAtomId::Source(crate::gateway::AtomId(s.number))
                    || g.position_angstrom != s.position
            })
    {
        return Err(Error::Limit("source and prepared atom ordering differ"));
    }
    let mut observed = Vec::new();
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
            && distinct_substituents(graph, source, Some(i), &neighbors, &labels)
                .ok_or(error("unresolved stereogenic substituent equivalence"))?;
        if graph.atoms[i].element == Element::P
            && graph.adj[i].len() == 4
            && (0..4)
                .all(|a| (0..a).all(|b| labels[graph.adj[i][a].0] != labels[graph.adj[i][b].0]))
        {
            return Err(error("stereogenic phosphorus center is unsupported"));
        }
        if !chiral && atom.stereo_parity == 0 {
            continue;
        }
        // Opt-in: V2000 neutral carbon with explicit parity and a clear chiral
        // flag is read as observed 3D parity, never as an absolute declaration.
        let observed_carbon = !source.chiral_flag
            && policy == NativeStereoPolicy::ObservedV2000CarbonParity3d
            && version == SdfVersion::V2000
            && graph.atoms[i].element == Element::C
            && atom.formal_charge == 0;
        if !chiral
            || !(source.chiral_flag || observed_carbon)
            || !matches!(atom.stereo_parity, 1 | 2)
        {
            return Err(error(
                "tetrahedral center requires consistent absolute CTfile parity",
            ));
        }
        let parity = if atom.stereo_parity == 1 {
            ChiralParity::Cw
        } else {
            ChiralParity::Ccw
        };
        // Use the RDKit-compatible atom-block reference frame. Graph indices
        // follow the source rows, with generated atoms appended for implicit H.
        neighbors.sort_unstable();
        if version == SdfVersion::V3000 {
            // Only accept CFG when bond order agrees with the atom-block frame.
            let mut bond_order = graph.adj[i].clone();
            bond_order.sort_unstable_by_key(|&(_, edge)| edge);
            if !neighbors
                .iter()
                .copied()
                .eq(bond_order.iter().map(|&(j, _)| j))
            {
                return Err(error("unsupported V3000 CFG neighbor ordering"));
            }
        }
        if tetrahedral_parity(graph, i, &neighbors) != Some(parity) {
            return Err(error("tetrahedral parity disagrees with the 3D conformer"));
        }
        if observed_carbon {
            if !robust_tetrahedron(graph, i, &neighbors) {
                return Err(error(
                    "observed carbon parity requires robust source tetrahedral geometry",
                ));
            }
            observed.push(i);
        }
        stereo.tetrahedral_centers.push(TetrahedralCenter {
            center_atom: i,
            neighbors,
            parity,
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
            // Graph perception admits two S=O bonds only on sulfonyl sulfur,
            // whose terminal oxygens carry no double-bond stereo.
            (Element::S, Element::O) | (Element::O, Element::S) => continue,
            // Terminal P=O/P=S: no substituent pair to order.
            (Element::P, Element::O | Element::S) | (Element::O | Element::S, Element::P) => {
                continue
            }
            (Element::C, Element::C) => {}
            // Acyclic imine, oxime, hydrazone; ring C=N has no E/Z here.
            (Element::C, Element::N) | (Element::N, Element::C) => {
                if bond_in_ring(graph, a, b) {
                    continue;
                }
            }
            _ => return Err(error("unsupported non-carbon double bond stereo")),
        }
        let substituents = |i: usize, opposite| {
            graph.adj[i]
                .iter()
                .filter_map(|&(j, _)| (j != opposite).then_some(j))
                .collect::<Vec<_>>()
        };
        let sides = [substituents(a, b), substituents(b, a)];
        let mut oriented = [([0; 2], true); 2];
        let mut symmetric = false;
        for (k, (side, &atom)) in sides.iter().zip(&[a, b]).enumerate() {
            oriented[k] = match side.as_slice() {
                [x, y] => {
                    let distinct = distinct_substituents(graph, source, None, side, &labels);
                    if distinct.is_none() {
                        return Err(error("unresolved alkene substituent equivalence"));
                    }
                    symmetric |= distinct == Some(false);
                    preferred(graph, &labels, *x, *y)
                }
                // Imine nitrogen: the lone pair is the lowest-priority partner.
                [x] if graph.atoms[atom].element == Element::N => ([*x, *x], true),
                _ => return Err(error("unsupported alkene coordination")),
            };
        }
        if symmetric {
            continue;
        }
        let [(left, cip_a), (right, cip_b)] = oriented;
        if [left[0], right[0]]
            .iter()
            .any(|&i| matches!(graph.atoms[i].id, NativeAtomId::GeneratedHydrogen { .. }))
        {
            return Err(error(
                "alkene configuration requires source 3D reference substituents",
            ));
        }
        let same_side = alkene_side(graph, a, b, left, right, [sides[0].len(), sides[1].len()])
            .ok_or(error(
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
    Ok((stereo, observed))
}

/// The center lies strictly inside its four neighbors: every three unit
/// directions span at least `OBSERVED_PARITY_MIN_SUBVOLUME` with one common
/// orientation. Rejects planar, collapsed and one-sided (inverted-umbrella)
/// geometry, and at most one neighbor may be a generated hydrogen.
fn robust_tetrahedron(graph: &Graph, i: usize, neighbors: &[usize]) -> bool {
    let generated = neighbors
        .iter()
        .filter(|&&j| matches!(graph.atoms[j].id, NativeAtomId::GeneratedHydrogen { .. }))
        .count();
    if neighbors.len() != 4 || generated > 1 {
        return false;
    }
    let mut d = [Vec3::ZERO; 4];
    for (direction, &j) in d.iter_mut().zip(neighbors) {
        match (graph.atoms[j].position_angstrom - graph.atoms[i].position_angstrom)
            .try_normalize(1e-6)
        {
            Ok(unit) => *direction = unit,
            Err(_) => return false,
        }
    }
    let det = |a: Vec3, b: Vec3, c: Vec3| a.cross(b).dot(c);
    let volumes = [
        det(d[1], d[2], d[3]),
        -det(d[0], d[2], d[3]),
        det(d[0], d[1], d[3]),
        -det(d[0], d[1], d[2]),
    ];
    let sign = volumes[0].signum();
    volumes
        .iter()
        .all(|v| v.signum() == sign && v.abs() >= super::OBSERVED_PARITY_MIN_SUBVOLUME)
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
    arity: [usize; 2],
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
    // A one-substituent side (imine N) has no partner to check planarity against.
    let planar = |center, side: [usize; 2], dir: Vec3, count| {
        count == 1 || projected(center, side[1]).is_some_and(|other| dir.dot(other) <= -0.85)
    };
    if !planar(a, left, l, arity[0]) || !planar(b, right, r, arity[1]) {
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

fn distinct_substituents(
    graph: &Graph,
    source: &SdfRecord,
    center: Option<usize>,
    refs: &[usize],
    labels: &[usize],
) -> Option<bool> {
    let mut uncertain = false;
    for (i, &a) in refs.iter().enumerate() {
        for &b in &refs[..i] {
            if labels[a] != labels[b] {
                continue;
            }
            // Only certify equal constitution locally for terminal atoms,
            // branches consisting entirely of equivalent terminal neighbors,
            // or a proven neutral saturated simple monocycle symmetry.
            let terminal = |j: usize| {
                graph.atoms[j].element == Element::C
                    && graph.adj[j]
                        .iter()
                        .filter(|&&(n, _)| graph.adj[n].len() == 1)
                        .count()
                        + 1
                        == graph.adj[j].len()
            };
            if graph.adj[a].len() == 1
                || (terminal(a) && terminal(b))
                || center.is_some_and(|c| certified_monocycle_equivalence(graph, source, c, a, b))
            {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CheckedAtomLabel {
    atomic_number: u8,
    isotope_mass: i32,
    raw_isotope: (u8, i32),
    formal_charge: i8,
    hybrid: Hybrid,
    degree: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CheckedSubtree {
    label: CheckedAtomLabel,
    children: Vec<CheckedSubtree>,
}

fn raw_isotope_key(isotope: Isotope) -> (u8, i32) {
    match isotope {
        Isotope::Default => (0, 0),
        Isotope::MassNumber(mass) => (1, i32::from(mass)),
        Isotope::MassDifference(diff) => (2, i32::from(diff)),
    }
}

fn checked_neutral_unmarked_atom(
    graph: &Graph,
    source: &SdfRecord,
    u: usize,
) -> Option<CheckedAtomLabel> {
    let atom = graph.atoms.get(u)?;
    if atom.formal_charge != 0 {
        return None;
    }
    if let Some(src) = source.atoms.get(u) {
        if src.number != u + 1
            || src.stereo_parity != 0
            || src.formal_charge != 0
            || src.isotope != atom.isotope
        {
            return None;
        }
    } else if !matches!(atom.id, NativeAtomId::GeneratedHydrogen { .. })
        || atom.element != Element::H
        || atom.isotope != Isotope::Default
    {
        return None;
    }
    Some(CheckedAtomLabel {
        atomic_number: super::scoring::atomic_number(atom.element),
        isotope_mass: isotope_key(atom.element, atom.isotope),
        raw_isotope: raw_isotope_key(atom.isotope),
        formal_charge: atom.formal_charge,
        hybrid: graph.hybrid[u],
        degree: graph.adj[u].len(),
    })
}

fn is_unmarked_single_edge(
    graph: &Graph,
    source: &SdfRecord,
    u: usize,
    v: usize,
    edge: usize,
) -> bool {
    let Some(bond) = graph.bonds.get(edge) else {
        return false;
    };
    if !((bond.atom_a == u && bond.atom_b == v) || (bond.atom_a == v && bond.atom_b == u))
        || bond.aromatic
        || bond.order != BondOrder::Single
    {
        return false;
    }
    if let Some(sb) = source.bonds.get(edge) {
        ((sb.first == u + 1 && sb.second == v + 1) || (sb.first == v + 1 && sb.second == u + 1))
            && sb.order == DeclaredBondOrder::Single
            && sb.stereo == SdfBondStereo::None
    } else {
        (u >= source.atoms.len()) ^ (v >= source.atoms.len())
    }
}

fn is_center_exocyclic_single_edge(
    graph: &Graph,
    source: &SdfRecord,
    center: usize,
    exo: usize,
    edge: usize,
) -> bool {
    let Some(bond) = graph.bonds.get(edge) else {
        return false;
    };
    if !((bond.atom_a == center && bond.atom_b == exo)
        || (bond.atom_a == exo && bond.atom_b == center))
        || bond.aromatic
        || bond.order != BondOrder::Single
    {
        return false;
    }
    if let Some(sb) = source.bonds.get(edge) {
        if !((sb.first == center + 1 && sb.second == exo + 1)
            || (sb.first == exo + 1 && sb.second == center + 1))
            || sb.order != DeclaredBondOrder::Single
        {
            return false;
        }
        sb.stereo == SdfBondStereo::None
            || (sb.first == exo + 1
                && source
                    .atoms
                    .get(exo)
                    .is_some_and(|a| matches!(a.stereo_parity, 1 | 2)))
    } else {
        (center >= source.atoms.len()) ^ (exo >= source.atoms.len())
    }
}

/// Extract an isolated chordless neutral saturated simple monocycle of size
/// `3..=MAX_MONOCYCLE_RING_SIZE` through `center`. Every cycle vertex must
/// have exactly two non-bridge incident edges in `graph`, which rules out
/// chords, fused rings, bridged polycycles, spiro junctions and alternate
/// paths rejoining the cycle.
fn extract_isolated_monocycle(
    graph: &Graph,
    source: &SdfRecord,
    center: usize,
) -> Option<([usize; 2], [usize; 2], Vec<usize>)> {
    if center >= source.atoms.len()
        || graph.atoms.get(center)?.element != Element::C
        || graph.hybrid[center] != Hybrid::Tetrahedral
        || graph.adj[center].len() != 4
    {
        return None;
    }
    checked_neutral_unmarked_atom(graph, source, center)?;

    let mut ring_neighbors = Vec::with_capacity(2);
    let mut exo_neighbors = Vec::with_capacity(2);
    for &(nbr, edge) in &graph.adj[center] {
        if bond_in_ring(graph, center, nbr) {
            if !is_unmarked_single_edge(graph, source, center, nbr, edge) {
                return None;
            }
            ring_neighbors.push(nbr);
        } else {
            if !is_center_exocyclic_single_edge(graph, source, center, nbr, edge) {
                return None;
            }
            exo_neighbors.push(nbr);
        }
    }
    let ([r_l, r_r], [x_1, x_2]) = (
        <[usize; 2]>::try_from(ring_neighbors).ok()?,
        <[usize; 2]>::try_from(exo_neighbors).ok()?,
    );

    let mut path = Vec::with_capacity(MAX_MONOCYCLE_RING_SIZE - 1);
    let (mut prev, mut curr) = (center, r_l);
    loop {
        if path.len() >= MAX_MONOCYCLE_RING_SIZE - 1 || curr >= source.atoms.len() {
            return None;
        }
        checked_neutral_unmarked_atom(graph, source, curr)?;
        let allowed_ring_atom = match graph.atoms[curr].element {
            Element::O | Element::S => graph.adj[curr].len() == 2,
            Element::C => graph.hybrid[curr] == Hybrid::Tetrahedral && graph.adj[curr].len() == 4,
            _ => false,
        };
        if !allowed_ring_atom {
            return None;
        }
        let mut curr_ring_neighbors = Vec::with_capacity(2);
        for &(nbr, edge) in &graph.adj[curr] {
            if !is_unmarked_single_edge(graph, source, curr, nbr, edge) {
                return None;
            }
            if bond_in_ring(graph, curr, nbr) {
                curr_ring_neighbors.push(nbr);
            }
        }
        let [n1, n2] = <[usize; 2]>::try_from(curr_ring_neighbors).ok()?;
        let next = if n1 == prev {
            n2
        } else if n2 == prev {
            n1
        } else {
            return None;
        };
        path.push(curr);
        if next == center {
            if curr != r_r || path.len() < 2 {
                return None;
            }
            break;
        }
        if path.contains(&next) {
            return None;
        }
        prev = curr;
        curr = next;
    }
    Some(([r_l, r_r], [x_1, x_2], path))
}

fn build_exocyclic_tree(
    graph: &Graph,
    source: &SdfRecord,
    parent: usize,
    root: usize,
    seen: &mut [bool],
) -> Option<CheckedSubtree> {
    fn visit(
        graph: &Graph,
        source: &SdfRecord,
        parent: usize,
        u: usize,
        seen: &mut [bool],
        count: &mut usize,
    ) -> Option<CheckedSubtree> {
        if *seen.get(u)? {
            return None;
        }
        *count += 1;
        if *count > MAX_EXOCYCLIC_SUBTREE_ATOMS {
            return None;
        }
        seen[u] = true;
        let label = checked_neutral_unmarked_atom(graph, source, u)?;
        let allowed = match graph.atoms[u].element {
            Element::H | Element::F | Element::Cl | Element::Br | Element::I => {
                graph.adj[u].len() == 1
            }
            Element::O | Element::S => graph.adj[u].len() == 2,
            Element::C => graph.hybrid[u] == Hybrid::Tetrahedral && graph.adj[u].len() == 4,
            _ => false,
        };
        if !allowed {
            return None;
        }
        let mut children = Vec::with_capacity(graph.adj[u].len().saturating_sub(1));
        let mut saw_parent = false;
        for &(nbr, edge) in &graph.adj[u] {
            if !is_unmarked_single_edge(graph, source, u, nbr, edge) {
                return None;
            }
            if nbr == parent && !saw_parent {
                saw_parent = true;
                continue;
            }
            children.push(visit(graph, source, u, nbr, seen, count)?);
        }
        if !saw_parent {
            return None;
        }
        children.sort_unstable();
        // Reject internal tetrahedral stereocenters (dependent stereo) inside
        // an exocyclic branch even if parity was omitted.
        if children.len() == 3 && children[0] != children[1] && children[1] != children[2] {
            return None;
        }
        Some(CheckedSubtree { label, children })
    }

    let mut count = 0;
    visit(graph, source, parent, root, seen, &mut count)
}

fn certified_monocycle_equivalence(
    graph: &Graph,
    source: &SdfRecord,
    center: usize,
    a: usize,
    b: usize,
) -> bool {
    let Some(([r_l, r_r], [x_1, x_2], path)) = extract_isolated_monocycle(graph, source, center)
    else {
        return false;
    };
    let mut seen = vec![false; graph.atoms.len()];
    seen[center] = true;
    for &v in &path {
        seen[v] = true;
    }

    if (a == r_l && b == r_r) || (a == r_r && b == r_l) {
        seen[x_1] = true;
        seen[x_2] = true;
        let m = path.len();
        let mut descriptors = Vec::with_capacity(m);
        for (idx, &v) in path.iter().enumerate() {
            let prev = if idx == 0 { center } else { path[idx - 1] };
            let next = if idx + 1 == m { center } else { path[idx + 1] };
            let Some(label) = checked_neutral_unmarked_atom(graph, source, v) else {
                return false;
            };
            let exo: Vec<_> = graph.adj[v]
                .iter()
                .filter_map(|&(nbr, _)| (nbr != prev && nbr != next).then_some(nbr))
                .collect();
            let balanced_exo = match exo.as_slice() {
                [] => None,
                [e1, e2] => {
                    let Some(t1) = build_exocyclic_tree(graph, source, v, *e1, &mut seen) else {
                        return false;
                    };
                    let Some(t2) = build_exocyclic_tree(graph, source, v, *e2, &mut seen) else {
                        return false;
                    };
                    if t1 != t2 {
                        return false;
                    }
                    Some(t1)
                }
                _ => return false,
            };
            descriptors.push((label, balanced_exo));
        }
        let half = m / 2;
        (0..half).all(|d| descriptors[d] == descriptors[m - 1 - d])
    } else if (a == x_1 && b == x_2) || (a == x_2 && b == x_1) {
        let Some(t_a) = build_exocyclic_tree(graph, source, center, a, &mut seen) else {
            return false;
        };
        let Some(t_b) = build_exocyclic_tree(graph, source, center, b, &mut seen) else {
            return false;
        };
        t_a == t_b
    } else {
        false
    }
}

fn isotope_key(element: Element, isotope: Isotope) -> i32 {
    let ordinary_mass = match element {
        Element::H => 1,
        Element::C => 12,
        Element::N => 14,
        Element::O => 16,
        Element::F => 19,
        Element::P => 31,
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
    let atoms = graph
        .atoms
        .iter()
        .map(|a| (a.element, a.isotope, a.formal_charge));
    constitutional_classes(atoms, |i| {
        graph.adj[i]
            .iter()
            .map(|&(j, e)| {
                let bond = graph.bonds[e];
                (j, if bond.aromatic { 4 } else { bond.order as u8 })
            })
            .collect()
    })
}

/// Deterministic constitutional classes on the explicit-H graph. Configuration
/// on otherwise tied substituents is checked separately by the source reader.
pub(crate) fn constitutional_classes(
    atoms: impl Iterator<Item = (Element, Isotope, i8)>,
    neighbors: impl Fn(usize) -> Vec<(usize, u8)>,
) -> Vec<usize> {
    fn ranks<T: Ord>(rows: &[T]) -> Vec<usize> {
        let mut keys: Vec<_> = rows.iter().collect();
        keys.sort_unstable();
        keys.dedup();
        rows.iter()
            .map(|row| keys.binary_search(&row).expect("rank for every row"))
            .collect()
    }
    let keys: Vec<_> = atoms
        .map(|(element, isotope, charge)| {
            (
                super::scoring::atomic_number(element),
                isotope_key(element, isotope),
                charge,
            )
        })
        .collect();
    let mut current = ranks(&keys);
    let adj: Vec<_> = (0..keys.len()).map(neighbors).collect();
    loop {
        let rows: Vec<_> = adj
            .iter()
            .enumerate()
            .map(|(i, edges)| {
                let mut neighbors: Vec<_> = edges
                    .iter()
                    .map(|&(j, order)| (order, current[j]))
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

fn bond_in_ring(graph: &Graph, a: usize, b: usize) -> bool {
    let mut seen = vec![false; graph.atoms.len()];
    let mut stack = vec![a];
    seen[a] = true;
    while let Some(i) = stack.pop() {
        for &(j, _) in &graph.adj[i] {
            if (i, j) == (a, b) || seen[j] {
                continue;
            }
            if j == b {
                return true;
            }
            seen[j] = true;
            stack.push(j);
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gateway::AtomId;
    use crate::native_ligand::{
        prepare_sdf_ligand, HydrogenAddition, NativeLigandOptions, NativeProfile,
    };

    #[test]
    fn explicit_hydrogen_uses_its_atom_block_position_for_parity() {
        // F, Cl, H, Br are clockwise when sighting toward Br. Moving H to
        // the last slot would swap H and Br and incorrectly flip the parity.
        let v2000 = "explicit H before Br
FerrumDock          3D

  5  4  0  0  1  0            999 V2000
    0.0000    0.0000    0.0000 C   0  0  1
    0.8000    0.8000    0.8000 F   0  0  0
    1.0000   -1.0000   -1.0000 Cl  0  0  0
   -0.6300   -0.6300    0.6300 H   0  0  0
   -1.1000    1.1000   -1.1000 Br  0  0  0
  1  2  1  0
  1  3  1  0
  1  4  1  0
  1  5  1  0
M  END
";
        let v3000 = "explicit H before Br
FerrumDock          3D

  0  0  0  0  0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 5 4 0 0 1
M  V30 BEGIN ATOM
M  V30 1 C 0 0 0 0 CFG=1
M  V30 2 F 0.8 0.8 0.8 0
M  V30 3 Cl 1 -1 -1 0
M  V30 4 H -0.63 -0.63 0.63 0
M  V30 5 Br -1.1 1.1 -1.1 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 1 1 3
M  V30 3 1 1 4
M  V30 4 1 1 5
M  V30 END BOND
M  V30 END CTAB
M  END
";
        let options = NativeLigandOptions {
            profile: NativeProfile::Vina,
            hydrogen_addition: HydrogenAddition::ExplicitOnly,
        };
        for (sdf, version) in [(v2000, SdfVersion::V2000), (v3000, SdfVersion::V3000)] {
            let preparation = prepare_sdf_ligand(sdf.as_bytes(), version, options).unwrap();
            assert_eq!(
                preparation.stereo().tetrahedral_centers,
                [TetrahedralCenter {
                    center_atom: 0,
                    neighbors: vec![1, 2, 3, 4],
                    parity: ChiralParity::Cw,
                    implicit_hydrogen: false,
                }]
            );
        }
        let wrong_parity = v3000.replace("CFG=1", "CFG=2");
        assert!(matches!(
            prepare_sdf_ligand(wrong_parity.as_bytes(), SdfVersion::V3000, options),
            Err(Error::Atom(
                AtomId(1),
                "tetrahedral parity disagrees with the 3D conformer"
            ))
        ));

        let reordered_bonds = v3000.replace(
            "M  V30 3 1 1 4\nM  V30 4 1 1 5",
            "M  V30 3 1 1 5\nM  V30 4 1 1 4",
        );
        assert!(matches!(
            prepare_sdf_ligand(reordered_bonds.as_bytes(), SdfVersion::V3000, options),
            Err(Error::Atom(
                AtomId(1),
                "unsupported V3000 CFG neighbor ordering"
            ))
        ));
    }

    #[test]
    fn generated_hydrogen_uses_the_last_parity_slot() {
        let sdf = "implicit H
FerrumDock          3D

  0  0  0  0  0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 4 3 0 0 1
M  V30 BEGIN ATOM
M  V30 1 C 0 0 0 0 CFG=2
M  V30 2 F 0.8 0.8 0.8 0
M  V30 3 Cl 1 -1 -1 0
M  V30 4 Br -1.1 1.1 -1.1 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 1 1 3
M  V30 3 1 1 4
M  V30 END BOND
M  V30 END CTAB
M  END
";
        let preparation = prepare_sdf_ligand(
            sdf.as_bytes(),
            SdfVersion::V3000,
            NativeLigandOptions {
                profile: NativeProfile::Vina,
                hydrogen_addition: HydrogenAddition::CompleteValence,
            },
        )
        .unwrap();
        assert_eq!(
            preparation.stereo().tetrahedral_centers,
            [TetrahedralCenter {
                center_atom: 0,
                neighbors: vec![1, 2, 3, 4],
                parity: ChiralParity::Ccw,
                implicit_hydrogen: false,
            }]
        );
        assert_eq!(
            preparation.stereo_atom_ids()[4],
            NativeAtomId::GeneratedHydrogen {
                parent: AtomId(1),
                ordinal: 1,
            }
        );
    }
}
