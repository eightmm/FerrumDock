use super::graph::{source_id, Graph, Hybrid};
use super::{
    HydrogenAddition, NativeAtomId, NativeLigandError as Error, NativeProfile, NativeStereoPolicy,
    ObservedPhosphorusCenter,
};
use crate::gateway::{
    AtomId, BondStereo as SdfBondStereo, DeclaredBondOrder, Isotope, SdfRecord, SdfVersion,
};
use crate::stereo::{
    BondStereo, ChiralParity, DoubleBondStereo, StereoMetadata, TetrahedralCenter,
};
use crate::{BondOrder, Element};
use fd_core::Vec3;

const MAX_MONOCYCLE_RING_SIZE: usize = 8;
const MAX_EXOCYCLIC_SUBTREE_ATOMS: usize = 16;

/// Explicit opt-in for observed neutral oxo-P(V) parity.
#[derive(Clone, Copy)]
pub(super) struct PhosphorusAdmission {
    pub(super) profile: NativeProfile,
    pub(super) addition: HydrogenAddition,
}

/// A phosphorus center admitted by observed parity, before prepared-atom mapping.
pub(super) struct ObservedPhosphorus {
    pub(super) receipt: ObservedPhosphorusCenter,
}

pub(super) fn validate(
    graph: &Graph,
    source: &SdfRecord,
    version: SdfVersion,
    policy: NativeStereoPolicy,
    phosphorus: Option<PhosphorusAdmission>,
) -> Result<(StereoMetadata, Vec<usize>, Vec<ObservedPhosphorus>), Error> {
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
    let connectivity_labels = phosphorus.map(|_| refine_connectivity_labels(graph));
    let mut observed_phosphorus = Vec::new();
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
            && distinct_substituents(graph, source, Equivalence::Center(i), &neighbors, &labels)
                .ok_or(error("unresolved stereogenic substituent equivalence"))?;
        // A neutral three-single-bond P can be a lone-pair stereocenter. On every
        // route (strict, carbon, phosphorus, combined) it is unsupported unless
        // two substituents are certified equal (there is no phosphine stereo
        // model); a source parity on a trivalent P is never meaningful.
        if graph.atoms[i].element == Element::P
            && graph.adj[i].len() == 3
            && (atom.stereo_parity != 0
                || (atom.formal_charge == 0
                    && graph.adj[i].iter().all(|&(_, e)| {
                        !graph.bonds[e].aromatic && graph.bonds[e].order == BondOrder::Single
                    })
                    && distinct_substituents(
                        graph,
                        source,
                        Equivalence::TrivalentPhosphorus,
                        &neighbors,
                        &labels,
                    ) != Some(false)))
        {
            return Err(error("stereogenic phosphorus center is unsupported"));
        }
        if graph.atoms[i].element == Element::P
            && graph.adj[i].len() == 4
            && (0..4)
                .all(|a| (0..a).all(|b| labels[graph.adj[i][a].0] != labels[graph.adj[i][b].0]))
        {
            let Some(request) = phosphorus else {
                return Err(error("stereogenic phosphorus center is unsupported"));
            };
            if version != SdfVersion::V2000 || source.chiral_flag {
                return Err(error("stereogenic phosphorus center is unsupported"));
            }
            let conn = connectivity_labels
                .as_deref()
                .expect("connectivity labels computed for phosphorus policy");
            let motif = match_neutral_all_oxygen_pv_motif(graph, source, i, conn).map_err(error)?;
            if request.addition != HydrogenAddition::ExplicitOnly
                || graph.atoms.len() != source.atoms.len()
            {
                return Err(error(
                    "observed phosphorus parity requires explicit source hydrogens",
                ));
            }
            if !matches!(
                request.profile,
                NativeProfile::Vina | NativeProfile::Vinardo
            ) {
                return Err(error(
                    "observed phosphorus parity is limited to Vina and Vinardo profiles",
                ));
            }
            if !matches!(atom.stereo_parity, 1 | 2) {
                return Err(error(
                    "tetrahedral center requires consistent absolute CTfile parity",
                ));
            }
            let parity = if atom.stereo_parity == 1 {
                ChiralParity::Cw
            } else {
                ChiralParity::Ccw
            };
            neighbors.sort_unstable();
            if tetrahedral_parity(graph, i, &neighbors) != Some(parity) {
                return Err(error("tetrahedral parity disagrees with the 3D conformer"));
            }
            if !robust_tetrahedron(graph, i, &neighbors) {
                return Err(error(
                    "observed phosphorus parity requires robust source tetrahedral geometry",
                ));
            }
            let ordered_neighbors = [
                AtomId(neighbors[0] + 1),
                AtomId(neighbors[1] + 1),
                AtomId(neighbors[2] + 1),
                AtomId(neighbors[3] + 1),
            ];
            observed_phosphorus.push(ObservedPhosphorus {
                receipt: ObservedPhosphorusCenter {
                    center: AtomId(i + 1),
                    ordered_neighbors,
                    terminal_oxo: motif.terminal_oxo,
                    hydroxyl_oxygen: motif.hydroxyl_oxygen,
                    hydroxyl_hydrogen: motif.hydroxyl_hydrogen,
                    bridging_oxygens: motif.bridging_oxygens,
                    source_parity: atom.stereo_parity,
                    parity,
                    prepared_center: 0,
                    prepared_ordered_neighbors: [0; 4],
                },
            });
            stereo.tetrahedral_centers.push(TetrahedralCenter {
                center_atom: i,
                neighbors,
                parity,
                implicit_hydrogen: false,
            });
            continue;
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
            (Element::N, Element::O) | (Element::O, Element::N) => {
                let (n, o_double) = if elements.0 == Element::N {
                    (a, b)
                } else {
                    (b, a)
                };
                let terminal_o = |o: usize, charge: i8, order: BondOrder| {
                    graph.atoms[o].element == Element::O
                        && graph.atoms[o].formal_charge == charge
                        && graph.missing_hydrogens[o] == 0
                        && matches!(
                            graph.adj[o].as_slice(),
                            &[(nb, e)]
                                if nb == n
                                    && !graph.bonds[e].aromatic
                                    && graph.bonds[e].order == order
                        )
                };
                let is_nitro = graph.atoms[n].element == Element::N
                    && graph.atoms[n].formal_charge == 1
                    && graph.missing_hydrogens[n] == 0
                    && graph.adj[n].len() == 3
                    && terminal_o(o_double, 0, BondOrder::Double)
                    && {
                        let (mut valence, mut c_single, mut o_minus, mut matched_o) =
                            (0usize, 0usize, 0usize, 0usize);
                        for &(j, e) in &graph.adj[n] {
                            let edge = &graph.bonds[e];
                            if edge.aromatic {
                                valence = 0;
                                break;
                            }
                            valence += match edge.order {
                                BondOrder::Single => 1,
                                BondOrder::Double => 2,
                                BondOrder::Triple => 3,
                                BondOrder::Aromatic => {
                                    valence = 0;
                                    break;
                                }
                            };
                            if j == o_double && edge.order == BondOrder::Double {
                                matched_o += 1;
                            } else if edge.order == BondOrder::Single
                                && graph.atoms[j].element == Element::C
                                && graph.atoms[j].formal_charge == 0
                            {
                                c_single += 1;
                            } else if edge.order == BondOrder::Single
                                && terminal_o(j, -1, BondOrder::Single)
                            {
                                o_minus += 1;
                            }
                        }
                        valence == 4 && matched_o == 1 && c_single == 1 && o_minus == 1
                    };
                if is_nitro {
                    continue;
                }
                return Err(error("unsupported non-carbon double bond stereo"));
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
        // Coordination is validated on both sides first, then symmetry: a side
        // positively resolved as symmetric means the bond has no E/Z, whatever
        // the other side's (possibly unresolved) equivalence, exactly as the
        // strict default has always behaved.
        let mut distinct = [Some(true); 2];
        for (k, (side, &atom)) in sides.iter().zip(&[a, b]).enumerate() {
            match side.as_slice() {
                [x, y] => {
                    distinct[k] = distinct_substituents(
                        graph,
                        source,
                        Equivalence::Alkene,
                        &[*x, *y],
                        &labels,
                    )
                }
                // Imine nitrogen: the lone pair is the lowest-priority partner.
                [_] if graph.atoms[atom].element == Element::N => {}
                _ => return Err(error("unsupported alkene coordination")),
            }
        }
        if distinct.contains(&Some(false)) {
            continue;
        }
        if distinct.contains(&None) {
            return Err(error("unresolved alkene substituent equivalence"));
        }
        let mut oriented = [([0; 2], true); 2];
        for (k, side) in sides.iter().enumerate() {
            oriented[k] = match side.as_slice() {
                [x, y] => preferred(graph, &labels, *x, *y),
                [x] => ([*x, *x], true),
                _ => unreachable!("coordination validated above"),
            };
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
    Ok((stereo, observed, observed_phosphorus))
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

/// Which caller asks for substituent equivalence; each keeps its own rules.
#[derive(Clone, Copy)]
enum Equivalence {
    /// Ordinary tetrahedral center: terminal rules plus the monocycle proof.
    Center(usize),
    /// One side of a double bond: terminal rules only.
    Alkene,
    /// Neutral trivalent P: terminal branches must also be stereo-inert.
    TrivalentPhosphorus,
}

/// A P(III) branch is certified only when its own carbon cannot carry a
/// configuration (two constitutionally equal neighbors, e.g. methyl). Alkene
/// sides and ordinary centers do not apply this requirement.
fn stereo_inert_group(graph: &Graph, labels: &[usize], j: usize) -> bool {
    let n = &graph.adj[j];
    (0..n.len()).any(|x| (0..x).any(|y| labels[n[x].0] == labels[n[y].0]))
}

fn distinct_substituents(
    graph: &Graph,
    source: &SdfRecord,
    caller: Equivalence,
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
            // branches consisting entirely of equivalent terminal neighbors
            // (stereo-inert ones for trivalent P), or, for an ordinary center,
            // a proven neutral saturated simple monocycle symmetry.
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
                || (terminal(a)
                    && terminal(b)
                    && (!matches!(caller, Equivalence::TrivalentPhosphorus)
                        || stereo_inert_group(graph, labels, a)
                            && stereo_inert_group(graph, labels, b)))
                || matches!(caller, Equivalence::Center(c)
                    if certified_monocycle_equivalence(graph, source, c, a, b))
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

#[derive(Clone, Copy, Debug)]
struct NeutralOxoPhosphorusMotif {
    terminal_oxo: AtomId,
    hydroxyl_oxygen: AtomId,
    hydroxyl_hydrogen: AtomId,
    bridging_oxygens: [AtomId; 2],
}

fn is_phosphate_phosphorus(graph: &Graph, p: usize) -> bool {
    let Some(atom) = graph.atoms.get(p) else {
        return false;
    };
    atom.element == Element::P
        && atom.formal_charge == 0
        && graph.hybrid[p] == Hybrid::Tetrahedral
        && graph.adj[p].len() == 4
        && graph.adj[p]
            .iter()
            .all(|&(o, e)| !graph.bonds[e].aromatic && graph.atoms[o].element == Element::O)
        && graph.adj[p]
            .iter()
            .filter(|&&(o, e)| {
                graph.bonds[e].order == BondOrder::Double
                    && graph.atoms[o].formal_charge == 0
                    && graph.adj[o].len() == 1
            })
            .count()
            == 1
        && graph.adj[p]
            .iter()
            .filter(|&&(_, e)| graph.bonds[e].order == BondOrder::Single)
            .count()
            == 3
}

fn match_neutral_all_oxygen_pv_motif(
    graph: &Graph,
    source: &SdfRecord,
    center: usize,
    connectivity_labels: &[usize],
) -> Result<NeutralOxoPhosphorusMotif, &'static str> {
    const UNSUPPORTED: &str = "stereogenic phosphorus center is unsupported";
    const NEEDS_EXPLICIT_H: &str = "observed phosphorus parity requires explicit source hydrogens";

    if center >= source.atoms.len() {
        return Err(UNSUPPORTED);
    }
    let p_atom = &graph.atoms[center];
    let p_src = &source.atoms[center];
    if p_atom.element != Element::P
        || p_src.symbol != "P"
        || graph.hybrid[center] != Hybrid::Tetrahedral
        || p_atom.formal_charge != 0
        || p_src.formal_charge != 0
        || p_atom.isotope != Isotope::Default
        || p_src.isotope != Isotope::Default
        || p_atom.id != NativeAtomId::Source(AtomId(center + 1))
        || p_src.number != center + 1
        || graph.adj[center].len() != 4
    {
        return Err(UNSUPPORTED);
    }

    let mut terminal_oxo = None;
    let mut hydroxyl = None;
    let mut generated_hydroxyl = false;
    let mut bridges = Vec::with_capacity(2);

    for &(o, edge) in &graph.adj[center] {
        if o >= source.atoms.len() {
            return Err(UNSUPPORTED);
        }
        let o_atom = &graph.atoms[o];
        let o_src = &source.atoms[o];
        if o_atom.element != Element::O
            || o_src.symbol != "O"
            || o_atom.formal_charge != 0
            || o_src.formal_charge != 0
            || o_atom.isotope != Isotope::Default
            || o_src.isotope != Isotope::Default
            || o_atom.id != NativeAtomId::Source(AtomId(o + 1))
            || o_src.number != o + 1
        {
            return Err(UNSUPPORTED);
        }
        let (Some(bond), Some(src_bond)) = (graph.bonds.get(edge), source.bonds.get(edge)) else {
            return Err(UNSUPPORTED);
        };
        let endpoints_ok = ((bond.atom_a == center && bond.atom_b == o)
            || (bond.atom_a == o && bond.atom_b == center))
            && ((src_bond.first == center + 1 && src_bond.second == o + 1)
                || (src_bond.first == o + 1 && src_bond.second == center + 1));
        if !endpoints_ok || bond.aromatic {
            return Err(UNSUPPORTED);
        }

        match (bond.order, src_bond.order) {
            (BondOrder::Double, DeclaredBondOrder::Double) => {
                if graph.adj[o].len() != 1 || terminal_oxo.replace(AtomId(o + 1)).is_some() {
                    return Err(UNSUPPORTED);
                }
            }
            (BondOrder::Single, DeclaredBondOrder::Single) => {
                if graph.adj[o].len() != 2 {
                    return Err(UNSUPPORTED);
                }
                let Some(&(other, other_edge)) =
                    graph.adj[o].iter().find(|&&(nbr, _)| nbr != center)
                else {
                    return Err(UNSUPPORTED);
                };
                let Some(other_bond) = graph.bonds.get(other_edge) else {
                    return Err(UNSUPPORTED);
                };
                if other_bond.aromatic
                    || other_bond.order != BondOrder::Single
                    || !((other_bond.atom_a == o && other_bond.atom_b == other)
                        || (other_bond.atom_a == other && other_bond.atom_b == o))
                {
                    return Err(UNSUPPORTED);
                }
                let other_atom = &graph.atoms[other];
                if other >= source.atoms.len() {
                    if other_atom.element == Element::H
                        && matches!(other_atom.id, NativeAtomId::GeneratedHydrogen { .. })
                        && !generated_hydroxyl
                        && hydroxyl.is_none()
                    {
                        generated_hydroxyl = true;
                        continue;
                    }
                    return Err(UNSUPPORTED);
                }
                let Some(other_src_bond) = source.bonds.get(other_edge) else {
                    return Err(UNSUPPORTED);
                };
                if other_src_bond.order != DeclaredBondOrder::Single
                    || !((other_src_bond.first == o + 1 && other_src_bond.second == other + 1)
                        || (other_src_bond.first == other + 1 && other_src_bond.second == o + 1))
                {
                    return Err(UNSUPPORTED);
                }
                let other_src = &source.atoms[other];
                if other_atom.id != NativeAtomId::Source(AtomId(other + 1))
                    || other_src.number != other + 1
                {
                    return Err(UNSUPPORTED);
                }
                match other_atom.element {
                    Element::H => {
                        if other_src.symbol != "H"
                            || other_atom.formal_charge != 0
                            || other_src.formal_charge != 0
                            || other_atom.isotope != Isotope::Default
                            || other_src.isotope != Isotope::Default
                            || graph.adj[other].len() != 1
                            || generated_hydroxyl
                            || hydroxyl
                                .replace((AtomId(o + 1), AtomId(other + 1)))
                                .is_some()
                        {
                            return Err(UNSUPPORTED);
                        }
                    }
                    Element::C => {
                        if other_src.symbol != "C"
                            || other_atom.formal_charge != 0
                            || other_src.formal_charge != 0
                        {
                            return Err(UNSUPPORTED);
                        }
                        bridges.push((o, AtomId(o + 1)));
                    }
                    Element::P => {
                        if other == center
                            || other_src.symbol != "P"
                            || !is_phosphate_phosphorus(graph, other)
                        {
                            return Err(UNSUPPORTED);
                        }
                        bridges.push((o, AtomId(o + 1)));
                    }
                    _ => return Err(UNSUPPORTED),
                }
            }
            _ => return Err(UNSUPPORTED),
        }
    }

    let Some(terminal_oxo) = terminal_oxo else {
        return Err(UNSUPPORTED);
    };
    let Ok([(b1_idx, b1_id), (b2_idx, b2_id)]) = <[_; 2]>::try_from(bridges) else {
        return Err(UNSUPPORTED);
    };
    if connectivity_labels[b1_idx] == connectivity_labels[b2_idx] {
        return Err(UNSUPPORTED);
    }
    if generated_hydroxyl && hydroxyl.is_none() {
        return Err(NEEDS_EXPLICIT_H);
    }
    let Some((hydroxyl_oxygen, hydroxyl_hydrogen)) = hydroxyl else {
        return Err(UNSUPPORTED);
    };
    let bridging_oxygens = if b1_id <= b2_id {
        [b1_id, b2_id]
    } else {
        [b2_id, b1_id]
    };
    Ok(NeutralOxoPhosphorusMotif {
        terminal_oxo,
        hydroxyl_oxygen,
        hydroxyl_hydrogen,
        bridging_oxygens,
    })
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

/// Isotope-blind constitutional classes (element, formal charge and perceived
/// bond order only), used to verify that P(V) bridging oxygens establish
/// distinct substituent environments through connectivity and bonds rather than
/// isotopic labeling alone.
fn refine_connectivity_labels(graph: &Graph) -> Vec<usize> {
    let atoms = graph
        .atoms
        .iter()
        .map(|a| (a.element, Isotope::Default, a.formal_charge));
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
