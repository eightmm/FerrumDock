//! Build the docking RMSD metric from a prepared ligand's heavy-atom graph.

use std::collections::{BTreeMap, BTreeSet};

use fd_chem::{BondOrder, Element, PreparedMolecule};
use fd_core::stereo::signed_tetra_volume;
use fd_core::Vec3;
use fd_optim::rmsd::{
    check_chiral_when_ready, check_double_bond_when_ready, AutomorphismGroup,
    ChiralCenterConstraint, DoubleBondConstraint, DoubleBondParity, GraphNodeLabel, RmsdError,
    RmsdMetric, StereoConstraints, StereoParity,
};

use super::{exec_err, RmsdMetricKind};

const MAX_RMSD_AUTOMORPHISMS: usize = 1024;

fn element_atomic_number(element: Element) -> u64 {
    match element {
        Element::H => 1,
        Element::C => 6,
        Element::N => 7,
        Element::O => 8,
        Element::P => 15,
        Element::S => 16,
        Element::F => 9,
        Element::I => 53,
        Element::Na => 11,
        Element::K => 19,
        Element::Co => 27,
        Element::Ni => 28,
        Element::Cu => 29,
        Element::Cd => 48,
        Element::Se => 34,
        Element::Mo => 42,
        Element::Mg => 12,
        Element::Mn => 25,
        Element::Zn => 30,
        Element::Ca => 20,
        Element::Fe => 26,
        Element::Cl => 17,
        Element::Br => 35,
        Element::Si => 14,
        Element::At => 85,
    }
}

#[derive(Clone)]
pub(super) struct RmsdMetricInfo {
    pub(super) metric: RmsdMetric,
    pub(super) metric_name: &'static str,
    pub(super) exact: bool,
    pub(super) automorphism_count: usize,
    pub(super) symmetry_fallback: Option<&'static str>,
}

const TETRA_STEREO_MIN_VOLUME_A3: f64 = 0.2;

/// Deterministic 1-WL color refinement on the heavy-atom graph so achiral
/// centers with constitutionally equivalent substituents (e.g. tert-butyl,
/// isopropyl, `-C(CH3)2=`) are not falsely constrained as stereogenic.
fn wl_heavy_colors(
    heavy_labels: &[GraphNodeLabel],
    heavy_bonds: &[(usize, usize, u8)],
) -> Vec<usize> {
    let n = heavy_labels.len();
    let mut adj: Vec<Vec<(u8, usize)>> = vec![Vec::new(); n];
    for &(a, b, tag) in heavy_bonds {
        adj[a].push((tag, b));
        adj[b].push((tag, a));
    }
    let mut colors = vec![0usize; n];
    {
        let mut init_map: BTreeMap<GraphNodeLabel, usize> = BTreeMap::new();
        for (i, &lbl) in heavy_labels.iter().enumerate() {
            let next_id = init_map.len();
            colors[i] = *init_map.entry(lbl).or_insert(next_id);
        }
    }
    for _ in 0..n {
        let mut sigs: Vec<(usize, Vec<(u8, usize)>)> = Vec::with_capacity(n);
        for i in 0..n {
            let mut neigh: Vec<(u8, usize)> =
                adj[i].iter().map(|&(tag, nb)| (tag, colors[nb])).collect();
            neigh.sort_unstable();
            sigs.push((colors[i], neigh));
        }
        let mut map: BTreeMap<(usize, Vec<(u8, usize)>), usize> = BTreeMap::new();
        let mut next_colors = vec![0usize; n];
        for (i, sig) in sigs.into_iter().enumerate() {
            let next_id = map.len();
            next_colors[i] = *map.entry(sig).or_insert(next_id);
        }
        if next_colors == colors {
            break;
        }
        colors = next_colors;
    }
    colors
}

fn component_ids_without(skip: usize, heavy_adj: &[Vec<(usize, BondOrder, bool)>]) -> Vec<usize> {
    let n = heavy_adj.len();
    let mut comp = vec![usize::MAX; n];
    let mut queue = std::collections::VecDeque::new();
    let mut next_comp = 0usize;
    for start in 0..n {
        if start == skip || comp[start] != usize::MAX {
            continue;
        }
        comp[start] = next_comp;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            for &(nb, _, _) in &heavy_adj[u] {
                if nb != skip && comp[nb] == usize::MAX {
                    comp[nb] = next_comp;
                    queue.push_back(nb);
                }
            }
        }
        next_comp += 1;
    }
    comp
}

const MAX_BRANCH_ISO_VISITS: usize = 16_384;

struct TetraCandidate {
    constraint: ChiralCenterConstraint,
    comp: Vec<usize>,
    repeated_ring_comps: Vec<usize>,
    terminal_chalcogen: Vec<Option<(Element, Option<u16>)>>,
    can_res_chalcogen: bool,
}

struct DoubleBondCandidate {
    constraint: DoubleBondConstraint,
    na: Vec<usize>,
    nb: Vec<usize>,
    comp_a: Vec<usize>,
    comp_b: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BranchStereoEquiv {
    Equivalent,
    Distinct,
    Bounded,
}

/// Check whether two disjoint branches rooted at `a` and `b` off `hi`
/// (`comp[a] != comp[b]` and `heavy_colors[a] == heavy_colors[b]`) admit at least
/// one stereo-preserving rooted isomorphism mapping `hi -> hi` and `a -> b`.
#[allow(clippy::too_many_arguments)]
fn are_acyclic_branches_stereo_equiv(
    hi: usize,
    a: usize,
    b: usize,
    comp: &[usize],
    heavy_colors: &[usize],
    bond_tag_adj: &[BTreeMap<usize, u8>],
    tetra_candidates: &[TetraCandidate],
    keep_tetra: &[bool],
    db_candidates: &[DoubleBondCandidate],
    keep_db: &[bool],
    visit_limit: usize,
) -> BranchStereoEquiv {
    if heavy_colors[a] != heavy_colors[b] || bond_tag_adj[hi].get(&a) != bond_tag_adj[hi].get(&b) {
        return BranchStereoEquiv::Distinct;
    }
    let n = heavy_colors.len();
    let comp_a = comp[a];
    let comp_b = comp[b];
    if comp_a == comp_b {
        return BranchStereoEquiv::Distinct;
    }
    let mut va = Vec::new();
    let mut vb = Vec::new();
    let mut in_va = vec![false; n];
    let mut in_vb = vec![false; n];
    for (v, &c) in comp.iter().enumerate() {
        if c == comp_a {
            in_va[v] = true;
            va.push(v);
        } else if c == comp_b {
            in_vb[v] = true;
            vb.push(v);
        }
    }
    if va.len() != vb.len() {
        return BranchStereoEquiv::Distinct;
    }

    let mut chiral_by_center: Vec<Option<&ChiralCenterConstraint>> = vec![None; n];
    let mut chiral_involved: Vec<Vec<&ChiralCenterConstraint>> = vec![Vec::new(); n];
    let mut chiral_a_count = 0usize;
    let mut chiral_b_count = 0usize;
    for (cand, &kept) in tetra_candidates.iter().zip(keep_tetra.iter()) {
        if !kept {
            continue;
        }
        let c = &cand.constraint;
        if in_va[c.center_atom] {
            chiral_a_count += 1;
            chiral_by_center[c.center_atom] = Some(c);
            chiral_involved[c.center_atom].push(c);
            for &nb in &c.neighbors {
                chiral_involved[nb].push(c);
            }
        } else if in_vb[c.center_atom] {
            chiral_b_count += 1;
            chiral_by_center[c.center_atom] = Some(c);
        }
    }

    let mut db_by_pair: BTreeMap<(usize, usize), &DoubleBondConstraint> = BTreeMap::new();
    let mut db_inc_count = vec![0usize; n];
    let mut db_involved: Vec<Vec<&DoubleBondConstraint>> = vec![Vec::new(); n];
    let mut db_a_count = 0usize;
    let mut db_b_count = 0usize;
    for (cand, &kept) in db_candidates.iter().zip(keep_db.iter()) {
        if !kept {
            continue;
        }
        let db = &cand.constraint;
        let in_a_both = in_va[db.atom_a] && in_va[db.atom_b];
        let in_b_both = in_vb[db.atom_a] && in_vb[db.atom_b];
        if in_a_both {
            db_a_count += 1;
            db_inc_count[db.atom_a] += 1;
            db_inc_count[db.atom_b] += 1;
            db_involved[db.atom_a].push(db);
            db_involved[db.atom_b].push(db);
            if let Some(ra) = db.ref_a {
                db_involved[ra].push(db);
            }
            if let Some(rb) = db.ref_b {
                db_involved[rb].push(db);
            }
        } else if in_b_both {
            db_b_count += 1;
            db_inc_count[db.atom_a] += 1;
            db_inc_count[db.atom_b] += 1;
            let key = (db.atom_a.min(db.atom_b), db.atom_a.max(db.atom_b));
            db_by_pair.insert(key, db);
        }
    }

    if chiral_a_count != chiral_b_count || db_a_count != db_b_count {
        return BranchStereoEquiv::Distinct;
    }
    if chiral_a_count == 0 && db_a_count == 0 {
        return BranchStereoEquiv::Equivalent;
    }

    let chiral_sig = |u: usize| {
        chiral_by_center[u].map(|c| {
            (
                c.implicit_hydrogen,
                c.neighbors.len(),
                c.parity != StereoParity::Unspecified,
            )
        })
    };
    if chiral_sig(a) != chiral_sig(b) || db_inc_count[a] != db_inc_count[b] {
        return BranchStereoEquiv::Distinct;
    }

    let vb_rem: Vec<usize> = vb.into_iter().filter(|&v| v != b).collect();
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &va {
        if u == a {
            continue;
        }
        let sig_u = (heavy_colors[u], chiral_sig(u), db_inc_count[u]);
        for &v in &vb_rem {
            if sig_u == (heavy_colors[v], chiral_sig(v), db_inc_count[v]) {
                buckets[u].push(v);
            }
        }
        if buckets[u].is_empty() {
            return BranchStereoEquiv::Distinct;
        }
    }

    // Connected DFS preorder from `a`: every vertex `u` after `a` has an already-mapped
    // neighbor, so `adj_ok` immediately prunes candidate pools and each subtree closes its
    // stereo constraints before sibling subtrees are branched.
    let mut visited_ord = vec![false; n];
    visited_ord[hi] = true;
    visited_ord[a] = true;
    let mut order = Vec::with_capacity(va.len().saturating_sub(1));
    fn push_dfs_order(
        u: usize,
        in_va: &[bool],
        bond_tag_adj: &[BTreeMap<usize, u8>],
        buckets: &[Vec<usize>],
        visited_ord: &mut [bool],
        order: &mut Vec<usize>,
    ) {
        let mut children: Vec<usize> = bond_tag_adj[u]
            .keys()
            .copied()
            .filter(|&nb| in_va[nb] && !visited_ord[nb])
            .collect();
        children.sort_by_key(|&nb| (buckets[nb].len(), usize::MAX - bond_tag_adj[nb].len(), nb));
        for nb in children {
            if visited_ord[nb] {
                continue;
            }
            visited_ord[nb] = true;
            order.push(nb);
            push_dfs_order(nb, in_va, bond_tag_adj, buckets, visited_ord, order);
        }
    }
    push_dfs_order(
        a,
        &in_va,
        bond_tag_adj,
        &buckets,
        &mut visited_ord,
        &mut order,
    );

    let mut perm = vec![usize::MAX; n];
    let mut used = vec![false; n];
    perm[hi] = hi;
    used[hi] = true;
    perm[a] = b;
    used[b] = true;

    let seed_ok = chiral_involved[a]
        .iter()
        .all(|c| check_chiral_when_ready(&perm, c, &chiral_by_center))
        && db_involved[a]
            .iter()
            .all(|db| check_double_bond_when_ready(&perm, db, &db_by_pair));
    if !seed_ok {
        return BranchStereoEquiv::Distinct;
    }

    struct IsoCtx<'a> {
        order: &'a [usize],
        bond_tag_adj: &'a [BTreeMap<usize, u8>],
        buckets: &'a [Vec<usize>],
        chiral_by_center: &'a [Option<&'a ChiralCenterConstraint>],
        chiral_involved: &'a [Vec<&'a ChiralCenterConstraint>],
        db_by_pair: &'a BTreeMap<(usize, usize), &'a DoubleBondConstraint>,
        db_involved: &'a [Vec<&'a DoubleBondConstraint>],
        perm: &'a mut [usize],
        used: &'a mut [bool],
        visit_limit: usize,
        visits: usize,
        found: bool,
        aborted: bool,
    }

    fn dfs_iso(depth: usize, ctx: &mut IsoCtx<'_>) {
        if ctx.found || ctx.aborted {
            return;
        }
        ctx.visits += 1;
        if ctx.visits > ctx.visit_limit {
            ctx.aborted = true;
            return;
        }
        if depth == ctx.order.len() {
            ctx.found = true;
            return;
        }
        let u = ctx.order[depth];
        for &v in &ctx.buckets[u] {
            if ctx.used[v] {
                continue;
            }
            let adj_ok = ctx.bond_tag_adj[u].iter().all(|(&u_nb, &tag)| {
                let v_nb = ctx.perm[u_nb];
                v_nb == usize::MAX || ctx.bond_tag_adj[v].get(&v_nb) == Some(&tag)
            });
            if !adj_ok {
                continue;
            }
            ctx.perm[u] = v;
            ctx.used[v] = true;

            let stereo_ok = ctx.chiral_involved[u]
                .iter()
                .all(|c| check_chiral_when_ready(ctx.perm, c, ctx.chiral_by_center))
                && ctx.db_involved[u]
                    .iter()
                    .all(|db| check_double_bond_when_ready(ctx.perm, db, ctx.db_by_pair));
            if stereo_ok {
                dfs_iso(depth + 1, ctx);
            }

            ctx.used[v] = false;
            ctx.perm[u] = usize::MAX;
            if ctx.found || ctx.aborted {
                return;
            }
        }
    }

    let mut ctx = IsoCtx {
        order: &order,
        bond_tag_adj,
        buckets: &buckets,
        chiral_by_center: &chiral_by_center,
        chiral_involved: &chiral_involved,
        db_by_pair: &db_by_pair,
        db_involved: &db_involved,
        perm: &mut perm,
        used: &mut used,
        visit_limit,
        visits: 0,
        found: false,
        aborted: false,
    };
    dfs_iso(0, &mut ctx);
    if ctx.found {
        BranchStereoEquiv::Equivalent
    } else if ctx.aborted {
        BranchStereoEquiv::Bounded
    } else {
        BranchStereoEquiv::Distinct
    }
}

/// Derive tetrahedral and E/Z stereochemical constraints from the declared
/// covalent graph and 3D reference coordinates so constitutional automorphisms
/// cannot invert true chiral centers, pseudoasymmetric centers, or ring
/// para-stereocenters (e.g. 1,4-dimethylcyclohexane) while leaving achiral
/// symmetric branches (tert-butyl, isopropyl, gem-dimethyl, benzhydryl)
/// unconstrained. Returns `(constraints, branch_search_bounded)`.
#[cfg(test)]
fn derive_stereo_constraints(
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    heavy_labels: &[GraphNodeLabel],
    heavy_bonds: &[(usize, usize, u8)],
    heavy_arom: &[bool],
    attached_h: &[u16],
    heavy_adj: &[Vec<(usize, BondOrder, bool)>],
) -> (StereoConstraints, bool) {
    derive_stereo_constraints_with_limit(
        ligand,
        heavy_indices,
        heavy_labels,
        heavy_bonds,
        heavy_arom,
        attached_h,
        heavy_adj,
        MAX_BRANCH_ISO_VISITS,
    )
}

#[allow(clippy::too_many_arguments)]
fn derive_stereo_constraints_with_limit(
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    heavy_labels: &[GraphNodeLabel],
    heavy_bonds: &[(usize, usize, u8)],
    heavy_arom: &[bool],
    attached_h: &[u16],
    heavy_adj: &[Vec<(usize, BondOrder, bool)>],
    visit_limit: usize,
) -> (StereoConstraints, bool) {
    let n = heavy_indices.len();
    let heavy_colors = wl_heavy_colors(heavy_labels, heavy_bonds);
    let mut bond_tag_adj: Vec<BTreeMap<usize, u8>> = vec![BTreeMap::new(); n];
    for &(a, b, tag) in heavy_bonds {
        bond_tag_adj[a].insert(b, tag);
        bond_tag_adj[b].insert(a, tag);
    }
    let heavy_coords: Vec<Vec3> = heavy_indices
        .iter()
        .map(|&idx| ligand.atoms[idx].raw.position_angstrom)
        .collect();

    let mut tetra_candidates: Vec<TetraCandidate> = Vec::new();
    for (hi, adj) in heavy_adj.iter().enumerate() {
        if heavy_arom[hi] {
            continue;
        }
        if adj
            .iter()
            .any(|&(_, order, arom)| arom || order == BondOrder::Triple)
        {
            continue;
        }
        let atom = &ligand.atoms[heavy_indices[hi]];
        let elem = atom.element;
        let double_bond_count = adj
            .iter()
            .filter(|&&(_, order, arom)| !arom && order == BondOrder::Double)
            .count();
        // Skip doubly bonded centers except tetrahedral hypervalent P and S:
        // - P with total coordination 4 and <=2 double bonds (e.g. P=O phosphine oxides, P(=O)H)
        // - S with total coordination 3 or 4 and <=2 double bonds (e.g. sulfoxides, sulfoximines)
        let total_ligands = adj.len() + usize::from(attached_h[hi]);
        let allow_double_bonds = match elem {
            Element::P => {
                (total_ligands == 3 && double_bond_count == 0)
                    || (total_ligands == 4 && double_bond_count <= 2)
            }
            Element::S => matches!(total_ligands, 3 | 4) && double_bond_count <= 2,
            _ => double_bond_count == 0,
        };
        if !allow_double_bonds {
            continue;
        }
        let mut neighbors: Vec<usize> = adj.iter().map(|&(nb, _, _)| nb).collect();
        neighbors.sort_unstable();
        let non_inverting_three_coord =
            matches!(elem, Element::C | Element::Si | Element::P | Element::S)
                || (elem == Element::N
                    && (attached_h[hi] == 1 || atom.formal_charge.is_some_and(|q| q > 0)));
        let (vol, implicit_hydrogen) = match (neighbors.len(), attached_h[hi]) {
            // 4-coordinate tetrahedral C/N+/P/S/Si (excludes unknown/metal coordination).
            (4, 0)
                if matches!(
                    elem,
                    Element::C | Element::N | Element::P | Element::S | Element::Si
                ) =>
            {
                (
                    signed_tetra_volume(&heavy_coords, hi, &neighbors, false)
                        .expect("four heavy neighbors in the validated graph"),
                    false,
                )
            }
            // Handles explicit-H / united-atom tetrahedral centers plus non-inverting
            // protonated ammonium ([NH+]), phosphines (P), sulfonium (S+), and S=O sulfoxides,
            // while excluding neutral inverting tertiary amines (attached_h == 0, q <= 0).
            (3, 0 | 1) if non_inverting_three_coord => (
                signed_tetra_volume(&heavy_coords, hi, &neighbors, true)
                    .expect("three heavy neighbors in the validated graph"),
                true,
            ),
            _ => continue,
        };
        if vol.abs() <= TETRA_STEREO_MIN_VOLUME_A3 {
            continue;
        }
        let comp = component_ids_without(hi, heavy_adj);
        let can_res_chalcogen = matches!(elem, Element::P | Element::S) && double_bond_count >= 1;
        let terminal_chalcogen: Vec<Option<(Element, Option<u16>)>> = neighbors
            .iter()
            .map(|&nb| {
                let nb_atom = &ligand.atoms[heavy_indices[nb]];
                (heavy_adj[nb].len() == 1
                    && attached_h[nb] == 0
                    && matches!(nb_atom.element, Element::O | Element::S))
                .then_some((nb_atom.element, nb_atom.isotope))
            })
            .collect();
        let mut repeated_ring_comps = Vec::new();
        for (i, &a) in neighbors.iter().enumerate() {
            for (j, &b) in neighbors.iter().enumerate().skip(i + 1) {
                let res_chalcogen_equiv = can_res_chalcogen
                    && terminal_chalcogen[i].is_some()
                    && terminal_chalcogen[i] == terminal_chalcogen[j];
                if comp[a] == comp[b]
                    && (heavy_colors[a] == heavy_colors[b] || res_chalcogen_equiv)
                    && !repeated_ring_comps.contains(&comp[a])
                {
                    repeated_ring_comps.push(comp[a]);
                }
            }
        }
        tetra_candidates.push(TetraCandidate {
            constraint: ChiralCenterConstraint {
                center_atom: hi,
                neighbors,
                parity: if vol > 0.0 {
                    StereoParity::Cw
                } else {
                    StereoParity::Ccw
                },
                implicit_hydrogen,
            },
            comp,
            repeated_ring_comps,
            terminal_chalcogen,
            can_res_chalcogen,
        });
    }

    let mut db_candidates: Vec<DoubleBondCandidate> = Vec::new();
    let mut seen_db = BTreeSet::new();
    for (ha, adj_a) in heavy_adj.iter().enumerate() {
        for &(hb, order, arom) in adj_a {
            if arom || order != BondOrder::Double || ha >= hb {
                continue;
            }
            if !seen_db.insert((ha, hb)) {
                continue;
            }
            let na: Vec<usize> = adj_a
                .iter()
                .map(|&(nb, _, _)| nb)
                .filter(|&nb| nb != hb)
                .collect();
            let nb: Vec<usize> = heavy_adj[hb]
                .iter()
                .map(|&(nc, _, _)| nc)
                .filter(|&nc| nc != ha)
                .collect();
            let valid_end = |end: usize, nx: &[usize]| -> bool {
                (nx.len() == 1 && attached_h[end] <= 1) || (nx.len() == 2 && attached_h[end] == 0)
            };
            if !valid_end(ha, &na) || !valid_end(hb, &nb) {
                continue;
            }
            let ra = na[0];
            let rb = nb[0];
            if ra == rb {
                continue;
            }
            let u = heavy_coords[hb] - heavy_coords[ha];
            let u_norm_sq = u.norm_sq();
            if u_norm_sq <= 1e-6 {
                continue;
            }
            let va = heavy_coords[ra] - heavy_coords[ha];
            let vb = heavy_coords[rb] - heavy_coords[hb];
            let va_perp = va - u * (va.dot(u) / u_norm_sq);
            let vb_perp = vb - u * (vb.dot(u) / u_norm_sq);
            if va_perp.norm() > 0.1 && vb_perp.norm() > 0.1 {
                let dot = va_perp.dot(vb_perp);
                if dot.abs() > 1e-3 {
                    db_candidates.push(DoubleBondCandidate {
                        constraint: DoubleBondConstraint {
                            atom_a: ha,
                            atom_b: hb,
                            ref_a: Some(ra),
                            ref_b: Some(rb),
                            stereo: if dot > 0.0 {
                                DoubleBondParity::Z
                            } else {
                                DoubleBondParity::E
                            },
                        },
                        na,
                        nb,
                        comp_a: component_ids_without(ha, heavy_adj),
                        comp_b: component_ids_without(hb, heavy_adj),
                    });
                }
            }
        }
    }

    // Jointly prune non-stereogenic tetrahedral candidates and geometric double bonds
    // until a fixed point: two constitutionally equal acyclic branches only collapse
    // a tetrahedral center or E/Z bond when they also admit a stereo-preserving
    // isomorphism under surviving constraints, preserving pseudoasymmetric centers
    // (r/s, E/Z) while dropping true achiral/ring-solitary centers.
    let mut keep_tetra = vec![true; tetra_candidates.len()];
    let mut keep_db = vec![true; db_candidates.len()];
    let mut branch_search_bounded;
    loop {
        let mut changed = false;
        branch_search_bounded = false;
        for i in 0..tetra_candidates.len() {
            if !keep_tetra[i] {
                continue;
            }
            let cand = &tetra_candidates[i];
            let hi = cand.constraint.center_atom;
            let k = cand.constraint.neighbors.len();
            let mut has_acyclic_duplicate = false;
            let mut equiv = [[false; 4]; 4];
            for r in 0..k {
                equiv[r][r] = true;
                for c in (r + 1)..k {
                    let a = cand.constraint.neighbors[r];
                    let b = cand.constraint.neighbors[c];
                    let res_equiv = cand.can_res_chalcogen
                        && cand.terminal_chalcogen[r].is_some()
                        && cand.terminal_chalcogen[r] == cand.terminal_chalcogen[c];
                    let is_eq = if cand.comp[a] == cand.comp[b] {
                        res_equiv || heavy_colors[a] == heavy_colors[b]
                    } else if res_equiv {
                        true
                    } else if heavy_colors[a] == heavy_colors[b] {
                        match are_acyclic_branches_stereo_equiv(
                            hi,
                            a,
                            b,
                            &cand.comp,
                            &heavy_colors,
                            &bond_tag_adj,
                            &tetra_candidates,
                            &keep_tetra,
                            &db_candidates,
                            &keep_db,
                            visit_limit,
                        ) {
                            BranchStereoEquiv::Equivalent => true,
                            BranchStereoEquiv::Distinct => false,
                            BranchStereoEquiv::Bounded => {
                                branch_search_bounded = true;
                                false
                            }
                        }
                    } else {
                        false
                    };
                    if is_eq {
                        equiv[r][c] = true;
                        equiv[c][r] = true;
                        if cand.comp[a] != cand.comp[b] {
                            has_acyclic_duplicate = true;
                            break;
                        }
                    }
                }
                if has_acyclic_duplicate {
                    break;
                }
            }
            let has_triple_equal =
                (0..k).any(|r| equiv[r][..k].iter().filter(|&&e| e).count() >= 3);
            let ring_valid = cand.repeated_ring_comps.iter().all(|&rc| {
                (0..tetra_candidates.len()).any(|j| {
                    j != i
                        && keep_tetra[j]
                        && cand.comp[tetra_candidates[j].constraint.center_atom] == rc
                })
            });
            if has_acyclic_duplicate || has_triple_equal || !ring_valid {
                keep_tetra[i] = false;
                changed = true;
            }
        }

        for d in 0..db_candidates.len() {
            if !keep_db[d] {
                continue;
            }
            let cand = &db_candidates[d];
            let mut end_has_equiv = |end: usize, nx: &[usize], comp_end: &[usize]| -> bool {
                if nx.len() != 2 {
                    return false;
                }
                let (x, y) = (nx[0], nx[1]);
                if heavy_colors[x] != heavy_colors[y] {
                    return false;
                }
                if comp_end[x] == comp_end[y] {
                    true
                } else {
                    match are_acyclic_branches_stereo_equiv(
                        end,
                        x,
                        y,
                        comp_end,
                        &heavy_colors,
                        &bond_tag_adj,
                        &tetra_candidates,
                        &keep_tetra,
                        &db_candidates,
                        &keep_db,
                        visit_limit,
                    ) {
                        BranchStereoEquiv::Equivalent => true,
                        BranchStereoEquiv::Distinct => false,
                        BranchStereoEquiv::Bounded => {
                            branch_search_bounded = true;
                            false
                        }
                    }
                }
            };
            if end_has_equiv(cand.constraint.atom_a, &cand.na, &cand.comp_a)
                || end_has_equiv(cand.constraint.atom_b, &cand.nb, &cand.comp_b)
            {
                keep_db[d] = false;
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    let tetrahedral_centers: Vec<ChiralCenterConstraint> = tetra_candidates
        .into_iter()
        .zip(keep_tetra)
        .filter(|(_, k)| *k)
        .map(|(c, _)| c.constraint)
        .collect();
    let double_bonds: Vec<DoubleBondConstraint> = db_candidates
        .into_iter()
        .zip(keep_db)
        .filter(|(_, k)| *k)
        .map(|(c, _)| c.constraint)
        .collect();

    (
        StereoConstraints {
            tetrahedral_centers,
            double_bonds,
            ..StereoConstraints::default()
        },
        branch_search_bounded,
    )
}

const MAX_ENUM_VISITS: usize = 250_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnumFallback {
    Exact,
    AutomorphismCap,
    VisitCap,
    RawFallback,
}

/// Enumerate stereo-constrained graph automorphisms using global WL colors,
/// connected DFS vertex ordering per component, and a hard partial-assignment
/// visit budget so reordered paths (e.g. C30 alkanes) never stall and bounded
/// searches surface explicit approximate provenance.
fn enumerate_stereo_automorphisms(
    labels: &[GraphNodeLabel],
    bonds: &[(usize, usize, u8)],
    stereo: &StereoConstraints,
    max_automorphisms: usize,
    visit_limit: usize,
) -> Result<(AutomorphismGroup, EnumFallback), RmsdError> {
    let n = labels.len();
    if n == 0 {
        return Err(RmsdError::EmptyCoordinates);
    }
    let mut adj: Vec<BTreeMap<usize, u8>> = vec![BTreeMap::new(); n];
    for &(a, b, tag) in bonds {
        if a >= n || b >= n || a == b {
            return Err(RmsdError::InvalidInput("invalid bond endpoint in graph"));
        }
        if adj[a].insert(b, tag).is_some() {
            return Err(RmsdError::InvalidInput("duplicate bond in graph"));
        }
        adj[b].insert(a, tag);
    }
    stereo.validate(n)?;
    if max_automorphisms == 0 || visit_limit == 0 {
        return Ok((AutomorphismGroup::identity(n)?, EnumFallback::RawFallback));
    }

    let wl_colors = wl_heavy_colors(labels, bonds);

    let mut atom_eq_class: Vec<Option<u32>> = vec![None; n];
    for eq in &stereo.equivalence_classes {
        for &atom in &eq.atom_indices {
            atom_eq_class[atom] = Some(eq.class_id);
        }
    }

    let mut chiral_by_center: Vec<Option<&ChiralCenterConstraint>> = vec![None; n];
    let mut chiral_involved: Vec<Vec<&ChiralCenterConstraint>> = vec![Vec::new(); n];
    for center in &stereo.tetrahedral_centers {
        chiral_by_center[center.center_atom] = Some(center);
        chiral_involved[center.center_atom].push(center);
        for &nb in &center.neighbors {
            chiral_involved[nb].push(center);
        }
    }

    let mut double_bonds_by_pair: BTreeMap<(usize, usize), &DoubleBondConstraint> = BTreeMap::new();
    let mut double_bonds_incident: Vec<Vec<&DoubleBondConstraint>> = vec![Vec::new(); n];
    let mut double_bonds_involved: Vec<Vec<&DoubleBondConstraint>> = vec![Vec::new(); n];
    for db in &stereo.double_bonds {
        let pair = (db.atom_a.min(db.atom_b), db.atom_a.max(db.atom_b));
        double_bonds_by_pair.insert(pair, db);
        double_bonds_incident[db.atom_a].push(db);
        double_bonds_incident[db.atom_b].push(db);
        double_bonds_involved[db.atom_a].push(db);
        double_bonds_involved[db.atom_b].push(db);
        if let Some(ra) = db.ref_a {
            double_bonds_involved[ra].push(db);
        }
        if let Some(rb) = db.ref_b {
            double_bonds_involved[rb].push(db);
        }
    }

    #[derive(Clone, PartialEq, Eq)]
    struct EnumAtomSig {
        wl_color: usize,
        eq_class: Option<u32>,
        chiral_sig: Option<(bool, usize, bool)>,
        db_sig: Vec<(u8, bool)>,
    }

    let signatures: Vec<EnumAtomSig> = (0..n)
        .map(|i| {
            let chiral_sig = chiral_by_center[i].map(|c| {
                (
                    c.implicit_hydrogen,
                    c.neighbors.len(),
                    c.parity != StereoParity::Unspecified,
                )
            });
            let mut db_sig: Vec<(u8, bool)> = double_bonds_incident[i]
                .iter()
                .map(|db| {
                    let family = match db.stereo {
                        DoubleBondParity::E | DoubleBondParity::Z => 1,
                        DoubleBondParity::Cis | DoubleBondParity::Trans => 2,
                        DoubleBondParity::None => 3,
                        DoubleBondParity::Unspecified => 4,
                    };
                    (family, db.ref_a.is_some() && db.ref_b.is_some())
                })
                .collect();
            db_sig.sort();
            EnumAtomSig {
                wl_color: wl_colors[i],
                eq_class: atom_eq_class[i],
                chiral_sig,
                db_sig,
            }
        })
        .collect();

    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in 0..n {
            if signatures[i] == signatures[j] {
                buckets[i].push(j);
            }
        }
        if let Some(pos) = buckets[i].iter().position(|&x| x == i) {
            buckets[i].swap(0, pos);
        }
    }

    let mut anchors: Vec<usize> = (0..n).collect();
    anchors.sort_by_key(|&i| {
        let is_stereo = chiral_by_center[i].is_some()
            || !chiral_involved[i].is_empty()
            || !double_bonds_involved[i].is_empty();
        (buckets[i].len(), !is_stereo, usize::MAX - adj[i].len(), i)
    });

    let mut visited_ord = vec![false; n];
    let mut order = Vec::with_capacity(n);
    fn push_enum_dfs_order(
        u: usize,
        adj: &[BTreeMap<usize, u8>],
        buckets: &[Vec<usize>],
        visited_ord: &mut [bool],
        order: &mut Vec<usize>,
    ) {
        let mut children: Vec<usize> = adj[u]
            .keys()
            .copied()
            .filter(|&nb| !visited_ord[nb])
            .collect();
        children.sort_by_key(|&nb| (buckets[nb].len(), usize::MAX - adj[nb].len(), nb));
        for nb in children {
            if visited_ord[nb] {
                continue;
            }
            visited_ord[nb] = true;
            order.push(nb);
            push_enum_dfs_order(nb, adj, buckets, visited_ord, order);
        }
    }
    for &anchor in &anchors {
        if !visited_ord[anchor] {
            visited_ord[anchor] = true;
            order.push(anchor);
            push_enum_dfs_order(anchor, &adj, &buckets, &mut visited_ord, &mut order);
        }
    }

    let mut perm = vec![usize::MAX; n];
    let mut used = vec![false; n];
    let mut permutations = Vec::new();
    let mut automorphism_capped = false;
    let mut visit_bounded = false;

    struct EnumCtx<'a> {
        order: &'a [usize],
        adj: &'a [BTreeMap<usize, u8>],
        buckets: &'a [Vec<usize>],
        chiral_by_center: &'a [Option<&'a ChiralCenterConstraint>],
        chiral_involved: &'a [Vec<&'a ChiralCenterConstraint>],
        double_bonds_by_pair: &'a BTreeMap<(usize, usize), &'a DoubleBondConstraint>,
        double_bonds_involved: &'a [Vec<&'a DoubleBondConstraint>],
        max_automorphisms: usize,
        visit_limit: usize,
        visits: usize,
        perm: &'a mut [usize],
        used: &'a mut [bool],
        permutations: &'a mut Vec<Vec<usize>>,
        automorphism_capped: &'a mut bool,
        visit_bounded: &'a mut bool,
    }

    fn dfs_enum(depth: usize, ctx: &mut EnumCtx<'_>) {
        if *ctx.automorphism_capped || *ctx.visit_bounded {
            return;
        }
        ctx.visits += 1;
        if ctx.visits > ctx.visit_limit {
            *ctx.visit_bounded = true;
            return;
        }
        if depth == ctx.order.len() {
            if ctx.permutations.len() >= ctx.max_automorphisms {
                *ctx.automorphism_capped = true;
                return;
            }
            ctx.permutations.push(ctx.perm.to_vec());
            return;
        }
        let u = ctx.order[depth];
        for &v in &ctx.buckets[u] {
            if ctx.used[v] {
                continue;
            }
            let adj_ok = ctx.adj[u].iter().all(|(&u_nb, &tag)| {
                let v_nb = ctx.perm[u_nb];
                v_nb == usize::MAX || ctx.adj[v].get(&v_nb) == Some(&tag)
            });
            if !adj_ok {
                continue;
            }
            ctx.perm[u] = v;
            ctx.used[v] = true;

            let chiral_ok = ctx.chiral_involved[u]
                .iter()
                .all(|center| check_chiral_when_ready(ctx.perm, center, ctx.chiral_by_center));
            let db_ok = chiral_ok
                && ctx.double_bonds_involved[u]
                    .iter()
                    .all(|db| check_double_bond_when_ready(ctx.perm, db, ctx.double_bonds_by_pair));
            if db_ok {
                dfs_enum(depth + 1, ctx);
            }

            ctx.used[v] = false;
            ctx.perm[u] = usize::MAX;
            if *ctx.automorphism_capped || *ctx.visit_bounded {
                return;
            }
        }
    }

    let mut ctx = EnumCtx {
        order: &order,
        adj: &adj,
        buckets: &buckets,
        chiral_by_center: &chiral_by_center,
        chiral_involved: &chiral_involved,
        double_bonds_by_pair: &double_bonds_by_pair,
        double_bonds_involved: &double_bonds_involved,
        max_automorphisms,
        visit_limit,
        visits: 0,
        perm: &mut perm,
        used: &mut used,
        permutations: &mut permutations,
        automorphism_capped: &mut automorphism_capped,
        visit_bounded: &mut visit_bounded,
    };
    dfs_enum(0, &mut ctx);

    if permutations.is_empty() {
        Ok((AutomorphismGroup::identity(n)?, EnumFallback::RawFallback))
    } else if automorphism_capped {
        Ok((
            AutomorphismGroup {
                atom_count: n,
                permutations,
                exact: false,
            },
            EnumFallback::AutomorphismCap,
        ))
    } else if visit_bounded {
        Ok((
            AutomorphismGroup {
                atom_count: n,
                permutations,
                exact: false,
            },
            EnumFallback::VisitCap,
        ))
    } else {
        Ok((
            AutomorphismGroup {
                atom_count: n,
                permutations,
                exact: true,
            },
            EnumFallback::Exact,
        ))
    }
}

pub(super) fn build_rmsd_metric(
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    kind: RmsdMetricKind,
) -> Result<RmsdMetricInfo, (u8, String)> {
    build_rmsd_metric_with_limits(
        ligand,
        heavy_indices,
        kind,
        MAX_BRANCH_ISO_VISITS,
        MAX_ENUM_VISITS,
    )
}

#[cfg(test)]
fn build_rmsd_metric_with_visit_limit(
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    kind: RmsdMetricKind,
    branch_visit_limit: usize,
) -> Result<RmsdMetricInfo, (u8, String)> {
    build_rmsd_metric_with_limits(
        ligand,
        heavy_indices,
        kind,
        branch_visit_limit,
        MAX_ENUM_VISITS,
    )
}

fn build_rmsd_metric_with_limits(
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    kind: RmsdMetricKind,
    branch_visit_limit: usize,
    enum_visit_limit: usize,
) -> Result<RmsdMetricInfo, (u8, String)> {
    match kind {
        RmsdMetricKind::Direct => {
            let metric = RmsdMetric::DirectAtomOrder;
            Ok(RmsdMetricInfo {
                metric_name: metric.metric_name(),
                exact: metric.is_exact(),
                automorphism_count: 1,
                symmetry_fallback: None,
                metric,
            })
        }
        RmsdMetricKind::Symmetry => {
            let mut full_to_heavy = vec![None; ligand.atoms.len()];
            for (hi, &full_idx) in heavy_indices.iter().enumerate() {
                full_to_heavy[full_idx] = Some(hi);
            }
            let mut attached_h_orig: Vec<Vec<usize>> = vec![Vec::new(); heavy_indices.len()];
            for b in &ligand.bonds {
                match (full_to_heavy[b.atom_a], full_to_heavy[b.atom_b]) {
                    (Some(ha), None) => attached_h_orig[ha].push(b.atom_b),
                    (None, Some(hb)) => attached_h_orig[hb].push(b.atom_a),
                    _ => {}
                }
            }
            // If any heavy atom carries >=2 pairwise-distinct attached hydrogens
            // (e.g. CH(D) or CH(D)(T)), or is a secondary phosphorus stereocenter with
            // 1 attached H (e.g. R-PH-R'), retain those distinguishing H/D vertices
            // during stereo enumeration and project onto heavy_indices. Groups with
            // repeated identical H's (CH3, CH2D, CHD2) stay collapsed via h_sig_id.
            let mut graph_indices = heavy_indices.to_vec();
            let mut orig_to_graph = full_to_heavy;
            for (hi, h_list) in attached_h_orig.iter().enumerate() {
                let retain_single_p_h =
                    ligand.atoms[heavy_indices[hi]].element == Element::P && h_list.len() == 1;
                let retain_all_distinct = if h_list.len() >= 2 {
                    let mut all_distinct = true;
                    'pair: for (i, &ha_idx) in h_list.iter().enumerate() {
                        let ta = (
                            ligand.atoms[ha_idx].isotope,
                            ligand.atoms[ha_idx].formal_charge,
                        );
                        for &hb_idx in &h_list[i + 1..] {
                            let tb = (
                                ligand.atoms[hb_idx].isotope,
                                ligand.atoms[hb_idx].formal_charge,
                            );
                            if ta == tb {
                                all_distinct = false;
                                break 'pair;
                            }
                        }
                    }
                    all_distinct
                } else {
                    false
                };
                if retain_single_p_h || retain_all_distinct {
                    for &h in h_list {
                        if orig_to_graph[h].is_none() {
                            let gi = graph_indices.len();
                            graph_indices.push(h);
                            orig_to_graph[h] = Some(gi);
                        }
                    }
                }
            }

            type AttachedHTagSig = Vec<(Option<u16>, Option<i8>)>;
            let graph_len = graph_indices.len();
            let mut graph_arom = vec![false; graph_len];
            let mut attached_h = vec![0u16; graph_len];
            let mut attached_h_tags: Vec<AttachedHTagSig> = vec![Vec::new(); graph_len];
            let mut graph_adj: Vec<Vec<(usize, BondOrder, bool)>> = vec![Vec::new(); graph_len];
            let mut graph_bonds = Vec::new();
            for b in &ligand.bonds {
                match (orig_to_graph[b.atom_a], orig_to_graph[b.atom_b]) {
                    (Some(ga), Some(gb)) => {
                        graph_arom[ga] |= b.aromatic;
                        graph_arom[gb] |= b.aromatic;
                        graph_adj[ga].push((gb, b.order, b.aromatic));
                        graph_adj[gb].push((ga, b.order, b.aromatic));
                        let order_tag = match b.order {
                            BondOrder::Single => 1u8,
                            BondOrder::Double => 2u8,
                            BondOrder::Triple => 3u8,
                            BondOrder::Aromatic => 4u8,
                        };
                        let tag = (order_tag << 1) | u8::from(b.aromatic);
                        graph_bonds.push((ga, gb, tag));
                    }
                    (Some(ga), None) => {
                        attached_h[ga] = attached_h[ga].saturating_add(1);
                        let h = &ligand.atoms[b.atom_b];
                        attached_h_tags[ga].push((h.isotope, h.formal_charge));
                    }
                    (None, Some(gb)) => {
                        attached_h[gb] = attached_h[gb].saturating_add(1);
                        let h = &ligand.atoms[b.atom_a];
                        attached_h_tags[gb].push((h.isotope, h.formal_charge));
                    }
                    (None, None) => {}
                }
            }
            let mut h_tag_ids: BTreeMap<AttachedHTagSig, u64> = BTreeMap::new();
            let graph_labels: Vec<GraphNodeLabel> = graph_indices
                .iter()
                .enumerate()
                .map(|(gi, &full_idx)| {
                    let atom = &ligand.atoms[full_idx];
                    // Encode element number alongside attached hydrogen multiset
                    // (count + H isotope/charge signatures) so CH3 vs CD3 vs CH2 stay distinct.
                    let mut tags = std::mem::take(&mut attached_h_tags[gi]);
                    tags.sort_unstable();
                    let next_id = h_tag_ids.len() as u64;
                    let h_sig_id = *h_tag_ids.entry(tags).or_insert(next_id);
                    let element_key = (element_atomic_number(atom.element) << 32) | h_sig_id;
                    GraphNodeLabel {
                        element_key,
                        formal_charge: atom.formal_charge,
                        isotope: atom.isotope,
                        aromatic: graph_arom[gi],
                        xs_type_id: atom.xs_type.map(|xs| xs as u8),
                    }
                })
                .collect();
            let (stereo, branch_search_bounded) = derive_stereo_constraints_with_limit(
                ligand,
                &graph_indices,
                &graph_labels,
                &graph_bonds,
                &graph_arom,
                &attached_h,
                &graph_adj,
                branch_visit_limit,
            );
            let (mut group, enum_fallback) = enumerate_stereo_automorphisms(
                &graph_labels,
                &graph_bonds,
                &stereo,
                MAX_RMSD_AUTOMORPHISMS,
                enum_visit_limit,
            )
            .map_err(|e| {
                exec_err(format!(
                    "symmetry RMSD automorphism computation failed: {e}"
                ))
            })?;
            if graph_indices.len() > heavy_indices.len() {
                let n_heavy = heavy_indices.len();
                let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
                let mut projected = Vec::with_capacity(group.permutations.len());
                for perm in &group.permutations {
                    if perm.len() >= n_heavy && perm[..n_heavy].iter().all(|&dst| dst < n_heavy) {
                        let hp = perm[..n_heavy].to_vec();
                        if seen.insert(hp.clone()) {
                            projected.push(hp);
                        }
                    }
                }
                group = AutomorphismGroup {
                    atom_count: n_heavy,
                    permutations: projected,
                    exact: group.exact,
                };
            }
            let (mut group, symmetry_fallback) = match enum_fallback {
                EnumFallback::RawFallback => (
                    AutomorphismGroup::identity(heavy_indices.len())
                        .map_err(|e| exec_err(format!("symmetry RMSD fallback failed: {e}")))?,
                    Some("raw-direct-fallback"),
                ),
                EnumFallback::AutomorphismCap => {
                    if group.permutations.is_empty() {
                        (
                            AutomorphismGroup::identity(heavy_indices.len()).map_err(|e| {
                                exec_err(format!("symmetry RMSD fallback failed: {e}"))
                            })?,
                            Some("raw-direct-fallback"),
                        )
                    } else {
                        (group, Some("bounded-automorphism-cap-1024"))
                    }
                }
                EnumFallback::VisitCap => {
                    if group.permutations.is_empty() {
                        (
                            AutomorphismGroup::identity(heavy_indices.len()).map_err(|e| {
                                exec_err(format!("symmetry RMSD fallback failed: {e}"))
                            })?,
                            Some("raw-direct-fallback"),
                        )
                    } else {
                        (group, Some("bounded-automorphism-visit-cap"))
                    }
                }
                EnumFallback::Exact => {
                    if group.permutations.is_empty() {
                        (
                            AutomorphismGroup::identity(heavy_indices.len()).map_err(|e| {
                                exec_err(format!("symmetry RMSD fallback failed: {e}"))
                            })?,
                            Some("raw-direct-fallback"),
                        )
                    } else if branch_search_bounded {
                        (group, Some("bounded-branch-stereo-equivalence"))
                    } else {
                        (group, None)
                    }
                }
            };
            if branch_search_bounded && symmetry_fallback != Some("raw-direct-fallback") {
                group.exact = false;
            }
            let automorphism_count = group.permutations.len();
            let metric = RmsdMetric::SymmetryAware(group);
            let (metric_name, exact) = if symmetry_fallback == Some("raw-direct-fallback") {
                ("direct-atom-order-raw-fallback", false)
            } else {
                (metric.metric_name(), metric.is_exact())
            };
            Ok(RmsdMetricInfo {
                metric_name,
                exact,
                automorphism_count,
                symmetry_fallback,
                metric,
            })
        }
    }
}

#[cfg(test)]
mod tests;
