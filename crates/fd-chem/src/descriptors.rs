//! Authoritative prepared-molecule projection into `fd_scoring::empirical`
//! static topologies and reusable receptor chemical caches.
//!
//! Uses only declared `PreparedMolecule` records (elements, bond orders,
//! aromatic/rotatable flags, explicit HD parents, PDBQT partial charges,
//! residue/atom names). Rejects `BondSource::Unknown`, flags metals explicitly,
//! and never invents missing covalent bonds from distances.

use crate::molecule::{BondOrder, BondSource, MoleculeRole, PrepareError, PreparedMolecule};
use crate::Element;
use fd_core::EvalError;
use fd_scoring::empirical::{
    AcceptorSite, AromaticRing, ChargeGroup, ChargeSource, ChemAtomDescriptor, ChemElement,
    DescriptorProvenance, DonorSite, Hybridization, HybridizationSource, HydrogenGeometryMode,
    MetalKind, MetalLigatorSite, MetalSite, ReceptorChemCache, ResidueRole, StaticChemTopology,
    TorsionClass, TorsionTermSpec, UnsupportedChemFlag, CHEM_DESC_SCHEMA,
};
use fd_scoring::ScorerSiteType;
use std::collections::{BTreeSet, VecDeque};

fn map_element(el: Element) -> ChemElement {
    match el {
        Element::H => ChemElement::H,
        Element::C => ChemElement::C,
        Element::N => ChemElement::N,
        Element::O => ChemElement::O,
        Element::P => ChemElement::P,
        Element::S => ChemElement::S,
        Element::F => ChemElement::F,
        Element::Cl => ChemElement::Cl,
        Element::Br => ChemElement::Br,
        Element::I => ChemElement::I,
        Element::Si => ChemElement::Si,
        Element::At => ChemElement::At,
        Element::Mg
        | Element::Mn
        | Element::Zn
        | Element::Ca
        | Element::Fe
        | Element::Na
        | Element::K
        | Element::Co
        | Element::Ni
        | Element::Cu
        | Element::Cd
        | Element::Mo => ChemElement::Metal,
        Element::Se => ChemElement::Other,
    }
}

fn map_metal_kind(el: Element) -> Option<MetalKind> {
    match el {
        Element::Zn => Some(MetalKind::TransitionDivalent { is_zinc: true }),
        Element::Fe | Element::Co | Element::Ni | Element::Cu | Element::Mn => {
            Some(MetalKind::TransitionDivalent { is_zinc: false })
        }
        Element::Mg => Some(MetalKind::Mg),
        Element::Ca => Some(MetalKind::Ca),
        Element::Cd => Some(MetalKind::Cd),
        Element::Mo => Some(MetalKind::Mo),
        Element::Na | Element::K => Some(MetalKind::MonovalentWeak),
        _ => None,
    }
}

/// Exact RDKit `GetPeriodicTable().GetRvdw(el)` radii (Å) used by PoseBusters 0.6.5.
fn pb_vdw_radius(el: Element) -> f64 {
    match el {
        Element::H => 1.20,
        Element::C => 1.70,
        Element::N => 1.60,
        Element::O => 1.55,
        Element::P => 1.95,
        Element::S => 1.80,
        Element::F => 1.50,
        Element::Cl => 1.80,
        Element::Br => 1.90,
        Element::I => 2.10,
        Element::Si => 2.10,
        Element::Se => 1.90,
        Element::At => 2.02,
        Element::Zn => 2.10,
        Element::Mg => 1.73,
        Element::Mn => 2.05,
        Element::Fe => 2.05,
        Element::Co => 2.00,
        Element::Ni => 1.97,
        Element::Cu => 1.96,
        Element::Ca => 2.31,
        Element::Cd => 2.18,
        Element::Mo => 2.17,
        Element::Na => 2.27,
        Element::K => 2.75,
    }
}

/// Exact RDKit `GetPeriodicTable().GetRcovalent(el)` radii (Å) used by PoseBusters 0.6.5
/// for inorganic-cofactor (metal) distance checks.
fn pb_cov_radius(el: Element) -> f64 {
    match el {
        Element::H => 0.31,
        Element::C => 0.76,
        Element::N => 0.71,
        Element::O => 0.66,
        Element::P => 1.07,
        Element::S => 1.05,
        Element::F => 0.57,
        Element::Cl => 1.02,
        Element::Br => 1.20,
        Element::I => 1.39,
        Element::Si => 1.11,
        Element::Se => 1.20,
        Element::At => 1.50,
        Element::Zn => 1.22,
        Element::Mg => 1.41,
        Element::Mn => 1.39,
        Element::Fe => 1.32,
        Element::Co => 1.26,
        Element::Ni => 1.24,
        Element::Cu => 1.32,
        Element::Ca => 1.76,
        Element::Cd => 1.44,
        Element::Mo => 1.54,
        Element::Na => 1.66,
        Element::K => 2.03,
    }
}

fn map_xs(xs: crate::XsAtomType) -> ScorerSiteType {
    xs.scorer_site_type()
}

fn residue_role(role: MoleculeRole, atom_name: &str) -> ResidueRole {
    match role {
        MoleculeRole::Ligand => ResidueRole::Ligand,
        MoleculeRole::Receptor => {
            let trimmed = atom_name.trim();
            if matches!(trimmed, "N" | "CA" | "C" | "O" | "OXT" | "H" | "HN") {
                ResidueRole::Backbone
            } else {
                ResidueRole::Sidechain
            }
        }
    }
}

/// Find canonical simple 5- and 6-membered cycles strictly within the declared
/// `bond.aromatic == true` subgraph, and assign fused-system downweights.
fn find_aromatic_rings(n_atoms: usize, aro_adj: &[Vec<usize>]) -> Vec<AromaticRing> {
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut raw_rings: Vec<Vec<usize>> = Vec::new();

    for start in 0..n_atoms {
        if aro_adj[start].len() < 2 {
            continue;
        }
        // DFS simple cycles of length 5 or 6 where `start` is the smallest index.
        let mut path = Vec::with_capacity(6);
        path.push(start);
        dfs_aromatic_cycles(start, start, aro_adj, &mut path, &mut seen, &mut raw_rings);
    }

    // Group fused rings that share at least one atom into connected components
    // to prevent polycycles (indole, naphthalene, etc.) from over-counting.
    let m = raw_rings.len();
    let mut atom_to_rings: Vec<Vec<usize>> = vec![Vec::new(); n_atoms];
    for (ri, r) in raw_rings.iter().enumerate() {
        for &a in r {
            atom_to_rings[a].push(ri);
        }
    }
    let mut comp_size = vec![1usize; m];
    let mut visited = vec![false; m];
    let mut queue = VecDeque::new();
    for start in 0..m {
        if visited[start] {
            continue;
        }
        let mut comp = Vec::new();
        visited[start] = true;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &a in &raw_rings[u] {
                for &v in &atom_to_rings[a] {
                    if !visited[v] {
                        visited[v] = true;
                        queue.push_back(v);
                    }
                }
            }
        }
        let sz = comp.len();
        for u in comp {
            comp_size[u] = sz;
        }
    }

    raw_rings
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            let mut atoms = [0usize; 6];
            for (k, &idx) in r.iter().enumerate() {
                atoms[k] = idx;
            }
            // Smooth fusion factor: isolated = 1.0, fused pair = 0.667, 3-ring = 0.5
            let shared = comp_size[i].saturating_sub(1) as f64;
            let fused_weight = 1.0 / (1.0 + 0.5 * shared);
            AromaticRing {
                atoms,
                len: r.len() as u8,
                fused_weight,
            }
        })
        .collect()
}

fn dfs_aromatic_cycles(
    start: usize,
    cur: usize,
    adj: &[Vec<usize>],
    path: &mut Vec<usize>,
    seen: &mut BTreeSet<Vec<usize>>,
    out: &mut Vec<Vec<usize>>,
) {
    let depth = path.len();
    for &nxt in &adj[cur] {
        if nxt == start && (depth == 5 || depth == 6) {
            // Canonicalize by sorting the atom indices for chord/duplicate check
            let mut key = path.clone();
            key.sort_unstable();
            if seen.insert(key) {
                out.push(path.clone());
            }
            continue;
        }
        if depth >= 6 || nxt <= start || path.contains(&nxt) {
            continue;
        }
        path.push(nxt);
        dfs_aromatic_cycles(start, nxt, adj, path, seen, out);
        path.pop();
    }
}

/// Generic clean-room organic torsion barrier parameters (independent of any
/// external GPL table; published textbook conformational scales in kcal/mol).
fn generic_torsion_params(class: TorsionClass) -> ([(u32, f64, f64); 3], u8) {
    let pi = std::f64::consts::PI;
    match class {
        // Amide C(=O)-N: strong 2-fold planar preference (0 or pi)
        TorsionClass::Amide => ([(2, 2.0, pi), (1, 0.25, 0.0), (0, 0.0, 0.0)], 2),
        // Sp2-Sp2 / Conjugated: 2-fold planar preference
        TorsionClass::Sp2Sp2 | TorsionClass::Conjugated => {
            ([(2, 1.0, pi), (0, 0.0, 0.0), (0, 0.0, 0.0)], 1)
        }
        // Biaryl: mild 2-fold planar vs 4-fold ortho steric twist balance
        TorsionClass::Biaryl => ([(2, 0.45, pi), (4, 0.2, 0.0), (0, 0.0, 0.0)], 2),
        // Sp2-Sp3: weak 6-fold / 3-fold barrier
        TorsionClass::Sp2Sp3 => ([(6, 0.1, 0.0), (3, 0.2, 0.0), (0, 0.0, 0.0)], 2),
        // Sp3-Sp3: classic staggered 3-fold barrier (e.g. ethane/butane scale)
        TorsionClass::Sp3Sp3 => ([(3, 0.35, 0.0), (0, 0.0, 0.0), (0, 0.0, 0.0)], 1),
        // Heteroatom-linked (e.g. ester/ether/sulfonamide): 2-fold + 3-fold
        TorsionClass::HeteroatomLinked => ([(2, 0.3, pi), (3, 0.2, 0.0), (0, 0.0, 0.0)], 2),
        TorsionClass::Other => ([(3, 0.15, 0.0), (0, 0.0, 0.0), (0, 0.0, 0.0)], 1),
    }
}

/// Build an immutable `StaticChemTopology` strictly from an authoritative
/// `PreparedMolecule`.
pub fn build_static_chem_topology(
    mol: &PreparedMolecule,
    hydrogen_mode: HydrogenGeometryMode,
) -> Result<StaticChemTopology, PrepareError> {
    if mol.provenance.bond_source == BondSource::Unknown {
        return Err(PrepareError::Kinematics(EvalError::InvalidInput(
            "chemical descriptors require an authoritative bond graph",
        )));
    }
    let n = mol.atoms.len();
    let mut adj: Vec<Vec<(usize, BondOrder, bool, bool)>> = vec![Vec::new(); n];
    let mut aro_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut has_double = vec![false; n];
    let mut has_triple = vec![false; n];
    let mut has_aromatic = vec![false; n];
    let mut heavy_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut polar_hs: Vec<Vec<usize>> = vec![Vec::new(); n];

    for b in &mol.bonds {
        let (a, c) = (b.atom_a, b.atom_b);
        adj[a].push((c, b.order, b.aromatic, b.rotatable));
        adj[c].push((a, b.order, b.aromatic, b.rotatable));
        if b.aromatic {
            aro_adj[a].push(c);
            aro_adj[c].push(a);
            has_aromatic[a] = true;
            has_aromatic[c] = true;
        }
        if b.order == BondOrder::Double {
            has_double[a] = true;
            has_double[c] = true;
        }
        if b.order == BondOrder::Triple {
            has_triple[a] = true;
            has_triple[c] = true;
        }
        if mol.atoms[a].element != Element::H && mol.atoms[c].element != Element::H {
            heavy_adj[a].push(c);
            heavy_adj[c].push(a);
        }
        if mol.atoms[a].raw.ad_type == crate::AdAtomType::HD && mol.atoms[c].element != Element::H {
            polar_hs[c].push(a);
        }
        if mol.atoms[c].raw.ad_type == crate::AdAtomType::HD && mol.atoms[a].element != Element::H {
            polar_hs[a].push(c);
        }
    }

    // Ring perception strictly on declared aromatic bonds.
    let rings = find_aromatic_rings(n, &aro_adj);
    let mut ring_size_min: Vec<Option<u8>> = vec![None; n];
    for r in &rings {
        for &idx in r.slice() {
            ring_size_min[idx] = Some(ring_size_min[idx].map_or(r.len, |prev| prev.min(r.len)));
        }
    }

    // Detect carbonyl carbons (C=O) and amide N atoms.
    let mut is_carbonyl_c = vec![false; n];
    let mut is_amide = vec![false; n];
    for i in 0..n {
        if mol.atoms[i].element == Element::C
            && adj[i].iter().any(|&(j, ord, _, _)| {
                ord == BondOrder::Double && mol.atoms[j].element == Element::O
            })
        {
            is_carbonyl_c[i] = true;
        }
    }
    for i in 0..n {
        if is_carbonyl_c[i] {
            for &(j, ord, _, _) in &adj[i] {
                if ord == BondOrder::Single && mol.atoms[j].element == Element::N {
                    is_amide[i] = true;
                    is_amide[j] = true;
                }
            }
        }
    }

    // Hybridization & conjugation
    let mut hyb = vec![Hybridization::Unknown; n];
    let mut is_conjugated = vec![false; n];
    for i in 0..n {
        let el = mol.atoms[i].element;
        if el == Element::H {
            hyb[i] = Hybridization::Unknown;
            continue;
        }
        hyb[i] = if has_triple[i] {
            Hybridization::Sp
        } else if has_aromatic[i] {
            Hybridization::Aromatic
        } else if has_double[i] || is_amide[i] {
            Hybridization::Sp2
        } else {
            Hybridization::Sp3
        };
    }
    for i in 0..n {
        if matches!(
            hyb[i],
            Hybridization::Sp | Hybridization::Sp2 | Hybridization::Aromatic
        ) && heavy_adj[i].iter().any(|&j| {
            matches!(
                hyb[j],
                Hybridization::Sp | Hybridization::Sp2 | Hybridization::Aromatic
            )
        }) {
            is_conjugated[i] = true;
        }
    }

    // Delocalized and localized formal-charge groups (avoid atomic over-counting).
    let mut charge_groups: Vec<ChargeGroup> = Vec::new();
    let mut claimed_charge: Vec<bool> = vec![false; n];
    let mut is_charged_atom: Vec<bool> = vec![false; n];

    // 1. Carboxylates: C bonded to >=2 terminal O (<=1 heavy neighbor, no HD)
    for i in 0..n {
        if mol.atoms[i].element != Element::C {
            continue;
        }
        let oxy: Vec<usize> = heavy_adj[i]
            .iter()
            .copied()
            .filter(|&j| {
                mol.atoms[j].element == Element::O
                    && heavy_adj[j].len() == 1
                    && polar_hs[j].is_empty()
            })
            .collect();
        if oxy.len() >= 2 {
            let mut members = [0usize; 4];
            let len = oxy.len().min(4);
            for (k, &o) in oxy.iter().take(len).enumerate() {
                members[k] = o;
                claimed_charge[o] = true;
                is_charged_atom[o] = true;
            }
            claimed_charge[i] = true;
            charge_groups.push(ChargeGroup {
                members,
                len: len as u8,
                formal_charge: -1.0,
                is_delocalized: true,
                residue_role: residue_role(mol.provenance.role, &mol.atoms[oxy[0]].raw.atom_name),
            });
        }
    }

    // 2. Guanidinium / amidinium: non-aromatic C bonded to 2..=3 N (each <=2 heavy nbrs)
    //    and not a carbonyl carbon, with >=3 total polar H or positive formal charge.
    for i in 0..n {
        if mol.atoms[i].element != Element::C
            || is_carbonyl_c[i]
            || has_aromatic[i]
            || claimed_charge[i]
        {
            continue;
        }
        let ns: Vec<usize> = heavy_adj[i]
            .iter()
            .copied()
            .filter(|&j| mol.atoms[j].element == Element::N && heavy_adj[j].len() <= 2)
            .collect();
        if ns.len() >= 2 && ns.len() <= 3 && heavy_adj[i].len() == 3 {
            let total_hd: usize = ns.iter().map(|&j| polar_hs[j].len()).sum();
            let any_pos = mol.atoms[i].formal_charge.unwrap_or(0) > 0
                || ns
                    .iter()
                    .any(|&j| mol.atoms[j].formal_charge.unwrap_or(0) > 0);
            if any_pos || total_hd >= 4 || (ns.len() == 3 && total_hd >= 3) {
                let mut members = [0usize; 4];
                let len = ns.len().min(4);
                for (k, &ni) in ns.iter().take(len).enumerate() {
                    members[k] = ni;
                    claimed_charge[ni] = true;
                    is_charged_atom[ni] = true;
                }
                claimed_charge[i] = true;
                charge_groups.push(ChargeGroup {
                    members,
                    len: len as u8,
                    formal_charge: 1.0,
                    is_delocalized: true,
                    residue_role: residue_role(
                        mol.provenance.role,
                        &mol.atoms[ns[0]].raw.atom_name,
                    ),
                });
            }
        }
    }

    // 3. Phosphate / sulfonate: P or S bonded to >=2 terminal unprotonated O
    for i in 0..n {
        if !matches!(mol.atoms[i].element, Element::P | Element::S) || claimed_charge[i] {
            continue;
        }
        let oxy: Vec<usize> = heavy_adj[i]
            .iter()
            .copied()
            .filter(|&j| {
                mol.atoms[j].element == Element::O
                    && heavy_adj[j].len() == 1
                    && polar_hs[j].is_empty()
            })
            .collect();
        if oxy.len() >= 2 {
            let mut members = [0usize; 4];
            let len = oxy.len().min(4);
            for (k, &o) in oxy.iter().take(len).enumerate() {
                members[k] = o;
                claimed_charge[o] = true;
                is_charged_atom[o] = true;
            }
            claimed_charge[i] = true;
            charge_groups.push(ChargeGroup {
                members,
                len: len as u8,
                formal_charge: -1.0,
                is_delocalized: true,
                residue_role: residue_role(mol.provenance.role, &mol.atoms[i].raw.atom_name),
            });
        }
    }

    // 4. Protonated amines / quaternary ammonium / remaining explicit formal charges
    //    (exclude inorganic metals so `ionic_attract` never double-counts `metal_coord`).
    for i in 0..n {
        if claimed_charge[i]
            || mol.atoms[i].element == Element::H
            || map_element(mol.atoms[i].element) == ChemElement::Metal
        {
            continue;
        }
        let fc = mol.atoms[i].formal_charge.unwrap_or(0);
        let is_prot_amine = mol.atoms[i].element == Element::N
            && !is_amide[i]
            && !has_aromatic[i]
            && (heavy_adj[i].len() + polar_hs[i].len() >= 4);
        if fc != 0 {
            let q = if fc > 0 { 1.0 } else { -1.0 };
            claimed_charge[i] = true;
            is_charged_atom[i] = true;
            charge_groups.push(ChargeGroup {
                members: [i, 0, 0, 0],
                len: 1,
                formal_charge: q,
                is_delocalized: false,
                residue_role: residue_role(mol.provenance.role, &mol.atoms[i].raw.atom_name),
            });
        } else if is_prot_amine {
            claimed_charge[i] = true;
            is_charged_atom[i] = true;
            charge_groups.push(ChargeGroup {
                members: [i, 0, 0, 0],
                len: 1,
                formal_charge: 1.0,
                is_delocalized: false,
                residue_role: residue_role(mol.provenance.role, &mol.atoms[i].raw.atom_name),
            });
        }
    }

    // Per-atom descriptors, donors, acceptors, hydrophobes, halogen donors, metals, ligators
    let mut atoms = Vec::with_capacity(n);
    let mut donors = Vec::new();
    let mut acceptors = Vec::new();
    let mut hydrophobes = Vec::new();
    let mut halogen_donors = Vec::new();
    let mut metals = Vec::new();
    let mut metal_ligators = Vec::new();
    let mut metal_count = 0usize;
    let mut heavy_count = 0usize;
    let mut any_formal_charge = false;
    let mut missing_explicit_h = false;

    for (i, a) in mol.atoms.iter().enumerate() {
        let el = map_element(a.element);
        let m_kind = map_metal_kind(a.element);
        if el == ChemElement::Metal {
            metal_count += 1;
            if let Some(kind) = m_kind {
                metals.push(MetalSite {
                    atom_index: i,
                    kind,
                    cn_prot: 0.0,
                    open_face_norm: 0.0,
                    vacancy: 0.0,
                });
            }
        }
        if el != ChemElement::H {
            heavy_count += 1;
        }
        if a.formal_charge.is_some() {
            any_formal_charge = true;
        }
        let xs = a.xs_type.map(map_xs);
        let is_donor = xs.is_some_and(|t| t.donor());
        let is_acc = xs.is_some_and(|t| t.acceptor());
        let is_hydro = xs.is_some_and(|t| t.hydrophobic());
        let is_halo = matches!(el, ChemElement::Cl | ChemElement::Br | ChemElement::I)
            && heavy_adj[i]
                .iter()
                .any(|&j| mol.atoms[j].element == Element::C);
        let role = residue_role(mol.provenance.role, &a.raw.atom_name);

        let mut hnbrs4 = [None; 4];
        let mut hnbrs3 = [None; 3];
        for (k, &nbr) in heavy_adj[i].iter().take(4).enumerate() {
            hnbrs4[k] = Some(nbr);
            if k < 3 {
                hnbrs3[k] = Some(nbr);
            }
        }
        let h_cnt4 = heavy_adj[i].len().min(4) as u8;
        let h_cnt3 = heavy_adj[i].len().min(3) as u8;
        let is_rotatable_donor = h_cnt3 == 1
            && (matches!(el, ChemElement::O | ChemElement::S) || hyb[i] == Hybridization::Sp3);

        atoms.push(ChemAtomDescriptor {
            atom_index: i,
            serial: a.raw.serial,
            element: el,
            xs_type: xs,
            formal_charge: a.formal_charge,
            partial_charge: a.raw.partial_charge,
            hybridization: hyb[i],
            is_aromatic: has_aromatic[i],
            ring_size_min: ring_size_min[i],
            is_hbond_donor: is_donor,
            is_hbond_acceptor: is_acc,
            is_hydrophobic: is_hydro,
            is_amide: is_amide[i],
            is_conjugated: is_conjugated[i],
            is_halogen_donor: is_halo,
            residue_role: role,
            heavy_neighbors: hnbrs4,
            heavy_neighbor_count: h_cnt4,
            metal_kind: m_kind,
            pb_vdw_radius: pb_vdw_radius(a.element),
            pb_cov_radius: pb_cov_radius(a.element),
        });

        if is_donor && el != ChemElement::Metal {
            if polar_hs[i].is_empty() {
                missing_explicit_h = true;
                donors.push(DonorSite {
                    heavy_atom: i,
                    hydrogen_atom: None,
                    heavy_neighbors: hnbrs3,
                    heavy_neighbor_count: h_cnt3,
                    is_charged: is_charged_atom[i],
                    residue_role: role,
                    ideal_cone_cos: 0.3333,
                    virtual_is_cone: hyb[i] == Hybridization::Sp3 && h_cnt3 == 1,
                    is_rotatable_donor,
                });
            } else if hydrogen_mode == HydrogenGeometryMode::Explicit {
                for &h_idx in &polar_hs[i] {
                    donors.push(DonorSite {
                        heavy_atom: i,
                        hydrogen_atom: Some(h_idx),
                        heavy_neighbors: hnbrs3,
                        heavy_neighbor_count: h_cnt3,
                        is_charged: is_charged_atom[i],
                        residue_role: role,
                        ideal_cone_cos: 0.3333,
                        virtual_is_cone: false,
                        is_rotatable_donor,
                    });
                }
            } else {
                // One heavy-atom virtual donor site per polar heavy atom
                let is_cone = hyb[i] == Hybridization::Sp3 && h_cnt3 == 1;
                donors.push(DonorSite {
                    heavy_atom: i,
                    hydrogen_atom: polar_hs[i].first().copied(),
                    heavy_neighbors: hnbrs3,
                    heavy_neighbor_count: h_cnt3,
                    is_charged: is_charged_atom[i],
                    residue_role: role,
                    ideal_cone_cos: if is_cone { 0.3333 } else { 1.0 },
                    virtual_is_cone: is_cone,
                    is_rotatable_donor,
                });
            }
        }
        if is_acc && el != ChemElement::Metal {
            acceptors.push(AcceptorSite {
                heavy_atom: i,
                heavy_neighbors: hnbrs3,
                heavy_neighbor_count: h_cnt3,
                is_charged: is_charged_atom[i],
                residue_role: role,
            });
        }
        if mol.provenance.role == MoleculeRole::Ligand {
            let h_deg = heavy_adj[i].len();
            let lig_weight = match el {
                ChemElement::O => {
                    if is_charged_atom[i] {
                        1.0
                    } else if is_donor
                        || heavy_adj[i]
                            .iter()
                            .any(|&j| mol.atoms[j].element == Element::N)
                    {
                        0.55
                    } else if h_deg == 1 && !is_charged_atom[i] && !is_donor {
                        0.40
                    } else if h_deg >= 2 && is_acc {
                        0.20
                    } else {
                        0.0
                    }
                }
                ChemElement::N => {
                    if has_aromatic[i] && is_acc && polar_hs[i].is_empty() {
                        0.85
                    } else if !has_aromatic[i] && !is_amide[i] && is_acc && !is_charged_atom[i] {
                        0.55
                    } else {
                        0.0
                    }
                }
                ChemElement::S => {
                    if h_deg == 1 {
                        1.0
                    } else if h_deg == 2 {
                        0.20
                    } else {
                        0.0
                    }
                }
                _ => 0.0,
            };
            if lig_weight > 0.0 {
                metal_ligators.push(MetalLigatorSite {
                    atom_index: i,
                    element: el,
                    weight: lig_weight,
                });
            }
        }
        if is_hydro {
            hydrophobes.push(i);
        }
        if is_halo {
            if let Some(&c_idx) = heavy_adj[i]
                .iter()
                .find(|&&j| mol.atoms[j].element == Element::C)
            {
                halogen_donors.push((c_idx, i));
            }
        }
    }

    // Rotatable torsion specs (ligand only)
    let mut torsions = Vec::new();
    let mut rotatable_count = 0usize;
    if mol.provenance.role == MoleculeRole::Ligand {
        for b in &mol.bonds {
            if !b.rotatable {
                continue;
            }
            rotatable_count += 1;
            let (u, v) = (b.atom_a, b.atom_b);
            let a_nbrs: Vec<usize> = heavy_adj[u].iter().copied().filter(|&x| x != v).collect();
            let d_nbrs: Vec<usize> = heavy_adj[v].iter().copied().filter(|&x| x != u).collect();
            if a_nbrs.is_empty() || d_nbrs.is_empty() {
                continue;
            }
            let class = if is_amide[u] && is_amide[v] {
                TorsionClass::Amide
            } else if has_aromatic[u] && has_aromatic[v] {
                TorsionClass::Biaryl
            } else if is_conjugated[u] && is_conjugated[v] {
                TorsionClass::Conjugated
            } else if matches!(hyb[u], Hybridization::Sp2 | Hybridization::Aromatic)
                && matches!(hyb[v], Hybridization::Sp2 | Hybridization::Aromatic)
            {
                TorsionClass::Sp2Sp2
            } else if (matches!(hyb[u], Hybridization::Sp2 | Hybridization::Aromatic)
                && hyb[v] == Hybridization::Sp3)
                || (matches!(hyb[v], Hybridization::Sp2 | Hybridization::Aromatic)
                    && hyb[u] == Hybridization::Sp3)
            {
                TorsionClass::Sp2Sp3
            } else if mol.atoms[u].element != Element::C || mol.atoms[v].element != Element::C {
                TorsionClass::HeteroatomLinked
            } else if hyb[u] == Hybridization::Sp3 && hyb[v] == Hybridization::Sp3 {
                TorsionClass::Sp3Sp3
            } else {
                TorsionClass::Other
            };
            let (terms, term_count) = generic_torsion_params(class);
            let pair_weight = 1.0 / (a_nbrs.len() * d_nbrs.len()) as f64;
            for &a in &a_nbrs {
                for &d in &d_nbrs {
                    torsions.push(TorsionTermSpec {
                        atoms: [a, u, v, d],
                        class,
                        in_ring: false,
                        rotatable: true,
                        terms,
                        term_count,
                        weight: pair_weight,
                    });
                }
            }
        }
    }

    let mut unsupported_flags = Vec::new();
    let mut notes = Vec::new();
    if metal_count > 0 {
        unsupported_flags.push(UnsupportedChemFlag::MetalAtom);
        notes.push(format!(
            "{metal_count} metal atom(s) flagged; excluded from H-bond/donor terms"
        ));
    }
    if !any_formal_charge {
        unsupported_flags.push(UnsupportedChemFlag::MissingFormalCharge);
        notes.push(
            "formal charges absent in input; charge groups inferred from declared graph/HD"
                .to_owned(),
        );
    }
    if missing_explicit_h && hydrogen_mode == HydrogenGeometryMode::Explicit {
        unsupported_flags.push(UnsupportedChemFlag::MissingExplicitHydrogen);
        notes.push("one or more donor heavy atoms lack explicit HD".to_owned());
    }

    Ok(StaticChemTopology {
        atoms,
        donors,
        acceptors,
        rings,
        charge_groups,
        hydrophobes,
        halogen_donors,
        torsions,
        metals,
        metal_ligators,
        heavy_atom_count: heavy_count,
        rotatable_bond_count: rotatable_count,
        provenance: DescriptorProvenance {
            schema_version: CHEM_DESC_SCHEMA,
            charge_source: ChargeSource::DeclaredPdbqtPartial,
            hybridization_source: HybridizationSource::AuthoritativeGraphDerived,
            hydrogen_mode,
            metal_atom_count: metal_count,
            unsupported_flags,
            notes,
        },
    })
}

/// Build an immutable `ReceptorChemCache` once per prepared receptor.
pub fn build_receptor_chem_cache(
    receptor: &PreparedMolecule,
    hydrogen_mode: HydrogenGeometryMode,
    cell_cutoff: f64,
) -> Result<ReceptorChemCache, PrepareError> {
    if receptor.provenance.role != MoleculeRole::Receptor {
        return Err(PrepareError::Kinematics(EvalError::InvalidInput(
            "build_receptor_chem_cache requires a receptor molecule",
        )));
    }
    let topo = build_static_chem_topology(receptor, hydrogen_mode)?;
    let coords: Vec<_> = receptor
        .atoms
        .iter()
        .map(|a| a.raw.position_angstrom)
        .collect();
    ReceptorChemCache::build(topo, &coords, hydrogen_mode, cell_cutoff)
        .map_err(PrepareError::Kinematics)
}
