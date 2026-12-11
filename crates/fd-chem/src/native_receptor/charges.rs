//! Pure-Rust 12-iteration Gasteiger-Marsili partial charges, united-atom H
//! merging, and AD4 / Vina XS receptor atom typing.

use super::source::{build_adj, ReceptorAtom, ReceptorGraph, ResonanceTarget};
use super::templates::Hybrid;
use super::{NativeReceptorError as Error, PartialChargeProvenance};
use crate::native_ligand::NativeProfile;
use crate::{assign_xs_types, AdAtomType, Bond, BondSource, Element, HydrogenPolicy, XsAtomType};
use fd_scoring::ScoringProfileId;

pub(super) struct TypedReceptorGraph {
    pub graph: ReceptorGraph,
    pub ad_types: Vec<AdAtomType>,
    pub xs_types: Vec<Option<XsAtomType>>,
    pub xs_profile: ScoringProfileId,
    pub charges: PartialChargeProvenance,
    pub nonpolar_h_merged_count: usize,
    pub nonpolar_h_transferred_charge_e: f64,
    /// Retained-solvent hydrogens actually removed by the united-atom merge.
    pub merged_solvent_hydrogens: Vec<MergedSolventHydrogen>,
    /// Same for retained DMS (kept apart from EDO/GOL receipts).
    pub merged_dms_hydrogens: Vec<MergedSolventHydrogen>,
    /// Same for retained PEG.
    pub merged_peg_hydrogens: Vec<MergedSolventHydrogen>,
}

/// One retained-solvent hydrogen merged into its parent carbon, recorded from
/// the merge loop itself (identity is by residue key and atom names, since
/// indices shift when atoms are removed).
pub(super) struct MergedSolventHydrogen {
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub atom_name: String,
    pub parent_atom_name: String,
    pub transferred_charge_e: f64,
}

fn coefficients(atom: &ReceptorAtom, delocalized_oxy: bool) -> Result<[f64; 3], Error> {
    Ok(match (atom.element, atom.hybrid) {
        (Element::H, _) => [7.17, 6.24, -0.56],
        (Element::C, Hybrid::Tetrahedral) => [7.98, 9.18, 1.88],
        (Element::C, Hybrid::Planar) => [8.79, 9.32, 1.51],
        (Element::N, Hybrid::Tetrahedral) => [11.54, 10.82, 1.36],
        (Element::N, Hybrid::Planar) => [12.87, 11.15, 0.85],
        (Element::O, _) if delocalized_oxy => [17.07, 13.79, 0.47],
        (Element::O, Hybrid::Tetrahedral) => [14.18, 12.92, 1.39],
        (Element::O, Hybrid::Planar) => [17.07, 13.79, 0.47],
        (Element::S, Hybrid::Tetrahedral) => [10.14, 9.13, 1.38],
        (Element::S, Hybrid::Planar) => [10.88, 9.49, 1.33],
        _ => {
            return Err(Error::Chemistry(format!(
                "no Gasteiger parameter for {:?} atom {}",
                atom.element, atom.atom_name
            )))
        }
    })
}

pub(super) fn assign_charges_and_types(
    mut graph: ReceptorGraph,
    profile: NativeProfile,
    hydrogen_policy: HydrogenPolicy,
) -> Result<TypedReceptorGraph, Error> {
    if hydrogen_policy == HydrogenPolicy::Unknown {
        return Err(Error::Policy(
            "hydrogen_policy must be united-nonpolar-polar-retained or explicit-all".to_owned(),
        ));
    }
    let mut q: Vec<f64> = graph
        .atoms
        .iter()
        .map(|a| f64::from(a.formal_charge))
        .collect();
    let formal_total_e: i32 = graph.atoms.iter().map(|a| i32::from(a.formal_charge)).sum();
    let mut delocalized_oxy = vec![false; q.len()];

    for target in &graph.resonance {
        match *target {
            ResonanceTarget::Carboxylate(a, b) => {
                q[a] = -0.5;
                q[b] = -0.5;
                delocalized_oxy[a] = true;
                delocalized_oxy[b] = true;
            }
            ResonanceTarget::Guanidinium(a, b, c) => {
                q[a] = 1.0 / 3.0;
                q[b] = 1.0 / 3.0;
                q[c] = 1.0 / 3.0;
            }
            ResonanceTarget::Imidazolium(a, b) => {
                q[a] = 0.5;
                q[b] = 0.5;
            }
            ResonanceTarget::Sulfate(a, b, c, d) => {
                // The -2 formal charge is delocalized evenly over the four O
                // (-0.5 each, CCD O3/O4 carry the formal -1 only for the
                // graph); S starts at 0, so the seed sums to -2.
                for o in [a, b, c, d] {
                    q[o] = -0.5;
                    delocalized_oxy[o] = true;
                }
            }
        }
    }

    let params: Vec<[f64; 3]> = graph
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            if atom.ion_source.is_some() {
                // Bond-free fixed ion: keeps its explicit source formal charge
                // and takes no part in the polymer charge exchange.
                if !graph.adj[i].is_empty() {
                    return Err(Error::Chemistry(format!(
                        "fixed ion {} must be bond-free",
                        atom.atom_name
                    )));
                }
                return Ok([0.0; 3]);
            }
            coefficients(atom, delocalized_oxy[i])
        })
        .collect::<Result<_, _>>()?;
    let ionized: Vec<f64> = graph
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

    const ITERATIONS: i32 = 12;
    let mut delta = vec![0.0_f64; q.len()];
    let mut chi = vec![0.0_f64; q.len()];

    for iteration in 1..=ITERATIONS {
        for ((c, &[a, b, c_coef]), &charge) in chi.iter_mut().zip(&params).zip(&q) {
            *c = a + charge * (b + c_coef * charge);
        }
        delta.fill(0.0);
        for bond in &graph.bonds {
            let (a, b) = (bond.atom_a, bond.atom_b);
            let diff = chi[b] - chi[a];
            let donor = if diff >= 0.0 { a } else { b };
            let transfer = diff / ionized[donor];
            delta[a] += transfer;
            delta[b] -= transfer;
        }
        let damping = 0.5_f64.powi(iteration);
        for (charge, step) in q.iter_mut().zip(&delta) {
            *charge += damping * step;
            if !charge.is_finite() || charge.abs() > 2.0 {
                return Err(Error::Charge(
                    "Gasteiger iteration diverged or exceeded +/-2.0 e".to_owned(),
                ));
            }
        }
    }

    let partial_total_e: f64 = q.iter().sum();
    if (partial_total_e - f64::from(formal_total_e)).abs() > 1e-8 {
        return Err(Error::Charge(format!(
            "partial charge conservation failed: total={partial_total_e:.6}, formal={formal_total_e}"
        )));
    }
    for (atom, &charge) in graph.atoms.iter_mut().zip(&q) {
        atom.partial_charge_e = charge;
    }

    // Apply UnitedNonpolarPolarRetained merging of C-bound hydrogens into parent C.
    let mut nonpolar_h_merged_count = 0usize;
    let mut nonpolar_h_transferred_charge_e = 0.0_f64;
    let mut merged_solvent_hydrogens = Vec::new();
    let mut merged_dms_hydrogens = Vec::new();
    let mut merged_peg_hydrogens = Vec::new();
    if hydrogen_policy == HydrogenPolicy::UnitedNonpolarPolarRetained {
        let mut keep = vec![true; graph.atoms.len()];
        for (i, atom) in graph.atoms.iter().enumerate() {
            if atom.element != Element::H {
                continue;
            }
            let &[(parent, _)] = graph.adj[i].as_slice() else {
                return Err(Error::Chemistry(format!(
                    "hydrogen {}.{} has != 1 bond",
                    atom.residue_seq, atom.atom_name
                )));
            };
            if graph.atoms[parent].element == Element::C {
                keep[i] = false;
                nonpolar_h_merged_count += 1;
                nonpolar_h_transferred_charge_e += atom.partial_charge_e;
                if atom.retained_solvent || atom.retained_dms || atom.retained_peg {
                    let sink = if atom.retained_dms {
                        &mut merged_dms_hydrogens
                    } else if atom.retained_peg {
                        &mut merged_peg_hydrogens
                    } else {
                        &mut merged_solvent_hydrogens
                    };
                    sink.push(MergedSolventHydrogen {
                        chain: atom.chain,
                        residue_seq: atom.residue_seq,
                        insertion_code: atom.insertion_code,
                        atom_name: atom.atom_name.clone(),
                        parent_atom_name: graph.atoms[parent].atom_name.clone(),
                        transferred_charge_e: atom.partial_charge_e,
                    });
                }
            }
        }
        // Apply accumulated H charge to parent heavy atoms cleanly.
        let mut parent_add = vec![0.0_f64; graph.atoms.len()];
        for (i, &k) in keep.iter().enumerate() {
            if !k {
                let (parent, _) = graph.adj[i][0];
                parent_add[parent] += graph.atoms[i].partial_charge_e;
            }
        }
        for (atom, add) in graph.atoms.iter_mut().zip(&parent_add) {
            atom.partial_charge_e += add;
        }
        let mut map = vec![None; keep.len()];
        let mut next = 0usize;
        for (i, &k) in keep.iter().enumerate() {
            if k {
                map[i] = Some(next);
                next += 1;
            }
        }
        graph.bonds.retain_mut(|b: &mut Bond| {
            let (Some(a), Some(c)) = (map[b.atom_a], map[b.atom_b]) else {
                return false;
            };
            b.atom_a = a;
            b.atom_b = c;
            true
        });
        let mut keep_iter = keep.iter().copied();
        graph.atoms.retain(|_| keep_iter.next().unwrap_or(false));
        graph.adj = build_adj(graph.atoms.len(), &graph.bonds);
    }

    let final_total: f64 = graph.atoms.iter().map(|a| a.partial_charge_e).sum();
    if (final_total - f64::from(formal_total_e)).abs() > 1e-8 {
        return Err(Error::Charge(format!(
            "merged partial charge conservation failed: total={final_total:.6}, formal={formal_total_e}"
        )));
    }

    let ad_types = compute_ad_labels(&graph);
    let xs_profile = match profile {
        NativeProfile::Vina | NativeProfile::Ad4 => ScoringProfileId::Vina,
        NativeProfile::Vinardo => ScoringProfileId::Vinardo,
        NativeProfile::FerrumS0 => {
            return Err(Error::Policy(
                "ferrum-s0 PDBQT receptor export is unsupported; use vina, vinardo, or ad4"
                    .to_owned(),
            ));
        }
    };
    let xs_types = assign_xs_types(
        &ad_types,
        &graph.bonds,
        BondSource::AuthoritativeGraph,
        hydrogen_policy,
    )
    .map_err(|e| Error::Chemistry(format!("XS typing failed: {e}")))?;

    Ok(TypedReceptorGraph {
        graph,
        ad_types,
        xs_types,
        xs_profile,
        charges: PartialChargeProvenance {
            model: "GasteigerMarsili12V1".to_owned(),
            formal_total_e,
            partial_total_e: final_total,
            iterations: ITERATIONS as u32,
        },
        nonpolar_h_merged_count,
        nonpolar_h_transferred_charge_e,
        merged_solvent_hydrogens,
        merged_dms_hydrogens,
        merged_peg_hydrogens,
    })
}

fn compute_ad_labels(graph: &ReceptorGraph) -> Vec<AdAtomType> {
    graph
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            let aromatic = graph.adj[i].iter().any(|&(_, e)| graph.bonds[e].aromatic);
            match atom.element {
                Element::Zn if atom.ion_source.is_some() => AdAtomType::Zn,
                Element::Mg if atom.ion_source.is_some() => AdAtomType::Mg,
                Element::Ca if atom.ion_source.is_some() => AdAtomType::Ca,
                Element::Mn if atom.ion_source.is_some() => AdAtomType::Mn,
                Element::H => {
                    let parent = graph.adj[i][0].0;
                    match graph.atoms[parent].element {
                        Element::N | Element::O | Element::S => AdAtomType::HD,
                        _ => AdAtomType::H,
                    }
                }
                Element::C if aromatic => AdAtomType::A,
                Element::C => AdAtomType::C,
                Element::N
                    if atom.formal_charge <= 0
                        && !atom.delocalized_nitrogen
                        && !atom.aromatic_donor =>
                {
                    AdAtomType::NA
                }
                Element::N => AdAtomType::N,
                Element::O if atom.formal_charge <= 0 => AdAtomType::OA,
                Element::O => AdAtomType::O,
                Element::S if atom.is_cys_disulfide || graph.adj[i].len() <= 2 => AdAtomType::SA,
                Element::S => AdAtomType::S,
                _ => AdAtomType::C,
            }
        })
        .collect()
}
