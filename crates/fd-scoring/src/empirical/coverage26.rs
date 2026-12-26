//! Whole-ligand contact coverage factor in `[0, 1]` for moderating local
//! metal rewards during research reranking.
//!
//! Heavy atoms only; ligand hydrogens (including placeholder coordinates) are
//! ignored entirely. No native/reference pose is used.
//!
//! Formula:
//! 1. Per ligand heavy atom `i`: `n_i = sum_j w_c(r_ij) * s(r_ij)` over
//!    receptor heavy atoms, where `w_c` is 1 up to 4.5 A and falls smoothly to
//!    0 at 5.0 A, and `s` is a clash gate (0 below 2.2 A, 1 above 2.6 A, unless
//!    the receptor atom is a metal, which is exempt). Atom coverage is
//!    `c_i = (1 - exp(-n_i / 3)) * min_j s(r_ij)`. Saturation means piling up
//!    more receptor atoms (or clashing) cannot raise the credit.
//! 2. Sites: deterministic farthest-point sampling of ligand heavy atoms
//!    (at most `MAX_SITES`, stopping once every atom is within 3.5 A of a
//!    site centre). Each atom joins its nearest centre; a site's score is the
//!    mean `c_i` of its members, so the number of sites tracks ligand spatial
//!    extent, not atom count. The first two centres are the ligand's
//!    extremities (farthest from the centroid, then farthest from that one).
//! 3. `factor = mean_sites(score) * (0.5 + 0.5 * min(score_ext1, score_ext2))`.
//!
//! Limitations: receptor neighbours are limited to the cache's `heavy_cells`
//! cutoff (a cache built with a cutoff below 5 A truncates the 4.5-5.0 A
//! tail, only lowering the factor). Site partition is geometric, not
//! chemical; ties in farthest-point selection break by lowest atom index.
//! A fully buried ligand with one solvent-exposed tail is deliberately
//! discounted by the extremity term.

use fd_core::Vec3;

use super::descriptors::{ChemElement, ReceptorChemCache, StaticChemTopology};
use crate::EvalError;

const MAX_SITES: usize = 12;
const SITE_RADIUS: f64 = 3.5;
const CONTACT_FULL: f64 = 4.5;
const CONTACT_END: f64 = 5.0;
const CLASH_ZERO: f64 = 2.2;
const CLASH_FULL: f64 = 2.6;
const SATURATION: f64 = 3.0;

fn smoothstep(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn d2(a: Vec3, b: Vec3) -> f64 {
    (a - b).norm_sq()
}

/// Bounded distributed contact coverage in `[0, 1]`; see module docs.
pub fn coverage_factor(
    rec: &ReceptorChemCache,
    lig: &StaticChemTopology,
    coords: &[Vec3],
) -> Result<f64, EvalError> {
    if coords.len() != lig.atoms.len() {
        return Err(EvalError::Dimension {
            expected: lig.atoms.len(),
            actual: coords.len(),
        });
    }
    let heavy: Vec<usize> = lig
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element != ChemElement::H)
        .map(|(i, _)| i)
        .collect();
    if heavy.is_empty() {
        return Err(EvalError::InvalidInput("ligand has no heavy atoms"));
    }
    if heavy.iter().any(|&i| !coords[i].is_finite()) {
        return Err(EvalError::NonFinite("ligand heavy coordinates"));
    }
    let rec_coords = &rec.frame.coords;

    // Step 1: per-atom saturating, clash-gated coverage.
    let mut cov = Vec::with_capacity(heavy.len());
    let mut hits = Vec::new();
    for &i in &heavy {
        rec.heavy_cells.neighbors_into(coords[i], &mut hits)?;
        let mut n = 0.0;
        let mut gate = 1.0f64;
        for &h in &hits {
            let ri = *rec
                .heavy_indices
                .get(h as usize)
                .ok_or(EvalError::InvalidInput("receptor heavy index out of range"))?;
            let rp = *rec_coords.get(ri).ok_or(EvalError::InvalidInput(
                "receptor coordinate index out of range",
            ))?;
            let r = d2(coords[i], rp).sqrt();
            let is_metal = rec
                .topology
                .atoms
                .get(ri)
                .is_some_and(|a| a.element == ChemElement::Metal);
            let s = if is_metal {
                1.0
            } else {
                smoothstep((r - CLASH_ZERO) / (CLASH_FULL - CLASH_ZERO))
            };
            gate = gate.min(s);
            let wc = 1.0 - smoothstep((r - CONTACT_FULL) / (CONTACT_END - CONTACT_FULL));
            n += wc * s;
        }
        cov.push((1.0 - (-n / SATURATION).exp()) * gate);
    }

    // Step 2: farthest-point site centres (extremities first).
    let pts: Vec<Vec3> = heavy.iter().map(|&i| coords[i]).collect();
    let m = pts.len() as f64;
    let centroid = pts.iter().fold(Vec3::ZERO, |a, &p| a + p) * (1.0 / m);
    let argmax = |f: &dyn Fn(usize) -> f64| {
        let mut best = 0;
        let mut bv = f64::NEG_INFINITY;
        for k in 0..pts.len() {
            let v = f(k);
            if v > bv + 1e-9 {
                bv = v;
                best = k;
            }
        }
        best
    };
    let e1 = argmax(&|k| d2(pts[k], centroid));
    let e2 = argmax(&|k| d2(pts[k], pts[e1]));
    let mut centres = vec![e1];
    if e2 != e1 {
        centres.push(e2);
    }
    let mut mind: Vec<f64> = (0..pts.len())
        .map(|k| {
            centres
                .iter()
                .map(|&c| d2(pts[k], pts[c]))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    while centres.len() < MAX_SITES {
        let k = argmax(&|k| mind[k]);
        if mind[k] <= SITE_RADIUS * SITE_RADIUS {
            break;
        }
        centres.push(k);
        for (j, md) in mind.iter_mut().enumerate() {
            *md = md.min(d2(pts[j], pts[k]));
        }
    }

    // Step 3: site scores and extremity moderation.
    let mut sum = vec![0.0; centres.len()];
    let mut cnt = vec![0usize; centres.len()];
    for (k, &c) in cov.iter().enumerate() {
        let mut bs = 0;
        let mut bd = f64::INFINITY;
        for (s, &ci) in centres.iter().enumerate() {
            let d = d2(pts[k], pts[ci]);
            if d < bd {
                bd = d;
                bs = s;
            }
        }
        sum[bs] += c;
        cnt[bs] += 1;
    }
    let scores: Vec<f64> = sum
        .iter()
        .zip(&cnt)
        .filter(|(_, &c)| c > 0)
        .map(|(s, &c)| s / c as f64)
        .collect();
    let mean = scores.iter().sum::<f64>() / scores.len() as f64;
    let ext = if centres.len() >= 2 && cnt[0] > 0 && cnt[1] > 0 {
        (sum[0] / cnt[0] as f64).min(sum[1] / cnt[1] as f64)
    } else {
        mean
    };
    let f = mean * (0.5 + 0.5 * ext);
    if !f.is_finite() {
        return Err(EvalError::NonFinite("coverage factor"));
    }
    Ok(f.clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::empirical::descriptors::{
        ChemAtomDescriptor, Hybridization, HydrogenGeometryMode, ResidueRole,
    };

    fn atom(i: usize, el: ChemElement) -> ChemAtomDescriptor {
        ChemAtomDescriptor {
            atom_index: i,
            serial: (i + 1) as u32,
            element: el,
            xs_type: None,
            formal_charge: Some(0),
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
            residue_role: ResidueRole::Ligand,
            heavy_neighbors: [None; 4],
            heavy_neighbor_count: 0,
            metal_kind: None,
            pb_vdw_radius: 1.7,
            pb_cov_radius: 0.76,
        }
    }

    fn topo(els: &[ChemElement]) -> StaticChemTopology {
        let mut t = StaticChemTopology::empty(HydrogenGeometryMode::Explicit);
        t.atoms = els.iter().enumerate().map(|(i, &e)| atom(i, e)).collect();
        t.heavy_atom_count = els.iter().filter(|&&e| e != ChemElement::H).count();
        t
    }

    /// Receptor: four carbon rows along x (spacing 3.8 A) around the x axis,
    /// so a ligand along the axis is buried.
    fn receptor(len: usize) -> ReceptorChemCache {
        let mut c = Vec::new();
        for i in 0..len {
            let x = 3.8 * i as f64;
            c.push(Vec3::new(x, 4.0, 0.0));
            c.push(Vec3::new(x, -4.0, 0.0));
            c.push(Vec3::new(x, 0.0, 4.0));
            c.push(Vec3::new(x, 0.0, -4.0));
        }
        let t = topo(&vec![ChemElement::C; c.len()]);
        ReceptorChemCache::build(t, &c, HydrogenGeometryMode::Explicit, 6.0).unwrap()
    }

    fn chain(n: usize, step: f64) -> Vec<Vec3> {
        (0..n)
            .map(|i| Vec3::new(step * i as f64, 0.0, 0.0))
            .collect()
    }

    #[test]
    fn distributed_beats_localized() {
        let rec = receptor(10);
        let lig = topo(&[ChemElement::C; 10]);
        let full = chain(10, 3.8);
        // Same atom count, but only the first three atoms are near receptor.
        let mut local = chain(10, 3.8);
        for (i, p) in local.iter_mut().enumerate().skip(3) {
            *p = Vec3::new(3.8 * i as f64, 0.0, 40.0 + 3.8 * i as f64);
        }
        let a = coverage_factor(&rec, &lig, &full).unwrap();
        let b = coverage_factor(&rec, &lig, &local).unwrap();
        assert!(a > 0.6, "{a}");
        assert!(b < a * 0.5, "{a} {b}");
        assert!((0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b));
    }

    #[test]
    fn extremity_exposed_is_discounted() {
        let rec = receptor(10);
        let lig = topo(&[ChemElement::C; 10]);
        let full = chain(10, 3.8);
        let mut tail = full.clone();
        tail[9] = Vec3::new(3.8 * 9.0 + 30.0, 0.0, 0.0);
        let a = coverage_factor(&rec, &lig, &full).unwrap();
        let b = coverage_factor(&rec, &lig, &tail).unwrap();
        assert!(b < a);
    }

    #[test]
    fn clashes_are_not_rewarded() {
        let rec = receptor(4);
        let lig = topo(&[ChemElement::C]);
        let ok = coverage_factor(&rec, &lig, &[Vec3::new(5.7, 0.0, 0.0)]).unwrap();
        let clash = coverage_factor(&rec, &lig, &[Vec3::new(5.7, 3.0, 0.0)]).unwrap();
        assert!(ok > 0.5, "{ok}");
        assert!(clash < 0.05, "{clash}");
    }

    #[test]
    fn order_hydrogens_and_duplication_invariance() {
        let rec = receptor(10);
        let heavy = chain(10, 3.8);
        let lig = topo(&[ChemElement::C; 10]);
        let base = coverage_factor(&rec, &lig, &heavy).unwrap();

        // Hydrogens (even NaN placeholders) are ignored.
        let mut els = vec![ChemElement::C; 10];
        els.extend([ChemElement::H, ChemElement::H]);
        let lig_h = topo(&els);
        let mut with_h = heavy.clone();
        with_h.push(Vec3::new(f64::NAN, 0.0, 0.0));
        with_h.push(Vec3::new(0.0, 0.0, 0.0));
        assert_eq!(base, coverage_factor(&rec, &lig_h, &with_h).unwrap());

        // Atom order does not matter.
        let mut rev = heavy.clone();
        rev.reverse();
        let r = coverage_factor(&rec, &lig, &rev).unwrap();
        assert!((base - r).abs() < 1e-12);

        // Co-located duplicate atoms (atom count) leave it unchanged.
        let lig_d = topo(&[ChemElement::C; 20]);
        let mut dup = heavy.clone();
        dup.extend(heavy.iter().copied());
        let dd = coverage_factor(&rec, &lig_d, &dup).unwrap();
        assert!((base - dd).abs() < 1e-12);
    }

    #[test]
    fn invalid_inputs_rejected() {
        let rec = receptor(3);
        let lig = topo(&[ChemElement::C, ChemElement::C]);
        let ok = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(3.8, 0.0, 0.0)];
        assert!(coverage_factor(&rec, &lig, &ok).is_ok());
        assert!(matches!(
            coverage_factor(&rec, &lig, &ok[..1]),
            Err(EvalError::Dimension { .. })
        ));
        let bad = [Vec3::new(0.0, f64::NAN, 0.0), ok[1]];
        assert!(matches!(
            coverage_factor(&rec, &lig, &bad),
            Err(EvalError::NonFinite(_))
        ));
        let inf = [ok[0], Vec3::new(f64::INFINITY, 0.0, 0.0)];
        assert!(coverage_factor(&rec, &lig, &inf).is_err());
        let only_h = topo(&[ChemElement::H]);
        assert!(matches!(
            coverage_factor(&rec, &only_h, &[Vec3::ZERO]),
            Err(EvalError::InvalidInput(_))
        ));
    }

    #[test]
    fn far_ligand_is_zero() {
        let rec = receptor(3);
        let lig = topo(&[ChemElement::C]);
        let f = coverage_factor(&rec, &lig, &[Vec3::new(500.0, 500.0, 500.0)]).unwrap();
        assert_eq!(f, 0.0);
    }
}
