//! FP64 empirical interaction terms with analytic Cartesian derivatives.
//!
//! Sign convention: favorable binding terms (hbond, pi stacking, cation-pi,
//! ionic attraction, hydrophobic, halogen) return NEGATIVE values; repulsive
//! or strain terms (ionic repulsion, torsion strain, buried polar) return
//! POSITIVE values. The buried-polar partial derivative holds satisfaction fixed.

use crate::bonded::periodic_torsion;
use crate::empirical::descriptors::{
    AcceptorSite, ChemElement, DonorSite, DynamicChemFrame, HydrogenGeometryMode,
    ReceptorChemCache, ResidueRole, StaticChemTopology,
};
use crate::empirical::profile::EmpiricalTermParams;
use crate::profiles::{profile_for, ScorerProfileId};
use fd_core::{EvalError, Vec3};

const SMOOTH_ABS_EPS: f64 = 1e-3;
const COULOMB_CONST: f64 = 332.063_71; // kcal * A / (mol * e^2)
const RING_GRAD_EPS: f64 = 1e-6;
const DIR_NORM_EPS: f64 = 1e-6;
const DIR_SUM_MIN: f64 = 0.1;

/// Scratch storage reused across poses to keep inner evaluation allocation-free.
#[derive(Clone, Debug, Default)]
pub struct TermScratch {
    pub cell_hits: Vec<u32>,
    pub raw_scores: Vec<f64>,
    pub pref: Vec<f64>,
    pub suff: Vec<f64>,
    pub pair_idx: Vec<usize>,
    pub pair_g_vec: Vec<Vec3>,
    pub pair_g_dir: Vec<Vec3>,
    pub pair_g_acc: Vec<Vec3>,
    pub rec_hb_sat_one_minus: Vec<f64>,
    pub lig_hb_sat_one_minus: Vec<f64>,
    pub lig_atom_hb_sat: Vec<f64>,
}

/// Smooth C2 rising switch: 0 for `x <= lo`, 1 for `x >= hi`.
#[inline]
pub(crate) fn smooth_rise(x: f64, lo: f64, hi: f64) -> (f64, f64) {
    if x <= lo {
        return (0.0, 0.0);
    }
    if x >= hi {
        return (1.0, 0.0);
    }
    let width = hi - lo;
    let u = (x - lo) / width;
    let u2 = u * u;
    let u3 = u2 * u;
    let v = 10.0 * u3 - 15.0 * u3 * u + 6.0 * u3 * u * u;
    let dv = (30.0 * u2 - 60.0 * u3 + 30.0 * u2 * u2) / width;
    (v, dv)
}

/// Smooth C2 falling switch: 1 for `x <= lo`, 0 for `x >= hi`.
/// Works for any finite `lo < hi` (including negative surface-distance bounds).
#[inline]
pub(crate) fn smooth_fall(x: f64, lo: f64, hi: f64) -> (f64, f64) {
    let (v, dv) = smooth_rise(x, lo, hi);
    (1.0 - v, -dv)
}

/// Smooth compact radial window: 0 outside `(start, end)`, 1 inside `[lo, hi]`.
#[inline]
pub(crate) fn smooth_window(r: f64, start: f64, lo: f64, hi: f64, end: f64) -> (f64, f64) {
    if r <= start || r >= end {
        return (0.0, 0.0);
    }
    let (up, dup) = smooth_rise(r, start, lo);
    let (dn, ddn) = smooth_fall(r, hi, end);
    (up * dn, dup * dn + up * ddn)
}

/// Backpropagate gradient through `u = v / ||v||`.
#[inline]
fn normalize_vjp(u: Vec3, inv_len: f64, g_u: Vec3) -> Vec3 {
    let dot = g_u.dot(u);
    (g_u - u * dot) * inv_len
}

/// Backpropagate gradient of `away_from_neighbors` onto the center atom and its
/// bonded heavy neighbors. Zeroes nothing; accumulates into `out_grad`.
fn accumulate_away_dir_vjp(
    site_atom: usize,
    neighbors: &[Option<usize>; 3],
    count: u8,
    coords: &[Vec3],
    g_dir: Vec3,
    out_grad: &mut [Vec3],
) {
    if g_dir == Vec3::ZERO {
        return;
    }
    let center = coords[site_atom];
    let mut sum = Vec3::ZERO;
    let mut used = 0usize;
    let mut unit_vecs = [Vec3::ZERO; 3];
    let mut inv_lens = [0.0_f64; 3];
    let mut nbr_idxs = [0usize; 3];
    for &opt in neighbors.iter().take(usize::from(count)) {
        if let Some(nbr) = opt {
            let v = center - coords[nbr];
            let len = v.norm();
            if len.is_finite() && len > DIR_NORM_EPS {
                let inv = 1.0 / len;
                let u = v * inv;
                sum = sum + u;
                unit_vecs[used] = u;
                inv_lens[used] = inv;
                nbr_idxs[used] = nbr;
                used += 1;
            }
        }
    }
    if used == 0 {
        return;
    }
    let norm = sum.norm();
    if !(norm.is_finite() && norm > DIR_SUM_MIN) {
        return;
    }
    let inv_norm = 1.0 / norm;
    let dir = sum * inv_norm;
    let g_sum = normalize_vjp(dir, inv_norm, g_dir);
    for k in 0..used {
        let g_v = normalize_vjp(unit_vecs[k], inv_lens[k], g_sum);
        out_grad[site_atom] = out_grad[site_atom] + g_v;
        out_grad[nbr_idxs[k]] = out_grad[nbr_idxs[k]] - g_v;
    }
}

/// Backpropagate gradient through a ring's center and unit area normal onto its
/// ligand atom indices. Uses centered displacements `q_k = p_k - center` so the
/// derivative is exact and free of large-coordinate cancellation.
fn accumulate_ring_vjp(
    atoms: &[usize],
    coords: &[Vec3],
    center: Vec3,
    normal: Vec3,
    g_center: Vec3,
    g_normal: Vec3,
    out_grad: &mut [Vec3],
) {
    let m = atoms.len();
    let inv_m = 1.0 / m as f64;
    let mut q = [Vec3::ZERO; 6];
    let mut area = Vec3::ZERO;
    for k in 0..m {
        q[k] = coords[atoms[k]] - center;
    }
    for k in 0..m {
        area = area + q[k].cross(q[(k + 1) % m]);
    }
    let len = area.norm();
    let g_area = if len.is_finite() && len > RING_GRAD_EPS && g_normal != Vec3::ZERO {
        normalize_vjp(normal, 1.0 / len, g_normal)
    } else {
        Vec3::ZERO
    };
    let gc_share = g_center * inv_m;
    for k in 0..m {
        let prev = (k + m - 1) % m;
        let next = (k + 1) % m;
        let g_n_atom = (q[next] - q[prev]).cross(g_area);
        out_grad[atoms[k]] = out_grad[atoms[k]] + gc_share + g_n_atom;
    }
}

/// Compute soft-OR `S = 1 - prod_j (1 - s_j)` and exact per-item derivatives
/// `dS/ds_j = prod_{k != j} (1 - s_k)` using prefix/suffix products (zero
/// division even when `s_j == 1`).
fn soft_or_value_and_weights(scratch: &mut TermScratch) -> f64 {
    let m = scratch.raw_scores.len();
    if m == 0 {
        return 0.0;
    }
    scratch.pref.resize(m, 1.0);
    scratch.suff.resize(m, 1.0);
    let mut acc = 1.0;
    for j in 0..m {
        scratch.pref[j] = acc;
        acc *= 1.0 - scratch.raw_scores[j].clamp(0.0, 1.0);
    }
    let total = 1.0 - acc;
    let mut acc_r = 1.0;
    for j in (0..m).rev() {
        scratch.suff[j] = acc_r;
        acc_r *= 1.0 - scratch.raw_scores[j].clamp(0.0, 1.0);
    }
    total
}

#[inline]
fn role_multiplier(
    d_charged: bool,
    a_charged: bool,
    d_role: ResidueRole,
    a_role: ResidueRole,
    params: &EmpiricalTermParams,
) -> f64 {
    let mut mult = 1.0;
    if d_charged || a_charged {
        mult *= params.hb_charged_mult;
    }
    if d_role == ResidueRole::Backbone || a_role == ResidueRole::Backbone {
        mult *= params.hb_backbone_mult;
    }
    mult
}

/// Evaluate one directional H-bond pair (raw strength `s` in `[0, 1]` before
/// role multiplier). Returns `(s, g_d_origin, g_a_pos, g_d_dir, g_a_dir)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn hbond_pair(
    d_origin: Vec3,
    d_dir: Vec3,
    d_dir_valid: bool,
    d_is_cone: bool,
    d_ideal_cone_cos: f64,
    a_pos: Vec3,
    a_dir: Vec3,
    a_dir_valid: bool,
    mode: HydrogenGeometryMode,
    params: &EmpiricalTermParams,
) -> (f64, Vec3, Vec3, Vec3, Vec3) {
    let delta = a_pos - d_origin;
    let r2 = delta.norm_sq();
    let (start, lo, hi, end) = match mode {
        HydrogenGeometryMode::Explicit => (
            params.hb_exp_start,
            params.hb_exp_lo,
            params.hb_exp_hi,
            params.hb_exp_end,
        ),
        HydrogenGeometryMode::DeterministicVirtual => (
            params.hb_virt_start,
            params.hb_virt_lo,
            params.hb_virt_hi,
            params.hb_virt_end,
        ),
    };
    if r2 <= start * start || r2 >= end * end {
        return (0.0, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
    }
    let r = r2.sqrt();
    let inv_r = 1.0 / r;
    let u = delta * inv_r;
    let (f_r, df_r) = smooth_window(r, start, lo, hi, end);
    if f_r == 0.0 {
        return (0.0, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
    }

    // Donor angle factor
    let (f_d, df_d_dc) = if d_dir_valid {
        let cos_d = d_dir.dot(u);
        if d_is_cone {
            // Smooth cone around ideal angle (e.g. tetrahedral -OH)
            let sig = 0.45_f64;
            let z = (cos_d - d_ideal_cone_cos) / sig;
            let gauss = (-0.5 * z * z).exp();
            let dgauss = -z / sig * gauss;
            let (gate, dgate) = smooth_rise(cos_d, -0.2, 0.1);
            (gauss * gate, dgauss * gate + gauss * dgate)
        } else {
            smooth_rise(cos_d, params.hb_cos_lo, params.hb_cos_hi)
        }
    } else {
        (0.5, 0.0)
    };
    if f_d == 0.0 {
        return (0.0, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
    }

    // Acceptor lone-pair hemisphere factor: modulated smoothly in [0.35, 1.0]
    // where u_{A->D} = -u.
    let (f_a, df_a_dc) = if a_dir_valid {
        let cos_a = a_dir.dot(-u);
        let (rise, drise) = smooth_rise(cos_a, -0.25, 0.5);
        (0.35 + 0.65 * rise, 0.65 * drise)
    } else {
        (1.0, 0.0)
    };

    let s = f_r * f_d * f_a;
    // Gradients of s w.r.t. u, r, d_dir, a_dir
    let ds_dr = df_r * f_d * f_a;
    let ds_dcos_d = f_r * df_d_dc * f_a;
    let ds_dcos_a = f_r * f_d * df_a_dc;

    let g_u = d_dir * ds_dcos_d - a_dir * ds_dcos_a;
    let g_delta = u * ds_dr + normalize_vjp(u, inv_r, g_u);
    let g_d_dir = u * ds_dcos_d;
    let g_a_dir = (-u) * ds_dcos_a;
    (s, -g_delta, g_delta, g_d_dir, g_a_dir)
}

/// Evaluate directional hydrogen bonds in both directions (rec->lig and
/// lig->rec). Returns `(raw_energy, active_pair_count)` where `raw_energy <= 0`.
#[allow(clippy::too_many_arguments)]
pub fn eval_directional_hbond(
    rec: &ReceptorChemCache,
    lig_topo: &StaticChemTopology,
    lig_frame: &DynamicChemFrame,
    mode: HydrogenGeometryMode,
    params: &EmpiricalTermParams,
    use_bruteforce: bool,
    scratch: &mut TermScratch,
    mut out_grad: Option<&mut [Vec3]>,
) -> (f64, usize) {
    let mut energy = 0.0;
    let mut count = 0usize;
    scratch.lig_atom_hb_sat.clear();
    scratch.lig_atom_hb_sat.resize(lig_topo.atoms.len(), 0.0);

    let max_r = match mode {
        HydrogenGeometryMode::Explicit => params.hb_exp_end,
        HydrogenGeometryMode::DeterministicVirtual => params.hb_virt_end,
    };
    let use_sat = params.hb_use_saturation;

    // 1. Ligand donors -> Receptor acceptors
    for (di, d) in lig_topo.donors.iter().enumerate() {
        let d_origin = lig_frame.donor_origins[di];
        let d_dir = lig_frame.donor_dirs[di];
        let d_valid = lig_frame.donor_dir_valid[di];
        let d_cone = lig_frame.donor_is_cone[di];
        // The explicit origin is H only when the descriptor accepted the D-H direction.
        let d_h_opt = if mode == HydrogenGeometryMode::Explicit && d_valid {
            d.hydrogen_atom
        } else {
            None
        };

        scratch.raw_scores.clear();
        scratch.pair_idx.clear();
        scratch.pair_g_vec.clear();
        scratch.pair_g_dir.clear();

        let visit = |ai: usize, scratch: &mut TermScratch, count: &mut usize| {
            let a: &AcceptorSite = &rec.topology.acceptors[ai];
            let a_pos = rec.frame.coords[a.heavy_atom];
            let a_dir = rec.frame.acceptor_dirs[ai];
            let a_valid = rec.frame.acceptor_dir_valid[ai];
            let (s, gd, _ga, gdir, _gadir) = hbond_pair(
                d_origin,
                d_dir,
                d_valid,
                d_cone,
                d.ideal_cone_cos,
                a_pos,
                a_dir,
                a_valid,
                mode,
                params,
            );
            if s > 0.0 {
                let mult = role_multiplier(
                    d.is_charged,
                    a.is_charged,
                    d.residue_role,
                    a.residue_role,
                    params,
                );
                scratch.raw_scores.push(s);
                scratch.pair_idx.push(ai);
                scratch.pair_g_vec.push(gd * mult);
                scratch.pair_g_dir.push(gdir * mult);
                if s > 0.05 {
                    *count += 1;
                }
            }
        };

        if use_bruteforce {
            for ai in 0..rec.topology.acceptors.len() {
                let a_pos = rec.frame.coords[rec.topology.acceptors[ai].heavy_atom];
                if (a_pos - d_origin).norm_sq() < max_r * max_r {
                    visit(ai, scratch, &mut count);
                }
            }
        } else {
            let _ = rec
                .acceptor_cells
                .neighbors_into(d_origin, &mut scratch.cell_hits);
            // Copy cell_hits count since we mutate scratch in visit
            let nh = scratch.cell_hits.len();
            for k in 0..nh {
                let ai = scratch.cell_hits[k] as usize;
                let a_pos = rec.frame.coords[rec.topology.acceptors[ai].heavy_atom];
                if (a_pos - d_origin).norm_sq() < max_r * max_r {
                    visit(ai, scratch, &mut count);
                }
            }
        }

        if scratch.raw_scores.is_empty() {
            continue;
        }
        let mult_ref_len = scratch.raw_scores.len();
        if use_sat {
            // Compute average multiplier weighted by contribution, OR apply
            // multiplier directly inside raw_scores? Clamp to <= 1 inside
            // saturation, so apply sat on raw s and multiply by best mult:
            // Better: saturate `s_k` with prefix/suffix and weight each
            // derivative by its own `mult_k`, using weighted avg mult for
            // energy? No! For exact gradient of E = -sum_k mult_k * s_k * (1?)
            // Clean exact C2 formula: E = - (1 - prod_k (1 - s_k)) * max_or_avg?
            // Simplest exact C2 formula with role multiplier:
            // scale `s_k` in [0,1] via `1 - prod(1 - alpha_k * s_k)` where
            // alpha_k = 1.0, and let E = -sum_k (mult_k * s_k_sat) where
            // s_k_sat = s_k / (1 + sum_{j != k} s_j) *? Even cleaner:
            // E = - (sum_k m_k s_k) / (1 + S - s_max)? No, keep E = -S_sat * m_eff:
            // Wait: if we multiply energy by constant `c`, gradient multiplies by `c`.
            // With `E = - (1 - prod_k (1 - c_k * s_k))` where `c_k = (m_k / m_max).clamp(0, 1)`,
            // multiplied by `m_max`, it is 100% EXACT and C2!
            let m_max = (params.hb_charged_mult.max(1.0)) * (params.hb_backbone_mult.max(1.0));
            // Rescale raw_scores by mult_k / m_max temporarily for exact product rule
            for k in 0..mult_ref_len {
                let a = &rec.topology.acceptors[scratch.pair_idx[k]];
                let mult = role_multiplier(
                    d.is_charged,
                    a.is_charged,
                    d.residue_role,
                    a.residue_role,
                    params,
                );
                scratch.raw_scores[k] *= mult / m_max;
                // pair_g_vec already has `* mult`, so divide by m_max below
            }
            let sat = soft_or_value_and_weights(scratch);
            energy -= m_max * sat;
            let cur = scratch.lig_atom_hb_sat[d.heavy_atom];
            scratch.lig_atom_hb_sat[d.heavy_atom] = (cur + sat).min(1.0);
            if let Some(grad) = out_grad.as_deref_mut() {
                let mut g_dir_total = Vec3::ZERO;
                for k in 0..mult_ref_len {
                    // d(-m_max * sat)/ds_k = -m_max * (mult_k / m_max) * pref[k]*suff[k] = -mult_k * pref*suff
                    let w = -scratch.pref[k] * scratch.suff[k];
                    let g_orig = scratch.pair_g_vec[k] * w;
                    g_dir_total = g_dir_total + scratch.pair_g_dir[k] * w;
                    if let Some(h_idx) = d_h_opt {
                        grad[h_idx] = grad[h_idx] + g_orig;
                    } else {
                        grad[d.heavy_atom] = grad[d.heavy_atom] + g_orig;
                    }
                }
                if d_valid && g_dir_total != Vec3::ZERO {
                    if let Some(h_idx) = d_h_opt {
                        let v = lig_frame.coords[h_idx] - lig_frame.coords[d.heavy_atom];
                        let len = v.norm();
                        if len > DIR_NORM_EPS {
                            let g_v = normalize_vjp(d_dir, 1.0 / len, g_dir_total);
                            grad[h_idx] = grad[h_idx] + g_v;
                            grad[d.heavy_atom] = grad[d.heavy_atom] - g_v;
                        }
                    } else {
                        accumulate_away_dir_vjp(
                            d.heavy_atom,
                            &d.heavy_neighbors,
                            d.heavy_neighbor_count,
                            &lig_frame.coords,
                            g_dir_total,
                            grad,
                        );
                    }
                }
            }
        } else {
            let mut sum_s = 0.0;
            let mut g_dir_total = Vec3::ZERO;
            for k in 0..mult_ref_len {
                let a = &rec.topology.acceptors[scratch.pair_idx[k]];
                let mult = role_multiplier(
                    d.is_charged,
                    a.is_charged,
                    d.residue_role,
                    a.residue_role,
                    params,
                );
                sum_s += scratch.raw_scores[k];
                energy -= mult * scratch.raw_scores[k];
                if let Some(grad) = out_grad.as_deref_mut() {
                    let g_orig = -scratch.pair_g_vec[k];
                    g_dir_total = g_dir_total - scratch.pair_g_dir[k];
                    if let Some(h_idx) = d_h_opt {
                        grad[h_idx] = grad[h_idx] + g_orig;
                    } else {
                        grad[d.heavy_atom] = grad[d.heavy_atom] + g_orig;
                    }
                }
            }
            let cur = scratch.lig_atom_hb_sat[d.heavy_atom];
            scratch.lig_atom_hb_sat[d.heavy_atom] = (cur + sum_s).min(1.0);
            if let Some(grad) = out_grad.as_deref_mut() {
                if d_valid && g_dir_total != Vec3::ZERO {
                    if let Some(h_idx) = d_h_opt {
                        let v = lig_frame.coords[h_idx] - lig_frame.coords[d.heavy_atom];
                        let len = v.norm();
                        if len > DIR_NORM_EPS {
                            let g_v = normalize_vjp(d_dir, 1.0 / len, g_dir_total);
                            grad[h_idx] = grad[h_idx] + g_v;
                            grad[d.heavy_atom] = grad[d.heavy_atom] - g_v;
                        }
                    } else {
                        accumulate_away_dir_vjp(
                            d.heavy_atom,
                            &d.heavy_neighbors,
                            d.heavy_neighbor_count,
                            &lig_frame.coords,
                            g_dir_total,
                            grad,
                        );
                    }
                }
            }
        }
    }

    // 2. Receptor donors -> Ligand acceptors
    // Track per-receptor-donor saturation with prefix/suffix over ligand acceptors.
    let n_rec_d = rec.topology.donors.len();
    let mut rec_d_start = 0usize;
    let m_max = (params.hb_charged_mult.max(1.0)) * (params.hb_backbone_mult.max(1.0));
    if use_bruteforce {
        for di in 0..n_rec_d {
            eval_rec_donor_vs_lig(
                di,
                rec,
                lig_topo,
                lig_frame,
                mode,
                params,
                m_max,
                use_sat,
                scratch,
                &mut energy,
                &mut count,
                out_grad.as_deref_mut(),
            );
        }
    } else {
        // Deduplicate receptor donors near any ligand acceptor using a compact stamp/sort.
        let mut cand_donors = std::mem::take(&mut scratch.pair_idx);
        cand_donors.clear();
        for a in &lig_topo.acceptors {
            let a_pos = lig_frame.coords[a.heavy_atom];
            let _ = rec
                .donor_cells
                .neighbors_into(a_pos, &mut scratch.cell_hits);
            for &di in &scratch.cell_hits {
                cand_donors.push(di as usize);
            }
        }
        cand_donors.sort_unstable();
        cand_donors.dedup();
        for &di in &cand_donors {
            eval_rec_donor_vs_lig(
                di,
                rec,
                lig_topo,
                lig_frame,
                mode,
                params,
                m_max,
                use_sat,
                scratch,
                &mut energy,
                &mut count,
                out_grad.as_deref_mut(),
            );
        }
        rec_d_start = cand_donors.len();
        cand_donors.clear();
        scratch.pair_idx = cand_donors;
    }
    let _ = rec_d_start;

    (energy, count)
}

#[allow(clippy::too_many_arguments)]
fn eval_rec_donor_vs_lig(
    di: usize,
    rec: &ReceptorChemCache,
    lig_topo: &StaticChemTopology,
    lig_frame: &DynamicChemFrame,
    mode: HydrogenGeometryMode,
    params: &EmpiricalTermParams,
    m_max: f64,
    use_sat: bool,
    scratch: &mut TermScratch,
    energy: &mut f64,
    count: &mut usize,
    mut out_grad: Option<&mut [Vec3]>,
) {
    let d: &DonorSite = &rec.topology.donors[di];
    let d_origin = rec.frame.donor_origins[di];
    let d_dir = rec.frame.donor_dirs[di];
    let d_valid = rec.frame.donor_dir_valid[di];
    let d_cone = rec.frame.donor_is_cone[di];
    let max_r = match mode {
        HydrogenGeometryMode::Explicit => params.hb_exp_end,
        HydrogenGeometryMode::DeterministicVirtual => params.hb_virt_end,
    };

    scratch.raw_scores.clear();
    scratch.pair_g_vec.clear();
    scratch.pair_g_acc.clear();
    // Reuse rec_hb_sat_one_minus to store acceptor indices (as f64)? No, keep a separate Vec<usize>.
    let mut acc_indices = [0usize; 64];
    let mut n_acc_small = 0usize;
    let mut overflow_acc: Option<Vec<usize>> = None;

    for (ai, a) in lig_topo.acceptors.iter().enumerate() {
        let a_pos = lig_frame.coords[a.heavy_atom];
        if (a_pos - d_origin).norm_sq() >= max_r * max_r {
            continue;
        }
        let a_dir = lig_frame.acceptor_dirs[ai];
        let a_valid = lig_frame.acceptor_dir_valid[ai];
        let (s, _gd, ga, _gdir, gadir) = hbond_pair(
            d_origin,
            d_dir,
            d_valid,
            d_cone,
            d.ideal_cone_cos,
            a_pos,
            a_dir,
            a_valid,
            mode,
            params,
        );
        if s > 0.0 {
            let mult = role_multiplier(
                d.is_charged,
                a.is_charged,
                d.residue_role,
                a.residue_role,
                params,
            );
            scratch
                .raw_scores
                .push(if use_sat { s * mult / m_max } else { s });
            scratch.pair_g_vec.push(ga * mult);
            scratch.pair_g_acc.push(gadir * mult);
            if n_acc_small < acc_indices.len() && overflow_acc.is_none() {
                acc_indices[n_acc_small] = ai;
                n_acc_small += 1;
            } else {
                let v = overflow_acc.get_or_insert_with(|| acc_indices[..n_acc_small].to_vec());
                v.push(ai);
            }
            let cur = scratch.lig_atom_hb_sat[a.heavy_atom];
            scratch.lig_atom_hb_sat[a.heavy_atom] = (cur + s).min(1.0);
            if s > 0.05 {
                *count += 1;
            }
        }
    }

    let m = scratch.raw_scores.len();
    if m == 0 {
        return;
    }
    let get_ai = |k: usize| -> usize {
        if let Some(ref v) = overflow_acc {
            v[k]
        } else {
            acc_indices[k]
        }
    };

    if use_sat {
        let sat = soft_or_value_and_weights(scratch);
        *energy -= m_max * sat;
        if let Some(grad) = out_grad.as_deref_mut() {
            for k in 0..m {
                let ai = get_ai(k);
                let a = &lig_topo.acceptors[ai];
                let w = -scratch.pref[k] * scratch.suff[k];
                grad[a.heavy_atom] = grad[a.heavy_atom] + scratch.pair_g_vec[k] * w;
                if lig_frame.acceptor_dir_valid[ai] {
                    accumulate_away_dir_vjp(
                        a.heavy_atom,
                        &a.heavy_neighbors,
                        a.heavy_neighbor_count,
                        &lig_frame.coords,
                        scratch.pair_g_acc[k] * w,
                        grad,
                    );
                }
            }
        }
    } else {
        for k in 0..m {
            let ai = get_ai(k);
            let a = &lig_topo.acceptors[ai];
            let mult = role_multiplier(
                d.is_charged,
                a.is_charged,
                d.residue_role,
                a.residue_role,
                params,
            );
            *energy -= mult * scratch.raw_scores[k];
            if let Some(grad) = out_grad.as_deref_mut() {
                grad[a.heavy_atom] = grad[a.heavy_atom] - scratch.pair_g_vec[k];
                if lig_frame.acceptor_dir_valid[ai] {
                    accumulate_away_dir_vjp(
                        a.heavy_atom,
                        &a.heavy_neighbors,
                        a.heavy_neighbor_count,
                        &lig_frame.coords,
                        -scratch.pair_g_acc[k],
                        grad,
                    );
                }
            }
        }
    }
}

/// Evaluate face-to-face/parallel-displaced pi stacking, edge-to-face T-shaped
/// pi stacking, and cation-pi interactions. All terms are strictly invariant to
/// flipping any ring normal (`n -> -n`) and skip degenerate rings safely.
#[allow(clippy::too_many_arguments)]
pub fn eval_aromatic_and_cation_pi(
    rec: &ReceptorChemCache,
    lig_topo: &StaticChemTopology,
    lig_frame: &DynamicChemFrame,
    params: &EmpiricalTermParams,
    mut out_grad_par: Option<&mut [Vec3]>,
    mut out_grad_t: Option<&mut [Vec3]>,
    mut out_grad_cat: Option<&mut [Vec3]>,
) -> (f64, f64, f64, usize, usize) {
    let mut e_par = 0.0;
    let mut e_t = 0.0;
    let mut e_cat = 0.0;
    let mut pi_count = 0usize;
    let mut cat_count = 0usize;
    let inv_lat2 = 1.0 / (2.0 * params.pi_lat_sigma * params.pi_lat_sigma);
    let max_pi_r = params
        .pi_t_end
        .max(params.pi_axial_end + 3.0 * params.pi_lat_sigma);

    // 1. Pi-pi stacking
    for (ri, r_ring) in rec.topology.rings.iter().enumerate() {
        if !rec.frame.ring_valid[ri] {
            continue;
        }
        let c1 = rec.frame.ring_centers[ri];
        let n1 = rec.frame.ring_normals[ri];
        for (li, l_ring) in lig_topo.rings.iter().enumerate() {
            if !lig_frame.ring_valid[li] {
                continue;
            }
            let c2 = lig_frame.ring_centers[li];
            let n2 = lig_frame.ring_normals[li];
            let delta = c2 - c1;
            let r2 = delta.norm_sq();
            if r2 <= 1e-12 || r2 >= max_pi_r * max_pi_r {
                continue;
            }
            let r = r2.sqrt();
            let inv_r = 1.0 / r;
            let u = delta * inv_r;
            let pair_w = r_ring.fused_weight * l_ring.fused_weight;

            let dot_n = n1.dot(n2);
            let cn2 = dot_n * dot_n; // sign-invariant, C-inf at 0

            // Symmetrized smooth axial distance h = 0.5 * (s(d.n1) + s(d.n2))
            let a1 = delta.dot(n1);
            let a2 = delta.dot(n2);
            let s1 = (a1 * a1 + SMOOTH_ABS_EPS * SMOOTH_ABS_EPS).sqrt();
            let s2 = (a2 * a2 + SMOOTH_ABS_EPS * SMOOTH_ABS_EPS).sqrt();
            let h = 0.5 * (s1 + s2);
            let lat2 = (r2 - h * h).max(0.0);

            // Parallel / parallel-displaced stacking
            let (f_ax, df_ax) = smooth_window(
                h,
                params.pi_axial_start,
                params.pi_axial_lo,
                params.pi_axial_hi,
                params.pi_axial_end,
            );
            let f_lat = (-lat2 * inv_lat2).exp();
            let par_val = pair_w * cn2 * f_ax * f_lat;
            if par_val > 0.0 {
                e_par -= par_val;
                if par_val > 0.05 {
                    pi_count += 1;
                }
                if let Some(grad) = out_grad_par.as_deref_mut() {
                    let scale = -pair_w;
                    let g_cn2 = scale * f_ax * f_lat;
                    let g_n2_par = n1 * (2.0 * dot_n * g_cn2);
                    let g_fax = scale * cn2 * f_lat * df_ax;
                    let g_flat = scale * cn2 * f_ax * (-inv_lat2 * f_lat);
                    let g_h = g_fax + if r2 > h * h { -2.0 * h * g_flat } else { 0.0 };
                    let ds1_da1 = a1 / s1;
                    let ds2_da2 = a2 / s2;
                    let g_c2 = delta * (if r2 > h * h { 2.0 * g_flat } else { 0.0 })
                        + n1 * (0.5 * g_h * ds1_da1)
                        + n2 * (0.5 * g_h * ds2_da2);
                    let g_n2 = g_n2_par + delta * (0.5 * g_h * ds2_da2);
                    accumulate_ring_vjp(
                        l_ring.slice(),
                        &lig_frame.coords,
                        c2,
                        n2,
                        g_c2,
                        g_n2,
                        grad,
                    );
                }
            }

            // Edge-to-face / T-shaped stacking
            let (f_t, df_t) = smooth_window(
                r,
                params.pi_t_start,
                params.pi_t_lo,
                params.pi_t_hi,
                params.pi_t_end,
            );
            if f_t > 0.0 {
                let d1 = n1.dot(u);
                let d2 = n2.dot(u);
                let p1 = d1 * d1;
                let p2 = d2 * d2;
                let orient = p1 + p2 - p1 * p2; // smooth soft-OR of alignment onto axis
                let perp = 1.0 - cn2;
                let t_val = pair_w * perp * f_t * orient;
                if t_val > 0.0 {
                    e_t -= t_val;
                    if t_val > 0.05 && par_val <= 0.05 {
                        pi_count += 1;
                    }
                    if let Some(grad) = out_grad_t.as_deref_mut() {
                        let scale = -pair_w;
                        let g_perp = scale * f_t * orient;
                        let g_ft = scale * perp * orient * df_t;
                        let g_orient = scale * perp * f_t;
                        let g_p1 = g_orient * (1.0 - p2);
                        let g_p2 = g_orient * (1.0 - p1);
                        let g_u = n1 * (2.0 * d1 * g_p1) + n2 * (2.0 * d2 * g_p2);
                        let g_c2 = u * g_ft + normalize_vjp(u, inv_r, g_u);
                        let g_n2 = n1 * (-2.0 * dot_n * g_perp) + u * (2.0 * d2 * g_p2);
                        accumulate_ring_vjp(
                            l_ring.slice(),
                            &lig_frame.coords,
                            c2,
                            n2,
                            g_c2,
                            g_n2,
                            grad,
                        );
                    }
                }
            }
        }
    }

    // 2. Cation-pi interactions (both directions)
    // Receptor cation -> Ligand aromatic ring
    for (ci, cg) in rec.topology.charge_groups.iter().enumerate() {
        if cg.formal_charge <= 0.0 {
            continue;
        }
        let c_pos = rec.frame.charge_centers[ci];
        for (li, l_ring) in lig_topo.rings.iter().enumerate() {
            if !lig_frame.ring_valid[li] {
                continue;
            }
            let r_pos = lig_frame.ring_centers[li];
            let n = lig_frame.ring_normals[li];
            let delta = c_pos - r_pos;
            let r2 = delta.norm_sq();
            if r2 <= 1e-12 || r2 >= params.catpi_end * params.catpi_end {
                continue;
            }
            let r = r2.sqrt();
            let inv_r = 1.0 / r;
            let u = delta * inv_r;
            let (f_r, df_r) = smooth_window(
                r,
                params.catpi_start,
                params.catpi_lo,
                params.catpi_hi,
                params.catpi_end,
            );
            let du = n.dot(u);
            let align = du * du;
            let val = l_ring.fused_weight * f_r * align;
            if val > 0.0 {
                e_cat -= val;
                if val > 0.05 {
                    cat_count += 1;
                }
                if let Some(grad) = out_grad_cat.as_deref_mut() {
                    let scale = -l_ring.fused_weight;
                    let g_u = n * (scale * f_r * 2.0 * du);
                    let g_delta = u * (scale * df_r * align) + normalize_vjp(u, inv_r, g_u);
                    let g_c2 = -g_delta;
                    let g_n2 = u * (scale * f_r * 2.0 * du);
                    accumulate_ring_vjp(
                        l_ring.slice(),
                        &lig_frame.coords,
                        r_pos,
                        n,
                        g_c2,
                        g_n2,
                        grad,
                    );
                }
            }
        }
    }

    // Ligand cation -> Receptor aromatic ring
    for (ci, cg) in lig_topo.charge_groups.iter().enumerate() {
        if cg.formal_charge <= 0.0 {
            continue;
        }
        let c_pos = lig_frame.charge_centers[ci];
        let members = cg.slice();
        let inv_m = 1.0 / members.len() as f64;
        for (ri, r_ring) in rec.topology.rings.iter().enumerate() {
            if !rec.frame.ring_valid[ri] {
                continue;
            }
            let r_pos = rec.frame.ring_centers[ri];
            let n = rec.frame.ring_normals[ri];
            let delta = c_pos - r_pos;
            let r2 = delta.norm_sq();
            if r2 <= 1e-12 || r2 >= params.catpi_end * params.catpi_end {
                continue;
            }
            let r = r2.sqrt();
            let inv_r = 1.0 / r;
            let u = delta * inv_r;
            let (f_r, df_r) = smooth_window(
                r,
                params.catpi_start,
                params.catpi_lo,
                params.catpi_hi,
                params.catpi_end,
            );
            let du = n.dot(u);
            let align = du * du;
            let val = r_ring.fused_weight * f_r * align;
            if val > 0.0 {
                e_cat -= val;
                if val > 0.05 {
                    cat_count += 1;
                }
                if let Some(grad) = out_grad_cat.as_deref_mut() {
                    let scale = -r_ring.fused_weight;
                    let g_u = n * (scale * f_r * 2.0 * du);
                    let g_delta = u * (scale * df_r * align) + normalize_vjp(u, inv_r, g_u);
                    let share = g_delta * inv_m;
                    for &idx in members {
                        grad[idx] = grad[idx] + share;
                    }
                }
            }
        }
    }

    (e_par, e_t, e_cat, pi_count, cat_count)
}

/// Evaluate delocalized formal-charge ionic interactions (salt bridges and
/// like-charge repulsions) with Debye-Huckel screening, soft-core regularization,
/// and smooth C2 cutoff.
#[allow(clippy::too_many_arguments)]
pub fn eval_ionic(
    rec: &ReceptorChemCache,
    lig_topo: &StaticChemTopology,
    lig_frame: &DynamicChemFrame,
    params: &EmpiricalTermParams,
    mut out_grad_att: Option<&mut [Vec3]>,
    mut out_grad_rep: Option<&mut [Vec3]>,
) -> (f64, f64, usize) {
    let mut e_att = 0.0;
    let mut e_rep = 0.0;
    let mut count = 0usize;
    let sc2 = params.ionic_softcore * params.ionic_softcore;
    let kappa = params.ionic_kappa;
    let r_off = params.ionic_switch_off;
    let r_off2 = r_off * r_off;
    // Reference scale at r = 3.5 A so raw terms are O(1) dimensionless.
    let ref_eff = (3.5 * 3.5 + sc2).sqrt();
    let ref_norm = ref_eff * (kappa * ref_eff).exp();

    for (li, l_cg) in lig_topo.charge_groups.iter().enumerate() {
        let lp = lig_frame.charge_centers[li];
        let members = l_cg.slice();
        let inv_m = 1.0 / members.len() as f64;
        for (ri, r_cg) in rec.topology.charge_groups.iter().enumerate() {
            let delta = lp - rec.frame.charge_centers[ri];
            let r2 = delta.norm_sq();
            if r2 >= r_off2 {
                continue;
            }
            let r = r2.sqrt();
            let (sw, dsw) = smooth_fall(r, params.ionic_switch_on, r_off);
            if sw == 0.0 {
                continue;
            }
            let r_eff = (r2 + sc2).sqrt();
            let raw = ref_norm * (-kappa * r_eff).exp() / r_eff;
            let draw_dr_eff = -raw * (kappa + 1.0 / r_eff);
            let draw_dr = if r > 0.0 {
                draw_dr_eff * (r / r_eff)
            } else {
                0.0
            };
            let qq = l_cg.formal_charge * r_cg.formal_charge;
            let val = qq * raw * sw;
            let dval_dr = qq * (draw_dr * sw + raw * dsw);
            let g_delta = if r > 0.0 {
                delta * (dval_dr / r)
            } else {
                Vec3::ZERO
            };
            if qq < 0.0 {
                e_att += val;
                if val < -0.05 {
                    count += 1;
                }
                if let Some(grad) = out_grad_att.as_deref_mut() {
                    let share = g_delta * inv_m;
                    for &idx in members {
                        grad[idx] = grad[idx] + share;
                    }
                }
            } else if qq > 0.0 {
                e_rep += val;
                if let Some(grad) = out_grad_rep.as_deref_mut() {
                    let share = g_delta * inv_m;
                    for &idx in members {
                        grad[idx] = grad[idx] + share;
                    }
                }
            }
        }
    }
    (e_att, e_rep, count)
}

/// Evaluate smooth hydrophobic contact term with optional per-ligand-atom
/// soft-OR saturation and size-bias normalization.
#[allow(clippy::too_many_arguments)]
pub fn eval_hydrophobic(
    rec: &ReceptorChemCache,
    lig_topo: &StaticChemTopology,
    lig_frame: &DynamicChemFrame,
    params: &EmpiricalTermParams,
    use_bruteforce: bool,
    scratch: &mut TermScratch,
    mut out_grad: Option<&mut [Vec3]>,
) -> (f64, usize) {
    let vina = profile_for(ScorerProfileId::Vina);
    let max_surface_r = 2.0 * 2.3 + params.hydro_zero;
    let size_norm = if params.hydro_size_bias_alpha > 0.0 {
        1.0 / (1.0 + params.hydro_size_bias_alpha * lig_topo.heavy_atom_count as f64)
    } else {
        1.0
    };
    let mut energy = 0.0;
    let mut count = 0usize;
    let use_sat = params.hydro_use_saturation;

    for &li in &lig_topo.hydrophobes {
        let lp = lig_frame.coords[li];
        let l_xs = match lig_topo.atoms[li].xs_type {
            Some(t) => t,
            None => continue,
        };
        let r_l = vina.radius_angstrom(l_xs);
        scratch.raw_scores.clear();
        scratch.pair_g_vec.clear();

        let eval_partner = |hi: usize, scratch: &mut TermScratch, count: &mut usize| {
            let ri = rec.topology.hydrophobes[hi];
            let r_xs = match rec.topology.atoms[ri].xs_type {
                Some(t) => t,
                None => return,
            };
            let delta = lp - rec.frame.coords[ri];
            let r2 = delta.norm_sq();
            let rad_sum = r_l + vina.radius_angstrom(r_xs);
            let r_cut = rad_sum + params.hydro_zero;
            if r2 >= r_cut * r_cut || r2 <= 1e-12 {
                return;
            }
            let r = r2.sqrt();
            let d = r - rad_sum;
            let (s, ds_dd) = smooth_fall(d, params.hydro_full, params.hydro_zero);
            if s > 0.0 {
                // Soft-OR saturation scales raw contact by 0.5 per pair to avoid saturating on 1 neighbor.
                let eff = if use_sat { 0.5 * s } else { s };
                let deff = if use_sat { 0.5 * ds_dd } else { ds_dd };
                scratch.raw_scores.push(eff);
                scratch.pair_g_vec.push(delta * (deff / r));
                if s > 0.1 {
                    *count += 1;
                }
            }
        };

        if use_bruteforce {
            for hi in 0..rec.topology.hydrophobes.len() {
                eval_partner(hi, scratch, &mut count);
            }
        } else {
            let _ = rec
                .hydrophobe_cells
                .neighbors_into(lp, &mut scratch.cell_hits);
            let nh = scratch.cell_hits.len();
            for k in 0..nh {
                let hi = scratch.cell_hits[k] as usize;
                let ri = rec.topology.hydrophobes[hi];
                if (lp - rec.frame.coords[ri]).norm_sq() < max_surface_r * max_surface_r {
                    eval_partner(hi, scratch, &mut count);
                }
            }
        }

        if scratch.raw_scores.is_empty() {
            continue;
        }
        if use_sat {
            let sat = soft_or_value_and_weights(scratch);
            energy -= size_norm * sat;
            if let Some(grad) = out_grad.as_deref_mut() {
                for k in 0..scratch.raw_scores.len() {
                    let w = -size_norm * scratch.pref[k] * scratch.suff[k];
                    grad[li] = grad[li] + scratch.pair_g_vec[k] * w;
                }
            }
        } else {
            for k in 0..scratch.raw_scores.len() {
                energy -= size_norm * scratch.raw_scores[k];
                if let Some(grad) = out_grad.as_deref_mut() {
                    grad[li] = grad[li] - scratch.pair_g_vec[k] * size_norm;
                }
            }
        }
    }
    (energy, count)
}

/// Evaluate distance-dependent screened partial-charge electrostatics and/or
/// soft-core 12-6 vdW (used when Vina base is off, or in explicit ablations).
#[allow(clippy::too_many_arguments)]
pub fn eval_nonbonded(
    rec: &ReceptorChemCache,
    lig_topo: &StaticChemTopology,
    lig_frame: &DynamicChemFrame,
    params: &EmpiricalTermParams,
    want_elec: bool,
    want_vdw: bool,
    use_bruteforce: bool,
    scratch: &mut TermScratch,
    mut out_grad_elec: Option<&mut [Vec3]>,
    mut out_grad_vdw: Option<&mut [Vec3]>,
) -> (f64, f64) {
    if !want_elec && !want_vdw {
        return (0.0, 0.0);
    }
    let vina = profile_for(ScorerProfileId::Vina);
    let mut e_elec = 0.0;
    let mut e_vdw = 0.0;
    let e_sc2 = params.elec_softcore * params.elec_softcore;
    let v_sc2 = params.vdw_softcore * params.vdw_softcore;
    let max_r = params.elec_switch_off.max(params.vdw_switch_off);

    for l_atom in &lig_topo.atoms {
        let li = l_atom.atom_index;
        let lp = lig_frame.coords[li];
        let l_q = l_atom.partial_charge;
        let l_r = match l_atom.xs_type {
            Some(t) => vina.radius_angstrom(t),
            None => 0.0,
        };

        let eval_pair = |ri: usize,
                         e_elec: &mut f64,
                         e_vdw: &mut f64,
                         ge: Option<&mut [Vec3]>,
                         gv: Option<&mut [Vec3]>| {
            let r_atom = &rec.topology.atoms[ri];
            let delta = lp - rec.frame.coords[ri];
            let r2 = delta.norm_sq();
            if r2 >= max_r * max_r {
                return;
            }
            let r = r2.sqrt();

            if want_elec && r < params.elec_switch_off && l_q != 0.0 && r_atom.partial_charge != 0.0
            {
                let (sw, dsw) = smooth_fall(r, params.elec_switch_on, params.elec_switch_off);
                if sw > 0.0 {
                    // Distance-dependent dielectric eps(r) = 4 * r_eff
                    let r_eff = (r2 + e_sc2).sqrt();
                    let inv_re2 = 1.0 / (r2 + e_sc2);
                    let coeff = (COULOMB_CONST / 4.0) * l_q * r_atom.partial_charge;
                    let raw = coeff * inv_re2;
                    let draw_dr = -2.0 * coeff * r * inv_re2 * inv_re2;
                    let _ = r_eff;
                    *e_elec += raw * sw;
                    if let Some(grad) = ge {
                        if r > 0.0 {
                            let dval_dr = draw_dr * sw + raw * dsw;
                            grad[li] = grad[li] + delta * (dval_dr / r);
                        }
                    }
                }
            }

            if want_vdw
                && r < params.vdw_switch_off
                && l_r > 0.0
                && l_atom.element != ChemElement::H
                && r_atom.element != ChemElement::H
            {
                if let Some(r_xs) = r_atom.xs_type {
                    let (sw, dsw) = smooth_fall(r, params.vdw_switch_on, params.vdw_switch_off);
                    if sw > 0.0 {
                        let r0 = l_r + vina.radius_angstrom(r_xs);
                        let eps = 0.15; // generic uniform well depth (kcal/mol scale)
                        let rho2 = r2 + v_sc2;
                        let ratio2 = (r0 * r0) / rho2;
                        let q = ratio2 * ratio2 * ratio2; // (r0 / rho)^6
                        let raw = eps * (q * q - 2.0 * q);
                        // dq/dr = -6 * q * r / rho2
                        let dq_dr = -6.0 * q * r / rho2;
                        let draw_dr = eps * (2.0 * q - 2.0) * dq_dr;
                        *e_vdw += raw * sw;
                        if let Some(grad) = gv {
                            if r > 0.0 {
                                let dval_dr = draw_dr * sw + raw * dsw;
                                grad[li] = grad[li] + delta * (dval_dr / r);
                            }
                        }
                    }
                }
            }
        };

        if use_bruteforce {
            for ri in 0..rec.topology.atoms.len() {
                eval_pair(
                    ri,
                    &mut e_elec,
                    &mut e_vdw,
                    out_grad_elec.as_deref_mut(),
                    out_grad_vdw.as_deref_mut(),
                );
            }
        } else {
            let _ = rec.atom_cells.neighbors_into(lp, &mut scratch.cell_hits);
            for &ri in &scratch.cell_hits {
                eval_pair(
                    ri as usize,
                    &mut e_elec,
                    &mut e_vdw,
                    out_grad_elec.as_deref_mut(),
                    out_grad_vdw.as_deref_mut(),
                );
            }
        }
    }
    (e_elec, e_vdw)
}

/// Evaluate ligand periodic torsion strain reusing `fd_scoring::bonded::periodic_torsion`.
/// Averages over all heavy `(a, d)` neighbor pairs via `t.weight` (permutation-invariant).
pub fn eval_torsion_strain(
    lig_topo: &StaticChemTopology,
    coords: &[Vec3],
    mut out_grad: Option<&mut [Vec3]>,
) -> Result<(f64, usize), EvalError> {
    if coords.len() != lig_topo.atoms.len()
        || out_grad.as_ref().is_some_and(|g| g.len() != coords.len())
    {
        return Err(EvalError::InvalidInput(
            "torsion coordinates and gradient must match ligand atom count",
        ));
    }
    let mut energy = 0.0;
    let mut weighted_bonds = 0.0;
    for t in &lig_topo.torsions {
        let w = t.weight;
        if w <= 0.0 {
            continue;
        }
        let [a, b, c, d] = t.atoms;
        let (pa, pb, pc, pd) = (coords[a], coords[b], coords[c], coords[d]);
        for &(n, k, phase) in t.active_terms() {
            if k == 0.0 {
                continue;
            }
            match periodic_torsion(pa, pb, pc, pd, n, phase, 2.0 * k) {
                Ok(ev) => {
                    energy += w * ev.energy;
                    if let Some(grad) = out_grad.as_deref_mut() {
                        grad[a] = grad[a] + ev.grads[0] * w;
                        grad[b] = grad[b] + ev.grads[1] * w;
                        grad[c] = grad[c] + ev.grads[2] * w;
                        grad[d] = grad[d] + ev.grads[3] * w;
                    }
                }
                Err(EvalError::SingularGeometry(_)) => {
                    // Collinear dihedral skips gracefully without NaN
                }
                Err(e) => return Err(e),
            }
        }
        weighted_bonds += w;
    }
    Ok((energy, weighted_bonds.round() as usize))
}

/// Smooth unsatisfied buried polar penalty on ligand polar donors/acceptors.
/// Uses `scratch.lig_atom_hb_sat` populated by `eval_directional_hbond`.
/// The optional gradient differentiates density at fixed satisfaction only.
/// The prepared evaluator rejects this term for full Cartesian gradients.
#[allow(clippy::too_many_arguments)]
pub fn eval_buried_polar(
    rec: &ReceptorChemCache,
    lig_topo: &StaticChemTopology,
    lig_frame: &DynamicChemFrame,
    params: &EmpiricalTermParams,
    use_bruteforce: bool,
    scratch: &mut TermScratch,
    mut out_grad: Option<&mut [Vec3]>,
) -> f64 {
    let mut energy = 0.0;
    let r_off = params.buried_r_off;
    let r_off2 = r_off * r_off;
    for atom in &lig_topo.atoms {
        if !(atom.is_hbond_donor || atom.is_hbond_acceptor) {
            continue;
        }
        let li = atom.atom_index;
        let lp = lig_frame.coords[li];
        let sat = scratch.lig_atom_hb_sat.get(li).copied().unwrap_or(0.0);
        let unsat = (1.0 - sat).max(0.0);
        if unsat == 0.0 {
            continue;
        }

        let mut density = 0.0;
        let mut g_density = Vec3::ZERO;
        let mut visit = |ri: usize| {
            let delta = lp - rec.frame.coords[ri];
            let r2 = delta.norm_sq();
            if r2 >= r_off2 {
                return;
            }
            let r = r2.sqrt();
            let (sw, dsw) = smooth_fall(r, params.buried_r_on, r_off);
            density += sw;
            if r > 0.0 && out_grad.is_some() {
                g_density = g_density + delta * (dsw / r);
            }
        };

        if use_bruteforce {
            for &ri in &rec.heavy_indices {
                visit(ri);
            }
        } else {
            let _ = rec.heavy_cells.neighbors_into(lp, &mut scratch.cell_hits);
            for &hi in &scratch.cell_hits {
                visit(rec.heavy_indices[hi as usize]);
            }
        }

        let (pen, dpen) = smooth_rise(
            density,
            params.buried_thresh - params.buried_width,
            params.buried_thresh + params.buried_width,
        );
        energy += unsat * pen;
        if let Some(grad) = out_grad.as_deref_mut() {
            grad[li] = grad[li] + g_density * (unsat * dpen);
        }
    }
    energy
}

/// Evaluate directional sigma-hole halogen bonds (`C-X...A`, X in Cl/Br/I).
#[allow(clippy::too_many_arguments)]
pub fn eval_halogen_bond(
    rec: &ReceptorChemCache,
    lig_topo: &StaticChemTopology,
    lig_frame: &DynamicChemFrame,
    params: &EmpiricalTermParams,
    use_bruteforce: bool,
    scratch: &mut TermScratch,
    mut out_grad: Option<&mut [Vec3]>,
) -> (f64, usize) {
    let mut energy = 0.0;
    let mut count = 0usize;
    let max_r = params.halo_end;
    let max_r2 = max_r * max_r;

    for &(c_idx, x_idx) in &lig_topo.halogen_donors {
        let p_c = lig_frame.coords[c_idx];
        let p_x = lig_frame.coords[x_idx];
        let cx = p_x - p_c;
        let cx_len = cx.norm();
        if !cx_len.is_finite() || cx_len < DIR_NORM_EPS {
            continue;
        }
        let inv_cx = 1.0 / cx_len;
        let u_cx = cx * inv_cx;

        let mut visit = |ai: usize| {
            let a = &rec.topology.acceptors[ai];
            let p_a = rec.frame.coords[a.heavy_atom];
            let xa = p_a - p_x;
            let r2 = xa.norm_sq();
            if r2 <= 1e-12 || r2 >= max_r2 {
                return;
            }
            let r = r2.sqrt();
            let inv_r = 1.0 / r;
            let u_xa = xa * inv_r;
            let (f_r, df_r) = smooth_window(
                r,
                params.halo_start,
                params.halo_lo,
                params.halo_hi,
                params.halo_end,
            );
            if f_r == 0.0 {
                return;
            }
            let cos_t = u_cx.dot(u_xa);
            if cos_t <= 0.0 {
                return;
            }
            let c3 = cos_t * cos_t * cos_t;
            let f_ang = c3 * cos_t;
            let df_ang = 4.0 * c3;
            let val = f_r * f_ang;
            energy -= val;
            if val > 0.05 {
                count += 1;
            }
            if let Some(grad) = out_grad.as_deref_mut() {
                let g_u_xa = u_cx * (-f_r * df_ang);
                let g_u_cx = u_xa * (-f_r * df_ang);
                let g_xa = u_xa * (-df_r * f_ang) + normalize_vjp(u_xa, inv_r, g_u_xa);
                let g_cx = normalize_vjp(u_cx, inv_cx, g_u_cx);
                // xa = p_a - p_x => d/dp_x = -g_xa
                // cx = p_x - p_c => d/dp_x = +g_cx, d/dp_c = -g_cx
                grad[x_idx] = grad[x_idx] - g_xa + g_cx;
                grad[c_idx] = grad[c_idx] - g_cx;
            }
        };

        if use_bruteforce {
            for ai in 0..rec.topology.acceptors.len() {
                visit(ai);
            }
        } else {
            let _ = rec
                .acceptor_cells
                .neighbors_into(p_x, &mut scratch.cell_hits);
            for &hit in &scratch.cell_hits {
                visit(hit as usize);
            }
        }
    }
    (energy, count)
}

/// R2: PoseBusters 0.6.5 Pauli hard-wall clash penalty (`>= 0`) and minimum
/// relative heavy-atom intermolecular distance `rho_min = min r_ij / (R_i + R_j)`.
///
/// Uses exact RDKit vdW radii for non-metal heavy pairs and exact RDKit covalent
/// radii for pairs involving inorganic metals (matching PoseBusters 0.6.5
/// `redock.yml` `intermolecular_distance`).
///
/// For `r < r_w = gamma * (R_i + R_j)`:
///   `E_wall(r) = 50 * (r_w - r)^2 + 200 * (r_w - r)^3`
/// which is C2-smooth at `r = r_w` (`E = E' = 0`).
#[allow(clippy::too_many_arguments)]
pub fn eval_pb_wall(
    rec: &ReceptorChemCache,
    lig_topo: &StaticChemTopology,
    lig_frame: &DynamicChemFrame,
    gamma: f64,
    use_bruteforce: bool,
    scratch: &mut TermScratch,
    mut out_grad: Option<&mut [Vec3]>,
) -> (f64, f64) {
    let mut energy = 0.0;
    let mut rho_min = f64::INFINITY;
    let max_r = (gamma * 4.6).max(4.0);
    let max_r2 = max_r * max_r;

    for l_atom in &lig_topo.atoms {
        if l_atom.element == ChemElement::H {
            continue;
        }
        let li = l_atom.atom_index;
        let lp = lig_frame.coords[li];

        let mut visit = |ri: usize| {
            let r_atom = &rec.topology.atoms[ri];
            if r_atom.element == ChemElement::H {
                return;
            }
            let delta = lp - rec.frame.coords[ri];
            let r2 = delta.norm_sq();
            if r2 >= max_r2 {
                return;
            }
            let r = r2.sqrt();
            let is_metal_pair =
                l_atom.element == ChemElement::Metal || r_atom.element == ChemElement::Metal;
            let r_sum = if is_metal_pair {
                l_atom.pb_cov_radius + r_atom.pb_cov_radius
            } else {
                l_atom.pb_vdw_radius + r_atom.pb_vdw_radius
            };
            if r_sum <= 0.0 {
                return;
            }
            let rho = r / r_sum;
            if rho < rho_min {
                rho_min = rho;
            }
            let r_w = gamma * r_sum;
            if r < r_w {
                let dr = r_w - r;
                energy += 50.0 * dr * dr + 200.0 * dr * dr * dr;
                if let Some(grad) = out_grad.as_deref_mut() {
                    if r > 1e-12 {
                        let de_dr = -(100.0 * dr + 600.0 * dr * dr);
                        grad[li] = grad[li] + delta * (de_dr / r);
                    }
                }
            }
        };

        if use_bruteforce {
            for &ri in &rec.heavy_indices {
                visit(ri);
            }
        } else {
            let _ = rec.heavy_cells.neighbors_into(lp, &mut scratch.cell_hits);
            for &hi in &scratch.cell_hits {
                visit(rec.heavy_indices[hi as usize]);
            }
        }
    }

    (energy, rho_min)
}

/// R3: Saturated first-shell metal coordination term (`<= 0`, inert on non-metal
/// receptors). Uses precomputed per-metal open vacancy `v_m in [0, 2]` with
/// smooth exponential saturation `u_m = v_m * (1 - exp(-S_m / v_m))`.
pub fn eval_metal_coord(
    rec: &ReceptorChemCache,
    lig_topo: &StaticChemTopology,
    lig_frame: &DynamicChemFrame,
    mut out_grad: Option<&mut [Vec3]>,
) -> (f64, usize) {
    if rec.metals.is_empty() || lig_topo.metal_ligators.is_empty() {
        return (0.0, 0);
    }
    let mut energy = 0.0;
    let mut active_count = 0usize;
    let mut contrib_atoms: Vec<(usize, Vec3)> = Vec::new();

    for m in &rec.metals {
        if m.vacancy <= 0.0 || !m.kind.is_coordinating() {
            continue;
        }
        let pm = rec.frame.coords[m.atom_index];
        let mut s_m = 0.0;
        contrib_atoms.clear();

        for lig in &lig_topo.metal_ligators {
            let Some((start, lo, hi, end, hsab_w)) = m.kind.window_for_element(lig.element) else {
                continue;
            };
            let delta = lig_frame.coords[lig.atom_index] - pm;
            let r2 = delta.norm_sq();
            if r2 <= start * start || r2 >= end * end {
                continue;
            }
            let r = r2.sqrt();
            let (f_r, df_r) = smooth_window(r, start, lo, hi, end);
            if f_r <= 0.0 {
                continue;
            }
            let w_pair = lig.weight * hsab_w;
            let val = w_pair * f_r;
            s_m += val;
            if val > 0.05 {
                active_count += 1;
            }
            if out_grad.is_some() && r > 1e-12 {
                contrib_atoms.push((lig.atom_index, delta * (w_pair * df_r / r)));
            }
        }
        if s_m <= 0.0 {
            continue;
        }
        let v_m = m.vacancy;
        let exp_term = (-s_m / v_m).exp();
        let u_m = v_m * (1.0 - exp_term);
        energy -= u_m;
        if let Some(grad) = out_grad.as_deref_mut() {
            let scale = -exp_term;
            for &(li, g_s) in &contrib_atoms {
                grad[li] = grad[li] + g_s * scale;
            }
        }
    }

    (energy, active_count)
}

/// R4a helper: regularized cone-max donor angular factor for rotatable terminal
/// donors (`-OH`, `-SH`, `-NH2`, `-NH3+`), smooth everywhere including `c = ±1`.
/// Returns `(f_d, df_d_dc)`.
#[inline]
fn rotatable_donor_cone_factor(c: f64) -> (f64, f64) {
    // psi = 70.5 deg (tetrahedral H-O-C / H-N-C cone half-angle around R->D extension)
    const PSI_RAD: f64 = 70.5 * std::f64::consts::PI / 180.0;
    let cos_psi = PSI_RAD.cos();
    let sin_psi = PSI_RAD.sin();
    let one_minus_c2 = (1.0 - c * c).max(0.0);
    let sin_reg = (one_minus_c2 + 1e-6).sqrt();
    let cos_min = c * cos_psi + sin_reg * sin_psi;
    let dcos_min_dc = cos_psi - (c / sin_reg) * sin_psi;
    let (r_cone, dr_cone) = smooth_rise(cos_min, 0.35, 0.85);
    let (r_back, dr_back) = smooth_rise(c, -0.35, 0.0);
    let f = r_cone * r_back;
    let df = dr_cone * dcos_min_dc * r_back + r_cone * dr_back;
    (f, df)
}

/// R4a: Non-double-counting one-sided Vina H-bond geometric cancellation residual
/// (`>= 0`). Cancels Vina's spherical H-bond reward (`0.5874 * smooth_fall(d; -0.7, 0.0)`)
/// only when donor/acceptor geometry is poor, using the exact regularized cone-max
/// model for rotatable `-OH/-SH/-NH2/-NH3+` donors so frozen prep-time hydrogens
/// never penalize valid H-bonds. Strictly excludes `MetD` pairs.
#[allow(clippy::too_many_arguments)]
pub fn eval_hbond_geom_resid(
    rec: &ReceptorChemCache,
    lig_topo: &StaticChemTopology,
    lig_frame: &DynamicChemFrame,
    mode: HydrogenGeometryMode,
    use_bruteforce: bool,
    scratch: &mut TermScratch,
    mut out_grad: Option<&mut [Vec3]>,
) -> f64 {
    const VINA_HBOND_MAG: f64 = 0.5874;
    let vina = profile_for(ScorerProfileId::Vina);
    let mut energy = 0.0;

    // 1. Ligand donors -> Receptor acceptors (grouped per heavy donor atom so
    //    multi-H rigid donors penalize each heavy (D, A) pair at most once).
    let mut di = 0usize;
    while di < lig_topo.donors.len() {
        let d_first = &lig_topo.donors[di];
        let d_heavy = d_first.heavy_atom;
        let mut dj = di + 1;
        while dj < lig_topo.donors.len() && lig_topo.donors[dj].heavy_atom == d_heavy {
            dj += 1;
        }
        let d_xs = match lig_topo.atoms[d_heavy].xs_type {
            Some(t) => t,
            None => {
                di = dj;
                continue;
            }
        };
        let r_d = vina.radius_angstrom(d_xs);
        let p_d = lig_frame.coords[d_heavy];
        let is_rot = d_first.is_rotatable_donor;
        let (d_away, d_away_valid) = crate::empirical::descriptors::away_from_neighbors(
            p_d,
            &d_first.heavy_neighbors,
            d_first.heavy_neighbor_count,
            &lig_frame.coords,
        );

        let mut visit_acc = |ai: usize, out_grad: Option<&mut [Vec3]>| {
            let a = &rec.topology.acceptors[ai];
            let a_xs = match rec.topology.atoms[a.heavy_atom].xs_type {
                Some(t) => t,
                None => return,
            };
            let p_a = rec.frame.coords[a.heavy_atom];
            let delta = p_a - p_d;
            let r2 = delta.norm_sq();
            let rad_sum = r_d + vina.radius_angstrom(a_xs);
            if r2 <= 1e-12 || r2 >= rad_sum * rad_sum {
                return;
            }
            let r = r2.sqrt();
            let d_surf = r - rad_sum;
            let (f_vina, df_vina) = smooth_fall(d_surf, -0.7, 0.0);
            if f_vina <= 0.0 {
                return;
            }
            let inv_r = 1.0 / r;
            let u = delta * inv_r;

            // Acceptor lone-pair factor (receptor acceptor fixed)
            let a_dir = rec.frame.acceptor_dirs[ai];
            let a_valid = rec.frame.acceptor_dir_valid[ai];
            let (f_a, df_a_dc) = if a_valid {
                let cos_a = a_dir.dot(-u);
                let (rise, drise) = smooth_rise(cos_a, -0.25, 0.5);
                (0.35 + 0.65 * rise, 0.65 * drise)
            } else {
                (1.0, 0.0)
            };

            // Donor angular factor f_d and gradients w.r.t. u, d_away, or explicit H
            let mut g_u_d = Vec3::ZERO;
            let mut g_d_away = Vec3::ZERO;
            let mut explicit_h_grads: [(usize, Vec3, Vec3); 4] = [(0, Vec3::ZERO, Vec3::ZERO); 4];
            let mut n_h_grads = 0usize;

            let f_d = if is_rot {
                if d_away_valid {
                    let c = d_away.dot(u);
                    let (f, df) = rotatable_donor_cone_factor(c);
                    g_u_d = d_away * df;
                    g_d_away = u * df;
                    f
                } else {
                    1.0
                }
            } else if mode == HydrogenGeometryMode::Explicit
                && (di..dj).any(|k| lig_topo.donors[k].hydrogen_atom.is_some())
            {
                // Combine rigid explicit H's via smooth soft-OR (reduces to single H for 1-H amide).
                let mut h_vals = [0.0_f64; 4];
                let mut h_df = [0.0_f64; 4];
                let mut h_u_dh = [Vec3::ZERO; 4];
                let mut h_inv_len = [0.0_f64; 4];
                let mut h_idx_arr = [0usize; 4];
                let mut m_h = 0usize;
                for donor in &lig_topo.donors[di..dj] {
                    if m_h >= 4 {
                        break;
                    }
                    if let Some(h_idx) = donor.hydrogen_atom {
                        let v_dh = lig_frame.coords[h_idx] - p_d;
                        let len = v_dh.norm();
                        if len.is_finite() && (0.4..=1.8).contains(&len) {
                            let inv_l = 1.0 / len;
                            let u_dh = v_dh * inv_l;
                            let c = u_dh.dot(u);
                            let (f, df) = smooth_rise(c, 0.0, 0.85);
                            h_vals[m_h] = f;
                            h_df[m_h] = df;
                            h_u_dh[m_h] = u_dh;
                            h_inv_len[m_h] = inv_l;
                            h_idx_arr[m_h] = h_idx;
                            m_h += 1;
                        }
                    }
                }
                if m_h == 0 {
                    if d_away_valid {
                        let c = d_away.dot(u);
                        let (f, df) = smooth_rise(c, 0.0, 0.85);
                        g_u_d = d_away * df;
                        g_d_away = u * df;
                        f
                    } else {
                        1.0
                    }
                } else {
                    let mut prod_all = 1.0;
                    for &hv in &h_vals[..m_h] {
                        prod_all *= 1.0 - hv;
                    }
                    let f_comb = 1.0 - prod_all;
                    for q in 0..m_h {
                        let mut prod_other = 1.0;
                        for (r_i, &hv) in h_vals[..m_h].iter().enumerate() {
                            if r_i != q {
                                prod_other *= 1.0 - hv;
                            }
                        }
                        let w_q = prod_other * h_df[q];
                        g_u_d = g_u_d + h_u_dh[q] * w_q;
                        let g_v_dh = normalize_vjp(h_u_dh[q], h_inv_len[q], u * w_q);
                        explicit_h_grads[n_h_grads] = (h_idx_arr[q], g_v_dh, -g_v_dh);
                        n_h_grads += 1;
                    }
                    f_comb
                }
            } else if d_away_valid {
                let c = d_away.dot(u);
                let (f, df) = smooth_rise(c, 0.0, 0.85);
                g_u_d = d_away * df;
                g_d_away = u * df;
                f
            } else {
                1.0
            };

            let g_dir = f_d * f_a;
            let resid = VINA_HBOND_MAG * f_vina * (1.0 - g_dir);
            energy += resid;

            if let Some(grad) = out_grad {
                // d(resid)/dr = VINA_HBOND_MAG * df_vina * (1 - g_dir)
                // d(resid)/dg_dir = -VINA_HBOND_MAG * f_vina
                let dg_scale = -VINA_HBOND_MAG * f_vina;
                let g_u_total = g_u_d * (dg_scale * f_a) + (-a_dir) * (dg_scale * f_d * df_a_dc);
                // delta = p_a - p_d => d/dp_d = -d/d(delta)
                let g_delta = u * (VINA_HBOND_MAG * df_vina * (1.0 - g_dir))
                    + normalize_vjp(u, inv_r, g_u_total);
                grad[d_heavy] = grad[d_heavy] - g_delta;
                if g_d_away != Vec3::ZERO {
                    accumulate_away_dir_vjp(
                        d_heavy,
                        &d_first.heavy_neighbors,
                        d_first.heavy_neighbor_count,
                        &lig_frame.coords,
                        g_d_away * (dg_scale * f_a),
                        grad,
                    );
                }
                for &(h_idx, g_h, g_d) in explicit_h_grads.iter().take(n_h_grads) {
                    let s = dg_scale * f_a;
                    grad[h_idx] = grad[h_idx] + g_h * s;
                    grad[d_heavy] = grad[d_heavy] + g_d * s;
                }
            }
        };

        if use_bruteforce {
            for ai in 0..rec.topology.acceptors.len() {
                visit_acc(ai, out_grad.as_deref_mut());
            }
        } else {
            let _ = rec
                .acceptor_cells
                .neighbors_into(p_d, &mut scratch.cell_hits);
            for &hit in &scratch.cell_hits {
                visit_acc(hit as usize, out_grad.as_deref_mut());
            }
        }
        di = dj;
    }

    // 2. Receptor donors -> Ligand acceptors
    for (ai, a) in lig_topo.acceptors.iter().enumerate() {
        let a_heavy = a.heavy_atom;
        let a_xs = match lig_topo.atoms[a_heavy].xs_type {
            Some(t) => t,
            None => continue,
        };
        let r_a = vina.radius_angstrom(a_xs);
        let p_a = lig_frame.coords[a_heavy];
        let a_dir = lig_frame.acceptor_dirs[ai];
        let a_valid = lig_frame.acceptor_dir_valid[ai];

        // Iterate receptor heavy donors grouped consecutively by heavy_atom
        let mut rdi = 0usize;
        while rdi < rec.topology.donors.len() {
            let rd_first = &rec.topology.donors[rdi];
            let rd_heavy = rd_first.heavy_atom;
            let mut rdj = rdi + 1;
            while rdj < rec.topology.donors.len() && rec.topology.donors[rdj].heavy_atom == rd_heavy
            {
                rdj += 1;
            }
            let rd_xs = match rec.topology.atoms[rd_heavy].xs_type {
                Some(t) => t,
                None => {
                    rdi = rdj;
                    continue;
                }
            };
            let p_d = rec.frame.coords[rd_heavy];
            let delta = p_a - p_d;
            let r2 = delta.norm_sq();
            let rad_sum = vina.radius_angstrom(rd_xs) + r_a;
            if r2 <= 1e-12 || r2 >= rad_sum * rad_sum {
                rdi = rdj;
                continue;
            }
            let r = r2.sqrt();
            let d_surf = r - rad_sum;
            let (f_vina, df_vina) = smooth_fall(d_surf, -0.7, 0.0);
            if f_vina <= 0.0 {
                rdi = rdj;
                continue;
            }
            let inv_r = 1.0 / r;
            let u = delta * inv_r;

            let (f_a, df_a_dc) = if a_valid {
                let cos_a = a_dir.dot(-u);
                let (rise, drise) = smooth_rise(cos_a, -0.25, 0.5);
                (0.35 + 0.65 * rise, 0.65 * drise)
            } else {
                (1.0, 0.0)
            };

            let (rd_away, rd_away_valid) = crate::empirical::descriptors::away_from_neighbors(
                p_d,
                &rd_first.heavy_neighbors,
                rd_first.heavy_neighbor_count,
                &rec.frame.coords,
            );
            let mut g_u_d = Vec3::ZERO;
            let f_d = if rd_first.is_rotatable_donor {
                if rd_away_valid {
                    let c = rd_away.dot(u);
                    let (f, df) = rotatable_donor_cone_factor(c);
                    g_u_d = rd_away * df;
                    f
                } else {
                    1.0
                }
            } else if mode == HydrogenGeometryMode::Explicit
                && (rdi..rdj).any(|k| rec.topology.donors[k].hydrogen_atom.is_some())
            {
                let mut h_vals = [0.0_f64; 4];
                let mut h_df = [0.0_f64; 4];
                let mut h_u_dh = [Vec3::ZERO; 4];
                let mut m_h = 0usize;
                for k in rdi..rdj {
                    if m_h >= 4 {
                        break;
                    }
                    if let Some(h_idx) = rec.topology.donors[k].hydrogen_atom {
                        let v_dh = rec.frame.coords[h_idx] - p_d;
                        let len = v_dh.norm();
                        if len.is_finite() && (0.4..=1.8).contains(&len) {
                            let u_dh = v_dh * (1.0 / len);
                            let c = u_dh.dot(u);
                            let (f, df) = smooth_rise(c, 0.0, 0.85);
                            h_vals[m_h] = f;
                            h_df[m_h] = df;
                            h_u_dh[m_h] = u_dh;
                            m_h += 1;
                        }
                    }
                }
                if m_h == 0 {
                    if rd_away_valid {
                        let c = rd_away.dot(u);
                        let (f, df) = smooth_rise(c, 0.0, 0.85);
                        g_u_d = rd_away * df;
                        f
                    } else {
                        1.0
                    }
                } else {
                    let mut prod_all = 1.0;
                    for &hv in &h_vals[..m_h] {
                        prod_all *= 1.0 - hv;
                    }
                    for q in 0..m_h {
                        let mut prod_other = 1.0;
                        for (r_i, &hv) in h_vals[..m_h].iter().enumerate() {
                            if r_i != q {
                                prod_other *= 1.0 - hv;
                            }
                        }
                        g_u_d = g_u_d + h_u_dh[q] * (prod_other * h_df[q]);
                    }
                    1.0 - prod_all
                }
            } else if rd_away_valid {
                let c = rd_away.dot(u);
                let (f, df) = smooth_rise(c, 0.0, 0.85);
                g_u_d = rd_away * df;
                f
            } else {
                1.0
            };

            let g_dir = f_d * f_a;
            energy += VINA_HBOND_MAG * f_vina * (1.0 - g_dir);

            if let Some(grad) = out_grad.as_deref_mut() {
                let dg_scale = -VINA_HBOND_MAG * f_vina;
                let g_u_total = g_u_d * (dg_scale * f_a) + (-a_dir) * (dg_scale * f_d * df_a_dc);
                // delta = p_a - p_d => d/dp_a = +d/d(delta)
                let g_delta = u * (VINA_HBOND_MAG * df_vina * (1.0 - g_dir))
                    + normalize_vjp(u, inv_r, g_u_total);
                grad[a_heavy] = grad[a_heavy] + g_delta;
                if a_valid && df_a_dc != 0.0 {
                    let g_a_dir = (-u) * (dg_scale * f_d * df_a_dc);
                    accumulate_away_dir_vjp(
                        a_heavy,
                        &a.heavy_neighbors,
                        a.heavy_neighbor_count,
                        &lig_frame.coords,
                        g_a_dir,
                        grad,
                    );
                }
            }

            rdi = rdj;
        }
    }

    energy
}
