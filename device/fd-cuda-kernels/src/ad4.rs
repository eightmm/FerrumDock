use super::abi::{FD_PAIR_NONFINITE, FD_PAIR_SINGULAR};
use super::ad4_abi::{AtomResult, Params, Site};
use super::neighbor_abi::Neighbor;
use super::{exp_f32_ptx, local_opt};
use cuda_device::{float, kernel, thread};

#[inline(always)]
fn accumulate_pair<const INTER: bool, const GRAD: bool>(
    a: Site,
    b: Site,
    params: Params,
    owns: bool,
    row: &mut AtomResult,
) {
    let dx = a.position[0] - b.position[0];
    let dy = a.position[1] - b.position[1];
    let dz = a.position[2] - b.position[2];
    let r = float::sqrt_rn_f32(dx * dx + dy * dy + dz * dz);
    if !r.is_finite() {
        row.status |= FD_PAIR_NONFINITE;
        return;
    }
    if r == 0.0 {
        row.status |= FD_PAIR_SINGULAR;
        return;
    }
    if r >= params.cutoff {
        return;
    }
    accumulate_radial::<INTER, GRAD, f32>(a, b, params, owns, row, r, [dx, dy, dz]);
}

#[inline(always)]
fn accumulate_radial<const INTER: bool, const GRAD: bool, T>(
    a: Site,
    b: Site<T>,
    params: Params,
    owns: bool,
    row: &mut AtomResult,
    r: f32,
    [dx, dy, dz]: [f32; 3],
) {
    let (min, depth) = if a.donor != 0 {
        (b.acceptor_min, b.acceptor_depth)
    } else if b.donor != 0 {
        (a.acceptor_min, a.acceptor_depth)
    } else {
        (0.0, 0.0)
    };
    let (vdw, hbond, radial) = if min > 0.0 {
        let q = min / r;
        let q2 = q * q;
        let q4 = q2 * q2;
        let q10 = q4 * q4 * q2;
        let rep = 5.0 * q10 * q2;
        let att = 6.0 * q10;
        (
            0.0,
            depth * (rep - att),
            params.weights[1] * depth * (10.0 * att - 12.0 * rep) / r,
        )
    } else {
        let q = 0.5 * (a.rii + b.rii) / r;
        let q2 = q * q;
        let q6 = q2 * q2 * q2;
        let depth = float::sqrt_rn_f32(a.depth * b.depth);
        let q12 = q6 * q6;
        (
            depth * (q12 - 2.0 * q6),
            0.0,
            params.weights[0] * 12.0 * depth * (q6 - q12) / r,
        )
    };
    const A: f32 = -8.5525;
    const B: f32 = 78.4 - A;
    const RATE: f32 = 0.003627 * B;
    let e = 7.7839 * exp_f32_ptx(-RATE * r);
    let den = 1.0 + e;
    let diel = A + B / den;
    let elec = (a.charge * b.charge) * 332.06363 / diel / r;
    let ds = B * RATE * e / (den * den);
    let gauss = exp_f32_ptx(-0.5 * (r / 3.5) * (r / 3.5));
    let sol = ((a.solpar + 0.01097 * a.charge.abs()) * b.volume
        + (b.solpar + 0.01097 * b.charge.abs()) * a.volume)
        * gauss;
    let deriv = radial
        - params.weights[2] * elec * (1.0 / r + ds / diel)
        - params.weights[3] * sol * r / (3.5 * 3.5);
    if owns {
        let terms = if INTER {
            &mut row.inter
        } else {
            &mut row.intra
        };
        terms[0] += vdw;
        terms[1] += hbond;
        terms[2] += elec;
        terms[3] += sol;
    }
    if GRAD {
        row.gradient[0] += dx * (deriv / r);
        row.gradient[1] += dy * (deriv / r);
        row.gradient[2] += dz * (deriv / r);
    }
}

/// One block accumulates terms and the weighted Cartesian derivative on one
/// ligand atom. A variable intra pair contributes energy only at its lower index.
///
/// # Safety
/// Launch 128 threads per block. Host packing validates the CSR adjacency and
/// all coordinate/configuration spans. Buffers stay live through completion.
#[kernel]
pub unsafe fn fd_ad4_direct_atoms_f32(
    receptor: *const Site,
    ligand: *const Site,
    offsets: *const u32,
    neighbors: *const Neighbor,
    params: *const Params,
    out: *mut AtomResult,
    ligand_count: u32,
) {
    let i = thread::blockIdx_x() as usize;
    if i >= ligand_count as usize {
        return;
    }
    let lane = thread::threadIdx_x() as usize;
    let p = unsafe { *params };
    let a = unsafe { *ligand.add(i) };
    let mut row = AtomResult {
        inter: [0.0; 4],
        intra: [0.0; 4],
        gradient: [0.0; 3],
        status: 0,
    };
    let mut j = lane;
    while j < p.receptor_count as usize {
        accumulate_pair::<true, true>(a, unsafe { *receptor.add(j) }, p, true, &mut row);
        j += 128;
    }
    let end = unsafe { *offsets.add(i + 1) } as usize;
    j = unsafe { *offsets.add(i) } as usize + lane;
    while j < end {
        let other = unsafe { (*neighbors.add(j)).atom } as usize;
        accumulate_pair::<false, true>(a, unsafe { *ligand.add(other) }, p, i < other, &mut row);
        j += 128;
    }
    let mut k = 0;
    while k < 4 {
        row.inter[k] = local_opt::group_reduce::<true, false>(row.inter[k]);
        row.intra[k] = local_opt::group_reduce::<true, false>(row.intra[k]);
        k += 1;
    }
    let mut k = 0;
    while k < 3 {
        row.gradient[k] = local_opt::group_reduce::<true, false>(row.gradient[k]);
        k += 1;
    }
    let singular = local_opt::group_any::<true>((row.status & FD_PAIR_SINGULAR) != 0);
    let nonfinite = local_opt::group_any::<true>((row.status & FD_PAIR_NONFINITE) != 0);
    row.status = u32::from(singular) * FD_PAIR_SINGULAR | u32::from(nonfinite) * FD_PAIR_NONFINITE;
    if lane == 0 {
        unsafe { *out.add(i) = row };
    }
}

/// Build the unsmoothed radial AD4 affinity, electrostatic and desolvation maps.
///
/// # Safety
/// Host validates channel and lattice products and all buffer lengths. One
/// thread writes each channel sample, with x varying fastest within a map.
#[kernel]
pub unsafe fn fd_ad4_analytic_grid_f32(
    receptor: *const Site<f64>,
    probes: *const Site,
    config: *const super::ad4_abi::BuildGridParams,
    values: *mut f32,
    count: u32,
) {
    let index = thread::blockIdx_x() * 128 + thread::threadIdx_x();
    if index >= count {
        return;
    }
    let cfg = unsafe { *config };
    let [nx, ny, nz] = cfg.nodes;
    let channel = index / (nx * ny * nz);
    let neutral_type = if channel < cfg.types { channel } else { 0 };
    let mut a = unsafe { *probes.add(neutral_type as usize) };
    let node = [
        (index % nx) as f64 * cfg.spacing,
        ((index / nx) % ny) as f64 * cfg.spacing,
        ((index / nx / ny) % nz) as f64 * cfg.spacing,
    ];
    let mut sum = 0.;
    let mut j = 0;
    let w = cfg.pair.weights;
    while j < cfg.pair.receptor_count {
        let b = unsafe { *receptor.add(j as usize) };
        let dx = node[0] - b.position[0];
        let dy = node[1] - b.position[1];
        let dz = node[2] - b.position[2];
        let distance = float::sqrt_rn_f64(dx * dx + dy * dy + dz * dz);
        if !distance.is_finite() || distance == 0.0 {
            sum = f32::NAN;
            break;
        }
        if distance >= cfg.cutoff {
            j += 1;
            continue;
        }
        let r = distance as f32;
        let mut row = AtomResult {
            inter: [0.; 4],
            intra: [0.; 4],
            gradient: [0.; 3],
            status: 0,
        };
        a.charge = if channel == cfg.types { 1. } else { 0. };
        accumulate_radial::<true, false, f64>(a, b, cfg.pair, true, &mut row, r, [0.; 3]);
        if channel < cfg.types {
            sum += w[0] * row.inter[0] + w[1] * row.inter[1] + w[3] * row.inter[3];
        } else if channel == cfg.types {
            sum += w[2] * row.inter[2];
        } else {
            let neutral = row.inter[3];
            row.inter[3] = 0.;
            a.charge = 1.;
            accumulate_radial::<true, false, f64>(a, b, cfg.pair, true, &mut row, r, [0.; 3]);
            sum += w[3] * (row.inter[3] - neutral);
        }
        j += 1;
    }
    unsafe { *values.add(index as usize) = sum };
}

#[derive(Clone, Copy)]
pub(crate) struct GridScorer {
    pub maps: *const f32,
    pub ligand: *const super::ad4_abi::GridAtom,
    pub offsets: *const u32,
    pub neighbors: *const Neighbor,
    pub cfg: super::ad4_abi::PoseGrid,
}

impl GridScorer {
    #[inline(always)]
    unsafe fn posed(&self, coords: *const super::abi::FdVec3F32, i: usize) -> Site {
        let c = unsafe { *coords.add(i) };
        Site {
            position: [c.x, c.y, c.z],
            ..unsafe { (*self.ligand.add(i)).site }
        }
    }

    #[inline(always)]
    pub unsafe fn evaluate<const GRAD: bool>(
        &self,
        coords: *const super::abi::FdVec3F32,
        gradients: *mut super::abi::FdVec3F32,
        atoms: usize,
    ) -> Option<(f32, f32, f32, f32)> {
        // This specialization never reads lookup. Derive its pointer from an input
        // because cuda-oxide cannot lower a constant null array pointer here.
        unsafe { self.evaluate_lookup::<GRAD, false>(coords, gradients, atoms, coords.cast()) }
    }

    #[inline(always)]
    unsafe fn evaluate_lookup<const GRAD: bool, const FIXED: bool>(
        &self,
        coords: *const super::abi::FdVec3F32,
        gradients: *mut super::abi::FdVec3F32,
        atoms: usize,
        lookup: *const [f64; 3],
    ) -> Option<(f32, f32, f32, f32)> {
        let grid = self.cfg.grid;
        let [nx, ny, nz] = grid.nodes;
        let stride = nx * ny * nz;
        let (mut inter, mut intra, mut penalty) = (0., 0., 0.);
        let mut inter_correction = 0.;
        let mut max_violation = 0.0_f32;
        for i in 0..atoms {
            let a = unsafe { self.posed(coords, i) };
            let template = unsafe { *self.ligand.add(i) };
            let mut cell = [0u32; 3];
            let mut frac = [0.; 3];
            let mut g = [0.; 3];
            for axis in 0..3 {
                if FIXED {
                    let local = unsafe { (*lookup.add(i))[axis] };
                    cell[axis] = (local as u32).min(grid.nodes[axis] - 2);
                    frac[axis] = (local - cell[axis] as f64) as f32;
                } else {
                    let x = a.position[axis];
                    let low = self.cfg.origin[axis];
                    let high = self.cfg.lattice_max[axis];
                    if !x.is_finite() || x < low || x > high {
                        return None;
                    }
                    let last = (grid.nodes[axis] - 1) as f32;
                    // Compare coordinates against the actual represented endpoints
                    // before division. A decimal spacing can round an upper-face
                    // fraction slightly above the final integer lattice index.
                    let local = if x == high {
                        last
                    } else {
                        ((x - low) / grid.spacing).clamp(0., last)
                    };
                    cell[axis] = (local as u32).min(grid.nodes[axis] - 2);
                    frac[axis] = local - cell[axis] as f32;
                }
                if template.heavy != 0 {
                    let x = a.position[axis];
                    let delta = x - x.clamp(self.cfg.box_min[axis], self.cfg.box_max[axis]);
                    max_violation = max_violation.max(delta.abs());
                    g[axis] = self.cfg.stiffness * delta;
                    penalty += 0.5 * g[axis] * delta;
                }
            }
            for corner in 0..8 {
                let mut basis = [0.; 3];
                let mut slope = [0.; 3];
                let mut node = cell;
                for axis in 0..3 {
                    let upper = (corner >> axis) & 1;
                    node[axis] += upper;
                    basis[axis] = if upper == 1 {
                        frac[axis]
                    } else {
                        1. - frac[axis]
                    };
                    slope[axis] = if upper == 1 { 1. } else { -1. };
                }
                let idx = node[0] + nx * (node[1] + ny * node[2]);
                let read = |channel| unsafe { *self.maps.add((idx + channel * stride) as usize) };
                let value = read(template.channel)
                    + a.charge * read(grid.types)
                    + a.charge.abs() * read(grid.types + 1);
                let contribution = basis[0] * basis[1] * basis[2] * value;
                if FIXED {
                    let corrected = contribution - inter_correction;
                    let next = inter + corrected;
                    inter_correction = (next - inter) - corrected;
                    inter = next;
                } else {
                    inter += contribution;
                }
                if GRAD {
                    for axis in 0..3 {
                        g[axis] +=
                            slope[axis] * basis[(axis + 1) % 3] * basis[(axis + 2) % 3] * value
                                / grid.spacing;
                    }
                }
            }
            let mut row = AtomResult::default();
            for j in unsafe { *self.offsets.add(i)..*self.offsets.add(i + 1) } {
                let other = unsafe { (*self.neighbors.add(j as usize)).atom as usize };
                accumulate_pair::<false, GRAD>(
                    a,
                    unsafe { self.posed(coords, other) },
                    grid.pair,
                    i < other,
                    &mut row,
                );
            }
            if row.status != 0 {
                return None;
            }
            for k in 0..4 {
                intra += row.intra[k] * grid.pair.weights[k];
            }
            if GRAD {
                unsafe {
                    *gradients.add(i) = super::abi::FdVec3F32 {
                        x: g[0] + row.gradient[0],
                        y: g[1] + row.gradient[1],
                        z: g[2] + row.gradient[2],
                        _pad: 0.,
                    }
                };
            }
        }
        Some((inter, intra, penalty, max_violation))
    }
}

/// Evaluate one posed ligand with validated channel-major maps and intra CSR.
/// # Safety
/// The host owns all buffers through completion and checks every typed span.
#[kernel]
pub unsafe fn fd_ad4_grid_pose_f32(
    maps: *const f32,
    ligand: *const super::ad4_abi::GridAtom,
    offsets: *const u32,
    neighbors: *const Neighbor,
    config: *const super::ad4_abi::PoseGrid,
    coords: *const super::abi::FdVec3F32,
    lookup: *const [f64; 3],
    grads: *mut super::abi::FdVec3F32,
    dims: *const u32,
    result: *mut f32,
    count: u32,
) {
    if count != 1 || thread::blockIdx_x() != 0 || thread::threadIdx_x() != 0 {
        return;
    }
    unsafe {
        let scorer = GridScorer {
            maps,
            ligand,
            offsets,
            neighbors,
            cfg: *config,
        };
        let atoms = *dims as usize;
        let values = if !lookup.is_null() {
            if *dims.add(1) != 0 {
                scorer.evaluate_lookup::<true, true>(coords, grads, atoms, lookup)
            } else {
                scorer.evaluate_lookup::<false, true>(coords, grads, atoms, lookup)
            }
        } else if *dims.add(1) != 0 {
            scorer.evaluate::<true>(coords, grads, atoms)
        } else {
            scorer.evaluate::<false>(coords, grads, atoms)
        };
        let (inter, intra, penalty, _) = values.unwrap_or((f32::NAN, f32::NAN, f32::NAN, f32::NAN));
        *result = inter;
        *result.add(1) = intra;
        *result.add(2) = penalty;
    }
}
