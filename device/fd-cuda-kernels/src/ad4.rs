use super::abi::{FD_PAIR_NONFINITE, FD_PAIR_SINGULAR};
use super::ad4_abi::{AtomResult, Params, Site};
use super::ferrum_abi::Neighbor;
use super::{exp_f32_ptx, local_opt};
use cuda_device::{float, kernel, thread};

#[inline(always)]
fn accumulate_pair<const INTER: bool>(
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
    row.gradient[0] += dx * (deriv / r);
    row.gradient[1] += dy * (deriv / r);
    row.gradient[2] += dz * (deriv / r);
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
        accumulate_pair::<true>(a, unsafe { *receptor.add(j) }, p, true, &mut row);
        j += 128;
    }
    let end = unsafe { *offsets.add(i + 1) } as usize;
    j = unsafe { *offsets.add(i) } as usize + lane;
    while j < end {
        let other = unsafe { (*neighbors.add(j)).atom } as usize;
        accumulate_pair::<false>(a, unsafe { *ligand.add(other) }, p, i < other, &mut row);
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
