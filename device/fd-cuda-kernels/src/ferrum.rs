//! Fixed-parameter FerrumScore S0 physical terms and ligand Cartesian derivatives.
use super::abi::{FD_PAIR_NONFINITE, FD_PAIR_SINGULAR};
use super::ferrum_abi::{AtomResult, Neighbor, Site};
use super::{exp_f32_ptx, local_opt};
use cuda_device::{float, kernel, thread};

#[inline(always)]
fn quintic(r: f32, on: f32, off: f32) -> (f32, f32) {
    if r <= on {
        return (1.0, 0.0);
    }
    if r >= off {
        return (0.0, 0.0);
    }
    let t = (r - on) / (off - on);
    let u = 1.0 - t;
    // Complement form retains precision as the switch tends to zero.
    (
        u * u * u * (1.0 + 3.0 * t + 6.0 * t * t),
        -30.0 * t * t * u * u / (off - on),
    )
}

#[inline(always)]
fn add_pair<const INTER: bool>(
    a: Site,
    b: Site,
    scale: f32,
    owns_energy: bool,
    sum: &mut AtomResult,
) {
    let dx = a.position[0] - b.position[0];
    let dy = a.position[1] - b.position[1];
    let dz = a.position[2] - b.position[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    if !r2.is_finite() {
        sum.status |= FD_PAIR_NONFINITE;
        return;
    }
    if r2 == 0.0 {
        sum.status |= FD_PAIR_SINGULAR;
        return;
    }
    if r2 >= 64.0 {
        return;
    }
    let r = float::sqrt_rn_f32(r2);
    let softened = r2 + 0.5625;
    let ratio = a.x * b.x / softened;
    let ratio6 = ratio * ratio * ratio;
    let depth = scale * float::sqrt_rn_f32(a.depth * b.depth);
    let rep = depth * ratio6 * ratio6;
    let att = -2.0 * depth * ratio6;
    let (s, ds) = quintic(r, 6.0, 8.0);
    let mut derivative = ds * (rep + att) - s * r / softened * (12.0 * rep + 6.0 * att);
    if owns_energy {
        let index = if INTER { 0 } else { 3 };
        sum.terms[index] += s * rep;
        sum.terms[index + 1] += s * att;
    }
    if INTER {
        let safe = 0.8 * (a.radius + b.radius);
        if r < safe + 0.5 {
            let z = (safe - r) * 10.0;
            let e = exp_f32_ptx(-z.abs());
            let penetration =
                0.1 * (z.max(0.0) + core::f32::consts::LN_2 * float::lg2_approx_f32(1.0 + e));
            let sigmoid = if z >= 0.0 {
                1.0 / (1.0 + e)
            } else {
                e / (1.0 + e)
            };
            let (b, db) = quintic(r, safe, safe + 0.5);
            sum.terms[2] += 10.0 * penetration * penetration * b;
            derivative += 10.0 * penetration * penetration * db - 20.0 * penetration * sigmoid * b;
        }
    }
    sum.gradient[0] += dx * (derivative / r);
    sum.gradient[1] += dy * (derivative / r);
    sum.gradient[2] += dz * (derivative / r);
}

/// One 128-thread block computes one ligand atom's energy contribution and
/// full gradient. Each intra edge occurs in both adjacency lists. The smaller
/// index owns the energy and each endpoint receives its own derivative.
///
/// # Safety
/// Count and offset spans are checked on the host. All pointers are valid
/// until completion and outputs are disjoint from the prepared inputs.
#[kernel]
pub unsafe fn fd_ferrum_s0_atoms_f32(
    receptor: *const Site,
    ligand: *const Site,
    offsets: *const u32,
    neighbors: *const Neighbor,
    receptor_count: *const u32,
    outputs: *mut AtomResult,
    ligand_count: u32,
) {
    let i = thread::blockIdx_x() as usize;
    if i >= ligand_count as usize {
        return;
    }
    let lane = thread::threadIdx_x() as usize;
    let a = unsafe { *ligand.add(i) };
    let mut sum = AtomResult {
        terms: [0.0; 5],
        gradient: [0.0; 3],
        status: 0,
    };
    let mut j = lane;
    let count = unsafe { *receptor_count } as usize;
    while j < count {
        add_pair::<true>(a, unsafe { *receptor.add(j) }, 1.0, true, &mut sum);
        j += 128;
    }
    let end = unsafe { *offsets.add(i + 1) } as usize;
    j = unsafe { *offsets.add(i) } as usize + lane;
    while j < end {
        let edge = unsafe { *neighbors.add(j) };
        let other = edge.atom as usize;
        add_pair::<false>(
            a,
            unsafe { *ligand.add(other) },
            edge.scale,
            i < other,
            &mut sum,
        );
        j += 128;
    }
    let mut term = 0;
    while term < 5 {
        sum.terms[term] = local_opt::group_reduce::<true, false>(sum.terms[term]);
        term += 1;
    }
    let mut axis = 0;
    while axis < 3 {
        sum.gradient[axis] = local_opt::group_reduce::<true, false>(sum.gradient[axis]);
        axis += 1;
    }
    let singular = local_opt::group_any::<true>((sum.status & FD_PAIR_SINGULAR) != 0);
    let nonfinite = local_opt::group_any::<true>((sum.status & FD_PAIR_NONFINITE) != 0);
    sum.status = u32::from(singular) * FD_PAIR_SINGULAR | u32::from(nonfinite) * FD_PAIR_NONFINITE;
    if lane == 0 {
        unsafe { *outputs.add(i) = sum };
    }
}
